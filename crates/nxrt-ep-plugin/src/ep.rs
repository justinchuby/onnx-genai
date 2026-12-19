//! `ExportedEp` — the heap object behind an opaque `OrtEp*`.
//!
//! Implements `GetCapability`, `Compile`, `ReleaseNodeComputeInfos`, and
//! `GetKernelRegistry` by delegating to the Rust `ExecutionProvider` trait.

use std::panic::AssertUnwindSafe;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::provider::ExecutionProvider;
use nxrt_ir::{DataType, DeviceType, NodeIndex};
use nxrt_ort_sys as ort;

/// Shared lifetime of a facade-owned provider. Final release, rather than any
/// particular ORT callback, owns shutdown. Compiled info/state can outlive a facade.
pub struct OwnedEp {
    provider: Box<dyn ExecutionProvider>,
    name: String,
}

impl OwnedEp {
    fn new(provider: Box<dyn ExecutionProvider>) -> Self {
        Self {
            name: provider.name().to_owned(),
            provider,
        }
    }
}

impl Drop for OwnedEp {
    fn drop(&mut self) {
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| self.provider.shutdown()));
        match outcome {
            Ok(Ok(())) => {}
            Ok(Err(error)) => eprintln!(
                "nxrt ep plugin: provider '{}' final shutdown failed: {error}; resources will be dropped; inspect provider shutdown and deferred-release diagnostics",
                self.name
            ),
            Err(_) => eprintln!(
                "nxrt ep plugin: provider '{}' panicked during final shutdown; resources will be dropped; inspect its shutdown implementation",
                self.name
            ),
        }
    }
}

/// A real provider keepalive shared by ORT facades, compiled info and states.
/// Device providers retain their existing factory-owned shared teardown policy.
#[derive(Clone)]
pub enum EpHandle {
    Owned(Arc<OwnedEp>),
    Shared(Arc<Mutex<Box<dyn ExecutionProvider + Send>>>),
}

impl EpHandle {
    /// Shared-provider locking is confined to this call; never re-enter ORT
    /// allocator/stream callbacks while holding it.
    pub fn with<R>(&self, f: impl FnOnce(&dyn ExecutionProvider) -> R) -> R {
        match self {
            EpHandle::Owned(owner) => f(owner.provider.as_ref()),
            EpHandle::Shared(shared) => {
                let guard = shared.lock().unwrap_or_else(|p| p.into_inner());
                f(guard.as_ref())
            }
        }
    }

    pub fn name(&self) -> String {
        self.with(|ep| ep.name().to_string())
    }
}

/// Global counter of nodes compiled by this EP (across all subgraphs).
/// Incremented in `ep_compile` for each kernel entry. Used for test
/// observability: confirms our EP actually compiled nodes (not just that
/// ORT's built-in fallback produced correct output).
static COMPILED_NODE_COUNT: AtomicUsize = AtomicUsize::new(0);
static COMPILED_GRAPH_NODE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Global counter of C-ABI `GetCapability` callback invocations.
///
/// Session-creation tests read this through the plugin cdylib to prove that a
/// rejection happened inside the real ORT capability path rather than during
/// model parsing before the EP was consulted.
static GET_CAPABILITY_CALL_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Returns the number of C-ABI `GetCapability` callback invocations.
pub fn get_capability_call_count() -> usize {
    GET_CAPABILITY_CALL_COUNT.load(Ordering::Relaxed)
}

/// Resets the C-ABI `GetCapability` callback counter.
pub fn reset_get_capability_call_count() {
    GET_CAPABILITY_CALL_COUNT.store(0, Ordering::Relaxed);
}

/// Returns the total number of nodes compiled by our EP since process start.
/// Reset with [`reset_compiled_node_count`] before a test session.
pub fn compiled_node_count() -> usize {
    COMPILED_NODE_COUNT.load(Ordering::Relaxed)
}

/// Number of compiled graph kernels, excluding ordinary leaf kernels.
/// Updated only during compilation; observing control-flow placement adds no
/// counter or synchronization to inference.
pub fn compiled_graph_node_count() -> usize {
    COMPILED_GRAPH_NODE_COUNT.load(Ordering::Relaxed)
}

/// Resets the compiled-node counters to zero.
pub fn reset_compiled_node_count() {
    COMPILED_NODE_COUNT.store(0, Ordering::Relaxed);
    COMPILED_GRAPH_NODE_COUNT.store(0, Ordering::Relaxed);
}

/// Global counter of node inputs this EP told a kernel to treat as
/// session-lifetime constants (see [`constant_input_flags`]).
///
/// A weight that is not reported constant is not a correctness bug, which is
/// exactly why it needs a counter: the kernel still computes the right answer,
/// it just rebuilds its prepack on every `Run` — and `MatMulNBits` also drops
/// to a slower kernel, because its MLAS SQNBit path is gated on the same flag.
/// Nothing in an output comparison can see that, so the wiring is observed
/// here instead.
static CONSTANT_WEIGHT_INPUTS: AtomicUsize = AtomicUsize::new(0);

/// Number of node inputs reported to kernels as constant since process start.
pub fn constant_weight_inputs() -> usize {
    CONSTANT_WEIGHT_INPUTS.load(Ordering::Relaxed)
}

/// Resets the constant-weight-input counter to zero.
pub fn reset_constant_weight_inputs() {
    CONSTANT_WEIGHT_INPUTS.store(0, Ordering::Relaxed);
}

use crate::compute::ExportedComputeInfo;
use crate::graph_reader::OutboundGraphReader;
use crate::status::{fail_status, invalid_arg_status, ok_status};

// ─── Kernel registry entry type ─────────────────────────────────────────────

/// Describes a single operator kernel for ORT's `GetKernelRegistry` type-constraint
/// advertisement. Sourced from the Rust EP's real registry — do not hand-maintain.
#[derive(Clone, Debug)]
pub struct KernelRegistryEntry {
    /// ONNX operator type (e.g. `"Add"`, `"MatMul"`).
    pub op_type: &'static str,
    /// ONNX domain (empty string = default `ai.onnx`; or `"com.microsoft"` etc.).
    pub domain: &'static str,
    /// Starting opset version that is supported.
    pub since_version: i32,
    /// Ending opset version (inclusive). Set equal to `since_version` for single version.
    pub end_version: i32,
    /// Supported element types for the `"T"` type-constraint parameter.
    /// Import from `kernel_ctx::CPU_EP_SUPPORTED_DTYPES` to keep in sync.
    pub supported_dtypes: &'static [DataType],
    /// Per-input-slot dtype constraints, for ops whose edges are not uniform.
    ///
    /// `supported_dtypes` is a union, so on a mixed-dtype op it admits
    /// combinations no kernel accepts — a `MatMulNBits` with `float16`
    /// `zero_points` passes because both `float16` and `uint8` are somewhere in
    /// the union. Each `(slot, dtypes)` entry here overrides the union for that
    /// input position; unlisted and absent inputs keep the union rule. Empty
    /// means "the union is exact", which is true for every uniform op.
    pub input_dtype_constraints: &'static [(usize, &'static [DataType])],
    /// Per-output-slot dtype constraints for mixed-dtype ops.
    ///
    /// Each listed output position overrides `supported_dtypes`, exactly like
    /// `input_dtype_constraints`. This keeps capability admission aligned with
    /// kernels whose outputs have a narrower contract than their input union.
    pub output_dtype_constraints: &'static [(usize, &'static [DataType])],
}

/// Exclude an operator starting at a particular schema revision (inclusive).
#[derive(Clone, Copy, Debug)]
pub struct OperatorExclusion {
    pub domain: &'static str,
    pub op_type: &'static str,
    /// Zero excludes every revision.
    pub since_version: u32,
}

pub type OperatorExclusions = &'static [OperatorExclusion];

/// Tensor-state convolution with dilated history is currently standalone only.
pub const STANDALONE_CAUSAL_CONV: OperatorExclusions = &[OperatorExclusion {
    domain: "",
    op_type: "CausalConvWithState",
    since_version: 29,
}];

/// Native RNN support is standalone-only; ORT retains its existing RNN placement.
pub const STANDALONE_RNN_EXCLUSION: OperatorExclusions = &[OperatorExclusion {
    domain: "",
    op_type: "RNN",
    since_version: 0,
}];

/// Apply both standalone-only rules with a single factory update.
pub const STANDALONE_CAUSAL_CONV_AND_RNN: OperatorExclusions =
    &[STANDALONE_CAUSAL_CONV[0], STANDALONE_RNN_EXCLUSION[0]];

/// Native RNG needs node-owned run state, which the ORT plugin does not bind.
pub const NATIVE_RANDOM_EXCLUSIONS: OperatorExclusions = &{
    use nxrt_ep_api::random::OPS;
    let mut rules = [OperatorExclusion {
        domain: "",
        op_type: "",
        since_version: 0,
    }; OPS.len()];
    let mut i = 0;
    while i < OPS.len() {
        rules[i].op_type = OPS[i];
        i += 1;
    }
    rules
};

/// Apply the CPU and CUDA factory exclusions together; updates replace the slice.
pub const STANDALONE_CAUSAL_CONV_RNN_AND_RANDOM: OperatorExclusions = &{
    let existing = STANDALONE_CAUSAL_CONV_AND_RNN;
    let mut rules =
        [existing[0]; STANDALONE_CAUSAL_CONV_AND_RNN.len() + NATIVE_RANDOM_EXCLUSIONS.len()];
    let mut i = 0;
    while i < existing.len() {
        rules[i] = existing[i];
        i += 1;
    }
    let mut j = 0;
    while j < NATIVE_RANDOM_EXCLUSIONS.len() {
        rules[i + j] = NATIVE_RANDOM_EXCLUSIONS[j];
        j += 1;
    }
    rules
};

/// Standalone kernel revisions not exposed by the shipped ORT factories.
pub const SHIPPED_ORT_EXCLUSIONS: OperatorExclusions = &{
    let existing = STANDALONE_CAUSAL_CONV_RNN_AND_RANDOM;
    let mut rules = [OperatorExclusion {
        domain: "",
        op_type: "ReverseSequence",
        since_version: 0,
    }; STANDALONE_CAUSAL_CONV_RNN_AND_RANDOM.len() + 2];
    let mut i = 0;
    while i < existing.len() {
        rules[i] = existing[i];
        i += 1;
    }
    // The Native binder owns the retained KV suffix and absolute positions;
    // ORT does not bind that private state/candidate-output contract.
    rules[i + 1] = OperatorExclusion {
        domain: "nxrt.internal",
        op_type: "CompactGroupQueryAttention",
        since_version: 0,
    };
    rules
};

/// Earliest excluded schema revision for the normalized operator name.
pub fn first_excluded_revision(
    exclusions: OperatorExclusions,
    domain: &str,
    op_type: &str,
) -> Option<u32> {
    let domain = nxrt_ir::normalize_domain(domain);
    exclusions
        .iter()
        .filter(|rule| nxrt_ir::normalize_domain(rule.domain) == domain && rule.op_type == op_type)
        .map(|rule| rule.since_version)
        .min()
}

pub(crate) fn excludes_schema_revision(
    exclusions: OperatorExclusions,
    node: &nxrt_ir::Node,
) -> bool {
    first_excluded_revision(exclusions, node.domain(), &node.op_type).is_some_and(|since| {
        // ORT's Node_GetSinceVersion is authoritative, not the graph import.
        node.version
            .is_none_or(|version| version <= 0 || version >= i64::from(since))
    })
}

/// A heap-allocated EP whose raw pointer is returned as `OrtEp*`.
///
/// The first field is `OrtEp` so the pointer can be cast directly.
#[repr(C)]
pub struct ExportedEp {
    /// The vtable ORT reads through the `OrtEp*` pointer.
    pub vtable: ort::OrtEp,
    /// The Rust EP instance (owned for CPU, shared for CUDA device EPs).
    pub ep: EpHandle,
    /// EP name kept alive for `GetName` callback.
    pub name_cstr: std::ffi::CString,
    /// ORT kernel registry built from [`KernelRegistryEntry`] slices.
    /// Remains valid for the lifetime of this EP (ORT requirement).
    /// `None` means the EP uses compile-only mode (no type-constraint metadata).
    pub kernel_registry: Option<OrtKernelRegistryHolder>,
    /// The same registry entries used to build `kernel_registry`, kept here so
    /// that `GetCapability` can dtype-filter claims against the same source of
    /// truth. Empty when no registry entries were provided.
    pub registry_entries: Vec<KernelRegistryEntry>,
    pub(crate) operator_exclusions: OperatorExclusions,
    /// Whether ORT places this EP's tensors in host-accessible memory, copied
    /// from the factory's `DeviceSupport::host_accessible` in `CreateEp`.
    ///
    /// `Compile` hands it to each [`ExportedComputeInfo`] so `Compute` can tell
    /// host placement from device placement without querying ORT per `Run`.
    /// Defaults to `false` ("assume device"), the conservative direction: an EP
    /// built by a path that does not set it keeps the full memory-info scan.
    pub host_accessible: bool,
    pub(crate) workspace_execution: Option<crate::workspace::OrderedWorkspace>,
    pub(crate) device_initializer_ownership: crate::factory::DeviceInitializerOwnership,
    pub(crate) device_initializer_rewrites: bool,
    pub(crate) staged_device_partitions: bool,
}

/// Owns an `OrtKernelRegistry*` allocated via ORT's EP API.
///
/// Releases it on drop via `ReleaseKernelRegistry`.
#[derive(Debug)]
pub struct OrtKernelRegistryHolder {
    ptr: *mut ort::OrtKernelRegistry,
}

// SAFETY: The kernel registry is read-only after construction.
unsafe impl Send for OrtKernelRegistryHolder {}
unsafe impl Sync for OrtKernelRegistryHolder {}

impl Drop for OrtKernelRegistryHolder {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let api = crate::status::host_api();
        if api.is_null() {
            return;
        }
        let ep_api = unsafe {
            let Some(get_ep_api) = (*api).GetEpApi else {
                return;
            };
            get_ep_api()
        };
        if ep_api.is_null() {
            return;
        }
        if let Some(release) = unsafe { (*ep_api).ReleaseKernelRegistry } {
            unsafe { release(self.ptr) };
        }
    }
}

impl ExportedEp {
    /// Wrap compiled kernel entries with this provider's lifetime, registered
    /// execution ordering and tensor placement. The compiler attaches optional
    /// routing and boundary-input staging before publishing the compute info.
    pub fn wrap_compiled_kernels(
        &self,
        entries: Vec<crate::compute::CompiledKernelEntry>,
    ) -> ExportedComputeInfo {
        let mut info = ExportedComputeInfo::new(entries, Some(self.ep.clone()));
        info.workspace_execution = self.workspace_execution.clone();
        info.set_host_accessible(self.host_accessible);
        info
    }

    pub fn new(ep: Box<dyn ExecutionProvider>) -> Self {
        Self::new_with_registry(ep, None)
    }

    /// Construct with an optional pre-built kernel registry.
    ///
    /// When `registry` is `Some`, ORT uses its type constraints to validate
    /// node→EP routing (enables f16/bf16). When `None`, the EP is compile-only
    /// and ORT assumes all types are handled (per header: "If set to NULL, ORT
    /// assumes the EP compiles nodes").
    pub fn new_with_registry(
        ep: Box<dyn ExecutionProvider>,
        registry: Option<OrtKernelRegistryHolder>,
    ) -> Self {
        Self::new_with_registry_and_entries(ep, registry, Vec::new())
    }

    /// Construct with an optional pre-built kernel registry AND the source
    /// entries for dtype-aware claim filtering in `GetCapability`.
    ///
    /// `entries` are the same descriptors used to build `registry`. Keeping
    /// them here ensures the claim predicate and the advertised type constraints
    /// agree **by construction** — no independently maintained list to drift.
    pub fn new_with_registry_and_entries(
        ep: Box<dyn ExecutionProvider>,
        registry: Option<OrtKernelRegistryHolder>,
        entries: Vec<KernelRegistryEntry>,
    ) -> Self {
        let name = ep.name().to_string();
        Self::from_handle(
            EpHandle::Owned(Arc::new(OwnedEp::new(ep))),
            &name,
            registry,
            entries,
        )
    }

    /// Construct an `ExportedEp` that reuses a *shared* EP (device/CUDA path).
    ///
    /// The shared EP is the same instance the factory hands to its allocator,
    /// stream, and data-transfer, so a graph compiled here allocates and runs
    /// on the exact context ORT already uses for memory transfers.
    pub fn new_shared(
        ep: Arc<Mutex<Box<dyn ExecutionProvider + Send>>>,
        name: &str,
        registry: Option<OrtKernelRegistryHolder>,
        entries: Vec<KernelRegistryEntry>,
    ) -> Self {
        Self::from_handle(EpHandle::Shared(ep), name, registry, entries)
    }

    fn from_handle(
        ep: EpHandle,
        name: &str,
        registry: Option<OrtKernelRegistryHolder>,
        entries: Vec<KernelRegistryEntry>,
    ) -> Self {
        let name_cstr = std::ffi::CString::new(name)
            .unwrap_or_else(|_| std::ffi::CString::new("nxrt_ep").unwrap());
        let has_registry = registry.is_some();
        Self {
            vtable: ort::OrtEp {
                ort_version_supported: ort::ORT_API_VERSION,
                GetName: Some(ep_get_name),
                GetCapability: Some(ep_get_capability),
                Compile: Some(ep_compile),
                ReleaseNodeComputeInfos: Some(ep_release_node_compute_infos),
                GetKernelRegistry: if has_registry {
                    Some(ep_get_kernel_registry)
                } else {
                    None
                },
                GetPreferredDataLayout: None,
                ShouldConvertDataLayoutForOp: None,
                SetDynamicOptions: None,
                OnRunStart: None,
                OnRunEnd: None,
                CreateAllocator: None,
                CreateSyncStreamForDevice: None,
                GetCompiledModelCompatibilityInfo: None,
                ..Default::default()
            },
            ep,
            name_cstr,
            kernel_registry: registry,
            registry_entries: entries,
            operator_exclusions: &[],
            host_accessible: false,
            workspace_execution: None,
            device_initializer_ownership: crate::factory::DeviceInitializerOwnership::None,
            device_initializer_rewrites: false,
            staged_device_partitions: false,
        }
    }
}

// ─── OrtEp callbacks ────────────────────────────────────────────────────────

/// GetName: return the EP name as a C string.
unsafe extern "C" fn ep_get_name(ep: *const ort::OrtEp) -> *const std::ffi::c_char {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ep.is_null() {
            return c"unknown".as_ptr();
        }
        let exported = unsafe { &*(ep.cast::<ExportedEp>()) };
        exported.name_cstr.as_ptr()
    }));
    result.unwrap_or(c"unknown".as_ptr())
}

// ─── OrtEp callbacks ────────────────────────────────────────────────────────

/// GetCapability: read ORT's graph, ask our EP which nodes it supports, report
/// via `OrtEpApi.EpGraphSupportInfo_AddNodesToFuse`.
unsafe extern "C" fn ep_get_capability(
    ep: *mut ort::OrtEp,
    graph: *const ort::OrtGraph,
    support: *mut ort::OrtEpGraphSupportInfo,
) -> *mut ort::OrtStatus {
    GET_CAPABILITY_CALL_COUNT.fetch_add(1, Ordering::Relaxed);
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        ep_get_capability_inner(ep, graph, support)
    }));
    result.unwrap_or_else(|_| fail_status("GetCapability: internal panic"))
}

fn ep_get_capability_inner(
    ep: *mut ort::OrtEp,
    graph: *const ort::OrtGraph,
    support: *mut ort::OrtEpGraphSupportInfo,
) -> *mut ort::OrtStatus {
    if ep.is_null() || graph.is_null() || support.is_null() {
        return invalid_arg_status("GetCapability: null argument");
    }

    let exported = unsafe { &*(ep.cast::<ExportedEp>()) };

    // ORT partitions innermost scopes first. Fusing their leaves would erase
    // source operators before a whole-graph compiler can inspect the owner.
    if exported.ep.with(|ep| ep.nested_graph_policy())
        == nxrt_ep_api::NestedGraphPolicy::PreserveForOwner
    {
        let api = crate::status::host_api();
        if api.is_null() {
            return fail_status(
                "GetCapability: ORT API is unavailable; initialize the plugin factory before querying nested graph policy",
            );
        }
        let Some(get_parent) = (unsafe { (*api).Graph_GetParentNode }) else {
            return fail_status(
                "GetCapability: Graph_GetParentNode is unavailable; use an ORT API supporting explicit nested graph ownership",
            );
        };
        let mut parent = ptr::null();
        let status = unsafe { get_parent(graph, &mut parent) };
        if !status.is_null() {
            return status;
        }
        if !parent.is_null() {
            return ok_status();
        }
    }

    // Read ORT's graph into our IR-compatible structures.
    let reader = match unsafe {
        if exported.device_initializer_ownership != crate::factory::DeviceInitializerOwnership::None
        {
            OutboundGraphReader::from_ort_graph_without_initializer_payloads(graph)
        } else {
            OutboundGraphReader::from_ort_graph(graph)
        }
    } {
        Ok(reader) => reader,
        Err(msg) => {
            return fail_status(&format!("GetCapability: failed to read ORT graph: {msg}"));
        }
    };

    // Build a GraphView and query capabilities using the shared
    // `OrtGraphView::query_capabilities`.
    let ir_graph = reader.to_ir_graph();
    let cache = match nxrt_ir::GraphViewCache::build(ir_graph) {
        Ok(c) => c,
        Err(e) => {
            return fail_status(&format!("GetCapability: failed to build graph cache: {e}"));
        }
    };
    let view = nxrt_ir::GraphView::new(ir_graph, &cache);
    let owns_initializers = exported.device_initializer_ownership
        != crate::factory::DeviceInitializerOwnership::None
        && !reader.constant_initializer_names().is_empty();
    let strict_initializers = if owns_initializers && !exported.staged_device_partitions {
        let Some(initializers) = reader.ownable_partition_initializers() else {
            return ok_status();
        };
        initializers
    } else {
        Vec::new()
    };

    // Is this a non-CPU (GPU) EP? Two capability-time gates below are specific to
    // the GPU plugin and must not disturb the CPU plugin, whose paths already
    // work. Determined from the EP's own device type.
    let is_gpu_ep = exported
        .ep
        .with(|ep| ep.device_type() != nxrt_ir::DeviceType::Cpu);

    // Claim-time routability gate (B2), GPU-only: the plugin's *multi-node*
    // fused-subgraph compile path (`build_subgraph_routing`) can only thread a
    // node input that is a graph input or a
    // prior node's output. A node that consumes a weight *initializer* (a value
    // with no producer that ORT did not surface as a graph input) is therefore
    // un-routable inside a multi-node subgraph. Declining such nodes *here* — at
    // capability time, before convex partitioning — lets ORT partition around
    // them instead of discovering the problem at Compile time, when ORT has
    // already committed the partition and can only surface a hard
    // session-creation failure (the CUDA decoder load regression).
    //
    // This gate is GPU-only. ORT exposes initializers in a single-node
    // compiled partition's input boundary, so the CPU plugin (for example a
    // lone MatMul with initializer weights) must keep claiming such nodes.
    // Applying the capability-time whole-graph gate there would wrongly
    // decline them with CPU fallback disabled.
    // Claim-time *routing preference* gate: removed, permanently.
    //
    // An earlier design asked the EP, per node, whether it *wanted* a node it
    // could already run, and left the losing shape/dtype ranges to the host
    // runtime's own kernel. That is withdrawn as an architectural rule:
    // selecting this EP is a request for this EP, so a range where it is
    // slower than the host is a kernel to optimize, not a node to give away.
    // The `ClaimPreference` type, the `claim_preference`/`claim_preference_node`
    // trait methods and the `host_fallback_available` plumbing that switched
    // the gate off under `session.disable_cpu_ep_fallback=1` are all deleted,
    // so the deferral cannot be reintroduced by overriding a default — there is
    // nothing left to override.
    let mut graph_kernel_nodes = std::collections::HashSet::new();
    let exclusions = exported.operator_exclusions;
    // A closed rewrite can own source operators that are not independently
    // executable. Restrict this admission to the declared host-accessible ABI;
    // the existing device-placement and partial-GPU gates stay intact.
    let rewritten = if exported.host_accessible {
        match exported.ep.with(|ep| {
            crate::compile_optimizer::rewritten_whole_graph_claim(
                ir_graph,
                reader.initializer_metadata(),
                reader.constant_initializer_names(),
                ep,
                &exported.registry_entries,
                exclusions,
            )
        }) {
            Ok(claim) => claim,
            Err(reason) => {
                return fail_status(&format!(
                    "GetCapability: whole-graph rewrite planning failed: {reason}"
                ));
            }
        }
    } else {
        let claim = unsafe {
            plan_device_initializer_rewrite(exported, &reader, graph, &strict_initializers)
        }
        .and_then(|rewrite| {
            if rewrite.is_some() {
                crate::compile_optimizer::whole_graph_claim(ir_graph)
            } else {
                Ok(None)
            }
        });
        match claim {
            Ok(claim) => claim,
            Err(reason) => {
                return fail_status(&format!(
                    "GetCapability: Device initializer rewrite: {reason}"
                ));
            }
        }
    };
    let mut rewritten_nodes: std::collections::HashSet<_> = rewritten
        .as_ref()
        .into_iter()
        .flat_map(|claim| claim.node_ids.iter().copied())
        .collect();
    let claims = if let Some(claim) = rewritten {
        Ok(vec![claim])
    } else {
        let rewritten_regions = if exported.host_accessible {
            match exported.ep.with(|ep| {
                crate::compile_optimizer::rewritten_region_claims(
                    ir_graph,
                    reader.initializer_metadata(),
                    ep,
                    &exported.registry_entries,
                    exclusions,
                )
            }) {
                Ok(claims) => claims,
                Err(reason) => {
                    return fail_status(&format!(
                        "GetCapability: closed-region rewrite planning failed: {reason}"
                    ));
                }
            }
        } else {
            Vec::new()
        };
        rewritten_nodes.extend(
            rewritten_regions
                .iter()
                .flat_map(|claim| claim.node_ids.iter().copied()),
        );
        let ordinary_claims = exported.ep.with(|ep| {
            query_plugin_capabilities(
                &view,
                ep,
                &exported.registry_entries,
                exclusions,
                |node, graph_kernel| {
                    let ir_node = view.node(node);
                    if rewritten_nodes.contains(&ir_node.id()) {
                        return false;
                    }
                    if exceeded_ort_schema_max(
                        ir_node,
                        ir_graph.effective_opset(ir_node).unwrap_or(0),
                    )
                    .is_some()
                    {
                        return false;
                    }
                    if graph_kernel {
                        if owns_initializers
                            || ep.executor_kernel_scope(ir_node)
                                == nxrt_ep_api::executor_artifacts::ExecutorKernelScope::Required
                        {
                            return false;
                        }
                        graph_kernel_nodes.insert(ir_node.id());
                        return true;
                    }
                    if is_gpu_ep && !owns_initializers && !node_inputs_all_routable(&view, node) {
                        return false;
                    }
                    if is_gpu_ep {
                        let input_shapes: Vec<Vec<Option<usize>>> = view
                            .node_inputs(node)
                            .iter()
                            .map(|input| {
                                input
                                    .map(|value| {
                                        view.value(value)
                                            .shape()
                                            .iter()
                                            .map(|dimension| dimension.as_static())
                                            .collect()
                                    })
                                    .unwrap_or_default()
                            })
                            .collect();
                        let strategy = crate::compute::ShapeInference::for_graph_node(
                            ir_node,
                            ir_graph,
                            Some(reader.initializer_metadata()),
                            &input_shapes,
                            ir_node.outputs().len(),
                        );
                        if shape_inference_reads_runtime_values(&strategy, ir_node) {
                            return false;
                        }
                    }
                    true
                },
            )
        });
        ordinary_claims.map(|mut claims| {
            claims.extend(rewritten_regions);
            claims
        })
    };

    let claims = match claims {
        Ok(claims) => claims,
        Err(error) => {
            return fail_status(&format!("GetCapability: whole-graph claim failed: {error}"));
        }
    };

    if claims.is_empty() {
        return ok_status();
    }

    // Fail-closed filter: remove any claim containing a node whose shape
    // inference returns `Declined`. This prevents over-claiming ops we cannot
    // correctly execute (e.g. NonZero with data-dependent output shape).
    let claims: Vec<_> = claims
        .into_iter()
        .filter(|claim| {
            claim.node_ids.iter().all(|&nid| {
                if rewritten_nodes.contains(&nid) || graph_kernel_nodes.contains(&nid) {
                    return true;
                }
                let node = ir_graph.nodes().get(nid);
                if node.is_none() {
                    return false;
                }
                let node = node.unwrap();
                let input_shapes: Vec<Vec<Option<usize>>> = node
                    .inputs()
                    .iter()
                    .map(|input| {
                        input
                            .and_then(|vid| ir_graph.values().get(vid))
                            .map(|v| v.shape().iter().map(|d| d.as_static()).collect())
                            .unwrap_or_default()
                    })
                    .collect();
                let num_outputs = node.outputs().len();
                let si = crate::compute::ShapeInference::for_graph_node(
                    node,
                    ir_graph,
                    Some(reader.initializer_metadata()),
                    &input_shapes,
                    num_outputs,
                );
                !matches!(si, crate::compute::ShapeInference::Declined { .. })
            })
        })
        .collect();

    if claims.is_empty() {
        return ok_status();
    }

    // Fail-closed dtype filter: remove any claim containing a node whose
    // input/output element types are not in the registry's supported_dtypes
    // for that op. This ensures the claim predicate and the advertised type
    // constraints agree by construction — both are sourced from the same
    // `KernelRegistryEntry` data.
    //
    // Additionally, decline any node with an Undefined output dtype — we
    // cannot produce a tensor if we don't know its element type. This is
    // independent of the registry filter: even when no registry entries
    // exist, we refuse to claim nodes whose output types are unknown.
    // Absent optional slots have no SSA value and are skipped.
    let claims: Vec<_> = claims
        .into_iter()
        .filter(|claim| {
            claim.node_ids.iter().all(|&nid| {
                if rewritten_nodes.contains(&nid) {
                    return true;
                }
                let Some(node) = ir_graph.nodes().get(nid) else {
                    return false;
                };
                // Fail-closed: every output must have a resolved, producible dtype
                // UNLESS it is an intentionally absent optional output slot.
                for vid in node.output_values() {
                    let Some(value) = ir_graph.values().get(vid) else {
                        return false;
                    };
                    if value.dtype() == DataType::Undefined {
                        return false;
                    }
                }
                // A graph compiler proves the complete boundary/body contract;
                // it need not advertise a separate leaf factory for its owner.
                graph_kernel_nodes.contains(&nid)
                    || node_passes_dtype_filter(node, ir_graph, &exported.registry_entries)
            })
        })
        .collect();

    if claims.is_empty() {
        return ok_status();
    }

    let claims = if exported.host_accessible && !rewritten_nodes.is_empty() && claims.len() > 1 {
        exported.ep.with(|ep| {
            crate::compile_optimizer::coalesce_validated_claims(
                &view,
                claims,
                reader.initializer_metadata(),
                ep,
                &exported.registry_entries,
                exclusions,
            )
        })
    } else {
        claims
    };
    if owns_initializers
        && !exported.staged_device_partitions
        && (claims.len() != 1 || claims[0].node_ids.len() != ir_graph.nodes().len())
    {
        return ok_status();
    }
    let initializer_fusion = ort::OrtNodeFusionOptions {
        ort_version_supported: ort::ORT_API_VERSION,
        drop_constant_initializers: true,
    };

    // Stock ORT partial-GPU-claim gate (default OFF) — see #982.
    // The governed Native staged profile supplies already-staged Device inputs.
    //
    // Executing an interspersed CPU/GPU partition (some claimed nodes on this
    // GPU EP, the rest on CPU, with tensors crossing the boundary) currently
    // deadlocks in a synchronous CUDA memcpy (#982). A hang is strictly worse
    // for a user than main's silent all-CPU fallback, so a non-CPU EP does not
    // form such a partition by default: unless a partial-claim env flag is set,
    // it keeps its claims only when they cover the ENTIRE graph — a pure
    // all-GPU graph (e.g. the smoke test) has no CPU boundary and runs fine.
    // Otherwise it declines everything and ORT runs the whole graph on CPU,
    // exactly like main. Setting the flag restores per-node claiming so #982 can
    // be reproduced and worked on. The gate is GPU-specific (`device_type !=
    // Cpu`) so the CPU plugin — whose partial claiming works — is unaffected.
    //
    // NOTE: on a real decoder the nodes this EP *can* claim are default-domain
    // elementwise ops (Add/Mul/Sigmoid) that consume only activations; the
    // `com.microsoft` weight-consuming ops are already declined at claim time by
    // the routability/GQA gates. So the hang is triggered by any interspersed
    // partition, not specifically by `com.microsoft` nodes — which is why the
    // gate is expressed as "whole-graph-or-nothing for GPU EPs" rather than
    // "don't advertise com.microsoft".
    if is_gpu_ep && !exported.staged_device_partitions && !partial_gpu_claim_enabled() {
        let total_nodes = view.nodes().count();
        // Convex claims are disjoint, so summing lengths counts each claimed
        // node once.
        let claimed_nodes: usize = claims.iter().map(|c| c.node_ids.len()).sum();
        if claimed_nodes != total_nodes {
            return ok_status();
        }
    }

    // Report claims to ORT via EpGraphSupportInfo_AddNodesToFuse.
    let api = crate::status::host_api();
    if api.is_null() {
        return fail_status("GetCapability: host ORT API not available");
    }

    let ep_api = unsafe {
        match (*api).GetEpApi {
            Some(get_ep_api) => get_ep_api(),
            None => return fail_status("GetCapability: host has no OrtEpApi"),
        }
    };
    if ep_api.is_null() {
        return fail_status("GetCapability: OrtEpApi is null");
    }

    let add_nodes = unsafe {
        match (*ep_api).EpGraphSupportInfo_AddNodesToFuse {
            Some(f) => f,
            None => {
                return fail_status(
                    "GetCapability: OrtEpApi.EpGraphSupportInfo_AddNodesToFuse is null",
                );
            }
        }
    };

    // Map our NodeId claims back to ORT node pointers.
    for claim in &claims {
        let owns_claim_initializers = if exported.staged_device_partitions && owns_initializers {
            match reader.staged_claim_initializer_ownership(claim) {
                Some(owned) => owned,
                None => continue,
            }
        } else {
            owns_initializers
        };
        let ort_node_ptrs: Vec<*const ort::OrtNode> = claim
            .node_ids
            .iter()
            .map(|id| reader.node_id_to_ort_ptr(*id))
            .collect();

        if ort_node_ptrs.is_empty() {
            continue;
        }

        // SAFETY: add_nodes is a function pointer from ORT's EpApi, the support
        // pointer is valid, and node pointers are from the same graph.
        let status = unsafe {
            add_nodes(
                support,
                ort_node_ptrs.as_ptr(),
                ort_node_ptrs.len(),
                if owns_claim_initializers {
                    &initializer_fusion
                } else {
                    ptr::null()
                },
            )
        };

        if !status.is_null() {
            return status;
        }
    }

    ok_status()
}

/// SAFETY: `graph` is the live callback projection used to construct `reader`.
unsafe fn plan_device_initializer_rewrite(
    exported: &ExportedEp,
    reader: &OutboundGraphReader,
    graph: *const ort::OrtGraph,
    owned: &[nxrt_ir::ValueId],
) -> Result<Option<crate::compile_optimizer::DeviceRewrite>, String> {
    if !exported.device_initializer_rewrites
        || exported.host_accessible
        || exported.staged_device_partitions
        || owned.is_empty()
    {
        return Ok(None);
    }
    let metadata = unsafe { reader.device_rewrite_metadata(graph) }?;
    exported.ep.with(|provider| {
        crate::compile_optimizer::device_initializer_rewrite(
            reader.to_ir_graph(),
            &metadata,
            owned,
            provider,
            &exported.registry_entries,
            exported.operator_exclusions,
        )
    })
}

// The shared kernel registry can execute OneHot-28, but that schema is
// standalone-only. Apply the same ceiling to ORT descriptors and callbacks.
fn ort_schema_max_version(op_type: &str, domain: &str) -> Option<u64> {
    (op_type == "OneHot" && nxrt_ir::is_default_domain(domain))
        .then_some(nxrt_ep_api::one_hot::BF16_SINCE_VERSION - 1)
}

pub(super) fn exceeded_ort_schema_max(node: &nxrt_ir::Node, opset: u64) -> Option<u64> {
    ort_schema_max_version(&node.op_type, node.domain()).filter(|&max| opset > max)
}

fn ort_descriptor_end_version(entry: &KernelRegistryEntry) -> i32 {
    ort_schema_max_version(entry.op_type, entry.domain).map_or(entry.end_version, |max| {
        // CPU's v9 descriptor is otherwise open-ended. Once made finite, it
        // must not overlap v11 or ORT rejects the duplicate type constraints.
        let max = if entry.since_version == 9 { 10 } else { max };
        let max = i32::try_from(max).expect("ORT schema ceiling must fit the i32 version ABI");
        entry.end_version.min(max)
    })
}

fn is_standard_bitshift(node: &nxrt_ir::Node) -> bool {
    node.op_type == "BitShift" && nxrt_ir::normalize_domain(node.domain()).is_empty()
}

pub(crate) fn query_plugin_capabilities(
    view: &nxrt_ir::GraphView<'_>,
    ep: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
    mut node_admissible: impl FnMut(NodeIndex, bool) -> bool,
) -> nxrt_ep_api::Result<Vec<nxrt_ep_api::abi::SubgraphClaim>> {
    nxrt_ep_api::abi::OrtGraphView::new(view).query_capabilities_filtered(
        ep,
        |index, graph_kernel| {
            let node = view.node(index);
            // Exclude before partitioning so an unsupported node cannot take
            // supported neighbors out with it in the later registry filter.
            !excludes_schema_revision(exclusions, node)
                && plugin_bitshift_is_admissible(node, view.graph(), entries)
                && node_admissible(index, graph_kernel)
        },
    )
}

// Use the advertised dtype contract before grouping and again before native
// factory lookup. A schema cutoff would also exclude unsigned BitShift-28.
pub(super) fn plugin_bitshift_is_admissible(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    entries: &[KernelRegistryEntry],
) -> bool {
    !is_standard_bitshift(node) || node_passes_dtype_filter(node, graph, entries)
}

/// Check whether a node's input/output element types are all supported by the
/// corresponding registry entry. Returns `true` if the node should be claimed.
///
/// Fail-closed: returns `false` if the op has no registry entry, or if any
/// value has `DataType::Undefined`.
pub(crate) fn node_passes_dtype_filter(
    node: &nxrt_ir::Node,
    ir_graph: &nxrt_ir::Graph,
    entries: &[KernelRegistryEntry],
) -> bool {
    if entries.is_empty() {
        return true;
    }
    let domain = if is_standard_bitshift(node) {
        ""
    } else {
        node.domain()
    };
    let matching = entries
        .iter()
        .filter(|entry| entry.op_type == node.op_type && entry.domain == domain)
        .collect::<Vec<_>>();
    let entry = match node.version.and_then(|version| i32::try_from(version).ok()) {
        Some(version) if version > 0 => matching
            .into_iter()
            .filter(|entry| entry.since_version <= version && version <= entry.end_version)
            .max_by_key(|entry| entry.since_version),
        _ if matching.len() == 1 => matching.into_iter().next(),
        _ => None,
    };
    let Some(entry) = entry else {
        return false;
    };
    if node.is_default_domain() && node.op_type == "BitCast" {
        use nxrt_ir::opset26::{bit_cast_target, validate_bit_cast};
        let input = node
            .inputs()
            .first()
            .copied()
            .flatten()
            .and_then(|id| ir_graph.values().get(id));
        let output = node
            .outputs()
            .first()
            .copied()
            .flatten()
            .and_then(|id| ir_graph.values().get(id));
        if !matches!(
            (input, output, bit_cast_target(node)),
            (Some(x), Some(y), Ok(to)) if y.dtype() == to && validate_bit_cast(x.dtype(), to).is_ok()
        ) {
            return false;
        }
    }
    // The slot sets describe which types the op can use; the attribute selects
    // the one dtype this particular node produces.
    if node.is_default_domain() && node.op_type == "DequantizePacked" {
        let Ok(metadata) = nxrt_ir::dequantize_packed::Metadata::from_node(node) else {
            return false;
        };
        let output = node.outputs().first().copied().flatten();
        if output
            .and_then(|id| ir_graph.values().get(id))
            .map(|value| value.dtype())
            != Some(metadata.dtype())
        {
            return false;
        }
    }
    for (slot, input) in node.inputs().iter().enumerate() {
        let Some(vid) = input else { continue };
        let Some(value) = ir_graph.values().get(*vid) else {
            continue;
        };
        if value.dtype() == DataType::Undefined {
            return false;
        }
        // A per-slot constraint replaces the union for that position; without
        // it a mixed-dtype op is claimed for combinations its kernel rejects,
        // which turns a decline into a run-time failure.
        let allowed = entry
            .input_dtype_constraints
            .iter()
            .find(|(index, _)| *index == slot)
            .map_or(entry.supported_dtypes, |(_, dtypes)| *dtypes);
        if !allowed.contains(&value.dtype()) {
            return false;
        }
    }
    for (slot, &vid) in node.outputs().iter().enumerate() {
        let Some(vid) = vid else { continue };
        let Some(value) = ir_graph.values().get(vid) else {
            continue;
        };
        if value.dtype() == DataType::Undefined {
            return false;
        }
        let allowed = entry
            .output_dtype_constraints
            .iter()
            .find(|(index, _)| *index == slot)
            .map_or(entry.supported_dtypes, |(_, dtypes)| *dtypes);
        if !allowed.contains(&value.dtype()) {
            return false;
        }
    }
    true
}

pub(super) fn shape_inference_reads_runtime_values(
    strategy: &crate::compute::ShapeInference,
    node: &nxrt_ir::Node,
) -> bool {
    use crate::compute::ShapeInference;

    match strategy {
        ShapeInference::NativeRegistry { shape_operands, .. } => !shape_operands.is_empty(),
        ShapeInference::SharedNative { node, .. } if node.op_type == "DFT" => {
            node.inputs().get(1).is_some_and(Option::is_some)
                || node.inputs().get(2).is_some_and(Option::is_some)
        }
        ShapeInference::ReductionFromInput { .. } | ShapeInference::SqueezeFromInput => {
            node.inputs().get(1).is_some_and(Option::is_some)
        }
        ShapeInference::SharedNative { .. }
        | ShapeInference::ReshapeData { .. }
        | ShapeInference::SliceData
        | ShapeInference::ConstantOfShape
        | ShapeInference::Expand
        | ShapeInference::Tile
        | ShapeInference::Window
        | ShapeInference::Compress { .. } => true,
        ShapeInference::Dft { .. } => {
            node.inputs().get(1).is_some_and(Option::is_some)
                || node.inputs().get(2).is_some_and(Option::is_some)
        }
        _ => false,
    }
}

/// Preserve each output's own type. An omitted operand has no SSA value, so
/// only a declared or inferred type fact for that exact schema/slot can type its scratch.
fn compiled_output_dtypes(
    node: &nxrt_ir::Node,
    graph: &nxrt_ir::Graph,
    requires_scratch: bool,
    absent_dtype: impl Fn(usize) -> Option<DataType>,
) -> Result<Vec<DataType>, String> {
    node.outputs().iter().enumerate().map(|(slot, value)| {
        if let Some(value) = value {
            return Ok(graph.value(*value).dtype());
        }
        let dtype = absent_dtype(slot).unwrap_or(DataType::Undefined);
        if !requires_scratch || dtype != DataType::Undefined {
            return Ok(dtype);
        }
        Err(format!(
            "node #{} ('{}::{}') absent output slot {slot} has no resolved element type; expose this slot's ORT type information or add a schema inference rule before compiling scratch storage",
            node.id().0, node.domain(), node.op_type,
        ))
    }).collect()
}

/// ORT's exact slot declaration wins; otherwise use a resolved schema fact.
/// Neither an unknown rule nor an unresolved tensor type can type scratch.
fn resolve_absent_output_dtype(
    slot: usize,
    declared: Option<DataType>,
    inferred: Option<&[Option<DataType>]>,
) -> Option<DataType> {
    declared
        .filter(|&dtype| dtype != DataType::Undefined)
        .or_else(|| {
            inferred
                .and_then(|dtypes| dtypes.get(slot))
                .copied()
                .flatten()
        })
        .filter(|&dtype| dtype != DataType::Undefined)
}

/// Compile: for each claimed subgraph, create kernels and wrap them as
/// `OrtNodeComputeInfo` callbacks.
unsafe extern "C" fn ep_compile(
    ep: *mut ort::OrtEp,
    graphs: *mut *const ort::OrtGraph,
    _fused_nodes: *mut *const ort::OrtNode,
    count: usize,
    out_infos: *mut *mut ort::OrtNodeComputeInfo,
    _out_ep_context_nodes: *mut *mut ort::OrtNode,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        ep_compile_inner(ep, graphs, count, out_infos)
    }));
    result.unwrap_or_else(|_| fail_status("Compile: internal panic"))
}

fn ep_compile_inner(
    ep: *mut ort::OrtEp,
    graphs: *mut *const ort::OrtGraph,
    count: usize,
    out_infos: *mut *mut ort::OrtNodeComputeInfo,
) -> *mut ort::OrtStatus {
    if ep.is_null() || out_infos.is_null() || count == 0 {
        return invalid_arg_status("Compile: null argument or zero count");
    }
    // Null-check graphs pointer (H2: would segfault otherwise).
    if graphs.is_null() {
        return invalid_arg_status("Compile: graphs pointer is null");
    }

    let exported = unsafe { &*(ep.cast::<ExportedEp>()) };

    // Capture the device staging context once (#982). `Some` only for a device
    // EP: it lets each subgraph's `Compute` upload host-resident boundary inputs
    // into device scratch on an interspersed CPU→device partition. A CPU EP
    // returns `None` and its subgraphs run with inputs verbatim, unchanged.
    let device_staging: Option<(
        Arc<dyn nxrt_ep_api::HostToDeviceCopier>,
        String,
        ort::OrtMemoryInfoDeviceType,
        u32,
    )> = exported.ep.with(|ep| {
        ep.host_to_device_copier().map(|copier| {
            let mem_dev_type = match ep.device_type() {
                DeviceType::Cpu => ort::OrtMemoryInfoDeviceType_CPU,
                DeviceType::Qnn => ort::OrtMemoryInfoDeviceType_NPU,
                _ => ort::OrtMemoryInfoDeviceType_GPU,
            };
            (
                copier,
                ep.name().to_string(),
                mem_dev_type,
                ep.memory_vendor_id(),
            )
        })
    });

    for i in 0..count {
        let graph_ptr = unsafe { *graphs.add(i) };
        if graph_ptr.is_null() {
            // Write a null info for this slot and continue.
            unsafe { *out_infos.add(i) = ptr::null_mut() };
            continue;
        }

        let reader = match unsafe {
            if exported.device_initializer_ownership
                != crate::factory::DeviceInitializerOwnership::None
            {
                OutboundGraphReader::from_ort_graph_without_initializer_payloads(graph_ptr)
            } else {
                OutboundGraphReader::from_ort_graph(graph_ptr)
            }
        } {
            Ok(r) => r,
            Err(msg) => {
                // NEW-2 fix: free already-written out_infos[0..i] and null them
                // so that a subsequent ReleaseNodeComputeInfos (if ORT calls it)
                // is a safe no-op. This is safe under both "ORT frees on failure"
                // (all slots are null → no double-free) and "ORT does not free"
                // (we freed → no leak). Header lines 2179/2203–2207 do not
                // specify the failure-path contract.
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!("Compile: failed to read subgraph {i}: {msg}"));
            }
        };

        let source = reader.to_ir_graph();
        let owned_initializers = if exported.device_initializer_ownership
            != crate::factory::DeviceInitializerOwnership::None
            && !reader.constant_initializer_names().is_empty()
        {
            let Some(initializers) = reader
                .ownable_partition_initializers()
                .filter(|_| count == 1 || exported.staged_device_partitions)
            else {
                cleanup_partial_infos(out_infos, i);
                return fail_status(
                    "Compile: Device initializer ownership requires a closed partition without nested graphs and with immutable numeric host initializers; use a compatible Device profile for mixed graphs",
                );
            };
            initializers
        } else {
            Vec::new()
        };
        let owns_initializers = !owned_initializers.is_empty();
        // Keep ORT schema admission identical to the ordinary compilation path.
        let partition_allowed = source.nodes().values().all(|node| {
            !excludes_schema_revision(exported.operator_exclusions, node)
                && exceeded_ort_schema_max(node, source.effective_opset(node).unwrap_or(0))
                    .is_none()
        });
        if partition_allowed && !owns_initializers {
            let prepared = exported.ep.with(|ep| {
                let graph = crate::initializer_metadata::seed_metadata(
                    source,
                    reader.initializer_metadata(),
                );
                ep.compile_claimed_partition(graph.as_ref())
            });
            match prepared {
                Ok(Some(mut kernel)) => {
                    let output_shapes = source
                        .outputs()
                        .iter()
                        .map(|id| {
                            source
                                .value(*id)
                                .tensor_shape()
                                .and_then(|shape| nxrt_ir::as_static_shape(shape))
                        })
                        .collect::<Option<Vec<_>>>();
                    let constant_input_slots: Vec<bool> = source
                        .inputs()
                        .iter()
                        .map(|&id| {
                            source.value(id).name.as_deref().is_some_and(|name| {
                                reader.constant_initializer_names().contains(name)
                            })
                        })
                        .collect();
                    // Whole-partition kernels have the same immutable input contract
                    // as individual kernels, in original graph boundary order.
                    kernel.set_constant_inputs(&constant_input_slots);
                    let mut info =
                        exported.wrap_compiled_kernels(vec![crate::compute::CompiledKernelEntry {
                            kernel,
                            num_inputs: source.inputs().len(),
                            num_outputs: source.outputs().len(),
                            output_dtypes: source
                                .outputs()
                                .iter()
                                .map(|id| source.value(*id).dtype())
                                .collect(),
                            absent_output_slots: Default::default(),
                            shape_inference: output_shapes.map_or(
                                crate::compute::ShapeInference::PartitionMetadata,
                                crate::compute::ShapeInference::StaticOutputs,
                            ),
                            input_slots: (0..source.inputs().len()).map(Some).collect(),
                        }]);
                    info.set_constant_input_slots(constant_input_slots);
                    if let Some((ref copier, ref alloc_name, mem_dev_type, vendor_id)) =
                        device_staging
                    {
                        info.set_device_staging(
                            Arc::clone(copier),
                            alloc_name,
                            mem_dev_type,
                            vendor_id,
                        );
                    }
                    COMPILED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    COMPILED_GRAPH_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    // SAFETY: the caller owns one writable output slot per partition.
                    unsafe {
                        *out_infos.add(i) =
                            Box::into_raw(Box::new(info)).cast::<ort::OrtNodeComputeInfo>()
                    };
                    continue;
                }
                Ok(None) => {}
                Err(error) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!("Compile: claimed partition {i}: {error}"));
                }
            }
        }

        let device_rewrite = if owns_initializers {
            match unsafe {
                plan_device_initializer_rewrite(exported, &reader, graph_ptr, &owned_initializers)
            } {
                Ok(rewrite) => rewrite,
                Err(reason) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: subgraph {i} Device initializer rewrite: {reason}"
                    ));
                }
            }
        } else {
            None
        };
        let (device_rewrite_graph, device_graph_kernels) = device_rewrite
            .map(|rewrite| (Some(rewrite.graph), rewrite.graph_kernels))
            .unwrap_or_default();
        let optimized = if owns_initializers {
            Ok(device_rewrite_graph
                .map_or(std::borrow::Cow::Borrowed(source), std::borrow::Cow::Owned))
        } else {
            exported.ep.with(|ep| {
                crate::compile_optimizer::optimize(
                    source,
                    reader.initializer_metadata(),
                    ep,
                    &exported.registry_entries,
                    exported.operator_exclusions,
                )
            })
        };
        let optimized = match optimized {
            Ok(graph) => graph,
            Err(reason) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} EP optimization failed: {reason}"
                ));
            }
        };
        let ir_graph = optimized.as_ref();
        let weight_plan = match if owns_initializers {
            Ok(None)
        } else {
            crate::weights::WeightPlan::new(source, ir_graph).map(Some)
        } {
            Ok(plan) => plan,
            Err(reason) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} fusion weight plan: {reason}"
                ));
            }
        };
        let cache = match nxrt_ir::GraphViewCache::build(ir_graph) {
            Ok(c) => c,
            Err(e) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: failed to build graph cache for subgraph {i}: {e}"
                ));
            }
        };
        let view = nxrt_ir::GraphView::new(ir_graph, &cache);

        if let Some(node) = view
            .nodes()
            .map(|index| view.node(index))
            .find(|node| excludes_schema_revision(exported.operator_exclusions, node))
        {
            cleanup_partial_infos(out_infos, i);
            return fail_status(&format!(
                "Compile: the ORT plugin cannot run {}::{} node '{}' at schema revision {:?}; use standalone nxrt or a plugin supporting that revision",
                nxrt_ir::normalize_domain(node.domain()),
                node.op_type,
                node.name,
                node.version,
            ));
        }

        let graph_claims = if owns_initializers {
            None
        } else {
            match exported
                .ep
                .with(|ep| nxrt_ep_api::GraphKernelClaims::query(ep, ir_graph))
            {
                Ok(claims) => Some(claims),
                Err(error) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: graph claim validation failed for subgraph {i}: {error}"
                    ));
                }
            }
        };
        let captures = ir_graph.captured_inputs_by_node();
        // Collect kernels for all nodes in the subgraph.
        let mut entries: Vec<crate::compute::CompiledKernelEntry> = Vec::new();
        for node_idx in view.nodes() {
            let node = view.node(node_idx);
            if !plugin_bitshift_is_admissible(node, ir_graph, &exported.registry_entries) {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: node '{}' (BitShift) does not match the ORT plugin's unsigned integer \
                     dtype contract; use unsigned inputs and output, or run signed BitShift in standalone nxrt",
                    node.name
                ));
            }
            let graph_kernel = device_graph_kernels.contains(&node.id())
                || graph_claims
                    .as_ref()
                    .is_some_and(|claims| claims.contains(node.id()));
            let kernel_inputs = if graph_kernel {
                node.inputs_with_captures(captures.get(&node.id()).into_iter().flatten().copied())
            } else {
                node.inputs().to_vec()
            };

            // Preserve rank: map each dim to Option<usize> so symbolic dims
            // become None rather than being dropped (which would destroy rank).
            let shapes_opt: Vec<Vec<Option<usize>>> = kernel_inputs
                .iter()
                .map(|input| {
                    input
                        .map(|v| {
                            ir_graph
                                .value(v)
                                .shape()
                                .iter()
                                .map(|d| d.as_static())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect();

            // INVARIANT: The `get_kernel` trait takes `&[Vec<usize>]` — it cannot
            // express "unknown dimension" at the type level. We use the sentinel
            // value `DIM_UNKNOWN` (0) to represent symbolic/dynamic dims.
            //
            // This is safe because:
            //   (a) Valid static dims for non-empty tensors are always ≥ 1.
            //   (b) Kernels receive actual runtime shapes from OrtKernelContext
            //       and MUST NOT pre-allocate buffers based on compile-time shapes.
            //   (c) The `shapes_opt` vector (with full `Option<usize>` fidelity)
            //       is passed separately to `ShapeInference::for_node` below.
            //
            // If the trait is ever extended to accept optional dims, remove this.
            const DIM_UNKNOWN: usize = 0;
            let shapes: Vec<Vec<usize>> = shapes_opt
                .iter()
                .map(|s| s.iter().map(|d| d.unwrap_or(DIM_UNKNOWN)).collect())
                .collect();

            let opset = ir_graph.effective_opset(node).unwrap_or(0);

            if let Some(max) = exceeded_ort_schema_max(node, opset) {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i}, node #{}: {}-{opset} is available only in standalone nxrt; use standalone nxrt or a model using a schema through opset {max}",
                    node.id().0,
                    node.op_type
                ));
            }

            let compiled = exported.ep.with(|ep| {
                if graph_kernel {
                    if ep.executor_kernel_scope(node) == nxrt_ep_api::executor_artifacts::ExecutorKernelScope::Required {
                        return Err(nxrt_ep_api::EpError::KernelFailed(format!("graph node #{} requires a native executor namespace; it cannot compile in an unscoped ORT callback", node.id().0)));
                    }
                    ep.get_graph_kernel(nxrt_ep_api::GraphKernelRequest { initializer_resolver: None, execution_resources: None,
                        scope: nxrt_ep_api::GraphKernelScope::Unscoped,
                        graph: ir_graph, node, inputs: &kernel_inputs,
                    }, &shapes, opset)
                } else { ep.get_kernel(node, &shapes, opset) }
            });
            match compiled {
                Ok(mut kernel) => {
                    // Tell the kernel which of its inputs are session-lifetime
                    // constants. Without this every kernel sees all inputs as
                    // runtime tensors and re-does its one-time weight work on
                    // every `Run`: `MatMulNBits` repacks (or, worse, declines
                    // the MLAS SQNBit path, which is gated on the same flag)
                    // and `QLinearMatMul` re-packs B, turning a load-time cost
                    // into a per-token cost.
                    let constant_inputs = constant_input_flags(
                        ir_graph,
                        &kernel_inputs,
                        reader.constant_initializer_names(),
                    );
                    let constant_inputs = constant_inputs
                        .into_iter()
                        .zip(&kernel_inputs)
                        .map(|(constant, input)| {
                            constant
                                || input.is_some_and(|value| {
                                    weight_plan
                                        .as_ref()
                                        .is_some_and(|plan| plan.slots.contains_key(&value))
                                })
                        })
                        .collect::<Vec<_>>();
                    CONSTANT_WEIGHT_INPUTS.fetch_add(
                        constant_inputs.iter().filter(|c| **c).count(),
                        Ordering::Relaxed,
                    );
                    kernel.set_constant_inputs(&constant_inputs);
                    let num_inputs = kernel_inputs.len();
                    let num_outputs = view.node_outputs(node_idx).len();

                    // Prefer ORT's declared output dtype. ORT omits type metadata
                    // for some absent optional slots, so only those slots fall
                    // back to the shared schema/type-inference registry.
                    let node_output_vals = view.node_outputs(node_idx);
                    let require_known_absent_output_dtype = !kernel.has_kernel_sized_outputs();
                    let needs_inferred_output_dtype = require_known_absent_output_dtype
                        && node.outputs().iter().enumerate().any(|(slot, output)| {
                            output.is_none()
                                && reader
                                    .absent_output_dtype(node, slot)
                                    .is_none_or(|dtype| dtype == DataType::Undefined)
                        });
                    let inferred_output_dtypes = if needs_inferred_output_dtype {
                        match crate::shared_shapes::infer_node_output_dtypes(ir_graph, node) {
                            Ok(dtypes) => Some(dtypes),
                            Err(error) => {
                                cleanup_partial_infos(out_infos, i);
                                return fail_status(&format!(
                                    "Compile: failed to infer absent output types for {} node '{}': {error}",
                                    node.op_type, node.name
                                ));
                            }
                        }
                    } else {
                        None
                    };
                    let output_dtypes = match compiled_output_dtypes(
                        node,
                        ir_graph,
                        require_known_absent_output_dtype,
                        |slot| {
                            resolve_absent_output_dtype(
                                slot,
                                reader.absent_output_dtype(node, slot),
                                inferred_output_dtypes.as_deref(),
                            )
                        },
                    ) {
                        Ok(dtypes) => dtypes,
                        Err(reason) => {
                            cleanup_partial_infos(out_infos, i);
                            return fail_status(&format!("Compile: {reason}"));
                        }
                    };
                    let absent_output_slots: std::collections::HashSet<usize> = node_output_vals
                        .iter()
                        .enumerate()
                        .filter(|(_, slot)| slot.is_none())
                        .map(|(slot, _)| slot)
                        .collect();

                    // Determine shape inference strategy using full node
                    // attributes (wired to Deckard's 22 rules).
                    let shape_inference = if graph_kernel {
                        if kernel.has_kernel_sized_outputs() {
                            crate::compute::ShapeInference::KernelSizedOutputs
                        } else {
                            let static_shapes = node
                                .outputs()
                                .iter()
                                .map(|slot| {
                                    slot.map_or(Some(Vec::new()), |value| {
                                        ir_graph
                                            .value(value)
                                            .tensor_shape()
                                            .and_then(|shape| nxrt_ir::as_static_shape(shape))
                                    })
                                })
                                .collect::<Option<Vec<_>>>();
                            if let Some(static_shapes) = static_shapes {
                                crate::compute::ShapeInference::StaticOutputs(static_shapes)
                            } else if kernel.supports_metadata_output_shapes() {
                                let declared_outputs = node
                                    .outputs()
                                    .iter()
                                    .map(|slot| {
                                        slot.and_then(|value| {
                                            ir_graph.value(value).tensor_shape().cloned()
                                        })
                                    })
                                    .collect();
                                crate::compute::ShapeInference::GraphMetadata { declared_outputs }
                            } else {
                                cleanup_partial_infos(out_infos, i);
                                return fail_status(&format!(
                                    "Compile: graph node #{} ('{}') has unresolved output shapes; its kernel must implement kernel-sized outputs or metadata-only output shape resolution",
                                    node.id().0,
                                    node.op_type
                                ));
                            }
                        }
                    } else {
                        crate::compute::ShapeInference::for_graph_node(
                            node,
                            ir_graph,
                            Some(reader.initializer_metadata()),
                            &shapes_opt,
                            num_outputs,
                        )
                    };
                    if matches!(
                        &shape_inference,
                        crate::compute::ShapeInference::KernelSizedOutputs
                    ) && !kernel.has_kernel_sized_outputs()
                    {
                        cleanup_partial_infos(out_infos, i);
                        return fail_status(&format!(
                            "Compile: node '{}' ({}) requires kernel-sized outputs, but its \
                             selected kernel did not opt into that contract",
                            node.name, node.op_type
                        ));
                    }

                    entries.push(crate::compute::CompiledKernelEntry {
                        kernel,
                        num_inputs,
                        num_outputs,
                        output_dtypes,
                        absent_output_slots,
                        shape_inference,
                        // Resolved from the authoritative boundary routing below.
                        input_slots: Vec::new(),
                    });
                    COMPILED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    if graph_kernel {
                        COMPILED_GRAPH_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    }
                }
                Err(e) => {
                    cleanup_partial_infos(out_infos, i);
                    return fail_status(&format!(
                        "Compile: get_kernel failed for node '{}' ({}): {e}",
                        node.name.as_str(),
                        node.op_type
                    ));
                }
            }
        }

        if entries.is_empty() {
            unsafe { *out_infos.add(i) = ptr::null_mut() };
            continue;
        }

        let mut info = exported.wrap_compiled_kernels(entries);

        // Attach device staging so an interspersed CPU→device partition can
        // upload host-resident boundary inputs before launching (#982).
        if let Some((ref copier, ref alloc_name, mem_dev_type, vendor_id)) = device_staging {
            info.set_device_staging(Arc::clone(copier), alloc_name, mem_dev_type, vendor_id);
        }

        // Resolve every partition from the same authoritative ORT boundary.
        // A single kernel can keep its fast path when only its inputs are
        // permuted/repeated; reordered outputs require the routed path too.
        let mut bound_initializers = crate::weights::BoundWeights::default();
        let mut initializer_slots = std::collections::HashMap::new();
        if owns_initializers {
            let result = unsafe {
                reader.with_weight_bytes(graph_ptr, &owned_initializers, |weights| {
                    bound_initializers = crate::weights::BoundWeights::bind_partition_initializers(
                        &exported.ep,
                        weights,
                        &mut initializer_slots,
                        exported.device_initializer_ownership,
                    )?;
                    Ok(())
                })
            };
            if let Err(reason) = result {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} Device initializer binding: {reason}"
                ));
            }
        }
        let slots = weight_plan
            .as_ref()
            .map_or(&initializer_slots, |plan| &plan.slots);
        let Some(routing) = build_subgraph_routing(&view, ir_graph, slots) else {
            cleanup_partial_infos(out_infos, i);
            return fail_status(&format!(
                "Compile: subgraph {i} has an input not reachable from its ORT boundary \
                 inputs or prior node outputs; preserve captured/initializer inputs in \
                 the compiled boundary, or use standalone nxrt"
            ));
        };
        if let Some(slots) = routing.single_kernel_input_slots() {
            info.entries[0].input_slots = slots;
        } else {
            info.set_routing(routing);
        }
        let constant_input_slots: Vec<bool> = ir_graph
            .inputs()
            .iter()
            .map(|&id| {
                ir_graph
                    .value(id)
                    .name
                    .as_deref()
                    .is_some_and(|name| reader.constant_initializer_names().contains(name))
            })
            .collect();
        info.set_constant_input_slots(constant_input_slots);

        let weights = match weight_plan {
            Some(plan) => plan.bind(&exported.ep),
            None => Ok(bound_initializers),
        };
        info.weights = match weights {
            Ok(weights) => weights,
            Err(reason) => {
                cleanup_partial_infos(out_infos, i);
                return fail_status(&format!(
                    "Compile: subgraph {i} fusion weight binding: {reason}"
                ));
            }
        };

        let info_ptr = Box::into_raw(Box::new(info));
        unsafe { *out_infos.add(i) = info_ptr.cast::<ort::OrtNodeComputeInfo>() };
    }

    ok_status()
}

/// Which inputs of `node` are session-lifetime constants.
///
/// A node input that ORT lists as a *constant* initializer is a weight: ORT
/// owns the buffer, materializes it once at session creation and cannot change
/// it between `Run` calls. An IR>=4 initializer that also appears as a graph
/// input is only a default value the caller may override per `Run`, and is
/// deliberately not in that set (see `read_constant_initializer_names`). That is the
/// contract
/// [`nxrt_ep_api::kernel::Kernel::set_constant_inputs`] expresses, and
/// several kernels use it to decide whether a prepack may be built once and
/// kept in the kernel instance (which lives as long as the session) instead of
/// rebuilt on every call. `MatMulNBits` goes further and gates its MLAS SQNBit
/// path on the same flag, so leaving it false does not merely repeat work — it
/// selects a different, slower kernel.
///
/// The producer/`is_graph_input` test used elsewhere in this file cannot be
/// reused here. It is correct for the whole-model graph at capability time,
/// but ORT hands a *fused node's* subgraph over with the initializers it kept
/// inside listed as graph inputs of that subgraph, so at Compile time every
/// weight looks like an activation. `Graph_GetInitializers` still distinguishes
/// them, which is why the flags are keyed by name against that set — filtered
/// to the entries `ValueInfo_IsConstantInitializer` accepts, because
/// `Graph_GetInitializers` also lists IR>=4 defaults the caller may replace.
///
/// Absent optional inputs and unnamed values are never constant: there is
/// nothing to cache and nothing to key a cache on.
fn constant_input_flags(
    graph: &nxrt_ir::Graph,
    inputs: &[Option<nxrt_ir::ValueId>],
    constant_initializer_names: &std::collections::HashSet<String>,
) -> Vec<bool> {
    inputs
        .iter()
        .map(|input| {
            input.is_some_and(|value| {
                graph
                    .value(value)
                    .name
                    .as_deref()
                    .is_some_and(|name| constant_initializer_names.contains(name))
            })
        })
        .collect()
}

/// Whether every present input of `node` can be routed by the fused-subgraph
/// compile path (`build_subgraph_routing`).
///
/// That path threads a node input only when the value is a graph input or is
/// produced by another node in the graph. A value with no producer that is not
/// a graph input is a weight *initializer* (or other constant ORT keeps inside
/// the subgraph); the routing table has no ORT input index or intermediate
/// buffer for it and would decline the whole subgraph at Compile time. Gating
/// such nodes out at capability time keeps them out of every convex claim so
/// ORT partitions around them and the session still builds.
///
/// This intentionally mirrors `build_subgraph_routing`'s per-input decision so
/// the claim-time predicate and the compile-time router agree by construction.
fn node_inputs_all_routable(view: &nxrt_ir::GraphView<'_>, node: NodeIndex) -> bool {
    view.node_inputs(node)
        .iter()
        .flatten()
        .all(|&input| view.producer(input).is_some() || view.value(input).is_graph_input())
}

/// Environment variables that opt a GPU EP into partial (interspersed CPU/GPU)
/// claiming. Off by default because such partitions currently hang (#982).
///
/// The second name is the one proposed in the review thread; both are accepted
/// so either spelling enables the path.
const PARTIAL_GPU_CLAIM_ENV: [&str; 2] = [
    "ONNX_GENAI_PLUGIN_PARTIAL_GPU_CLAIM",
    "ONNX_GENAI_PLUGIN_CLAIM_MS_DOMAIN",
];

/// Whether partial (interspersed CPU/GPU) claiming is enabled for GPU EPs.
///
/// Off by default (see the partial-GPU-claim gate in
/// [`ep_get_capability_inner`]). Enabled when either environment variable in
/// [`PARTIAL_GPU_CLAIM_ENV`] is set to a truthy value.
fn partial_gpu_claim_enabled() -> bool {
    PARTIAL_GPU_CLAIM_ENV
        .iter()
        .any(|k| parse_bool_flag(std::env::var(k).ok().as_deref()))
}

/// Parse a boolean environment flag: truthy for `1`, `true`, `yes`, or `on`
/// (case-insensitive, surrounding whitespace ignored); falsy otherwise,
/// including unset, empty, `0`, and `false`.
fn parse_bool_flag(value: Option<&str>) -> bool {
    match value {
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        None => false,
    }
}

/// Build boundary routing for a compiled partition of any node count.
///
/// Determines which node inputs come from ORT kernel-context inputs (graph inputs)
/// vs. intermediate buffers, and which outputs go to ORT outputs vs. buffers.
pub(super) fn build_subgraph_routing(
    view: &nxrt_ir::GraphView<'_>,
    graph: &nxrt_ir::Graph,
    weights: &std::collections::HashMap<nxrt_ir::ValueId, usize>,
) -> Option<crate::compute::SubgraphRouting> {
    use crate::compute::{NodeInputSource, NodeOutputSink};
    use std::collections::HashMap;

    // Build maps: ValueId → ORT input/output index.
    let input_index: HashMap<nxrt_ir::ValueId, usize> = graph
        .inputs()
        .iter()
        .enumerate()
        .map(|(i, &vid)| (vid, i))
        .collect();

    let output_index: HashMap<nxrt_ir::ValueId, usize> = graph
        .outputs()
        .iter()
        .enumerate()
        .map(|(i, &vid)| (vid, i))
        .collect();

    // Map ValueId → buffer index for intermediate values.
    let mut produced: HashMap<nxrt_ir::ValueId, NodeInputSource> = HashMap::new();
    let mut next_buffer = 0usize;

    let nodes: Vec<_> = view.nodes().collect();

    let mut input_sources: Vec<Vec<NodeInputSource>> = Vec::with_capacity(nodes.len());
    let mut output_sinks: Vec<Vec<NodeOutputSink>> = Vec::with_capacity(nodes.len());

    let captures = graph.captured_inputs_by_node();
    for &node_idx in &nodes {
        // Build input sources.
        let node = view.node(node_idx);
        let node_inputs =
            node.inputs_with_captures(captures.get(&node.id()).into_iter().flatten().copied());
        let mut sources = Vec::with_capacity(node_inputs.len());
        for input_slot in node_inputs {
            match input_slot {
                Some(val_idx) => {
                    let vid = val_idx;
                    if let Some(&weight) = weights.get(&vid) {
                        sources.push(NodeInputSource::Weight(weight));
                    } else if let Some(&ort_idx) = input_index.get(&vid) {
                        sources.push(NodeInputSource::Ort(ort_idx));
                    } else {
                        // Only previously produced values can be consumed here.
                        sources.push(produced.get(&vid)?.clone());
                    }
                }
                None => {
                    sources.push(NodeInputSource::Absent);
                }
            }
        }
        input_sources.push(sources);

        // Build output sinks.
        let node_outputs = view.node_outputs(node_idx);
        let mut sinks = Vec::with_capacity(node_outputs.len());
        for &slot in node_outputs {
            let Some(val_idx) = slot else {
                // Absent optional output — no buffer needed; scratch-allocated
                // at compute time via absent_output_slots.
                sinks.push(NodeOutputSink::Absent);
                continue;
            };
            let vid = view.value_id(val_idx);
            if let Some(&ort_idx) = output_index.get(&vid) {
                produced.insert(vid, NodeInputSource::OrtOutput(ort_idx));
                sinks.push(NodeOutputSink::Ort(ort_idx));
            } else {
                // Intermediate — assign a buffer.
                let buf_idx = next_buffer;
                next_buffer += 1;
                produced.insert(vid, NodeInputSource::Buffer(buf_idx));
                sinks.push(NodeOutputSink::Buffer(buf_idx));
            }
        }
        output_sinks.push(sinks);
    }

    Some(crate::compute::SubgraphRouting {
        input_sources,
        output_sinks,
        num_intermediate_buffers: next_buffer,
    })
}

/// Release compiled kernel infos.
unsafe extern "C" fn ep_release_node_compute_infos(
    _ep: *mut ort::OrtEp,
    infos: *mut *mut ort::OrtNodeComputeInfo,
    count: usize,
) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if infos.is_null() {
            return;
        }
        for i in 0..count {
            let ptr = unsafe { *infos.add(i) };
            if !ptr.is_null() {
                unsafe { drop(Box::from_raw(ptr.cast::<ExportedComputeInfo>())) };
            }
        }
    }));
}

/// Free already-written `out_infos[0..written]` and null them out on compile
/// failure. This is safe under both possible ORT behaviors on a failed Compile:
///
/// 1. ORT calls `ReleaseNodeComputeInfos` on the partial array → all slots are
///    null → no double-free (our release callback skips nulls).
/// 2. ORT does NOT call `ReleaseNodeComputeInfos` → no leak because we freed.
///
/// Evidence: ORT header lines 2179 ("ORT calls ReleaseNodeComputeInfos() to
/// release multiple instances in a batch") and 2203–2207 do NOT specify whether
/// this applies on Compile failure. This cleanup-and-null strategy is safe under
/// both interpretations.
fn cleanup_partial_infos(out_infos: *mut *mut ort::OrtNodeComputeInfo, written: usize) {
    for j in 0..written {
        let ptr = unsafe { *out_infos.add(j) };
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr.cast::<ExportedComputeInfo>())) };
            unsafe { *out_infos.add(j) = ptr::null_mut() };
        }
    }
}

// ─── GetKernelRegistry ──────────────────────────────────────────────────────

/// `GetKernelRegistry` callback: returns the EP's pre-built kernel registry.
///
/// ORT uses this for type-constraint metadata so f16/bf16 nodes are correctly
/// routed to our EP during `GetCapability`. The kernel registry coexists with
/// the compile-based path: ORT header line 1522 documents
/// `EpGraphSupportInfo_LookUpKernel` as "Used within OrtEp::GetCapability()".
unsafe extern "C" fn ep_get_kernel_registry(
    ep: *mut ort::OrtEp,
    out_registry: *mut *const ort::OrtKernelRegistry,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if ep.is_null() || out_registry.is_null() {
            return invalid_arg_status("GetKernelRegistry: null argument");
        }
        let exported = unsafe { &*(ep.cast::<ExportedEp>()) };
        match &exported.kernel_registry {
            Some(holder) => {
                unsafe { *out_registry = holder.ptr.cast_const() };
            }
            None => {
                unsafe { *out_registry = ptr::null() };
            }
        }
        ok_status()
    }));
    result.unwrap_or_else(|_| fail_status("GetKernelRegistry: internal panic"))
}

/// Build an ORT `OrtKernelRegistry` from a slice of [`KernelRegistryEntry`].
///
/// Outcome of building the ORT kernel registry, including any entry-level failures.
#[derive(Debug)]
pub struct RegistryBuildOutcome {
    pub registry: Option<OrtKernelRegistryHolder>,
    /// Diagnostic messages for entries that failed to register.
    pub failures: Vec<String>,
}

/// Requires the ORT host API to be set (called after `set_host_api`).
/// Returns `None` registry if the entries slice is empty or ORT API is unavailable.
/// Resolve the ORT schema type-constraint names and allowed dtypes to export
/// on `OrtKernelDefBuilder` for a registry entry.
///
/// Most standard operators constrain a single parameter `"T"`. Operators whose
/// ONNX schema declares separate named input/output constraints (such as the
/// window generators `T1` for integer `size` and `T2` for the output tensor)
/// must export those exact names so ORT's kernel type resolver can match them.
fn ort_type_constraints_for_entry(
    entry: &KernelRegistryEntry,
) -> Vec<(&'static std::ffi::CStr, &'static [DataType])> {
    if entry.domain.is_empty()
        && matches!(
            entry.op_type,
            "HannWindow" | "HammingWindow" | "BlackmanWindow"
        )
    {
        let mut constraints = Vec::with_capacity(2);
        if let Some((_, size_dtypes)) = entry.input_dtype_constraints.iter().find(|(s, _)| *s == 0)
        {
            constraints.push((c"T1", *size_dtypes));
        }
        if let Some((_, out_dtypes)) = entry.output_dtype_constraints.iter().find(|(s, _)| *s == 0)
        {
            constraints.push((c"T2", *out_dtypes));
        } else if !entry.supported_dtypes.is_empty() {
            constraints.push((c"T2", entry.supported_dtypes));
        }
        return constraints;
    }
    if entry.supported_dtypes.is_empty() {
        Vec::new()
    } else {
        vec![(c"T", entry.supported_dtypes)]
    }
}

/// Any per-entry failures are reported in `failures` rather than silently swallowed.
///
/// The returned registry is valid for the EP's lifetime. ORT never frees it;
/// we free it in [`OrtKernelRegistryHolder::drop`].
pub fn build_ort_kernel_registry(
    entries: &[KernelRegistryEntry],
    ep_name: &str,
) -> RegistryBuildOutcome {
    if entries.is_empty() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec![],
        };
    }
    let api = crate::status::host_api();
    if api.is_null() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec!["host API not set".into()],
        };
    }
    let ep_api = unsafe {
        let get_ep_api = match (*api).GetEpApi {
            Some(f) => f,
            None => {
                return RegistryBuildOutcome {
                    registry: None,
                    failures: vec!["GetEpApi unavailable".into()],
                };
            }
        };
        get_ep_api()
    };
    if ep_api.is_null() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec!["EP API is null".into()],
        };
    }

    // Create the kernel registry.
    let create_registry = match unsafe { (*ep_api).CreateKernelRegistry } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["CreateKernelRegistry unavailable".into()],
            };
        }
    };
    let mut registry_ptr: *mut ort::OrtKernelRegistry = ptr::null_mut();
    let status = unsafe { create_registry(&mut registry_ptr) };
    if !status.is_null() || registry_ptr.is_null() {
        return RegistryBuildOutcome {
            registry: None,
            failures: vec!["CreateKernelRegistry call failed".into()],
        };
    }

    let create_builder = match unsafe { (*ep_api).CreateKernelDefBuilder } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["CreateKernelDefBuilder unavailable".into()],
            };
        }
    };
    let set_op_type = match unsafe { (*ep_api).KernelDefBuilder_SetOperatorType } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetOperatorType unavailable".into()],
            };
        }
    };
    let set_domain = match unsafe { (*ep_api).KernelDefBuilder_SetDomain } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetDomain unavailable".into()],
            };
        }
    };
    let set_since_version = match unsafe { (*ep_api).KernelDefBuilder_SetSinceVersion } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetSinceVersion unavailable".into()],
            };
        }
    };
    let set_ep = match unsafe { (*ep_api).KernelDefBuilder_SetExecutionProvider } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["SetExecutionProvider unavailable".into()],
            };
        }
    };
    let add_type_constraint = match unsafe { (*ep_api).KernelDefBuilder_AddTypeConstraint } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["AddTypeConstraint unavailable".into()],
            };
        }
    };
    let build_def = match unsafe { (*ep_api).KernelDefBuilder_Build } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["Build unavailable".into()],
            };
        }
    };
    let release_builder = match unsafe { (*ep_api).ReleaseKernelDefBuilder } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["ReleaseKernelDefBuilder unavailable".into()],
            };
        }
    };
    let add_kernel = match unsafe { (*ep_api).KernelRegistry_AddKernel } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["AddKernel unavailable".into()],
            };
        }
    };
    let release_def = match unsafe { (*ep_api).ReleaseKernelDef } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["ReleaseKernelDef unavailable".into()],
            };
        }
    };
    let get_tensor_data_type = match unsafe { (*ep_api).GetTensorDataType } {
        Some(f) => f,
        None => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["GetTensorDataType unavailable".into()],
            };
        }
    };

    let ep_name_c = match std::ffi::CString::new(ep_name) {
        Ok(c) => c,
        Err(_) => {
            return RegistryBuildOutcome {
                registry: None,
                failures: vec!["invalid ep_name".into()],
            };
        }
    };

    let mut failures: Vec<String> = Vec::new();

    for entry in entries {
        // Validate version range.
        let end_version = ort_descriptor_end_version(entry);
        if end_version < entry.since_version || entry.since_version <= 0 {
            failures.push(format!(
                "{}/{}: invalid version range since={} end={}",
                entry.domain, entry.op_type, entry.since_version, end_version
            ));
            continue;
        }

        let op_c = match std::ffi::CString::new(entry.op_type) {
            Ok(c) => c,
            Err(_) => {
                failures.push(format!("{}: invalid op_type", entry.op_type));
                continue;
            }
        };
        let domain_c = match std::ffi::CString::new(entry.domain) {
            Ok(c) => c,
            Err(_) => {
                failures.push(format!("{}: invalid domain", entry.op_type));
                continue;
            }
        };

        let mut builder: *mut ort::OrtKernelDefBuilder = ptr::null_mut();
        let s = unsafe { create_builder(&mut builder) };
        if !s.is_null() || builder.is_null() {
            failures.push(format!(
                "{}/{}: CreateKernelDefBuilder failed",
                entry.domain, entry.op_type
            ));
            continue;
        }

        let s = unsafe { set_op_type(builder, op_c.as_ptr()) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetOperatorType failed",
                entry.domain, entry.op_type
            ));
            continue;
        }
        let s = unsafe { set_domain(builder, domain_c.as_ptr()) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetDomain failed",
                entry.domain, entry.op_type
            ));
            continue;
        }
        let s = unsafe { set_since_version(builder, entry.since_version, end_version) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetSinceVersion({}, {}) failed",
                entry.domain, entry.op_type, entry.since_version, end_version
            ));
            continue;
        }
        let s = unsafe { set_ep(builder, ep_name_c.as_ptr()) };
        if !s.is_null() {
            unsafe { release_builder(builder) };
            failures.push(format!(
                "{}/{}: SetExecutionProvider failed",
                entry.domain, entry.op_type
            ));
            continue;
        }

        // Export ORT kernel type constraints matching the operator's ONNX schema.
        let type_constraints = ort_type_constraints_for_entry(entry);
        let mut constraint_failed = false;
        for (constraint_name, dtypes) in type_constraints {
            let mut ort_dtypes: Vec<*const ort::OrtDataType> = Vec::new();
            for &dtype in dtypes {
                let onnx_elem = dtype_to_onnx_tensor_elem(dtype);
                let mut dt_ptr: *const ort::OrtDataType = ptr::null();
                let s = unsafe { get_tensor_data_type(onnx_elem, &mut dt_ptr) };
                if s.is_null() && !dt_ptr.is_null() {
                    ort_dtypes.push(dt_ptr);
                }
            }
            if !ort_dtypes.is_empty() {
                let s = unsafe {
                    add_type_constraint(
                        builder,
                        constraint_name.as_ptr(),
                        ort_dtypes.as_ptr(),
                        ort_dtypes.len(),
                    )
                };
                if !s.is_null() {
                    unsafe { release_builder(builder) };
                    failures.push(format!(
                        "{}/{}: AddTypeConstraint({constraint_name:?}) failed",
                        entry.domain, entry.op_type
                    ));
                    constraint_failed = true;
                    break;
                }
            }
        }
        if constraint_failed {
            continue;
        }

        let mut kernel_def: *mut ort::OrtKernelDef = ptr::null_mut();
        let s = unsafe { build_def(builder, &mut kernel_def) };
        unsafe { release_builder(builder) };
        if !s.is_null() || kernel_def.is_null() {
            failures.push(format!(
                "{}/{}: KernelDefBuilder_Build failed",
                entry.domain, entry.op_type
            ));
            continue;
        }

        // Register with a no-op kernel create function. For compile-based EPs,
        // ORT should never call it (nodes go through Compile). If it IS called,
        // returning null kernel signals unsupported, which is safe.
        let s = unsafe {
            add_kernel(
                registry_ptr,
                kernel_def,
                Some(noop_kernel_create),
                ptr::null_mut(),
            )
        };
        unsafe { release_def(kernel_def) };
        if !s.is_null() {
            failures.push(format!(
                "{}/{}: AddKernel failed",
                entry.domain, entry.op_type
            ));
            continue;
        }
    }

    RegistryBuildOutcome {
        registry: Some(OrtKernelRegistryHolder { ptr: registry_ptr }),
        failures,
    }
}

/// No-op kernel create function. For compile-based EPs using a kernel registry
/// purely for type-constraint advertisement, ORT should never invoke this.
/// If it does (unexpected), return null kernel → ORT falls back.
unsafe extern "C" fn noop_kernel_create(
    _state: *mut std::ffi::c_void,
    _info: *const ort::OrtKernelInfo,
    kernel_out: *mut *mut ort::OrtKernelImpl,
) -> *mut ort::OrtStatus {
    if !kernel_out.is_null() {
        unsafe { *kernel_out = ptr::null_mut() };
    }
    fail_status("kernel_create called on compile-based EP — unexpected; returning null kernel")
}

/// Map `DataType` to `ONNXTensorElementDataType` enum value.
fn dtype_to_onnx_tensor_elem(dtype: DataType) -> ort::ONNXTensorElementDataType {
    // Both enums follow TensorProto.DataType, including packed and float8 types.
    dtype.to_onnx() as ort::ONNXTensorElementDataType
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    /// ep_get_capability_inner returns a (null) status — not a crash — when
    /// called with null ep pointer.
    #[test]
    fn get_capability_null_ep_returns_status() {
        // Reset host API so invalid_arg_status returns null safely.
        unsafe { crate::status::set_host_api(ptr::null()) };
        let status = ep_get_capability_inner(ptr::null_mut(), ptr::null(), ptr::null_mut());
        // With no ORT API loaded, invalid_arg_status returns null.
        // The important invariant: no panic, no segfault.
        let _ = status;
    }

    /// ep_compile_inner returns a status (not a crash) when graphs is null.
    #[test]
    fn compile_null_graphs_returns_status() {
        unsafe { crate::status::set_host_api(ptr::null()) };
        // Pass a non-null sentinel for ep and out_infos so we reach the
        // graphs null check, which should return before dereferencing either.
        let mut dummy_out: *mut ort::OrtNodeComputeInfo = ptr::null_mut();
        let status = ep_compile_inner(
            std::ptr::dangling_mut::<ort::OrtEp>(), // non-null sentinel; never dereferenced
            ptr::null_mut(),                        // null graphs → returns invalid_arg_status
            1,
            &raw mut dummy_out,
        );
        // With no ORT API, invalid_arg_status returns null — no segfault.
        let _ = status;
    }

    /// Panic inside an extern "C" callback wrapper is caught and does not
    /// unwind past the catch_unwind boundary.
    #[test]
    fn catch_unwind_in_callback_wrapper_works() {
        unsafe { crate::status::set_host_api(ptr::null()) };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || -> *mut ort::OrtStatus { panic!("simulated panic in ep callback") },
            ));
            r.unwrap_or_else(|_| crate::status::fail_status("internal panic"))
        }));
        assert!(result.is_ok(), "panic must be contained by catch_unwind");
    }

    /// ShapeInference::for_node returns Declined for NonZero (data-dependent
    /// output shape), ensuring the capability filter rejects it.
    #[test]
    fn shape_inference_declines_nonzero() {
        use nxrt_ir::{Node, NodeId};
        let node = Node::new(NodeId(0), "NonZero", vec![None], vec![]);
        let si = crate::compute::ShapeInference::for_node(&node, &[vec![Some(2), Some(3)]], 1);
        assert!(
            matches!(si, crate::compute::ShapeInference::Declined { .. }),
            "NonZero must be Declined; got {si:?}"
        );
    }

    #[test]
    fn device_claims_decline_every_host_value_reading_shape_rule() {
        use nxrt_ir::{Node, NodeId, ValueId};

        for (op, inputs) in [
            ("ConstantOfShape", 1usize),
            ("Expand", 2),
            ("STFT", 4),
            ("Tile", 2),
            ("Compress", 2),
            ("HannWindow", 1),
            ("Reshape", 2),
            ("Unsqueeze", 2),
            ("Slice", 3),
        ] {
            let mut node = Node::new(
                NodeId(0),
                op,
                (0..inputs)
                    .map(|index| Some(ValueId(index as u32)))
                    .collect(),
                vec![ValueId(100)],
            );
            node.version = match op {
                "STFT" => Some(17),
                "Unsqueeze" => Some(13),
                _ => None,
            };
            let shapes = vec![vec![Some(1)]; inputs];
            let strategy = crate::compute::ShapeInference::for_node(&node, &shapes, 1);
            assert!(
                shape_inference_reads_runtime_values(&strategy, &node),
                "{op} must not be claimed by a device plugin while its shape rule reads values"
            );
        }

        for (op, reads_values) in [("Pack", false), ("Unpack", true)] {
            let mut node = Node::new(
                NodeId(0),
                op,
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(100)],
            );
            node.version = Some(29);
            let strategy = crate::compute::ShapeInference::for_node(&node, &[], 1);
            assert!(matches!(
                strategy,
                crate::compute::ShapeInference::NativeRegistry { .. }
            ));
            assert_eq!(
                shape_inference_reads_runtime_values(&strategy, &node),
                reads_values,
                "{op}"
            );
        }

        let mut dft = Node::new(NodeId(0), "DFT", vec![Some(ValueId(0))], vec![ValueId(100)]);
        dft.version = Some(20);
        let strategy =
            crate::compute::ShapeInference::for_node(&dft, &[vec![Some(1), Some(8), Some(1)]], 1);
        assert!(!shape_inference_reads_runtime_values(&strategy, &dft));
        dft.push_input(Some(ValueId(1)));
        let strategy = crate::compute::ShapeInference::for_node(
            &dft,
            &[vec![Some(1), Some(8), Some(1)], vec![]],
            1,
        );
        assert!(shape_inference_reads_runtime_values(&strategy, &dft));

        let mut squeeze = Node::new(
            NodeId(0),
            "Squeeze",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(100)],
        );
        squeeze.version = Some(13);
        let strategy = crate::compute::ShapeInference::for_node(
            &squeeze,
            &[vec![Some(1), Some(1), Some(3)], vec![Some(1)]],
            1,
        );
        assert!(matches!(
            strategy,
            crate::compute::ShapeInference::SqueezeFromInput
        ));
        assert!(shape_inference_reads_runtime_values(&strategy, &squeeze));
        squeeze.set_input(1, None);
        let strategy = crate::compute::ShapeInference::for_node(
            &squeeze,
            &[vec![Some(1), Some(1), Some(3)], vec![]],
            1,
        );
        assert!(matches!(
            strategy,
            crate::compute::ShapeInference::SqueezeAllUnitDims
        ));
        assert!(!shape_inference_reads_runtime_values(&strategy, &squeeze));

        let mut reduction = Node::new(
            NodeId(0),
            "ReduceSum",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(100)],
        );
        reduction.version = Some(13);
        let strategy = crate::compute::ShapeInference::for_node(
            &reduction,
            &[vec![Some(2), Some(3), Some(4)], vec![Some(1)]],
            1,
        );
        assert!(matches!(
            strategy,
            crate::compute::ShapeInference::ReductionFromInput { .. }
        ));
        assert!(shape_inference_reads_runtime_values(&strategy, &reduction));
        reduction.set_input(1, None);
        let strategy = crate::compute::ShapeInference::for_node(
            &reduction,
            &[vec![Some(2), Some(3), Some(4)], vec![]],
            1,
        );
        assert!(matches!(
            strategy,
            crate::compute::ShapeInference::ReductionFromInput { .. }
        ));
        assert!(!shape_inference_reads_runtime_values(&strategy, &reduction));
    }

    /// ShapeInference::for_node accepts Add (elementwise broadcast) without
    /// attributes.
    #[test]
    fn shape_inference_accepts_add() {
        use nxrt_ir::{Node, NodeId};
        let node = Node::new(NodeId(0), "Add", vec![None, None], vec![]);
        let si = crate::compute::ShapeInference::for_node(
            &node,
            &[vec![Some(2), Some(3)], vec![Some(2), Some(3)]],
            1,
        );
        assert!(
            matches!(si, crate::compute::ShapeInference::ElementwiseBroadcast),
            "Add must be ElementwiseBroadcast; got {si:?}"
        );
    }

    /// ShapeInference::for_node reads the axis attribute for Concat.
    #[test]
    fn shape_inference_reads_concat_axis_attribute() {
        use nxrt_ir::{Attribute, Node, NodeId};
        let mut node = Node::new(NodeId(0), "Concat", vec![None, None], vec![]);
        node.attributes
            .insert("axis".to_string(), Attribute::Int(1));
        let si = crate::compute::ShapeInference::for_node(
            &node,
            &[vec![Some(2), Some(3)], vec![Some(2), Some(5)]],
            1,
        );
        match si {
            crate::compute::ShapeInference::Concat { axis } => {
                assert_eq!(axis, 1, "axis attribute must be read as 1");
            }
            other => panic!("Expected Concat; got {other:?}"),
        }
    }

    /// ShapeInference::for_node handles opset-13 Unsqueeze when axes are
    /// injected from initializer data.
    #[test]
    fn shape_inference_unsqueeze_with_injected_axes() {
        use nxrt_ir::{Attribute, Node, NodeId};
        let mut node = Node::new(NodeId(0), "Unsqueeze", vec![None, None], vec![]);
        node.version = Some(13);
        // Simulate axes injected from initializer.
        node.attributes
            .insert("axes".to_string(), Attribute::Ints(vec![0, 2]));
        let si = crate::compute::ShapeInference::for_node(&node, &[vec![Some(3), Some(4)]], 1);
        match si {
            crate::compute::ShapeInference::Unsqueeze { axes } => {
                assert_eq!(axes, vec![0, 2]);
            }
            other => panic!("Expected Unsqueeze; got {other:?}"),
        }
    }

    /// cleanup_partial_infos frees written entries and nulls them out.
    #[test]
    fn cleanup_partial_infos_nulls_freed_slots() {
        unsafe { crate::status::set_host_api(ptr::null()) };
        // Allocate an array of 3 pointers, writing non-null "sentinels" for 2.
        let mut infos: [*mut ort::OrtNodeComputeInfo; 3] = [ptr::null_mut(); 3];
        // Create real ExportedComputeInfo that cleanup_partial_infos will drop.
        let info0 = Box::into_raw(Box::new(ExportedComputeInfo::new(Vec::new(), None)));
        let info1 = Box::into_raw(Box::new(ExportedComputeInfo::new(Vec::new(), None)));
        infos[0] = info0.cast();
        infos[1] = info1.cast();
        // Simulate failure at index 2 — cleanup [0..2].
        cleanup_partial_infos(infos.as_mut_ptr(), 2);
        assert!(infos[0].is_null(), "slot 0 must be nulled after cleanup");
        assert!(infos[1].is_null(), "slot 1 must be nulled after cleanup");
    }

    /// dtype_to_onnx_tensor_elem maps all CPU_EP_SUPPORTED_DTYPES correctly.
    #[test]
    fn dtype_mapping_matches_ort_constants() {
        use crate::kernel_ctx::CPU_EP_SUPPORTED_DTYPES;
        for &dtype in CPU_EP_SUPPORTED_DTYPES {
            let elem = dtype_to_onnx_tensor_elem(dtype);
            assert_ne!(elem, 0, "dtype {dtype:?} mapped to UNDEFINED");
        }
        // Spot-check specific values.
        assert_eq!(dtype_to_onnx_tensor_elem(DataType::Float16), 10);
        assert_eq!(dtype_to_onnx_tensor_elem(DataType::BFloat16), 16);
        assert_eq!(dtype_to_onnx_tensor_elem(DataType::Float32), 1);
        for (dtype, expected) in [
            (DataType::Complex64, 14),
            (DataType::Complex128, 15),
            (DataType::Float8E4M3FN, 17),
            (DataType::Float8E4M3FNUZ, 18),
            (DataType::Float8E5M2, 19),
            (DataType::Float8E5M2FNUZ, 20),
            (DataType::Uint4, 21),
            (DataType::Int4, 22),
            (DataType::Float4E2M1, 23),
            (DataType::Float8E8M0, 24),
            (DataType::Uint2, 25),
            (DataType::Int2, 26),
        ] {
            assert_eq!(dtype_to_onnx_tensor_elem(dtype), expected);
        }
    }

    /// KernelRegistryEntry can be constructed with static data.
    #[test]
    fn kernel_registry_entry_construction() {
        use crate::kernel_ctx::CPU_EP_SUPPORTED_DTYPES;
        let entry = KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: CPU_EP_SUPPORTED_DTYPES,
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        };
        assert_eq!(entry.op_type, "Add");
        assert!(entry.supported_dtypes.contains(&DataType::Float16));
        assert!(entry.supported_dtypes.contains(&DataType::BFloat16));
    }

    #[test]
    fn ort_one_hot_stops_before_standalone_schema() {
        let mut graph = nxrt_ir::Graph::new();
        graph.set_opset_import(String::new(), 28);
        let mut node = nxrt_ir::Node::new(nxrt_ir::NodeId(0), "OneHot", vec![], vec![]);
        let entry = |domain, since_version, end_version| KernelRegistryEntry {
            op_type: "OneHot",
            domain,
            since_version,
            end_version,
            supported_dtypes: &[DataType::Float32],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        };
        for v9_end in [i32::MAX, 10] {
            // CPU passes an unbounded v9 range here; CUDA already ends it at 10.
            let entries = [entry("", 9, v9_end), entry("", 11, i32::MAX)];
            let ranges = entries.map(|e| (e.since_version, ort_descriptor_end_version(&e)));
            assert_eq!(ranges, [(9, 10), (11, 27)]);
        }
        assert_eq!(
            ort_descriptor_end_version(&entry("ai.onnx", 11, i32::MAX)),
            27
        );
        assert_eq!(
            ort_descriptor_end_version(&entry("com.example", 11, i32::MAX)),
            i32::MAX
        );
        for version in [9, 11, 28, 29] {
            node.version = Some(version);
            let opset = graph.effective_opset(&node).unwrap();
            assert_eq!(
                exceeded_ort_schema_max(&node, opset),
                if version < 28 { None } else { Some(27) },
                "ORT must gate on the resolved node schema, not the model opset"
            );
        }
        node.set_domain("com.example");
        assert!(exceeded_ort_schema_max(&node, 28).is_none());
    }

    /// build_ort_kernel_registry returns None when host API is not set.
    #[test]
    fn build_registry_without_host_api_returns_none() {
        unsafe { crate::status::set_host_api(ptr::null()) };
        use crate::kernel_ctx::CPU_EP_SUPPORTED_DTYPES;
        let entries = vec![KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: CPU_EP_SUPPORTED_DTYPES,
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }];
        let result = build_ort_kernel_registry(&entries, "test_ep");
        assert!(
            result.registry.is_none(),
            "must return None registry without host API"
        );
    }

    #[test]
    fn absent_output_types_are_positional_and_never_copied_from_present_outputs() {
        let (mut graph, id) = graph_with_node(
            "TypedOutputs",
            "test",
            &[],
            &[DataType::Float32, DataType::Int64, DataType::Bool],
        );
        graph.replace_output(id, 1, None);
        graph.replace_output(id, 2, None);
        let node = graph.node(id);
        let dtypes = compiled_output_dtypes(node, &graph, true, |slot| match slot {
            1 => Some(DataType::Int64),
            2 => Some(DataType::Bool),
            _ => panic!("present output must use its SSA value"),
        })
        .unwrap();
        assert_eq!(dtypes, [DataType::Float32, DataType::Int64, DataType::Bool]);
        let omitted = compiled_output_dtypes(node, &graph, false, |_| None).unwrap();
        assert_eq!(
            omitted,
            [DataType::Float32, DataType::Undefined, DataType::Undefined],
            "kernel-sized outputs do not allocate scratch for unrequested slots"
        );
        for missing in [None, Some(DataType::Undefined)] {
            let error = compiled_output_dtypes(node, &graph, true, |_| missing).unwrap_err();
            assert!(
                error.contains("test::TypedOutputs")
                    && error.contains("absent output slot 1")
                    && error.contains("ORT type information"),
                "{error}"
            );
        }
    }

    #[test]
    fn absent_output_dtype_resolution_uses_slot_facts_without_operator_allowlists() {
        let (mut graph, id) = graph_with_node(
            "Dropout",
            "",
            &[DataType::Float32],
            &[DataType::Float32, DataType::Bool],
        );
        graph.replace_output(id, 1, None);
        let node = graph.node(id);
        let inferred = [Some(DataType::Float32), Some(DataType::Bool)];
        assert_eq!(
            compiled_output_dtypes(node, &graph, true, |slot| {
                resolve_absent_output_dtype(slot, None, Some(&inferred))
            })
            .unwrap(),
            vec![DataType::Float32, DataType::Bool]
        );
        assert_eq!(
            resolve_absent_output_dtype(1, Some(DataType::Float16), Some(&inferred)),
            Some(DataType::Float16)
        );
        assert_eq!(
            resolve_absent_output_dtype(1, Some(DataType::Undefined), Some(&inferred)),
            Some(DataType::Bool)
        );
        assert_eq!(
            resolve_absent_output_dtype(
                1,
                None,
                Some(&[Some(DataType::Float32), Some(DataType::Undefined)])
            ),
            None
        );
        let error = compiled_output_dtypes(node, &graph, true, |slot| {
            resolve_absent_output_dtype(slot, None, None)
        })
        .unwrap_err();
        assert!(
            error.contains("Dropout") && error.contains("absent output slot 1"),
            "{error}"
        );
    }

    // ─── dtype filter tests ─────────────────────────────────────────────────

    /// Helper to build a minimal Graph with a single node and typed values.
    fn graph_with_node(
        op_type: &str,
        domain: &str,
        input_dtypes: &[DataType],
        output_dtypes: &[DataType],
    ) -> (nxrt_ir::Graph, nxrt_ir::NodeId) {
        use nxrt_ir::{Graph, Node, NodeId, Shape};
        let mut g = Graph::new();
        let inputs: Vec<Option<nxrt_ir::ValueId>> = input_dtypes
            .iter()
            .map(|&dt| {
                let vid = g.create_named_value(format!("in_{dt:?}"), dt, Shape::default());
                Some(vid)
            })
            .collect();
        let outputs: Vec<nxrt_ir::ValueId> = output_dtypes
            .iter()
            .map(|&dt| g.create_named_value(format!("out_{dt:?}"), dt, Shape::default()))
            .collect();
        let mut node = Node::new(NodeId(0), op_type, inputs, outputs);
        node.set_domain(domain);
        let nid = g.insert_node(node);
        (g, nid)
    }

    #[test]
    fn private_quantized_grouped_and_moe_admission_uses_positional_storage_types() {
        use nxrt_ep_cpu::kernels::{
            input_dtype_constraints_for_op, output_dtype_constraints_for_op,
            supported_dtypes_for_op,
        };
        use nxrt_ir::{RUNTIME_DOMAIN, quantized_grouped, routed_moe};
        for (op, dtypes, code, route) in [
            (
                routed_moe::OP,
                vec![
                    DataType::Float32,
                    DataType::Float32,
                    DataType::Uint8,
                    DataType::Float32,
                    DataType::Uint8,
                    DataType::Uint8,
                    DataType::Float32,
                    DataType::Uint8,
                ],
                2,
                None,
            ),
            (
                routed_moe::softmax_first::OP,
                vec![
                    DataType::Float32,
                    DataType::Float32,
                    DataType::Uint8,
                    DataType::Float32,
                    DataType::Uint8,
                    DataType::Uint8,
                    DataType::Float32,
                    DataType::Uint8,
                ],
                2,
                None,
            ),
            (
                quantized_grouped::OP,
                vec![
                    DataType::Float32,
                    DataType::Uint8,
                    DataType::Int64,
                    DataType::Float32,
                    DataType::Uint8,
                ],
                1,
                Some(2),
            ),
            (
                quantized_grouped::PACKED_OP,
                vec![DataType::Float32, DataType::Uint8, DataType::Int32],
                1,
                Some(2),
            ),
        ] {
            let entry = KernelRegistryEntry {
                op_type: op,
                domain: RUNTIME_DOMAIN,
                since_version: 1,
                end_version: i32::MAX,
                supported_dtypes: supported_dtypes_for_op(op, RUNTIME_DOMAIN),
                input_dtype_constraints: input_dtype_constraints_for_op(op, RUNTIME_DOMAIN),
                output_dtype_constraints: output_dtype_constraints_for_op(op, RUNTIME_DOMAIN),
            };
            let (mut graph, id) =
                graph_with_node(op, RUNTIME_DOMAIN, &dtypes, &[DataType::Float32]);
            assert!(
                super::node_passes_dtype_filter(
                    graph.node(id),
                    &graph,
                    std::slice::from_ref(&entry)
                ),
                "{op}: valid byte banks and integer routes must be admitted"
            );
            if op == routed_moe::OP {
                for slot in [3, 4, 6, 7] {
                    graph.replace_input(id, slot, None);
                }
                assert!(
                    super::node_passes_dtype_filter(
                        graph.node(id),
                        &graph,
                        std::slice::from_ref(&entry)
                    ),
                    "packed banks retain absent affine slots"
                );
            }
            for slot in std::iter::once(code).chain(route) {
                let mut bad = dtypes.clone();
                bad[slot] = DataType::Float32;
                let (graph, id) = graph_with_node(op, RUNTIME_DOMAIN, &bad, &[DataType::Float32]);
                assert!(
                    !super::node_passes_dtype_filter(
                        graph.node(id),
                        &graph,
                        std::slice::from_ref(&entry)
                    ),
                    "{op}: slot {slot} cannot use Float32 storage"
                );
            }
        }
    }

    #[test]
    fn causal_conv_plugin_claims_legacy_schema_not_graph_import() {
        use nxrt_ep_cpu::CpuExecutionProvider;
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, static_shape};

        let mut provider = CpuExecutionProvider::new().unwrap();
        provider
            .initialize(&nxrt_ep_api::EpConfig::default())
            .unwrap();
        for (domain, revision, allowed) in [
            ("", Some(27), true),
            ("ai.onnx", Some(28), true),
            ("com.microsoft", Some(1), true),
            ("", Some(29), false),
            ("ai.onnx", Some(29), false),
            ("", None, false),
            ("", Some(0), false),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import(domain, if domain == "com.microsoft" { 1 } else { 29 });
            let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 2, 4]));
            let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 1, 3]));
            let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 2, 4]));
            let state =
                graph.create_named_value("state", DataType::Float32, static_shape([1, 2, 2]));
            graph.add_input(x);
            graph.add_input(w);
            graph.add_output(y);
            graph.add_output(state);
            let mut node = Node::new(
                NodeId(0),
                "CausalConvWithState",
                vec![Some(x), Some(w)],
                vec![y, state],
            );
            node.set_domain(domain);
            node.version = revision;
            let id = graph.insert_node(node);
            let cache = GraphViewCache::build(&graph).unwrap();
            let view = GraphView::new(&graph, &cache);

            let standalone =
                super::query_plugin_capabilities(&view, &provider, &[], &[], |_, _| true).unwrap();
            assert_eq!(standalone[0].node_ids, [id], "{domain:?} {revision:?}");
            let claims = super::query_plugin_capabilities(
                &view,
                &provider,
                &[],
                super::STANDALONE_CAUSAL_CONV,
                |_, _| {
                    assert!(allowed, "{domain:?} {revision:?} reached plugin admission");
                    true
                },
            )
            .unwrap();
            assert_eq!(
                claims.len(),
                usize::from(allowed),
                "{domain:?} {revision:?}"
            );
        }
    }

    #[test]
    fn causal_conv_plugin_shapes_decline_standalone_schema() {
        use crate::compute::ShapeInference;
        use nxrt_ir::{Node, NodeId};

        for (domain, revision, allowed) in [
            ("", 27, true),
            ("ai.onnx", 28, true),
            ("com.microsoft", 1, true),
            ("", 29, false),
            ("ai.onnx", 29, false),
        ] {
            let mut node = Node::new(NodeId(0), "CausalConvWithState", vec![], vec![]);
            node.set_domain(domain);
            node.version = Some(revision);
            let strategy = ShapeInference::for_node(
                &node,
                &[
                    vec![Some(1), Some(2), Some(4)],
                    vec![Some(2), Some(1), Some(3)],
                ],
                2,
            );
            assert_eq!(
                matches!(
                    strategy,
                    ShapeInference::NativeRegistry { .. }
                        | ShapeInference::CausalConvWithState { .. }
                ),
                allowed,
                "{domain:?} {revision}"
            );
            if !allowed {
                assert!(matches!(strategy, ShapeInference::Declined { .. }));
            }
        }
    }

    #[test]
    fn bitshift_plugin_admission_preserves_unsigned_partition() {
        for opset in [11, 28] {
            check_bitshift_plugin_admission(opset);
        }
    }

    fn check_bitshift_plugin_admission(opset: i64) {
        use nxrt_ep_api::abi::OrtGraphView;
        use nxrt_ep_cpu::CpuExecutionProvider;
        use nxrt_ir::{Attribute, Graph, GraphView, GraphViewCache, Node, NodeId, Shape};

        let (_, descriptors) = nxrt_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
        let entries = ["BitShift", "Cast"].map(|op_type| {
            let descriptor = descriptors
                .iter()
                .find(|d| d.op_type == op_type && d.domain.is_empty())
                .unwrap();
            KernelRegistryEntry {
                op_type,
                domain: "",
                since_version: i32::try_from(descriptor.since_version).unwrap(),
                end_version: i32::try_from(descriptor.end_version).unwrap_or(i32::MAX),
                supported_dtypes: descriptor.supported_dtypes,
                input_dtype_constraints: &[],
                output_dtype_constraints: &[],
            }
        });
        let mut graph = Graph::new();
        let x = graph.create_named_value("x", DataType::Int32, Shape::default());
        let count = graph.create_named_value("count", DataType::Int32, Shape::default());
        let unsigned_count =
            graph.create_named_value("unsigned_count", DataType::Uint8, Shape::default());
        for input in [x, count, unsigned_count] {
            graph.add_input(input);
        }
        let signed = graph.create_named_value("signed", DataType::Int32, Shape::default());
        let converted = graph.create_named_value("converted", DataType::Uint8, Shape::default());
        let y = graph.create_named_value("y", DataType::Uint8, Shape::default());
        graph.add_output(y);

        let bitshift = |inputs, output| {
            let mut node = Node::new(NodeId(0), "BitShift", inputs, vec![output]);
            node.version = Some(opset);
            node.attributes
                .insert("direction".into(), Attribute::String(b"RIGHT".to_vec()));
            node
        };
        let signed_id = graph.insert_node(bitshift(vec![Some(x), Some(count)], signed));
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(signed)], vec![converted]);
        cast.version = Some(if opset == 11 { 9 } else { 19 });
        cast.attributes.insert("to".into(), Attribute::Int(2)); // UINT8
        let cast_id = graph.insert_node(cast);
        let unsigned_id =
            graph.insert_node(bitshift(vec![Some(converted), Some(unsigned_count)], y));
        let cache = GraphViewCache::build(&graph).unwrap();
        let view = GraphView::new(&graph, &cache);
        let ep = CpuExecutionProvider::new().unwrap();
        let ort = OrtGraphView::new(&view);

        let native_claims = ort.query_capabilities_filtered(&ep, |_, _| true).unwrap();
        assert_eq!(native_claims.len(), 1);
        assert_eq!(
            native_claims[0].node_ids.as_slice(),
            &[signed_id, cast_id, unsigned_id]
        );
        let plugin_claims =
            query_plugin_capabilities(&view, &ep, &entries, &[], |_, _| true).unwrap();
        assert_eq!(plugin_claims.len(), 1);
        assert_eq!(
            plugin_claims[0].node_ids.as_slice(),
            &[cast_id, unsigned_id]
        );
        let passes_final_filter = |claim: &nxrt_ep_api::abi::SubgraphClaim| {
            claim
                .node_ids
                .iter()
                .all(|&id| node_passes_dtype_filter(graph.node(id), &graph, &entries))
        };
        assert!(!passes_final_filter(&native_claims[0]));
        assert!(passes_final_filter(&plugin_claims[0]));
        // Compile uses this same check before looking up the native factory.
        assert!(!plugin_bitshift_is_admissible(
            graph.node(signed_id),
            &graph,
            &entries
        ));
        assert!(plugin_bitshift_is_admissible(
            graph.node(unsigned_id),
            &graph,
            &entries
        ));
    }

    #[test]
    fn resolved_cast_like_declines_fp8_at_the_ort_claim_boundary() {
        use nxrt_ep_cpu::kernels::{
            input_dtype_constraints_for_op, output_dtype_constraints_for_op,
        };
        use nxrt_ep_cpu::{CpuExecutionProvider, build_cpu_registry_with_descriptors};
        use nxrt_ir::static_shape;

        let (_, descriptors) = build_cpu_registry_with_descriptors().unwrap();
        let cast_like = descriptors
            .iter()
            .filter(|d| d.op_type == "CastLike" && d.domain.is_empty() && d.supports_raw_tensor_abi)
            .collect::<Vec<_>>();
        let [descriptor] = cast_like.as_slice() else {
            panic!("expected exactly one shipped CPU CastLike descriptor");
        };
        let entries = [KernelRegistryEntry {
            op_type: "CastLike",
            domain: "",
            since_version: i32::try_from(descriptor.since_version).unwrap(),
            end_version: i32::try_from(descriptor.end_version).unwrap_or(i32::MAX),
            supported_dtypes: descriptor.supported_dtypes,
            input_dtype_constraints: input_dtype_constraints_for_op("CastLike", ""),
            output_dtype_constraints: output_dtype_constraints_for_op("CastLike", ""),
        }];
        let provider = CpuExecutionProvider::new().unwrap();
        let shapes = [static_shape([2]), static_shape([1])];
        for (opset, fp8) in [(19, DataType::Float8E4M3FN), (24, DataType::Float8E8M0)] {
            for (source, target, allowed) in [
                (DataType::Float32, DataType::Int64, true),
                (fp8, DataType::Float32, false),
                (DataType::Float32, fp8, false),
            ] {
                let dtypes = [source, target];
                let (graph, id) = graph_with_node("CastLike", "", &dtypes, &[target]);
                let node = graph.node(id);
                assert!(
                    provider
                        .supports_op(node, opset, &shapes, &dtypes, &[])
                        .is_supported(),
                    "native CastLike-{opset} must accept {source:?} -> {target:?}"
                );
                assert_eq!(
                    super::node_passes_dtype_filter(node, &graph, &entries),
                    allowed,
                    "ORT CastLike-{opset} eligibility for {source:?} -> {target:?}"
                );
            }
        }
    }

    #[test]
    fn standalone_only_nodes_are_excluded_before_plugin_partitioning() {
        use nxrt_ep_api::{
            Cost, DeviceBuffer, DeviceId, EpConfig, Fence, Kernel, KernelMatch, Result,
            WorkspacePlanning,
        };
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape, TensorLayout};

        struct ClaimingEp(Option<NodeId>);

        impl ExecutionProvider for ClaimingEp {
            fn name(&self) -> &str {
                "claiming_test_ep"
            }
            fn device_type(&self) -> DeviceType {
                DeviceType::Cpu
            }
            fn device_id(&self) -> DeviceId {
                DeviceId::cpu()
            }
            fn initialize(&mut self, _: &EpConfig) -> Result<()> {
                unreachable!()
            }
            fn shutdown(&mut self) -> Result<()> {
                unreachable!()
            }
            fn supports_op(
                &self,
                _: &Node,
                _: u64,
                _: &[Shape],
                _: &[DataType],
                _: &[TensorLayout],
            ) -> KernelMatch {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: Cost::ZERO,
                    required_input_layouts: None,
                    output_layouts: vec![],
                }
            }
            fn claim_graph(&self, _: &Graph) -> Result<Vec<NodeId>> {
                Ok(self.0.into_iter().collect())
            }
            fn get_kernel(&self, _: &Node, _: &[Vec<usize>], _: u64) -> Result<Box<dyn Kernel>> {
                unreachable!()
            }
            fn allocate(&self, _: usize, _: usize) -> Result<DeviceBuffer> {
                unreachable!()
            }
            fn deallocate(&self, _: DeviceBuffer) -> Result<()> {
                unreachable!()
            }
            fn copy(&self, _: &DeviceBuffer, _: &mut DeviceBuffer, _: usize) -> Result<()> {
                unreachable!()
            }
            fn copy_async(
                &self,
                _: &DeviceBuffer,
                _: &mut DeviceBuffer,
                _: usize,
            ) -> Result<Fence> {
                unreachable!()
            }
            fn sync(&self) -> Result<()> {
                unreachable!()
            }
        }

        for (op_type, domain, version, excluded) in [
            ("RandomUniformLike", "", Some(1), true),
            ("RandomUniformLike", "ai.onnx", Some(22), true),
            ("RandomUniformLike", "", None, true),
            ("RandomUniformLike", "test.custom", Some(22), false),
            ("CompactGroupQueryAttention", "nxrt.internal", Some(1), true),
            ("CompactGroupQueryAttention", "nxrt.internal", None, true),
            ("CompactGroupQueryAttention", "test.custom", Some(1), false),
            ("Identity", "nxrt.internal", Some(1), false),
            ("GroupQueryAttention", "com.microsoft", Some(1), false),
        ] {
            let (mut graph, selected) =
                graph_with_node(op_type, domain, &[DataType::Float32], &[DataType::Float32]);
            graph.node_mut(selected).set_version(version);
            let selected_input = graph.node(selected).inputs()[0].unwrap();
            let selected_output = graph.node(selected).outputs()[0];
            graph.add_input(selected_input);
            let output = graph.create_named_value("neighbor", DataType::Float32, Shape::default());
            let neighbor = graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![selected_output],
                vec![output],
            ));
            graph.add_output(output);
            let cache = GraphViewCache::build(&graph).unwrap();
            let view = GraphView::new(&graph, &cache);

            for graph_kernel in [false, true] {
                let ep = ClaimingEp(graph_kernel.then_some(selected));
                let baseline =
                    query_plugin_capabilities(&view, &ep, &[], &[], |_, _| true).unwrap();
                assert_eq!(baseline.len(), 1);
                assert_eq!(baseline[0].node_ids, [selected, neighbor]);

                let mut saw_selected = false;
                let claims = query_plugin_capabilities(
                    &view,
                    &ep,
                    &[],
                    SHIPPED_ORT_EXCLUSIONS,
                    |node, via_graph| {
                        if view.node(node).id() == selected {
                            assert_eq!(via_graph, graph_kernel);
                            saw_selected = true;
                        }
                        true
                    },
                )
                .unwrap();
                assert_eq!(saw_selected, !excluded);
                assert_eq!(claims.len(), 1);
                if excluded {
                    assert_eq!(claims[0].node_ids, [neighbor]);
                } else {
                    assert_eq!(claims[0].node_ids, [selected, neighbor]);
                }
            }
        }
    }

    /// f32 node with matching registry entry is claimed.
    #[test]
    fn dtype_filter_claims_f32_node() {
        let entries = vec![KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: &[DataType::Float32, DataType::Float16],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }];
        let (g, nid) = graph_with_node(
            "Add",
            "",
            &[DataType::Float32, DataType::Float32],
            &[DataType::Float32],
        );
        let node = g.nodes().get(nid).unwrap();
        assert!(super::node_passes_dtype_filter(node, &g, &entries,));
    }

    #[test]
    fn dtype_filter_keeps_standalone_pad_types_out_of_cpu_ort_claims() {
        let (_, descriptors) = nxrt_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
        let pad = descriptors
            .iter()
            .find(|entry| entry.op_type == "Pad" && entry.domain.is_empty())
            .unwrap();
        let entries = [KernelRegistryEntry {
            op_type: "Pad",
            domain: "",
            since_version: 1,
            end_version: i32::MAX,
            supported_dtypes: pad.supported_dtypes,
            input_dtype_constraints: nxrt_ep_cpu::kernels::input_dtype_constraints_for_op(
                &pad.op_type,
                &pad.domain,
            ),
            output_dtype_constraints: nxrt_ep_cpu::kernels::output_dtype_constraints_for_op(
                &pad.op_type,
                &pad.domain,
            ),
        }];
        for (dtype, accepted) in [
            (DataType::Float32, true),
            (DataType::Float64, true),
            (DataType::Int4, false),
            (DataType::Uint4, false),
            (DataType::Float4E2M1, false),
            (DataType::Float8E8M0, false),
            (DataType::Int2, false),
            (DataType::Uint2, false),
        ] {
            let (g, id) = graph_with_node("Pad", "", &[dtype, DataType::Int64], &[dtype]);
            assert_eq!(
                super::node_passes_dtype_filter(g.node(id), &g, &entries),
                accepted,
                "{dtype:?}"
            );
        }
    }

    #[test]
    fn dtype_filter_admits_window_ops_with_int_size_and_numeric_outputs() {
        let (_, descriptors) = nxrt_ep_cpu::build_cpu_registry_with_descriptors().unwrap();
        for op in ["HannWindow", "HammingWindow", "BlackmanWindow"] {
            let entries: Vec<KernelRegistryEntry> =
                descriptors
                    .iter()
                    .filter(|d| d.op_type == op && d.domain.is_empty())
                    .map(|d| KernelRegistryEntry {
                        op_type: op,
                        domain: "",
                        since_version: i32::try_from(d.since_version).unwrap(),
                        end_version: i32::try_from(d.end_version).unwrap_or(i32::MAX),
                        supported_dtypes: d.supported_dtypes,
                        input_dtype_constraints:
                            nxrt_ep_cpu::kernels::input_dtype_constraints_for_op(op, ""),
                        output_dtype_constraints:
                            nxrt_ep_cpu::kernels::output_dtype_constraints_for_op(op, ""),
                    })
                    .collect();
            assert!(!entries.is_empty(), "missing descriptor for {op}");
            for opset in [17_i64, 29_i64] {
                for size_dt in [DataType::Int32, DataType::Int64] {
                    for out_dt in [
                        DataType::Float32,
                        DataType::Float64,
                        DataType::Float16,
                        DataType::BFloat16,
                        DataType::Int32,
                        DataType::Int64,
                        DataType::Uint8,
                    ] {
                        let (mut g, id) = graph_with_node(op, "", &[size_dt], &[out_dt]);
                        g.node_mut(id).set_version(Some(opset));
                        assert!(
                            super::node_passes_dtype_filter(g.node(id), &g, &entries),
                            "{op}@{opset} size={size_dt:?} out={out_dt:?} must pass plugin dtype filter"
                        );
                    }
                }
                // Non-integer size input and non-numeric output must be rejected.
                let (mut g_bad_in, id_bad_in) =
                    graph_with_node(op, "", &[DataType::Float32], &[DataType::Float32]);
                g_bad_in.node_mut(id_bad_in).set_version(Some(opset));
                assert!(!super::node_passes_dtype_filter(
                    g_bad_in.node(id_bad_in),
                    &g_bad_in,
                    &entries
                ));
                let (mut g_bad_out, id_bad_out) =
                    graph_with_node(op, "", &[DataType::Int64], &[DataType::Bool]);
                g_bad_out.node_mut(id_bad_out).set_version(Some(opset));
                assert!(!super::node_passes_dtype_filter(
                    g_bad_out.node(id_bad_out),
                    &g_bad_out,
                    &entries
                ));
            }
            for entry in &entries {
                let exported = super::ort_type_constraints_for_entry(entry);
                let names: Vec<_> = exported.iter().map(|(name, _)| *name).collect();
                assert_eq!(
                    names,
                    vec![c"T1", c"T2"],
                    "{op} must export ONNX schema constraints T1 (size) and T2 (output)"
                );
                assert!(exported[0].1.contains(&DataType::Int32));
                assert!(exported[0].1.contains(&DataType::Int64));
                assert!(exported[1].1.contains(&DataType::Float32));
                assert!(exported[1].1.contains(&DataType::Float64));
            }
        }
    }

    /// Node with unsupported dtype (Int64 for Add that only supports f32/f16)
    /// is NOT claimed.
    #[test]
    fn dtype_filter_rejects_unsupported_dtype() {
        let entries = vec![KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: &[DataType::Float32, DataType::Float16],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }];
        let (g, nid) = graph_with_node(
            "Add",
            "",
            &[DataType::Int64, DataType::Int64],
            &[DataType::Int64],
        );
        let node = g.nodes().get(nid).unwrap();
        assert!(!super::node_passes_dtype_filter(node, &g, &entries,));
    }

    #[test]
    fn dtype_filter_selects_versioned_conv_dtype_contract() {
        let entries = vec![
            KernelRegistryEntry {
                op_type: "Conv",
                domain: "",
                since_version: 1,
                end_version: 21,
                supported_dtypes: &[DataType::Float32, DataType::Float16],
                input_dtype_constraints: &[],
                output_dtype_constraints: &[],
            },
            KernelRegistryEntry {
                op_type: "Conv",
                domain: "",
                since_version: 22,
                end_version: i32::MAX,
                supported_dtypes: &[DataType::Float32, DataType::Float16, DataType::BFloat16],
                input_dtype_constraints: &[],
                output_dtype_constraints: &[],
            },
        ];
        for (version, accepted) in [(21, false), (22, true)] {
            let (mut graph, id) = graph_with_node(
                "Conv",
                "",
                &[DataType::BFloat16, DataType::BFloat16],
                &[DataType::BFloat16],
            );
            graph.node_mut(id).set_version(Some(version));
            assert_eq!(
                super::node_passes_dtype_filter(graph.node(id), &graph, &entries),
                accepted,
                "BF16 Conv schema version {version}"
            );
        }
    }

    #[test]
    fn dtype_filter_rejects_ambiguous_versioned_contract_without_node_version() {
        let entries = vec![
            KernelRegistryEntry {
                op_type: "Conv",
                domain: "",
                since_version: 1,
                end_version: 21,
                supported_dtypes: &[DataType::Float32],
                input_dtype_constraints: &[],
                output_dtype_constraints: &[],
            },
            KernelRegistryEntry {
                op_type: "Conv",
                domain: "",
                since_version: 22,
                end_version: i32::MAX,
                supported_dtypes: &[DataType::Float32, DataType::BFloat16],
                input_dtype_constraints: &[],
                output_dtype_constraints: &[],
            },
        ];
        let (graph, id) = graph_with_node(
            "Conv",
            "",
            &[DataType::Float32, DataType::Float32],
            &[DataType::Float32],
        );
        assert!(
            !super::node_passes_dtype_filter(graph.node(id), &graph, &entries),
            "multiple versioned contracts require the schema version read from ORT"
        );
    }

    /// The union of an op's edge dtypes is not its kernel's rule.
    ///
    /// `com.microsoft::MatMulNBits` spec-allows `float16` `zero_points`, and
    /// ORT's own kernel builds a session for one, but this EP's kernel accepts
    /// only `uint8` there. Membership in the union would claim the node and
    /// then fail inside `Compute`, where the only outcome is a run-time error
    /// on a model that worked before. The per-slot list must decline it.
    #[test]
    fn dtype_filter_applies_per_slot_constraints() {
        const FLOATS: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
        let entries = vec![KernelRegistryEntry {
            op_type: "MatMulNBits",
            domain: "com.microsoft",
            since_version: 1,
            end_version: i32::MAX,
            supported_dtypes: &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Uint8,
                DataType::Int32,
            ],
            input_dtype_constraints: &[
                (0, FLOATS),
                (1, &[DataType::Uint8]),
                (2, FLOATS),
                (3, &[DataType::Uint8]),
            ],
            output_dtype_constraints: &[],
        }];

        // A, B, scales, zero_points — all as the kernel requires.
        let (good, good_id) = graph_with_node(
            "MatMulNBits",
            "com.microsoft",
            &[
                DataType::Float32,
                DataType::Uint8,
                DataType::Float32,
                DataType::Uint8,
            ],
            &[DataType::Float32],
        );
        assert!(super::node_passes_dtype_filter(
            good.nodes().get(good_id).unwrap(),
            &good,
            &entries,
        ));

        // float16 zero_points: in the union, wrong for slot 3.
        let (bad, bad_id) = graph_with_node(
            "MatMulNBits",
            "com.microsoft",
            &[
                DataType::Float32,
                DataType::Uint8,
                DataType::Float32,
                DataType::Float16,
            ],
            &[DataType::Float32],
        );
        assert!(
            !super::node_passes_dtype_filter(bad.nodes().get(bad_id).unwrap(), &bad, &entries,),
            "a float16 zero_points node must not be claimed: the kernel rejects it"
        );

        // uint8 activation: also in the union, also wrong for slot 0.
        let (swapped, swapped_id) = graph_with_node(
            "MatMulNBits",
            "com.microsoft",
            &[
                DataType::Uint8,
                DataType::Uint8,
                DataType::Float32,
                DataType::Uint8,
            ],
            &[DataType::Float32],
        );
        assert!(
            !super::node_passes_dtype_filter(
                swapped.nodes().get(swapped_id).unwrap(),
                &swapped,
                &entries,
            ),
            "a uint8 activation must not be claimed"
        );
    }

    #[test]
    fn dtype_filter_honors_dequantize_packed_output_attribute() {
        use nxrt_ir::{Attribute, dequantize_packed};

        let entries = [KernelRegistryEntry {
            op_type: "DequantizePacked",
            domain: "",
            since_version: 29,
            end_version: i32::MAX,
            supported_dtypes: dequantize_packed::DTYPES,
            input_dtype_constraints: dequantize_packed::INPUT_DTYPES,
            output_dtype_constraints: dequantize_packed::OUTPUT_DTYPES,
        }];
        for (input, output, accepted) in [
            (DataType::Uint8, DataType::Float64, true),
            (DataType::Uint8, DataType::Float32, false),
            (DataType::Uint8, DataType::Uint8, false),
            (DataType::Float32, DataType::Float64, false),
        ] {
            let (mut graph, id) = graph_with_node("DequantizePacked", "", &[input], &[output]);
            let mut node = graph.try_node_mut(id).unwrap();
            node.attributes_mut()
                .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
            node.attributes_mut()
                .insert("shape".into(), Attribute::Ints(vec![32]));
            node.attributes_mut()
                .insert("output_dtype".into(), Attribute::Int(11));
            assert_eq!(
                super::node_passes_dtype_filter(graph.node(id), &graph, &entries),
                accepted,
                "{input:?} → {output:?}"
            );
        }
    }

    #[test]
    fn dtype_filter_applies_per_output_slot_constraints() {
        const FLOATS: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
        let entries = vec![KernelRegistryEntry {
            op_type: "DsaIndexSelect",
            domain: "pkg.nxrt._private",
            since_version: 1,
            end_version: i32::MAX,
            supported_dtypes: &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Int64,
            ],
            input_dtype_constraints: &[
                (0, FLOATS),
                (1, FLOATS),
                (2, FLOATS),
                (3, &[DataType::Float32]),
            ],
            output_dtype_constraints: &[(0, &[DataType::Int64])],
        }];

        let (good, good_id) = graph_with_node(
            "DsaIndexSelect",
            "pkg.nxrt._private",
            &[
                DataType::Float32,
                DataType::Float32,
                DataType::Float32,
                DataType::Float32,
            ],
            &[DataType::Int64],
        );
        assert!(super::node_passes_dtype_filter(
            good.nodes().get(good_id).unwrap(),
            &good,
            &entries,
        ));

        let (bad, bad_id) = graph_with_node(
            "DsaIndexSelect",
            "pkg.nxrt._private",
            &[
                DataType::Float32,
                DataType::Float32,
                DataType::Float32,
                DataType::Float32,
            ],
            &[DataType::Float32],
        );
        assert!(
            !super::node_passes_dtype_filter(bad.nodes().get(bad_id).unwrap(), &bad, &entries,),
            "a Float32 selected_indices output must be declined before Compile/Compute"
        );
    }

    /// Node with Undefined dtype is NOT claimed (fail closed).
    #[test]
    fn dtype_filter_rejects_undefined_dtype() {
        let entries = vec![KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: &[DataType::Float32],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }];
        let (g, nid) = graph_with_node("Add", "", &[DataType::Undefined], &[DataType::Float32]);
        let node = g.nodes().get(nid).unwrap();
        assert!(!super::node_passes_dtype_filter(node, &g, &entries,));
    }

    /// Node with no matching registry entry is NOT claimed (fail closed).
    #[test]
    fn dtype_filter_rejects_unknown_op() {
        let entries = vec![KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: &[DataType::Float32],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }];
        let (g, nid) = graph_with_node("UnknownOp", "", &[DataType::Float32], &[DataType::Float32]);
        let node = g.nodes().get(nid).unwrap();
        assert!(!super::node_passes_dtype_filter(node, &g, &entries,));
    }

    /// Empty registry entries → filter is bypassed (legacy compile-only mode).
    #[test]
    fn dtype_filter_bypassed_when_no_entries() {
        let (g, nid) = graph_with_node("Add", "", &[DataType::Int64], &[DataType::Int64]);
        let node = g.nodes().get(nid).unwrap();
        assert!(super::node_passes_dtype_filter(node, &g, &[],));
    }

    /// B1: A model-provided value whose name happens to start with
    /// `__absent_output_` must NOT be treated as absent — only `None` slots
    /// are exempt.
    #[test]
    fn forgeable_name_not_treated_as_absent() {
        use nxrt_ir::{Graph, Node, NodeId};
        let mut g = Graph::new();
        // Create a value with the old sentinel name prefix — simulates a
        // model that contains such a name (untrusted input).
        let forgery = g.create_named_value("__absent_output_0_1", DataType::Undefined, vec![]);
        let input = g.create_named_value("x", DataType::Float32, vec![]);
        g.add_input(input);

        let node = Node::new(NodeId(0), "Add", vec![Some(input)], vec![forgery]);
        let _nid = g.insert_node(node);
        let node = g.nodes().iter().next().unwrap().1;

        let entries = vec![KernelRegistryEntry {
            op_type: "Add",
            domain: "",
            since_version: 7,
            end_version: 21,
            supported_dtypes: &[DataType::Float32],
            input_dtype_constraints: &[],
            output_dtype_constraints: &[],
        }];

        assert!(
            !super::node_passes_dtype_filter(node, &g, &entries),
            "a present value named '__absent_output_*' must not bypass the dtype filter"
        );

        let absent = Node::new_with_output_slots(NodeId(0), "Add", vec![Some(input)], vec![None]);
        assert!(
            super::node_passes_dtype_filter(&absent, &g, &entries),
            "a missing output slot has no unresolved value dtype"
        );
    }

    /// B2: Symbolic (dynamic) dimensions must preserve rank in shape inference.
    /// A shape [None, None, Some(768)] has rank 3, and for_node must not
    /// collapse it to rank 1.
    #[test]
    fn symbolic_dims_preserve_rank() {
        use nxrt_ir::{Node, NodeId};
        // Add with one input having symbolic dims [batch, seq, 768].
        let node = Node::new(NodeId(0), "Add", vec![None, None], vec![]);
        let shapes: Vec<Vec<Option<usize>>> = vec![
            vec![None, None, Some(768)], // rank 3 with symbolic batch, seq
            vec![Some(1), Some(1), Some(768)],
        ];
        let si = crate::compute::ShapeInference::for_node(&node, &shapes, 1);
        // ElementwiseBroadcast — the op should not be declined just
        // because inputs have symbolic dims.
        assert!(
            matches!(si, crate::compute::ShapeInference::ElementwiseBroadcast),
            "Add with symbolic dims must not be Declined; got {si:?}"
        );
    }

    /// B2: Conv with all-symbolic spatial dims declines (fail-closed)
    /// rather than producing a wrong answer from truncated rank.
    #[test]
    fn conv_declines_with_symbolic_spatial_dims() {
        use nxrt_ir::{Node, NodeId};
        let node = Node::new(NodeId(0), "Conv", vec![None, None], vec![]);
        // input[0] = [1, 3, None, None] (rank 4, but spatial dims unknown)
        // input[1] = [16, 3, None, None] (weight with unknown kernel)
        let shapes: Vec<Vec<Option<usize>>> = vec![
            vec![Some(1), Some(3), None, None],
            vec![Some(16), Some(3), None, None],
        ];
        let si = crate::compute::ShapeInference::for_node(&node, &shapes, 1);
        // Conv should decline because kernel dims are unknown and no
        // kernel_shape attribute is provided.
        assert!(
            matches!(si, crate::compute::ShapeInference::Declined { .. }),
            "Conv with unknown spatial dims and no kernel_shape attr must Decline; got {si:?}"
        );
    }

    /// B2 (claim-time routability gate): a node whose inputs are all either
    /// graph inputs or produced by another node is routable by the fused
    /// compile path and must be admitted.
    #[test]
    fn routable_when_inputs_are_graph_input_or_produced() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
        let mut g = Graph::new();
        let x = g.create_named_value("x", DataType::Float32, Shape::default());
        g.add_input(x);
        // producer: p_out = Identity(x)
        let p_out = g.create_named_value("p_out", DataType::Float32, Shape::default());
        g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![p_out]));
        // consumer: y = Add(x, p_out) — both inputs routable
        let y = g.create_named_value("y", DataType::Float32, Shape::default());
        g.add_output(y);
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(p_out)],
            vec![y],
        ));

        let cache = GraphViewCache::build(&g).unwrap();
        let view = GraphView::new(&g, &cache);
        let add = view
            .nodes()
            .find(|&n| view.node(n).op_type == "Add")
            .expect("Add node present");
        assert!(
            super::node_inputs_all_routable(&view, add),
            "a node consuming only a graph input and a produced value is routable"
        );
    }

    /// Constant-input flags must come from ORT's initializer list, not from
    /// the producer/`is_graph_input` shape of the graph.
    ///
    /// This is the exact shape ORT hands a fused node's subgraph over in:
    /// the weight has no producer *and* is listed as a graph input of the
    /// subgraph, because it is an input of the fused node. Deriving the flag
    /// the way `node_inputs_all_routable` derives routability marks every
    /// weight non-constant, which costs `MatMulNBits` its prepack — and, since
    /// its MLAS SQNBit path is gated on the same flag, its fast kernel too.
    #[test]
    fn constant_initializers_are_flagged_even_when_the_subgraph_calls_them_inputs() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
        let mut g = Graph::new();
        let a = g.create_named_value("a", DataType::Float32, Shape::default());
        let w = g.create_named_value("w", DataType::Uint8, Shape::default());
        let scales = g.create_named_value("scales", DataType::Float32, Shape::default());
        let y = g.create_named_value("y", DataType::Float32, Shape::default());
        // Every input of the fused node is a graph input of the subgraph ORT
        // hands over, weights included.
        g.add_input(a);
        g.add_input(w);
        g.add_input(scales);
        g.add_output(y);
        g.insert_node(Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![Some(a), Some(w), Some(scales), None],
            vec![y],
        ));

        let cache = GraphViewCache::build(&g).unwrap();
        let view = GraphView::new(&g, &cache);
        let node = view.nodes().next().expect("one node");
        let constant_initializers: std::collections::HashSet<String> =
            ["w".to_owned(), "scales".to_owned()].into_iter().collect();

        assert_eq!(
            super::constant_input_flags(
                view.graph(),
                view.node(node).inputs(),
                &constant_initializers
            ),
            vec![false, true, true, false],
            "weights are constant, the activation is not, and an absent optional \
             input is not"
        );
    }

    /// With no initializers, nothing is constant — including values that have
    /// no producer. A subgraph whose weights ORT kept outside it must not have
    /// its activations cached as if they were weights.
    #[test]
    fn nothing_is_constant_without_an_initializer_list() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
        let mut g = Graph::new();
        let a = g.create_named_value("a", DataType::Float32, Shape::default());
        let b = g.create_named_value("b", DataType::Float32, Shape::default());
        let y = g.create_named_value("y", DataType::Float32, Shape::default());
        g.add_input(a);
        g.add_output(y);
        g.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(b)],
            vec![y],
        ));

        let cache = GraphViewCache::build(&g).unwrap();
        let view = GraphView::new(&g, &cache);
        let node = view.nodes().next().expect("one node");
        assert_eq!(
            super::constant_input_flags(
                view.graph(),
                view.node(node).inputs(),
                &std::collections::HashSet::new()
            ),
            vec![false, false],
            "a producerless value is only constant when ORT says it is an initializer"
        );
    }

    /// B2 (claim-time routability gate): a node consuming a weight initializer
    /// (a value with no producer that is not a graph input) is NOT routable by
    /// the fused compile path and must be declined at claim time so ORT
    /// partitions around it — this is what keeps session creation from failing
    /// at Compile time on real decoders.
    #[test]
    fn not_routable_when_input_is_initializer() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, Shape};
        let mut g = Graph::new();
        let x = g.create_named_value("x", DataType::Float32, Shape::default());
        g.add_input(x);
        // w is a weight: created, but neither a graph input nor produced by any
        // node — exactly how the plugin's graph reader represents initializers.
        let w = g.create_named_value("w", DataType::Float32, Shape::default());
        let y = g.create_named_value("y", DataType::Float32, Shape::default());
        g.add_output(y);
        g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));

        let cache = GraphViewCache::build(&g).unwrap();
        let view = GraphView::new(&g, &cache);
        let add = view
            .nodes()
            .find(|&n| view.node(n).op_type == "Add")
            .expect("Add node present");
        assert!(
            !super::node_inputs_all_routable(&view, add),
            "a node consuming a weight initializer must be declined at claim time"
        );
    }

    #[test]
    fn single_kernel_binding_preserves_boundary_order_unused_and_repeated_inputs() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId};
        let mut graph = Graph::new();
        let unused = graph.create_value(DataType::Float32, vec![]);
        let a = graph.create_value(DataType::Float32, vec![]);
        let b = graph.create_value(DataType::Float32, vec![]);
        for value in [unused, b, a] {
            graph.add_input(value);
        }
        let y = graph.create_value(DataType::Float32, vec![]);
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Test",
            vec![Some(a), None, Some(b), Some(a)],
            vec![y],
        ));
        let cache = GraphViewCache::build(&graph).unwrap();
        let routing = super::build_subgraph_routing(
            &GraphView::new(&graph, &cache),
            &graph,
            &std::collections::HashMap::new(),
        )
        .unwrap();
        assert_eq!(
            routing.single_kernel_input_slots(),
            Some(vec![Some(2), None, Some(1), Some(2)])
        );
    }

    #[test]
    fn generated_weight_operands_use_compile_owned_routing() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, static_shape};
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, static_shape([2]));
        graph.add_input(x);
        let weight = graph.create_value(DataType::Float32, static_shape([2]));
        let y = graph.create_value(DataType::Float32, static_shape([2]));
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(weight)],
            vec![y],
        ));
        let cache = GraphViewCache::build(&graph).unwrap();
        let weights = std::collections::HashMap::from([(weight, 0)]);
        let routing =
            super::build_subgraph_routing(&GraphView::new(&graph, &cache), &graph, &weights)
                .unwrap();
        assert!(matches!(
            routing.input_sources[0][1],
            crate::compute::NodeInputSource::Weight(0)
        ));
        assert!(routing.single_kernel_input_slots().is_none());
        assert!(
            super::build_subgraph_routing(
                &GraphView::new(&graph, &cache),
                &graph,
                &std::collections::HashMap::new()
            )
            .is_none()
        );
    }

    #[test]
    fn single_kernel_reordered_outputs_require_boundary_routing() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId};
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(x);
        let a = graph.create_value(DataType::Float32, vec![]);
        let b = graph.create_value(DataType::Float32, vec![]);
        graph.add_output(b);
        graph.add_output(a);
        graph.insert_node(Node::new(NodeId(0), "Test", vec![Some(x)], vec![a, b]));
        let cache = GraphViewCache::build(&graph).unwrap();
        let routing = super::build_subgraph_routing(
            &GraphView::new(&graph, &cache),
            &graph,
            &std::collections::HashMap::new(),
        )
        .unwrap();
        assert!(routing.single_kernel_input_slots().is_none());
        assert!(matches!(
            routing.output_sinks[0][0],
            crate::compute::NodeOutputSink::Ort(1)
        ));
        assert!(matches!(
            routing.output_sinks[0][1],
            crate::compute::NodeOutputSink::Ort(0)
        ));
    }

    #[test]
    fn internally_reused_subgraph_output_routes_from_ort_storage() {
        use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId};
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Float32, vec![]);
        graph.add_input(x);
        let exposed = graph.create_value(DataType::Float32, vec![]);
        graph.add_output(exposed);
        let y = graph.create_value(DataType::Float32, vec![]);
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(x)],
            vec![exposed],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(exposed), Some(x)],
            vec![y],
        ));
        let cache = GraphViewCache::build(&graph).unwrap();
        let routing = super::build_subgraph_routing(
            &GraphView::new(&graph, &cache),
            &graph,
            &std::collections::HashMap::new(),
        )
        .unwrap();
        assert_eq!(routing.num_intermediate_buffers, 0);
        assert!(matches!(
            routing.input_sources[1][0],
            crate::compute::NodeInputSource::OrtOutput(0)
        ));
        assert!(matches!(
            routing.output_sinks[0][0],
            crate::compute::NodeOutputSink::Ort(0)
        ));
    }

    /// Partial-GPU-claim gate: the flag is OFF unless explicitly set to a truthy
    /// value, so a GPU EP does not form an interspersed CPU/GPU partition (which
    /// currently hangs, #982) by default. Both accepted env names enable it.
    #[test]
    fn partial_gpu_claim_flag_parsing() {
        // Off for unset / empty / explicit falsy / unrecognized values.
        assert!(!super::parse_bool_flag(None), "unset must be off");
        assert!(!super::parse_bool_flag(Some("")), "empty must be off");
        assert!(!super::parse_bool_flag(Some("0")), "0 must be off");
        assert!(!super::parse_bool_flag(Some("false")), "false must be off");
        assert!(
            !super::parse_bool_flag(Some("maybe")),
            "unrecognized must be off"
        );
        // On for the accepted truthy spellings, case/space-insensitive.
        assert!(super::parse_bool_flag(Some("1")));
        assert!(super::parse_bool_flag(Some("true")));
        assert!(super::parse_bool_flag(Some("  On ")));
        assert!(super::parse_bool_flag(Some("YES")));
        // Both env names are wired into the gate.
        assert_eq!(super::PARTIAL_GPU_CLAIM_ENV.len(), 2);
        assert!(super::PARTIAL_GPU_CLAIM_ENV.contains(&"ONNX_GENAI_PLUGIN_CLAIM_MS_DOMAIN"));
    }
}
