//! `ExportedComputeInfo` — wraps Rust `Kernel`s as `OrtNodeComputeInfo` callbacks.
//!
//! # Shape-inference contract
//!
//! Every op that can appear in a subgraph must have an explicit `ShapeInference`
//! variant. The **fail-closed** policy: if an op has no modelled rule its
//! `ShapeInference` is `Declined { op_type, domain }` and `infer_shapes` returns
//! an error naming the op and domain. This surfaces at Compute time — never
//! silently producing a wrong-shape tensor.
//!
//! [`ShapeInference::for_node`] is the single dispatch point: it takes the
//! compiled IR `Node`, its input shapes and its output count, and selects either
//! the shared native registry adapter or a plugin-only rule. There is
//! deliberately no attribute-blind op-name entry point.

#[cfg(test)]
use nxrt_ep_api::WorkspaceRequirement;

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::kernel::validate_kernel_sized_outputs;
use nxrt_ep_api::kernel::{
    Kernel, KernelSizedOutput, KernelSizedOutputMetadata, KernelSizedOutputPolicy, OutputMetadata,
    TensorMetadata, WorkspaceLifetime, WorkspacePreparation, WorkspaceView,
};
use nxrt_ep_api::tensor::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
use nxrt_ep_api::{HostToDeviceCopier, WorkspaceContextKey, WorkspaceContextReader};
use nxrt_ir::{DataType, DeviceId};
use nxrt_ort_sys as ort;

use crate::kernel_ctx::{CachedConstantInput, allocate_output, read_inputs_into_with_cache};
use crate::status::{fail_status, ok_status};

mod shape_inference;
#[cfg(test)]
mod tests;
mod workspace;
#[cfg(test)]
mod workspace_tests;

use shape_inference::*;
pub use shape_inference::{ConvSpatialAxis, DeclineReason, ShapeInference};
#[cfg(feature = "testutil")]
pub use shape_inference::{
    infer_shapes_for_test, kernel_sized_output_strategy_census, shared_native_rule_names_for_test,
};
use workspace::*;
#[allow(unused_imports)]
pub(crate) use workspace::{HostPool, IntermediateBuf, IntermediateStorage, RunScratch};

/// A compiled kernel bundled with the metadata needed to drive execution
/// through the ORT kernel context.
pub struct CompiledKernelEntry {
    pub kernel: Box<dyn Kernel>,
    pub num_inputs: usize,
    pub num_outputs: usize,
    /// Per-output declared IR dtype, read from the ORT graph's value info at
    /// Compile time. Indexed by output slot. Never inferred from inputs —
    /// this is the authoritative dtype for each output tensor. Absent optional
    /// outputs carry their actual ORT-declared dtype (not `Undefined`) so
    /// scratch buffers can be sized correctly for f16/bf16 ops.
    pub output_dtypes: Vec<DataType>,
    /// Which output slots are absent (omitted optional outputs). Absent slots
    /// get a scratch buffer at runtime; present slots are allocated via ORT.
    pub absent_output_slots: HashSet<usize>,
    pub shape_inference: ShapeInference,
    /// Maps node input position → `Some(ort_index)` for present inputs,
    /// `None` for absent optional inputs. Used by the single-kernel fast
    /// path to reconstruct the positional input list with absent sentinels.
    /// Routed partitions leave this empty and use SubgraphRouting instead.
    pub input_slots: Vec<Option<usize>>,
}

// ──────────────────────────────────────────────────────────────────────────────
// Scratch buffer sizing — single source of truth
// ──────────────────────────────────────────────────────────────────────────────

/// Size discarded optional-output storage from its complete logical shape.
/// Keep at least one padded element, including for an empty tensor. The
/// eight-byte minimum per element preserves kernels that write wider internal
/// statistics than the declared output dtype. Both compute paths use this rule.
fn absent_output_scratch_bytes(shape: &[usize], dtype: DataType) -> Result<usize, String> {
    let bytes = || {
        if dtype == DataType::Undefined || dtype.byte_size() == 0 {
            return None;
        }
        nxrt_ir::checked_numel(shape)?
            .max(1)
            .checked_mul(dtype.byte_size().max(8))
            .filter(|&bytes| bytes <= isize::MAX as usize)
    };
    bytes().ok_or_else(|| format!(
        "absent output dtype {dtype:?} shape {shape:?} cannot represent padded scratch storage; provide a fixed-width dtype and reduce output dimensions"
    ))
}

// ──────────────────────────────────────────────────────────────────────────────
// Multi-node subgraph routing
// ──────────────────────────────────────────────────────────────────────────────

/// Where a node's i-th input tensor comes from in a fused multi-node subgraph.
#[derive(Clone, Debug)]
pub enum NodeInputSource {
    /// Take from ORT's kernel-context input at this index.
    Ort(usize),
    /// Borrow immutable storage uploaded once at Compile.
    Weight(usize),
    /// Take from an intermediate buffer written by an earlier node.
    Buffer(usize),
    /// Borrow an ORT output already written by an earlier node.
    OrtOutput(usize),
    /// The input is absent (omitted optional). Must not be read by the kernel.
    Absent,
}

/// Where a node's i-th output tensor goes in a fused multi-node subgraph.
#[derive(Clone, Debug)]
pub enum NodeOutputSink {
    /// Write to ORT's kernel-context output at this index.
    Ort(usize),
    /// Write to an intermediate buffer for a later node.
    Buffer(usize),
    /// The output is absent (omitted optional). Scratch-allocated at compute
    /// time; does not consume an intermediate buffer slot.
    Absent,
}

/// Routing table for a fused multi-node subgraph.
///
/// `input_sources[node_idx]` and `output_sinks[node_idx]` are indexed by
/// the kernel's input/output slot, in the same order as `CompiledKernelEntry`.
#[derive(Clone, Debug)]
pub struct SubgraphRouting {
    pub input_sources: Vec<Vec<NodeInputSource>>,
    pub output_sinks: Vec<Vec<NodeOutputSink>>,
    pub num_intermediate_buffers: usize,
}

impl SubgraphRouting {
    /// Select the ordinary one-kernel executor only when it can publish outputs
    /// in ORT boundary order. Input order comes from the boundary map, never
    /// from first occurrence in the kernel's operands. Computed once at Compile.
    pub(crate) fn single_kernel_input_slots(&self) -> Option<Vec<Option<usize>>> {
        if self.input_sources.len() != 1
            || self.output_sinks.len() != 1
            || self.num_intermediate_buffers != 0
        {
            return None;
        }
        let mut next_output = 0;
        for sink in &self.output_sinks[0] {
            match sink {
                NodeOutputSink::Ort(index) if *index == next_output => next_output += 1,
                NodeOutputSink::Absent => {}
                _ => return None,
            }
        }
        self.input_sources[0]
            .iter()
            .map(|source| match source {
                NodeInputSource::Ort(index) => Some(Some(*index)),
                NodeInputSource::Absent => Some(None),
                _ => None,
            })
            .collect()
    }
}

/// Only output descriptors are retained; ORT owns each payload through Compute.
/// Dense slots are resolved once by set_routing, outside the inference hot path.
struct PublishedOrtOutputs<'a> {
    slots: &'a std::collections::HashMap<usize, usize>,
    values: Vec<Option<(crate::kernel_ctx::OwnedOutput, DeviceId)>>,
}
impl<'a> PublishedOrtOutputs<'a> {
    fn new(slots: &'a std::collections::HashMap<usize, usize>) -> Self {
        Self {
            slots,
            values: (0..slots.len()).map(|_| None).collect(),
        }
    }
    fn needs(&self, index: usize) -> bool {
        self.slots.contains_key(&index)
    }
    fn view(&self, index: usize) -> Result<TensorView<'_>, String> {
        let value = self.slots.get(&index).and_then(|&slot| self.values.get(slot)).and_then(Option::as_ref)
            .ok_or_else(|| format!("Compute: routed ORT output {index} has not been written; repair the subgraph's topological routing"))?;
        Ok(value.0.view(value.1))
    }
    fn publish(
        &mut self,
        api: &ort::OrtApi,
        host_accessible: bool,
        sinks: &[NodeOutputSink],
        outputs: &mut Vec<crate::kernel_ctx::OwnedOutput>,
    ) -> Result<(), String> {
        if self.slots.is_empty() {
            outputs.clear();
            return Ok(());
        }
        let mut indices = sinks.iter().filter_map(|sink| match sink {
            NodeOutputSink::Ort(index) => Some(*index),
            _ => None,
        });
        for output in outputs.drain(..) {
            let index = indices
                .next()
                .ok_or("Compute: ORT output descriptors exceed routed output slots")?;
            let Some(&slot) = self.slots.get(&index) else {
                continue;
            };
            if self.values[slot].is_some() {
                return Err(format!(
                    "Compute: routed ORT output {index} was published twice; use one producer per subgraph output"
                ));
            }
            let device = if host_accessible {
                DeviceId::cpu()
            } else {
                // SAFETY: allocation supplied this live output's memory info.
                unsafe {
                    crate::kernel_ctx::device_from_memory_info(
                        api,
                        output.mem_info,
                        "routed ORT output",
                    )
                }?
            };
            self.values[slot] = Some((output, device));
        }
        if indices.next().is_some() {
            return Err("Compute: routed ORT output slots exceed written descriptors".into());
        }
        Ok(())
    }
}

/// Heap-allocated compute info whose raw pointer is returned as
/// `OrtNodeComputeInfo*`.
///
/// The first field is the `OrtNodeComputeInfo` vtable.
#[repr(C)]
pub struct ExportedComputeInfo {
    pub vtable: ort::OrtNodeComputeInfo,
    /// The compiled kernel entries for this subgraph (in topological order).
    pub entries: Vec<CompiledKernelEntry>,
    pub(crate) semantic_state: crate::semantic_state::Inventory,
    device_aliases: Vec<(usize, usize)>,
    /// Kernels are Send, not Sync. Independent states of the same compiled info
    /// must serialize host execution as well as retaining disjoint workspaces.
    execution: Mutex<()>,
    /// Captured while the origin is available; no provider lock in Compute.
    workspace_context: WorkspaceContextReader,
    /// Optional routing table for multi-node fused subgraphs.
    routing: Option<SubgraphRouting>,
    routed_output_slots: std::collections::HashMap<usize, usize>,
    // Buffer slots retired after each routed node, indexed by prefix offsets.
    routed_retirements: (Vec<usize>, Vec<usize>),
    pub(crate) weights: crate::weights::BoundWeights,
    /// One [`WorkspacePlanCache`] per entry in `entries`, same index. Built in
    /// [`ExportedComputeInfo::new`] so it is always exactly as long as
    /// `entries`.
    workspace_plans: Vec<WorkspacePlanCache>,
    /// Device staging context (#982). `Some` only for a device EP: it lets
    /// `Compute` upload a host-resident boundary input into device scratch
    /// before launching a device kernel, on an interspersed CPU→device
    /// partition where ORT never inserts the host→device copy. `None` for the
    /// CPU EP (and any host EP), which uses its inputs verbatim exactly as
    /// before.
    device_staging: Option<DeviceStaging>,
    /// Whether ORT places this EP's tensors in **host-accessible** memory.
    ///
    /// This is the same `DeviceSupport::host_accessible` the plugin factory
    /// keys allocator registration on (`factory.rs`, `CreateAllocator`): when
    /// it is true ORT hands out its own default host allocator, so every
    /// `OrtValue` this EP sees is host-resident and a routed subgraph's
    /// intermediates belong in host buffers. That lets `Compute` skip the
    /// per-input `OrtMemoryInfo` scan entirely.
    ///
    /// Deliberately **defaults to `false`** — the conservative answer. A
    /// caller that never sets it gets the full scan, i.e. the historical
    /// behaviour, so a device EP cannot be mis-served by a forgotten setter.
    /// Note this must *not* be inferred from `device_staging`: that is set
    /// from `host_to_device_copier()`, which defaults to `None` and which a
    /// device EP may legitimately decline (see `provider.rs`), so a device EP
    /// can have `device_staging == None` and device-resident inputs.
    host_accessible: bool,
    /// Whether ORT's intra-op pool has ever been seen running our elementwise
    /// chunks, and when to ask again if not.
    ///
    /// Lives here, rather than in a process-global, because a process may hold
    /// one session at `intra_op = 1` and another at `intra_op = 16`, and the
    /// right answer -- whether to borrow ORT's threads or use our own -- is
    /// the opposite for each. See `nxrt_ep_api::host_parallel`.
    host_pool_probe: std::sync::atomic::AtomicU32,
    /// Drop after kernels and other compute-owned resources. Production compile
    /// always retains the original provider; standalone synthetic kernels may
    /// omit it and cannot request provider-owned persistent workspace.
    provider: Option<crate::ep::EpHandle>,
    pub(crate) workspace_execution: Option<crate::workspace::OrderedWorkspace>,
    /// Per-ORT-input-slot flag indicating session-lifetime constant initializers
    /// (`ValueInfo_IsConstantInitializer == true`) whose metadata and certified
    /// mapped-source descriptors may be cached across `Compute` calls once the
    /// live `OrtValue*` pointer matches.
    constant_input_slots: Vec<bool>,
    /// Whether this subgraph's arity exceeds [`SCRATCH_MAX_CAPACITY`], in which
    /// case `ComputeState` retains reusable scratch buffers for the session
    /// lifetime rather than allocating and dropping them on every `Compute`.
    uses_state_scratch: bool,
}

/// Everything `Compute` needs to stage host-resident boundary inputs onto the
/// EP's device (#982): a synchronous uploader and a reconstructed device
/// `OrtMemoryInfo` used as a fallback allocation target when no device-resident
/// `OrtValue` is otherwise visible in the call.
struct DeviceStaging {
    copier: Arc<dyn HostToDeviceCopier>,
    /// Reconstructed device memory info, matching the one the plugin factory
    /// registered the device allocator against. Used only when neither an
    /// input nor an output of the node yields a device `OrtMemoryInfo`.
    recon_mem_info: Option<ReconstructedMemInfo>,
}

/// Owns an `OrtMemoryInfo` rebuilt via `CreateMemoryInfo_V2`, released on drop.
struct ReconstructedMemInfo {
    ptr: *const ort::OrtMemoryInfo,
    /// Whether `ptr` denotes device memory, recorded from the `device_type` it
    /// was built with rather than asked of ORT afterwards.
    ///
    /// `mem_info_is_device` is exactly `device_type != CPU`, and this memory
    /// info was created by passing `device_type` straight to
    /// `CreateMemoryInfo_V2`, so the two agree by construction. Every EP that
    /// supplies a host-to-device copier today is non-CPU, which would make a
    /// hardcoded `true` correct — but nothing in `HostToDeviceCopier` requires
    /// that, and a CPU-typed EP that grew a copier would then be handed host
    /// memory as a device scratch target. Deriving it costs nothing and cannot
    /// drift.
    is_device: bool,
}

// SAFETY: the pointer is read-only after construction and released only on drop.
unsafe impl Send for ReconstructedMemInfo {}
unsafe impl Sync for ReconstructedMemInfo {}

impl Drop for ReconstructedMemInfo {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let api = crate::status::host_api();
        if api.is_null() {
            return;
        }
        if let Some(release) = unsafe { (*api).ReleaseMemoryInfo } {
            crate::dispatch_probe::ort_call();
            unsafe { release(self.ptr.cast_mut()) };
        }
    }
}

/// Certified mapped-source entry cached for one constant-initializer input slot.
#[derive(Clone, Copy)]
struct CachedMappedSlot {
    ort_value: usize,
    data_ptr: usize,
    byte_size: usize,
    info: nxrt_ep_api::abi::resources::CertifiedMappedSourceInfo,
}

#[derive(Default)]
struct MappedSourceCache {
    slots: Vec<Option<CachedMappedSlot>>,
    /// One representative `(slot, ort_value, info)` per distinct shard identity.
    /// Verifying these representatives against the current `Compute` context
    /// proves every cached shard mapping remains certified in the active
    /// `ExecutionResources` without querying all ~731 weight slots per token.
    representatives: Vec<(
        usize,
        usize,
        nxrt_ep_api::abi::resources::CertifiedMappedSourceInfo,
    )>,
}

impl MappedSourceCache {
    fn clear(&mut self) {
        self.slots.clear();
        self.representatives.clear();
    }
}

/// Reusable scratch buffers owned by a wide-arity `ComputeState` (freed when
/// the session drops) so wide whole-graph partitions avoid per-token heap churn
/// without relaxing thread-local `RUN_SCRATCH`'s `SCRATCH_MAX_CAPACITY`.
#[derive(Default)]
struct WideScratch {
    inputs: Vec<crate::kernel_ctx::OwnedInput>,
    owned: Vec<crate::kernel_ctx::OwnedOutput>,
    slots: Vec<SlotKind>,
    shapes: Vec<crate::dim_vec::DimVec<usize>>,
    kernel_inputs: Vec<TensorView<'static>>,
    output_views: Vec<TensorMut<'static>>,
}

impl WideScratch {
    fn clear(&mut self) {
        self.inputs.clear();
        self.owned.clear();
        self.slots.clear();
        self.shapes.clear();
        self.kernel_inputs.clear();
        self.output_views.clear();
    }
}

// SAFETY: `WideScratch` is always cleared by `WideScratchGuard::drop` before
// leaving `compute_execute`, so parked vectors are empty and hold no borrowed
// pointers across calls.
unsafe impl Send for WideScratch {}

struct WideScratchGuard<'a> {
    scratch: &'a mut WideScratch,
}

impl Drop for WideScratchGuard<'_> {
    fn drop(&mut self) {
        self.scratch.clear();
    }
}

#[derive(Default)]
struct ComputeStateCache {
    constant_inputs: Vec<Option<CachedConstantInput>>,
    mapped_sources: MappedSourceCache,
    wide_scratch: WideScratch,
}

struct ComputeStateInner {
    workspace: crate::workspace::WorkspaceLane,
    cache: ComputeStateCache,
}

/// Per-session state created by `CreateState`.
struct ComputeState {
    inner: Mutex<ComputeStateInner>,
}

/// Reuse an empty `Vec` allocation across lifetime-parameterized view types of
/// identical layout (`TensorView<'a>` ↔ `TensorView<'static>`, `TensorMut`).
fn reuse_empty_vec<T, U>(mut vec: Vec<T>) -> Vec<U> {
    const {
        assert!(std::mem::size_of::<T>() == std::mem::size_of::<U>());
        assert!(std::mem::align_of::<T>() == std::mem::align_of::<U>());
    }
    vec.clear();
    vec.into_iter().map(|_| unreachable!()).collect()
}

/// Attach certified immutable mapped sources to `kernel_inputs`, using the
/// shard-verified cache ONLY for host-certified fixed initializer slots
/// (`ConstantSlotCache::Fixed`, whose `ExternalMmap` provenance is baked into
/// `HostFixedInput` and cannot be stripped or replaced by a caller).
fn attach_mapped_inputs<'a>(
    sources: nxrt_ep_api::abi::resources::ComputeInputSources<'a>,
    mapped_slots: &[usize],
    ort_slot_for_position: impl Fn(usize) -> Option<usize>,
    constant_cache: &[Option<CachedConstantInput>],
    mapped_cache: &mut MappedSourceCache,
    kernel_inputs: &mut [TensorView<'a>],
) -> Result<(), String> {
    if !sources.has_resources().map_err(|e| e.to_string())? {
        return Ok(());
    }
    if !mapped_cache.representatives.is_empty() {
        let mut all_valid = true;
        for &(rep_slot, rep_ort_value, rep_info) in &mapped_cache.representatives {
            let fixed_matches = constant_cache
                .get(rep_slot)
                .and_then(|entry| entry.as_ref())
                .is_some_and(|entry| entry.ort_value == rep_ort_value);
            if !fixed_matches
                || sources
                    .query_slot_info(rep_slot)
                    .map_err(|e| e.to_string())?
                    != Some(rep_info)
            {
                all_valid = false;
                break;
            }
        }
        if !all_valid {
            mapped_cache.clear();
        }
    }
    for &position in mapped_slots {
        let Some(slot) = ort_slot_for_position(position) else {
            continue;
        };
        let fixed_ort_value = constant_cache
            .get(slot)
            .and_then(|entry| entry.as_ref())
            .map(|entry| entry.ort_value);
        let input = kernel_inputs[position];
        if let Some(ort_value) = fixed_ort_value
            && let Some(Some(cached)) = mapped_cache.slots.get(slot)
            && cached.ort_value == ort_value
            && cached.data_ptr == input.data.0 as usize
            && cached.byte_size == input.byte_size()
        {
            // SAFETY: `slot` is a host-certified `Fixed` input whose
            // `ExternalMmapRegion` and backing pointer are immutable for this
            // compiled plan, and `mapped_cache.representatives` verified this
            // shard's certification in `sources` for this live `Compute` call.
            kernel_inputs[position] = unsafe { sources.attach_certified(slot, cached.info, input) }
                .map_err(|e| e.to_string())?;
            continue;
        }
        match sources.query_slot_info(slot).map_err(|e| e.to_string())? {
            Some(info) => {
                // SAFETY: `info` was just certified by `sources.query_slot_info(slot)`.
                kernel_inputs[position] = unsafe { sources.attach_certified(slot, info, input) }
                    .map_err(|e| e.to_string())?;
                if let Some(ort_value) = fixed_ort_value {
                    if mapped_cache.slots.len() <= slot {
                        mapped_cache.slots.resize(slot + 1, None);
                    }
                    mapped_cache.slots[slot] = Some(CachedMappedSlot {
                        ort_value,
                        data_ptr: input.data.0 as usize,
                        byte_size: input.byte_size(),
                        info,
                    });
                    if !mapped_cache
                        .representatives
                        .iter()
                        .any(|(_, _, rep)| rep.identity() == info.identity())
                    {
                        mapped_cache.representatives.push((slot, ort_value, info));
                    }
                }
            }
            None => {
                if fixed_ort_value.is_some() && slot < mapped_cache.slots.len() {
                    mapped_cache.slots[slot] = None;
                }
            }
        }
    }
    Ok(())
}

impl ExportedComputeInfo {
    pub fn new(entries: Vec<CompiledKernelEntry>, provider: Option<crate::ep::EpHandle>) -> Self {
        let uses_state_scratch = entries.iter().any(|entry| {
            entry.num_inputs > SCRATCH_MAX_CAPACITY || entry.num_outputs > SCRATCH_MAX_CAPACITY
        });
        let workspace_plans = entries.iter().map(|_| WorkspacePlanCache::new()).collect();
        let workspace_context = provider
            .as_ref()
            .map_or(WorkspaceContextReader::STABLE, |origin| {
                origin.with(|ep| ep.workspace_preparation_context())
            });
        Self {
            vtable: ort::OrtNodeComputeInfo {
                ort_version_supported: ort::ORT_API_VERSION,
                CreateState: Some(compute_create_state),
                Compute: Some(compute_execute),
                ReleaseState: Some(compute_release_state),
            },
            entries,
            semantic_state: crate::semantic_state::UNDECLARED,
            device_aliases: Vec::new(),
            execution: Mutex::new(()),
            workspace_context,
            routing: None,
            routed_output_slots: std::collections::HashMap::new(),
            routed_retirements: (Vec::new(), Vec::new()),
            weights: crate::weights::BoundWeights::default(),
            workspace_plans,
            device_staging: None,
            host_accessible: false,
            host_pool_probe: std::sync::atomic::AtomicU32::new(0),
            provider,
            workspace_execution: None,
            constant_input_slots: Vec::new(),
            uses_state_scratch,
        }
    }

    pub(crate) fn inventory_node_run_state(&mut self) {
        self.semantic_state = if self.entries.is_empty() {
            Err("the compiled plan contains no kernel entries".into())
        } else {
            self.entries.iter_mut().enumerate().try_for_each(|(index, entry)| {
                let mut schema = None;
                let result = entry.kernel.bind_node_run_state(&mut |owner| {
                    schema = Some(owner.portable_schema());
                    owner
                });
                result.map_err(|error| {
                    format!("compiled kernel {index} could not inventory its node state: {error}")
                })?;
                if let Some(schema) = schema {
                    return Err(format!(
                        "compiled kernel {index} retains node state ({schema}); no portable binding is available across this ABI"
                    )
                    .into());
                }
                Ok(())
            })
        };
    }

    /// Check a boundary alias certified at Compile from actual kernel routing.
    pub fn supports_device_alias(&self, input: usize, output: usize) -> bool {
        self.device_aliases.contains(&(input, output))
    }

    /// Check that this compute-info came from the factory's shared provider.
    pub fn uses_shared_provider(
        &self,
        provider: &Arc<Mutex<Box<dyn nxrt_ep_api::ExecutionProvider + Send>>>,
    ) -> bool {
        matches!(&self.provider, Some(crate::ep::EpHandle::Shared(owner)) if Arc::ptr_eq(owner, provider))
    }

    /// Check the actual warmed plan, not its original operator names.
    pub fn with_device_capture_kernels<T>(
        &self,
        capture: impl FnOnce(&[&dyn Kernel]) -> Result<T, String>,
    ) -> Result<T, String> {
        if self.host_accessible || self.entries.is_empty() {
            return Err("Device capture requires a nonempty, device-only compiled plan".into());
        }
        let _execution = self.execution.lock().map_err(
            |_| "compiled plan execution is poisoned; recreate the device plan before capturing",
        )?;
        for (index, entry) in self.entries.iter().enumerate() {
            if let Some(reason) = entry.kernel.capture_support().reason() {
                return Err(format!(
                    "compiled kernel {index} cannot be captured: {reason}"
                ));
            }
        }
        let kernels = self
            .entries
            .iter()
            .map(|entry| entry.kernel.as_ref())
            .collect::<Vec<_>>();
        capture(&kernels)
    }

    pub(crate) fn inventory_device_aliases(&mut self, routing: &SubgraphRouting) {
        let reads = |source: &NodeInputSource, input| matches!(source, NodeInputSource::Ort(index) if *index == input);
        let mut last_reader = std::collections::HashMap::new();
        for (node, sources) in routing.input_sources.iter().enumerate() {
            for source in sources {
                if let NodeInputSource::Ort(input) = *source {
                    last_reader.insert(input, node);
                }
            }
        }
        self.device_aliases.clear();
        for (node, entry) in self.entries.iter().enumerate() {
            let sources = &routing.input_sources[node];
            for (slot, sink) in routing.output_sinks[node].iter().enumerate() {
                let (NodeOutputSink::Ort(output), Some(read_slot)) =
                    (sink, entry.kernel.exact_device_output_alias(slot))
                else {
                    continue;
                };
                if let Some(NodeInputSource::Ort(input)) = sources.get(read_slot)
                    && last_reader.get(input) == Some(&node)
                    && !sources
                        .iter()
                        .enumerate()
                        .any(|(index, source)| index != read_slot && reads(source, *input))
                {
                    self.device_aliases.push((*input, *output));
                }
            }
        }
    }

    /// Record which ORT boundary inputs are session-lifetime constant initializers.
    pub(crate) fn set_constant_input_slots(&mut self, slots: Vec<bool>) {
        if slots.len() > SCRATCH_MAX_CAPACITY {
            self.uses_state_scratch = true;
        }
        self.constant_input_slots = if slots.iter().any(|&flag| flag) {
            slots
        } else {
            Vec::new()
        };
    }

    /// Record whether ORT places this EP's tensors in host-accessible memory.
    ///
    /// Pass the factory's `DeviceSupport::host_accessible` — the *same* flag
    /// `CreateAllocator` branches on — so this can never disagree with where
    /// ORT actually allocates. Leaving it unset means "assume device", which
    /// is the safe direction: `Compute` then scans as it always did.
    pub fn set_host_accessible(&mut self, host_accessible: bool) {
        self.host_accessible = host_accessible;
    }

    /// Attach the device staging context (#982) captured at compile time from a
    /// device EP. Given a `copier`, this also reconstructs the device
    /// `OrtMemoryInfo` (from `allocator_name`, `device_type`, `vendor_id`) that
    /// serves as the fallback scratch target for all-host-input nodes. A CPU EP
    /// never calls this, so its `device_staging` stays `None`.
    pub fn set_device_staging(
        &mut self,
        copier: Arc<dyn HostToDeviceCopier>,
        allocator_name: &str,
        device_type: ort::OrtMemoryInfoDeviceType,
        vendor_id: u32,
    ) {
        let recon_mem_info = reconstruct_device_mem_info(allocator_name, device_type, vendor_id);
        self.device_staging = Some(DeviceStaging {
            copier,
            recon_mem_info,
        });
    }

    /// Attach a subgraph routing table (for multi-node fused subgraphs).
    pub fn set_routing(&mut self, routing: SubgraphRouting) {
        self.routed_output_slots.clear();
        for source in routing.input_sources.iter().flatten() {
            if let NodeInputSource::OrtOutput(index) = source {
                let slot = self.routed_output_slots.len();
                self.routed_output_slots.entry(*index).or_insert(slot);
            }
        }
        self.routed_retirements =
            retirements_per_node(&routing.input_sources, routing.num_intermediate_buffers);
        self.routing = Some(routing);
    }

    /// Plan cache for node `idx`. `None` when the index is out of range, which
    /// a caller must treat as a hard error rather than by planning uncached:
    /// a length mismatch means the two vectors have drifted.
    fn workspace_plan_cache(&self, idx: usize) -> Option<&WorkspacePlanCache> {
        self.workspace_plans.get(idx)
    }
}

/// CreateState: allocate per-session compute state.
unsafe extern "C" fn compute_create_state(
    info: *mut ort::OrtNodeComputeInfo,
    _compute_context: *mut ort::OrtNodeComputeContext,
    out_state: *mut *mut c_void,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if out_state.is_null() {
            return fail_status("CreateState: out_state is null");
        }
        if info.is_null() {
            unsafe {
                *out_state = std::ptr::null_mut();
            }
            return fail_status(
                "CreateState: compute info is null; use the callback from a compiled node compute info",
            );
        }
        // SAFETY: ORT passes the compute info that owns this callback.
        let exported = unsafe { &*info.cast::<ExportedComputeInfo>() };
        let state = Box::new(ComputeState {
            inner: Mutex::new(ComputeStateInner {
                workspace: crate::workspace::WorkspaceLane::new(
                    exported.provider.clone(),
                    exported.workspace_execution.clone(),
                ),
                cache: ComputeStateCache::default(),
            }),
        });
        unsafe { *out_state = Box::into_raw(state).cast::<c_void>() };
        ok_status()
    }));
    result.unwrap_or_else(|_| fail_status("CreateState: internal panic"))
}

/// Returns the `OrtMemoryInfo*` of the EP's tensor memory, read from **fused
/// subgraph input 0**'s `OrtValue`. For a device EP (CUDA) this is device
/// memory; for the CPU EP it is host memory.
///
/// This is the memory info intermediate buffers are allocated against — the
/// exact derivation #832 validated on H200 — and it is deliberately unchanged
/// here. It is a *subgraph*-level fact, not a per-node one: for a fused
/// multi-node subgraph, node `k > 0` may take none of its operands from ORT.
/// The per-node derivation used for kernel workspaces is
/// [`operand_mem_info`]; see its docs for what is and is not guaranteed.
///
/// Returns `None` when there are no inputs or the memory info cannot be read; in
/// that case callers fall back to host-owned intermediate buffers.
///
/// # Safety
///
/// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
/// Whether `Compute` must ask ORT where this EP's tensors live before it can
/// place a routed subgraph's intermediates.
///
/// Keyed on `host_accessible` -- the flag the plugin factory registers its
/// allocator on, so it is the same decision ORT itself made -- and
/// deliberately **not** on the presence of a device-staging context. `staging`
/// is taken and ignored on purpose: it comes from `host_to_device_copier()`,
/// which defaults to `None` and which a device EP may legitimately decline, so
/// keying on it would classify such an EP as host and place its intermediates
/// in host memory for a device kernel to dereference. That was a real defect
/// caught in review; the parameter is kept so the invariant is stated where it
/// can be tested rather than only in a comment.
fn must_scan_for_device_placement(host_accessible: bool, _staging: Option<&DeviceStaging>) -> bool {
    !host_accessible
}

unsafe fn device_mem_info(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    staging: Option<&DeviceStaging>,
) -> Option<(*const ort::OrtMemoryInfo, bool)> {
    // A routed subgraph's intermediates must be allocated in *device* memory so
    // the device kernels that produce and consume them dereference valid device
    // pointers. On an interspersed CPU→device partition, kernel-context input 0
    // may be a *host* boundary input (#982), so we must not assume input 0 lives
    // on the device — scan every input for a genuinely device-resident one.
    //
    // The scan remembers input 0's memory info as it goes. It used to throw it
    // away and re-fetch it at the bottom, which cost two more FFI calls on the
    // path every host EP takes: the scan finds nothing device-resident, and the
    // fallback then asks ORT again for the value it had already seen first.
    // Whether the result is a device is returned too, for the same reason — the
    // one caller immediately asked, which meant a third query for a fact this
    // function had just established.
    let mut input0: Option<*const ort::OrtMemoryInfo> = None;
    if let Some(get_count) = api.KernelContext_GetInputCount {
        let mut count: usize = 0;
        crate::dispatch_probe::ort_call();
        let status = unsafe { get_count(ctx, &mut count) };
        if status.is_null() {
            for i in 0..count {
                let Some(mi) = (unsafe { ort_input_mem_info(api, ctx, i) }) else {
                    continue;
                };
                if i == 0 {
                    input0 = Some(mi);
                }
                if unsafe { mem_info_is_device(api, mi) } {
                    return Some((mi, true));
                }
            }
        }
    }
    // No device-resident input (e.g. every boundary input is host): if this is a
    // device EP, fall back to the reconstructed EP device memory info — the same
    // recipe the plugin factory registered its device allocator against — so
    // intermediates still land on the device instead of silently on the host.
    if let Some(staging) = staging
        && let Some(recon) = staging.recon_mem_info.as_ref()
        && !recon.ptr.is_null()
    {
        // Device-ness recorded when this was built from the EP's own device
        // recipe, so it matches what the old `mem_info_is_device` call returned
        // without spending an FFI call to re-derive it.
        return Some((recon.ptr, recon.is_device));
    }
    // Host EP (no device staging context): preserve the historical behavior of
    // using input 0's memory info. For a host EP this is host memory, which is
    // exactly where its intermediates belong, so host-only partitions are
    // unchanged by the #982 device-staging work.
    //
    // The scan above already looked at input 0 unless it failed or there are no
    // inputs, so this normally costs nothing.
    match input0 {
        Some(mi) => Some((mi, false)),
        None => unsafe { ort_input_mem_info(api, ctx, 0) }
            .map(|mi| (mi, unsafe { mem_info_is_device(api, mi) })),
    }
}

/// Memory info of the `OrtValue` bound to kernel-context input `index`.
///
/// # Safety
///
/// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
unsafe fn ort_input_mem_info(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    index: usize,
) -> Option<*const ort::OrtMemoryInfo> {
    let get_input = api.KernelContext_GetInput?;
    let get_mem_info = api.GetTensorMemoryInfo?;
    let mut value: *const ort::OrtValue = std::ptr::null();
    crate::dispatch_probe::ort_call();
    let status = unsafe { get_input(ctx, index, &mut value) };
    if !status.is_null() || value.is_null() {
        return None;
    }
    let mut mem_info: *const ort::OrtMemoryInfo = std::ptr::null();
    crate::dispatch_probe::ort_call();
    let status = unsafe { get_mem_info(value, &mut mem_info) };
    if !status.is_null() || mem_info.is_null() {
        return None;
    }
    Some(mem_info)
}

/// Where one node's operands live, as far as ORT will tell us.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OperandMemInfo {
    /// Every ORT-bound operand of this node reported the same memory info (or
    /// there was exactly one, so there was nothing to disagree with).
    Uniform(*const ort::OrtMemoryInfo),
    /// This node binds no ORT operand at all — in a fused subgraph every one of
    /// its inputs comes from an intermediate buffer, which was allocated
    /// against the subgraph-level [`device_mem_info`]. That is then the right
    /// answer for this node too, and it is what is carried here.
    FromIntermediates(*const ort::OrtMemoryInfo),
    /// The memory device could not be read (no inputs, or ORT refused).
    Unavailable,
    /// Two ORT-bound operands of the same node reported **different** memory
    /// infos, so "the device this node runs on" is not determined by its
    /// operands. Carries the two kernel-context input indices that disagreed.
    Divergent { first: usize, other: usize },
}

/// Where to look to decide which device a node's workspace must live on.
///
/// Kept as one value so it can be threaded through `prepare_workspace` without
/// resolving anything: the ORT input indices are cheap to carry, the answer
/// they produce is not.
#[derive(Clone, Copy)]
struct PlacementSources<'a> {
    /// Kernel-context input indices bound to ORT for *this* node. Outputs are
    /// deliberately absent; see [`operand_mem_info`].
    ort_inputs: OrtOperands<'a>,
    /// Memory info to fall back to when the node binds no ORT inputs at all
    /// (every operand is a fused-subgraph intermediate).
    subgraph_fallback: SubgraphFallback<'a>,
}

/// Where [`operand_mem_info`] gets its fallback memory info when a node binds
/// no ORT inputs at all, plus the per-`Run` memo of that resolution.
///
/// Resolving it means walking every kernel-context input and asking ORT for its
/// `OrtMemoryInfo` (see [`device_mem_info`]) — four FFI calls for a one-input
/// node. Its only consumer reads it for a node with no ORT-bound operands at
/// all, and then only past [`prepare_workspace`]'s zero-byte and servability
/// gates, so an elementwise dispatch never makes the calls at all.
///
/// The routed path used to resolve it *eagerly*, once per `Run`, to share it
/// across nodes — charging every routed `Run` for a value almost no dispatch
/// reads. Deferring it must not trade that for a resolution *per node*: a fused
/// subgraph whose nodes each take only intermediates and each request a
/// non-zero step-scoped workspace would then rescan every input once per node.
/// `memo` keeps both properties — at most one resolution per `Run`, and none
/// when nothing reaches the fallback.
#[derive(Clone, Copy)]
struct SubgraphFallback<'a> {
    /// Staging context to resolve against, `None` for an EP without one.
    staging: Option<&'a DeviceStaging>,
    /// `None` = not yet resolved this `Run`; `Some(v)` = resolved to `v`.
    ///
    /// A `Cell` is sufficient: a `Compute` call resolves on one thread, and
    /// each `Run` builds a fresh cell, so nothing is shared across `Run`s or
    /// across sessions.
    memo: &'a std::cell::Cell<Option<Option<*const ort::OrtMemoryInfo>>>,
}

impl SubgraphFallback<'_> {
    /// The fallback memory info, resolving (and memoising) on first use.
    ///
    /// # Safety
    ///
    /// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
    unsafe fn resolve(
        self,
        api: &ort::OrtApi,
        ctx: *mut ort::OrtKernelContext,
    ) -> Option<*const ort::OrtMemoryInfo> {
        if let Some(cached) = self.memo.get() {
            return cached;
        }
        let resolved = unsafe { device_mem_info(api, ctx, self.staging) }.map(|(mi, _)| mi);
        self.memo.set(Some(resolved));
        resolved
    }
}

/// The ORT-bound operands of a node, in either of the two shapes a caller
/// already has them in.
///
/// Placement is resolved for a vanishing fraction of dispatches -- only past
/// [`prepare_workspace`]'s zero-byte and lifetime gates -- so a caller holding
/// a slot map should not have to flatten it into a fresh `Vec` on every `Run`
/// just to describe operands that will not be looked at. Both spellings
/// iterate the same present ORT indices in the same order.
#[derive(Clone, Copy)]
enum OrtOperands<'a> {
    /// Already-resolved kernel-context input indices.
    Resolved(&'a [usize]),
    /// A node's input slots, `None` for an absent optional input. Absent slots
    /// bind no ORT input and are skipped.
    Slots(&'a [Option<usize>]),
}

impl<'a> OrtOperands<'a> {
    /// The present ORT input indices, in slot order.
    fn indices(self) -> OrtOperandIter<'a> {
        match self {
            Self::Resolved(v) => OrtOperandIter::Resolved(v.iter()),
            Self::Slots(v) => OrtOperandIter::Slots(v.iter()),
        }
    }
}

/// Iterator over [`OrtOperands`]; see [`OrtOperands::indices`].
enum OrtOperandIter<'a> {
    Resolved(std::slice::Iter<'a, usize>),
    Slots(std::slice::Iter<'a, Option<usize>>),
}

impl Iterator for OrtOperandIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self {
            Self::Resolved(it) => it.next().copied(),
            Self::Slots(it) => it.by_ref().find_map(|slot| *slot),
        }
    }
}

/// Number of times a node's workspace placement has been **resolved**.
///
/// Incremented once per [`operand_mem_info`] call, which is the only place this
/// executor decides where a node's workspace must live. Read it with
/// [`workspace_placement_queries`].
///
/// It counts *resolutions*, not ORT calls: the
/// [`OperandMemInfo::FromIntermediates`] path resolves placement from the
/// subgraph-level memory info and makes **no** ORT call at all, so a resolution
/// is an upper bound on the FFI a dispatch pays, not a measure of it.
///
/// This is deliberately *not* `cfg(test)`-gated. The property it exists to
/// pin — that a dispatch which needs no workspace never resolves placement —
/// is only observable through a real ORT `Run` against the built
/// cdylib, which is compiled without `cfg(test)`. A gated counter would leave
/// the claim tested in a configuration nobody ships.
static WORKSPACE_PLACEMENT_QUERIES: AtomicUsize = AtomicUsize::new(0);

/// Cumulative count of workspace placement resolutions (see
/// [`WORKSPACE_PLACEMENT_QUERIES`]).
pub fn workspace_placement_queries() -> usize {
    WORKSPACE_PLACEMENT_QUERIES.load(Ordering::Relaxed)
}

/// Reset the workspace placement counter. For tests and diagnostics only.
pub fn reset_workspace_placement_queries() {
    WORKSPACE_PLACEMENT_QUERIES.store(0, Ordering::Relaxed);
}

/// Cumulative count of node kernels **this EP actually executed** inside a
/// `Run`, across every compiled subgraph.
///
/// Distinct from [`crate::ep::compiled_node_count`], and the distinction is the
/// point. That counter is an *assignment* signal: it says ORT gave this EP the
/// node at session-build time. This one is an *execution* signal: it says our
/// kernel ran for that node during `Run`. Only the pair is a proof that
/// selecting this EP kept the work here — a node can be assigned to us and
/// still not be the thing that produced the output (a partition that never
/// runs, an ORT-side constant fold, or a future short-circuit), and nothing in
/// an output comparison against ORT can tell those apart, because agreeing
/// with ORT is exactly what a correct kernel does.
///
/// Deliberately not `cfg(test)`-gated, for the same reason as
/// [`WORKSPACE_PLACEMENT_QUERIES`]: the only way to observe it is a real ORT
/// `Run` against the shipped cdylib, which is compiled without `cfg(test)`.
/// Cost is one relaxed increment per node per `Run` — unmeasurable next to a
/// kernel dispatch, and it is the counter the no-defer rule is checked with.
static EXECUTED_NODE_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Number of node kernels this EP has executed since process start (see
/// [`EXECUTED_NODE_COUNT`]).
pub fn executed_node_count() -> usize {
    EXECUTED_NODE_COUNT.load(Ordering::Relaxed)
}

/// Reset the executed-node counter. For tests and diagnostics only.
pub fn reset_executed_node_count() {
    EXECUTED_NODE_COUNT.store(0, Ordering::Relaxed);
}

/// Derive the memory device of **one node's own operands**.
///
/// `ort_operands` lists the kernel-context input indices this node actually
/// reads, in node-operand order, with absent optional operands and
/// intermediate-buffer operands already filtered out. `subgraph_fallback` is
/// [`device_mem_info`], used only when the node binds no ORT operand at all.
///
/// # What this guarantees, and what it does not
///
/// It guarantees the returned memory info is the one ORT reported for an
/// operand **of this node** — not, as before, for input 0 of the whole fused
/// subgraph, which for node `k > 0` may be a different tensor on a different
/// device entirely.
///
/// When the node binds more than one ORT operand, every one of them is compared
/// against the first with `OrtApi::CompareMemoryInfo`, and a disagreement is
/// reported as [`OperandMemInfo::Divergent`] rather than resolved by guessing.
/// This is a real check on real handles, not an assumption: mixed-device
/// operands are legal in ORT (an op may declare `OrtMemTypeCPUInput` for a
/// small control operand), and in that case the operands genuinely do not
/// determine where the kernel's compute runs.
///
/// If `CompareMemoryInfo` is unavailable on the host API, a multi-operand node
/// reports [`OperandMemInfo::Unavailable`] — no comparison is claimed that was
/// not performed. A single-operand node never needs the comparator.
///
/// # Inputs only
///
/// Every handle consulted here comes from `OrtApi::KernelContext_GetInput`.
/// Outputs are never queried, for two reasons: ORT does not require an output
/// to be materialised before `Compute` runs, and the output the kernel is about
/// to write is not evidence about where its *compute* happens. So "this node's
/// operands" means, precisely, its ORT-bound **inputs** — nothing here inspects
/// output placement, and no claim is made about it.
///
/// # Cost
///
/// For `n` ORT-bound inputs this performs `2 * n` ORT FFI calls plus `n - 1`
/// `CompareMemoryInfo` calls; the [`OperandMemInfo::FromIntermediates`] path
/// (no ORT-bound inputs) performs none. [`prepare_workspace`] therefore calls
/// this **only after** it knows a workspace is both non-empty and servable, so
/// a dispatch that requests **zero bytes** and one whose `SessionPersistent`
/// request is **declined** resolve nothing. Note the gates are about the
/// *requirement*, not the device: a kernel on a CPU-placed node that does ask
/// for a step-scoped workspace still resolves placement, which is exactly what
/// tells the executor to serve it from host memory.
/// [`WORKSPACE_PLACEMENT_QUERIES`] counts the resolutions that do happen.
///
/// # Safety
///
/// `api` must be valid and `ctx` a valid `OrtKernelContext*`.
unsafe fn operand_mem_info(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    sources: PlacementSources<'_>,
) -> OperandMemInfo {
    WORKSPACE_PLACEMENT_QUERIES.fetch_add(1, Ordering::Relaxed);
    let mut rest = sources.ort_inputs.indices();
    let Some(first_idx) = rest.next() else {
        let fallback = unsafe { sources.subgraph_fallback.resolve(api, ctx) };
        return match fallback {
            Some(ptr) => OperandMemInfo::FromIntermediates(ptr),
            None => OperandMemInfo::Unavailable,
        };
    };
    let Some(first) = (unsafe { ort_input_mem_info(api, ctx, first_idx) }) else {
        return OperandMemInfo::Unavailable;
    };
    let mut rest = rest.peekable();
    if rest.peek().is_none() {
        return OperandMemInfo::Uniform(first);
    }
    let Some(compare) = api.CompareMemoryInfo else {
        return OperandMemInfo::Unavailable;
    };
    for idx in rest {
        let Some(other) = (unsafe { ort_input_mem_info(api, ctx, idx) }) else {
            return OperandMemInfo::Unavailable;
        };
        let mut equal: std::os::raw::c_int = 0;
        crate::dispatch_probe::ort_call();
        let status = unsafe { compare(first, other, &mut equal) };
        if !status.is_null() {
            // ORT allocated this status and handed us ownership; dropping the
            // pointer would leak it. Released inline rather than through a new
            // shared helper, to keep this fix to the one site this PR adds.
            if let Some(release) = api.ReleaseStatus {
                unsafe { release(status) };
            }
            return OperandMemInfo::Unavailable;
        }
        if equal != 0 {
            return OperandMemInfo::Divergent {
                first: first_idx,
                other: idx,
            };
        }
    }
    OperandMemInfo::Uniform(first)
}

/// Allocates `bytes` of scratch memory via ORT for the given `mem_info`. The
/// memory is owned by ORT for the duration of the `Compute` call — never freed
/// by the caller. For a device EP this returns device memory.
///
/// # Safety
///
/// `api`, `ctx`, and `mem_info` must be valid.
unsafe fn alloc_scratch(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    mem_info: *const ort::OrtMemoryInfo,
    bytes: usize,
) -> Result<*mut c_void, String> {
    let get_scratch = api
        .KernelContext_GetScratchBuffer
        .ok_or("OrtApi.KernelContext_GetScratchBuffer is null")?;
    let mut out: *mut c_void = std::ptr::null_mut();
    crate::dispatch_probe::ort_call();
    let status = unsafe { get_scratch(ctx, mem_info, bytes.max(1), &mut out) };
    if !status.is_null() {
        return Err("KernelContext_GetScratchBuffer failed".into());
    }
    if out.is_null() {
        return Err("KernelContext_GetScratchBuffer returned null".into());
    }
    Ok(out)
}

// ──────────────────────────────────────────────────────────────────────────────
// Host→device boundary-input staging (#982)
// ──────────────────────────────────────────────────────────────────────────────

/// `true` when `ONNX_GENAI_PLUGIN_TRANSFER_TRACE=1` asks the input-staging path
/// to print, *before* each synchronous host→device upload, which operand it is
/// staging, the memory-info source it resolved, and the destination pointer —
/// so a hang inside the driver memcpy can be named to the exact call (#982).
fn staging_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("ONNX_GENAI_PLUGIN_TRANSFER_TRACE").as_deref() == Ok("1"))
}

/// Emit one staging-trace line, formatting the arguments only when the trace is
/// on.
///
/// The gate has to come first: the bare `staging_log(&format!(..))` spelling
/// builds and drops a `String` on every call whether or not anyone is
/// listening, and one of these sites is on the per-`Run` dispatch path.
macro_rules! staging_log {
    ($($arg:tt)*) => {
        if staging_trace_enabled() {
            staging_log(&format!($($arg)*));
        }
    };
}

/// Emit one staging-trace line. Goes to stderr (buffered by pipes, so it can be
/// lost when the process hangs) *and*, when `ONNX_GENAI_PLUGIN_TRANSFER_TRACE_FILE`
/// is set, is appended to that file with an immediate flush — the file path is
/// the only trace that survives a boundary hang. No-op unless the trace is on.
///
/// Prefer the [`staging_log!`] macro: it checks the gate before formatting.
fn staging_log(msg: &str) {
    if !staging_trace_enabled() {
        return;
    }
    eprintln!("{msg}");
    use std::io::Write as _;
    let _ = std::io::stderr().flush();
    if let Ok(path) = std::env::var("ONNX_GENAI_PLUGIN_TRANSFER_TRACE_FILE")
        && let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
    {
        let _ = writeln!(f, "{msg}");
        let _ = f.flush();
    }
}

/// Reconstruct the device `OrtMemoryInfo` the plugin factory registered the
/// device allocator against (`GetSupportedDevices` uses the same
/// `CreateMemoryInfo_V2` recipe). ORT keys its allocator lookup by the
/// `OrtDevice` fields — device type, vendor id, device id, memory type — so a
/// memory info rebuilt with matching fields resolves to the same allocator in
/// `KernelContext_GetScratchBuffer`. `device_id` is 0 to match the factory.
///
/// Returns `None` if the API is unavailable; the caller then falls back to a
/// device memory info sourced from a live `OrtValue`.
fn reconstruct_device_mem_info(
    allocator_name: &str,
    device_type: ort::OrtMemoryInfoDeviceType,
    vendor_id: u32,
) -> Option<ReconstructedMemInfo> {
    let api = crate::status::host_api();
    if api.is_null() {
        return None;
    }
    let create = unsafe { (*api).CreateMemoryInfo_V2 }?;
    let name = std::ffi::CString::new(allocator_name).ok()?;
    let mut ptr: *mut ort::OrtMemoryInfo = std::ptr::null_mut();
    crate::dispatch_probe::ort_call();
    let status = unsafe {
        create(
            name.as_ptr(),
            device_type,
            vendor_id,
            0,
            ort::OrtDeviceMemoryType_DEFAULT,
            0,
            ort::OrtDeviceAllocator,
            &mut ptr,
        )
    };
    if !status.is_null() {
        if let Some(release) = unsafe { (*api).ReleaseStatus } {
            crate::dispatch_probe::ort_call();
            unsafe { release(status) };
        }
        return None;
    }
    if ptr.is_null() {
        return None;
    }
    Some(ReconstructedMemInfo {
        ptr,
        is_device: device_type != ort::OrtMemoryInfoDeviceType_CPU,
    })
}

/// Device type ORT placed a memory info on, or `None` if unreadable.
///
/// # Safety
///
/// `api` and `mem_info` must be valid.
unsafe fn mem_info_device_type(
    api: &ort::OrtApi,
    mem_info: *const ort::OrtMemoryInfo,
) -> Option<ort::OrtMemoryInfoDeviceType> {
    let f = api.MemoryInfoGetDeviceType?;
    let mut out: ort::OrtMemoryInfoDeviceType = ort::OrtMemoryInfoDeviceType_CPU;
    crate::dispatch_probe::ort_call();
    unsafe { f(mem_info, &mut out) };
    Some(out)
}

/// Whether a memory info denotes non-host (device) memory.
///
/// # Safety
///
/// `api` and `mem_info` must be valid.
unsafe fn mem_info_is_device(api: &ort::OrtApi, mem_info: *const ort::OrtMemoryInfo) -> bool {
    matches!(
        unsafe { mem_info_device_type(api, mem_info) },
        Some(t) if t != ort::OrtMemoryInfoDeviceType_CPU
    )
}

/// Node-operand positions that a kernel legitimately reads on **host** — the
/// shape/index/axes control operands `infer_shapes` dereferences via
/// `read_i64_tensor`. These are the `OrtMemTypeCPUInput`-style operands that
/// must **never** be uploaded to the device: they are supposed to stay on host,
/// and staging them would both waste a copy and hand the host-reading path a
/// device pointer. Every other host-resident input of a device kernel is a data
/// operand that crossed a CPU→device boundary and must be staged (#982).
fn host_operand_indices(strategy: &ShapeInference) -> &'static [usize] {
    match strategy {
        ShapeInference::NativeRegistry { shape_operands, .. } => shape_operands,
        ShapeInference::SharedNative { fallback, .. } => host_operand_indices(fallback),
        ShapeInference::ReshapeData { .. } | ShapeInference::SqueezeFromInput => &[1],
        ShapeInference::Pad(spec) if spec.axes_input => &[1, 3],
        ShapeInference::Pad(spec) if spec.pads.is_none() => &[1],
        ShapeInference::Split(spec) if matches!(spec.parts, nxrt_ir::split::Parts::Input) => &[1],
        ShapeInference::SliceData => &[1, 2, 3, 4],
        ShapeInference::ReductionFromInput { .. } | ShapeInference::TopK { legacy_k: None, .. } => {
            &[1]
        }
        ShapeInference::GroupQueryAttention { .. } => &[6],
        _ => &[],
    }
}

/// Stage every host-resident **data** operand of one node into device scratch,
/// substituting the device pointer into `kernel_inputs` in place (#982).
///
/// For each operand position `p`:
///  - skipped if it is not ORT-bound (`ort_indices[p]` is `None`) — intermediate
///    buffers already live on the device;
///  - skipped if it is a host-required control operand (`host_operands`);
///  - skipped if absent or zero-length;
///  - skipped if ORT already placed it on the device.
///
/// A host-resident data operand is uploaded into ORT device scratch (freed by
/// ORT after `Compute`, past the stream sync, so the async kernel that reads it
/// cannot outlive the buffer) and `kernel_inputs[p].data` is repointed at it.
///
/// The scratch is allocated against a device `OrtMemoryInfo` resolved, in order,
/// from: a device-resident ORT input, a device-resident node output, then the
/// reconstructed EP device memory info. If a data operand needs staging but no
/// device memory info can be found, this fails closed rather than launching a
/// device kernel on a host pointer.
///
/// # Safety
///
/// `api` and `ctx` must be valid; `ort_indices[p]`, when `Some`, must be a valid
/// kernel-context input index for `ctx`.
#[allow(clippy::too_many_arguments)]
unsafe fn stage_host_boundary_inputs(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    staging: &DeviceStaging,
    kernel_inputs: &mut [TensorView<'_>],
    ort_indices: &[Option<usize>],
    host_operands: &[usize],
    output_mem_infos: &[*const ort::OrtMemoryInfo],
    label: &str,
) -> Result<(), String> {
    // First pass: which operands are host-resident data operands needing upload?
    let mut to_stage: Vec<usize> = Vec::new();
    staging_log!(
        "[plugin/staging #982] {label}: enter operands={} host_operands={:?}",
        ort_indices.len(),
        host_operands
    );
    for (p, slot) in ort_indices.iter().enumerate() {
        let Some(ort_idx) = *slot else {
            staging_log!("[plugin/staging #982] {label}: op[{p}] skip (not ORT-bound)");
            continue;
        };
        if host_operands.contains(&p) {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (host control operand)"
            );
            continue;
        }
        let view = &kernel_inputs[p];
        if view.is_absent() || view.data.0.is_null() {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (absent/null)"
            );
            continue;
        }
        let numel: usize = view.shape.iter().product();
        if numel == 0 || view.dtype.byte_size() == 0 {
            staging_log!("[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (empty)");
            continue;
        }
        let Some(mem_info) = (unsafe { ort_input_mem_info(api, ctx, ort_idx) }) else {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (no mem info)"
            );
            continue;
        };
        let dev_type = unsafe { mem_info_device_type(api, mem_info) };
        if unsafe { mem_info_is_device(api, mem_info) } {
            staging_log!(
                "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} skip (already device, dev_type={dev_type:?})"
            );
            continue; // already on device — nothing to do
        }
        staging_log!(
            "[plugin/staging #982] {label}: op[{p}] ort_idx={ort_idx} HOST (dev_type={dev_type:?}) → will stage"
        );
        to_stage.push(p);
    }

    if to_stage.is_empty() {
        return Ok(());
    }

    // Resolve a device memory info to allocate scratch against.
    let mut device_mi: *const ort::OrtMemoryInfo = std::ptr::null();
    for slot in ort_indices.iter() {
        if let Some(ort_idx) = *slot
            && let Some(mi) = unsafe { ort_input_mem_info(api, ctx, ort_idx) }
            && unsafe { mem_info_is_device(api, mi) }
        {
            device_mi = mi;
            break;
        }
    }
    if device_mi.is_null() {
        for &mi in output_mem_infos {
            if !mi.is_null() && unsafe { mem_info_is_device(api, mi) } {
                device_mi = mi;
                break;
            }
        }
    }
    if device_mi.is_null()
        && let Some(recon) = staging.recon_mem_info.as_ref()
    {
        device_mi = recon.ptr;
        staging_log!(
            "[plugin/staging #982] {label}: no device OrtValue found; \
             falling back to reconstructed EP memory info recon={device_mi:?}"
        );
    }
    if device_mi.is_null() {
        return Err(format!(
            "{label}: a host-resident boundary input must be uploaded to the \
             device, but no device memory info is available (no device-resident \
             operand and no reconstructed EP memory info). Refusing to launch a \
             device kernel on a host pointer."
        ));
    }

    // Second pass: upload and repoint.
    let mem_dev = unsafe { mem_info_device_type(api, device_mi) };
    for p in to_stage {
        let view = &kernel_inputs[p];
        let numel: usize = view.shape.iter().product();
        let byte_len = numel * view.dtype.byte_size();
        let dst = unsafe { alloc_scratch(api, ctx, device_mi, byte_len) }
            .map_err(|e| format!("{label}: staging scratch alloc failed: {e}"))?;
        staging_log!(
            "[plugin/staging #982] {label}: staging op[{p}] byte_len={byte_len} \
             mem_dev={mem_dev:?} dst={dst:?} — issuing host→device upload"
        );
        // SAFETY: the source is a host tensor of `byte_len` contiguous bytes
        // (ORT-provided, contiguous strides); `dst` is device scratch of the
        // same size.
        let src = unsafe { std::slice::from_raw_parts(view.data.0.cast::<u8>(), byte_len) };
        unsafe { staging.copier.copy_host_to_device(src, dst) }
            .map_err(|e| format!("{label}: host→device upload failed: {e}"))?;
        staging_log!("[plugin/staging #982] {label}: op[{p}] host→device upload complete");
        kernel_inputs[p].data = DevicePtr(dst.cast_const());
    }

    Ok(())
}

// ──────────────────────────────────────────────────────────────────────────────
// Governed kernel workspace
// ──────────────────────────────────────────────────────────────────────────────

/// Plan one node's workspace using exact input/output metadata. Step-scoped
/// storage uses a synchronous host Compute loan when registered, otherwise
/// ORT scratch on this node's operand placement. Persistent storage
/// borrows the originating provider's state-owned lane; registered execution
/// ordering and exclusive Compute access permit sequential nodes to share peak
/// capacity without allocating, freeing or issuing quota calls on a warm fit.
///
/// # Safety
/// `api`, `ctx` and placement references must be live for this call. The caller
/// retains exclusive lane access through every kernel use of the returned view.
unsafe fn prepare_workspace<'k>(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    placement: PlacementSources<'_>,
    kernel: &'k dyn Kernel,
    workspace: (
        &WorkspacePlanCache,
        &mut crate::workspace::WorkspaceLane,
        WorkspaceContextKey,
    ),
    operands: (&[TensorView<'_>], &[OutputMetadata<'_>], &[TensorMut<'_>]),
    node_label: impl std::fmt::Display + Copy,
) -> Result<nxrt_ep_api::ResolvedWorkspace<'k>, String> {
    let (plans, lane, context) = workspace;
    let (inputs, outputs, output_views) = operands;
    let preparation: WorkspacePreparation =
        plans.get_or_plan_views(context, inputs, outputs, |metadata| {
            kernel
                .workspace_requirement(metadata, outputs)
                .map_err(|e| format!("{node_label}: workspace_requirement failed: {e}"))
        })?;
    let metadata: smallvec::SmallVec<[TensorMetadata<'_>; 16]> = inputs
        .iter()
        .map(|view| TensorMetadata::new(view.dtype, view.shape, !view.is_absent()))
        .collect();
    let execution_preparation = kernel
        .workspace_requirement_for_execution(
            inputs,
            output_views,
            &metadata,
            outputs,
            Some(preparation),
        )
        .map_err(|cause| {
            format!("{node_label}: execution-time workspace planning failed: {cause}")
        })?;
    let host = if matches!(
        execution_preparation,
        nxrt_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
    ) {
        lane.host_admission_proof()
    } else {
        None
    };
    execution_preparation
        .resolve_execution::<nxrt_ep_api::EpError>(
            kernel,
            inputs,
            host,
            nxrt_ep_api::WorkspaceTightFloor::Unresolved,
            |request| {
                match request {
                    nxrt_ep_api::WorkspaceAdmissionRequest::Fit(requirement) => {
                        prepare_workspace_requirement(
                            api,
                            ctx,
                            placement,
                            lane,
                            requirement,
                            node_label,
                        )
                    }
                    nxrt_ep_api::WorkspaceAdmissionRequest::Tight(minimum) => {
                        lane.replace_tight(minimum).map(Some)
                    }
                    nxrt_ep_api::WorkspaceAdmissionRequest::Upgrade { minimum, preferred } => {
                        lane.try_upgrade(minimum, preferred).map(Some)
                    }
                }
                .map_err(nxrt_ep_api::EpError::KernelFailed)
            },
        )
        .map_err(|cause| format!("{node_label}: workspace binding failed: {cause}"))
}

fn prepare_workspace_requirement(
    api: &ort::OrtApi,
    ctx: *mut ort::OrtKernelContext,
    placement: PlacementSources<'_>,
    lane: &mut crate::workspace::WorkspaceLane,
    requirement: nxrt_ep_api::WorkspaceRequirement,
    node_label: impl std::fmt::Display + Copy,
) -> Result<Option<WorkspaceView>, String> {
    if requirement.capacity.is_empty() {
        return Ok(None);
    }

    let alignment = requirement.alignment;
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(format!(
            "{node_label}: kernel requested workspace alignment {alignment}, \
             which is not a non-zero power of two"
        ));
    }
    let bytes = usize::try_from(requirement.capacity.minimum()).map_err(|_| {
        format!(
            "{node_label}: workspace requirement of {} bytes exceeds usize on this target",
            requirement.capacity.minimum()
        )
    })?;
    if requirement.lifetime == WorkspaceLifetime::SessionPersistent {
        return lane
            .borrow(requirement.capacity, alignment)
            .map(Some)
            .map_err(|error| format!("{node_label}: {error}"));
    }

    if lane.serves_step() {
        return lane
            .borrow_step(requirement.capacity, alignment)
            .map(Some)
            .map_err(|error| format!("{node_label}: {error}"));
    }

    // ORT's non-provider-owned scratch path offers only the correctness
    // minimum. It has no retained owner/range negotiation, so optional-only
    // demand declines here without placement FFI or a transient allocation.
    if bytes == 0 {
        return Ok(None);
    }
    let total =
        workspace_block_bytes(bytes, alignment).map_err(|e| format!("{node_label}: {e}"))?;

    // Placement is resolved *here*, past every gate, and not by the caller.
    // Resolving it costs up to `2n` ORT FFI calls plus `n-1` comparisons, and
    // for a zero-byte requirement or a provider-owned persistent request the
    // answer is never used. Every dispatch used to pay it; now only a dispatch
    // that is actually about to be served does.
    let mem_info = match unsafe { operand_mem_info(api, ctx, placement) } {
        OperandMemInfo::Uniform(ptr) | OperandMemInfo::FromIntermediates(ptr) => ptr,
        OperandMemInfo::Unavailable => {
            return Err(format!(
                "{node_label}: kernel requires {bytes} bytes of {alignment}-byte-aligned \
                 workspace, but the memory device of its operands could not be read, so the \
                 workspace cannot be placed where the kernel runs. Failing closed rather than \
                 handing a device kernel host memory."
            ));
        }
        OperandMemInfo::Divergent { first, other } => {
            return Err(format!(
                "{node_label}: kernel requires {bytes} bytes of {alignment}-byte-aligned \
                 workspace, but its operands do not agree on a memory device: kernel-context \
                 inputs {first} and {other} report different OrtMemoryInfo (CompareMemoryInfo). \
                 The operands therefore do not determine where this kernel's compute runs. \
                 Failing closed rather than guessing a device."
            ));
        }
    };

    let base = unsafe { alloc_scratch(api, ctx, mem_info, total) }
        .map_err(|e| format!("{node_label}: workspace scratch allocation failed: {e}"))?;

    // `alloc_scratch` already rejects a null block, so no second null check
    // here: a duplicated guard reads as two independent defences and is really
    // one, which is worse than none for a reviewer counting them.
    let aligned = align_workspace_window(base as usize, total, bytes, alignment)
        .map_err(|e| format!("{node_label}: {e}"))?;

    if workspace_trace_enabled() {
        eprintln!(
            "{}",
            workspace_trace_line(node_label, base as usize, aligned, bytes, total, alignment)
        );
    }

    Ok(Some(WorkspaceView::new(
        DevicePtrMut(aligned as *mut c_void),
        bytes,
    )))
}

/// `true` when `NXRT_EP_WORKSPACE_TRACE=1` asks every **served** workspace to
/// print the block it was cut from.
///
/// Off by default and read once. The trace exists because two questions about
/// `KernelContext_GetScratchBuffer` can only be answered on a real device, and
/// neither is answerable from a counter: whether ORT hands back the *same*
/// storage on every step (arena-backed and reused) or a fresh block each time,
/// and what alignment the returned block actually has versus the alignment the
/// kernel asked for. Both are properties of the pointer, so the pointer is what
/// gets reported.
fn workspace_trace_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NXRT_EP_WORKSPACE_TRACE").as_deref() == Ok("1"))
}

/// Format one served-workspace trace record.
///
/// Split from the emission site so the format is unit-testable without an ORT
/// kernel context: a reader of the trace is going to compare `block=` across
/// steps and read `block_align=` against `align=`, so both have to be derived
/// here rather than left for the reader to compute.
///
/// `block_align` is the largest power of two that divides the block ORT
/// returned, capped at 4096 — the useful question is "did ORT already meet the
/// kernel's alignment", not the exact 2-adic valuation of the address.
fn workspace_trace_line(
    node_label: impl std::fmt::Display,
    base: usize,
    aligned: usize,
    bytes: usize,
    total: usize,
    alignment: usize,
) -> String {
    let block_align = if base == 0 {
        0
    } else {
        let mut a: usize = 1;
        while a < 4096 && base.is_multiple_of(a << 1) {
            a <<= 1;
        }
        a
    };
    format!(
        "nxrt ep plugin: workspace served node={node_label} bytes={bytes} align={alignment} \
         requested_block={total} block=0x{base:x} block_align={block_align} \
         ptr=0x{aligned:x} skew={}",
        aligned - base
    )
}

/// Bytes to request so that aligning up to `alignment` always lands inside the
/// block. Split out from [`prepare_workspace`] so the overflow behaviour is
/// unit-testable without an ORT kernel context.
fn workspace_block_bytes(bytes: usize, alignment: usize) -> Result<usize, String> {
    bytes.checked_add(alignment - 1).ok_or_else(|| {
        format!("workspace request of {bytes} bytes over-aligned to {alignment} overflows usize")
    })
}

/// Align `base` up to `alignment` and prove the resulting `bytes`-long window
/// lies inside the `total`-byte block starting at `base`.
///
/// Split out from [`prepare_workspace`] so the alignment and overflow rules are
/// unit-testable without an ORT kernel context. Every step is checked: a
/// wrapping add here would hand a kernel a pointer outside the allocation.
fn align_workspace_window(
    base: usize,
    total: usize,
    bytes: usize,
    alignment: usize,
) -> Result<usize, String> {
    let aligned = base
        .checked_add(alignment - 1)
        .map(|a| a & !(alignment - 1))
        .ok_or("aligning workspace pointer overflows usize")?;
    let end = aligned
        .checked_add(bytes)
        .ok_or("workspace end address overflows usize")?;
    let block_end = base
        .checked_add(total)
        .ok_or("workspace block end overflows usize")?;
    if end > block_end {
        return Err(format!(
            "aligned workspace [{aligned:#x}, {end:#x}) escapes the {total}-byte scratch \
             block at {base:#x}"
        ));
    }
    Ok(aligned)
}

/// Compute: execute the kernel(s) for this subgraph.
///
/// For single-node subgraphs (the common case for CPU EP), this calls
/// `kernel.execute_in_context()` once. For multi-node fused subgraphs with
/// a `SubgraphRouting` table, it allocates intermediate buffers, threads them
/// between nodes in topological order, and writes only true subgraph outputs
/// back to ORT.
///
/// # Workspace contract
///
/// Every dispatch plans its exact node input/output metadata once per signature.
/// Step-scoped requests use node-placed ORT scratch; persistent requests use the
/// state-owned provider lane only when execution ordering was registered.
/// Unknown ordering is an actionable error, never a downgrade to ORT scratch.
///
/// Kernels declaring [`WorkspaceRequirement::NONE`] behave exactly as before:
/// `execute_in_context`'s default forwards to `execute`.
///
/// Intermediate buffers keep #832's derivation — the subgraph-level
/// [`device_mem_info`] — deliberately unchanged, since that is the allocation
/// that ran on hardware.
///
/// # Safety
///
/// `info` must be a valid `ExportedComputeInfo*`, `state` from `CreateState`,
/// and `kernel_context` a valid `OrtKernelContext*`.
unsafe extern "C" fn compute_execute(
    info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
    kernel_context: *mut ort::OrtKernelContext,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        crate::dispatch_probe::count(crate::dispatch_probe::Event::ComputeExecute);
        let entry_probe = crate::dispatch_probe::Phase::CallbackEntry.enter();
        if info.is_null() || state.is_null() || kernel_context.is_null() {
            return fail_status("Compute: null argument");
        }

        let exported = unsafe { &*(info.cast::<ExportedComputeInfo>()) };
        // Read once per Compute without locking the retained provider.
        let workspace_context = exported.workspace_context.read();
        // Lock order is compiled info, then state. A kernel panic retires the
        // shared kernel instance for every state, including previously idle ones.
        let _execution = match exported.execution.lock() {
            Ok(execution) => execution,
            Err(_) => {
                return fail_status(
                    "Compute: shared compiled kernels were poisoned by a prior panic; recreate the session before submitting work from any state",
                );
            }
        };
        // Serialize host submission as well as borrowing. Registration proves
        // device ordering separately; this lock is not a completion fence.
        let state = unsafe { &*state.cast::<ComputeState>() };
        let mut state_inner = match state.inner.lock() {
            Ok(inner) => inner,
            Err(_) => {
                return fail_status(
                    "Compute: workspace lane was poisoned by a prior panic; recreate the session before submitting more work",
                );
            }
        };
        let ComputeStateInner {
            workspace: workspace_lane,
            cache: state_cache,
        } = &mut *state_inner;

        if let Err(error) = workspace_lane.begin_compute() {
            workspace_lane.retire(&error);
            return fail_status(&format!("Compute: {error}"));
        }

        // This guard outlives all RunScratch views and host helper work. Only
        // an explicit synchronous host proof allows returning step backing.
        let mut workspace_lane = workspace_lane
            .compute_scope(exported.host_accessible && exported.device_staging.is_none());

        if exported.entries.is_empty() {
            return fail_status("Compute: no kernels compiled for this subgraph");
        }

        staging_log!(
            "[plugin/staging #982] compute_execute enter: entries={} routing={} device_staging={}",
            exported.entries.len(),
            exported.routing.is_some(),
            exported.device_staging.is_some()
        );

        let api = crate::status::host_api();
        if api.is_null() {
            return fail_status("Compute: host ORT API not available");
        }
        let api_ref = unsafe { &*api };

        // Lend ORT's intra-op pool to the kernels for this call. Ours would be
        // a second pool on the same cores, and ORT's workers spin: at
        // `intra_op = 16`, splitting a 1 Mi `Sqrt` across our rayon pool cost
        // 252 -> 777 us against staying serial. Dropped at the end of the
        // call, before `kernel_context` goes away.
        //
        // SAFETY: `kernel_context` is the context ORT handed this call and
        // stays valid until it returns, which is after the guard is dropped.
        let _host_pool = unsafe {
            crate::host_pool::install(api_ref, kernel_context, &exported.host_pool_probe)
        };

        entry_probe.end();

        // One thread-local resolution for the whole `Run`, and the scratch is
        // *borrowed* for its duration rather than moved out and put back. The
        // recycle is the guard's `Drop`, so it happens on every exit -- the
        // early `return`s below included, and an unwinding kernel too.
        let status = with_run_scratch(|scratch| {
            let wide_guard = WideScratchGuard {
                scratch: &mut state_cache.wide_scratch,
            };
            let (
                inputs,
                owned_outputs,
                slot_map,
                shapes,
                mut wide_kernel_inputs,
                mut wide_output_views,
            ) = if exported.uses_state_scratch {
                (
                    &mut wide_guard.scratch.inputs,
                    &mut wide_guard.scratch.owned,
                    &mut wide_guard.scratch.slots,
                    &mut wide_guard.scratch.shapes,
                    Some(&mut wide_guard.scratch.kernel_inputs),
                    Some(&mut wide_guard.scratch.output_views),
                )
            } else {
                (
                    &mut scratch.inputs,
                    &mut scratch.owned,
                    &mut scratch.slots,
                    &mut scratch.shapes,
                    None,
                    None,
                )
            };
            let host_pool = &mut scratch.host_pool;
            let discovered_sources = if !exported.constant_input_slots.is_empty() {
                // SAFETY: `api_ref` and `kernel_context` are live for this Compute.
                unsafe {
                    nxrt_ep_api::abi::resources::ComputeInputSources::discover(
                        api_ref,
                        kernel_context,
                    )
                }
            } else {
                None
            };
            if let Err(e) = unsafe {
                read_inputs_into_with_cache(
                    api_ref,
                    kernel_context,
                    inputs,
                    &exported.constant_input_slots,
                    discovered_sources,
                    &mut state_cache.constant_inputs,
                )
            } {
                return fail_status(&format!("Compute: {e}"));
            }
            let inputs = &*inputs;

            if let Some(routing) = &exported.routing {
                // ── Routed multi-node path ────────────────────────────────────
                // Where a routed subgraph's *intermediates* are allocated.
                //
                // Device memory is not optional: a device kernel handed a host pointer
                // dereferences it as device memory. Host memory is different — the
                // intermediate only has to be readable by the next kernel on this
                // thread, and `KernelContext_GetScratchBuffer` is a much worse way to
                // get it than the Rust allocator. ORT's host scratch goes through an
                // aligned allocation that glibc always services with a fresh `mmap`
                // for buffers of this size, so every intermediate is a new mapping,
                // first-touch page-faulted while the kernel writes it and unmapped at
                // the end of the `Run`. Measured on an 8-node f32 `Relu` chain of
                // 262144 elements (1 MiB per intermediate), one thread: 3246 us
                // through ORT scratch vs 383 us through host buffers, an 8.5x
                // difference on identical kernels, against ORT's own 220 us for the
                // same graph. So: device memory when the resolved memory info is a
                // device, host buffers otherwise.
                //
                // Resolving this costs an ORT memory-info query *per kernel-context
                // input* on every `Run` — four fixed FFI calls on the one-input
                // graphs this path is measured on. When ORT placed this EP's
                // tensors in **host-accessible** memory the answer is always
                // `None`, and it is knowable without asking ORT anything: that is
                // the same flag the factory registers the allocator on, so every
                // `OrtValue` here is host-resident and the intermediates belong in
                // host buffers.
                //
                // The discriminator is deliberately `host_accessible` and *not*
                // `device_staging.is_some()`. The latter tracks
                // `host_to_device_copier()`, which defaults to `None` and which a
                // device EP may legitimately decline, so it would wrongly classify
                // such an EP as host and place its intermediates on the wrong side
                // of the bus. `host_accessible` defaults to the conservative
                // `false`, so anything that has not explicitly declared itself
                // host-placed keeps the full scan.
                //
                // The `debug_assert` re-derives the full answer in unoptimised
                // builds, so a host-accessible EP that ever did see a
                // device-resident input fails loudly in tests instead of silently
                // mis-placing intermediates.
                // Memoises the placement fallback for this `Run` (see
                // `SubgraphFallback`): resolved at most once across all nodes, and
                // not at all unless some node actually reaches it.
                let subgraph_fallback_memo = std::cell::Cell::new(None);

                let intermediate_scratch = if must_scan_for_device_placement(
                    exported.host_accessible,
                    exported.device_staging.as_ref(),
                ) {
                    let scanned = unsafe {
                        device_mem_info(api_ref, kernel_context, exported.device_staging.as_ref())
                    };
                    // The subgraph fallback wants this very resolution. Seed the
                    // memo so a node that reaches it later reuses this scan
                    // instead of repeating it -- which is what the eager
                    // once-per-`Run` version this replaced effectively did.
                    subgraph_fallback_memo.set(Some(scanned.map(|(mem_info, _)| mem_info)));
                    scanned.and_then(|(mem_info, is_device)| is_device.then_some(mem_info))
                } else {
                    debug_assert!(
                        unsafe {
                            device_mem_info(
                                api_ref,
                                kernel_context,
                                exported.device_staging.as_ref(),
                            )
                        }
                        .is_none_or(|(_, is_device)| !is_device),
                        "EP declared host-accessible saw a device-resident kernel-context input; \
                     its routed intermediates would be placed in host memory"
                    );
                    None
                };

                if routing.input_sources.len() != exported.entries.len()
                    || routing.output_sinks.len() != exported.entries.len()
                {
                    return fail_status("Compute: routing table length mismatch with entries");
                }

                // Allocate intermediate buffer slots (uninitialized until written).
                let mut intermediates: Vec<Option<IntermediateBuf>> = (0..routing
                    .num_intermediate_buffers)
                    .map(|_| None)
                    .collect();

                let mut published_outputs = PublishedOrtOutputs::new(&exported.routed_output_slots);

                // Last node that reads each intermediate buffer. A buffer whose
                // last reader has run is dead and its storage can be handed
                // straight back to the next allocation, so a chain of N nodes
                // cycles a couple of buffers instead of touching N fresh ones.
                let (retire_starts, retire_items) = &exported.routed_retirements;

                // Per-node scratch, hoisted so each node reuses the previous
                // node's capacity instead of allocating its own. These were the
                // largest single item in the dispatch allocation table: six of the
                // ~12 allocations per node were these vectors being created and
                // dropped once each.
                //
                // Each is cleared at the top of the iteration that uses it, so a
                // node always starts from empty regardless of how the previous one
                // exited. (Every early exit in this loop is a `return`, so a failed
                // node cannot leak into a later one either way -- the clears are
                // load-bearing for ordinary node-to-node reuse, not for errors.)
                enum RoutedSlotKind {
                    Ort,
                    Buffer,
                    Absent(usize), // index into absent_scratch
                }
                let mut ort_outputs: Vec<crate::kernel_ctx::OwnedOutput> = Vec::new();
                // Stores the *output slot*, not a copy of its shape: cloning the
                // shape cost one more allocation per buffer-bound output, and the
                // shape is already live in `output_shapes` for the whole iteration.
                let mut buf_writes: Vec<(usize, usize, DataType)> = Vec::new();
                let mut absent_scratch: Vec<(usize, Vec<u8>, DataType)> = Vec::new();
                let mut slot_kinds: Vec<RoutedSlotKind> = Vec::new();
                let mut new_bufs: Vec<(usize, IntermediateBuf)> = Vec::new();
                let mut node_ort_operands: Vec<usize> = Vec::new();

                let mapped_sources = std::cell::OnceCell::new();

                for (node_idx, entry) in exported.entries.iter().enumerate() {
                    let node_probe = crate::dispatch_probe::Phase::TensorBind.enter();
                    let sources = &routing.input_sources[node_idx];
                    let sinks = &routing.output_sinks[node_idx];

                    // Gather input views for this node.
                    let mut kernel_inputs: Vec<TensorView<'_>> = Vec::with_capacity(sources.len());
                    for src in sources {
                        match src {
                            NodeInputSource::Ort(i) => {
                                if *i >= inputs.len() {
                                    return fail_status(&format!(
                                        "Compute: routing ORT input {i} out of range"
                                    ));
                                }
                                kernel_inputs.push(inputs[*i].view());
                            }
                            NodeInputSource::Weight(index) => match exported.weights.view(*index) {
                                Ok(view) => kernel_inputs.push(view),
                                Err(error) => return fail_status(&error),
                            },
                            NodeInputSource::Buffer(b) => {
                                let buf = match intermediates.get(*b).and_then(|o| o.as_ref()) {
                                    Some(b) => b,
                                    None => {
                                        return fail_status(&format!(
                                            "Compute: intermediate buffer {b} not yet written"
                                        ));
                                    }
                                };
                                // SAFETY: buf lives for the duration of this loop body.
                                // We extend the lifetime here; the borrow is valid
                                // because intermediates is not mutated while we hold
                                // this view (we only push to kernel_inputs first).
                                let view = buf.view();
                                // Transmute lifetime to 'static so we can store in the
                                // Vec; we ensure the buf outlives this scope.
                                let view: TensorView<'static> =
                                    unsafe { std::mem::transmute(view) };
                                kernel_inputs.push(view);
                            }
                            NodeInputSource::OrtOutput(index) => {
                                let view = match published_outputs.view(*index) {
                                    Ok(view) => view,
                                    Err(error) => return fail_status(&error),
                                };
                                // SAFETY: retained descriptors live through this node;
                                // all input views are dropped before publishing outputs.
                                kernel_inputs.push(unsafe {
                                    std::mem::transmute::<TensorView<'_>, TensorView<'static>>(view)
                                });
                            }
                            NodeInputSource::Absent => {
                                // Absent optional input — provide a null-backed
                                // sentinel TensorView so the kernel can detect it
                                // via `view.is_absent()`.
                                kernel_inputs.push(TensorView::absent(DataType::Undefined));
                            }
                        }
                    }

                    let mapped_slots = entry.kernel.mapped_input_slots();
                    if !mapped_slots.is_empty()
                        && let Some(mapped) = mapped_sources.get_or_init(|| {
                            discovered_sources.or_else(|| {
                                // SAFETY: the API and context are live for this Compute.
                                unsafe {
                                    nxrt_ep_api::abi::resources::ComputeInputSources::discover(
                                        api_ref,
                                        kernel_context,
                                    )
                                }
                            })
                        })
                        && let Err(error) = attach_mapped_inputs(
                            *mapped,
                            mapped_slots,
                            |position| match sources.get(position) {
                                Some(NodeInputSource::Ort(slot)) => Some(*slot),
                                _ => None,
                            },
                            &state_cache.constant_inputs,
                            &mut state_cache.mapped_sources,
                            &mut kernel_inputs,
                        )
                    {
                        return fail_status(&format!("Compute: node {node_idx}: {error}"));
                    }

                    node_probe.end();
                    if matches!(&entry.shape_inference, ShapeInference::KernelSizedOutputs) {
                        let requested_outputs: Vec<bool> = (0..entry.num_outputs)
                            .map(|slot| !entry.absent_output_slots.contains(&slot))
                            .collect();
                        if entry.kernel.kernel_sized_output_policy()
                            == KernelSizedOutputPolicy::DeviceWorkspace
                        {
                            let ort_indices: Vec<Option<usize>> = sources
                                .iter()
                                .map(|source| match source {
                                    NodeInputSource::Ort(index) => Some(*index),
                                    NodeInputSource::Buffer(_)
                                    | NodeInputSource::OrtOutput(_)
                                    | NodeInputSource::Weight(_)
                                    | NodeInputSource::Absent => None,
                                })
                                .collect();
                            if let Some(staging) = exported.device_staging.as_ref() {
                                let output_mem_infos: Vec<*const ort::OrtMemoryInfo> =
                                    ort_outputs.iter().map(|output| output.mem_info).collect();
                                if let Err(error) = unsafe {
                                    stage_host_boundary_inputs(
                                        api_ref,
                                        kernel_context,
                                        staging,
                                        &mut kernel_inputs,
                                        &ort_indices,
                                        &[],
                                        &output_mem_infos,
                                        &format!("Compute: node {node_idx} kernel-sized metadata"),
                                    )
                                } {
                                    return fail_status(&error);
                                }
                            }

                            let plans = match exported.workspace_plan_cache(node_idx) {
                                Some(plans) => plans,
                                None => {
                                    return fail_status(&format!(
                                        "Compute: node {node_idx}: no workspace plan cache for \
                                         kernel-sized device outputs"
                                    ));
                                }
                            };
                            node_ort_operands.clear();
                            node_ort_operands.extend(sources.iter().filter_map(
                                |source| match source {
                                    NodeInputSource::Ort(index) => Some(*index),
                                    NodeInputSource::Buffer(_)
                                    | NodeInputSource::OrtOutput(_)
                                    | NodeInputSource::Weight(_)
                                    | NodeInputSource::Absent => None,
                                },
                            ));
                            let workspace = match unsafe {
                                prepare_workspace(
                                    api_ref,
                                    kernel_context,
                                    PlacementSources {
                                        ort_inputs: OrtOperands::Resolved(&node_ort_operands),
                                        subgraph_fallback: SubgraphFallback {
                                            staging: exported.device_staging.as_ref(),
                                            memo: &subgraph_fallback_memo,
                                        },
                                    },
                                    &*entry.kernel,
                                    (plans, &mut workspace_lane, workspace_context),
                                    (
                                        &kernel_inputs,
                                        &unresolved_workspace_outputs(
                                            &requested_outputs,
                                            &entry.output_dtypes,
                                        ),
                                        &[],
                                    ),
                                    format_args!(
                                        "Compute: node {node_idx} kernel-sized device workspace"
                                    ),
                                )
                            } {
                                Ok(workspace) => workspace,
                                Err(error) => return fail_status(&error),
                            };
                            let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                            let metadata = match run_device_kernel_sized(
                                &*entry.kernel,
                                &kernel_inputs,
                                &requested_outputs,
                                &entry.output_dtypes,
                                workspace.view(),
                                &format!("Compute: node {node_idx}"),
                            ) {
                                Ok(outputs) => outputs,
                                Err(error) => return fail_status(&error),
                            };

                            ort_outputs.clear();
                            new_bufs.clear();
                            slot_kinds.clear();
                            for (slot, output) in metadata.iter().enumerate() {
                                let sink = match sinks.get(slot) {
                                    Some(sink) => sink,
                                    None => {
                                        return fail_status(&format!(
                                            "Compute: device kernel-sized output slot {slot} has \
                                             no sink"
                                        ));
                                    }
                                };
                                let Some(output) = output else {
                                    if !matches!(sink, NodeOutputSink::Absent) {
                                        return fail_status(&format!(
                                            "Compute: absent device kernel-sized slot {slot} has a \
                                             non-absent sink"
                                        ));
                                    }
                                    slot_kinds.push(RoutedSlotKind::Absent(0));
                                    continue;
                                };
                                match sink {
                                    NodeOutputSink::Ort(ort_index) => {
                                        match unsafe {
                                            allocate_output(
                                                api_ref,
                                                kernel_context,
                                                *ort_index,
                                                &output.shape,
                                                output.dtype,
                                                true,
                                            )
                                        } {
                                            Ok(output) => ort_outputs.push(output),
                                            Err(error) => {
                                                return fail_status(&format!(
                                                    "Compute: device kernel-sized output slot \
                                                     {slot} allocation failed: {error}"
                                                ));
                                            }
                                        }
                                        slot_kinds.push(RoutedSlotKind::Ort);
                                    }
                                    NodeOutputSink::Buffer(buffer_index) => {
                                        let mem_info = match intermediate_scratch {
                                            Some(mem_info) => mem_info,
                                            None => {
                                                return fail_status(
                                                    "Compute: device kernel-sized intermediate \
                                                     has no device scratch placement",
                                                );
                                            }
                                        };
                                        let bytes = match nxrt_ir::checked_expected_bytes(
                                            output.dtype,
                                            &output.shape,
                                        ) {
                                            Some(v) => v,
                                            None => {
                                                return fail_status(&format!(
                                                    "Compute: node {node_idx} dynamic output dtype {:?} shape {:?} has unrepresentable storage bytes; reduce output dimensions",
                                                    output.dtype, output.shape
                                                ));
                                            }
                                        };
                                        let strides = match contiguous_strides(&output.shape) {
                                            Ok(v) => v,
                                            Err(e) => {
                                                return fail_status(&format!(
                                                    "Compute: node {node_idx} dynamic output: {e}"
                                                ));
                                            }
                                        };
                                        let scratch = match unsafe {
                                            alloc_scratch(
                                                api_ref,
                                                kernel_context,
                                                mem_info,
                                                bytes.max(1),
                                            )
                                        } {
                                            Ok(scratch) => scratch.cast::<u8>(),
                                            Err(error) => {
                                                return fail_status(&format!(
                                                    "Compute: device kernel-sized intermediate \
                                                     allocation failed: {error}"
                                                ));
                                            }
                                        };
                                        let device = match unsafe {
                                            crate::kernel_ctx::device_from_memory_info(
                                                api_ref,
                                                mem_info,
                                                format_args!(
                                                    "node {node_idx} dynamic intermediate"
                                                ),
                                            )
                                        } {
                                            Ok(device) => device,
                                            Err(error) => return fail_status(&error),
                                        };
                                        new_bufs.push((
                                            *buffer_index,
                                            IntermediateBuf {
                                                byte_offset: 0,
                                                storage: IntermediateStorage::Scratch(scratch),
                                                shape: crate::dim_vec::DimVec::from_slice(
                                                    &output.shape,
                                                ),
                                                strides,
                                                dtype: output.dtype,
                                                device,
                                            },
                                        ));
                                        slot_kinds.push(RoutedSlotKind::Buffer);
                                    }
                                    NodeOutputSink::Absent => {
                                        return fail_status(&format!(
                                            "Compute: present device kernel-sized slot {slot} has \
                                             an absent sink"
                                        ));
                                    }
                                }
                            }

                            let mut ort_iter =
                                ort_outputs.iter_mut().map(|output| output.view_mut());
                            let mut buffer_iter = new_bufs.iter_mut();
                            let output_views: Result<Vec<TensorMut<'_>>, String> = slot_kinds
                                .iter()
                                .map(|kind| match kind {
                                    RoutedSlotKind::Ort => Ok(ort_iter.next().unwrap()),
                                    RoutedSlotKind::Buffer => {
                                        let (_, buffer) = buffer_iter.next().unwrap();
                                        buf_view_mut(buffer)
                                    }
                                    RoutedSlotKind::Absent(_) => Ok(absent_output_view()),
                                })
                                .collect();
                            let mut output_views = match output_views {
                                Ok(views) => views,
                                Err(error) => return fail_status(&format!("Compute: {error}")),
                            };
                            if let Err(error) = entry.kernel.materialize_kernel_sized_device(
                                &kernel_inputs,
                                &mut output_views,
                                nxrt_ep_api::resources::KernelExecutionContext::new(
                                    workspace.view(),
                                    None,
                                ),
                            ) {
                                return fail_status(&format!(
                                    "Compute: device kernel-sized materialization failed: {error}"
                                ));
                            }
                            kernel_probe.end();
                            crate::dispatch_probe::count(
                                crate::dispatch_probe::Event::NodeExecuted,
                            );
                            EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                            drop(kernel_inputs);
                            if let Err(error) = published_outputs.publish(
                                api_ref,
                                exported.host_accessible,
                                sinks,
                                &mut ort_outputs,
                            ) {
                                return fail_status(&error);
                            }
                            for (buffer_index, buffer) in new_bufs.drain(..) {
                                if buffer_index >= intermediates.len() {
                                    return fail_status(&format!(
                                        "Compute: buffer index {buffer_index} out of range"
                                    ));
                                }
                                if let Some(stale) = intermediates[buffer_index].take() {
                                    host_pool.recycle_storage(stale.storage);
                                }
                                intermediates[buffer_index] = Some(buffer);
                            }
                            for &buffer_index in
                                &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                            {
                                if let Some(dead) = intermediates[buffer_index].take() {
                                    host_pool.recycle_storage(dead.storage);
                                }
                            }
                            continue;
                        }

                        let plans = match exported.workspace_plan_cache(node_idx) {
                            Some(plans) => plans,
                            None => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx}: missing workspace plan cache; compile all node workspace plans before execution"
                                ));
                            }
                        };
                        node_ort_operands.clear();
                        node_ort_operands.extend(sources.iter().filter_map(
                            |source| match source {
                                NodeInputSource::Ort(index) => Some(*index),
                                NodeInputSource::Buffer(_)
                                | NodeInputSource::OrtOutput(_)
                                | NodeInputSource::Weight(_)
                                | NodeInputSource::Absent => None,
                            },
                        ));
                        let workspace = match unsafe {
                            prepare_workspace(
                                api_ref,
                                kernel_context,
                                PlacementSources {
                                    ort_inputs: OrtOperands::Resolved(&node_ort_operands),
                                    subgraph_fallback: SubgraphFallback {
                                        staging: exported.device_staging.as_ref(),
                                        memo: &subgraph_fallback_memo,
                                    },
                                },
                                &*entry.kernel,
                                (plans, &mut workspace_lane, workspace_context),
                                (
                                    &kernel_inputs,
                                    &unresolved_workspace_outputs(
                                        &requested_outputs,
                                        &entry.output_dtypes,
                                    ),
                                    &[],
                                ),
                                format_args!(
                                    "Compute: node {node_idx} host-owned dynamic-output workspace"
                                ),
                            )
                        } {
                            Ok(workspace) => workspace,
                            Err(error) => return fail_status(&error),
                        };
                        let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                        let deferred = match run_kernel_sized(
                            exported,
                            &*entry.kernel,
                            &kernel_inputs,
                            &requested_outputs,
                            &entry.output_dtypes,
                            &format!("Compute: node {node_idx}"),
                            workspace.view(),
                        ) {
                            Ok(outputs) => outputs,
                            Err(error) => return fail_status(&error),
                        };
                        kernel_probe.end();

                        ort_outputs.clear();
                        new_bufs.clear();
                        for (out_slot, output) in deferred.into_iter().enumerate() {
                            let sink = match sinks.get(out_slot) {
                                Some(sink) => sink,
                                None => {
                                    return fail_status(&format!(
                                        "Compute: kernel-sized output slot {out_slot} has no sink"
                                    ));
                                }
                            };
                            let Some(output) = output else {
                                if !matches!(sink, NodeOutputSink::Absent) {
                                    return fail_status(&format!(
                                        "Compute: absent kernel-sized output slot {out_slot} has a \
                                         non-absent sink"
                                    ));
                                }
                                continue;
                            };
                            match sink {
                                NodeOutputSink::Ort(ort_idx) => {
                                    let mut ort_output = match unsafe {
                                        allocate_output(
                                            api_ref,
                                            kernel_context,
                                            *ort_idx,
                                            &output.shape,
                                            output.dtype,
                                            !exported.host_accessible
                                                && published_outputs.needs(*ort_idx),
                                        )
                                    } {
                                        Ok(output) => output,
                                        Err(error) => {
                                            return fail_status(&format!(
                                                "Compute: kernel-sized output slot {out_slot} \
                                                 allocation failed: {error}"
                                            ));
                                        }
                                    };
                                    if let Err(error) =
                                        materialize_kernel_sized(&mut ort_output, &output, out_slot)
                                    {
                                        return fail_status(&format!("Compute: {error}"));
                                    }
                                    ort_outputs.push(ort_output);
                                }
                                NodeOutputSink::Buffer(buf_idx) => {
                                    let strides = match contiguous_strides(&output.shape) {
                                        Ok(v) => v,
                                        Err(e) => {
                                            return fail_status(&format!(
                                                "Compute: node {node_idx} output: {e}"
                                            ));
                                        }
                                    };
                                    new_bufs.push((
                                        *buf_idx,
                                        IntermediateBuf {
                                            byte_offset: 0,
                                            storage: IntermediateStorage::returned(output.bytes),
                                            shape: crate::dim_vec::DimVec::from_slice(
                                                &output.shape,
                                            ),
                                            strides,
                                            dtype: output.dtype,
                                            device: DeviceId::cpu(),
                                        },
                                    ));
                                }
                                NodeOutputSink::Absent => {
                                    return fail_status(&format!(
                                        "Compute: present kernel-sized output slot {out_slot} has \
                                         an absent sink"
                                    ));
                                }
                            }
                        }

                        crate::dispatch_probe::count(crate::dispatch_probe::Event::NodeExecuted);
                        EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                        drop(kernel_inputs);
                        if let Err(error) = published_outputs.publish(
                            api_ref,
                            exported.host_accessible,
                            sinks,
                            &mut ort_outputs,
                        ) {
                            return fail_status(&error);
                        }
                        for (buf_idx, buf) in new_bufs.drain(..) {
                            if buf_idx >= intermediates.len() {
                                return fail_status(&format!(
                                    "Compute: buffer index {buf_idx} out of range"
                                ));
                            }
                            if let Some(stale) = intermediates[buf_idx].take() {
                                host_pool.recycle_storage(stale.storage);
                            }
                            intermediates[buf_idx] = Some(buf);
                        }
                        for &buf_idx in
                            &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                        {
                            if let Some(dead) = intermediates[buf_idx].take() {
                                host_pool.recycle_storage(dead.storage);
                            }
                        }
                        continue;
                    }

                    // Infer output shapes.
                    let shape_probe = crate::dispatch_probe::Phase::DispatchLookup.enter();
                    if let Err(e) = infer_entry_shapes(entry, &kernel_inputs, shapes) {
                        return fail_status(&format!("Compute: shape inference failed: {e}"));
                    }
                    let output_shapes = &*shapes;
                    shape_probe.end();

                    // A metadata-only view can take ownership of a contiguous
                    // intermediate when the input has no remaining readers.
                    if let ([NodeOutputSink::Buffer(destination)], [output_shape], [dtype]) = (
                        sinks.as_slice(),
                        output_shapes.as_slice(),
                        entry.output_dtypes.as_slice(),
                    ) && let Some((port, offset)) =
                        entry.kernel.forwarded_input(&kernel_inputs, output_shape)
                        && let (Some(NodeInputSource::Buffer(source)), Some(input)) =
                            (sources.get(port), kernel_inputs.get(port))
                        && source != destination
                        && retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                            .contains(source)
                        && input.dtype == *dtype
                        && input.is_contiguous()
                        && offset.is_multiple_of(dtype.byte_size().max(1))
                        && input.checked_byte_size().is_some_and(|bytes| {
                            nxrt_ir::checked_expected_bytes(*dtype, output_shape)
                                .and_then(|extent| offset.checked_add(extent))
                                .is_some_and(|end| end <= bytes)
                        })
                    {
                        let strides = match contiguous_strides(output_shape) {
                            Ok(strides) => strides,
                            Err(error) => {
                                return fail_status(&format!(
                                    "Compute: cannot forward view at node {node_idx}: {error}"
                                ));
                            }
                        };
                        drop(kernel_inputs);
                        let Some(mut buffer) = intermediates[*source].take() else {
                            return fail_status(&format!(
                                "Compute: view at node {node_idx} has no source buffer {source}"
                            ));
                        };
                        let Some(origin) = buffer.byte_offset.checked_add(offset) else {
                            return fail_status(&format!(
                                "Compute: view offset at node {node_idx} overflows"
                            ));
                        };
                        buffer.byte_offset = origin;
                        buffer.shape = output_shape.clone();
                        buffer.strides = strides;
                        if let Some(stale) = intermediates[*destination].replace(buffer) {
                            host_pool.recycle_storage(stale.storage);
                        }
                        for &retired in
                            &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                        {
                            if let Some(dead) = intermediates[retired].take() {
                                host_pool.recycle_storage(dead.storage);
                            }
                        }
                        continue;
                    }

                    // Execute — dispatch based on sinks.
                    // For outputs going to ORT we allocate via ORT API;
                    // for outputs going to intermediate buffers we allocate on heap;
                    // for absent slots we allocate a scratch buffer.
                    ort_outputs.clear();
                    buf_writes.clear();
                    absent_scratch.clear();
                    slot_kinds.clear();
                    slot_kinds.reserve(sinks.len());

                    // We need to know which output slot → which sink.
                    for (out_slot, shape) in output_shapes.iter().enumerate() {
                        if entry.absent_output_slots.contains(&out_slot) {
                            // Absent output slot — allocate scratch using the
                            // slot's own dtype. Fail closed if unknown.
                            let scratch_dtype = match entry.output_dtypes.get(out_slot).copied() {
                                Some(dt) if dt != DataType::Undefined && dt.byte_size() > 0 => dt,
                                _ => {
                                    return fail_status(&format!(
                                        "Compute: absent output slot {out_slot} has unknown dtype; \
                                     cannot allocate scratch buffer (fail closed)"
                                    ));
                                }
                            };
                            let bytes = match absent_output_scratch_bytes(shape, scratch_dtype) {
                                Ok(bytes) => bytes,
                                Err(reason) => {
                                    return fail_status(&format!(
                                        "Compute: node {node_idx} output slot {out_slot}: {reason}"
                                    ));
                                }
                            };
                            let buf = vec![0u8; bytes];
                            let idx = absent_scratch.len();
                            absent_scratch.push((out_slot, buf, scratch_dtype));
                            slot_kinds.push(RoutedSlotKind::Absent(idx));
                            continue;
                        }
                        let out_dtype = match entry.output_dtypes.get(out_slot).copied() {
                            Some(dt) => dt,
                            None => {
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot} has no declared dtype \
                                 (output_dtypes vec is too short)"
                                ));
                            }
                        };
                        let sink = match sinks.get(out_slot) {
                            Some(s) => s,
                            None => {
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot} has no sink"
                                ));
                            }
                        };
                        match sink {
                            NodeOutputSink::Ort(ort_idx) => {
                                match unsafe {
                                    allocate_output(
                                        api_ref,
                                        kernel_context,
                                        *ort_idx,
                                        shape,
                                        out_dtype,
                                        exported.device_staging.is_some()
                                            || (!exported.host_accessible
                                                && published_outputs.needs(*ort_idx)),
                                    )
                                } {
                                    Ok(out) => ort_outputs.push(out),
                                    Err(e) => {
                                        return fail_status(&format!("Compute: {e}"));
                                    }
                                }
                                slot_kinds.push(RoutedSlotKind::Ort);
                            }
                            NodeOutputSink::Buffer(buf_idx) => {
                                buf_writes.push((*buf_idx, out_slot, out_dtype));
                                slot_kinds.push(RoutedSlotKind::Buffer);
                            }
                            NodeOutputSink::Absent => {
                                // Should not reach here — absent slots are handled
                                // above via absent_output_slots. Defensive fallback:
                                // treat as absent scratch allocation.
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot} has Absent sink \
                                 but was not in absent_output_slots"
                                ));
                            }
                        }
                    }

                    // Stage host-resident boundary inputs onto the device before
                    // this node launches (#982). Buffer/absent operands are skipped
                    // inside the helper (only ORT-bound inputs can be host
                    // boundaries); host-required control operands are excluded.
                    if let Some(staging) = exported.device_staging.as_ref() {
                        let ort_indices: Vec<Option<usize>> = sources
                            .iter()
                            .map(|src| match src {
                                NodeInputSource::Ort(i) => Some(*i),
                                NodeInputSource::Buffer(_)
                                | NodeInputSource::OrtOutput(_)
                                | NodeInputSource::Weight(_)
                                | NodeInputSource::Absent => None,
                            })
                            .collect();
                        let output_mem_infos: Vec<*const ort::OrtMemoryInfo> =
                            ort_outputs.iter().map(|o| o.mem_info).collect();
                        if let Err(e) = unsafe {
                            stage_host_boundary_inputs(
                                api_ref,
                                kernel_context,
                                staging,
                                &mut kernel_inputs,
                                &ort_indices,
                                host_operand_indices(&entry.shape_inference),
                                &output_mem_infos,
                                &format!("Compute: node {node_idx}"),
                            )
                        } {
                            return fail_status(&e);
                        }
                    }

                    // For buffer-sink outputs, allocate the IntermediateBuf and get a
                    // mutable pointer into it. Device EPs take ORT scratch memory so
                    // intermediates live where the kernels execute; host EPs take a
                    // plain host buffer, which is both correct and measurably faster
                    // than ORT's host scratch allocator (see `intermediate_scratch`).
                    // Redundant while `drain(..)` below is the only consumer, and
                    // kept so the invariant survives an early `continue` being
                    // added to this loop.
                    new_bufs.clear();
                    for &(buf_idx, out_slot, dtype) in &buf_writes {
                        let shape = &output_shapes[out_slot];
                        let byte_len = match nxrt_ir::checked_expected_bytes(dtype, shape) {
                            Some(v) => v,
                            None => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx} output {out_slot} dtype {dtype:?} shape {shape:?} has unrepresentable storage bytes; reduce output dimensions"
                                ));
                            }
                        };
                        let strides = match contiguous_strides(shape) {
                            Ok(v) => v,
                            Err(e) => {
                                return fail_status(&format!(
                                    "Compute: node {node_idx} output {out_slot}: {e}"
                                ));
                            }
                        };
                        let (storage, device) = match intermediate_scratch {
                            Some(mem_info) => {
                                match unsafe {
                                    alloc_scratch(api_ref, kernel_context, mem_info, byte_len)
                                } {
                                    Ok(ptr) => {
                                        let device = match unsafe {
                                            crate::kernel_ctx::device_from_memory_info(
                                                api_ref,
                                                mem_info,
                                                format_args!("node {node_idx} intermediate output"),
                                            )
                                        } {
                                            Ok(device) => device,
                                            Err(error) => return fail_status(&error),
                                        };
                                        (IntermediateStorage::Scratch(ptr.cast::<u8>()), device)
                                    }
                                    Err(e) => {
                                        return fail_status(&format!(
                                            "Compute: intermediate scratch alloc failed: {e}"
                                        ));
                                    }
                                }
                            }
                            None => (
                                IntermediateStorage::Host(host_pool.take_intermediate(byte_len)),
                                DeviceId::cpu(),
                            ),
                        };
                        new_bufs.push((
                            buf_idx,
                            IntermediateBuf {
                                byte_offset: 0,
                                storage,
                                // `shape` is borrowed from the reusable buffer,
                                // which the next node overwrites, so the buf
                                // owns a copy. Now an inline copy rather than
                                // an allocation, for a rank that fits.
                                shape: (*shape).clone(),
                                strides,
                                dtype,
                                device,
                            },
                        ));
                    }

                    // Collect all output views using the per-slot view map so
                    // positions stay aligned even when absent slots are present.
                    let absent_shapes: &[crate::dim_vec::DimVec<usize>] = output_shapes;
                    // One entry per *absent* slot, not per output slot. Only
                    // absent slots read these, and a node with an absent output is
                    // the exception, so building them for every output cost an
                    // allocation per output on every node that has none. Each entry
                    // is keyed by the same index that keys `absent_scratch`, where
                    // the slot it belongs to is recorded -- so this stays aligned by
                    // construction rather than by an invariant about emptiness.
                    let absent_strides_storage = match absent_slot_strides(
                        absent_scratch.iter().map(|(slot, _, _)| *slot),
                        absent_shapes,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            return fail_status(&format!("Compute: absent output strides: {e}"));
                        }
                    };
                    // Same stack storage as the single-node path's output views
                    // below, for the same reason and with the same seed. On the
                    // routed path it is paid once per *node* rather than once per
                    // `Run`, so a 100-node graph collected -- and freed -- a
                    // hundred short-lived vectors of views per `Run` for storage
                    // that never outlives the node that built it.
                    let mut inline_views;
                    let mut heap_views;
                    let all_output_views: &mut [TensorMut<'_>] = {
                        // Taken lazily. Collecting these into their own `Vec` and
                        // immediately draining it built a second vector of views per
                        // node, for every node of every `Run`, to hand each view
                        // straight to the map below. The single-node path stopped
                        // doing this; the routed path is where it is paid per node.
                        let mut ort_iter = ort_outputs.iter_mut().map(|o| o.view_mut());
                        let mut buf_iter = new_bufs.iter_mut();
                        let views =
                            slot_kinds
                                .iter()
                                .enumerate()
                                .map(|(slot_idx, kind)| match kind {
                                    RoutedSlotKind::Ort => Ok(ort_iter.next().unwrap()),
                                    RoutedSlotKind::Buffer => {
                                        let (_, buf) = buf_iter.next().unwrap();
                                        buf_view_mut(buf)
                                    }
                                    RoutedSlotKind::Absent(idx) => {
                                        let (_, scratch_buf, dtype) = &mut absent_scratch[*idx];
                                        let shape = &absent_shapes[slot_idx];
                                        let strides = &absent_strides_storage[*idx];
                                        Ok(TensorMut::new(
                                            DevicePtrMut(scratch_buf.as_mut_ptr().cast()),
                                            *dtype,
                                            shape.as_slice(),
                                            strides.as_slice(),
                                            DeviceId::cpu(),
                                        )
                                        .mark_absent())
                                    }
                                });
                        if slot_kinds.len() <= INLINE_OPERANDS {
                            inline_views = std::array::from_fn::<_, INLINE_OPERANDS, _>(|_| {
                                absent_output_view()
                            });
                            // `zip` stops at the shorter side, which is `views`
                            // here -- the seeded tail past `slot_kinds.len()` is
                            // left alone and never handed to the kernel.
                            for (dst, view) in inline_views.iter_mut().zip(views) {
                                *dst = match view {
                                    Ok(view) => view,
                                    Err(error) => return fail_status(&format!("Compute: {error}")),
                                };
                            }
                            &mut inline_views[..slot_kinds.len()]
                        } else {
                            // Unreachable for every op this EP can currently
                            // claim -- four is the widest any of them gets
                            // (`SkipLayerNormalization` and `AttentionStd` are
                            // the ones that reach it), and a node whose shapes
                            // cannot be inferred is declined before it ever
                            // reaches here. `Unique` is not a counter-example
                            // despite also having four: kernel-sized outputs
                            // take the branch above and never arrive. Kept
                            // because that is a fact about today's table rather
                            // than about this code, and because the alternative
                            // to a heap arm is a panic on the first op that adds
                            // a fifth output.
                            crate::dispatch_probe::count(
                                crate::dispatch_probe::Event::DispatchAlloc,
                            );
                            heap_views = match views.collect::<Result<Vec<_>, String>>() {
                                Ok(views) => views,
                                Err(error) => return fail_status(&format!("Compute: {error}")),
                            };
                            &mut heap_views[..]
                        }
                    };

                    let plans = match exported.workspace_plan_cache(node_idx) {
                        Some(plans) => plans,
                        None => {
                            return fail_status(&format!(
                                "Compute: node {node_idx}: no workspace plan cache for this node \
                             (entries and workspace_plans have drifted)"
                            ));
                        }
                    };
                    // This node's own ORT-bound operands — not subgraph input 0.
                    // Resolved lazily inside `prepare_workspace`, so a node that
                    // needs no workspace never queries ORT for placement.
                    node_ort_operands.clear();
                    node_ort_operands.extend(sources.iter().filter_map(|src| match src {
                        NodeInputSource::Ort(i) => Some(*i),
                        NodeInputSource::Buffer(_)
                        | NodeInputSource::OrtOutput(_)
                        | NodeInputSource::Weight(_)
                        | NodeInputSource::Absent => None,
                    }));
                    let workspace = match unsafe {
                        prepare_workspace(
                            api_ref,
                            kernel_context,
                            PlacementSources {
                                ort_inputs: OrtOperands::Resolved(&node_ort_operands),
                                subgraph_fallback: SubgraphFallback {
                                    staging: exported.device_staging.as_ref(),
                                    memo: &subgraph_fallback_memo,
                                },
                            },
                            &*entry.kernel,
                            (plans, &mut workspace_lane, workspace_context),
                            (
                                &kernel_inputs,
                                &workspace_outputs(all_output_views),
                                all_output_views,
                            ),
                            format_args!("Compute: node {node_idx}"),
                        )
                    } {
                        Ok(w) => w,
                        Err(e) => return fail_status(&e),
                    };

                    let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                    if let Err(e) = entry.kernel.execute_in_context(
                        &kernel_inputs,
                        all_output_views,
                        nxrt_ep_api::resources::KernelExecutionContext::new(workspace.view(), None),
                    ) {
                        return fail_status(&format!("Compute: kernel execution failed: {e}"));
                    }
                    kernel_probe.end();
                    crate::dispatch_probe::count(crate::dispatch_probe::Event::NodeExecuted);
                    EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);

                    drop(kernel_inputs);
                    if let Err(error) = published_outputs.publish(
                        api_ref,
                        exported.host_accessible,
                        sinks,
                        &mut ort_outputs,
                    ) {
                        return fail_status(&error);
                    }

                    // Store new intermediate buffers.
                    for (buf_idx, buf) in new_bufs.drain(..) {
                        if buf_idx >= intermediates.len() {
                            return fail_status(&format!(
                                "Compute: buffer index {buf_idx} out of range"
                            ));
                        }
                        if let Some(stale) = intermediates[buf_idx].take() {
                            host_pool.recycle_storage(stale.storage);
                        }
                        intermediates[buf_idx] = Some(buf);
                    }

                    // Retire every buffer this node was the last reader of. Doing
                    // it here — rather than at the end of the subgraph — is what
                    // lets the next node's allocation land on storage that is
                    // still hot in cache.
                    for &buf_idx in
                        &retire_items[retire_starts[node_idx]..retire_starts[node_idx + 1]]
                    {
                        if let Some(dead) = intermediates[buf_idx].take() {
                            host_pool.recycle_storage(dead.storage);
                        }
                    }
                }

                for slot in intermediates.drain(..).flatten() {
                    host_pool.recycle_storage(slot.storage);
                }
            } else if exported.entries.len() == 1 {
                // ── Fast path: single-kernel subgraph ─────────────────────────
                let entry = &exported.entries[0];
                // Reconstruct positional inputs with absent sentinels so the
                // kernel sees the correct arity and position.
                // Fail closed rather than indexing: a slot beyond ORT's input
                // count means the compile-time slot map and the runtime binding
                // disagree, and panicking across the C ABI inside `Compute` turns
                // that into an opaque "internal panic" instead of a diagnosable
                // session error.
                crate::dispatch_probe::count(crate::dispatch_probe::Event::NodeExecuted);
                let bind_probe = crate::dispatch_probe::Phase::TensorBind.enter();
                // Operand views for an ordinary node live on the stack. A
                // `Vec::with_capacity` here was one `malloc`/`free` pair per
                // `Run` -- pure fixed cost -- to hold a handful of `Copy`
                // views that never outlive this block. The `absent` seed is
                // what the unbound-slot arm used to push, so a slot with no
                // ORT input is already correct and the loop leaves it alone.
                let operand_count = entry.input_slots.len();
                let mut inline_inputs;
                let mut heap_inputs: Vec<TensorView<'_>> = Vec::new();
                let kernel_inputs: &mut [TensorView<'_>] = if operand_count <= INLINE_OPERANDS {
                    inline_inputs = [TensorView::absent(DataType::Undefined); INLINE_OPERANDS];
                    &mut inline_inputs[..operand_count]
                } else {
                    crate::dispatch_probe::count(crate::dispatch_probe::Event::DispatchAlloc);
                    heap_inputs = match wide_kernel_inputs.as_deref_mut() {
                        Some(reused) => reuse_empty_vec(std::mem::take(reused)),
                        None => Vec::new(),
                    };
                    heap_inputs.resize(operand_count, TensorView::absent(DataType::Undefined));
                    &mut heap_inputs[..]
                };
                for (position, (dst, slot)) in
                    kernel_inputs.iter_mut().zip(&entry.input_slots).enumerate()
                {
                    // A slot beyond ORT's input count means the compile-time
                    // slot map and the runtime binding disagree; fail closed
                    // rather than index.
                    if let Some(ort_idx) = slot {
                        match inputs.get(*ort_idx) {
                            Some(input) => *dst = input.view(),
                            None => {
                                return fail_status(&format!(
                                    "Compute: input slot {position} maps to ORT input \
                                 {ort_idx}, but ORT bound only {} input(s) to this \
                                 fused node",
                                    inputs.len()
                                ));
                            }
                        }
                    }
                }
                bind_probe.end();
                if matches!(&entry.shape_inference, ShapeInference::KernelSizedOutputs) {
                    let requested_outputs: Vec<bool> = (0..entry.num_outputs)
                        .map(|slot| !entry.absent_output_slots.contains(&slot))
                        .collect();
                    if entry.kernel.kernel_sized_output_policy()
                        == KernelSizedOutputPolicy::DeviceWorkspace
                    {
                        if let Some(staging) = exported.device_staging.as_ref()
                            && let Err(error) = unsafe {
                                stage_host_boundary_inputs(
                                    api_ref,
                                    kernel_context,
                                    staging,
                                    kernel_inputs,
                                    &entry.input_slots,
                                    &[],
                                    &[],
                                    "Compute: node 0 kernel-sized metadata",
                                )
                            }
                        {
                            return fail_status(&error);
                        }
                        let plans = match exported.workspace_plan_cache(0) {
                            Some(plans) => plans,
                            None => {
                                return fail_status(
                                    "Compute: node 0: no workspace plan cache for kernel-sized \
                                     device outputs",
                                );
                            }
                        };
                        let subgraph_fallback_memo = std::cell::Cell::new(None);
                        let workspace = match unsafe {
                            prepare_workspace(
                                api_ref,
                                kernel_context,
                                PlacementSources {
                                    ort_inputs: OrtOperands::Slots(&entry.input_slots),
                                    subgraph_fallback: SubgraphFallback {
                                        staging: exported.device_staging.as_ref(),
                                        memo: &subgraph_fallback_memo,
                                    },
                                },
                                &*entry.kernel,
                                (plans, &mut workspace_lane, workspace_context),
                                (
                                    kernel_inputs,
                                    &unresolved_workspace_outputs(
                                        &requested_outputs,
                                        &entry.output_dtypes,
                                    ),
                                    &[],
                                ),
                                "Compute: node 0 kernel-sized device workspace",
                            )
                        } {
                            Ok(workspace) => workspace,
                            Err(error) => return fail_status(&error),
                        };
                        let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                        let metadata = match run_device_kernel_sized(
                            &*entry.kernel,
                            kernel_inputs,
                            &requested_outputs,
                            &entry.output_dtypes,
                            workspace.view(),
                            "Compute: node 0",
                        ) {
                            Ok(outputs) => outputs,
                            Err(error) => return fail_status(&error),
                        };
                        owned_outputs.reserve(entry.num_outputs);
                        let mut ort_output_index = 0usize;
                        for (slot, output) in metadata.iter().enumerate() {
                            let Some(output) = output else {
                                continue;
                            };
                            match unsafe {
                                allocate_output(
                                    api_ref,
                                    kernel_context,
                                    ort_output_index,
                                    &output.shape,
                                    output.dtype,
                                    true,
                                )
                            } {
                                Ok(output) => owned_outputs.push(output),
                                Err(error) => {
                                    return fail_status(&format!(
                                        "Compute: device kernel-sized output slot {slot} \
                                         allocation failed: {error}"
                                    ));
                                }
                            }
                            ort_output_index += 1;
                        }
                        let mut ort_iter = owned_outputs.iter_mut().map(|output| output.view_mut());
                        let mut output_views: Vec<TensorMut<'_>> = metadata
                            .iter()
                            .map(|output| {
                                if output.is_some() {
                                    ort_iter.next().unwrap()
                                } else {
                                    absent_output_view()
                                }
                            })
                            .collect();
                        if let Err(error) = entry.kernel.materialize_kernel_sized_device(
                            kernel_inputs,
                            &mut output_views,
                            nxrt_ep_api::resources::KernelExecutionContext::new(
                                workspace.view(),
                                None,
                            ),
                        ) {
                            return fail_status(&format!(
                                "Compute: device kernel-sized materialization failed: {error}"
                            ));
                        }
                        kernel_probe.end();
                        EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                        return ok_status();
                    }

                    let plans = match exported.workspace_plan_cache(0) {
                        Some(plans) => plans,
                        None => {
                            return fail_status(
                                "Compute: node 0: missing workspace plan cache; compile the node workspace plan before execution",
                            );
                        }
                    };
                    let subgraph_fallback_memo = std::cell::Cell::new(None);
                    let workspace = match unsafe {
                        prepare_workspace(
                            api_ref,
                            kernel_context,
                            PlacementSources {
                                ort_inputs: OrtOperands::Slots(&entry.input_slots),
                                subgraph_fallback: SubgraphFallback {
                                    staging: exported.device_staging.as_ref(),
                                    memo: &subgraph_fallback_memo,
                                },
                            },
                            &*entry.kernel,
                            (plans, &mut workspace_lane, workspace_context),
                            (
                                kernel_inputs,
                                &unresolved_workspace_outputs(
                                    &requested_outputs,
                                    &entry.output_dtypes,
                                ),
                                &[],
                            ),
                            "Compute: node 0 host-owned dynamic-output workspace",
                        )
                    } {
                        Ok(workspace) => workspace,
                        Err(error) => return fail_status(&error),
                    };
                    let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                    let deferred = match run_kernel_sized(
                        exported,
                        &*entry.kernel,
                        kernel_inputs,
                        &requested_outputs,
                        &entry.output_dtypes,
                        "Compute: node 0",
                        workspace.view(),
                    ) {
                        Ok(outputs) => outputs,
                        Err(error) => return fail_status(&error),
                    };
                    kernel_probe.end();

                    owned_outputs.reserve(entry.num_outputs);
                    let mut ort_out_idx = 0usize;
                    for (slot, output) in deferred.into_iter().enumerate() {
                        let Some(output) = output else {
                            continue;
                        };
                        let mut ort_output = match unsafe {
                            allocate_output(
                                api_ref,
                                kernel_context,
                                ort_out_idx,
                                &output.shape,
                                output.dtype,
                                false,
                            )
                        } {
                            Ok(output) => output,
                            Err(error) => {
                                return fail_status(&format!(
                                    "Compute: kernel-sized output slot {slot} allocation failed: \
                                     {error}"
                                ));
                            }
                        };
                        if let Err(error) = materialize_kernel_sized(&mut ort_output, &output, slot)
                        {
                            return fail_status(&format!("Compute: {error}"));
                        }
                        owned_outputs.push(ort_output);
                        ort_out_idx += 1;
                    }
                    EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                    return ok_status();
                }
                let lookup_probe = crate::dispatch_probe::Phase::DispatchLookup.enter();
                if let Err(e) = infer_entry_shapes(entry, kernel_inputs, shapes) {
                    return fail_status(&format!("Compute: shape inference failed: {e}"));
                }
                let output_shapes = &*shapes;
                lookup_probe.end();
                // Allocate outputs. Absent slots get a local scratch buffer so the
                // kernel sees the full output arity and can index by position,
                // while only present slots are allocated through ORT's kernel
                // context (sequential ORT indices).
                owned_outputs.reserve(entry.num_outputs);
                slot_map.reserve(entry.num_outputs);
                let mut absent_bufs: Vec<Vec<u8>> = Vec::new();
                // Also record the dtype for each absent slot so the TensorMut
                // matches the kernel's element size.
                let mut absent_dtypes: Vec<DataType> = Vec::new();
                let mut ort_out_idx: usize = 0;

                for (out_slot, shape) in output_shapes.iter().enumerate() {
                    if entry.absent_output_slots.contains(&out_slot) {
                        // Absent output slot — allocate scratch buffer using the
                        // slot's own ORT-declared dtype. Fail closed if unknown.
                        let scratch_dtype = match entry.output_dtypes.get(out_slot).copied() {
                            Some(dt) if dt != DataType::Undefined && dt.byte_size() > 0 => dt,
                            _ => {
                                return fail_status(&format!(
                                    "Compute: absent output slot {out_slot} has unknown dtype; \
                                 cannot allocate scratch buffer (fail closed)"
                                ));
                            }
                        };
                        let bytes = match absent_output_scratch_bytes(shape, scratch_dtype) {
                            Ok(bytes) => bytes,
                            Err(reason) => {
                                return fail_status(&format!(
                                    "Compute: output slot {out_slot}: {reason}"
                                ));
                            }
                        };
                        let buf = vec![0u8; bytes];
                        let idx = absent_bufs.len();
                        absent_bufs.push(buf);
                        absent_dtypes.push(scratch_dtype);
                        slot_map.push(SlotKind::Absent(idx));
                        continue;
                    }
                    let out_dtype = match entry.output_dtypes.get(out_slot).copied() {
                        Some(dt) => dt,
                        None => {
                            return fail_status(&format!(
                                "Compute: output slot {out_slot} has no declared dtype \
                             (output_dtypes vec is too short)"
                            ));
                        }
                    };
                    match unsafe {
                        allocate_output(
                            api_ref,
                            kernel_context,
                            ort_out_idx,
                            shape,
                            out_dtype,
                            exported.device_staging.is_some(),
                        )
                    } {
                        Ok(out) => {
                            owned_outputs.push(out);
                            slot_map.push(SlotKind::Ort);
                        }
                        Err(e) => return fail_status(&format!("Compute: {e}")),
                    }
                    ort_out_idx += 1;
                }
                // Stage host-resident boundary inputs onto the device before the
                // kernel launches (#982). No-op for a host EP (device_staging is
                // None) or when every operand already lives where it should.
                if let Some(staging) = exported.device_staging.as_ref() {
                    let output_mem_infos: Vec<*const ort::OrtMemoryInfo> =
                        owned_outputs.iter().map(|o| o.mem_info).collect();
                    if let Err(e) = unsafe {
                        stage_host_boundary_inputs(
                            api_ref,
                            kernel_context,
                            staging,
                            kernel_inputs,
                            &entry.input_slots,
                            host_operand_indices(&entry.shape_inference),
                            &output_mem_infos,
                            "Compute: node 0",
                        )
                    } {
                        return fail_status(&e);
                    }
                }
                // Build output views in node-output order so the kernel sees the
                // full arity including absent scratch slots.
                //
                // The stride storage below exists only to back the absent slots'
                // `TensorMut`s. `absent_slot_strides` builds one entry per *absent*
                // slot, so a node with no absent outputs -- every elementwise op,
                // which is most of what reaches this path -- allocates nothing here.
                let absent_shapes: &[crate::dim_vec::DimVec<usize>] = output_shapes;
                // See the routed path. `slot_map` pushes `Absent(idx)` with
                // increasing `idx`, so filtering it in slot order yields the strides
                // in absent-index order.
                let absent_strides_storage = match absent_slot_strides(
                    slot_map.iter().enumerate().filter_map(|(slot_idx, kind)| {
                        matches!(kind, SlotKind::Absent(_)).then_some(slot_idx)
                    }),
                    absent_shapes,
                ) {
                    Ok(v) => v,
                    Err(e) => return fail_status(&format!("Compute: absent output strides: {e}")),
                };
                // Views of the ORT outputs, in order, taken lazily: collecting them
                // into a `Vec` first and immediately draining it allocated a second
                // vector of views per call for nothing.
                let mut ort_view_iter = owned_outputs.iter_mut().map(|o| o.view_mut());
                // Same stack storage as the operand views above. `TensorMut` is
                // not `Copy` — it is a unique borrow — so the seed is built per
                // slot rather than copied, but it is the same null-backed absent
                // sentinel the `Absent` arm produces and it borrows only empty
                // `'static` slices, so it coerces to this block's lifetime.
                let mut inline_outputs;
                let mut heap_outputs: Vec<TensorMut<'_>> = Vec::new();
                let output_views: &mut [TensorMut<'_>] = if slot_map.len() <= INLINE_OPERANDS {
                    inline_outputs =
                        std::array::from_fn::<_, INLINE_OPERANDS, _>(|_| absent_output_view());
                    &mut inline_outputs[..slot_map.len()]
                } else {
                    crate::dispatch_probe::count(crate::dispatch_probe::Event::DispatchAlloc);
                    heap_outputs = match wide_output_views.as_deref_mut() {
                        Some(reused) => reuse_empty_vec(std::mem::take(reused)),
                        None => Vec::new(),
                    };
                    heap_outputs.resize_with(slot_map.len(), absent_output_view);
                    &mut heap_outputs[..]
                };
                for ((slot_idx, kind), dst) in
                    slot_map.iter().enumerate().zip(output_views.iter_mut())
                {
                    match kind {
                        SlotKind::Ort => {
                            *dst = ort_view_iter.next().unwrap();
                        }
                        SlotKind::Absent(idx) => {
                            let buf = &mut absent_bufs[*idx];
                            let shape = &absent_shapes[slot_idx];
                            let strides = &absent_strides_storage[*idx];
                            let scratch_dtype = absent_dtypes[*idx];
                            *dst = TensorMut::new(
                                DevicePtrMut(buf.as_mut_ptr().cast()),
                                scratch_dtype,
                                shape.as_slice(),
                                strides.as_slice(),
                                DeviceId::cpu(),
                            )
                            .mark_absent();
                        }
                    }
                }
                let workspace = if entry.kernel.uses_workspace() {
                    let plans = match exported.workspace_plan_cache(0) {
                        Some(plans) => plans,
                        None => {
                            return fail_status(
                                "Compute: node 0: no workspace plan cache for this node (entries and \
                         workspace_plans have drifted)",
                            );
                        }
                    };
                    // The single-node subgraph's operands are this node's operands, but
                    // only the present ones are ORT-bound. Placement is resolved lazily
                    // inside `prepare_workspace`, past the zero-byte and lifetime gates.
                    let subgraph_fallback_memo = std::cell::Cell::new(None);
                    let lookup2_probe = crate::dispatch_probe::Phase::DispatchLookup.enter();
                    let resolved = match unsafe {
                        prepare_workspace(
                            api_ref,
                            kernel_context,
                            PlacementSources {
                                ort_inputs: OrtOperands::Slots(&entry.input_slots),
                                subgraph_fallback: SubgraphFallback {
                                    staging: exported.device_staging.as_ref(),
                                    memo: &subgraph_fallback_memo,
                                },
                            },
                            &*entry.kernel,
                            (plans, &mut workspace_lane, workspace_context),
                            (
                                kernel_inputs,
                                &workspace_outputs(output_views),
                                output_views,
                            ),
                            "Compute: node 0",
                        )
                    } {
                        Ok(w) => w,
                        Err(e) => return fail_status(&e),
                    };
                    lookup2_probe.end();
                    Some(resolved)
                } else {
                    None
                };
                let mapped_slots = entry.kernel.mapped_input_slots();
                if !mapped_slots.is_empty()
                    && let Some(sources) = discovered_sources.or_else(|| unsafe {
                        nxrt_ep_api::abi::resources::ComputeInputSources::discover(
                            api_ref,
                            kernel_context,
                        )
                    })
                    && let Err(error) = attach_mapped_inputs(
                        sources,
                        mapped_slots,
                        |position| entry.input_slots.get(position).copied().flatten(),
                        &state_cache.constant_inputs,
                        &mut state_cache.mapped_sources,
                        kernel_inputs,
                    )
                {
                    return fail_status(&format!("Compute: {error}"));
                }
                let kernel_probe = crate::dispatch_probe::Phase::KernelInvoke.enter();
                let exec_result = entry.kernel.execute_in_context(
                    kernel_inputs,
                    output_views,
                    nxrt_ep_api::resources::KernelExecutionContext::new(
                        workspace.as_ref().and_then(|w| w.view()),
                        None,
                    ),
                );
                if let Some(reused) = wide_output_views {
                    *reused = reuse_empty_vec(heap_outputs);
                }
                if let Some(reused) = wide_kernel_inputs {
                    *reused = reuse_empty_vec(heap_inputs);
                }
                if let Err(e) = exec_result {
                    return fail_status(&format!("Compute: kernel execution failed: {e}"));
                }
                kernel_probe.end();
                EXECUTED_NODE_COUNT.fetch_add(1, Ordering::Relaxed);
                // `output_views` borrows `owned_outputs`, so anything that
                // touches the outputs again has to follow its last use. That
                // used to need an explicit `drop` of the owning `Vec`. It no
                // longer does, and not because the storage moved to the stack
                // -- the spill arm is still a `Vec` that owns an allocation and
                // has a `Drop`. It is because `TensorMut` itself has no `Drop`,
                // so dropck never extends the borrow past the last use and NLL
                // ends it at the kernel call above.
            } else {
                return fail_status(
                    "Compute: multi-node subgraph requires SubgraphRouting — \
                 call ExportedComputeInfo::set_routing before registering",
                );
            }

            // Every `TensorView` borrowing the scratch is out of scope by here.
            // Returning it is the guard's business, not this function's.
            ok_status()
        });
        if let Err(error) = workspace_lane.finish() {
            if status.is_null() {
                return fail_status(&error);
            }
            // Preserve the original execution failure while reporting return
            // failure too. Real ORT supplies both status callbacks.
            if let (Some(message), Some(release)) = (api_ref.GetErrorMessage, api_ref.ReleaseStatus)
            {
                crate::dispatch_probe::ort_call();
                let original =
                    unsafe { std::ffi::CStr::from_ptr(message(status)) }.to_string_lossy();
                let combined = fail_status(&format!("{original}; {error}"));
                crate::dispatch_probe::ort_call();
                unsafe { release(status) };
                return combined;
            }
            eprintln!("nxrt ep plugin: {error}; original Compute status is preserved");
        }
        if !status.is_null() {
            workspace_lane.retire("a previous Compute reported an execution, upload or validation error; inspect the original ORT diagnostic");
        }
        status
    }));
    result.unwrap_or_else(|_| fail_status("Compute: internal panic"))
}

fn run_kernel_sized(
    exported: &ExportedComputeInfo,
    kernel: &dyn Kernel,
    inputs: &[TensorView<'_>],
    requested_outputs: &[bool],
    declared_dtypes: &[DataType],
    context: &str,
    workspace: Option<WorkspaceView>,
) -> Result<Vec<Option<KernelSizedOutput>>, String> {
    if kernel.kernel_sized_output_policy() != KernelSizedOutputPolicy::HostOwned {
        return Err(format!(
            "{context}: host-owned kernel-sized dispatch received policy {:?}",
            kernel.kernel_sized_output_policy()
        ));
    }
    if !exported.host_accessible || exported.device_staging.is_some() {
        return Err(format!(
            "{context}: kernel-sized outputs are host-only, but this EP uses device-resident \
             tensors; place this node on a host EP (implicit D2H payload copies are not allowed)"
        ));
    }
    if let Some((slot, input)) = inputs
        .iter()
        .enumerate()
        .find(|(_, input)| !input.is_absent() && !input.device.is_host_accessible())
    {
        return Err(format!(
            "{context}: kernel-sized outputs are host-only, but input slot {slot} is on {:?}; \
             place this node on a host EP",
            input.device
        ));
    }
    if !kernel.has_kernel_sized_outputs() {
        return Err(format!(
            "{context}: shape strategy requires kernel-sized outputs, but the kernel did not opt in"
        ));
    }
    if requested_outputs.len() != declared_dtypes.len() {
        return Err(format!(
            "{context}: output metadata mismatch: {} requested slots but {} declared dtypes",
            requested_outputs.len(),
            declared_dtypes.len()
        ));
    }

    let outputs = kernel
        .execute_kernel_sized(
            inputs,
            requested_outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
        )
        .map_err(|error| format!("{context}: kernel-sized execution failed: {error}"))?;
    validate_kernel_sized_outputs(&outputs, requested_outputs, declared_dtypes, context)?;
    Ok(outputs)
}

fn run_device_kernel_sized(
    kernel: &dyn Kernel,
    inputs: &[TensorView<'_>],
    requested_outputs: &[bool],
    declared_dtypes: &[DataType],
    workspace: Option<WorkspaceView>,
    context: &str,
) -> Result<Vec<Option<KernelSizedOutputMetadata>>, String> {
    if !kernel.has_kernel_sized_outputs()
        || kernel.kernel_sized_output_policy() != KernelSizedOutputPolicy::DeviceWorkspace
    {
        return Err(format!(
            "{context}: device-workspace shape strategy requires an explicitly opted-in device \
             policy"
        ));
    }
    if requested_outputs.len() != declared_dtypes.len() {
        return Err(format!(
            "{context}: output metadata mismatch: {} requested slots but {} declared dtypes",
            requested_outputs.len(),
            declared_dtypes.len()
        ));
    }
    let outputs = kernel
        .prepare_kernel_sized_device(
            inputs,
            requested_outputs,
            nxrt_ep_api::resources::KernelExecutionContext::new(workspace, None),
        )
        .map_err(|error| format!("{context}: device metadata phase failed: {error}"))?;
    validate_kernel_sized_metadata(&outputs, requested_outputs, declared_dtypes, context)?;
    Ok(outputs)
}

fn validate_kernel_sized_metadata(
    outputs: &[Option<KernelSizedOutputMetadata>],
    requested_outputs: &[bool],
    declared_dtypes: &[DataType],
    context: &str,
) -> Result<(), String> {
    if outputs.len() != requested_outputs.len() {
        return Err(format!(
            "{context}: kernel-sized metadata count mismatch: kernel returned {}, node has {} slots",
            outputs.len(),
            requested_outputs.len()
        ));
    }
    for (slot, ((output, &requested), &declared_dtype)) in outputs
        .iter()
        .zip(requested_outputs)
        .zip(declared_dtypes)
        .enumerate()
    {
        match (requested, output) {
            (false, None) => continue,
            (false, Some(_)) => {
                return Err(format!(
                    "{context}: absent output slot {slot} unexpectedly returned device metadata"
                ));
            }
            (true, None) => {
                return Err(format!(
                    "{context}: present output slot {slot} returned no device metadata"
                ));
            }
            (true, Some(output)) => {
                if output.dtype != declared_dtype {
                    return Err(format!(
                        "{context}: kernel-sized output slot {slot} returned dtype {:?}, but the \
                         graph declares {:?}",
                        output.dtype, declared_dtype
                    ));
                }
                if output.dtype == DataType::Undefined || output.dtype.byte_size() == 0 {
                    return Err(format!(
                        "{context}: kernel-sized output slot {slot} has unsupported dtype {:?}",
                        output.dtype
                    ));
                }
                output.shape.iter().try_fold(1usize, |product, &extent| {
                    if extent > i64::MAX as usize {
                        return Err(format!(
                            "{context}: kernel-sized output slot {slot} extent {extent} exceeds \
                             ORT's i64 shape range"
                        ));
                    }
                    product.checked_mul(extent).ok_or_else(|| {
                        format!(
                            "{context}: kernel-sized output slot {slot} shape {:?} overflows usize",
                            output.shape
                        )
                    })
                })?;
            }
        }
    }
    Ok(())
}

fn materialize_kernel_sized(
    output: &mut crate::kernel_ctx::OwnedOutput,
    value: &KernelSizedOutput,
    slot: usize,
) -> Result<(), String> {
    if output.dtype != value.dtype || output.shape.as_slice() != value.shape.as_slice() {
        return Err(format!(
            "kernel-sized output slot {slot} allocation mismatch: ORT returned {:?}{:?}, \
             requested {:?}{:?}",
            output.dtype, output.shape, value.dtype, value.shape
        ));
    }
    if !value.bytes.is_empty() {
        if output.data_ptr.is_null() {
            return Err(format!(
                "kernel-sized output slot {slot} allocation returned a null data pointer for {} \
                 bytes",
                value.bytes.len()
            ));
        }
        // SAFETY: validation proved the source byte length equals the complete
        // tensor byte length, and ORT allocated that exact shape and dtype.
        unsafe {
            std::ptr::copy_nonoverlapping(
                value.bytes.as_ptr(),
                output.data_ptr.cast::<u8>(),
                value.bytes.len(),
            );
        }
    }
    #[cfg(test)]
    KERNEL_SIZED_MATERIALIZATION_COPIES.fetch_add(1, Ordering::Relaxed);
    Ok(())
}

#[cfg(test)]
static KERNEL_SIZED_MATERIALIZATION_COPIES: AtomicUsize = AtomicUsize::new(0);

/// ReleaseState: drop per-session compute state.
///
/// Returns `void` — there is no status channel to surface an error. A panic
/// in the drop path (or any future `ComputeState` extension) must not unwind
/// across the `extern "C"` boundary (undefined behaviour); we catch it here and
/// swallow it, matching the guard pattern in `compute_create_state` and
/// `compute_execute`. This fixes NEW-1 from the EP plugin security audit.
unsafe extern "C" fn compute_release_state(
    _info: *mut ort::OrtNodeComputeInfo,
    state: *mut c_void,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if !state.is_null() {
            unsafe { drop(Box::from_raw(state.cast::<ComputeState>())) };
        }
    }));
    // Panic swallowed: no status channel exists for ReleaseState.
}
