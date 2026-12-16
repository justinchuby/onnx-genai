//! Ownership of a private synchronous Host activation arena.
//!
//! Storage is moved, never length-rewound or reconstructed from cached shapes.
//! The original semantic NodeStateScope is deliberately not part of this
//! capsule: complete decoder undo remains responsible for the real CPU/KV/RNG
//! state. The capability supports explicitly synchronous Host tensor-only
//! execution. Nested/container/captured/device-owner configurations are rejected
//! until their complete storage and retirement contracts are implemented.
use super::*;
use onnx_runtime_ep_api::resources::{ResourceClass, ResourceFunding, ResourceGrant};
use std::mem::{size_of, swap};

/// Retain only the actual original backing of borrowed initializer handles.
/// Inline bytes share their data owner; external aliases share their original
/// admitted map/policy. No model catalog or unrelated map is retained.
struct InitializerOwners {
    _inline: Vec<onnx_runtime_ir::TensorBytes>,
    _external: Vec<onnx_runtime_loader::RetainedExternalMapping>,
}
impl InitializerOwners {
    fn retain(executor: &Executor) -> Result<Self> {
        let count = executor.graph.initializers().len();
        let mut inline = Vec::new();
        let mut external = Vec::new();
        inline.try_reserve_exact(count).map_err(|error| {
            SessionError::Internal(format!(
                "cannot reserve admitted private arena inline owners: {error}"
            ))
        })?;
        external.try_reserve_exact(count).map_err(|error| {
            SessionError::Internal(format!(
                "cannot reserve admitted private arena map owners: {error}"
            ))
        })?;
        for (&value, weight) in executor.graph.initializers() {
            let Some(buffer) = executor
                .buffers
                .get(&value)
                .filter(|buffer| buffer.is_borrowed())
            else {
                continue;
            };
            let pointer = buffer.as_ptr() as usize;
            let end = pointer
                .checked_add(buffer.len())
                .ok_or_else(arena_overflow)?;
            match weight {
                onnx_runtime_ir::WeightRef::Inline(owner) => {
                    if owner.data.as_ptr() as usize != pointer || owner.data.len() < buffer.len() {
                        return Err(SessionError::Internal(format!(
                            "private arena initializer {value:?} does not point into its actual inline data owner; preserve the original session rather than retaining an unrelated catalog"
                        )));
                    }
                    inline.push(owner.data.clone());
                }
                onnx_runtime_ir::WeightRef::External { .. } => {
                    let actual = executor.weights.retained_external_mappings().find(|mapping| {
                        let start = mapping.bytes().as_ptr() as usize;
                        start <= pointer && start.checked_add(mapping.bytes().len()).is_some_and(|limit| end <= limit)
                    }).ok_or_else(|| SessionError::Internal(format!("private arena initializer {value:?} has no original retained mapping for its actual borrowed bytes; bind its admitted source before replay")))?;
                    if !external.iter().any(
                        |owner: &onnx_runtime_loader::RetainedExternalMapping| {
                            owner.identity() == actual.identity()
                        },
                    ) {
                        external.push(actual);
                    }
                }
                onnx_runtime_ir::WeightRef::Unresolved { .. } => {
                    return Err(SessionError::Internal(format!(
                        "private arena initializer {value:?} is unresolved despite a live borrowed buffer; resolve its actual owner before replay"
                    )));
                }
            }
        }
        Ok(Self {
            _inline: inline,
            _external: external,
        })
    }
}

/// Every pointer-bearing ordinary arena container is parked by ownership.
/// Old cache entries stay with this storage; a temporary cache shares only the
/// original registered semantic-state registry and immutable constant owners.
struct HostArenaStorage {
    buffers: FastMap<ValueId, DeviceBuffer>,
    buffer_shapes: FastMap<ValueId, Vec<usize>>,
    buffer_logical_lens: FastMap<ValueId, usize>,
    parked_input_buffers: Vec<(ValueId, DeviceBuffer)>,
    capture_deferred_frees: Vec<DeviceBuffer>,
    views: FastMap<ValueId, ValueView>,
    pinned: FastSet<ValueId>,
    shared_buffers: FastMap<ValueId, Arc<TensorBackingOwner>>,
    sequences: HashMap<ValueId, SequenceValue>,
    optionals: HashMap<ValueId, Option<super::optional_ops::OptionalPayload>>,
    seq_elem_values: HashMap<ValueId, SeqTensor>,
    string_values: HashMap<ValueId, Tensor>,
    if_last_predicate: HashMap<NodeId, bool>,
    subgraph_execs: HashMap<(NodeId, onnx_runtime_ir::GraphAttribute), ChildExecutor>,
    decode_memo: Option<DecodePlanMemo>,
    decode_memo_prev_bindings: Option<HashMap<SymbolId, usize>>,
    decode_memo_resolved: FastMap<ValueId, Vec<usize>>,
    decode_view_plan: Option<DecodeViewPlan>,
    scratch_input_shapes: Vec<Vec<usize>>,
    scratch_input_infos: Vec<InInfo>,
    scratch_input_views: ParkedViewVec<TensorView<'static>>,
    scratch_output_views: ParkedViewVec<TensorMut<'static>>,
    scratch_output_shapes: Vec<Vec<usize>>,
    scratch_output_strides: Vec<SmallVec<[i64; 6]>>,
    scratch_materialized_inputs: Vec<Option<(Vec<u8>, Vec<i64>)>>,
    scratch_external_bindings: ExternalBindings<'static>,
    scratch_resolved_shapes: FastMap<ValueId, Vec<usize>>,
    slot_capture: [SlotCaptureState; DeviceGraphSlot::COUNT],
    workspaces: WorkspaceLane,
    workspace_completion: WorkspaceCompletion,
    workspace_collection_memo: Option<Arc<WorkspaceCollectionMemo>>,
    workspace_refresh: WorkspaceRefreshFrontier,
    cache: KernelCache,
    kernel_bindings: Vec<Option<KernelKey>>,
    decode_memo_enabled: bool,
    decode_view_plan_disabled: bool,
    decode_view_plan_sig_mismatch_streak: u32,
}
impl HostArenaStorage {
    fn empty(executor: &Executor, seed_constants: bool) -> Result<Self> {
        let mut temporary_cache =
            KernelCache::with_node_states(Arc::clone(&executor.cache.node_run_states));
        if seed_constants {
            temporary_cache
                .constant_states
                .try_reserve(executor.cache.constant_states.len())
                .map_err(|error| {
                    SessionError::Internal(format!(
                        "cannot reserve admitted private kernel constant descriptors: {error}"
                    ))
                })?;
            for (&node, states) in &executor.cache.constant_states {
                let clone_state = |source: &ConstantState| -> Result<ConstantState> {
                    let mut flags = Vec::new();
                    flags.try_reserve_exact(source.constant_inputs.len()).map_err(|error| SessionError::Internal(format!("cannot reserve admitted immutable constant flags for node {node:?}: {error}")))?;
                    flags.extend_from_slice(&source.constant_inputs);
                    Ok(ConstantState {
                        constant_inputs: flags,
                        state: Arc::clone(&source.state),
                    })
                };
                temporary_cache.constant_states.insert(
                    node,
                    NodeConstantStates {
                        load_time: states.load_time.as_ref().map(clone_state).transpose()?,
                        kernel: states.kernel.as_ref().map(clone_state).transpose()?,
                    },
                );
            }
        }
        let mut kernel_bindings = Vec::new();
        kernel_bindings
            .try_reserve_exact(executor.plan.len())
            .map_err(|error| {
                SessionError::Internal(format!(
                    "cannot reserve admitted private kernel bindings: {error}"
                ))
            })?;
        kernel_bindings.resize_with(executor.plan.len(), || None);
        Ok(Self {
            buffers: Default::default(),
            buffer_shapes: Default::default(),
            buffer_logical_lens: Default::default(),
            parked_input_buffers: Default::default(),
            capture_deferred_frees: Default::default(),
            views: Default::default(),
            pinned: Default::default(),
            shared_buffers: Default::default(),
            sequences: Default::default(),
            optionals: Default::default(),
            seq_elem_values: Default::default(),
            string_values: Default::default(),
            if_last_predicate: Default::default(),
            subgraph_execs: Default::default(),
            decode_memo: Default::default(),
            decode_memo_prev_bindings: Default::default(),
            decode_memo_resolved: Default::default(),
            decode_view_plan: Default::default(),
            scratch_input_shapes: Default::default(),
            scratch_input_infos: Default::default(),
            scratch_input_views: Default::default(),
            scratch_output_views: Default::default(),
            scratch_output_shapes: Default::default(),
            scratch_output_strides: Default::default(),
            scratch_materialized_inputs: Default::default(),
            scratch_external_bindings: Default::default(),
            scratch_resolved_shapes: Default::default(),
            slot_capture: Default::default(),
            workspaces: WorkspaceLane::private(),
            workspace_completion: Default::default(),
            workspace_collection_memo: Default::default(),
            workspace_refresh: Default::default(),
            cache: temporary_cache,
            kernel_bindings,
            decode_memo_enabled: false,
            decode_view_plan_disabled: true,
            decode_view_plan_sig_mismatch_streak: 0,
        })
    }
    fn park(executor: &mut Executor) -> Result<Self> {
        // All fallible descriptor preparation finishes before the first move.
        let mut parked = Self::empty(executor, true)?;
        parked.restore_original(executor);
        Ok(parked)
    }
    /// Restore the exact old containers. Afterwards `self` owns only storage
    /// built inside the temporary arena and may enter its retirement path.
    fn restore_original(&mut self, executor: &mut Executor) {
        swap(&mut self.buffers, &mut executor.buffers);
        swap(&mut self.buffer_shapes, &mut executor.buffer_shapes);
        swap(
            &mut self.buffer_logical_lens,
            &mut executor.buffer_logical_lens,
        );
        swap(
            &mut self.parked_input_buffers,
            &mut executor.parked_input_buffers,
        );
        swap(
            &mut self.capture_deferred_frees,
            &mut executor.capture_deferred_frees,
        );
        swap(&mut self.views, &mut executor.views);
        swap(&mut self.pinned, &mut executor.pinned);
        swap(&mut self.shared_buffers, &mut executor.shared_buffers);
        swap(&mut self.sequences, &mut executor.sequences);
        swap(&mut self.optionals, &mut executor.optionals);
        swap(&mut self.seq_elem_values, &mut executor.seq_elem_values);
        swap(&mut self.string_values, &mut executor.string_values);
        swap(&mut self.if_last_predicate, &mut executor.if_last_predicate);
        swap(&mut self.subgraph_execs, &mut executor.subgraph_execs);
        swap(&mut self.decode_memo, &mut executor.decode_memo);
        swap(
            &mut self.decode_memo_prev_bindings,
            &mut executor.decode_memo_prev_bindings,
        );
        swap(
            &mut self.decode_memo_resolved,
            &mut executor.decode_memo_resolved,
        );
        swap(&mut self.decode_view_plan, &mut executor.decode_view_plan);
        swap(
            &mut self.scratch_input_shapes,
            &mut executor.scratch_input_shapes,
        );
        swap(
            &mut self.scratch_input_infos,
            &mut executor.scratch_input_infos,
        );
        swap(
            &mut self.scratch_input_views,
            &mut executor.scratch_input_views,
        );
        swap(
            &mut self.scratch_output_views,
            &mut executor.scratch_output_views,
        );
        swap(
            &mut self.scratch_output_shapes,
            &mut executor.scratch_output_shapes,
        );
        swap(
            &mut self.scratch_output_strides,
            &mut executor.scratch_output_strides,
        );
        swap(
            &mut self.scratch_materialized_inputs,
            &mut executor.scratch_materialized_inputs,
        );
        swap(
            &mut self.scratch_external_bindings,
            &mut executor.scratch_external_bindings,
        );
        swap(
            &mut self.scratch_resolved_shapes,
            &mut executor.scratch_resolved_shapes,
        );
        swap(&mut self.slot_capture, &mut executor.slot_capture);
        swap(&mut self.workspaces, &mut executor.workspaces);
        swap(
            &mut self.workspace_completion,
            &mut executor.workspace_completion,
        );
        swap(
            &mut self.workspace_collection_memo,
            &mut executor.workspace_collection_memo,
        );
        swap(&mut self.workspace_refresh, &mut executor.workspace_refresh);
        swap(&mut self.cache, &mut executor.cache);
        swap(&mut self.kernel_bindings, &mut executor.kernel_bindings);
        swap(
            &mut self.decode_memo_enabled,
            &mut executor.decode_memo_enabled,
        );
        swap(
            &mut self.decode_view_plan_disabled,
            &mut executor.decode_view_plan_disabled,
        );
        swap(
            &mut self.decode_view_plan_sig_mismatch_streak,
            &mut executor.decode_view_plan_sig_mismatch_streak,
        );
    }
}

/// A capacity bound for fresh wrapper/container metadata, not an RSS claim for
/// arbitrary provider kernels. Payloads remain owned and funded by their EP.
struct ArenaMetadata {
    _funding: ResourceFunding,
    // Last: every new container associated with this credit dies first.
    _grant: ResourceGrant,
}
fn validate_arena_funding(executor: &Executor, funding: &ResourceFunding) -> Result<()> {
    let proof = executor.ep.host_payload_funding().ok_or_else(|| SessionError::UnsupportedModel { reason: "private Host arena admission requires the actual ordinary Host allocator funding proof; bind managed Host resources before historical replay".into() })?;
    if !funding.matches_host_payload(&proof) {
        return Err(SessionError::Internal("private arena metadata names different Host books/process policy than its actual buffers; use the loaded Session's original Host funding".into()));
    }
    Ok(())
}
impl ArenaMetadata {
    fn prepare(executor: &Executor, funding: &ResourceFunding, bytes: usize) -> Result<Self> {
        validate_arena_funding(executor, funding)?;
        let bytes = u64::try_from(bytes).map_err(|_| SessionError::Internal("private arena metadata capacity exceeds the addressable Host budget; shorten retained history".into()))?;
        let grant = funding.reserve(ResourceClass::StepWorkspace, bytes)?;
        Ok(Self {
            _funding: funding.clone(),
            _grant: grant,
        })
    }
}

/// Borrowed, allocation-free inventory. Unknown ranks are not turned into a
/// guessed descriptor allowance; the constructor must report the missing fact.
struct ArenaInventory {
    values: usize,
    nodes: usize,
    rank_words: usize,
    kernel_shape_words: usize,
    inline_owners: usize,
    constant_flags: usize,
    maximum_runs: usize,
}
fn arena_overflow() -> SessionError {
    SessionError::Internal("private Host arena metadata inventory overflows; shorten replay history or reduce the loaded graph inventory".into())
}
fn plus(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(arena_overflow)
}
fn times(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(arena_overflow)
}
fn table_capacity(count: usize) -> Result<usize> {
    if count == 0 {
        return Ok(0);
    }
    count
        .checked_add(1)
        .and_then(usize::checked_next_power_of_two)
        .and_then(|value| value.checked_mul(2))
        .ok_or_else(arena_overflow)
}
/// Same conservative exposed-capacity envelope as governed Native past maps.
/// std does not expose its internal table layout; this is not exact RSS.
fn table_bytes<K, V>(count: usize) -> Result<usize> {
    let capacity = table_capacity(count)?;
    if capacity == 0 {
        return Ok(0);
    }
    plus(
        times(times(capacity, 2)?, size_of::<(K, V)>())?,
        plus(size_of::<[usize; 4]>(), std::mem::align_of::<(K, V)>() - 1)?,
    )
}
impl ArenaInventory {
    fn borrowed(executor: &Executor, maximum_runs: usize) -> Result<Self> {
        if maximum_runs == 0 {
            return Err(SessionError::Internal("a private arena must name a positive bounded number of actual forwards; skip arena creation when no historical input executes".into()));
        }
        let mut inventory = Self {
            values: 0,
            nodes: executor.graph.nodes().len(),
            rank_words: 0,
            kernel_shape_words: 0,
            inline_owners: 0,
            constant_flags: 0,
            maximum_runs,
        };
        for (id, value) in executor.graph.values().iter() {
            let dtype = value.tensor_dtype();
            if !dtype.is_some_and(|dtype| dtype.bit_size() > 0) {
                return Err(SessionError::UnsupportedModel {
                    reason: format!(
                        "private Host arena value '{}' ({id:?}) has dtype {dtype:?} without a known fixed-width tensor storage contract; provide explicit tensor element metadata, or use ordinary Session execution for variable-width values until their complete governed arena ownership is implemented",
                        value.name.as_deref().unwrap_or("<unnamed>")
                    ),
                });
            }
            let shape = value.tensor_shape().ok_or_else(|| SessionError::UnsupportedModel { reason: format!("private Host arena has no complete tensor-rank metadata for value '{}' ({id:?}); provide fixed-width tensor facts before admitting its descriptor storage", value.name.as_deref().unwrap_or("<unnamed>")) })?;
            inventory.values = plus(inventory.values, 1)?;
            inventory.rank_words = plus(inventory.rank_words, shape.len())?;
        }
        for (_, node) in executor.graph.nodes().iter() {
            for input in node.inputs().iter().flatten() {
                let rank = executor
                    .graph
                    .value(*input)
                    .tensor_shape()
                    .ok_or_else(|| SessionError::UnsupportedModel {
                        reason: format!(
                            "private kernel input {input:?} of node {:?} has no rank fact",
                            node.id()
                        ),
                    })?
                    .len();
                inventory.kernel_shape_words = plus(
                    inventory.kernel_shape_words,
                    plus(size_of::<Vec<usize>>(), times(rank, size_of::<usize>())?)?,
                )?;
            }
        }
        inventory.inline_owners = executor.graph.initializers().len();
        for states in executor.cache.constant_states.values() {
            for state in [states.load_time.as_ref(), states.kernel.as_ref()]
                .into_iter()
                .flatten()
            {
                inventory.constant_flags =
                    plus(inventory.constant_flags, state.constant_inputs.len())?;
            }
        }
        Ok(inventory)
    }
    fn descriptor_bytes(&self) -> Result<usize> {
        let mut bytes = plus(
            size_of::<HostArenaStorage>(),
            plus(size_of::<InitializerOwners>(), size_of::<ArenaMetadata>())?,
        )?;
        bytes = plus(
            bytes,
            times(
                self.inline_owners,
                size_of::<onnx_runtime_ir::TensorBytes>()
                    + size_of::<onnx_runtime_loader::RetainedExternalMapping>(),
            )?,
        )?;
        bytes = plus(bytes, self.constant_flags)?;
        bytes = plus(bytes, times(self.nodes, size_of::<Option<KernelKey>>())?)?;
        bytes = plus(bytes, table_bytes::<ValueId, DeviceBuffer>(self.values)?)?;
        bytes = plus(bytes, table_bytes::<ValueId, Vec<usize>>(self.values)?)?;
        bytes = plus(bytes, table_bytes::<ValueId, ValueView>(self.values)?)?;
        bytes = plus(bytes, table_bytes::<ValueId, ()>(self.values)?)?;
        bytes = plus(
            bytes,
            times(table_bytes::<ValueId, ExternalValue>(self.values)?, 2)?,
        )?;
        // Buffer shapes, resolved shapes, view shape/strides, external geometry
        // and per-node input/output scratch are distinct descriptor backings.
        let shape_vecs = times(self.rank_words, size_of::<usize>() + size_of::<i64>())?;
        bytes = plus(bytes, times(shape_vecs, 4)?)?;
        let variants = times(self.nodes, self.maximum_runs)?;
        bytes = plus(bytes, table_bytes::<KernelKey, CachedKernel>(variants)?)?;
        bytes = plus(
            bytes,
            table_bytes::<KernelKey, std::sync::atomic::AtomicU64>(variants)?,
        )?;
        bytes = plus(
            bytes,
            table_bytes::<NodeId, NodeConstantStates>(self.nodes)?,
        )?;
        // Cache keys occur in entries, LRU metadata, and one bounded eviction
        // scratch collection. Their nested shape vectors are real new copies.
        bytes = plus(
            bytes,
            times(times(self.kernel_shape_words, self.maximum_runs)?, 3)?,
        )?;
        Ok(bytes)
    }
}

/// A non-cloneable storage-isolation ticket. It is not semantic decoder undo.
/// Forgetting it leaves the owning session unavailable to ordinary execution;
/// the session retains both arenas until its explicit cleanup or final Drop.
#[must_use = "restore the original Host arena after every private invocation outcome"]
pub struct HostArenaTicket {
    executor: ExecutorInstanceId,
    nonce: std::num::NonZeroU64,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ArenaPhase {
    Active,
    Failed,
    Retiring,
    Poisoned,
}
struct HostArenaContents {
    parked: HostArenaStorage,
    _initializers: InitializerOwners,
    provider: Arc<dyn ExecutionProvider>,
}
pub(super) struct HostArenaState {
    nonce: std::num::NonZeroU64,
    phase: ArenaPhase,
    permitted: bool,
    runs: usize,
    maximum_runs: usize,
    contents: Option<HostArenaContents>,
}
/// The credit is outside the heap allocation it admits. Successful retirement
/// destroys all contents, deallocates the State box, then releases this credit.
/// An unsettled provider retains the complete original unresolved owner.
pub(super) struct HostArenaOwner {
    backing: Option<Box<HostArenaState>>,
    metadata: Option<ArenaMetadata>,
}
impl HostArenaOwner {
    fn new(state: HostArenaState, metadata: ArenaMetadata) -> Self {
        Self {
            backing: Some(Box::new(state)),
            metadata: Some(metadata),
        }
    }
}
impl std::ops::Deref for HostArenaOwner {
    type Target = HostArenaState;
    fn deref(&self) -> &Self::Target {
        self.backing
            .as_deref()
            .expect("armed arena owner retains its state")
    }
}
impl std::ops::DerefMut for HostArenaOwner {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.backing
            .as_deref_mut()
            .expect("armed arena owner retains its state")
    }
}
impl Drop for HostArenaOwner {
    fn drop(&mut self) {
        let Some(backing) = self.backing.take() else {
            return;
        };
        if backing.contents.is_some() {
            // No fence proof: retain the actual Box, all contents and the credit
            // as one unresolved owner. Neither a partial clear nor a refund.
            std::mem::forget(backing);
            std::mem::forget(self.metadata.take());
            #[cfg(test)]
            arena_owner_drop_phase("unresolved-owner-retained");
            return;
        }
        drop(backing);
        #[cfg(test)]
        arena_owner_drop_phase("state-box-deallocated");
        drop(self.metadata.take());
        #[cfg(test)]
        arena_owner_drop_phase("metadata-credit-released");
    }
}
#[cfg(test)]
type ArenaDropObserver = Box<dyn Fn(&'static str)>;
#[cfg(test)]
thread_local! {
    static ARENA_OWNER_DROP_OBSERVER: std::cell::RefCell<Option<ArenaDropObserver>> = const { std::cell::RefCell::new(None) };
}
#[cfg(test)]
fn arena_owner_drop_phase(phase: &'static str) {
    ARENA_OWNER_DROP_OBSERVER.with(|observer| {
        if let Some(observer) = observer.borrow().as_ref() {
            observer(phase);
        }
    });
}
#[cfg(test)]
pub(super) fn observe_arena_owner_drop(observer: ArenaDropObserver) -> impl Drop {
    struct Observer;
    impl Drop for Observer {
        fn drop(&mut self) {
            ARENA_OWNER_DROP_OBSERVER.with(|slot| {
                slot.borrow_mut().take();
            });
        }
    }
    ARENA_OWNER_DROP_OBSERVER.with(|slot| {
        assert!(
            slot.borrow().is_none(),
            "arena drop observer already active"
        );
        *slot.borrow_mut() = Some(observer);
    });
    Observer
}

fn private_error(reason: impl Into<String>) -> SessionError {
    SessionError::Internal(reason.into())
}
impl Executor {
    pub(super) fn supports_synchronous_host_storage(&self) -> bool {
        self.ep.device_id().is_host_accessible()
            && self.heterogeneous.is_none()
            && self.ep.synchronous_host_workspace().is_some()
    }
    pub(super) fn validate_temporary_host_arena(&self) -> Result<()> {
        if !self.supports_synchronous_host_storage() {
            return Err(SessionError::UnsupportedModel { reason: "private activation arenas require one explicitly synchronous Host provider; use a provider advertising synchronous Host execution and its actual managed funding".into() });
        }
        if self.temporary_host_arena.is_some() {
            return Err(private_error(
                "this executor already has an active or failed private Host arena; restore its owning ticket or reload the invalid session",
            ));
        }
        if self.pin_workspace_lane
            || self.parent_workspace_policy.is_some()
            || matches!(
                self.workspace_replacement(),
                WorkspaceReplacement::CapturePinned
            )
        {
            return Err(SessionError::UnsupportedModel { reason: "private Host storage cannot detach a captured/pinned or parent-borrowed workspace lane; end those loans before historical replay".into() });
        }
        // One allocation-free eligibility rule is used by readiness and begin.
        for &value in self.graph.initializers().keys() {
            if self.graph.inputs().contains(&value) || self.graph.value(value).producer().is_some()
            {
                return Err(SessionError::UnsupportedModel {
                    reason: format!(
                        "private Host arena initializer '{}' ({value:?}) is overridable or writable; use ordinary Session execution, or implement complete owned default staging before historical replay",
                        self.graph
                            .value(value)
                            .name
                            .as_deref()
                            .unwrap_or("<unnamed>")
                    ),
                });
            }
        }
        if !self.graph.subgraphs().is_empty()
            || !self.subgraph_execs.is_empty()
            || !self.sequence_values.is_empty()
            || !self.optional_values.is_empty()
            || !self.shared_buffers.is_empty()
        {
            return Err(SessionError::UnsupportedModel { reason: "complete private arena isolation for nested/container/shared-element owners is not implemented yet; preserve the original target rather than treating an address-only scoped run as full ownership restoration".into() });
        }
        if !self.parked_input_buffers.is_empty() || !self.capture_deferred_frees.is_empty() {
            return Err(private_error(
                "private Host arena preparation found live input/capture loans; finish the original invocation and retain its actual owners before replay",
            ));
        }
        Ok(())
    }
    pub(crate) fn validate_temporary_host_arena_funding(
        &self,
        funding: &ResourceFunding,
    ) -> Result<()> {
        self.validate_temporary_host_arena()?;
        ArenaInventory::borrowed(self, 1)?;
        validate_arena_funding(self, funding)
    }
    pub(crate) fn begin_temporary_host_arena(
        &mut self,
        funding: &ResourceFunding,
        maximum_runs: usize,
    ) -> Result<HostArenaTicket> {
        self.validate_temporary_host_arena()?;
        let inventory = ArenaInventory::borrowed(self, maximum_runs)?;
        // Admission precedes every fresh wrapper, cloned flag vector and map.
        let bytes = inventory
            .descriptor_bytes()?
            .checked_add(
                size_of::<HostArenaState>()
                    + size_of::<HostArenaOwner>()
                    + size_of::<HostArenaStorage>()
                    + size_of::<HostArenaTicket>(),
            )
            .ok_or_else(arena_overflow)?;
        let metadata = ArenaMetadata::prepare(self, funding, bytes)?;
        let initializers = InitializerOwners::retain(self)?;
        self.finish_device_validation_boundary()?;
        self.restore_completed_workspaces();
        // Prepare read-only aliases while their original owning arena is still
        // installed. Graph-input initializers can be overwritten and therefore
        // require a separate owned-staging implementation, never this alias.
        let mut aliases = FastMap::default();
        let mut alias_shapes = FastMap::default();
        aliases
            .try_reserve(self.graph.initializers().len())
            .map_err(|error| {
                private_error(format!(
                    "cannot reserve admitted initializer aliases: {error}"
                ))
            })?;
        alias_shapes
            .try_reserve(self.graph.initializers().len())
            .map_err(|error| {
                private_error(format!(
                    "cannot reserve admitted initializer shape descriptors: {error}"
                ))
            })?;
        for &value in self.graph.initializers().keys() {
            if let Some(buffer) = self.buffers.get(&value) {
                // SAFETY: this is an immutable, producer-less initializer. Its
                // actual old buffer is moved into parked storage below and is
                // never retired until these aliases have left the temporary
                // arena. Only each actual inline data/mapping owner is retained too.
                let alias = unsafe {
                    DeviceBuffer::from_borrowed_parts(
                        buffer.as_ptr() as *mut std::ffi::c_void,
                        buffer.device(),
                        buffer.len(),
                        buffer.alignment(),
                    )
                };
                aliases.insert(value, alias);
                if let Some(shape) = self.buffer_shapes.get(&value) {
                    let mut copied = Vec::new();
                    copied.try_reserve_exact(shape.len()).map_err(|error| {
                        private_error(format!(
                            "cannot reserve admitted initializer {value:?} shape: {error}"
                        ))
                    })?;
                    copied.extend_from_slice(shape);
                    alias_shapes.insert(value, copied);
                }
            }
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let nonce = NEXT.try_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |value| value.checked_add(1)).map_err(|_| private_error("private Host arena identity space exhausted; reload the session instead of accepting a stale ticket"))?;
        let nonce = std::num::NonZeroU64::new(nonce).ok_or_else(|| {
            private_error(
                "private Host arena issued a zero identity; preserve original owners and reload",
            )
        })?;
        // Allocate the owner envelope before moving any ordinary storage.
        let mut frame = HostArenaOwner::new(
            HostArenaState {
                nonce,
                phase: ArenaPhase::Active,
                permitted: false,
                runs: 0,
                maximum_runs,
                contents: None,
            },
            metadata,
        );
        let parked = HostArenaStorage::park(self)?;
        // No Result-producing operation follows ownership transfer.
        self.buffers = aliases;
        self.buffer_shapes = alias_shapes;
        frame.contents = Some(HostArenaContents {
            parked,
            _initializers: initializers,
            provider: Arc::clone(&self.ep),
        });
        self.temporary_host_arena = Some(frame);
        Ok(HostArenaTicket {
            executor: self.instance_id,
            nonce,
        })
    }
    pub(super) fn ensure_arena_execution_access(&self) -> Result<()> {
        if let Some(frame) = &self.temporary_host_arena
            && (!frame.permitted || frame.phase != ArenaPhase::Active)
        {
            return Err(private_error(
                "ordinary execution cannot reuse an active or failed private Host arena; complete the owning storage ticket and full semantic undo, or reload the invalid generation",
            ));
        }
        Ok(())
    }
    pub(crate) fn ensure_original_host_arena(&self) -> Result<()> {
        if self.temporary_host_arena.is_some() {
            return Err(private_error(
                "the original Host arena is not restored; no CPU/kernel state write or generation reuse is permitted until complete private cleanup succeeds",
            ));
        }
        Ok(())
    }
    pub(super) fn in_private_host_arena(&self) -> bool {
        self.temporary_host_arena
            .as_ref()
            .is_some_and(|frame| frame.phase == ArenaPhase::Active && frame.permitted)
    }
    pub(super) fn mark_private_tensor(&self, mut tensor: Tensor) -> Tensor {
        if self.in_private_host_arena() {
            tensor.require_backing_release();
        }
        tensor
    }
    fn enter_private_host_arena(&mut self, ticket: &HostArenaTicket) -> Result<()> {
        if ticket.executor != self.instance_id {
            return Err(private_error(
                "private Host arena ticket belongs to another actual executor; preserve both original owners",
            ));
        }
        let frame = self.temporary_host_arena.as_mut().ok_or_else(|| private_error("private Host arena ticket is stale or already restored; prepare a new complete boundary"))?;
        if frame.nonce != ticket.nonce
            || frame.phase != ArenaPhase::Active
            || frame.permitted
            || frame.runs >= frame.maximum_runs
        {
            return Err(private_error(
                "private Host arena ticket is stale, failed, reentrant, or exceeds its pre-admitted forward count; abort this complete generation",
            ));
        }
        frame.runs += 1;
        frame.permitted = true;
        Ok(())
    }
    pub(crate) fn run_in_temporary_host_arena(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
    ) -> Result<Vec<Tensor>> {
        self.enter_private_host_arena(ticket)?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_scoped_host_inputs(inputs)
        }));
        if let Some(frame) = self.temporary_host_arena.as_mut() {
            frame.permitted = false;
            if !matches!(&result, Ok(Ok(_))) {
                frame.phase = ArenaPhase::Failed;
            }
        }
        match result {
            Ok(result) => result,
            Err(payload) => {
                let message = if let Some(message) = payload.downcast_ref::<String>() {
                    message.clone()
                } else if let Some(message) = payload.downcast_ref::<&str>() {
                    (*message).to_owned()
                } else {
                    "non-string Rust panic".into()
                };
                Err(private_error(format!(
                    "private synchronous Host execution panicked: {message}; restore the complete owning arena and semantic boundary before reuse"
                )))
            }
        }
    }
    pub(crate) fn run_in_temporary_host_arena_with_bindings(
        &mut self,
        ticket: &HostArenaTicket,
        inputs: &[(&str, crate::HostTensorRef<'_>)],
        bindings: &mut [DeviceIoBinding],
    ) -> Result<crate::DeviceBindingOutputs> {
        self.enter_private_host_arena(ticket)?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.run_scoped_host_inputs_with_device_bindings(inputs, bindings)
        }));
        if let Some(frame) = self.temporary_host_arena.as_mut() {
            frame.permitted = false;
            if !matches!(&result, Ok(Ok(_))) {
                frame.phase = ArenaPhase::Failed;
            }
        }
        match result {
            Ok(result) => result,
            Err(payload) => {
                let message = if let Some(message) = payload.downcast_ref::<String>() {
                    message.clone()
                } else if let Some(message) = payload.downcast_ref::<&str>() {
                    (*message).to_owned()
                } else {
                    "non-string Rust panic".into()
                };
                Err(private_error(format!(
                    "private Host/device-bound execution panicked: {message}; restore both real state owners before reuse"
                )))
            }
        }
    }
}

impl Executor {
    /// Consume the original executor-bound ticket. The original containers are
    /// restored by move even when retiring temporary ownership fails; a failed
    /// retirement nevertheless keeps the generation unavailable for reuse.
    pub(crate) fn finish_temporary_host_arena(&mut self, ticket: HostArenaTicket) -> Result<()> {
        let frame = self.temporary_host_arena.as_ref().ok_or_else(|| {
            private_error(
                "private arena finish has no active owner; do not reuse a consumed ticket",
            )
        })?;
        if ticket.executor != self.instance_id || ticket.nonce != frame.nonce || frame.permitted {
            return Err(private_error(
                "private arena finish received a foreign, stale, or currently executing ticket; preserve the actual original owner",
            ));
        }
        self.finish_private_host_arena()
    }
    pub(super) fn finish_private_host_arena(&mut self) -> Result<()> {
        let Some(mut frame) = self.temporary_host_arena.take() else {
            return Ok(());
        };
        if frame.phase == ArenaPhase::Poisoned {
            self.temporary_host_arena = Some(frame);
            return Err(private_error(
                "private Host arena retirement failed permanently; this session cannot be reused and unsettled backing remains charged; fix the provider failure and restart the runtime process before reclaiming that capacity",
            ));
        }
        frame.phase = ArenaPhase::Retiring;
        let contents = frame
            .contents
            .as_mut()
            .expect("armed private arena owns its complete storage");
        contents.parked.restore_original(self);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            // No owner is released until the actual synchronous provider fence
            // succeeds. This also covers callbacks which returned an error.
            cleanup_provider_call(
                contents.provider.as_ref(),
                "synchronizing private Host arena retirement",
                || contents.provider.sync(),
            )?;
            let mut failure = None;
            // A borrowed initializer handle is not an owner. Marking retirement
            // intent on a fresh buffer never changes the old parked allocation.
            for (_, mut buffer) in contents.parked.buffers.drain() {
                buffer.require_backing_release();
                if let Err(error) = cleanup_provider_call(
                    contents.provider.as_ref(),
                    "releasing fresh private arena buffer",
                    || contents.provider.deallocate(buffer),
                ) {
                    record_cleanup_error(&mut failure, error);
                }
            }
            for (_, mut buffer) in contents.parked.parked_input_buffers.drain(..) {
                buffer.require_backing_release();
                if let Err(error) = cleanup_provider_call(
                    contents.provider.as_ref(),
                    "releasing private arena input staging",
                    || contents.provider.deallocate(buffer),
                ) {
                    record_cleanup_error(&mut failure, error);
                }
            }
            for mut buffer in contents.parked.capture_deferred_frees.drain(..) {
                buffer.require_backing_release();
                if let Err(error) = cleanup_provider_call(
                    contents.provider.as_ref(),
                    "releasing private arena deferred staging",
                    || contents.provider.deallocate(buffer),
                ) {
                    record_cleanup_error(&mut failure, error);
                }
            }
            if let Err(error) = contents
                .parked
                .workspaces
                .retire_private(contents.provider.as_ref())
            {
                record_cleanup_error(&mut failure, error);
            }
            contents.parked.cache.entries.clear();
            contents.parked.string_values.clear();
            contents.parked.seq_elem_values.clear();
            contents.parked.shared_buffers.clear();
            if let Err(error) = cleanup_provider_call(
                contents.provider.as_ref(),
                "settling private Host arena releases",
                || contents.provider.wait_for_deferred_releases(),
            ) {
                record_cleanup_error(&mut failure, error);
            }
            match failure {
                Some(error) => Err(error.into()),
                None => Ok(()),
            }
        }));
        match outcome {
            Ok(Ok(())) => {
                // Backing and all its containers precede the metadata grant.
                drop(frame.contents.take());
                Ok(())
            }
            failure => {
                frame.phase = ArenaPhase::Poisoned;
                self.temporary_host_arena = Some(frame);
                match failure {
                    Ok(Err(error)) => Err(error),
                    Err(payload) => {
                        let reason = payload
                            .downcast_ref::<String>()
                            .map(String::as_str)
                            .or_else(|| payload.downcast_ref::<&str>().copied())
                            .unwrap_or("non-string Rust panic");
                        Err(private_error(format!(
                            "retiring private Host arena panicked: {reason}; actual unsettled owners remain charged and this generation is invalid"
                        )))
                    }
                    Ok(Ok(())) => unreachable!(),
                }
            }
        }
    }
}
