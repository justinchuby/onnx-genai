use std::sync::{Mutex, PoisonError};

use onnx_runtime_ep_api::WorkspaceContextKey;
use onnx_runtime_ep_api::kernel::{OutputMetadata, TensorMetadata, WorkspacePreparation};
use onnx_runtime_ep_api::tensor::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, DeviceId};

use super::*;

/// The storage authority of one routed intermediate. Returned output owners
/// are immutable inputs to later nodes, never scratch or writable pool entries.
pub(crate) enum IntermediateStorage {
    Host(Vec<u8>),
    Returned(onnx_runtime_ep_api::HostOutputBytes),
    Scratch(*mut u8),
}
impl IntermediateStorage {
    pub(super) fn returned(bytes: onnx_runtime_ep_api::HostOutputBytes) -> Self {
        match bytes.try_into_vec() {
            Ok(bytes) => Self::Host(bytes),
            Err(owner) => Self::Returned(owner),
        }
    }
}

/// Routed intermediate metadata and its single storage authority. Scratch is
/// borrowed from ORT for this Compute call; host vectors and returned owners
/// are released or recycled only after their last consumer finishes.
pub(crate) struct IntermediateBuf {
    pub(crate) storage: IntermediateStorage,
    pub(super) byte_offset: usize,
    /// Inline rather than `Vec` because every buffer-sink output built one of
    /// each per node, and a rank that fits inline needs no allocator at all.
    /// The struct is wider as a result and is moved twice on the routed path
    /// (staged, then installed), so this trades two `malloc`/`free` pairs for a
    /// larger `memcpy`; see the PR for the measured net.
    pub(crate) shape: crate::dim_vec::DimVec<usize>,
    pub(crate) strides: crate::dim_vec::DimVec<i64>,
    pub(crate) dtype: DataType,
    pub(crate) device: DeviceId,
}

impl IntermediateBuf {
    pub(super) fn ptr(&self) -> *const u8 {
        match &self.storage {
            IntermediateStorage::Host(bytes) => bytes.as_ptr(),
            IntermediateStorage::Returned(bytes) => bytes.as_ptr(),
            IntermediateStorage::Scratch(pointer) => pointer.cast_const(),
        }
        .wrapping_add(self.byte_offset)
    }

    pub(super) fn ptr_mut(&mut self) -> Result<*mut u8, String> {
        match &mut self.storage {
            IntermediateStorage::Host(bytes) => Ok(bytes.as_mut_ptr().wrapping_add(self.byte_offset)),
            IntermediateStorage::Scratch(pointer) => Ok(pointer.wrapping_add(self.byte_offset)),
            IntermediateStorage::Returned(_) => Err("routed kernel output owns immutable host storage; allocate a distinct writable output instead of overwriting a prior node's payload".into()),
        }
    }

    /// Immutable view backed by this buffer.
    pub(crate) fn view(&self) -> TensorView<'_> {
        TensorView::new(
            DevicePtr(self.ptr().cast()),
            self.dtype,
            &self.shape,
            &self.strides,
            self.device,
        )
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// ExportedComputeInfo
// ──────────────────────────────────────────────────────────────────────────────

// ──────────────────────────────────────────────────────────────────────────────
// Workspace plan cache
// ──────────────────────────────────────────────────────────────────────────────

/// One operand's contribution to a [`WorkspaceSignature`] — exactly the three
/// fields a kernel sees in [`TensorMetadata`], and nothing else.
///
/// It must stay exactly those three: `Kernel::workspace_requirement` is handed
/// `TensorMetadata { dtype, shape, present }`, so two dispatches whose operands
/// agree on all three are indistinguishable to the kernel, and any field the key
/// drops is a way to serve a plan computed for different operands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct OperandKey {
    pub(super) dtype: DataType,
    pub(super) present: bool,
    pub(super) shape: Vec<usize>,
}

impl OperandKey {
    pub(super) fn matches(&self, metadata: &TensorMetadata<'_>) -> bool {
        self.dtype == metadata.dtype
            && self.present == metadata.present
            && self.shape.as_slice() == metadata.shape
    }

    /// Same comparison as [`OperandKey::matches`], against the `TensorView` the
    /// metadata would have been built from.
    ///
    /// This exists so the lock-free fast path in
    /// [`WorkspacePlanCache::get_or_plan`] can verify a hit without first
    /// materialising the `Vec<TensorMetadata>` — that allocation is only worth
    /// paying on a miss. It must stay field-for-field identical to `matches`
    /// composed with `TensorMetadata::new(v.dtype, v.shape, !v.is_absent())`,
    /// which `the_view_and_metadata_comparisons_agree` pins.
    pub(super) fn matches_view(&self, view: &TensorView<'_>) -> bool {
        self.dtype == view.dtype
            && self.present == !view.is_absent()
            && self.shape.as_slice() == view.shape
    }
}

/// Owned copy of the metadata a [`WorkspaceRequirement`] was computed from.
#[derive(PartialEq, Eq)]
pub(super) struct WorkspaceSignature {
    pub(super) context: WorkspaceContextKey,
    pub(super) inputs: Vec<OperandKey>,
    pub(super) outputs: Vec<OutputMetadata<'static>>,
}

pub(super) fn signature_matches(
    signature: &WorkspaceSignature,
    context: WorkspaceContextKey,
    metadata: &[TensorMetadata<'_>],
    outputs: &[OutputMetadata<'_>],
) -> bool {
    signature.context == context
        && signature.inputs.len() == metadata.len()
        && signature
            .inputs
            .iter()
            .zip(metadata)
            .all(|(key, meta)| key.matches(meta))
        && signature.outputs == outputs
}

pub(super) fn signature_of(
    context: WorkspaceContextKey,
    metadata: &[TensorMetadata<'_>],
    outputs: &[OutputMetadata<'_>],
) -> WorkspaceSignature {
    WorkspaceSignature {
        context,
        inputs: metadata
            .iter()
            .map(|meta| OperandKey {
                dtype: meta.dtype,
                present: meta.present,
                shape: meta.shape.to_vec(),
            })
            .collect(),
        outputs: outputs
            .iter()
            .cloned()
            .map(OutputMetadata::into_owned)
            .collect(),
    }
}

/// How many distinct operand signatures one node remembers a plan for.
///
/// Sized for the shapes a decoder actually alternates between (prefill, one or
/// two decode extents, a padded variant) with headroom, while staying small
/// enough that a linear scan under the lock is cheaper than the planning call it
/// avoids. Overflow is a miss, never a wrong answer.
pub(super) const WORKSPACE_PLAN_CACHE_CAPACITY: usize = 8;

/// A recurring signature published once for lock-free reads. OnceLock keeps
/// the immutable metadata and requirement alive for all subsequent comparisons.
#[derive(Debug)]
pub(super) struct HotPlan {
    pub(super) context: WorkspaceContextKey,
    pub(super) operands: Box<[OperandKey]>,
    pub(super) outputs: Box<[OutputMetadata<'static>]>,
    pub(super) requirement: WorkspacePreparation,
}

/// Memoizes workspace requirements per kernel using exact operand/output facts.
/// A metadata hit avoids this adapter's planning work; kernel-side algorithm
/// planning remains independent. Errors are not cached, and the cache lock is
/// released before planning or execution. The requirement must be a function of
/// these metadata for this kernel instance, as in the native executor contract.
/// Stable signatures can hit; growing-KV geometries may miss each step. This is
/// not a measured throughput claim.
pub(super) struct WorkspacePlanCache {
    /// Lock-free fast path. See [`HotPlan`].
    ///
    /// Publishing on the *second* sighting rather than the first is deliberate:
    /// a decoder's first `Run` is a prefill whose shape may never recur, and
    /// pinning that one would leave every later decode `Run` on the locked
    /// path. Waiting for a repeat costs one extra locked `Run` at startup and
    /// picks the recurring shape in both the static and the prefill/decode
    /// case.
    ///
    /// Exactly one signature is ever pinned, and it is never rotated. That
    /// covers the shapes we care about (static graphs, and prefill-then-decode
    /// where only the decode extent recurs), but a node that genuinely
    /// alternates between two equally-recurring signatures keeps roughly half
    /// its dispatches on the locked path. That is a missed optimisation, not a
    /// correctness problem: a miss simply falls through to [`Self::lookup`].
    pub(super) hot: std::sync::OnceLock<HotPlan>,
    /// Test-only: keep every dispatch on the locked path.
    ///
    /// The lock-free slot would otherwise answer the repeat access in
    /// `a_repeatedly_used_signature_survives_eviction`, which would let that
    /// test pass with move-to-front deleted — it would stop measuring what it
    /// names. Tests of the locked cache opt out through
    /// [`WorkspacePlanCache::locked_only`].
    #[cfg(test)]
    pub(super) suppress_hot: bool,
    pub(super) plans: Mutex<Vec<(WorkspaceSignature, WorkspacePreparation)>>,
}

impl WorkspacePlanCache {
    pub(super) fn new() -> Self {
        Self {
            hot: std::sync::OnceLock::new(),
            #[cfg(test)]
            suppress_hot: false,
            plans: Mutex::new(Vec::new()),
        }
    }

    /// A cache that never publishes to the lock-free slot, so every dispatch
    /// exercises the locked path. See `suppress_hot`.
    #[cfg(test)]
    pub(super) fn locked_only() -> Self {
        Self {
            suppress_hot: true,
            ..Self::new()
        }
    }

    /// The lock-free hit test, against already-built metadata.
    pub(super) fn hot_hit(
        &self,
        context: WorkspaceContextKey,
        metadata: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Option<WorkspacePreparation> {
        let hot = self.hot.get()?;
        (hot.context == context
            && hot.outputs.as_ref() == outputs
            && hot.operands.len() == metadata.len()
            && hot
                .operands
                .iter()
                .zip(metadata)
                .all(|(key, meta)| key.matches(meta)))
        .then_some(hot.requirement)
    }

    /// The lock-free hit test, against the views the metadata would describe.
    ///
    /// Identical in effect to [`WorkspacePlanCache::hot_hit`] on the metadata
    /// built from `inputs`, but it does not build that `Vec`.
    pub(super) fn hot_hit_views(
        &self,
        context: WorkspaceContextKey,
        inputs: &[TensorView<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Option<WorkspacePreparation> {
        let hot = self.hot.get()?;
        (hot.context == context
            && hot.outputs.as_ref() == outputs
            && hot.operands.len() == inputs.len()
            && hot
                .operands
                .iter()
                .zip(inputs)
                .all(|(key, view)| key.matches_view(view)))
        .then_some(hot.requirement)
    }

    /// Publish a recurring signature to the lock-free slot, if it is still
    /// empty. Losing the race is harmless: the winner is equally valid, and
    /// this dispatch already has its answer.
    pub(super) fn publish_hot(
        &self,
        context: WorkspaceContextKey,
        metadata: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
        requirement: WorkspacePreparation,
    ) {
        #[cfg(test)]
        if self.suppress_hot {
            return;
        }
        if self.hot.get().is_some() {
            return;
        }
        let signature = signature_of(context, metadata, outputs);
        let _ = self.hot.set(HotPlan {
            context,
            operands: signature.inputs.into_boxed_slice(),
            outputs: signature.outputs.into_boxed_slice(),
            requirement,
        });
    }

    /// Look up the plan for `inputs`, computing and remembering it on a miss.
    ///
    /// The fast path takes no lock and makes no allocation. The metadata `Vec`
    /// is built only when the lock-free slot does not already answer the
    /// question, because it is needed only by the locked cache and by
    /// `Kernel::workspace_requirement`.
    pub(super) fn get_or_plan_views(
        &self,
        context: WorkspaceContextKey,
        inputs: &[TensorView<'_>],
        outputs: &[OutputMetadata<'_>],
        plan: impl FnOnce(&[TensorMetadata<'_>]) -> Result<WorkspacePreparation, String>,
    ) -> Result<WorkspacePreparation, String> {
        if let Some(hit) = self.hot_hit_views(context, inputs, outputs) {
            return Ok(hit);
        }
        let metadata: Vec<TensorMetadata<'_>> = inputs
            .iter()
            .map(|v| TensorMetadata::new(v.dtype, v.shape, !v.is_absent()))
            .collect();
        self.get_or_plan(context, &metadata, outputs, || plan(&metadata))
    }

    /// Look up the plan for `metadata`, computing and remembering it on a miss.
    pub(super) fn get_or_plan(
        &self,
        context: WorkspaceContextKey,
        metadata: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
        plan: impl FnOnce() -> Result<WorkspacePreparation, String>,
    ) -> Result<WorkspacePreparation, String> {
        if let Some(hit) = self.hot_hit(context, metadata, outputs) {
            return Ok(hit);
        }
        if let Some(hit) = self.lookup(context, metadata, outputs) {
            // Second sighting: this signature recurs, so it is the one worth
            // publishing.
            self.publish_hot(context, metadata, outputs, hit);
            return Ok(hit);
        }
        let requirement = plan()?;
        self.remember(signature_of(context, metadata, outputs), requirement);
        Ok(requirement)
    }

    pub(super) fn lookup(
        &self,
        context: WorkspaceContextKey,
        metadata: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Option<WorkspacePreparation> {
        let mut plans = self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        let idx = plans
            .iter()
            .position(|(signature, _)| signature_matches(signature, context, metadata, outputs))?;
        let requirement = plans[idx].1;
        // Move-to-front so the hot signature stays ahead of a one-off prefill
        // shape once the cache is full.
        //
        // Skipped when the hit is already at the front, which is the steady
        // state: one shape, every node, every `Run`. Promoting the front entry
        // to the front is identity, but `remove` + `insert` still run the
        // shift, bounds checks and length bookkeeping to achieve nothing.
        // Callgrind, 100-node chain: `lookup` costs 141 instructions per node
        // without this guard and 101 with it.
        if idx != 0 {
            let entry = plans.remove(idx);
            plans.insert(0, entry);
        }
        Some(requirement)
    }

    pub(super) fn remember(
        &self,
        signature: WorkspaceSignature,
        requirement: WorkspacePreparation,
    ) {
        let mut plans = self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        // A concurrent dispatch may have inserted the same signature while this
        // one was planning. Overwrite rather than duplicate: both computed the
        // same answer from the same metadata.
        if let Some(slot) = plans
            .iter_mut()
            .find(|(existing, _)| *existing == signature)
        {
            slot.1 = requirement;
            return;
        }
        if plans.len() >= WORKSPACE_PLAN_CACHE_CAPACITY {
            plans.pop();
        }
        plans.insert(0, (signature, requirement));
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.plans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

/// Build a contiguous stride array from a shape (C-order, innermost stride = 1).
/// Whether a node output slot is ORT-allocated or absent (scratch-backed).
///
/// Module scope rather than local to the single-node path so the reusable
/// scratch below can name it.
pub(super) enum SlotKind {
    Ort,           // present, comes from ORT
    Absent(usize), // index into absent_bufs
}

/// The per-`Run` scratch one thread keeps between calls: the input metadata
/// vector and the two output-bookkeeping vectors, in a single cell.
///
/// These were three vectors behind two thread-locals, acquired and returned
/// independently, which cost four thread-local resolutions per `Run`. Under a
/// cdylib every one of those is a real `__tls_get_addr` call, not a fixed
/// offset off `%fs`, because the dynamic TLS model cannot know the module's
/// offset until load time. Callgrind attributed 72 Ir/`Run` to `__tls_get_addr`
/// alone and a further 160 to the take/recycle pairs, against a total fixed
/// excess over ORT of ~1,760 -- so the pooling machinery was spending a third
/// of what the pooling saved.
///
/// One cell means one resolution for the whole `Run` (see
/// [`with_run_scratch`]). The vectors keep their own capacity bounds (see
/// [`RunScratch::clear_and_bound`]); bundling their storage must not bundle the
/// decision about whether to keep it.
#[derive(Default)]
pub(crate) struct RunScratch {
    /// Input metadata for this `Run`. Cleared when the `Run` leaves: an
    /// `OwnedInput` borrows a pointer into an `OrtValue` owned by a call that
    /// has finished.
    pub(super) inputs: Vec<crate::kernel_ctx::OwnedInput>,
    /// Output bookkeeping. Cleared for the same reason.
    pub(super) owned: Vec<crate::kernel_ctx::OwnedOutput>,
    /// Which output slots are ORT-allocated and which are absent scratch.
    pub(super) slots: Vec<SlotKind>,
    /// Inferred output shapes for the node being executed.
    ///
    /// Lives here so the storage outlives the node *and* the `Run`.
    /// [`infer_shapes`] returns a fresh `Vec<Vec<usize>>` per node per `Run`,
    /// and at depth 100 that measured 277.2 Ir/node: 57.4 for the inner
    /// `to_vec`, 63.0 for the one-element `vec![_]` (which lowers to
    /// `box_new_uninit`), and 78.4 each for the drop glue and the `free`. On
    /// top of that sits a proportional share of glibc's `_int_free`, the
    /// single largest allocator line in the profile at 482.4 Ir/node
    /// aggregated over every Rust deallocation.
    ///
    /// A per-`Run` local would leave depth 1 exactly where it started, since
    /// there the buffer would be allocated and dropped for its single node.
    /// Parking it with the rest of the scratch is what makes the fixed-`Run`
    /// cost fall too.
    pub(super) shapes: Vec<crate::dim_vec::DimVec<usize>>,
    /// Retired host intermediate storage, reused by later nodes and later
    /// `Run`s on this thread.
    ///
    /// Lives here for exactly the reason given above this struct: it used to be
    /// a thread-local of its own, so every take and every recycle paid a
    /// separate `__tls_get_addr` and a separate `RefCell` borrow. Those are
    /// **per buffer per node**, not per `Run`, so on a 100-node chain the
    /// pooling machinery resolved the thread-local ~200 times to serve ~100
    /// buffers. Sharing `RunScratch`'s single resolution makes it zero extra.
    ///
    /// **Deliberately not cleared by [`RunScratch::clear_and_bound`].** Every
    /// other field here is per-`Run` state that would be a dangling borrow if
    /// it outlived its `Run`; this one is the opposite -- it is owned, pointer
    /// free `Vec<u8>` storage whose entire purpose is to outlive the `Run` that
    /// retired it. Clearing it would silently turn every reuse back into a
    /// `malloc`/`free` pair while leaving every test green, so
    /// `a_pooled_buffer_survives_the_run_that_retired_it` pins it.
    pub(super) host_pool: HostPool,
}

/// Capacity, in elements, above which per-`Run` scratch is dropped instead of
/// kept. Applied to each vector on its own.
///
/// A node with a handful of outputs is the case worth optimising; one with
/// hundreds is not worth pinning that memory on every worker thread for the
/// rest of the process.
pub(super) const SCRATCH_MAX_CAPACITY: usize = 16;

/// Operand count up to which a node's input views are built on the stack.
///
/// Unlike [`SCRATCH_MAX_CAPACITY`] this is not about how much memory to keep —
/// nothing is kept, the storage dies with the block — it is about how wide a
/// stack array is worth initialising to avoid a `malloc`/`free` pair. Every
/// slot is seeded whether the node uses it or not, so the trade turns on how
/// many operands ONNX nodes actually have: `Relu` and the rest of the
/// elementwise family take 1, `MatMul` 2, `Gemm`/`Conv`/`Where`/`LayerNorm` 3,
/// and past that the population thins out fast. Four covers those and costs a
/// handful of stores; a wider node simply allocates, as it did before.
///
/// Deliberately *not* `dim_vec::INLINE_RANK`: that one answers "how many
/// dimensions does a tensor have", this one answers "how many tensors does a
/// node take". They are different questions about different things and tying
/// them together would make one of the two answers wrong.
pub(super) const INLINE_OPERANDS: usize = 4;

/// The seed for an unfilled output-view slot: null-backed, zero-rank, marked
/// absent — the same sentinel the `SlotKind::Absent` arm builds.
///
/// Every slot is overwritten before the kernel sees it; this exists so the
/// stack array can be initialised without `TensorMut` being `Copy`, and so
/// that a slot which somehow escaped the fill would present as absent rather
/// than as a tensor pointing at nothing.
pub(super) fn absent_output_view<'a>() -> TensorMut<'a> {
    TensorMut::new(
        DevicePtrMut(std::ptr::null_mut()),
        DataType::Undefined,
        &[],
        &[],
        DeviceId::cpu(),
    )
    .mark_absent()
}

thread_local! {
    /// This thread's parked [`RunScratch`].
    ///
    /// Thread-local because `Compute` runs on whichever thread ORT calls it
    /// from, and sharing would need a lock on the hot path to buy nothing --
    /// scratch and pooled storage are only ever reused by a later call on the
    /// same thread.
    ///
    /// Every field that can hold a pointer into a finished `Run`'s ORT values
    /// is cleared when the `Run` that borrowed it leaves -- including by
    /// unwinding -- so none is ever retained here between calls. `host_pool` is
    /// the one field deliberately kept, and it is kept precisely because it
    /// holds no pointers: only owned `Vec<u8>` storage for the next `Run` on
    /// this thread to reuse. See [`RunScratch::clear_and_bound`].
    pub(super) static RUN_SCRATCH: std::cell::RefCell<RunScratch> =
        const { std::cell::RefCell::new(RunScratch {
            inputs: Vec::new(),
            owned: Vec::new(),
            slots: Vec::new(),
            shapes: Vec::new(),
            host_pool: HostPool { slots: Vec::new() },
        }) };
}

/// Run `f` with this thread's scratch, reusing the capacity the last `Run`
/// retired, and return the storage no matter how `f` leaves.
///
/// The scratch is **borrowed** for the call rather than moved out and put back.
/// That is one thread-local resolution instead of two, and it makes the recycle
/// unconditional: [`ScratchGuard`]'s `Drop` runs on the ordinary path, on every
/// early `return` inside `f`, and while unwinding out of a panicking kernel.
/// The take-and-return shape this replaced skipped the recycle on any early
/// return, so a `Run` that failed left the next one to allocate again.
///
/// Falls back to freshly allocated vectors when the cell is already borrowed,
/// which can only happen if a kernel re-entered `Compute` on this thread; the
/// inner call then works on storage of its own and cannot alias the outer
/// call's. Correctness never depends on the reuse. `try_with` likewise fails
/// during thread teardown, after the destructor has run, and takes the same
/// path.
pub(super) fn with_run_scratch<R>(f: impl FnOnce(&mut RunScratch) -> R) -> R {
    let mut f = Some(f);
    let borrowed = RUN_SCRATCH.try_with(|cell| {
        let mut slot = cell.try_borrow_mut().ok()?;
        let f = f.take()?;
        let guard = ScratchGuard { scratch: &mut slot };
        Some(f(guard.scratch))
    });
    match borrowed {
        Ok(Some(r)) => r,
        // Re-entrant, or the thread-local is already gone. Either way this call
        // owns its storage outright and simply drops it; parking it would hand
        // the outer call's slot to whichever nesting level finished last.
        _ => {
            let mut local = RunScratch::default();
            let f = f
                .take()
                .expect("the borrowed path consumed `f` without returning a value");
            f(&mut local)
        }
    }
}

/// Returns the borrowed scratch to a reusable state when the `Run` leaves.
///
/// A guard rather than a call at the end of the `Run`, because the interesting
/// exits are the ones that are easy to forget: the early `return`s, and the
/// unwind out of a panicking kernel. Both must leave the cell clean, since an
/// `OwnedInput` holds a pointer into an `OrtValue` belonging to a call that has
/// finished, and the cell outlives the call.
pub(super) struct ScratchGuard<'a> {
    pub(super) scratch: &'a mut RunScratch,
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        self.scratch.clear_and_bound();
    }
}

impl RunScratch {
    /// Empty every vector and give back any capacity too large to park.
    ///
    /// The keep/drop decision is made **per vector**, which is what the two
    /// separate pools did before they were merged: a node with 200 inputs must
    /// not cost the output vectors the capacity they had earned, and a node
    /// with 200 outputs must not cost the input vector its own. Bundling the
    /// storage is an optimisation; bundling the policy would be a behaviour
    /// change.
    pub(super) fn clear_and_bound(&mut self) {
        self.inputs.clear();
        self.owned.clear();
        self.slots.clear();
        self.shapes.clear();

        if self.inputs.capacity() > SCRATCH_MAX_CAPACITY {
            self.inputs = Vec::new();
        }
        // The output pair is judged together, as it was when it shared a cell:
        // `owned` and `slots` are always the same length, so one being
        // pathological says the other is too, and keeping half a pair buys
        // nothing.
        if self.owned.capacity() > SCRATCH_MAX_CAPACITY
            || self.slots.capacity() > SCRATCH_MAX_CAPACITY
        {
            self.owned = Vec::new();
            self.slots = Vec::new();
        }

        // Judged on its own, for the same spine-capacity reason as the pair
        // above. Any heap a spilled `DimVec` (rank > INLINE_RANK) owned is
        // already gone: `clear()` drops the elements, and that is where the
        // out-of-line buffer is released. What this bounds is only the outer
        // Vec's own capacity.
        if self.shapes.capacity() > SCRATCH_MAX_CAPACITY {
            self.shapes = Vec::new();
        }

        // `host_pool` is *not* cleared, and is not judged against
        // `SCRATCH_MAX_CAPACITY` either. It is not per-`Run` state: it holds
        // retired tensor storage for the next `Run` on this thread to reuse,
        // which is the entire point of pooling, and its own bound is
        // `HOST_INTERMEDIATE_POOL_SLOTS` applied at recycle time. Clearing it
        // here would be a pure pessimisation that no correctness test could
        // see.
    }
}

/// How many retired host intermediates one [`RunScratch`] keeps for reuse.
///
/// A routed subgraph's live set is bounded by its widest cut, which is small
/// for the elementwise chains this path actually sees. Eight slots cover those
/// without letting a pathological graph pin an unbounded amount of memory: past
/// the cap, retired buffers are simply dropped.
///
/// This is the pool's *only* bound. `RunScratch::clear_and_bound` deliberately
/// leaves `host_pool` alone, so nothing else will trim it.
pub(super) const HOST_INTERMEDIATE_POOL_SLOTS: usize = 8;

/// Storage for one host intermediate of `len` bytes, reusing a retired buffer
/// from this pool when one is large enough.
///
/// The pool is reached through `&mut self` rather than a thread-local of its
/// own: this runs once per buffer per node, so a thread-local here cost a
/// `__tls_get_addr` and a `RefCell` borrow on every call. It now shares the
/// single resolution [`with_run_scratch`] already makes for the whole `Run`.
///
/// The returned bytes are initialized but **not** guaranteed to be zero when a
/// retired buffer is reused. That is deliberate, and it is not a weakening of
/// what kernels may assume: an output routed to an ORT sink already arrives as
/// whatever `KernelContext_GetOutput` handed back, which ORT does not zero, and
/// the single-kernel path has always worked that way. Producing the same
/// contract for buffer sinks makes a kernel that fails to write its whole
/// output fail the same way wherever it sits in a partition, instead of only
/// when it happens to be the last node. Re-zeroing on every reuse costs a full
/// `memset` of the tensor — measured at 0.586x of ORT for an 8-node 1 MiB f32
/// `Relu` chain against 0.801x without it.
///
/// Debug builds do fill reused storage, with a poison pattern rather than
/// zeros, so a kernel that leaves part of its output unwritten fails loudly in
/// tests instead of inheriting something plausible.
/// Retired host intermediate storage belonging to one [`RunScratch`].
///
/// A newtype rather than a bare `Vec<Vec<u8>>` so that the pool a call site
/// uses cannot be written by accident. The whole value of parking this in
/// `RunScratch` is that *these particular* call sites reach *that particular*
/// pool; with a bare vector, `take_intermediate(&mut Vec::new(), n)` type
/// checks, silently reverts every reuse to a `malloc`/`free` pair, and leaves
/// the suite green -- an independent review of this change found exactly that
/// mutation. It no longer compiles.
#[derive(Default)]
pub(crate) struct HostPool {
    pub(super) slots: Vec<Vec<u8>>,
}

impl HostPool {
    pub(super) fn take_intermediate(&mut self, len: usize) -> Vec<u8> {
        let pool = &mut self.slots;
        match pool.iter().position(|buf| buf.capacity() >= len) {
            Some(pos) => {
                let mut buf = pool.swap_remove(pos);
                if buf.len() < len {
                    buf.resize(len, 0);
                } else {
                    buf.truncate(len);
                }
                // Debug builds hand back a poison pattern rather than whatever
                // the previous tenant left. A kernel that fails to write part
                // of its output then produces an obviously wrong value in every
                // test run instead of a plausible stale one, which is the
                // failure this relaxation would otherwise make quieter. `0xFF`
                // because it is the loudest pattern available: it reads as NaN
                // in every float width and as -1 in every signed integer width,
                // so it survives a tolerance comparison. Release builds skip
                // it — that write is the whole cost being avoided.
                #[cfg(debug_assertions)]
                buf.fill(0xFF);
                buf
            }
            None => vec![0u8; len],
        }
    }

    /// Hand a dead host intermediate back for reuse.
    ///
    /// Only owned writable vectors are pooled. Scratch stays with ORT and
    /// returned immutable owners release through their original allocator.
    pub(super) fn recycle_storage(&mut self, storage: IntermediateStorage) {
        if let IntermediateStorage::Host(bytes) = storage {
            self.recycle_intermediate(bytes);
        }
    }

    pub(super) fn recycle_intermediate(&mut self, buf: Vec<u8>) {
        if buf.capacity() == 0 {
            return;
        }
        if self.slots.len() < HOST_INTERMEDIATE_POOL_SLOTS {
            self.slots.push(buf);
        }
    }

    /// How many buffers are parked. Only the tests care.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }
}

/// For each intermediate buffer, the highest node index that reads it, or
/// `None` when no node does.
///
/// `None` covers two real cases: a buffer index no node consumes (the producer
/// also routes that output to an ORT sink), and an out-of-range index in a
/// malformed routing table. Both mean "nothing keeps this alive", which is the
/// conservative answer for a liveness bound — a buffer is retired only after
/// its recorded last reader has run, so a missing entry can never retire a
/// buffer early.
pub(super) fn last_reader_per_buffer(
    input_sources: &[Vec<NodeInputSource>],
    num_buffers: usize,
) -> Vec<Option<usize>> {
    let mut last = vec![None; num_buffers];
    for (node_idx, sources) in input_sources.iter().enumerate() {
        for src in sources {
            if let NodeInputSource::Buffer(b) = src
                && let Some(slot) = last.get_mut(*b)
            {
                *slot = Some(node_idx);
            }
        }
    }
    last
}

/// Buffers retiring after each node, as a CSR index: node `i` retires the
/// buffers in `items[starts[i]..starts[i + 1]]`.
///
/// The routed loop used to find these by scanning every buffer's last-reader
/// entry at every node, which is O(nodes x buffers) -- and a chain has a buffer
/// per node, so it is quadratic in subgraph depth. That cost is invisible at
/// depth 1 and dominant at depth 100.
///
/// Inverting the map once per `Run` makes each node touch only its own
/// retirements. Within a node they stay in ascending buffer order, as the scan
/// produced them.
pub(super) fn retirements_per_node(
    input_sources: &[Vec<NodeInputSource>],
    num_buffers: usize,
) -> (Vec<usize>, Vec<usize>) {
    let last = last_reader_per_buffer(input_sources, num_buffers);
    let nodes = input_sources.len();
    let mut starts = vec![0usize; nodes + 1];
    for &reader in last.iter().flatten() {
        if reader < nodes {
            starts[reader + 1] += 1;
        }
    }
    for i in 0..nodes {
        starts[i + 1] += starts[i];
    }
    let mut items = vec![0usize; starts[nodes]];
    let mut cursor = starts.clone();
    for (buffer, reader) in last.iter().enumerate() {
        if let Some(reader) = reader
            && *reader < nodes
        {
            items[cursor[*reader]] = buffer;
            cursor[*reader] += 1;
        }
    }
    (starts, items)
}

/// Contiguous strides for the *absent* output slots only, in absent-index
/// order.
///
/// Absent slots are the exception, so the routed loop used to build a stride
/// vector for every output of every node and read it only when a slot turned
/// out to be absent -- an allocation per output, per node, discarded unused.
///
/// The result is keyed by absent index, the same key `Absent(idx)` carries, so
/// callers index it with `idx` rather than the slot number. Both callers pass
/// absent slots in ascending slot order, which is the order `idx` was assigned
/// in, so the two agree by construction.
pub(super) fn absent_slot_strides(
    absent_slots: impl Iterator<Item = usize>,
    shapes: &[crate::dim_vec::DimVec<usize>],
) -> Result<Vec<crate::dim_vec::DimVec<i64>>, String> {
    absent_slots.map(|slot| {
        let shape=shapes.get(slot).ok_or_else(||format!("absent output slot {slot} has no shape metadata; rebuild the complete output signature"))?;
        contiguous_strides(shape).map_err(|e|format!("absent output slot {slot}: {e}"))
    }).collect()
}

pub(super) fn contiguous_strides(shape: &[usize]) -> Result<crate::dim_vec::DimVec<i64>, String> {
    let plan = onnx_runtime_ir::ContiguousStridePlan::new(shape).map_err(|e| e.to_string())?;
    let mut strides = crate::dim_vec::DimVec::zeroed(shape.len());
    plan.write(strides.as_mut_slice())
        .map_err(|e| e.to_string())?;
    Ok(strides)
}

/// Build a mutable TensorView from an IntermediateBuf (unsafe: caller ensures
/// exclusive access and lifetime correctness).
pub(super) fn buf_view_mut(
    buf: &mut IntermediateBuf,
) -> Result<onnx_runtime_ep_api::tensor::TensorMut<'_>, String> {
    use onnx_runtime_ep_api::tensor::{DevicePtrMut, TensorMut};
    // `ptr_mut` returns a Copy raw pointer, so its mutable borrow ends here and
    // does not conflict with the immutable borrows of shape/strides below.
    let ptr = buf.ptr_mut()?;
    Ok(TensorMut::new(
        DevicePtrMut(ptr.cast()),
        buf.dtype,
        &buf.shape,
        &buf.strides,
        buf.device,
    ))
}

pub(super) fn workspace_outputs<'a>(
    views: &[TensorMut<'a>],
) -> smallvec::SmallVec<[OutputMetadata<'a>; 4]> {
    views.iter().map(OutputMetadata::from_view).collect()
}

pub(super) fn unresolved_workspace_outputs(
    requested: &[bool],
    dtypes: &[DataType],
) -> smallvec::SmallVec<[OutputMetadata<'static>; 4]> {
    requested
        .iter()
        .enumerate()
        .map(|(index, requested)| {
            if *requested {
                OutputMetadata::Unresolved {
                    dtype: dtypes.get(index).copied().unwrap_or(DataType::Undefined),
                }
            } else {
                OutputMetadata::Absent
            }
        })
        .collect()
}
