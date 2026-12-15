//! Live GPU weight paging (WEIGHT_OFFLOAD Phase 3b): allocate a bounded VRAM
//! page for one offloaded `pkg.nxrt._private::BlockQuantizedMoE` weight tensor, copy its
//! canonical compressed bytes host→device, and hand back an owned device
//! binding a kernel can read.
//!
//! This is the CUDA implementation of the [`LazyDeviceWeightBinder`] seam that
//! Phase 3a stubbed out with [`Phase3aHostOnlyBinder`]. It copies only the
//! selected external-data region bytes (resolved through [`MmapRegionSource`]),
//! never a full host expansion, so it upholds the WEIGHT_OFFLOAD §9 invariant
//! that residency never allocates an unbudgeted full expert/model expansion and
//! keeps compressed blocks in VRAM (§7.3). The copied bytes are the exact
//! canonical backing bytes, so an offloaded weight is byte-identical to the
//! resident-weight path — offload is an optimization, never an output change.
//!
//! Deferred (clean seams left in place): wiring this binder + [`CudaWeightResidency`]
//! into the executor's live MoE dispatch so the fused kernel consumes the device
//! page, and async prefetch overlap (issues #82/#87).

mod config;

pub use config::{EvictOrderProbe, WEIGHT_OFFLOAD_EVICT_ORDER_ENV, evict_order_probe_from_env};
use config::{
    PIN_PROBE_GRANULE_BYTES, pin_checksum_keys, pin_refill_every, retain_slotted_enabled,
    slot_bypass_retain_enabled, sync_before_fill_enabled, zero_copy_budget_bytes,
    zero_copy_copy_instead, zero_copy_debug, zero_copy_max_binds,
};

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::sys::CUdeviceptr;
use onnx_runtime_ep_api::{
    ExternalMmapRegion, FinalizedExpertBank, LazyDeviceWeightBinder, LazyWeight,
    LazyWeightBoundary, MmapRegionSource, PagedWeight, WeightHandleError,
    executor_artifacts::ExecutorArtifactGeneration, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorInstanceId,
};
use onnx_runtime_ir::{DataType, DeviceId, DeviceType, ValueId};
use onnx_runtime_memory_api::{Tier, VirtualBacking};

use crate::pinned_pool::{PinnedStagingPool, PooledStaging};
use crate::prefill_double_buffer::{
    CudaPrefillError, CudaPrefillTransfer, LayerTicket, PrefillDoubleBuffer, PrefillLayerRequest,
    PrefillReject,
};
use crate::runtime::{CudaRuntime, FailedHtodCompletion, raw_ptr};
use onnx_runtime_cuda_memory::deferred_release::CudaDeferredReleaseQueue;

mod page;
mod policy;
mod route_reservation;
mod telemetry;
#[cfg(test)]
mod tests;

pub use onnx_runtime_ep_api::offload::{
    DeviceOffloadPolicy, GlobalOffloadStats, WEIGHT_OFFLOAD_ASYNC_PAGEIN_ENV,
    WEIGHT_OFFLOAD_BYTE_AWARE_ENV, WEIGHT_OFFLOAD_DEVICE_BYTES_ENV, WEIGHT_OFFLOAD_ENV,
    WEIGHT_OFFLOAD_SCAN_RESISTANT_ENV, WEIGHT_OFFLOAD_ZERO_COPY_HYBRID_ENV, WeightKeyTrace,
    async_pagein_from_env_value, byte_aware_from_env_value, byte_aware_residency_from_env,
    parse_budget_bytes, scan_resistant_from_env_value, zero_copy_hybrid_from_env,
};
use page::*;
pub use page::{CudaWeightPage, CudaWeightPager, SlotStatus};
pub(crate) use page::{SlotOperationState, fill_staging_from_regions};
use policy::*;
use route_reservation::*;
pub use route_reservation::{
    RouteBankReservationReject, RouteReservationAuthorities, RouteReservationHealth,
    RouteReservationRetirementStats, RoutedResidencyGuard,
};
#[allow(unused_imports)]
pub(crate) use route_reservation::{
    RouteReservationRequirement, RouteReservationTransitionGuard, RouteReservationUseGuard,
};
pub(crate) use route_reservation::{
    RouteReservationRetirementCleanup, RouteReservationRetirementCounters,
    RouteReservationRetirementResources, RouteReservationRetirementStart,
};
use telemetry::*;
pub use telemetry::{
    CudaResidencyStats, PREFILL_DOUBLE_BUFFER_ENV, global_offload_stats, pinned_hot_set,
    prefill_double_buffer_enabled, reset_global_offload_stats, weight_paging_key_trace,
};

/// A bounded-VRAM LRU cache of live device weight pages (WEIGHT_OFFLOAD Phase 3b
/// "page-in + eviction").
///
/// Pages are keyed by a stable caller identifier (e.g. the graph `ValueId` of the
/// offloaded initializer). On a miss the weight's canonical region bytes are
/// streamed host→device through [`CudaWeightPager`]; on a hit the already-resident
/// [`CudaWeightPage`] is reused with no H2D traffic. When admitting a page would
/// exceed the VRAM budget, least-recently-used pages are evicted first.
///
/// Production VMM pooling changes the admission unit, not the cache-efficiency
/// unit: the governor admits incremental authority-owned granules while hit
/// rate and resident-content metrics continue to count canonical weight bytes.
/// The non-VMM path intentionally retains content-byte admission until its
/// allocator can report truthful physical ownership.
///
/// Eviction is use-safe: a page is only reclaimed while the cache is its sole
/// owner (`Arc::strong_count == 1`). A page handed out and still referenced by an
/// in-flight kernel is never freed, so a paged weight can never be pulled out from
/// under a running MoE dispatch.
///
/// A single weight larger than the whole budget is still paged in (correctness
/// beats the budget); the cache simply runs transiently over budget for it.
///
/// Page-in currently performs measured, host-blocking H2D copies. The earlier
/// prefetch/in-flight path was removed because it kept VRAM outside the lease
/// and reported non-blocking stream-wait enqueue time as copy waiting.
pub struct CudaWeightResidency {
    runtime: Arc<CudaRuntime>,
    /// The provider/context-owned queue every page's final release goes to.
    /// `None` until a provider installs one, in which case pages fall back to
    /// the inline compatibility release.
    queue: Option<Arc<CudaDeferredReleaseQueue>>,
    scan_resistant_dense: bool,
    /// Byte-aware admission (#837 item 3): keep the largest tensors resident by
    /// evicting the smallest evictable resident to admit a strictly-larger
    /// incoming tensor, instead of streaming it transiently. Default false so
    /// the shipped path is byte-identical; opt in via
    /// `ONNX_GENAI_WEIGHT_OFFLOAD_BYTE_AWARE=1`.
    byte_aware: bool,
    /// Eviction victim ordering for the size-blind admission path (#888). Only
    /// changes which unreferenced page is chosen for physical room; the
    /// always-bypass decision is unchanged. Default [`EvictOrderProbe::Lru`] is
    /// byte-identical to the shipped path.
    evict_order_probe: EvictOrderProbe,
    /// Enable the zero-copy hybrid (#864): read the cold, over-budget remainder
    /// in place from host-mapped memory instead of copying it into VRAM every
    /// step. Only effective with `physical` (VMM stable-VA) installed.
    zero_copy_hybrid: bool,
    /// Owns the host registrations and derives device pointers for cold weights
    /// bound zero-copy. A separate lock from `inner` so the cold path never
    /// contends the residency mutex for its (idempotent) registration bookkeeping.
    host_registry: Mutex<HostMapRegistry>,
    physical: OnceLock<PhysicalAdmission>,
    context_scope: OnceLock<onnx_runtime_memory_governor::MemoryContextScope>,
    context_terminated: AtomicBool,
    /// Reused pinned host staging buffers for weight page-ins. Shared so every
    /// page-in draws from the same bounded free-list instead of page-locking a
    /// fresh buffer per miss (issue #837). See [`crate::pinned_pool`] for the
    /// fence-safety argument.
    staging_pool: Arc<PinnedStagingPool>,
    /// Exact executor-owned routed-bank reservations. Each reservation owns one
    /// dedicated allocator/VA and is removed only by that executor's teardown.
    route_reservations: Mutex<HashMap<ExecutorInstanceId, Arc<RouteReservationSet>>>,
    route_retirement_counters: Arc<RouteReservationRetirementCounters>,
    inner: Mutex<ResidencyInner>,
    /// Count of live [`onnx_runtime_ep_api::RoutedResidencyProof`] guards
    /// acquired via [`CudaWeightResidency::acquire_routed_residency`]. Only
    /// this residency owner increments/decrements it (on acquire / on the
    /// returned guard's `Drop`), so it cannot be forged or bypassed from
    /// outside this module. `resize_safe_point` folds it into
    /// `routed_guards_active` so a resize fails closed while any dispatch
    /// still holds a proof that a region set stays resident.
    routed_guards_active: AtomicU64,
    /// Whether the whole-layer prefill double-buffer pipeline may be used for
    /// eligible `BlockQuantizedMoe` prefetch/page-in. Read once from
    /// [`PREFILL_DOUBLE_BUFFER_ENV`] at construction; when `false` the pipeline
    /// is never built and every prefetch/page call is byte-identical to the
    /// shipped single-slot path (it issues no extra CUDA work).
    prefill_double_buffer_enabled: bool,
    /// The two-slot streaming pipeline, lazily built (sized to the first
    /// eligible layer) the first time an eligible whole-layer BQMoE prefetch is
    /// routed while enabled. `None` until then. A separate lock from `inner`
    /// because a fill's only host-wait (a reused slot's prior-copy drain) must
    /// not contend the residency mutex an on-demand page-in also takes. This is
    /// a *staging* pipeline over the shared runtime/pool — it admits nothing to
    /// `inner.pages`, so it is not a second residency/cache authority.
    prefill_pipeline: Mutex<Option<PrefillPipeline>>,
}

struct ResidencyInner {
    policy: WeightResidencyPolicy,
    pages: HashMap<u64, Arc<CudaWeightPage>>,
    mapped_allowance: Option<onnx_runtime_memory_governor::MappedAllowance>,
    /// The governor grant this budget came from, when it came from one.
    ///
    /// Held for its `Drop`: releasing the lease is how the tier learns these
    /// bytes are available again. `None` means the budget was chosen locally and
    /// no governor knows about it.
    ///
    /// **Declared after `pages` on purpose.** Rust drops fields in declaration
    /// order, so this releases the entitlement only once the pages holding the
    /// VRAM have been dropped. The other order tells the governor those bytes
    /// are free while they are still held, and hands them to the next requester
    /// on top of memory that has not been returned yet.
    ///
    /// Note this only orders the pages *this cache* still holds. An
    /// `Arc<CudaWeightPage>` handed to a caller keeps its page alive
    /// independently, so a caller outliving the cache still outlives the lease.
    /// See `residency_holds_its_lease_until_its_pages_are_gone`.
    lease: Option<onnx_runtime_memory_governor::MemoryLease>,
    admission_no_progress: u64,
    /// Per-key **stable virtual address slots** (issue #716). A key's slot is
    /// reserved once (VA only, no physical bytes) on its first retained page-in
    /// and reused for every subsequent page-in of that key, so the device
    /// pointer a captured CUDA graph baked stays valid across evict→repage
    /// cycles. Only retained (resident-set) keys get a slot; transient bypass
    /// page-ins keep their own throwaway VA and never appear here.
    slots: HashMap<u64, StableWeightSlot>,
    /// Cold weights bound zero-copy from host-mapped memory (#864 hybrid). Kept
    /// separate from `pages` because these own no VRAM and must never be counted
    /// as resident, evicted, or reported in the residency byte ledger. Each is
    /// bound once and its `Arc` reused for every subsequent decode step (the
    /// device pointer is stable for the residency's lifetime), so steady-state
    /// cold lookups allocate nothing.
    cold_pages: HashMap<u64, Arc<CudaWeightPage>>,
    /// Keys in the static hot-set pin (#837 item 3): admitted once and never
    /// evicted or re-admitted. Excluded from every eviction-victim selector, so
    /// a pinned page is served as a hit across steps and never re-enters the
    /// evict-and-re-admit population #886/#888 localised the corruption to.
    /// Empty on the shipped path (`static_pin_config()` is `None`).
    pinned: HashSet<u64>,
    /// Distinct bytes held by [`Self::pinned`], for the pin-budget cap.
    pinned_bytes: u64,
    /// #945 diagnostics only (off unless a probe env is set). Per-key count of
    /// hits served for a pinned key, i.e. the decode step index at which the
    /// retained page was read without a re-fill.
    pin_hit_step: HashMap<u64, u64>,
    /// #945 diagnostics only. Per-granule FNV-1a hash of a pinned probe key's
    /// device copy captured on admission, compared against on every later hit to
    /// detect retained-page staleness.
    pin_granule_hashes: HashMap<u64, Vec<u64>>,
    /// At most one in-flight ahead-of-need `BlockQuantizedMoE` prefill prefetch
    /// (issue #82). A single slot matches the "provably known next boundary"
    /// invariant: the executor's look-ahead only ever names *one* upcoming
    /// node's lazy weight at a time, so there is never more than one legitimate
    /// candidate in flight, and no second admission/eviction authority is
    /// needed to arbitrate between several.
    pending_prefetch: Option<PendingPrefetch>,
    /// Per-instance mirror of the `GLOBAL_PREFETCH_*` process counters (issue
    /// #82 cycle 7). The global atomics are shared across every residency in
    /// the process, so they can only be asserted with `>=` in a test binary
    /// that runs tests in parallel; these fields are scoped to one
    /// [`CudaWeightResidency`], so tests can assert exact counts the same way
    /// `page_ins`/`hits`/`evictions` already do.
    prefetch_stats: PrefetchStats,
}

/// Per-residency-instance prefetch activity, exposed read-only via
/// [`CudaResidencyStats`]. See [`ResidencyInner::prefetch_stats`] for why this
/// exists alongside the process-global counters.
#[derive(Debug, Default, Clone, Copy)]
struct PrefetchStats {
    issued: u64,
    issued_bytes: u64,
    promoted: u64,
    promote_wait_ns: u64,
    declined_budget: u64,
    declined_busy: u64,
    declined_unsupported: u64,
    declined_resident: u64,
    declined_pool_capacity: u64,
}

/// An asynchronously-started `BlockQuantizedMoE` weight page-in that has not
/// yet been promoted into [`ResidencyInner::pages`].
///
/// The destination page's device bytes are not yet valid — the transfer named
/// by `fence_id` may still be in flight on the copy stream — until a consumer
/// resolves the fence (see [`CudaWeightResidency::promote_pending_prefetch`]).
/// Until that happens the page must never be handed to a kernel, counted as
/// resident, or considered for eviction.
struct PendingPrefetch {
    key: u64,
    page: Arc<CudaWeightPage>,
    /// A [`CudaRuntime::record_copy_fence`] id naming the transfer's
    /// completion event on the copy stream.
    fence_id: u64,
    /// The pinned staging buffer backing the transfer, drawn from the same
    /// [`PinnedStagingPool`] every on-demand page-in uses (not a dedicated
    /// `cuMemHostAlloc`/`cuMemFreeHost` pair per prefetch — that would
    /// recreate issue #837's exact steady-state cost for this path). Returned
    /// to the pool via [`PooledStaging::retire`] once
    /// [`CudaRuntime::resolve_prefetch_fence`] mints the
    /// [`crate::runtime::CopyCompleted`] witness proving the transfer's read
    /// of it complete.
    staging: PooledStaging,
    bytes: u64,
}

impl CudaWeightResidency {
    /// Build a residency cache with an explicit VRAM `budget_bytes`. This
    /// constructor is synchronous by itself so tests can choose deliberately;
    /// [`DeviceOffloadPolicy::from_env`] supplies the runtime default.
    ///
    /// Prefer [`Self::new_leased`] where a governor exists. A budget invented
    /// here is a second claim on the same VRAM the governor is already handing
    /// out, and neither side can see the other's.
    pub fn new(runtime: Arc<CudaRuntime>, budget_bytes: u64) -> Self {
        replace_global_budget(0, budget_bytes);
        // See `CudaWeightPager::new`: a runtime that can page weights must say
        // so before anything can page one, so the interleave cache stops
        // keying on addresses this will recycle.
        runtime.set_weights_may_be_paged();
        Self {
            runtime: Arc::clone(&runtime),
            queue: None,
            scan_resistant_dense: false,
            byte_aware: false,
            evict_order_probe: EvictOrderProbe::Lru,
            zero_copy_hybrid: false,
            host_registry: Mutex::new(HostMapRegistry::new()),
            physical: OnceLock::new(),
            context_scope: OnceLock::new(),
            context_terminated: AtomicBool::new(false),
            staging_pool: PinnedStagingPool::new(Arc::clone(&runtime)),
            route_reservations: Mutex::new(HashMap::new()),
            route_retirement_counters: Arc::new(RouteReservationRetirementCounters::default()),
            inner: Mutex::new(ResidencyInner {
                policy: WeightResidencyPolicy::new(budget_bytes),
                lease: None,
                pages: HashMap::new(),
                mapped_allowance: None,
                admission_no_progress: 0,
                slots: HashMap::new(),
                cold_pages: HashMap::new(),
                pinned: HashSet::new(),
                pinned_bytes: 0,
                pin_hit_step: HashMap::new(),
                pin_granule_hashes: HashMap::new(),
                pending_prefetch: None,
                prefetch_stats: PrefetchStats::default(),
            }),
            routed_guards_active: AtomicU64::new(0),
            prefill_double_buffer_enabled: prefill_double_buffer_enabled(),
            prefill_pipeline: Mutex::new(None),
        }
    }

    /// Build a residency cache whose budget is *leased* from `governor` rather
    /// than chosen here.
    ///
    /// This cache holds device memory for as long as a model is loaded, so a
    /// budget it picks for itself is a second ledger over the same VRAM the
    /// governor is dividing between KV and everything else. Nothing reconciles
    /// the two: grant KV most of an 8 GiB card and let this default to 4 GiB,
    /// and both are individually satisfied while the card is oversubscribed.
    ///
    /// The lease is taken under [`MemoryRole::Weights`], which is what these
    /// bytes are and which already carries the right eviction semantics --
    /// immutable, shareable, and re-readable from the package on disk, so the
    /// cheapest thing to demote under pressure.
    ///
    /// # Errors
    ///
    /// If the tier cannot grant `budget_bytes`. Failing here is the point: it
    /// says the model does not fit *before* pages start being admitted, rather
    /// than letting two budgets agree separately and discovering it at a
    /// `cuMemAlloc` in the middle of generation.
    pub fn new_leased(
        runtime: Arc<CudaRuntime>,
        budget_bytes: u64,
        governor: &dyn onnx_runtime_memory_governor::MemoryGovernor,
        tier: onnx_runtime_memory_api::Tier,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> Result<Self, onnx_runtime_memory_api::MemoryError> {
        let lease = governor.reserve(
            tier,
            budget_bytes,
            onnx_runtime_memory_api::MemoryRole::Weights,
            holder,
        )?;
        replace_global_budget(0, lease.bytes());
        Ok(Self {
            runtime: Arc::clone(&runtime),
            queue: None,
            scan_resistant_dense: false,
            byte_aware: false,
            evict_order_probe: EvictOrderProbe::Lru,
            zero_copy_hybrid: false,
            host_registry: Mutex::new(HostMapRegistry::new()),
            physical: OnceLock::new(),
            context_scope: OnceLock::new(),
            context_terminated: AtomicBool::new(false),
            staging_pool: PinnedStagingPool::new(Arc::clone(&runtime)),
            route_reservations: Mutex::new(HashMap::new()),
            route_retirement_counters: Arc::new(RouteReservationRetirementCounters::default()),
            inner: Mutex::new(ResidencyInner {
                policy: WeightResidencyPolicy::new(lease.bytes()),
                lease: Some(lease),
                pages: HashMap::new(),
                mapped_allowance: None,
                admission_no_progress: 0,
                slots: HashMap::new(),
                cold_pages: HashMap::new(),
                pinned: HashSet::new(),
                pinned_bytes: 0,
                pin_hit_step: HashMap::new(),
                pin_granule_hashes: HashMap::new(),
                pending_prefetch: None,
                prefetch_stats: PrefetchStats::default(),
            }),
            routed_guards_active: AtomicU64::new(0),
            prefill_double_buffer_enabled: prefill_double_buffer_enabled(),
            prefill_pipeline: Mutex::new(None),
        })
    }

    /// Bytes this cache is entitled to, and whether that came from a governor.
    ///
    /// `false` means the budget was chosen locally and nothing reconciles it
    /// with any other claim on the same device.
    pub fn budget(&self) -> (u64, bool) {
        let inner = self.inner.lock().expect("residency lock poisoned");
        (
            inner.policy.budget,
            inner.lease.is_some() || inner.mapped_allowance.is_some(),
        )
    }

    /// Replace the locally chosen budget before the cache is governed.
    ///
    /// Automatic `--vram-limit` offload must leave room for native KV and fixed
    /// state. The CUDA EP is constructed before those bytes are known, so the
    /// engine corrects the provisional residency budget after sizing the
    /// session but before adoption. Refusing once governed prevents silently
    /// shrinking a lease while pages may already be resident.
    pub fn set_ungoverned_budget(
        &self,
        budget_bytes: u64,
    ) -> Result<u64, onnx_runtime_memory_api::MemoryError> {
        let mut inner = self.inner.lock().expect("residency lock poisoned");
        if inner.lease.is_some() || inner.mapped_allowance.is_some() {
            return Ok(inner.policy.budget);
        }
        let old = inner.policy.budget;
        inner.policy.budget = budget_bytes;
        replace_global_budget(old, budget_bytes);
        Ok(inner.policy.budget)
    }

    /// Replace a locally chosen budget with one leased from `governor`.
    ///
    /// The execution provider is built before the engine's governor exists, so
    /// the cache starts with the operator's figure or a default. This is where
    /// that becomes a claim the rest of the system can see. Nothing has paged in
    /// yet at that point, so no resident bytes are stranded by the swap.
    ///
    /// Asks for the budget it already had. That figure is what the operator
    /// pinned or what the EP defaulted to; the governor's job here is to say
    /// whether the device can actually afford it alongside everything else, not
    /// to invent a different number.
    ///
    /// # Errors
    ///
    /// If the tier cannot grant it. The budget is left as it was, so a caller
    /// that chooses to continue ungoverned is no worse off than before -- but it
    /// now knows.
    pub fn adopt_governed_budget(
        &self,
        governor: &dyn onnx_runtime_memory_governor::MemoryGovernor,
        tier: onnx_runtime_memory_api::Tier,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> Result<u64, onnx_runtime_memory_api::MemoryError> {
        if let Some(physical) = self.physical.get() {
            if physical.governor.authority_id(Tier::Device) != governor.authority_id(tier) {
                return Err(onnx_runtime_memory_api::MemoryError::InvalidRequest {
                    tier: tier.name(),
                    requested: 0,
                    reason: "VMM weight residency was built with a different physical-memory authority",
                });
            }
            let mut inner = self.lock();
            if inner.mapped_allowance.is_none() {
                inner.mapped_allowance = Some(governor.reserve_mapped_allowance(
                    tier,
                    inner.policy.budget,
                    onnx_runtime_memory_api::MemoryRole::Weights,
                    holder,
                )?);
            }
            return Ok(inner.policy.budget);
        }
        let requested = {
            let inner = self.inner.lock().expect("residency lock poisoned");
            if inner.lease.is_some() {
                return Ok(inner.policy.budget);
            }
            inner.policy.budget
        };
        let lease = governor.reserve(
            tier,
            requested,
            onnx_runtime_memory_api::MemoryRole::Weights,
            holder,
        )?;
        let granted = lease.bytes();
        let mut inner = self.inner.lock().expect("residency lock poisoned");
        let old = inner.policy.budget;
        inner.policy.budget = granted;
        inner.lease = Some(lease);
        replace_global_budget(old, granted);
        Ok(granted)
    }

    /// Current [`onnx_runtime_ep_api::ResizeSafePoint`] snapshot for this
    /// cache: capture state comes from `runtime`, pending-deferred-release
    /// count comes from the installed provider queue (`0` when none is
    /// installed, matching `reclaim_mapped`'s own "no queue" refusal path),
    /// and in-flight admission comes from the existing bookkeeping this
    /// residency already tracks for the quarantine/no-progress paths.
    /// `multi_device` is always `true` when `device_count` is more than one:
    /// no existing barrier/authority in this codebase coordinates a resize
    /// across devices/TP, so a caller running under TP must pass its own
    /// device count and this fails closed rather than invent one.
    pub fn resize_safe_point(&self, device_count: usize) -> onnx_runtime_ep_api::ResizeSafePoint {
        let capturing = self.runtime.is_capturing().unwrap_or(true);
        let pending_deferred_releases = self
            .queue
            .as_ref()
            .map_or(0, |queue| queue.pending() as u64);
        let admission_in_flight = !in_flight_fill_quarantine()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty();
        onnx_runtime_ep_api::ResizeSafePoint {
            capturing,
            pending_deferred_releases,
            admission_in_flight,
            multi_device: device_count > 1,
            routed_guards_active: self.routed_guards_active.load(Ordering::SeqCst),
        }
    }

    /// The per-bank *dedicated* VMM reservation the coarse route-residency plan
    /// would remap for `value`, or `None` when this residency cannot provide one
    /// (issue #1810 Slice 7E).
    ///
    /// The shipped residency admits every paged weight into **one shared** VMM
    /// reservation ([`PhysicalAdmission::allocator`]) with per-key stable-VA
    /// slots (issue #716), keyed by page-key rather than by expert-bank
    /// [`ValueId`]. The coarse plan ([`Self::apply_coarse_residency_plan`])
    /// addresses each bank at *catalog-relative* offsets, which only a dedicated
    /// per-bank reservation (base at the bank's first byte) satisfies — so there
    /// is no per-bank reservation in this layout to hand back, and the install
    /// seam fail-closes with
    /// [`RouteResidencyBindingReject::NoPerBankReservation`](crate::route_residency::RouteResidencyBindingReject::NoPerBankReservation)
    /// rather than remapping the wrong bytes. The per-bank-reservation bridge is
    /// the disclosed Slice-7E residual; when a later slice admits routed banks
    /// into dedicated reservations this method returns `Some` and the same seam
    /// installs a real binding.
    pub fn install_route_bank_reservations(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        banks: &[FinalizedExpertBank],
        device_ordinal: i32,
    ) -> Result<RouteReservationAuthorities, RouteBankReservationReject> {
        let physical = self
            .physical
            .get()
            .ok_or(RouteBankReservationReject::NoPhysicalAdmission)?;
        let queue = self
            .queue
            .as_ref()
            .ok_or(RouteBankReservationReject::NoDeferredReleaseQueue)?;
        if banks.is_empty() {
            return Err(RouteBankReservationReject::NoBanks);
        }
        if device_ordinal < 0 {
            return Err(RouteBankReservationReject::InvalidDeviceOrdinal {
                ordinal: device_ordinal,
            });
        }
        let expected_device = onnx_runtime_memory_api::DeviceKey::device(device_ordinal as u32);
        let actual_device = physical.allocator.device_key();
        if actual_device != expected_device {
            return Err(RouteBankReservationReject::DeviceMismatch {
                expected: expected_device,
                actual: actual_device,
            });
        }

        // This mutex is also the install gate. Holding it through validation,
        // reservation and publication prevents concurrent first resolved
        // specializations from double-reserving the same executor.
        let mut installed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(existing) = installed.get(&executor) {
            existing
                .health
                .validate_artifact_scope(
                    provider,
                    executor,
                    artifact_generation,
                    device_ordinal as u32,
                )
                .map_err(
                    |reason| RouteBankReservationReject::ExistingReservationMismatch { reason },
                )?;
            validate_existing_route_reservations(existing, banks, device_ordinal).map_err(
                |reason| RouteBankReservationReject::ExistingReservationMismatch { reason },
            )?;
            return Ok(Self::authorities_from_set(existing));
        }

        let host_numa = onnx_runtime_cuda_memory::capability::host_numa_capability(device_ordinal)
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
        let device_location = onnx_runtime_cuda_memory::virtual_memory::PhysicalLocation::Device {
            ordinal: device_ordinal,
        };
        let host_location = onnx_runtime_cuda_memory::virtual_memory::PhysicalLocation::HostNuma {
            node: host_numa.host_numa_id,
        };
        let device_granularity =
            onnx_runtime_cuda_memory::virtual_memory::allocation_granularity_for_location(
                device_location,
            );
        let host_granularity =
            onnx_runtime_cuda_memory::virtual_memory::allocation_granularity_for_location(
                host_location,
            );
        if device_granularity != host_granularity {
            return Err(RouteBankReservationReject::GranularityMismatch {
                device: device_granularity,
                host: host_granularity,
            });
        }
        let granularity = device_granularity;

        let mut seen = HashSet::new();
        let mut external_ranges = Vec::<(PathBuf, usize, usize, ValueId)>::new();
        for bank in banks.iter().filter(|bank| bank.lazy_members().is_some()) {
            if bank.group().boundary == Some(LazyWeightBoundary::BlockQuantizedMoe) {
                return Err(RouteBankReservationReject::BlockQuantizedMoeUnavailable {
                    node: bank.group().node,
                });
            }
            if bank.group().boundary != Some(LazyWeightBoundary::QMoe) {
                return Err(RouteBankReservationReject::IdentityMismatch {
                    value: bank
                        .group()
                        .members
                        .first()
                        .copied()
                        .unwrap_or(ValueId(u32::MAX)),
                    reason: "only the production QMoE boundary has routed-bank telemetry".into(),
                });
            }
            let members: HashMap<_, _> = bank
                .lazy_members()
                .unwrap_or(&[])
                .iter()
                .map(|member| (member.value, member))
                .collect();
            if members.len() != bank.lazy_members().unwrap_or(&[]).len() {
                let value = bank
                    .lazy_members()
                    .unwrap_or(&[])
                    .iter()
                    .find(|candidate| {
                        bank.lazy_members()
                            .unwrap_or(&[])
                            .iter()
                            .filter(|other| other.value == candidate.value)
                            .count()
                            > 1
                    })
                    .map(|member| member.value)
                    .unwrap_or(ValueId(u32::MAX));
                return Err(RouteBankReservationReject::DuplicateValue { value });
            }
            for value in &bank.group().members {
                if !members.contains_key(value) {
                    return Err(RouteBankReservationReject::MissingFinalizedMember {
                        node: bank.group().node,
                        value: *value,
                    });
                }
            }
            for member in bank.lazy_members().unwrap_or(&[]) {
                if !bank.group().contains(member.value) {
                    return Err(RouteBankReservationReject::UnexpectedFinalizedMember {
                        node: bank.group().node,
                        value: member.value,
                    });
                }
                if !seen.insert(member.value) {
                    return Err(RouteBankReservationReject::DuplicateValue {
                        value: member.value,
                    });
                }
                if !member.catalog.is_pageable() {
                    return Err(RouteBankReservationReject::NonPageable {
                        value: member.value,
                    });
                }
                if member.catalog.path() != Some(member.external_path.as_path()) {
                    return Err(RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason:
                            "pageable bank catalog path differs from the finalized external property"
                                .into(),
                    });
                }
                let region = match member.weight.regions.as_slice() {
                    [region] => region,
                    _ => {
                        return Err(RouteBankReservationReject::IdentityMismatch {
                            value: member.value,
                            reason: "coarse bank members require one contiguous mmap identity"
                                .into(),
                        });
                    }
                };
                let expected_shape = &member.catalog.layout().source_shape;
                let endpoint = region.offset.checked_add(region.len).ok_or_else(|| {
                    RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason: "mmap range endpoint overflow".into(),
                    }
                })?;
                for (path, start, end, value) in &external_ranges {
                    if path == &member.external_path && region.offset < *end && *start < endpoint {
                        return Err(RouteBankReservationReject::OverlappingExternalRange {
                            first: *value,
                            second: member.value,
                            start: region.offset.max(*start),
                            end: endpoint.min(*end),
                        });
                    }
                }
                if endpoint > isize::MAX as usize
                    || region.mapping_id == 0
                    || Some(member.weight.boundary) != bank.group().boundary
                    || member.weight.dtype != member.catalog.dtype()
                    || member.weight.shape != *expected_shape
                    || region.offset != member.catalog.tensor_offset()
                    || region.len != member.catalog.tensor_len()
                    || member.weight.region_bytes_len() != member.catalog.tensor_len()
                    || region.len % granularity != 0
                {
                    return Err(RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason:
                            "boundary/format/shape/mmap mapping and catalog byte properties disagree"
                                .into(),
                    });
                }
                external_ranges.push((
                    member.external_path.clone(),
                    region.offset,
                    endpoint,
                    member.value,
                ));
                let mut prior_end = 0usize;
                for expert in 0..member.catalog.layout().experts {
                    let range = member.catalog.relative_range(expert).ok_or_else(|| {
                        RouteBankReservationReject::IdentityMismatch {
                            value: member.value,
                            reason: format!("expert {expert} has no exact relative byte range"),
                        }
                    })?;
                    let len = range.end.saturating_sub(range.start);
                    if range.start != prior_end
                        || range.end > member.catalog.tensor_len()
                        || range.start % granularity != 0
                        || len == 0
                        || len % granularity != 0
                    {
                        return Err(RouteBankReservationReject::UnalignedExpertRange {
                            value: member.value,
                            expert,
                            offset: range.start,
                            len,
                            granularity,
                        });
                    }
                    prior_end = range.end;
                }
                if prior_end != member.catalog.tensor_len() {
                    return Err(RouteBankReservationReject::IdentityMismatch {
                        value: member.value,
                        reason: "expert ranges do not exactly partition the tensor byte range"
                            .into(),
                    });
                }
            }
            let mut expert_counts = bank
                .lazy_members()
                .unwrap_or(&[])
                .iter()
                .map(|member| member.catalog.layout().experts);
            if let Some(first) = expert_counts.next()
                && expert_counts.any(|experts| experts != first)
            {
                return Err(RouteBankReservationReject::InconsistentExpertCount {
                    node: bank.group().node,
                });
            }
        }

        // Resolve every host artifact before reserving VA or charging either
        // governor tier. A materializer failure therefore cannot leave a
        // partially installed bank.
        let materialized = banks
            .iter()
            .flat_map(|bank| bank.lazy_members().unwrap_or(&[]))
            .map(|member| {
                let resident = member.weight.materialize().map_err(|error| {
                    RouteBankReservationReject::Materialization {
                        value: member.value,
                        reason: error.to_string(),
                    }
                })?;
                if resident.dtype != member.weight.dtype
                    || resident.shape != member.weight.shape
                    || resident.bytes().len() != member.catalog.tensor_len()
                {
                    return Err(RouteBankReservationReject::Materialization {
                        value: member.value,
                        reason: "resolved bytes differ from finalized dtype/shape/catalog".into(),
                    });
                }
                Ok((member.clone(), resident))
            })
            .collect::<Result<Vec<_>, RouteBankReservationReject>>()?;

        let context = self.runtime.cuda_context();
        let role = onnx_runtime_memory_api::MemoryRole::Weights;
        let holder_seed = executor.get().wrapping_mul(2);
        let device_pool =
            onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool::new_isolated_at_location(
                Arc::clone(&context),
                device_ordinal,
                device_location,
                0,
                physical.governor.as_ref(),
                onnx_runtime_memory_governor::HolderId::new(holder_seed.wrapping_add(0x1810)),
                role,
            )
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
        let host_pool =
            onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool::new_isolated_at_location(
                Arc::clone(&context),
                device_ordinal,
                host_location,
                0,
                physical.governor.as_ref(),
                onnx_runtime_memory_governor::HolderId::new(holder_seed.wrapping_add(0x1811)),
                role,
            )
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
        let reservation_queue: Arc<
            dyn onnx_runtime_cuda_memory::virtual_memory::DeferredReservationQueue,
        > = Arc::clone(queue)
            as Arc<dyn onnx_runtime_cuda_memory::virtual_memory::DeferredReservationQueue>;

        let health = RouteReservationHealth::new_scoped(
            provider,
            executor,
            artifact_generation,
            device_ordinal as u32,
            Arc::clone(&self.route_retirement_counters),
        )
        .ok_or_else(|| {
            RouteBankReservationReject::Reservation(
                "route-reservation generation identity exhausted".to_string(),
            )
        })?;
        let mut by_key = HashMap::new();
        let mut catalogs = HashMap::new();
        let mut allocators = HashMap::new();
        for (member, resident) in materialized {
            let allocator = Arc::new(
                onnx_runtime_cuda_memory::vmm_allocator::CudaVmmAllocator::new_with_physical_pool_and_reservation_queue(
                    Arc::clone(&context),
                    expected_device,
                    device_ordinal,
                    member.catalog.tensor_len(),
                    physical.governor.as_ref(),
                    onnx_runtime_memory_governor::HolderId::new(holder_seed.wrapping_add(0x1810)),
                    role,
                    Arc::clone(&device_pool),
                    Arc::clone(&reservation_queue),
                )
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?,
            );
            let full_range = 0..member.catalog.tensor_len();
            let ptr = allocator
                .allocate_committed(
                    member.catalog.tensor_len(),
                    granularity,
                    std::slice::from_ref(&full_range),
                )
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            let mut staging = self
                .runtime
                .alloc_pinned(member.catalog.tensor_len())
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            staging.as_mut_slice().copy_from_slice(resident.bytes());
            // SAFETY: `ptr` is the exact committed tensor reservation and the
            // pinned source remains live until the copy stream is synchronized.
            unsafe {
                self.runtime
                    .htod_async(staging.as_slice(), ptr.as_ptr() as CUdeviceptr)
            }
            .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            self.runtime
                .sync_copy_stream()
                .map_err(|error| RouteBankReservationReject::Reservation(error.to_string()))?;
            let reservation = Arc::new(RouteWeightReservation {
                identity: member.clone(),
                allocator: Arc::clone(&allocator),
                health: Arc::clone(&health),
                ptr: ptr.as_ptr() as CUdeviceptr,
                len: member.catalog.tensor_len(),
            });
            catalogs.insert(member.value, member.catalog.clone());
            allocators.insert(member.value, allocator);
            by_key.insert(member.value.0 as u64, reservation);
        }

        let set = Arc::new(RouteReservationSet {
            by_key,
            catalogs,
            allocators,
            device_pool,
            host_pool,
            groups: banks
                .iter()
                .filter(|bank| bank.lazy_members().is_some())
                .map(|bank| bank.group().clone())
                .collect(),
            health,
        });
        installed.insert(executor, Arc::clone(&set));
        Ok(Self::authorities_from_set(&set))
    }

    fn authorities_from_set(set: &RouteReservationSet) -> RouteReservationAuthorities {
        RouteReservationAuthorities {
            catalogs: set.catalogs.clone(),
            allocators: set.allocators.clone(),
            device_pool: Arc::clone(&set.device_pool),
            host_pool: Arc::clone(&set.host_pool),
            groups: set.groups.clone(),
            health: Arc::clone(&set.health),
        }
    }

    pub fn route_reservation_authorities(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<RouteReservationAuthorities> {
        let installed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        installed
            .get(&executor)
            .map(|set| Self::authorities_from_set(set))
    }

    pub(crate) fn take_route_bank_reservations(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<RouteReservationRetirementResources> {
        let removed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&executor);
        removed.map(|set| RouteReservationRetirementResources {
            _allocators: set.allocators.values().cloned().collect(),
            _device_pool: Arc::clone(&set.device_pool),
            _host_pool: Arc::clone(&set.host_pool),
        })
    }

    pub fn remove_route_bank_reservations(&self, executor: ExecutorInstanceId) -> bool {
        self.take_route_bank_reservations(executor).is_some()
    }

    pub fn route_reservation_count(&self) -> usize {
        self.route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    pub(crate) fn route_reservation_resource_stats(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<(usize, u64)> {
        self.route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&executor)
            .map(|set| {
                (
                    set.allocators.len(),
                    set.by_key
                        .values()
                        .map(|reservation| reservation.len as u64)
                        .sum(),
                )
            })
    }

    pub fn route_reservation_retirement_stats(&self) -> RouteReservationRetirementStats {
        self.route_retirement_counters.snapshot()
    }

    pub(crate) fn route_weight_page(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        weight: &LazyWeight,
        device: DeviceId,
    ) -> Result<Option<PagedWeight>, WeightHandleError> {
        let reservation = {
            let installed = self
                .route_reservations
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            installed
                .get(&executor)
                .and_then(|set| set.by_key.get(&key))
                .cloned()
        };
        let Some(reservation) = reservation else {
            return Ok(None);
        };
        reservation.health.ensure_usable().map_err(|reason| {
            WeightHandleError::DeviceBinding(format!(
                "route-bank value key {key} is unavailable because its executor-scoped \
                 reservation was invalidated after a failed atomic residency transition: \
                 {reason}; tear down and rebuild the executor"
            ))
        })?;
        if weight.boundary != reservation.identity.weight.boundary
            || weight.dtype != reservation.identity.weight.dtype
            || weight.shape != reservation.identity.weight.shape
            || weight.regions != reservation.identity.weight.regions
            || weight.region_bytes_len() != reservation.len
        {
            return Err(WeightHandleError::DeviceBinding(format!(
                "route-bank value key {key} no longer matches its finalized property identity"
            )));
        }
        let reservation_device = reservation.allocator.device_key();
        let requested_device = onnx_runtime_memory_api::DeviceKey::device(device.index);
        if device.device_type != DeviceType::Cuda || requested_device != reservation_device {
            return Err(WeightHandleError::DeviceBinding(format!(
                "route-bank value key {key} requested on {requested_device:?}, reservation is on \
                 {reservation_device:?}"
            )));
        }
        let ptr = reservation.ptr;
        let keep_alive: Arc<dyn std::any::Any + Send + Sync> = reservation;
        Ok(Some(PagedWeight::new(
            ptr as *const std::ffi::c_void,
            device,
            weight.region_bytes_len(),
            keep_alive,
        )))
    }

    /// The executor-scoped dedicated VMM reservation for one finalized bank
    /// member. Graph-local ValueIds cannot collide across sibling executors.
    pub fn coarse_route_bank_reservation(
        &self,
        executor: ExecutorInstanceId,
        value: onnx_runtime_ir::ValueId,
    ) -> Option<Arc<crate::vmm_allocator::CudaVmmAllocator>> {
        self.route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&executor)?
            .allocators
            .get(&value)
            .cloned()
    }

    pub(crate) fn route_reservation_health(
        &self,
        executor: ExecutorInstanceId,
        value: ValueId,
    ) -> Option<Arc<RouteReservationHealth>> {
        let installed = self
            .route_reservations
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let set = installed.get(&executor)?;
        set.allocators
            .contains_key(&value)
            .then(|| Arc::clone(&set.health))
    }

    /// #1810 Slice 5 — Apply a [`ResidencyPlan`] at the model-load coarse
    /// boundary, delegating to
    /// [`crate::coarse_residency::apply_residency_plan_at_boundary`].
    ///
    /// This is a thin, byte-identical-when-disabled convenience wrapper: it
    /// is off by default (gated by
    /// [`crate::coarse_residency::COARSE_RESIDENCY_ENABLE_ENV`]) and, when
    /// off, returns a no-op outcome without touching any allocator. When on,
    /// every mutation goes through the Slice-4 transition primitive with
    /// full safe-point / drain / rollback semantics.
    ///
    /// `expert_groups` should be
    /// [`onnx_runtime_ep_api::expert_weight_groups`] derived from the same
    /// graph these catalogs came from, so multi-tensor logical experts
    /// (fc1/fc2/fc3/scales of one QMoE bank) are tiered atomically. Pass
    /// `&[]` to validate every value independently (no cross-tensor
    /// grouping).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_coarse_residency_plan(
        &self,
        plan: &onnx_runtime_ep_api::ResidencyPlan,
        catalogs: &std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            onnx_runtime_ir::weight_layout::WeightRegionCatalog,
        >,
        allocators: &std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            Arc<onnx_runtime_cuda_memory::vmm_allocator::CudaVmmAllocator>,
        >,
        device_pool: &Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
        host_pool: &Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
        device_count: usize,
        device_ordinal: i32,
        expert_groups: &[onnx_runtime_ep_api::ExpertWeightGroup],
    ) -> crate::coarse_residency::BoundaryApplicationOutcome {
        crate::coarse_residency::apply_residency_plan_at_boundary(
            &self.runtime,
            self,
            plan,
            catalogs,
            allocators,
            device_pool,
            host_pool,
            device_count,
            device_ordinal,
            expert_groups,
        )
    }

    /// Apply a coarse plan for an executor generation whose immutable artifact
    /// configuration already resolved route residency as enabled.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_resolved_coarse_residency_plan(
        &self,
        plan: &onnx_runtime_ep_api::ResidencyPlan,
        catalogs: &std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            onnx_runtime_ir::weight_layout::WeightRegionCatalog,
        >,
        allocators: &std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            Arc<onnx_runtime_cuda_memory::vmm_allocator::CudaVmmAllocator>,
        >,
        device_pool: &Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
        host_pool: &Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
        device_count: usize,
        device_ordinal: i32,
        expert_groups: &[onnx_runtime_ep_api::ExpertWeightGroup],
    ) -> crate::coarse_residency::BoundaryApplicationOutcome {
        crate::coarse_residency::apply_resolved_residency_plan_at_boundary(
            &self.runtime,
            self,
            plan,
            catalogs,
            allocators,
            device_pool,
            host_pool,
            device_count,
            device_ordinal,
            expert_groups,
        )
    }

    /// Prove residency for a QMoE-family dispatch and mint a guard that keeps
    /// this residency's resize seam closed until the guard is dropped.
    ///
    /// This wraps [`onnx_runtime_ep_api::prove_routed_residency`] (pure
    /// validation over `catalog`) with the one piece only this residency
    /// owner can add: an unforgeable, counted lifetime. The bytes themselves
    /// are already resident by the time this is called — every input this
    /// method's caller (`execute_kernel`) is proving over has already been
    /// paged in via the existing `resident_mapped` call on the same
    /// dispatch — so this mints the typed attestation of *which* coverage
    /// claim (whole-bank, today always) the caller may rely on, and blocks
    /// `resize_safe_point` from reporting a safe point for as long as any
    /// guard remains alive, so a concurrent resize cannot relocate or unmap
    /// what this dispatch was just promised is resident.
    pub fn acquire_routed_residency(
        self: &Arc<Self>,
        requirement: onnx_runtime_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &onnx_runtime_ir::weight_layout::WeightRegionCatalog,
    ) -> RoutedResidencyGuard {
        let proof = onnx_runtime_ep_api::prove_routed_residency(requirement, catalog);
        self.routed_guards_active.fetch_add(1, Ordering::SeqCst);
        RoutedResidencyGuard {
            proof,
            residency: Arc::clone(self),
            _reservation_use: None,
        }
    }

    pub(crate) fn acquire_route_reservation_use(
        self: &Arc<Self>,
        executor: ExecutorInstanceId,
        device_ordinal: u32,
        requirement: onnx_runtime_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &onnx_runtime_ir::weight_layout::WeightRegionCatalog,
        health: Arc<RouteReservationHealth>,
    ) -> Result<RoutedResidencyGuard, String> {
        let generation = health.generation().ok_or_else(|| {
            "route reservation use requires an executor/device/generation identity".to_string()
        })?;
        let reservation_use = health.acquire_use(executor, device_ordinal, generation)?;
        let proof = onnx_runtime_ep_api::prove_routed_residency(requirement, catalog);
        self.routed_guards_active.fetch_add(1, Ordering::SeqCst);
        Ok(RoutedResidencyGuard {
            proof,
            residency: Arc::clone(self),
            _reservation_use: Some(reservation_use),
        })
    }

    /// Execute an accepted [`onnx_runtime_ep_api::ResidencyResizePlan`].
    ///
    /// This is the *only* place a resize plan turns into bytes actually
    /// moved: a grow calls the existing `MemoryLease::grow` path (the same
    /// one `admit_committed_span`'s over-budget handling already uses); a
    /// shrink calls the existing `ReclaimableMappedHolder::reclaim_mapped`
    /// (the same governor-driven LRU-eviction-and-wait-for-idle mechanism)
    /// when a mapped allowance is installed, or the equivalent plain-lease
    /// evict-then-shrink otherwise. Neither mechanism is reimplemented here —
    /// this method only re-validates the safe point immediately before
    /// committing (in case time passed between planning and execution) and
    /// reports what happened.
    ///
    /// Fails closed rather than shrinking without a lease: an ungoverned
    /// cache (no `lease`, no `mapped_allowance`) has nothing a shrink could
    /// safely return bytes to, mirroring `set_ungoverned_budget`'s existing
    /// refusal to shrink once nothing governs the budget.
    pub fn execute_resize(
        &self,
        plan: onnx_runtime_ep_api::ResidencyResizePlan,
        device_count: usize,
    ) -> onnx_runtime_ep_api::ResidencyResizeOutcome {
        use onnx_runtime_ep_api::{ResidencyResizeOutcome, ResidencyResizePlan, ResizeRejection};

        let safe_point = self.resize_safe_point(device_count);
        let request = match plan {
            ResidencyResizePlan::Rejected { request, reason } => {
                let (before, _) = self.budget();
                return ResidencyResizeOutcome {
                    direction: request.direction,
                    requested_bytes: request.target_bytes,
                    accepted_bytes: 0,
                    before_bytes: before,
                    after_bytes: before,
                    rejection: Some(reason),
                    rollback_count: 0,
                    safe_point,
                };
            }
            ResidencyResizePlan::Accepted(request) => request,
        };

        let (before, governed) = self.budget();
        // Re-check the safe point right before committing: planning and
        // execution can be separated in time by the caller, and nothing
        // about a `ResidencyResizePlan::Accepted` promises the world hasn't
        // moved since it was built.
        if let Some(reason) = safe_point.blocking_reason() {
            return ResidencyResizeOutcome {
                direction: request.direction,
                requested_bytes: request.target_bytes,
                accepted_bytes: 0,
                before_bytes: before,
                after_bytes: before,
                rejection: Some(ResizeRejection::NotSafePoint(reason)),
                rollback_count: 0,
                safe_point,
            };
        }

        match request.direction {
            onnx_runtime_ep_api::ResizeDirection::Grow => {
                let mut inner = self.inner.lock().expect("residency lock poisoned");
                match inner.lease.as_mut() {
                    Some(lease) => match lease.grow(request.target_bytes) {
                        Ok(()) => {
                            inner.policy.budget =
                                inner.policy.budget.saturating_add(request.target_bytes);
                            let after = inner.policy.budget;
                            replace_global_budget(before, after);
                            ResidencyResizeOutcome {
                                direction: request.direction,
                                requested_bytes: request.target_bytes,
                                accepted_bytes: request.target_bytes,
                                before_bytes: before,
                                after_bytes: after,
                                rejection: None,
                                rollback_count: 0,
                                safe_point,
                            }
                        }
                        Err(error) => ResidencyResizeOutcome {
                            direction: request.direction,
                            requested_bytes: request.target_bytes,
                            accepted_bytes: 0,
                            before_bytes: before,
                            after_bytes: before,
                            rejection: Some(ResizeRejection::ExecutionFailed(error.to_string())),
                            rollback_count: 1,
                            safe_point,
                        },
                    },
                    None => ResidencyResizeOutcome {
                        direction: request.direction,
                        requested_bytes: request.target_bytes,
                        accepted_bytes: 0,
                        before_bytes: before,
                        after_bytes: before,
                        rejection: Some(ResizeRejection::ExecutionFailed(
                            "growing an ungoverned budget has no lease to grow; adopt a governed \
                             budget first"
                                .into(),
                        )),
                        rollback_count: 0,
                        safe_point,
                    },
                }
            }
            onnx_runtime_ep_api::ResizeDirection::Shrink => {
                if !governed {
                    // Mirrors `set_ungoverned_budget`'s existing refusal to
                    // shrink once nothing governs the budget: shrinking here
                    // would return bytes no lease is tracking.
                    return ResidencyResizeOutcome {
                        direction: request.direction,
                        requested_bytes: request.target_bytes,
                        accepted_bytes: 0,
                        before_bytes: before,
                        after_bytes: before,
                        rejection: Some(ResizeRejection::ExecutionFailed(
                            "shrinking an ungoverned budget has no lease/allowance to release \
                             into; refusing rather than silently shrinking a resident cache"
                                .into(),
                        )),
                        rollback_count: 0,
                        safe_point,
                    };
                }
                let has_mapped_allowance = self
                    .inner
                    .lock()
                    .expect("residency lock poisoned")
                    .mapped_allowance
                    .is_some();
                if has_mapped_allowance {
                    use onnx_runtime_memory_governor::ReclaimableMappedHolder as _;
                    match self.reclaim_mapped(request.target_bytes) {
                        Ok(report) => {
                            let after = before.saturating_sub(report.reclaimed_bytes);
                            ResidencyResizeOutcome {
                                direction: request.direction,
                                requested_bytes: request.target_bytes,
                                accepted_bytes: report.reclaimed_bytes,
                                before_bytes: before,
                                after_bytes: after,
                                rejection: None,
                                rollback_count: 0,
                                safe_point,
                            }
                        }
                        Err(error) => ResidencyResizeOutcome {
                            direction: request.direction,
                            requested_bytes: request.target_bytes,
                            accepted_bytes: 0,
                            before_bytes: before,
                            after_bytes: before,
                            rejection: Some(ResizeRejection::ExecutionFailed(error.to_string())),
                            rollback_count: 1,
                            safe_point,
                        },
                    }
                } else {
                    // Governed by a plain `MemoryLease` (no mapped-allowance
                    // VMM path installed): evict LRU pages directly and shrink
                    // the lease by exactly what was freed, same population
                    // `reclaim_mapped` uses for the VMM path.
                    let mut inner = self.inner.lock().expect("residency lock poisoned");
                    let mut reclaimed = 0u64;
                    let max_attempts = inner.pages.len();
                    let mut attempts = 0usize;
                    while reclaimed < request.target_bytes && attempts < max_attempts {
                        let Some(key) = inner.next_evictable_key(WeightEvictionPolicy::Lru) else {
                            break;
                        };
                        let bytes = inner.policy.bytes_by_key.get(&key).copied().unwrap_or(0);
                        // Use the same helper every other eviction call site
                        // uses so the process-global resident-byte/eviction
                        // gauges stay in lockstep with this instance's own
                        // accounting, instead of drifting stale.
                        inner.remove_page(key);
                        reclaimed = reclaimed.saturating_add(bytes);
                        attempts += 1;
                    }
                    let returned = match inner.lease.as_mut() {
                        Some(lease) => lease.shrink(reclaimed),
                        None => 0,
                    };
                    inner.policy.budget = inner.policy.budget.saturating_sub(returned);
                    let after = inner.policy.budget;
                    drop(inner);
                    replace_global_budget(before, after);
                    ResidencyResizeOutcome {
                        direction: request.direction,
                        requested_bytes: request.target_bytes,
                        accepted_bytes: returned,
                        before_bytes: before,
                        after_bytes: after,
                        rejection: None,
                        rollback_count: 0,
                        safe_point,
                    }
                }
            }
        }
    }

    /// Select the asynchronous (default `true`) vs synchronous page-in path.
    /// Install the provider/context-owned deferred release queue.
    ///
    /// Every page this cache hands out then releases its device memory through
    /// that queue, after completion events recorded on both the compute and the
    /// copy stream — so an eviction never drains a stream and a page's backing
    /// stays alive until the release terminally completes.
    pub fn with_deferred_release_queue(mut self, queue: Arc<CudaDeferredReleaseQueue>) -> Self {
        self.queue = Some(queue);
        self
    }

    pub fn install_context_scope(
        &self,
        scope: onnx_runtime_memory_governor::MemoryContextScope,
    ) -> Result<(), &'static str> {
        self.context_scope
            .set(scope)
            .map_err(|_| "weight residency context scope was already installed")
    }

    fn enter_context_operation(
        &self,
    ) -> Result<Option<onnx_runtime_memory_governor::MemoryContextOperation>, WeightHandleError>
    {
        if self.context_terminated.load(Ordering::Acquire) {
            return Err(WeightHandleError::DeviceBinding(
                "weight residency belongs to a terminated provider context".into(),
            ));
        }
        self.context_scope
            .get()
            .map(onnx_runtime_memory_governor::MemoryContextScope::enter)
            .transpose()
            .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
    }

    /// Discharge residency-owned authority capacity after externally confirmed
    /// context termination. No CUDA operation is performed.
    pub fn confirm_context_terminated(&self) {
        if self.context_terminated.swap(true, Ordering::AcqRel) {
            return;
        }
        let (allowance, lease) = {
            let mut inner = self.lock();
            // Context loss is terminal for every baked address. In particular,
            // a refill that was pending when teardown was confirmed must not
            // later restore the slot to idle and expose a pointer into the dead
            // context; finish_refill's compare-exchange preserves this poison.
            for slot in inner.slots.values() {
                slot.state.poison();
            }
            let allowance = inner.mapped_allowance.take();
            let lease = inner.lease.take();
            inner.policy.budget = 0;
            (allowance, lease)
        };
        if let Some(allowance) = allowance {
            allowance.confirm_context_terminated();
        }
        drop(lease);
    }

    /// The deferred release queue this cache hands page releases to.
    pub fn deferred_release_queue(&self) -> Option<&Arc<CudaDeferredReleaseQueue>> {
        self.queue.as_ref()
    }

    pub fn with_async_pagein(self, async_pagein: bool) -> Self {
        let _ = async_pagein;
        self
    }

    /// Select whether dense per-layer weights use scan-resistant residency.
    pub fn with_scan_resistant_dense(mut self, scan_resistant_dense: bool) -> Self {
        self.scan_resistant_dense = scan_resistant_dense;
        self
    }

    /// Select the rejected byte-aware admission experiment for isolated policy
    /// tests. CUDA provider construction never exposes an enabled pager.
    pub fn with_byte_aware_residency(mut self, byte_aware: bool) -> Self {
        self.byte_aware = byte_aware;
        self
    }

    /// Select the eviction victim order for the size-blind admission path (#888
    /// investigation). Default [`EvictOrderProbe::Lru`] is byte-identical to the
    /// shipped path; other orders isolate whether decode correctness depends on
    /// eviction order independently of byte-aware's retain-vs-bypass change.
    pub fn with_evict_order_probe(mut self, evict_order_probe: EvictOrderProbe) -> Self {
        self.evict_order_probe = evict_order_probe;
        self
    }

    /// Select the zero-copy hybrid (#864): read the cold, over-budget weight
    /// remainder in place from host-mapped memory instead of copying it into
    /// VRAM every decode step. Only effective once VMM stable-VA admission is
    /// installed; inert (byte-identical) otherwise.
    pub fn with_zero_copy_hybrid(mut self, zero_copy_hybrid: bool) -> Self {
        self.zero_copy_hybrid = zero_copy_hybrid;
        self
    }

    /// Use the production VMM arena and its existing committed-byte authority
    /// for weight pages. The configured cache budget remains an observability
    /// value; admission is governed by incremental authority-owned bytes, not
    /// by a second private lease.
    pub fn with_vmm_admission(
        self,
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self, WeightHandleError> {
        if self.lock().lease.is_some() {
            return Err(WeightHandleError::DeviceBinding(
                "cannot install VMM physical admission on a cache that already holds a \
                 content-byte governor lease"
                    .into(),
            ));
        }
        if !vmm_committed_authority_matches(allocator.as_ref(), governor.as_ref()) {
            return Err(WeightHandleError::DeviceBinding(format!(
                "VMM weight residency and its governor must share one committed-byte \
                     authority (allocator: {:?}, governor: {:?})",
                allocator.committed_byte_authority(),
                governor.authority_id(Tier::Device)
            )));
        }
        let _ = self.physical.set(PhysicalAdmission {
            allocator,
            governor,
        });
        Ok(self)
    }

    pub(crate) fn install_vmm_admission(
        &self,
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<(), WeightHandleError> {
        if self.lock().lease.is_some() {
            return Err(WeightHandleError::DeviceBinding(
                "cannot install VMM physical admission on a cache that already holds a \
                 content-byte governor lease"
                    .into(),
            ));
        }
        if !vmm_committed_authority_matches(allocator.as_ref(), governor.as_ref()) {
            return Err(WeightHandleError::DeviceBinding(format!(
                "VMM weight residency and its governor must share one committed-byte \
                     authority (allocator: {:?}, governor: {:?})",
                allocator.committed_byte_authority(),
                governor.authority_id(Tier::Device)
            )));
        }
        self.physical
            .set(PhysicalAdmission {
                allocator,
                governor,
            })
            .map_err(|_| {
                WeightHandleError::DeviceBinding(
                    "VMM weight residency admission was installed more than once".into(),
                )
            })
    }

    /// Ahead-of-need `BlockQuantizedMoE` prefill prefetch (issue #82 cycle 7):
    /// start copying `key`'s device page before the node that needs it
    /// actually dispatches.
    ///
    /// Called from the executor's generic look-ahead
    /// (`prefetch_lazy_weights_after`), strictly before the dispatch that will
    /// call [`Self::resident_mapped`] (or [`Self::resident`]) for the same
    /// `key`. Returns `Ok(true)` only when a transfer was genuinely started
    /// asynchronously; the caller uses that to attribute a launch gap to
    /// prefetch overlap. `Ok(false)` always means "no transfer started,
    /// on-demand paging will run at its normal rate" -- never an error, and
    /// indistinguishable from this method not existing, which is what keeps
    /// every dense/`QMoE` boundary's behaviour byte-for-byte unchanged.
    ///
    /// Declines whenever the invariant this increment can prove is not met
    /// (see the overlap invariant documented on [`PendingPrefetch`]):
    /// - `weight.boundary != BlockQuantizedMoe` -- out of scope for this
    ///   cycle; dense/`QMoE` weights are untouched.
    /// - VMM stable-VA admission or the zero-copy hybrid is installed -- both
    ///   have their own admission/eviction state machines this increment does
    ///   not touch or duplicate.
    /// - `key` is already resident (nothing to prefetch), or a prefetch is
    ///   already in flight for `key` or for a different key -- the single
    ///   `pending_prefetch` slot is the entire "one provably-known next
    ///   boundary" safety story; see [`PendingPrefetch`].
    /// - `!can_fit(bytes)` -- never evict a resident page to make room for a
    ///   prefetch: the page a prefetch would have to evict may be the very one
    ///   an in-flight kernel is reading right now.
    pub fn prefetch_block_quantized_moe(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> Result<bool, WeightHandleError> {
        if weight.boundary != LazyWeightBoundary::BlockQuantizedMoe {
            return Ok(false);
        }
        if self.physical.get().is_some() || self.zero_copy_hybrid {
            GLOBAL_PREFETCH_DECLINED_UNSUPPORTED.fetch_add(1, Ordering::Relaxed);
            self.lock().prefetch_stats.declined_unsupported += 1;
            return Ok(false);
        }
        let bytes = weight.region_bytes_len() as u64;
        if bytes == 0 {
            return Ok(false);
        }
        {
            let mut inner = self.lock();
            if inner.pages.contains_key(&key) {
                GLOBAL_PREFETCH_DECLINED_RESIDENT.fetch_add(1, Ordering::Relaxed);
                inner.prefetch_stats.declined_resident += 1;
                return Ok(false);
            }
            if inner.pending_prefetch.is_some() {
                // Either this exact key is already being prefetched (nothing
                // further to do) or a different one is in flight -- the
                // single-slot invariant means a second candidate cannot
                // preempt or queue behind the first, so both cases decline
                // identically.
                GLOBAL_PREFETCH_DECLINED_BUSY.fetch_add(1, Ordering::Relaxed);
                inner.prefetch_stats.declined_busy += 1;
                return Ok(false);
            }
            if !inner.policy.can_fit(bytes) {
                GLOBAL_PREFETCH_DECLINED_BUDGET.fetch_add(1, Ordering::Relaxed);
                inner.prefetch_stats.declined_budget += 1;
                return Ok(false);
            }
        }
        // Soundness gate (issue #82): a look-ahead prefetch needs the pinned
        // staging pool to retain *two* concurrently-live buffers of this
        // boundary's byte size in steady state -- the buffer this call is
        // about to acquire for `key`, and the buffer the *previous* turn's
        // promoted prefetch releases moments later (see
        // `PinnedStagingPool::can_retain_concurrent`'s doc for the exact
        // call-order argument). If the pool's retention bounds cannot hold
        // both, every steady-state cycle would evict one on release and pay a
        // fresh `cuMemHostAlloc`/`cuMemFreeHost` pair -- reintroducing issue
        // #837's cost for a path meant to avoid it, and potentially costing
        // more than the transfer this prefetch is trying to hide. Decline up
        // front rather than land a silently self-defeating "optimization".
        if !self.staging_pool.can_retain_concurrent(bytes as usize, 2) {
            let mut inner = self.lock();
            GLOBAL_PREFETCH_DECLINED_POOL_CAPACITY.fetch_add(1, Ordering::Relaxed);
            inner.prefetch_stats.declined_pool_capacity += 1;
            return Ok(false);
        }
        // Do the actual work with the lock released: filling the staging
        // buffer from mmap and enqueuing the H2D copy must not block a
        // concurrent on-demand page-in for a different key.
        let mut staging = self
            .staging_pool
            .acquire(bytes as usize)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("pinned alloc: {error}")))?;
        fill_staging_from_regions(weight, source, staging.staging_mut())?;
        let ptr = self
            .runtime
            .alloc_raw(bytes as usize)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("VRAM alloc: {error}")))?;
        let page = Arc::new(CudaWeightPage {
            runtime: Arc::clone(&self.runtime),
            queue: self.queue.clone(),
            allocation: WeightAllocation::Runtime,
            ptr,
            len: bytes as usize,
            dtype: weight.dtype,
            shape: weight.shape.clone(),
        });
        // SAFETY: `ptr` is a fresh `bytes`-byte device allocation `page` now
        // owns exclusively; `staging` holds exactly `bytes` valid bytes and is
        // kept alive (stored in `pending_prefetch`, not dropped/released)
        // until `promote_pending_prefetch` proves the transfer stream's read
        // of it has completed via `resolve_prefetch_fence` and returns it to
        // the pool with that witness.
        if let Err(error) = unsafe { self.runtime.htod_async(staging.as_slice(), ptr) } {
            // Nothing was published to `pending_prefetch`; `page`'s Drop
            // returns its VRAM through the deferred-release queue, and
            // `staging`'s Drop (leak-safe fallback, never reuse-while-in-
            // flight) frees its pinned host pages -- no accounting needs
            // undoing.
            return Err(WeightHandleError::DeviceBinding(format!(
                "H2D prefetch enqueue: {error}"
            )));
        }
        // Real DMA bytes were enqueued regardless of whether this prefetch is
        // later promoted or lost a race and is discarded -- `GLOBAL_HTOD_BYTES`
        // is "bytes actually streamed H2D", and a discarded prefetch still
        // streamed them (wasted, like a bypassed page-in re-streaming the same
        // bytes; see `GLOBAL_BYPASSED_PAGE_IN_BYTES`).
        GLOBAL_HTOD_BYTES.fetch_add(bytes, Ordering::Relaxed);
        let fence_id = self
            .runtime
            .record_copy_fence()
            .map_err(|error| WeightHandleError::DeviceBinding(format!("record fence: {error}")))?;
        let mut inner = self.lock();
        if inner.pages.contains_key(&key) || inner.pending_prefetch.is_some() {
            // Lost the race to an on-demand page-in (or a different prefetch)
            // that ran while the lock above was released. Resolve the fence
            // (minting the completion witness) so returning `staging` to the
            // pool cannot race the DMA read, then discard everything just
            // built; there is nothing to admit.
            drop(inner);
            match self.runtime.resolve_prefetch_fence(fence_id) {
                Ok(completed) => staging.retire(completed),
                Err(error) => {
                    let (detail, completion) = error.into_parts();
                    if matches!(completion, FailedHtodCompletion::MayBeInFlight) {
                        // Neither the fence-specific wait nor the fallback
                        // copy-stream sync could prove the DMA read of
                        // `staging` (and write into `page`, discarded here)
                        // has ended. Quarantine both for process lifetime
                        // rather than free memory a driver-level transfer
                        // might still be touching -- the same rule
                        // `handle_pinned_refill_failure` and
                        // `upload_staged_async_inner` already apply to this
                        // exact hazard.
                        quarantine_in_flight_fill(Box::new((page, staging)));
                    } else {
                        // `Completed`: the fallback copy-stream sync proved
                        // the read ended, so it is safe to let `staging`'s
                        // ordinary `Drop` free its pinned pages -- this
                        // doomed attempt never entered the pool's own reuse
                        // bookkeeping.
                        eprintln!(
                            "cuda_ep: note: prefetch fence resolution recovered via a fallback \
                             copy-stream sync while discarding a lost-race prefetch: {detail}"
                        );
                    }
                }
            }
            return Ok(false);
        }
        inner.pending_prefetch = Some(PendingPrefetch {
            key,
            page,
            fence_id,
            staging,
            bytes,
        });
        inner.prefetch_stats.issued += 1;
        inner.prefetch_stats.issued_bytes += bytes;
        drop(inner);
        GLOBAL_PREFETCH_ISSUED.fetch_add(1, Ordering::Relaxed);
        GLOBAL_PREFETCH_ISSUED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        Ok(true)
    }

    /// Promote `key`'s pending prefetch (if any) into the resident set:
    /// resolve its transfer fence (ordering the compute stream after the copy
    /// and host-verifying the source staging buffer's read is complete), then
    /// run it through the same [`Self::admit`] every on-demand page-in uses,
    /// so accounting, eviction bookkeeping, and hit stats are identical
    /// whichever way the page arrived.
    ///
    /// Returns `None` when there is no pending prefetch for `key` (including
    /// when a *different* key's prefetch is pending -- it is left untouched
    /// and is promoted when its own key is next requested, or, per
    /// [`PendingPrefetch`], blocks further prefetch issuance until then: a
    /// known, documented limitation of the single-slot design, not a
    /// correctness gap).
    fn promote_pending_prefetch(
        &self,
        key: u64,
    ) -> Option<Result<Arc<CudaWeightPage>, WeightHandleError>> {
        let pending = {
            let mut inner = self.lock();
            match inner.pending_prefetch.as_ref() {
                Some(pending) if pending.key == key => inner.pending_prefetch.take(),
                _ => None,
            }
        }?;
        let wait_start = std::time::Instant::now();
        let resolved = self.runtime.resolve_prefetch_fence(pending.fence_id);
        let wait_elapsed = wait_start.elapsed();
        add_duration(&GLOBAL_PREFETCH_PROMOTE_WAIT_NS, wait_elapsed);
        let completed = match resolved {
            Ok(completed) => completed,
            Err(error) => {
                let (detail, completion) = error.into_parts();
                let error =
                    WeightHandleError::DeviceBinding(format!("resolving prefetch fence: {detail}"));
                if matches!(completion, FailedHtodCompletion::MayBeInFlight) {
                    // Neither the fence-specific wait nor the fallback
                    // copy-stream sync could prove the DMA read of
                    // `pending.staging` (writing into `pending.page`) has
                    // ended. Quarantine both for process lifetime instead of
                    // letting this pending prefetch's ordinary `Drop` free
                    // memory a transfer might still be touching -- the same
                    // rule applied to the identical hazard in
                    // `handle_pinned_refill_failure` and
                    // `upload_staged_async_inner`.
                    quarantine_in_flight_fill(Box::new((pending.page, pending.staging)));
                    return Some(Err(WeightHandleError::DeviceBinding(format!(
                        "{error}; the pending prefetch's destination page and staging source \
                         were quarantined because copy-stream completion could not be \
                         established"
                    ))));
                }
                // `Completed`: the fallback copy-stream sync proved the read
                // ended, so it is safe to let `pending`'s ordinary `Drop`
                // (still holding `page`/`staging` at this point) release both
                // the usual way.
                return Some(Err(error));
            }
        };
        // Both the destination page and the source staging buffer must agree
        // with the byte count recorded when the prefetch was issued -- a
        // mismatch here would mean a short/truncated copy went unnoticed.
        debug_assert_eq!(
            pending.bytes,
            pending.page.len() as u64,
            "pending prefetch byte count does not match its device allocation"
        );
        debug_assert_eq!(
            pending.bytes,
            pending.staging.as_slice().len() as u64,
            "pending prefetch byte count does not match its staging buffer"
        );
        // Return the staging buffer to the shared pinned-staging pool now that
        // `completed` proves the transfer stream's read of it is complete --
        // the same pool an on-demand page-in draws from, so a steady-state
        // prefetch pipeline pays the page-lock cost a handful of times, not
        // once per turn (issue #837's fix, extended to this path).
        pending.staging.retire(completed);
        GLOBAL_PREFETCH_PROMOTED.fetch_add(1, Ordering::Relaxed);
        {
            let mut inner = self.lock();
            inner.prefetch_stats.promoted += 1;
            inner.prefetch_stats.promote_wait_ns +=
                wait_elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
        }
        Some(self.admit(
            pending.key,
            pending.page,
            self.eviction_for(LazyWeightBoundary::BlockQuantizedMoe),
        ))
    }

    /// Return the device page for `key`, paging it in from `source` on a miss and
    /// evicting LRU pages to respect the budget. The returned [`Arc`] keeps the
    /// page resident for as long as the caller holds it.
    pub fn resident<S: MmapRegionSource>(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &S,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        let _context_operation = self.enter_context_operation()?;
        if let Some(hit) = self.get_hit(key) {
            return Ok(hit);
        }
        if let Some(promoted) = self.promote_pending_prefetch(key) {
            return promoted;
        }
        if self.physical.get().is_some() {
            let resident = weight.materialize()?;
            GLOBAL_MATERIALIZE_FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
            let bytes = resident.bytes().to_vec();
            return self
                .resident_vmm_with(
                    key,
                    resident.dtype,
                    resident.shape.clone(),
                    bytes.len(),
                    self.eviction_for(weight.boundary),
                    false,
                    move |runtime, ptr| {
                        unsafe { runtime.htod(&bytes, ptr) }.map_err(|error| {
                            WeightHandleError::DeviceBinding(format!("H2D copy: {error}"))
                        })
                    },
                )
                .map(VmmAdmit::expect_page);
        }
        // Copy region bytes host→device before re-locking so a failed bind never
        // mutates cache accounting.
        let mut pager = CudaWeightPager::new(Arc::clone(&self.runtime), source);
        if let Some(queue) = self.queue.as_ref() {
            pager = pager.with_deferred_release_queue(Arc::clone(queue));
        }
        let page = Arc::new(pager.bind_block_quantized_moe(weight)?);
        self.admit(key, page, self.eviction_for(weight.boundary))
    }

    /// Live-dispatch entry point backed directly by the package mmap.
    ///
    /// This avoids calling [`LazyWeight::materialize`] on the hot path. On a
    /// not-fit model the same layer weights are paged every token; rebuilding an
    /// owned host tensor for each miss made CPU materialization dominate decode
    /// time.
    ///
    /// When the zero-copy hybrid (#864) is enabled and VMM stable-VA admission
    /// is installed, dispatches to [`Self::resident_mapped_hybrid`]; otherwise
    /// runs the copy-into-VRAM path unchanged.
    pub fn resident_mapped(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        let _context_operation = self.enter_context_operation()?;
        if self.zero_copy_hybrid && self.physical.get().is_some() {
            return self.resident_mapped_hybrid(key, weight, source);
        }
        self.resident_mapped_inner(key, weight, source, false)
            .map(VmmAdmit::expect_page)
    }

    /// Copy-into-VRAM live page-in path (the managed-streaming behaviour). The
    /// hybrid reuses this verbatim to pin its static hot set.
    ///
    /// When `hybrid_zero_copy` is set, a weight the VMM admission would bypass
    /// (transiently stream) is not evicted-for and not filled — instead the
    /// call returns [`VmmAdmit::DeferToZeroCopy`] so the caller binds it
    /// zero-copy in place. Non-hybrid callers pass `false` and always receive a
    /// [`VmmAdmit::Page`].
    fn resident_mapped_inner(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
        hybrid_zero_copy: bool,
    ) -> Result<VmmAdmit, WeightHandleError> {
        if let Some(hit) = self.get_hit(key) {
            return Ok(VmmAdmit::Page(hit));
        }
        // A look-ahead prefetch (issue #82 cycle 7) may already be holding this
        // key's device bytes on the transfer stream. Promote it (resolve the
        // fence, run the normal `admit` accounting) instead of paging in again
        // -- this is the actual overlap payoff: the compute this dispatch is
        // about to launch may have to wait on the fence, but never re-copies.
        if let Some(promoted) = self.promote_pending_prefetch(key) {
            return promoted.map(VmmAdmit::Page);
        }
        let len = weight.region_bytes_len();
        // Draw a reusable pinned staging buffer from the bounded pool instead of
        // page-locking a fresh `cuMemHostAlloc` per page-in (issue #837). The
        // buffer returns to the pool only after the (host-blocking) H2D copy
        // below completes — see `pinned_pool` for the fence-safety argument.
        let mut staging = self
            .staging_pool
            .acquire(len)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("pinned alloc: {error}")))?;
        let materialize_start = std::time::Instant::now();
        fill_staging_from_regions(weight, source, staging.staging_mut())?;
        add_duration(&GLOBAL_MATERIALIZE_NS, materialize_start.elapsed());
        if self.physical.get().is_some() {
            return self.resident_vmm_with(
                key,
                weight.dtype,
                weight.shape.clone(),
                len,
                self.eviction_for(weight.boundary),
                hybrid_zero_copy,
                // `staging` (a `PooledStaging`) is moved into the fill closure.
                // `htod_async_elapsed_ms` host-synchronizes the copy before it
                // returns and yields a `CopyCompleted` witness; `retire` consumes
                // that witness to return the buffer to the pool, so reuse is
                // structurally gated on the copy having completed.
                move |runtime, ptr| {
                    let staged = &staging.as_slice()[..len];
                    let (copy_ms, completed) = match unsafe {
                        runtime.htod_async_elapsed_ms(staged, ptr)
                    } {
                        Ok(result) => result,
                        Err(error) => {
                            let (detail, completion) = error.into_parts();
                            let error = WeightHandleError::DeviceBinding(format!(
                                "measured H2D copy: {detail}"
                            ));
                            return match completion {
                                FailedHtodCompletion::NotSubmitted => {
                                    Err(VmmFillFailure::completed(error))
                                }
                                FailedHtodCompletion::Completed(completed) => {
                                    staging.retire(completed);
                                    Err(VmmFillFailure::completed(error))
                                }
                                FailedHtodCompletion::MayBeInFlight => {
                                    let source = staging.into_inner();
                                    Err(VmmFillFailure::may_be_in_flight(error, Box::new(source)))
                                }
                            };
                        }
                    };
                    GLOBAL_HTOD_NS.fetch_add((copy_ms * 1_000_000.0) as u64, Ordering::Relaxed);
                    GLOBAL_HTOD_BYTES.fetch_add(len as u64, Ordering::Relaxed);
                    staging.retire(completed);
                    Ok(())
                },
            );
        }
        // Non-VMM branch: `upload_staged_async` consumes the buffer, performs a
        // host-blocking copy, and hands it back with a `CopyCompleted` witness.
        // Return it to the pool with that witness (copy complete), then admit.
        let raw_staging = staging.into_inner();
        let (page, _, raw_staging, completed) = match self.queue.as_ref() {
            Some(queue) => CudaWeightPage::upload_staged_async_queued(
                &self.runtime,
                weight.dtype,
                weight.shape.clone(),
                len,
                raw_staging,
                Arc::clone(queue),
            ),
            None => CudaWeightPage::upload_staged_async(
                &self.runtime,
                weight.dtype,
                weight.shape.clone(),
                len,
                raw_staging,
            ),
        }?;
        self.staging_pool.release(raw_staging, completed);
        self.admit(key, Arc::new(page), self.eviction_for(weight.boundary))
            .map(VmmAdmit::Page)
    }

    /// Zero-copy hybrid live-dispatch path (#864).
    ///
    /// The hot resident set is **exactly** what size-blind `StableResident`
    /// admission retains: a weight is copied into VRAM once and pinned only when
    /// it fits *without evicting* anything. The moment admission would bypass a
    /// weight — i.e. transiently stream it because it does not fit — the hybrid
    /// binds it **zero-copy in place** from a `cuMemHostRegister(READ_ONLY |
    /// DEVICEMAP)` host mapping instead of copying it, and no eviction ever
    /// runs. This is the critical safety property (#886/#892): because the hot
    /// set never evicts and the cold set never enters VRAM, no large weight ever
    /// occupies a stable slot that could later be evicted and re-admitted — the
    /// exact pattern that silently corrupted decode in #886. It is also a clean
    /// A/B against managed streaming: identical hot set, cold remainder read
    /// zero-copy in place rather than copied-and-bypassed every step.
    ///
    /// Cold pages own no VRAM and their device pointer is stable for the
    /// residency's lifetime, so after the first touch every lookup is a cache
    /// hit that allocates nothing.
    fn resident_mapped_hybrid(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        // Hot (VRAM-resident) hit.
        if let Some(hit) = self.get_hit(key) {
            return Ok(hit);
        }
        // Cold (host-mapped) hit: already bound zero-copy on an earlier step.
        {
            let inner = self.lock();
            if let Some(cold) = inner.cold_pages.get(&key).cloned() {
                let len = cold.len();
                drop(inner);
                self.record_zero_copy_read(len);
                return Ok(cold);
            }
        }
        let len = weight.region_bytes_len();
        // Attempt a normal VMM page-in. In hybrid mode the admission short-
        // circuits to `DeferToZeroCopy` the instant it would bypass (transiently
        // stream) this weight — before any eviction — so a retained hot weight
        // is only ever one that fit without displacing another. Everything else
        // is bound zero-copy in place below.
        match self.resident_mapped_inner(key, weight, source, true)? {
            VmmAdmit::Page(page) => Ok(page),
            VmmAdmit::DeferToZeroCopy => self.bind_zero_copy(key, weight, source, len),
        }
    }

    /// Bind `key`'s cold weight zero-copy from host-mapped memory, caching the
    /// resulting page so subsequent steps reuse the identical device pointer.
    ///
    /// Falls back to a transient copy-into-VRAM stream (the managed-streaming
    /// bypass, which is byte-identical and never retains a large stable slot)
    /// when the weight's regions are not a single contiguous span — a single
    /// device pointer cannot address a gapped weight; in practice the packed
    /// `MatMulNBits`/`QMoE` blobs are one region.
    fn bind_zero_copy(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
        len: usize,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        // Safety budget (#864): keep distinct zero-copy bytes below the measured
        // host-mapped corruption ceiling on this class of hardware. Over budget,
        // copy the weight (byte-identical managed-streaming bypass) rather than
        // bind it host-mapped — this is what keeps the opt-in knob from ever
        // violating the byte-identical gate. See `ZERO_COPY_SAFE_BUDGET_BYTES`.
        if GLOBAL_ZERO_COPY_BOUND_BYTES
            .load(Ordering::Relaxed)
            .saturating_add(len as u64)
            > zero_copy_budget_bytes()
        {
            return self
                .resident_mapped_inner(key, weight, source, false)
                .map(VmmAdmit::expect_page);
        }
        let device_ptr = match self.zero_copy_device_ptr(weight, source)? {
            Some(ptr) => ptr,
            None => {
                // Non-contiguous weight: fall back to the plain streaming path
                // (hybrid flag off) so it transiently bypasses like managed
                // streaming rather than looping back here.
                return self
                    .resident_mapped_inner(key, weight, source, false)
                    .map(VmmAdmit::expect_page);
            }
        };
        // Diagnostic isolation knob (#864): cap the number of weights actually
        // bound zero-copy; copy the rest. `max=1` tests whether a *single*
        // zero-copy read is correct in the real decode integration (bisecting a
        // scale/aperture fault from a per-read fault). The whole mapping is still
        // registered above, so the device pointer is real either way.
        if zero_copy_max_binds()
            .is_some_and(|max| GLOBAL_ZERO_COPY_BINDS.load(Ordering::Relaxed) >= max)
        {
            return self
                .resident_mapped_inner(key, weight, source, false)
                .map(VmmAdmit::expect_page);
        } // end MAX_BINDS diagnostic cap
        // Diagnostic isolation knob (#864): when set, take the deferral decision
        // exactly as the zero-copy path would, but perform the real streaming
        // copy instead of binding the host-mapped pointer. If output is correct
        // under this knob but wrong without it, the fault is the host-mapped
        // READ (alignment/hardware), not the deferral/admission flow.
        if zero_copy_copy_instead() {
            return self
                .resident_mapped_inner(key, weight, source, false)
                .map(VmmAdmit::expect_page);
        }
        if zero_copy_debug() {
            let host_align = (device_ptr as usize) & 0xff;
            eprintln!(
                "zero_copy_bind: key={key} len={len} dptr=0x{device_ptr:x} dptr_align256={host_align} \
                 regions={} first_off={}",
                weight.regions.len(),
                weight.regions.first().map(|r| r.offset).unwrap_or(0)
            );
        }
        let page = Arc::new(CudaWeightPage {
            runtime: Arc::clone(&self.runtime),
            queue: self.queue.clone(),
            allocation: WeightAllocation::HostMapped,
            ptr: device_ptr,
            len,
            dtype: weight.dtype,
            shape: weight.shape.clone(),
        });
        {
            let mut inner = self.lock();
            // A concurrent dispatch may have bound the same key; prefer the
            // existing page and drop ours (Drop frees nothing for HostMapped).
            if let Some(existing) = inner.cold_pages.get(&key).cloned() {
                let existing_len = existing.len();
                drop(inner);
                self.record_zero_copy_read(existing_len);
                return Ok(existing);
            }
            inner.cold_pages.insert(key, Arc::clone(&page));
        }
        GLOBAL_ZERO_COPY_BINDS.fetch_add(1, Ordering::Relaxed);
        GLOBAL_ZERO_COPY_BOUND_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        self.record_zero_copy_read(len);
        Ok(page)
    }

    /// Resolve a device pointer for `weight`'s contiguous host-mapped span, or
    /// `Ok(None)` when the weight is not a single contiguous region and cannot
    /// be addressed by one pointer.
    fn zero_copy_device_ptr(
        &self,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> Result<Option<CUdeviceptr>, WeightHandleError> {
        let Some(first) = weight.regions.first() else {
            return Ok(None);
        };
        let mapping_id = first.mapping_id;
        let mut expected = first.offset;
        for region in &weight.regions {
            if region.mapping_id != mapping_id || region.offset != expected {
                return Ok(None);
            }
            expected = match expected.checked_add(region.len) {
                Some(next) => next,
                None => return Ok(None),
            };
        }
        let span = ExternalMmapRegion {
            mapping_id,
            offset: first.offset,
            len: weight.region_bytes_len(),
        };
        let bytes = source.region_bytes(&span)?;
        let host_ptr = bytes.as_ptr();
        // The whole mapping must be registered in one call so the weight's
        // device pointer is contiguous over its full length (a per-weight
        // registration is only contiguous within itself, so a weight spanning
        // two registrations would read off the end — `CUDA_ERROR_ILLEGAL_ADDRESS`).
        let Some(mapping) = source.full_mapping_bytes(mapping_id) else {
            return Ok(None);
        };
        let device_ptr = self
            .host_registry
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .device_ptr_for(mapping_id, mapping, host_ptr)?;
        Ok(Some(device_ptr))
    }

    /// Account one dispatch read of a cold host-mapped weight: the bytes cross
    /// PCIe in place this step, so they are the honest per-step cold traffic —
    /// tracked separately from `htod_bytes` (no copy happened).
    fn record_zero_copy_read(&self, len: usize) {
        GLOBAL_ZERO_COPY_READS.fetch_add(1, Ordering::Relaxed);
        GLOBAL_ZERO_COPY_BYTES.fetch_add(len as u64, Ordering::Relaxed);
    }

    /// Resolve a weight on a miss by materializing the weight's canonical
    /// (compressed) bytes and streaming them host→device, with LRU eviction
    /// under the VRAM budget. The materialized bytes are the exact resident
    /// backing, so the page is byte-identical to a stock upload.
    pub fn resident_materialized(
        &self,
        key: u64,
        weight: &LazyWeight,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        let _context_operation = self.enter_context_operation()?;
        if let Some(hit) = self.get_hit(key) {
            return Ok(hit);
        }
        let materialize_start = std::time::Instant::now();
        let resident = weight.materialize()?;
        GLOBAL_MATERIALIZE_FALLBACK_CALLS.fetch_add(1, Ordering::Relaxed);
        add_duration(&GLOBAL_MATERIALIZE_NS, materialize_start.elapsed());
        if self.physical.get().is_some() {
            let bytes = resident.bytes().to_vec();
            return self
                .resident_vmm_with(
                    key,
                    resident.dtype,
                    resident.shape.clone(),
                    bytes.len(),
                    self.eviction_for(weight.boundary),
                    false,
                    move |runtime, ptr| {
                        unsafe { runtime.htod(&bytes, ptr) }.map_err(|error| {
                            WeightHandleError::DeviceBinding(format!("H2D copy: {error}"))
                        })
                    },
                )
                .map(VmmAdmit::expect_page);
        }
        let page = match self.queue.as_ref() {
            Some(queue) => CudaWeightPage::upload_queued(
                &self.runtime,
                resident.dtype,
                resident.shape.clone(),
                resident.bytes(),
                Arc::clone(queue),
            ),
            None => CudaWeightPage::upload(
                &self.runtime,
                resident.dtype,
                resident.shape.clone(),
                resident.bytes(),
            ),
        }?;
        let page = Arc::new(page);
        self.admit(key, page, self.eviction_for(weight.boundary))
    }

    #[allow(clippy::too_many_arguments)]
    fn resident_vmm_with<F, R>(
        &self,
        key: u64,
        dtype: DataType,
        shape: Vec<usize>,
        len: usize,
        eviction: WeightEvictionPolicy,
        hybrid_zero_copy: bool,
        fill: F,
    ) -> Result<VmmAdmit, WeightHandleError>
    where
        F: FnOnce(&CudaRuntime, CUdeviceptr) -> R,
        R: IntoVmmFillResult,
    {
        let physical = self
            .physical
            .get()
            .expect("VMM residency helper requires physical admission");
        let mut inner = self.lock();
        if let Some(existing) = inner.pages.get(&key).cloned() {
            let slot_state = inner.slots.get(&key).map(|slot| Arc::clone(&slot.state));
            if let Some(state) = slot_state.as_ref() {
                match state.status() {
                    SlotStatus::Idle => {}
                    SlotStatus::Pending => {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} has a refill or release pending; \
                             retry after that operation terminally completes"
                        )));
                    }
                    SlotStatus::Poisoned => {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} is poisoned; its device pointer \
                             must never be returned or written again"
                        )));
                    }
                }
            }
            inner.record_hit(key);
            // #945 retained-page-staleness probes. Reached only when a probe env
            // is set; the shipped path takes the early return above unchanged.
            let is_pinned = inner.pinned.contains(&key);
            let probe_checksum =
                is_pinned && pin_checksum_keys().is_some_and(|keys| keys.contains(&key));
            let refill_every = if is_pinned { pin_refill_every() } else { None };
            if is_pinned && (probe_checksum || refill_every.is_some()) {
                let step = {
                    let counter = inner.pin_hit_step.entry(key).or_insert(0);
                    *counter += 1;
                    *counter
                };
                let baseline = if probe_checksum {
                    inner.pin_granule_hashes.get(&key).cloned()
                } else {
                    None
                };
                let refill_claim = if refill_every.is_some_and(|every| step % every == 0) {
                    let state = slot_state.ok_or_else(|| {
                        WeightHandleError::DeviceBinding(format!(
                            "pinned resident key {key} has no stable-slot refill state"
                        ))
                    })?;
                    // `existing` and `inner.pages[key]` are the refill path's
                    // two strong references. Any additional reference is a
                    // consumer handle that may still read this address, so an
                    // in-place rewrite must be skipped. The residency lock
                    // keeps eviction and lookup clones out until Pending is
                    // published; Pending then preserves exclusivity while the
                    // fill runs without the lock.
                    if Arc::strong_count(&existing) != 2 {
                        None
                    } else if !state.begin_refill() {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} could not claim its refill; \
                             another operation is pending or the slot is poisoned"
                        )));
                    } else {
                        Some(state)
                    }
                } else {
                    None
                };
                drop(inner);
                if let Some(baseline) = baseline {
                    let current = match self.hash_page_granules(existing.ptr, existing.len) {
                        Ok(current) => current,
                        Err(error) => {
                            if let Some(state) = refill_claim.as_ref() {
                                state.finish_refill();
                            }
                            return Err(error);
                        }
                    };
                    report_pin_granule_diff(key, step, &baseline, &current);
                }
                if let Some(state) = refill_claim {
                    // Re-run the admission fill against the *same* device VA,
                    // re-copying the original host source. If corruption
                    // vanishes under this, the retained device copy had gone
                    // stale (host bytes are unchanged) — the decisive control.
                    if let Err(error) = self.runtime.drain_for_unmap() {
                        state.finish_refill();
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "pin-refill compute drain: {error}"
                        )));
                    }
                    match fill(&self.runtime, existing.ptr).into_vmm_fill_result() {
                        Ok(()) => state.finish_refill(),
                        Err(failure) => {
                            return Err(
                                self.handle_pinned_refill_failure(key, existing, state, failure)
                            );
                        }
                    }
                    if state.status() != SlotStatus::Idle {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} became poisoned during refill; \
                             refusing to return its device pointer"
                        )));
                    }
                    eprintln!(
                        "weight_pin_refill[#945]: key={key} step={step} re-filled \
                         pinned page from host source"
                    );
                }
                return Ok(VmmAdmit::Page(existing));
            }
            return Ok(VmmAdmit::Page(existing));
        }
        let allowance = inner.mapped_allowance.clone().ok_or_else(|| {
            WeightHandleError::DeviceBinding(
                "VMM weight residency has no authority-scoped mapped-byte allowance; \
                     adopt the memory governor before page-in"
                    .into(),
            )
        })?;

        // Issue #716: reserve a per-key **stable virtual address** once and
        // reuse it for every page-in of this key. A captured CUDA graph bakes
        // the device pointer of each weight it reads; reusing the identical VA
        // — with physical granules mapped underneath on page-in and unmapped on
        // eviction — is what lets a captured graph replay correctly after the
        // weight is evicted and paged back in (proven in
        // `vmm_stable_va_weight_slot_gpu`). A first-seen key gets a fresh
        // throwaway reservation; whether that becomes a persistent slot is
        // decided once admission classifies the page as retained vs bypassed.
        let reused_slot = inner.slots.get(&key).cloned();
        let ptr = match reused_slot.as_ref() {
            Some(slot) => {
                // A key's byte size is fixed by the weight it names; a differing
                // length means two weights collided on one key, which would
                // corrupt the baked-pointer contract. Refuse rather than remap.
                if slot.len != len {
                    return Err(WeightHandleError::DeviceBinding(format!(
                        "stable weight slot for key {key} was reserved for {} bytes but a \
                         {len}-byte page-in requested it",
                        slot.len
                    )));
                }
                // Stable-VA semantics: this address may only be mapped again
                // once the previous page's deferred decommit has *terminally*
                // completed. Racing a page-in against a release in flight would
                // let the release unmap granules the fill just wrote, so page-in
                // fails closed instead.
                match slot.state.status() {
                    SlotStatus::Idle => {}
                    SlotStatus::Pending => {
                        let Some(queue) = self.queue.as_ref().cloned() else {
                            return Err(WeightHandleError::DeviceBinding(format!(
                                "stable weight slot for key {key} has a deferred decommit in \
                                 flight but this residency has no release queue to settle it"
                            )));
                        };
                        drop(inner);
                        if !queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT) {
                            return Err(WeightHandleError::DeviceBinding(format!(
                                "stable weight slot for key {key} did not finish its deferred \
                                 decommit within {DEFERRED_RELEASE_WAIT_TIMEOUT:?}; the address \
                                 remains unavailable rather than being remapped underneath it"
                            )));
                        }
                        inner = self.lock();
                        if let Some(existing) = inner.pages.get(&key).cloned() {
                            inner.record_hit(key);
                            return Ok(VmmAdmit::Page(existing));
                        }
                        match slot.state.status() {
                            SlotStatus::Idle => {}
                            SlotStatus::Pending => {
                                return Err(WeightHandleError::DeviceBinding(format!(
                                    "stable weight slot for key {key} remains pending after its \
                                     deferred-release queue drained"
                                )));
                            }
                            SlotStatus::Poisoned => {
                                return Err(WeightHandleError::DeviceBinding(format!(
                                    "stable weight slot for key {key} is poisoned: its previous \
                                     decommit retained ownership"
                                )));
                            }
                        }
                    }
                    SlotStatus::Poisoned => {
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "stable weight slot for key {key} is poisoned: a previous decommit \
                             did not complete and its physical ownership is retained, so this \
                             address can never be mapped again"
                        )));
                    }
                }
                NonNull::new(slot.va as *mut u8).ok_or_else(|| {
                    WeightHandleError::DeviceBinding("stable weight slot has a null VA".into())
                })?
            }
            None => physical
                .allocator
                .allocate_committed(len, WEIGHT_SLOT_ALIGN, &[])
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?,
        };

        let mut bypass = match self.admit_committed_span(
            &mut inner,
            physical,
            &allowance,
            key,
            ptr,
            len,
            eviction,
            reused_slot.is_some(),
            hybrid_zero_copy,
            fill,
        ) {
            Ok(SpanAdmit::Filled { bypass }) => bypass,
            Ok(SpanAdmit::DeferToZeroCopy) => {
                // Hybrid mode short-circuited before any eviction or fill: this
                // weight would be transiently streamed, so the caller binds it
                // zero-copy instead. A deferred weight never had a stable slot
                // (bypass keys never do), so `reused_slot` is always None here;
                // release the fresh throwaway VA and report the deferral.
                if reused_slot.is_none() {
                    let _ = physical.allocator.deallocate_span(ptr);
                }
                return Ok(VmmAdmit::DeferToZeroCopy);
            }
            Err(failure) => {
                // A reused slot's VA is persistent (its physical is already
                // decommitted); a fresh throwaway reservation must be released
                // so a failed page-in never leaks address space.
                if reused_slot.is_none() && failure.fresh_span == FreshSpanCleanup::CallerOwns {
                    let _ = physical.allocator.deallocate_span(ptr);
                }
                return Err(failure.error);
            }
        };

        // A reused slot is always persistent. A fresh page that admission
        // retained (not bypassed) becomes a persistent slot; a fresh bypassed
        // page keeps its throwaway VA and is freed outright on Drop, so two
        // concurrent bypass page-ins can never alias one physical granule.
        //
        // #888 diagnostic: a *slotted* key that admission decides to *bypass*
        // is the one place `stable_slot` (drives Drop) and residency (drives
        // hits) disagree — the page is decommitted-but-VA-kept yet never joins
        // `pages`. This case is unreachable on the shipped size-blind path
        // (slotted keys are the retained smalls, which stay resident) but
        // reachable under byte-aware, where a once-retained large tensor can be
        // squeezed below the resident set and re-enter as a bypass. Emit once so
        // its occurrence during a corrupting run is observable even though the
        // harness bails at the 3-token early-EOS.
        if reused_slot.is_some() && bypass {
            static SLOTTED_BYPASS_SEEN: std::sync::atomic::AtomicBool =
                std::sync::atomic::AtomicBool::new(false);
            if !SLOTTED_BYPASS_SEEN.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "weight_paging_diag[#888]: slotted-key bypass occurred (key={key}, \
                     len={len}) — stable_slot/residency disagreement reachable under byte-aware"
                );
            }
            // #945 control (measured INSUFFICIENT — see
            // `WEIGHT_SLOT_BYPASS_RETAIN_ENV`): keep this slotted key *resident*
            // rather than re-entering it as a transient bypass. The fill already
            // ran into the slot VA above, so joining `pages` here is consistent,
            // but it does NOT eliminate the corruption — the damaging event is
            // the earlier eviction of the slotted physical, not this
            // re-admission. Default OFF: byte-identical unless
            // `WEIGHT_SLOT_BYPASS_RETAIN_ENV` is set.
            if slot_bypass_retain_enabled() {
                bypass = false;
            }
        }
        let stable_slot = reused_slot.is_some() || !bypass;
        let slot_state = match reused_slot.as_ref() {
            Some(slot) => Some(Arc::clone(&slot.state)),
            None if stable_slot => {
                let state = Arc::new(SlotOperationState::default());
                inner.slots.insert(
                    key,
                    StableWeightSlot {
                        va: ptr.as_ptr() as CUdeviceptr,
                        len,
                        state: Arc::clone(&state),
                    },
                );
                Some(state)
            }
            None => None,
        };
        let page = Arc::new(CudaWeightPage {
            runtime: Arc::clone(&self.runtime),
            queue: self.queue.clone(),
            allocation: WeightAllocation::Vmm {
                allocator: Arc::clone(&physical.allocator),
                allowance: allowance.clone(),
                stable_slot,
                slot_state,
            },
            ptr: ptr.as_ptr() as CUdeviceptr,
            len,
            dtype,
            shape,
        });
        if bypass {
            inner.record_bypassed_page_in(key, len as u64);
        } else {
            inner.insert_page(key, Arc::clone(&page), len as u64);
        }
        // #945 experiment 2/3: snapshot the pinned probe key's device copy right
        // after its (one and only) admission fill, so every later hit can be
        // compared against the bytes that were actually written here.
        let want_baseline = !bypass
            && inner.pinned.contains(&key)
            && pin_checksum_keys().is_some_and(|keys| keys.contains(&key));
        drop(inner);
        if want_baseline {
            let hashes = self.hash_page_granules(page.ptr, page.len)?;
            eprintln!(
                "weight_pin_checksum[#945]: key={key} admitted len={} granules={} \
                 (baseline snapshot)",
                page.len,
                hashes.len()
            );
            self.lock().pin_granule_hashes.insert(key, hashes);
        }
        Ok(VmmAdmit::Page(page))
    }

    fn handle_pinned_refill_failure(
        &self,
        key: u64,
        existing: Arc<CudaWeightPage>,
        state: Arc<SlotOperationState>,
        failure: VmmFillFailure,
    ) -> WeightHandleError {
        let VmmFillFailure {
            error,
            in_flight_source,
        } = failure;
        let Some(source) = in_flight_source else {
            // NotSubmitted leaves the old destination untouched. Completed
            // carries a completion witness proving the submitted copy ended
            // normally, so the new destination contents are valid and the
            // pooled staging source was already retired by the fill closure.
            state.finish_refill();
            return error;
        };

        let mut inner = self.lock();
        // Poison while holding residency before removing the page. A concurrent
        // lookup can observe Pending before this lock is acquired, or Poisoned
        // after it, but can never observe an idle resident pointer.
        state.poison();
        // Stop every later lookup before retaining the page. Its mapped charge
        // deliberately remains live because completion is unresolved.
        inner.remove_page(key);
        drop(inner);
        quarantine_in_flight_fill(Box::new((existing, source)));
        WeightHandleError::DeviceBinding(format!(
            "{error}; pinned-page refill completion could not be established; the destination \
             mapping and staging source remain charged and quarantined"
        ))
    }

    /// Commit `len` physical bytes under the reserved VA `ptr`, evicting other
    /// resident pages as `eviction` permits, then run `fill` to copy the weight
    /// bytes into the freshly mapped granules. Returns
    /// [`SpanAdmit::Filled`] with `bypass = true` when the page could not be
    /// admitted to the resident set and is handed back transiently (a "bypass"
    /// under scan-resistant admission), `bypass = false` when it is retained.
    ///
    /// When `hybrid_zero_copy` is set (#864), the first time admission would
    /// bypass this span the method returns [`SpanAdmit::DeferToZeroCopy`]
    /// **before** evicting or filling, so the caller can bind the weight
    /// zero-copy in place. This is what keeps the hybrid's hot set static: no
    /// eviction ever runs on behalf of a cold weight, so no retained weight is
    /// evicted and re-admitted (the #886 corruption pattern).
    ///
    /// This runs entirely under the residency lock (`inner`), so page-ins —
    /// and therefore the eviction-driven `decommit` of any stable slot — are
    /// fully serialized. Whole-step CUDA graph capture is capture-once /
    /// replay-many and performs no page-ins during replay, so no `decommit` of
    /// a baked VA can occur while a replay is in flight; the engine additionally
    /// declines capture whenever a step reports a bypass or eviction (issue
    /// #716), keeping the invariant enforceable rather than advisory.
    #[allow(clippy::too_many_arguments)]
    fn admit_committed_span<F, R>(
        &self,
        inner: &mut ResidencyInner,
        physical: &PhysicalAdmission,
        allowance: &onnx_runtime_memory_governor::MappedAllowance,
        key: u64,
        ptr: NonNull<u8>,
        len: usize,
        eviction: WeightEvictionPolicy,
        has_stable_slot: bool,
        hybrid_zero_copy: bool,
        fill: F,
    ) -> Result<SpanAdmit, SpanAdmitError>
    where
        F: FnOnce(&CudaRuntime, CUdeviceptr) -> R,
        R: IntoVmmFillResult,
    {
        let mut fill = Some(fill);
        let max_evictions = inner.pages.len();
        let mut evictions = 0usize;
        let mut bypass = false;

        // Static hot-set pin (#837 item 3): a large-enough tensor, within the
        // pin budget and not already pinned, is retained once and never evicted
        // or re-admitted. Decided once here (independent of whether it happens
        // to fit right now) so that a qualifying tensor which fits early — before
        // the budget fills — is still protected from later churn eviction, which
        // is what keeps it out of the evict-and-re-admit corruption population.
        let pin_this = {
            use onnx_runtime_ep_api::ResidencyPolicy as _;
            // #82 migration: this used to be an inline `pin_this` computation
            // reading `static_pin_keys`/`static_pin_config` directly. It now
            // delegates to `CudaHotSetResidencyPolicy::should_pin`, which is a
            // pure function of the same env-derived config plus an explicit
            // snapshot of live pin state — `admit_committed_span` remains the
            // sole executing authority; the policy only answers the question.
            CudaHotSetResidencyPolicy::from_env(self.scan_resistant_dense).should_pin(
                &onnx_runtime_ep_api::AdmissionPolicyInput {
                    key,
                    len_bytes: len as u64,
                    already_pinned: inner.pinned.contains(&key),
                    pinned_bytes_used: inner.pinned_bytes,
                },
            )
        };
        loop {
            let required_owned = physical
                .allocator
                .incremental_owned_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            let required_mapped = physical
                .allocator
                .incremental_mapped_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            let global_available = physical.governor.available(Tier::Device);
            let zone_available = allowance.available();
            if committed_admission_fits(
                required_mapped,
                zone_available,
                required_owned,
                global_available,
            ) {
                allowance
                    .try_map(required_mapped)
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
                GLOBAL_WEIGHT_MAPPED_BYTES.fetch_add(required_mapped, Ordering::Relaxed);
                match physical.allocator.try_commit_span(
                    ptr,
                    len,
                    0,
                    len,
                    required_mapped,
                    global_available,
                ) {
                    Ok(commit) => {
                        let excess = required_mapped.saturating_sub(commit.newly_mapped_bytes);
                        if excess > 0 {
                            allowance.unmap(excess);
                            let _ = GLOBAL_WEIGHT_MAPPED_BYTES.try_update(
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                                |current| Some(current.saturating_sub(excess)),
                            );
                        }
                        // #888 diagnostic: optionally drain the compute stream
                        // immediately before the H2D fill so no in-flight kernel
                        // can still be reading a physical granule this span just
                        // (re)committed from the shared pool. If enabling this
                        // makes byte-aware residency correct, the corruption is a
                        // write-after-read hazard on the shared granule pool
                        // exposed by retaining (and re-committing) large tensors,
                        // not a pure aliasing/logic bug. Default OFF /
                        // byte-identical.
                        if sync_before_fill_enabled() {
                            if let Err(error) = self.runtime.drain_for_unmap() {
                                return Err(self.rollback_failed_vmm_fill(
                                    physical,
                                    allowance,
                                    ptr,
                                    len,
                                    has_stable_slot,
                                    inner.slots.get(&key).map(|slot| Arc::clone(&slot.state)),
                                    VmmFillFailure::completed(WeightHandleError::DeviceBinding(
                                        format!("sync-before-fill compute drain: {error}"),
                                    )),
                                ));
                            }
                            if let Err(error) = self.runtime.copy_stream().synchronize() {
                                return Err(self.rollback_failed_vmm_fill(
                                    physical,
                                    allowance,
                                    ptr,
                                    len,
                                    has_stable_slot,
                                    inner.slots.get(&key).map(|slot| Arc::clone(&slot.state)),
                                    VmmFillFailure::completed(WeightHandleError::DeviceBinding(
                                        format!("sync-before-fill copy drain: {error}"),
                                    )),
                                ));
                            }
                        }
                        if let Err(failure) = fill.take().expect("VMM page fill runs once")(
                            &self.runtime,
                            ptr.as_ptr() as CUdeviceptr,
                        )
                        .into_vmm_fill_result()
                        {
                            return Err(self.rollback_failed_vmm_fill(
                                physical,
                                allowance,
                                ptr,
                                len,
                                has_stable_slot,
                                inner.slots.get(&key).map(|slot| Arc::clone(&slot.state)),
                                failure,
                            ));
                        }
                        // The span is filled and (if not a bypass) about to join
                        // the resident set. Pin it now so no later admission can
                        // ever select it as an eviction victim — the whole point
                        // of the static hot set.
                        if pin_this && !bypass {
                            inner.mark_pinned(key, len as u64);
                        }
                        return Ok(SpanAdmit::Filled { bypass });
                    }
                    Err(error) => {
                        allowance.unmap(required_mapped);
                        let _ = GLOBAL_WEIGHT_MAPPED_BYTES.try_update(
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                            |current| Some(current.saturating_sub(required_mapped)),
                        );
                        if evictions >= max_evictions {
                            return Err(WeightHandleError::DeviceBinding(error.to_string()).into());
                        }
                    }
                }
            } else if eviction == WeightEvictionPolicy::StableResident {
                // Size-blind `StableResident` always bypasses here: once the
                // budget is full every distinct tensor streams transiently,
                // which biases residency toward small first-fit tensors and
                // streams the large projections every step (#837 item 3).
                //
                // Byte-aware admission instead retains the incoming page (falls
                // through to evict the *smallest* resident below) whenever it is
                // strictly larger than the smallest evictable resident, so the
                // resident set converges to the top-`B`-bytes tensors. A page no
                // larger than the smallest resident still bypasses, so a small
                // tensor never displaces a large one to become resident.
                //
                // NOTE (#837 item 3): `self.byte_aware` is EXPERIMENTAL and
                // measured UNSAFE — when this branch actually engages it
                // corrupts decode output (token-identity failure). It is
                // default-OFF and never set on the shipped path; see
                // `WEIGHT_OFFLOAD_BYTE_AWARE_ENV` for the measured evidence.
                bypass = !(pin_this
                    || self.byte_aware
                        && (has_stable_slot && retain_slotted_enabled()
                            || inner
                                .smallest_evictable()
                                .is_some_and(|(_, smallest)| (len as u64) > smallest)));
            }

            // Zero-copy hybrid (#864): the instant admission would need to evict
            // to place this weight, hand it back to be bound zero-copy in place —
            // *before* any eviction runs, for every eviction policy. This is the
            // safety hinge: no cold weight ever evicts a retained hot page, so no
            // large weight occupies a stable slot that is later evicted and
            // re-admitted (the #886 corruption). It also means a hybrid hot page
            // is only ever one that fit without eviction. `evictions` is always 0
            // here under the hybrid because the first non-fit defers immediately.
            if hybrid_zero_copy {
                return Ok(SpanAdmit::DeferToZeroCopy);
            }

            if evictions >= max_evictions {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "weight residency requires {required_mapped} incremental mapped bytes with \
                     {zone_available} bytes of weight-zone headroom and {required_owned} \
                     incremental committed bytes with {global_available} bytes of physical \
                     headroom after {evictions} eviction(s)"
                ))
                .into());
            }
            let before_owned = physical
                .allocator
                .physical_pool_stats()
                .map_or(0, |stats| stats.snapshot().total_owned_bytes);
            let before_required_owned = required_owned;
            let before_required_mapped = required_mapped;
            // Byte-aware admission evicts the smallest evictable resident so a
            // large incoming tensor displaces cheap smalls rather than another
            // large tensor; size-blind residency evicts by `evict_order_probe`,
            // which is front-of-order LRU on the shipped default path and only
            // varies under the #888 eviction-order investigation knob.
            // Byte-aware admission and a static-pin admission both evict the
            // smallest evictable resident so a large incoming tensor displaces
            // cheap smalls rather than another large tensor; size-blind
            // residency evicts by `evict_order_probe`, which is front-of-order
            // LRU on the shipped default path and only varies under the #888
            // eviction-order investigation knob. Pinned residents are excluded
            // from every selector, so eviction here never touches the hot set.
            let evicted_key = if self.byte_aware || pin_this {
                inner.smallest_evictable().map(|(key, _)| key)
            } else {
                inner.evictable_key_by_probe(self.evict_order_probe, eviction)
            };
            let Some(evicted_key) = evicted_key else {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "weight residency requires {required_mapped} incremental mapped bytes with \
                     {zone_available} bytes of weight-zone headroom and {required_owned} \
                     incremental committed bytes with {global_available} bytes of physical \
                     headroom, and no page is evictable"
                ))
                .into());
            };
            let Some(queue) = self.queue.as_ref().cloned() else {
                return Err(WeightHandleError::DeviceBinding(
                    "weight residency must evict a page, but no deferred-release queue is \
                     installed; refusing rather than leaking the page or freeing it before \
                     in-flight CUDA work completes"
                        .into(),
                )
                .into());
            };
            // Eviction used to drain both streams here, so that the evicted
            // page's VMM unmap could not race a kernel or a transfer still
            // reading it. The page's release is now handed to the deferred
            // queue, which records a completion event on each stream and only
            // then unmaps — the same ordering, without stalling the admission
            // that triggered the eviction. There is no inline fallback: the
            // guard above refuses the eviction outright when no queue is
            // installed, because releasing inline is the race this replaced.
            let evict_start = std::time::Instant::now();
            inner.remove_page_after_stream_sync(evicted_key);
            if !queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT) {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "weight eviction did not settle its deferred release within \
                     {DEFERRED_RELEASE_WAIT_TIMEOUT:?}; admission cannot claim the mapped or \
                     physical headroom yet"
                ))
                .into());
            }
            add_duration(&GLOBAL_ADMIT_SYNC_NS, evict_start.elapsed());
            evictions += 1;
            let after_owned = physical
                .allocator
                .physical_pool_stats()
                .map_or(0, |stats| stats.snapshot().total_owned_bytes);
            let after_required_owned = physical
                .allocator
                .incremental_owned_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            let after_required_mapped = physical
                .allocator
                .incremental_mapped_bytes_for_span(ptr, len, 0, len)
                .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
            if !eviction_made_committed_progress(
                before_owned,
                after_owned,
                before_required_owned,
                after_required_owned,
                before_required_mapped,
                after_required_mapped,
            ) {
                inner.admission_no_progress = inner.admission_no_progress.saturating_add(1);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rollback_failed_vmm_fill(
        &self,
        physical: &PhysicalAdmission,
        allowance: &onnx_runtime_memory_governor::MappedAllowance,
        ptr: NonNull<u8>,
        len: usize,
        has_stable_slot: bool,
        slot_state: Option<Arc<SlotOperationState>>,
        failure: VmmFillFailure,
    ) -> SpanAdmitError {
        if let Some(source) = failure.in_flight_source {
            if let Some(state) = slot_state.as_ref() {
                state.poison();
            }
            quarantine_in_flight_fill(Box::new((
                Arc::clone(&physical.allocator),
                allowance.clone(),
                ptr.as_ptr() as usize,
                len,
                slot_state,
                source,
            )));
            return SpanAdmitError {
                error: WeightHandleError::DeviceBinding(format!(
                    "{}; VMM fill rollback: copy-stream completion could not be established; \
                     the destination mapping and staging source remain charged and quarantined",
                    failure.error
                )),
                fresh_span: FreshSpanCleanup::Consumed,
            };
        }
        let cleanup = if has_stable_slot {
            match physical
                .allocator
                .decommit_allocation_range_outcome(ptr, len, 0, len)
            {
                Ok(crate::vmm_allocator::DecommitOutcome::Complete { accounting }) => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    if accounting.quarantined_owned_bytes == 0 {
                        format!("rolled back {} mapped byte(s)", accounting.unmapped_bytes)
                    } else {
                        format!(
                            "unmapped {} byte(s), but quarantined {} byte(s) of residual physical \
                             ownership",
                            accounting.unmapped_bytes, accounting.quarantined_owned_bytes
                        )
                    }
                }
                Ok(crate::vmm_allocator::DecommitOutcome::RolledBack { reason }) => {
                    if let Some(state) = slot_state.as_ref() {
                        state.poison();
                    }
                    format!(
                        "cleanup rolled back to the partially filled mapping ({reason}); the \
                         stable slot was poisoned and remains charged"
                    )
                }
                Ok(crate::vmm_allocator::DecommitOutcome::Quarantined {
                    accounting,
                    residual,
                    reason,
                }) => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    if let Some(state) = slot_state.as_ref() {
                        state.poison();
                    }
                    format!(
                        "cleanup quarantined the stable slot ({reason}); refunded {} unmapped \
                         byte(s) and retained {} byte(s) at {:#x}",
                        accounting.unmapped_bytes, residual.retained_bytes, residual.address
                    )
                }
                Err(cleanup_error) => {
                    if let Some(state) = slot_state.as_ref() {
                        state.poison();
                    }
                    format!(
                        "cleanup was refused ({cleanup_error}); the stable slot was poisoned and \
                         remains charged"
                    )
                }
            }
        } else {
            match physical.allocator.deallocate_span_outcome(ptr) {
                onnx_runtime_memory_api::AllocationReleaseOutcome::Complete { accounting } => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    format!(
                        "released the fresh span and refunded {} mapped byte(s)",
                        accounting.unmapped_bytes
                    )
                }
                onnx_runtime_memory_api::AllocationReleaseOutcome::Quarantined {
                    accounting,
                    residual,
                } => {
                    WeightReleaseAction::refund(allowance, accounting.unmapped_bytes);
                    format!(
                        "quarantined the fresh span; refunded {} unmapped byte(s) and retained {} \
                         byte(s) at {:#x}: {}",
                        accounting.unmapped_bytes,
                        residual.retained_bytes,
                        residual.address,
                        residual.reason
                    )
                }
                onnx_runtime_memory_api::AllocationReleaseOutcome::Failed { failure } => {
                    format!(
                        "cleanup failed before a release outcome was established ({failure}); the \
                         allocator retains the span and its charge"
                    )
                }
            }
        };
        SpanAdmitError {
            error: WeightHandleError::DeviceBinding(format!(
                "{}; VMM fill rollback: {cleanup}",
                failure.error
            )),
            fresh_span: FreshSpanCleanup::Consumed,
        }
    }

    fn eviction_for(&self, boundary: LazyWeightBoundary) -> WeightEvictionPolicy {
        eviction_for_boundary(self.scan_resistant_dense, boundary)
    }

    /// Look up `key`, marking it most-recently-used and counting a hit.
    fn get_hit(&self, key: u64) -> Option<Arc<CudaWeightPage>> {
        let mut inner = self.lock();
        if let Some(page) = inner.pages.get(&key).cloned() {
            // A pinned refill writes this resident page after releasing `inner`.
            // Decline every fast-path lookup until the refill has terminally
            // completed; resident_vmm_with will return a retryable pending error
            // or a terminal poisoned error without exposing the pointer.
            if inner
                .slots
                .get(&key)
                .is_some_and(|slot| slot.state.status() != SlotStatus::Idle)
            {
                return None;
            }
            let is_pinned = inner.pinned.contains(&key);
            // #945 experiment 1: when forcing a periodic re-fill of a pinned key,
            // decline the fast-path hit here so the caller falls through to the
            // fill path (`resident_vmm_with`), which re-copies the host source
            // into the *same* resident device VA. The page is never evicted or
            // re-admitted; only its bytes are rewritten. With the env unset this
            // is skipped and the shipped hit path is byte-for-byte unchanged.
            if is_pinned && pin_refill_every().is_some() {
                return None;
            }
            inner.record_hit(key);
            // #945 experiment 2/3: the retained lm_head is read once per decode
            // step through this fast path (its device pointer is not re-resolved
            // elsewhere), so this is where a stale device copy would be observed.
            if is_pinned && pin_checksum_keys().is_some_and(|keys| keys.contains(&key)) {
                let step = {
                    let counter = inner.pin_hit_step.entry(key).or_insert(0);
                    *counter += 1;
                    *counter
                };
                let baseline = inner.pin_granule_hashes.get(&key).cloned();
                let (ptr, len) = (page.ptr, page.len);
                drop(inner);
                if let Some(baseline) = baseline {
                    match self.hash_page_granules(ptr, len) {
                        Ok(current) => report_pin_granule_diff(key, step, &baseline, &current),
                        Err(error) => eprintln!(
                            "weight_pin_checksum[#945]: key={key} step={step} readback failed: {error}"
                        ),
                    }
                }
                return Some(page);
            }
            Some(page)
        } else {
            None
        }
    }

    /// #945 staleness probe: read the current device copy at `ptr..ptr+len` back
    /// to the host and return a per-granule FNV-1a hash vector. Both streams are
    /// drained first so the read-back observes every fill and kernel enqueued for
    /// prior steps, not an in-flight snapshot. Diagnostic-only: reached only when
    /// a `ONNX_GENAI_WEIGHT_PIN_CHECKSUM` key is set, never on the shipped path.
    fn hash_page_granules(
        &self,
        ptr: CUdeviceptr,
        len: usize,
    ) -> Result<Vec<u64>, WeightHandleError> {
        self.runtime.drain_for_unmap().map_err(|error| {
            WeightHandleError::DeviceBinding(format!("pin-checksum compute drain: {error}"))
        })?;
        self.runtime.copy_stream().synchronize().map_err(|error| {
            WeightHandleError::DeviceBinding(format!("pin-checksum copy drain: {error}"))
        })?;
        let mut host = vec![0u8; len];
        // SAFETY: `ptr` owns `len` device bytes (it is a live resident page's VA);
        // `dtoh` copies exactly `len` bytes and synchronizes before returning.
        unsafe { self.runtime.dtoh(&mut host, ptr) }.map_err(|error| {
            WeightHandleError::DeviceBinding(format!("pin-checksum dtoh: {error}"))
        })?;
        Ok(host.chunks(PIN_PROBE_GRANULE_BYTES).map(fnv1a_64).collect())
    }

    /// Insert a freshly paged-in `page` under `key`, evicting LRU pages to fit the
    /// budget.
    ///
    /// The compute stream is drained **only when admitting must evict**, so no
    /// in-flight kernel still references an about-to-be-freed page's VRAM (the
    /// original WAR/reuse guarantee). A page-in that fits the budget frees nothing
    /// and therefore skips the sync, letting its async transfer overlap the
    /// current compute. This sync is one of the quantities reported in the
    /// offload counters because an unexpected host drain can erase prefetch
    /// overlap without changing correctness.
    fn admit(
        &self,
        key: u64,
        page: Arc<CudaWeightPage>,
        eviction: WeightEvictionPolicy,
    ) -> Result<Arc<CudaWeightPage>, WeightHandleError> {
        let bytes = page.len() as u64;
        {
            let mut inner = self.lock();
            // A concurrent caller may have populated `key` while we paged in;
            // prefer the already-resident page and drop ours. Dropping it is
            // safe without draining the transfer stream: the page's release is
            // deferred behind completion events recorded on both the compute and
            // the copy stream, so an in-flight upload into it still finishes
            // before its memory is released.
            if let Some(existing) = inner.pages.get(&key).cloned() {
                inner.record_hit(key);
                drop(inner);
                return Ok(existing);
            }
            // Fits without eviction: nothing is freed, so no consumer drain is
            // needed. Admit directly so the async transfer keeps overlapping.
            if inner.policy.can_fit(bytes) {
                inner.insert_page(key, Arc::clone(&page), bytes);
                return Ok(page);
            }
        }
        // Eviction required. This used to drain the compute stream here so an
        // evicted page could not be freed while a consumer was still reading it;
        // the evicted page's release is now deferred behind completion events
        // recorded on both streams, which is the same ordering guarantee without
        // stalling the admission.
        let mut inner = self.lock();
        // Re-check: another thread may have admitted this key meanwhile.
        if let Some(existing) = inner.pages.get(&key).cloned() {
            inner.record_hit(key);
            drop(inner);
            return Ok(existing);
        }
        if eviction == WeightEvictionPolicy::StableResident && !inner.policy.can_fit(bytes) {
            inner.record_bypassed_page_in(key, bytes);
            return Ok(page);
        }
        inner.evict_to_fit(bytes, eviction);
        // Eviction is best effort: a page larger than the whole budget, or
        // pinned pages that cannot be evicted, both leave no room. Admitting
        // anyway is what this used to do, and it left the cache physically
        // holding more than it leased -- a total the governor reported as
        // correct while it was not.
        //
        // So ask for the difference first. Growing is a fresh claim and obeys
        // G4, so a refusal leaves the tier and the lease exactly as they were,
        // and the page-in fails instead of the accounting quietly going wrong.
        if let Some(over) = inner
            .policy
            .resident_bytes
            .saturating_add(bytes)
            .checked_sub(inner.policy.budget)
            .filter(|over| *over > 0)
        {
            match inner.lease.as_mut() {
                Some(lease) => {
                    lease.grow(over).map_err(|error| {
                        WeightHandleError::DeviceBinding(format!(
                            "the weight-residency cache needs {over} bytes beyond its \
                             {} byte budget for a {bytes} byte page, and eviction could not \
                             free them: {error}",
                            inner.policy.budget
                        ))
                    })?;
                    inner.policy.budget = inner.policy.budget.saturating_add(over);
                    replace_global_budget(inner.policy.budget - over, inner.policy.budget);
                }
                // No lease means no governor knows about this cache, so there is
                // nothing to ask and nothing whose total this would falsify.
                // Keep the previous behaviour rather than inventing a refusal
                // the operator never asked for.
                None => {
                    inner.policy.budget = inner.policy.budget.saturating_add(over);
                    replace_global_budget(inner.policy.budget - over, inner.policy.budget);
                }
            }
        }
        inner.insert_page(key, Arc::clone(&page), bytes);
        Ok(page)
    }

    /// Snapshot the cache's activity counters.
    pub fn stats(&self) -> CudaResidencyStats {
        let inner = self.lock();
        let physical_owned_bytes = self
            .physical
            .get()
            .and_then(|physical| physical.allocator.physical_pool_stats())
            .map_or(inner.policy.resident_bytes, |stats| {
                stats.snapshot().total_owned_bytes
            });
        let mapped_physical_bytes = inner
            .mapped_allowance
            .as_ref()
            .map_or(inner.policy.resident_bytes, |allowance| {
                allowance.mapped_bytes()
            });
        CudaResidencyStats {
            budget_bytes: inner.policy.budget,
            resident_bytes: inner.policy.resident_bytes,
            peak_resident_bytes: inner.policy.peak_resident_bytes,
            pages_resident: inner.pages.len() as u64,
            page_ins: inner.policy.page_ins,
            hits: inner.policy.hits,
            evictions: inner.policy.evictions,
            physical_owned_bytes,
            mapped_physical_bytes,
            admission_no_progress: inner.admission_no_progress,
            prefetch_issued: inner.prefetch_stats.issued,
            prefetch_issued_bytes: inner.prefetch_stats.issued_bytes,
            prefetch_promoted: inner.prefetch_stats.promoted,
            prefetch_promote_wait_ns: inner.prefetch_stats.promote_wait_ns,
            prefetch_declined_budget: inner.prefetch_stats.declined_budget,
            prefetch_declined_busy: inner.prefetch_stats.declined_busy,
            prefetch_declined_unsupported: inner.prefetch_stats.declined_unsupported,
            prefetch_declined_resident: inner.prefetch_stats.declined_resident,
            prefetch_declined_pool_capacity: inner.prefetch_stats.declined_pool_capacity,
            pinned_pool_alloc_calls: self.staging_pool.alloc_calls(),
            pinned_pool_reuses: self.staging_pool.reuses(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ResidencyInner> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Whether page-ins go through the stable-virtual-address VMM path (issue
    /// #716). When `true`, every retained weight `key` is served from a
    /// reserved-once device VA whose physical granules are mapped/unmapped
    /// underneath, so a captured CUDA graph that baked a weight pointer stays
    /// valid across evict→repage. This is the gate the decode session uses to
    /// decide that weight offload no longer forces whole-step graph capture
    /// OFF. `false` means the non-VMM `alloc_raw`/`free_raw` path is in use,
    /// which hands out a different pointer per page-in and is capture-illegal.
    pub fn stable_va_paging_active(&self) -> bool {
        self.physical.get().is_some()
    }

    /// Build a whole-layer prefill double buffer over this residency's runtime
    /// and shared pinned staging pool.
    ///
    /// **Default-off / byte-identical.** Returns [`PrefillReject::Disabled`]
    /// unless [`PREFILL_DOUBLE_BUFFER_ENV`] is set, so the shipped default path
    /// never constructs the pipeline and stays byte-identical. This is the
    /// (deliberately caller-less, primitive-only) opt-in entry: it reserves two
    /// stable staging slots so layer `N` computes while layer `N+1`'s transfer
    /// overlaps, without becoming a second residency/cache authority — the
    /// native provider domain owns allocation and settlement. The pipeline does
    /// not reserve a separate residency budget or create another quota ledger.
    ///
    /// `layer_bytes` is the largest layer's transfer size the pipeline is sized
    /// for; every layer submitted must fit it. The layer region bytes for each
    /// fill are supplied per call via
    /// [`PrefillLayerRequest`](crate::prefill_double_buffer::PrefillLayerRequest),
    /// not owned by the
    /// pipeline.
    pub fn prefill_double_buffer(
        &self,
        layer_bytes: u64,
    ) -> Result<PrefillDoubleBuffer<CudaPrefillTransfer>, PrefillReject<CudaPrefillError>> {
        if !prefill_double_buffer_enabled() {
            return Err(PrefillReject::Disabled);
        }
        self.build_prefill_double_buffer(layer_bytes)
    }

    /// Construct the pipeline regardless of the env gate. Exposed for the GPU
    /// correctness/overlap tests, which drive the primitive directly; the
    /// shipped code path only reaches it through the gated
    /// [`Self::prefill_double_buffer`].
    #[doc(hidden)]
    pub fn build_prefill_double_buffer(
        &self,
        layer_bytes: u64,
    ) -> Result<PrefillDoubleBuffer<CudaPrefillTransfer>, PrefillReject<CudaPrefillError>> {
        let transfer =
            CudaPrefillTransfer::new(Arc::clone(&self.runtime), Arc::clone(&self.staging_pool));
        PrefillDoubleBuffer::new(transfer, layer_bytes)
    }

    /// Test/advanced override: force the whole-layer prefill double buffer on
    /// (or off) for this residency regardless of [`PREFILL_DOUBLE_BUFFER_ENV`].
    ///
    /// The env gate remains the production default control; this exists so the
    /// wiring can be driven deterministically in tests without mutating
    /// process-global environment under parallel execution. It only flips the
    /// eligibility gate — every downstream refusal (capture, pool capacity,
    /// oversize, boundary) still applies, so it cannot manufacture a
    /// success-shaped path.
    #[doc(hidden)]
    #[must_use]
    pub fn with_prefill_double_buffer_enabled(mut self, enabled: bool) -> Self {
        self.prefill_double_buffer_enabled = enabled;
        self
    }

    /// Try to route an eligible whole-layer `BlockQuantizedMoe` look-ahead
    /// prefetch through the two-slot streaming pipeline.
    ///
    /// Returns [`PrefillRoute::Prefetched`] when an async fill was started (a
    /// later [`Self::prefill_pipeline_page`] for the same `key` redeems it), or
    /// [`PrefillRoute::Declined`] with a typed, property-based reason the caller
    /// falls back to the single-slot path on. Every decision is a *property*
    /// (boundary, storage location, format size, lifecycle), never a model
    /// name.
    ///
    /// The pipeline is built lazily, sized to the first eligible layer's
    /// transfer bytes; a later layer larger than that fixed capacity is declined
    /// *before* prefetch (so a `fill_slot` capacity error can never poison a
    /// slot), while a smaller one fits. When the residency is not
    /// double-buffer-enabled this is a byte-identical no-op: nothing is built
    /// and no CUDA work is issued.
    pub fn prefill_pipeline_prefetch(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn MmapRegionSource,
    ) -> PrefillRoute {
        if !self.prefill_double_buffer_enabled {
            return PrefillRoute::Declined(PrefillWireDecline::Disabled);
        }
        // Whole-layer BlockQuantizedMoe only — the single boundary this
        // streaming primitive stages. Any other boundary is the single-slot
        // path's business.
        if weight.boundary != LazyWeightBoundary::BlockQuantizedMoe {
            return PrefillRoute::Declined(PrefillWireDecline::Boundary);
        }
        // VMM stable-VA admission and the zero-copy hybrid own their own
        // mapping/lifecycle state machines; the streaming pipeline only drives
        // the plain runtime-alloc paging path, mirroring the single-slot
        // prefetch's own decline so the two never both claim a layer.
        if self.physical.get().is_some() || self.zero_copy_hybrid {
            return PrefillRoute::Declined(PrefillWireDecline::Unsupported);
        }
        let bytes = weight.region_bytes_len() as u64;
        if bytes == 0 {
            return PrefillRoute::Declined(PrefillWireDecline::Empty);
        }

        let mut guard = self
            .prefill_pipeline
            .lock()
            .expect("prefill pipeline lock poisoned");
        if guard.is_none() {
            // Lazily size the whole pipeline to this first eligible layer. Uses
            // the ungated builder (the env gate is already proven above), so a
            // build refusal here is a real fail-closed reason (capture active /
            // pool cannot retain two buffers), not the disabled gate.
            match self.build_prefill_double_buffer(bytes) {
                Ok(inner) => {
                    *guard = Some(PrefillPipeline {
                        inner,
                        tickets: HashMap::new(),
                        stats: PrefillWireStats::default(),
                    });
                }
                Err(reject) => {
                    return PrefillRoute::Declined(PrefillWireDecline::Build(reject));
                }
            }
        }
        let pipeline = guard.as_mut().expect("pipeline built above");
        let capacity = pipeline.inner.layer_bytes();
        if bytes > capacity {
            pipeline.stats.declined_oversize += 1;
            return PrefillRoute::Declined(PrefillWireDecline::Oversize {
                layer_bytes: bytes,
                capacity,
            });
        }
        let req = PrefillLayerRequest::new(weight, source);
        match pipeline.inner.prefetch(key, &req) {
            Ok(ticket) => {
                pipeline.tickets.insert(key, ticket);
                pipeline.stats.routed += 1;
                PrefillRoute::Prefetched
            }
            Err(PrefillReject::SlotsBusy) => {
                // Both slots still hold un-released layers (the executor's
                // look-ahead ran deeper than the pipeline's depth of two). Fall
                // back for this layer; a freed slot lets the next one route.
                pipeline.stats.declined_slots_busy += 1;
                PrefillRoute::Declined(PrefillWireDecline::Prefetch(PrefillReject::SlotsBusy))
            }
            Err(reject) => {
                pipeline.stats.declined_prefetch += 1;
                PrefillRoute::Declined(PrefillWireDecline::Prefetch(reject))
            }
        }
    }

    /// Redeem a pipeline-prefetched layer for `key`, if one is pending.
    ///
    /// Orders the caller's compute stream after the layer's H2D copy
    /// (enqueue-only, no host sync) and returns a [`PagedWeight`] whose
    /// keep-alive releases the slot back to the pipeline when the kernel binding
    /// drops. Returns `Ok(None)` when `key` was not routed through the pipeline,
    /// so the caller uses the single-slot page path unchanged.
    pub fn prefill_pipeline_page(
        self: &Arc<Self>,
        key: u64,
        device: DeviceId,
    ) -> Result<Option<PagedWeight>, WeightHandleError> {
        if !self.prefill_double_buffer_enabled {
            return Ok(None);
        }
        let mut guard = self
            .prefill_pipeline
            .lock()
            .expect("prefill pipeline lock poisoned");
        let Some(pipeline) = guard.as_mut() else {
            return Ok(None);
        };
        let Some(ticket) = pipeline.tickets.remove(&key) else {
            return Ok(None);
        };
        let view = match pipeline.inner.wait(&ticket) {
            Ok(view) => view,
            Err(reject) => {
                pipeline.stats.wait_failed += 1;
                // The staged bytes for this key are unusable (slot reused out
                // from under the ticket / poisoned / fence failure). Fail closed
                // rather than serve another layer's bytes; the ticket is already
                // consumed, so there is nothing to release.
                return Err(WeightHandleError::DeviceBinding(format!(
                    "prefill double-buffer wait for key {key}: {reject:?}"
                )));
            }
        };
        pipeline.stats.consumed += 1;
        let device_ptr = raw_ptr(view.device_ptr) as *const std::ffi::c_void;
        let len = view.len;
        drop(guard);

        let keep_alive: Arc<dyn Any + Send + Sync> = Arc::new(PrefillSlotGuard {
            residency: Arc::clone(self),
            ticket: Some(ticket),
        });
        Ok(Some(PagedWeight::new(device_ptr, device, len, keep_alive)))
    }

    /// Release a consumed pipeline slot back for reuse. Best-effort, called from
    /// [`PrefillSlotGuard`]'s `Drop` after the kernel that read the slot has
    /// been dropped: a failure here means the slot was already reused or the
    /// pipeline torn down, so there is nothing to undo.
    fn prefill_pipeline_release(&self, ticket: LayerTicket) {
        if let Ok(mut guard) = self.prefill_pipeline.lock()
            && let Some(pipeline) = guard.as_mut()
            && pipeline.inner.release(ticket).is_ok()
        {
            pipeline.stats.released += 1;
        }
    }

    /// Snapshot of the double-buffer *wiring* counters, or `None` if the
    /// pipeline was never built (disabled, or no eligible layer routed). For
    /// tests/telemetry.
    pub fn prefill_pipeline_stats(&self) -> Option<PrefillWireStats> {
        self.prefill_pipeline
            .lock()
            .ok()?
            .as_ref()
            .map(|pipeline| pipeline.stats)
    }

    /// Snapshot of the primitive's own activity metrics, or `None` if unbuilt.
    pub fn prefill_pipeline_metrics(&self) -> Option<crate::prefill_double_buffer::PrefillMetrics> {
        self.prefill_pipeline
            .lock()
            .ok()?
            .as_ref()
            .map(|pipeline| pipeline.inner.metrics())
    }

    /// Number of pipeline slot-buffer sets quarantined for process lifetime
    /// (transfer failure/poison), or `None` if unbuilt. For leak/accounting
    /// tests.
    pub fn prefill_pipeline_quarantined(&self) -> Option<usize> {
        self.prefill_pipeline
            .lock()
            .ok()?
            .as_ref()
            .map(|pipeline| pipeline.inner.transfer().quarantined_len())
    }

    /// Whether the pipeline has been built (an eligible layer was routed). For
    /// the disabled-path byte-identity assertion.
    pub fn prefill_pipeline_active(&self) -> bool {
        self.prefill_pipeline
            .lock()
            .map(|guard| guard.is_some())
            .unwrap_or(false)
    }
}

/// The residency-owned two-slot streaming pipeline plus the map from a paging
/// `key` to the in-flight ticket that redeems it. Lazily built and sized to the
/// first eligible layer. Not a residency/cache authority: it admits nothing to
/// `ResidencyInner::pages`; it stages layer bytes through two stable buffers and
/// hands each straight to the kernel that consumes it.
struct PrefillPipeline {
    inner: PrefillDoubleBuffer<CudaPrefillTransfer>,
    /// Paging key -> ticket for a layer prefetched but not yet consumed.
    tickets: HashMap<u64, LayerTicket>,
    stats: PrefillWireStats,
}

/// Keep-alive for a pipeline-paged weight: its `Drop` records the slot's
/// release fence (enqueue-only) so the two-slot pipeline can reuse the slot for
/// a later layer once the kernel that read it has finished. The executor holds
/// exactly one per paged weight for the kernel's lifetime via [`PagedWeight`]'s
/// keep-alive, so slot release is tied to weight-binding drop.
struct PrefillSlotGuard {
    residency: Arc<CudaWeightResidency>,
    ticket: Option<LayerTicket>,
}

impl Drop for PrefillSlotGuard {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            self.residency.prefill_pipeline_release(ticket);
        }
    }
}

/// Per-layer counters for the whole-layer prefill double-buffer *wiring*
/// (residency-level routing), distinct from the primitive's own
/// [`crate::prefill_double_buffer::PrefillMetrics`]. Every `declined_*` field is
/// a property-based routing refusal, so a test attributes each declined layer to
/// its exact cause without matching on model names.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWireStats {
    /// Layers whose prefetch the pipeline accepted (async fill started).
    pub routed: u64,
    /// Layers redeemed by a later page-in (consumed a Ready slot).
    pub consumed: u64,
    /// Slots released back for reuse after the kernel dropped its binding.
    pub released: u64,
    /// Larger than the pipeline's fixed slot capacity; declined before fill.
    pub declined_oversize: u64,
    /// Both slots still busy (look-ahead deeper than depth two); declined.
    pub declined_slots_busy: u64,
    /// Prefetch refused for any other typed reason (e.g. capture went active).
    pub declined_prefetch: u64,
    /// A redeem found its slot no longer serving the ticket (stale/poisoned).
    pub wait_failed: u64,
}

/// Typed, property-based reason a layer was not routed through the double-buffer
/// pipeline. None of these is an error — each tells the caller to use the
/// single-slot path for this layer.
#[derive(Debug)]
pub enum PrefillWireDecline {
    /// The residency is not double-buffer-enabled (default).
    Disabled,
    /// Not a whole-layer `BlockQuantizedMoe` weight.
    Boundary,
    /// A VMM/zero-copy-hybrid residency owns this layer's lifecycle instead.
    Unsupported,
    /// The layer has zero transfer bytes.
    Empty,
    /// The layer exceeds the pipeline's fixed slot capacity.
    Oversize {
        /// This layer's transfer bytes.
        layer_bytes: u64,
        /// The pipeline's fixed per-slot capacity.
        capacity: u64,
    },
    /// Building the pipeline failed closed (capture active / pool capacity).
    Build(PrefillReject<CudaPrefillError>),
    /// The primitive refused the prefetch (slots busy / capture / transfer).
    Prefetch(PrefillReject<CudaPrefillError>),
}

/// Outcome of routing a layer to the double-buffer pipeline.
#[derive(Debug)]
pub enum PrefillRoute {
    /// The pipeline started an async fill for this key; a later
    /// [`CudaWeightResidency::prefill_pipeline_page`] for the same key redeems
    /// it.
    Prefetched,
    /// The pipeline declined; the caller uses the single-slot path.
    Declined(PrefillWireDecline),
}

impl std::fmt::Debug for CudaWeightResidency {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaWeightResidency")
            .field("stats", &self.stats())
            .finish_non_exhaustive()
    }
}

impl onnx_runtime_memory_governor::ReclaimableMappedHolder for CudaWeightResidency {
    fn allowance(&self) -> onnx_runtime_memory_governor::MappedAllowance {
        self.lock()
            .mapped_allowance
            .clone()
            .expect("registered VMM weight residency must have a mapped allowance")
    }

    fn reclaim_priority(&self) -> u32 {
        0
    }

    fn mapped_bytes(&self) -> u64 {
        self.lock()
            .mapped_allowance
            .as_ref()
            .map_or(0, |allowance| allowance.mapped_bytes())
    }

    fn reclaim_mapped(
        &self,
        target_bytes: u64,
    ) -> Result<
        onnx_runtime_memory_governor::MappedReclaimReport,
        onnx_runtime_memory_api::MemoryError,
    > {
        let allowance = self.allowance();
        let before = allowance.mapped_bytes();
        let mut inner = self.lock();
        let max_attempts = inner.pages.len();
        let mut attempts = 0usize;
        while before.saturating_sub(allowance.mapped_bytes()) < target_bytes
            && attempts < max_attempts
        {
            let Some(queue) = self.queue.as_ref().cloned() else {
                return Err(onnx_runtime_memory_api::MemoryError::InvalidRequest {
                    tier: Tier::Device.name(),
                    requested: target_bytes,
                    reason: "mapped weight reclaim requires the provider deferred-release queue",
                });
            };
            let Some(key) = inner.next_evictable_key(WeightEvictionPolicy::Lru) else {
                break;
            };
            inner.remove_page(key);
            attempts += 1;
            if !queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT) {
                let reclaimed = before.saturating_sub(allowance.mapped_bytes());
                return Err(onnx_runtime_memory_api::MemoryError::CapacityUnavailable {
                    tier: Tier::Device.name(),
                    requested: target_bytes,
                    available: reclaimed,
                    role: allowance.role(),
                    detail: format!(
                        "deferred weight reclaim did not settle within \
                             {DEFERRED_RELEASE_WAIT_TIMEOUT:?}; mapped capacity remains charged"
                    ),
                    // A timeout, not a refusal from underneath: nothing
                    // declined this, the queue simply had not finished.
                    source: None,
                });
            }
        }
        let reclaimed = before.saturating_sub(allowance.mapped_bytes());
        Ok(onnx_runtime_memory_governor::MappedReclaimReport {
            target_bytes,
            reclaimed_bytes: reclaimed,
        })
    }
}

impl Drop for CudaWeightResidency {
    fn drop(&mut self) {
        let budget = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .policy
            .budget;
        let resident = self
            .inner
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .policy
            .resident_bytes;
        replace_global_budget(budget, 0);
        let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| Some(current.saturating_sub(resident)),
        );
    }
}

impl ResidencyInner {
    /// Record a cache hit for `key`: mark it most-recently-used and bump the
    /// per-instance and process-global hit counters.
    ///
    /// Also accumulates the **bytes** served from residency. The count-based hit
    /// rate is a poor proxy for streaming cost, because the resident set skews
    /// toward many small tensors (norms, biases) while misses skew toward few
    /// large ones. Measured on qwen14b-zp: raising the weight budget moved the
    /// count hit rate 57.09% -> 81.31% while the byte gap to the streaming floor
    /// *widened* from 1.78x to 2.30x (#857). `htod_bytes` drives cost, so the
    /// byte-weighted rate `hit_bytes / (hit_bytes + htod_bytes)` is the metric
    /// residency-policy work must be judged on (#837 item 3).
    fn record_hit(&mut self, key: u64) {
        self.policy.record_hit(key);
        GLOBAL_HITS.fetch_add(1, Ordering::Relaxed);
        if let Some(page) = self.pages.get(&key) {
            GLOBAL_HIT_BYTES.fetch_add(page.len as u64, Ordering::Relaxed);
            record_key_trace(key, page.len as u64, KeyTraceEvent::Hit);
        }
    }

    /// Insert a freshly paged-in `page` of `bytes` under `key`, updating the
    /// order, residency accounting, and the page-in counters.
    fn insert_page(&mut self, key: u64, page: Arc<CudaWeightPage>, bytes: u64) {
        record_key_trace(key, bytes, KeyTraceEvent::Retained);
        self.pages.insert(key, page);
        self.policy.insert_page(key, bytes);
        let global_resident = GLOBAL_CONTENT_RESIDENT_BYTES
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        GLOBAL_PEAK_RESIDENT_BYTES.fetch_max(global_resident, Ordering::Relaxed);
        GLOBAL_PAGE_INS.fetch_add(1, Ordering::Relaxed);
    }

    /// Count a miss whose freshly paged-in allocation is returned directly to
    /// the caller instead of becoming part of the resident set.
    fn record_bypassed_page_in(&mut self, key: u64, bytes: u64) {
        record_key_trace(key, bytes, KeyTraceEvent::Bypass);
        self.policy.record_page_in();
        GLOBAL_PAGE_INS.fetch_add(1, Ordering::Relaxed);
        GLOBAL_BYPASSED_PAGE_INS.fetch_add(1, Ordering::Relaxed);
        GLOBAL_BYPASSED_PAGE_IN_BYTES.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Add `key` (of `bytes`) to the static hot-set pin so it is never selected
    /// as an eviction victim again (#837 item 3). Idempotent; updates the live
    /// pinned-set gauges once per distinct key.
    fn mark_pinned(&mut self, key: u64, bytes: u64) {
        if self.pinned.insert(key) {
            self.pinned_bytes = self.pinned_bytes.saturating_add(bytes);
            GLOBAL_PINNED_KEYS.fetch_add(1, Ordering::Relaxed);
            GLOBAL_PINNED_BYTES.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    fn next_evictable_key(&self, eviction: WeightEvictionPolicy) -> Option<u64> {
        self.policy
            .next_evictable_index(eviction, &mut |key| {
                !self.pinned.contains(&key)
                    && self.slot_is_idle(key)
                    && self
                        .pages
                        .get(&key)
                        .is_some_and(|page| Arc::strong_count(page) == 1)
            })
            .map(|index| self.policy.order[index])
    }

    /// Smallest evictable resident page as `(key, bytes)`, or `None` when no
    /// page is evictable.
    ///
    /// "Evictable" is the same predicate [`Self::next_evictable_key`] uses: the
    /// cache must be the page's sole owner (`Arc::strong_count == 1`) and the key
    /// must not be pinned, so a page still read by an in-flight kernel — or held
    /// in the static hot set — is never a candidate. Byte-aware admission uses
    /// this to displace only the cheapest resident, protecting the large tensors
    /// that dominate streaming cost (#837 item 3).
    fn smallest_evictable(&self) -> Option<(u64, u64)> {
        let mut best: Option<(u64, u64)> = None;
        for (&key, &bytes) in &self.policy.bytes_by_key {
            let evictable = !self.pinned.contains(&key)
                && self.slot_is_idle(key)
                && self
                    .pages
                    .get(&key)
                    .is_some_and(|page| Arc::strong_count(page) == 1);
            if evictable && best.is_none_or(|(_, best_bytes)| bytes < best_bytes) {
                best = Some((key, bytes));
            }
        }
        best
    }

    /// Select the eviction victim for the size-blind admission path under the
    /// #888 eviction-order probe. [`EvictOrderProbe::Lru`] delegates to
    /// [`Self::next_evictable_key`], so the default path is byte-identical to
    /// the shipped code. Every variant applies the identical "evictable" filter
    /// (`Arc::strong_count == 1` and not pinned), so no order can ever target a
    /// page still read by an in-flight kernel or held in the static hot set —
    /// the only thing that changes is *which* unreferenced page is freed for
    /// physical room.
    fn evictable_key_by_probe(
        &self,
        probe: EvictOrderProbe,
        eviction: WeightEvictionPolicy,
    ) -> Option<u64> {
        let is_evictable = |key: u64| -> bool {
            !self.pinned.contains(&key)
                && self.slot_is_idle(key)
                && self
                    .pages
                    .get(&key)
                    .is_some_and(|page| Arc::strong_count(page) == 1)
        };
        match probe {
            EvictOrderProbe::Lru => self.next_evictable_key(eviction),
            EvictOrderProbe::Mru => self
                .policy
                .order
                .iter()
                .rev()
                .copied()
                .find(|&k| is_evictable(k)),
            EvictOrderProbe::Smallest => self.smallest_evictable().map(|(key, _)| key),
            EvictOrderProbe::Largest => {
                let mut best: Option<(u64, u64)> = None;
                for (&key, &bytes) in &self.policy.bytes_by_key {
                    if is_evictable(key) && best.is_none_or(|(_, best_bytes)| bytes > best_bytes) {
                        best = Some((key, bytes));
                    }
                }
                best.map(|(key, _)| key)
            }
        }
    }

    fn remove_page(&mut self, key: u64) {
        if self.pages.remove(&key).is_some()
            && let Some(bytes) = self.policy.remove_page(key)
        {
            let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |current| Some(current.saturating_sub(bytes)),
            );
            GLOBAL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn remove_page_after_stream_sync(&mut self, key: u64) {
        let Some(page) = self.pages.remove(&key) else {
            return;
        };
        let bytes = self.policy.remove_page(key);
        if let Ok(mut page) = Arc::try_unwrap(page) {
            page.retire_after_stream_sync();
        }
        if let Some(bytes) = bytes {
            let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |current| Some(current.saturating_sub(bytes)),
            );
            GLOBAL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Evict currently-unreferenced pages until admitting `incoming` bytes fits
    /// the budget (best effort; stops when nothing more is evictable).
    fn evict_to_fit(&mut self, incoming: u64, eviction: WeightEvictionPolicy) {
        let evicted = {
            let pages = &self.pages;
            let slots = &self.slots;
            self.policy.evict_to_fit(incoming, eviction, |key| {
                slots
                    .get(&key)
                    .is_none_or(|slot| slot.state.status() == SlotStatus::Idle)
                    && pages
                        .get(&key)
                        .is_some_and(|page| Arc::strong_count(page) == 1)
            })
        };
        for key in evicted {
            if let Some(page) = self.pages.remove(&key) {
                let bytes = page.len() as u64;
                let _ = GLOBAL_CONTENT_RESIDENT_BYTES.try_update(
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                    |current| Some(current.saturating_sub(bytes)),
                );
                GLOBAL_EVICTIONS.fetch_add(1, Ordering::Relaxed);
                // The page's Drop frees VRAM here when the cache was sole owner.
            }
        }
    }

    fn slot_is_idle(&self, key: u64) -> bool {
        self.slots
            .get(&key)
            .is_none_or(|slot| slot.state.status() == SlotStatus::Idle)
    }
}
