use super::config::PIN_PROBE_GRANULE_BYTES;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use onnx_runtime_memory_api::Tier;

use super::*;

/// Alignment for stable-VA weight slots (issue #716). The VMM arena rounds
/// commits to the 2 MiB device granule (#776) regardless, so this only governs
/// the reserved VA start; 256 B matches the value used for the pre-#716
/// throwaway carves so slot addresses stay comparably aligned.
pub(super) const WEIGHT_SLOT_ALIGN: usize = 256;
/// Admission sometimes needs the bytes from an eviction before it can proceed.
/// Wait only for the queue's recorded compute/copy fences, and keep the wait
/// bounded so a stalled device becomes an explicit error rather than a hang.
pub(super) const DEFERRED_RELEASE_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Process-global weight-offload activity counters. These may be reset between
/// benchmark measurement windows while caches remain alive.
pub(super) static GLOBAL_PAGE_INS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_HITS: AtomicU64 = AtomicU64::new(0);
/// Bytes served from residency without an H2D copy. Pairs with
/// [`GLOBAL_HTOD_BYTES`] to give a byte-weighted hit rate; see
/// [`ResidencyInner::record_hit`] for why the count-based rate misleads.
pub(super) static GLOBAL_HIT_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_EVICTIONS: AtomicU64 = AtomicU64::new(0);
// Page-ins under scan-resistant admission that could not be admitted to the
// resident set and were handed back to the caller transiently (issue #716:
// a non-zero value since capture arm means the resident set is NOT stable, so
// whole-step CUDA graph capture must stay declined for correctness).
pub(super) static GLOBAL_BYPASSED_PAGE_INS: AtomicU64 = AtomicU64::new(0);
// Weight **bytes** streamed H2D by bypassed page-ins (issue #837 item 3). Every
// bypass still runs the full host->device copy — so these bytes are already
// inside `GLOBAL_HTOD_BYTES` — but the page is handed back transiently and never
// joins the resident set, so the identical bytes are re-streamed on the next
// decode step. This is the byte-weighted attribution of the bypass count: it
// answers "how much of `htod_bytes` is bypass traffic that residency policy
// left on the table" directly, rather than inferring it from the ~11.9 MB
// average page-in size.
pub(super) static GLOBAL_BYPASSED_PAGE_IN_BYTES: AtomicU64 = AtomicU64::new(0);
// Time spent filling the host staging buffer from mmap regions. This is a
// host-blocking CPU memcpy span and contains no CUDA synchronization.
pub(super) static GLOBAL_MATERIALIZE_NS: AtomicU64 = AtomicU64::new(0);
// CUDA-event elapsed time for H2D DMA: start event before cuMemcpyHtoDAsync,
// end event after it, then host-block on the end event to read elapsed time.
pub(super) static GLOBAL_HTOD_NS: AtomicU64 = AtomicU64::new(0);
// Time spent ordering evictions. This used to be a host-blocking synchronize of
// the compute and copy streams, taken before evicting pages whose VRAM might
// still be referenced by earlier kernels. Eviction now hands each page's release
// to the deferred queue, which fences it behind completion events on both
// streams instead — so this counts the enqueue, and a large value here no longer
// means the host was blocked waiting for the device.
pub(super) static GLOBAL_ADMIT_SYNC_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_STAGING_FILL_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_STAGING_FILL_REGIONS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_STAGING_FILL_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_MATERIALIZE_FALLBACK_CALLS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_HTOD_BYTES: AtomicU64 = AtomicU64::new(0);
// Host-blocking cuMemAlloc/cuMemFree spans for paged weight buffers.
pub(super) static GLOBAL_VRAM_ALLOC_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_VRAM_FREE_NS: AtomicU64 = AtomicU64::new(0);
// Pre-free stream drain (`cuStreamSynchronize` on the compute+copy streams)
// taken before a Drop-path unmap. This is NOT freeing — it waits for in-flight
// consumers of the VA to finish — but under VMM over-subscription that in-flight
// work is itself PCIe-fault-slowed, so folding it into `GLOBAL_VRAM_FREE_NS`
// mis-attributes paging-stalled compute/copy as "free" time (#1295). Timed
// separately so the stream drain is excluded from `vram_free_ns`.
//
// CAUTION (2026-08-19 reconciliation, docs/benchmarks/
// 2026-08-19-vram-free-attribution-reconciliation.md): even with the drain
// split out, `GLOBAL_VRAM_FREE_NS` is NOT "driver freeing time". It wraps the
// whole free code path -- the `cuMemUnmap`/`cuMemRelease` driver calls AND the
// per-granule Rust bookkeeping in `decommit_allocation_range`/`deallocate_span`
// -- and the bookkeeping dominates: on an RTX 4060 weight-lending run the driver
// `cuMemUnmap` was a stable ~16.9 ms/call (~101 ms total over 6 releases) while
// `vram_free_ms` swung 82 ms <-> 2450 ms (~30x) on byte-identical deterministic
// work. A metric that varies 30x while the work is constant is measuring
// variable non-driver time (bookkeeping and/or lock/blocking), not freeing.
// To isolate the driver cost, time the `cuMemUnmap` sites directly (see the
// reconciliation doc's split instrumentation); do not read `vram_free_ms` as a
// driver-freeing figure.
pub(super) static GLOBAL_VRAM_FREE_SYNC_NS: AtomicU64 = AtomicU64::new(0);
// Process-lifetime high-water gauge. Resetting activity counters must not write
// it: a concurrent page-in could otherwise be overwritten with a stale value.
pub(super) static GLOBAL_PEAK_RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
// Process-global live-state gauges. Unlike the activity counters above, these
// are changed only when a cache, page, or mapping changes state. Resetting a
// benchmark window must preserve them because hits do not rewrite residency.
pub(super) static GLOBAL_BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_CONTENT_RESIDENT_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_WEIGHT_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);
// Zero-copy hybrid counters (#864). A cold weight the hybrid declines to copy
// into VRAM is read in place from a `cuMemHostRegister(READ_ONLY|DEVICEMAP)`
// host mapping. `GLOBAL_ZERO_COPY_BINDS` counts the distinct cold weights bound
// this way (each registered once, never re-copied); `GLOBAL_ZERO_COPY_READS`
// and `GLOBAL_ZERO_COPY_BYTES` count every dispatch that reads such a weight,
// so `zero_copy_bytes / emitted_tokens` is the per-step PCIe traffic the cold
// fraction moves — the honest analogue of `htod_bytes_per_token` for the arm
// that never copies. `GLOBAL_HOST_REGISTERED_BYTES` is the page-locked host RAM
// the registrations claim (a live gauge, preserved across window resets).
pub(super) static GLOBAL_ZERO_COPY_BINDS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_ZERO_COPY_READS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_ZERO_COPY_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_HOST_REGISTERED_BYTES: AtomicU64 = AtomicU64::new(0);
// Distinct bytes actually bound zero-copy (each cold weight counted once at
// bind, not per read). This is the per-step host-mapped read footprint, which
// the safety budget caps — see `ZERO_COPY_SAFE_BUDGET_BYTES`.
pub(super) static GLOBAL_ZERO_COPY_BOUND_BYTES: AtomicU64 = AtomicU64::new(0);
// `BlockQuantizedMoE` prefill ahead-of-need prefetch (issue #82 cycle 7). A
// prefetch that is issued but never promoted (a different key was already
// pending, or it lost a race) still adds to `GLOBAL_HTOD_BYTES` -- real DMA
// bytes were streamed either way -- but never touches `GLOBAL_PAGE_INS`
// (content only becomes resident on promotion). These counters are the only
// additional observability this feature needs and are what its tests assert
// against.
pub(super) static GLOBAL_PREFETCH_ISSUED: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_PREFETCH_ISSUED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_PREFETCH_PROMOTED: AtomicU64 = AtomicU64::new(0);
// Host time spent in `resolve_prefetch_fence` during promotion: zero when the
// intervening compute fully hid the transfer, and the whole remaining DMA time
// otherwise. This is the direct measurement of whether overlap actually
// happened, not an assumption that prefetching helps.
pub(super) static GLOBAL_PREFETCH_PROMOTE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_PREFETCH_DECLINED_BUDGET: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_PREFETCH_DECLINED_BUSY: AtomicU64 = AtomicU64::new(0);
pub(super) static GLOBAL_PREFETCH_DECLINED_UNSUPPORTED: AtomicU64 = AtomicU64::new(0);
// The requested key is already resident -- correct steady state once a
// pipeline has cycled through every layer once; not an error, just nothing
// left to do.
pub(super) static GLOBAL_PREFETCH_DECLINED_RESIDENT: AtomicU64 = AtomicU64::new(0);
// The shared pinned staging pool cannot retain two concurrently-live buffers
// of this boundary's byte size (see `PinnedStagingPool::can_retain_concurrent`)
// -- issuing the prefetch anyway would evict one on every steady-state cycle
// and pay a fresh `cuMemHostAlloc`/`cuMemFreeHost` pair per turn, potentially
// costing more than the transfer it hides. Declined up front instead of
// discovered as a regression.
pub(super) static GLOBAL_PREFETCH_DECLINED_POOL_CAPACITY: AtomicU64 = AtomicU64::new(0);

pub(super) fn add_duration(counter: &AtomicU64, elapsed: Duration) {
    let nanos = elapsed.as_nanos().min(u128::from(u64::MAX)) as u64;
    counter.fetch_add(nanos, Ordering::Relaxed);
}

pub(super) fn replace_global_budget(old: u64, new: u64) {
    if new >= old {
        GLOBAL_BUDGET_BYTES.fetch_add(new - old, Ordering::Relaxed);
    } else {
        let decrease = old - new;
        let _ = GLOBAL_BUDGET_BYTES.try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            Some(current.saturating_sub(decrease))
        });
    }
}

pub(super) fn committed_admission_fits(
    required_mapped: u64,
    zone_available: u64,
    required_owned: u64,
    global_available: u64,
) -> bool {
    required_mapped <= zone_available && required_owned <= global_available
}

pub(super) fn eviction_made_committed_progress(
    before_owned: u64,
    after_owned: u64,
    before_required_owned: u64,
    after_required_owned: u64,
    before_required_mapped: u64,
    after_required_mapped: u64,
) -> bool {
    after_owned < before_owned
        || after_required_owned < before_required_owned
        || after_required_mapped < before_required_mapped
}

pub(super) fn vmm_committed_authority_matches(
    allocator: &crate::vmm_allocator::CudaVmmAllocator,
    governor: &dyn onnx_runtime_memory_governor::MemoryGovernor,
) -> bool {
    allocator.committed_byte_authority() == Some(governor.authority_id(Tier::Device))
}

/// Read the process-global weight-offload counters.
pub fn global_offload_stats() -> GlobalOffloadStats {
    GlobalOffloadStats {
        page_ins: GLOBAL_PAGE_INS.load(Ordering::Relaxed),
        hits: GLOBAL_HITS.load(Ordering::Relaxed),
        hit_bytes: GLOBAL_HIT_BYTES.load(Ordering::Relaxed),
        evictions: GLOBAL_EVICTIONS.load(Ordering::Relaxed),
        bypassed_page_ins: GLOBAL_BYPASSED_PAGE_INS.load(Ordering::Relaxed),
        bypassed_page_in_bytes: GLOBAL_BYPASSED_PAGE_IN_BYTES.load(Ordering::Relaxed),
        materialize_ns: GLOBAL_MATERIALIZE_NS.load(Ordering::Relaxed),
        htod_ns: GLOBAL_HTOD_NS.load(Ordering::Relaxed),
        admit_sync_ns: GLOBAL_ADMIT_SYNC_NS.load(Ordering::Relaxed),
        staging_fill_bytes: GLOBAL_STAGING_FILL_BYTES.load(Ordering::Relaxed),
        staging_fill_regions: GLOBAL_STAGING_FILL_REGIONS.load(Ordering::Relaxed),
        staging_fill_calls: GLOBAL_STAGING_FILL_CALLS.load(Ordering::Relaxed),
        materialize_fallback_calls: GLOBAL_MATERIALIZE_FALLBACK_CALLS.load(Ordering::Relaxed),
        htod_bytes: GLOBAL_HTOD_BYTES.load(Ordering::Relaxed),
        vram_alloc_ns: GLOBAL_VRAM_ALLOC_NS.load(Ordering::Relaxed),
        vram_free_ns: GLOBAL_VRAM_FREE_NS.load(Ordering::Relaxed),
        vram_free_sync_ns: GLOBAL_VRAM_FREE_SYNC_NS.load(Ordering::Relaxed),
        budget_bytes: GLOBAL_BUDGET_BYTES.load(Ordering::Relaxed),
        peak_resident_bytes: GLOBAL_PEAK_RESIDENT_BYTES.load(Ordering::Relaxed),
        content_resident_bytes: GLOBAL_CONTENT_RESIDENT_BYTES.load(Ordering::Relaxed),
        physical_owned_bytes: crate::virtual_memory::total_physical_pool_owned_bytes(),
        mapped_physical_bytes: GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed),
        pinned_alloc_calls: crate::pinned_pool::global_pinned_alloc_calls(),
        pinned_reuses: crate::pinned_pool::global_pinned_reuses(),
        zero_copy_binds: GLOBAL_ZERO_COPY_BINDS.load(Ordering::Relaxed),
        zero_copy_reads: GLOBAL_ZERO_COPY_READS.load(Ordering::Relaxed),
        zero_copy_bytes: GLOBAL_ZERO_COPY_BYTES.load(Ordering::Relaxed),
        host_registered_bytes: GLOBAL_HOST_REGISTERED_BYTES.load(Ordering::Relaxed),
        prefetch_issued: GLOBAL_PREFETCH_ISSUED.load(Ordering::Relaxed),
        prefetch_issued_bytes: GLOBAL_PREFETCH_ISSUED_BYTES.load(Ordering::Relaxed),
        prefetch_promoted: GLOBAL_PREFETCH_PROMOTED.load(Ordering::Relaxed),
        prefetch_promote_wait_ns: GLOBAL_PREFETCH_PROMOTE_WAIT_NS.load(Ordering::Relaxed),
        prefetch_declined_budget: GLOBAL_PREFETCH_DECLINED_BUDGET.load(Ordering::Relaxed),
        prefetch_declined_busy: GLOBAL_PREFETCH_DECLINED_BUSY.load(Ordering::Relaxed),
        prefetch_declined_unsupported: GLOBAL_PREFETCH_DECLINED_UNSUPPORTED.load(Ordering::Relaxed),
        prefetch_declined_resident: GLOBAL_PREFETCH_DECLINED_RESIDENT.load(Ordering::Relaxed),
        prefetch_declined_pool_capacity: GLOBAL_PREFETCH_DECLINED_POOL_CAPACITY
            .load(Ordering::Relaxed),
    }
}

/// Reset cumulative weight-offload activity for a new measurement window.
///
/// Live gauges (`budget_bytes`, `content_resident_bytes`,
/// `mapped_physical_bytes`, authority-owned physical bytes, and the
/// process-lifetime `peak_resident_bytes`) are preserved. Caches and mappings
/// may outlive a benchmark warmup reset, and cache hits do not rewrite those
/// values. Benchmarks needing an interval peak must track it locally.
pub fn reset_global_offload_stats() {
    GLOBAL_PAGE_INS.store(0, Ordering::Relaxed);
    GLOBAL_HITS.store(0, Ordering::Relaxed);
    GLOBAL_HIT_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_EVICTIONS.store(0, Ordering::Relaxed);
    GLOBAL_BYPASSED_PAGE_INS.store(0, Ordering::Relaxed);
    GLOBAL_BYPASSED_PAGE_IN_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_MATERIALIZE_NS.store(0, Ordering::Relaxed);
    GLOBAL_HTOD_NS.store(0, Ordering::Relaxed);
    GLOBAL_ADMIT_SYNC_NS.store(0, Ordering::Relaxed);
    GLOBAL_STAGING_FILL_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_STAGING_FILL_REGIONS.store(0, Ordering::Relaxed);
    GLOBAL_STAGING_FILL_CALLS.store(0, Ordering::Relaxed);
    GLOBAL_MATERIALIZE_FALLBACK_CALLS.store(0, Ordering::Relaxed);
    GLOBAL_HTOD_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_VRAM_ALLOC_NS.store(0, Ordering::Relaxed);
    GLOBAL_VRAM_FREE_NS.store(0, Ordering::Relaxed);
    GLOBAL_VRAM_FREE_SYNC_NS.store(0, Ordering::Relaxed);
    // Per-window activity: cold zero-copy reads/bytes. `zero_copy_binds` and
    // `host_registered_bytes` are live gauges (the registrations survive a
    // window reset), so they are preserved exactly like the residency gauges.
    GLOBAL_ZERO_COPY_READS.store(0, Ordering::Relaxed);
    GLOBAL_ZERO_COPY_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_ISSUED.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_ISSUED_BYTES.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_PROMOTED.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_PROMOTE_WAIT_NS.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_DECLINED_BUDGET.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_DECLINED_BUSY.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_DECLINED_UNSUPPORTED.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_DECLINED_RESIDENT.store(0, Ordering::Relaxed);
    GLOBAL_PREFETCH_DECLINED_POOL_CAPACITY.store(0, Ordering::Relaxed);
    reset_key_trace();
    crate::pinned_pool::reset_pinned_pool_counters();
}

// ----- Per-key page-in trace (#837 item 3 characterisation) -----
//
// OFF by default. When `ONNX_GENAI_WEIGHT_PAGING_KEY_TRACE` is truthy, every
// weight lookup routed through the residency cache is attributed to its key so
// the bypassed population can be characterised by size **and read count per
// decode step** — the question that decides whether admitting bypassed tensors
// is worth anything. A tensor read exactly once per decode step (the structural
// case for a transformer weight, #864) gains no residency benefit from a reuse
// reservation, so read count is the discriminator. This is pure process-local
// accounting under a `Mutex`, taken only when the env is enabled, and never
// touches device state, so it does not perturb the counters it explains.

pub(super) fn key_trace_enabled() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| {
        matches!(
            std::env::var("ONNX_GENAI_WEIGHT_PAGING_KEY_TRACE")
                .ok()
                .as_deref()
                .map(|value| value.trim().to_ascii_lowercase()),
            Some(ref value) if matches!(value.as_str(), "1" | "true" | "yes" | "on")
        )
    })
}

pub(super) fn key_trace_map() -> &'static Mutex<HashMap<u64, WeightKeyTrace>> {
    static MAP: OnceLock<Mutex<HashMap<u64, WeightKeyTrace>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

#[derive(Clone, Copy)]
pub(super) enum KeyTraceEvent {
    Hit,
    Retained,
    Bypass,
}

pub(super) fn record_key_trace(key: u64, len: u64, event: KeyTraceEvent) {
    if !key_trace_enabled() {
        return;
    }
    let mut map = key_trace_map().lock().unwrap_or_else(|e| e.into_inner());
    let row = map.entry(key).or_default();
    row.len = len;
    match event {
        KeyTraceEvent::Hit => row.hits = row.hits.saturating_add(1),
        KeyTraceEvent::Retained => row.retained_page_ins = row.retained_page_ins.saturating_add(1),
        KeyTraceEvent::Bypass => row.bypass_page_ins = row.bypass_page_ins.saturating_add(1),
    }
}

pub(super) fn reset_key_trace() {
    if key_trace_enabled() {
        key_trace_map()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

/// Snapshot the per-key weight-paging trace, sorted by the bytes each key
/// **re-streams** per window (`bypass_page_ins * len`) descending, so the head
/// of the list is the population that dominates the recoverable streaming gap
/// (#837 item 3). Empty unless `ONNX_GENAI_WEIGHT_PAGING_KEY_TRACE` is set.
#[must_use]
pub fn weight_paging_key_trace() -> Vec<(u64, WeightKeyTrace)> {
    let mut rows: Vec<(u64, WeightKeyTrace)> = key_trace_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(&key, &row)| (key, row))
        .collect();
    rows.sort_by_key(|(_, row)| std::cmp::Reverse(row.bypass_page_ins.saturating_mul(row.len)));
    rows
}

/// Environment gate for the whole-layer prefill double buffer (default-off).
/// When unset (or not a truthy value) [`CudaWeightResidency::prefill_double_buffer`]
/// declines with [`PrefillReject::Disabled`], so the shipped path is
/// byte-identical to today until this primitive is independently measured and
/// wired into a lifecycle.
pub const PREFILL_DOUBLE_BUFFER_ENV: &str = "ONNX_GENAI_PREFILL_DOUBLE_BUFFER";

/// Whether the prefill double buffer is enabled via [`PREFILL_DOUBLE_BUFFER_ENV`].
/// Only `1`/`true`/`yes`/`on` (case-insensitive) enable it; every other value,
/// and an unset variable, keep it off.
pub fn prefill_double_buffer_enabled() -> bool {
    std::env::var(PREFILL_DOUBLE_BUFFER_ENV).is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// FNV-1a hash of a byte slice, used only by the #945 granule-checksum probe.
pub(super) fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Compare a fresh per-granule hash of a pinned page against its admission
/// snapshot and report the first divergence (#945 experiments 2/3). Emits one
/// line per step so a run's whole trace is legible: `MATCH` while the retained
/// device copy still equals what was filled on admission, `CHANGED` with the
/// first differing granule (and its byte offset within the tensor) once it does
/// not. Reporting the divergence *step* is meaningful here — the snapshot is the
/// admission content, so a change is where the device bytes actually diverged,
/// not a deferred detection of an earlier fault.
pub(super) fn report_pin_granule_diff(key: u64, step: u64, baseline: &[u64], current: &[u64]) {
    if baseline == current {
        eprintln!(
            "weight_pin_checksum[#945]: key={key} step={step} MATCH granules={}",
            baseline.len()
        );
        return;
    }
    let mut first_changed: Option<usize> = None;
    let mut changed = 0usize;
    for (index, (want, got)) in baseline.iter().zip(current.iter()).enumerate() {
        if want != got {
            first_changed.get_or_insert(index);
            changed += 1;
        }
    }
    let first = first_changed.unwrap_or(0);
    eprintln!(
        "weight_pin_checksum[#945]: key={key} step={step} CHANGED first_granule={first} \
         byte_offset={} changed_granules={} of {} (len_delta={})",
        first * PIN_PROBE_GRANULE_BYTES,
        changed,
        baseline.len(),
        current.len() as isize - baseline.len() as isize,
    );
}

/// Distinct weight keys currently held in the static pin set (a live gauge).
pub(super) static GLOBAL_PINNED_KEYS: AtomicU64 = AtomicU64::new(0);
/// Distinct weight bytes held in the static pin set (a live gauge).
pub(super) static GLOBAL_PINNED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Distinct keys and bytes in the static hot-set pin (#837 item 3). Both zero on
/// the shipped path.
#[must_use]
pub fn pinned_hot_set() -> (u64, u64) {
    (
        GLOBAL_PINNED_KEYS.load(Ordering::Relaxed),
        GLOBAL_PINNED_BYTES.load(Ordering::Relaxed),
    )
}

/// A snapshot of [`CudaWeightResidency`] activity for observability / tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaResidencyStats {
    /// Configured budget in bytes.
    ///
    /// With production VMM pooling, admission uses incremental physical bytes
    /// and the shared governor's headroom. Without VMM, the allocator cannot
    /// truthfully report physical ownership, so this retains content-byte
    /// semantics.
    pub budget_bytes: u64,
    /// Bytes currently resident across all cached pages.
    pub resident_bytes: u64,
    /// High-water mark of `resident_bytes`.
    pub peak_resident_bytes: u64,
    /// Number of pages currently resident.
    pub pages_resident: u64,
    /// H2D page-ins performed (cache misses that allocated + copied a page).
    pub page_ins: u64,
    /// Cache hits that reused an already-resident page (no H2D copy).
    pub hits: u64,
    /// LRU evictions that freed a page's VRAM.
    pub evictions: u64,
    /// Authority-owned physical bytes for the shared VMM pool.
    ///
    /// This is distinct from `resident_bytes`: content can share a granule,
    /// and an unmapped retained handle remains physically owned.
    pub physical_owned_bytes: u64,
    /// Physical granules currently mapped and attributed to this weight zone.
    pub mapped_physical_bytes: u64,
    /// Admission passes that stopped because eviction made no physical or
    /// reusable-pool progress.
    pub admission_no_progress: u64,
    /// This residency's own ahead-of-need `BlockQuantizedMoE` prefetch
    /// attempts that were issued (H2D copy enqueued on the copy stream),
    /// whether or not they were later promoted. Scoped to this instance, so
    /// unlike `global_offload_stats()` it is safe to assert exactly even when
    /// other tests run in parallel in the same process.
    pub prefetch_issued: u64,
    /// Bytes across every `prefetch_issued` attempt.
    pub prefetch_issued_bytes: u64,
    /// Pending prefetches this instance promoted into the resident set (each
    /// promotion also counts toward `page_ins`, via the same [`Self::admit`]
    /// path an on-demand page-in uses).
    pub prefetch_promoted: u64,
    /// Total host time spent in `resolve_prefetch_fence` across every
    /// promotion on this instance: near-zero means the transfer was fully
    /// hidden behind intervening compute.
    pub prefetch_promote_wait_ns: u64,
    /// Prefetch attempts this instance declined because admitting the bytes
    /// would require evicting a resident page.
    pub prefetch_declined_budget: u64,
    /// Prefetch attempts this instance declined because the single pending
    /// slot already held a different (or the same) in-flight key.
    pub prefetch_declined_busy: u64,
    /// Prefetch attempts this instance declined because VMM stable-VA
    /// admission or the zero-copy hybrid is installed.
    pub prefetch_declined_unsupported: u64,
    /// Prefetch attempts this instance declined because the requested key was
    /// already resident.
    pub prefetch_declined_resident: u64,
    /// Prefetch attempts this instance declined because the shared pinned
    /// staging pool cannot retain two concurrently-live buffers of this
    /// boundary's byte size.
    pub prefetch_declined_pool_capacity: u64,
    /// This instance's [`PinnedStagingPool::alloc_calls`] (real
    /// `cuMemHostAlloc` page-locks), scoped to this residency so tests can
    /// assert exact counts under parallel execution the same way
    /// `prefetch_issued`/etc. do -- the process-global
    /// `crate::pinned_pool::global_pinned_alloc_calls()` is shared across
    /// every residency in the binary.
    pub pinned_pool_alloc_calls: u64,
    /// This instance's [`PinnedStagingPool::reuses`].
    pub pinned_pool_reuses: u64,
}
