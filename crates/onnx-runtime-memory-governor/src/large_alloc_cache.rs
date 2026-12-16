//! A recycling front-end for *large* host allocations.
//!
//! # The specific thing this fixes
//!
//! [`HostAllocator`] is a thin wrapper over `std::alloc`, and its doc comment
//! records a real earlier result: an arena layered over the system allocator was
//! *slower* than the system allocator. That result stands for small
//! allocations. glibc serves those from per-thread caches, so a pool on top adds
//! a lock without removing one.
//!
//! Large allocations are a different mechanism. Above `M_MMAP_THRESHOLD`
//! `malloc` calls `mmap` and `free` calls `munmap`. A fresh mapping is
//! *demand-zeroed by the kernel*: the first write to each page traps, and the
//! kernel zeroes a page — or, under transparent huge pages, two megabytes —
//! before the store can retire. That cost is proportional to the buffer, it is
//! paid again on every run, and no amount of work inside a kernel removes it.
//!
//! # Why the floor is not simply the mmap threshold
//!
//! An earlier revision of this module set the floor just above glibc's *initial*
//! `M_MMAP_THRESHOLD` of 128 KiB, reasoning that everything above it is mmapped
//! and therefore worth recycling. That reasoning is incomplete, and measurement
//! showed it costs a lock for no gain across most of the band it opened.
//!
//! glibc's threshold is **dynamic, and it adapts in exactly the situation this
//! cache targets**. In `_int_free`, when an mmapped chunk is released, glibc
//! sets `mmap_threshold = chunksize(p)` provided that size is at or below
//! `DEFAULT_MMAP_THRESHOLD_MAX` (32 MiB on 64-bit). So a buffer that is taken
//! and released at a stable size — a decode loop's activations, precisely this
//! cache's motivating workload — is mmapped *once*; from the second cycle
//! onward glibc serves it from an arena it already faulted in, and this cache
//! can only add a mutex on top of that.
//!
//! Above `DEFAULT_MMAP_THRESHOLD_MAX` the adaptation stops: the threshold is
//! never raised past 32 MiB, so a 180 MB output really is `mmap`'d, faulted page
//! by page and `munmap`'d on every single run, forever. That is the band where
//! recycling is decisive, and measurement puts the transition exactly there —
//! see `benches/large_alloc_cache.rs`, which finds ~8 ns per 4 KiB page below
//! the cliff (a plain store into resident memory) against ~200 ns per page above
//! it (a trap into the kernel plus a page zeroed).
//!
//! That reasoning is glibc's, though, and this crate also builds for musl,
//! Windows and macOS, whose allocators draw the line elsewhere and do not
//! document a stable equivalent. So the floor is **calibrated when first needed by
//! measuring this exact effect** rather than hardcoding any one allocator's
//! constant, with a documented per-platform fallback if the measurement is
//! inconclusive and an environment override that beats both.
//!
//! The native CPU EP hits this on every inference. Graph outputs are handed to
//! the caller by *moving* the produced buffer out of the executor
//! (`try_move_host_output`), which is zero-copy but forfeits that value's
//! cross-run buffer reuse, so the next run allocates the output afresh. A
//! 180 MB softmax output is therefore mmap'd, faulted in page by page, and
//! munmap'd — every single run. ONNX Runtime does not pay this, because its CPU
//! allocator hands back memory it already owns.
//!
//! # What this does
//!
//! On `release`, a block whose size is in the cached band is pushed onto a
//! free list keyed by its **exact** `(bytes, align)` pair instead of being
//! returned to the system. On `allocate`, an exact match is popped and handed
//! back. Anything outside the band is delegated to the inner allocator
//! untouched, so the small-allocation path this crate already measured as
//! optimal is not changed at all.
//!
//! # Why exact-match rather than size classes
//!
//! A size-class pool answers a request for `n` bytes with a block of `m >= n`,
//! which means the block's true `Layout` no longer matches the caller's view of
//! it. Every subsequent size-carrying operation — most importantly the final
//! `dealloc`, which in Rust *must* be given the originating layout — then has to
//! carry the physical size separately from the requested one. Exact match keeps
//! `(bytes, align)` an invariant of the block for its whole life, so a cached
//! block is indistinguishable from a fresh one and the eventual real free uses
//! the same layout the real allocation used.
//!
//! It also costs nothing here. Decode is a loop over a small set of stable
//! shapes; the second iteration asks for exactly what the first one released.
//!
//! # Safety argument
//!
//! [`DeviceAllocator`] requires that "a region becomes reusable only once its
//! matching `release` has been called". A block enters this cache *from*
//! `release`, i.e. at the moment its sole owner relinquished it, and leaves
//! the cache into exactly one `allocate`, under a lock. So a cached block is
//! never live twice, which is the property the trait asks for, and recycling is
//! compliant rather than an exception to the contract.
//!
//! Two consequences worth stating plainly:
//!
//! * **Recycled memory is not zeroed.** Neither is `std::alloc::alloc`'s, so the
//!   contract is unchanged — but a fresh `mmap` *happens* to be zero, and a
//!   kernel that only partially writes its output would have been silently
//!   masked by that accident. Under `debug_assertions` every recycled block is
//!   poisoned with `0xA5` on the way out, so such a kernel fails loudly in tests
//!   rather than passing on an accident. Recycling within a single value's
//!   buffer is already how the executor reuses intermediates, so this does not
//!   introduce a new contract, only a new way to notice a violation of it.
//! * **Cached bytes are retained, not leaked.** They are live process memory
//!   under a hard cap; the cap is enforced *before* insertion, and anything that
//!   does not fit is freed immediately through the inner allocator.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, HostAllocator, MemoryError};

/// Fallback floor, used when calibration is disabled or inconclusive.
///
/// This is the point above which a released block stops being recycled *by the
/// system allocator* and starts costing a fresh kernel mapping on every cycle.
/// It is a property of the platform's allocator, not of this crate, and the
/// three platforms this ships on draw it in three different places:
///
/// * **glibc** — `_int_free` raises `mmap_threshold` to the size of any freed
///   mmapped chunk up to `DEFAULT_MMAP_THRESHOLD_MAX`, which glibc defines as
///   `4 * 1024 * 1024 * sizeof(long)` = **32 MiB** on 64-bit (512 KiB on 32-bit,
///   where `sizeof(long)` is 4). Stably-sized
///   blocks below that are arena-served from their second cycle on; blocks above
///   it are mmapped forever.
/// * **musl** — mallocng services anything larger than its largest size class
///   (`MMAP_THRESHOLD`, 128 KiB) directly with `mmap`, and has **no dynamic
///   adaptation at all**, so every large cycle is a real mapping. The floor is
///   correspondingly lower.
/// * **Windows / macOS** — the NT heap's `VirtualAlloc` path and macOS
///   magazine-malloc's "large" allocator both take over well below 32 MiB but
///   neither documents a stable, adapting threshold. 1 MiB is a conservative
///   choice: high enough to stay out of the small-allocation path this crate
///   already measured as best left alone, low enough not to miss a real cliff.
///
/// [`LargeAllocCache::default`] does not use this value directly — it
/// [calibrates](calibrate_floor_bytes) against the allocator actually linked in,
/// which is the only allocator-independent answer. This constant is what that
/// calibration falls back to.
pub const FALLBACK_FLOOR_BYTES: usize = if cfg!(target_os = "windows") {
    64 * 1024
} else if cfg!(target_env = "musl") {
    256 * 1024
} else if cfg!(target_os = "linux") {
    32 * 1024 * 1024
} else {
    1024 * 1024
};

/// Largest allocation this cache will retain.
///
/// A single multi-hundred-megabyte block held on a free list is memory the host
/// cannot use for anything else, and the run-to-run saving on one such block is
/// already captured by the cap on total retained bytes. 1 GiB is above every
/// per-tensor size in the decode and prefill shapes this targets.
pub const MAX_CACHED_BYTES: usize = 1024 * 1024 * 1024;

/// Ceiling on total retained bytes across all size classes, on a host with
/// enough memory for it to be irrelevant.
///
/// Sized to hold the working set of one decode loop (a few large activations and
/// the present-KV outputs) without turning the cache into a second heap. Tune
/// with `ONNX_GENAI_HOST_ALLOC_CACHE_BYTES`; `0` disables retention entirely.
///
/// This is a *cap*, not the budget: [`default_budget_bytes`] takes the smaller
/// of this and a fraction of the memory the process is actually allowed, because
/// on a 1 GiB container a flat 2 GiB budget is not a tuning parameter, it is an
/// OOM kill.
pub const DEFAULT_CACHE_BUDGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Fraction of the process's memory allowance this cache may retain.
///
/// Retained bytes are live process memory that no allocation can use, so the
/// cache must stay a minority tenant. An eighth leaves the model weights, the KV
/// cache and the activations the other seven.
const BUDGET_SHARE_DENOMINATOR: u64 = 8;

/// Number of independent shards.
///
/// One allocator serves every session on the device, so concurrent sessions are
/// the normal case. Sharding by size class keeps two sessions working on
/// different shapes off the same lock. A power of two so the index is a mask.
const SHARDS: usize = 8;

/// How much memory this process is actually allowed to use.
///
/// A container's limit is not the machine's RAM, and the machine's RAM is what
/// every naive reading of "how much can I hold" returns. Under cgroup v2 the
/// limit lives in `memory.max` (literally `"max"` when unlimited); cgroup v1 put
/// it in `memory.limit_in_bytes` with a sentinel near `u64::MAX`. Both are read
/// here, most-specific first, and the machine's total is the floor of last
/// resort.
///
/// Returns `None` when nothing could be established, which on a non-Linux target
/// is the normal answer — there the flat cap applies.
fn process_memory_allowance() -> Option<u64> {
    // Miri has no filesystem (isolation is on) and models no OS memory policy,
    // so probing for one is both impossible and meaningless there. The flat cap
    // applies instead; `resolve_cgroup_limit`'s own tests still run under Miri
    // because they are I/O-free by construction.
    #[cfg(miri)]
    {
        None
    }
    #[cfg(all(target_os = "linux", not(miri)))]
    {
        if let Some(limit) = cgroup_limit_bytes() {
            return Some(limit);
        }
        // MemAvailable is the kernel's own estimate of what can be handed out
        // without swapping, which is a better basis than MemTotal for deciding
        // how much to sit on. It describes the *machine*, so it is only correct
        // once no cgroup limit applies.
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        for key in ["MemAvailable:", "MemTotal:"] {
            if let Some(line) = meminfo.lines().find(|l| l.starts_with(key))
                && let Some(kb) = line
                    .split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<u64>().ok())
            {
                return Some(kb.saturating_mul(1024));
            }
        }
        None
    }
    #[cfg(all(not(target_os = "linux"), not(miri)))]
    {
        None
    }
}

/// The memory limit of the cgroup this process is actually in.
///
/// # Why this is not just reading `/sys/fs/cgroup/memory.max`
///
/// That path is the limit of the cgroup *at the mount root*, which is the
/// process's own cgroup only when the container runtime gave it a private
/// cgroup namespace. It is not the process's cgroup under a systemd slice with
/// `MemoryMax=`, nor in a container run with `cgroupns=host`, nor for anything
/// nested — and in all of those cases falling through to `/proc/meminfo` reports
/// the *host's* memory and hands the cache a budget the cgroup will never allow.
/// That is precisely the OOM this function exists to avoid.
///
/// So the process's cgroup path is read from `/proc/self/cgroup` and resolved
/// against the mount root. A leaf that reads `max` is not a limit but an
/// inheritance: v2 enforces the *minimum* limit along the path to the root, so
/// ancestors are walked and the smallest concrete value wins.
#[cfg(target_os = "linux")]
fn cgroup_limit_bytes() -> Option<u64> {
    let self_cgroup = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    resolve_cgroup_limit(&self_cgroup, |path| std::fs::read_to_string(path).ok())
}

/// The cgroup-walking policy, with the filesystem passed in.
///
/// Kept independent of real I/O so it can be tested against layouts this machine
/// does not have: a systemd slice with `MemoryMax=`, a `cgroupns=host`
/// container, a v1 hierarchy, and a nested tree whose limit lives on an
/// ancestor. Every one of those is a case where reading the mount root alone
/// gives the wrong answer, and none of them is reproducible here.
#[cfg(target_os = "linux")]
fn resolve_cgroup_limit(
    self_cgroup: &str,
    read: impl Fn(&std::path::Path) -> Option<String>,
) -> Option<u64> {
    const ROOT: &str = "/sys/fs/cgroup";

    /// cgroup v1 encodes "unlimited" as a huge page-aligned sentinel rather than
    /// a word, so implausible values are treated as absent.
    fn plausible(value: u64) -> Option<u64> {
        (value > 0 && value < (1 << 50)).then_some(value)
    }

    let limit_at = |dir: &std::path::Path| -> Option<u64> {
        ["memory.max", "memory.limit_in_bytes"]
            .iter()
            .filter_map(|file| {
                let raw = read(&dir.join(file))?;
                let trimmed = raw.trim();
                if trimmed == "max" {
                    return None;
                }
                plausible(trimmed.parse::<u64>().ok()?)
            })
            .min()
    };

    let mut smallest: Option<u64> = None;
    let mut note = |found: Option<u64>| {
        if let Some(limit) = found {
            smallest = Some(smallest.map_or(limit, |held: u64| held.min(limit)));
        }
    };

    for line in self_cgroup.lines() {
        // v2: `0::<path>`. v1: `<id>:<controllers>:<path>`, where only the entry
        // listing the memory controller is relevant.
        let mut fields = line.splitn(3, ':');
        let (Some(hierarchy), Some(controllers), Some(path)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let v2 = hierarchy == "0" && controllers.is_empty();
        if !v2 && !controllers.split(',').any(|c| c == "memory") {
            continue;
        }
        // v1 puts each controller under its own directory; v2 is unified.
        let base = if v2 {
            std::path::PathBuf::from(ROOT)
        } else {
            std::path::Path::new(ROOT).join("memory")
        };
        // Walk from the mount root down to the process's own cgroup. v2 enforces
        // the tightest limit anywhere on that path, and a leaf reading `max`
        // simply inherits its parent's, so every level is consulted and the
        // smallest concrete value wins.
        let mut current = base;
        note(limit_at(&current));
        for segment in path.split('/').filter(|s| !s.is_empty()) {
            current = current.join(segment);
            note(limit_at(&current));
        }
    }

    // The mount root itself, which is the whole answer when the runtime gave this
    // process a private cgroup namespace, and the fallback when
    // `/proc/self/cgroup` could not be read at all.
    note(limit_at(std::path::Path::new(ROOT)));
    note(limit_at(&std::path::Path::new(ROOT).join("memory")));
    smallest
}

/// The retention budget to use when the caller did not pick one.
///
/// `ONNX_GENAI_HOST_ALLOC_CACHE_BYTES` wins outright when set — including `0`,
/// which disables retention and is the control arm for A/B measurement.
/// Otherwise the budget is the smaller of [`DEFAULT_CACHE_BUDGET_BYTES`] and a
/// share (`BUDGET_SHARE_DENOMINATOR`) of what the process is allowed, so the
/// same binary is not a 2 GiB squatter inside a 1 GiB container.
pub fn default_budget_bytes() -> usize {
    if let Ok(raw) = std::env::var("ONNX_GENAI_HOST_ALLOC_CACHE_BYTES")
        && let Ok(explicit) = raw.trim().parse::<usize>()
    {
        return explicit;
    }
    budget_for_allowance(process_memory_allowance())
}

/// The budget policy, split out so it can be tested without a machine that has
/// the memory in question.
fn budget_for_allowance(allowance: Option<u64>) -> usize {
    let Some(allowance) = allowance else {
        return DEFAULT_CACHE_BUDGET_BYTES;
    };
    let share = allowance / BUDGET_SHARE_DENOMINATOR;
    let capped = share.min(DEFAULT_CACHE_BUDGET_BYTES as u64);
    // `usize::try_from` cannot fail on the 64-bit targets this runs on, but a
    // 32-bit build must saturate rather than wrap.
    usize::try_from(capped).unwrap_or(usize::MAX)
}

/// Per-cycle checked deadline for allocator calibration. A cycle already in
/// flight may complete after this deadline.
pub(crate) const PROBE_BUDGET: std::time::Duration = std::time::Duration::from_millis(50);

/// Lowest candidate measured by the probe. With the fallback this bounds every
/// possible calibrated floor, so smaller requests need no probe to be declined.
/// On Windows, NT's Low Fragmentation Heap handles <= 16 KiB while the backend
/// heap decommits segments at >= 64 KiB under multi-tensor forward-pass churn.
const CALIBRATION_START_BYTES: usize = if cfg!(target_os = "windows") {
    64 * 1024
} else {
    256 * 1024
};

/// Measure the size at which the system allocator stops recycling and starts
/// costing a fresh kernel mapping.
///
/// # What is being measured
///
/// One `alloc` → first-touch every page → `free` cycle, repeated. The
/// first-touch is the whole point: a fresh `mmap` is cheap to *obtain* and
/// expensive to *use*, because each page traps on its first store so the kernel
/// can zero it. Timing an allocation without touching it measures nothing.
///
/// A size that the allocator recycles internally is already resident, so the
/// touch is a plain store — single-digit nanoseconds per page. A size it
/// re-maps every cycle pays the trap — a couple of hundred nanoseconds per page.
/// The gap is more than an order of magnitude, which is why this can be decided
/// from a handful of samples on a noisy machine.
///
/// # Why calibrate rather than hardcode
///
/// [`FALLBACK_FLOOR_BYTES`] documents where glibc, musl, macOS and Windows each
/// draw this line, and they disagree by two orders of magnitude. A user may also
/// have `LD_PRELOAD`ed jemalloc or tcmalloc, set `MALLOC_MMAP_THRESHOLD_`, or
/// linked mimalloc — none of which this crate can see at compile time. Measuring
/// answers for the allocator actually present.
///
/// # Cost and failure
///
/// The ladder is geometric and bounded by [`PROBE_BUDGET`], checked between
/// cycles; automatic calibration runs once per process. If the ladder is
/// exhausted without a clear cliff — a plausible outcome on a heavily contended machine, or with an
/// allocator that recycles everything — the answer is [`FALLBACK_FLOOR_BYTES`],
/// which is never worse than the previous hardcoded behaviour.
/// Hard stop, so a pathological machine cannot make first use hang.
///
/// Checked between cycles rather than inside one, so the probe can exceed this
/// by whatever the cycle in flight costs. That matters more than it sounds: the
/// ladder's top rung touches 256 MiB, measured at ~20 ms on an idle Apple M
/// series machine, so the real ceiling is this budget plus the largest rung
/// reached — not this budget.
pub fn calibrate_floor_bytes() -> usize {
    /// Past this the cache is unconditionally worthwhile on every allocator
    /// examined, so there is nothing left to learn by probing further.
    const LADDER_END: usize = 256 * 1024 * 1024;
    /// Enough to see through scheduler noise, few enough to stay cheap. The
    /// signal is >10x, so the median of five is ample.
    const SAMPLES: usize = 5;
    /// A cycle costing at least this much per page is trapping into the kernel.
    /// Resident stores are ~10x under it and faults ~2x over it, so the decision
    /// does not sit near the boundary on any machine measured.
    const FAULTING_NS_PER_PAGE: f64 = 60.0;

    // Miri interprets every store, so touching a 256 MiB ladder rung page by
    // page would take minutes, and its modelled allocator has none of the
    // adaptive behaviour the probe exists to detect. Report the static floor.
    // On Windows, NT's backend heap handles allocations > 16 KiB (above LFH)
    // and decommits multi-64 KiB segments under multi-tensor working-set churn
    // (which a short single-size probe cannot reliably trigger), causing severe
    // demand-zero page-fault stalls during prefill; report the 64 KiB floor.
    if cfg!(miri) || cfg!(target_os = "windows") {
        return FALLBACK_FLOOR_BYTES;
    }

    let started = std::time::Instant::now();
    let mut size = CALIBRATION_START_BYTES;
    while size <= LADDER_END {
        if started.elapsed() > PROBE_BUDGET {
            return FALLBACK_FLOOR_BYTES;
        }
        // One untimed cycle first: it is this free that lets an adaptive
        // allocator raise its threshold, and measuring before it would report
        // every size as faulting.
        touch_cycle(size);
        let mut samples = [0f64; SAMPLES];
        for sample in &mut samples {
            let start = std::time::Instant::now();
            touch_cycle(size);
            *sample = start.elapsed().as_nanos() as f64;
            // Checked per sample, not per rung: one rung near the top of the
            // ladder touches 256 MiB six times, which on an allocator that stays
            // resident all the way up would otherwise overrun the budget before
            // the next rung's check could stop it.
            if started.elapsed() > PROBE_BUDGET {
                return FALLBACK_FLOOR_BYTES;
            }
        }
        samples.sort_by(|a, b| a.partial_cmp(b).expect("durations are never NaN"));
        let pages = (size / 4096).max(1) as f64;
        if samples[SAMPLES / 2] / pages >= FAULTING_NS_PER_PAGE {
            return size;
        }
        size *= 2;
    }
    FALLBACK_FLOOR_BYTES
}

/// One allocate → touch every page → free cycle through the global allocator.
fn touch_cycle(bytes: usize) {
    let layout = std::alloc::Layout::from_size_align(bytes, 64).expect("probe layout is valid");
    // SAFETY: `layout` has a non-zero size, and the block is written only within
    // `bytes` and freed exactly once with the layout it was taken with.
    unsafe {
        let ptr = std::alloc::alloc(layout);
        if ptr.is_null() {
            return;
        }
        let mut off = 0;
        while off < bytes {
            // Volatile so the loop cannot be optimised away: the fault it
            // provokes *is* the measurement.
            std::ptr::write_volatile(ptr.add(off), 0x5Au8);
            off += 4096;
        }
        std::alloc::dealloc(ptr, layout);
    }
}

fn shard_index(bytes: usize, align: usize) -> usize {
    // Mix the size class rather than the raw byte count: sizes in one decode
    // loop are often related by small factors, and the low bits of a byte count
    // are usually zero.
    // Use the same mixing width on 32-bit and 64-bit hosts.
    let class = (bytes as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(17)
        ^ align as u64;
    (class % SHARDS as u64) as usize
}

/// Cached free lists for one shard.
#[derive(Debug, Default)]
struct Shard {
    /// `(bytes, align) -> pointers`, all of exactly that layout.
    blocks: HashMap<(usize, usize), Vec<NonNull<u8>>>,
}

// SAFETY: the pointers are owned host allocations that no other handle aliases
// while they sit here (a block enters only from `release`, at which point its
// owner has relinquished it, and leaves into exactly one `allocate`). The
// `Mutex` serialises all access, so moving the shard between threads cannot
// produce two live handles to one block.
unsafe impl Send for Shard {}

/// Counters for tests and for the profiling documentation.
#[derive(Debug, Default)]
pub struct LargeAllocCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub retained: u64,
    pub rejected: u64,
    pub retained_bytes: u64,
}

/// A recycling front-end for the ordinary system Host allocator.
///
/// The calibrated pool owns ordinary Host blocks, whose exact-layout release
/// is infallible. It deliberately does not wrap arbitrary device/plugin
/// mechanisms: those can retain quarantined ownership after a failed release.
#[derive(Debug)]
pub struct LargeAllocCache {
    inner: HostAllocator,
    shards: [Mutex<Shard>; SHARDS],
    policy: HostRetentionPolicy,
    retained_bytes: AtomicU64,
    hits: AtomicU64,
    misses: AtomicU64,
    retained: AtomicU64,
    rejected: AtomicU64,
}

impl Default for LargeAllocCache {
    fn default() -> Self {
        Self::with_floor_source(default_budget_bytes(), floor_from_env())
    }
}

/// Capture an explicit retention floor now; leave automatic measurement pending.
///
/// `ONNX_GENAI_HOST_ALLOC_CACHE_FLOOR_BYTES` overrides the probe outright, for a
/// deployment whose allocator this crate guesses wrong or which wants the old
/// behaviour back verbatim.
fn floor_from_env() -> Option<usize> {
    if let Ok(raw) = std::env::var("ONNX_GENAI_HOST_ALLOC_CACHE_FLOOR_BYTES")
        && let Ok(explicit) = raw.trim().parse::<usize>()
    {
        return Some(explicit);
    }
    None
}

/// [`calibrate_floor_bytes`], measured once per process.
///
/// The answer is a property of the linked allocator, which cannot change while
/// the process runs. Cache construction defers this call until a request can
/// require a retention decision, or a caller explicitly resolves the floor.
/// The shared result still ensures at most one automatic probe per process.
pub fn calibrated_floor_bytes() -> usize {
    static FLOOR: OnceLock<usize> = OnceLock::new();
    *FLOOR.get_or_init(calibrate_floor_bytes)
}

/// Retention eligibility and a physical idle-byte ceiling, never a memory grant.
/// Shared by raw system-Host recycling and managed payload retention. Small or
/// disabled requests do not trigger calibration or enter a cache lock.
/// The public default/new policy uses the configured or conservative fallback
/// floor without running an unbudgeted allocator probe. Raw LargeAllocCache
/// retains its existing lazy-calibration constructors.
#[derive(Debug)]
pub struct HostRetentionPolicy {
    budget_bytes: usize,
    floor_bytes: OnceLock<usize>,
}
impl Default for HostRetentionPolicy {
    fn default() -> Self {
        Self::with_floor(
            default_budget_bytes(),
            floor_from_env().unwrap_or(FALLBACK_FLOOR_BYTES),
        )
    }
}
impl HostRetentionPolicy {
    pub fn new(budget_bytes: usize) -> Self {
        Self::with_floor(budget_bytes, FALLBACK_FLOOR_BYTES)
    }
    pub fn with_floor(budget_bytes: usize, floor_bytes: usize) -> Self {
        Self::with_floor_source(budget_bytes, Some(floor_bytes))
    }
    fn with_floor_source(budget_bytes: usize, floor: Option<usize>) -> Self {
        Self {
            budget_bytes,
            floor_bytes: floor.map_or_else(OnceLock::new, OnceLock::from),
        }
    }
    /// Whether a block of this layout is eligible for retention.
    ///
    /// Zero-sized requests are excluded because `allocate` rounds them up to one
    /// byte, so the layout the caller sees and the layout the block was taken
    /// with would disagree.
    pub(crate) fn eligible(&self, bytes: usize, align: usize) -> bool {
        self.budget_bytes > 0
            && bytes > 0
            && bytes <= MAX_CACHED_BYTES
            && align.is_power_of_two()
            && match self.floor_bytes() {
                Some(floor) => bytes >= floor,
                None => {
                    // Both the measured ladder and its fallback are at or
                    // above this bound. Explicit lower floors stay honored by
                    // the resolved arm above; no duplicate platform policy.
                    bytes >= CALIBRATION_START_BYTES.min(FALLBACK_FLOOR_BYTES)
                        && bytes >= self.resolve_floor_bytes()
                }
            }
    }

    /// Inspect the smallest retained size without performing calibration.
    /// `None` means automatic calibration has not yet been needed.
    pub fn floor_bytes(&self) -> Option<usize> {
        self.floor_bytes.get().copied()
    }

    /// Resolve the retention floor now. This explicitly permits the one-time
    /// allocator probe, even if this instance has retention disabled.
    pub fn resolve_floor_bytes(&self) -> usize {
        *self.floor_bytes.get_or_init(calibrated_floor_bytes)
    }

    /// The retention cap in force for this instance.
    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
}

impl LargeAllocCache {
    /// Construct with an explicit budget and a floor measured on first use.
    /// Disabled retention and requests below every possible floor need no probe.
    pub fn new(budget_bytes: usize) -> Self {
        Self::with_floor_source(budget_bytes, None)
    }

    /// Construct with both bounds given explicitly.
    ///
    /// Tests and benchmarks need a floor that does not depend on the machine
    /// they run on; a caller that has measured its own workload may know better
    /// than the probe.
    pub fn with_floor(budget_bytes: usize, floor_bytes: usize) -> Self {
        Self::with_floor_source(budget_bytes, Some(floor_bytes))
    }

    fn with_floor_source(budget_bytes: usize, floor: Option<usize>) -> Self {
        Self {
            inner: HostAllocator,
            shards: std::array::from_fn(|_| Mutex::new(Shard::default())),
            policy: HostRetentionPolicy::with_floor_source(budget_bytes, floor),
            retained_bytes: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            retained: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
        }
    }

    fn cacheable(&self, bytes: usize, align: usize) -> bool {
        self.policy.eligible(bytes, align)
    }
    /// Inspect the retention floor without triggering calibration.
    pub fn floor_bytes(&self) -> Option<usize> {
        self.policy.floor_bytes()
    }
    /// Explicitly resolve the process-shared allocator calibration.
    pub fn resolve_floor_bytes(&self) -> usize {
        self.policy.resolve_floor_bytes()
    }
    pub fn budget_bytes(&self) -> usize {
        self.policy.budget_bytes()
    }

    pub fn stats(&self) -> LargeAllocCacheStats {
        LargeAllocCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            retained: self.retained.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
            retained_bytes: self.retained_bytes.load(Ordering::Relaxed),
        }
    }

    /// Free every retained block through the inner allocator.
    pub fn drain(&self) {
        for shard in &self.shards {
            let mut guard = shard.lock().unwrap_or_else(|poison| poison.into_inner());
            for ((bytes, align), pointers) in guard.blocks.drain() {
                for ptr in pointers {
                    self.retained_bytes
                        .fetch_sub(bytes as u64, Ordering::Relaxed);
                    // SAFETY: `ptr` came from `self.inner.allocate(bytes, align)`
                    // and is keyed here by that exact layout. It is being removed
                    // from the cache under the shard lock, so no other handle to
                    // it exists.
                    assert!((unsafe { self.inner.release(ptr, bytes, align) }).is_complete());
                }
            }
        }
    }
}

impl Drop for LargeAllocCache {
    fn drop(&mut self) {
        self.drain();
    }
}

impl DeviceAllocator for LargeAllocCache {
    fn allocate(&self, bytes: usize, align: usize) -> Result<NonNull<u8>, MemoryError> {
        if self.cacheable(bytes, align) {
            let shard = &self.shards[shard_index(bytes, align)];
            let popped = {
                let mut guard = shard.lock().unwrap_or_else(|poison| poison.into_inner());
                guard
                    .blocks
                    .get_mut(&(bytes, align))
                    .and_then(|pointers| pointers.pop())
            };
            if let Some(ptr) = popped {
                self.retained_bytes
                    .fetch_sub(bytes as u64, Ordering::Relaxed);
                self.hits.fetch_add(1, Ordering::Relaxed);
                #[cfg(debug_assertions)]
                {
                    // A fresh `mmap` is zero; a recycled block is not. A kernel
                    // that only partially writes its output would be masked by
                    // that accident, so make the difference loud in tests.
                    // SAFETY: `ptr` is a unique, live allocation of `bytes`
                    // bytes just removed from the cache; no other handle exists.
                    unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0xA5, bytes) };
                }
                return Ok(ptr);
            }
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.allocate(bytes, align)
    }

    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
        if self.cacheable(bytes, align) {
            // Enforce the cap *before* inserting, so retained bytes can never
            // exceed the budget even transiently.
            let admitted = self
                .retained_bytes
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
                    let next = held.saturating_add(bytes as u64);
                    (next <= self.policy.budget_bytes() as u64).then_some(next)
                })
                .is_ok();
            if admitted {
                let shard = &self.shards[shard_index(bytes, align)];
                let mut guard = shard.lock().unwrap_or_else(|poison| poison.into_inner());
                guard.blocks.entry((bytes, align)).or_default().push(ptr);
                self.retained.fetch_add(1, Ordering::Relaxed);
                return onnx_runtime_memory_api::AllocationReleaseOutcome::complete(
                    onnx_runtime_memory_api::ReleaseAccounting::eager(bytes as u64),
                );
            }
            self.rejected.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: delegated to this method's contract — `ptr` came from
        // `allocate` with this exact layout, and this path did not retain it.
        unsafe { self.inner.release(ptr, bytes, align) }
    }

    unsafe fn release_backing(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
        // SAFETY: forward the exact unique allocation; bypass only this cache,
        // and require the inner mechanism to prove its stronger release too.
        unsafe { self.inner.release_backing(ptr, bytes, align) }
    }

    fn device(&self) -> DeviceKey {
        self.inner.device()
    }

    fn commits_on_demand(&self) -> bool {
        self.inner.commits_on_demand()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests pin the floor rather than calibrating: a test must assert the same
    /// thing on a developer laptop, in CI and under a preloaded allocator, and
    /// `calibrate_floor_bytes` deliberately answers differently on each.
    const TEST_FLOOR: usize = 256 * 1024;

    fn cache() -> LargeAllocCache {
        LargeAllocCache::with_floor(DEFAULT_CACHE_BUDGET_BYTES, TEST_FLOOR)
    }

    #[test]
    fn required_backing_release_bypasses_raw_cache_without_trimming_other_blocks() {
        let cache = cache();
        let bytes = TEST_FLOOR;
        let idle = cache.allocate(bytes, 64).unwrap();
        let failed = cache.allocate(bytes, 64).unwrap();
        // SAFETY: both exact unique allocations came from this cache.
        unsafe {
            assert!(cache.release(idle, bytes, 64).is_complete());
        }
        assert_eq!(cache.stats().retained_bytes, bytes as u64);
        // SAFETY: failed is still uniquely live with this exact layout.
        unsafe {
            assert!(cache.release_backing(failed, bytes, 64).is_complete());
        }
        assert_eq!(cache.stats().retained_bytes, bytes as u64);
        let reused = cache.allocate(bytes, 64).unwrap();
        assert_eq!(
            reused, idle,
            "physical rollback must not flush unrelated warm storage"
        );
        // SAFETY: reused was removed from idle and is uniquely live again.
        unsafe {
            assert!(cache.release_backing(reused, bytes, 64).is_complete());
        }
        assert_eq!(cache.stats().retained_bytes, 0);
    }

    #[test]
    fn automatic_floor_stays_pending_for_requests_outside_the_candidate_band() {
        let cache = LargeAllocCache::new(DEFAULT_CACHE_BUDGET_BYTES);
        assert!(
            cache.policy.floor_bytes.get().is_none(),
            "construction must defer the floor"
        );
        let bytes = CALIBRATION_START_BYTES.min(FALLBACK_FLOOR_BYTES) - 1;
        let ptr = cache.allocate(bytes, 64).unwrap();
        // SAFETY: the pointer came from this cache with this exact layout.
        unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        assert!(!cache.cacheable(0, 64));
        assert!(!cache.cacheable(MAX_CACHED_BYTES + 1, 64));
        assert!(!cache.cacheable(MAX_CACHED_BYTES, 3));
        assert!(
            cache.policy.floor_bytes.get().is_none(),
            "ineligible requests need no calibration"
        );
        assert_eq!(cache.stats().misses, 0);
        assert_eq!(cache.stats().retained_bytes, 0);

        // A candidate must resolve the real floor, not silently use the lower
        // bound as if it were the measured answer. No large allocation needed.
        assert!(cache.cacheable(MAX_CACHED_BYTES, 64));
        assert_eq!(
            cache.policy.floor_bytes.get().copied(),
            Some(calibrated_floor_bytes())
        );
        let floor = cache.floor_bytes().unwrap();
        assert!(cache.cacheable(floor, 64));
        assert!(!cache.cacheable(floor - 1, 64));
    }

    #[test]
    fn disabled_retention_leaves_the_floor_pending_through_allocation_and_release() {
        let cache = LargeAllocCache::new(0);
        for _ in 0..3 {
            let bytes = CALIBRATION_START_BYTES * 2;
            let ptr = cache.allocate(bytes, 64).unwrap();
            // SAFETY: this is the sole allocation handle, with its exact layout.
            unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        }
        assert!(cache.policy.floor_bytes.get().is_none());
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.stats().misses, 0);
        assert_eq!(cache.stats().retained, 0);
        assert_eq!(cache.stats().rejected, 0);
        assert_eq!(cache.stats().retained_bytes, 0);
        assert_eq!(
            cache.floor_bytes(),
            None,
            "inspection must not trigger calibration"
        );
    }

    #[test]
    fn explicit_resolution_uses_the_shared_calibration_even_when_retention_is_disabled() {
        let cache = LargeAllocCache::new(0);
        assert_eq!(cache.floor_bytes(), None);
        assert_eq!(cache.resolve_floor_bytes(), calibrated_floor_bytes());
        assert_eq!(cache.floor_bytes(), Some(calibrated_floor_bytes()));
    }

    #[test]
    fn explicit_floor_below_the_probe_ladder_preserves_recycling() {
        let bytes = 4096;
        let cache = LargeAllocCache::with_floor(bytes * 2, bytes);
        assert_eq!(cache.policy.floor_bytes.get().copied(), Some(bytes));
        let first = cache.allocate(bytes, 64).unwrap();
        // SAFETY: the pointer is live and uniquely owned, with this layout.
        unsafe { assert!((cache.release(first, bytes, 64)).is_complete()) };
        let second = cache.allocate(bytes, 64).unwrap();
        assert_eq!(first, second);
        assert_eq!(cache.stats().hits, 1);
        // SAFETY: allocation handed this pointer back with the same layout.
        unsafe { assert!((cache.release(second, bytes, 64)).is_complete()) };
        let zero_floor = LargeAllocCache::with_floor(bytes, 0);
        assert!(
            !zero_floor.cacheable(0, 64),
            "zero-sized layouts must never be retained"
        );
        assert!(
            zero_floor.cacheable(1, 64),
            "explicit floors stay authoritative"
        );
    }

    /// The point of the module: the second request for a layout that was just
    /// released must be served from the cache rather than the system.
    #[test]
    fn a_released_large_block_is_handed_back_to_the_next_matching_request() {
        let cache = cache();
        let bytes = TEST_FLOOR * 2;
        let first = cache.allocate(bytes, 64).unwrap();
        // SAFETY: `first` came from `allocate` with this layout.
        unsafe { assert!((cache.release(first, bytes, 64)).is_complete()) };
        let second = cache.allocate(bytes, 64).unwrap();
        assert_eq!(
            first, second,
            "the released block must be recycled, not re-taken from the system"
        );
        let stats = cache.stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1, "the first request necessarily missed");
        // SAFETY: as above.
        unsafe { assert!((cache.release(second, bytes, 64)).is_complete()) };
    }

    /// Exact match is the whole safety story: a block must never be served to a
    /// request whose layout differs, in either direction, because the final real
    /// free is performed with the requesting layout.
    #[test]
    fn a_cached_block_is_never_served_to_a_different_layout() {
        let cache = cache();
        let bytes = TEST_FLOOR * 4;
        let block = cache.allocate(bytes, 64).unwrap();
        // SAFETY: `block` came from `allocate` with this layout.
        unsafe { assert!((cache.release(block, bytes, 64)).is_complete()) };

        let smaller = cache.allocate(bytes - 4096, 64).unwrap();
        assert_ne!(smaller, block, "a smaller request must not take the block");
        let wider = cache.allocate(bytes, 128).unwrap();
        assert_ne!(
            wider, block,
            "a request with a different alignment must not take the block"
        );
        let exact = cache.allocate(bytes, 64).unwrap();
        assert_eq!(exact, block, "the exact layout must still find it");

        // SAFETY: each pointer is freed with the layout it was allocated with.
        unsafe {
            assert!((cache.release(smaller, bytes - 4096, 64)).is_complete());
            assert!((cache.release(wider, bytes, 128)).is_complete());
            assert!((cache.release(exact, bytes, 64)).is_complete());
        }
    }

    /// Small allocations must reach the system allocator untouched. This is the
    /// path an earlier arena made slower, and the reason the band has a floor.
    #[test]
    fn allocations_below_the_floor_are_never_retained() {
        let cache = cache();
        let bytes = TEST_FLOOR - 1;
        let ptr = cache.allocate(bytes, 64).unwrap();
        // SAFETY: `ptr` came from `allocate` with this layout.
        unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        let stats = cache.stats();
        assert_eq!(stats.retained, 0, "a sub-floor block must not be retained");
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0, "a sub-floor request must not be counted");
        assert_eq!(stats.retained_bytes, 0);
    }

    /// Above the ceiling the run-to-run saving is not worth pinning the host's
    /// memory, so those blocks go straight back.
    #[test]
    fn allocations_above_the_ceiling_are_never_retained() {
        let cache = LargeAllocCache::with_floor(DEFAULT_CACHE_BUDGET_BYTES, TEST_FLOOR);
        assert!(
            !cache.cacheable(MAX_CACHED_BYTES + 1, 64),
            "a block larger than the ceiling must be ineligible"
        );
        assert!(cache.cacheable(MAX_CACHED_BYTES, 64));
    }

    /// The cap must hold *before* insertion, not be repaired afterwards, or a
    /// burst of frees would spike retained memory past the budget.
    #[test]
    fn the_budget_is_never_exceeded_even_transiently() {
        let bytes = TEST_FLOOR;
        let budget = bytes * 2;
        let cache = LargeAllocCache::with_floor(budget, TEST_FLOOR);
        let blocks: Vec<_> = (0..4).map(|_| cache.allocate(bytes, 64).unwrap()).collect();
        for &ptr in &blocks {
            // SAFETY: each came from `allocate` with this layout.
            unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        }
        let stats = cache.stats();
        assert_eq!(stats.retained, 2, "only two blocks fit in the budget");
        assert_eq!(stats.rejected, 2, "the rest must be freed, not held");
        assert!(
            stats.retained_bytes <= budget as u64,
            "retained {} exceeds budget {budget}",
            stats.retained_bytes
        );
    }

    /// A zero budget must make the wrapper transparent, which is the control arm
    /// every A/B measurement in the benchmark doc relies on.
    #[test]
    fn a_zero_budget_disables_retention_entirely() {
        let cache = LargeAllocCache::with_floor(0, TEST_FLOOR);
        let bytes = TEST_FLOOR * 2;
        let first = cache.allocate(bytes, 64).unwrap();
        // SAFETY: `first` came from `allocate` with this layout.
        unsafe { assert!((cache.release(first, bytes, 64)).is_complete()) };
        let stats = cache.stats();
        assert_eq!(stats.retained, 0);
        assert_eq!(stats.retained_bytes, 0);
        let second = cache.allocate(bytes, 64).unwrap();
        // SAFETY: as above.
        unsafe {
            assert!((cache.release(second, bytes, 64)).is_complete());
        }
    }

    /// Two live allocations must never share a region — the trait's central
    /// promise, and the one a pooling bug breaks silently.
    #[test]
    fn concurrently_live_blocks_never_overlap() {
        let bytes = TEST_FLOOR;
        let cache = cache();
        let mut live = Vec::new();
        for _ in 0..64 {
            live.push(cache.allocate(bytes, 64).unwrap());
        }
        let mut seen: Vec<usize> = live.iter().map(|p| p.as_ptr() as usize).collect();
        seen.sort_unstable();
        let unique = {
            let mut copy = seen.clone();
            copy.dedup();
            copy.len()
        };
        assert_eq!(unique, live.len(), "two live blocks aliased");
        for window in seen.windows(2) {
            assert!(
                window[1] - window[0] >= bytes,
                "live blocks at {:#x} and {:#x} overlap for {bytes} bytes",
                window[0],
                window[1]
            );
        }
        // Release, re-take, and check the same property of the recycled set.
        for &ptr in &live {
            // SAFETY: each came from `allocate` with this layout.
            unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        }
        let again: Vec<_> = (0..64)
            .map(|_| cache.allocate(bytes, 64).unwrap())
            .collect();
        let mut addrs: Vec<usize> = again.iter().map(|p| p.as_ptr() as usize).collect();
        addrs.sort_unstable();
        addrs.dedup();
        assert_eq!(addrs.len(), again.len(), "recycling handed out an alias");
        for &ptr in &again {
            // SAFETY: as above.
            unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        }
    }

    /// Concurrent sessions are the normal case for one allocator, so hammer it
    /// from several threads and require that every block a thread holds is its
    /// own.
    #[test]
    fn concurrent_allocate_and_release_never_hands_out_a_live_block_twice() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let cache = Arc::new(cache());
        let failed = Arc::new(AtomicBool::new(false));
        let live = Arc::new(Mutex::new(std::collections::HashSet::<usize>::new()));
        let mut handles = Vec::new();
        for thread in 0..8u32 {
            let cache = Arc::clone(&cache);
            let failed = Arc::clone(&failed);
            let live = Arc::clone(&live);
            handles.push(std::thread::spawn(move || {
                // A few distinct layouts so shards and classes both get exercised.
                let bytes = TEST_FLOOR * (1 + (thread as usize % 3));
                for _ in 0..200 {
                    let ptr = cache.allocate(bytes, 64).unwrap();
                    let address = ptr.as_ptr() as usize;
                    if !live.lock().unwrap().insert(address) {
                        failed.store(true, Ordering::Relaxed);
                    }
                    // Touch the block so a genuine aliasing bug corrupts state
                    // rather than merely being recorded.
                    // SAFETY: `ptr` is a live, uniquely-owned allocation of
                    // `bytes` bytes.
                    unsafe { std::ptr::write_bytes(ptr.as_ptr(), thread as u8, bytes) };
                    live.lock().unwrap().remove(&address);
                    // SAFETY: `ptr` came from `allocate` with this layout and is
                    // no longer recorded as live.
                    unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
                }
            }));
        }
        for handle in handles {
            handle.join().unwrap();
        }
        assert!(
            !failed.load(Ordering::Relaxed),
            "a block was live in two threads at once"
        );
    }

    /// `drain` must return every retained block, so a caller that wants the
    /// memory back can have it and the cache's `Drop` does not leak.
    #[test]
    fn drain_releases_every_retained_block() {
        let cache = cache();
        let bytes = TEST_FLOOR;
        for _ in 0..4 {
            let ptr = cache.allocate(bytes, 64).unwrap();
            // SAFETY: came from `allocate` with this layout.
            unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        }
        assert!(cache.stats().retained_bytes > 0);
        cache.drain();
        assert_eq!(cache.stats().retained_bytes, 0);
    }

    /// The wrapper must not change what the device is; a caller uses this to
    /// decide whether a pointer may be dereferenced on the host.
    /// The budget is a promise about *process* memory, and retained bytes are
    /// the only part of it this module can count. This checks the promise
    /// against the kernel's own number instead: run a decode-shaped loop long
    /// enough that an unbounded cache would be obvious, and require that
    /// resident memory settles rather than climbing with the iteration count.
    ///
    /// # Why this re-executes itself
    ///
    /// RSS is a property of the *process*, and `cargo test` runs the whole
    /// module's tests concurrently in one process. Sampling `/proc/self/statm`
    /// around this loop therefore also samples every other test's allocations,
    /// which made a first version of this test pass alone and fail in the suite.
    /// The workload runs in a child process that does nothing else, so the
    /// number measured is attributable to this loop and the assertion means what
    /// it says.
    #[cfg(target_os = "linux")]
    #[test]
    fn resident_memory_stays_bounded_across_a_long_allocation_loop() {
        const WORKER_VAR: &str = "ONNX_GENAI_RSS_PROBE_WORKER";
        const BUDGET: usize = 8 * 1024 * 1024;

        if std::env::var(WORKER_VAR).is_ok() {
            rss_probe_worker(BUDGET);
            return;
        }

        let exe = std::env::current_exe().expect("the test binary knows its own path");
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "large_alloc_cache::tests::resident_memory_stays_bounded_across_a_long_allocation_loop",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(WORKER_VAR, "1")
            .output()
            .expect("the test binary can be re-executed");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "the isolated worker failed:\n{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );

        // `--nocapture` writes the worker's line into the middle of libtest's own
        // progress output, so the marker is searched for rather than anchored.
        const MARKER: &str = "rss-growth-bytes=";
        let at = stdout
            .find(MARKER)
            .unwrap_or_else(|| panic!("the worker reports its resident growth:\n{stdout}"));
        let growth: u64 = stdout[at + MARKER.len()..]
            .split(|c: char| !c.is_ascii_digit())
            .find(|token| !token.is_empty())
            .expect("the marker is followed by a number")
            .parse()
            .expect("the reported growth is a number");

        // The loop released roughly forty times more bytes than the budget
        // allows to be retained. A cache that grew with the iteration count
        // would be orders of magnitude over this; a bounded one grows by nothing
        // beyond the blocks it is entitled to hold.
        assert!(
            growth <= BUDGET as u64,
            "resident memory grew by {growth} bytes across the loop, over the \
             {BUDGET}-byte retention budget: the cache is not bounding itself"
        );
    }

    /// The body of the RSS test, run in a process of its own.
    ///
    /// # Why the blocks are held live together
    ///
    /// A first version of this worker allocated, touched and freed one block at
    /// a time. That never put more than one block per shape into the pool, so
    /// total retained bytes stayed far under the budget and the cap was never
    /// exercised — mutation-testing showed the test still passed with the
    /// admission check removed entirely, i.e. against an *unbounded* cache. It
    /// was a leak detector wearing a bound detector's name.
    ///
    /// Holding a whole generation live and releasing it at once is what actually
    /// loads the pool: one generation is 75 MiB against an 8 MiB budget, so each
    /// round offers far more bytes than the budget permits,
    /// so an uncapped cache would retain all of them and grow without limit,
    /// while a capped one admits what fits and frees the rest.
    #[cfg(target_os = "linux")]
    fn rss_probe_worker(budget: usize) {
        fn resident_bytes() -> u64 {
            let statm = std::fs::read_to_string("/proc/self/statm").expect("statm is readable");
            let pages: u64 = statm
                .split_whitespace()
                .nth(1)
                .expect("statm has a resident field")
                .parse()
                .expect("resident field is a number");
            pages * 4096
        }

        let cache = LargeAllocCache::with_floor(budget, TEST_FLOOR);

        // Distinct shapes so they occupy distinct free lists across shards, and
        // enough of them that one generation is several times the budget.
        let shapes: Vec<usize> = (1..=24).map(|n| TEST_FLOOR * n).collect();
        let per_generation: usize = shapes.iter().sum();
        assert!(
            per_generation > budget * 3,
            "a generation ({per_generation} bytes) must far exceed the budget \
             ({budget}) or the cap is never exercised"
        );

        let round = || {
            // Every block of the generation is live at once, so freeing them all
            // offers the pool more than it is allowed to keep.
            let mut live = Vec::with_capacity(shapes.len());
            for &bytes in &shapes {
                let ptr = cache.allocate(bytes, 64).expect("allocation succeeds");
                // SAFETY: `ptr` is live and uniquely owned for `bytes`.
                unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0x11, bytes) };
                live.push((ptr, bytes));
            }
            for (ptr, bytes) in live {
                // SAFETY: each `ptr` came from `allocate` with this layout and is
                // released exactly once.
                unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
            }
        };

        // Warm up so the steady-state working set is already resident when the
        // baseline is taken; otherwise ordinary first-touch growth reads as
        // leakage.
        for _ in 0..20 {
            round();
        }
        let settled = resident_bytes();
        for _ in 0..400 {
            round();
        }
        let after = resident_bytes();

        assert!(
            cache.stats().retained_bytes <= budget as u64,
            "retained bytes ({}) exceeded the budget ({budget})",
            cache.stats().retained_bytes
        );
        assert!(
            cache.stats().rejected > 0,
            "no block was ever refused admission, so the budget cap was never \
             exercised and this test cannot detect an unbounded cache"
        );
        println!("rss-growth-bytes={}", after.saturating_sub(settled));
    }

    /// A graph output handed to the caller outlives the run that produced it.
    /// While the caller holds it, that block must never be handed to anybody
    /// else — the cache may only ever recycle blocks it has been given back.
    #[test]
    fn a_block_retained_by_its_caller_is_never_recycled_underneath_it() {
        let cache = cache();
        let bytes = TEST_FLOOR * 2;

        // The caller keeps this one, exactly as a moved-out graph output is kept
        // past the end of `run`.
        let held = cache.allocate(bytes, 64).expect("allocation succeeds");
        // SAFETY: `held` is live and uniquely owned.
        unsafe { std::ptr::write_bytes(held.as_ptr(), 0x27, bytes) };

        // Many further runs churn the same shape through the cache.
        let mut seen = Vec::new();
        for _ in 0..64 {
            let ptr = cache.allocate(bytes, 64).expect("allocation succeeds");
            assert_ne!(
                ptr, held,
                "a block still owned by the caller was handed out again"
            );
            seen.push(ptr);
            // SAFETY: `ptr` is live and uniquely owned; it is released below.
            unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        }

        // The retained block's contents must be exactly as its owner left them.
        // SAFETY: `held` has been live and untouched by anyone else throughout.
        let contents = unsafe { std::slice::from_raw_parts(held.as_ptr(), bytes) };
        assert!(
            contents.iter().all(|&b| b == 0x27),
            "a caller-held block was written through while it was still owned"
        );

        // SAFETY: `held` came from `allocate` with this layout and is released
        // exactly once, here.
        unsafe { assert!((cache.release(held, bytes, 64)).is_complete()) };
    }

    /// Calibration must return something a cache can actually be built with, on
    /// whatever allocator the test host happens to link.
    #[test]
    fn calibration_returns_a_usable_floor() {
        let floor = calibrate_floor_bytes();
        assert!(
            floor >= CALIBRATION_START_BYTES,
            "a floor of {floor} bytes would put the cache into the small-allocation \
             path this crate measured as best left to the system allocator"
        );
        assert!(
            floor <= 256 * 1024 * 1024,
            "a floor of {floor} bytes would exclude the multi-hundred-megabyte \
             outputs this cache exists for"
        );
        assert!(
            floor.is_power_of_two(),
            "the ladder is geometric from 256 KiB"
        );
    }

    /// The first eligible retention decision can invoke the probe, so its
    /// one-time cost must remain bounded.
    ///
    /// Takes the **minimum** of several calibrations rather than timing one.
    /// Contention can only make a sample slower, never faster, so the minimum
    /// approximates the cost on an idle machine no matter what else the runner
    /// is doing — which is the number this test is actually about. Timing a
    /// single call measured the runner's mood: it failed on
    /// `Rust coverage (macOS arm64)` at 311 ms while asserting 250 ms, and a
    /// pass told you only that nothing else was scheduled that instant.
    ///
    /// The envelope is empirical, not derived. `calibrate_floor_bytes` measures
    /// ~30 ms idle on an Apple M series machine against its own 50 ms
    /// `PROBE_BUDGET`, and that budget is checked between cycles, so the ceiling
    /// is the budget plus the largest rung reached. A hosted runner is several
    /// times slower than a developer machine, which is how a single sample
    /// reached 311 ms without anything being wrong. With the minimum taken
    /// instead, a failure here means calibration itself got slower.
    #[test]
    fn calibration_has_bounded_first_use_cost() {
        const ROUNDS: usize = 5;
        let budget = PROBE_BUDGET * 5;

        let best = (0..ROUNDS)
            .map(|_| {
                let start = std::time::Instant::now();
                let _ = calibrate_floor_bytes();
                start.elapsed()
            })
            .min()
            .expect("ROUNDS is non-zero");

        assert!(
            best < budget,
            "calibration's cheapest of {ROUNDS} runs took {best:?}, over the {budget:?} \
             envelope; a slow runner cannot lower the minimum, so this is calibration \
             itself, not the machine"
        );
    }

    /// The budget must scale with what the process is actually allowed, because
    /// the failure mode of getting this wrong on a small container is an OOM
    /// kill rather than a slow run.
    #[test]
    fn the_budget_tracks_the_process_memory_allowance() {
        // A container far smaller than the flat default.
        assert_eq!(
            budget_for_allowance(Some(512 * 1024 * 1024)),
            64 * 1024 * 1024,
            "a 512 MiB container must not be handed a multi-gigabyte cache"
        );
        // A host large enough that the flat cap binds instead.
        assert_eq!(
            budget_for_allowance(Some(128 * 1024 * 1024 * 1024)),
            DEFAULT_CACHE_BUDGET_BYTES,
            "the flat cap must still bind on a large host"
        );
        // Exactly at the crossover.
        assert_eq!(
            budget_for_allowance(Some(
                DEFAULT_CACHE_BUDGET_BYTES as u64 * BUDGET_SHARE_DENOMINATOR
            )),
            DEFAULT_CACHE_BUDGET_BYTES
        );
        // Nothing could be established: fall back rather than guess low.
        assert_eq!(budget_for_allowance(None), DEFAULT_CACHE_BUDGET_BYTES);
    }

    /// The layouts where reading `/sys/fs/cgroup/memory.max` alone gives the
    /// wrong answer. None of these is reproducible on the machine this was
    /// written on, which is exactly why the resolver takes its filesystem as an
    /// argument.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_cgroup_limit_is_found_wherever_the_process_actually_sits() {
        fn fs(entries: &[(&str, &str)]) -> impl Fn(&std::path::Path) -> Option<String> {
            let owned: Vec<(String, String)> = entries
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            move |path| {
                let wanted = path.to_string_lossy();
                owned
                    .iter()
                    .find(|(k, _)| k.as_str() == wanted)
                    .map(|(_, v)| v.clone())
            }
        }

        // A systemd slice with `MemoryMax=`: the limit is on an ancestor, the
        // leaf inherits it, and the mount root has no `memory.max` at all. This
        // is the case the previous root-only implementation missed entirely.
        assert_eq!(
            resolve_cgroup_limit(
                "0::/user.slice/user-1002.slice/app.service\n",
                fs(&[
                    ("/sys/fs/cgroup/user.slice/memory.max", "max"),
                    (
                        "/sys/fs/cgroup/user.slice/user-1002.slice/memory.max",
                        "1073741824"
                    ),
                    (
                        "/sys/fs/cgroup/user.slice/user-1002.slice/app.service/memory.max",
                        "max"
                    ),
                ]),
            ),
            Some(1024 * 1024 * 1024),
            "a limit set on an ancestor slice must be found"
        );

        // Nested limits: v2 enforces the tightest one on the path, not the
        // nearest.
        assert_eq!(
            resolve_cgroup_limit(
                "0::/outer/inner\n",
                fs(&[
                    ("/sys/fs/cgroup/outer/memory.max", "536870912"),
                    ("/sys/fs/cgroup/outer/inner/memory.max", "4294967296"),
                ]),
            ),
            Some(512 * 1024 * 1024),
            "the smallest limit on the path must win, not the innermost"
        );

        // A private cgroup namespace, where the process's path is `/` and the
        // limit really is at the mount root.
        assert_eq!(
            resolve_cgroup_limit("0::/\n", fs(&[("/sys/fs/cgroup/memory.max", "268435456")]),),
            Some(256 * 1024 * 1024)
        );

        // cgroup v1: a separate hierarchy per controller, and only the entry
        // listing `memory` is relevant.
        assert_eq!(
            resolve_cgroup_limit(
                "8:memory:/docker/abc\n7:cpu,cpuacct:/docker/abc\n",
                fs(&[
                    (
                        "/sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes",
                        "134217728"
                    ),
                    (
                        "/sys/fs/cgroup/cpu,cpuacct/docker/abc/memory.limit_in_bytes",
                        "1024"
                    ),
                ]),
            ),
            Some(128 * 1024 * 1024),
            "the cpu hierarchy must not be mistaken for a memory limit"
        );

        // v1's "unlimited" sentinel is a huge page-aligned number rather than a
        // word, and must not be read as a real limit.
        assert_eq!(
            resolve_cgroup_limit(
                "8:memory:/\n",
                fs(&[(
                    "/sys/fs/cgroup/memory/memory.limit_in_bytes",
                    "9223372036854771712"
                )]),
            ),
            None
        );

        // Unlimited everywhere: fall through to the machine's own memory.
        assert_eq!(
            resolve_cgroup_limit(
                "0::/user.slice\n",
                fs(&[("/sys/fs/cgroup/user.slice/memory.max", "max")]),
            ),
            None
        );

        // `/proc/self/cgroup` unreadable: the mount root is still consulted.
        assert_eq!(
            resolve_cgroup_limit("", fs(&[("/sys/fs/cgroup/memory.max", "1048576")])),
            Some(1024 * 1024)
        );
    }

    /// A cgroup so small that an eighth of it is below one cached block. The
    /// budget must still be a number the cache can enforce, and enforcing it
    /// must mean retaining nothing rather than retaining one block anyway.
    #[test]
    fn a_tiny_allowance_disables_retention_rather_than_overshooting() {
        let budget = budget_for_allowance(Some(1024 * 1024));
        assert_eq!(budget, 128 * 1024);
        let cache = LargeAllocCache::with_floor(budget, TEST_FLOOR);
        let bytes = TEST_FLOOR;
        let ptr = cache.allocate(bytes, 64).expect("allocation succeeds");
        // SAFETY: `ptr` came from `allocate` with this layout.
        unsafe { assert!((cache.release(ptr, bytes, 64)).is_complete()) };
        assert_eq!(
            cache.stats().retained_bytes,
            0,
            "a block larger than the whole budget must not be retained"
        );
        assert_eq!(cache.stats().rejected, 1);
    }

    /// The floor is what decides whether a size is retained at all, so a caller
    /// that overrides it must actually get the band it asked for.
    #[test]
    fn the_configured_floor_decides_what_is_retained() {
        let high = LargeAllocCache::with_floor(DEFAULT_CACHE_BUDGET_BYTES, 1 << 20);
        assert_eq!(high.floor_bytes(), Some(1 << 20));
        let below = (1 << 20) - 4096;
        let ptr = high.allocate(below, 64).expect("allocation succeeds");
        // SAFETY: `ptr` came from `allocate` with this layout.
        unsafe { assert!((high.release(ptr, below, 64)).is_complete()) };
        assert_eq!(
            high.stats().retained,
            0,
            "a size below the configured floor must go straight to the system allocator"
        );

        let low = LargeAllocCache::with_floor(DEFAULT_CACHE_BUDGET_BYTES, 4096);
        let ptr = low.allocate(below, 64).expect("allocation succeeds");
        // SAFETY: `ptr` came from `allocate` with this layout.
        unsafe { assert!((low.release(ptr, below, 64)).is_complete()) };
        assert_eq!(
            low.stats().retained,
            1,
            "the same size must be retained once the floor is lowered under it"
        );
    }

    #[test]
    fn the_wrapper_reports_the_inner_device() {
        assert_eq!(cache().device(), HostAllocator.device());
    }
}
