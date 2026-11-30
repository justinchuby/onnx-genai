//! Actual GlobalAlloc requested-payload peaks for this pinned implementation.
//! This is neither a resident-set measurement nor a substitute for the
//! all-input source derivation of the compiler/VM capacity bound.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    ptr,
    sync::atomic::AtomicUsize,
};
thread_local! {static MEASURING:Cell<bool>=const{Cell::new(false)};}
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
struct ObservedSystem;
#[repr(C)]
struct Header {
    bytes: usize,
    measured: bool,
    record: usize,
}
// Fixed diagnostic storage never allocates through the observed allocator.
// Keep the zero-retained and exact payload bounds unchanged; traces explain a
// failure rather than priming caches or exempting unexamined live objects.
const RECORDS: usize = 256;
const FRAMES: usize = 24;
struct LiveRecord {
    pointer: AtomicUsize,
    bytes: AtomicUsize,
    count: AtomicUsize,
    frames: [AtomicUsize; FRAMES],
}
impl LiveRecord {
    const fn new() -> Self {
        Self {
            pointer: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            frames: [const { AtomicUsize::new(0) }; FRAMES],
        }
    }
}
static ALLOCATIONS: [LiveRecord; RECORDS] = [const { LiveRecord::new() }; RECORDS];
static MISSED: AtomicUsize = AtomicUsize::new(0);
#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
unsafe extern "C" {
    fn backtrace(buffer: *mut *mut std::ffi::c_void, size: std::ffi::c_int) -> std::ffi::c_int;
    fn backtrace_symbols_fd(
        buffer: *const *mut std::ffi::c_void,
        size: std::ffi::c_int,
        fd: std::ffi::c_int,
    );
}
fn record_allocation(pointer: *mut u8, bytes: usize) -> usize {
    for (index, record) in ALLOCATIONS.iter().enumerate() {
        if record
            .pointer
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            continue;
        }
        record.bytes.store(bytes, Ordering::SeqCst);
        #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
        let count = {
            let mut frames = [ptr::null_mut(); FRAMES];
            let count = unsafe { backtrace(frames.as_mut_ptr(), FRAMES as std::ffi::c_int) }.max(0)
                as usize;
            for (stored, frame) in record.frames.iter().zip(frames) {
                stored.store(frame as usize, Ordering::SeqCst);
            }
            count
        };
        #[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
        let count = 0;
        record.count.store(count, Ordering::SeqCst);
        record.pointer.store(pointer as usize, Ordering::SeqCst);
        return index;
    }
    MISSED.fetch_add(1, Ordering::SeqCst);
    usize::MAX
}
fn live_records() -> [(usize, usize); RECORDS] {
    std::array::from_fn(|index| {
        let record = &ALLOCATIONS[index];
        let pointer = record.pointer.load(Ordering::SeqCst);
        if pointer > 1 {
            (pointer, record.bytes.load(Ordering::SeqCst))
        } else {
            (0, 0)
        }
    })
}
fn explain_retained_allocations() {
    for record in &ALLOCATIONS {
        let pointer = record.pointer.load(Ordering::SeqCst);
        if pointer <= 1 {
            continue;
        }
        eprintln!(
            "observed retained requested-payload allocation: pointer={:#x} bytes={}",
            pointer,
            record.bytes.load(Ordering::SeqCst)
        );
        let count = record.count.load(Ordering::SeqCst);
        let frames: [*mut std::ffi::c_void; FRAMES] = std::array::from_fn(|index| {
            record.frames[index].load(Ordering::SeqCst) as *mut std::ffi::c_void
        });
        eprintln!("raw retained allocation frames: {:?}", &frames[..count]);
        #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
        unsafe {
            backtrace_symbols_fd(frames.as_ptr(), count as std::ffi::c_int, 2)
        };
    }
}
fn envelope(layout: Layout) -> Option<(Layout, usize)> {
    let align = layout.align().max(std::mem::align_of::<Header>());
    let offset = std::mem::size_of::<Header>().checked_add(align - 1)? & !(align - 1);
    let total = Layout::from_size_align(offset.checked_add(layout.size())?, align).ok()?;
    Some((total, offset))
}
unsafe impl GlobalAlloc for ObservedSystem {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((total, offset)) = envelope(layout) else {
            return ptr::null_mut();
        };
        let base = unsafe { System.alloc(total) };
        if base.is_null() {
            return base;
        }
        let output = unsafe { base.add(offset) };
        let measured = MEASURING.try_with(Cell::get).unwrap_or(false);
        unsafe {
            output
                .sub(std::mem::size_of::<Header>())
                .cast::<Header>()
                .write(Header {
                    bytes: layout.size(),
                    measured,
                    record: if measured {
                        record_allocation(output, layout.size())
                    } else {
                        usize::MAX
                    },
                })
        };
        if measured {
            let live = LIVE.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK.fetch_max(live, Ordering::SeqCst);
        }
        output
    }
    unsafe fn dealloc(&self, output: *mut u8, layout: Layout) {
        let header = unsafe {
            output
                .sub(std::mem::size_of::<Header>())
                .cast::<Header>()
                .read()
        };
        if header.measured {
            LIVE.fetch_sub(header.bytes, Ordering::SeqCst);
            if header.record != usize::MAX {
                ALLOCATIONS[header.record]
                    .pointer
                    .store(0, Ordering::SeqCst);
            }
        }
        let (total, offset) = envelope(layout).unwrap();
        unsafe { System.dealloc(output.sub(offset), total) };
    }
    unsafe fn realloc(&self, old: *mut u8, old_layout: Layout, new_size: usize) -> *mut u8 {
        let Ok(layout) = Layout::from_size_align(new_size, old_layout.align()) else {
            return ptr::null_mut();
        };
        let new = unsafe { self.alloc(layout) };
        if !new.is_null() {
            unsafe {
                ptr::copy_nonoverlapping(old, new, old_layout.size().min(new_size));
                self.dealloc(old, old_layout);
            }
        }
        new
    }
}
#[global_allocator]
static ALLOCATOR: ObservedSystem = ObservedSystem;
struct Measuring;
impl Measuring {
    fn enter() -> Self {
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        PEAK.store(0, Ordering::SeqCst);
        MEASURING.with(|enabled| assert!(!enabled.replace(true)));
        Self
    }
}
impl Drop for Measuring {
    fn drop(&mut self) {
        MEASURING.with(|enabled| enabled.set(false));
    }
}

use fancy_regex::{
    budget::{AllocationAuthority, AllocationLease, BudgetError, ExecutionBudget},
    Error, Regex,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
#[derive(Default)]
struct Authority {
    live: Arc<AtomicU64>,
    peak: Arc<AtomicU64>,
    count: Arc<AtomicU64>,
    peak_count: Arc<AtomicU64>,
    refuse: AtomicBool,
}
struct Lease {
    live: Arc<AtomicU64>,
    count: Arc<AtomicU64>,
    bytes: u64,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::SeqCst);
        self.count.fetch_sub(1, Ordering::SeqCst);
    }
}
impl AllocationLease for Lease {
    fn shrink_to(&mut self, retained: u64) {
        let retained = retained.min(self.bytes);
        self.live.fetch_sub(self.bytes - retained, Ordering::SeqCst);
        self.bytes = retained;
    }
}
impl AllocationAuthority for Authority {
    fn reserve(&self, bytes: u64) -> fancy_regex::Result<Box<dyn AllocationLease>> {
        if self.refuse.load(Ordering::SeqCst) {
            return Err(Error::Budget(BudgetError::AdmissionRejected(Arc::new(
                std::io::Error::other("test owner capacity explicitly exhausted"),
            ))));
        }
        let live = self.live.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.peak.fetch_max(live, Ordering::SeqCst);
        let count = self.count.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_count.fetch_max(count, Ordering::SeqCst);
        Ok(Box::new(Lease {
            live: self.live.clone(),
            count: self.count.clone(),
            bytes,
        }))
    }
}
fn budget(authority: Arc<Authority>) -> Arc<ExecutionBudget> {
    ExecutionBudget::owned(
        1_000_000_000_000,
        1 << 30,
        1 << 20,
        Arc::new(|| false),
        authority,
    )
}
fn compile(pattern: &str) -> Regex {
    // Compilation physical peak is a separately open boundary; these tests
    // prove mutable execution/capture backing, not an inferred compiler peak.
    let owner = budget(Arc::new(Authority::default()));
    let _guard = owner.enter();
    Regex::new(pattern).unwrap()
}

#[test]
fn actual_allocator_peaks_fit_typed_pike_and_vm_payload_plus_live_owner_metadata() {
    for (pattern, text) in [
        (r"(a+)", "aaaaaaaa"),
        (r"(a+)\1", "aaaaaaaa"),
        (r"^(?=(a+))\1$", "aaaaaaaa"),
        (r"^(?>a|ab)+b$", "aaab"),
        (r"(?<=(a+))b", "aaabaaa"),
        (r"(?<=猫+)a", "猫猫a"),
        (r"(?i:(é+)\1)", "ééÉÉ"),
    ] {
        let re = compile(pattern);
        let authority = Arc::new(Authority::default());
        let owner = budget(authority.clone());
        let binding = owner.enter();
        let mut all_matched = true;
        let control_payload;
        let control_records;
        let retained_records;
        {
            let _measuring = Measuring::enter();
            // Observe only the newly created control object first. This does
            // not execute/prime any matcher, compiler, cache or capture path.
            // On macOS stdMutex lazily owns a pthread backing allocation; its
            // actual lifetime is the still-live budget, not a search result.
            let empty = owner.snapshot();
            assert_eq!(
                (
                    empty.vm_steps,
                    empty.charged_work,
                    empty.admitted_allocation_bytes,
                    empty.delegated_calls,
                    empty.live_owners
                ),
                (0, 0, 0, 0, 0)
            );
            assert_eq!(authority.live.load(Ordering::SeqCst), 0);
            control_payload = LIVE.load(Ordering::SeqCst);
            control_records = live_records();
            for _ in 0..64 {
                let captures = re.captures(text).unwrap();
                all_matched &= captures.is_some();
                drop(captures);
            }
            retained_records = live_records();
        }
        drop(binding);
        let observed = PEAK.load(Ordering::SeqCst);
        let snapshot = owner.snapshot();
        let metadata =
            authority.peak_count.load(Ordering::SeqCst) as usize * std::mem::size_of::<Lease>();
        assert!(
            all_matched,
            "independent positive fixture did not match {:?}",
            pattern
        );
        assert!(
            observed > 0,
            "allocator observer did not see actual matcher backing"
        );
        assert!(observed <= control_payload + snapshot.peak_reserved_live_bytes as usize + metadata,
            "actual requested heap payload {observed} exceeds independently observed control {control_payload} + typed backing {} + concrete live Box<Lease> metadata {metadata} for {pattern:?}",snapshot.peak_reserved_live_bytes);
        if retained_records != control_records {
            explain_retained_allocations();
        }
        assert_eq!(retained_records,control_records,"no matcher/capture/cache allocation may outlive its operation; only the pre-observed control object remains for {pattern:?}");
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(snapshot.live_owners, 0);
        // Include the entire control-object lifetime. No warmed cache, ignored
        // residue or platform-specific hardcoded64byte subtraction can pass.
        drop(owner);
        if LIVE.load(Ordering::SeqCst) != 0 {
            explain_retained_allocations();
        }
        assert_eq!(
            MISSED.load(Ordering::SeqCst),
            0,
            "fixed diagnostic allocation table overflowed; increase explicit diagnostic slots"
        );
        assert_eq!(
            LIVE.load(Ordering::SeqCst),
            0,
            "actual allocations retained after captures AND request budget dropped: {pattern:?}"
        );
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(snapshot.live_owners, 0);
        eprintln!("allocator_case pattern={pattern:?} operations=64 actual_requested_peak={observed} control_payload={control_payload} opaque_capacity_peak={} concrete_lease_metadata={metadata} actual_live_after_budget_drop=0",snapshot.peak_reserved_live_bytes);
    }
}
