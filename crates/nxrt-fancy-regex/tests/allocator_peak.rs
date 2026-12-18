//! Actual GlobalAlloc requested-payload peaks for this pinned implementation.
//! This is neither a resident-set measurement nor a substitute for the
//! local scratch guard or process RSS measurement.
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
// Traces diagnose excessive retained scratch without exact zero-cache policy.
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
        PEAK.store(LIVE.load(Ordering::SeqCst), Ordering::SeqCst);
        MEASURING.with(|enabled| assert!(!enabled.replace(true)));
        Self
    }
}
impl Drop for Measuring {
    fn drop(&mut self) {
        MEASURING.with(|enabled| enabled.set(false));
    }
}

use fancy_regex::{budget::ExecutionBudget, Regex};
use std::sync::{atomic::Ordering, Arc};
#[test]
fn actual_allocator_stress_stays_within_coarse_scratch_envelope() {
    for (pattern, text) in [
        (r"(a+)", "aaaaaaaa"),
        (r"(a+)\1", "aaaaaaaa"),
        (r"^(?=(a+))\1$", "aaaaaaaa"),
        (r"^(?>a|ab)+b$", "aaab"),
        (r"(?<=(a+))b", "aaabaaa"),
        (r"(?<=猫+)a", "猫猫a"),
        (r"(?i:(é+)\1)", "ééÉÉ"),
    ] {
        let re = Regex::new_reusable(pattern).unwrap();
        let budget =
            ExecutionBudget::precompiled(1_000_000_000, 64 * 1024 * 1024, Arc::new(|| false));
        let _binding = budget.enter();
        {
            let _measuring = Measuring::enter();
            for _ in 0..64 {
                assert!(re.captures(text).unwrap().is_some(), "{}", pattern);
            }
        }
        let peak = PEAK.load(Ordering::SeqCst);
        let retained = LIVE.load(Ordering::SeqCst);
        if peak > 128 * 1024 * 1024 || retained > 8 * 1024 * 1024 {
            explain_retained_allocations();
        }
        assert!(peak > 0, "observer must see real matcher allocations");
        assert!(
            peak <= 128 * 1024 * 1024,
            "unbounded matcher scratch for {}: {}",
            pattern,
            peak
        );
        assert!(
            retained <= 8 * 1024 * 1024,
            "excessive retained cache for {}: {}",
            pattern,
            retained
        );
        // Keep the independent allocation observer diagnostic useful without
        // treating exact provider-credit/zero-idle equality as acceptance.
        eprintln!(
            "allocator_case pattern={pattern:?} operations=64 actual_peak={peak} retained={retained} tracked={} missed={}",
            live_records().len(),
            MISSED.load(Ordering::SeqCst)
        );
    }
}
