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
#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
const FRAMES: usize = 24;
struct LiveRecord {
    pointer: AtomicUsize,
    bytes: AtomicUsize,
    count: AtomicUsize,
    #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
    frames: [AtomicUsize; FRAMES],
}
impl LiveRecord {
    const fn new() -> Self {
        Self {
            pointer: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
            frames: [const { AtomicUsize::new(0) }; FRAMES],
        }
    }
}
static ALLOCATIONS: [LiveRecord; RECORDS] = [const { LiveRecord::new() }; RECORDS];
static MISSED: AtomicUsize = AtomicUsize::new(0);
#[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
unsafe extern "C" {
    fn backtrace(buffer: *mut *mut std::ffi::c_void, size: std::ffi::c_int) -> std::ffi::c_int;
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

use fancy_regex::Regex;
use std::sync::atomic::Ordering;
#[test]
fn loaded_program_profile_matches_every_retained_requested_allocation() {
    for pattern in [
        r"a+",
        r"\b(?i:a|é)+\b",
        r"(?P<z>a)(?P<a>b)",
        r"(?<=(a+))b",
        r"(a+)\1",
        r"(?=(a+))\1!(?!b+)",
        r"\Kx",
        r"(?i:(K)\1)",
    ] {
        let measuring = Measuring::enter();
        let program = Regex::new_reusable(pattern).unwrap();
        drop(measuring);
        let mut actual: Vec<_> = live_records()
            .iter()
            .copied()
            .filter(|(address, _)| *address != 0)
            .collect();
        assert_eq!(MISSED.load(Ordering::SeqCst), 0);
        let mut reported = std::collections::BTreeMap::new();
        for (address, bytes) in program.immutable_profile().unwrap().allocations() {
            let previous = reported.insert(address, bytes);
            if let Some(old) = previous {
                assert_eq!(old, bytes);
            }
        }
        actual.sort_unstable();
        let expected: Vec<_> = reported.into_iter().collect();
        assert_eq!(
            actual, expected,
            "pattern={pattern:?}; exact retained requested allocations, not compiler peak or RSS"
        );
        drop(program);
        assert_eq!(LIVE.load(Ordering::SeqCst), 0);
    }
}
