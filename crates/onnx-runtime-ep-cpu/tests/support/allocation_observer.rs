//! Thread-local, size-specific allocation witness with no runtime instrumentation.
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[derive(Clone, Copy)]
enum Filter {
    Exact([usize; 2]),
    AtLeast(usize),
}
thread_local! {
    static FILTER: Cell<Filter> = const { Cell::new(Filter::Exact([0; 2])) };
    static WATCH: Cell<bool> = const { Cell::new(false) };
    static COUNTS: Cell<[usize; 2]> = const { Cell::new([0; 2]) };
}
struct Observer;
fn observe(bytes: usize) {
    let _ = WATCH.try_with(|watch| {
        if watch.get() {
            let _ = COUNTS.try_with(|counts| {
                let mut value = counts.get();
                match FILTER.with(Cell::get) {
                    Filter::Exact(sizes) => {
                        value[0] += usize::from(bytes == sizes[0]);
                        value[1] += usize::from(bytes == sizes[1]);
                    }
                    Filter::AtLeast(minimum) => value[0] += usize::from(bytes >= minimum),
                }
                counts.set(value);
            });
        }
    });
}
// SAFETY: every allocation operation forwards its original pointer/layout to
// System. The observer touches only constant-initialized thread-local Cells.
unsafe impl GlobalAlloc for Observer {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        observe(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        observe(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        observe(size);
        unsafe { System.realloc(ptr, layout, size) }
    }
}
#[global_allocator]
static ALLOCATOR: Observer = Observer;
pub fn watched<T>(sizes: [usize; 2], run: impl FnOnce() -> T) -> (T, [usize; 2]) {
    measured(Filter::Exact(sizes), run)
}
// Other integration binaries intentionally use only the exact-size policy.
#[allow(dead_code)]
pub fn at_least<T>(minimum: usize, run: impl FnOnce() -> T) -> (T, usize) {
    let (result, counts) = measured(Filter::AtLeast(minimum), run);
    (result, counts[0])
}
fn measured<T>(filter: Filter, run: impl FnOnce() -> T) -> (T, [usize; 2]) {
    struct Stop;
    impl Drop for Stop {
        fn drop(&mut self) {
            WATCH.with(|watch| watch.set(false));
        }
    }
    FILTER.with(|value| value.set(filter));
    COUNTS.with(|counts| counts.set([0; 2]));
    WATCH.with(|watch| watch.set(true));
    let stop = Stop;
    let value = run();
    drop(stop);
    (value, COUNTS.with(Cell::get))
}
