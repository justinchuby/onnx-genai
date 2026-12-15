//! Device-capable adapter surfaces for the ORT plugin-EP C ABI.
//!
//! Generalizes device enumeration, allocator creation, stream/synchronization,
//! and data transfer beyond CPU-only. Any EP declaring GPU/NPU device types
//! can project its Rust `ExecutionProvider` through these surfaces.
//!
//! # Ownership contracts (from `onnxruntime_ep_c_api.h`)
//!
//! - **`OrtMemoryInfo` passed to `EpDevice_AddAllocatorInfo`:** ORT stores the
//!   raw pointer; does NOT copy it. Must outlive the `OrtEpDevice`. ORT releases
//!   it via `ReleaseEpDevice`. Do NOT call `ReleaseMemoryInfo` after a successful
//!   `AddAllocatorInfo`. (header line ~1092–1111)
//!
//! - **`OrtSyncStreamImpl`:** ORT calls `Release` on the vtable when done. The
//!   implementation must release resources in its `Release` callback.
//!   (header line ~204–258)
//!
//! - **`OrtAllocator`:** ORT calls `OrtEpFactory::ReleaseAllocator` to free.
//!   The factory must track lifetime. (header line ~2835)
//!
//! - **`OrtHardwareDevice`:** Created via `CreateHardwareDevice`; ORT takes
//!   ownership of the returned `OrtEpDevice` array entries.
//!   (header line ~1225–1241)

use std::collections::HashMap;
use std::ptr;
use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::provider::{DeviceBuffer, ExecutionProvider};
use onnx_runtime_ir::DeviceType;
use onnx_runtime_ort_sys as ort;

use crate::status::fail_status;

// ─── Hardware device type mapping ────────────────────────────────────────────

/// Maps our internal `DeviceType` to ORT's `OrtHardwareDeviceType`.
///
/// Returns `None` for device types that have no ORT hardware representation
/// (e.g. WebGpu, custom).
pub fn device_type_to_ort_hardware(dt: DeviceType) -> Option<ort::OrtHardwareDeviceType> {
    match dt {
        DeviceType::Cpu => Some(ort::OrtHardwareDeviceType_CPU),
        DeviceType::Cuda | DeviceType::Rocm => Some(ort::OrtHardwareDeviceType_GPU),
        DeviceType::Qnn => Some(ort::OrtHardwareDeviceType_NPU),
        // CoreML/MLX run on Apple silicon which ORT classifies as NPU
        DeviceType::CoreMl | DeviceType::Mlx => Some(ort::OrtHardwareDeviceType_NPU),
        DeviceType::OpenVino => Some(ort::OrtHardwareDeviceType_NPU),
        DeviceType::WebGpu | DeviceType::Custom(_) => None,
    }
}

/// Maps ORT's `OrtHardwareDeviceType` to `OrtMemoryInfoDeviceType` for
/// `CreateMemoryInfo_V2`.
pub fn hardware_type_to_memory_device_type(
    hw: ort::OrtHardwareDeviceType,
) -> ort::OrtMemoryInfoDeviceType {
    match hw {
        ort::OrtHardwareDeviceType_GPU => ort::OrtMemoryInfoDeviceType_GPU,
        ort::OrtHardwareDeviceType_NPU => ort::OrtMemoryInfoDeviceType_NPU,
        _ => ort::OrtMemoryInfoDeviceType_CPU,
    }
}

/// Checks whether an EP supports the given ORT hardware device type.
pub fn ep_supports_hardware_type(
    ep: &dyn ExecutionProvider,
    hw_type: ort::OrtHardwareDeviceType,
) -> bool {
    let ep_hw = device_type_to_ort_hardware(ep.device_type());
    ep_hw == Some(hw_type)
}

// ─── EP reference: shared Arc or raw owned pointer ───────────────────────────

/// How a component references the EP. Shared holds an `Arc` clone (B1 fix);
/// Owned holds a raw pointer that will be freed on drop.
pub(crate) enum EpRef {
    /// Shared EP backed by an `Arc<Mutex<..>>`. Each use locks the mutex.
    /// The strong reference keeps the EP alive for the component's lifetime.
    Shared(Arc<Mutex<Box<dyn ExecutionProvider + Send>>>),
    /// Owned raw pointer — the component will reconstruct and drop the `Box`
    /// on release. Used only for the non-shared (fresh constructor) path.
    Owned(*const dyn ExecutionProvider),
    /// Non-owning borrow of an EP owned elsewhere. Never freed on drop. Used by
    /// a sync notification that borrows its parent stream's EP (#982): the
    /// notification is always released before the stream, so the borrow is
    /// valid for the notification's whole lifetime.
    Borrowed(*const dyn ExecutionProvider),
}

// SAFETY: Both variants are Send+Sync — Arc is inherently so, and the raw
// pointer behind Owned is Send+Sync per the ExecutionProvider trait bounds.
unsafe impl Send for EpRef {}
unsafe impl Sync for EpRef {}

impl EpRef {
    /// Execute `f` with a reference to the EP. For `Shared`, locks the mutex.
    ///
    /// A poisoned mutex is **recovered** rather than propagated (matching
    /// `EpHandle::with` in `ep.rs`): every `ExecutionProvider` method reached
    /// through here takes `&self`, so a panic elsewhere cannot have left the EP
    /// half-mutated, while refusing to run would turn `Free` into a permanent
    /// no-op and leak every subsequent device allocation.
    ///
    /// Returns `Err` only for `Owned` with a null pointer (S2 fix: no
    /// `.unwrap()` across FFI).
    pub(crate) fn with_ep<R>(
        &self,
        f: impl FnOnce(&dyn ExecutionProvider) -> R,
    ) -> Result<R, &'static str> {
        match self {
            EpRef::Shared(arc) => {
                let guard = arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Ok(f(&**guard))
            }
            EpRef::Owned(ptr) | EpRef::Borrowed(ptr) => {
                if ptr.is_null() {
                    return Err("EP pointer is null");
                }
                Ok(f(unsafe { &**ptr }))
            }
        }
    }

    /// A **non-owning** reference to the same EP, safe to hand to a shorter-lived
    /// component. `Shared` clones the `Arc` (keeps the EP alive); `Owned`/
    /// `Borrowed` become a `Borrowed` raw pointer that is never freed on drop.
    pub(crate) fn borrow(&self) -> EpRef {
        match self {
            EpRef::Shared(arc) => EpRef::Shared(Arc::clone(arc)),
            EpRef::Owned(ptr) | EpRef::Borrowed(ptr) => EpRef::Borrowed(*ptr),
        }
    }
}

impl Drop for EpRef {
    #[allow(clippy::collapsible_if)]
    fn drop(&mut self) {
        if let EpRef::Owned(ptr) = self {
            if !ptr.is_null() {
                unsafe {
                    drop(Box::from_raw(*ptr as *mut dyn ExecutionProvider));
                }
            }
        }
    }
}

// ─── Allocator adapter ───────────────────────────────────────────────────────

/// A heap-allocated allocator projecting an EP's `allocate`/`deallocate` through
/// ORT's `OrtAllocator` vtable.
///
/// The first field is `OrtAllocator` so a cast from `*mut DeviceAllocator` to
/// `*mut OrtAllocator` is valid (repr(C)).
#[repr(C)]
pub struct DeviceAllocator {
    pub vtable: ort::OrtAllocator,
    /// EP reference — either a shared `Arc` or an owned raw pointer.
    /// **B1 fix:** Shared variant holds a strong `Arc` clone, so the EP
    /// outlives this allocator by construction.
    pub(crate) ep_ref: EpRef,
    /// Memory info pointer. Borrowed from ORT; NOT freed by this allocator.
    pub memory_info: *const ort::OrtMemoryInfo,
    /// Retains each exact EP-issued buffer until ORT calls `Free`.
    ///
    /// Keeping the handle, rather than reconstructing one from `(pointer, size)`,
    /// preserves binding identity and allocation generation for providers whose
    /// release path is generation-checked. The pointer is only the lookup key;
    /// it is never treated as release authority.
    pub(crate) allocations: Mutex<DeviceAllocatorState>,
}

/// Allocation ownership and allocator lifecycle share one lock so an
/// allocation cannot be inserted after teardown has drained the table.
#[derive(Default)]
pub(crate) struct DeviceAllocatorState {
    released: bool,
    buffers: HashMap<usize, DeviceBuffer>,
}

/// Result of closing one allocator ownership table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeviceAllocatorRelease {
    /// Buffers returned to the owning EP by this call.
    pub deallocated: usize,
    /// `true` when an earlier release already closed this allocator.
    pub already_released: bool,
}

// SAFETY: The EP behind the raw pointer is Send+Sync per ExecutionProvider trait bound.
unsafe impl Send for DeviceAllocator {}
unsafe impl Sync for DeviceAllocator {}

impl DeviceAllocator {
    fn vtable() -> ort::OrtAllocator {
        ort::OrtAllocator {
            version: ort::ORT_API_VERSION,
            Alloc: Some(device_alloc),
            Free: Some(device_free),
            Info: Some(device_info),
            Reserve: Some(device_reserve),
            GetStats: None,
            AllocOnStream: None,
            Shrink: None,
        }
    }

    /// Create a new device allocator backed by a shared EP (`Arc` clone).
    ///
    /// # Safety
    ///
    /// `memory_info` must be a valid ORT-owned pointer.
    pub unsafe fn new_shared(
        shared: Arc<Mutex<Box<dyn ExecutionProvider + Send>>>,
        memory_info: *const ort::OrtMemoryInfo,
    ) -> Box<Self> {
        Box::new(Self {
            vtable: Self::vtable(),
            ep_ref: EpRef::Shared(shared),
            memory_info,
            allocations: Mutex::new(DeviceAllocatorState::default()),
        })
    }

    /// Create a new device allocator that owns its EP via a raw pointer.
    ///
    /// # Safety
    ///
    /// `ep` must be a pointer from `Box::into_raw`. The allocator takes
    /// ownership and will drop it on release.
    pub unsafe fn new_owned(
        ep: *const dyn ExecutionProvider,
        memory_info: *const ort::OrtMemoryInfo,
    ) -> Box<Self> {
        Box::new(Self {
            vtable: Self::vtable(),
            ep_ref: EpRef::Owned(ep),
            memory_info,
            allocations: Mutex::new(DeviceAllocatorState::default()),
        })
    }

    /// Close the allocator, return every still-tracked owner to its EP exactly
    /// once, and wait for asynchronous releases to settle.
    ///
    /// ORT's `ReleaseAllocator` is the allocator lifetime boundary: after it,
    /// ORT must not allocate from the object and any allocation for which it
    /// has not called `Free` is relinquished with the allocator. The factory
    /// keeps the closed adapter allocation alive until factory teardown so a
    /// duplicate `ReleaseAllocator` or a late defensive `Free` cannot
    /// dereference freed adapter memory.
    pub(crate) fn release_tracked(&self) -> Result<DeviceAllocatorRelease, String> {
        let buffers = {
            let mut state = self
                .allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.released {
                return Ok(DeviceAllocatorRelease {
                    deallocated: 0,
                    already_released: true,
                });
            }
            state.released = true;
            std::mem::take(&mut state.buffers)
        };

        let deallocated = buffers.len();
        let mut errors = Vec::new();
        for (address, buffer) in buffers {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.ep_ref.with_ep(|ep| ep.deallocate(buffer))
            }));
            match result {
                Ok(Ok(Ok(()))) => {}
                Ok(Ok(Err(error))) => errors.push(format!(
                    "deallocate rejected tracked device buffer at {address:#x}: {error}"
                )),
                Ok(Err(error)) => errors.push(format!(
                    "could not reach the owning EP for tracked device buffer at \
                     {address:#x}: {error}"
                )),
                Err(_) => errors.push(format!(
                    "owning EP panicked while deallocating tracked device buffer at {address:#x}"
                )),
            }
        }

        let drain = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.ep_ref.with_ep(|ep| ep.wait_for_deferred_releases())
        }));
        match drain {
            Ok(Ok(Ok(()))) => {}
            Ok(Ok(Err(error))) => {
                errors.push(format!("deferred device releases did not settle: {error}"))
            }
            Ok(Err(error)) => errors.push(format!(
                "could not reach the owning EP to settle deferred device releases: {error}"
            )),
            Err(_) => {
                errors.push("owning EP panicked while settling deferred device releases".into())
            }
        }

        if errors.is_empty() {
            Ok(DeviceAllocatorRelease {
                deallocated,
                already_released: false,
            })
        } else {
            Err(format!(
                "device allocator teardown attempted {deallocated} tracked deallocation(s), but \
                 {} lifecycle operation(s) failed: {}",
                errors.len(),
                errors.join("; ")
            ))
        }
    }
}

impl Drop for DeviceAllocator {
    fn drop(&mut self) {
        if let Err(error) = self.release_tracked() {
            eprintln!("onnx-runtime-ep-plugin: ERROR: {error}");
        }
    }
}

/// Alignment every `OrtAllocator::Alloc` request is made with.
pub const DEVICE_ALLOC_ALIGNMENT: usize = 16;

/// Bytes actually requested from the EP for a zero-byte `Alloc`.
///
/// ORT's `OrtAllocator` contract requires `Alloc` to return a **unique,
/// non-null, freeable** pointer, and callers legitimately ask for zero bytes
/// (an empty tensor). Backing allocators disagree about size 0: `std::alloc`
/// makes it undefined behaviour, `cudaMalloc`/`cuMemAlloc` return null with
/// success, and a substituted CUDA allocator may reject it outright. Rather
/// than depend on any of them, the adapter normalises size 0 to one byte
/// here — the single boundary every EP's allocator is reached through — and
/// records the **normalised** size so `Free` returns the same
/// `(ptr, size, alignment)` triple the EP handed out.
///
/// Do not push this normalisation down into individual allocators: an
/// alternate CUDA allocator installed later would silently regress it.
pub const ZERO_SIZE_ALLOC_BYTES: usize = 1;

/// Bytes to request from the EP for a caller-requested `size`.
pub const fn normalize_alloc_size(size: usize) -> usize {
    if size == 0 {
        ZERO_SIZE_ALLOC_BYTES
    } else {
        size
    }
}

unsafe extern "C" fn device_alloc(
    this: *mut ort::OrtAllocator,
    size: usize,
) -> *mut std::os::raw::c_void {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() {
            return ptr::null_mut();
        }
        let alloc = unsafe { &*(this.cast::<DeviceAllocator>()) };
        if alloc
            .allocations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .released
        {
            return ptr::null_mut();
        }
        // Normalise at the adapter boundary — see `ZERO_SIZE_ALLOC_BYTES`.
        let request = normalize_alloc_size(size);
        match alloc
            .ep_ref
            .with_ep(|ep| ep.allocate(request, DEVICE_ALLOC_ALIGNMENT))
        {
            Ok(Ok(buf)) => {
                // `DeviceBuffer::as_ptr` unwraps a `NonNull<c_void>`, so a
                // successful `allocate` cannot yield null and no null check is
                // needed here. `Free` can therefore always read the pointer it
                // is given as a real allocation.
                let p = buf.as_ptr() as *mut std::os::raw::c_void;
                // Recover from a poisoned lock rather than dropping the record:
                // an unrecorded allocation is one `device_free` can never
                // reclaim, so poisoning would silently turn into a device-memory
                // leak. The guarded data is a plain `HashMap` whose only
                // mutations here are `insert`/`remove`, so it cannot be left
                // logically inconsistent by a panic elsewhere.
                let mut state = alloc
                    .allocations
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if state.released {
                    drop(state);
                    let _ = alloc.ep_ref.with_ep(|ep| {
                        let result = ep.deallocate(buf);
                        let drain = ep.wait_for_deferred_releases();
                        result.and(drain)
                    });
                    ptr::null_mut()
                } else {
                    state.buffers.insert(p as usize, buf);
                    p
                }
            }
            _ => ptr::null_mut(),
        }
    }));
    result.unwrap_or(ptr::null_mut())
}

unsafe extern "C" fn device_free(this: *mut ort::OrtAllocator, p: *mut std::os::raw::c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() || p.is_null() {
            return;
        }
        let alloc = unsafe { &*(this.cast::<DeviceAllocator>()) };
        // Recover the exact EP-issued owner from the tracking table.
        // S1 fix: if the pointer is unknown, skip the free rather than
        // fabricating release authority from a raw address.
        // Poison recovery (see `device_alloc`): a poisoned lock must not turn
        // every subsequent free into a no-op.
        let buffer = {
            let mut state = alloc
                .allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.buffers.remove(&(p as usize))
        };
        let buffer = match buffer {
            Some(buffer) => buffer,
            None => return, // unknown pointer — no-op (S1)
        };
        let _ = alloc.ep_ref.with_ep(|ep| {
            let _ = ep.deallocate(buffer);
        });
    }));
}

unsafe extern "C" fn device_info(this: *const ort::OrtAllocator) -> *const ort::OrtMemoryInfo {
    if this.is_null() {
        return ptr::null();
    }
    let alloc = unsafe { &*(this.cast::<DeviceAllocator>()) };
    alloc.memory_info
}

unsafe extern "C" fn device_reserve(
    this: *mut ort::OrtAllocator,
    size: usize,
) -> *mut std::os::raw::c_void {
    // Reserve == Alloc for most device allocators.
    unsafe { device_alloc(this, size) }
}

// ─── Sync stream adapter ─────────────────────────────────────────────────────

/// A heap-allocated sync stream projecting an EP's synchronization primitives
/// through ORT's `OrtSyncStreamImpl` vtable.
#[repr(C)]
pub struct DeviceSyncStream {
    pub vtable: ort::OrtSyncStreamImpl,
    /// EP reference — either a shared `Arc` or a raw owned pointer.
    /// **B1 fix:** Shared variant holds a strong `Arc` clone.
    pub(crate) ep_ref: EpRef,
    /// Native stream handle (e.g. `cudaStream_t` for CUDA). Returned from
    /// `GetHandle`. Null for non-stream-aware EPs (CPU).
    pub stream_handle: *mut std::os::raw::c_void,
}

// SAFETY: EpRef is Send+Sync, stream_handle is only accessed from ORT callbacks.
unsafe impl Send for DeviceSyncStream {}
unsafe impl Sync for DeviceSyncStream {}

impl DeviceSyncStream {
    /// Build the stream vtable. `provide_notification` gates `CreateNotification`:
    /// it is wired only for real **device** EPs, whose interspersed partitions
    /// make ORT synchronize a producer device stream with a consumer (the #982
    /// decoder crash). A host/CPU plugin EP creates a null-handle stream whose
    /// boundaries are host↔host and need no device notification; wiring one there
    /// drives ORT down a device-sync path that faults, so we leave it null (its
    /// pre-#982 behavior).
    fn vtable(provide_notification: bool) -> ort::OrtSyncStreamImpl {
        ort::OrtSyncStreamImpl {
            ort_version_supported: ort::ORT_API_VERSION,
            Release: Some(stream_release),
            GetHandle: Some(stream_get_handle),
            CreateNotification: if provide_notification {
                Some(stream_create_notification)
            } else {
                None
            },
            Flush: Some(stream_flush),
            OnSessionRunEnd: Some(stream_on_session_run_end),
        }
    }

    /// Create a sync stream backed by a shared EP (`Arc` clone).
    pub fn new_shared(
        shared: Arc<Mutex<Box<dyn ExecutionProvider + Send>>>,
        stream_handle: *mut std::os::raw::c_void,
    ) -> Box<Self> {
        let provide_notification = {
            let guard = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            ep_needs_device_notification(&**guard)
        };
        Box::new(Self {
            vtable: Self::vtable(provide_notification),
            ep_ref: EpRef::Shared(shared),
            stream_handle,
        })
    }

    /// Create a sync stream that owns its EP via a raw pointer.
    ///
    /// # Safety
    ///
    /// `ep` must be a pointer from `Box::into_raw`.
    pub unsafe fn new_owned(
        ep: *const dyn ExecutionProvider,
        stream_handle: *mut std::os::raw::c_void,
    ) -> Box<Self> {
        let provide_notification = if ep.is_null() {
            false
        } else {
            ep_needs_device_notification(unsafe { &*ep })
        };
        Box::new(Self {
            vtable: Self::vtable(provide_notification),
            ep_ref: EpRef::Owned(ep),
            stream_handle,
        })
    }
}

/// Whether an EP represents a real compute device that needs device-side
/// cross-stream synchronization notifications. Host/CPU EPs do not.
fn ep_needs_device_notification(ep: &dyn ExecutionProvider) -> bool {
    !matches!(ep.device_type(), DeviceType::Cpu)
}

unsafe extern "C" fn stream_release(this: *mut ort::OrtSyncStreamImpl) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() {
            return;
        }
        unsafe {
            // Dropping DeviceSyncStream drops EpRef, which handles cleanup.
            drop(Box::from_raw(this.cast::<DeviceSyncStream>()));
        }
    }));
}

unsafe extern "C" fn stream_get_handle(
    this: *mut ort::OrtSyncStreamImpl,
) -> *mut std::os::raw::c_void {
    if this.is_null() {
        return ptr::null_mut();
    }
    let stream = unsafe { &*(this.cast::<DeviceSyncStream>()) };
    stream.stream_handle
}

/// Validate an external range through the provider retained by this adapter stream.
///
/// # Safety
/// `raw` must point to a live stream created by this adapter while this
/// function runs; callback identity is a diagnostic check, not type proof.
#[doc(hidden)]
pub unsafe fn validate_external_device_range(
    raw: *mut ort::OrtSyncStreamImpl,
    address: usize,
    bytes: usize,
) -> Result<(), String> {
    let table = unsafe { raw.as_ref() }.ok_or("missing live invocation stream")?;
    if !table.GetHandle.is_some_and(|get| {
        std::ptr::fn_addr_eq(get, stream_get_handle as unsafe extern "C" fn(_) -> _)
    }) {
        return Err("foreign range requires a stream from this plugin adapter".into());
    }
    // The adapter's private GetHandle callback identifies its stream layout.
    let stream = unsafe { &*raw.cast::<DeviceSyncStream>() };
    stream
        .ep_ref
        .with_ep(|ep| {
            ep.validate_external_device_range(stream.stream_handle as usize, address, bytes)
        })
        .map_err(str::to_owned)?
        .map_err(|error| error.to_string())
}
unsafe extern "C" fn stream_flush(this: *mut ort::OrtSyncStreamImpl) -> ort::OrtStatusPtr {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() {
            return fail_status("Flush: null stream pointer");
        }
        let stream = unsafe { &*(this.cast::<DeviceSyncStream>()) };
        match stream.ep_ref.with_ep(|ep| ep.sync()) {
            Ok(Ok(())) => crate::status::ok_status(),
            Ok(Err(e)) => fail_status(&format!("Flush: sync failed: {e}")),
            Err(msg) => fail_status(&format!("Flush: {msg}")),
        }
    }));
    result.unwrap_or_else(|_| fail_status("Flush: internal panic"))
}

unsafe extern "C" fn stream_on_session_run_end(
    this: *mut ort::OrtSyncStreamImpl,
) -> ort::OrtStatusPtr {
    // Flush on session run end as well.
    unsafe { stream_flush(this) }
}

// ─── Cross-stream synchronization notification (#982) ────────────────────────
//
// An interspersed CPU↔device partition makes ORT synchronize a producer stream
// with a consumer stream (or the host) at every partition boundary. ORT does
// this by calling `stream->CreateNotification`, then `Activate` on the producer
// and `WaitOnDevice`/`WaitOnHost` on the consumer. Leaving `CreateNotification`
// null makes ORT call through a null function pointer (a jump to address 0,
// observed as a `0xC0000005` access violation in the real decoder while the
// single-subgraph smoke test — which needs no cross-stream sync — passes).
//
// The EP exposes only a full-device `sync()` primitive, so the notification is
// implemented conservatively: `Activate` is a no-op (work is already submitted
// to the device), and both waits perform a device `sync()`. This guarantees the
// producer's work has completed before any consumer proceeds — correct, if not
// maximally overlapped. Finer-grained event-based overlap is a later
// optimization and is orthogonal to correctness.

/// Heap notification projecting the EP's `sync()` through ORT's
/// `OrtSyncNotificationImpl` vtable. Holds a **non-owning** borrow of the
/// parent stream's EP; ORT releases the notification before the stream.
#[repr(C)]
pub struct DeviceSyncNotification {
    pub vtable: ort::OrtSyncNotificationImpl,
    ep_ref: EpRef,
}

// SAFETY: EpRef is Send+Sync; the notification is only touched from ORT callbacks.
unsafe impl Send for DeviceSyncNotification {}
unsafe impl Sync for DeviceSyncNotification {}

impl DeviceSyncNotification {
    fn vtable() -> ort::OrtSyncNotificationImpl {
        ort::OrtSyncNotificationImpl {
            ort_version_supported: ort::ORT_API_VERSION,
            Release: Some(notification_release),
            Activate: Some(notification_activate),
            WaitOnDevice: Some(notification_wait_on_device),
            WaitOnHost: Some(notification_wait_on_host),
        }
    }
}

unsafe extern "C" fn stream_create_notification(
    this: *mut ort::OrtSyncStreamImpl,
    out: *mut *mut ort::OrtSyncNotificationImpl,
) -> ort::OrtStatusPtr {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() || out.is_null() {
            return fail_status("CreateNotification: null argument");
        }
        let stream = unsafe { &*(this.cast::<DeviceSyncStream>()) };
        let notif = Box::new(DeviceSyncNotification {
            vtable: DeviceSyncNotification::vtable(),
            ep_ref: stream.ep_ref.borrow(),
        });
        // Hand ownership to ORT; reclaimed in `notification_release`.
        unsafe { *out = Box::into_raw(notif).cast::<ort::OrtSyncNotificationImpl>() };
        crate::status::ok_status()
    }));
    result.unwrap_or_else(|_| fail_status("CreateNotification: internal panic"))
}

unsafe extern "C" fn notification_release(this: *mut ort::OrtSyncNotificationImpl) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() {
            return;
        }
        unsafe {
            drop(Box::from_raw(this.cast::<DeviceSyncNotification>()));
        }
    }));
}

unsafe extern "C" fn notification_activate(
    this: *mut ort::OrtSyncNotificationImpl,
) -> ort::OrtStatusPtr {
    // Producer-side signal. Work is already submitted to the device; the
    // consumer-side wait performs the actual synchronization, so this is a
    // no-op beyond validating the pointer.
    if this.is_null() {
        return fail_status("Activate: null notification pointer");
    }
    crate::status::ok_status()
}

/// Shared implementation for both wait callbacks: fully synchronize the device
/// so the producer's submitted work is guaranteed complete.
unsafe fn notification_sync(
    this: *mut ort::OrtSyncNotificationImpl,
    label: &str,
) -> ort::OrtStatusPtr {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if this.is_null() {
            return fail_status(&format!("{label}: null notification pointer"));
        }
        let notif = unsafe { &*(this.cast::<DeviceSyncNotification>()) };
        match notif.ep_ref.with_ep(|ep| ep.sync()) {
            Ok(Ok(())) => crate::status::ok_status(),
            Ok(Err(e)) => fail_status(&format!("{label}: device sync failed: {e}")),
            Err(msg) => fail_status(&format!("{label}: {msg}")),
        }
    }));
    result.unwrap_or_else(|_| fail_status(&format!("{label}: internal panic")))
}

unsafe extern "C" fn notification_wait_on_device(
    this: *mut ort::OrtSyncNotificationImpl,
    _consumer_stream: *mut ort::OrtSyncStream,
) -> ort::OrtStatusPtr {
    unsafe { notification_sync(this, "WaitOnDevice") }
}

unsafe extern "C" fn notification_wait_on_host(
    this: *mut ort::OrtSyncNotificationImpl,
) -> ort::OrtStatusPtr {
    unsafe { notification_sync(this, "WaitOnHost") }
}

// ─── Device enumeration helpers ──────────────────────────────────────────────

/// Configuration for how an EP declares its supported devices.
///
/// Used by the adapter to generalize `GetSupportedDevices` beyond CPU-only
/// filtering. `factory.rs` should adopt this struct to support GPU/NPU EPs.
#[derive(Clone, Debug)]
pub struct DeviceSupport {
    /// ORT hardware device types this EP serves.
    pub hardware_types: Vec<ort::OrtHardwareDeviceType>,
    /// EP name for the memory info allocator name field.
    pub allocator_name: &'static str,
    /// Vendor ID (PCI) for memory info. 0 = generic.
    pub vendor_id: u32,
    /// Whether this EP is stream-aware (needs `CreateSyncStreamForDevice`).
    pub stream_aware: bool,
    /// Whether device memory is host-accessible. If false, allocator creates
    /// device-only memory and a data transfer impl is needed.
    pub host_accessible: bool,
}

impl DeviceSupport {
    /// CPU-only support (current default).
    pub fn cpu_only() -> Self {
        Self {
            hardware_types: vec![ort::OrtHardwareDeviceType_CPU],
            allocator_name: "Cpu",
            vendor_id: 0,
            stream_aware: false,
            host_accessible: true,
        }
    }

    /// GPU support configuration.
    pub fn gpu(allocator_name: &'static str, vendor_id: u32) -> Self {
        Self {
            hardware_types: vec![ort::OrtHardwareDeviceType_GPU],
            allocator_name,
            vendor_id,
            stream_aware: true,
            host_accessible: false,
        }
    }

    /// Check whether a given hardware type is served by this config.
    pub fn serves(&self, hw_type: ort::OrtHardwareDeviceType) -> bool {
        self.hardware_types.contains(&hw_type)
    }

    /// Return the `OrtMemoryInfoDeviceType` for device-default memory on this EP.
    pub fn memory_device_type(&self) -> ort::OrtMemoryInfoDeviceType {
        if self
            .hardware_types
            .contains(&ort::OrtHardwareDeviceType_GPU)
        {
            ort::OrtMemoryInfoDeviceType_GPU
        } else if self
            .hardware_types
            .contains(&ort::OrtHardwareDeviceType_NPU)
        {
            ort::OrtMemoryInfoDeviceType_NPU
        } else {
            ort::OrtMemoryInfoDeviceType_CPU
        }
    }
}

// ─── Fail-closed validation helpers ─────────────────────────────────────────

/// Validate that an EP's device type matches the requested hardware type.
/// Returns an error status if mismatched.
pub fn validate_device_support(
    ep: &dyn ExecutionProvider,
    requested_hw: ort::OrtHardwareDeviceType,
) -> *mut ort::OrtStatus {
    if !ep_supports_hardware_type(ep, requested_hw) {
        let ep_type = ep.device_type().trace_name();
        let hw_name = match requested_hw {
            ort::OrtHardwareDeviceType_CPU => "CPU",
            ort::OrtHardwareDeviceType_GPU => "GPU",
            ort::OrtHardwareDeviceType_NPU => "NPU",
            _ => "Unknown",
        };
        return fail_status(&format!(
            "Device mismatch: EP '{ep_type}' does not serve hardware type {hw_name}"
        ));
    }
    crate::status::ok_status()
}

/// Validate that allocator creation is appropriate for the EP's device type.
/// A device-memory allocator request for a CPU-only EP must fail closed.
pub fn validate_allocator_request(
    ep: &dyn ExecutionProvider,
    memory_device_type: ort::OrtMemoryInfoDeviceType,
) -> *mut ort::OrtStatus {
    let ep_hw = device_type_to_ort_hardware(ep.device_type());
    let is_device_request = memory_device_type == ort::OrtMemoryInfoDeviceType_GPU
        || memory_device_type == ort::OrtMemoryInfoDeviceType_NPU;
    let is_device_ep = ep_hw == Some(ort::OrtHardwareDeviceType_GPU)
        || ep_hw == Some(ort::OrtHardwareDeviceType_NPU);

    if is_device_request && !is_device_ep {
        return fail_status(
            "Allocator mismatch: device-memory allocator requested from CPU-only EP",
        );
    }
    crate::status::ok_status()
}

/// Validate that stream creation is supported by this EP.
/// A non-stream-aware EP must fail closed on stream creation requests.
pub fn validate_stream_request(support: &DeviceSupport) -> *mut ort::OrtStatus {
    if !support.stream_aware {
        return fail_status(
            "Stream not supported: EP is not stream-aware; cannot create sync stream",
        );
    }
    crate::status::ok_status()
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{EpError, Kernel, KernelMatch, Result as EpResult};
    use onnx_runtime_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout};

    /// A mock GPU execution provider for testing device surfaces without hardware.
    struct MockGpuEp;

    fn mock_gpu_binding() -> &'static onnx_runtime_memory_api::MemoryBinding {
        static BINDING: std::sync::OnceLock<onnx_runtime_memory_api::MemoryBinding> =
            std::sync::OnceLock::new();
        BINDING.get_or_init(|| {
            use onnx_runtime_memory_api::{
                BindingRegistry, BindingResource, DeviceAllocator as MemoryAllocator, DeviceKey,
                HostAllocator,
            };

            let registry = BindingRegistry::new().expect("mock binding registry");
            let context = registry
                .register_provider_context(
                    DeviceKey::HOST,
                    Arc::new(()) as Arc<dyn BindingResource>,
                )
                .expect("mock provider context");
            let authority = registry
                .register_authority(DeviceKey::HOST, Arc::new(()) as Arc<dyn BindingResource>)
                .expect("mock authority");
            registry
                .register_allocator(
                    context,
                    authority,
                    Arc::new(HostAllocator) as Arc<dyn MemoryAllocator>,
                )
                .expect("mock allocator");
            registry.bind(DeviceKey::HOST).expect("mock binding")
        })
    }

    impl ExecutionProvider for MockGpuEp {
        fn name(&self) -> &str {
            "mock_gpu_ep"
        }

        fn device_type(&self) -> DeviceType {
            DeviceType::Cuda
        }

        fn device_id(&self) -> DeviceId {
            DeviceId::cuda(0)
        }

        fn initialize(
            &mut self,
            _config: &onnx_runtime_ep_api::provider::EpConfig,
        ) -> EpResult<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }

        fn supports_op(
            &self,
            _op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::Unsupported {
                reason: "mock".into(),
            }
        }

        fn get_kernel(
            &self,
            _op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            Err(EpError::KernelFailed("mock: no kernel".into()))
        }

        fn allocate(
            &self,
            size: usize,
            alignment: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::DeviceBuffer> {
            let owner = mock_gpu_binding()
                .allocate_owning(size, alignment)
                .map_err(|error| EpError::KernelFailed(error.to_string()))?;
            Ok(
                onnx_runtime_ep_api::provider::DeviceBuffer::from_owning_allocation(
                    owner,
                    DeviceId::cuda(0),
                ),
            )
        }

        fn deallocate(&self, buffer: onnx_runtime_ep_api::provider::DeviceBuffer) -> EpResult<()> {
            let owner = buffer.into_bound_ownership().map_err(|_| {
                EpError::KernelFailed("mock GPU buffer lost its bound owner".into())
            })?;
            let outcome = match owner {
                onnx_runtime_ep_api::BoundBufferOwnership::Binding(owner) => owner
                    .release_now()
                    .map_err(|error| EpError::KernelFailed(error.to_string()))?,
                onnx_runtime_ep_api::BoundBufferOwnership::Managed(owner) => owner
                    .release_now()
                    .map_err(|error| EpError::KernelFailed(error.to_string()))?,
            };
            if outcome.is_complete() {
                Ok(())
            } else {
                Err(EpError::KernelFailed(format!(
                    "mock GPU release did not complete: {outcome:?}"
                )))
            }
        }

        fn copy(
            &self,
            _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
            _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
            _size: usize,
        ) -> EpResult<()> {
            Ok(())
        }

        fn copy_async(
            &self,
            _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
            _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
            _size: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::Fence> {
            Ok(onnx_runtime_ep_api::provider::Fence::signalled())
        }

        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    /// A mock CPU EP for negative-path testing.
    struct MockCpuEp;

    impl ExecutionProvider for MockCpuEp {
        fn name(&self) -> &str {
            "mock_cpu_ep"
        }

        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }

        fn device_id(&self) -> DeviceId {
            DeviceId::cpu()
        }

        fn initialize(
            &mut self,
            _config: &onnx_runtime_ep_api::provider::EpConfig,
        ) -> EpResult<()> {
            Ok(())
        }

        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }

        fn supports_op(
            &self,
            _op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::Unsupported {
                reason: "mock".into(),
            }
        }

        fn get_kernel(
            &self,
            _op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            Err(EpError::KernelFailed("mock: no kernel".into()))
        }

        fn allocate(
            &self,
            size: usize,
            _alignment: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::DeviceBuffer> {
            let layout = std::alloc::Layout::from_size_align(size.max(1), 16).unwrap();
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return Err(EpError::OutOfMemory {
                    requested: size,
                    available: 0,
                });
            }
            Ok(unsafe {
                onnx_runtime_ep_api::provider::DeviceBuffer::from_raw_parts(
                    ptr.cast(),
                    DeviceId::cpu(),
                    size,
                    16,
                )
            })
        }

        fn deallocate(&self, buffer: onnx_runtime_ep_api::provider::DeviceBuffer) -> EpResult<()> {
            let ptr = buffer.as_ptr();
            let size = buffer.len();
            // DeviceBuffer has no Drop impl: binding to `_` discards the handle
            // metadata without invoking any destructor (there is none).
            let _ = buffer;
            if !ptr.is_null() && size > 0 {
                let layout = std::alloc::Layout::from_size_align(size, 16).unwrap();
                unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
            }
            Ok(())
        }

        fn copy(
            &self,
            _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
            _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
            _size: usize,
        ) -> EpResult<()> {
            Ok(())
        }

        fn copy_async(
            &self,
            _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
            _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
            _size: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::Fence> {
            Ok(onnx_runtime_ep_api::provider::Fence::signalled())
        }

        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    // ─── Device type mapping tests ───────────────────────────────────────────

    #[test]
    fn cuda_maps_to_gpu_hardware_type() {
        assert_eq!(
            device_type_to_ort_hardware(DeviceType::Cuda),
            Some(ort::OrtHardwareDeviceType_GPU)
        );
    }

    #[test]
    fn rocm_maps_to_gpu_hardware_type() {
        assert_eq!(
            device_type_to_ort_hardware(DeviceType::Rocm),
            Some(ort::OrtHardwareDeviceType_GPU)
        );
    }

    #[test]
    fn cpu_maps_to_cpu_hardware_type() {
        assert_eq!(
            device_type_to_ort_hardware(DeviceType::Cpu),
            Some(ort::OrtHardwareDeviceType_CPU)
        );
    }

    #[test]
    fn webgpu_has_no_hardware_mapping() {
        assert_eq!(device_type_to_ort_hardware(DeviceType::WebGpu), None);
    }

    #[test]
    fn qnn_maps_to_npu() {
        assert_eq!(
            device_type_to_ort_hardware(DeviceType::Qnn),
            Some(ort::OrtHardwareDeviceType_NPU)
        );
    }

    // ─── EP hardware support tests ──────────────────────────────────────────

    #[test]
    fn gpu_ep_supports_gpu_hardware() {
        let ep = MockGpuEp;
        assert!(ep_supports_hardware_type(
            &ep,
            ort::OrtHardwareDeviceType_GPU
        ));
    }

    #[test]
    fn gpu_ep_does_not_support_cpu_hardware() {
        let ep = MockGpuEp;
        assert!(!ep_supports_hardware_type(
            &ep,
            ort::OrtHardwareDeviceType_CPU
        ));
    }

    #[test]
    fn cpu_ep_does_not_support_gpu_hardware() {
        let ep = MockCpuEp;
        assert!(!ep_supports_hardware_type(
            &ep,
            ort::OrtHardwareDeviceType_GPU
        ));
    }

    // ─── DeviceSupport config tests ─────────────────────────────────────────

    #[test]
    fn cpu_only_support_serves_cpu() {
        let support = DeviceSupport::cpu_only();
        assert!(support.serves(ort::OrtHardwareDeviceType_CPU));
        assert!(!support.serves(ort::OrtHardwareDeviceType_GPU));
        assert!(!support.stream_aware);
        assert!(support.host_accessible);
    }

    #[test]
    fn gpu_support_serves_gpu_not_cpu() {
        let support = DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(support.serves(ort::OrtHardwareDeviceType_GPU));
        assert!(!support.serves(ort::OrtHardwareDeviceType_CPU));
        assert!(support.stream_aware);
        assert!(!support.host_accessible);
    }

    #[test]
    fn gpu_support_memory_device_type_is_gpu() {
        let support = DeviceSupport::gpu("Cuda", 0x10DE);
        assert_eq!(
            support.memory_device_type(),
            ort::OrtMemoryInfoDeviceType_GPU
        );
    }

    // ─── Fail-closed validation tests ───────────────────────────────────────

    #[test]
    fn validate_device_support_passes_for_matching_ep() {
        let ep = MockGpuEp;
        let status = validate_device_support(&ep, ort::OrtHardwareDeviceType_GPU);
        // null status == success (no ORT loaded for real status creation)
        assert!(status.is_null());
    }

    #[test]
    fn validate_device_support_fails_for_mismatched_ep() {
        let ep = MockCpuEp;
        let status = validate_device_support(&ep, ort::OrtHardwareDeviceType_GPU);
        // Without live ORT, fail_status returns null but the code path is exercised.
        // The important thing is it doesn't panic.
        let _ = status;
    }

    #[test]
    fn validate_allocator_request_fails_for_device_memory_on_cpu_ep() {
        let ep = MockCpuEp;
        let status = validate_allocator_request(&ep, ort::OrtMemoryInfoDeviceType_GPU);
        // Exercised without panic.
        let _ = status;
    }

    #[test]
    fn validate_allocator_request_passes_for_cpu_memory_on_cpu_ep() {
        let ep = MockCpuEp;
        let status = validate_allocator_request(&ep, ort::OrtMemoryInfoDeviceType_CPU);
        assert!(status.is_null());
    }

    #[test]
    fn validate_stream_request_fails_for_non_stream_aware_ep() {
        let support = DeviceSupport::cpu_only();
        let status = validate_stream_request(&support);
        // Fail-closed: should return error (null without live ORT).
        let _ = status;
    }

    #[test]
    fn validate_stream_request_passes_for_stream_aware_ep() {
        let support = DeviceSupport::gpu("Cuda", 0x10DE);
        let status = validate_stream_request(&support);
        assert!(status.is_null());
    }

    // ─── Allocator adapter tests ─────────────────────────────────────────────

    #[test]
    fn device_allocator_alloc_and_free_roundtrip() {
        let ep = MockGpuEp;
        let ep_ptr = Box::into_raw(Box::new(ep) as Box<dyn ExecutionProvider>);
        let alloc = unsafe { DeviceAllocator::new_owned(ep_ptr, ptr::null()) };
        let alloc_ptr = Box::into_raw(alloc);

        // Allocate
        let ptr = unsafe { device_alloc(alloc_ptr.cast(), 1024) };
        assert!(!ptr.is_null(), "allocation must succeed");
        assert!(
            unsafe { &*alloc_ptr }
                .allocations
                .lock()
                .unwrap()
                .buffers
                .get(&(ptr as usize))
                .is_some_and(DeviceBuffer::is_bound),
            "the adapter must retain the exact binding-issued owner"
        );

        // Free
        unsafe { device_free(alloc_ptr.cast(), ptr) };

        // Cleanup
        unsafe { drop(Box::from_raw(alloc_ptr)) };
    }

    #[test]
    fn device_allocator_info_returns_stored_pointer() {
        let ep = MockGpuEp;
        let ep_ptr = Box::into_raw(Box::new(ep) as Box<dyn ExecutionProvider>);
        let sentinel: u8 = 42;
        let fake_mem_info = &sentinel as *const u8 as *const ort::OrtMemoryInfo;
        let alloc = unsafe { DeviceAllocator::new_owned(ep_ptr, fake_mem_info) };
        let alloc_ptr = Box::into_raw(alloc);

        let info = unsafe { device_info(alloc_ptr.cast()) };
        assert_eq!(info, fake_mem_info);

        unsafe { drop(Box::from_raw(alloc_ptr)) };
    }

    #[test]
    fn device_allocator_null_this_returns_null() {
        let ptr = unsafe { device_alloc(ptr::null_mut(), 64) };
        assert!(ptr.is_null());
    }

    #[derive(Default)]
    struct AllocatorLifecycleCounts {
        deallocations: std::sync::atomic::AtomicUsize,
        drains: std::sync::atomic::AtomicUsize,
    }

    struct AllocatorLifecycleEp {
        counts: Arc<AllocatorLifecycleCounts>,
        fail_deallocate: bool,
    }

    impl ExecutionProvider for AllocatorLifecycleEp {
        fn name(&self) -> &str {
            "allocator_lifecycle_ep"
        }

        fn device_type(&self) -> DeviceType {
            DeviceType::Cuda
        }

        fn device_id(&self) -> DeviceId {
            DeviceId::cuda(0)
        }

        fn initialize(&mut self, config: &onnx_runtime_ep_api::provider::EpConfig) -> EpResult<()> {
            MockGpuEp.initialize(config)
        }

        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }

        fn supports_op(
            &self,
            op: &Node,
            opset: u64,
            shapes: &[Shape],
            input_dtypes: &[DataType],
            layouts: &[TensorLayout],
        ) -> KernelMatch {
            MockGpuEp.supports_op(op, opset, shapes, input_dtypes, layouts)
        }

        fn get_kernel(
            &self,
            op: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            MockGpuEp.get_kernel(op, shapes, opset)
        }

        fn allocate(&self, size: usize, alignment: usize) -> EpResult<DeviceBuffer> {
            MockGpuEp.allocate(size, alignment)
        }

        fn deallocate(&self, buffer: DeviceBuffer) -> EpResult<()> {
            self.counts
                .deallocations
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            MockGpuEp.deallocate(buffer)?;
            if self.fail_deallocate {
                Err(EpError::KernelFailed(
                    "injected failure after ownership settlement".into(),
                ))
            } else {
                Ok(())
            }
        }

        fn wait_for_deferred_releases(&self) -> EpResult<()> {
            self.counts
                .drains
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }

        fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> EpResult<()> {
            MockGpuEp.copy(src, dst, size)
        }

        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::Fence> {
            MockGpuEp.copy_async(src, dst, size)
        }

        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    fn lifecycle_allocator(
        fail_deallocate: bool,
    ) -> (*mut DeviceAllocator, Arc<AllocatorLifecycleCounts>) {
        let counts = Arc::new(AllocatorLifecycleCounts::default());
        let ep: Box<dyn ExecutionProvider> = Box::new(AllocatorLifecycleEp {
            counts: Arc::clone(&counts),
            fail_deallocate,
        });
        let ep_ptr = Box::into_raw(ep);
        let allocator = unsafe { DeviceAllocator::new_owned(ep_ptr, ptr::null()) };
        (Box::into_raw(allocator), counts)
    }

    #[test]
    fn allocator_release_drains_multiple_allocations_after_partial_frees() {
        use std::sync::atomic::Ordering;

        let (allocator, counts) = lifecycle_allocator(false);
        let first = unsafe { device_alloc(allocator.cast(), 64) };
        let second = unsafe { device_alloc(allocator.cast(), 128) };
        let third = unsafe { device_alloc(allocator.cast(), 256) };
        assert!(!first.is_null() && !second.is_null() && !third.is_null());

        unsafe { device_free(allocator.cast(), second) };
        let release = unsafe { &*allocator }.release_tracked().unwrap();
        assert_eq!(release.deallocated, 2);
        assert!(!release.already_released);
        assert_eq!(counts.deallocations.load(Ordering::SeqCst), 3);
        assert_eq!(counts.drains.load(Ordering::SeqCst), 1);

        let repeated = unsafe { &*allocator }.release_tracked().unwrap();
        assert!(repeated.already_released);
        assert_eq!(counts.deallocations.load(Ordering::SeqCst), 3);
        assert_eq!(counts.drains.load(Ordering::SeqCst), 1);
        unsafe { drop(Box::from_raw(allocator)) };
    }

    #[test]
    fn allocator_release_before_or_after_value_free_settles_each_owner_once() {
        use std::sync::atomic::Ordering;

        let (release_first, first_counts) = lifecycle_allocator(false);
        let value = unsafe { device_alloc(release_first.cast(), 64) };
        assert!(!value.is_null());
        unsafe { &*release_first }.release_tracked().unwrap();
        // ORT must not use the value after releasing its allocator. A late
        // defensive Free is nevertheless harmless while the factory retains
        // the closed adapter.
        unsafe { device_free(release_first.cast(), value) };
        assert_eq!(first_counts.deallocations.load(Ordering::SeqCst), 1);
        assert!(unsafe { device_alloc(release_first.cast(), 64) }.is_null());
        unsafe { drop(Box::from_raw(release_first)) };

        let (free_first, second_counts) = lifecycle_allocator(false);
        let value = unsafe { device_alloc(free_first.cast(), 64) };
        unsafe { device_free(free_first.cast(), value) };
        let release = unsafe { &*free_first }.release_tracked().unwrap();
        assert_eq!(release.deallocated, 0);
        assert_eq!(second_counts.deallocations.load(Ordering::SeqCst), 1);
        assert_eq!(second_counts.drains.load(Ordering::SeqCst), 1);
        unsafe { drop(Box::from_raw(free_first)) };
    }

    #[test]
    fn allocator_error_path_attempts_every_owner_and_drains_once() {
        use std::sync::atomic::Ordering;

        let (allocator, counts) = lifecycle_allocator(true);
        assert!(!unsafe { device_alloc(allocator.cast(), 64) }.is_null());
        assert!(!unsafe { device_alloc(allocator.cast(), 128) }.is_null());

        let error = unsafe { &*allocator }
            .release_tracked()
            .expect_err("injected deallocation failures must be reported");
        assert!(error.contains("attempted 2 tracked deallocation(s)"));
        assert_eq!(counts.deallocations.load(Ordering::SeqCst), 2);
        assert_eq!(counts.drains.load(Ordering::SeqCst), 1);

        let repeated = unsafe { &*allocator }.release_tracked().unwrap();
        assert!(repeated.already_released);
        assert_eq!(counts.deallocations.load(Ordering::SeqCst), 2);
        assert_eq!(counts.drains.load(Ordering::SeqCst), 1);
        unsafe { drop(Box::from_raw(allocator)) };
    }

    // ─── Stream adapter tests ────────────────────────────────────────────────

    #[test]
    fn device_sync_stream_flush_succeeds() {
        let ep: Box<dyn ExecutionProvider + Send> = Box::new(MockGpuEp);
        let shared = Arc::new(Mutex::new(ep));
        let stream = DeviceSyncStream::new_shared(shared, ptr::null_mut());
        let stream_ptr = Box::into_raw(stream);

        let status = unsafe { stream_flush(stream_ptr.cast()) };
        assert!(status.is_null());

        unsafe { stream_release(stream_ptr.cast()) };
    }

    #[test]
    fn device_sync_stream_null_flush_fails() {
        let status = unsafe { stream_flush(ptr::null_mut()) };
        let _ = status;
    }

    #[test]
    fn device_sync_stream_get_handle_returns_null_for_mock() {
        let ep: Box<dyn ExecutionProvider + Send> = Box::new(MockGpuEp);
        let shared = Arc::new(Mutex::new(ep));
        let stream = DeviceSyncStream::new_shared(shared, ptr::null_mut());
        let stream_ptr = Box::into_raw(stream);

        let handle = unsafe { stream_get_handle(stream_ptr.cast()) };
        assert!(handle.is_null(), "mock stream has no native handle");

        unsafe { stream_release(stream_ptr.cast()) };
    }

    #[test]
    fn device_sync_stream_release_does_not_panic() {
        let ep: Box<dyn ExecutionProvider + Send> = Box::new(MockGpuEp);
        let shared = Arc::new(Mutex::new(ep));
        let stream = DeviceSyncStream::new_shared(shared, ptr::null_mut());
        let stream_ptr = Box::into_raw(stream);
        unsafe { stream_release(stream_ptr.cast()) };
    }

    #[test]
    fn device_sync_stream_release_null_does_not_panic() {
        // Null release must be safe.
        unsafe { stream_release(ptr::null_mut()) };
    }

    #[test]
    fn stream_release_reclaims_owned_ep_no_leak() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DROP_COUNT: AtomicUsize = AtomicUsize::new(0);

        /// An EP whose Drop increments a counter, proving the EP is reclaimed.
        struct CountingEp;

        impl Drop for CountingEp {
            fn drop(&mut self) {
                DROP_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }

        impl ExecutionProvider for CountingEp {
            fn name(&self) -> &str {
                "counting_ep"
            }
            fn device_type(&self) -> DeviceType {
                DeviceType::Cuda
            }
            fn device_id(&self) -> DeviceId {
                DeviceId::cuda(0)
            }
            fn initialize(
                &mut self,
                _config: &onnx_runtime_ep_api::provider::EpConfig,
            ) -> EpResult<()> {
                Ok(())
            }
            fn shutdown(&mut self) -> EpResult<()> {
                Ok(())
            }
            fn supports_op(
                &self,
                _op: &Node,
                _opset: u64,
                _shapes: &[Shape],
                _input_dtypes: &[DataType],
                _layouts: &[TensorLayout],
            ) -> KernelMatch {
                KernelMatch::Unsupported {
                    reason: "counting".into(),
                }
            }
            fn get_kernel(
                &self,
                _op: &Node,
                _shapes: &[Vec<usize>],
                _opset: u64,
            ) -> EpResult<Box<dyn Kernel>> {
                Err(EpError::KernelFailed("counting: no kernel".into()))
            }
            fn allocate(
                &self,
                _size: usize,
                _alignment: usize,
            ) -> EpResult<onnx_runtime_ep_api::provider::DeviceBuffer> {
                Err(EpError::OutOfMemory {
                    requested: 0,
                    available: 0,
                })
            }
            fn deallocate(
                &self,
                _buffer: onnx_runtime_ep_api::provider::DeviceBuffer,
            ) -> EpResult<()> {
                Ok(())
            }
            fn copy(
                &self,
                _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
                _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
                _size: usize,
            ) -> EpResult<()> {
                Ok(())
            }
            fn copy_async(
                &self,
                _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
                _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
                _size: usize,
            ) -> EpResult<onnx_runtime_ep_api::provider::Fence> {
                Ok(onnx_runtime_ep_api::provider::Fence::signalled())
            }
            fn sync(&self) -> EpResult<()> {
                Ok(())
            }
        }

        DROP_COUNT.store(0, Ordering::SeqCst);

        // Simulate the factory path: Box the EP, leak it, pass to stream.
        let ep: Box<dyn ExecutionProvider> = Box::new(CountingEp);
        let ep_ptr: *const dyn ExecutionProvider = Box::into_raw(ep);

        let stream = unsafe { DeviceSyncStream::new_owned(ep_ptr, ptr::null_mut()) };
        let stream_ptr = Box::into_raw(stream);

        assert_eq!(
            DROP_COUNT.load(Ordering::SeqCst),
            0,
            "EP must not be dropped yet"
        );

        // Release the stream — this must also reclaim the EP.
        unsafe { stream_release(stream_ptr.cast()) };

        assert_eq!(
            DROP_COUNT.load(Ordering::SeqCst),
            1,
            "stream_release must drop the owned EP exactly once (leak regression)"
        );
    }

    // ─── Hardware type → memory device type mapping ─────────────────────────

    #[test]
    fn hardware_type_to_memory_maps_correctly() {
        assert_eq!(
            hardware_type_to_memory_device_type(ort::OrtHardwareDeviceType_GPU),
            ort::OrtMemoryInfoDeviceType_GPU
        );
        assert_eq!(
            hardware_type_to_memory_device_type(ort::OrtHardwareDeviceType_NPU),
            ort::OrtMemoryInfoDeviceType_NPU
        );
        assert_eq!(
            hardware_type_to_memory_device_type(ort::OrtHardwareDeviceType_CPU),
            ort::OrtMemoryInfoDeviceType_CPU
        );
    }

    // ─── Generalized enumeration tests ──────────────────────────────────────

    #[test]
    fn cpu_support_enumerates_cpu_device() {
        let support = DeviceSupport::cpu_only();
        assert!(
            support.serves(ort::OrtHardwareDeviceType_CPU),
            "CPU support must enumerate CPU devices"
        );
    }

    #[test]
    fn cpu_support_does_not_enumerate_gpu_device() {
        let support = DeviceSupport::cpu_only();
        assert!(
            !support.serves(ort::OrtHardwareDeviceType_GPU),
            "CPU support must not enumerate GPU devices"
        );
    }

    #[test]
    fn gpu_support_enumerates_gpu_device() {
        let support = DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(
            support.serves(ort::OrtHardwareDeviceType_GPU),
            "GPU support must enumerate GPU devices"
        );
    }

    #[test]
    fn gpu_support_does_not_enumerate_cpu_device() {
        let support = DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(
            !support.serves(ort::OrtHardwareDeviceType_CPU),
            "GPU support must not enumerate CPU devices — fail closed"
        );
    }

    #[test]
    fn gpu_support_does_not_enumerate_npu_device() {
        let support = DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(
            !support.serves(ort::OrtHardwareDeviceType_NPU),
            "GPU support must not enumerate NPU devices — fail closed"
        );
    }

    #[test]
    fn device_support_memory_device_type_matches_hardware() {
        let cpu = DeviceSupport::cpu_only();
        assert_eq!(cpu.memory_device_type(), ort::OrtMemoryInfoDeviceType_CPU);

        let gpu = DeviceSupport::gpu("Cuda", 0x10DE);
        assert_eq!(gpu.memory_device_type(), ort::OrtMemoryInfoDeviceType_GPU);
    }

    #[test]
    fn device_support_stream_awareness_matches_config() {
        let cpu = DeviceSupport::cpu_only();
        assert!(!cpu.stream_aware, "CPU EP must not be stream-aware");

        let gpu = DeviceSupport::gpu("Cuda", 0x10DE);
        assert!(gpu.stream_aware, "GPU EP must be stream-aware");
    }

    // ─── Size-zero normalisation at the adapter boundary ─────────────────────

    /// An EP whose allocator rejects a zero-byte request, exactly like a
    /// hardened CUDA allocator that refuses `cudaMalloc(0)`. If the adapter
    /// ever stops normalising, `Alloc(0)` starts returning null and every
    /// empty-tensor model breaks.
    struct ZeroHostileEp;

    impl ExecutionProvider for ZeroHostileEp {
        fn name(&self) -> &str {
            "zero_hostile_ep"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cuda
        }
        fn device_id(&self) -> DeviceId {
            DeviceId::cuda(0)
        }
        fn initialize(
            &mut self,
            _config: &onnx_runtime_ep_api::provider::EpConfig,
        ) -> EpResult<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> EpResult<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            _op: &Node,
            _opset: u64,
            _shapes: &[Shape],
            _input_dtypes: &[DataType],
            _layouts: &[TensorLayout],
        ) -> KernelMatch {
            KernelMatch::unsupported("mock")
        }
        fn get_kernel(
            &self,
            _op: &Node,
            _shapes: &[Vec<usize>],
            _opset: u64,
        ) -> EpResult<Box<dyn Kernel>> {
            Err(EpError::KernelFailed("mock".into()))
        }

        fn allocate(
            &self,
            size: usize,
            _alignment: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::DeviceBuffer> {
            assert_ne!(
                size, 0,
                "the adapter must normalise size 0 before reaching the EP allocator"
            );
            let layout = std::alloc::Layout::from_size_align(size, 16).unwrap();
            // SAFETY: `layout` has non-zero size (asserted above).
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return Err(EpError::OutOfMemory {
                    requested: size,
                    available: 0,
                });
            }
            // SAFETY: `ptr` is live for `size` bytes with alignment 16.
            Ok(unsafe {
                onnx_runtime_ep_api::provider::DeviceBuffer::from_raw_parts(
                    ptr.cast(),
                    DeviceId::cuda(0),
                    size,
                    16,
                )
            })
        }

        fn deallocate(&self, buffer: onnx_runtime_ep_api::provider::DeviceBuffer) -> EpResult<()> {
            let ptr = buffer.as_ptr();
            let size = buffer.len();
            assert_ne!(
                size, 0,
                "Free must return the normalised size the EP was given, never 0"
            );
            if !ptr.is_null() {
                let layout = std::alloc::Layout::from_size_align(size, 16).unwrap();
                // SAFETY: same layout the matching `allocate` used.
                unsafe { std::alloc::dealloc(ptr as *mut u8, layout) };
            }
            Ok(())
        }

        fn copy(
            &self,
            _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
            _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
            _size: usize,
        ) -> EpResult<()> {
            Ok(())
        }
        fn copy_async(
            &self,
            _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
            _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
            _size: usize,
        ) -> EpResult<onnx_runtime_ep_api::provider::Fence> {
            Ok(onnx_runtime_ep_api::provider::Fence::signalled())
        }
        fn sync(&self) -> EpResult<()> {
            Ok(())
        }
    }

    fn zero_hostile_allocator() -> *mut DeviceAllocator {
        let ep_ptr = Box::into_raw(Box::new(ZeroHostileEp) as Box<dyn ExecutionProvider>);
        // SAFETY: `ep_ptr` comes from `Box::into_raw`; the allocator takes it.
        Box::into_raw(unsafe { DeviceAllocator::new_owned(ep_ptr, ptr::null()) })
    }

    #[test]
    fn normalize_alloc_size_only_rewrites_zero() {
        assert_eq!(normalize_alloc_size(0), ZERO_SIZE_ALLOC_BYTES);
        assert_eq!(normalize_alloc_size(1), 1);
        assert_eq!(normalize_alloc_size(4096), 4096);
        const {
            assert!(
                ZERO_SIZE_ALLOC_BYTES > 0,
                "the normalised size must be allocatable"
            )
        };
    }

    /// `Alloc(0)` must return a unique, non-null, freeable pointer even when
    /// the backing allocator refuses zero-byte requests — the adapter, not the
    /// allocator, owns this normalisation.
    #[test]
    fn zero_size_alloc_is_normalised_at_the_adapter_boundary() {
        let alloc_ptr = zero_hostile_allocator();

        // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
        let a = unsafe { device_alloc(alloc_ptr.cast(), 0) };
        let b = unsafe { device_alloc(alloc_ptr.cast(), 0) };
        assert!(
            !a.is_null() && !b.is_null(),
            "Alloc(0) must not return null — an alternate CUDA allocator that \
             rejects cudaMalloc(0) must not be able to regress this"
        );
        assert_ne!(a, b, "distinct zero-size allocations must not alias");

        // `deallocate` asserts the size is non-zero, so this also proves Free
        // returns the normalised size rather than the caller's 0.
        // SAFETY: both pointers came from `device_alloc` on this allocator.
        unsafe { device_free(alloc_ptr.cast(), a) };
        unsafe { device_free(alloc_ptr.cast(), b) };

        // SAFETY: reclaim the allocator created by `zero_hostile_allocator`.
        unsafe { drop(Box::from_raw(alloc_ptr)) };
    }

    /// A non-zero request must be passed through untouched.
    #[test]
    fn non_zero_alloc_size_is_passed_through_unchanged() {
        let alloc_ptr = zero_hostile_allocator();

        // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
        let p = unsafe { device_alloc(alloc_ptr.cast(), 256) };
        assert!(!p.is_null());
        let recorded = {
            // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
            let a = unsafe { &*alloc_ptr };
            a.allocations
                .lock()
                .unwrap()
                .buffers
                .get(&(p as usize))
                .unwrap()
                .len()
        };
        assert_eq!(recorded, 256);
        // SAFETY: `p` came from `device_alloc` on this allocator.
        unsafe { device_free(alloc_ptr.cast(), p) };
        // SAFETY: reclaim the allocator created by `zero_hostile_allocator`.
        unsafe { drop(Box::from_raw(alloc_ptr)) };
    }

    /// A poisoned `allocations` lock must not silently turn every later `Free`
    /// into a no-op: that is a device-memory leak, not a safe degradation.
    #[test]
    fn poisoned_allocations_lock_still_frees() {
        let alloc_ptr = zero_hostile_allocator();

        // Poison the tracking lock exactly the way a panic-in-callback would.
        {
            // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
            let a = unsafe { &*alloc_ptr };
            let poisoner = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = a.allocations.lock().unwrap();
                panic!("poison the allocations mutex");
            }));
            assert!(poisoner.is_err(), "the poisoning panic must be observed");
            assert!(a.allocations.is_poisoned(), "lock must now be poisoned");
        }

        // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
        let p = unsafe { device_alloc(alloc_ptr.cast(), 128) };
        assert!(
            !p.is_null(),
            "allocation must still succeed with a poisoned tracking lock"
        );
        let recorded = {
            // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
            let a = unsafe { &*alloc_ptr };
            a.allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .buffers
                .get(&(p as usize))
                .map(DeviceBuffer::len)
        };
        assert_eq!(
            recorded,
            Some(128),
            "the size must be recorded even through a poisoned lock, or Free can never reclaim it"
        );

        // ZeroHostileEp::deallocate would panic on a fabricated size; reaching
        // it at all proves the free path ran.
        // SAFETY: `p` came from `device_alloc` on this allocator.
        unsafe { device_free(alloc_ptr.cast(), p) };
        let still_tracked = {
            // SAFETY: `alloc_ptr` is a live `DeviceAllocator`.
            let a = unsafe { &*alloc_ptr };
            a.allocations
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .buffers
                .contains_key(&(p as usize))
        };
        assert!(
            !still_tracked,
            "Free must remove the tracking entry, proving it actually ran"
        );

        // SAFETY: reclaim the allocator created by `zero_hostile_allocator`.
        unsafe { drop(Box::from_raw(alloc_ptr)) };
    }

    // ─── Sync notification tests (#982) ──────────────────────────────────────

    #[test]
    fn stream_create_notification_yields_working_notification() {
        // A stream must be able to create a notification (leaving
        // CreateNotification null makes ORT jump through a null pointer at every
        // CPU↔device partition boundary — the #982 decoder crash).
        let ep: Box<dyn ExecutionProvider + Send> = Box::new(MockGpuEp);
        let shared = Arc::new(Mutex::new(ep));
        let stream = DeviceSyncStream::new_shared(shared, ptr::null_mut());
        let stream_ptr = Box::into_raw(stream);

        let mut notif: *mut ort::OrtSyncNotificationImpl = ptr::null_mut();
        let status = unsafe { stream_create_notification(stream_ptr.cast(), &mut notif) };
        assert!(status.is_null(), "CreateNotification must succeed");
        assert!(!notif.is_null(), "a notification must be produced");

        // Activate (producer side) and both waits (consumer side) succeed.
        assert!(unsafe { notification_activate(notif) }.is_null());
        assert!(unsafe { notification_wait_on_device(notif, ptr::null_mut()) }.is_null());
        assert!(unsafe { notification_wait_on_host(notif) }.is_null());

        unsafe { notification_release(notif) };
        unsafe { stream_release(stream_ptr.cast()) };
    }

    #[test]
    fn stream_create_notification_null_args_fail() {
        // Null stream or null out-pointer must fail cleanly, never crash.
        // (In a test binary with no host ORT API, `fail_status` yields a null
        // status — matching the existing stream null-arg tests — so we assert
        // no crash and that the out-pointer is left untouched.)
        let mut notif: *mut ort::OrtSyncNotificationImpl = ptr::null_mut();
        let _ = unsafe { stream_create_notification(ptr::null_mut(), &mut notif) };
        assert!(
            notif.is_null(),
            "null stream must not write an out-notification"
        );

        let ep: Box<dyn ExecutionProvider + Send> = Box::new(MockGpuEp);
        let shared = Arc::new(Mutex::new(ep));
        let stream = DeviceSyncStream::new_shared(shared, ptr::null_mut());
        let stream_ptr = Box::into_raw(stream);
        let _ = unsafe { stream_create_notification(stream_ptr.cast(), ptr::null_mut()) };
        unsafe { stream_release(stream_ptr.cast()) };
    }

    #[test]
    fn notification_callbacks_null_this_are_safe() {
        // Every notification callback must tolerate a null `this` without
        // crashing (the returned status is null here only because no host ORT
        // API is set in the test binary).
        let _ = unsafe { notification_activate(ptr::null_mut()) };
        let _ = unsafe { notification_wait_on_device(ptr::null_mut(), ptr::null_mut()) };
        let _ = unsafe { notification_wait_on_host(ptr::null_mut()) };
        // Null release must not panic.
        unsafe { notification_release(ptr::null_mut()) };
    }

    #[test]
    fn notification_release_does_not_free_borrowed_ep() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static DROP_COUNT: AtomicUsize = AtomicUsize::new(0);

        struct CountingEp;
        impl Drop for CountingEp {
            fn drop(&mut self) {
                DROP_COUNT.fetch_add(1, Ordering::SeqCst);
            }
        }
        impl ExecutionProvider for CountingEp {
            fn name(&self) -> &str {
                "counting_ep_notif"
            }
            fn device_type(&self) -> DeviceType {
                DeviceType::Cuda
            }
            fn device_id(&self) -> DeviceId {
                DeviceId::cuda(0)
            }
            fn initialize(
                &mut self,
                _config: &onnx_runtime_ep_api::provider::EpConfig,
            ) -> EpResult<()> {
                Ok(())
            }
            fn shutdown(&mut self) -> EpResult<()> {
                Ok(())
            }
            fn supports_op(
                &self,
                _op: &Node,
                _opset: u64,
                _shapes: &[Shape],
                _input_dtypes: &[DataType],
                _layouts: &[TensorLayout],
            ) -> KernelMatch {
                KernelMatch::Unsupported {
                    reason: "counting".into(),
                }
            }
            fn get_kernel(
                &self,
                _op: &Node,
                _shapes: &[Vec<usize>],
                _opset: u64,
            ) -> EpResult<Box<dyn Kernel>> {
                Err(EpError::KernelFailed("counting: no kernel".into()))
            }
            fn allocate(
                &self,
                _size: usize,
                _alignment: usize,
            ) -> EpResult<onnx_runtime_ep_api::provider::DeviceBuffer> {
                Err(EpError::OutOfMemory {
                    requested: 0,
                    available: 0,
                })
            }
            fn deallocate(
                &self,
                _buffer: onnx_runtime_ep_api::provider::DeviceBuffer,
            ) -> EpResult<()> {
                Ok(())
            }
            fn copy(
                &self,
                _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
                _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
                _size: usize,
            ) -> EpResult<()> {
                Ok(())
            }
            fn copy_async(
                &self,
                _src: &onnx_runtime_ep_api::provider::DeviceBuffer,
                _dst: &mut onnx_runtime_ep_api::provider::DeviceBuffer,
                _size: usize,
            ) -> EpResult<onnx_runtime_ep_api::provider::Fence> {
                Ok(onnx_runtime_ep_api::provider::Fence::signalled())
            }
            fn sync(&self) -> EpResult<()> {
                Ok(())
            }
        }

        DROP_COUNT.store(0, Ordering::SeqCst);

        let ep: Box<dyn ExecutionProvider + Send> = Box::new(CountingEp);
        let shared = Arc::new(Mutex::new(ep));
        let stream = DeviceSyncStream::new_shared(shared, ptr::null_mut());
        let stream_ptr = Box::into_raw(stream);

        let mut notif: *mut ort::OrtSyncNotificationImpl = ptr::null_mut();
        let status = unsafe { stream_create_notification(stream_ptr.cast(), &mut notif) };
        assert!(status.is_null());

        // Releasing the notification must NOT drop the EP — it only borrows it.
        unsafe { notification_release(notif) };
        assert_eq!(
            DROP_COUNT.load(Ordering::SeqCst),
            0,
            "notification_release must not free the borrowed EP"
        );

        // The stream still owns its Arc; dropping it here releases the last ref.
        unsafe { stream_release(stream_ptr.cast()) };
        assert_eq!(
            DROP_COUNT.load(Ordering::SeqCst),
            1,
            "EP is freed exactly once, when the owning stream/Arc is released"
        );
    }
}
