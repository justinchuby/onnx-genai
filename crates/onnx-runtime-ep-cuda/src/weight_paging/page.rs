use super::config::{zero_copy_no_readonly, zero_copy_prefault};

use std::any::Any;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::sys;
use cudarc::driver::sys::CUdeviceptr;
use onnx_runtime_ep_api::{
    LazyDeviceWeightBinder, LazyWeight, MmapRegionSource, WeightHandleError,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_memory_api::AllocationReleaseState;

use crate::runtime::{CopyCompleted, CudaRuntime, FailedHtodCompletion, PinnedStaging, raw_ptr};
use onnx_runtime_cuda_memory::deferred_release::{
    CudaDeferredReleaseQueue, DeferredActionOutcome, DeferredReleaseAction, RetainedOwnership,
};

use super::*;

/// A live VRAM residency page for one offloaded weight tensor.
///
/// Owns a single device allocation holding the tensor's canonical compressed
/// bytes and frees it exactly once on drop. The address is a CUDA device
/// pointer — never dereferenced on the host — exposed through [`Self::device_ptr`]
/// for a consuming kernel's `TensorView`.
pub struct CudaWeightPage {
    pub(super) runtime: Arc<CudaRuntime>,
    /// The context-owned queue that performs this page's final release after
    /// both stream tails. `None` only for pages built by a direct-upload caller
    /// that owns its own ordering (the pre-Phase-4 compatibility path).
    pub(super) queue: Option<Arc<CudaDeferredReleaseQueue>>,
    pub(super) allocation: WeightAllocation,
    pub(super) ptr: CUdeviceptr,
    pub(super) len: usize,
    pub(super) dtype: DataType,
    pub(super) shape: Vec<usize>,
}

pub(super) enum WeightAllocation {
    Runtime,
    Retired,
    /// A cold weight read in place from host-mapped memory (#864 zero-copy
    /// hybrid). `ptr` is a `cuMemHostGetDevicePointer` over a
    /// `cuMemHostRegister(READ_ONLY|DEVICEMAP)` region of the weight mmap; no
    /// VRAM is owned, so Drop frees nothing. Unregistration is owned by the
    /// residency's [`HostMapRegistry`], which outlives every page it hands out.
    HostMapped,
    Vmm {
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        allowance: onnx_runtime_memory_governor::MappedAllowance,
        /// When `true`, this page occupies a per-key **stable virtual address
        /// slot** (issue #716). Its Drop unmaps the physical granules but KEEPS
        /// the reserved VA live so the next page-in of the same key reuses the
        /// identical device pointer a captured CUDA graph baked into its nodes.
        /// The VA itself is reclaimed by the arena reservation's Drop at model
        /// unload. When `false`, this is a transient (bypassed) page on its own
        /// throwaway VA, freed outright on Drop — it is never baked into a
        /// captured graph, so no stable address is required.
        stable_slot: bool,
        /// Release state of the stable slot this page occupies, when it has
        /// one. The slot is marked pending while its deferred decommit is in
        /// flight and is only reusable again once that decommit terminally
        /// completes; a decommit that quarantines poisons the slot instead.
        slot_state: Option<Arc<SlotOperationState>>,
    },
}

/// Whether a stable weight slot may be accessed or mapped again.
///
/// A slot's virtual address is baked into captured graphs, so remapping it
/// while its previous physical decommit is still in flight would let a page-in
/// race a release over one address. A pinned-page diagnostic refill also writes
/// that same address after dropping the residency lock. The slot therefore
/// carries explicit state: lookups, refills, and page-ins fail closed unless the
/// slot is idle.
#[derive(Debug, Default)]
pub(crate) struct SlotOperationState {
    pub(super) state: std::sync::atomic::AtomicU8,
}

/// What a stable slot is currently doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotStatus {
    /// No release is in flight; the slot may be mapped again.
    Idle,
    /// A deferred decommit of this slot has not terminally completed.
    Pending,
    /// A decommit of this slot did not complete; its physical ownership is
    /// retained and the address must never be mapped again.
    Poisoned,
}

impl SlotOperationState {
    const IDLE: u8 = 0;
    const PENDING: u8 = 1;
    const POISONED: u8 = 2;

    pub(crate) fn status(&self) -> SlotStatus {
        match self.state.load(Ordering::Acquire) {
            Self::PENDING => SlotStatus::Pending,
            Self::POISONED => SlotStatus::Poisoned,
            _ => SlotStatus::Idle,
        }
    }

    /// Claim the slot for an operation that must finish outside the residency
    /// lock. Returns `false` when another operation is pending or the slot is
    /// poisoned.
    pub(super) fn begin_pending(&self) -> bool {
        self.state
            .compare_exchange(
                Self::IDLE,
                Self::PENDING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Claim the slot for a deferred release.
    pub(super) fn begin_release(&self) -> bool {
        self.begin_pending()
    }

    /// Claim the slot before a pinned refill drops the residency lock.
    pub(super) fn begin_refill(&self) -> bool {
        self.begin_pending()
    }

    /// A pending operation completed with valid slot contents.
    pub(super) fn finish_pending(&self) {
        let _ = self.state.compare_exchange(
            Self::PENDING,
            Self::IDLE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    /// The deferred release completed; the address may be mapped again.
    pub(super) fn finish_release(&self) {
        self.finish_pending();
    }

    /// A refill completed successfully, was not submitted, or terminally
    /// completed before reporting an error. In all three cases no copy can
    /// still mutate the address and its contents remain valid.
    pub(super) fn finish_refill(&self) {
        self.finish_pending();
    }

    /// A pending operation did not complete. The slot is never reusable.
    pub(super) fn poison(&self) {
        self.state.store(Self::POISONED, Ordering::Release);
    }
}

/// A reserved-once virtual address slot backing a paged weight `key` (issue
/// #716). The physical granules under `va` are mapped on page-in and unmapped
/// on eviction, but the `va` itself persists for the residency's lifetime so a
/// captured graph that baked this pointer keeps reading the current physical
/// mapping across repeated page-ins.
#[derive(Clone, Debug)]
pub(super) struct StableWeightSlot {
    pub(super) va: CUdeviceptr,
    pub(super) len: usize,
    /// Shared with every page that occupies this slot, so a page-in can see
    /// that the previous page's decommit has not finished.
    pub(super) state: Arc<SlotOperationState>,
}

/// A weight page's device memory, released after both stream tails.
///
/// The action owns everything the release needs — runtime, allocator,
/// allowance, and the slot state — so the queue can hold it across provider
/// teardown. Nothing here waits: ordering is the queue's recorded events.
#[derive(Debug)]
pub(super) enum WeightReleaseAction {
    /// A raw `CudaRuntime::alloc_raw` page.
    Runtime {
        runtime: Arc<CudaRuntime>,
        ptr: CUdeviceptr,
        len: usize,
    },
    /// A transient VMM page on its own throwaway virtual address.
    VmmSpan {
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        allowance: onnx_runtime_memory_governor::MappedAllowance,
        ptr: CUdeviceptr,
        len: usize,
    },
    /// A persistent stable-VA slot: the physical granules are decommitted and
    /// the address is kept for the captured graph that baked it.
    VmmSlot {
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        allowance: onnx_runtime_memory_governor::MappedAllowance,
        ptr: CUdeviceptr,
        len: usize,
        slot_state: Option<Arc<SlotOperationState>>,
    },
    /// A duplicate or already-poisoned stable-slot release. Nothing may touch
    /// the address again, so retain the exact allocator/allowance/slot state.
    RetainedVmmSlot {
        allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
        allowance: onnx_runtime_memory_governor::MappedAllowance,
        ptr: CUdeviceptr,
        len: usize,
        slot_state: Option<Arc<SlotOperationState>>,
    },
}

impl WeightReleaseAction {
    pub(super) fn bytes(&self) -> u64 {
        match self {
            Self::Runtime { len, .. }
            | Self::VmmSpan { len, .. }
            | Self::VmmSlot { len, .. }
            | Self::RetainedVmmSlot { len, .. } => *len as u64,
        }
    }

    pub(super) fn poison_slot(&self) {
        match self {
            Self::VmmSlot {
                slot_state: Some(state),
                ..
            }
            | Self::RetainedVmmSlot {
                slot_state: Some(state),
                ..
            } => state.poison(),
            _ => {}
        }
    }

    /// Refund the weight allowance and the global mapped counter by the bytes a
    /// release **actually** unmapped.
    pub(super) fn refund(allowance: &onnx_runtime_memory_governor::MappedAllowance, unmapped: u64) {
        if unmapped == 0 {
            return;
        }
        allowance.unmap(unmapped);
        let _ = GLOBAL_WEIGHT_MAPPED_BYTES.try_update(
            Ordering::Relaxed,
            Ordering::Relaxed,
            |current| Some(current.saturating_sub(unmapped)),
        );
    }

    pub(super) fn run(self) -> DeferredActionOutcome {
        let free_start = std::time::Instant::now();
        let outcome = self.run_inner();
        add_duration(&GLOBAL_VRAM_FREE_NS, free_start.elapsed());
        outcome
    }

    pub(super) fn run_inner(self) -> DeferredActionOutcome {
        match self {
            Self::Runtime { runtime, ptr, len } => {
                // SAFETY: `ptr` came from this runtime's `alloc_raw` for this
                // page and is freed exactly once, here, after the fences the
                // queue recorded have completed.
                match unsafe { runtime.free_raw(ptr) } {
                    Ok(()) => DeferredActionOutcome::released(0),
                    Err(error) => {
                        let detail =
                            format!("cuMemFree of a {len} byte weight page failed: {error}");
                        DeferredActionOutcome::quarantined(
                            AllocationReleaseState::Quarantined,
                            0,
                            detail.clone(),
                            Some(RetainedOwnership {
                                bytes: len as u64,
                                detail,
                                keep_alive: Box::new((runtime, ptr, len)),
                            }),
                        )
                    }
                }
            }
            Self::VmmSpan {
                allocator,
                allowance,
                ptr,
                len,
            } => {
                let Some(ptr) = NonNull::new(ptr as *mut u8) else {
                    return DeferredActionOutcome::released(0);
                };
                // SAFETY: the span was allocated by this arena for this page and
                // is released exactly once.
                let outcome = unsafe {
                    onnx_runtime_memory_api::DeviceAllocator::release(
                        allocator.as_ref(),
                        ptr,
                        len,
                        WEIGHT_SLOT_ALIGN,
                    )
                };
                match outcome {
                    onnx_runtime_memory_api::AllocationReleaseOutcome::Complete { accounting } => {
                        Self::refund(&allowance, accounting.unmapped_bytes);
                        DeferredActionOutcome::released(accounting.unmapped_bytes)
                    }
                    onnx_runtime_memory_api::AllocationReleaseOutcome::Quarantined {
                        accounting,
                        residual,
                    } => {
                        // Refund only what really became unmapped; the residual
                        // stays charged and its allocator stays pinned.
                        Self::refund(&allowance, accounting.unmapped_bytes);
                        DeferredActionOutcome::quarantined(
                            residual.state,
                            accounting.unmapped_bytes,
                            format!(
                                "{} ({} byte(s) retained at {:#x})",
                                residual.reason, residual.retained_bytes, residual.address
                            ),
                            Some(RetainedOwnership {
                                bytes: residual.retained_bytes,
                                detail: String::from("transient VMM weight page"),
                                keep_alive: Box::new((allocator, allowance)),
                            }),
                        )
                    }
                    onnx_runtime_memory_api::AllocationReleaseOutcome::Failed { failure } => {
                        DeferredActionOutcome::quarantined(
                            AllocationReleaseState::Quarantined,
                            0,
                            failure.to_string(),
                            Some(RetainedOwnership {
                                bytes: len as u64,
                                detail: String::from("transient VMM weight page"),
                                keep_alive: Box::new((allocator, allowance)),
                            }),
                        )
                    }
                }
            }
            Self::VmmSlot {
                allocator,
                allowance,
                ptr,
                len,
                slot_state,
            } => {
                let Some(ptr) = NonNull::new(ptr as *mut u8) else {
                    if let Some(state) = slot_state.as_ref() {
                        state.finish_release();
                    }
                    return DeferredActionOutcome::released(0);
                };
                let outcome = allocator.decommit_allocation_range_outcome(ptr, len, 0, len);
                match outcome {
                    Ok(crate::vmm_allocator::DecommitOutcome::Complete { accounting }) => {
                        Self::refund(&allowance, accounting.unmapped_bytes);
                        // Only a terminally complete decommit reopens the slot.
                        if let Some(state) = slot_state.as_ref() {
                            state.finish_release();
                        }
                        if accounting.quarantined_owned_bytes == 0 {
                            DeferredActionOutcome::released(accounting.unmapped_bytes)
                        } else {
                            DeferredActionOutcome::quarantined(
                                AllocationReleaseState::Quarantined,
                                accounting.unmapped_bytes,
                                format!(
                                    "stable-slot decommit unmapped successfully but retained {} \
                                     byte(s) of quarantined physical handles",
                                    accounting.quarantined_owned_bytes
                                ),
                                Some(RetainedOwnership {
                                    bytes: accounting.quarantined_owned_bytes,
                                    detail: String::from(
                                        "stable-VA weight-slot physical-handle quarantine",
                                    ),
                                    keep_alive: Box::new((allocator, allowance)),
                                }),
                            )
                        }
                    }
                    Ok(crate::vmm_allocator::DecommitOutcome::RolledBack { reason }) => {
                        // Nothing was unmapped and nothing is refunded: the
                        // mapping is exactly as it was, so the slot keeps its
                        // physical bytes and must not be paged in over.
                        if let Some(state) = slot_state.as_ref() {
                            state.poison();
                        }
                        DeferredActionOutcome::quarantined(
                            AllocationReleaseState::Quarantined,
                            0,
                            format!("stable-slot decommit rolled back: {reason}"),
                            Some(RetainedOwnership {
                                bytes: len as u64,
                                detail: String::from("stable-VA weight slot"),
                                keep_alive: Box::new((allocator, allowance)),
                            }),
                        )
                    }
                    Ok(crate::vmm_allocator::DecommitOutcome::Quarantined {
                        accounting,
                        residual,
                        reason,
                    }) => {
                        Self::refund(&allowance, accounting.unmapped_bytes);
                        if let Some(state) = slot_state.as_ref() {
                            state.poison();
                        }
                        DeferredActionOutcome::quarantined(
                            residual.state,
                            accounting.unmapped_bytes,
                            format!(
                                "stable-slot decommit quarantined: {reason} ({} byte(s) retained \
                                 at {:#x})",
                                residual.retained_bytes, residual.address
                            ),
                            Some(RetainedOwnership {
                                bytes: residual.retained_bytes,
                                detail: String::from("stable-VA weight slot"),
                                keep_alive: Box::new((allocator, allowance)),
                            }),
                        )
                    }
                    Err(error) => {
                        if let Some(state) = slot_state.as_ref() {
                            state.poison();
                        }
                        DeferredActionOutcome::quarantined(
                            AllocationReleaseState::Quarantined,
                            0,
                            format!("stable-slot decommit refused: {error}"),
                            Some(RetainedOwnership {
                                bytes: len as u64,
                                detail: String::from("stable-VA weight slot"),
                                keep_alive: Box::new((allocator, allowance)),
                            }),
                        )
                    }
                }
            }
            Self::RetainedVmmSlot {
                allocator,
                allowance,
                ptr,
                len,
                slot_state,
            } => DeferredActionOutcome::quarantined(
                AllocationReleaseState::Quarantined,
                0,
                format!("stable weight slot at {ptr:#x} already had a pending or poisoned release"),
                Some(RetainedOwnership {
                    bytes: len as u64,
                    detail: String::from("duplicate stable-VA weight-slot release"),
                    keep_alive: Box::new((allocator, allowance, slot_state)),
                }),
            ),
        }
    }
}

/// The queue-side wrapper for one weight page release.
#[derive(Debug)]
pub(super) struct WeightPageRelease {
    /// `None` only after `execute` consumed it.
    pub(super) action: Option<WeightReleaseAction>,
}

impl DeferredReleaseAction for WeightPageRelease {
    fn execute(mut self: Box<Self>) -> DeferredActionOutcome {
        let Some(action) = self.action.take() else {
            return DeferredActionOutcome::quarantined(
                AllocationReleaseState::Quarantined,
                0,
                "a weight page release ran without its action",
                None,
            );
        };
        action.run()
    }

    fn label(&self) -> &'static str {
        "weight page"
    }

    fn bytes(&self) -> u64 {
        self.action.as_ref().map_or(0, WeightReleaseAction::bytes)
    }
}

impl Drop for WeightPageRelease {
    /// An abandoned release retains everything: the allocator, the allowance,
    /// the address, and the slot state stay owned, and the slot stays pending
    /// so nothing pages in over it.
    fn drop(&mut self) {
        if let Some(action) = self.action.take() {
            eprintln!(
                "cuda_ep: WARNING: a deferred weight page release of {} byte(s) was abandoned; \
                 its device memory is retained rather than freed",
                action.bytes()
            );
            action.poison_slot();
            std::mem::forget(action);
        }
    }
}

impl CudaWeightPage {
    /// Install the context-owned deferred release queue.
    ///
    /// Pages built by the residency and the pager always carry one, so their
    /// `Drop` hands the release to the queue instead of draining both streams.
    pub fn with_deferred_release_queue(mut self, queue: Arc<CudaDeferredReleaseQueue>) -> Self {
        self.queue = Some(queue);
        self
    }

    /// Turn this page's allocation into a deferred release action.
    pub(super) fn take_release_action(&mut self) -> Option<WeightReleaseAction> {
        let allocation = std::mem::replace(&mut self.allocation, WeightAllocation::Retired);
        match allocation {
            WeightAllocation::Retired => None,
            WeightAllocation::HostMapped => {
                // The device pointer aliases host-mapped memory owned and
                // unregistered by the residency's `HostMapRegistry`. Nothing to
                // free here; never assert (reachable from Drop).
                None
            }
            WeightAllocation::Runtime => Some(WeightReleaseAction::Runtime {
                runtime: Arc::clone(&self.runtime),
                ptr: self.ptr,
                len: self.len,
            }),
            WeightAllocation::Vmm {
                allocator,
                allowance,
                stable_slot,
                slot_state,
            } => {
                if stable_slot {
                    // Claim the slot before the release is queued, so a page-in
                    // between here and terminal completion fails closed instead
                    // of remapping an address whose decommit is in flight.
                    if let Some(state) = slot_state.as_ref()
                        && !state.begin_release()
                    {
                        eprintln!(
                            "cuda_ep: WARNING: a stable weight slot at {:#x} already has an \
                             unfinished release; retaining this page's physical granules rather \
                             than decommitting them twice",
                            self.ptr
                        );
                        return Some(WeightReleaseAction::RetainedVmmSlot {
                            allocator,
                            allowance,
                            ptr: self.ptr,
                            len: self.len,
                            slot_state,
                        });
                    }
                    Some(WeightReleaseAction::VmmSlot {
                        allocator,
                        allowance,
                        ptr: self.ptr,
                        len: self.len,
                        slot_state,
                    })
                } else {
                    Some(WeightReleaseAction::VmmSpan {
                        allocator,
                        allowance,
                        ptr: self.ptr,
                        len: self.len,
                    })
                }
            }
        }
    }

    /// Hand this page's device memory to the deferred queue.
    ///
    /// Never synchronizes a stream and never waits: the queue orders the
    /// release after completion events recorded on both the compute and copy
    /// streams. If no queue is installed (the direct-upload compatibility path)
    /// the release runs inline, exactly as it did before the queue existed.
    pub(super) fn release_allocation(&mut self) {
        let Some(action) = self.take_release_action() else {
            return;
        };
        let Some(queue) = self.queue.clone() else {
            // A raw CUDA page has no immediate-safe release path. Without the
            // provider/context queue there is no stream-ordering proof, so retain
            // the exact action rather than freeing memory that may still be in use.
            eprintln!(
                "cuda_ep: WARNING: retaining a {} byte weight page because no deferred-release \
                 queue is installed",
                action.bytes()
            );
            action.poison_slot();
            std::mem::forget(action);
            return;
        };
        let bytes = action.bytes();
        if let Err(refused) = queue.enqueue(WeightPageRelease {
            action: Some(action),
        }) {
            eprintln!(
                "cuda_ep: WARNING: the deferred release queue refused a {bytes} byte weight page \
                 release ({}); its device memory is retained rather than freed before in-flight \
                 work has finished",
                refused.rejection.name()
            );
            // Dropping the refused action retains everything it owns.
        }
    }

    pub(super) fn retire_after_stream_sync(&mut self) {
        self.release_allocation();
    }

    /// Allocate a VRAM page and copy `bytes` host→device into it. The bytes are
    /// the canonical (compressed) backing of the tensor, so the page is
    /// byte-identical to a resident upload.
    ///
    /// Provider paths use `upload_queued`, which installs release ordering before
    /// the copy starts so a copy failure is still deferred safely. This legacy
    /// entry point has no queue and therefore retains rather than prematurely
    /// freeing on failure.
    pub fn upload(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
    ) -> Result<Self, WeightHandleError> {
        Self::upload_inner(runtime, dtype, shape, bytes, None)
    }

    pub(crate) fn upload_queued(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
        queue: Arc<CudaDeferredReleaseQueue>,
    ) -> Result<Self, WeightHandleError> {
        Self::upload_inner(runtime, dtype, shape, bytes, Some(queue))
    }

    pub(super) fn upload_inner(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
        queue: Option<Arc<CudaDeferredReleaseQueue>>,
    ) -> Result<Self, WeightHandleError> {
        if bytes.is_empty() {
            return Err(WeightHandleError::MissingRegions);
        }
        let alloc_start = std::time::Instant::now();
        let ptr = runtime
            .alloc_raw(bytes.len())
            .map_err(|error| WeightHandleError::DeviceBinding(format!("VRAM alloc: {error}")))?;
        add_duration(&GLOBAL_VRAM_ALLOC_NS, alloc_start.elapsed());
        let page = Self {
            runtime: Arc::clone(runtime),
            queue,
            allocation: WeightAllocation::Runtime,
            ptr,
            len: bytes.len(),
            dtype,
            shape,
        };
        // SAFETY: `ptr` owns `bytes.len()` bytes. The queued constructor installs
        // its release queue before this copy can fail.
        let copy_start = std::time::Instant::now();
        unsafe { runtime.htod(bytes, ptr) }
            .map_err(|error| WeightHandleError::DeviceBinding(format!("H2D copy: {error}")))?;
        add_duration(&GLOBAL_HTOD_NS, copy_start.elapsed());
        GLOBAL_HTOD_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok(page)
    }

    /// Asynchronous, overlap-friendly variant of [`Self::upload`]: allocate a
    /// VRAM page and enqueue a host→device copy of `bytes` on the runtime's
    /// dedicated transfer stream, returning the page plus a **copy fence** the
    /// caller MUST order the consuming compute work after (via
    /// [`CudaRuntime::compute_wait_fence`]). Because the copy is asynchronous,
    /// the source bytes are first staged into a caller-owned page-locked buffer
    /// that MUST outlive the returned fence. Provider/test paths use the queued
    /// variant so every failure retains the same stream-ordering contract.
    pub fn upload_async(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
        staging: PinnedStaging,
    ) -> Result<(Self, u64, PinnedStaging), WeightHandleError> {
        Self::upload_async_inner(runtime, dtype, shape, bytes, staging, None)
    }

    pub(super) fn upload_async_inner(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        bytes: &[u8],
        mut staging: PinnedStaging,
        queue: Option<Arc<CudaDeferredReleaseQueue>>,
    ) -> Result<(Self, u64, PinnedStaging), WeightHandleError> {
        if bytes.is_empty() {
            return Err(WeightHandleError::MissingRegions);
        }
        if staging.len() < bytes.len() {
            return Err(WeightHandleError::InvalidResident(format!(
                "pinned staging buffer is too small: {} < {}",
                staging.len(),
                bytes.len()
            )));
        }
        let alloc_start = std::time::Instant::now();
        let ptr = runtime
            .alloc_raw(bytes.len())
            .map_err(|error| WeightHandleError::DeviceBinding(format!("VRAM alloc: {error}")))?;
        add_duration(&GLOBAL_VRAM_ALLOC_NS, alloc_start.elapsed());
        staging.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
        // Own the VRAM `ptr` before enqueuing the copy. When a queue was supplied,
        // any error below drops `page` into deferred release. The pinned staging
        // remains owned by this function and is returned on success so it can
        // keep the source alive until the fence completes.
        let page = Self {
            runtime: Arc::clone(runtime),
            queue,
            allocation: WeightAllocation::Runtime,
            ptr,
            len: bytes.len(),
            dtype,
            shape,
        };
        // SAFETY: `dst` (`ptr`) owns `len` bytes; the async source is pinned
        // staging owned by the caller until the returned fence is awaited.
        let staged = &staging.as_slice()[..bytes.len()];
        let copy_start = std::time::Instant::now();
        unsafe { runtime.htod_async(staged, ptr) }.map_err(|error| {
            WeightHandleError::DeviceBinding(format!("async H2D copy: {error}"))
        })?;
        let fence = runtime
            .record_copy_fence()
            .map_err(|error| WeightHandleError::DeviceBinding(format!("copy fence: {error}")))?;
        add_duration(&GLOBAL_HTOD_NS, copy_start.elapsed());
        GLOBAL_HTOD_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        Ok((page, fence, staging))
    }

    /// Asynchronous upload from an already-filled pinned staging buffer.
    ///
    /// The live weight-offload path uses this to copy directly from the package
    /// mmap into reusable pinned staging, avoiding the failure mode where every
    /// page-in first rebuilt a throwaway owned host tensor.
    pub fn upload_staged_async(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        len: usize,
        staging: PinnedStaging,
    ) -> Result<(Self, u64, PinnedStaging, CopyCompleted), WeightHandleError> {
        Self::upload_staged_async_inner(runtime, dtype, shape, len, staging, None)
    }

    pub(crate) fn upload_staged_async_queued(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        len: usize,
        staging: PinnedStaging,
        queue: Arc<CudaDeferredReleaseQueue>,
    ) -> Result<(Self, u64, PinnedStaging, CopyCompleted), WeightHandleError> {
        Self::upload_staged_async_inner(runtime, dtype, shape, len, staging, Some(queue))
    }

    pub(super) fn upload_staged_async_inner(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        shape: Vec<usize>,
        len: usize,
        staging: PinnedStaging,
        queue: Option<Arc<CudaDeferredReleaseQueue>>,
    ) -> Result<(Self, u64, PinnedStaging, CopyCompleted), WeightHandleError> {
        if len == 0 {
            return Err(WeightHandleError::MissingRegions);
        }
        if staging.len() < len {
            return Err(WeightHandleError::InvalidResident(format!(
                "pinned staging buffer is too small: {} < {}",
                staging.len(),
                len
            )));
        }
        let alloc_start = std::time::Instant::now();
        let ptr = runtime
            .alloc_raw(len)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("VRAM alloc: {error}")))?;
        add_duration(&GLOBAL_VRAM_ALLOC_NS, alloc_start.elapsed());
        let page = Self {
            runtime: Arc::clone(runtime),
            queue,
            allocation: WeightAllocation::Runtime,
            ptr,
            len,
            dtype,
            shape,
        };
        let staged = &staging.as_slice()[..len];
        let (copy_ms, completed) = match unsafe { runtime.htod_async_elapsed_ms(staged, ptr) } {
            Ok(result) => result,
            Err(error) => {
                let (detail, completion) = error.into_parts();
                let error =
                    WeightHandleError::DeviceBinding(format!("measured H2D copy: {detail}"));
                match completion {
                    FailedHtodCompletion::NotSubmitted => return Err(error),
                    FailedHtodCompletion::Completed(_) => return Err(error),
                    FailedHtodCompletion::MayBeInFlight => {
                        quarantine_in_flight_fill(Box::new((page, staging)));
                        return Err(WeightHandleError::DeviceBinding(format!(
                            "{error}; destination and staging source were quarantined because \
                             copy-stream completion could not be established"
                        )));
                    }
                }
            }
        };
        GLOBAL_HTOD_NS.fetch_add((copy_ms * 1_000_000.0) as u64, Ordering::Relaxed);
        GLOBAL_HTOD_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        Ok((page, 0, staging, completed))
    }

    /// Opaque device pointer to the paged bytes, for a kernel `TensorView`.
    pub fn device_ptr(&self) -> *const std::ffi::c_void {
        raw_ptr(self.ptr)
    }

    /// Number of canonical bytes resident in this VRAM page.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the page is empty (never true for a validated binding).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Canonical element type of the paged tensor.
    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Canonical shape of the paged tensor.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

pub(crate) fn fill_staging_from_regions(
    weight: &LazyWeight,
    source: &dyn MmapRegionSource,
    staging: &mut PinnedStaging,
) -> Result<(), WeightHandleError> {
    let total = weight.region_bytes_len();
    if total == 0 {
        return Err(WeightHandleError::MissingRegions);
    }
    if staging.len() < total {
        return Err(WeightHandleError::InvalidResident(format!(
            "pinned staging buffer is too small: {} < {}",
            staging.len(),
            total
        )));
    }
    let mut offset = 0usize;
    for region in &weight.regions {
        let bytes = source.region_bytes(region)?;
        if bytes.len() != region.len {
            return Err(WeightHandleError::DeviceBinding(format!(
                "region source returned {} bytes for a {}-byte region",
                bytes.len(),
                region.len
            )));
        }
        let end = offset.checked_add(bytes.len()).ok_or_else(|| {
            WeightHandleError::InvalidResident("staging byte count overflow".into())
        })?;
        staging.as_mut_slice()[offset..end].copy_from_slice(bytes);
        offset = end;
    }
    GLOBAL_STAGING_FILL_CALLS.fetch_add(1, Ordering::Relaxed);
    GLOBAL_STAGING_FILL_REGIONS.fetch_add(weight.regions.len() as u64, Ordering::Relaxed);
    GLOBAL_STAGING_FILL_BYTES.fetch_add(total as u64, Ordering::Relaxed);
    Ok(())
}

impl std::fmt::Debug for CudaWeightPage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaWeightPage")
            .field("len", &self.len)
            .field("dtype", &self.dtype)
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

impl Drop for CudaWeightPage {
    /// Hand the page's device memory to the deferred release queue.
    ///
    /// This used to drain the compute and copy streams here, in `Drop`, so that
    /// a VMM unmap could not race a kernel still reading the page. It now
    /// enqueues instead: the queue records a completion event on each stream and
    /// performs the release once both have completed, so the eviction that
    /// dropped this page returns immediately.
    fn drop(&mut self) {
        self.release_allocation();
    }
}

/// CUDA Phase-3b device binder: pages one offloaded weight tensor into VRAM.
///
/// Copies the canonical compressed region bytes host→device, so the device page
/// is byte-identical to the resident tensor a stock EP would upload.
pub struct CudaWeightPager<'a, S: MmapRegionSource + ?Sized> {
    pub(super) runtime: Arc<CudaRuntime>,
    /// Deferred release queue handed to every page this pager builds.
    pub(super) queue: Option<Arc<CudaDeferredReleaseQueue>>,
    pub(super) context_scope: Option<onnx_runtime_memory_governor::MemoryContextScope>,
    pub(super) source: &'a S,
}

impl<'a, S: MmapRegionSource + ?Sized> CudaWeightPager<'a, S> {
    pub fn new(runtime: Arc<CudaRuntime>, source: &'a S) -> Self {
        // Marking here rather than at the call sites is what makes it
        // unmissable: a pager cannot exist on a runtime without that runtime
        // knowing its weights may be paged. The pages this builds are retired
        // through `free_raw`/`deallocate_span` rather than the provider's
        // `deallocate`, so the interleave cache is never told an address died
        // and must refuse to key on one. See [`crate::interleave_cache`].
        runtime.set_weights_may_be_paged();
        Self {
            runtime,
            queue: None,
            context_scope: None,
            source,
        }
    }

    /// Give the pages this pager builds the provider's deferred release queue.
    pub fn with_deferred_release_queue(mut self, queue: Arc<CudaDeferredReleaseQueue>) -> Self {
        self.queue = Some(queue);
        self
    }

    pub fn with_context_scope(
        mut self,
        scope: onnx_runtime_memory_governor::MemoryContextScope,
    ) -> Self {
        self.context_scope = Some(scope);
        self
    }
}

impl<S: MmapRegionSource + ?Sized> LazyDeviceWeightBinder for CudaWeightPager<'_, S> {
    type Binding = CudaWeightPage;

    fn bind_block_quantized_moe(
        &self,
        weight: &LazyWeight,
    ) -> Result<Self::Binding, WeightHandleError> {
        let _context_operation = self
            .context_scope
            .as_ref()
            .map(onnx_runtime_memory_governor::MemoryContextScope::enter)
            .transpose()
            .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))?;
        let total = weight.region_bytes_len();
        if total == 0 {
            return Err(WeightHandleError::MissingRegions);
        }

        // Allocate the VRAM page up front, then stream each selected region into
        // its contiguous slot. The page is owned by `CudaWeightPage` on success;
        // on any copy failure we free it before returning so no VRAM leaks.
        let ptr = self
            .runtime
            .alloc_raw(total)
            .map_err(|error| WeightHandleError::DeviceBinding(format!("VRAM alloc: {error}")))?;
        let page = CudaWeightPage {
            runtime: Arc::clone(&self.runtime),
            queue: self.queue.clone(),
            allocation: WeightAllocation::Runtime,
            ptr,
            len: total,
            dtype: weight.dtype,
            shape: weight.shape.clone(),
        };

        let mut offset: usize = 0;
        for region in &weight.regions {
            let bytes = self.source.region_bytes(region)?;
            if bytes.len() != region.len {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "region source returned {} bytes for a {}-byte region",
                    bytes.len(),
                    region.len
                )));
            }
            let dst = ptr + offset as CUdeviceptr;
            // SAFETY: `dst` lies within the `total`-byte allocation `page` owns
            // ([offset, offset + region.len) with the running sum bounded by
            // `total`); `bytes` covers exactly `region.len` bytes.
            let copy_start = std::time::Instant::now();
            unsafe { self.runtime.htod(bytes, dst) }
                .map_err(|error| WeightHandleError::DeviceBinding(format!("H2D copy: {error}")))?;
            add_duration(&GLOBAL_HTOD_NS, copy_start.elapsed());
            GLOBAL_HTOD_BYTES.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            offset += region.len;
        }

        Ok(page)
    }
}

/// Host page size assertion helper for `cuMemHostRegister` (#864). x86-64 mmap
/// bases are 4 KiB page-aligned, which `cuMemHostRegister` requires.
pub(super) const HOST_REGISTER_PAGE: usize = 4096;
pub(super) const CU_MEMHOSTREGISTER_DEVICEMAP: u32 = 0x02;
pub(super) const CU_MEMHOSTREGISTER_READ_ONLY: u32 = 0x08;

/// Owns the `cuMemHostRegister(READ_ONLY|DEVICEMAP)` registrations backing the
/// zero-copy hybrid (#864) and derives per-weight device pointers from them.
///
/// An **entire mapping** is registered in a single call the first time any cold
/// weight from it is bound. This is the critical correctness property:
/// `cuMemHostGetDevicePointer` only guarantees a device address that is
/// contiguous over the extent of **one** registration, so a weight spanning two
/// separate registrations would map to discontiguous device VAs and a kernel
/// reading it linearly would run off the end (observed as
/// `CUDA_ERROR_ILLEGAL_ADDRESS`). One registration per mapping guarantees every
/// weight in that mapping is fully covered and contiguous.
///
/// Policy / cost: registering a whole mapping page-locks its full host size
/// (the model data file). On this qwen14b-zp box that is ~16.6 GiB of a 63.8
/// GiB host with ~34 GiB free — comfortable here, but a real claim on smaller
/// hosts, which is why the hybrid is gated behind a default-OFF knob. The lock
/// is paid once at first cold touch, never per page-in.
pub(super) struct HostMapRegistry {
    /// mapping_id → (registered host base address, registered length).
    pub(super) registered: HashMap<usize, (usize, usize)>,
}

impl HostMapRegistry {
    pub(super) fn new() -> Self {
        Self {
            registered: HashMap::new(),
        }
    }

    /// Ensure the whole `mapping` is registered `READ_ONLY | DEVICEMAP` (once),
    /// then return the device pointer for `host_ptr`, which must lie inside it.
    /// Registration happens once per mapping and is never repeated, so repeated
    /// page-ins of any weight in the mapping pay nothing.
    pub(super) fn device_ptr_for(
        &mut self,
        mapping_id: usize,
        mapping: &[u8],
        host_ptr: *const u8,
    ) -> Result<CUdeviceptr, WeightHandleError> {
        if let std::collections::hash_map::Entry::Vacant(entry) = self.registered.entry(mapping_id)
        {
            let base = mapping.as_ptr();
            if (base as usize) & (HOST_REGISTER_PAGE - 1) != 0 {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "mmap base {base:p} is not {HOST_REGISTER_PAGE}-byte page aligned; \
                     cannot host-register for zero-copy"
                )));
            }
            let len = mapping.len();
            // Optional pre-fault (#864 diagnostic): the weight file is mmap'd
            // lazily, so a cold page may not be resident when we register it.
            // Touch every page on the CPU first so `cuMemHostRegister` pins the
            // real, populated physical pages rather than racing demand paging.
            if zero_copy_prefault() {
                let mut acc: u64 = 0;
                let mut off = 0usize;
                while off < len {
                    // SAFETY: `off < len` and `mapping` is a live slice.
                    acc = acc.wrapping_add(unsafe { *mapping.get_unchecked(off) } as u64);
                    off += HOST_REGISTER_PAGE;
                }
                // Prevent the loop from being optimized away.
                std::hint::black_box(acc);
            }
            let flags = if zero_copy_no_readonly() {
                CU_MEMHOSTREGISTER_DEVICEMAP
            } else {
                CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_READ_ONLY
            };
            // SAFETY: `mapping` is a live, page-aligned, read-only weight file
            // mapping owned by the executor's weight store, which outlives this
            // registry. READ_ONLY is sound because weights are immutable;
            // DEVICEMAP makes the device pointer valid. It is registered exactly
            // once per mapping_id (guarded above), so never double-registers.
            unsafe { sys::cuMemHostRegister_v2(base as *mut std::ffi::c_void, len, flags) }
                .result()
                .map_err(|error| {
                    WeightHandleError::DeviceBinding(format!(
                        "cuMemHostRegister(DEVICEMAP) of {len} bytes failed: {error}"
                    ))
                })?;
            entry.insert((base as usize, len));
            GLOBAL_HOST_REGISTERED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        }
        let mut device_ptr: CUdeviceptr = 0;
        // SAFETY: `host_ptr` lies inside the mapping registered with DEVICEMAP
        // above, so a device pointer for it exists and is contiguous over the
        // whole mapping.
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut device_ptr, host_ptr as *mut std::ffi::c_void, 0)
        }
        .result()
        .map_err(|error| {
            WeightHandleError::DeviceBinding(format!("cuMemHostGetDevicePointer failed: {error}"))
        })?;
        Ok(device_ptr)
    }
}

impl Drop for HostMapRegistry {
    fn drop(&mut self) {
        for &(base, _len) in self.registered.values() {
            // Best-effort teardown; never assert in Drop. If the mapping was
            // already torn down, unregistration failing is harmless.
            let _ = unsafe { sys::cuMemHostUnregister(base as *mut std::ffi::c_void) };
        }
    }
}

/// Outcome of a single VMM `admit_committed_span` attempt.
pub(super) enum SpanAdmit {
    /// The span was filled into VRAM. `bypass` is `true` when the page was
    /// streamed transiently (not retained in the resident set).
    Filled { bypass: bool },
    /// Zero-copy hybrid (#864) only: admission would have bypassed (transiently
    /// streamed) this span, so the caller must bind it zero-copy instead. No
    /// eviction, reservation-map, or fill happened — the reserved VA is clean.
    DeferToZeroCopy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FreshSpanCleanup {
    /// Admission failed before consuming the fresh reservation.
    CallerOwns,
    /// Rollback released or quarantined the reservation exactly once.
    Consumed,
}

#[derive(Debug)]
pub(super) struct SpanAdmitError {
    pub(super) error: WeightHandleError,
    pub(super) fresh_span: FreshSpanCleanup,
}

impl From<WeightHandleError> for SpanAdmitError {
    fn from(error: WeightHandleError) -> Self {
        Self {
            error,
            fresh_span: FreshSpanCleanup::CallerOwns,
        }
    }
}

pub(super) struct VmmFillFailure {
    pub(super) error: WeightHandleError,
    pub(super) in_flight_source: Option<Box<dyn Any + Send>>,
}

impl VmmFillFailure {
    pub(super) fn completed(error: WeightHandleError) -> Self {
        Self {
            error,
            in_flight_source: None,
        }
    }

    pub(super) fn may_be_in_flight(error: WeightHandleError, source: Box<dyn Any + Send>) -> Self {
        Self {
            error,
            in_flight_source: Some(source),
        }
    }
}

pub(super) trait IntoVmmFillResult {
    fn into_vmm_fill_result(self) -> Result<(), VmmFillFailure>;
}

impl IntoVmmFillResult for Result<(), WeightHandleError> {
    fn into_vmm_fill_result(self) -> Result<(), VmmFillFailure> {
        self.map_err(VmmFillFailure::completed)
    }
}

impl IntoVmmFillResult for Result<(), VmmFillFailure> {
    fn into_vmm_fill_result(self) -> Result<(), VmmFillFailure> {
        self
    }
}

pub(super) fn in_flight_fill_quarantine() -> &'static Mutex<Vec<Box<dyn Any + Send>>> {
    // A failed stream synchronization provides no terminal boundary at which
    // either endpoint can be destroyed. Keep both for process lifetime: this
    // deliberately outlives CUDA context teardown and therefore never runs a
    // staging-buffer or VMM-allocation destructor against a lost context.
    static QUARANTINE: OnceLock<Mutex<Vec<Box<dyn Any + Send>>>> = OnceLock::new();
    QUARANTINE.get_or_init(|| Mutex::new(Vec::new()))
}

pub(super) fn quarantine_in_flight_fill(ownership: Box<dyn Any + Send>) {
    in_flight_fill_quarantine()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(ownership);
}

#[cfg(test)]
pub(super) fn in_flight_fill_quarantine_count() -> usize {
    in_flight_fill_quarantine()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .len()
}

/// Outcome of a VMM live page-in attempt (`resident_vmm_with`) under the
/// zero-copy hybrid. Non-hybrid callers only ever observe [`VmmAdmit::Page`].
#[derive(Debug)]
pub(super) enum VmmAdmit {
    Page(Arc<CudaWeightPage>),
    /// The weight would be bypassed; the hybrid must bind it zero-copy in place
    /// rather than streaming it transiently through VRAM.
    DeferToZeroCopy,
}

impl VmmAdmit {
    /// Unwrap a page from a non-hybrid admission, which can never defer.
    pub(super) fn expect_page(self) -> Arc<CudaWeightPage> {
        match self {
            VmmAdmit::Page(page) => page,
            VmmAdmit::DeferToZeroCopy => {
                unreachable!("non-hybrid VMM admission never defers to zero-copy")
            }
        }
    }
}
