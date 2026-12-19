//! CUDA virtual memory: one contiguous device address over scattered physical
//! allocations.
//!
//! # What this is for
//!
//! ONNX Runtime's `GroupQueryAttention` wants one flat K tensor and one flat V
//! tensor. A paged KV cache does not have those, so today
//! `mirror_present_kv_to_pages` **copies** the whole thing into a contiguous
//! buffer every step.
//!
//! CUDA's virtual memory management removes the copy rather than making it
//! faster: reserve one device address range with `cuMemAddressReserve`, then
//! map separately-created physical handles into consecutive parts of it. The
//! operator sees a flat buffer; the pages behind it were never gathered.
//!
//! ONNX Runtime does ship a `PagedAttention` operator, but it is CUDA-only
//! *and* a graph operator, so a stock exported model cannot reach it. Virtual
//! contiguity works on the model as exported.
//!
//! # Measured, not assumed
//!
//! On an RTX 4060 (`nvcuda.dll`, driver API):
//!
//! ```text
//! minimum granularity:     2097152 bytes = 2 MiB
//! recommended granularity: 2097152 bytes = 2 MiB
//! reserved 1 GiB of device address space
//! mapped 2 granules from separate cuMemCreate handles
//! wrote and read 4 MiB straight across the seam: correct
//! ```
//!
//! 2 MiB is roughly a thousand tokens of one KV tensor at Llama-3-8B geometry —
//! coarse, and fine at the concurrency this project targets (#596).
//!
//! # Physical handle lifetime
//!
//! `cuMemUnmap` removes a mapping but does not free the physical memory behind
//! it; that needs `cuMemRelease` on the handle `cuMemCreate` returned. A plain
//! backing keeps handles with its reservation until release. A pooled backing
//! instead returns unmapped granule handles to a device-scoped pool, so the
//! same physical allocation can be mapped into a different reservation later.
//!
//! # Lock order
//!
//! Every lock this crate takes is listed here, outermost first. Taking them in
//! this order is what keeps the arena, the pool and the process-wide registries
//! deadlock-free; taking two of them in the opposite order is the only way to
//! break it, so the order is written down rather than inferred.
//!
//! 1. [`crate::vmm_allocator::CudaVmmAllocator`]'s arena mutex.
//! 2. `PhysicalHandlePool::authority_gate` (read), the limit-reconfiguration
//!    gate shared by every pool of one authority.
//! 3. `PhysicalHandlePool::lease_checkout`, serializing lease growth.
//! 4. `PhysicalHandlePool::state`, the pool's own handle bookkeeping.
//!
//! The process-wide `PHYSICAL_POOLS` and `PHYSICAL_POOL_AUTHORITY_GATES`
//! registries are *leaves in time* rather than in depth: they are always
//! acquired and released without any pool lock held, and never while a driver
//! call is outstanding.
//!
//! Two rules ride on top of the order:
//!
//! * **No driver call under the pool state lock.** `cuMemMap`, `cuMemUnmap`,
//!   `cuMemCreate` and `cuMemRelease` all happen with `PoolState` unlocked.
//!   The pool documents mapping as deliberately outside its mutex; release now
//!   follows the same rule so a driver stall cannot block every other checkout.
//! * **No device wait anywhere in release.** Nothing here calls
//!   `cuCtxSynchronize` or `cuStreamSynchronize`. Ordering release after
//!   in-flight work is the provider queue's job (see
//!   [`CudaVirtualBacking::with_reservation_queue`]); a whole-device
//!   synchronize inside an allocator would serialize every stream in the
//!   process to solve one allocation's problem.

use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use cudarc::driver::sys as cu;
use nxrt_memory_api::{MemoryError, MemoryRole, Tier};
use nxrt_memory_governor::{
    HolderId, MappedPhysicalCapacityToken, MemoryAuthorityId, MemoryGovernor, MemoryLease,
};
use nxrt_virtual_memory::{PhysicalMemoryAccounting, ReservationBacking, VirtualMemoryError};

use crate::release::{
    BlockAccess, DriverFault, DriverOperation, HandleDisposition, MappedBlock, ReleaseDriver,
    SpanReleaseReport, TransactionalUnmap, contiguous_runs, dispose_released_blocks, release_runs,
    unmap_runs_transactional,
};
use cudarc::driver::CudaContext;

/// Where the physical granules of a handle pool live.
///
/// Two pools that differ in `PhysicalLocation` have incompatible pool keys and
/// can never share handles: a `HostNuma` handle must never be mapped into a
/// caller that expects `Device`-backed memory, and vice versa. NUMA node
/// identity is part of the key, so two `HostNuma` pools for different nodes are
/// also incompatible.
///
/// For host-NUMA backed bytes the governor charges `Tier::Host` rather than
/// `Tier::Device`, so the oversubscription accounting stays separate from VRAM.
/// See [`PhysicalHandlePool::get_or_create_at_location`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhysicalLocation {
    /// VRAM on the numbered device.
    Device { ordinal: i32 },
    /// Host RAM on the given NUMA node, mapped into device address space via
    /// `CU_MEM_LOCATION_TYPE_HOST_NUMA`.
    HostNuma { node: i32 },
}

impl PhysicalLocation {
    fn accounting_tier(self) -> Tier {
        match self {
            Self::Device { .. } => Tier::Device,
            Self::HostNuma { .. } => Tier::Host,
        }
    }
}

// The CUDA context and the physical allocation's accounting are separate axes:
// HostNuma pools use the Device authority to validate the context, and the Host
// authority for pool sharing, admission and reclaim gates.
fn physical_pool_authority(
    governor: &dyn MemoryGovernor,
    device_ordinal: i32,
    location: PhysicalLocation,
) -> Result<MemoryAuthorityId, MemoryError> {
    let device_authority = governor.authority_id(Tier::Device);
    if device_ordinal < 0
        || device_authority.device() != nxrt_memory_api::DeviceKey::device(device_ordinal as u32)
    {
        return Err(MemoryError::InvalidRequest {
            tier: Tier::Device.name(),
            requested: 0,
            reason: "physical-handle pool CUDA device does not match the governor's Device-tier authority; use the governor for this CUDA context",
        });
    }
    Ok(governor.authority_id(location.accounting_tier()))
}

/// Device address space, backed by CUDA physical allocations.
///
/// Holds the runtime so the CUDA context is bound before every driver call —
/// the reservation and its mappings belong to a context, and touching them from
/// an unbound thread is a driver error rather than a silent wrong answer.
pub type TeardownSynchronizer = Arc<dyn Fn() -> Result<(), String> + Send + Sync>;

static TEARDOWN_CONTEXT_BIND_FAILURES: AtomicU64 = AtomicU64::new(0);
static TEARDOWN_BIND_RETAINED_RESERVATIONS: AtomicU64 = AtomicU64::new(0);
static TEARDOWN_BIND_RETAINED_ADDRESS_BYTES: AtomicU64 = AtomicU64::new(0);
static TEARDOWN_BIND_RETAINED_HANDLES: AtomicU64 = AtomicU64::new(0);

/// Process-wide diagnostics for CUDA teardown that could not bind its context.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaTeardownStats {
    /// Context-bind failures observed by reservation or physical-pool teardown.
    pub context_bind_failures: u64,
    /// Address reservations retained because their context could not be bound.
    pub retained_reservations: u64,
    /// Virtual address bytes retained after context-bind failure.
    pub retained_address_bytes: u64,
    /// Physical handles retained after context-bind failure.
    pub retained_handles: u64,
}

/// Read the process-wide CUDA teardown diagnostics.
pub fn cuda_teardown_stats() -> CudaTeardownStats {
    CudaTeardownStats {
        context_bind_failures: TEARDOWN_CONTEXT_BIND_FAILURES.load(Ordering::Relaxed),
        retained_reservations: TEARDOWN_BIND_RETAINED_RESERVATIONS.load(Ordering::Relaxed),
        retained_address_bytes: TEARDOWN_BIND_RETAINED_ADDRESS_BYTES.load(Ordering::Relaxed),
        retained_handles: TEARDOWN_BIND_RETAINED_HANDLES.load(Ordering::Relaxed),
    }
}

fn note_teardown_bind_failure(reservation_bytes: usize, handles: usize) {
    TEARDOWN_CONTEXT_BIND_FAILURES.fetch_add(1, Ordering::Relaxed);
    if reservation_bytes > 0 {
        TEARDOWN_BIND_RETAINED_RESERVATIONS.fetch_add(1, Ordering::Relaxed);
        TEARDOWN_BIND_RETAINED_ADDRESS_BYTES.fetch_add(reservation_bytes as u64, Ordering::Relaxed);
    }
    TEARDOWN_BIND_RETAINED_HANDLES.fetch_add(handles as u64, Ordering::Relaxed);
}

/// A reservation teardown, detached from the reservation that owned it.
///
/// `CudaReservation::Drop` cannot wait for in-flight kernels and copies — a
/// `Drop` that blocks on a device is exactly the stall Phase 4 removes — so it
/// instead moves the *exact* address range, mapped blocks, quarantined blocks,
/// pool, and context into this ticket and hands it to a queue. The queue
/// executes it once the work that could still be reading the range has
/// completed.
///
/// # Fail-safe
///
/// Dropping a ticket without executing it **retains** everything: the address
/// range is never returned to the driver, mapped blocks are never unmapped, and
/// physical handles are never given back to a pool. That leaks; it cannot
/// hand a live mapping's address to the next `cuMemAddressReserve`.
pub struct ReservationTeardownTicket {
    base: cu::CUdeviceptr,
    len: usize,
    context: Arc<CudaContext>,
    pool: Option<Arc<PhysicalHandlePool>>,
    block_pools: HashMap<cu::CUmemGenericAllocationHandle, Arc<PhysicalHandlePool>>,
    blocks: Vec<MappedBlock>,
    quarantined: Vec<MappedBlock>,
    /// Non-pooled physical ownership only. Pool-backed handles carry their
    /// charge in the owning pool, including handles from a per-block pool.
    physical_lease: Option<MemoryLease>,
    #[cfg(any(test, feature = "gpu-tests"))]
    faults: Option<Arc<crate::release::DriverFaultPlan>>,
    /// Cleared by `execute`, so `Drop` only retains a genuinely abandoned
    /// ticket.
    armed: bool,
}

// SAFETY: the ticket owns a device address range plus plain-integer handles and
// `Send + Sync` pins, exactly like the reservation it came from. Every driver
// call it makes binds the context first.
unsafe impl Send for ReservationTeardownTicket {}
unsafe impl Sync for ReservationTeardownTicket {}

impl std::fmt::Debug for ReservationTeardownTicket {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ReservationTeardownTicket")
            .field("base", &self.base)
            .field("len", &self.len)
            .field("blocks", &self.blocks.len())
            .field("quarantined", &self.quarantined.len())
            .finish()
    }
}

/// What a reservation teardown actually did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReservationTeardownReport {
    /// Bytes whose mapping was removed.
    pub unmapped_bytes: u64,
    /// Blocks that could not be fully released and are still owned.
    pub retained_blocks: usize,
    /// Whether the address range was returned to the driver.
    pub address_range_freed: bool,
}

/// A reservation teardown together with any exact residual ownership.
#[derive(Debug)]
pub struct ReservationTeardownOutcome {
    pub report: ReservationTeardownReport,
    pub retained: Option<ReservationTeardownTicket>,
}

impl ReservationTeardownReport {
    /// Whether nothing was retained: every block released and the address range
    /// went back to the driver.
    pub const fn is_complete(&self) -> bool {
        self.retained_blocks == 0 && self.address_range_freed
    }
}

impl ReservationTeardownTicket {
    fn injected_fault(&self, operation: DriverOperation) -> Option<DriverFault> {
        #[cfg(any(test, feature = "gpu-tests"))]
        if let Some(plan) = self.faults.as_ref()
            && plan.should_fail(operation)
        {
            return Some(crate::release::DriverFaultPlan::fault(operation));
        }
        let _ = operation;
        None
    }

    fn bind_context(&self) -> Result<(), String> {
        if let Some(fault) = self.injected_fault(DriverOperation::BindContext) {
            return Err(fault.to_string());
        }
        self.context
            .bind_to_thread()
            .map_err(|error| error.to_string())
    }

    /// Bytes of address space this ticket owns.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Device address of the reserved range. Never dereferenced here.
    pub fn base(&self) -> usize {
        self.base as usize
    }

    /// Blocks still mapped into the range.
    pub fn mapped_blocks(&self) -> &[MappedBlock] {
        &self.blocks
    }

    /// Blocks whose physical handle was already retained as unreleasable.
    pub fn quarantined_blocks(&self) -> &[MappedBlock] {
        &self.quarantined
    }

    /// Whether this ticket carries residual ownership that can never be
    /// released, in which case its address range must never be returned.
    pub fn has_residual_quarantine(&self) -> bool {
        !self.quarantined.is_empty()
    }

    /// Perform the teardown.
    ///
    /// Must be called only after the work that could still be reading this
    /// range has completed; the queue that owns the ticket is responsible for
    /// that ordering. Nothing here waits on a device.
    pub fn execute_outcome(mut self) -> ReservationTeardownOutcome {
        self.armed = false;
        if let Err(error) = self.bind_context() {
            let retained = self.blocks.len() + self.quarantined.len();
            note_teardown_bind_failure(self.len, retained);
            self.armed = true;
            let _ = writeln!(
                std::io::stderr().lock(),
                "cuda_ep: WARNING: could not bind the owning CUDA context for teardown of a {} B \
                 reservation at {:#x}: {error}; retaining its address range and {retained} \
                 physical handle(s) without issuing CUDA unmap, release, or address-free calls",
                self.len,
                self.base
            );
            return ReservationTeardownOutcome {
                report: ReservationTeardownReport {
                    unmapped_bytes: 0,
                    retained_blocks: retained,
                    address_range_freed: false,
                },
                retained: Some(self),
            };
        }
        // `cuMemUnmap`/`cuMemRelease` synchronize the device, which invalidates
        // a CUDA graph capture running on *any* thread. See `capture_gate`.
        // This teardown path did not exist when #1612 added the gate, and it is
        // the one most likely to run concurrently with a capture: it is driven
        // by the deferred-release queue rather than by a caller's commit.
        let _section = crate::capture_gate::synchronizing_section();
        let mut retained_mapped = Vec::new();
        // Previously unmapped handles in quarantine never enter the refund
        // path: teardown has no proof that their physical ownership ended.
        let mut retained_unmapped = std::mem::take(&mut self.quarantined);
        let mut unmapped = 0_u64;
        let mut released = 0_u64;
        for block in std::mem::take(&mut self.blocks) {
            // SAFETY: each block was mapped by `commit` into this reservation
            // and is unmapped exactly once here.
            if self.injected_fault(DriverOperation::Unmap).is_some()
                || unsafe { cu::cuMemUnmap(self.base + block.offset as u64, block.len) }
                    != cu::CUresult::CUDA_SUCCESS
            {
                // Still mapped. The address range must not be freed under a
                // live mapping, so record it and keep the reservation.
                retained_mapped.push(block);
                continue;
            }
            unmapped = unmapped.saturating_add(block.len as u64);
            let pool = self
                .block_pools
                .get(&block.handle)
                .cloned()
                .or_else(|| self.pool.clone());
            if self.injected_fault(DriverOperation::Dispose).is_some() {
                if let Some(pool) = &pool {
                    let _ = pool.retain_unmapped_handle(block.handle);
                }
                retained_unmapped.push(block);
            } else if let Some(pool) = &pool {
                if !pool.return_after_unmap(block.handle, true).is_settled() {
                    retained_unmapped.push(block);
                } else {
                    self.block_pools.remove(&block.handle);
                }
            } else if unsafe { cu::cuMemRelease(block.handle) } != cu::CUresult::CUDA_SUCCESS {
                retained_unmapped.push(block);
            } else {
                self.block_pools.remove(&block.handle);
                released += block.len as u64;
            }
        }
        if let Some(lease) = self.physical_lease.as_mut() {
            lease.shrink(released);
        }
        let retained = retained_mapped.len() + retained_unmapped.len();
        if retained > 0 {
            // Freeing an address range that still has a live mapping, or whose
            // physical backing the driver would not release, hands the next
            // `cuMemAddressReserve` an address the driver still associates with
            // this reservation. Leaking the range is the conservative answer.
            self.blocks = retained_mapped;
            self.quarantined = retained_unmapped;
            self.armed = true;
            let _ = writeln!(
                std::io::stderr().lock(),
                "cuda_ep: WARNING: retaining a {} B CUDA reservation at {:#x}: {retained} \
                 block(s) could not be fully released, so its address range is not returned to \
                 the driver",
                self.len,
                self.base,
            );
            return ReservationTeardownOutcome {
                report: ReservationTeardownReport {
                    unmapped_bytes: unmapped,
                    retained_blocks: retained,
                    address_range_freed: false,
                },
                retained: Some(self),
            };
        }
        drop(self.physical_lease.take());
        if self.len > 0 {
            // SAFETY: `base` came from `cuMemAddressReserve` with this length
            // and every block in it has been unmapped above.
            if unsafe { cu::cuMemAddressFree(self.base, self.len) } != cu::CUresult::CUDA_SUCCESS {
                self.armed = true;
                return ReservationTeardownOutcome {
                    report: ReservationTeardownReport {
                        unmapped_bytes: unmapped,
                        retained_blocks: 0,
                        address_range_freed: false,
                    },
                    retained: Some(self),
                };
            }
        }
        let address_range_freed = self.len > 0;
        self.len = 0;
        ReservationTeardownOutcome {
            report: ReservationTeardownReport {
                unmapped_bytes: unmapped,
                retained_blocks: 0,
                address_range_freed,
            },
            retained: None,
        }
    }

    /// Compatibility adapter that deliberately leaks any exact residual ticket.
    pub fn execute(self) -> ReservationTeardownReport {
        let outcome = self.execute_outcome();
        if let Some(retained) = outcome.retained {
            Box::leak(Box::new(retained));
        }
        outcome.report
    }

    /// Retain the ticket deliberately, without touching the device.
    ///
    /// Used when the device or context is lost: the mappings and handles may
    /// still be referenced by hardware, so nothing is unmapped, nothing is
    /// released, and the address range is never returned.
    pub fn retain(mut self) -> ReservationTeardownReport {
        self.armed = false;
        let retained = self.blocks.len() + self.quarantined.len();
        let report = ReservationTeardownReport {
            unmapped_bytes: 0,
            retained_blocks: retained,
            address_range_freed: false,
        };
        Box::leak(Box::new(self));
        report
    }
}

impl Drop for ReservationTeardownTicket {
    /// Retain an abandoned ticket. Never unmaps, never frees, never waits.
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        if self.blocks.is_empty()
            && self.quarantined.is_empty()
            && self.len == 0
            && self.physical_lease.is_none()
        {
            return;
        }
        let retained = ReservationTeardownTicket {
            base: self.base,
            len: std::mem::take(&mut self.len),
            context: Arc::clone(&self.context),
            pool: self.pool.clone(),
            block_pools: std::mem::take(&mut self.block_pools),
            blocks: std::mem::take(&mut self.blocks),
            quarantined: std::mem::take(&mut self.quarantined),
            physical_lease: self.physical_lease.take(),
            #[cfg(any(test, feature = "gpu-tests"))]
            faults: self.faults.clone(),
            armed: false,
        };
        let retained = Box::leak(Box::new(retained));
        let _ = writeln!(
            std::io::stderr().lock(),
            "cuda_ep: WARNING: a CUDA reservation teardown ticket for {} B at {:#x} was abandoned \
             with {} mapped and {} quarantined block(s); its address range and physical handles \
             are retained rather than reused",
            retained.len,
            retained.base,
            retained.blocks.len(),
            retained.quarantined.len()
        );
    }
}

/// Why a deferred reservation queue refused a ticket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationEnqueueRejection {
    Closed,
    Full,
    DeviceLost,
    Refused,
}

impl ReservationEnqueueRejection {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Full => "full",
            Self::DeviceLost => "device lost",
            Self::Refused => "refused",
        }
    }
}

/// Enqueue failure that hands the **exact** ticket back.
#[derive(Debug)]
pub struct ReservationEnqueueError {
    pub rejection: ReservationEnqueueRejection,
    pub ticket: Box<ReservationTeardownTicket>,
}

/// A queue that owns reservation teardown until in-flight work has finished.
///
/// Implemented by the execution provider, which is the layer that knows about
/// streams. This crate deliberately knows only that a ticket goes in and is
/// executed later: an allocator that waited on a stream itself would serialize
/// the whole process to solve one reservation's problem.
pub trait DeferredReservationQueue: Send + Sync + std::fmt::Debug {
    /// Take ownership of `ticket`. Must not block on the device.
    fn enqueue_reservation(
        &self,
        ticket: ReservationTeardownTicket,
    ) -> Result<(), ReservationEnqueueError>;
}

#[derive(Clone)]
pub struct CudaVirtualBacking {
    context: Arc<CudaContext>,
    device_ordinal: i32,
    pool: Option<Arc<PhysicalHandlePool>>,
    teardown_synchronizer: Option<TeardownSynchronizer>,
    /// Queue that owns reservation teardown, so `CudaReservation::Drop` hands
    /// off a ticket instead of synchronizing streams. Production installs one;
    /// `None` keeps the legacy immediate path for callers that have already
    /// ordered their own work.
    reservation_queue: Option<Weak<dyn DeferredReservationQueue>>,
    /// Instance-scoped driver fault plan, for tests that must prove what
    /// happens when context binding, `cuMemUnmap`, `cuMemMap` or
    /// `cuMemRelease` refuses.
    ///
    /// Compiled only for this crate's own tests and for the `gpu-tests`
    /// feature, so a production build has neither the field nor the branch.
    /// Instance-scoped rather than a process-global switch: two tests in one
    /// binary must not be able to see each other's injected faults.
    #[cfg(any(test, feature = "gpu-tests"))]
    faults: Option<Arc<crate::release::DriverFaultPlan>>,
}

impl std::fmt::Debug for CudaVirtualBacking {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaVirtualBacking")
            .field("device_ordinal", &self.device_ordinal)
            .field("pooled", &self.pool.is_some())
            .field(
                "has_teardown_synchronizer",
                &self.teardown_synchronizer.is_some(),
            )
            .finish()
    }
}

/// A commit that failed, and what it could not take back.
///
/// A commit that fails partway must undo the mappings it made. When that
/// unwind *also* fails, the granules it could not unmap are still mapped and
/// still owned — but the caller's bookkeeping is about to say the commit never
/// happened. Reporting them here is what lets the arena poison exactly those
/// granules instead of leaving a mapped granule that its reference counts
/// believe is free.
#[derive(Debug)]
pub struct CommitFailure {
    /// Why the commit failed.
    pub error: VirtualMemoryError,
    /// Granules that are still mapped and owned after a failed unwind. Never
    /// free, never claimable.
    pub residual_mapped: Vec<MappedBlock>,
    /// Unmapped handles whose disposal was not confirmed.
    pub residual_unmapped: Vec<MappedBlock>,
}

impl CommitFailure {
    fn clean(error: VirtualMemoryError) -> Self {
        Self {
            error,
            residual_mapped: Vec::new(),
            residual_unmapped: Vec::new(),
        }
    }

    /// Whether the unwind put everything back, so nothing is owed.
    pub fn unwound_cleanly(&self) -> bool {
        self.residual_mapped.is_empty() && self.residual_unmapped.is_empty()
    }
}

impl std::fmt::Display for CommitFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.error)?;
        if !self.unwound_cleanly() {
            write!(
                formatter,
                " (rollback retained {} mapped and {} unmapped physical handle(s))",
                self.residual_mapped.len(),
                self.residual_unmapped.len(),
            )?;
        }
        Ok(())
    }
}

impl CudaVirtualBacking {
    pub(crate) fn commit_with_owned_limit(
        &self,
        reservation: &mut CudaReservation,
        offset: usize,
        len: usize,
        max_additional_owned_bytes: u64,
    ) -> Result<u64, CommitFailure> {
        let granularity = self.granularity();
        let offsets = (offset..offset + len)
            .step_by(granularity)
            .collect::<Vec<_>>();
        self.commit_offsets_with_owned_limit(reservation, &offsets, max_additional_owned_bytes)
    }

    pub(crate) fn commit_offsets_with_owned_limit(
        &self,
        reservation: &mut CudaReservation,
        offsets: &[usize],
        max_additional_owned_bytes: u64,
    ) -> Result<u64, CommitFailure> {
        self.commit_offsets_with_owned_limit_and_capacity(
            reservation,
            offsets,
            max_additional_owned_bytes,
            None,
        )
    }

    pub(crate) fn commit_offsets_with_owned_limit_and_capacity(
        &self,
        reservation: &mut CudaReservation,
        offsets: &[usize],
        max_additional_owned_bytes: u64,
        mut capacity: Option<&mut MappedPhysicalCapacityToken>,
    ) -> Result<u64, CommitFailure> {
        let _section = crate::capture_gate::synchronizing_section();
        self.bind("committing CUDA memory")
            .map_err(CommitFailure::clean)?;
        if let Some(pool) = &self.pool {
            let granularity = pool.granularity;
            let count = offsets.len();
            let mut checkouts = Vec::with_capacity(count);
            let mut additional_owned = 0_u64;
            for _ in 0..count {
                let remaining = max_additional_owned_bytes.saturating_sub(additional_owned);
                let (checkout, created_bytes) =
                    match pool.acquire_with_owned_limit(remaining, capacity.as_deref_mut()) {
                        Ok(acquired) => acquired,
                        Err(error) => {
                            let mut failure = CommitFailure::clean(error);
                            rollback_pooled_checkouts(
                                pool,
                                offsets,
                                &checkouts,
                                &mut failure.residual_unmapped,
                            );
                            return Err(failure);
                        }
                    };
                checkouts.push(checkout);
                additional_owned = additional_owned.saturating_add(created_bytes);
            }

            let mut mapped: Vec<(MappedBlock, CheckedOutHandle)> = Vec::with_capacity(count);
            for (index, &granule_offset) in offsets.iter().enumerate() {
                let checkout = checkouts[index];
                let handle = checkout.handle;
                let address = reservation.base + granule_offset as u64;
                if let Err(error) = Self::check("cuMemMap", unsafe {
                    cu::cuMemMap(address, granularity, 0, handle, 0)
                }) {
                    let mut failure = CommitFailure::clean(error);
                    rollback_pooled_checkouts(
                        pool,
                        &offsets[index..],
                        &checkouts[index..],
                        &mut failure.residual_unmapped,
                    );
                    rollback_pooled_maps(reservation, pool, &mut mapped, &mut failure);
                    return Err(failure);
                }
                pool.note_mapped();
                mapped.push((
                    MappedBlock::new(granule_offset, granularity, handle),
                    checkout,
                ));

                let mut access: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
                access.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = self.device_ordinal;
                access.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                if let Err(error) = Self::check("cuMemSetAccess", unsafe {
                    cu::cuMemSetAccess(address, granularity, &access, 1)
                }) {
                    let mut failure = CommitFailure::clean(error);
                    rollback_pooled_checkouts(
                        pool,
                        &offsets[index + 1..],
                        &checkouts[index + 1..],
                        &mut failure.residual_unmapped,
                    );
                    rollback_pooled_maps(reservation, pool, &mut mapped, &mut failure);
                    return Err(failure);
                }
            }
            reservation
                .blocks
                .extend(mapped.into_iter().map(|(block, _)| block));
            return Ok(additional_owned);
        }

        let granularity = self.granularity();
        let required = offsets.len().saturating_mul(granularity) as u64;
        if required > max_additional_owned_bytes {
            return Err(CommitFailure::clean(VirtualMemoryError::Os {
                operation: "reserving CUDA physical memory",
                reason: format!(
                    "candidate requires {required} incremental committed bytes but only \
                     {max_additional_owned_bytes} bytes of physical headroom are available"
                ),
                code: 0,
            }));
        }
        let mut committed = Vec::new();
        for &offset in offsets {
            let mapped_before = reservation.blocks.len();
            let quarantined_before = reservation.quarantined.len();
            if let Err(error) =
                <Self as ReservationBacking>::commit(self, reservation, offset, granularity)
            {
                // Unwind with the structured release so a granule whose unmap
                // fails stays recorded as mapped rather than silently vanishing
                // from both the reservation and the arena's reference counts.
                let mut residual_mapped = Vec::new();
                residual_mapped.extend_from_slice(&reservation.blocks[mapped_before..]);
                let mut residual_unmapped = reservation.quarantined[quarantined_before..].to_vec();
                for offset in committed.into_iter().rev() {
                    let report = self.release_range_reporting(reservation, offset, granularity);
                    residual_mapped.extend(report.still_mapped);
                    residual_unmapped.extend(report.unmapped_handle_owned);
                }
                return Err(CommitFailure {
                    error,
                    residual_mapped,
                    residual_unmapped,
                });
            }
            committed.push(offset);
        }
        Ok(required)
    }

    /// Map one granule at `offset` inside `reservation` from a specific
    /// `PhysicalLocation`-backed pool into this reservation's VA.
    ///
    /// This is the production entry point for mixed device+host-NUMA arenas:
    /// one [`CudaReservation`] (one stable VA) can have some granules committed
    /// from a `Device`-backed pool and others from a `HostNuma`-backed pool.
    /// Each pool is a **separate** [`PhysicalHandlePool`] instance keyed by its
    /// own `PoolKey` (which includes the `AllocationCompatibility` derived from
    /// `location`), so a `HostNuma` handle can never escape into a `Device`
    /// pool and vice versa.
    ///
    /// The `pool` argument must have been created for `location`: this is
    /// checked before anything else happens (before the capture-gate section
    /// is even meaningfully used, before any lease charge, handle acquisition,
    /// `cuMemMap`/`cuMemSetAccess`, or accounting mutation). A mismatch
    /// returns `Err(CommitFailure { error: VirtualMemoryError::LocationMismatch, .. })`
    /// with `residual_mapped` empty — nothing about `pool` or `reservation` is
    /// touched. This one runtime check is the single authority over whether a
    /// requested location matches its pool; do not add a second one.
    ///
    /// Every driver call (`cuMemCreate`, `cuMemMap`, `cuMemSetAccess`) is
    /// wrapped in `capture_gate::synchronizing_section()` exactly as the
    /// existing [`ReservationBacking::commit`] path is. The failure/rollback
    /// contract matches `commit_offsets_with_owned_limit_and_capacity`:
    /// on any failure the granule just attempted is unwound (create/map/access)
    /// and any granules already mapped via earlier calls to this function for
    /// the *same* multi-granule request must be unwound by the caller — this
    /// function operates on one granule at a time for composability; a
    /// multi-granule rollback loop is the caller's responsibility.
    ///
    /// On success returns the number of new physical bytes charged to `pool`'s
    /// governor lease (0 if a pooled handle was reused, or `granularity` if a
    /// new handle was created).
    pub fn commit_at_location(
        &self,
        reservation: &mut CudaReservation,
        offset: usize,
        location: PhysicalLocation,
        pool: &Arc<PhysicalHandlePool>,
    ) -> Result<u64, CommitFailure> {
        // Validated first, before the capture-gate section, before `bind`,
        // before any lease charge/handle acquisition/mapping/accounting
        // mutation: a location/pool mismatch is a caller-programming-error,
        // not a driver refusal, and must have zero side effects on `pool` or
        // `reservation` when rejected.
        if location != pool.location() {
            return Err(CommitFailure::clean(VirtualMemoryError::LocationMismatch {
                requested: format!("{location:?}"),
                actual: format!("{:?}", pool.location()),
            }));
        }

        let _section = crate::capture_gate::synchronizing_section();
        self.bind("committing CUDA memory at location")
            .map_err(CommitFailure::clean)?;

        let granularity = pool.granularity;
        let (checkout, created_bytes) = match pool.acquire_with_owned_limit(u64::MAX, None) {
            Ok(acquired) => acquired,
            Err(error) => return Err(CommitFailure::clean(error)),
        };

        let address = reservation.base + offset as u64;
        if let Err(error) = Self::check("cuMemMap", unsafe {
            cu::cuMemMap(address, granularity, 0, checkout.handle, 0)
        }) {
            pool.rollback_checkout(checkout, false);
            return Err(CommitFailure::clean(error));
        }
        pool.note_mapped();

        // The access descriptor always grants DEVICE read/write, regardless of
        // backing: the GPU must be able to read host-NUMA granules, and
        // `CU_MEM_LOCATION_TYPE_DEVICE` in the access descriptor refers to the
        // accessor (the GPU), not the allocator (the NUMA node). This is the
        // same access descriptor the spike file and the existing commit path
        // use.
        let mut access: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = self.device_ordinal;
        access.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if let Err(error) = Self::check("cuMemSetAccess", unsafe {
            cu::cuMemSetAccess(address, granularity, &access, 1)
        }) {
            // Unmap the granule we just mapped so the caller's rollback loop
            // sees a clean slate for this offset.
            if unsafe { cu::cuMemUnmap(address, granularity) } == cu::CUresult::CUDA_SUCCESS {
                pool.rollback_checkout(checkout, true);
                return Err(CommitFailure::clean(error));
            }
            // Unmap also failed: the granule stays mapped. Record it on the
            // reservation so the reservation's Drop retains the address range
            // rather than freeing it under a live mapping.
            reservation
                .blocks
                .push(MappedBlock::new(offset, granularity, checkout.handle));
            return Err(CommitFailure {
                error,
                residual_mapped: vec![MappedBlock::new(offset, granularity, checkout.handle)],
                residual_unmapped: Vec::new(),
            });
        }

        reservation
            .blocks
            .push(MappedBlock::new(offset, granularity, checkout.handle));
        Ok(created_bytes)
    }

    pub(crate) fn incremental_owned_bytes_for_handles(&self, handles: usize) -> u64 {
        self.pool.as_ref().map_or_else(
            || handles.saturating_mul(self.granularity()) as u64,
            |pool| pool.incremental_owned_bytes_for_handles(handles),
        )
    }

    /// Reserve a private window and create + map `granule_count` physical
    /// handles into it read/write — the physical body of one pinned shared
    /// prefix (#777).
    ///
    /// The handles are created **once** through the #740 pool (charged on the
    /// owned axis) and registered as shared, so mapping them into any number of
    /// sharers afterwards costs zero incremental owned bytes and none is
    /// released until the last mapping — the owner's here or any sharer's — is
    /// gone. Returns the writable owner reservation (the caller fills the
    /// prefix through it), the handles to map into sharers, and the physical
    /// bytes newly owned.
    ///
    /// Requires the production physical-handle pool: a shared prefix is defined
    /// by handle identity across reservations, which only the pool provides.
    pub(crate) fn reserve_and_map_shared_prefix(
        &self,
        granule_count: usize,
    ) -> Result<SharedPrefixReservation, VirtualMemoryError> {
        let _section = crate::capture_gate::synchronizing_section();
        let pool = self.pool.as_ref().ok_or_else(|| VirtualMemoryError::Os {
            operation: "reserving a shared prefix",
            reason: String::from(
                "shared prefixes require the production physical-handle pool; construct the \
                 allocator with a non-zero pool bound",
            ),
            code: 0,
        })?;
        if granule_count == 0 {
            return Err(VirtualMemoryError::Os {
                operation: "reserving a shared prefix",
                reason: String::from("a shared prefix must cover at least one granule"),
                code: 0,
            });
        }
        self.bind("reserving a shared prefix")?;
        let granularity = pool.granularity;
        let len = granule_count * granularity;
        let mut reservation = <Self as ReservationBacking>::reserve(self, len)?;

        // Acquire every handle first, so a shortfall fails before any mapping
        // exists to unwind.
        let mut checkouts = Vec::with_capacity(granule_count);
        let mut additional_owned = 0_u64;
        for _ in 0..granule_count {
            match pool.acquire_with_owned_limit(u64::MAX, None) {
                Ok((checkout, created)) => {
                    checkouts.push(checkout);
                    additional_owned = additional_owned.saturating_add(created);
                }
                Err(error) => {
                    for checkout in checkouts.drain(..) {
                        pool.rollback_checkout(checkout, false);
                    }
                    return Err(error);
                }
            }
        }

        // Unwinding a half-built shared prefix: a block whose unmap fails
        // stays recorded on the reservation, so its `Drop` retains the address
        // range instead of freeing it under a live mapping.
        let unwind = |pool: &PhysicalHandlePool,
                      reservation: &mut CudaReservation,
                      mapped: &mut Vec<MappedBlock>| {
            for block in mapped.drain(..).rev() {
                if unsafe { cu::cuMemUnmap(reservation.base + block.offset as u64, block.len) }
                    == cu::CUresult::CUDA_SUCCESS
                {
                    let _ = pool.return_after_unmap(block.handle, true);
                } else {
                    reservation.blocks.push(block);
                }
            }
        };

        let mut handles = Vec::with_capacity(granule_count);
        let mut mapped: Vec<MappedBlock> = Vec::new();
        for (index, checkout) in checkouts.iter().copied().enumerate() {
            let offset = index * granularity;
            let address = reservation.base + offset as u64;
            if let Err(error) = Self::check("cuMemMap", unsafe {
                cu::cuMemMap(address, granularity, 0, checkout.handle, 0)
            }) {
                pool.rollback_checkout(checkout, false);
                for &remaining in &checkouts[index + 1..] {
                    pool.rollback_checkout(remaining, false);
                }
                unwind(pool, &mut reservation, &mut mapped);
                return Err(error);
            }
            pool.note_mapped();
            pool.note_shared_map(checkout.handle);
            mapped.push(MappedBlock::new(offset, granularity, checkout.handle));

            let mut access: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
            access.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = self.device_ordinal;
            access.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            if let Err(error) = Self::check("cuMemSetAccess", unsafe {
                cu::cuMemSetAccess(address, granularity, &access, 1)
            }) {
                for &remaining in &checkouts[index + 1..] {
                    pool.rollback_checkout(remaining, false);
                }
                unwind(pool, &mut reservation, &mut mapped);
                return Err(error);
            }
            handles.push(checkout.handle);
        }
        reservation.blocks.extend(mapped.iter().copied());
        Ok(SharedPrefixReservation {
            reservation,
            handles,
            granularity,
            owned_bytes: additional_owned,
        })
    }

    /// Map one already-owned shared prefix handle into `reservation` at
    /// `offset`, **read-only**, taking one more reference to it.
    ///
    /// Read-only by construction (`CU_MEM_ACCESS_FLAGS_PROT_READ`): a sharer
    /// reads a prefix it does not own, and a mis-targeted store into it must
    /// fault loudly (Q3) rather than silently corrupt every other sharer's KV
    /// through the same physical page. The handle is not checked out — it
    /// belongs to the shared prefix — so a failed `cuMemSetAccess` only undoes
    /// this mapping and never returns the handle to the pool.
    pub(crate) fn map_shared_prefix_readonly(
        &self,
        reservation: &mut CudaReservation,
        offset: usize,
        handle: cu::CUmemGenericAllocationHandle,
    ) -> Result<(), VirtualMemoryError> {
        let pool = self.pool.as_ref().ok_or_else(|| VirtualMemoryError::Os {
            operation: "mapping a shared prefix",
            reason: String::from("shared prefixes require the production physical-handle pool"),
            code: 0,
        })?;
        self.bind("mapping a shared prefix")?;
        let granularity = pool.granularity;
        let address = reservation.base + offset as u64;
        Self::check("cuMemMap", unsafe {
            cu::cuMemMap(address, granularity, 0, handle, 0)
        })?;
        pool.note_mapped();
        // Take the shared reference here rather than after `cuMemSetAccess`.
        // The mapping already exists, so every path that can end with it still
        // live must hold a reference for it — otherwise the prefix's granule
        // is given back while this window still maps it, and the pool hands
        // that physical memory to an unrelated allocation.
        pool.note_shared_map(handle);

        let mut access: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = self.device_ordinal;
        access.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READ;
        if let Err(error) = Self::check("cuMemSetAccess", unsafe {
            cu::cuMemSetAccess(address, granularity, &access, 1)
        }) {
            // Take this mapping back off the address space, the mapped-bytes
            // gauge and the shared reference count. `return_after_unmap` does
            // all three, and because the prefix owner and every other sharer
            // still hold references it stops short of giving the granule back.
            if unsafe { cu::cuMemUnmap(address, granularity) } == cu::CUresult::CUDA_SUCCESS {
                let _ = pool.return_after_unmap(handle, true);
                return Err(error);
            }
            // The mapping is still live, so it keeps its reference and is
            // recorded rather than forgotten: the reservation must not free an
            // address range with a mapping under it, the gauges must not be
            // refunded for bytes that are still mapped, and the caller must be
            // able to find this granule in order to quarantine it.
            reservation
                .blocks
                .push(MappedBlock::read_only(offset, granularity, handle));
            return Err(VirtualMemoryError::Os {
                operation: "mapping a shared prefix",
                reason: format!(
                    "{error}; the partial mapping at offset {offset} could not be removed and is \
                     retained, so this granule can never be reused"
                ),
                code: 0,
            });
        }
        // Read-only by construction, and recorded as such so a rollback that
        // has to map it back cannot silently upgrade it to read/write.
        reservation
            .blocks
            .push(MappedBlock::read_only(offset, granularity, handle));
        Ok(())
    }

    /// Reserve and map in `context`.
    ///
    /// Takes a context rather than the execution provider's full runtime
    /// because virtual memory management is **driver** API: it needs no cudart,
    /// no cuBLAS and no kernels. Requiring the runtime would couple this to
    /// libraries it does not use — and on a machine with only the driver
    /// installed, that coupling is the difference between this code running and
    /// silently skipping.
    ///
    /// The context is not incidental: a mapping belongs to the context it was
    /// made in, so this must be the same context the kernels reading the memory
    /// run in.
    pub fn new(context: Arc<CudaContext>, device_ordinal: i32) -> Self {
        Self {
            context,
            device_ordinal,
            pool: None,
            teardown_synchronizer: None,
            reservation_queue: None,
            #[cfg(any(test, feature = "gpu-tests"))]
            faults: None,
        }
    }

    /// Use a device-scoped physical allocation pool.
    ///
    /// The pool, rather than an individual mapping, owns the governor lease.
    /// Callers must not separately release that lease when a mapping is
    /// removed: an unmapped handle still occupies VRAM until the pool calls
    /// `cuMemRelease`.
    ///
    /// Callers must also synchronize all work using a mapping before calling
    /// [`ReservationBacking::release`]. CUDA VMM unmap/remap is not ordered after
    /// in-flight kernels or copies merely because they used the old address.
    pub fn with_physical_pool(pool: Arc<PhysicalHandlePool>) -> Self {
        Self {
            context: Arc::clone(&pool.context),
            device_ordinal: pool.device_ordinal,
            pool: Some(pool),
            teardown_synchronizer: None,
            reservation_queue: None,
            #[cfg(any(test, feature = "gpu-tests"))]
            faults: None,
        }
    }

    /// Legacy ordering hook: a callback that must make in-flight work complete
    /// before a reservation is torn down.
    ///
    /// Kept for compatibility with callers that already drive their own
    /// ordering. Production uses
    /// [`with_reservation_queue`](Self::with_reservation_queue) instead, because
    /// this callback is invoked from `Drop` and a `Drop` that synchronizes a
    /// stream stalls every other stream in the process.
    pub fn with_teardown_synchronizer(mut self, synchronizer: TeardownSynchronizer) -> Self {
        self.teardown_synchronizer = Some(synchronizer);
        self
    }

    /// Install the queue that owns reservation teardown.
    ///
    /// With a queue installed, `CudaReservation::Drop` extracts its exact
    /// address range, mapped blocks, quarantined blocks, pool, and context into
    /// a [`ReservationTeardownTicket`] and enqueues it without blocking. The
    /// queue executes the ticket once the work that could still be reading the
    /// range has completed.
    pub fn with_reservation_queue(mut self, queue: Arc<dyn DeferredReservationQueue>) -> Self {
        self.reservation_queue = Some(Arc::downgrade(&queue));
        self
    }

    /// Attach a deterministic driver fault plan to **this** backing only.
    ///
    /// Test-only: the production build has no such field, so no production
    /// path can reach an injected fault even by accident.
    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn with_driver_faults(mut self, plan: Arc<crate::release::DriverFaultPlan>) -> Self {
        self.faults = Some(plan);
        self
    }

    /// Whether the next `operation` on this backing must be failed on purpose.
    fn injected_fault(&self, operation: DriverOperation) -> Option<DriverFault> {
        #[cfg(any(test, feature = "gpu-tests"))]
        if let Some(plan) = self.faults.as_ref()
            && plan.should_fail(operation)
        {
            return Some(crate::release::DriverFaultPlan::fault(operation));
        }
        let _ = operation;
        None
    }

    pub(crate) fn physical_pool(&self) -> Option<&Arc<PhysicalHandlePool>> {
        self.pool.as_ref()
    }

    fn allocation_prop(&self) -> cu::CUmemAllocationProp {
        allocation_prop(self.device_ordinal)
    }

    fn bind(&self, what: &'static str) -> Result<(), VirtualMemoryError> {
        self.context
            .bind_to_thread()
            .map_err(|error| VirtualMemoryError::Os {
                operation: what,
                reason: format!("could not bind the CUDA context: {error}"),
                code: 0,
            })
    }

    fn check(call: &'static str, result: cu::CUresult) -> Result<(), VirtualMemoryError> {
        if result == cu::CUresult::CUDA_SUCCESS {
            return Ok(());
        }
        Err(VirtualMemoryError::Os {
            operation: call,
            reason: format!("{result:?}"),
            code: result as i32,
        })
    }

    /// The blocks of `reservation` that lie wholly inside `[offset, end)`.
    fn blocks_in_range(
        reservation: &CudaReservation,
        offset: usize,
        requested_len: usize,
    ) -> Vec<MappedBlock> {
        let end = offset.saturating_add(requested_len);
        reservation
            .blocks
            .iter()
            .copied()
            .filter(|block| block.offset >= offset && block.offset + block.len <= end)
            .collect()
    }

    /// Public wrapper around `blocks_in_range` for use by the
    /// `granule_transition` module (and tests) without exposing the internal
    /// `CudaReservation::blocks` field directly.
    pub fn blocks_in_range_pub(
        &self,
        reservation: &CudaReservation,
        offset: usize,
        requested_len: usize,
    ) -> Vec<MappedBlock> {
        Self::blocks_in_range(reservation, offset, requested_len)
    }

    /// Release every mapping in `[offset, offset + requested_len)`, reporting
    /// exactly what each block did.
    ///
    /// This is the CUDA-specific report the generic [`ReservationBacking`] trait
    /// cannot carry: `Result<(), _>` can say "something went wrong" but not
    /// "these three granules are still mapped, this handle is unmapped and
    /// still owned, and these two are gone". The trait method is implemented
    /// on top of it and only fails *after* the state is safely recorded.
    pub fn release_range_reporting(
        &self,
        reservation: &mut CudaReservation,
        offset: usize,
        requested_len: usize,
    ) -> SpanReleaseReport {
        let blocks = Self::blocks_in_range(reservation, offset, requested_len);
        self.release_blocks_reporting(reservation, blocks)
    }

    /// Release exactly `blocks`, which must all belong to `reservation`.
    ///
    /// Adjacent blocks are unmapped with a single `cuMemUnmap`, so a
    /// contiguous weight page costs one driver round-trip rather than one per
    /// 2 MiB granule. A run whose unmap fails keeps every one of its blocks
    /// mapped **and recorded**, so ownership is never dropped on the floor.
    pub fn release_blocks_reporting(
        &self,
        reservation: &mut CudaReservation,
        blocks: Vec<MappedBlock>,
    ) -> SpanReleaseReport {
        if blocks.is_empty() {
            return SpanReleaseReport::default();
        }
        // `cuMemUnmap`/`cuMemRelease` synchronize the device, which invalidates
        // a CUDA graph capture running on *any* thread of this process. See
        // `capture_gate`. Upstream (#1612) guarded the `ReservationBacking::release`
        // body; this stack moved those driver calls down here, where they are
        // reached by four callers rather than one, so the guard belongs at the
        // syscalls rather than at the trait method.
        let _section = crate::capture_gate::synchronizing_section();
        if let Err(error) = self.bind("releasing CUDA memory") {
            // Nothing was mutated: without a bound context no driver call was
            // made at all. Every block stays mapped and owned.
            return SpanReleaseReport {
                still_mapped: blocks,
                faults: vec![DriverFault::new("cuCtxSetCurrent", error.to_string())],
                ..SpanReleaseReport::default()
            };
        }
        let driver = CudaReleaseDriver {
            backing: self,
            base: reservation.base,
        };
        let report = release_runs(&driver, &contiguous_runs(blocks));
        Self::apply_report(reservation, &report);
        report
    }

    /// Take settled and unmapped-but-owned blocks off the reservation's live
    /// mapping list, and park the owned ones where nothing can remap them.
    fn apply_report(reservation: &mut CudaReservation, report: &SpanReleaseReport) {
        for block in report
            .settled
            .iter()
            .chain(report.unmapped_handle_owned.iter())
        {
            reservation.blocks.retain(|live| live != block);
        }
        if reservation.pool.is_none() {
            // With no pool to hold it, this reservation is the handle's only
            // remaining owner. A pooled handle is already retained inside the
            // pool's quarantine, so recording it here as well would make the
            // reservation refuse to free an address range that is genuinely
            // unmapped.
            reservation
                .quarantined
                .extend(report.unmapped_handle_owned.iter().copied());
        }
    }

    /// Unmap `blocks` transactionally: either they are all unmapped, or the
    /// mapping topology the caller had is exactly restored.
    ///
    /// Handles are retained through the whole unmap phase, because a disposed
    /// handle cannot be mapped back and a rollback that cannot restore the
    /// backing is not a rollback. Disposal happens only once the unmap phase
    /// is known complete.
    pub fn decommit_blocks_transactional(
        &self,
        reservation: &mut CudaReservation,
        blocks: Vec<MappedBlock>,
    ) -> RangeDecommit {
        if blocks.is_empty() {
            return RangeDecommit::Unmapped(SpanReleaseReport::default());
        }
        let _section = crate::capture_gate::synchronizing_section();
        if let Err(error) = self.bind("decommitting CUDA memory") {
            return RangeDecommit::RolledBack(DriverFault::new(
                "cuCtxSetCurrent",
                error.to_string(),
            ));
        }
        let driver = CudaReleaseDriver {
            backing: self,
            base: reservation.base,
        };
        let runs = contiguous_runs(blocks);
        match unmap_runs_transactional(&driver, &runs) {
            TransactionalUnmap::Unmapped { blocks } => {
                let report = dispose_released_blocks(&driver, &blocks);
                Self::apply_report(reservation, &report);
                RangeDecommit::Unmapped(report)
            }
            TransactionalUnmap::RolledBack { fault } => RangeDecommit::RolledBack(fault),
            TransactionalUnmap::RollbackFailed {
                still_mapped,
                unmapped_handle_owned,
                faults,
            } => {
                // These blocks really are unmapped, so the mapped axis is
                // refunded; their handles are retained rather than pooled,
                // because a handle whose remap the driver just refused is not
                // one to hand to the next allocation.
                if let Some(pool) = &self.pool {
                    for block in &unmapped_handle_owned {
                        let _ = pool.retain_unmapped_handle(block.handle);
                    }
                }
                let report = SpanReleaseReport {
                    unmapped_handle_owned: unmapped_handle_owned.clone(),
                    ..SpanReleaseReport::default()
                };
                Self::apply_report(reservation, &report);
                RangeDecommit::Poisoned {
                    still_mapped,
                    unmapped_handle_owned,
                    faults,
                }
            }
        }
    }
}

/// What a transactional decommit did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RangeDecommit {
    /// Every requested block was unmapped. The report says which handles then
    /// reached a terminal state and which had to be quarantined.
    Unmapped(SpanReleaseReport),
    /// An unmap failed and everything already unmapped was mapped back. The
    /// allocation is byte-for-byte the topology it had.
    RolledBack(DriverFault),
    /// An unmap failed *and* the rollback failed. Nothing listed here may be
    /// reused, remapped, or reported as free.
    Poisoned {
        still_mapped: Vec<MappedBlock>,
        unmapped_handle_owned: Vec<MappedBlock>,
        faults: Vec<DriverFault>,
    },
}

/// The three release mutations, bound to one CUDA reservation.
///
/// Holds only `&CudaVirtualBacking` and the reservation's base address, so the
/// caller keeps `&mut CudaReservation` and can apply the report afterwards
/// without fighting the borrow checker over a half-updated block list.
struct CudaReleaseDriver<'a> {
    backing: &'a CudaVirtualBacking,
    base: cu::CUdeviceptr,
}

impl CudaReleaseDriver<'_> {
    fn set_access(
        &self,
        address: cu::CUdeviceptr,
        len: usize,
        access: BlockAccess,
    ) -> cu::CUresult {
        let mut descriptor: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        descriptor.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        descriptor.location.id = self.backing.device_ordinal;
        descriptor.flags = match access {
            BlockAccess::ReadWrite => cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            BlockAccess::ReadOnly => cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READ,
        };
        unsafe { cu::cuMemSetAccess(address, len, &descriptor, 1) }
    }
}

impl ReleaseDriver for CudaReleaseDriver<'_> {
    fn unmap(&self, blocks: &[MappedBlock]) -> Result<(), DriverFault> {
        let Some(first) = blocks.first() else {
            return Ok(());
        };
        if let Some(fault) = self.backing.injected_fault(DriverOperation::Unmap) {
            return Err(fault);
        }
        let len = blocks.iter().map(|block| block.len).sum::<usize>();
        // SAFETY: every block was mapped by a commit on this reservation, the
        // run is adjacent and ascending, and CUDA permits one unmap across
        // adjacent mappings from distinct physical handles.
        let result = unsafe { cu::cuMemUnmap(self.base + first.offset as u64, len) };
        CudaVirtualBacking::check(DriverOperation::Unmap.name(), result)
            .map_err(|error| DriverFault::new(DriverOperation::Unmap.name(), error.to_string()))
    }

    fn remap(&self, block: MappedBlock) -> Result<(), DriverFault> {
        if let Some(fault) = self.backing.injected_fault(DriverOperation::Remap) {
            return Err(fault);
        }
        let address = self.base + block.offset as u64;
        // SAFETY: the range is inside this reservation and was unmapped moments
        // ago; the handle is still owned because nothing disposed it.
        let mapped = unsafe { cu::cuMemMap(address, block.len, 0, block.handle, 0) };
        CudaVirtualBacking::check(DriverOperation::Remap.name(), mapped)
            .map_err(|error| DriverFault::new(DriverOperation::Remap.name(), error.to_string()))?;
        // A mapping without access is present but unreadable, which would be a
        // rollback in name only.
        if let Err(error) = CudaVirtualBacking::check(
            "cuMemSetAccess",
            self.set_access(address, block.len, block.access),
        ) {
            // SAFETY: just mapped above; undo it so the block is reported as
            // unmapped-and-owned rather than mapped-and-unusable.
            unsafe {
                let _ = cu::cuMemUnmap(address, block.len);
            }
            return Err(DriverFault::new("cuMemSetAccess", error.to_string()));
        }
        Ok(())
    }

    fn dispose(&self, block: MappedBlock) -> HandleDisposition {
        if let Some(fault) = self.backing.injected_fault(DriverOperation::Dispose) {
            // Injected refusals take the same accounting path a real one does:
            // the mapped axis is refunded once and the handle stays owned.
            if let Some(pool) = &self.backing.pool {
                let _ = pool.retain_unmapped_handle(block.handle);
            }
            return HandleDisposition::Quarantined(fault);
        }
        if let Some(pool) = &self.backing.pool {
            return pool.return_after_unmap(block.handle, true);
        }
        // SAFETY: created by this backing's commit, unmapped above, released
        // exactly once.
        let result = unsafe { cu::cuMemRelease(block.handle) };
        match CudaVirtualBacking::check(DriverOperation::Dispose.name(), result) {
            Ok(()) => HandleDisposition::Settled,
            Err(error) => HandleDisposition::Quarantined(DriverFault::new(
                DriverOperation::Dispose.name(),
                error.to_string(),
            )),
        }
    }
}

/// A point-in-time view of one physical-handle pool.
///
/// Gauges are per pool. The create/release/hit counters remain readable from
/// [`PhysicalHandlePoolStats`] after the pool is dropped, which lets teardown
/// tests verify that every retained handle was released exactly once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhysicalHandlePoolSnapshot {
    /// Bytes currently mapped into reservations.
    pub mapped_bytes: u64,
    /// Owned physical bytes currently retained without a mapping.
    pub pooled_unmapped_bytes: u64,
    /// All physical bytes owned by the pool, mapped or not.
    pub total_owned_bytes: u64,
    /// Successful `cuMemCreate` calls.
    pub creates: u64,
    /// Successful `cuMemRelease` calls.
    pub releases: u64,
    /// Handles served from the retained pool rather than newly created.
    pub pool_hits: u64,
    /// Owned physical bytes the pool could neither release nor make reusable.
    ///
    /// **Anything but zero is a fault**, and a deliberately visible one: the
    /// driver refused to release physical memory (or the pool could not bind
    /// its context to try), so ownership is genuinely uncertain. These bytes
    /// stay inside `total_owned_bytes` and keep their share of the governor
    /// lease charged, because advertising them as free would be a lie, and
    /// they are excluded from `pooled_unmapped_bytes` because they can never
    /// be trimmed or handed out again.
    pub quarantined_bytes: u64,
    /// Handles held in quarantine.
    pub quarantined_handles: u64,
}

/// Stable observation handle for a [`PhysicalHandlePool`].
#[derive(Clone, Debug)]
pub struct PhysicalHandlePoolStats {
    counters: Arc<PoolCounters>,
}

impl PhysicalHandlePoolStats {
    /// Read all pool gauges and counters.
    pub fn snapshot(&self) -> PhysicalHandlePoolSnapshot {
        PhysicalHandlePoolSnapshot {
            mapped_bytes: self.counters.mapped_bytes.load(Ordering::Acquire),
            pooled_unmapped_bytes: self.counters.pooled_unmapped_bytes.load(Ordering::Acquire),
            total_owned_bytes: self.counters.total_owned_bytes.load(Ordering::Acquire),
            creates: self.counters.creates.load(Ordering::Acquire),
            releases: self.counters.releases.load(Ordering::Acquire),
            pool_hits: self.counters.pool_hits.load(Ordering::Acquire),
            quarantined_bytes: self.counters.quarantined_bytes.load(Ordering::Acquire),
            quarantined_handles: self.counters.quarantined_handles.load(Ordering::Acquire),
        }
    }
}

#[derive(Debug, Default)]
struct PoolCounters {
    mapped_bytes: AtomicU64,
    pooled_unmapped_bytes: AtomicU64,
    total_owned_bytes: AtomicU64,
    creates: AtomicU64,
    releases: AtomicU64,
    pool_hits: AtomicU64,
    quarantined_bytes: AtomicU64,
    quarantined_handles: AtomicU64,
}

#[derive(Debug)]
struct PoolState {
    available: Vec<cu::CUmemGenericAllocationHandle>,
    /// Handles whose release failed, or which could not be released because
    /// the pool could not bind its context.
    ///
    /// Separate from `available` on purpose. The earlier code pushed such a
    /// handle back into `available`, which made a handle whose physical
    /// ownership the driver had just refused to confirm the *next* handle
    /// handed to a caller. Nothing is ever popped from here: a quarantined
    /// handle is owned until the CUDA context itself goes away.
    quarantined: Vec<cu::CUmemGenericAllocationHandle>,
    lease: Option<MemoryLease>,
    pending_lease_shrink: u64,
    /// Live mappings, per handle, for handles mapped into more than one
    /// reservation at once — the cross-reservation prefix-share case (#777).
    ///
    /// A normal pooled handle is mapped into exactly one reservation and never
    /// appears here: it is checked out, mapped, and returned as a unit. A
    /// shared prefix granule is different — one physical handle mapped into the
    /// owner's writable window *and* every sharer's read-only window at the
    /// same time. This counts those live mappings so the handle is retained
    /// (its lifetime is the **union** of all sharers) and returned to the pool
    /// only when the **last** mapping is unmapped, never before.
    shared: HashMap<cu::CUmemGenericAllocationHandle, u32>,
}

#[derive(Clone, Copy)]
struct CheckedOutHandle {
    handle: cu::CUmemGenericAllocationHandle,
    created: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AllocationCompatibility {
    allocation_type: i32,
    location_type: i32,
    location_id: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PoolKey {
    context: usize,
    device_ordinal: i32,
    allocation: AllocationCompatibility,
    granularity: usize,
    authority: MemoryAuthorityId,
}

static PHYSICAL_POOLS: OnceLock<Mutex<HashMap<PoolKey, Weak<PhysicalHandlePool>>>> =
    OnceLock::new();
static PHYSICAL_POOL_AUTHORITY_GATES: OnceLock<
    Mutex<HashMap<MemoryAuthorityId, Weak<RwLock<()>>>>,
> = OnceLock::new();

/// Shared operation gate for every physical pool owned by `authority`.
pub fn physical_pool_authority_gate(authority: MemoryAuthorityId) -> Arc<RwLock<()>> {
    let gates = PHYSICAL_POOL_AUTHORITY_GATES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut gates = gates
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    gates.retain(|_, gate| gate.strong_count() > 0);
    if let Some(gate) = gates.get(&authority).and_then(Weak::upgrade) {
        return gate;
    }
    let gate = Arc::new(RwLock::new(()));
    gates.insert(authority, Arc::downgrade(&gate));
    gate
}

/// Device-scoped owner of fungible, granule-sized CUDA physical allocations.
///
/// Handles returned after unmap are retained up to `max_retained_bytes`.
/// Returning a handle above that bound immediately calls `cuMemRelease` and
/// shrinks the pool-owned governor lease. The bound is rounded down to whole
/// device granules.
///
/// Mapping and unmapping are deliberately outside the pool mutex. A short
/// checkout may therefore make `mapped_bytes + pooled_unmapped_bytes` lag
/// `total_owned_bytes`, but the owned-byte gauge and governor lease remain
/// conservative throughout.
///
/// A pool is scoped to the CUDA device and allocation properties captured at
/// construction. Sharing its `Arc` across backings is what makes handles
/// fungible across otherwise independent virtual-address reservations.
#[derive(Debug)]
pub struct PhysicalHandlePool {
    context: Arc<CudaContext>,
    context_identity: usize,
    device_ordinal: i32,
    /// The physical memory location all handles in this pool are allocated at.
    ///
    /// Stored so `acquire_with_owned_limit` can build the correct
    /// `CUmemAllocationProp` for `cuMemCreate` without re-deriving it from
    /// the pool key.
    location: PhysicalLocation,
    granularity: usize,
    authority: MemoryAuthorityId,
    max_retained_bytes: usize,
    authority_gate: Arc<RwLock<()>>,
    state: Mutex<PoolState>,
    lease_checkout: Mutex<()>,
    counters: Arc<PoolCounters>,
    context_terminated: AtomicBool,
}

impl PhysicalHandlePool {
    /// Get the one live compatible pool for this CUDA context and authority.
    pub fn get_or_create(
        context: Arc<CudaContext>,
        device_ordinal: i32,
        max_retained_bytes: usize,
        governor: &dyn MemoryGovernor,
        holder: HolderId,
        role: MemoryRole,
    ) -> Result<Arc<Self>, MemoryError> {
        let authority = physical_pool_authority(
            governor,
            device_ordinal,
            PhysicalLocation::Device {
                ordinal: device_ordinal,
            },
        )?;
        let authority_gate = physical_pool_authority_gate(authority);
        let granularity = allocation_granularity(device_ordinal);
        let allocation = allocation_compatibility(device_ordinal);
        let context_id = physical_pool_context_identity(&context).map_err(|reason| {
            MemoryError::AllocationFailed {
                tier: Tier::Device.name(),
                requested: 0,
                reason,
            }
        })?;
        let key = PoolKey {
            context: context_id,
            device_ordinal,
            allocation,
            granularity,
            authority,
        };
        // Claim before taking the registry lock. Limit reconfiguration takes
        // the authority claim gate before inspecting the registry, so the
        // opposite order here would deadlock with concurrent pool creation.
        let lease = governor.reserve(Tier::Device, 0, role, holder)?;
        let registry = PHYSICAL_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut registry = registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.retain(|_, pool| pool.strong_count() > 0);
        if let Some(pool) = registry.get(&key).and_then(Weak::upgrade) {
            let requested_bound = (max_retained_bytes / granularity) * granularity;
            if pool.max_retained_bytes != requested_bound {
                return Err(MemoryError::InvalidRequest {
                    tier: Tier::Device.name(),
                    requested: max_retained_bytes as u64,
                    reason: "the compatible physical-handle pool already has a different retained-byte bound",
                });
            }
            return Ok(pool);
        }
        let retained_granules = max_retained_bytes / granularity;
        let pool = Arc::new(Self {
            context_identity: context_id,
            context,
            device_ordinal,
            location: PhysicalLocation::Device {
                ordinal: device_ordinal,
            },
            granularity,
            authority,
            max_retained_bytes: retained_granules * granularity,
            authority_gate,
            state: Mutex::new(PoolState {
                available: Vec::new(),
                quarantined: Vec::new(),
                lease: Some(lease),
                pending_lease_shrink: 0,
                shared: HashMap::new(),
            }),
            lease_checkout: Mutex::new(()),
            counters: Arc::new(PoolCounters::default()),
            context_terminated: AtomicBool::new(false),
        });
        registry.insert(key, Arc::downgrade(&pool));
        Ok(pool)
    }

    /// Get or create a physical-handle pool for the given `PhysicalLocation`.
    ///
    /// This is the typed, location-aware sibling of [`get_or_create`]. Use it
    /// when you need a pool backed by `HostNuma` memory (or explicitly a
    /// `Device` pool without relying on the `device_ordinal` shorthand).
    ///
    /// **Pool-key isolation**: a `Device { ordinal }` pool and a
    /// `HostNuma { node }` pool (or two `HostNuma` pools for different nodes)
    /// will always be distinct entries in the registry — their
    /// `AllocationCompatibility` fields differ, so the `PoolKey` hash differs,
    /// and a handle from one can never be handed to a caller holding the other.
    ///
    /// **Governor tier**:
    /// - `PhysicalLocation::Device` → `Tier::Device` (VRAM limit)
    /// - `PhysicalLocation::HostNuma` → `Tier::Host` (host-RAM limit)
    ///
    /// This means host-NUMA-backed bytes are never silently charged against the
    /// VRAM budget, and the VRAM budget is never silent about them.
    ///
    /// [`get_or_create`]: Self::get_or_create
    pub fn get_or_create_at_location(
        context: Arc<CudaContext>,
        device_ordinal: i32,
        location: PhysicalLocation,
        max_retained_bytes: usize,
        governor: &dyn MemoryGovernor,
        holder: HolderId,
        role: MemoryRole,
    ) -> Result<Arc<Self>, MemoryError> {
        let authority = physical_pool_authority(governor, device_ordinal, location)?;
        let authority_gate = physical_pool_authority_gate(authority);

        let granularity = allocation_granularity_for_location(location);
        let allocation = allocation_compatibility_for_location(location);
        let context_id = physical_pool_context_identity(&context).map_err(|reason| {
            MemoryError::AllocationFailed {
                tier: Tier::Device.name(),
                requested: 0,
                reason,
            }
        })?;
        let key = PoolKey {
            context: context_id,
            device_ordinal,
            allocation,
            granularity,
            authority,
        };

        // Charge the correct tier: host-NUMA bytes come from host RAM, not
        // VRAM; charging them to Tier::Device would silently block real device
        // allocations and misreport both limits.
        let tier = location.accounting_tier();

        let lease = governor.reserve(tier, 0, role, holder)?;
        let registry = PHYSICAL_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut registry = registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.retain(|_, pool| pool.strong_count() > 0);
        if let Some(pool) = registry.get(&key).and_then(Weak::upgrade) {
            let requested_bound = (max_retained_bytes / granularity) * granularity;
            if pool.max_retained_bytes != requested_bound {
                return Err(MemoryError::InvalidRequest {
                    tier: tier.name(),
                    requested: max_retained_bytes as u64,
                    reason: "the compatible physical-handle pool already has a different \
                             retained-byte bound",
                });
            }
            return Ok(pool);
        }
        let retained_granules = max_retained_bytes / granularity;
        let pool = Arc::new(Self {
            context_identity: context_id,
            context,
            device_ordinal,
            location,
            granularity,
            authority,
            max_retained_bytes: retained_granules * granularity,
            authority_gate,
            state: Mutex::new(PoolState {
                available: Vec::new(),
                quarantined: Vec::new(),
                lease: Some(lease),
                pending_lease_shrink: 0,
                shared: HashMap::new(),
            }),
            lease_checkout: Mutex::new(()),
            counters: Arc::new(PoolCounters::default()),
            context_terminated: AtomicBool::new(false),
        });
        registry.insert(key, Arc::downgrade(&pool));
        Ok(pool)
    }

    /// Create a location-typed pool outside the compatibility registry.
    ///
    /// Executor-owned expert-bank reservations need zero-retention pools whose
    /// lifetime ends with that executor even when the provider's general arena
    /// already owns a compatible retained pool. This remains under the same
    /// governor authority and operation gate; it creates no private ledger.
    pub fn new_isolated_at_location(
        context: Arc<CudaContext>,
        device_ordinal: i32,
        location: PhysicalLocation,
        max_retained_bytes: usize,
        governor: &dyn MemoryGovernor,
        holder: HolderId,
        role: MemoryRole,
    ) -> Result<Arc<Self>, MemoryError> {
        if device_ordinal < 0
            || matches!(
                location,
                PhysicalLocation::Device { ordinal } if ordinal != device_ordinal
            )
        {
            return Err(MemoryError::InvalidRequest {
                tier: Tier::Device.name(),
                requested: 0,
                reason: "the isolated physical-pool location does not match its CUDA device",
            });
        }
        let authority = physical_pool_authority(governor, device_ordinal, location)?;
        let granularity = allocation_granularity_for_location(location);
        let context_identity = physical_pool_context_identity(&context).map_err(|reason| {
            MemoryError::AllocationFailed {
                tier: Tier::Device.name(),
                requested: 0,
                reason,
            }
        })?;
        let tier = location.accounting_tier();
        let lease = governor.reserve(tier, 0, role, holder)?;
        Ok(Arc::new(Self {
            context,
            context_identity,
            device_ordinal,
            location,
            granularity,
            authority,
            max_retained_bytes: (max_retained_bytes / granularity) * granularity,
            authority_gate: physical_pool_authority_gate(authority),
            state: Mutex::new(PoolState {
                available: Vec::new(),
                quarantined: Vec::new(),
                lease: Some(lease),
                pending_lease_shrink: 0,
                shared: HashMap::new(),
            }),
            lease_checkout: Mutex::new(()),
            counters: Arc::new(PoolCounters::default()),
            context_terminated: AtomicBool::new(false),
        }))
    }

    /// Discharge pool accounting after external proof that the CUDA context no
    /// longer exists.
    ///
    /// No driver API is called. Handles and mappings ceased to exist with the
    /// context, so their integer identities are discarded and the authority
    /// lease is released exactly once.
    fn confirm_context_terminated(&self) {
        if self.context_terminated.swap(true, Ordering::AcqRel) {
            return;
        }
        let lease = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.available.clear();
            state.quarantined.clear();
            state.shared.clear();
            state.pending_lease_shrink = 0;
            state.lease.take()
        };
        self.counters
            .pooled_unmapped_bytes
            .store(0, Ordering::Release);
        self.counters.quarantined_bytes.store(0, Ordering::Release);
        self.counters.total_owned_bytes.store(0, Ordering::Release);
        drop(lease);
    }

    /// Allocation granularity shared by every handle in this pool.
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    /// The physical location all handles in this pool are backed by.
    pub fn location(&self) -> PhysicalLocation {
        self.location
    }

    /// Maximum bytes retained after unmap.
    pub fn max_retained_bytes(&self) -> usize {
        self.max_retained_bytes
    }

    /// Accounting authority that owns every physical handle in this pool.
    pub fn authority(&self) -> MemoryAuthorityId {
        self.authority
    }

    /// A stats handle that remains valid through pool teardown.
    pub fn stats(&self) -> PhysicalHandlePoolStats {
        PhysicalHandlePoolStats {
            counters: Arc::clone(&self.counters),
        }
    }

    /// The CUDA device ordinal for all handles in this pool.
    pub fn device_ordinal_pub(&self) -> i32 {
        self.device_ordinal
    }

    /// Acquire one physical handle from this pool without mapping it anywhere.
    ///
    /// Returns the raw handle and the incremental physical bytes charged
    /// (`granularity` for a newly created handle, `0` for a pool warm-hit).
    ///
    /// The caller is responsible for:
    ///  - Calling [`return_handle_unmapped`](Self::return_handle_unmapped) on
    ///    the handle if no mapping is ever made (pool accounting correction).
    ///  - Calling [`return_after_unmap_pub`](Self::return_after_unmap_pub) after
    ///    the handle is unmapped, to return it to the pool for reuse.
    ///
    /// This is the raw-driver transition API used by `granule_transition`; do not
    /// use it in other callers without reviewing the pool accounting contract.
    pub fn acquire_handle_raw(
        &self,
    ) -> Result<(cu::CUmemGenericAllocationHandle, u64), VirtualMemoryError> {
        let (checkout, created) = self.acquire_with_owned_limit(u64::MAX, None)?;
        Ok((checkout.handle, created))
    }

    /// Return a handle to the pool WITHOUT calling `cuMemUnmap` on it.
    ///
    /// Used to roll back a handle acquired via `acquire_handle_raw` when the
    /// caller never mapped it. Equivalent to `rollback_checkout(checkout, false)`.
    pub fn return_handle_unmapped(&self, handle: cu::CUmemGenericAllocationHandle) {
        // We don't know if it was created or was a pool hit (we don't have the
        // CheckedOutHandle wrapper). Use return_after_unmap with was_mapped=false,
        // which is correct for either case: if created, it stays owned; if pool-hit,
        // the pooled_unmapped gauge is restored.
        //
        // For a newly-created handle, this means it goes into `available`
        // (if pool not full) or is released. This is the correct behavior:
        // a created handle that was never mapped can be re-used by the next
        // caller. The governor lease adjustment matches.
        let _ = self.return_after_unmap(handle, false);
    }

    /// Return a handle to the pool after its mapping at some VA was removed.
    ///
    /// Equivalent to the private `return_after_unmap(handle, true)` call used
    /// internally in disposal paths.
    pub fn return_after_unmap_pub(
        &self,
        handle: cu::CUmemGenericAllocationHandle,
    ) -> crate::release::HandleDisposition {
        self.return_after_unmap(handle, true)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn bind(&self, what: &'static str) -> Result<(), VirtualMemoryError> {
        if self.context_terminated.load(Ordering::Acquire) {
            return Err(VirtualMemoryError::Os {
                operation: what,
                reason: "the CUDA context was externally confirmed terminated".into(),
                code: 0,
            });
        }
        self.context
            .bind_to_thread()
            .map_err(|error| VirtualMemoryError::Os {
                operation: what,
                reason: format!("could not bind the CUDA context: {error}"),
                code: 0,
            })
    }

    pub(crate) fn incremental_owned_bytes_for_handles(&self, handles: usize) -> u64 {
        let available = self.lock().available.len();
        handles
            .saturating_sub(available)
            .saturating_mul(self.granularity) as u64
    }

    fn acquire_with_owned_limit(
        &self,
        max_additional_owned_bytes: u64,
        mut capacity: Option<&mut MappedPhysicalCapacityToken>,
    ) -> Result<(CheckedOutHandle, u64), VirtualMemoryError> {
        let operation = self
            .authority_gate
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(handle) = {
            let mut state = self.lock();
            state.available.pop()
        } {
            self.counters
                .pooled_unmapped_bytes
                .fetch_sub(self.granularity as u64, Ordering::AcqRel);
            self.counters.pool_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((
                CheckedOutHandle {
                    handle,
                    created: false,
                },
                0,
            ));
        }
        drop(operation);

        let _checkout = self
            .lease_checkout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(handle) = {
            let mut state = self.lock();
            state.available.pop()
        } {
            self.counters
                .pooled_unmapped_bytes
                .fetch_sub(self.granularity as u64, Ordering::AcqRel);
            self.counters.pool_hits.fetch_add(1, Ordering::Relaxed);
            return Ok((
                CheckedOutHandle {
                    handle,
                    created: false,
                },
                0,
            ));
        }
        if self.granularity as u64 > max_additional_owned_bytes {
            return Err(VirtualMemoryError::Os {
                operation: "reserving pooled CUDA physical memory",
                reason: format!(
                    "candidate requires {} incremental committed bytes but only \
                     {max_additional_owned_bytes} bytes of physical headroom are available",
                    self.granularity
                ),
                code: 0,
            });
        }
        let mut lease = {
            let mut state = self.lock();
            state.lease.take().ok_or_else(|| VirtualMemoryError::Os {
                operation: "growing physical handle pool lease",
                reason: String::from("the physical handle pool is tearing down"),
                code: 0,
            })?
        };
        let growth = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            match capacity.as_deref_mut() {
                Some(capacity) => {
                    lease.grow_from_mapped_capacity(capacity, self.granularity as u64)
                }
                None => lease.grow(self.granularity as u64),
            }
        }));
        {
            let mut state = self.lock();
            let pending = std::mem::take(&mut state.pending_lease_shrink);
            state.lease.insert(lease).shrink(pending);
        }
        match growth {
            Ok(result) => result.map_err(|error| VirtualMemoryError::Delegated {
                operation: "growing physical handle pool lease",
                source: Box::new(error),
            })?,
            Err(panic) => std::panic::resume_unwind(panic),
        }
        drop(_checkout);
        let _operation = self
            .authority_gate
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        if let Err(error) = self.bind("creating pooled CUDA physical memory") {
            self.refund_lease_growth(capacity, self.granularity as u64);
            return Err(error);
        }
        let prop = allocation_prop_for_location(self.location);
        let mut handle: cu::CUmemGenericAllocationHandle = 0;
        let result = unsafe { cu::cuMemCreate(&mut handle, self.granularity, &prop, 0) };
        if let Err(error) = CudaVirtualBacking::check("cuMemCreate", result) {
            self.refund_lease_growth(capacity, self.granularity as u64);
            return Err(error);
        }
        self.counters.creates.fetch_add(1, Ordering::Relaxed);
        self.counters
            .total_owned_bytes
            .fetch_add(self.granularity as u64, Ordering::AcqRel);
        Ok((
            CheckedOutHandle {
                handle,
                created: true,
            },
            self.granularity as u64,
        ))
    }

    // True means disposal could not be proved; this pool still owns the handle.
    fn rollback_checkout(&self, checkout: CheckedOutHandle, was_mapped: bool) -> bool {
        if !checkout.created {
            return matches!(
                self.return_after_unmap(checkout.handle, was_mapped),
                HandleDisposition::Quarantined(_)
            );
        }
        if was_mapped {
            self.counters
                .mapped_bytes
                .fetch_sub(self.granularity as u64, Ordering::AcqRel);
        }
        if self
            .bind("releasing rolled-back pooled CUDA physical memory")
            .is_ok()
            && CudaVirtualBacking::check("cuMemRelease", unsafe {
                cu::cuMemRelease(checkout.handle)
            })
            .is_ok()
        {
            self.counters.releases.fetch_add(1, Ordering::Relaxed);
            self.counters
                .total_owned_bytes
                .fetch_sub(self.granularity as u64, Ordering::AcqRel);
            self.shrink_lease_or_defer(self.granularity as u64);
            false
        } else {
            // The driver would not take the handle back. It was created here
            // and never escaped, but "cuMemRelease refused" is not the same as
            // "this handle is fine": physical ownership is unconfirmed, so it
            // is retained rather than offered to the next caller.
            self.quarantine_handle(checkout.handle);
            true
        }
    }

    /// Take one mapping off the books and **retain** its handle instead of
    /// offering it for reuse.
    ///
    /// Used when a mapping was removed but giving the handle back would be
    /// dishonest — a rollback that could not map it in again, or an injected
    /// refusal in a test. The mapped axis is refunded exactly once because the
    /// mapping really is gone; the owned axis is not, because the handle is
    /// still ours.
    ///
    /// A shared granule is the exception, and must be: another reservation
    /// still maps it, so this departure is not the last one and the physical
    /// memory belongs to whoever remains.
    pub(crate) fn retain_unmapped_handle(
        &self,
        handle: cu::CUmemGenericAllocationHandle,
    ) -> HandleDisposition {
        let _operation = self
            .authority_gate
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        self.note_unmapped();
        {
            let mut state = self.lock();
            if let Some(count) = state.shared.get_mut(&handle) {
                *count -= 1;
                if *count > 0 {
                    return HandleDisposition::Settled;
                }
                state.shared.remove(&handle);
            }
        }
        self.quarantine_handle(handle);
        HandleDisposition::Quarantined(DriverFault::new(
            DriverOperation::Remap.name(),
            "the mapping could not be restored, so its handle is retained rather than reused",
        ))
    }

    /// Retain a handle the pool can neither release nor safely reuse.
    ///
    /// Owned bytes and the lease share stay charged: the driver may still hold
    /// the physical memory, and reporting it as free would let the governor
    /// admit work the device cannot serve.
    fn quarantine_handle(&self, handle: cu::CUmemGenericAllocationHandle) {
        self.lock().quarantined.push(handle);
        self.counters
            .quarantined_bytes
            .fetch_add(self.granularity as u64, Ordering::AcqRel);
        self.counters
            .quarantined_handles
            .fetch_add(1, Ordering::AcqRel);
    }

    fn shrink_lease_or_defer(&self, bytes: u64) {
        let mut state = self.lock();
        if let Some(lease) = state.lease.as_mut() {
            lease.shrink(bytes);
        } else {
            state.pending_lease_shrink = state.pending_lease_shrink.saturating_add(bytes);
        }
    }

    fn refund_lease_growth(
        &self,
        capacity: Option<&mut nxrt_memory_governor::MappedPhysicalCapacityToken>,
        bytes: u64,
    ) {
        let mut state = self.lock();
        if let Some(lease) = state.lease.as_mut() {
            if let Some(capacity) = capacity
                && lease.shrink_to_mapped_capacity(capacity, bytes).is_ok()
            {
                return;
            }
            lease.shrink(bytes);
        } else {
            state.pending_lease_shrink = state.pending_lease_shrink.saturating_add(bytes);
        }
    }

    fn note_mapped(&self) {
        self.counters
            .mapped_bytes
            .fetch_add(self.granularity as u64, Ordering::AcqRel);
    }

    /// Record that one more mapping of `handle` now exists, across any number
    /// of reservations. Paired one-for-one with the [`return_after_unmap`] that
    /// eventually removes that mapping.
    ///
    /// [`return_after_unmap`]: Self::return_after_unmap
    pub(crate) fn note_shared_map(&self, handle: cu::CUmemGenericAllocationHandle) {
        let mut state = self.lock();
        *state.shared.entry(handle).or_insert(0) += 1;
    }

    /// Undo a mapped-bytes gauge bump without returning the handle to the pool.
    ///
    /// Used only to unwind a shared mapping whose `cuMemSetAccess` failed after
    /// its `cuMemMap` succeeded: the physical handle is still owned by its
    /// shared-prefix owner and must not be returned here, but its transient
    /// mapping must be taken back off the gauge.
    pub(crate) fn note_unmapped(&self) {
        self.counters
            .mapped_bytes
            .fetch_sub(self.granularity as u64, Ordering::AcqRel);
    }

    /// Take one mapping of `handle` off the books after its `cuMemUnmap`.
    ///
    /// Reports what the handle's *physical* ownership did, which is not the
    /// same question as whether the unmap worked:
    ///
    /// * [`HandleDisposition::Settled`] — retained for reuse, released to the
    ///   driver, or still mapped by another reservation. Nothing is owed.
    /// * [`HandleDisposition::Quarantined`] — the pool could not bind its
    ///   context, or `cuMemRelease` refused. The handle is retained forever,
    ///   never reused, and its bytes stay charged on the owned axis.
    ///
    /// The mapped axis is refunded once, up front, for both outcomes: the
    /// mapping really is gone by the time this is called.
    fn return_after_unmap(
        &self,
        handle: cu::CUmemGenericAllocationHandle,
        was_mapped: bool,
    ) -> HandleDisposition {
        let _operation = self
            .authority_gate
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if was_mapped {
            self.counters
                .mapped_bytes
                .fetch_sub(self.granularity as u64, Ordering::AcqRel);
        }

        // A shared prefix granule stays owned while any other reservation still
        // maps it. Only the last mapping to leave falls through to the normal
        // retain-or-release path below; earlier ones just decrement the count.
        {
            let mut state = self.lock();
            if let Some(count) = state.shared.get_mut(&handle) {
                *count -= 1;
                if *count > 0 {
                    return HandleDisposition::Settled;
                }
                state.shared.remove(&handle);
            }
        }

        let retain = {
            let mut state = self.lock();
            let retained = state.available.len() * self.granularity;
            if retained < self.max_retained_bytes {
                state.available.push(handle);
                true
            } else {
                false
            }
        };
        if retain {
            self.counters
                .pooled_unmapped_bytes
                .fetch_add(self.granularity as u64, Ordering::AcqRel);
            return HandleDisposition::Settled;
        }

        if let Err(error) = self.bind("releasing excess pooled CUDA physical memory") {
            self.quarantine_handle(handle);
            return HandleDisposition::Quarantined(DriverFault::new(
                "cuCtxSetCurrent",
                error.to_string(),
            ));
        }
        let result = unsafe { cu::cuMemRelease(handle) };
        if let Err(error) = CudaVirtualBacking::check("cuMemRelease", result) {
            self.quarantine_handle(handle);
            return HandleDisposition::Quarantined(DriverFault::new(
                DriverOperation::Dispose.name(),
                error.to_string(),
            ));
        }
        self.counters.releases.fetch_add(1, Ordering::Relaxed);
        self.counters
            .total_owned_bytes
            .fetch_sub(self.granularity as u64, Ordering::AcqRel);
        self.shrink_lease_or_defer(self.granularity as u64);
        HandleDisposition::Settled
    }
}

/// Reconcile every physical pool belonging to one terminated CUDA context and
/// authority without invoking the driver.
pub fn confirm_physical_handle_pool_context_terminated(
    context_identity: usize,
    authority: MemoryAuthorityId,
) {
    let registry = PHYSICAL_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let pools = {
        let mut registry = registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.retain(|_, pool| pool.strong_count() > 0);
        registry
            .values()
            .filter_map(Weak::upgrade)
            .filter(|pool| pool.authority == authority && pool.context_identity == context_identity)
            .collect::<Vec<_>>()
    };
    for pool in pools {
        pool.confirm_context_terminated();
    }
}

/// Release retained, unmapped handles owned by `authority`.
///
/// Pool locks serialize checkout/return with trimming. The caller must pause
/// authority lease growth until trimming and the final limit commit complete.
/// Mapped handles are never released here.
pub fn trim_physical_handle_pools(
    authority: MemoryAuthorityId,
    bytes_to_release: u64,
) -> Result<u64, VirtualMemoryError> {
    if bytes_to_release == 0 {
        return Ok(0);
    }
    let _section = crate::capture_gate::try_synchronizing_outside_capture().ok_or_else(|| {
        VirtualMemoryError::Os {
            operation: "trimming pooled CUDA physical memory",
            reason: "CUDA graph capture is active or waiting; retry the resource limit change after capture".into(),
            code: 0,
        }
    })?;
    let registry = PHYSICAL_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let pools = {
        let mut registry = registry
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.retain(|_, pool| pool.strong_count() > 0);
        registry
            .iter()
            .filter(|(key, _)| key.authority == authority)
            .filter_map(|(_, pool)| pool.upgrade())
            .collect::<Vec<_>>()
    };
    let mut released = 0_u64;
    for pool in pools {
        while released < bytes_to_release {
            let Some(handle) = pool.lock().available.pop() else {
                break;
            };
            if pool.bind("trimming pooled CUDA physical memory").is_err() {
                pool.lock().available.push(handle);
                break;
            }
            if CudaVirtualBacking::check("cuMemRelease", unsafe { cu::cuMemRelease(handle) })
                .is_err()
            {
                // The release was attempted and refused, so ownership is
                // unconfirmed. Putting it back in `available` would hand a
                // handle the driver just objected to straight to the next
                // caller; quarantine keeps it owned and unreachable.
                pool.counters
                    .pooled_unmapped_bytes
                    .fetch_sub(pool.granularity as u64, Ordering::AcqRel);
                pool.quarantine_handle(handle);
                break;
            }
            let bytes = pool.granularity as u64;
            pool.counters.releases.fetch_add(1, Ordering::Relaxed);
            pool.counters
                .pooled_unmapped_bytes
                .fetch_sub(bytes, Ordering::AcqRel);
            pool.counters
                .total_owned_bytes
                .fetch_sub(bytes, Ordering::AcqRel);
            pool.shrink_lease_or_defer(bytes);
            released = released.saturating_add(bytes);
        }
    }
    Ok(released)
}

/// Bytes that can be released without disturbing live mappings for `authority`.
pub fn pooled_unmapped_bytes_for_authority(authority: MemoryAuthorityId) -> u64 {
    let registry = PHYSICAL_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    registry.retain(|_, pool| pool.strong_count() > 0);
    registry
        .iter()
        .filter(|(key, _)| key.authority == authority)
        .filter_map(|(_, pool)| pool.upgrade())
        .fold(0_u64, |total, pool| {
            total.saturating_add(pool.counters.pooled_unmapped_bytes.load(Ordering::Acquire))
        })
}

/// Process-wide authority-owned bytes across live physical-handle pools.
///
/// Each compatible pool appears once in the registry, so this is a sum rather
/// than a last-writer gauge.
pub fn total_physical_pool_owned_bytes() -> u64 {
    let registry = PHYSICAL_POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    registry.retain(|_, pool| pool.strong_count() > 0);
    registry
        .values()
        .filter_map(Weak::upgrade)
        .fold(0_u64, |total, pool| {
            total.saturating_add(pool.counters.total_owned_bytes.load(Ordering::Acquire))
        })
}

impl Drop for PhysicalHandlePool {
    fn drop(&mut self) {
        if self.context_terminated.load(Ordering::Acquire) {
            let state = self
                .state
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.available.clear();
            state.quarantined.clear();
            state.shared.clear();
            drop(state.lease.take());
            return;
        }
        let (handles, retained_handles, lease) = {
            let state = self
                .state
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            (
                std::mem::take(&mut state.available),
                std::mem::take(&mut state.quarantined),
                state.lease.take(),
            )
        };
        if handles.is_empty()
            && retained_handles.is_empty()
            && self.counters.total_owned_bytes.load(Ordering::Acquire) == 0
        {
            return;
        }
        // The last Arc owns these handles exclusively. No pool operation can
        // reach them; disposal only decreases the standing authority charge.
        // Do not wait on the authority writer or an active/pending capture
        // from the caller of Drop (which might hold the writer itself).
        let context = Arc::clone(&self.context);
        let counters = Arc::clone(&self.counters);
        let granularity = self.granularity;
        crate::capture_gate::defer_for_pending_capture(move || {
            let mut previous = std::ptr::null_mut();
            let status = unsafe { cu::cuCtxGetCurrent(&mut previous) };
            if status != cu::CUresult::CUDA_SUCCESS {
                std::mem::forget((context, handles, retained_handles, lease));
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "cuda_ep: could not read the current CUDA context before pool teardown \
                     ({status:?}); retaining its physical handles and charge"
                );
                return;
            }
            // The capture-ending thread drains this closure. Restore its
            // context after the whole cleanup, including the final context
            // reference dropped by the callee.
            let _restore = RestoreCurrentCudaContext(previous);
            dispose_final_pool_handles(
                context,
                counters,
                granularity,
                handles,
                retained_handles,
                lease,
            );
        });
    }
}

struct RestoreCurrentCudaContext(cu::CUcontext);

impl Drop for RestoreCurrentCudaContext {
    fn drop(&mut self) {
        let status = unsafe { cu::cuCtxSetCurrent(self.0) };
        if status != cu::CUresult::CUDA_SUCCESS {
            let _ = writeln!(
                std::io::stderr().lock(),
                "cuda_ep: could not restore the previous CUDA context after pool teardown \
                 ({status:?}); rebind the CUDA context before issuing further device work"
            );
        }
    }
}

fn dispose_final_pool_handles(
    context: Arc<CudaContext>,
    counters: Arc<PoolCounters>,
    granularity: usize,
    handles: Vec<cu::CUmemGenericAllocationHandle>,
    mut retained_handles: Vec<cu::CUmemGenericAllocationHandle>,
    mut lease: Option<MemoryLease>,
) {
    if let Err(error) = context.bind_to_thread() {
        let retained = handles.len() + retained_handles.len();
        note_teardown_bind_failure(0, retained);
        retained_handles.extend(handles);
        if !retained_handles.is_empty() {
            Box::leak(retained_handles.into_boxed_slice());
        }
        if let Some(lease) = lease.take() {
            Box::leak(Box::new(lease));
        }
        let _ = writeln!(
            std::io::stderr().lock(),
            "cuda_ep: WARNING: physical handle pool could not bind its owning CUDA context \
                 during teardown: {error}; retaining {retained} handle(s) ({} B) without issuing \
                 cuMemRelease",
            retained.saturating_mul(granularity)
        );
        return;
    }
    let mut release_failed = false;
    for handle in handles {
        if unsafe { cu::cuMemRelease(handle) } == cu::CUresult::CUDA_SUCCESS {
            counters.releases.fetch_add(1, Ordering::Relaxed);
            counters
                .pooled_unmapped_bytes
                .fetch_sub(granularity as u64, Ordering::AcqRel);
            counters
                .total_owned_bytes
                .fetch_sub(granularity as u64, Ordering::AcqRel);
            if let Some(lease) = lease.as_mut() {
                lease.shrink(granularity as u64);
            }
        } else {
            release_failed = true;
            retained_handles.push(handle);
        }
    }
    // Quarantined handles are deliberately not retried. The driver already
    // refused them once, and a second refusal at teardown would only turn a
    // recorded fault into a silent one.
    let quarantined = retained_handles.len();
    let ownership_remains = counters.total_owned_bytes.load(Ordering::Acquire) > 0;
    if release_failed || ownership_remains || quarantined > 0 {
        // A failed driver release means physical ownership is uncertain.
        // A non-zero owned gauge can also mean a reservation could not
        // unmap during its Drop. Leaking the remaining lease is
        // conservative; dropping it would advertise memory as free while
        // the driver may still own it.
        if let Some(lease) = lease {
            std::mem::forget(lease);
        }
        // Preserve the exact residual handle identities until process
        // teardown. Dropping these integers would turn owned quarantine into
        // an unowned leak that cannot be reconciled against the CUDA context.
        Box::leak(retained_handles.into_boxed_slice());
    }
    if quarantined > 0 {
        let _ = writeln!(
            std::io::stderr().lock(),
            "cuda_ep: WARNING: physical handle pool closing with {quarantined} quarantined \
                 handle(s) ({} B) whose release the driver refused; their lease is retained until \
                 CUDA context teardown",
            quarantined.saturating_mul(granularity),
        );
    }
}

fn allocation_prop(device_ordinal: i32) -> cu::CUmemAllocationProp {
    allocation_prop_for_location(PhysicalLocation::Device {
        ordinal: device_ordinal,
    })
}

fn allocation_compatibility(device_ordinal: i32) -> AllocationCompatibility {
    allocation_compatibility_for_location(PhysicalLocation::Device {
        ordinal: device_ordinal,
    })
}

/// Build a `CUmemAllocationProp` for the given `PhysicalLocation`.
///
/// For `Device` this produces the same prop as the existing `allocation_prop`
/// free function (device-pinned, `CU_MEM_LOCATION_TYPE_DEVICE`). For
/// `HostNuma` it produces a host-pinned prop with
/// `CU_MEM_LOCATION_TYPE_HOST_NUMA` and the given NUMA node id. The access
/// descriptor passed to `cuMemSetAccess` is always device-scoped regardless of
/// backing (the GPU still needs read/write access to host-NUMA granules); only
/// the allocation prop changes.
fn allocation_prop_for_location(location: PhysicalLocation) -> cu::CUmemAllocationProp {
    let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    match location {
        PhysicalLocation::Device { ordinal } => {
            prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = ordinal;
        }
        PhysicalLocation::HostNuma { node } => {
            prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_HOST_NUMA;
            prop.location.id = node;
        }
    }
    prop
}

fn allocation_compatibility_for_location(location: PhysicalLocation) -> AllocationCompatibility {
    let prop = allocation_prop_for_location(location);
    AllocationCompatibility {
        allocation_type: prop.type_ as i32,
        location_type: prop.location.type_ as i32,
        location_id: prop.location.id,
    }
}

/// The driver's recommended granularity for the given `PhysicalLocation`, or
/// 2 MiB if the driver will not say.
///
/// Same semantics as `allocation_granularity` (not a capability probe; driver
/// refusals and zero results both become 2 MiB). For `Device` this is
/// identical to `allocation_granularity(ordinal)`.
pub fn allocation_granularity_for_location(location: PhysicalLocation) -> usize {
    let prop = allocation_prop_for_location(location);
    let mut granularity = 0usize;
    let result = unsafe {
        cu::cuMemGetAllocationGranularity(
            &mut granularity,
            &prop,
            cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        )
    };
    if result == cu::CUresult::CUDA_SUCCESS && granularity > 0 {
        granularity
    } else {
        2 << 20
    }
}

pub fn physical_pool_context_identity(context: &CudaContext) -> Result<usize, String> {
    context
        .bind_to_thread()
        .map_err(|error| format!("could not bind CUDA context: {error}"))?;
    let mut current: cu::CUcontext = std::ptr::null_mut();
    let result = unsafe { cu::cuCtxGetCurrent(&mut current) };
    if result != cu::CUresult::CUDA_SUCCESS || current.is_null() {
        return Err(format!("cuCtxGetCurrent failed: {result:?}"));
    }
    Ok(current as usize)
}

/// The driver's recommended mapping granularity, or 2 MiB if it will not say.
///
/// # This is not a capability probe
///
/// A driver refusal and a reported zero are both replaced with 2 MiB rather
/// than surfaced. That makes this function unsuitable as a "does this device
/// support VMM?" check, and it is deliberately not used as one: the init-time
/// detector is `cuMemAddressReserve` in `CudaVirtualBacking::reserve`, which
/// propagates its failure through `check` with no fallback. Because both
/// callers of this function come through here, a zero can never reach the
/// arena builder's `granularity == 0` guard from the CUDA provider.
fn allocation_granularity(device_ordinal: i32) -> usize {
    allocation_granularity_for_location(PhysicalLocation::Device {
        ordinal: device_ordinal,
    })
}

/// One reserved device address range and the physical handles mapped into it.
pub struct CudaReservation {
    base: cu::CUdeviceptr,
    len: usize,
    context: Arc<CudaContext>,
    pool: Option<Arc<PhysicalHandlePool>>,
    physical_lease: Option<MemoryLease>,
    unknown_commit: bool,
    teardown_synchronizer: Option<TeardownSynchronizer>,
    /// Queue that owns this reservation's teardown, when one is installed.
    reservation_queue: Option<Weak<dyn DeferredReservationQueue>>,
    #[cfg(any(test, feature = "gpu-tests"))]
    faults: Option<Arc<crate::release::DriverFaultPlan>>,
    /// Every block currently mapped into this reservation.
    blocks: Vec<MappedBlock>,
    /// Pool provenance for mappings whose backing differs from `pool`.
    block_pools: HashMap<cu::CUmemGenericAllocationHandle, Arc<PhysicalHandlePool>>,
    /// Blocks that were unmapped but whose physical handle could not be given
    /// back, on a backing with no pool to hold it.
    ///
    /// Retained here rather than dropped so the handle is never lost and never
    /// reused, and so the reservation's `Drop` can tell "released" apart from
    /// "we still own this". Nothing is ever taken out of this list.
    quarantined: Vec<MappedBlock>,
}

/// The physical body of one pinned shared prefix: a private writable window
/// over granules that are created once and mapped, read-only, into any number
/// of sharers (#777).
///
/// Its `Drop` (the reservation's) unmaps the owner's window and returns each
/// handle to the pool — but a handle mapped into live sharers is retained by
/// the shared refcount until the last sharer leaves, so the prefix's owner
/// reference can go away first without pulling memory out from under a request
/// still reading it. The lifetime of the physical granules is the **union** of
/// the owner and every sharer.
pub struct SharedPrefixReservation {
    reservation: CudaReservation,
    handles: Vec<cu::CUmemGenericAllocationHandle>,
    granularity: usize,
    owned_bytes: u64,
}

impl std::fmt::Debug for SharedPrefixReservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SharedPrefixReservation")
            .field("base", &self.reservation.base)
            .field("granules", &self.handles.len())
            .field("owned_bytes", &self.owned_bytes)
            .finish()
    }
}

impl SharedPrefixReservation {
    /// Device address of the owner's writable window, where the prefix content
    /// is filled once before it is shared read-only.
    pub fn base(&self) -> usize {
        self.reservation.base as usize
    }

    /// Number of physical granules the prefix spans.
    pub fn granule_count(&self) -> usize {
        self.handles.len()
    }

    /// Granule size these handles were created at.
    pub fn granularity(&self) -> usize {
        self.granularity
    }

    /// Physical bytes this prefix newly owns — charged once, on the owned axis.
    pub fn owned_bytes(&self) -> u64 {
        self.owned_bytes
    }

    /// The `granule`-th shared handle, for mapping into a sharer's reservation.
    pub(crate) fn handle(&self, granule: usize) -> Option<cu::CUmemGenericAllocationHandle> {
        self.handles.get(granule).copied()
    }
}

impl std::fmt::Debug for CudaReservation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaReservation")
            .field("base", &self.base)
            .field("len", &self.len)
            .field("blocks", &self.blocks.len())
            .field("quarantined", &self.quarantined.len())
            .finish()
    }
}

impl CudaReservation {
    /// Device address of the start of this reservation's virtual address range.
    pub fn base_ptr(&self) -> u64 {
        self.base
    }

    /// Replace `old_block` in this reservation's block list with `new_block`.
    ///
    /// Used by the granule-transition primitive to update the block list when
    /// a granule's physical backing is swapped (old handle removed, new handle
    /// mapped at the same offset).
    ///
    /// # Panics
    ///
    /// Does not panic if `old_block` is not found; the replace is a no-op in
    /// that case (the block may already have been swapped by a prior call).
    pub fn swap_block(
        &mut self,
        old_block: crate::release::MappedBlock,
        new_block: crate::release::MappedBlock,
        new_pool: Arc<PhysicalHandlePool>,
    ) {
        if let Some(pos) = self.blocks.iter().position(|b| *b == old_block) {
            self.blocks[pos] = new_block;
            self.block_pools.remove(&old_block.handle);
            if !self
                .pool
                .as_ref()
                .is_some_and(|pool| Arc::ptr_eq(pool, &new_pool))
            {
                self.block_pools.insert(new_block.handle, new_pool);
            }
        }
    }

    /// Blocks that are unmapped but whose physical handle this reservation
    /// still owns because releasing it failed. Never reusable.
    pub fn quarantined_blocks(&self) -> &[MappedBlock] {
        &self.quarantined
    }

    /// Record `block` as quarantined: its handle is no longer trusted to be
    /// mapped or unmapped cleanly, so it is retained here rather than either
    /// reused or dropped on the floor.
    ///
    /// Used by the granule-transition primitive when a driver operation
    /// leaves a handle's mapping state ambiguous (e.g. a new-map failure
    /// whose old-mapping restore also fails): the handle must never re-enter
    /// a reuse pool, and this reservation's own `Drop`/accounting must be
    /// told about it so it is not silently lost.
    ///
    /// Also removes `block` from the mapped-blocks list if present, since a
    /// quarantined block is by definition no longer trusted as mapped.
    pub fn push_quarantined_block(&mut self, block: crate::release::MappedBlock) {
        self.blocks.retain(|b| *b != block);
        self.quarantined.push(block);
    }

    /// Blocks mapped right now.
    pub fn mapped_blocks(&self) -> &[MappedBlock] {
        &self.blocks
    }

    /// Keep the arena's non-pooled physical charge with its backing.
    pub(crate) fn attach_teardown_lease(&mut self, lease: MemoryLease) {
        self.physical_lease = Some(lease);
    }

    pub(crate) fn retain_unknown_commit(&mut self) {
        self.unknown_commit = true;
    }

    /// Move the address range, mapped and quarantined blocks, and physical
    /// lease out of the reservation and into the teardown ticket.
    fn take_teardown_ticket(&mut self) -> ReservationTeardownTicket {
        let ticket = ReservationTeardownTicket {
            base: self.base,
            len: self.len,
            context: Arc::clone(&self.context),
            pool: self.pool.clone(),
            block_pools: std::mem::take(&mut self.block_pools),
            #[cfg(any(test, feature = "gpu-tests"))]
            faults: self.faults.clone(),
            blocks: std::mem::take(&mut self.blocks),
            quarantined: std::mem::take(&mut self.quarantined),
            physical_lease: self.physical_lease.take(),
            armed: true,
        };
        self.len = 0;
        ticket
    }
}

// The reservation is an owned device address range; nothing in it is
// thread-affine, and every driver call through the backing binds the context
// first.
unsafe impl Send for CudaReservation {}
unsafe impl Sync for CudaReservation {}

impl Drop for CudaReservation {
    /// Hand teardown to the queue, or fall back to the legacy immediate path.
    ///
    /// With a queue installed this is fully non-blocking: the exact VA, mapped
    /// blocks, quarantined blocks, pool, and context move into a ticket which
    /// the queue executes after the streams that could still be reading the
    /// range have completed. If the queue refuses, the ticket is *retained*
    /// (leaked) rather than executed early — an address range whose ordering
    /// cannot be established must never be handed back to the driver.
    fn drop(&mut self) {
        if self.unknown_commit {
            let _ = self.take_teardown_ticket().retain();
            let _ = writeln!(
                std::io::stderr().lock(),
                "cuda_ep: retaining CUDA reservation, context, and charges: a range commit \
                 did not provide an exact mapping outcome; restart the process"
            );
            return;
        }
        if let Some(queue_ref) = self.reservation_queue.clone() {
            let ticket = self.take_teardown_ticket();
            if ticket.is_empty() && ticket.mapped_blocks().is_empty() {
                // Nothing was ever reserved or mapped; the ticket owns nothing.
                let _ = ticket.retain();
                return;
            }
            let mapped = ticket.mapped_blocks().len();
            let Some(queue) = queue_ref.upgrade() else {
                let _ = ticket.retain();
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "cuda_ep: WARNING: the deferred reservation queue was already gone; retaining \
                     this CUDA reservation and its {mapped} mapped block(s) rather than tearing it \
                     down without a stream-ordering proof"
                );
                return;
            };
            if let Err(error) = queue.enqueue_reservation(ticket) {
                let _ = error.ticket.retain();
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "cuda_ep: WARNING: the deferred reservation queue refused a CUDA reservation \
                     teardown ({}); retaining its address range and {mapped} mapped block(s) \
                     rather than unmapping them before in-flight work has finished",
                    error.rejection.name()
                );
            }
            return;
        }
        if !self.blocks.is_empty()
            && let Some(synchronize) = &self.teardown_synchronizer
            && let Err(error) = synchronize()
        {
            let mapped = self.blocks.len();
            let _ = self.take_teardown_ticket().retain();
            let _ = writeln!(
                std::io::stderr().lock(),
                "cuda_ep: WARNING: reservation teardown synchronization failed; retaining \
                 {mapped} mapped block(s) until CUDA context teardown: {error}"
            );
            // The mappings and handles may still be in use. Forget the VA range
            // and mapped handles rather than making either reusable or
            // advertising their physical bytes as free.
            return;
        }
        // Legacy immediate teardown for a backing with no queue: the caller
        // owns the ordering (see `with_teardown_synchronizer`). The ticket path
        // is the same code, so the two cannot drift apart.
        let _ = self.take_teardown_ticket().execute();
    }
}

// SAFETY: every address comes from `cuMemAddressReserve`; the granularity is
// the driver's own for this device and constant; `commit` maps and grants
// access to the whole range it reports success for; and `CudaReservation`'s
// `Drop` unmaps every block, releases every handle, and frees the reservation.
unsafe impl ReservationBacking for CudaVirtualBacking {
    type Reservation = CudaReservation;

    fn granularity(&self) -> usize {
        self.pool.as_ref().map_or_else(
            || allocation_granularity(self.device_ordinal),
            |pool| pool.granularity,
        )
    }

    fn physical_memory_accounting(&self) -> PhysicalMemoryAccounting {
        self.pool
            .as_ref()
            .map_or(PhysicalMemoryAccounting::Buffer, |pool| {
                PhysicalMemoryAccounting::Backing {
                    authority: pool.authority,
                }
            })
    }

    fn reserve(&self, len: usize) -> Result<Self::Reservation, VirtualMemoryError> {
        self.bind("reserving CUDA address space")?;
        let mut base: cu::CUdeviceptr = 0;
        // SAFETY: `base` is a valid out-parameter; alignment 0 lets the driver
        // choose, and a null `addr` lets it place the range.
        Self::check("cuMemAddressReserve", unsafe {
            cu::cuMemAddressReserve(&mut base, len, 0, 0, 0)
        })?;
        Ok(CudaReservation {
            base,
            len,
            context: Arc::clone(&self.context),
            pool: self.pool.clone(),
            physical_lease: None,
            unknown_commit: false,
            block_pools: HashMap::new(),
            teardown_synchronizer: self.teardown_synchronizer.clone(),
            reservation_queue: self.reservation_queue.clone(),
            #[cfg(any(test, feature = "gpu-tests"))]
            faults: self.faults.clone(),
            blocks: Vec::new(),
            quarantined: Vec::new(),
        })
    }

    fn base(reservation: &Self::Reservation) -> usize {
        reservation.base as usize
    }

    fn commit(
        &self,
        reservation: &mut Self::Reservation,
        offset: usize,
        len: usize,
    ) -> Result<(), VirtualMemoryError> {
        // `cuMemCreate`/`cuMemMap`/`cuMemSetAccess` synchronize the device, which
        // invalidates a CUDA graph capture running on *any* thread of this
        // process. See `capture_gate` for why the exclusion cannot be narrower.
        let _section = crate::capture_gate::synchronizing_section();
        self.bind("committing CUDA memory")?;
        if self.pool.is_some() {
            self.commit_with_owned_limit(reservation, offset, len, u64::MAX)
                .map_err(|failure| VirtualMemoryError::Os {
                    operation: "committing CUDA memory",
                    reason: failure.to_string(),
                    code: 0,
                })?;
            return Ok(());
        }

        let granularity = self.granularity();
        if len > granularity {
            let mut committed_offsets = Vec::new();
            for granule_offset in (offset..offset + len).step_by(granularity) {
                if let Err(error) = self.commit(reservation, granule_offset, granularity) {
                    for committed_offset in committed_offsets.into_iter().rev() {
                        let _ = self.release(reservation, committed_offset, granularity);
                    }
                    return Err(error);
                }
                committed_offsets.push(granule_offset);
            }
            return Ok(());
        }

        let prop = self.allocation_prop();
        let mut handle: cu::CUmemGenericAllocationHandle = 0;
        // SAFETY: `prop` is fully initialised; `handle` is a valid
        // out-parameter; `len` is a multiple of the granularity by the trait's
        // contract.
        Self::check("cuMemCreate", unsafe {
            cu::cuMemCreate(&mut handle, len, &prop, 0)
        })?;

        let address = reservation.base + offset as u64;
        // SAFETY: `address..address + len` lies inside the reservation by the
        // trait's contract, and `handle` was just created with exactly `len`.
        let map_status = if self.injected_fault(DriverOperation::Map).is_some() {
            cu::CUresult::CUDA_ERROR_UNKNOWN
        } else {
            unsafe { cu::cuMemMap(address, len, 0, handle, 0) }
        };
        if let Err(error) = Self::check("cuMemMap", map_status) {
            // SAFETY: created above, never mapped.
            if self.injected_fault(DriverOperation::Dispose).is_some()
                || unsafe { cu::cuMemRelease(handle) } != cu::CUresult::CUDA_SUCCESS
            {
                reservation
                    .quarantined
                    .push(MappedBlock::new(offset, len, handle));
            }
            return Err(error);
        }

        // Mapping alone does not make the range usable: without an access
        // descriptor a kernel reading it faults. This is the step whose absence
        // looks like "the memory is there but every read is garbage".
        let mut access: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        access.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = self.device_ordinal;
        access.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        // SAFETY: the range was just mapped and `access` is fully initialised.
        let access_status = if self.injected_fault(DriverOperation::SetAccess).is_some() {
            cu::CUresult::CUDA_ERROR_UNKNOWN
        } else {
            unsafe { cu::cuMemSetAccess(address, len, &access, 1) }
        };
        if let Err(error) = Self::check("cuMemSetAccess", access_status) {
            let block = MappedBlock::new(offset, len, handle);
            // SAFETY: this range was just mapped with this handle. Do not
            // dispose of it while the mapping may still exist.
            if self.injected_fault(DriverOperation::Unmap).is_some()
                || unsafe { cu::cuMemUnmap(address, len) } != cu::CUresult::CUDA_SUCCESS
            {
                reservation.blocks.push(block);
            } else if self.injected_fault(DriverOperation::Dispose).is_some()
                || unsafe { cu::cuMemRelease(handle) } != cu::CUresult::CUDA_SUCCESS
            {
                reservation.quarantined.push(block);
            }
            return Err(error);
        }

        reservation
            .blocks
            .push(MappedBlock::new(offset, len, handle));
        Ok(())
    }

    /// Legacy trait release.
    ///
    /// The generic contract is `Result<(), _>`, which cannot carry "these
    /// granules are still mapped and these handles are still owned". So this
    /// runs the structured release first — which records every residual on the
    /// reservation, keeps still-mapped blocks recorded as mapped, and parks
    /// unreleasable handles where nothing can reuse them — and only then
    /// reports an error. State is safe *before* the `Err` is produced, never
    /// after, and the message names what is retained so a caller can act on it.
    fn release(
        &self,
        reservation: &mut Self::Reservation,
        offset: usize,
        requested_len: usize,
    ) -> Result<(), VirtualMemoryError> {
        let report = self.release_range_reporting(reservation, offset, requested_len);
        if report.is_complete() {
            return Ok(());
        }
        Err(VirtualMemoryError::Os {
            operation: "releasing CUDA memory",
            reason: format!(
                "{} granule(s) ({} B) are still mapped and {} handle(s) ({} B) are unmapped but \
                 still owned after releasing {requested_len} B at offset {offset}; the address \
                 range is retained and must not be reused: {}",
                report.still_mapped.len(),
                crate::release::block_bytes(&report.still_mapped),
                report.unmapped_handle_owned.len(),
                crate::release::block_bytes(&report.unmapped_handle_owned),
                report.fault_summary(),
            ),
            code: 0,
        })
    }
}

fn rollback_pooled_checkouts(
    pool: &PhysicalHandlePool,
    offsets: &[usize],
    checkouts: &[CheckedOutHandle],
    retained: &mut Vec<MappedBlock>,
) {
    for (&offset, &checkout) in offsets.iter().zip(checkouts) {
        if pool.rollback_checkout(checkout, false) {
            retained.push(MappedBlock::new(offset, pool.granularity, checkout.handle));
        }
    }
}

/// Undo the mappings a failed pooled commit made. A block whose unmap fails
/// stays in the reservation and is also reported so the arena can refuse reuse.
fn rollback_pooled_maps(
    reservation: &mut CudaReservation,
    pool: &PhysicalHandlePool,
    mapped: &mut Vec<(MappedBlock, CheckedOutHandle)>,
    failure: &mut CommitFailure,
) {
    for (block, checkout) in mapped.drain(..).rev() {
        if unsafe { cu::cuMemUnmap(reservation.base + block.offset as u64, block.len) }
            != cu::CUresult::CUDA_SUCCESS
        {
            reservation.blocks.push(block);
            failure.residual_mapped.push(block);
            continue;
        }
        if pool.rollback_checkout(checkout, true) {
            failure.residual_unmapped.push(block);
        }
    }
}

#[cfg(test)]
mod authority_tests {
    use super::*;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    struct TieredGovernor {
        device: LedgerGovernor,
        host: LedgerGovernor,
    }

    impl TieredGovernor {
        fn books(&self, tier: Tier) -> &LedgerGovernor {
            match tier {
                Tier::Device => &self.device,
                Tier::Host | Tier::Disk => &self.host,
            }
        }
    }

    impl MemoryGovernor for TieredGovernor {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.books(tier).authority_id(tier)
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> Result<MemoryLease, MemoryError> {
            self.books(tier).reserve(tier, bytes, role, holder)
        }
        fn available(&self, tier: Tier) -> u64 {
            self.books(tier).available(tier)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.books(tier).used(tier)
        }
    }

    #[test]
    fn pool_identity_uses_physical_tier_while_context_checks_device_books() {
        let governor = TieredGovernor {
            device: LedgerGovernor::new(LeaseLedger::new(64, 0, 0)),
            host: LedgerGovernor::new(LeaseLedger::new(0, 64, 0)),
        };
        let device = PhysicalLocation::Device { ordinal: 0 };
        let host = PhysicalLocation::HostNuma { node: 0 };
        let device_id = physical_pool_authority(&governor, 0, device).unwrap();
        let host_id = physical_pool_authority(&governor, 0, host).unwrap();
        assert_eq!(device_id, governor.authority_id(Tier::Device));
        assert_eq!(host_id, governor.authority_id(Tier::Host));
        assert_ne!(device_id, host_id);
        for location in [device, host] {
            assert!(physical_pool_authority(&governor, 1, location).is_err());
            assert!(physical_pool_authority(&governor, -1, location).is_err());
        }
    }
}
