use super::*;

/// The provider-owned mapped-attribution zone.
///
/// This is the governor allowance every allocation in the one suballocating
/// arena is charged against. It lives behind an `Arc` because a *deferred*
/// release refunds it after the provider call that started the release has
/// already returned — possibly after the provider itself is gone.
#[derive(Debug, Default)]
pub(crate) struct CudaMappedAttribution {
    pub(super) requesters:
        Mutex<HashMap<nxrt_memory_api::MemoryRole, nxrt_memory_governor::MappedAllowance>>,
}

impl CudaMappedAttribution {
    pub(super) fn allowance(
        &self,
        role: nxrt_memory_api::MemoryRole,
    ) -> Option<nxrt_memory_governor::MappedAllowance> {
        self.requesters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&role)
            .cloned()
    }

    /// Refund the canonical arena zone by an **observed** unmapped byte count.
    ///
    /// Never called with an assumed number: every caller passes the value a
    /// structured release or decommit outcome actually reported.
    fn refund(&self, unmapped: u64) {
        if unmapped == 0 {
            return;
        }
        // The allowance is cloned out under the lock and unmapped outside it, so
        // the governor is never called while this lock is held.
        if let Some(requester) = self.allowance(mapped_attribution_role(
            nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
        )) {
            requester.unmap(unmapped);
        }
    }
}

/// The provider-context resource a binding pins.
///
/// The queue pins the physical CUDA context and streams, not the runtime graph
/// registry. A managed allocation retained by a graph must not indirectly keep
/// that entire runtime alive. Execution handles retire through a terminal,
/// stream-ordered keepalive rather than through this permanent context pin.
#[derive(Debug)]
pub(super) struct CudaProviderContextPin {
    #[allow(dead_code)]
    pub(super) queue: Arc<CudaDeferredReleaseQueue>,
}

pub(super) struct CudaConstructionQueueGuard {
    queue: Arc<CudaDeferredReleaseQueue>,
    armed: bool,
}

impl CudaConstructionQueueGuard {
    pub(super) fn new(queue: Arc<CudaDeferredReleaseQueue>) -> Self {
        Self { queue, armed: true }
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CudaConstructionQueueGuard {
    fn drop(&mut self) {
        if self.armed {
            // Declared before the allocator, so allocator/reservation teardown
            // has already enqueued everything it owns before this guard runs.
            self.queue.close_after_drain();
            self.queue.poll();
        }
    }
}

/// The accounting-authority resource a binding pins.
#[derive(Debug)]
pub(super) struct CudaAuthorityPin {
    #[allow(dead_code)]
    pub(super) device: u32,
}

/// Provider accounting applied from the **actual** structured release outcome.
///
/// This runs on the queue worker after the release completed, so the mapped
/// refund and the free counter follow what happened rather than what the
/// caller hoped would happen. Quarantined ownership refunds only what was
/// really unmapped and is never counted as a physical free.
#[derive(Debug)]
pub(super) struct CudaReleaseAccounting {
    pub(super) attribution: Arc<CudaMappedAttribution>,
    frees: Arc<AtomicU64>,
}

impl ReleaseObserver for CudaReleaseAccounting {
    fn released(&self, outcome: &AllocationReleaseOutcome) {
        match outcome {
            AllocationReleaseOutcome::Complete { accounting } => {
                self.attribution.refund(accounting.unmapped_bytes);
                self.frees.fetch_add(1, Ordering::Relaxed);
            }
            AllocationReleaseOutcome::Quarantined { accounting, .. } => {
                // Exactly what the allocator reported as unmapped, and no free
                // count: the bytes it kept stay charged.
                self.attribution.refund(accounting.unmapped_bytes);
            }
            AllocationReleaseOutcome::Failed { .. } => {}
        }
    }
}

/// Compose provider mapped-attribution settlement with the process manager's
/// authority/process charge settlement. Both observe the same structured
/// Phase-4 outcome after the allocator action.
#[derive(Debug)]
pub(super) struct ManagedCudaReleaseAccounting {
    provider: Arc<dyn ReleaseObserver>,
    settlement: AllocationSettlementToken,
}

impl ReleaseObserver for ManagedCudaReleaseAccounting {
    fn released(&self, outcome: &AllocationReleaseOutcome) {
        self.provider.released(outcome);
        // SAFETY: this observer is stored on the exact queue action carrying the
        // prepared release paired with `settlement`.
        unsafe { self.settlement.settle(outcome) };
    }
}

/// Prepared ownership keeps managed settlement paired until either enqueue or
/// explicit quarantine. Both paths preserve the original typed prepare error.
pub(super) enum NativePreparedRelease {
    Binding(nxrt_memory_api::PreparedAllocationRelease),
    Managed(nxrt_memory_governor::ManagedPreparedRelease),
}

impl NativePreparedRelease {
    fn quarantine(self, reason: nxrt_memory_api::QuarantineReason) -> AllocationReleaseOutcome {
        match self {
            Self::Binding(prepared) => prepared.quarantine(reason),
            Self::Managed(prepared) => prepared.quarantine(reason),
        }
    }
}

pub(super) fn prepare_native_release(
    ownership: BoundBufferOwnership,
) -> Result<NativePreparedRelease> {
    match ownership {
        BoundBufferOwnership::Binding(owner) => owner.prepare_release().map(NativePreparedRelease::Binding).map_err(|error| {
            let (error, _owner) = error.into_parts();
            EpError::Backend {
                operation: "prepare native CUDA allocation retirement; retire all views before consuming the owner",
                source: Box::new(error),
            }
        }),
        BoundBufferOwnership::Managed(owner) => owner.prepare_release().map(NativePreparedRelease::Managed).map_err(|error| {
            let (error, _owner) = error.into_parts();
            EpError::Backend {
                operation: "prepare managed CUDA allocation retirement; retire all views before consuming the owner",
                source: Box::new(AllocationTransactionError::Binding(error)),
            }
        }),
    }
}

/// The single consuming retirement path after the caller validates provenance.
/// This core owns neither the runtime nor another quota authority. Queue success
/// is accepted ordering only; settlement observes the eventual physical outcome.
pub(super) fn enqueue_native_release(
    queue: &CudaDeferredReleaseQueue,
    ownership: BoundBufferOwnership,
    accounting: Arc<dyn ReleaseObserver>,
) -> Result<()> {
    let identity = ownership.owner().identity();
    let (prepared, settlement, observer) = match prepare_native_release(ownership)? {
        NativePreparedRelease::Binding(prepared) => (prepared, None, accounting),
        NativePreparedRelease::Managed(prepared) => {
            // SAFETY: the request and settlement remain paired in the queue
            // observer and in the enqueue-refusal branch below.
            let (prepared, settlement) = unsafe { prepared.into_parts() };
            let observer: Arc<dyn ReleaseObserver> = Arc::new(ManagedCudaReleaseAccounting {
                provider: Arc::clone(&accounting),
                settlement: settlement.clone(),
            });
            (prepared, Some(settlement), observer)
        }
    };
    match queue.enqueue_prepared(prepared, Some(observer)) {
        Ok(()) => Ok(()),
        Err(error) => {
            let rejection = error.rejection();
            // The queue refused, so the exact request is quarantined at its
            // mechanism: the bytes stay owned, stay charged, and are never
            // handed out again.
            let outcome = error.quarantine();
            if let Some(settlement) = settlement {
                // SAFETY: this outcome came from the exact refused request
                // paired with the settlement token.
                unsafe { settlement.settle(&outcome) };
            }
            Err(EpError::KernelFailed(format!(
                "cuda_ep: the deferred release queue refused allocation {identity:?} ({}); \
                     its ownership is quarantined ({}) and {} byte(s) remain charged; inspect retained-release diagnostics and do not retry this consumed owner",
                rejection.name(),
                outcome.state(),
                outcome
                    .residual()
                    .map_or(0, |residual| residual.retained_bytes)
            )))
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "immutable CUDA weight upload failed: {upload}; retiring its unpublished owner also failed: {retirement}; stop using the failed admission and inspect the provider's retained-release diagnostics"
)]
pub(super) struct SealedUploadRetirementError {
    #[source]
    upload: EpError,
    pub(super) retirement: EpError,
}

pub(super) fn sealed_upload_failure(upload: EpError, retirement: Option<EpError>) -> EpError {
    EpError::Backend {
        operation: "upload immutable CUDA weights; verify the source and available device capacity before admitting again",
        source: match retirement {
            Some(retirement) => Box::new(SealedUploadRetirementError { upload, retirement }),
            None => Box::new(upload),
        },
    }
}

/// One immutable CUDA allocation that can outlive its public admission handle.
///
/// The graph registry may strongly own this value, so it deliberately carries
/// only weak links back to the runtime and release queue. This avoids a
/// `runtime -> graph -> allocation -> runtime` cycle while preserving the exact
/// generation-checked allocation owner until the final graph pin is released.
pub(crate) struct CudaSealedAllocation {
    pub(super) buffer: Option<DeviceBuffer>,
    pub(super) runtime: Weak<CudaRuntime>,
    pub(super) release_queue: Weak<CudaDeferredReleaseQueue>,
    pub(super) identity: AllocationIdentity,
    pub(super) device: DeviceId,
    pub(super) provider_context: ProviderContextIdentity,
    pub(super) runtime_identity: usize,
    pub(super) observer: Arc<dyn ReleaseObserver>,
}

/// CUDA's physical pool has no per-owner nonretaining release operation yet.
/// Never silently weaken a stronger request into ordinary pooled settlement.
/// No device memory is touched here; unproven/pending work remains quarantined.
pub(super) fn require_supported_retirement(
    ownership: BoundBufferOwnership,
    require_backing_release: bool,
) -> Result<BoundBufferOwnership> {
    if !require_backing_release {
        return Ok(ownership);
    }
    let identity = ownership.owner().identity();
    let outcome = prepare_native_release(ownership)?
        .quarantine(nxrt_memory_api::QuarantineReason::AllocatorRefused);
    Err(EpError::KernelFailed(format!(
        "cuda_ep: allocation {identity:?} requires backing release, but the CUDA physical pool does not support ordered nonretaining retirement; original ownership remains funded in quarantine ({outcome:?}). Implement the pool's per-owner physical-release path before retrying this operation; inspect process memory quarantine before recreating the provider process"
    )))
}

impl CudaSealedAllocation {
    pub(crate) fn launch_ptr(
        &self,
        _access: &crate::kernels::SealedLaunchAccess,
    ) -> cudarc::driver::sys::CUdeviceptr {
        cuptr(
            self.buffer
                .as_ref()
                .expect("sealed CUDA allocation is taken only during drop")
                .as_ptr(),
        )
    }

    fn release(&mut self) -> Result<()> {
        let Some(buffer) = self.buffer.take() else {
            return Ok(());
        };
        let queue = self.release_queue.upgrade().ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep: sealed allocation {:?} outlived its provider release queue; retaining \
                 ownership rather than issuing an unordered free",
                self.identity
            ))
        })?;
        if let Some(runtime) = self.runtime.upgrade() {
            runtime.invalidate_interleaved_for(cuptr(buffer.as_ptr()), buffer.len());
        }
        let require_backing_release = buffer.requires_backing_release();
        let ownership = buffer.into_bound_ownership().map_err(|foreign| {
            EpError::KernelFailed(format!(
                "cuda_ep: sealed allocation at {:#x} lost binding-issued ownership; retaining it \
                 rather than freeing by address",
                cuptr(foreign.as_ptr())
            ))
        })?;
        if ownership.owner().identity() != self.identity {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: sealed allocation identity changed from {:?} to {:?}; refusing a stale \
                 release",
                self.identity,
                ownership.owner().identity()
            )));
        }
        let ownership = require_supported_retirement(ownership, require_backing_release)?;
        enqueue_native_release(&queue, ownership, Arc::clone(&self.observer)).map_err(|source| {
            EpError::Backend {
                operation: "retire sealed CUDA allocation through its provider queue",
                source: Box::new(source),
            }
        })
    }
}

impl Drop for CudaSealedAllocation {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            eprintln!("cuda_ep: WARNING: {error}");
        }
    }
}

impl SealedDeviceAllocation for CudaSealedAllocation {
    fn ptr(&self) -> DevicePtr {
        DevicePtr(
            self.buffer
                .as_ref()
                .expect("sealed CUDA allocation is taken only during drop")
                .as_ptr(),
        )
    }

    fn len(&self) -> usize {
        self.buffer
            .as_ref()
            .expect("sealed CUDA allocation is taken only during drop")
            .len()
    }

    fn device(&self) -> DeviceId {
        self.device
    }

    fn provider_context(&self) -> ProviderContextIdentity {
        self.provider_context
    }

    fn allocation_identity(&self) -> AllocationIdentity {
        self.identity
    }

    fn runtime_identity(&self) -> usize {
        self.runtime_identity
    }
}

/// One binding registration for this provider's selected allocator.
pub(super) struct CudaMemoryBinding {
    /// Dropped before registration handles so allocator/reservation teardown
    /// keeps authority delegation and provider context alive.
    pub(super) binding: ScopedMemoryBinding,
    pub(super) mechanism: RegisteredMemoryMechanism,
    pub(super) holder: RegisteredMemoryHolder,
    pub(super) context: RegisteredMemoryContext,
    pub(super) authority: RegisteredMemoryAuthority,
    pub(super) manager: ProcessMemoryManager,
    pub(super) cuda_context_identity: usize,
    pub(super) allocator_teardown_complete: Arc<AtomicBool>,
}

impl std::fmt::Debug for CudaMemoryBinding {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaMemoryBinding")
            .field("binding", &self.binding.identity())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, thiserror::Error)]
#[error("cuda_ep: {operation}: {source}")]
pub(super) struct CudaMemoryFailure<E: std::error::Error + Send + Sync + 'static> {
    operation: String,
    #[source]
    source: E,
}

pub(super) fn binding_failure(operation: &str, error: BindingError) -> EpError {
    EpError::Backend {
        operation: "register CUDA memory backing",
        source: Box::new(CudaMemoryFailure {
            operation: operation.into(),
            source: error,
        }),
    }
}

pub(super) fn manager_failure(operation: &str, error: AllocationTransactionError) -> EpError {
    EpError::Backend {
        operation: "manage CUDA memory ownership",
        source: Box::new(CudaMemoryFailure {
            operation: operation.into(),
            source: error,
        }),
    }
}

/// A minimal synchronous host→device uploader backed by the shared CUDA
/// runtime. Handed to the plugin's fused executor via
/// [`ExecutionProvider::host_to_device_copier`] so it can stage host-resident
/// boundary inputs into device scratch on an interspersed CPU→GPU partition
/// (#982). Holding an `Arc<CudaRuntime>` — not the EP — keeps EP teardown
/// semantics unchanged: the runtime is already kept alive by every live kernel.
pub(super) struct CudaHostToDeviceCopier {
    pub(super) runtime: Arc<CudaRuntime>,
}

impl HostToDeviceCopier for CudaHostToDeviceCopier {
    unsafe fn copy_host_to_device(&self, src: &[u8], dst: *mut std::ffi::c_void) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst` is a live device allocation of at least `src.len()`
        // bytes (ORT device scratch on this runtime's device), per the trait
        // contract. `htod` is synchronous, so the bytes are resident on return.
        unsafe { self.runtime.htod(src, cuptr(dst)) }
    }
}

pub use nxrt_ep_api::offload::DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES;

/// Default retained-byte bound for the standalone (plugin, no-governor) VMM
/// arena's physical-handle pool, used when
/// `ONNX_GENAI_CUDA_PHYSICAL_HANDLE_POOL_BYTES` is not set (#956).
///
/// The plugin path has no memory governor to supply a pool bound, so without a
/// default the standalone arena would unmap-and-release every scratch
/// allocation's physical granules on free and re-create them on the next
/// same-size request — trading `cuMemAlloc` per dispatch for
/// `cuMemCreate`/`cuMemRelease` per dispatch. Retaining 256 MiB of unmapped
/// granules (matching the governor path's default) lets repeated same-size
/// scratch requests reuse committed memory. It bounds retained-but-unmapped
/// physical memory, so it cannot leak without bound.
pub const DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES: usize = 256 << 20;

/// Last structured release-queue state observed at an allocator lifecycle
/// boundary. The CUDA plugin exports this for teardown conformance tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocatorReleaseObservation {
    pub quarantined: u64,
    pub retained: u64,
}

pub(super) static LAST_ALLOCATOR_RELEASE_QUARANTINED: AtomicU64 = AtomicU64::new(0);
static LAST_ALLOCATOR_RELEASE_RETAINED: AtomicU64 = AtomicU64::new(0);

pub fn allocator_release_observation() -> AllocatorReleaseObservation {
    AllocatorReleaseObservation {
        quarantined: LAST_ALLOCATOR_RELEASE_QUARANTINED.load(Ordering::Acquire),
        retained: LAST_ALLOCATOR_RELEASE_RETAINED.load(Ordering::Acquire),
    }
}

pub fn reset_allocator_release_observation() {
    LAST_ALLOCATOR_RELEASE_QUARANTINED.store(0, Ordering::Release);
    LAST_ALLOCATOR_RELEASE_RETAINED.store(0, Ordering::Release);
}

pub(super) fn record_allocator_release_observation(stats: DeferredReleaseStats) {
    LAST_ALLOCATOR_RELEASE_QUARANTINED.fetch_max(stats.quarantined, Ordering::AcqRel);
    LAST_ALLOCATOR_RELEASE_RETAINED.fetch_max(stats.retained as u64, Ordering::AcqRel);
}

/// How many times the device's own VRAM the VMM arena reserves in address
/// space.
///
/// The arena is the single address range that weights, the KV carve and decode
/// scratch all sub-allocate from, so it has to cover their sum *plus* whatever
/// fragmentation they leave behind. Every one of those scales with the card:
/// the metadata-less KV path alone asks for ~1.2x *device free* (#1288). A
/// multiple of VRAM therefore stays correct across accelerators in a way that
/// any constant does not.
pub(super) const RESERVATION_VRAM_MULTIPLE: usize = 16;

/// Floor for the arena reservation, used as-is when the device's VRAM cannot be
/// queried.
pub(super) const RESERVATION_FLOOR_BYTES: usize = 1 << 40;

/// Smallest reservation the descending ladder will still accept.
pub(super) const RESERVATION_MIN_BYTES: usize = 64 << 30;

/// Total VRAM of CUDA device `ordinal`, or `None` if the driver will not say.
///
/// Uses `cuDeviceTotalMem`, which needs only a device handle — no current
/// context — so it is safe to call while the provider is still being built.
pub(super) fn device_total_memory_bytes(ordinal: u32) -> Option<usize> {
    use cudarc::driver::sys as cu;
    let mut device = 0;
    // SAFETY: the driver is initialized (a `CudaRuntime` for this ordinal
    // already exists); both calls only write through the out-pointers below.
    unsafe {
        if cu::cuDeviceGet(&mut device, ordinal as i32) != cu::CUresult::CUDA_SUCCESS {
            return None;
        }
        let mut bytes = 0usize;
        if cu::cuDeviceTotalMem_v2(&mut bytes, device) != cu::CUresult::CUDA_SUCCESS {
            return None;
        }
        (bytes > 0).then_some(bytes)
    }
}

/// Arena reservation sizes to try, largest first.
///
/// Reserving address space is close to free — an unmapped range claims no
/// physical granules — and the driver is generous with it: on an A100 a single
/// `cuMemAddressReserve` of 64 TiB succeeds, as do eight simultaneous 128 GiB
/// reservations. So the first entry is sized for headroom, not fitted, and the
/// ladder exists only so a platform with a tighter address space still gets a
/// ledgered arena instead of silently dropping to the unaccounted `cuMemAlloc`
/// fallback.
pub(super) fn reservation_ladder(ordinal: u32) -> Vec<usize> {
    reservation_ladder_from_total(device_total_memory_bytes(ordinal))
}

/// The pure half of [`reservation_ladder`], separated so it can be tested
/// without a device present.
pub(super) fn reservation_ladder_from_total(device_total: Option<usize>) -> Vec<usize> {
    let desired = device_total
        .and_then(|total| total.checked_mul(RESERVATION_VRAM_MULTIPLE))
        .unwrap_or(RESERVATION_FLOOR_BYTES)
        .max(RESERVATION_FLOOR_BYTES);
    let mut ladder = Vec::new();
    let mut size = desired;
    while size > RESERVATION_MIN_BYTES {
        ladder.push(size);
        size /= 2;
    }
    ladder.push(RESERVATION_MIN_BYTES);
    ladder
}

pub(super) fn mapped_attribution_role(
    _role: nxrt_memory_api::MemoryRole,
) -> nxrt_memory_api::MemoryRole {
    // This provider has one suballocating VMM arena. KV and both workspace
    // lifetimes can touch the same physical granule, so mapped attribution is
    // one arena zone even though their content leases/metrics remain distinct.
    nxrt_memory_api::MemoryRole::Workspace { step_scoped: false }
}

/// Whether this provider runs the governed dynamic KV/weight lending strategy.
///
/// Since Phase 7 this no longer selects *whether* the VMM arena is used -- the
/// arena is the only built-in mechanism and is always built. It selects only
/// how the arena is configured: lending providers get a bounded retained
/// physical-handle pool charged to the governor's authority, and everything
/// else gets the plain arena.
pub(super) fn auto_dynamic_lending_for(
    governor_present: bool,
    policy: &DeviceOffloadPolicy,
    lending_enabled: bool,
) -> bool {
    governor_present && policy.managed_no_spill && lending_enabled
}

pub(super) fn validate_offload_policy(policy: &DeviceOffloadPolicy) -> Result<()> {
    if policy.byte_aware_residency {
        return Err(EpError::KernelFailed(
            "cuda_ep: byte-aware weight residency is disabled because real-GPU validation found \
             token-identity corruption; the byte-aware policy must remain disabled"
                .into(),
        ));
    }
    Ok(())
}

/// Refuse an allocator that does not serve `expected_index`.
///
/// Checked before CUDA initialization so the decision can be
/// asserted on a machine with no CUDA device: it is decided entirely from
/// [`DeviceAllocator::device`], and the consequence of getting it wrong — a
/// host or foreign-device pointer handed to a kernel — only shows up inside a
/// launch, far from the substitution that caused it.
///
/// [`DeviceAllocator::device`]: nxrt_memory_api::DeviceAllocator::device
pub(super) fn reject_foreign_device(
    expected_index: u32,
    offered: nxrt_memory_api::DeviceKey,
) -> Option<EpError> {
    let expected = nxrt_memory_api::DeviceKey::device(expected_index);
    (offered != expected).then(|| {
        EpError::KernelFailed(format!(
            "cuda_ep: this execution provider serves CUDA device {}, but the allocator offered \
             serves {:?} {}; its pointers would not be valid where this EP uses them. Supply an \
             allocator for CUDA device {}.",
            expected.index, offered.tier, offered.index, expected.index
        ))
    })
}

/// The CUDA EP could not build its one built-in memory mechanism.
///
/// # Why this is fatal rather than a fallback
///
/// It used to fall back to an eager `cuMemAlloc` allocator, which meant a
/// machine whose driver cannot do virtual memory management ran anyway — with
/// device allocations that were not charged to the ledger, could not be made
/// during CUDA-graph capture, and behaved unlike every machine the change had
/// been measured on. That is a silent capability downgrade, and the way it
/// surfaced was as an unexplained accounting or capture failure much later.
///
/// Failing here trades that for one loud error at the point the capability is
/// actually missing, naming the boundary and the supported way out.
pub(super) fn vmm_unavailable(
    ordinal: u32,
    requested_limit: Option<u64>,
    error: impl std::fmt::Display,
) -> EpError {
    EpError::KernelFailed(format!(
        "cuda_ep: CUDA device {ordinal} cannot provide the virtual memory management (VMM) \
         arena, which is this execution provider's only built-in device memory mechanism: \
         {error}.\nSupport boundary: the arena needs a CUDA driver whose virtual memory \
         management entry points (cuMemAddressReserve, cuMemCreate, cuMemMap, cuMemSetAccess) \
         work on this device; devices and driver builds without them are not supported by the \
         built-in mechanism. The unsupported case is detected at construction by \
         cuMemAddressReserve, whose failure is propagated rather than absorbed; the \
         allocation-granularity query is not a capability check, because a driver refusal or a \
         reported zero is replaced with a 2 MiB default.\nOptions: run on a device \
         and driver that support CUDA VMM, or supply your own allocator — including an eager \
         cuMemAlloc one — as `CudaProviderConfig::memory` when calling \
         `CudaExecutionProvider::from_config`.{}",
        requested_limit
            .map(|bytes| format!(
                "\nThis provider was additionally asked for a managed no-spill VRAM limit of \
                 {bytes} bytes, which the arena is required for."
            ))
            .unwrap_or_default()
    ))
}

/// The one allocator mechanism selected for this provider.
///
/// There is exactly one, and which one it is is decided once, at construction.
/// [`Vmm`](Self::Vmm) is the built-in mechanism and is what every provider gets
/// unless a caller explicitly selects another at construction;
/// [`Injected`](Self::Injected) is a caller-supplied allocator selected through
/// [`CudaProviderConfig::memory`].
///
/// The built-in variant stays concrete so its governor-specific capacity-token
/// path keeps working without caching a second allocator or capability handle.
/// Every generic capability lookup still starts from [`CudaMemory::allocator`].
///
/// There is deliberately no third variant for a *built-in* eager allocator.
/// Storing one beside the arena is what made "which mechanism is live" a
/// question with two answers, and neither the accounting nor the capture-safety
/// invariants held for both.
pub(super) enum CudaMemory {
    Injected(Arc<dyn nxrt_memory_api::DeviceAllocator>),
    Vmm(Arc<crate::vmm_allocator::CudaVmmAllocator>),
}

#[derive(Debug)]
pub(super) struct AllocatorTeardownCompletion {
    pub(super) done: Arc<AtomicBool>,
}

impl Drop for AllocatorTeardownCompletion {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

/// Transparent allocator wrapper whose completion signal fires only after the
/// inner allocator destructor and every queue-producing field have finished.
pub(super) struct TeardownTrackedAllocator {
    /// Dropped first. Its destructor may enqueue reservation teardown.
    pub(super) inner: Arc<dyn DeviceAllocator>,
    /// Dropped second, after `inner` destruction returns.
    pub(super) _completion: AllocatorTeardownCompletion,
}

#[derive(Debug, Default)]
pub(super) struct WorkspaceReleaseBarrier {
    pending: Mutex<HashMap<nxrt_memory_api::AllocationIdentity, AllocationSettlementWait>>,
}

impl WorkspaceReleaseBarrier {
    pub(super) fn capture(&self, workspace: &WorkspaceAllocation) -> bool {
        let Some(wait) = workspace.buffer().managed_settlement_wait() else {
            return false;
        };
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(wait.identity(), wait);
        true
    }

    pub(super) fn wait(&self, timeout: std::time::Duration) -> Option<AllocationSettlementStatus> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let waits = self
                .pending
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .values()
                .cloned()
                .collect::<Vec<_>>();
            if waits.is_empty() {
                return None;
            }
            let mut released = Vec::new();
            let mut retained = None;
            let mut pending_status = false;
            for wait in waits {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                match wait.wait(remaining) {
                    AllocationSettlementStatus::Released => released.push(wait.identity()),
                    AllocationSettlementStatus::Retained(state) => {
                        retained.get_or_insert(state);
                    }
                    AllocationSettlementStatus::Pending => pending_status = true,
                }
            }
            let mut pending = self
                .pending
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for identity in released {
                pending.remove(&identity);
            }
            if let Some(state) = retained {
                return Some(AllocationSettlementStatus::Retained(state));
            }
            if pending_status || std::time::Instant::now() >= deadline {
                return Some(AllocationSettlementStatus::Pending);
            }
            if pending.is_empty() {
                return Some(AllocationSettlementStatus::Released);
            }
            drop(pending);
        }
    }
}

impl std::fmt::Debug for TeardownTrackedAllocator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TeardownTrackedAllocator")
            .field("inner", &self.inner)
            .finish_non_exhaustive()
    }
}

impl DeviceAllocator for TeardownTrackedAllocator {
    fn allocate(
        &self,
        bytes: usize,
        align: usize,
    ) -> std::result::Result<NonNull<u8>, nxrt_memory_api::MemoryError> {
        self.inner.allocate(bytes, align)
    }

    unsafe fn release(
        &self,
        ptr: NonNull<u8>,
        bytes: usize,
        align: usize,
    ) -> AllocationReleaseOutcome {
        // SAFETY: delegated under the identical allocator contract.
        unsafe { self.inner.release(ptr, bytes, align) }
    }

    fn device(&self) -> nxrt_memory_api::DeviceKey {
        self.inner.device()
    }

    fn commits_on_demand(&self) -> bool {
        self.inner.commits_on_demand()
    }

    fn as_virtual_backing(&self) -> Option<&dyn nxrt_memory_api::VirtualBacking> {
        self.inner.as_virtual_backing()
    }

    fn as_shared_mapping(&self) -> Option<&dyn nxrt_memory_api::SharedMapping> {
        self.inner.as_shared_mapping()
    }
}

impl CudaMemory {
    fn allocator(&self) -> &dyn nxrt_memory_api::DeviceAllocator {
        match self {
            Self::Injected(allocator) => allocator.as_ref(),
            Self::Vmm(arena) => arena.as_ref(),
        }
    }

    /// The selected allocator as one shared handle, for binding registration.
    ///
    /// The VMM variant stays concrete in this enum so its governor-specific
    /// capacity path keeps working, but the registry is handed the *same*
    /// object: one mechanism, one coherent allocator, one release path.
    pub(super) fn allocator_arc(&self) -> Arc<dyn nxrt_memory_api::DeviceAllocator> {
        match self {
            Self::Injected(allocator) => Arc::clone(allocator),
            Self::Vmm(arena) => Arc::clone(arena) as Arc<dyn nxrt_memory_api::DeviceAllocator>,
        }
    }

    pub(super) fn vmm(&self) -> Option<&Arc<crate::vmm_allocator::CudaVmmAllocator>> {
        match self {
            Self::Injected(_) => None,
            Self::Vmm(arena) => Some(arena),
        }
    }
}

pub(super) fn assert_commit_buffer_devices(
    expected: DeviceId,
    ranges: &[(&DeviceBuffer, usize, usize)],
) {
    for &(buffer, _, _) in ranges {
        assert_eq!(
            buffer.device(),
            expected,
            "cuda_ep: refusing to commit a buffer from device {:?}",
            buffer.device()
        );
    }
}

/// Construction-only choices for one CUDA execution provider.
/// Allocator and registration identities cannot be replaced after construction.
pub struct CudaProviderConfig {
    pub offload_policy: DeviceOffloadPolicy,
    pub governor: Option<Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>>,
    pub manager: Option<ProcessMemoryManager>,
    pub route_residency_config: ExecutorRouteResidencyConfig,
    /// Authoritative external allocator; None selects the built-in VMM arena.
    /// Its device must match the requested CUDA ordinal, checked before CUDA init.
    pub memory: Option<Arc<dyn nxrt_memory_api::DeviceAllocator>>,
}

impl Default for CudaProviderConfig {
    fn default() -> Self {
        Self {
            offload_policy: DeviceOffloadPolicy::from_env(),
            governor: None,
            manager: None,
            route_residency_config: CudaExecutionProvider::route_residency_config_from_env(),
            memory: None,
        }
    }
}

/// One selected native allocation domain, independent of graph/execution state.
/// The provider and retained artifacts share ownership; runtime holds only Weak.
/// Runtime is borrowed during admission, never retained in this state.
pub(crate) struct CudaAllocationDomain {
    // Release selected allocator references before registration and its pins.
    pub(super) memory: CudaMemory,
    pub(super) memory_binding: CudaMemoryBinding,
    pub(super) governor: Option<Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>>,
    pub(super) attribution: Arc<CudaMappedAttribution>,
    pub(super) ep_allocations: Arc<AtomicU64>,
    pub(super) ep_frees: Arc<AtomicU64>,
    pub(super) closed: AtomicBool,
    pub(super) device: DeviceId,
    pub(super) dynamic_kv_weight_lending: bool,
    #[cfg(any(test, feature = "gpu-tests"))]
    pub(super) fail_next_allocation: AtomicBool,
    // Last: allocator/registration teardown can still enqueue physical work.
    pub(super) release_queue: Arc<CudaDeferredReleaseQueue>,
}

impl CudaAllocationDomain {
    pub(crate) fn counter_handles(&self) -> (Arc<AtomicU64>, Arc<AtomicU64>) {
        (Arc::clone(&self.ep_allocations), Arc::clone(&self.ep_frees))
    }

    pub(crate) fn device(&self) -> DeviceId {
        self.device
    }

    pub(crate) fn retire_owned(&self, buffer: DeviceBuffer) -> Result<()> {
        if buffer.is_borrowed() {
            return Ok(());
        }
        let required = buffer.requires_backing_release();
        let ownership = self.take_owned(buffer)?;
        let ownership = require_supported_retirement(ownership, required)?;
        enqueue_native_release(&self.release_queue, ownership, self.release_accounting())
    }

    pub(crate) fn quarantine_owned(
        &self,
        buffer: DeviceBuffer,
        reason: nxrt_memory_api::QuarantineReason,
    ) -> Result<AllocationReleaseOutcome> {
        prepare_native_release(self.take_owned(buffer)?).map(|prepared| prepared.quarantine(reason))
    }

    fn take_owned(&self, buffer: DeviceBuffer) -> Result<BoundBufferOwnership> {
        let ownership = match buffer.into_bound_ownership() {
            Ok(owner) => owner,
            Err(foreign) => {
                // Fail closed: without binding-issued ownership there is no
                // generation to validate, so freeing would be a pointer-only
                // retry over an address this provider cannot prove it owns. The
                // buffer is dropped without being freed, which leaks rather than
                // risking a double free.
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: refusing to free a {} byte buffer on CUDA device {} that carries no \
                     binding-issued ownership; this provider only releases allocations its own \
                     bound allocator issued",
                    foreign.len(),
                    self.device.index
                )));
            }
        };
        let binding_identity = ownership.owner().identity().binding();
        let known_mechanism =
            binding_identity.mechanism() == self.memory_binding.mechanism.identity();
        if binding_identity.provider_context() != self.memory_binding.context.identity()
            || !known_mechanism
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: refusing to enqueue release for allocation {:?} on CUDA device {}: its \
                 provider context/mechanism is not owned by this execution provider, so this \
                 provider's stream fences and accounting observer cannot order or settle it",
                ownership.owner().identity(),
                self.device.index
            )));
        }
        Ok(ownership)
    }

    pub(super) fn new(
        device: DeviceId,
        memory: CudaMemory,
        memory_binding: CudaMemoryBinding,
        governor: Option<Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>>,
        attribution: Arc<CudaMappedAttribution>,
        release_queue: Arc<CudaDeferredReleaseQueue>,
        dynamic_kv_weight_lending: bool,
    ) -> Self {
        Self {
            device,
            dynamic_kv_weight_lending,
            memory,
            memory_binding,
            governor,
            attribution,
            release_queue,
            ep_allocations: Arc::new(AtomicU64::new(0)),
            ep_frees: Arc::new(AtomicU64::new(0)),
            closed: AtomicBool::new(false),
            #[cfg(any(test, feature = "gpu-tests"))]
            fail_next_allocation: AtomicBool::new(false),
        }
    }

    /// The single allocator selected for this provider.
    pub(super) fn memory(&self) -> &dyn nxrt_memory_api::DeviceAllocator {
        self.memory.allocator()
    }

    /// The provider-managed mapped-growth path is intentionally narrower than
    /// generic `VirtualBacking`: it consumes governor capacity through inherent
    /// `CudaVmmAllocator` methods, so only the construction-selected in-tree VMM
    /// is eligible. Capability discovery and the explicit accounting promise
    /// are both checked from that selected allocator reference.
    pub(super) fn managed_vmm(&self) -> Option<&Arc<crate::vmm_allocator::CudaVmmAllocator>> {
        let arena = self.memory.vmm()?;
        let selected: &dyn nxrt_memory_api::DeviceAllocator = arena.as_ref();
        (selected.commits_on_demand() && selected.as_virtual_backing().is_some()).then_some(arena)
    }

    /// This binding's virtual-backing capability, or an actionable error.
    pub(super) fn bound_virtual_backing(
        &self,
        operation: &str,
    ) -> Result<Option<ScopedVirtualBacking>> {
        self.memory_binding
            .binding
            .virtual_backing()
            .map_err(|error| manager_failure(&format!("{operation}: capability lookup"), error))
    }

    pub(super) fn require_allocation_outside_capture(
        &self,
        runtime: &CudaRuntime,
        operation: &str,
        size: usize,
        alignment: usize,
    ) -> Result<()> {
        if runtime.is_capturing()? {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: cannot {operation} ({size} bytes aligned to {alignment}) during CUDA graph capture; abort recording and eagerly prepare retained backing before capture"
            )));
        }
        Ok(())
    }

    pub(super) fn reject_injected_allocation_failure(&self, _size: usize) -> Result<()> {
        #[cfg(any(test, feature = "gpu-tests"))]
        if self.fail_next_allocation.swap(false, Ordering::AcqRel) {
            return Err(EpError::OutOfMemory {
                requested: _size,
                available: 0,
            });
        }
        Ok(())
    }

    /// Shared cold admission for independently owned native storage. Workspace
    /// release-barrier waiting stays with the workspace caller; immutable weights
    /// do not wait for an unrelated lane. No second allocator or quota ledger.
    pub(crate) fn allocate_governed(
        &self,
        runtime: &CudaRuntime,
        size: usize,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<DeviceBuffer> {
        self.ensure_accepting_work("native owned allocations")?;
        self.require_allocation_outside_capture(
            runtime,
            &format!("allocate {role:?}"),
            size,
            alignment,
        )?;
        self.reject_injected_allocation_failure(size)?;
        let target_mapped = self.mapped_bytes_for_allocation(size, alignment)?;
        if let Some(grant) = self.prepare_mapped_growth(target_mapped, role)? {
            return self.allocate_with_mapped_growth_for_role(size, alignment, grant, role);
        }
        let full = 0..size;
        self.allocate_transaction(size, alignment, std::slice::from_ref(&full), role, true)
    }

    /// Allocate through the process manager while leaving stream/capability
    /// execution in this provider.
    ///
    /// `manage_eager_charge` is true for the migrated session workspace path.
    /// Remaining generic callers keep compatibility accounting until they move
    /// to a role/holder-aware transaction; their bytes are reported as
    /// unattributed rather than silently appearing governed.
    pub(super) fn allocate_transaction(
        &self,
        size: usize,
        alignment: usize,
        committed_ranges: &[std::ops::Range<usize>],
        role: MemoryRole,
        manage_eager_charge: bool,
    ) -> Result<DeviceBuffer> {
        self.ensure_accepting_work("device allocations")?;
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(EpError::AlignmentError);
        }
        let virtual_backing = self.bound_virtual_backing("allocating device memory")?;
        let reserve_bytes = match virtual_backing.as_ref() {
            Some(capability) => capability
                .mapped_bytes_for_allocation(size, alignment)
                .map_err(|error| manager_failure("cannot size mapped allocation", error))?,
            None => size as u64,
        };
        let charge_mode = if self.memory().commits_on_demand() && self.governor.is_some() {
            AllocationChargeMode::AuthorityManaged
        } else if manage_eager_charge && self.governor.is_some() {
            AllocationChargeMode::Managed
        } else {
            AllocationChargeMode::Compatibility
        };
        let delegated = self
            .memory_binding
            .authority
            .has_process_delegation(nxrt_memory_api::Tier::Device);
        let request = AllocationRequest {
            allocation_bytes: size,
            alignment,
            tier: nxrt_memory_api::Tier::Device,
            role,
            holder: self.memory_binding.holder.clone(),
            charge_mode,
            authority_reserve_bytes: if charge_mode == AllocationChargeMode::Compatibility {
                0
            } else {
                reserve_bytes
            },
            process_reserve_bytes: if charge_mode == AllocationChargeMode::Managed && !delegated {
                reserve_bytes
            } else {
                0
            },
        };
        let managed = self
            .memory_binding
            .binding
            .allocate_with(
                request,
                |context| match virtual_backing.as_ref() {
                    Some(_) => context.allocate_committed(committed_ranges),
                    None => context.allocate_owning(),
                },
                |owner| {
                    let physical = match virtual_backing.as_ref() {
                        Some(capability) => capability
                            .allocation_committed_bytes(owner)
                            .map_err(|error| AllocationStepError::new(error.to_string()))?
                            as u64,
                        None => size as u64,
                    };
                    Ok(match charge_mode {
                        AllocationChargeMode::Managed => AllocationPublication {
                            charged_bytes: physical,
                            process_reserved_bytes: if delegated { 0 } else { physical },
                            physical_bytes: Some(physical),
                            mapped_bytes: Some(physical),
                            unattributed_bytes: 0,
                            shared_physical: None,
                        },
                        AllocationChargeMode::AuthorityManaged => AllocationPublication {
                            // Generic virtual backing cannot expose how much of
                            // this mapping reused an authority-owned pool.
                            // Authority snapshots remain the charge source.
                            charged_bytes: 0,
                            process_reserved_bytes: 0,
                            physical_bytes: None,
                            mapped_bytes: Some(physical),
                            unattributed_bytes: 0,
                            shared_physical: None,
                        },
                        AllocationChargeMode::Compatibility => {
                            AllocationPublication::compatibility(physical, physical)
                        }
                    })
                },
            )
            .map_err(|error| manager_failure("allocation transaction failed", error))?;
        self.ep_allocations.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer::from_managed_allocation(
            Box::new(managed),
            self.device,
        ))
    }

    pub(super) fn allocate_with_mapped_growth_for_role(
        &self,
        size: usize,
        alignment: usize,
        grant: nxrt_memory_governor::MappedGrowthGrant,
        role: MemoryRole,
    ) -> Result<DeviceBuffer> {
        self.ensure_accepting_work("device allocations")?;
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(EpError::AlignmentError);
        }
        let full = 0..size;
        let Some(arena) = self.managed_vmm() else {
            return Err(EpError::KernelFailed(
                "cuda_ep: mapped growth requires the construction-selected CUDA VMM allocator; \
                 no second allocator handle or capability downcast is used"
                    .into(),
            ));
        };
        let requested = grant.requested_bytes();
        let grant = std::cell::RefCell::new(Some(grant));
        let additional_owned = std::cell::Cell::new(0_u64);
        let newly_mapped = std::cell::Cell::new(0_u64);
        let managed = self
            .memory_binding
            .binding
            .allocate_with(
                AllocationRequest::authority_managed(
                    size,
                    alignment,
                    nxrt_memory_api::Tier::Device,
                    role,
                    self.memory_binding.holder.clone(),
                    requested,
                ),
                |context| {
                    let result = {
                        let mut grant = grant.borrow_mut();
                        let grant = grant.as_mut().expect("growth grant is live until commit");
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            arena.allocate_committed_with_capacity(
                                size,
                                alignment,
                                std::slice::from_ref(&full),
                                grant.physical_capacity(),
                            )
                        }))
                        .unwrap_or_else(|_| {
                            Err(nxrt_memory_api::MemoryError::AllocationOwnershipRetained {
                                tier: nxrt_memory_api::Tier::Device.name(),
                                requested: size as u64,
                                reason: "CUDA mapped backing allocator panicked before publication"
                                    .into(),
                                outcome: Box::new(AllocationReleaseOutcome::completion_unknown(
                                    0, size, alignment,
                                )),
                            })
                        })
                    };
                    let allocation = match result {
                        Ok(allocation) => allocation,
                        Err(
                            error @ nxrt_memory_api::MemoryError::AllocationOwnershipRetained {
                                ..
                            },
                        ) => {
                            grant
                                .borrow_mut()
                                .take()
                                .expect("growth grant remains provisional")
                                .retain_unknown();
                            // This unpublished allocation has no observer that
                            // can settle its attribution. Pin the actual zone
                            // owner as well as the manager's provisional funds.
                            std::mem::forget(Arc::clone(&self.attribution));
                            return Err(AllocationStepError::from(error));
                        }
                        Err(error) => return Err(AllocationStepError::from(error)),
                    };
                    additional_owned.set(allocation.additional_owned_bytes);
                    newly_mapped.set(allocation.newly_mapped_bytes);
                    // SAFETY: the arena registered in this binding just returned
                    // this unique live allocation and no other owner exists.
                    match unsafe { context.adopt_allocation(allocation.allocation) } {
                        Ok(owner) => Ok(owner),
                        Err(error) => {
                            // No identity escaped. Try the Phase-4 structured
                            // release immediately; a partial failure must retain
                            // the residual mapped attribution while always
                            // releasing the growth-operation guard.
                            // SAFETY: this is the exact unique allocation just
                            // returned by `arena`.
                            let outcome =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    // SAFETY: this exact allocation has no other owner.
                                    unsafe { arena.release(allocation.allocation, size, alignment) }
                                }))
                                .unwrap_or_else(|_| {
                                    AllocationReleaseOutcome::completion_unknown(
                                        allocation.allocation.as_ptr() as usize,
                                        size,
                                        alignment,
                                    )
                                });
                            if outcome.is_complete() {
                                Err(error)
                            } else {
                                let grant = grant
                                    .borrow_mut()
                                    .take()
                                    .expect("growth grant remains provisional");
                                let retained_mapped = allocation
                                    .newly_mapped_bytes
                                    .saturating_sub(outcome.unmapped_bytes());
                                let settlement = grant.settle_retained_bytes(retained_mapped);
                                std::mem::forget(Arc::clone(&self.attribution));
                                Err(AllocationStepError::retained(format!(
                                    "could not publish mapped-capacity ownership ({error}); \
                                     structured rollback left {} byte(s) retained and {} byte(s) \
                                     mapped{}",
                                    outcome
                                        .residual()
                                        .map_or(size as u64, |residual| residual.retained_bytes),
                                    retained_mapped,
                                    settlement.err().map_or(String::new(), |error| format!(
                                        "; conservative attribution settlement reported: \
                                             {error}"
                                    ))
                                )))
                            }
                        }
                    }
                },
                |_| {
                    let actual = newly_mapped.get();
                    grant
                        .borrow_mut()
                        .take()
                        .expect("growth grant commits once")
                        .commit_bytes(actual)
                        .map_err(AllocationStepError::from)?;
                    Ok(AllocationPublication {
                        charged_bytes: additional_owned.get(),
                        process_reserved_bytes: 0,
                        // Physical handles belong to the authority pool and may
                        // outlive this allocation. Per-allocation residency is
                        // therefore unknown rather than equated to mapping.
                        physical_bytes: None,
                        mapped_bytes: Some(actual),
                        unattributed_bytes: 0,
                        shared_physical: None,
                    })
                },
            )
            .map_err(|error| {
                manager_failure("mapped-growth allocation transaction failed", error)
            })?;
        self.ep_allocations.fetch_add(1, Ordering::Relaxed);
        Ok(DeviceBuffer::from_managed_allocation(
            Box::new(managed),
            self.device,
        ))
    }

    /// Refuse new provider-owned work after shutdown or teardown.
    ///
    /// Releases of memory this provider already issued keep working: they are
    /// ownership this provider is *obliged* to settle, not new work.
    fn ensure_accepting_work(&self, operation: &str) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: the execution provider for CUDA device {} has been shut down and no \
                 longer accepts {operation}; already-issued allocations can still be released",
                self.device.index
            )));
        }
        Ok(())
    }

    /// The accounting observer a deferred release reports its outcome to.
    pub(super) fn release_accounting(&self) -> Arc<dyn ReleaseObserver> {
        Arc::new(CudaReleaseAccounting {
            attribution: Arc::clone(&self.attribution),
            frees: Arc::clone(&self.ep_frees),
        })
    }

    pub(super) fn refund_canonical_mapped_zone(&self, unmapped: u64) {
        self.attribution.refund(unmapped);
    }

    pub(super) fn mapped_bytes_for_allocation(
        &self,
        bytes: usize,
        alignment: usize,
    ) -> Result<u64> {
        match self.memory().as_virtual_backing() {
            Some(virtual_backing) => virtual_backing
                .mapped_bytes_for_allocation(bytes, alignment)
                .map_err(EpError::Memory),
            None => Ok(bytes as u64),
        }
    }

    pub(super) fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: nxrt_memory_api::MemoryRole,
    ) -> Result<Option<nxrt_memory_governor::MappedGrowthGrant>> {
        if bytes == 0 || !self.dynamic_kv_weight_lending || self.managed_vmm().is_none() {
            return Ok(None);
        }
        let Some(governor) = self.governor.as_deref() else {
            eprintln!(
                "cuda_ep: WARNING: dynamic mapped growth requested without an authority \
                 participant; continuing with ordinary allocator admission"
            );
            return Ok(None);
        };
        let mut requesters = self
            .attribution
            .requesters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Content roles remain distinct in their leases and metrics, but every
        // allocation in this suballocating arena shares one mapped allowance.
        let role = mapped_attribution_role(role);
        let requester = match requesters.entry(role) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let holder = match role {
                    nxrt_memory_api::MemoryRole::KvCache => nxrt_memory_governor::HolderId::new(65),
                    _ => nxrt_memory_governor::HolderId::new(66),
                };
                entry.insert(
                    governor
                        .reserve_mapped_allowance(nxrt_memory_api::Tier::Device, 0, role, holder)
                        .map_err(EpError::Memory)?,
                )
            }
        };
        governor
            .prepare_mapped_growth(requester, bytes)
            .map(Some)
            .map_err(EpError::Memory)
    }
}
