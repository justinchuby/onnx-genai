//! The [`CudaExecutionProvider`]: a GPU execution provider backed by cudarc,
//! dynamically loaded NVIDIA libraries, and NVRTC kernels. See
//! `docs/execution/CUDA_COVERAGE.md` for current operator coverage.
//!
//! # Memory & safety model
//!
//! Mirrors the ep-api safety contract used by the CPU EP, but the buffers live
//! in **device** memory:
//!
//! 1. **Owner-frees** — every [`allocate`](CudaExecutionProvider::allocate)
//!    (`cuMemAlloc`) pairs with exactly one
//!    [`deallocate`](CudaExecutionProvider::deallocate) (`cuMemFree`).
//!    [`onnx_runtime_ep_api::DeviceBuffer`] has no `Drop`, so a dropped handle
//!    leaks but never double-frees.
//! 2. **No cross-EP free** — `deallocate`/`copy` assert the buffer's device
//!    matches this EP's `CUDA:ordinal`.
//! 3. **Bounds** — `copy` rejects a `size` larger than either endpoint.
//! 4. **Opaque device pointers** — a CUDA device pointer is *not* host-
//!    dereferenceable; it only travels between `allocate`, `copy`, and kernels,
//!    exactly as [`onnx_runtime_ep_api::DeviceBuffer`] documents for CUDA.
//! 5. **Bound ownership** — every buffer this EP hands out carries the
//!    binding-issued [`OwningAllocation`] that minted it, and final release
//!    consumes that owner, so a stale handle over a reused device address is
//!    refused instead of freeing a live allocation. A buffer that carries no
//!    binding-issued ownership therefore **fails closed** in `deallocate`: it
//!    is refused rather than freed on the strength of its address alone.
//!
//!    This matters at one ABI boundary. ORT's plugin allocator `Free` callback
//!    receives only a pointer, so
//!    `onnx-runtime-ep-plugin`'s `device_free` rebuilds a raw `DeviceBuffer`
//!    from its own pointer→size table. That reconstructed buffer has no owner,
//!    so this EP refuses it. Wiring that path back up means keeping the
//!    `DeviceBuffer` itself in that table instead of its size — the table is
//!    already keyed by the pointer — which is a change in the plugin crate, not
//!    here. The CUDA plugin cdylib is feature-gated and documented as
//!    unvalidated on hardware (issue #768).

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use onnx_runtime_ep_api::{
    BoundBufferOwnership, Cost, DeviceBuffer, DeviceGraphOwner, DeviceGraphSlot, DeviceGraphToken,
    DevicePtr, EpConfig, EpError, ExecutionProvider, ExecutionProviderCapabilities,
    ExpertWeightGroup, Fence, HostToDeviceCopier, Kernel, KernelMatch, LazyWeight, OpRegistry,
    PagedWeight, Result, SealedDeviceAllocation, WorkspaceAllocation, deny,
    executor_artifacts::ExecutorArtifactGeneration, executor_artifacts::ExecutorArtifactPending,
    executor_artifacts::ExecutorArtifactPolicy, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorArtifactReadinessEpoch, executor_artifacts::ExecutorArtifactReport,
    executor_artifacts::ExecutorArtifactState, executor_artifacts::ExecutorInstanceId,
    executor_artifacts::ExecutorKernelScope, executor_artifacts::ExecutorRouteResidencyConfig,
    structural_input_bytes,
};
use onnx_runtime_ir::{
    DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorLayout, ValueId,
};
use onnx_runtime_memory_api::{
    AllocationIdentity, AllocationReleaseOutcome, BindingError, DeviceAllocator, MemoryRole,
    OwningAllocation, ProviderContextIdentity,
};
use onnx_runtime_memory_governor::{
    AllocationChargeMode, AllocationPublication, AllocationRequest, AllocationSettlementStatus,
    AllocationSettlementToken, AllocationSettlementWait, AllocationStepError,
    AllocationTransactionError, ProcessMemoryManager, RegisteredMemoryAuthority,
    RegisteredMemoryContext, RegisteredMemoryHolder, RegisteredMemoryMechanism,
    ScopedMemoryBinding, ScopedVirtualBacking,
};

use crate::kernels::build_cuda_registry_for_contract;
use crate::kernels::conv_transpose::Contract as ConvTransposeContract;
use crate::kernels::csa_checkpoint::CsaMetrics;
use crate::optimizer::cuda_optimization_passes;
use crate::route_residency::{
    RouteResidencyBindingReject, RouteResidencyBoundary, RouteResidencyDiagnostics,
    RouteResidencyInstallOutcome, build_route_residency_boundaries,
};
use crate::runtime::{CudaRuntime, cuptr};
use crate::weight_paging::{
    CudaWeightResidency, DeviceOffloadPolicy, PrefillRoute, RouteReservationRetirementCleanup,
    RouteReservationRetirementStart, RouteReservationRetirementStats,
};
use onnx_runtime_cuda_memory::deferred_release::{
    CudaDeferredReleaseQueue, DEFAULT_DEFERRED_RELEASE_CAPACITY, DeferredActionOutcome,
    DeferredReleaseAction, DeferredReleaseStats, ReleaseObserver, StreamOrderedKeepAlive,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteResidencyExecutorStatus {
    pub finalization_attempts: u64,
    pub readiness_epoch: Option<ExecutorArtifactReadinessEpoch>,
    pub pending: Option<ExecutorArtifactPending>,
    pub drain_calls: u64,
    pub drained: bool,
    pub outcome: Option<RouteResidencyInstallOutcome>,
    pub producer_nodes: usize,
    pub retained_banks: usize,
    pub reservation_generation: Option<u64>,
    pub reservation_removals: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteResidencyRetirementCensus {
    pub active_registry_entries: usize,
    pub retirement_registry_entries: usize,
    pub live_retirement_records: usize,
    pub reservation_registry_entries: usize,
    pub retirements_started: u64,
    pub deferred_cleanups: u64,
    pub cleanups_scheduled: u64,
    pub cleanups_executed: u64,
    pub prepared_rollbacks: u64,
}

#[doc(hidden)]
pub struct RoutePrepareCommitInterlock {
    admitted: std::sync::Barrier,
    resume: std::sync::Barrier,
}

impl RoutePrepareCommitInterlock {
    pub fn new() -> Self {
        Self {
            admitted: std::sync::Barrier::new(2),
            resume: std::sync::Barrier::new(2),
        }
    }

    pub fn wait_until_prepared(&self) {
        self.admitted.wait();
    }

    pub fn resume_commit(&self) {
        self.resume.wait();
    }

    #[cfg(feature = "gpu-tests")]
    fn pause_before_commit(&self) {
        self.admitted.wait();
        self.resume.wait();
    }
}

impl Default for RoutePrepareCommitInterlock {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Default)]
struct ExecutorRouteResidencyState {
    finalization_attempts: u64,
    readiness_epoch: Option<ExecutorArtifactReadinessEpoch>,
    pending: Option<ExecutorArtifactPending>,
    drain_calls: u64,
    drained: bool,
    outcome: Option<RouteResidencyInstallOutcome>,
    boundaries: Vec<Arc<RouteResidencyBoundary>>,
    armed_sources: Vec<Arc<crate::kernels::qmoe::QMoERouteTelemetry>>,
    retained_artifacts: Option<Arc<Vec<ExpertWeightGroup>>>,
    reservation_health: Option<Arc<crate::weight_paging::RouteReservationHealth>>,
    reservation_generation: Option<u64>,
    reservation_removals: u64,
    finalization_admission: Option<RouteFinalizationAdmission>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RouteFinalizationAdmission {
    token: u64,
    readiness: ExecutorArtifactReadinessEpoch,
}

fn route_finalization_commit_is_live(
    state: Option<&ExecutorRouteResidencyState>,
    admission: RouteFinalizationAdmission,
    retired_requirement_is_live: bool,
) -> bool {
    state.is_some_and(|state| {
        !state.drained
            && state.finalization_admission == Some(admission)
            && !retired_requirement_is_live
    })
}

enum PreparedRouteFinalization {
    Complete(RouteResidencyInstallOutcome),
    Pending(ExecutorArtifactPending),
    Installed(PreparedRouteResidencyInstallation),
}

struct PreparedRouteResidencyInstallation {
    executor: ExecutorInstanceId,
    residency: Arc<CudaWeightResidency>,
    groups: Vec<ExpertWeightGroup>,
    boundaries: Vec<RouteResidencyBoundary>,
    armed_sources: Vec<Arc<crate::kernels::qmoe::QMoERouteTelemetry>>,
    health: Option<Arc<crate::weight_paging::RouteReservationHealth>>,
    rollback_counter: Arc<AtomicU64>,
    banks: usize,
    committed: bool,
}

impl PreparedRouteResidencyInstallation {
    fn commit(mut self, state: &mut ExecutorRouteResidencyState) -> usize {
        state.retained_artifacts = Some(Arc::new(std::mem::take(&mut self.groups)));
        state.boundaries = std::mem::take(&mut self.boundaries)
            .into_iter()
            .map(Arc::new)
            .collect();
        state.armed_sources = std::mem::take(&mut self.armed_sources);
        state.reservation_health = self.health.take();
        state.reservation_generation = state
            .reservation_health
            .as_ref()
            .and_then(|health| health.generation());
        state.outcome = Some(RouteResidencyInstallOutcome::Installed { banks: self.banks });
        self.committed = true;
        self.banks
    }
}

impl Drop for PreparedRouteResidencyInstallation {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for source in &self.armed_sources {
            source.disarm_route_telemetry();
        }
        if self.residency.remove_route_bank_reservations(self.executor) {
            self.rollback_counter.fetch_add(1, Ordering::Relaxed);
        }
    }
}

struct RouteReservationRetirementAction {
    executor: ExecutorInstanceId,
    generation: Option<u64>,
    boundaries: Vec<Arc<RouteResidencyBoundary>>,
    armed_sources: Vec<Arc<crate::kernels::qmoe::QMoERouteTelemetry>>,
    residency: Arc<CudaWeightResidency>,
    reservation_count: usize,
    bytes: u64,
    health: Weak<crate::weight_paging::RouteReservationHealth>,
}

impl std::fmt::Debug for RouteReservationRetirementAction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RouteReservationRetirementAction")
            .field("executor", &self.executor)
            .field("generation", &self.generation)
            .field("boundaries", &self.boundaries.len())
            .field("armed_sources", &self.armed_sources.len())
            .field("reservations", &self.reservation_count)
            .finish()
    }
}

impl DeferredReleaseAction for RouteReservationRetirementAction {
    fn execute(self: Box<Self>) -> DeferredActionOutcome {
        let mut action = *self;
        let health = action.health.upgrade();
        for source in action.armed_sources.drain(..) {
            source.disarm_route_telemetry();
        }
        action.boundaries.clear();
        drop(
            action
                .residency
                .take_route_bank_reservations(action.executor),
        );
        if let Some(health) = health {
            health.complete_retirement();
        }
        DeferredActionOutcome::released(0)
    }

    fn label(&self) -> &'static str {
        "route-reservation-retirement"
    }

    fn bytes(&self) -> u64 {
        self.bytes
    }
}

struct RouteReservationRetirementSubmission {
    queue: Arc<CudaDeferredReleaseQueue>,
    action: RouteReservationRetirementAction,
}

impl std::fmt::Debug for RouteReservationRetirementSubmission {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RouteReservationRetirementSubmission")
            .field("action", &self.action)
            .finish_non_exhaustive()
    }
}

impl RouteReservationRetirementCleanup for RouteReservationRetirementSubmission {
    fn schedule(self: Box<Self>) {
        let Self { queue, action } = *self;
        if let Err(refused) = queue.enqueue(action) {
            let detail = format!(
                "route-reservation retirement enqueue was refused as {}; exact mapping ownership \
                 remains quarantined",
                refused.rejection.name()
            );
            queue.retain_refused(refused, detail);
        }
    }
}

pub(crate) enum RouteArtifactFinalization {
    Disabled,
    Declined,
    Required,
    Pending(ExecutorArtifactPending),
}

static NEXT_ARTIFACT_PROVIDER_ID: AtomicU64 = AtomicU64::new(1);

fn issue_artifact_provider_id() -> Result<ExecutorArtifactProviderId> {
    NEXT_ARTIFACT_PROVIDER_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
            next.checked_add(1)
        })
        .map(ExecutorArtifactProviderId::from_raw)
        .map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep: executor artifact provider identity space exhausted; refusing to wrap \
                 and create an ABA collision"
                    .to_string(),
            )
        })
}

/// The provider-owned mapped-attribution zone.
///
/// This is the governor allowance every allocation in the one suballocating
/// arena is charged against. It lives behind an `Arc` because a *deferred*
/// release refunds it after the provider call that started the release has
/// already returned — possibly after the provider itself is gone.
#[derive(Debug, Default)]
pub(crate) struct CudaMappedAttribution {
    requesters: Mutex<
        HashMap<onnx_runtime_memory_api::MemoryRole, onnx_runtime_memory_governor::MappedAllowance>,
    >,
}

impl CudaMappedAttribution {
    fn allowance(
        &self,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> Option<onnx_runtime_memory_governor::MappedAllowance> {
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
            onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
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
struct CudaProviderContextPin {
    #[allow(dead_code)]
    queue: Arc<CudaDeferredReleaseQueue>,
}

struct CudaConstructionQueueGuard {
    queue: Arc<CudaDeferredReleaseQueue>,
    armed: bool,
}

impl CudaConstructionQueueGuard {
    fn new(queue: Arc<CudaDeferredReleaseQueue>) -> Self {
        Self { queue, armed: true }
    }

    fn disarm(&mut self) {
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
struct CudaAuthorityPin {
    #[allow(dead_code)]
    device: u32,
}

/// Provider accounting applied from the **actual** structured release outcome.
///
/// This runs on the queue worker after the release completed, so the mapped
/// refund and the free counter follow what happened rather than what the
/// caller hoped would happen. Quarantined ownership refunds only what was
/// really unmapped and is never counted as a physical free.
#[derive(Debug)]
struct CudaReleaseAccounting {
    attribution: Arc<CudaMappedAttribution>,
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
struct ManagedCudaReleaseAccounting {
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
enum NativePreparedRelease {
    Binding(onnx_runtime_memory_api::PreparedAllocationRelease),
    Managed(onnx_runtime_memory_governor::ManagedPreparedRelease),
}

impl NativePreparedRelease {
    fn quarantine(
        self,
        reason: onnx_runtime_memory_api::QuarantineReason,
    ) -> AllocationReleaseOutcome {
        match self {
            Self::Binding(prepared) => prepared.quarantine(reason),
            Self::Managed(prepared) => prepared.quarantine(reason),
        }
    }
}

fn prepare_native_release(ownership: BoundBufferOwnership) -> Result<NativePreparedRelease> {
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
fn enqueue_native_release(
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
struct SealedUploadRetirementError {
    #[source]
    upload: EpError,
    retirement: EpError,
}

fn sealed_upload_failure(upload: EpError, retirement: Option<EpError>) -> EpError {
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
    buffer: Option<DeviceBuffer>,
    runtime: Weak<CudaRuntime>,
    release_queue: Weak<CudaDeferredReleaseQueue>,
    identity: AllocationIdentity,
    device: DeviceId,
    provider_context: ProviderContextIdentity,
    runtime_identity: usize,
    observer: Arc<dyn ReleaseObserver>,
}

/// CUDA's physical pool has no per-owner nonretaining release operation yet.
/// Never silently weaken a stronger request into ordinary pooled settlement.
/// No device memory is touched here; unproven/pending work remains quarantined.
fn require_supported_retirement(
    ownership: BoundBufferOwnership,
    require_backing_release: bool,
) -> Result<BoundBufferOwnership> {
    if !require_backing_release {
        return Ok(ownership);
    }
    let identity = ownership.owner().identity();
    let outcome = prepare_native_release(ownership)?
        .quarantine(onnx_runtime_memory_api::QuarantineReason::AllocatorRefused);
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
struct CudaMemoryBinding {
    /// Dropped before registration handles so allocator/reservation teardown
    /// keeps authority delegation and provider context alive.
    binding: ScopedMemoryBinding,
    mechanism: RegisteredMemoryMechanism,
    holder: RegisteredMemoryHolder,
    context: RegisteredMemoryContext,
    authority: RegisteredMemoryAuthority,
    manager: ProcessMemoryManager,
    cuda_context_identity: usize,
    allocator_teardown_complete: Arc<AtomicBool>,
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
struct CudaMemoryFailure<E: std::error::Error + Send + Sync + 'static> {
    operation: String,
    #[source]
    source: E,
}

fn binding_failure(operation: &str, error: BindingError) -> EpError {
    EpError::Backend {
        operation: "register CUDA memory backing",
        source: Box::new(CudaMemoryFailure {
            operation: operation.into(),
            source: error,
        }),
    }
}

fn manager_failure(operation: &str, error: AllocationTransactionError) -> EpError {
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
struct CudaHostToDeviceCopier {
    runtime: Arc<CudaRuntime>,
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

/// Default VRAM budget for the device weight-offload residency cache when
/// `ONNX_GENAI_WEIGHT_OFFLOAD` is enabled without an explicit
/// `ONNX_GENAI_WEIGHT_OFFLOAD_DEVICE_BYTES` override (4 GiB).
pub const DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES: u64 = 4 << 30;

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

static LAST_ALLOCATOR_RELEASE_QUARANTINED: AtomicU64 = AtomicU64::new(0);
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

fn record_allocator_release_observation(stats: DeferredReleaseStats) {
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
const RESERVATION_VRAM_MULTIPLE: usize = 16;

/// Floor for the arena reservation, used as-is when the device's VRAM cannot be
/// queried.
const RESERVATION_FLOOR_BYTES: usize = 1 << 40;

/// Smallest reservation the descending ladder will still accept.
const RESERVATION_MIN_BYTES: usize = 64 << 30;

/// Total VRAM of CUDA device `ordinal`, or `None` if the driver will not say.
///
/// Uses `cuDeviceTotalMem`, which needs only a device handle — no current
/// context — so it is safe to call while the provider is still being built.
fn device_total_memory_bytes(ordinal: u32) -> Option<usize> {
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
fn reservation_ladder(ordinal: u32) -> Vec<usize> {
    reservation_ladder_from_total(device_total_memory_bytes(ordinal))
}

/// The pure half of [`reservation_ladder`], separated so it can be tested
/// without a device present.
fn reservation_ladder_from_total(device_total: Option<usize>) -> Vec<usize> {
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

fn dynamic_lending_enabled() -> bool {
    dynamic_lending_enabled_for(
        std::env::var("ONNX_GENAI_DYNAMIC_KV_WEIGHT_LENDING")
            .ok()
            .as_deref(),
    )
}

/// Whether dynamic KV/weight mapped-allowance lending is active for this
/// process (default on; opt out with `ONNX_GENAI_DYNAMIC_KV_WEIGHT_LENDING=0`).
///
/// This is the exact predicate that, together with managed no-spill and an
/// on-demand-committing arena, decides in [`CudaExecutionProvider::adopt_memory_governor`]
/// whether the weight-residency cache is registered as a reclaimable mapped
/// holder. The engine loader queries it to gate elastic weight-budget sizing:
/// lending the full-context KV reservation to weights is only safe when that
/// reclaim path exists to give the space back as KV grows (issue #857).
pub fn dynamic_kv_weight_lending_enabled() -> bool {
    dynamic_lending_enabled()
}

fn mapped_attribution_role(
    _role: onnx_runtime_memory_api::MemoryRole,
) -> onnx_runtime_memory_api::MemoryRole {
    // This provider has one suballocating VMM arena. KV and both workspace
    // lifetimes can touch the same physical granule, so mapped attribution is
    // one arena zone even though their content leases/metrics remain distinct.
    onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false }
}

fn dynamic_lending_enabled_for(value: Option<&str>) -> bool {
    !value.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// Whether this provider runs the governed dynamic KV/weight lending strategy.
///
/// Since Phase 7 this no longer selects *whether* the VMM arena is used -- the
/// arena is the only built-in mechanism and is always built. It selects only
/// how the arena is configured: lending providers get a bounded retained
/// physical-handle pool charged to the governor's authority, and everything
/// else gets the plain arena.
fn auto_dynamic_lending_for(
    governor_present: bool,
    policy: &DeviceOffloadPolicy,
    lending_enabled: bool,
) -> bool {
    governor_present && policy.managed_no_spill && lending_enabled
}

fn validate_offload_policy(policy: &DeviceOffloadPolicy) -> Result<()> {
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
/// [`DeviceAllocator::device`]: onnx_runtime_memory_api::DeviceAllocator::device
fn reject_foreign_device(
    expected_index: u32,
    offered: onnx_runtime_memory_api::DeviceKey,
) -> Option<EpError> {
    let expected = onnx_runtime_memory_api::DeviceKey::device(expected_index);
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
fn vmm_unavailable(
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
enum CudaMemory {
    Injected(Arc<dyn onnx_runtime_memory_api::DeviceAllocator>),
    Vmm(Arc<crate::vmm_allocator::CudaVmmAllocator>),
}

#[derive(Debug)]
struct AllocatorTeardownCompletion {
    done: Arc<AtomicBool>,
}

impl Drop for AllocatorTeardownCompletion {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Release);
    }
}

/// Transparent allocator wrapper whose completion signal fires only after the
/// inner allocator destructor and every queue-producing field have finished.
struct TeardownTrackedAllocator {
    /// Dropped first. Its destructor may enqueue reservation teardown.
    inner: Arc<dyn DeviceAllocator>,
    /// Dropped second, after `inner` destruction returns.
    _completion: AllocatorTeardownCompletion,
}

#[derive(Debug, Default)]
struct WorkspaceReleaseBarrier {
    pending: Mutex<HashMap<onnx_runtime_memory_api::AllocationIdentity, AllocationSettlementWait>>,
}

impl WorkspaceReleaseBarrier {
    fn capture(&self, workspace: &WorkspaceAllocation) -> bool {
        let Some(wait) = workspace.buffer().managed_settlement_wait() else {
            return false;
        };
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(wait.identity(), wait);
        true
    }

    fn wait(&self, timeout: std::time::Duration) -> Option<AllocationSettlementStatus> {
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
    ) -> std::result::Result<NonNull<u8>, onnx_runtime_memory_api::MemoryError> {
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

    fn device(&self) -> onnx_runtime_memory_api::DeviceKey {
        self.inner.device()
    }

    fn commits_on_demand(&self) -> bool {
        self.inner.commits_on_demand()
    }

    fn as_virtual_backing(&self) -> Option<&dyn onnx_runtime_memory_api::VirtualBacking> {
        self.inner.as_virtual_backing()
    }

    fn as_shared_mapping(&self) -> Option<&dyn onnx_runtime_memory_api::SharedMapping> {
        self.inner.as_shared_mapping()
    }
}

impl CudaMemory {
    fn allocator(&self) -> &dyn onnx_runtime_memory_api::DeviceAllocator {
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
    fn allocator_arc(&self) -> Arc<dyn onnx_runtime_memory_api::DeviceAllocator> {
        match self {
            Self::Injected(allocator) => Arc::clone(allocator),
            Self::Vmm(arena) => {
                Arc::clone(arena) as Arc<dyn onnx_runtime_memory_api::DeviceAllocator>
            }
        }
    }

    fn vmm(&self) -> Option<&Arc<crate::vmm_allocator::CudaVmmAllocator>> {
        match self {
            Self::Injected(_) => None,
            Self::Vmm(arena) => Some(arena),
        }
    }
}

fn assert_commit_buffer_devices(expected: DeviceId, ranges: &[(&DeviceBuffer, usize, usize)]) {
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
    pub governor: Option<Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>>,
    pub manager: Option<ProcessMemoryManager>,
    pub route_residency_config: ExecutorRouteResidencyConfig,
    /// Authoritative external allocator; None selects the built-in VMM arena.
    /// Its device must match the requested CUDA ordinal, checked before CUDA init.
    pub memory: Option<Arc<dyn onnx_runtime_memory_api::DeviceAllocator>>,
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
    memory: CudaMemory,
    memory_binding: CudaMemoryBinding,
    governor: Option<Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>>,
    attribution: Arc<CudaMappedAttribution>,
    ep_allocations: Arc<AtomicU64>,
    ep_frees: Arc<AtomicU64>,
    closed: AtomicBool,
    device: DeviceId,
    #[cfg(any(test, feature = "gpu-tests"))]
    fail_next_allocation: AtomicBool,
    // Last: allocator/registration teardown can still enqueue physical work.
    release_queue: Arc<CudaDeferredReleaseQueue>,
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
        reason: onnx_runtime_memory_api::QuarantineReason,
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

    fn new(
        device: DeviceId,
        memory: CudaMemory,
        memory_binding: CudaMemoryBinding,
        governor: Option<Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>>,
        attribution: Arc<CudaMappedAttribution>,
        release_queue: Arc<CudaDeferredReleaseQueue>,
    ) -> Self {
        Self {
            device,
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
    fn memory(&self) -> &dyn onnx_runtime_memory_api::DeviceAllocator {
        self.memory.allocator()
    }

    /// The provider-managed mapped-growth path is intentionally narrower than
    /// generic `VirtualBacking`: it consumes governor capacity through inherent
    /// `CudaVmmAllocator` methods, so only the construction-selected in-tree VMM
    /// is eligible. Capability discovery and the explicit accounting promise
    /// are both checked from that selected allocator reference.
    fn managed_vmm(&self) -> Option<&Arc<crate::vmm_allocator::CudaVmmAllocator>> {
        let arena = self.memory.vmm()?;
        let selected: &dyn onnx_runtime_memory_api::DeviceAllocator = arena.as_ref();
        (selected.commits_on_demand() && selected.as_virtual_backing().is_some()).then_some(arena)
    }

    /// This binding's virtual-backing capability, or an actionable error.
    fn bound_virtual_backing(&self, operation: &str) -> Result<Option<ScopedVirtualBacking>> {
        self.memory_binding
            .binding
            .virtual_backing()
            .map_err(|error| manager_failure(&format!("{operation}: capability lookup"), error))
    }

    fn require_allocation_outside_capture(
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

    fn reject_injected_allocation_failure(&self, _size: usize) -> Result<()> {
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
    fn allocate_transaction(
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
            .has_process_delegation(onnx_runtime_memory_api::Tier::Device);
        let request = AllocationRequest {
            allocation_bytes: size,
            alignment,
            tier: onnx_runtime_memory_api::Tier::Device,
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

    fn allocate_with_mapped_growth_for_role(
        &self,
        size: usize,
        alignment: usize,
        grant: onnx_runtime_memory_governor::MappedGrowthGrant,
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
                    onnx_runtime_memory_api::Tier::Device,
                    role,
                    self.memory_binding.holder.clone(),
                    requested,
                ),
                |context| {
                    let result = {
                        let mut grant = grant.borrow_mut();
                        let grant = grant.as_mut().expect("growth grant is live until commit");
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.allocate_committed_with_capacity(
                            size, alignment, std::slice::from_ref(&full), grant.physical_capacity(),
                        ))).unwrap_or_else(|_| Err(onnx_runtime_memory_api::MemoryError::AllocationOwnershipRetained {
                            tier: onnx_runtime_memory_api::Tier::Device.name(), requested: size as u64,
                            reason: "CUDA mapped backing allocator panicked before publication".into(),
                            outcome: Box::new(AllocationReleaseOutcome::completion_unknown(0, size, alignment)),
                        }))
                    };
                    let allocation = match result {
                        Ok(allocation) => allocation,
                        Err(error @ onnx_runtime_memory_api::MemoryError::AllocationOwnershipRetained { .. }) => {
                            grant.borrow_mut().take().expect("growth grant remains provisional").retain_unknown();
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
                            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                // SAFETY: this exact allocation has no other owner.
                                unsafe { arena.release(allocation.allocation, size, alignment) }
                            })).unwrap_or_else(|_| AllocationReleaseOutcome::completion_unknown(allocation.allocation.as_ptr() as usize, size, alignment));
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
    fn release_accounting(&self) -> Arc<dyn ReleaseObserver> {
        Arc::new(CudaReleaseAccounting {
            attribution: Arc::clone(&self.attribution),
            frees: Arc::clone(&self.ep_frees),
        })
    }

    fn refund_canonical_mapped_zone(&self, unmapped: u64) {
        self.attribution.refund(unmapped);
    }

    fn mapped_bytes_for_allocation(&self, bytes: usize, alignment: usize) -> Result<u64> {
        match self.memory().as_virtual_backing() {
            Some(virtual_backing) => virtual_backing
                .mapped_bytes_for_allocation(bytes, alignment)
                .map_err(EpError::Memory),
            None => Ok(bytes as u64),
        }
    }

    fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: onnx_runtime_memory_api::MemoryRole,
    ) -> Result<Option<onnx_runtime_memory_governor::MappedGrowthGrant>> {
        if bytes == 0 || !dynamic_lending_enabled() || self.managed_vmm().is_none() {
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
                    onnx_runtime_memory_api::MemoryRole::KvCache => {
                        onnx_runtime_memory_governor::HolderId::new(65)
                    }
                    _ => onnx_runtime_memory_governor::HolderId::new(66),
                };
                entry.insert(
                    governor
                        .reserve_mapped_allowance(
                            onnx_runtime_memory_api::Tier::Device,
                            0,
                            role,
                            holder,
                        )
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

/// CUDA execution provider.
///
/// Unlike the always-available CPU EP, this provider needs a real device, so
/// [`CudaExecutionProvider::new`] is **fallible** — it returns an error when no
/// CUDA device is present or the driver / cuBLASLt cannot be loaded. Callers on
/// a machine without a GPU should treat that error as "CUDA EP unavailable".
pub struct CudaExecutionProvider {
    device: DeviceId,
    runtime: Arc<CudaRuntime>,
    initialized: bool,
    memory_cleanup_armed: AtomicBool,
    workspace_release_barrier: WorkspaceReleaseBarrier,
    registry: OpRegistry,
    conv_transpose_contract: ConvTransposeContract,
    native_einsum_dtype_extensions: bool,
    csa_metrics: Arc<CsaMetrics>,
    /// Device weight-offload policy resolved from the environment. When enabled,
    /// the EP advertises the `nxrt` weight-paging capability and pages lazy
    /// weights host↔device on demand during dispatch.
    offload_policy: DeviceOffloadPolicy,
    /// LRU device residency cache. `Some` iff `offload_policy.enabled`.
    residency: Option<Arc<CudaWeightResidency>>,
    mapped_reclaim_registration:
        std::sync::OnceLock<onnx_runtime_memory_governor::MappedHolderRegistration>,
    /// Selected allocator and native accounting. Declared after mapped reclaim
    /// registration so its teardown still observes the complete memory domain.
    allocation_domain: Arc<CudaAllocationDomain>,
    /// Executor-scoped route-residency lifecycle state. Sibling/base/MTP
    /// executors may share this EP, but each owns an independent finalization
    /// outcome, boundary, and retained bank artifacts.
    route_residency_config: ExecutorRouteResidencyConfig,
    artifact_provider_id: ExecutorArtifactProviderId,
    route_executors: Mutex<HashMap<ExecutorInstanceId, ExecutorRouteResidencyState>>,
    /// Weak retirement records outlive the live registry only while a baked
    /// requirement or active lease still retains the exact reservation health.
    route_retirements:
        Mutex<HashMap<ExecutorInstanceId, Weak<crate::weight_paging::RouteReservationHealth>>>,
    next_route_finalization_admission: AtomicU64,
    route_finalization_rollbacks: Arc<AtomicU64>,
    #[cfg(any(test, feature = "gpu-tests"))]
    route_state_lock_acquisitions: AtomicU64,
    #[cfg(any(test, feature = "gpu-tests"))]
    route_request_boundary_calls: AtomicU64,
    #[cfg(any(test, feature = "gpu-tests"))]
    fail_allocation_after_required_report: AtomicBool,
    #[cfg(feature = "gpu-tests")]
    route_prepare_commit_interlock: Mutex<Option<Arc<RoutePrepareCommitInterlock>>>,
    route_diag: Arc<RouteResidencyDiagnostics>,
    /// EP-owned registry of live `QMoE` route-telemetry producer sources,
    /// keyed by call-site `NodeId` (issue #1810 Slice 7E). Shared with the
    /// `QMoEFactory` this EP built: every executing `QMoEKernel` registers here,
    /// so [`Self::try_install_route_residency_binding`] can bind the real
    /// producer instances instead of a controllable test double. Empty until a
    /// model with `QMoE` nodes is compiled; drained at teardown.
    route_telemetry_registry: Arc<crate::kernels::qmoe::RouteTelemetrySourceRegistry>,
}

struct RouteFinalizationAdmissionGuard<'a> {
    provider: &'a CudaExecutionProvider,
    executor: ExecutorInstanceId,
    admission: RouteFinalizationAdmission,
    committed: bool,
}

impl Drop for RouteFinalizationAdmissionGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.provider
                .cancel_route_finalization_admission(self.executor, self.admission);
        }
    }
}

impl std::fmt::Debug for CudaExecutionProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaExecutionProvider")
            .field("device", &self.device)
            .field("initialized", &self.initialized)
            .field("registered_ops", &self.registry.len())
            .finish()
    }
}

impl CudaExecutionProvider {
    fn artifact_policy(&self) -> ExecutorArtifactPolicy {
        ExecutorArtifactPolicy::new(
            self.artifact_provider_id,
            self.device,
            self.route_residency_config,
        )
    }

    fn validate_artifact_provider(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
    ) -> Result<()> {
        if provider != self.artifact_provider_id {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: executor {} artifact provider {} is foreign; expected provider {} for \
                 device {:?}; rebuild the executor from this provider's immutable policy",
                executor.get(),
                provider.get(),
                self.artifact_provider_id.get(),
                self.device,
            )));
        }
        Ok(())
    }

    fn resolved_route_residency(
        executor: ExecutorInstanceId,
        state: &ExecutorRouteResidencyState,
    ) -> Result<RouteArtifactFinalization> {
        if !state.drained && !state.boundaries.is_empty() {
            return Ok(RouteArtifactFinalization::Required);
        }
        match state.outcome.as_ref() {
            Some(RouteResidencyInstallOutcome::GateDisabled) => {
                Ok(RouteArtifactFinalization::Disabled)
            }
            Some(
                RouteResidencyInstallOutcome::OffloadDisabled
                | RouteResidencyInstallOutcome::Rejected(_),
            ) => Ok(RouteArtifactFinalization::Declined),
            Some(RouteResidencyInstallOutcome::Installed { .. }) => {
                Err(EpError::KernelFailed(format!(
                    "cuda_ep: executor {} reports installed route residency without a live \
                     owner-scoped request boundary; rebuild the executor",
                    executor.get()
                )))
            }
            None => Err(EpError::KernelFailed(format!(
                "cuda_ep: executor {} completed route-residency finalization without a terminal \
                 disabled, declined, or required outcome",
                executor.get()
            ))),
        }
    }

    fn lock_route_executors(
        &self,
    ) -> std::sync::MutexGuard<'_, HashMap<ExecutorInstanceId, ExecutorRouteResidencyState>> {
        #[cfg(any(test, feature = "gpu-tests"))]
        self.route_state_lock_acquisitions
            .fetch_add(1, Ordering::Relaxed);
        self.route_executors
            .lock()
            .expect("cuda_ep route-residency executors poisoned")
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn route_state_lock_acquisition_count(&self) -> u64 {
        self.route_state_lock_acquisitions.load(Ordering::Relaxed)
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn route_request_boundary_call_count(&self) -> u64 {
        self.route_request_boundary_calls.load(Ordering::Relaxed)
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn fail_next_allocation_after_required_artifact_report_for_test(&self) {
        self.fail_allocation_after_required_report
            .store(true, Ordering::Release);
    }

    #[cfg(feature = "gpu-tests")]
    #[doc(hidden)]
    pub fn install_route_prepare_commit_interlock_for_test(
        &self,
        interlock: Arc<RoutePrepareCommitInterlock>,
    ) {
        *self
            .route_prepare_commit_interlock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(interlock);
    }

    #[cfg(not(feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn install_route_prepare_commit_interlock_for_test(
        &self,
        interlock: Arc<RoutePrepareCommitInterlock>,
    ) {
        let _ = interlock;
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn test_acquire_route_state_lock(&self) {
        drop(self.lock_route_executors());
    }

    /// Construct a CUDA EP bound to `CUDA:ordinal` with the CUDA kernels
    /// registered. Fails if the device or CUDA libraries are unavailable.
    pub fn new(ordinal: u32) -> Result<Self> {
        Self::new_with_offload_policy(ordinal, DeviceOffloadPolicy::from_env())
    }

    /// Construct a CUDA EP with an already-resolved weight-offload policy.
    ///
    /// The engine uses this when `--vram-limit` is the authority that enables
    /// offload. Reading only the process environment here would recreate #712:
    /// the limit would be parsed by the CLI while weights still loaded under an
    /// unrelated residency policy.
    pub fn new_with_offload_policy(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
    ) -> Result<Self> {
        Self::new_with_offload_policy_and_contract(
            ordinal,
            offload_policy,
            ConvTransposeContract::Standalone,
            true,
        )
    }

    fn new_with_offload_policy_and_contract(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        conv_transpose_contract: ConvTransposeContract,
        native_einsum_dtype_extensions: bool,
    ) -> Result<Self> {
        Self::from_config_with_contract(
            ordinal,
            CudaProviderConfig {
                offload_policy,
                governor: None,
                manager: None,
                route_residency_config: Self::route_residency_config_from_env(),
                memory: None,
            },
            conv_transpose_contract,
            native_einsum_dtype_extensions,
        )
    }

    /// Construct a CUDA EP with the device authority available before the
    /// allocator reserves or commits memory.
    pub fn new_with_offload_policy_and_governor(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        Self::from_config(
            ordinal,
            CudaProviderConfig {
                offload_policy,
                governor: Some(governor),
                manager: None,
                route_residency_config: Self::route_residency_config_from_env(),
                memory: None,
            },
        )
    }

    /// Construct with a caller-owned process manager shared by sessions/devices.
    pub fn new_with_offload_policy_governor_and_manager(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
        manager: ProcessMemoryManager,
    ) -> Result<Self> {
        Self::from_config(
            ordinal,
            CudaProviderConfig {
                offload_policy,
                governor: Some(governor),
                manager: Some(manager),
                route_residency_config: Self::route_residency_config_from_env(),
                memory: None,
            },
        )
    }

    /// Construct with an explicit immutable route-residency configuration.
    ///
    /// This is the non-environment construction path for embedding hosts and
    /// tests that create sibling provider/executor generations with distinct
    /// configurations.
    pub fn new_with_offload_policy_governor_and_route_config(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
        route_residency_config: ExecutorRouteResidencyConfig,
    ) -> Result<Self> {
        Self::from_config(
            ordinal,
            CudaProviderConfig {
                offload_policy,
                governor: Some(governor),
                manager: None,
                route_residency_config,
                memory: None,
            },
        )
    }

    fn route_residency_config_from_env() -> ExecutorRouteResidencyConfig {
        if crate::coarse_residency::coarse_residency_profile_enabled() {
            ExecutorRouteResidencyConfig::Enabled
        } else {
            ExecutorRouteResidencyConfig::Disabled
        }
    }

    /// Construct with allocator selection complete before any runtime is exposed.
    /// An injected allocator is authoritative: the built-in VMM is never created.
    pub fn from_config(ordinal: u32, config: CudaProviderConfig) -> Result<Self> {
        Self::from_config_with_contract(ordinal, config, ConvTransposeContract::Standalone, true)
    }

    fn from_config_with_contract(
        ordinal: u32,
        config: CudaProviderConfig,
        conv_transpose_contract: ConvTransposeContract,
        native_einsum_dtype_extensions: bool,
    ) -> Result<Self> {
        let CudaProviderConfig {
            offload_policy,
            governor,
            manager,
            route_residency_config,
            memory,
        } = config;
        if let Some(memory) = memory.as_ref()
            && let Some(error) = reject_foreign_device(ordinal, memory.device())
        {
            return Err(error);
        }
        validate_offload_policy(&offload_policy)?;
        // Only the stateless governed factory combines the plugin contract
        // with an authority. It must not allocate the raw bootstrap latch.
        let runtime = Arc::new(
            if matches!(conv_transpose_contract, ConvTransposeContract::OrtPlugin)
                && governor.is_some()
            {
                CudaRuntime::new_without_capture_latch(ordinal)?
            } else {
                CudaRuntime::new(ordinal)?
            },
        );
        // CSA telemetry has no allocation authority; its scratch uses the same
        // caller workspace owner/admission/settlement as other kernels.
        let csa_metrics = Arc::new(CsaMetrics::default());
        let artifact_provider_id = issue_artifact_provider_id()?;
        let route_telemetry_registry = Arc::new(
            crate::kernels::qmoe::RouteTelemetrySourceRegistry::new(route_residency_config),
        );
        let mut registry = build_cuda_registry_for_contract(
            runtime.clone(),
            csa_metrics.clone(),
            Arc::clone(&route_telemetry_registry),
            conv_transpose_contract,
        );
        if matches!(conv_transpose_contract, ConvTransposeContract::Standalone) {
            crate::kernels::register_standalone_kernels(&mut registry, runtime.clone());
        }
        let auto_dynamic_lending = auto_dynamic_lending_for(
            governor.is_some(),
            &offload_policy,
            dynamic_lending_enabled(),
        );
        // The queue exists before the allocator does: the VMM arena's
        // reservations hand their teardown to it, so no reservation `Drop`
        // anywhere below can reach a stream synchronizer.
        let release_queue = CudaDeferredReleaseQueue::new(
            Box::new(runtime.deferred_release_fences()),
            DEFAULT_DEFERRED_RELEASE_CAPACITY,
        );
        // Declared before every allocator/reservation owner below so failure
        // unwinding drops those owners first, then closes the queue they used.
        let mut construction_queue_guard =
            CudaConstructionQueueGuard::new(Arc::clone(&release_queue));
        let attribution = Arc::new(CudaMappedAttribution::default());
        if offload_policy.enabled {
            // Before the pager exists, not after: weights on this runtime may be
            // paged from here on, and a page is retired by `weight_paging`
            // rather than by `deallocate`, so the interleave cache is never told
            // the address died and must refuse to key on one. See
            // [`crate::interleave_cache`].
            runtime.set_weights_may_be_paged();
        }
        let residency = offload_policy.enabled.then(|| {
            let budget = offload_policy
                .device_budget_bytes
                .unwrap_or(DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES);
            Arc::new(
                CudaWeightResidency::new(runtime.clone(), budget)
                    .with_deferred_release_queue(Arc::clone(&release_queue))
                    .with_async_pagein(offload_policy.async_pagein)
                    .with_scan_resistant_dense(offload_policy.scan_resistant_dense)
                    .with_byte_aware_residency(offload_policy.byte_aware_residency)
                    .with_evict_order_probe(offload_policy.evict_order_probe)
                    .with_zero_copy_hybrid(offload_policy.zero_copy_hybrid),
            )
        });
        // Built here rather than at governor adoption, because on the native
        // path the session allocates every tensor it will use while loading --
        // which is before any governor reaches this provider. An arena
        // installed at adoption is installed at the one moment after which
        // nothing will ask it for memory (#659).
        //
        // Address space is free, so the reservation is generous rather than
        // fitted, and running out of *reservation* is a hard failure while
        // leaving it unmapped costs nothing. The size is not fixed, though:
        // a device whose address space will not take the generous ask is a
        // device we should still run on, so the ladder retries smaller.
        //
        // The arena is the only built-in mechanism; an injected mechanism
        // is selected before this construction and never creates a spare arena.
        let memory = if let Some(memory) = memory {
            CudaMemory::Injected(memory)
        } else {
            let reservation_queue: Arc<dyn crate::virtual_memory::DeferredReservationQueue> =
                Arc::clone(&release_queue)
                    as Arc<dyn crate::virtual_memory::DeferredReservationQueue>;
            let build_arena = |reservation_bytes: usize| match governor.as_deref() {
                Some(governor) => {
                    crate::vmm_allocator::CudaVmmAllocator::new_with_reservation_queue(
                        runtime.cuda_context(),
                        onnx_runtime_memory_api::DeviceKey::device(ordinal),
                        ordinal as i32,
                        reservation_bytes,
                        governor,
                        onnx_runtime_memory_governor::HolderId::new(64),
                        onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                        Arc::clone(&reservation_queue),
                        // Only the dynamic-lending path takes a retained pool by
                        // default. Left deliberately unchanged by the removal of
                        // the eager allocator: the pool is authority-owned, and
                        // handing one to every governed provider would newly
                        // subject governor adoption to the authority-match check
                        // in `adopt_memory_governor`. An explicit
                        // ONNX_GENAI_CUDA_PHYSICAL_HANDLE_POOL_BYTES still opts
                        // in.
                        auto_dynamic_lending.then_some(256usize << 20),
                    )
                }
                None => {
                    crate::vmm_allocator::CudaVmmAllocator::standalone_with_reservation_queue(
                        runtime.cuda_context(),
                        onnx_runtime_memory_api::DeviceKey::device(ordinal),
                        ordinal as i32,
                        reservation_bytes,
                        onnx_runtime_memory_governor::HolderId::new(64),
                        onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                        Arc::clone(&reservation_queue),
                        // Standalone (plugin, no-governor) VMM path: retain a
                        // pool of physical granules by default so repeated
                        // same-size ORT scratch requests reuse committed
                        // memory instead of a per-dispatch
                        // cuMemCreate/cuMemRelease churn (#956). An explicit
                        // ONNX_GENAI_CUDA_PHYSICAL_HANDLE_POOL_BYTES still
                        // overrides this. This mirrors the governor path,
                        // which already passes a default pool bound.
                        Some(DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES),
                    )
                }
            };
            // Walk the ladder largest-first and keep the first reservation the
            // driver actually hands us, so a tighter address space costs
            // reservation headroom rather than the provider. Only the last rung
            // failing is fatal: there is no second mechanism to fall back to.
            let mut arena = None;
            let mut last_error = None;
            for reservation_bytes in reservation_ladder(ordinal) {
                match build_arena(reservation_bytes) {
                    Ok(built) => {
                        arena = Some((built, reservation_bytes));
                        break;
                    }
                    Err(error) => last_error = Some(error),
                }
            }
            let (arena, reservation_bytes) = arena.ok_or_else(|| {
                vmm_unavailable(
                    ordinal,
                    offload_policy.managed_limit_bytes,
                    last_error.map_or_else(
                        || String::from("no reservation size was attempted"),
                        |error| error.to_string(),
                    ),
                )
            })?;
            eprintln!(
                "cuda_ep: device allocations go through a VMM arena over {reservation_bytes} \
                 bytes of reserved address space; physical granules are mapped on demand; \
                 strategy={}",
                if auto_dynamic_lending {
                    "vram-limit dynamic KV/weight lending with a retained physical-handle pool"
                } else {
                    "built-in CUDA VMM"
                }
            );
            CudaMemory::Vmm(Arc::new(arena))
        };
        let memory_manager = match manager {
            Some(manager) => manager,
            None => ProcessMemoryManager::new()
                .map_err(|error| binding_failure("cannot create process memory manager", error))?,
        };
        let memory_binding = Self::register_memory_binding(
            memory_manager,
            ordinal,
            &runtime,
            &release_queue,
            governor.clone(),
            memory.allocator_arc(),
        )?;
        let provider = Self {
            device: DeviceId::cuda(ordinal),
            runtime,
            initialized: false,
            memory_cleanup_armed: AtomicBool::new(false),
            workspace_release_barrier: WorkspaceReleaseBarrier::default(),
            registry,
            conv_transpose_contract,
            native_einsum_dtype_extensions,
            csa_metrics,
            offload_policy,
            residency,
            mapped_reclaim_registration: std::sync::OnceLock::new(),
            allocation_domain: Arc::new(CudaAllocationDomain::new(
                DeviceId::cuda(ordinal),
                memory,
                memory_binding,
                governor.clone(),
                attribution,
                release_queue,
            )),
            route_residency_config,
            artifact_provider_id,
            route_executors: Mutex::new(HashMap::new()),
            route_retirements: Mutex::new(HashMap::new()),
            next_route_finalization_admission: AtomicU64::new(1),
            route_finalization_rollbacks: Arc::new(AtomicU64::new(0)),
            #[cfg(any(test, feature = "gpu-tests"))]
            route_state_lock_acquisitions: AtomicU64::new(0),
            #[cfg(any(test, feature = "gpu-tests"))]
            route_request_boundary_calls: AtomicU64::new(0),
            #[cfg(any(test, feature = "gpu-tests"))]
            fail_allocation_after_required_report: AtomicBool::new(false),
            #[cfg(feature = "gpu-tests")]
            route_prepare_commit_interlock: Mutex::new(None),
            route_diag: Arc::new(RouteResidencyDiagnostics::default()),
            route_telemetry_registry,
        };
        if let Some(residency) = provider.residency.as_ref() {
            residency
                .install_context_scope(
                    provider
                        .allocation_domain
                        .memory_binding
                        .binding
                        .context_scope(),
                )
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: cannot install weight-residency context gate: {error}"
                    ))
                })?;
        }
        if let (Some(residency), Some(arena), Some(governor)) = (
            provider.residency.as_ref(),
            provider.allocation_domain.memory.vmm(),
            governor,
        ) {
            residency
                .install_vmm_admission(Arc::clone(arena), governor)
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: cannot install committed-byte weight admission: {error}"
                    ))
                })?;
        }
        provider
            .runtime
            .install_allocation_domain(&provider.allocation_domain)?;
        construction_queue_guard.disarm();
        Ok(provider)
    }

    /// Register the construction-selected allocator with a binding registry.
    ///
    /// Every allocation this provider hands out is issued (or adopted) through
    /// the returned binding, so its identity, generation, authority, and
    /// provider context travel with it to the deferred release. The provider
    /// context resource pins the physical streams through the deferred queue:
    /// a queued release cannot outlive its CUDA context or retain graph state.
    fn register_memory_binding(
        manager: ProcessMemoryManager,
        ordinal: u32,
        runtime: &Arc<CudaRuntime>,
        release_queue: &Arc<CudaDeferredReleaseQueue>,
        governor: Option<Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>>,
        allocator: Arc<dyn DeviceAllocator>,
    ) -> Result<CudaMemoryBinding> {
        let device = onnx_runtime_memory_api::DeviceKey::device(ordinal);
        let cuda_context_identity =
            crate::virtual_memory::physical_pool_context_identity(runtime.cuda_context().as_ref())
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: cannot identify CUDA context for memory registration: {error}"
                    ))
                })?;
        let loss_listener: Arc<dyn onnx_runtime_memory_governor::DeviceLossListener> =
            Arc::clone(release_queue) as Arc<dyn onnx_runtime_memory_governor::DeviceLossListener>;
        let registration_generation = manager
            .register_device_loss_listener(device, &loss_listener)
            .map_err(|error| manager_failure("cannot register CUDA device-loss listener", error))?;
        let governed_capacity = governor
            .as_ref()
            .map(|governor| {
                governor
                    .used(onnx_runtime_memory_api::Tier::Device)
                    .checked_add(governor.available(onnx_runtime_memory_api::Tier::Device))
                    .ok_or_else(|| {
                        EpError::KernelFailed(
                            "cuda_ep: device authority capacity overflows u64".into(),
                        )
                    })
            })
            .transpose()?;
        let context = manager
            .register_provider_context(
                device,
                format!("cuda:{ordinal} provider context"),
                Arc::new(CudaProviderContextPin {
                    queue: Arc::clone(release_queue),
                }),
            )
            .map_err(|error| binding_failure("cannot register the CUDA provider context", error))?;
        let authority_resource = Arc::new(CudaAuthorityPin { device: ordinal });
        let authority = match governor {
            Some(governor) => manager.register_authority(
                device,
                format!("cuda:{ordinal} governed authority"),
                authority_resource,
                governor,
            ),
            None => manager.register_compatibility_authority(
                device,
                format!("cuda:{ordinal} compatibility authority"),
                authority_resource,
            ),
        };
        let authority = match authority {
            Ok(authority) => authority,
            Err(error) => {
                let _ = manager.remove_provider_context(&context);
                return Err(manager_failure(
                    "cannot register the CUDA accounting authority",
                    error,
                ));
            }
        };
        if let Some(capacity) = governed_capacity
            && manager.process_limit(onnx_runtime_memory_api::Tier::Device) != u64::MAX
            && !authority.has_process_delegation(onnx_runtime_memory_api::Tier::Device)
            && let Err(error) = manager.delegate_authority_capacity(
                &authority,
                onnx_runtime_memory_api::Tier::Device,
                capacity,
            )
        {
            let _ = manager.remove_authority(&authority);
            let _ = manager.remove_provider_context(&context);
            return Err(manager_failure(
                "cannot delegate process device capacity to CUDA authority",
                error,
            ));
        }
        let binding = match Self::bind_allocator(
            manager.clone(),
            context.clone(),
            authority.clone(),
            None,
            cuda_context_identity,
            allocator,
        ) {
            Ok(binding) => binding,
            Err(error) => {
                let _ = manager.remove_authority(&authority);
                let _ = manager.remove_provider_context(&context);
                return Err(error);
            }
        };
        if let Err(error) = manager.finish_device_registration(device, registration_generation) {
            let _ = manager.retire(&binding.mechanism);
            let _ = manager.remove_mechanism(&binding.mechanism);
            let _ = manager.unregister_holder(&binding.holder);
            let _ = manager.remove_authority(&authority);
            let _ = manager.remove_provider_context(&context);
            return Err(manager_failure(
                "CUDA device was lost during memory registration",
                error,
            ));
        }
        Ok(binding)
    }

    /// Register `allocator` under an existing context/authority and bind it.
    fn bind_allocator(
        manager: ProcessMemoryManager,
        context: RegisteredMemoryContext,
        authority: RegisteredMemoryAuthority,
        holder: Option<RegisteredMemoryHolder>,
        cuda_context_identity: usize,
        allocator: Arc<dyn DeviceAllocator>,
    ) -> Result<CudaMemoryBinding> {
        let device = context.device();
        let allocator_teardown_complete = Arc::new(AtomicBool::new(false));
        let tracked_allocator: Arc<dyn DeviceAllocator> = Arc::new(TeardownTrackedAllocator {
            inner: allocator,
            _completion: AllocatorTeardownCompletion {
                done: Arc::clone(&allocator_teardown_complete),
            },
        });
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                format!("cuda:{} allocator mechanism", device.index),
                tracked_allocator,
            )
            .map_err(|error| manager_failure("cannot register the CUDA allocator", error))?;
        if let Err(error) = manager.select(&mechanism) {
            let _ = manager.retire(&mechanism);
            let _ = manager.remove_mechanism(&mechanism);
            return Err(manager_failure("cannot select the CUDA allocator", error));
        }
        let binding = match manager.bind_registered(&mechanism) {
            Ok(binding) => binding,
            Err(error) => {
                let _ = manager.retire(&mechanism);
                let _ = manager.remove_mechanism(&mechanism);
                return Err(manager_failure("cannot bind the CUDA allocator", error));
            }
        };
        let holder = match holder {
            Some(holder) => holder,
            None => match manager.register_holder(
                &authority,
                format!("cuda:{} execution-provider allocations", device.index),
                None,
            ) {
                Ok(holder) => holder,
                Err(error) => {
                    drop(binding);
                    let _ = manager.retire(&mechanism);
                    let _ = manager.remove_mechanism(&mechanism);
                    return Err(manager_failure(
                        "cannot register the CUDA allocation holder",
                        error,
                    ));
                }
            },
        };
        Ok(CudaMemoryBinding {
            binding,
            mechanism,
            holder,
            context,
            authority,
            manager,
            cuda_context_identity,
            allocator_teardown_complete,
        })
    }

    /// Wait only for the work that could still be reading device memory *now*.
    ///
    /// A fresh completion event is recorded at the tail of the compute stream
    /// and one at the tail of the copy stream, and the host waits on those two
    /// events. This is deliberately **not** `cuCtxSynchronize`: it does not
    /// touch other streams, other contexts, or work enqueued after this call.
    ///
    /// Only the *explicit* partial-decommit API uses it, because a caller that
    /// asks for a range to be unmapped before it proceeds has asked for a wait.
    /// No `Drop`, and no final release path, ever calls this.
    fn wait_for_recorded_stream_tails(&self, operation: &str) -> Result<()> {
        self.runtime.bind()?;
        let context = self.runtime.cuda_context();
        let mut events = Vec::with_capacity(2);
        for (stream, name) in [
            (self.runtime.stream(), "compute"),
            (self.runtime.copy_stream(), "copy"),
        ] {
            let event = context.new_event(None).map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not create a {name}-stream completion event before \
                     {operation}: {error}"
                ))
            })?;
            event.record(stream).map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not record a {name}-stream completion event before \
                     {operation}: {error}"
                ))
            })?;
            events.push((name, event));
        }
        for (name, event) in events {
            event.synchronize().map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not await the {name}-stream completion event before \
                     {operation}: {error}"
                ))
            })?;
        }
        Ok(())
    }

    /// The context-owned deferred release queue.
    ///
    /// Exposed so tests and diagnostics can observe pending/completed/retained
    /// release state rather than inferring it from a byte count.
    pub fn release_queue(&self) -> &Arc<CudaDeferredReleaseQueue> {
        &self.allocation_domain.release_queue
    }

    /// Process manager coordinating this provider's memory registrations and
    /// allocation transactions.
    pub fn process_memory_manager(&self) -> ProcessMemoryManager {
        self.allocation_domain.memory_binding.manager.clone()
    }

    /// Confirm externally observed CUDA context termination after device loss.
    ///
    /// This is the only device-loss boundary that discharges retained manager
    /// charges. [`mark_device_lost`](Self::mark_device_lost) alone never refunds.
    pub fn confirm_memory_context_terminated(&self) -> Result<()> {
        self.allocation_domain
            .memory_binding
            .manager
            .confirm_context_terminated(&self.allocation_domain.memory_binding.context)
            .map_err(|error| manager_failure("cannot confirm CUDA context termination", error))?;
        if let Some(residency) = self.residency.as_ref() {
            residency.confirm_context_terminated();
        }
        if let Some(authority) = self
            .allocation_domain
            .memory_binding
            .authority
            .memory_authority_id()
        {
            crate::virtual_memory::confirm_physical_handle_pool_context_terminated(
                self.allocation_domain.memory_binding.cuda_context_identity,
                authority,
            );
        }
        self.allocation_domain
            .attribution
            .requesters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.memory_cleanup_armed.store(true, Ordering::Release);
        self.allocation_domain
            .memory_binding
            .manager
            .remove_mechanism(&self.allocation_domain.memory_binding.mechanism)
            .map_err(|error| {
                manager_failure("cannot remove a terminated CUDA memory mechanism", error)
            })?;
        self.allocation_domain
            .memory_binding
            .manager
            .unregister_holder(&self.allocation_domain.memory_binding.holder)
            .map_err(|error| {
                manager_failure("cannot unregister a terminated CUDA memory holder", error)
            })?;
        self.allocation_domain
            .memory_binding
            .manager
            .remove_provider_context(&self.allocation_domain.memory_binding.context)
            .map_err(|error| {
                manager_failure("cannot remove a terminated CUDA provider context", error)
            })?;
        if let Err(error) = self
            .allocation_domain
            .memory_binding
            .manager
            .remove_authority(&self.allocation_domain.memory_binding.authority)
            && !matches!(
                error,
                AllocationTransactionError::Binding(BindingError::AuthorityInUse(_))
            )
        {
            return Err(manager_failure(
                "cannot remove a terminated CUDA memory authority",
                error,
            ));
        }
        Ok(())
    }

    /// Structured deferred-release observability for this provider.
    pub fn deferred_release_stats(&self) -> DeferredReleaseStats {
        self.allocation_domain.release_queue.stats()
    }

    /// Mark this provider's device lost.
    ///
    /// The binding registry stops issuing work, the queue stops querying the
    /// device, and every pending and future release keeps its ownership and its
    /// accounting instead of being freed or refunded.
    pub fn mark_device_lost(&self, reason: &str) {
        // The manager broadcasts to every sibling provider queue before
        // invalidating any mechanism, so no same-device context is left calling
        // CUDA through a queue that missed the loss.
        let _ = self
            .allocation_domain
            .memory_binding
            .manager
            .invalidate_device(
                self.allocation_domain.memory_binding.mechanism.device(),
                reason,
            );
    }

    /// The binding-issued owner behind a buffer this provider allocated.
    ///
    /// Foreign and raw-owning buffers fail closed here: without the binding
    /// identity there is no generation to validate, and a capability call on an
    /// address this provider did not issue is exactly the pointer-keyed retry
    /// this phase removes.
    fn bound_owner<'a>(
        &self,
        buffer: &'a DeviceBuffer,
        operation: &str,
    ) -> Result<&'a OwningAllocation> {
        let owner = buffer.bound_owner().ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep: {operation} requires a buffer allocated by this provider's bound \
                 allocator on CUDA device {}; the buffer supplied carries no binding-issued \
                 ownership, so its generation cannot be validated",
                self.device.index
            ))
        })?;
        if owner.identity().binding() != self.allocation_domain.memory_binding.binding.identity() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: {operation} refused a buffer issued by a different memory binding \
                 ({:?}) than this provider's ({:?})",
                owner.identity().binding(),
                self.allocation_domain.memory_binding.binding.identity()
            )));
        }
        Ok(owner)
    }

    /// Construct and initialize a CUDA execution provider with default settings.
    pub fn initialized(ordinal: u32) -> Result<Self> {
        let mut provider = Self::new(ordinal)?;
        <Self as ExecutionProvider>::initialize(&mut provider, &EpConfig::default())?;
        Ok(provider)
    }

    /// Construct and initialize a CUDA execution provider with an already
    /// resolved weight-offload policy.
    pub fn initialized_with_offload_policy(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
    ) -> Result<Self> {
        let mut provider = Self::new_with_offload_policy(ordinal, offload_policy)?;
        <Self as ExecutionProvider>::initialize(&mut provider, &EpConfig::default())?;
        Ok(provider)
    }

    /// Construct and initialize with a device authority available to allocator
    /// construction.
    pub fn initialized_with_offload_policy_and_governor(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        let mut provider =
            Self::new_with_offload_policy_and_governor(ordinal, offload_policy, governor)?;
        <Self as ExecutionProvider>::initialize(&mut provider, &EpConfig::default())?;
        Ok(provider)
    }

    pub fn initialized_with_offload_policy_governor_and_route_config(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
        route_residency_config: ExecutorRouteResidencyConfig,
    ) -> Result<Self> {
        let mut provider = Self::new_with_offload_policy_governor_and_route_config(
            ordinal,
            offload_policy,
            governor,
            route_residency_config,
        )?;
        <Self as ExecutionProvider>::initialize(&mut provider, &EpConfig::default())?;
        Ok(provider)
    }

    pub fn initialized_with_offload_policy_governor_and_manager(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
        manager: ProcessMemoryManager,
    ) -> Result<Self> {
        let mut provider = Self::new_with_offload_policy_governor_and_manager(
            ordinal,
            offload_policy,
            governor,
            manager,
        )?;
        <Self as ExecutionProvider>::initialize(&mut provider, &EpConfig::default())?;
        Ok(provider)
    }

    /// Construct a CUDA EP on the default device (`CUDA:0`).
    pub fn new_default() -> Result<Self> {
        Self::new(0)
    }

    /// Construct the provider behind the ORT CUDA plugin's existing contract.
    pub fn new_for_ort_plugin() -> Result<Self> {
        Self::new_with_offload_policy_and_contract(
            0,
            DeviceOffloadPolicy::from_env(),
            ConvTransposeContract::OrtPlugin,
            false,
        )
    }

    /// Construct a stateless Native plugin with only authority-managed VMM.
    /// Environment-selected weight offload is not part of this profile.
    pub fn new_for_governed_plugin(
        ordinal: u32,
        governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        let provider = Self::from_config_with_contract(
            ordinal,
            CudaProviderConfig {
                offload_policy: DeviceOffloadPolicy::default(),
                governor: Some(governor),
                manager: None,
                route_residency_config: ExecutorRouteResidencyConfig::Disabled,
                memory: None,
            },
            ConvTransposeContract::OrtPlugin,
            false,
        )?;
        let domain = &provider.allocation_domain;
        if domain.managed_vmm().is_none() || domain.governor.is_none() {
            return Err(EpError::KernelFailed(format!(
                "CUDA device {ordinal} cannot expose governed plugin allocation without authority-managed VMM; use a device and driver that support CUDA VMM"
            )));
        }
        Ok(provider)
    }

    fn validate_execution_surface(&self, node: &Node) -> Result<()> {
        // The construction contract also identifies the shipped plugin surface.
        if matches!(
            self.conv_transpose_contract,
            ConvTransposeContract::OrtPlugin
        ) && node.op_type == "DFT"
            && onnx_runtime_ir::is_default_domain(&node.domain)
            && onnx_runtime_ir::dft::DftMode::parse(node).map_err(EpError::KernelFailed)?
                == onnx_runtime_ir::dft::DftMode::RealInverse
        {
            return Err(EpError::KernelFailed(
                "CUDA ORT plugin does not support DFT IRFFT; select a CPU EP or run DFT-20 in standalone nxrt".into(),
            ));
        }
        Ok(())
    }

    /// Return whether a fully initialized CUDA EP can be constructed for this
    /// device right now. This checks the driver, wheel/system libraries, device,
    /// and thread binding rather than reporting a compile-time feature.
    pub fn is_available(ordinal: u32) -> bool {
        Self::initialized(ordinal).is_ok()
    }

    /// Borrow the CUDA op registry (shared with the session layer).
    pub fn registry(&self) -> &OpRegistry {
        &self.registry
    }

    /// Borrow the shared CUDA runtime (context + stream + cuBLASLt handle).
    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.runtime
    }

    fn create_registered_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        self.validate_execution_surface(op)?;
        let factory = self
            .registry
            .lookup(&op.op_type, &op.domain, opset)
            .ok_or_else(|| EpError::NoEpForOp {
                domain: if op.domain.is_empty() {
                    "ai.onnx".to_string()
                } else {
                    op.domain.clone()
                },
                op_type: op.op_type.clone(),
                opset,
            })?;
        let mut versioned = op.clone();
        if versioned.version.is_none() {
            versioned.version = i64::try_from(opset).ok();
        }
        factory.create(&versioned, shapes)
    }

    /// Borrow the shared CSA observability surface (§8). Every CSA kernel this
    /// EP builds records per-layer attention mode, bytes avoided, cursor
    /// lengths, sink mass, and host/device byte counts here; speculative
    /// rollbacks accumulate via the checkpoint journal.
    pub fn csa_metrics(&self) -> &Arc<CsaMetrics> {
        &self.csa_metrics
    }

    /// Install an unscoped Slice-7C route-residency test binding.
    ///
    /// Once installed, the coarse safe-boundary consumer (driven from
    /// [`ExecutionProvider::consume_route_residency_at_boundary_for_executor`] at
    /// `Executor::finish_device_validation`) will, *when the default-off gate is
    /// enabled*, snapshot → consume → reset this bank's window exactly once per
    /// request boundary. Production uses executor-scoped finalization instead;
    /// this is `#[doc(hidden)]` and retained only for Slice-7C wiring tests.
    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn install_route_residency_boundary(&self, boundary: Arc<RouteResidencyBoundary>) {
        self.install_route_residency_boundaries_for_executor(
            ExecutorInstanceId::UNSCOPED,
            vec![boundary],
        );
    }

    fn install_route_residency_boundaries_for_executor(
        &self,
        executor: ExecutorInstanceId,
        boundaries: Vec<Arc<RouteResidencyBoundary>>,
    ) {
        self.route_executors
            .lock()
            .expect("cuda_ep route-residency executors poisoned")
            .entry(executor)
            .or_default()
            .boundaries = boundaries;
    }

    /// The typed reason/outcome surface for every route-residency boundary this
    /// EP ran. Mirrors [`csa_metrics`](Self::csa_metrics); tests and diagnostics
    /// read the counters and last reason from here.
    pub fn route_residency_diagnostics(&self) -> &Arc<RouteResidencyDiagnostics> {
        &self.route_diag
    }

    /// The EP-owned live route-telemetry producer sources for one executor,
    /// keyed by call-site `NodeId` (issue #1810 Slice 7E).
    ///
    /// These are the *actual executing* [`QMoEKernel`](crate::kernels::qmoe::QMoEKernel)
    /// instances the session's `KernelCache` runs — populated as those kernels
    /// are created (the eager `compile_all` pre-warm registers them before decode
    /// capture) — exposed as [`RouteTelemetrySource`] trait objects. This is the
    /// real producer half the route-residency binding builder needs: it removes
    /// the Slice-7D limitation that route telemetry sources were session/cache
    /// owned rather than EP owned. Empty for a model with no `QMoE` nodes and on
    /// the default-off path (nothing is armed until a binding installs).
    ///
    /// [`RouteTelemetrySource`]: crate::route_residency::RouteTelemetrySource
    pub fn route_telemetry_sources(
        &self,
        executor: ExecutorInstanceId,
    ) -> std::collections::HashMap<NodeId, Arc<dyn crate::route_residency::RouteTelemetrySource>>
    {
        self.route_telemetry_registry.sources(executor)
    }

    /// The concrete registered `QMoE` producer for `node_id`, if any. Test and
    /// arming access: the coarse install seam arms these before the first
    /// boundary so the real producer accumulates the routes the consumer reads.
    pub fn route_telemetry_producer(
        &self,
        executor: ExecutorInstanceId,
        node_id: NodeId,
    ) -> Option<Arc<crate::kernels::qmoe::QMoERouteTelemetry>> {
        self.route_telemetry_registry.source(executor, node_id)
    }

    pub fn retained_route_residency_artifacts(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<Arc<Vec<ExpertWeightGroup>>> {
        self.lock_route_executors()
            .get(&executor)
            .and_then(|state| state.retained_artifacts.clone())
    }

    pub fn route_residency_executor_status(
        &self,
        executor: ExecutorInstanceId,
    ) -> RouteResidencyExecutorStatus {
        let states = self
            .route_executors
            .lock()
            .expect("cuda_ep route-residency executors poisoned");
        if let Some(state) = states.get(&executor) {
            return RouteResidencyExecutorStatus {
                finalization_attempts: state.finalization_attempts,
                readiness_epoch: state.readiness_epoch,
                pending: state.pending.clone(),
                drain_calls: state.drain_calls,
                drained: state.drained,
                outcome: state.outcome.clone(),
                producer_nodes: self.route_telemetry_registry.len(executor),
                retained_banks: state
                    .retained_artifacts
                    .as_ref()
                    .map_or(0, |artifacts| artifacts.len()),
                reservation_generation: state.reservation_generation,
                reservation_removals: state.reservation_removals,
            };
        }
        drop(states);
        let retired = self.retired_route_reservation(executor);
        let (retiring, fully_retired) = retired
            .as_ref()
            .map_or((false, false), |health| health.retirement_status());
        RouteResidencyExecutorStatus {
            finalization_attempts: 0,
            readiness_epoch: None,
            pending: None,
            drain_calls: u64::from(retiring || fully_retired),
            drained: retiring || fully_retired,
            outcome: None,
            producer_nodes: 0,
            retained_banks: 0,
            reservation_generation: retired.as_ref().and_then(|health| health.generation()),
            reservation_removals: u64::from(fully_retired),
        }
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn executor_artifact_generation_claims(
        &self,
    ) -> Vec<(ExecutorInstanceId, ExecutorArtifactGeneration)> {
        self.route_telemetry_registry.claimed_generations()
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    pub fn retired_executor_artifact_generations(
        &self,
    ) -> Vec<(ExecutorInstanceId, ExecutorArtifactGeneration)> {
        self.route_telemetry_registry.retired_generations()
    }

    fn retired_route_reservation(
        &self,
        executor: ExecutorInstanceId,
    ) -> Option<Arc<crate::weight_paging::RouteReservationHealth>> {
        let mut retirements = self
            .route_retirements
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        retirements.retain(|_, health| health.strong_count() != 0);
        retirements.get(&executor).and_then(Weak::upgrade)
    }

    pub fn route_residency_retirement_census(&self) -> RouteResidencyRetirementCensus {
        let active_registry_entries = self
            .route_executors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len();
        let (retirement_registry_entries, live_retirement_records) = {
            let mut retirements = self
                .route_retirements
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            retirements.retain(|_, health| health.strong_count() != 0);
            let live = retirements
                .values()
                .filter(|health| health.upgrade().is_some())
                .count();
            (retirements.len(), live)
        };
        let (reservation_registry_entries, stats) = self.residency.as_ref().map_or(
            (0, RouteReservationRetirementStats::default()),
            |residency| {
                (
                    residency.route_reservation_count(),
                    residency.route_reservation_retirement_stats(),
                )
            },
        );
        RouteResidencyRetirementCensus {
            active_registry_entries,
            retirement_registry_entries,
            live_retirement_records,
            reservation_registry_entries,
            retirements_started: stats.retirements_started,
            deferred_cleanups: stats.deferred_cleanups,
            cleanups_scheduled: stats.cleanups_scheduled,
            cleanups_executed: stats.cleanups_executed,
            prepared_rollbacks: self.route_finalization_rollbacks.load(Ordering::Relaxed),
        }
    }

    pub fn route_residency_scopes(&self) -> Vec<ExecutorInstanceId> {
        let mut scopes: Vec<_> = self
            .route_executors
            .lock()
            .expect("cuda_ep route-residency executors poisoned")
            .iter()
            .filter_map(|(executor, state)| {
                (!state.drained
                    && matches!(
                        state.outcome,
                        Some(RouteResidencyInstallOutcome::Installed { .. })
                    ))
                .then_some(*executor)
            })
            .collect();
        scopes.sort_unstable_by_key(|scope| scope.get());
        scopes
    }

    fn next_route_finalization_admission(&self) -> Result<u64> {
        self.next_route_finalization_admission
            .try_update(Ordering::AcqRel, Ordering::Acquire, |next| {
                next.checked_add(1)
            })
            .map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep: route-residency finalization admission identity exhausted"
                        .to_string(),
                )
            })
    }

    fn cancel_route_finalization_admission(
        &self,
        executor: ExecutorInstanceId,
        admission: RouteFinalizationAdmission,
    ) {
        let _retirements = self
            .route_retirements
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut states = self
            .route_executors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let remove = states.get_mut(&executor).is_some_and(|state| {
            if state.finalization_admission != Some(admission) {
                return false;
            }
            state.finalization_admission = None;
            state.drained
        });
        if remove {
            states.remove(&executor);
        }
    }

    fn prepare_route_residency_for_executor(
        &self,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        finalized_banks: &[onnx_runtime_ep_api::FinalizedExpertBank],
    ) -> PreparedRouteFinalization {
        let Some(residency) = self.residency.as_ref() else {
            return PreparedRouteFinalization::Complete(
                RouteResidencyInstallOutcome::OffloadDisabled,
            );
        };

        // Consume the exact Session-resolved complete/Resident group decision.
        // Dormant Resident producers remain executor-owned but are never armed.
        let discovered: Vec<_> = finalized_banks
            .iter()
            .filter(|bank| bank.lazy_members().is_some())
            .map(|bank| bank.group().clone())
            .collect();
        if discovered.is_empty() {
            return PreparedRouteFinalization::Complete(RouteResidencyInstallOutcome::Rejected(
                RouteResidencyBindingReject::NoExpertGroups,
            ));
        }
        if let Some((group, boundary)) = discovered.iter().find_map(|group| {
            group
                .boundary
                .filter(|boundary| *boundary != onnx_runtime_ep_api::LazyWeightBoundary::QMoe)
                .map(|boundary| (group, boundary))
        }) {
            return PreparedRouteFinalization::Complete(RouteResidencyInstallOutcome::Rejected(
                RouteResidencyBindingReject::UnsupportedBoundary {
                    node: group.node,
                    boundary,
                },
            ));
        }

        let sources = self.route_telemetry_sources(executor);
        let groups = match crate::route_residency::validate_route_residency_bindings(
            &discovered,
            |node| sources.contains_key(&node),
            |_value| true,
            |_value| true,
        ) {
            Ok(groups) => groups,
            Err(RouteResidencyBindingReject::NoTelemetrySource { node }) => {
                return PreparedRouteFinalization::Pending(
                    ExecutorArtifactPending::ProducerUnavailable { node },
                );
            }
            Err(reject) => {
                return PreparedRouteFinalization::Complete(
                    RouteResidencyInstallOutcome::Rejected(reject),
                );
            }
        };

        let expected_request = match u32::try_from(executor.get()) {
            Ok(request) => request,
            Err(_) => {
                return PreparedRouteFinalization::Complete(
                    RouteResidencyInstallOutcome::Rejected(
                        RouteResidencyBindingReject::RequestIdentityOutOfRange {
                            executor: executor.get(),
                        },
                    ),
                );
            }
        };
        let banks = groups.iter().map(|group| group.members.len()).sum();
        let authorities = match residency.install_route_bank_reservations(
            self.artifact_provider_id,
            executor,
            artifact_generation,
            finalized_banks,
            self.device.index as i32,
        ) {
            Ok(authorities) => authorities,
            Err(error) => {
                return PreparedRouteFinalization::Complete(
                    RouteResidencyInstallOutcome::Rejected(
                        RouteResidencyBindingReject::Reservation(error),
                    ),
                );
            }
        };

        let mut prepared = PreparedRouteResidencyInstallation {
            executor,
            residency: Arc::clone(residency),
            groups,
            boundaries: Vec::new(),
            armed_sources: Vec::new(),
            health: Some(Arc::clone(&authorities.health)),
            rollback_counter: Arc::clone(&self.route_finalization_rollbacks),
            banks,
            committed: false,
        };
        for group in &prepared.groups {
            let Some(source) = self.route_telemetry_registry.source(executor, group.node) else {
                return PreparedRouteFinalization::Pending(
                    ExecutorArtifactPending::ProducerUnavailable { node: group.node },
                );
            };
            let experts = group
                .members
                .first()
                .and_then(|value| authorities.catalogs.get(value))
                .map_or(0, |catalog| catalog.layout().experts);
            let config = crate::kernels::expert_route_telemetry::RouteTelemetryConfig {
                request_id: expected_request,
                device_id: self.device.index,
                num_experts: experts,
                routes_per_row: source.routes_per_row(),
            };
            if let Err(error) = source.arm_route_telemetry(config) {
                return PreparedRouteFinalization::Complete(
                    RouteResidencyInstallOutcome::Rejected(
                        RouteResidencyBindingReject::TelemetryUnsupported {
                            node: group.node,
                            reason: error.to_string(),
                        },
                    ),
                );
            }
            prepared.armed_sources.push(source);
        }

        prepared.boundaries = match build_route_residency_boundaries(
            &discovered,
            Arc::clone(residency),
            &sources,
            &authorities.catalogs,
            &authorities.allocators,
            Arc::clone(&authorities.health),
            authorities.device_pool,
            authorities.host_pool,
            1,
            self.device.index as i32,
            expected_request,
            self.device.index,
            1,
        ) {
            Ok(boundaries) => boundaries,
            Err(reject) => {
                return PreparedRouteFinalization::Complete(
                    RouteResidencyInstallOutcome::Rejected(reject),
                );
            }
        };
        PreparedRouteFinalization::Installed(prepared)
    }

    /// Finalize one executor's real QMoE route-residency artifacts.
    ///
    /// `NoTelemetrySource` is readiness-dependent and returns `Pending` without
    /// recording or latching a decline only for boundary kinds whose producer
    /// can be published by a later resolved compilation. Unsupported producer
    /// kinds are structural, terminal declines. Every structural outcome is
    /// idempotent. The shipped default-off path returns before touching the
    /// executor-state map.
    pub(crate) fn finalize_route_residency_for_executor(
        &self,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        finalized_banks: &[onnx_runtime_ep_api::FinalizedExpertBank],
    ) -> Result<RouteArtifactFinalization> {
        self.finalize_route_residency_for_executor_impl(
            executor,
            artifact_generation,
            readiness,
            finalized_banks,
        )
    }

    fn finalize_route_residency_for_executor_impl(
        &self,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        finalized_banks: &[onnx_runtime_ep_api::FinalizedExpertBank],
    ) -> Result<RouteArtifactFinalization> {
        if self.route_residency_config == ExecutorRouteResidencyConfig::Disabled {
            return Ok(RouteArtifactFinalization::Disabled);
        }

        let admission = {
            let mut retirements = self
                .route_retirements
                .lock()
                .expect("cuda_ep route-residency retirements poisoned");
            retirements.retain(|_, health| health.strong_count() != 0);
            if let Some(health) = retirements.get(&executor).and_then(Weak::upgrade) {
                let generation = health.generation();
                let (retiring, retired) = health.retirement_status();
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: executor {} route-bank artifact generation {:?} is {}; executor \
                     identities cannot be reused while a baked requirement or lease still references \
                     the retired generation",
                    executor.get(),
                    generation,
                    if retired {
                        "retired"
                    } else if retiring {
                        "retiring"
                    } else {
                        "not live"
                    }
                )));
            }

            let mut states = self
                .route_executors
                .lock()
                .expect("cuda_ep route-residency executors poisoned");
            let state = states.entry(executor).or_default();
            if state.drained {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: executor {} route-bank artifact authority was retired before \
                     reservation installation completed; rebuild the executor",
                    executor.get()
                )));
            }
            if state.outcome.is_some() {
                state.readiness_epoch = Some(readiness);
                return Self::resolved_route_residency(executor, state);
            }
            if state
                .readiness_epoch
                .is_some_and(|attempted| attempted >= readiness)
                && let Some(pending) = &state.pending
            {
                return Ok(RouteArtifactFinalization::Pending(pending.clone()));
            }
            if let Some(active) = state.finalization_admission {
                return Ok(RouteArtifactFinalization::Pending(
                    ExecutorArtifactPending::ProviderReadiness {
                        reason: format!(
                            "route-residency finalization admission {} is still preparing",
                            active.token
                        ),
                    },
                ));
            }
            let admission = RouteFinalizationAdmission {
                token: self.next_route_finalization_admission()?,
                readiness,
            };
            state.readiness_epoch = Some(readiness);
            state.pending = None;
            state.finalization_attempts += 1;
            state.finalization_admission = Some(admission);
            admission
        };

        let mut admission_guard = RouteFinalizationAdmissionGuard {
            provider: self,
            executor,
            admission,
            committed: false,
        };
        let prepared = self.prepare_route_residency_for_executor(
            executor,
            artifact_generation,
            finalized_banks,
        );
        #[cfg(feature = "gpu-tests")]
        if let Some(interlock) = self
            .route_prepare_commit_interlock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            interlock.pause_before_commit();
        }

        let commit_result = {
            let mut retirements = self
                .route_retirements
                .lock()
                .expect("cuda_ep route-residency retirements poisoned");
            retirements.retain(|_, health| health.strong_count() != 0);
            let retired_health = retirements.get(&executor).and_then(Weak::upgrade);
            let mut states = self
                .route_executors
                .lock()
                .expect("cuda_ep route-residency executors poisoned");
            let can_commit = route_finalization_commit_is_live(
                states.get(&executor),
                admission,
                retired_health.is_some(),
            );
            match states.get_mut(&executor) {
                Some(state) if can_commit => {
                    let result = match prepared {
                        PreparedRouteFinalization::Complete(outcome) => {
                            if let RouteResidencyInstallOutcome::Rejected(reject) = &outcome {
                                self.route_diag.record_decline(&reject.reason());
                            } else if matches!(
                                outcome,
                                RouteResidencyInstallOutcome::OffloadDisabled
                            ) {
                                self.route_diag
                                    .record_decline("weight offload/coarse residency disabled");
                            }
                            state.outcome = Some(outcome);
                            Self::resolved_route_residency(executor, state)?
                        }
                        PreparedRouteFinalization::Pending(pending) => {
                            state.pending = Some(pending.clone());
                            RouteArtifactFinalization::Pending(pending)
                        }
                        PreparedRouteFinalization::Installed(installation) => {
                            let banks = installation.commit(state);
                            self.route_diag.record_install(banks);
                            RouteArtifactFinalization::Required
                        }
                    };
                    state.finalization_admission = None;
                    Ok(result)
                }
                _ => Err(EpError::KernelFailed(format!(
                    "cuda_ep: executor {} route-residency finalization admission {} for readiness \
                     epoch {} was invalidated before commit; prepared resources were rolled back",
                    executor.get(),
                    admission.token,
                    admission.readiness.get()
                ))),
            }
        };
        if commit_result.is_ok() {
            admission_guard.committed = true;
        }
        commit_result
    }

    /// Construct and install a production [`RouteResidencyBoundary`] from a
    /// loaded model graph's expert banks.
    ///
    /// This is the production seam Slice 7C's caller was waiting for: it runs
    /// once, after the model's weights/catalog are fully loaded and *before*
    /// decode capture, and installs a real binding so
    /// [`ExecutionProvider::consume_route_residency_at_boundary`] has something
    /// to drive when the feature is enabled. It is fail-closed at every step and
    /// records the typed outcome in [`route_residency_diagnostics`]:
    ///
    /// * Default-off gate off → [`RouteResidencyInstallOutcome::GateDisabled`].
    ///   Nothing is discovered, built, or installed; no telemetry/policy
    ///   overhead is created. This is the shipped default.
    /// * No coarse-residency authority on this EP (offload disabled) →
    ///   [`RouteResidencyInstallOutcome::OffloadDisabled`]. Nothing installed.
    /// * Property-based binding fail-closes →
    ///   [`RouteResidencyInstallOutcome::Rejected`] carrying the typed
    ///   [`RouteResidencyBindingReject`]. Nothing installed.
    /// * Otherwise a real binding is installed and
    ///   [`RouteResidencyInstallOutcome::Installed`] is returned.
    ///
    /// The bank identity/membership and boundary kind come entirely from
    /// property-based discovery over `graph`; `sources`/`catalogs`/`allocators`/
    /// pools are this EP's existing authorities, keyed by the discovered
    /// node/values. Every discovered group is validated before the unscoped
    /// test binding is published.
    #[allow(clippy::too_many_arguments)]
    pub fn try_install_route_residency_binding(
        &self,
        graph: &Graph,
        sources: &std::collections::HashMap<
            NodeId,
            Arc<dyn crate::route_residency::RouteTelemetrySource>,
        >,
        catalogs: std::collections::HashMap<
            ValueId,
            onnx_runtime_ir::weight_layout::WeightRegionCatalog,
        >,
        allocators: std::collections::HashMap<
            ValueId,
            Arc<onnx_runtime_cuda_memory::vmm_allocator::CudaVmmAllocator>,
        >,
        device_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
        host_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
        expected_request: u32,
        initial_epoch: u32,
    ) -> RouteResidencyInstallOutcome {
        // Default-off gate first: no discovery, no allocation, no telemetry —
        // the disabled path installs nothing and creates no boundary state.
        if !crate::coarse_residency::coarse_residency_profile_enabled() {
            self.route_diag
                .record_decline("coarse-residency gate disabled");
            return RouteResidencyInstallOutcome::GateDisabled;
        }
        let Some(residency) = self.residency.as_ref() else {
            self.route_diag
                .record_decline("weight offload/coarse residency disabled");
            return RouteResidencyInstallOutcome::OffloadDisabled;
        };
        let device_ordinal = self.device.index as i32;
        let expected_device = self.device.index;
        let groups = onnx_runtime_ep_api::expert_weight_groups(graph, |node| {
            self.weight_delivery(node, graph.effective_opset(node).unwrap_or(0))
        });
        match build_route_residency_boundaries(
            &groups,
            Arc::clone(residency),
            sources,
            &catalogs,
            &allocators,
            crate::weight_paging::RouteReservationHealth::new(),
            device_pool,
            host_pool,
            1,
            device_ordinal,
            expected_request,
            expected_device,
            initial_epoch,
        ) {
            Ok(boundaries) => {
                let banks = boundaries
                    .iter()
                    .map(RouteResidencyBoundary::bank_value_count)
                    .sum();
                self.install_route_residency_boundaries_for_executor(
                    ExecutorInstanceId::UNSCOPED,
                    boundaries.into_iter().map(Arc::new).collect(),
                );
                self.route_diag.record_install(banks);
                RouteResidencyInstallOutcome::Installed { banks }
            }
            Err(reject) => {
                self.route_diag.record_decline(&reject.reason());
                RouteResidencyInstallOutcome::Rejected(reject)
            }
        }
    }

    /// Drain the legacy unscoped test binding.
    pub fn drain_route_residency_boundary(&self) {
        self.drain_route_residency_for_executor(ExecutorInstanceId::UNSCOPED);
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn consume_route_residency_at_boundary(&self) -> Result<()> {
        if !crate::coarse_residency::coarse_residency_profile_enabled() {
            return Ok(());
        }
        self.consume_route_residency_boundaries(ExecutorInstanceId::UNSCOPED)
    }

    pub fn drain_route_residency_for_executor(&self, executor: ExecutorInstanceId) {
        enum Drain {
            Nothing,
            Preparing,
            Installed {
                health: Arc<crate::weight_paging::RouteReservationHealth>,
                state: Box<ExecutorRouteResidencyState>,
            },
        }

        let drain = {
            // This mutex is the lifecycle linearization authority. Admission,
            // commit, and retirement all take it before the live-state mutex;
            // expensive CUDA/resource work happens only after both are released.
            let mut retirements = self
                .route_retirements
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            retirements.retain(|_, health| health.strong_count() != 0);
            let mut states = self
                .route_executors
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(state) = states.get_mut(&executor) else {
                return;
            };
            state.pending = None;
            state.drained = true;
            if let Some(health) = state.reservation_health.clone() {
                if health.begin_retirement() != RouteReservationRetirementStart::Started {
                    return;
                }
                retirements.insert(executor, Arc::downgrade(&health));
                let state = states
                    .remove(&executor)
                    .expect("live route-residency state disappeared under lifecycle authority");
                Drain::Installed {
                    health,
                    state: Box::new(state),
                }
            } else {
                if state.finalization_admission.is_some() {
                    Drain::Preparing
                } else {
                    states.remove(&executor);
                    Drain::Nothing
                }
            }
        };
        self.route_telemetry_registry.remove(executor);
        let Drain::Installed { health, mut state } = drain else {
            return;
        };

        let Some(residency) = self.residency.as_ref().map(Arc::clone) else {
            health.mark_unusable(
                "installed route-bank reservation lost its residency owner during retirement"
                    .to_string(),
            );
            return;
        };
        let (reservation_count, bytes) = residency
            .route_reservation_resource_stats(executor)
            .unwrap_or_default();
        if reservation_count == 0 {
            health.mark_unusable(
                "installed route-bank reservation lost its mapped ownership during retirement"
                    .to_string(),
            );
        }
        let cleanup = RouteReservationRetirementSubmission {
            queue: Arc::clone(&self.allocation_domain.release_queue),
            action: RouteReservationRetirementAction {
                executor,
                generation: health.generation(),
                boundaries: std::mem::take(&mut state.boundaries),
                armed_sources: std::mem::take(&mut state.armed_sources),
                residency,
                reservation_count,
                bytes,
                health: Arc::downgrade(&health),
            },
        };
        health.install_retirement_cleanup(Box::new(cleanup));
    }

    fn drain_all_route_residency(&self) {
        let executors: Vec<_> = self
            .route_executors
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .keys()
            .copied()
            .collect();
        for executor in executors {
            self.drain_route_residency_for_executor(executor);
        }
        self.route_telemetry_registry.clear();
    }

    fn consume_route_residency_for_executor(&self, executor: ExecutorInstanceId) -> Result<()> {
        if self.route_residency_config == ExecutorRouteResidencyConfig::Disabled {
            return Ok(());
        }
        self.consume_route_residency_boundaries(executor)
    }

    fn consume_route_residency_boundaries(&self, executor: ExecutorInstanceId) -> Result<()> {
        let boundaries = {
            let states = self
                .route_executors
                .lock()
                .expect("cuda_ep route-residency executors poisoned");
            let Some(state) = states.get(&executor) else {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: executor {} has a resolved route-residency requirement but no live \
                     owner-scoped boundary; rebuild the executor",
                    executor.get()
                )));
            };
            if state.drained || state.boundaries.is_empty() {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: executor {} has a resolved route-residency requirement but no live \
                     owner-scoped boundary; rebuild the executor",
                    executor.get()
                )));
            }
            state.boundaries.clone()
        };
        for boundary in boundaries {
            crate::route_residency::run_route_residency_boundary(&boundary, &self.route_diag)?;
        }
        Ok(())
    }

    /// Test-only sibling of
    /// [`ExecutionProvider::consume_route_residency_at_boundary_for_executor`]
    /// that drives the installed boundary through the phase-8 driver-fault
    /// consumer, so a deterministic unmap/map fault proves the *caller-driven*
    /// transition rolls back range-precisely and quarantines like a real driver
    /// failure. Same gate/lock/ordering as production; only the apply path
    /// injects faults. Not reachable from production.
    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn consume_route_residency_at_boundary_with_phase8_faults(
        &self,
        phase8_faults: std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            Arc<onnx_runtime_cuda_memory::release::DriverFaultPlan>,
        >,
    ) -> Result<()> {
        if !crate::coarse_residency::coarse_residency_profile_enabled() {
            return Ok(());
        }
        let boundary = {
            let guard = self.lock_route_executors();
            match guard
                .get(&ExecutorInstanceId::UNSCOPED)
                .and_then(|state| state.boundaries.first())
            {
                Some(boundary) => Arc::clone(boundary),
                None => return Ok(()),
            }
        };
        crate::route_residency::run_route_residency_boundary_with_phase8_faults(
            &self.runtime,
            &boundary,
            &self.route_diag,
            phase8_faults,
        )
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn consume_route_residency_at_boundary_with_phase8_faults_for_executor(
        &self,
        executor: ExecutorInstanceId,
        phase8_faults: std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            Arc<onnx_runtime_cuda_memory::release::DriverFaultPlan>,
        >,
    ) -> Result<()> {
        if self.route_residency_config == ExecutorRouteResidencyConfig::Disabled {
            return Ok(());
        }
        let boundary = {
            let guard = self
                .route_executors
                .lock()
                .expect("cuda_ep route-residency executors poisoned");
            match guard
                .get(&executor)
                .and_then(|state| state.boundaries.first())
            {
                Some(boundary) => Arc::clone(boundary),
                None => return Ok(()),
            }
        };
        crate::route_residency::run_route_residency_boundary_with_phase8_faults(
            &self.runtime,
            &boundary,
            &self.route_diag,
            phase8_faults,
        )
    }

    #[cfg(any(test, feature = "gpu-tests"))]
    #[doc(hidden)]
    pub fn consume_route_residency_with_rollback_interlock_for_executor(
        &self,
        executor: ExecutorInstanceId,
        phase8_faults: std::collections::HashMap<
            onnx_runtime_ir::ValueId,
            Arc<onnx_runtime_cuda_memory::release::DriverFaultPlan>,
        >,
        rollback_interlock: Arc<crate::coarse_residency::RollbackSafePointInterlock>,
    ) -> Result<()> {
        if self.route_residency_config == ExecutorRouteResidencyConfig::Disabled {
            return Ok(());
        }
        let boundary = {
            let guard = self
                .route_executors
                .lock()
                .expect("cuda_ep route-residency executors poisoned");
            match guard
                .get(&executor)
                .and_then(|state| state.boundaries.first())
            {
                Some(boundary) => Arc::clone(boundary),
                None => return Ok(()),
            }
        };
        crate::route_residency::run_route_residency_boundary_with_rollback_interlock(
            &self.runtime,
            &boundary,
            &self.route_diag,
            phase8_faults,
            rollback_interlock,
        )
    }

    /// Build a live GPU weight pager (WEIGHT_OFFLOAD Phase 3b) that binds an
    /// offloaded `pkg.nxrt._private::BlockQuantizedMoE` weight into a VRAM page, copying
    /// its canonical bytes from `source` host→device. The returned binding is
    /// byte-identical to a resident upload of the same weight.
    pub fn weight_pager<'a, S: onnx_runtime_ep_api::MmapRegionSource>(
        &self,
        source: &'a S,
    ) -> crate::weight_paging::CudaWeightPager<'a, S> {
        // Weights on this runtime may now be paged, and a page is retired
        // without passing through `deallocate`. See [`crate::interleave_cache`].
        self.runtime.set_weights_may_be_paged();
        crate::weight_paging::CudaWeightPager::new(Arc::clone(&self.runtime), source)
            .with_deferred_release_queue(Arc::clone(&self.allocation_domain.release_queue))
            .with_context_scope(
                self.allocation_domain
                    .memory_binding
                    .binding
                    .context_scope(),
            )
    }

    /// Build a bounded-VRAM [`CudaWeightResidency`] (WEIGHT_OFFLOAD Phase 3b
    /// page-in + eviction) sized by `budget_bytes`, sharing this EP's runtime.
    pub fn weight_residency(&self, budget_bytes: u64) -> crate::weight_paging::CudaWeightResidency {
        // Weights on this runtime may now be paged, and a page is retired
        // without passing through `deallocate`. See [`crate::interleave_cache`].
        self.runtime.set_weights_may_be_paged();
        let residency =
            crate::weight_paging::CudaWeightResidency::new(Arc::clone(&self.runtime), budget_bytes)
                .with_deferred_release_queue(Arc::clone(&self.allocation_domain.release_queue));
        residency
            .install_context_scope(
                self.allocation_domain
                    .memory_binding
                    .binding
                    .context_scope(),
            )
            .expect("a new CUDA weight residency has no context scope");
        residency
    }

    /// Borrow the live device residency cache used to page lazy weights during
    /// dispatch, or `None` when weight offload is disabled. Tests use this to
    /// assert page-in / eviction counters after a decode.
    pub fn residency(&self) -> Option<&Arc<CudaWeightResidency>> {
        self.residency.as_ref()
    }

    /// Test-only: install `residency` as this EP's device weight residency so
    /// the [`onnx_runtime_ep_api::ExecutionProvider`] paging trait methods
    /// (`prefetch_lazy_weight`/`page_lazy_weight`) route through it. Production
    /// installs the residency during construction from the offload policy; this
    /// lets a test traverse the real provider entry points with a residency it
    /// configured (e.g. prefill double buffer enabled).
    #[doc(hidden)]
    pub fn install_residency_for_test(&mut self, residency: CudaWeightResidency) {
        self.residency = Some(Arc::new(residency));
    }

    /// The resolved device weight-offload policy for this EP.
    pub fn offload_policy(&self) -> &DeviceOffloadPolicy {
        &self.offload_policy
    }

    pub(crate) fn provider_context_identity(&self) -> ProviderContextIdentity {
        self.allocation_domain.memory_binding.context.identity()
    }

    pub(crate) fn upload_sealed(&self, bytes: &[u8], align: usize) -> Result<CudaSealedAllocation> {
        self.upload_sealed_parts(bytes.len(), align, &[(0, bytes)])
    }

    fn upload_sealed_parts(
        &self,
        size: usize,
        align: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<CudaSealedAllocation> {
        let mut previous_end = 0;
        for &(offset, bytes) in parts {
            let end = offset.checked_add(bytes.len()).filter(|&end| end <= size);
            if offset < previous_end || end.is_none() {
                return Err(EpError::KernelFailed(format!(
                    "CUDA sealed upload range at {offset} with {} bytes overlaps a prior range or exceeds the {size}-byte allocation; provide ordered, disjoint ranges",
                    bytes.len()
                )));
            }
            previous_end = end.expect("validated range");
        }
        if matches!(self.allocation_domain.memory, CudaMemory::Injected(_)) {
            return Err(EpError::KernelFailed(
                "cuda_ep: sealed planar admission requires the provider-owned CUDA allocator; \
                 an injected allocator remains externally controlled and cannot prove that \
                 admitted content is immutable"
                    .into(),
            ));
        }
        let mut buffer = self.allocation_domain.allocate_governed(
            &self.runtime,
            size,
            align,
            MemoryRole::Weights,
        )?;
        let identity = buffer
            .bound_owner()
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep: a fresh sealed allocation carries no binding-issued ownership".into(),
                )
            })?
            .identity();
        if let Err(upload_error) = parts
            .iter()
            .try_for_each(|&(offset, bytes)| {
                <Self as ExecutionProvider>::copy_from_host_at(self, bytes, &mut buffer, offset)
            })
            .and_then(|()| {
                self.runtime
                    .staged_warm_cache_mutation("sealed CUDA weight upload")
            })
        {
            let retirement = <Self as ExecutionProvider>::deallocate(self, buffer).err();
            return Err(sealed_upload_failure(upload_error, retirement));
        }
        Ok(CudaSealedAllocation {
            buffer: Some(buffer),
            runtime: Arc::downgrade(&self.runtime),
            release_queue: Arc::downgrade(&self.allocation_domain.release_queue),
            identity,
            device: self.device,
            provider_context: self.provider_context_identity(),
            runtime_identity: Arc::as_ptr(&self.runtime) as usize,
            observer: self.allocation_domain.release_accounting(),
        })
    }

    fn wait_for_workspace_release_barrier(
        barrier: &WorkspaceReleaseBarrier,
        timeout: std::time::Duration,
    ) -> Result<()> {
        match barrier.wait(timeout) {
            None | Some(AllocationSettlementStatus::Released) => Ok(()),
            Some(AllocationSettlementStatus::Pending) => Err(EpError::KernelFailed(format!(
                "cuda_ep: workspace replacement timed out after {timeout:?} waiting for its prior \
                 allocation-specific settlement; this error is retryable and unrelated deferred \
                 releases do not participate in the barrier"
            ))),
            Some(AllocationSettlementStatus::Retained(state)) => {
                Err(EpError::KernelFailed(format!(
                    "cuda_ep: prior workspace release settled as {state:?} with ownership retained; \
                     replacement admission remains closed for those still-charged bytes"
                )))
            }
        }
    }

    /// Drop the device residency cache so every page it holds enqueues its
    /// release. Never waits.
    fn retire_residency(&mut self) {
        let Some(residency) = self.residency.take() else {
            return;
        };
        let outstanding = Arc::strong_count(&residency);
        drop(residency);
        if outstanding > 1 {
            eprintln!(
                "cuda_ep: note: {} other holder(s) of the weight residency cache remain; their \
                 pages release when the last one is dropped",
                outstanding - 1
            );
        }
    }

    /// Retire this provider's mechanism and remove its registry pins after every
    /// normally ordered release has settled.
    fn arm_memory_cleanup(&self) {
        if self.memory_cleanup_armed.swap(true, Ordering::AcqRel) {
            return;
        }
        // Pin modules, BLAS/cuDNN handles and runtime-private storage through
        // the final stream tails without permanently rooting its graph state.
        // Refusal must never fall back to an unordered destructor on this thread.
        let action = StreamOrderedKeepAlive::new(Arc::clone(&self.runtime), "CUDA runtime handles");
        if let Err(refused) = self.allocation_domain.release_queue.enqueue(action) {
            let detail = format!(
                "runtime handle retirement refused as {}; retaining execution handles without synchronization or quota refund",
                refused.rejection.name()
            );
            self.allocation_domain
                .release_queue
                .retain_refused(refused, detail);
        }
        if let Err(error) = self
            .allocation_domain
            .memory_binding
            .manager
            .retire_context(&self.allocation_domain.memory_binding.context)
        {
            eprintln!(
                "cuda_ep: WARNING: could not retire the CUDA memory context during teardown: \
                 {error}"
            );
        }
        if let Err(error) = self
            .allocation_domain
            .memory_binding
            .manager
            .retire(&self.allocation_domain.memory_binding.mechanism)
        {
            eprintln!(
                "cuda_ep: WARNING: could not retire the CUDA memory mechanism during teardown: \
                 {error}"
            );
        }
        let manager = self.allocation_domain.memory_binding.manager.downgrade();
        let mechanism = self.allocation_domain.memory_binding.mechanism.clone();
        let mut mechanism_removed = false;
        let allocator_teardown = Arc::clone(
            &self
                .allocation_domain
                .memory_binding
                .allocator_teardown_complete,
        );
        let holder = self.allocation_domain.memory_binding.holder.clone();
        let context = self.allocation_domain.memory_binding.context.clone();
        let authority = self.allocation_domain.memory_binding.authority.clone();
        self.allocation_domain.release_queue.set_drain_callback(move || {
            let Some(manager) = manager.upgrade() else {
                return true;
            };
            if !mechanism_removed {
                match manager.remove_mechanism(&mechanism) {
                    Ok(())
                    | Err(AllocationTransactionError::Binding(
                        BindingError::UnregisteredMechanism(_),
                    )) => mechanism_removed = true,
                    Err(AllocationTransactionError::Binding(
                        BindingError::InactiveMechanism { .. },
                    )) => return false,
                    Err(error @ AllocationTransactionError::Binding(
                        BindingError::QuarantinedOwnership { quarantined, .. },
                    )) => {
                        LAST_ALLOCATOR_RELEASE_QUARANTINED
                            .fetch_max(quarantined as u64, Ordering::AcqRel);
                        eprintln!(
                            "cuda_ep: WARNING: CUDA memory mechanism teardown remains pinned by \
                             quarantined ownership: {error}"
                        );
                        return true;
                    }
                    Err(error) => {
                        eprintln!(
                            "cuda_ep: WARNING: could not remove a CUDA memory mechanism after queue \
                             drain: {error}"
                        );
                        return true;
                    }
                }
            }
            if !allocator_teardown.load(Ordering::Acquire) {
                // The provider/binding still owns an allocator. Its destructor
                // may enqueue reservation teardown, so keep the authority and
                // process delegation pinned until a later post-drop idle pass.
                return false;
            }
            if let Err(error) = manager.unregister_holder(&holder) {
                eprintln!(
                    "cuda_ep: WARNING: could not unregister the CUDA memory holder after queue \
                         drain: {error}"
                );
            }
            if let Err(error) = manager.remove_provider_context(&context) {
                eprintln!(
                    "cuda_ep: WARNING: could not remove the CUDA provider-context pin after queue \
                     drain: {error}"
                );
                return true;
            }
            if let Err(error) = manager.remove_authority(&authority)
                && !matches!(
                    error,
                    AllocationTransactionError::Binding(BindingError::AuthorityInUse(_))
                )
            {
                eprintln!(
                    "cuda_ep: WARNING: could not remove the CUDA authority pin after queue drain: \
                     {error}"
                );
            }
            true
        });
    }

    /// Report deferred-release state that a caller should know about.
    fn report_release_state(&self, phase: &str) {
        let stats = self.allocation_domain.release_queue.stats();
        for retained in self.allocation_domain.release_queue.retained() {
            eprintln!(
                "cuda_ep: WARNING: at {phase}, {} byte(s) of {} ownership remain retained ({}): \
                 {}",
                retained.bytes, retained.label, retained.state, retained.detail
            );
        }
        if stats.pending > 0 {
            eprintln!(
                "cuda_ep: note: {} deferred device release(s) are still ordered behind in-flight \
                 CUDA work at {phase}; the release queue and CUDA context stay alive until they \
                 complete",
                stats.pending
            );
        }
    }
}

impl ExecutionProvider for CudaExecutionProvider {
    fn validate_external_device_range(
        &self,
        stream: usize,
        address: usize,
        bytes: usize,
    ) -> Result<()> {
        if stream == 0 || stream != self.runtime().stream_ptr() as usize {
            return Err(EpError::KernelFailed(
                "foreign CUDA buffer validation requires the selected provider's native invocation stream".into(),
            ));
        }
        self.runtime()
            .validate_foreign_device_range(address as _, bytes)
    }

    fn name(&self) -> &str {
        "cuda_ep"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cuda
    }

    fn device_id(&self) -> DeviceId {
        self.device
    }

    fn runtime_identity(&self) -> Option<usize> {
        Some(Arc::as_ptr(&self.runtime) as usize)
    }

    fn provider_context_identity(&self) -> Option<ProviderContextIdentity> {
        Some(self.provider_context_identity())
    }

    fn prepares_immutable_constant(&self, node: &Node, input_idx: usize) -> bool {
        node.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && node.op_type == "BlockQuantizedMoE"
            && matches!(input_idx, 2 | 4 | 6)
            && node.inputs.get(input_idx).is_some_and(Option::is_some)
    }

    fn upload_sealed_constant(
        &self,
        bytes: &[u8],
        alignment: usize,
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        Ok(Arc::new(self.upload_sealed(bytes, alignment)?))
    }

    fn upload_sealed_constant_parts(
        &self,
        size: usize,
        alignment: usize,
        parts: &[(usize, &[u8])],
    ) -> Result<Arc<dyn SealedDeviceAllocation>> {
        Ok(Arc::new(self.upload_sealed_parts(size, alignment, parts)?))
    }

    fn memory_vendor_id(&self) -> u32 {
        // NVIDIA PCI vendor id — must match the value the plugin factory used
        // to register the CUDA device allocator's `OrtMemoryInfo` (#982).
        0x10DE
    }

    fn host_to_device_copier(&self) -> Option<std::sync::Arc<dyn HostToDeviceCopier>> {
        Some(std::sync::Arc::new(CudaHostToDeviceCopier {
            runtime: Arc::clone(&self.runtime),
        }))
    }

    /// Advertise the `nxrt` weight-paging capability only when device weight
    /// offload is enabled. This is what makes the session build real lazy weight
    /// handles for boundary-matched quantized weights; the default (offload off)
    /// path keeps stock capabilities so the fast resident path is unchanged.
    fn capabilities(&self) -> ExecutionProviderCapabilities {
        if self.residency.is_some() {
            ExecutionProviderCapabilities::nxrt_weight_paging()
        } else {
            ExecutionProviderCapabilities::stock()
        }
    }

    /// Page a lazy weight into VRAM (or reuse a resident page) through the LRU
    /// residency cache, returning a [`PagedWeight`] whose keep-alive pins the
    /// device allocation for the kernel's lifetime. Returns `Ok(None)` when
    /// offload is disabled so dispatch falls back to the resident path.
    fn page_lazy_weight(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn onnx_runtime_ep_api::MmapRegionSource,
    ) -> Result<Option<PagedWeight>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        // A layer routed through the whole-layer prefill double buffer at
        // prefetch time is redeemed here; its keep-alive releases the slot when
        // the kernel binding drops. `Ok(None)` means this key was never routed
        // through the pipeline (disabled, ineligible, or declined), so the
        // single-slot residency path below serves it unchanged.
        if let Some(paged) = residency
            .prefill_pipeline_page(key, self.device)
            .map_err(|error| {
                EpError::KernelFailed(format!("weight offload page-in (double buffer): {error}"))
            })?
        {
            return Ok(Some(paged));
        }
        let page = residency
            .resident_mapped(key, weight, source)
            .map_err(|error| EpError::KernelFailed(format!("weight offload page-in: {error}")))?;
        let device_ptr = page.device_ptr();
        let len = page.len();
        Ok(Some(PagedWeight::new(
            device_ptr,
            self.device,
            len,
            page as Arc<dyn std::any::Any + Send + Sync>,
        )))
    }

    fn page_lazy_weight_for_executor(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        weight: &LazyWeight,
        source: &dyn onnx_runtime_ep_api::MmapRegionSource,
    ) -> Result<Option<PagedWeight>> {
        if let Some(residency) = self.residency.as_ref()
            && let Some(page) = residency
                .route_weight_page(executor, key, weight, self.device)
                .map_err(|error| {
                    EpError::KernelFailed(format!("routed bank page binding: {error}"))
                })?
        {
            return Ok(Some(page));
        }
        self.page_lazy_weight(key, weight, source)
    }

    /// Mint a routed-residency guard for a QMoE-family dispatch. Returns
    /// `Ok(None)` when offload is disabled (nothing pages lazily, so nothing
    /// needs a guard against a resize the executor's default path never
    /// initiates); when offload is enabled this always proves whole-bank
    /// for shipped CUDA fused-routing kernels: they expose no host snapshot
    /// before weight consumption. CPU scoped routed programs can request an
    /// exact set, but that capability does not authorize a CUDA kernel that
    /// internally reroutes. See [`onnx_runtime_ep_api::prove_routed_residency`].
    fn acquire_routed_residency(
        &self,
        _key: u64,
        requirement: onnx_runtime_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &onnx_runtime_ir::weight_layout::WeightRegionCatalog,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::RoutedResidencyGuardHandle>>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        let guard = residency.acquire_routed_residency(requirement, catalog);
        Ok(Some(Box::new(guard)
            as Box<
                dyn onnx_runtime_ep_api::RoutedResidencyGuardHandle,
            >))
    }

    fn acquire_routed_residency_for_executor(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        requirement: onnx_runtime_ep_api::RoutedResidencyRequirement<'_>,
        catalog: &onnx_runtime_ir::weight_layout::WeightRegionCatalog,
    ) -> Result<Option<Box<dyn onnx_runtime_ep_api::RoutedResidencyGuardHandle>>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        let Ok(value) = u32::try_from(key) else {
            return Err(EpError::KernelFailed(format!(
                "routed residency key {key} does not fit ValueId"
            )));
        };
        let Some(health) = residency.route_reservation_health(executor, ValueId(value)) else {
            return self.acquire_routed_residency(key, requirement, catalog);
        };
        let guard = residency
            .acquire_route_reservation_use(
                executor,
                self.device.index,
                requirement,
                catalog,
                health,
            )
            .map_err(|reason| {
                EpError::KernelFailed(format!(
                    "cuda_ep: executor {} CUDA:{} cannot acquire route-bank dispatch lease for \
                     value {value}: {reason}",
                    executor.get(),
                    self.device.index
                ))
            })?;
        Ok(Some(Box::new(guard)
            as Box<
                dyn onnx_runtime_ep_api::RoutedResidencyGuardHandle,
            >))
    }

    /// Start an ahead-of-need transfer for a lazy weight the executor's
    /// look-ahead has named (issue #82 cycle 7). `Ok(true)` only when a
    /// `BlockQuantizedMoE` transfer was genuinely started asynchronously and
    /// still needs a later [`Self::page_lazy_weight`] call for the same `key`
    /// to promote it; every other boundary (dense `MatMul`/`MatMulNBits`,
    /// `QMoE`) and every case this increment cannot prove safe returns
    /// `Ok(false)` unchanged, identical to this method not existing.
    fn prefetch_lazy_weight(
        &self,
        key: u64,
        weight: &LazyWeight,
        source: &dyn onnx_runtime_ep_api::MmapRegionSource,
    ) -> Result<bool> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(false);
        };
        // Prefer the whole-layer prefill double buffer for eligible BQMoE
        // layers when it is enabled; a `Prefetched` route started an async fill
        // that a later `page_lazy_weight` for this key redeems, so it needs the
        // same later page call and reports `true`. Any decline (including the
        // default-off `Disabled`, which issues no CUDA work) falls through to
        // the byte-identical single-slot prefetch.
        match residency.prefill_pipeline_prefetch(key, weight, source) {
            PrefillRoute::Prefetched => return Ok(true),
            PrefillRoute::Declined(_reason) => {}
        }
        residency
            .prefetch_block_quantized_moe(key, weight, source)
            .map_err(|error| EpError::KernelFailed(format!("weight prefetch: {error}")))
    }

    fn prefetch_lazy_weight_for_executor(
        &self,
        executor: ExecutorInstanceId,
        key: u64,
        weight: &LazyWeight,
        source: &dyn onnx_runtime_ep_api::MmapRegionSource,
    ) -> Result<bool> {
        if let Some(residency) = self.residency.as_ref()
            && let Ok(value) = u32::try_from(key)
            && residency
                .coarse_route_bank_reservation(executor, ValueId(value))
                .is_some()
        {
            return Ok(false);
        }
        self.prefetch_lazy_weight(key, weight, source)
    }

    fn initialize(&mut self, _config: &EpConfig) -> Result<()> {
        // The context, stream, and cuBLASLt handle are created eagerly in
        // `new`; binding here confirms the device is reachable on this thread.
        self.runtime.bind()?;
        self.initialized = true;
        Ok(())
    }

    /// Stop accepting provider-owned work and retire what this provider holds.
    ///
    /// This deliberately does **not** wait and does not synchronize the device:
    ///
    /// * new provider-owned work is refused (`closed`), and the queue stops
    ///   accepting new requests;
    /// * device residency is dropped, so every weight page it held enqueues its
    ///   release behind the stream fences recorded at that moment;
    /// * releases already accepted keep running afterwards, because the queue,
    ///   the CUDA context, and both streams are pinned by the queue's own worker
    ///   and by the binding's provider-context resource.
    ///
    /// Ownership that was already observed as retained is reported here rather
    /// than being silently dropped: a caller that shuts down with quarantined
    /// device memory should see it.
    fn shutdown(&mut self) -> Result<()> {
        self.initialized = false;
        if self.allocation_domain.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        // Drain any installed route-residency binding first, so the boundary
        // consumer is inert during teardown and the producer source/residency
        // handles it held are released before residency retirement.
        self.drain_all_route_residency();
        // Retire residency so every page it holds enqueues its release behind
        // the stream fences recorded at this moment. Releases already accepted
        // finish afterwards, because the queue's worker, the binding's
        // provider-context pin, and each request's own pins keep the CUDA
        // context and streams alive.
        self.retire_residency();
        self.arm_memory_cleanup();
        // The queue is told to close *once drained*, not now: releases of memory
        // this provider already issued are ownership it is obliged to settle,
        // and settling them is what tears down the allocator and its
        // reservations — which produces the last piece of work the queue must
        // accept.
        self.allocation_domain.release_queue.close_after_drain();
        // One non-blocking sweep, so a release whose fences are already complete
        // is reflected in the report below instead of looking pending.
        self.allocation_domain.release_queue.poll();
        self.report_release_state("shutdown");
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
        // Keyed on (op_type, domain, opset) via the registry, the same single
        // source of truth the CPU EP uses.
        let Some(factory) = self.registry.lookup(&op.op_type, &op.domain, opset) else {
            let domain = if op.domain.is_empty() {
                "ai.onnx"
            } else {
                &op.domain
            };
            if let Some(since) = self
                .registry
                .earliest_since_version(&op.op_type, &op.domain)
            {
                deny!(
                    "no handler for {}::{} at opset {} — this EP registers {} since opset {} (or: add a claim+handler)",
                    domain,
                    op.op_type,
                    opset,
                    op.op_type,
                    since
                );
            }
            deny!(
                "no handler for {}::{} at opset {} — add a claim+handler",
                domain,
                op.op_type,
                opset
            );
        };
        if let Some(reason) = factory.unsupported_reason(op, opset, shapes, input_dtypes) {
            return KernelMatch::unsupported(reason);
        }
        if op.is_default_domain()
            && op.op_type == "Transpose"
            && let Some(&dtype) = input_dtypes.first()
            && let Err(reason) = onnx_runtime_ir::transpose::validate_dtype(dtype, opset)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::random::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if onnx_runtime_ep_api::random::is_native_only(&op.op_type, &op.domain)
            && input_dtypes.first() == Some(&DataType::String)
        {
            deny!(
                "{}: managed string tensors have no CUDA representation; use a native CPU session or supply a numeric tensor with the same shape",
                op.op_type
            );
        }
        if let Some(reason) =
            onnx_runtime_ep_api::packed_routed::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = input_dtypes.first().and_then(|&dtype| {
            onnx_runtime_ir::trig::bf16_unsupported_reason(&op.op_type, &op.domain, opset, dtype)
        }) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::standard_math::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::det::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ep_api::standard_activation::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = onnx_runtime_ep_api::mean_variance_normalization::unsupported_reason(
            op,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) =
            onnx_runtime_ir::roi_align::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = onnx_runtime_ep_api::gemm::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
            crate::kernels::gemm::DTYPES,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if matches!(op.op_type.as_str(), "FusedMatMulBias" | "FusedGemm")
            && op.domain == "com.microsoft"
            && let Some(reason) = crate::kernels::fused_gemm::unsupported_reason(op, shapes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "Einsum"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) = if self.native_einsum_dtype_extensions {
                crate::kernels::einsum::unsupported_reason_for_native_opset(
                    op,
                    opset,
                    shapes,
                    input_dtypes,
                    layouts,
                )
            } else {
                crate::kernels::einsum::unsupported_reason_for_opset(
                    op,
                    opset,
                    shapes,
                    input_dtypes,
                    layouts,
                )
            }
        {
            return KernelMatch::unsupported(reason);
        }
        if let Err(error) = self.validate_execution_surface(op) {
            return KernelMatch::unsupported(error.to_string());
        }
        if op.op_type == "DFT"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) =
                crate::kernels::dft::unsupported_reason(op, opset, shapes, input_dtypes, layouts)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "STFT"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) =
                crate::kernels::stft::unsupported_reason(op, shapes, input_dtypes, layouts)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "Unique"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) = crate::kernels::unique::unsupported_reason(
                op,
                opset,
                shapes,
                input_dtypes,
                layouts,
                self.runtime.capabilities(),
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "NonMaxSuppression"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) = crate::kernels::non_max_suppression::unsupported_reason(
                op,
                shapes,
                input_dtypes,
                layouts,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "BlockQuantizedMatMul"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) = crate::kernels::block_quantized_matmul::unsupported_reason(op)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "BlockQuantizedMoE"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::block_quantized_moe::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "CompressedSparseAttention"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) = crate::kernels::compressed_sparse_attention::unsupported_reason(
                op,
                shapes,
                input_dtypes,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "KvCacheCapacityAppend"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::kv_cache_capacity_append::unsupported_reason(shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "IndexShare"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::index_share::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "DsaIndexSelect"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::dsa_index_select::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "PackedVarlenAttention"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::packed_varlen_attention::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "VarlenAttention"
            && op.domain == onnx_runtime_ir::RUNTIME_DOMAIN
            && let Some(reason) =
                crate::kernels::varlen_attention::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "QMoE"
            && op.domain == "com.microsoft"
            && let Some(reason) = crate::kernels::qmoe::unsupported_reason(op)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "GroupQueryAttention"
            && op.domain == "com.microsoft"
            && let Some(reason) = crate::kernels::group_query_attention::unsupported_reason(op)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "MultiHeadAttention"
            && op.domain == "com.microsoft"
            && let Some(reason) =
                crate::kernels::multi_head_attention::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "GatherBlockQuantized"
            && op.domain == "com.microsoft"
            && let Some(reason) =
                crate::kernels::gather_block_quantized::unsupported_reason(op, shapes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "CausalConvWithState"
            && (op.is_default_domain() || op.domain == "com.microsoft")
            && let Some(reason) =
                crate::kernels::causal_conv_with_state::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "LinearAttention"
            && matches!(op.domain.as_str(), "" | "ai.onnx" | "com.microsoft")
            && let Some(reason) =
                crate::kernels::linear_attention::unsupported_reason(op, opset, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "Attention"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) = crate::kernels::standard_attention::unsupported_reason(
                op,
                opset,
                input_dtypes,
                shapes.first().map(|shape| shape.len()),
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "RotaryEmbedding"
            && matches!(op.domain.as_str(), "" | "ai.onnx" | "com.microsoft")
            && let Some(reason) = crate::kernels::rotary_embedding::unsupported_reason(
                op.domain == "com.microsoft",
                input_dtypes,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "DeformConv"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) =
                crate::kernels::deform_conv::unsupported_reason(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "MaxRoiPool"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Err(reason) =
                onnx_runtime_ir::max_roi_pool::validate_claim(op, opset, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(format!("MaxRoiPool: {reason}"));
        }
        if (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) = crate::kernels::standard_claims::unsupported_reason_at_opset(
                op,
                opset,
                shapes,
                input_dtypes,
                self.conv_transpose_contract,
            )
        {
            return KernelMatch::unsupported(reason);
        }
        if matches!(
            op.op_type.as_str(),
            "Equal" | "Greater" | "Less" | "GreaterOrEqual" | "LessOrEqual"
        ) && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) =
                crate::kernels::pointwise::comparison_unsupported_reason(&op.op_type, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if matches!(op.op_type.as_str(), "IsInf" | "IsNaN")
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) =
                crate::kernels::unary_predicate::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if let Some(reason) = onnx_runtime_ep_api::negative_log_likelihood_loss::unsupported_reason(
            op,
            opset,
            shapes,
            input_dtypes,
        ) {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "PRelu"
            && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) = crate::kernels::prelu::unsupported_reason(op, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if matches!(
            op.op_type.as_str(),
            "BitwiseAnd" | "BitwiseOr" | "BitwiseXor" | "BitwiseNot" | "BitShift"
        ) && (op.domain.is_empty() || op.domain == "ai.onnx")
            && let Some(reason) =
                crate::kernels::bitwise::unsupported_reason(&op.op_type, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        if op.op_type == "PagedAttention"
            && op.domain == "com.microsoft"
            && let Some(reason) =
                crate::kernels::paged_attention::unsupported_reason(op, shapes, input_dtypes)
        {
            return KernelMatch::unsupported(reason);
        }
        let output_layouts = vec![TensorLayout::contiguous(); op.outputs.len()];
        // Report *structure only*, never a machine rate (issue #995). The old
        // `Cost::new(elems*0.01, elems*0.01, 0.0).with_launch_us(10.0)
        // .with_bytes_moved(elems*4)` fabricated three machine constants — a
        // GPU-is-100×-faster-per-element ratio, a 10 µs launch latency, and an
        // f32 byte count (wrong by 8× for the int4 weights that dominate
        // decode) — none of which an EP can know portably. The EP knows only
        // the honest byte traffic from the real dtypes and shapes; the host's
        // bandwidth, FLOP/s, and launch latency are supplied by the placement
        // cost model (`onnx-runtime-cost-model`) from measured rates. Time
        // components are therefore left zero here.
        let bytes_moved = structural_input_bytes(shapes, input_dtypes);
        let cost = Cost::ZERO.with_bytes_moved(bytes_moved);
        KernelMatch::Supported {
            workspace_planning: self
                .registry
                .workspace_planning(&op.op_type, &op.domain, opset)
                .expect("supported kernel has a versioned registration"),
            cost,
            required_input_layouts: match (op.domain.as_str(), op.op_type.as_str()) {
                (
                    onnx_runtime_ir::RUNTIME_DOMAIN,
                    onnx_runtime_ir::routed_moe::softmax_first::OP,
                ) => Some(vec![TensorLayout::contiguous(); op.inputs.len()]),
                (_, onnx_runtime_ep_api::mean_variance_normalization::OP) => {
                    Some(vec![TensorLayout::contiguous()])
                }
                _ => None,
            },
            output_layouts,
        }
    }

    fn weight_delivery(&self, node: &Node, opset: u64) -> onnx_runtime_ep_api::NodeWeightDelivery {
        self.registry
            .lookup(&node.op_type, &node.domain, opset)
            .map_or(
                onnx_runtime_ep_api::NodeWeightDelivery::Resident,
                |factory| factory.weight_delivery(node),
            )
    }

    fn expert_bank_metadata(
        &self,
        graph: &onnx_runtime_ir::Graph,
        node: &Node,
    ) -> Result<Vec<onnx_runtime_ep_api::ExpertBankMetadata>> {
        let Some(opset) = graph.effective_opset(node) else {
            return Ok(Vec::new());
        };
        let Some(factory) = self.registry.lookup(&node.op_type, &node.domain, opset) else {
            return Ok(Vec::new());
        };
        factory.expert_bank_metadata(graph, node)
    }

    fn get_kernel(&self, op: &Node, shapes: &[Vec<usize>], opset: u64) -> Result<Box<dyn Kernel>> {
        if self.executor_kernel_scope(op) == ExecutorKernelScope::Required {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: {}::{} requires a session-owned executor lifecycle because route \
                 residency is enabled; compile it through an onnx-runtime-session executor so all \
                 kernels use the same provider generation",
                if op.domain.is_empty() {
                    "ai.onnx"
                } else {
                    &op.domain
                },
                op.op_type,
            )));
        }
        self.create_registered_kernel(op, shapes, opset)
    }

    fn get_kernel_for_executor(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        self.validate_artifact_provider(provider, executor)?;
        self.route_telemetry_registry
            .with_executor_scope(executor, generation, || {
                self.create_registered_kernel(op, shapes, opset)
            })?
    }

    fn executor_kernel_scope(&self, op: &Node) -> ExecutorKernelScope {
        if self.route_residency_config == ExecutorRouteResidencyConfig::Enabled
            && onnx_runtime_ep_api::LazyWeightBoundary::for_op(&op.domain, &op.op_type).is_some_and(
                |boundary| boundary.route_telemetry_producer_may_appear_after_compilation(),
            )
        {
            ExecutorKernelScope::Required
        } else {
            ExecutorKernelScope::Unscoped
        }
    }

    fn custom_passes(&self) -> Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> {
        let caps = self.runtime.capabilities();
        let mut passes = cuda_optimization_passes(Some(caps));
        if self.registry.supports(
            onnx_runtime_ir::routed_moe::softmax_first::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ) && caps.max_grid_dim_x() > 0
            && caps.max_threads_per_block()
                >= crate::kernels::affine_moe::MAX_ROUTES_PER_TOKEN as u32
        {
            // Before other passes rewrite the explicit SiLU and identity casts.
            passes.insert(
                1,
                Box::new(
                    onnx_runtime_optimizer::routed_moe::softmax_first::Fusion::new(
                        crate::kernels::affine_moe::admits,
                    ),
                ),
            );
        }
        passes
    }

    fn mapped_bytes_for_allocation(&self, bytes: usize, alignment: usize) -> Result<u64> {
        self.allocation_domain
            .mapped_bytes_for_allocation(bytes, alignment)
    }

    fn prepare_mapped_growth(
        &self,
        bytes: u64,
        role: MemoryRole,
    ) -> Result<Option<onnx_runtime_memory_governor::MappedGrowthGrant>> {
        self.allocation_domain.prepare_mapped_growth(bytes, role)
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        self.allocation_domain
            .reject_injected_allocation_failure(size)?;
        if dynamic_lending_enabled()
            && let Some(arena) = self.allocation_domain.managed_vmm()
            && let Some(governor) = self.allocation_domain.governor.as_deref()
            && let Some(requester) =
                self.allocation_domain
                    .attribution
                    .allowance(mapped_attribution_role(
                        onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
                    ))
        {
            let virtual_backing =
                onnx_runtime_memory_api::DeviceAllocator::as_virtual_backing(arena.as_ref())
                    .expect("managed_vmm requires VirtualBacking");
            let bytes = virtual_backing
                .mapped_bytes_for_allocation(size, alignment)
                .map_err(EpError::Memory)?;
            let grant = governor
                .prepare_mapped_growth(&requester, bytes)
                .map_err(EpError::Memory)?;
            return self.allocate_with_mapped_growth(size, alignment, grant);
        }
        let full = 0..size;
        self.allocate_committed(size, alignment, std::slice::from_ref(&full))
    }

    fn allocate_with_mapped_growth(
        &self,
        size: usize,
        alignment: usize,
        grant: onnx_runtime_memory_governor::MappedGrowthGrant,
    ) -> Result<DeviceBuffer> {
        self.allocation_domain.allocate_with_mapped_growth_for_role(
            size,
            alignment,
            grant,
            MemoryRole::Workspace { step_scoped: false },
        )
    }

    fn workspace_pressure_registry(
        &self,
    ) -> Result<Option<onnx_runtime_memory_governor::PressureRegistry>> {
        self.allocation_domain.memory_binding.authority.pressure_registry().map_err(|error| {
            EpError::KernelFailed(format!(
                "cuda_ep: workspace authority pressure registry is invalid: {error}; bind workspace backing and its pressure registry to the same physical authority"
            ))
        })
    }

    fn allocate_workspace(
        &self,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation> {
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            onnx_runtime_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        self.allocation_domain.require_allocation_outside_capture(
            &self.runtime,
            "allocate workspace",
            size,
            alignment,
        )?;
        Self::wait_for_workspace_release_barrier(
            &self.workspace_release_barrier,
            std::time::Duration::from_secs(30),
        )?;
        // Waiting may span a capture-state transition, so the common admission
        // rechecks the real stream before grants or allocation mutation.
        self.allocation_domain
            .allocate_governed(&self.runtime, size, alignment, role)
            .map(WorkspaceAllocation::new)
    }

    fn replace_workspace(
        &self,
        old: &mut Option<WorkspaceAllocation>,
        capacity: onnx_runtime_ep_api::CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<WorkspaceAllocation> {
        let size = usize::try_from(capacity.minimum()).map_err(|_| {
            onnx_runtime_ep_api::EpError::KernelFailed(format!(
                "workspace minimum {} exceeds usize; reduce workspace dimensions",
                capacity.minimum()
            ))
        })?;

        self.allocation_domain.require_allocation_outside_capture(
            &self.runtime,
            "replace workspace",
            size,
            alignment,
        )?;
        if old.is_some() {
            self.sync()?;
        }
        if let Some(previous) = old.take() {
            self.deallocate_workspace(previous)?;
            Self::wait_for_workspace_release_barrier(
                &self.workspace_release_barrier,
                std::time::Duration::from_secs(30),
            )?;
        }
        self.allocate_workspace(capacity, alignment, role)
    }

    fn deallocate_workspace(&self, workspace: WorkspaceAllocation) -> Result<()> {
        let captured = self.workspace_release_barrier.capture(&workspace);
        let buffer = workspace.into_buffer();
        assert!(
            captured,
            "CUDA workspace must carry allocation-specific manager settlement"
        );
        self.deallocate(buffer)
    }

    fn allocate_committed(
        &self,
        size: usize,
        alignment: usize,
        committed_ranges: &[std::ops::Range<usize>],
    ) -> Result<DeviceBuffer> {
        self.allocation_domain.allocate_transaction(
            size,
            alignment,
            committed_ranges,
            MemoryRole::Workspace { step_scoped: false },
            false,
        )
    }

    fn commit_allocation_range(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert_eq!(
            buffer.device(),
            self.device,
            "cuda_ep: refusing to commit a buffer from device {:?}",
            buffer.device()
        );
        let Some(virtual_backing) = self
            .allocation_domain
            .bound_virtual_backing("committing an allocation range")?
        else {
            // Eager fallback: the whole allocation was already physically
            // backed, so there is no accounting-changing operation to perform.
            return Ok(());
        };
        // Bound capability call: the binding identity and the allocation
        // generation are validated before the concrete VMM commit runs, so a
        // foreign or stale buffer fails closed instead of committing over
        // whatever now occupies the address.
        let owner = self.bound_owner(buffer, "committing an allocation range")?;
        virtual_backing
            .commit_allocation_range(owner, offset, bytes)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not commit range {offset}..{} of {} byte allocation on CUDA device {}: {error}",
                    offset.saturating_add(bytes),
                    buffer.len(),
                    self.device.index
                ))
            })
    }

    fn commit_allocation_ranges(&self, ranges: &[(&DeviceBuffer, usize, usize)]) -> Result<()> {
        assert_commit_buffer_devices(self.device, ranges);
        let Some(virtual_backing) = self
            .allocation_domain
            .bound_virtual_backing("committing allocation ranges")?
        else {
            // Same explicit eager fallback as the single-range operation.
            return Ok(());
        };
        let owners = ranges
            .iter()
            .map(|&(buffer, offset, bytes)| {
                Ok((
                    self.bound_owner(buffer, "committing allocation ranges")?,
                    offset,
                    bytes,
                ))
            })
            .collect::<Result<Vec<(&OwningAllocation, usize, usize)>>>()?;
        virtual_backing
            .commit_allocation_ranges(&owners)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not commit {} binding range(s) atomically on CUDA device {}: {error}",
                    owners.len(),
                    self.device.index
                ))
            })
    }

    fn commit_allocation_ranges_with_mapped_growth(
        &self,
        ranges: &[(&DeviceBuffer, usize, usize)],
        grant: &mut onnx_runtime_memory_governor::MappedGrowthGrant,
    ) -> Result<u64> {
        let Some(arena) = self.allocation_domain.managed_vmm() else {
            return Err(EpError::KernelFailed(
                "cuda_ep: mapped growth requires the construction-selected CUDA VMM allocator; \
                 injected allocators use their ordinary capability path"
                    .into(),
            ));
        };
        // The capacity-token commit is a specialized arena call, so the bound
        // owner is validated explicitly first: identity, generation, and live
        // record are all checked before any concrete VMM range is built.
        let virtual_backing = self
            .allocation_domain
            .bound_virtual_backing("committing allocation ranges with mapped growth")?;
        let raw = ranges
            .iter()
            .map(|&(buffer, offset, bytes)| {
                let owner =
                    self.bound_owner(buffer, "committing allocation ranges with mapped growth")?;
                if let Some(virtual_backing) = virtual_backing.as_ref() {
                    virtual_backing
                        .allocation_committed_bytes(owner)
                        .map_err(|error| {
                            manager_failure("cannot validate a mapped-growth commit range", error)
                        })?;
                }
                Ok(onnx_runtime_memory_api::AllocationCommitRange {
                    ptr: owner.as_ptr(),
                    allocation_bytes: owner.len(),
                    align: owner.alignment(),
                    offset,
                    bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        arena
            .commit_allocation_ranges_with_capacity(&raw, grant.physical_capacity())
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not commit {} binding range(s) atomically on CUDA device {}: {error}",
                    raw.len(),
                    self.device.index
                ))
            })
    }

    fn mapped_bytes_for_allocation_ranges(
        &self,
        ranges: &[(&DeviceBuffer, usize, usize)],
    ) -> Result<u64> {
        let Some(virtual_backing) = self.allocation_domain.memory().as_virtual_backing() else {
            return Ok(ranges.iter().fold(0_u64, |total, &(_, _, bytes)| {
                total.saturating_add(bytes as u64)
            }));
        };
        let raw = ranges
            .iter()
            .map(|&(buffer, offset, bytes)| {
                let owner = self.bound_owner(buffer, "querying mapped bytes for ranges")?;
                Ok(onnx_runtime_memory_api::AllocationCommitRange {
                    ptr: owner.as_ptr(),
                    allocation_bytes: owner.len(),
                    align: owner.alignment(),
                    offset,
                    bytes,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        virtual_backing
            .mapped_bytes_for_allocation_ranges(&raw)
            .map_err(EpError::Memory)
    }

    /// Explicitly unmap part of a live allocation, before the caller proceeds.
    ///
    /// This is the one path that still waits, and it waits on **events**, not
    /// on the device: a completion event is recorded at the tail of the compute
    /// stream and one at the tail of the copy stream and only those two are
    /// awaited. Work submitted afterwards, other streams, and other contexts
    /// are unaffected. The wait is here because the caller asked for the range
    /// to be unmapped *now*; nothing on the deferred final-release path waits at
    /// all.
    ///
    /// The structured decommit outcome is then honoured exactly:
    ///
    /// * `Complete` — refund exactly the bytes the allocator unmapped;
    /// * `RolledBack` — refund nothing, because the mapping was restored;
    /// * `Quarantined` — refund only what the outcome reports as actually
    ///   unmapped, keep the residual charged, and fail hard.
    fn decommit_allocation_range(
        &self,
        buffer: &DeviceBuffer,
        offset: usize,
        bytes: usize,
    ) -> Result<u64> {
        assert_eq!(
            buffer.device(),
            self.device,
            "cuda_ep: refusing to decommit a buffer from device {:?}",
            buffer.device()
        );
        let Some(virtual_backing) = self
            .allocation_domain
            .bound_virtual_backing("decommitting a range")?
        else {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: allocator for CUDA device {} has no VirtualBacking capability; \
                 partial decommit is unsupported for eager allocations",
                self.device.index
            )));
        };
        let owner = self.bound_owner(buffer, "decommitting a range")?;
        self.wait_for_recorded_stream_tails("an explicit partial decommit")?;
        let Some(arena) = self.allocation_domain.managed_vmm() else {
            // An injected VirtualBacking has no structured decommit outcome;
            // its adapter already refuses on anything but a complete unmap.
            let unmapped = virtual_backing
                .decommit_allocation_range(owner, offset, bytes)
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: could not decommit range {offset}..{} of {} byte allocation on CUDA device {}: {error}",
                        offset.saturating_add(bytes),
                        buffer.len(),
                        self.device.index
                    ))
                })?;
            self.allocation_domain
                .refund_canonical_mapped_zone(unmapped);
            return Ok(unmapped);
        };
        // Validate the generation through the bound capability before the
        // concrete arena call, so a stale or foreign buffer cannot reach the
        // VMM at all.
        virtual_backing
            .allocation_committed_bytes(owner)
            .map_err(|error| manager_failure("cannot validate a decommit range", error))?;
        let outcome = arena
            .decommit_allocation_range_outcome(owner.as_ptr(), owner.len(), offset, bytes)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: could not decommit range {offset}..{} of {} byte allocation on CUDA device {}: {error}",
                    offset.saturating_add(bytes),
                    buffer.len(),
                    self.device.index
                ))
            })?;
        match outcome {
            crate::vmm_allocator::DecommitOutcome::Complete { accounting } => {
                self.allocation_domain
                    .refund_canonical_mapped_zone(accounting.unmapped_bytes);
                Ok(accounting.unmapped_bytes)
            }
            crate::vmm_allocator::DecommitOutcome::RolledBack { reason } => {
                // The mapping was restored, so nothing is refunded and the
                // allocation is exactly as usable as it was.
                Err(EpError::KernelFailed(format!(
                    "cuda_ep: decommit of {offset}..{} was refused and the original mapping was \
                     restored, so the allocation is unchanged and still usable: {reason}",
                    offset.saturating_add(bytes)
                )))
            }
            crate::vmm_allocator::DecommitOutcome::Quarantined {
                accounting,
                residual,
                reason,
            } => {
                // Refund only what the outcome reports as actually unmapped;
                // the residual stays charged because it is still owned.
                self.allocation_domain
                    .refund_canonical_mapped_zone(accounting.unmapped_bytes);
                Err(EpError::KernelFailed(format!(
                    "cuda_ep: decommit of {offset}..{} could not be rolled back; the whole \
                     allocation at {:#x} is quarantined with {} byte(s) of physical ownership \
                     retained after {} byte(s) were actually unmapped, and can no longer be used \
                     or released: {reason}",
                    offset.saturating_add(bytes),
                    residual.address,
                    residual.retained_bytes,
                    accounting.unmapped_bytes,
                )))
            }
        }
    }

    fn allocation_committed_bytes(&self, buffer: &DeviceBuffer) -> usize {
        let Some(owner) = buffer.bound_owner() else {
            return buffer.len();
        };
        match self
            .allocation_domain
            .bound_virtual_backing("querying committed bytes")
        {
            Ok(Some(virtual_backing)) => virtual_backing
                .allocation_committed_bytes(owner)
                .unwrap_or(buffer.len()),
            _ => buffer.len(),
        }
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        self.deallocate_with_unmapped(buffer).map(|_| ())
    }

    /// Hand final ownership to the deferred queue, ordered after both streams.
    ///
    /// The returned byte count is `0`, and that is the truthful answer: at the
    /// moment this returns, **nothing has been unmapped**. The physical release
    /// happens later, once the compute and copy completion events recorded here
    /// have both been observed, and the mapped-attribution refund is applied
    /// from that release's actual structured outcome by the queue's accounting
    /// observer. Callers that need the refund must observe it (see
    /// [`CudaExecutionProvider::deferred_release_stats`]) rather than reading it
    /// from this legacy return value.
    fn deallocate_with_unmapped(&self, buffer: DeviceBuffer) -> Result<u64> {
        assert_eq!(
            buffer.device(),
            self.device,
            "cuda_ep: refusing to deallocate a buffer from device {:?}",
            buffer.device()
        );
        // Borrowed buffers alias memory owned elsewhere and must never be
        // cuMemFree'd. CUDA does not yet produce borrowed buffers, but keep the
        // invariant sound so one can never be freed here.
        if buffer.is_borrowed() {
            return Ok(0);
        }
        // This address is about to stop naming this weight. Anything derived
        // from it and keyed by it has to go now, before the allocator can hand
        // the address to the next weight of the same size and let its key match
        // (#1726). Doing it here, rather than at an agreed point in teardown,
        // is what makes it precise -- entries for *other* live executors on
        // this shared provider are untouched, and one of those may have the
        // interleaved pointer baked into a captured graph.
        self.runtime
            .invalidate_interleaved_for(crate::runtime::cuptr(buffer.as_ptr()), buffer.len());
        self.allocation_domain.retire_owned(buffer).map(|()| 0)
    }

    fn wait_for_deferred_releases(&self) -> Result<()> {
        // `deallocate` recorded completion events at both stream tails before
        // enqueueing ownership. Wait on those structured fences; do not add an
        // unrelated stream/device synchronization at teardown.
        if !self
            .allocation_domain
            .release_queue
            .wait_until_idle(std::time::Duration::from_secs(30))
        {
            let stats = self.allocation_domain.release_queue.stats();
            record_allocator_release_observation(stats);
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: timed out waiting for deferred allocator releases to settle: {stats:?}"
            )));
        }
        let stats = self.allocation_domain.release_queue.stats();
        record_allocator_release_observation(stats);
        if stats.quarantined != 0 || stats.retained != 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: deferred allocator release reached idle with {} quarantined release(s) \
                 and {} retained ownership record(s); device memory remains owned",
                stats.quarantined, stats.retained
            )));
        }
        Ok(())
    }

    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        assert_eq!(
            src.device(),
            self.device,
            "cuda_ep::copy: foreign src buffer"
        );
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy: foreign dst buffer"
        );
        if size > src.len() || size > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy: size {size} exceeds src {} or dst {}",
                src.len(),
                dst.len()
            )));
        }
        if size == 0 {
            return Ok(());
        }
        let src_p = cuptr(src.as_ptr());
        let dst_p = cuptr(dst.as_mut_ptr());
        // SAFETY: both endpoints are live device allocations of >= `size` bytes
        // (checked) on this EP's device; `dst` is `&mut` so it cannot alias `src`.
        unsafe { self.runtime.dtod(src_p, dst_p, size) }
    }

    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_async: foreign dst buffer"
        );
        if size > dst.len() || size > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_async: size {size} exceeds src {} or dst {}",
                src.len(),
                dst.len()
            )));
        }
        if size == 0 {
            return Ok(Fence::signalled());
        }
        let dst_p = cuptr(dst.as_mut_ptr());
        if src.device().is_host_accessible() {
            // Host → device weight prefetch: the real Phase-4 overlap path. The
            // copy is enqueued on the dedicated transfer stream and the returned
            // fence names its completion event.
            // SAFETY: a host-accessible src buffer exposes a dereferenceable host
            // pointer to at least `size` bytes (checked); the async copy keeps
            // reading `src` until the transfer stream completes, which the caller
            // orders via `wait_fence` before mutating or freeing `src`.
            let host = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size) };
            // SAFETY: `dst` is a live device allocation of >= `size` bytes.
            unsafe { self.runtime.htod_async(host, dst_p) }?;
        } else {
            assert_eq!(
                src.device(),
                self.device,
                "cuda_ep::copy_async: foreign device src buffer"
            );
            let src_p = cuptr(src.as_ptr());
            // SAFETY: both endpoints are live device allocations of >= `size`
            // bytes (checked) on this EP's device; `dst` is `&mut` so it cannot
            // alias `src`. The transfer-stream copy is ordered via the fence.
            unsafe { self.runtime.dtod_async_on_copy_stream(src_p, dst_p, size) }?;
        }
        let fence_id = self.runtime.record_copy_fence()?;
        Ok(Fence::new(fence_id))
    }

    fn wait_fence(&self, fence: &Fence) -> Result<()> {
        // Order the compute stream after the prefetch transfer: a stream-ordered,
        // non host-blocking cross-stream wait so the next kernel reads the fully
        // transferred bytes. An already-signalled fence is a no-op.
        self.runtime.compute_wait_fence(fence.id)
    }

    fn record_compute_fence(&self) -> Result<Fence> {
        // Record a completion event over the compute stream so a later reuse
        // prefetch (via `copy_wait_fence`) waits for this consumer to finish
        // reading a double-buffer slot before overwriting it (WAR ordering).
        let fence_id = self.runtime.record_compute_fence()?;
        Ok(Fence::new(fence_id))
    }

    fn copy_wait_fence(&self, fence: &Fence) -> Result<()> {
        // Order the transfer stream after the prior consumer's compute: a
        // stream-ordered, non host-blocking cross-stream wait so a reuse prefetch
        // never clobbers a staging buffer mid-read. Already-signalled is a no-op.
        self.runtime.copy_wait_fence(fence.id)
    }

    fn device_argmax_supported(&self) -> bool {
        true
    }

    fn device_argmax(
        &self,
        logits: &DeviceBuffer,
        elements: usize,
        batch: usize,
        dtype: DataType,
        result: &mut DeviceBuffer,
        tie_break: onnx_runtime_ep_api::ArgmaxTieBreak,
    ) -> Result<()> {
        crate::kernels::device_argmax::launch(
            &self.runtime,
            logits,
            elements,
            batch,
            dtype,
            result,
            tie_break.select_last_index(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn device_token_writer(
        &self,
        result: &DeviceBuffer,
        input_ids: &DeviceBuffer,
        position_ids: &DeviceBuffer,
        attention_mask: &DeviceBuffer,
        scratch: &DeviceBuffer,
        capacity: usize,
        next_position: i64,
        mask_len: usize,
        write_position: bool,
        step: u32,
    ) -> Result<()> {
        crate::kernels::device_token_writer::launch(
            &self.runtime,
            result,
            input_ids,
            position_ids,
            attention_mask,
            scratch,
            capacity,
            next_position,
            mask_len,
            write_position,
            step,
        )
    }

    fn copy_from_host(&self, src: &[u8], dst: &mut DeviceBuffer) -> Result<()> {
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_from_host: foreign dst buffer"
        );
        if src.len() > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_from_host: source {} bytes exceeds dst {}",
                src.len(),
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        // SAFETY: `dst` is a live allocation on this CUDA device with enough
        // capacity (checked above), and the synchronous copy completes here.
        unsafe { self.runtime.htod(src, cuptr(dst.as_mut_ptr())) }
    }

    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> Result<()> {
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_from_host_at: foreign dst buffer"
        );
        let end = byte_offset.checked_add(src.len()).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep::copy_from_host_at: upload range overflows".into())
        })?;
        if end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_from_host_at: range {byte_offset}..{end} exceeds dst {}",
                dst.len()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        let ptr = cuptr(dst.as_mut_ptr())
            .checked_add(byte_offset as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep::copy_from_host_at: device pointer offset overflows".into(),
                )
            })?;
        // SAFETY: `ptr` names the checked byte range within `dst`, and the
        // synchronous copy completes before this method returns.
        unsafe { self.runtime.htod(src, ptr) }
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> Result<()> {
        assert_eq!(
            src.device(),
            self.device,
            "cuda_ep::copy_to_host: foreign src buffer"
        );
        if dst.len() > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_to_host: destination {} bytes exceeds src {}",
                dst.len(),
                src.len()
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        // SAFETY: `src` is a live allocation on this CUDA device with enough
        // readable bytes (checked above); `dtoh` synchronizes before returning.
        unsafe { self.runtime.dtoh(dst, cuptr(src.as_ptr())) }
    }

    fn copy_device_to_device(
        &self,
        src: &DeviceBuffer,
        src_offset: usize,
        dst: &mut DeviceBuffer,
        dst_offset: usize,
        bytes: usize,
    ) -> Result<()> {
        assert_eq!(
            src.device(),
            self.device,
            "cuda_ep::copy_device_to_device: foreign src buffer"
        );
        assert_eq!(
            dst.device(),
            self.device,
            "cuda_ep::copy_device_to_device: foreign dst buffer"
        );
        if bytes == 0 {
            return Ok(());
        }
        let src_end = src_offset.checked_add(bytes).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep::copy_device_to_device: src range overflows".into())
        })?;
        if src_end > src.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_device_to_device: src range {src_offset}..{src_end} exceeds {}",
                src.len()
            )));
        }
        let dst_end = dst_offset.checked_add(bytes).ok_or_else(|| {
            EpError::KernelFailed("cuda_ep::copy_device_to_device: dst range overflows".into())
        })?;
        if dst_end > dst.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep::copy_device_to_device: dst range {dst_offset}..{dst_end} exceeds {}",
                dst.len()
            )));
        }
        let src_ptr = cuptr(src.as_ptr())
            .checked_add(src_offset as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep::copy_device_to_device: src pointer offset overflows".into(),
                )
            })?;
        let dst_ptr = cuptr(dst.as_mut_ptr())
            .checked_add(dst_offset as u64)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep::copy_device_to_device: dst pointer offset overflows".into(),
                )
            })?;
        // SAFETY: both pointers name checked byte ranges within live device
        // allocations that outlive the enqueued copy; the copy is ordered on the
        // EP stream against the surrounding forward passes that read/write them.
        unsafe { self.runtime.dtod_async(src_ptr, dst_ptr, bytes) }
    }

    fn begin_device_graph_capture(&self, kernels: &[&dyn Kernel]) -> Result<()> {
        self.runtime.begin_graph_capture(kernels)
    }

    fn end_device_graph_capture(&self) -> Result<()> {
        self.runtime.end_graph_capture()
    }

    fn abort_device_graph_capture(&self) -> Result<()> {
        self.runtime.abort_graph_capture()
    }

    fn replay_device_graph(&self) -> Result<()> {
        self.runtime.replay_graph()
    }

    fn replay_device_graph_segment(&self, index: usize) -> Result<()> {
        self.runtime.replay_graph_segment(index)
    }

    fn reset_device_graph(&self) -> Result<bool> {
        self.runtime.reset_graph()
    }

    fn begin_device_graph_capture_in(
        &self,
        slot: DeviceGraphSlot,
        kernels: &[&dyn Kernel],
    ) -> Result<()> {
        self.runtime.begin_graph_capture_in(slot, kernels)
    }

    fn end_device_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.runtime.end_graph_capture_in(slot)
    }

    fn abort_device_graph_capture_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.runtime.abort_graph_capture_in(slot)
    }

    fn replay_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<()> {
        self.runtime.replay_graph_in(slot)
    }

    fn replay_device_graph_segment_in(&self, slot: DeviceGraphSlot, index: usize) -> Result<()> {
        self.runtime.replay_graph_segment_in(slot, index)
    }

    fn reset_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        self.runtime.reset_graph_in(slot)
    }

    fn begin_owned_device_graph_capture(
        &self,
        owner: DeviceGraphOwner,
        slot: DeviceGraphSlot,
        continuation: Option<DeviceGraphToken>,
        kernels: &[&dyn Kernel],
        resources: Vec<onnx_runtime_ep_api::DeviceGraphResource>,
    ) -> Result<DeviceGraphToken> {
        self.runtime.begin_owned_graph_capture_in(
            owner,
            slot,
            continuation,
            kernels,
            resources,
            self.provider_context_identity(),
        )
    }

    fn end_owned_device_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        self.runtime.end_owned_graph_capture(token)
    }

    fn abort_owned_device_graph_capture(&self, token: DeviceGraphToken) -> Result<()> {
        self.runtime.abort_owned_graph_capture(token)
    }

    fn replay_owned_device_graph(&self, token: DeviceGraphToken) -> Result<()> {
        self.runtime.replay_owned_graph(token)
    }

    fn replay_owned_device_graph_segment(
        &self,
        token: DeviceGraphToken,
        index: usize,
    ) -> Result<()> {
        self.runtime.replay_owned_graph_segment(token, index)
    }

    fn reset_owned_device_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        self.runtime.reset_owned_graph(token)
    }

    fn retire_owned_device_graphs(&self, owner: DeviceGraphOwner) -> Result<()> {
        self.runtime.retire_owned_graphs(owner)
    }

    fn has_owned_device_graph(&self, token: DeviceGraphToken) -> Result<bool> {
        self.runtime.has_owned_graph(token)
    }

    fn register_device_validation_owner(
        &self,
    ) -> Result<onnx_runtime_ep_api::DeviceValidationRegistration> {
        self.runtime.register_device_validation_owner()
    }

    fn unregister_device_validation_owner(
        &self,
        registration: &mut onnx_runtime_ep_api::DeviceValidationRegistration,
    ) -> Result<()> {
        self.runtime
            .unregister_device_validation_owner(registration)
    }

    fn begin_device_validation(
        &self,
        registration: &onnx_runtime_ep_api::DeviceValidationRegistration,
    ) -> Result<onnx_runtime_ep_api::DeviceValidationToken> {
        self.runtime.begin_device_validation(registration)
    }

    fn add_device_validation_recipient(
        &self,
        submission: onnx_runtime_ep_api::DeviceValidationToken,
        recipient: &onnx_runtime_ep_api::DeviceValidationRegistration,
    ) -> Result<onnx_runtime_ep_api::DeviceValidationToken> {
        self.runtime
            .add_device_validation_recipient(submission, recipient)
    }

    fn activate_device_validation(
        &self,
        submission: onnx_runtime_ep_api::DeviceValidationToken,
    ) -> Result<()> {
        self.runtime.activate_device_validation(submission)
    }

    fn abort_device_validation_submission(
        &self,
        submission: onnx_runtime_ep_api::DeviceValidationToken,
    ) -> Result<u32> {
        self.runtime.abort_device_validation_submission(submission)
    }

    fn defers_device_validation(&self) -> bool {
        self.runtime.eager_sync_deferred()
    }

    fn has_device_graph_in(&self, slot: DeviceGraphSlot) -> Result<bool> {
        // The CUDA EP owns one `CudaGraphLifecycle` per slot whose segments can be
        // reset out-of-band (kernel-variant eviction retires kernels baked into a
        // captured graph and resets both slots). Report the real per-slot liveness
        // so the executor re-warms instead of replaying an emptied slot.
        self.runtime.has_graph_executable_in(slot)
    }

    fn poll_device_validation_completion(
        &self,
        registration: &onnx_runtime_ep_api::DeviceValidationRegistration,
        token: onnx_runtime_ep_api::DeviceValidationToken,
    ) -> Result<onnx_runtime_ep_api::DeviceValidationCompletion> {
        self.runtime
            .poll_device_validation_completion(registration, token)
    }

    fn consume_device_validation_error(
        &self,
        registration: &onnx_runtime_ep_api::DeviceValidationRegistration,
        token: onnx_runtime_ep_api::DeviceValidationToken,
    ) -> Result<u32> {
        self.runtime.consume_device_validation(registration, token)
    }

    /// Slice-7C: the coarse safe-boundary route-telemetry consumer, called once
    /// per top-level request from `Executor::finish_device_validation` (after
    /// `sync()`, past capture/replay). Artifact finalization resolves whether
    /// this exact executor owns a boundary; disabled and declined executors
    /// never call this method. A required call must find the owner-scoped
    /// boundary and drives snapshot → consume → reset exactly once, recording
    /// the typed outcome in
    /// [`route_residency_diagnostics`](Self::route_residency_diagnostics).
    fn consume_route_residency_at_boundary_for_executor(
        &self,
        executor: ExecutorInstanceId,
    ) -> Result<()> {
        #[cfg(any(test, feature = "gpu-tests"))]
        self.route_request_boundary_calls
            .fetch_add(1, Ordering::Relaxed);
        self.consume_route_residency_for_executor(executor)
    }

    fn executor_artifact_policy(&self) -> Result<ExecutorArtifactPolicy> {
        Ok(self.artifact_policy())
    }

    fn inspect_executor_artifacts(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: ExecutorArtifactReadinessEpoch,
        _graph: &Graph,
        banks: &[onnx_runtime_ep_api::FinalizedExpertBank],
    ) -> Result<ExecutorArtifactReport> {
        self.validate_artifact_provider(provider, executor)?;
        let outcome =
            self.route_telemetry_registry
                .with_executor_scope(executor, generation, || {
                    self.finalize_route_residency_for_executor(
                        executor, generation, readiness, banks,
                    )
                })??;
        #[cfg(any(test, feature = "gpu-tests"))]
        if matches!(outcome, RouteArtifactFinalization::Required)
            && self
                .fail_allocation_after_required_report
                .swap(false, Ordering::AcqRel)
        {
            self.allocation_domain
                .fail_next_allocation
                .store(true, Ordering::Release);
        }
        Ok(ExecutorArtifactReport::observed(
            provider,
            executor,
            generation,
            readiness,
            match outcome {
                RouteArtifactFinalization::Disabled => ExecutorArtifactState::Disabled,
                RouteArtifactFinalization::Declined => ExecutorArtifactState::Declined,
                RouteArtifactFinalization::Required => ExecutorArtifactState::Required,
                RouteArtifactFinalization::Pending(pending) => {
                    ExecutorArtifactState::Pending(pending)
                }
            },
        ))
    }

    fn executor_artifact_requirement(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> Result<
        Option<Arc<dyn onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactRequirementState>>,
    > {
        self.validate_artifact_provider(provider, executor)?;
        let active = {
            let states = self
                .route_executors
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            states.get(&executor).and_then(|state| {
                matches!(
                    state.outcome,
                    Some(RouteResidencyInstallOutcome::Installed { .. })
                )
                .then(|| state.reservation_health.clone())
                .flatten()
            })
        };
        let health = match active {
            Some(health) => health,
            None => match self.retired_route_reservation(executor) {
                Some(health) => health,
                None => return Ok(None),
            },
        };
        health
            .validate_artifact_scope(provider, executor, generation, self.device.index)
            .map_err(|reason| EpError::KernelFailed(format!(
                "cuda_ep: executor {} generation {} route-bank requirement is foreign or stale: \
                 {reason}",
                executor.get(),
                generation.get(),
            )))?;
        health.requirement_state().map(Some).map_err(|reason| {
            EpError::KernelFailed(format!(
                "cuda_ep: executor {} generation {} route-bank requirement is invalid: {reason}",
                executor.get(),
                generation.get(),
            ))
        })
    }

    fn drain_executor_artifacts(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> Result<()> {
        self.validate_artifact_provider(provider, executor)?;
        self.route_telemetry_registry
            .retire_scope(executor, generation, |newly_retired| {
                if newly_retired {
                    self.drain_route_residency_for_executor(executor);
                }
            })?;
        Ok(())
    }

    fn device_allocation_counts(&self) -> Option<(u64, u64)> {
        // The sum of both paths. Kernels still reach the driver through
        // `CudaRuntime::alloc_raw` for their own workspaces, while buffers this
        // EP hands out go through the replaceable allocator. Reporting only one
        // of them is how the capture-safety assertions stopped observing
        // anything without ever going red.
        let counts = self.runtime.allocation_counts();
        Some((counts.allocations, counts.frees))
    }

    fn raw_device_allocation_site_stats(
        &self,
    ) -> Vec<onnx_runtime_ep_api::RawDeviceAllocationSiteStats> {
        self.runtime.raw_allocation_site_stats()
    }

    fn release_mapped_growth(&self, bytes: u64, role: onnx_runtime_memory_api::MemoryRole) {
        // VMM deallocation performs the canonical arena-zone refund. Keeping
        // this hook as a no-op preserves compatibility for callers/providers
        // that do not use the CUDA arena without permitting double release.
        let _ = (bytes, role);
    }

    /// True when the VMM arena is in use: it maps 2 MiB granules as spans are
    /// handed out and leases each one before mapping it, so committed memory
    /// tracks real use rather than the largest request anyone might make.
    ///
    /// False only when a caller has injected an allocator that takes physical
    /// memory at the moment it is asked for, the way `cuMemAlloc` does.
    fn commits_on_demand(&self) -> bool {
        self.allocation_domain.memory().commits_on_demand()
    }

    fn set_weight_residency_budget(&self, budget_bytes: u64) -> Result<Option<u64>> {
        let Some(residency) = self.residency.as_ref() else {
            return Ok(None);
        };
        residency
            .set_ungoverned_budget(budget_bytes)
            .map(Some)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: cannot set the device weight-residency budget to \
                     {budget_bytes} bytes before governor adoption: {error}"
                ))
            })
    }

    fn adopt_memory_governor(
        &self,
        governor: &dyn onnx_runtime_memory_governor::MemoryGovernor,
        tier: onnx_runtime_memory_api::Tier,
        holder: onnx_runtime_memory_governor::HolderId,
    ) -> Result<u64> {
        if let Some(arena) = self.allocation_domain.memory.vmm() {
            if let Some(authority) = arena.physical_pool_authority()
                && authority != governor.authority_id(tier)
            {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep: physical-handle pool uses {authority}, but adoption supplied {}; \
                     both must use the same memory authority",
                    governor.authority_id(tier)
                )));
            }
            // The arena has been serving allocations against its own ledger
            // since construction. Move the claim to the real one now that it
            // exists.
            let adoption = arena.adopt_governor(governor, holder);
            if adoption.recorded_bytes > 0 {
                let bytes = adoption.recorded_bytes;
                eprintln!(
                    "cuda_ep: VMM arena joined the memory ledger holding {bytes} bytes already \
                     committed"
                );
            }
            if adoption.unaccounted_bytes > 0 {
                let bytes = adoption.unaccounted_bytes;
                eprintln!(
                    "cuda_ep: WARNING: {bytes} committed VMM arena byte(s) were not recorded in \
                     the memory ledger; profile output will report the accounting fault"
                );
            }
        }

        // The weight-residency cache is the standing pool this EP keeps. With
        // offload disabled there is none, and zero is the honest answer rather
        // than a failure.
        let Some(residency) = self.residency.as_ref() else {
            return Ok(0);
        };
        let governed = residency
            .adopt_governed_budget(governor, tier, holder)
            .map_err(|error| {
                EpError::KernelFailed(format!(
                    "cuda_ep: the device weight-residency cache holds a budget the governor \
                     cannot grant on {tier:?}: {error}"
                ))
            })?;
        if self.offload_policy.managed_no_spill
            && dynamic_lending_enabled()
            && self.mapped_reclaim_registration.get().is_none()
        {
            let reclaimable: Arc<dyn onnx_runtime_memory_governor::ReclaimableMappedHolder> =
                Arc::clone(residency)
                    as Arc<dyn onnx_runtime_memory_governor::ReclaimableMappedHolder>;
            match governor.register_reclaimable_mapped_holder(&reclaimable) {
                Ok(registration) => {
                    let _ = self.mapped_reclaim_registration.set(registration);
                    eprintln!(
                        "cuda_ep: registered CUDA weight residency holder {holder:?} with \
                         {governed} allowance byte(s) for transactional mapped growth"
                    );
                }
                Err(error) => eprintln!(
                    "cuda_ep: WARNING: dynamic KV/weight lending is unavailable because the \
                     memory authority does not provide mapped-growth registration: {error}"
                ),
            }
        }
        Ok(governed)
    }

    fn sync(&self) -> Result<()> {
        // `ExecutionProvider::sync` is an explicit host/cross-stream completion
        // boundary, not a trailing per-op eager sync that may be deferred.
        self.runtime.drain_for_unmap()?;
        self.runtime.sync_copy_stream()
    }
}

impl Drop for CudaExecutionProvider {
    /// Initiate the same safe close as `shutdown`, without waiting.
    ///
    /// A provider that was dropped without an explicit shutdown must still stop
    /// accepting work and let its residency enqueue its page releases. It must
    /// not wait for them: the queue's worker holds the queue, the CUDA context,
    /// and every request's ownership, so pending releases complete after this
    /// returns. Nothing here panics, synchronizes, or joins a thread.
    fn drop(&mut self) {
        self.allocation_domain.closed.store(true, Ordering::Release);
        // Graph executables are the final owners of any sealed allocations whose
        // addresses they embedded. Destroy both slots while the release queue is
        // still open so those owners can enqueue exactly-once, stream-ordered
        // releases before provider teardown retires the allocator.
        let _ = self.runtime.reset_graph();
        let _ = self.runtime.reset_graph_in(DeviceGraphSlot::Verify);
        self.drain_all_route_residency();
        // Residency is retired first so its pages can still enqueue, then the
        // queue is closed: nothing else can reach this provider afterwards.
        self.retire_residency();
        self.arm_memory_cleanup();
        self.allocation_domain.release_queue.close_after_drain();
        self.allocation_domain.release_queue.poll();
        self.report_release_state("provider teardown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use onnx_runtime_ep_api::{
        ExecutionProvider, ExternalMmapRegion, LazyWeight, MmapRegionSource, ResidentWeight,
        WeightHandleError,
    };
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

    use crate::error::driver_err;
    use crate::test_support::EnvVarGuard;

    #[test]
    fn sealed_upload_failure_keeps_typed_upload_and_retirement_causes() {
        let upload = EpError::Backend {
            operation: "test upload",
            source: Box::new(std::io::Error::other("DMA unavailable")),
        };
        let error = sealed_upload_failure(upload, Some(EpError::AlignmentError));
        let text = error.to_string();
        assert!(
            text.contains("DMA unavailable") && text.contains("retained-release diagnostics"),
            "{text}"
        );
        let mut cause: &dyn std::error::Error = &error;
        let mut found_pair = false;
        let mut found_io = false;
        loop {
            if let Some(pair) = cause.downcast_ref::<SealedUploadRetirementError>() {
                assert!(matches!(pair.retirement, EpError::AlignmentError));
                found_pair = true;
            }
            if let Some(io) = cause.downcast_ref::<std::io::Error>() {
                assert_eq!(io.kind(), std::io::ErrorKind::Other);
                found_io = true;
            }
            match cause.source() {
                Some(source) => cause = source,
                None => break,
            }
        }
        assert!(found_pair && found_io);
    }

    #[cfg(feature = "gpu-tests")]
    #[test]
    fn sealed_weights_share_native_admission_and_refuse_capture_before_allocation() {
        use onnx_runtime_memory_api::Tier;
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(64 << 20, 0, 0)));
        let provider = CudaExecutionProvider::new_with_offload_policy_and_governor(
            0,
            DeviceOffloadPolicy {
                managed_no_spill: true,
                managed_limit_bytes: Some(64 << 20),
                ..DeviceOffloadPolicy::default()
            },
            governor,
        )
        .expect("sealed native admission regression requires CUDA");
        let runtime = provider.runtime();
        let manager = provider.process_memory_manager();
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let before = manager.snapshot().unwrap().allocations.len();
        let counts = provider.device_allocation_counts().unwrap();
        let transfers = runtime.transfer_counts();
        provider
            .allocation_domain
            .fail_next_allocation
            .store(true, Ordering::Release);
        let exclusion = onnx_runtime_cuda_memory::capture_gate::CaptureExclusion::acquire();
        runtime
            .stream()
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .unwrap();
        for through_trait in [false, true] {
            let error = if through_trait {
                provider.upload_sealed_constant(&bytes, 256).err().unwrap()
            } else {
                provider.upload_sealed(&bytes, 256).err().unwrap()
            };
            assert!(error.to_string().contains("capture"), "{error}");
        }
        assert!(
            provider
                .allocation_domain
                .fail_next_allocation
                .load(Ordering::Acquire),
            "capture refusal cannot consume the next real allocation's injected failure"
        );
        assert_eq!(manager.snapshot().unwrap().allocations.len(), before);
        assert_eq!(provider.device_allocation_counts().unwrap(), counts);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(
            runtime.stream_capture_status().unwrap(),
            cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE
        );
        runtime.test_end_unregistered_graph_capture().unwrap();
        drop(exclusion);
        assert!(matches!(
            provider.upload_sealed(&bytes, 256).err().unwrap(),
            EpError::OutOfMemory { .. }
        ));
        assert!(
            !provider
                .allocation_domain
                .fail_next_allocation
                .load(Ordering::Acquire)
        );
        assert_eq!(manager.snapshot().unwrap().allocations.len(), before);

        let owner = provider.upload_sealed(&bytes, 256).unwrap();
        let settlement = owner
            .buffer
            .as_ref()
            .unwrap()
            .managed_settlement_wait()
            .unwrap();
        let snapshot = manager.snapshot().unwrap();
        let record = snapshot
            .allocations
            .iter()
            .find(|a| a.identity == owner.identity)
            .unwrap();
        assert_eq!(record.role, MemoryRole::Weights);
        assert_eq!(record.tier, Tier::Device);
        assert_eq!(record.charge_mode, AllocationChargeMode::AuthorityManaged);
        assert_eq!(record.unattributed_bytes, 0);
        assert_eq!(
            record.process_reserved_bytes, 0,
            "shared mapped authority cannot be reserved a second time at process level"
        );
        let mut actual = [0u8; 8];
        unsafe {
            runtime
                .dtoh(
                    &mut actual,
                    owner.buffer.as_ref().unwrap().as_ptr() as usize as u64,
                )
                .unwrap();
        }
        assert_eq!(actual, bytes);
        drop(owner);
        assert_eq!(
            settlement.wait(Duration::from_secs(30)),
            AllocationSettlementStatus::Released
        );
        assert_eq!(settlement.charged_bytes(), 0);
        provider.wait_for_deferred_releases().unwrap();

        let counts = provider.device_allocation_counts().unwrap();
        let completed = provider.deferred_release_stats().completed;
        runtime.fail_warm_transaction_at_for_test(1);
        let error = provider.upload_sealed(&bytes, 256).err().unwrap();
        assert!(
            error
                .to_string()
                .contains("injected staged warm-cache failure"),
            "{error}"
        );
        provider.wait_for_deferred_releases().unwrap();
        let after = provider.device_allocation_counts().unwrap();
        assert_eq!(after.0, counts.0 + 1);
        assert_eq!(after.1, counts.1 + 1);
        assert_eq!(provider.deferred_release_stats().completed, completed + 1);
        assert_eq!(provider.deferred_release_stats().quarantined, 0);
    }

    #[test]
    fn paused_finalizer_cannot_publish_after_retirement_or_admission_replacement() {
        let admission = RouteFinalizationAdmission {
            token: 7,
            readiness: ExecutorArtifactReadinessEpoch::new(3),
        };
        let mut state = ExecutorRouteResidencyState {
            finalization_admission: Some(admission),
            ..Default::default()
        };
        assert!(route_finalization_commit_is_live(
            Some(&state),
            admission,
            false
        ));

        state.drained = true;
        assert!(!route_finalization_commit_is_live(
            Some(&state),
            admission,
            false
        ));
        state.drained = false;
        state.finalization_admission = Some(RouteFinalizationAdmission {
            token: 8,
            readiness: admission.readiness,
        });
        assert!(!route_finalization_commit_is_live(
            Some(&state),
            admission,
            false
        ));
        state.finalization_admission = Some(admission);
        assert!(!route_finalization_commit_is_live(
            Some(&state),
            admission,
            true
        ));
        assert!(!route_finalization_commit_is_live(None, admission, false));
    }

    #[test]
    fn known_unsafe_byte_aware_residency_is_rejected_before_cuda_initialization() {
        let error = validate_offload_policy(&DeviceOffloadPolicy {
            byte_aware_residency: true,
            ..DeviceOffloadPolicy::default()
        })
        .expect_err("known-corrupting residency policy must fail closed");

        assert!(error.to_string().contains("token-identity corruption"));
    }

    struct HostMmap {
        mapping_id: usize,
        bytes: Vec<u8>,
    }

    impl MmapRegionSource for HostMmap {
        fn region_bytes(
            &self,
            region: &ExternalMmapRegion,
        ) -> std::result::Result<&[u8], WeightHandleError> {
            if region.mapping_id != self.mapping_id {
                return Err(WeightHandleError::DeviceBinding(format!(
                    "unknown mapping {}",
                    region.mapping_id
                )));
            }
            let end = region
                .offset
                .checked_add(region.len)
                .ok_or_else(|| WeightHandleError::DeviceBinding("region overflow".into()))?;
            self.bytes
                .get(region.offset..end)
                .ok_or_else(|| WeightHandleError::DeviceBinding("region out of bounds".into()))
        }

        fn full_mapping_bytes(&self, mapping_id: usize) -> Option<&[u8]> {
            (mapping_id == self.mapping_id).then_some(self.bytes.as_slice())
        }
    }

    fn lazy_weight_bytes(bytes: &[u8], offset: usize) -> (LazyWeight, HostMmap) {
        let mapping_id = 71;
        let len = bytes.len();
        let mut backing = vec![0xAB; offset];
        backing.extend_from_slice(bytes);
        let host = HostMmap {
            mapping_id,
            bytes: backing,
        };
        let region = ExternalMmapRegion {
            mapping_id,
            offset,
            len,
        };
        let shape = vec![len];
        let resident = bytes.to_vec();
        let lazy = LazyWeight::block_quantized_moe(DataType::Uint8, shape.clone(), vec![region], {
            let shape = shape.clone();
            move || ResidentWeight::new(DataType::Uint8, shape.clone(), resident.clone())
        })
        .expect("lazy weight");
        (lazy, host)
    }

    /// The bug behind #1288/#1514 was a fixed 64 GiB reservation on a card
    /// whose VRAM is 80 GiB, so the arena could not even span the device it
    /// served. Whatever else the ladder does, its first rung must leave room
    /// for the metadata-less KV carve's ~1.2x *device free*.
    #[test]
    fn reservation_ladder_leads_with_a_large_multiple_of_device_vram() {
        let a100_80gb = 85_094_825_984usize;
        let ladder = reservation_ladder_from_total(Some(a100_80gb));
        assert_eq!(ladder[0], a100_80gb * RESERVATION_VRAM_MULTIPLE);
        assert!(
            ladder[0] > a100_80gb * 2,
            "an arena must span far more than the card it serves, got {} for {a100_80gb} bytes of \
             VRAM",
            ladder[0]
        );
    }

    /// A card small enough that a multiple of its VRAM would be *less* headroom
    /// than the floor must still get the floor: address space is close to free,
    /// so there is no reason to hand a small card a small arena.
    #[test]
    fn reservation_ladder_floors_small_cards_and_unknown_vram() {
        let rtx_4060_8gb = 8usize << 30;
        assert_eq!(
            reservation_ladder_from_total(Some(rtx_4060_8gb))[0],
            RESERVATION_FLOOR_BYTES
        );
        assert_eq!(
            reservation_ladder_from_total(None)[0],
            RESERVATION_FLOOR_BYTES,
            "a driver that will not report VRAM must not collapse the arena"
        );
    }

    /// The ladder exists so a platform with a tighter address space still lands
    /// on a *ledgered* arena rather than the unaccounted `cuMemAlloc` fallback,
    /// which means it has to descend and it has to terminate.
    #[test]
    fn reservation_ladder_descends_by_halves_to_the_minimum() {
        let ladder = reservation_ladder_from_total(Some(85_094_825_984));
        assert!(
            ladder.windows(2).all(|pair| pair[0] > pair[1]),
            "ladder must be strictly descending: {ladder:?}"
        );
        assert_eq!(*ladder.last().unwrap(), RESERVATION_MIN_BYTES);
        assert!(
            ladder.iter().all(|&size| size >= RESERVATION_MIN_BYTES),
            "no rung may drop below the minimum: {ladder:?}"
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn explicit_ep_sync_drains_compute_and_copy_streams_when_eager_sync_is_deferred() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};

        let Ok(ep) = CudaExecutionProvider::initialized(0) else {
            eprintln!("skipping explicit sync test: CUDA EP unavailable");
            return;
        };
        let runtime = ep.runtime();
        runtime.set_defer_eager_sync(true);
        let spin_delay = runtime
            .nvrtc_function(
                "cuda_ep_explicit_sync_test",
                r#"
extern "C" __global__ void spin_delay(long long spin) {
    long long start = clock64();
    while (clock64() - start < spin) { }
}
"#,
                "spin_delay",
            )
            .unwrap();

        let spin: i64 = 100_000_000;
        let mut compute = runtime.stream().launch_builder(&spin_delay);
        compute.arg(&spin);
        unsafe { compute.launch(LaunchConfig::for_num_elems(1)).unwrap() };
        let mut copy = runtime.copy_stream().launch_builder(&spin_delay);
        copy.arg(&spin);
        unsafe { copy.launch(LaunchConfig::for_num_elems(1)).unwrap() };

        let context = runtime.cuda_context();
        let compute_done = context.new_event(None).unwrap();
        compute_done.record(runtime.stream()).unwrap();
        let copy_done = context.new_event(None).unwrap();
        copy_done.record(runtime.copy_stream()).unwrap();
        assert!(
            !compute_done.is_complete() || !copy_done.is_complete(),
            "the delayed work must still be pending before the explicit boundary"
        );

        ExecutionProvider::sync(&ep).unwrap();
        assert!(
            compute_done.is_complete() && copy_done.is_complete(),
            "ExecutionProvider::sync must block until both CUDA streams complete"
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn governed_provider_lazy_weight_page_in_refuses_silent_alloc_raw_fallback_without_a_mapped_allowance()
     {
        let mut env = EnvVarGuard::acquire();
        env.set(
            crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
            "0",
        );

        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
        let provider = match CudaExecutionProvider::initialized_with_offload_policy_and_governor(
            0,
            DeviceOffloadPolicy {
                enabled: true,
                device_budget_bytes: Some((2usize << 20) as u64),
                ..DeviceOffloadPolicy::default()
            },
            governor,
        ) {
            Ok(provider) => provider,
            Err(error) => {
                eprintln!(
                    "skipping governed lazy-weight fallback test: CUDA EP unavailable ({error})"
                );
                return;
            }
        };
        let residency = provider.residency().expect("weight offload residency");
        assert!(
            residency.stable_va_paging_active(),
            "the governed no-pool VMM path must still install stable-VA weight paging"
        );
        let arena = provider
            .allocation_domain
            .memory
            .vmm()
            .expect("built-in VMM allocator");
        assert!(
            arena.physical_pool_stats().is_none(),
            "premise: this covers the no-pool governed VMM path"
        );

        let payload = vec![0x5Au8; 4096];
        let (lazy, host) = lazy_weight_bytes(&payload, 128);
        let before = provider.runtime().allocation_counts();
        let error = ExecutionProvider::page_lazy_weight(&provider, 1, &lazy, &host)
            .expect_err("page-in must fail closed until the mapped allowance is adopted");
        assert!(
            error.to_string().contains("mapped-byte allowance"),
            "the refusal must explain the missing governed allowance: {error}"
        );
        assert_eq!(
            provider.runtime().allocation_counts(),
            before,
            "a refused governed page-in must not silently fall back to alloc_raw"
        );
        assert_eq!(
            residency.stats().page_ins,
            0,
            "a pre-admission refusal must not mutate residency state"
        );
        assert_eq!(
            arena.committed_and_reserved().0,
            0,
            "a refused page-in must not commit any VMM bytes"
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn governed_provider_lazy_weight_paging_uses_vmm_without_raw_alloc_even_without_a_physical_pool()
     {
        let mut env = EnvVarGuard::acquire();
        env.set(
            crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
            "0",
        );

        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
        let provider_governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync> =
            governor.clone();
        let provider = match CudaExecutionProvider::initialized_with_offload_policy_and_governor(
            0,
            DeviceOffloadPolicy {
                enabled: true,
                device_budget_bytes: Some((2usize << 20) as u64),
                ..DeviceOffloadPolicy::default()
            },
            provider_governor,
        ) {
            Ok(provider) => provider,
            Err(error) => {
                eprintln!("skipping governed lazy-weight VMM test: CUDA EP unavailable ({error})");
                return;
            }
        };
        let residency = provider.residency().expect("weight offload residency");
        assert!(
            residency.stable_va_paging_active(),
            "the governed no-pool VMM path must still install stable-VA weight paging"
        );
        let arena = Arc::clone(
            provider
                .allocation_domain
                .memory
                .vmm()
                .expect("built-in VMM allocator"),
        );
        assert!(
            arena.physical_pool_stats().is_none(),
            "premise: this covers the no-pool governed VMM path"
        );
        provider
            .adopt_memory_governor(governor.as_ref(), Tier::Device, HolderId::new(915))
            .expect("adopt mapped weight allowance");

        let runtime = Arc::clone(provider.runtime());
        let before = runtime.allocation_counts();
        let payload = vec![0x41u8; 4096];
        let (lazy, host) = lazy_weight_bytes(&payload, 256);
        let paged = ExecutionProvider::page_lazy_weight(&provider, 7, &lazy, &host)
            .expect("page-in succeeds")
            .expect("offload enabled");
        assert_eq!(paged.len(), payload.len());
        assert_eq!(
            runtime.allocation_counts(),
            before,
            "governed VMM weight pages must not allocate through alloc_raw"
        );
        assert!(
            arena.committed_and_reserved().0 > 0,
            "the VMM allocator must own committed bytes for the paged weight"
        );
        let stats = residency.stats();
        assert_eq!(stats.page_ins, 1);
        assert_eq!(stats.evictions, 0);
        assert!(
            stats.mapped_physical_bytes > 0,
            "the governed path must account mapped bytes through the weight allowance"
        );

        let queue = Arc::clone(provider.release_queue());
        drop(paged);
        drop(provider);
        assert!(
            queue.wait_until_idle(Duration::from_secs(30)),
            "provider teardown must flush deferred VMM weight releases: {:?}",
            queue.stats()
        );
        assert_eq!(
            runtime.allocation_counts(),
            before,
            "teardown of a governed VMM weight page must not free through free_raw"
        );
        assert_eq!(
            arena.committed_and_reserved().0,
            0,
            "teardown must release the committed VMM bytes after the deferred queue drains"
        );
        assert_eq!(
            queue.stats().quarantined,
            0,
            "teardown must not retain ownership on the success path"
        );
    }

    #[derive(Debug)]
    struct WorkspaceTestPin;

    fn managed_host_workspace_with_funding(
        bytes: usize,
    ) -> (
        WorkspaceAllocation,
        onnx_runtime_memory_governor::ProcessMemoryManager,
        Arc<onnx_runtime_memory_governor::LedgerGovernor>,
    ) {
        use onnx_runtime_memory_api::{DeviceKey, HostAllocator, MemoryRole, Tier};
        use onnx_runtime_memory_governor::{
            AllocationPublication, AllocationRequest, LeaseLedger, LedgerGovernor, MemoryGovernor,
            ProcessMemoryManager,
        };

        let manager = ProcessMemoryManager::new().unwrap();
        let context = manager
            .register_provider_context(DeviceKey::HOST, "test context", Arc::new(WorkspaceTestPin))
            .unwrap();
        let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            4096,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "test authority",
                Arc::new(WorkspaceTestPin),
                governor.clone() as Arc<dyn MemoryGovernor + Send + Sync>,
            )
            .unwrap();
        let holder = manager
            .register_holder(&authority, "test workspace", None)
            .unwrap();
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "host allocator",
                Arc::new(HostAllocator),
            )
            .unwrap();
        let owner = manager
            .bind_registered(&mechanism)
            .unwrap()
            .allocate(
                AllocationRequest::managed(
                    bytes,
                    16,
                    Tier::Host,
                    MemoryRole::Workspace { step_scoped: true },
                    holder,
                    bytes as u64,
                ),
                AllocationPublication::exclusive(bytes as u64, bytes as u64, bytes as u64),
            )
            .unwrap();
        (
            WorkspaceAllocation::new(DeviceBuffer::from_managed_allocation(
                Box::new(owner),
                DeviceId::cpu(),
            )),
            manager,
            governor,
        )
    }

    fn managed_host_workspace(bytes: usize) -> WorkspaceAllocation {
        managed_host_workspace_with_funding(bytes).0
    }

    #[test]
    fn unsupported_nonretaining_retirement_preserves_host_fixture_funding_in_quarantine() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{ManagedAllocationState, MemoryGovernor};
        let (workspace, manager, books) = managed_host_workspace_with_funding(64);
        let buffer = workspace.into_buffer();
        let owner = buffer.into_bound_ownership().unwrap();
        let owner = require_supported_retirement(owner, false).unwrap();
        let BoundBufferOwnership::Managed(owner) = owner else {
            panic!("fixture lost actual managed owner");
        };
        assert!(owner.release_now().unwrap().is_complete());
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);

        let (mut workspace, manager, books) = managed_host_workspace_with_funding(64);
        workspace.buffer_mut().require_backing_release();
        let buffer = workspace.into_buffer();
        let required = buffer.requires_backing_release();
        let owner = buffer.into_bound_ownership().unwrap();
        let error = require_supported_retirement(owner, required).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("CUDA physical pool does not support ordered nonretaining retirement")
        );
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 64);
        let allocations = manager.snapshot().unwrap().allocations;
        assert_eq!(allocations.len(), 1);
        assert_eq!(allocations[0].state, ManagedAllocationState::Quarantined);
    }

    fn release_managed_workspace(workspace: WorkspaceAllocation) {
        let buffer = workspace.into_buffer();
        let BoundBufferOwnership::Managed(owner) = buffer.into_bound_ownership().unwrap() else {
            panic!("test workspace lost manager ownership");
        };
        assert!(owner.release_now().unwrap().is_complete());
    }

    #[derive(Debug)]
    struct TestReleaseFence(bool);

    impl onnx_runtime_cuda_memory::deferred_release::ReleaseFence for TestReleaseFence {
        fn is_complete(&self) -> bool {
            self.0
        }
    }

    #[derive(Debug)]
    struct SequencedFenceSource {
        recorded: std::sync::atomic::AtomicUsize,
    }

    impl onnx_runtime_cuda_memory::deferred_release::ReleaseFenceSource for SequencedFenceSource {
        fn record(
            &self,
        ) -> std::result::Result<
            Vec<Box<dyn onnx_runtime_cuda_memory::deferred_release::ReleaseFence>>,
            String,
        > {
            let index = self
                .recorded
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![Box::new(TestReleaseFence(index != 0))])
        }
    }

    #[derive(Debug)]
    struct UnrelatedRelease;

    impl DeferredReleaseAction for UnrelatedRelease {
        fn execute(self: Box<Self>) -> DeferredActionOutcome {
            DeferredActionOutcome::released(0)
        }

        fn label(&self) -> &'static str {
            "unrelated"
        }
    }

    #[derive(Debug, Default)]
    struct NativeReleaseProbe {
        calls: std::sync::atomic::AtomicUsize,
        completed: std::sync::atomic::AtomicUsize,
    }

    impl ReleaseObserver for NativeReleaseProbe {
        fn released(&self, outcome: &AllocationReleaseOutcome) {
            self.calls.fetch_add(1, Ordering::AcqRel);
            if outcome.is_complete() {
                self.completed.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    fn enqueue_managed_workspace_release(
        queue: &CudaDeferredReleaseQueue,
        workspace: WorkspaceAllocation,
    ) {
        enqueue_native_release(
            queue,
            workspace.into_buffer().into_bound_ownership().unwrap(),
            Arc::new(NativeReleaseProbe::default()),
        )
        .unwrap();
    }

    #[derive(Debug)]
    struct NativeReleaseFence(Arc<AtomicBool>);
    impl onnx_runtime_cuda_memory::deferred_release::ReleaseFence for NativeReleaseFence {
        fn is_complete(&self) -> bool {
            self.0.load(Ordering::Acquire)
        }
    }

    #[derive(Debug)]
    struct NativeReleaseFences {
        ready: [Arc<AtomicBool>; 2],
        refuse_recording: bool,
    }
    impl onnx_runtime_cuda_memory::deferred_release::ReleaseFenceSource for NativeReleaseFences {
        fn record(
            &self,
        ) -> std::result::Result<
            Vec<Box<dyn onnx_runtime_cuda_memory::deferred_release::ReleaseFence>>,
            String,
        > {
            if self.refuse_recording {
                return Err("test completion event unavailable".into());
            }
            Ok(self
                .ready
                .iter()
                .map(|ready| {
                    Box::new(NativeReleaseFence(ready.clone()))
                        as Box<dyn onnx_runtime_cuda_memory::deferred_release::ReleaseFence>
                })
                .collect())
        }
    }

    fn native_release_queue(
        refuse_recording: bool,
    ) -> (Arc<CudaDeferredReleaseQueue>, [Arc<AtomicBool>; 2]) {
        let ready = std::array::from_fn(|_| Arc::new(AtomicBool::new(false)));
        let queue = CudaDeferredReleaseQueue::manual(
            Box::new(NativeReleaseFences {
                ready: ready.clone(),
                refuse_recording,
            }),
            4,
        );
        (queue, ready)
    }

    /// Host backing with an explicit test-only Device identity. No CUDA call is
    /// made; the real manager, domain, graph owner and settlement core are used.
    #[derive(Debug)]
    struct HostArtifactAllocator;
    impl DeviceAllocator for HostArtifactAllocator {
        fn device(&self) -> onnx_runtime_memory_api::DeviceKey {
            onnx_runtime_memory_api::DeviceKey::device(0)
        }
        fn allocate(
            &self,
            bytes: usize,
            align: usize,
        ) -> std::result::Result<NonNull<u8>, onnx_runtime_memory_api::MemoryError> {
            onnx_runtime_memory_api::HostAllocator.allocate(bytes, align)
        }
        unsafe fn release(
            &self,
            ptr: NonNull<u8>,
            bytes: usize,
            align: usize,
        ) -> onnx_runtime_memory_api::AllocationReleaseOutcome {
            // SAFETY: this allocator delegates each exact live layout to HostAllocator.
            unsafe { onnx_runtime_memory_api::HostAllocator.release(ptr, bytes, align) }
        }
    }

    fn host_artifact_domain(queue: Arc<CudaDeferredReleaseQueue>) -> Arc<CudaAllocationDomain> {
        use onnx_runtime_memory_api::DeviceKey;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor};
        let key = DeviceKey::device(0);
        let manager = ProcessMemoryManager::new().unwrap();
        let context = manager
            .register_provider_context(key, "artifact test context", Arc::new(WorkspaceTestPin))
            .unwrap();
        let governor: Arc<dyn MemoryGovernor + Send + Sync> = Arc::new(LedgerGovernor::new(
            LeaseLedger::new_for_device(key, 4096, 0, 0),
        ));
        let authority = manager
            .register_authority(
                key,
                "artifact test authority",
                Arc::new(WorkspaceTestPin),
                Arc::clone(&governor),
            )
            .unwrap();
        let allocator: Arc<dyn DeviceAllocator> = Arc::new(HostArtifactAllocator);
        let binding = CudaExecutionProvider::bind_allocator(
            manager,
            context,
            authority,
            None,
            0,
            Arc::clone(&allocator),
        )
        .unwrap();
        Arc::new(CudaAllocationDomain::new(
            DeviceId::cuda(0),
            CudaMemory::Injected(allocator),
            binding,
            Some(governor),
            Arc::new(CudaMappedAttribution::default()),
            queue,
        ))
    }

    #[test]
    fn graph_artifact_pins_domain_and_settles_only_after_its_last_graph_pin_and_both_fences() {
        let (queue, ready) = native_release_queue(false);
        let domain = host_artifact_domain(Arc::clone(&queue));
        let buffer = domain
            .allocate_transaction(
                128,
                16,
                std::slice::from_ref(&(0..128)),
                MemoryRole::Weights,
                true,
            )
            .unwrap();
        let wait = buffer.managed_settlement_wait().unwrap();
        let manager = domain.memory_binding.manager.clone();
        let counters = domain.counter_handles();
        assert_eq!(
            counters.0.load(Ordering::Relaxed),
            1,
            "cold native admission must be visible"
        );
        let weak = Arc::downgrade(&domain);
        let artifact = Arc::new(crate::runtime::NativeDeviceAllocation::from_owned(
            buffer,
            Arc::clone(&domain),
            Weak::new(),
            128,
        ));
        let resource = crate::runtime::NativeDeviceAllocation::device_graph_resource(&artifact);
        let identity = resource.identity();
        for _ in 0..4 {
            assert_eq!(
                crate::runtime::NativeDeviceAllocation::device_graph_resource(&artifact).identity(),
                identity
            );
        }
        assert_eq!(
            counters.0.load(Ordering::Relaxed),
            1,
            "warm graph pins cannot admit storage"
        );
        drop(artifact);
        drop(domain);
        assert!(
            weak.upgrade().is_some(),
            "the graph retains the actual allocation domain"
        );
        assert_eq!(queue.stats().accepted, 0);
        drop(resource);
        assert!(
            weak.upgrade().is_none(),
            "the release queue must not retain the domain or runtime"
        );
        assert_eq!(wait.status(), AllocationSettlementStatus::Pending);
        assert_eq!(
            manager.snapshot().unwrap().allocations[0].charged_bytes,
            128
        );
        queue.poll();
        assert_eq!(counters.1.load(Ordering::Relaxed), 0);
        ready[0].store(true, Ordering::Release);
        queue.poll();
        assert_eq!(counters.1.load(Ordering::Relaxed), 0);
        ready[1].store(true, Ordering::Release);
        queue.poll();
        assert_eq!(wait.status(), AllocationSettlementStatus::Released);
        assert_eq!(
            counters.0.load(Ordering::Relaxed),
            1,
            "retired domain counters remain cumulative"
        );
        assert_eq!(counters.1.load(Ordering::Relaxed), 1);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
        queue.poll();
        assert_eq!(counters.1.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn native_capacity_refusal_preserves_the_manager_error_type_and_context() {
        let (queue, _) = native_release_queue(false);
        let domain = host_artifact_domain(queue);
        let error = domain
            .allocate_transaction(
                8192,
                16,
                std::slice::from_ref(&(0..8192)),
                MemoryRole::Weights,
                true,
            )
            .unwrap_err();
        let mut cause: &dyn std::error::Error = &error;
        loop {
            if let Some(transaction) = cause.downcast_ref::<AllocationTransactionError>() {
                assert!(matches!(transaction, AllocationTransactionError::Memory(_)));
                break;
            }
            cause = cause
                .source()
                .expect("native allocation must retain its typed transaction cause");
        }
        assert!(
            error.to_string().contains("allocation transaction"),
            "{error}"
        );
        assert_eq!(domain.ep_allocations.load(Ordering::Relaxed), 0);
        assert!(
            domain
                .memory_binding
                .manager
                .snapshot()
                .unwrap()
                .allocations
                .is_empty()
        );
    }

    #[test]
    fn native_explicit_quarantine_preserves_charge_without_enqueue_or_successful_free() {
        let (queue, _) = native_release_queue(false);
        let domain = host_artifact_domain(Arc::clone(&queue));
        let buffer = domain
            .allocate_transaction(
                128,
                16,
                std::slice::from_ref(&(0..128)),
                MemoryRole::Weights,
                true,
            )
            .unwrap();
        let wait = buffer.managed_settlement_wait().unwrap();
        let mut owner = crate::runtime::NativeDeviceAllocation::from_owned(
            buffer,
            Arc::clone(&domain),
            Weak::new(),
            128,
        );
        let outcome = owner
            .quarantine(onnx_runtime_memory_api::QuarantineReason::CompletionUnknown)
            .unwrap()
            .unwrap();
        assert_eq!(
            outcome.residual().unwrap().reason,
            onnx_runtime_memory_api::QuarantineReason::CompletionUnknown
        );
        assert!(matches!(
            wait.status(),
            AllocationSettlementStatus::Retained(_)
        ));
        assert_eq!(
            domain
                .memory_binding
                .manager
                .snapshot()
                .unwrap()
                .allocations[0]
                .charged_bytes,
            128
        );
        owner.release().unwrap();
        drop(owner);
        assert_eq!(domain.ep_frees.load(Ordering::Relaxed), 0);
        assert_eq!(queue.stats().accepted, 0);
    }

    #[test]
    fn graph_artifact_retirement_failure_retains_charge_and_never_retries_consumed_owner() {
        for fail_recording in [false, true] {
            let (queue, _) = native_release_queue(fail_recording);
            let domain = host_artifact_domain(Arc::clone(&queue));
            let buffer = domain
                .allocate_transaction(
                    128,
                    16,
                    std::slice::from_ref(&(0..128)),
                    MemoryRole::Weights,
                    true,
                )
                .unwrap();
            let wait = buffer.managed_settlement_wait().unwrap();
            if !fail_recording {
                queue.close();
            }
            let mut artifact = crate::runtime::NativeDeviceAllocation::from_owned(
                buffer,
                Arc::clone(&domain),
                Weak::new(),
                128,
            );
            let error = artifact
                .release()
                .expect_err("refused ownership must remain charged");
            assert!(error.to_string().contains("quarantined"), "{error}");
            assert!(matches!(
                wait.status(),
                AllocationSettlementStatus::Retained(_)
            ));
            assert_eq!(
                domain
                    .memory_binding
                    .manager
                    .snapshot()
                    .unwrap()
                    .allocations[0]
                    .charged_bytes,
                128
            );
            artifact.release().unwrap();
            drop(artifact);
            assert_eq!(domain.ep_frees.load(Ordering::Relaxed), 0);
            assert_eq!(queue.stats().accepted, 0);
        }
    }

    #[test]
    fn native_retirement_refunds_only_after_both_fences_and_observes_once() {
        let workspace = managed_host_workspace(128);
        let wait = workspace.managed_settlement_wait().unwrap();
        let (queue, ready) = native_release_queue(false);
        let probe = Arc::new(NativeReleaseProbe::default());
        enqueue_native_release(
            &queue,
            workspace.into_buffer().into_bound_ownership().unwrap(),
            probe.clone(),
        )
        .unwrap();
        assert_eq!(
            wait.wait(Duration::ZERO),
            AllocationSettlementStatus::Pending
        );
        assert_eq!(wait.charged_bytes(), 128);
        assert_eq!(queue.poll(), 0);
        ready[0].store(true, Ordering::Release);
        assert_eq!(queue.poll(), 0);
        assert_eq!(wait.charged_bytes(), 128);
        assert_eq!(probe.calls.load(Ordering::Acquire), 0);
        ready[1].store(true, Ordering::Release);
        assert_eq!(queue.poll(), 1);
        assert_eq!(
            wait.wait(Duration::ZERO),
            AllocationSettlementStatus::Released
        );
        assert_eq!(wait.charged_bytes(), 0);
        assert_eq!(probe.calls.load(Ordering::Acquire), 1);
        assert_eq!(probe.completed.load(Ordering::Acquire), 1);
        assert_eq!(queue.poll(), 0);
        assert_eq!(probe.calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn native_retirement_refusal_keeps_exact_owner_charged_without_success_observer() {
        for refuse_recording in [false, true] {
            let workspace = managed_host_workspace(128);
            let wait = workspace.managed_settlement_wait().unwrap();
            let (queue, _) = native_release_queue(refuse_recording);
            if !refuse_recording {
                queue.close();
            }
            let probe = Arc::new(NativeReleaseProbe::default());
            let error = enqueue_native_release(
                &queue,
                workspace.into_buffer().into_bound_ownership().unwrap(),
                probe.clone(),
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("quarantined")
                    && error.to_string().contains("do not retry"),
                "{error}"
            );
            assert!(matches!(
                wait.wait(Duration::ZERO),
                AllocationSettlementStatus::Retained(_)
            ));
            assert_eq!(wait.charged_bytes(), 128);
            assert_eq!(queue.pending(), 0);
            assert_eq!(queue.poll(), 0);
            assert_eq!(probe.calls.load(Ordering::Acquire), 0);
            assert_eq!(wait.charged_bytes(), 128);
        }
    }

    #[test]
    fn native_retirement_outstanding_view_keeps_typed_failure_and_does_not_enqueue() {
        let workspace = managed_host_workspace(128);
        let wait = workspace.managed_settlement_wait().unwrap();
        let pin = workspace.device_graph_resource().unwrap().unwrap();
        let (queue, _) = native_release_queue(false);
        let probe = Arc::new(NativeReleaseProbe::default());
        let error = enqueue_native_release(
            &queue,
            workspace.into_buffer().into_bound_ownership().unwrap(),
            probe.clone(),
        )
        .unwrap_err();
        let EpError::Backend { source, .. } = &error else {
            panic!("prepare failure must preserve a typed source: {error}");
        };
        assert!(matches!(
            source.downcast_ref::<AllocationTransactionError>().unwrap(),
            AllocationTransactionError::Binding(BindingError::OutstandingViews { .. })
        ));
        assert_eq!(queue.stats().accepted, 0);
        assert_eq!(probe.calls.load(Ordering::Acquire), 0);
        assert!(matches!(
            wait.wait(Duration::ZERO),
            AllocationSettlementStatus::Retained(_)
        ));
        drop(pin);
        assert_eq!(queue.poll(), 0);
        assert_eq!(
            wait.charged_bytes(),
            128,
            "dropping the final view cannot retry a consumed owner"
        );
    }

    #[test]
    fn native_retirement_binding_owner_uses_the_same_queue_without_managed_settlement() {
        use onnx_runtime_memory_api::{BindingRegistry, DeviceKey, HostAllocator};
        let registry = BindingRegistry::new().unwrap();
        let context = registry
            .register_provider_context(DeviceKey::HOST, Arc::new(WorkspaceTestPin))
            .unwrap();
        let authority = registry
            .register_authority(DeviceKey::HOST, Arc::new(WorkspaceTestPin))
            .unwrap();
        registry
            .register_allocator(context, authority, Arc::new(HostAllocator))
            .unwrap();
        let owner = registry
            .bind(DeviceKey::HOST)
            .unwrap()
            .allocate_owning(128, 16)
            .unwrap();
        let (queue, ready) = native_release_queue(false);
        let probe = Arc::new(NativeReleaseProbe::default());
        enqueue_native_release(
            &queue,
            BoundBufferOwnership::Binding(Box::new(owner)),
            probe.clone(),
        )
        .unwrap();
        assert_eq!(queue.poll(), 0);
        for ready in &ready {
            ready.store(true, Ordering::Release);
        }
        assert_eq!(queue.poll(), 1);
        assert_eq!(probe.calls.load(Ordering::Acquire), 1);
        assert_eq!(probe.completed.load(Ordering::Acquire), 1);
        assert_eq!(queue.poll(), 0);
    }

    #[test]
    fn workspace_barrier_ignores_unrelated_pending_queue_entries() {
        let queue = CudaDeferredReleaseQueue::manual(
            Box::new(SequencedFenceSource {
                recorded: std::sync::atomic::AtomicUsize::new(0),
            }),
            4,
        );
        queue.enqueue(UnrelatedRelease).unwrap();

        let barrier = WorkspaceReleaseBarrier::default();
        let workspace = managed_host_workspace(128);
        assert!(barrier.capture(&workspace));
        enqueue_managed_workspace_release(&queue, workspace);
        assert_eq!(queue.pending(), 2);
        assert_eq!(queue.poll(), 1, "only the workspace release is ready");

        CudaExecutionProvider::wait_for_workspace_release_barrier(
            &barrier,
            std::time::Duration::from_millis(10),
        )
        .unwrap();
        assert_eq!(
            queue.pending(),
            1,
            "the same queue still holds the unrelated deferred release"
        );
    }

    #[test]
    fn workspace_barrier_timeout_is_retryable_after_specific_settlement() {
        let barrier = WorkspaceReleaseBarrier::default();
        let workspace = managed_host_workspace(128);
        assert!(barrier.capture(&workspace));

        assert!(
            CudaExecutionProvider::wait_for_workspace_release_barrier(
                &barrier,
                std::time::Duration::ZERO,
            )
            .is_err()
        );
        release_managed_workspace(workspace);
        CudaExecutionProvider::wait_for_workspace_release_barrier(
            &barrier,
            std::time::Duration::from_millis(10),
        )
        .expect("a later admission retries the same allocation-specific settlement");

        let later = managed_host_workspace(128);
        assert!(barrier.capture(&later));
        release_managed_workspace(later);
        CudaExecutionProvider::wait_for_workspace_release_barrier(
            &barrier,
            std::time::Duration::from_millis(10),
        )
        .expect("a transient timeout must not permanently disable later workspaces");
    }

    #[test]
    fn workspace_barrier_keeps_every_concurrent_release_identity() {
        let barrier = WorkspaceReleaseBarrier::default();
        let first = managed_host_workspace(128);
        let second = managed_host_workspace(128);
        assert!(barrier.capture(&first));
        assert!(barrier.capture(&second));

        release_managed_workspace(second);
        assert_eq!(
            barrier.wait(std::time::Duration::ZERO),
            Some(AllocationSettlementStatus::Pending),
            "one released workspace must not erase another pending identity"
        );
        release_managed_workspace(first);
        assert_eq!(
            barrier.wait(std::time::Duration::from_millis(10)),
            Some(AllocationSettlementStatus::Released)
        );
    }

    #[test]
    #[should_panic(expected = "refusing to commit a buffer from device")]
    fn eager_batched_commit_still_rejects_a_foreign_device_buffer() {
        let foreign = unsafe {
            DeviceBuffer::from_raw_parts(
                std::ptr::NonNull::<u8>::dangling().as_ptr().cast(),
                DeviceId::cuda(1),
                64,
                16,
            )
        };
        assert_commit_buffer_devices(DeviceId::cuda(0), &[(&foreign, 0, 16)]);
    }

    #[test]
    fn dynamic_lending_is_on_by_default_with_behavior_safe_opt_outs() {
        assert!(dynamic_lending_enabled_for(None));
        assert!(dynamic_lending_enabled_for(Some("1")));
        assert!(dynamic_lending_enabled_for(Some("true")));
        for disabled in ["0", " false ", "NO", "Off"] {
            assert!(!dynamic_lending_enabled_for(Some(disabled)));
        }
    }

    #[test]
    fn workspace_lifetimes_share_one_physical_mapping_zone() {
        let step_content = onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true };
        let persistent_content =
            onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false };
        assert_ne!(
            step_content, persistent_content,
            "content accounting keeps lifetime categories distinct"
        );
        let step = mapped_attribution_role(step_content);
        let persistent = mapped_attribution_role(persistent_content);
        assert_eq!(step, persistent);
        assert_eq!(
            step,
            mapped_attribution_role(onnx_runtime_memory_api::MemoryRole::KvCache),
            "the current provider's KV and workspace suballocate one arena"
        );
    }

    /// Only an explicit managed no-spill policy selects the governed lending
    /// strategy; everything else gets the plain arena.
    ///
    /// This predicate used to decide whether VMM was used at all. It no longer
    /// does -- the arena is unconditional since Phase 7 -- so what is asserted
    /// here is narrower than the name it used to carry: it picks the retained
    /// pool configuration, not the mechanism.
    #[test]
    fn only_explicit_managed_policy_selects_the_governed_lending_strategy() {
        let compatibility = DeviceOffloadPolicy {
            enabled: true,
            ..DeviceOffloadPolicy::default()
        };
        assert!(!auto_dynamic_lending_for(true, &compatibility, true));
        let managed = DeviceOffloadPolicy {
            managed_no_spill: true,
            ..compatibility
        };
        assert!(auto_dynamic_lending_for(true, &managed, true));
        assert!(!auto_dynamic_lending_for(true, &managed, false));
        assert!(!auto_dynamic_lending_for(false, &managed, true));
    }

    /// The built-in mechanism failing is fatal, and the diagnostic has to be
    /// usable by the person holding the machine it failed on.
    ///
    /// Before Phase 7 this was only fatal under a managed no-spill limit; every
    /// other path logged a warning and silently ran on an eager `cuMemAlloc`
    /// allocator whose allocations were never charged to the ledger. There is
    /// no longer a second mechanism to degrade to, so "unsupported" has to be
    /// said out loud, at the point it is discovered.
    #[test]
    fn built_in_vmm_failure_is_fatal_and_names_the_support_boundary() {
        let error = vmm_unavailable(3, None, "cuMemAddressReserve: CUDA_ERROR_NOT_SUPPORTED");
        let message = error.to_string();
        assert!(
            message.contains("CUDA device 3"),
            "the diagnostic must name the device it failed on: {message}"
        );
        assert!(
            message.contains("cuMemAddressReserve: CUDA_ERROR_NOT_SUPPORTED"),
            "the diagnostic must carry what the driver actually said: {message}"
        );
        assert!(
            message.contains("only built-in device memory mechanism"),
            "the diagnostic must say there is nothing to fall back to: {message}"
        );
        assert!(
            message.contains("Support boundary:")
                && message.contains("cuMemCreate")
                && message.contains("cuMemMap")
                && message.contains("cuMemSetAccess")
                && message.contains("granularity"),
            "the diagnostic must state the documented capability boundary: {message}"
        );
        assert!(
            message.contains("CudaProviderConfig::memory"),
            "the diagnostic must point at the supported way to run without the built-in \
             mechanism: {message}"
        );
    }

    /// A requested managed no-spill limit is still named, because that caller
    /// asked for a guarantee the arena is the only way to keep.
    #[test]
    fn a_requested_managed_limit_is_named_in_the_unavailability_diagnostic() {
        let without = vmm_unavailable(0, None, "driver refused").to_string();
        assert!(
            !without.contains("6442450944"),
            "no limit was requested, so none may be invented: {without}"
        );
        let with = vmm_unavailable(0, Some(6 << 30), "driver refused").to_string();
        assert!(
            with.contains("6442450944 bytes"),
            "the requested VRAM limit must appear in the diagnostic: {with}"
        );
        assert!(
            with.contains("managed no-spill"),
            "the diagnostic must say which promise the limit belongs to: {with}"
        );
    }

    #[test]
    fn construction_refuses_foreign_allocator_before_loading_cuda() {
        let error = CudaExecutionProvider::from_config(
            0,
            CudaProviderConfig {
                memory: Some(Arc::new(onnx_runtime_memory_api::HostAllocator)),
                ..Default::default()
            },
        )
        .expect_err("host memory must fail before attempting CUDA initialization");
        assert!(error.to_string().contains("serves Host"), "{error}");
        assert!(error.to_string().contains("CUDA device 0"), "{error}");
    }

    /// Criterion 4, on the axes that do not need a GPU. An injected mechanism
    /// is either selected authoritatively or refused *before* anything is
    /// allocated through it — never accepted and then ignored.
    #[test]
    fn injection_is_refused_for_a_device_this_provider_does_not_serve() {
        let host = onnx_runtime_memory_api::HostAllocator.device();
        assert_ne!(
            host,
            onnx_runtime_memory_api::DeviceKey::device(0),
            "premise: the host allocator must not claim to serve CUDA device 0"
        );
        let refused = reject_foreign_device(0, host).expect("host memory is not CUDA device 0");
        let message = refused.to_string();
        assert!(
            message.contains("CUDA device 0"),
            "the refusal must name the device that was expected: {message}"
        );
        assert!(
            reject_foreign_device(0, onnx_runtime_memory_api::DeviceKey::device(1)).is_some(),
            "another CUDA device's allocator is refused too, not just host memory"
        );
        assert!(
            reject_foreign_device(0, onnx_runtime_memory_api::DeviceKey::device(0)).is_none(),
            "the matching device must be accepted, or injection is refused for everyone and \
             criterion 4 is met vacuously"
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn public_constructor_installs_configured_physical_pool() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};

        let mut env = EnvVarGuard::acquire();
        env.set(
            crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
            &(64usize << 20).to_string(),
        );
        let provider = CudaExecutionProvider::new(0).expect("public CUDA provider");
        assert!(
            provider
                .allocation_domain
                .memory
                .vmm()
                .is_some_and(|arena| arena.physical_pool_stats().is_some()),
            "public constructor must use the configured physical pool"
        );
        let stats = provider
            .allocation_domain
            .memory
            .vmm()
            .and_then(|arena| arena.physical_pool_stats())
            .expect("pool stats");

        let runtime = provider.runtime().clone();
        let write_after_delay = runtime
            .nvrtc_function(
                "cuda_ep_pool_reuse_sync_test",
                r#"
extern "C" __global__ void write_after_delay(unsigned int* out, long long spin) {
    long long start = clock64();
    while (clock64() - start < spin) { }
    *out = 0x736u;
}
"#,
                "write_after_delay",
            )
            .expect("compile delayed writer");
        let first = provider.allocate(4, 256).expect("first allocation");
        let first_ptr = cuptr(first.as_ptr());
        let spin = 8_000_000_i64;
        let mut launch = runtime.stream().launch_builder(&write_after_delay);
        launch.arg(&first_ptr).arg(&spin);
        unsafe {
            launch
                .launch(LaunchConfig::for_num_elems(1))
                .expect("enqueue delayed write")
        };

        provider
            .deallocate(first)
            .expect("the pooled return is ordered behind the delayed writer");
        // `deallocate` enqueues; it does not free. The physical handle only
        // returns to the pool once the queue's completion events on both
        // streams have fired, which is also what makes the delayed kernel's
        // write below observable through the reused mapping. Reading
        // `pool_hits` -- or allocating again and expecting a hit -- before the
        // queue settles reads the pool one step too early.
        assert!(
            provider
                .release_queue()
                .wait_until_idle(std::time::Duration::from_secs(30)),
            "the deferred release queue must drain before the pool can hand the handle back: {:?}",
            provider.deferred_release_stats()
        );
        let second = provider.allocate(4, 256).expect("reused allocation");
        assert_eq!(
            stats.snapshot().pool_hits,
            1,
            "the drained release must have returned its handle to the pool"
        );
        let mut value = [0_u8; 4];
        unsafe { runtime.dtoh(&mut value, cuptr(second.as_ptr())) }.expect("read reused mapping");
        assert_eq!(u32::from_ne_bytes(value), 0x736);
        provider.deallocate(second).expect("final deallocation");
    }

    /// #956: the standalone (plugin, no-governor) VMM path serves repeated
    /// same-size scratch requests from a retained physical-handle pool, so the
    /// arena's physical allocation call (`cuMemCreate`, the analog of the
    /// `cuMemAlloc` the default path makes per dispatch) does **not** scale with
    /// the number of allocate/free cycles.
    ///
    /// This constructs the *exact* arena the plugin path builds — `new_default`
    /// takes the `None` governor branch of the constructor, which calls
    /// `standalone_with_reservation_queue` with the provider's deferred release
    /// queue and `DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES` — directly, so the
    /// measurement establishes its condition instead of depending on a
    /// process-global env var (measurement-discipline #906).
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn standalone_vmm_scratch_reuse_pools_committed_memory_and_does_not_scale_cumemcreate() {
        use onnx_runtime_memory_api::DeviceAllocator;

        let Ok(provider) = CudaExecutionProvider::new(0) else {
            eprintln!(
                "SKIPPED (no CUDA runtime): the #956 scratch-reuse proof did NOT run. A skip that \
                 reads like a pass is exactly how a knob that never engaged produces a headline."
            );
            panic!("CUDA test path did not run; report as a failed GPU test, not a pass");
        };
        let runtime = provider.runtime().clone();
        // The production standalone path: reservation teardown is owned by the
        // provider's deferred queue, so no reservation `Drop` under this arena
        // synchronizes a stream.
        let reservation_queue: Arc<dyn crate::virtual_memory::DeferredReservationQueue> =
            Arc::clone(provider.release_queue())
                as Arc<dyn crate::virtual_memory::DeferredReservationQueue>;
        let arena = crate::vmm_allocator::CudaVmmAllocator::standalone_with_reservation_queue(
            runtime.cuda_context(),
            onnx_runtime_memory_api::DeviceKey::device(0),
            0,
            64 << 30,
            onnx_runtime_memory_governor::HolderId::new(64),
            onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false },
            reservation_queue,
            Some(DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES),
        )
        .expect("standalone pooled arena");

        let stats = arena
            .physical_pool_stats()
            .expect("#956: the default installs a retained physical-handle pool");

        // A representative decode-scratch size. One 2 MiB granule backs it.
        const SCRATCH_BYTES: usize = 512 * 1024;
        // Written-and-verified header proving reused committed memory returns
        // exactly the bytes written this cycle — the numerics property a pooled
        // reuse could break (stale contents surviving a free/reuse). `n` tags
        // the cycle so a stale read from a previous cycle would mismatch.
        let cycle = |arena: &crate::vmm_allocator::CudaVmmAllocator, n: usize| {
            let ptr = arena.allocate(SCRATCH_BYTES, 256).expect("scratch alloc");
            let tag = ((n % 251) + 1) as u8;
            let header = vec![tag; 256];
            // SAFETY: `ptr` is this arena's live SCRATCH_BYTES allocation; the
            // 256-byte header is within it, and the copies are ordered by the
            // synchronous htod/dtoh.
            unsafe {
                runtime
                    .htod(&header, cuptr(ptr.as_ptr().cast::<std::ffi::c_void>()))
                    .expect("write scratch header");
                let mut read_back = vec![0u8; 256];
                runtime
                    .dtoh(
                        &mut read_back,
                        cuptr(ptr.as_ptr().cast::<std::ffi::c_void>()),
                    )
                    .expect("read scratch header");
                assert_eq!(
                    read_back, header,
                    "reused committed memory must return exactly what was written this cycle"
                );
            }
            // SAFETY: `ptr` is this arena's live SCRATCH_BYTES/256 allocation,
            // freed exactly once here.
            unsafe { assert!((arena.release(ptr, SCRATCH_BYTES, 256)).is_complete()) };
        };

        // Warm up: the first cycle creates and maps the granule, then retains
        // it in the pool on free.
        cycle(&arena, 0);
        let warm = stats.snapshot();

        for n in 0..16 {
            cycle(&arena, n + 1);
        }
        let after16 = stats.snapshot();
        for n in 0..64 {
            cycle(&arena, n + 100);
        }
        let after64 = stats.snapshot();

        eprintln!(
            "#956 standalone scratch reuse: warm(creates={} hits={} owned={}B) \
             +16cyc(creates={} hits={} owned={}B) +64cyc(creates={} hits={} owned={}B)",
            warm.creates,
            warm.pool_hits,
            warm.total_owned_bytes,
            after16.creates,
            after16.pool_hits,
            after16.total_owned_bytes,
            after64.creates,
            after64.pool_hits,
            after64.total_owned_bytes,
        );

        // The arena's physical allocation call does not scale with steps: after
        // warmup no further `cuMemCreate` happens, at 16 or at 64 cycles.
        assert_eq!(
            after16.creates, warm.creates,
            "no new cuMemCreate across 16 reuse cycles"
        );
        assert_eq!(
            after64.creates, warm.creates,
            "no new cuMemCreate across 64 reuse cycles"
        );
        // Measured, not inferred: the pool actually served each request, so its
        // hit count grew one-for-one with the cycle count.
        assert!(
            after16.pool_hits >= warm.pool_hits + 16,
            "16 reuse cycles must be served from the retained pool (measured hits, not an absent \
             symptom): {} -> {}",
            warm.pool_hits,
            after16.pool_hits
        );
        assert!(
            after64.pool_hits >= after16.pool_hits + 64,
            "64 further reuse cycles must be served from the retained pool: {} -> {}",
            after16.pool_hits,
            after64.pool_hits
        );
        // No leak: retained physical bytes are identical at 16 and 64 cycles.
        assert_eq!(
            after64.total_owned_bytes, after16.total_owned_bytes,
            "committed physical bytes must be bounded across steps"
        );
        assert_eq!(
            after64.releases, warm.releases,
            "retained handles are reused, not released per cycle"
        );
    }

    /// Criterion 1 and 8, on the plugin construction path: the provider built
    /// exactly as the CUDA plugin builds it (`CudaExecutionProvider::new_for_ort_plugin`)
    /// routes every device allocation — including the ORT scratch
    /// the plugin projects through `allocate`/`deallocate` — through the pooled
    /// VMM arena.
    ///
    /// No environment variable is set here, and that is the point. Before
    /// Phase 7 this test had to opt in with the now-deleted
    /// `ONNX_GENAI_CUDA_VMM=1` flag or it would have measured the eager
    /// `cuMemAlloc` path instead (#956).
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn plugin_construction_path_routes_device_memory_through_pooled_vmm_arena() {
        let provider = CudaExecutionProvider::new_for_ort_plugin()
            .expect("plugin-path CUDA provider under VMM arena");
        assert!(
            provider.commits_on_demand(),
            "the VMM arena, not the cuMemAlloc path, must serve allocations on the plugin path"
        );
        let stats = provider
            .allocation_domain
            .memory
            .vmm()
            .and_then(|arena| arena.physical_pool_stats())
            .expect(
                "#956: the standalone plugin path installs a retained physical-handle pool by \
                 default",
            );

        // The arena actually serves a real EP allocation (creates or reuses a
        // pooled granule) — not merely installed.
        let before = stats.snapshot();
        let buffer = provider
            .allocate(512 * 1024, 256)
            .expect("device allocation via the arena");
        provider.deallocate(buffer).expect("free via the arena");
        let after = stats.snapshot();
        assert!(
            (after.creates + after.pool_hits) > (before.creates + before.pool_hits),
            "the arena must have served the EP allocation (creates {}->{}, hits {}->{})",
            before.creates,
            after.creates,
            before.pool_hits,
            after.pool_hits
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn governed_plugin_allocator_charges_before_committing_device_backing() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};

        let ledger = LeaseLedger::new(0, 0, 0);
        let provider = CudaExecutionProvider::new_for_governed_plugin(
            0,
            Arc::new(LedgerGovernor::new(ledger.clone())),
        )
        .expect("governed CUDA plugin provider");
        assert_eq!(provider.runtime().allocation_counts().allocations, 0);
        assert!(provider.runtime().check_capture_error().is_err());
        assert!(provider.allocate(512 * 1024, 256).is_err());
        assert_eq!(ledger.used(Tier::Device), 0);
        ledger.set_limit(Tier::Device, 64 << 20);
        let buffer = provider
            .allocate(512 * 1024, 256)
            .expect("funded device allocation through the plugin adapter entry point");
        assert!(ledger.used(Tier::Device) >= 512 * 1024);
        provider.deallocate(buffer).unwrap();
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn general_deallocation_refunds_the_canonical_arena_zone() {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

        let governor_impl = Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
        let zone_role = mapped_attribution_role(onnx_runtime_memory_api::MemoryRole::Workspace {
            step_scoped: true,
        });
        let zone_allowance = governor_impl
            .reserve_mapped_allowance(Tier::Device, 4 << 20, zone_role, HolderId::new(736))
            .expect("canonical arena allowance");
        let governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync> =
            governor_impl;
        let provider = CudaExecutionProvider::new_with_offload_policy_and_governor(
            0,
            DeviceOffloadPolicy {
                managed_no_spill: true,
                managed_limit_bytes: Some(8 << 30),
                ..DeviceOffloadPolicy::default()
            },
            governor,
        )
        .expect("governed VMM provider");
        provider
            .allocation_domain
            .attribution
            .requesters
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(zone_role, zone_allowance);

        // Deallocation is now deferred behind both stream tails, so the refund
        // arrives when the queue executes the release rather than when
        // `deallocate` returns. Every assertion below therefore *observes* the
        // queue instead of reading the legacy byte count, which is truthfully
        // zero: nothing is unmapped at the moment `deallocate` returns.
        let drain = || {
            assert!(
                provider
                    .release_queue()
                    .wait_until_idle(std::time::Duration::from_secs(30)),
                "the deferred release queue must drain: {:?}",
                provider.deferred_release_stats()
            );
        };

        let allocate_pair = || {
            let bytes = provider
                .mapped_bytes_for_allocation(4096, 256)
                .expect("workspace mapped size");
            let grant = provider
                .prepare_mapped_growth(
                    bytes,
                    onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true },
                )
                .expect("prepare workspace growth")
                .expect("governed grant");
            let governed = provider
                .allocate_with_mapped_growth(4096, 256, grant)
                .expect("governed workspace");
            let ordinary = provider.allocate(4096, 256).expect("ordinary neighbor");
            let requester = provider
                .allocation_domain
                .attribution
                .allowance(zone_role)
                .expect("canonical arena allowance");
            assert!(requester.mapped_bytes() > 0);
            (governed, ordinary, requester)
        };

        let (governed, ordinary, requester) = allocate_pair();
        let mapped = requester.mapped_bytes();
        assert_eq!(
            provider.deallocate_with_unmapped(governed).unwrap(),
            0,
            "nothing is unmapped before the deferred release runs"
        );
        drain();
        assert_eq!(
            requester.mapped_bytes(),
            mapped,
            "the ordinary neighbor still holds the shared granule"
        );
        assert_eq!(provider.deallocate_with_unmapped(ordinary).unwrap(), 0);
        drain();
        assert_eq!(requester.mapped_bytes(), 0);
        provider.release_mapped_growth(
            mapped,
            onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: true },
        );
        assert_eq!(
            requester.mapped_bytes(),
            0,
            "specialized cleanup cannot double-refund the provider-owned zone"
        );

        let (governed, ordinary, requester) = allocate_pair();
        let mapped = requester.mapped_bytes();
        provider.deallocate(ordinary).expect("ordinary cleanup");
        drain();
        assert_eq!(requester.mapped_bytes(), mapped);
        provider.deallocate(governed).expect("governed cleanup");
        drain();
        assert_eq!(requester.mapped_bytes(), 0);

        // Once the arena zone exists, ordinary-only allocation is admitted,
        // charged, and refunded by the same provider-owned path.
        for _ in 0..3 {
            let ordinary = provider.allocate(4096, 256).expect("ordinary allocation");
            assert!(requester.mapped_bytes() > 0);
            provider.deallocate(ordinary).expect("ordinary cleanup");
            drain();
            assert_eq!(requester.mapped_bytes(), 0);
        }

        let granule = provider
            .mapped_bytes_for_allocation(4096, 256)
            .expect("allocation granule");
        for _ in 0..3 {
            let buffer = provider
                .allocate((granule * 2) as usize, 256)
                .expect("two-granule ordinary allocation");
            assert_eq!(requester.mapped_bytes(), granule * 2);
            // Explicit partial decommit still completes synchronously: it waits
            // on freshly recorded compute/copy completion events, not on the
            // device, and refunds exactly what it unmapped.
            assert_eq!(
                provider
                    .decommit_allocation_range(&buffer, granule as usize, granule as usize,)
                    .expect("partial decommit"),
                granule
            );
            assert_eq!(requester.mapped_bytes(), granule);
            assert_eq!(provider.deallocate_with_unmapped(buffer).unwrap(), 0);
            drain();
            assert_eq!(requester.mapped_bytes(), 0);
        }

        let (governed, ordinary, requester) = allocate_pair();
        let mapped = requester.mapped_bytes();
        assert_eq!(
            provider
                .decommit_allocation_range(&governed, 0, 4096)
                .expect("shared-range decommit"),
            0,
            "the ordinary neighbor retains the shared granule"
        );
        assert_eq!(requester.mapped_bytes(), mapped);
        provider.deallocate(ordinary).expect("ordinary cleanup");
        drain();
        assert_eq!(requester.mapped_bytes(), 0);
        provider.deallocate(governed).expect("governed cleanup");
        drain();
        let stats = provider.deferred_release_stats();
        assert_eq!(stats.pending, 0);
        assert_eq!(
            stats.quarantined, 0,
            "no release may end in retained ownership here: {stats:?}"
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn provider_drop_defers_handle_release_until_in_flight_work_completes() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};

        let mut env = EnvVarGuard::acquire();
        env.set(
            crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
            &(64usize << 20).to_string(),
        );
        let governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync> =
            Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
        let first = CudaExecutionProvider::new_with_offload_policy_and_governor(
            0,
            DeviceOffloadPolicy::default(),
            Arc::clone(&governor),
        )
        .expect("first provider");
        let runtime = first.runtime().clone();
        let stats = first
            .allocation_domain
            .memory
            .vmm()
            .and_then(|arena| arena.physical_pool_stats())
            .expect("pool stats");
        let write_after_delay = runtime
            .nvrtc_function(
                "cuda_ep_pool_drop_sync_test",
                r#"
extern "C" __global__ void write_after_delay(unsigned int* out, long long spin) {
    long long start = clock64();
    while (clock64() - start < spin) { }
    *out = 0x736u;
}
"#,
                "write_after_delay",
            )
            .expect("compile delayed writer");
        // The queue outlives the provider, which is the whole point: it holds
        // the request, the allocator, and the CUDA context until the release is
        // ordered after the kernel below.
        let queue = Arc::clone(first.release_queue());
        let allocation = first.allocate(4, 256).expect("first allocation");
        let pointer = cuptr(allocation.as_ptr());
        let spin = 8_000_000_i64;
        let mut launch = runtime.stream().launch_builder(&write_after_delay);
        launch.arg(&pointer).arg(&spin);
        unsafe {
            launch
                .launch(LaunchConfig::for_num_elems(1))
                .expect("enqueue delayed write")
        };
        first
            .deallocate(allocation)
            .expect("the free is accepted while the kernel runs");
        // Teardown no longer drains the streams. The handle must not be reusable
        // yet, because the kernel writing through it has not finished.
        drop(first);
        assert_eq!(
            stats.snapshot().pool_hits,
            0,
            "no handle may be reused before the release is ordered after the kernel"
        );
        assert!(
            queue.wait_until_idle(std::time::Duration::from_secs(60)),
            "the deferred release completes once the kernel does: {:?}",
            queue.stats()
        );
        let after_teardown = stats.snapshot();
        assert_eq!(after_teardown.releases, 1);
        assert_eq!(after_teardown.pool_hits, 0);
        assert_eq!(after_teardown.total_owned_bytes, 0);

        let second = CudaExecutionProvider::new_with_offload_policy_and_governor(
            0,
            DeviceOffloadPolicy::default(),
            governor,
        )
        .expect("second provider");
        let later = second.allocate(4, 256).expect("later allocation");
        assert_eq!(
            stats.snapshot().pool_hits,
            0,
            "the old handle was released after the kernel, never reused early"
        );
        second.deallocate(later).expect("final deallocation");
        assert!(
            second
                .release_queue()
                .wait_until_idle(std::time::Duration::from_secs(60)),
            "the second provider's release completes: {:?}",
            second.deferred_release_stats()
        );
    }

    // A device ordinal that cannot exist must be reported unavailable. This
    // pins one specific regression: an `is_available` that answers without
    // probing at all, such as a stub returning `true`. Verified by
    // falsification — replacing the body with `true` fails this test.
    //
    // Be precise about what this does NOT pin. It distinguishes "accepts every
    // ordinal" from "rejects some ordinal", which is strictly weaker than the
    // doc comment's claim that availability is probed against the driver,
    // libraries, device and thread binding. A hardcoded ceiling such as
    // `ordinal < 64` passes this test while still reporting `CUDA:0` usable on
    // a machine with no GPU. Closing that would mean asserting the positive
    // half (`is_available(0) == true`), which constructs a full provider —
    // deliberately avoided here, because that construction is what made the
    // previous version of this test flaky. The positive half is covered instead
    // by the several hundred tests in this crate that build a real provider and
    // fail loudly if construction stops working.
    //
    // This replaces an assertion that `is_available(0)` equalled
    // `initialized(0).is_ok()`. Since `is_available` is defined as exactly that
    // expression, the two sides could disagree only under a refactor that made
    // it diverge from `initialized` — memoizing in a `OnceLock`, say, while
    // `initialized` kept probing. Within a single run on a working GPU both
    // sides simply returned `true`, so it caught nothing in practice while
    // building two complete providers back to back. Each reserves a 64 GiB
    // virtual address range for the VMM arena, so on a small card the first
    // provider's deferred release had not always finished before the second
    // reserved, and the test failed intermittently.
    #[test]
    fn availability_rejects_a_device_that_cannot_exist() {
        const IMPOSSIBLE_ORDINAL: u32 = u32::MAX;
        assert!(
            !CudaExecutionProvider::is_available(IMPOSSIBLE_ORDINAL),
            "is_available accepted CUDA:{IMPOSSIBLE_ORDINAL}, so it is not probing the device at all"
        );
    }

    // Phase-4 overlap through the public `ExecutionProvider` surface: a host→
    // device `copy_async` returns an awaitable `Fence`, and `wait_fence` orders
    // the compute stream after the transfer. The async copy is delayed behind a
    // spin kernel on the transfer stream, so a consumer launched on the compute
    // stream reads the correct payload only because `wait_fence` established the
    // cross-stream dependency — an already-signalled placeholder fence would let
    // it race ahead and read the pre-transfer poison.
    #[test]
    fn copy_async_fence_orders_h2d_prefetch_through_ep_api() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        use std::ffi::c_void;

        const MODULE: &str = "cuda_ep_copy_async_api_test";
        const SOURCE: &str = r#"
extern "C" __global__ void spin_delay(long long spin) {
    long long start = clock64();
    while (clock64() - start < spin) { }
}
extern "C" __global__ void copy_out(const float* in, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = in[i];
}
"#;
        let Ok(ep) = CudaExecutionProvider::initialized(0) else {
            eprintln!("skipping copy_async API test: CUDA EP unavailable");
            return;
        };
        let runtime = ep.runtime().clone();
        let spin_delay = runtime
            .nvrtc_function(MODULE, SOURCE, "spin_delay")
            .unwrap();
        let copy_out = runtime.nvrtc_function(MODULE, SOURCE, "copy_out").unwrap();

        let n = 4096usize;
        let bytes = n * std::mem::size_of::<f32>();
        let n_u64 = n as u64;

        // Pinned host staging holds the payload; wrap it as a borrowed,
        // host-accessible source buffer for `copy_async`.
        let mut staging = runtime.alloc_pinned(bytes).unwrap();
        let payload: Vec<f32> = (0..n).map(|i| 2.0 + (i % 11) as f32).collect();
        staging.as_mut_slice().copy_from_slice(unsafe {
            std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), bytes)
        });
        // SAFETY: the pinned staging outlives `src` and every use of it, and it
        // is only read (never written) through the borrowed handle.
        let src = unsafe {
            DeviceBuffer::from_borrowed_parts(
                staging.as_slice().as_ptr() as *mut c_void,
                DeviceId::cpu(),
                bytes,
                1,
            )
        };

        let mut dst = ep.allocate(bytes, 256).unwrap();
        let out = ep.allocate(bytes, 256).unwrap();
        let out_p = cuptr(out.as_ptr());

        for _ in 0..8 {
            // Poison the device destination so a premature read is detectable.
            let poison = vec![-321.0f32; n];
            let poison_bytes =
                unsafe { std::slice::from_raw_parts(poison.as_ptr().cast::<u8>(), bytes) };
            unsafe { runtime.htod(poison_bytes, cuptr(dst.as_ptr())) }.unwrap();
            runtime.synchronize().unwrap();

            // Occupy the transfer stream so the async copy cannot finish at once.
            let spin: i64 = 8_000_000;
            let mut delay = runtime.copy_stream().launch_builder(&spin_delay);
            delay.arg(&spin);
            unsafe { delay.launch(LaunchConfig::for_num_elems(1)).unwrap() };

            // Public EP surface: async prefetch, then await its fence.
            let fence = ep.copy_async(&src, &mut dst, bytes).unwrap();
            assert!(
                !fence.is_signalled(),
                "a real transfer must return an unsignalled fence"
            );
            ep.wait_fence(&fence).unwrap();

            // Consume the prefetched buffer on the compute stream.
            let dst_p = cuptr(dst.as_ptr());
            let mut consume = runtime.stream().launch_builder(&copy_out);
            consume.arg(&dst_p).arg(&out_p).arg(&n_u64);
            unsafe {
                consume
                    .launch(LaunchConfig::for_num_elems(n as u32))
                    .unwrap()
            };

            let mut host = vec![0.0f32; n];
            let host_bytes =
                unsafe { std::slice::from_raw_parts_mut(host.as_mut_ptr().cast::<u8>(), bytes) };
            unsafe { runtime.dtoh(host_bytes, out_p) }.unwrap();
            assert_eq!(
                host, payload,
                "copy_async consumer read poison — the fence did not order the \
                 transfer before the compute-stream read"
            );
        }

        ep.deallocate(dst).unwrap();
        ep.deallocate(out).unwrap();
    }

    const PAGE_IN_COPY_RELEASE: usize = 0;
    const PAGE_IN_CONSUMER_DONE: usize = 1;
    const PAGE_IN_GATE_WORDS: usize = 2;
    const PAGE_IN_ELEMENTS: usize = 64;
    const PAGE_IN_MODULE: &str = "cuda_ep_async_pagein_test_issue_1896";
    const PAGE_IN_SOURCE: &str = r#"
extern "C" __global__ void wait_for_release(const volatile unsigned int* release) {
    while (*release == 0u) { }
    __threadfence_system();
}
extern "C" __global__ void copy_out(
    const float* in,
    float* out,
    unsigned long long n,
    volatile unsigned int* done
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
    __syncthreads();
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        __threadfence_system();
        *done = 1u;
        __threadfence_system();
    }
}
"#;

    struct PageInMappedGate {
        host: *mut u32,
        device: cudarc::driver::sys::CUdeviceptr,
        runtime: Arc<CudaRuntime>,
    }

    impl PageInMappedGate {
        fn new(runtime: Arc<CudaRuntime>) -> Result<Self> {
            use std::ffi::c_void;

            use cudarc::driver::{result, sys};

            const CU_MEMHOSTALLOC_DEVICEMAP: u32 = 0x02;
            let bytes = (PAGE_IN_GATE_WORDS + PAGE_IN_ELEMENTS) * std::mem::size_of::<u32>();
            let host = unsafe { result::malloc_host(bytes, CU_MEMHOSTALLOC_DEVICEMAP) }
                .map_err(|error| driver_err("cuMemHostAlloc(page-in test gate)", error))?
                .cast::<u32>();
            let mut device = 0;
            // SAFETY: `host` is a live DEVICEMAP host allocation.
            if let Err(error) = unsafe {
                sys::cuMemHostGetDevicePointer_v2(&mut device, host.cast::<c_void>(), 0).result()
            } {
                // SAFETY: device mapping failed before any stream could use the allocation.
                let _ = unsafe { result::free_host(host.cast::<c_void>()) };
                return Err(driver_err(
                    "cuMemHostGetDevicePointer(page-in test gate)",
                    error,
                ));
            }
            let gate = Self {
                host,
                device,
                runtime,
            };
            gate.reset();
            Ok(gate)
        }

        fn word(&self, index: usize) -> *mut u32 {
            // SAFETY: callers use one of the two declared protocol-word indices.
            unsafe { self.host.add(index) }
        }

        fn device_word(&self, index: usize) -> Result<cudarc::driver::sys::CUdeviceptr> {
            self.device
                .checked_add((index * std::mem::size_of::<u32>()) as u64)
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "cuda page-in mapped protocol pointer overflow at word {index}"
                    ))
                })
        }

        fn device_output(&self) -> Result<cudarc::driver::sys::CUdeviceptr> {
            self.device_word(PAGE_IN_GATE_WORDS)
        }

        fn reset(&self) {
            // Each reset follows explicit drains of both streams.
            unsafe {
                for index in 0..(PAGE_IN_GATE_WORDS + PAGE_IN_ELEMENTS) {
                    std::ptr::write_volatile(self.word(index), 0);
                }
            }
            std::sync::atomic::fence(Ordering::SeqCst);
        }

        fn release_copy(&self) {
            // SAFETY: the host is the only writer of COPY_RELEASE.
            unsafe { std::ptr::write_volatile(self.word(PAGE_IN_COPY_RELEASE), 1) };
            std::sync::atomic::fence(Ordering::SeqCst);
        }

        fn consumer_done(&self) -> bool {
            std::sync::atomic::fence(Ordering::SeqCst);
            // SAFETY: the mapped allocation remains live and the consumer is the writer.
            unsafe { std::ptr::read_volatile(self.word(PAGE_IN_CONSUMER_DONE)) != 0 }
        }

        fn output(&self) -> Vec<f32> {
            std::sync::atomic::fence(Ordering::SeqCst);
            (0..PAGE_IN_ELEMENTS)
                .map(|index| {
                    // SAFETY: the mapped output follows the protocol header and
                    // DONE is read only after the consumer's system fence.
                    unsafe {
                        std::ptr::read_volatile(self.word(PAGE_IN_GATE_WORDS + index).cast::<f32>())
                    }
                })
                .collect()
        }

        fn settle(&self) -> Result<()> {
            self.release_copy();
            let copy = self.runtime.sync_copy_stream();
            let compute = self.runtime.drain_for_unmap();
            match (copy, compute) {
                (Ok(()), Ok(())) => Ok(()),
                (Err(copy), Ok(())) => Err(EpError::KernelFailed(format!(
                    "cuda page-in test cleanup could not drain the transfer stream: {copy}"
                ))),
                (Ok(()), Err(compute)) => Err(EpError::KernelFailed(format!(
                    "cuda page-in test cleanup could not drain the compute stream: {compute}"
                ))),
                (Err(copy), Err(compute)) => Err(EpError::KernelFailed(format!(
                    "cuda page-in test cleanup could not drain either CUDA stream; \
                     transfer: {copy}; compute: {compute}"
                ))),
            }
        }

        fn finish(mut self, primary: Result<()>) -> Result<()> {
            use std::ffi::c_void;

            let cleanup = self.settle().and_then(|()| {
                let host = std::mem::replace(&mut self.host, std::ptr::null_mut());
                // SAFETY: both streams are drained and this is the single free.
                unsafe { cudarc::driver::result::free_host(host.cast::<c_void>()) }
                    .map_err(|error| driver_err("cuMemFreeHost(page-in test gate)", error))
            });
            merge_page_in_results(primary, cleanup, "mapped-gate cleanup")
        }
    }

    impl Drop for PageInMappedGate {
        fn drop(&mut self) {
            use std::ffi::c_void;

            use cudarc::driver::sys;

            if self.host.is_null() {
                return;
            }
            self.release_copy();
            // Drop must not format, log, allocate, assert, or panic. Raw calls
            // prove both users retired before freeing; otherwise backing leaks.
            let copy_done = unsafe {
                sys::cuStreamSynchronize(self.runtime.copy_stream().cu_stream())
                    == sys::CUresult::CUDA_SUCCESS
            };
            let compute_done = unsafe {
                sys::cuStreamSynchronize(self.runtime.stream().cu_stream())
                    == sys::CUresult::CUDA_SUCCESS
            };
            if copy_done && compute_done {
                let host = std::mem::replace(&mut self.host, std::ptr::null_mut());
                let _ = unsafe { sys::cuMemFreeHost(host.cast::<c_void>()) };
            } else {
                self.host = std::ptr::null_mut();
            }
        }
    }

    fn merge_page_in_results(
        primary: Result<()>,
        cleanup: Result<()>,
        cleanup_name: &str,
    ) -> Result<()> {
        match (primary, cleanup) {
            (Ok(()), cleanup) | (cleanup, Ok(())) => cleanup,
            (Err(primary), Err(cleanup)) => Err(EpError::KernelFailed(format!(
                "{primary}; additionally, CUDA page-in {cleanup_name} failed: {cleanup}"
            ))),
        }
    }

    struct PageInFenceFixture {
        // Drop order is deliberate: the mapped gate releases/drains before
        // pinned source or device destinations can be destroyed on unwind.
        gate: PageInMappedGate,
        staging: crate::runtime::PinnedStaging,
        dst: DeviceBuffer,
        ep: CudaExecutionProvider,
        runtime: Arc<CudaRuntime>,
        wait_for_release: cudarc::driver::CudaFunction,
        copy_out: cudarc::driver::CudaFunction,
        payload: Vec<f32>,
        poison: Vec<f32>,
        bytes: usize,
        n: usize,
    }

    impl PageInFenceFixture {
        fn new() -> Result<Self> {
            let ep = CudaExecutionProvider::initialized(0).map_err(|error| {
                EpError::KernelFailed(format!(
                    "CUDA page-in gpu-tests path did not run on CUDA:0: {error}"
                ))
            })?;
            let runtime = ep.runtime().clone();
            let wait_for_release =
                runtime.nvrtc_function(PAGE_IN_MODULE, PAGE_IN_SOURCE, "wait_for_release")?;
            let copy_out = runtime.nvrtc_function(PAGE_IN_MODULE, PAGE_IN_SOURCE, "copy_out")?;
            let n = PAGE_IN_ELEMENTS;
            let bytes = n * std::mem::size_of::<f32>();
            let payload = (0..n)
                .map(|index| 5.0 + (index % 13) as f32)
                .collect::<Vec<_>>();
            let poison = vec![-777.0f32; n];
            let mut staging = runtime.alloc_pinned(bytes)?;
            staging.as_mut_slice().copy_from_slice(unsafe {
                std::slice::from_raw_parts(payload.as_ptr().cast::<u8>(), bytes)
            });
            let dst = ep.allocate(bytes, 256)?;
            let gate = PageInMappedGate::new(runtime.clone())?;
            Ok(Self {
                gate,
                staging,
                dst,
                ep,
                runtime,
                wait_for_release,
                copy_out,
                payload,
                poison,
                bytes,
                n,
            })
        }

        fn start_gated_h2d(&mut self) -> Result<Fence> {
            use std::ffi::c_void;

            use cudarc::driver::{LaunchConfig, PushKernelArg};

            let poison_bytes = unsafe {
                std::slice::from_raw_parts(self.poison.as_ptr().cast::<u8>(), self.bytes)
            };
            // The repaired synchronous-H2D contract constructs POISON before
            // this arm and retires any prior use of the destination.
            unsafe { self.runtime.htod(poison_bytes, cuptr(self.dst.as_ptr())) }?;
            self.gate.reset();

            let copy_release = self.gate.device_word(PAGE_IN_COPY_RELEASE)?;
            let mut gate = self
                .runtime
                .copy_stream()
                .launch_builder(&self.wait_for_release);
            gate.arg(&copy_release);
            // SAFETY: the mapped word remains live through explicit stream drains.
            unsafe { gate.launch(LaunchConfig::for_num_elems(1)) }
                .map_err(|error| driver_err("launch page-in transfer gate", error))?;

            // SAFETY: staging outlives the borrowed handle and every async copy.
            let src = unsafe {
                DeviceBuffer::from_borrowed_parts(
                    self.staging.as_slice().as_ptr() as *mut c_void,
                    DeviceId::cpu(),
                    self.bytes,
                    1,
                )
            };
            let fence = self.ep.copy_async(&src, &mut self.dst, self.bytes)?;
            if fence.is_signalled() {
                return Err(EpError::KernelFailed(
                    "cuda page-in copy_async returned fence zero for a real transfer".into(),
                ));
            }
            Ok(fence)
        }

        fn enqueue_consumer(&self) -> Result<()> {
            use cudarc::driver::{LaunchConfig, PushKernelArg};

            let dst = cuptr(self.dst.as_ptr());
            let out = self.gate.device_output()?;
            let n = self.n as u64;
            let done = self.gate.device_word(PAGE_IN_CONSUMER_DONE)?;
            let mut consume = self.runtime.stream().launch_builder(&self.copy_out);
            consume.arg(&dst).arg(&out).arg(&n).arg(&done);
            // SAFETY: buffers cover `n` f32 values and the mapped word stays live.
            unsafe {
                consume.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (self.n as u32, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(|error| driver_err("launch page-in consumer", error))
        }

        fn read_buffer(&self, buffer: &DeviceBuffer) -> Result<Vec<f32>> {
            let mut values = vec![0.0f32; self.n];
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), self.bytes)
            };
            unsafe { self.runtime.dtoh(bytes, cuptr(buffer.as_ptr())) }?;
            Ok(values)
        }

        fn finish(self, primary: Result<()>) -> Result<()> {
            let Self {
                gate,
                staging,
                dst,
                ep,
                runtime: _,
                wait_for_release: _,
                copy_out: _,
                payload: _,
                poison: _,
                bytes: _,
                n: _,
            } = self;
            let after_gate = gate.finish(primary);
            drop(staging);
            let buffer_cleanup = ep.deallocate(dst).map_err(|error| {
                EpError::KernelFailed(format!("could not deallocate destination: {error}"))
            });
            merge_page_in_results(after_gate, buffer_cleanup, "device-buffer cleanup")
        }
    }

    /// Positive CUDA integration contract for production page-in ordering.
    ///
    /// The H2D and its event, the real EP `wait_fence`, and the consumer are
    /// all enqueued while the transfer gate is held. Releasing H2D then makes
    /// the consumer observe PAYLOAD. This proves the normal path works and the
    /// fresh fence is consumed; it deliberately does not claim that deleting
    /// the wait must make this identical schedule observe POISON.
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn async_pagein_fence_orders_weight_page_in_consumer() -> Result<()> {
        let mut fixture = PageInFenceFixture::new()?;
        let primary = (|| -> Result<()> {
            let fence = fixture.start_gated_h2d()?;
            assert!(
                fixture.runtime.fence_is_registered(fence.id),
                "copy_async must register its fresh nonzero fence"
            );
            fixture.ep.wait_fence(&fence)?;
            assert!(
                !fixture.runtime.fence_is_registered(fence.id),
                "production wait_fence must consume the fresh fence exactly once"
            );
            fixture.enqueue_consumer()?;

            fixture.gate.release_copy();
            fixture.runtime.sync_copy_stream()?;
            fixture.runtime.drain_for_unmap()?;
            assert!(
                fixture.gate.consumer_done(),
                "consumer must publish DONE after the gated H2D is released"
            );
            assert_eq!(
                fixture.gate.output(),
                fixture.payload,
                "production wait did not order H2D before the consumer"
            );
            assert_eq!(
                fixture.read_buffer(&fixture.dst)?,
                fixture.payload,
                "gated H2D did not eventually land"
            );
            Ok(())
        })();
        fixture.finish(primary)
    }

    /// Negative apparatus validation, not a production-wait mutation test.
    ///
    /// With no wait before the consumer, compute is drained to DONE while H2D
    /// remains held, so the read must be POISON. After H2D release the
    /// destination must become PAYLOAD. The converse control releases/drains
    /// H2D before the same no-wait consumer and must read PAYLOAD.
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn async_pagein_no_wait_apparatus_validates_poison_and_early_copy_control() -> Result<()> {
        let mut fixture = PageInFenceFixture::new()?;
        let primary = (|| -> Result<()> {
            let held_fence = fixture.start_gated_h2d()?;
            fixture.enqueue_consumer()?;
            fixture.runtime.drain_for_unmap()?;
            assert!(
                fixture.gate.consumer_done(),
                "no-wait consumer must reach DONE while H2D remains held"
            );
            assert_eq!(
                fixture.gate.output(),
                fixture.poison,
                "apparatus did not force the no-wait consumer to read POISON"
            );

            fixture.gate.release_copy();
            fixture.runtime.sync_copy_stream()?;
            assert_eq!(
                fixture.read_buffer(&fixture.dst)?,
                fixture.payload,
                "held H2D did not land after release"
            );
            // Post-observation cleanup only: the consumer has already read and
            // the transfer has already completed, so this cannot cause POISON.
            fixture.ep.wait_fence(&held_fence)?;

            let early_fence = fixture.start_gated_h2d()?;
            fixture.gate.release_copy();
            fixture.runtime.sync_copy_stream()?;
            fixture.enqueue_consumer()?;
            fixture.runtime.drain_for_unmap()?;
            assert!(fixture.gate.consumer_done());
            assert_eq!(
                fixture.gate.output(),
                fixture.payload,
                "early-copy converse control must expose PAYLOAD to the no-wait consumer"
            );
            fixture.ep.wait_fence(&early_fence)?;
            Ok(())
        })();
        fixture.finish(primary)
    }

    /// Regression for the MTP dual-slot graph-replay crash: a kernel-variant
    /// eviction resets BOTH the `Primary` (M=1 decode) and `Verify` (M=K
    /// speculative) EP graph slots out-of-band while the executor's host-side
    /// capture signature/schedule stay live. The next replay would then hit an
    /// emptied slot and hard-error ("no executable is installed"). The executor's
    /// pre-replay guard relies on [`ExecutionProvider::has_device_graph_in`]
    /// reporting the real per-slot liveness so it can re-warm instead of crashing.
    /// This locks that contract: after an out-of-band reset of both slots (exactly
    /// what `evict_surplus_variants` does), the trait method reports no executable.
    #[test]
    fn has_device_graph_in_tracks_out_of_band_slot_eviction() {
        use cudarc::driver::{LaunchConfig, PushKernelArg};
        use onnx_runtime_ep_api::{CaptureSupport, Kernel, TensorMut, TensorView};

        const MODULE: &str = "cuda_ep_slot_eviction_test";
        const SOURCE: &str = r#"
extern "C" __global__ void add_one(const float* x, float* y, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + 1.0f;
}
"#;

        struct CapturableKernel;
        impl Kernel for CapturableKernel {
            fn execute(&self, _inputs: &[TensorView], _outputs: &mut [TensorMut]) -> Result<()> {
                Ok(())
            }
            fn capture_support(&self) -> CaptureSupport {
                CaptureSupport::Supported
            }
        }

        let Ok(ep) = CudaExecutionProvider::initialized(0) else {
            eprintln!("skipping slot-eviction liveness test: CUDA EP unavailable");
            return;
        };
        let runtime = ep.runtime().clone();
        let add_one = runtime.nvrtc_function(MODULE, SOURCE, "add_one").unwrap();

        let n = 32usize;
        let size = n * std::mem::size_of::<f32>();
        let p_in = runtime.alloc_raw(size).unwrap();
        let p_out = runtime.alloc_raw(size).unwrap();
        let v_in = runtime.alloc_raw(size).unwrap();
        let v_out = runtime.alloc_raw(size).unwrap();

        let launch = |src, dst| {
            let n_u64 = n as u64;
            let mut builder = runtime.stream().launch_builder(&add_one);
            builder.arg(&src).arg(&dst).arg(&n_u64);
            // SAFETY: signature `(const float*, float*, u64)`; both pointers
            // cover `n` f32 elements and the launch bounds-checks `n`.
            unsafe {
                builder
                    .launch(LaunchConfig::for_num_elems(n as u32))
                    .unwrap();
            }
        };

        // Install a captured graph into each slot (as the M=1 base decode and the
        // M=K verify forward do).
        let kernels: [&dyn Kernel; 1] = [&CapturableKernel];
        ep.begin_device_graph_capture_in(DeviceGraphSlot::Primary, &kernels)
            .unwrap();
        launch(p_in, p_out);
        ep.end_device_graph_capture_in(DeviceGraphSlot::Primary)
            .unwrap();
        ep.begin_device_graph_capture_in(DeviceGraphSlot::Verify, &kernels)
            .unwrap();
        launch(v_in, v_out);
        ep.end_device_graph_capture_in(DeviceGraphSlot::Verify)
            .unwrap();

        // Both slots hold a replayable executable.
        assert!(
            ep.has_device_graph_in(DeviceGraphSlot::Primary).unwrap(),
            "Primary must report an installed graph after capture"
        );
        assert!(
            ep.has_device_graph_in(DeviceGraphSlot::Verify).unwrap(),
            "Verify must report an installed graph after capture"
        );

        // Kernel-variant eviction resets BOTH slots out-of-band (mirrors
        // `evict_surplus_variants`), without touching the executor's host state.
        ep.reset_device_graph_in(DeviceGraphSlot::Primary).unwrap();
        ep.reset_device_graph_in(DeviceGraphSlot::Verify).unwrap();

        // The liveness signal the executor's pre-replay guard reads must now show
        // both slots emptied, so it re-warms instead of replaying nothing.
        assert!(
            !ep.has_device_graph_in(DeviceGraphSlot::Primary).unwrap(),
            "Primary must report no executable after out-of-band eviction"
        );
        assert!(
            !ep.has_device_graph_in(DeviceGraphSlot::Verify).unwrap(),
            "Verify must report no executable after out-of-band eviction"
        );

        // SAFETY: both slots reset, dropping all graph ownership before frees.
        unsafe {
            runtime.free_raw(v_out).unwrap();
            runtime.free_raw(v_in).unwrap();
            runtime.free_raw(p_out).unwrap();
            runtime.free_raw(p_in).unwrap();
        }
    }
}
