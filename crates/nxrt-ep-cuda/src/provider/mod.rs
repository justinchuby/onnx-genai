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
//!    [`nxrt_ep_api::DeviceBuffer`] has no `Drop`, so a dropped handle
//!    leaks but never double-frees.
//! 2. **No cross-EP free** — `deallocate`/`copy` assert the buffer's device
//!    matches this EP's `CUDA:ordinal`.
//! 3. **Bounds** — `copy` rejects a `size` larger than either endpoint.
//! 4. **Opaque device pointers** — a CUDA device pointer is *not* host-
//!    dereferenceable; it only travels between `allocate`, `copy`, and kernels,
//!    exactly as [`nxrt_ep_api::DeviceBuffer`] documents for CUDA.
//! 5. **Bound ownership** — every buffer this EP hands out carries the
//!    binding-issued [`OwningAllocation`] that minted it, and final release
//!    consumes that owner, so a stale handle over a reused device address is
//!    refused instead of freeing a live allocation. A buffer that carries no
//!    binding-issued ownership therefore **fails closed** in `deallocate`: it
//!    is refused rather than freed on the strength of its address alone.
//!
//!    This matters at one ABI boundary. ORT's plugin allocator `Free` callback
//!    receives only a pointer, so
//!    `nxrt-ep-plugin`'s `device_free` rebuilds a raw `DeviceBuffer`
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

use nxrt_ep_api::{
    BoundBufferOwnership, Cost, DeviceBuffer, DeviceGraphOwner, DeviceGraphSlot, DeviceGraphToken,
    DevicePtr, EpConfig, EpError, ExecutionProvider, ExecutionProviderCapabilities,
    ExpertWeightGroup, Fence, HostToDeviceCopier, Kernel, KernelFactory, KernelMatch, LazyWeight,
    OpRegistry, PagedWeight, Result, SealedDeviceAllocation, WorkspaceAllocation, deny,
    executor_artifacts::ExecutorArtifactGeneration, executor_artifacts::ExecutorArtifactPending,
    executor_artifacts::ExecutorArtifactPolicy, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorArtifactReadinessEpoch, executor_artifacts::ExecutorArtifactReport,
    executor_artifacts::ExecutorArtifactState, executor_artifacts::ExecutorInstanceId,
    executor_artifacts::ExecutorKernelScope, executor_artifacts::ExecutorRouteResidencyConfig,
    structural_input_bytes,
};
use nxrt_ir::{DataType, DeviceId, DeviceType, Graph, Node, NodeId, Shape, TensorLayout, ValueId};
use nxrt_memory_api::{
    AllocationIdentity, AllocationReleaseOutcome, BindingError, DeviceAllocator, MemoryRole,
    OwningAllocation, ProviderContextIdentity,
};
use nxrt_memory_governor::{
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
use nxrt_cuda_memory::deferred_release::{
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

mod allocation_settlement;
mod execution_provider;
use allocation_settlement::*;
pub use allocation_settlement::{
    AllocatorReleaseObservation, CudaProviderConfig, DEFAULT_DEVICE_OFFLOAD_BUDGET_BYTES,
    DEFAULT_STANDALONE_PHYSICAL_POOL_BYTES, allocator_release_observation,
    reset_allocator_release_observation,
};
pub(crate) use allocation_settlement::{
    CudaAllocationDomain, CudaMappedAttribution, CudaSealedAllocation,
};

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
        std::sync::OnceLock<nxrt_memory_governor::MappedHolderRegistration>,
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
    /// Shared `NXRT_PACKED_ACTIVATION_ARITHMETIC` policy read once at
    /// construction, restricted to arithmetics CUDA kernels implement. An
    /// invalid value is kept as its error so graph optimization fails closed.
    packed_arithmetic: std::result::Result<
        Option<nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy>,
        String,
    >,
    /// Set for plugin-constructed providers, whose hosts have no request-level
    /// latch read: each owned graph replay then runs inside its own validation
    /// generation and reports violations from the replay call itself.
    owned_replay_validation: Option<Mutex<OwnedReplayValidation>>,
}

/// The plugin provider's validation owner, plus a generation whose readback
/// failed and must be consumed before another replay may open one.
struct OwnedReplayValidation {
    registration: nxrt_ep_api::DeviceValidationRegistration,
    unconsumed: Option<nxrt_ep_api::DeviceValidationToken>,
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
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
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
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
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
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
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
            offload_policy.dynamic_kv_weight_lending,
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
                        nxrt_memory_api::DeviceKey::device(ordinal),
                        ordinal as i32,
                        reservation_bytes,
                        governor,
                        nxrt_memory_governor::HolderId::new(64),
                        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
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
                        nxrt_memory_api::DeviceKey::device(ordinal),
                        ordinal as i32,
                        reservation_bytes,
                        nxrt_memory_governor::HolderId::new(64),
                        nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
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
                offload_policy.dynamic_kv_weight_lending,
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
            packed_arithmetic: nxrt_optimizer::quantized_matmul::PackedArithmeticPolicy::from_env(
                crate::kernels::implements_packed_arithmetic,
            ),
            owned_replay_validation: None,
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
        governor: Option<Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>>,
        allocator: Arc<dyn DeviceAllocator>,
    ) -> Result<CudaMemoryBinding> {
        let device = nxrt_memory_api::DeviceKey::device(ordinal);
        let cuda_context_identity =
            crate::virtual_memory::physical_pool_context_identity(runtime.cuda_context().as_ref())
                .map_err(|error| {
                    EpError::KernelFailed(format!(
                        "cuda_ep: cannot identify CUDA context for memory registration: {error}"
                    ))
                })?;
        let loss_listener: Arc<dyn nxrt_memory_governor::DeviceLossListener> =
            Arc::clone(release_queue) as Arc<dyn nxrt_memory_governor::DeviceLossListener>;
        let registration_generation = manager
            .register_device_loss_listener(device, &loss_listener)
            .map_err(|error| manager_failure("cannot register CUDA device-loss listener", error))?;
        let governed_capacity = governor
            .as_ref()
            .map(|governor| {
                governor
                    .used(nxrt_memory_api::Tier::Device)
                    .checked_add(governor.available(nxrt_memory_api::Tier::Device))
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
            && manager.process_limit(nxrt_memory_api::Tier::Device) != u64::MAX
            && !authority.has_process_delegation(nxrt_memory_api::Tier::Device)
            && let Err(error) = manager.delegate_authority_capacity(
                &authority,
                nxrt_memory_api::Tier::Device,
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
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        let mut provider =
            Self::new_with_offload_policy_and_governor(ordinal, offload_policy, governor)?;
        <Self as ExecutionProvider>::initialize(&mut provider, &EpConfig::default())?;
        Ok(provider)
    }

    pub fn initialized_with_offload_policy_governor_and_route_config(
        ordinal: u32,
        offload_policy: DeviceOffloadPolicy,
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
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
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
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
        Self::new_for_ort_plugin_with_config(0, None)
    }

    /// Construct the provider behind the ORT CUDA plugin's contract with an
    /// explicit GPU ordinal and optional [`DeviceOffloadPolicy`].
    pub fn new_for_ort_plugin_with_config(
        ordinal: u32,
        offload_policy: Option<DeviceOffloadPolicy>,
    ) -> Result<Self> {
        let mut provider = Self::new_with_offload_policy_and_contract(
            ordinal,
            offload_policy.unwrap_or_else(DeviceOffloadPolicy::from_env),
            ConvTransposeContract::OrtPlugin,
            false,
        )?;
        provider.require_synchronous_validation()?;
        Ok(provider)
    }

    /// Plugin hosts (ORT `Compute`, the owned graph ABI) never read the
    /// device validation latch at a request boundary. Eager kernels therefore
    /// report index, position and arithmetic violations synchronously, and
    /// each owned graph replay validates its own generation before returning.
    fn require_synchronous_validation(&mut self) -> Result<()> {
        self.runtime.set_defer_eager_sync(false);
        self.owned_replay_validation = Some(Mutex::new(OwnedReplayValidation {
            registration: self.runtime.register_device_validation_owner()?,
            unconsumed: None,
        }));
        Ok(())
    }

    /// Replay one owned graph inside its own validation generation, so a
    /// latched violation fails this call rather than surfacing in no later
    /// read. The capture gate's synchronizing section spans the capture
    /// check, latch clear, replay and readback, so no capture can start in
    /// between and record the clear. A caller that already owns the open
    /// generation (a native executor) replays under it unchanged.
    pub(crate) fn replay_owned_with_validation(
        &self,
        token: DeviceGraphToken,
        replay: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        let Some(validation) = self.owned_replay_validation.as_ref() else {
            return replay();
        };
        let _section = nxrt_cuda_memory::capture_gate::synchronizing_section();
        let mut state = validation.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep: owned replay validation lock is poisoned".into())
        })?;
        if let Some(generation) = state.unconsumed {
            // A previous replay already returned its readback error; finish
            // that generation before opening another.
            self.runtime.synchronize()?;
            self.runtime
                .consume_device_validation(&state.registration, generation)?;
            state.unconsumed = None;
        }
        if !self.runtime.device_validation_idle() {
            return replay();
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "cuda_ep: cannot replay an owned CUDA graph while the stream is capturing; end or abort the active capture first".into(),
            ));
        }
        if !self.runtime.has_owned_graph(token)? {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: owned CUDA graph {token:?} is not installed; capture it before replaying"
            )));
        }
        let generation = self.runtime.begin_device_validation(&state.registration)?;
        if let Err(error) = self.runtime.activate_device_validation(generation) {
            let _ = self.runtime.abort_device_validation_submission(generation);
            return Err(error);
        }
        state.unconsumed = Some(generation);
        let replayed = replay();
        let completed = self.runtime.synchronize();
        let flags = self
            .runtime
            .consume_device_validation(&state.registration, generation);
        if flags.is_ok() {
            state.unconsumed = None;
        }
        replayed?;
        completed?;
        match flags? {
            0 => Ok(()),
            flags => Err(EpError::KernelFailed(format!(
                "cuda_ep: owned CUDA graph replay failed device validation (flags=0x{flags:x}): {}; its outputs are invalid",
                crate::kernels::describe_capture_error(flags).unwrap_or_default()
            ))),
        }
    }

    /// Construct a stateless Native plugin with only authority-managed VMM.
    /// Environment-selected weight offload is not part of this profile.
    pub fn new_for_governed_plugin(
        ordinal: u32,
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        Self::new_for_governed_plugin_with_policy(ordinal, None, governor)
    }

    /// Construct a governed Native plugin with authority-managed VMM and an
    /// optional explicit [`DeviceOffloadPolicy`].
    pub fn new_for_governed_plugin_with_policy(
        ordinal: u32,
        offload_policy: Option<DeviceOffloadPolicy>,
        governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync>,
    ) -> Result<Self> {
        let offload_policy = offload_policy.unwrap_or(DeviceOffloadPolicy {
            dynamic_kv_weight_lending: false,
            ..DeviceOffloadPolicy::default()
        });
        let provider = Self::from_config_with_contract(
            ordinal,
            CudaProviderConfig {
                offload_policy,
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
        let mut provider = provider;
        provider.require_synchronous_validation()?;
        Ok(provider)
    }

    fn validate_execution_surface(&self, node: &Node, opset: u64) -> Result<()> {
        crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        if node.domain() == crate::CUDA_DOMAIN && opset != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: {}::{} is internal to opset 1, not {opset}; export the equivalent standard ONNX operators instead",
                node.domain(),
                node.op_type,
            )));
        }
        // The construction contract also identifies the shipped plugin surface.
        if matches!(
            self.conv_transpose_contract,
            ConvTransposeContract::OrtPlugin
        ) && node.op_type == "DFT"
            && nxrt_ir::is_default_domain(node.domain())
            && nxrt_ir::dft::DftMode::parse(node).map_err(EpError::KernelFailed)?
                == nxrt_ir::dft::DftMode::RealInverse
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
        self.with_registered_factory(op, opset, |factory, node| factory.create(node, shapes))
    }

    fn with_registered_factory<T>(
        &self,
        op: &Node,
        opset: u64,
        use_factory: impl FnOnce(&dyn KernelFactory, &Node) -> Result<T>,
    ) -> Result<T> {
        self.validate_execution_surface(op, opset)?;
        let factory = self
            .registry
            .lookup(&op.op_type, op.domain(), opset)
            .ok_or_else(|| EpError::NoEpForOp {
                domain: if op.domain().is_empty() {
                    "ai.onnx".to_string()
                } else {
                    op.domain().to_owned()
                },
                op_type: op.op_type.clone(),
                opset,
            })?;
        if op.version.is_some() {
            return use_factory(factory, op);
        }
        let mut versioned = op.clone();
        versioned.version = i64::try_from(opset).ok();
        use_factory(factory, &versioned)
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
        finalized_banks: &[nxrt_ep_api::FinalizedExpertBank],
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
                .filter(|boundary| *boundary != nxrt_ep_api::LazyWeightBoundary::QMoe)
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
        finalized_banks: &[nxrt_ep_api::FinalizedExpertBank],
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
        finalized_banks: &[nxrt_ep_api::FinalizedExpertBank],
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
        catalogs: std::collections::HashMap<ValueId, nxrt_ir::weight_layout::WeightRegionCatalog>,
        allocators: std::collections::HashMap<
            ValueId,
            Arc<nxrt_cuda_memory::vmm_allocator::CudaVmmAllocator>,
        >,
        device_pool: Arc<nxrt_cuda_memory::virtual_memory::PhysicalHandlePool>,
        host_pool: Arc<nxrt_cuda_memory::virtual_memory::PhysicalHandlePool>,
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
        let groups = nxrt_ep_api::expert_weight_groups(graph, |node| {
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
            nxrt_ir::ValueId,
            Arc<nxrt_cuda_memory::release::DriverFaultPlan>,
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
            nxrt_ir::ValueId,
            Arc<nxrt_cuda_memory::release::DriverFaultPlan>,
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
            nxrt_ir::ValueId,
            Arc<nxrt_cuda_memory::release::DriverFaultPlan>,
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
    pub fn weight_pager<'a, S: nxrt_ep_api::MmapRegionSource>(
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
    /// the [`nxrt_ep_api::ExecutionProvider`] paging trait methods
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

#[cfg(test)]
mod tests;
