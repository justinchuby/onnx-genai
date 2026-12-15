use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdeviceptr;
use onnx_runtime_ep_api::{
    FinalizedExpertBank, FinalizedExpertWeight, executor_artifacts::ExecutorArtifactGeneration,
    executor_artifacts::ExecutorArtifactProviderId, executor_artifacts::ExecutorInstanceId,
};
use onnx_runtime_ir::{NodeId, ValueId};

use super::*;

/// RAII handle for a live [`onnx_runtime_ep_api::RoutedResidencyProof`],
/// minted only by [`CudaWeightResidency::acquire_routed_residency`].
///
/// Holds an `Arc` back to the residency that issued it so `Drop` can
/// decrement `routed_guards_active` even if the guard outlives the call
/// site that acquired it (e.g. passed into an async completion callback).
/// This is deliberately the *only* way to obtain or release a slot in that
/// counter: there is no public constructor and no public field, so a policy
/// or kernel cannot fabricate a proof or forget to release one short of
/// leaking the guard itself (which fails closed — a leaked guard keeps
/// blocking resize, never silently allows an unsafe one).
pub struct RoutedResidencyGuard {
    pub(super) proof: onnx_runtime_ep_api::RoutedResidencyProof,
    pub(super) residency: Arc<CudaWeightResidency>,
    pub(super) _reservation_use: Option<RouteReservationUseGuard>,
}

impl RoutedResidencyGuard {
    /// The typed proof this guard keeps alive.
    pub fn proof(&self) -> &onnx_runtime_ep_api::RoutedResidencyProof {
        &self.proof
    }
}

impl onnx_runtime_ep_api::RoutedResidencyGuardHandle for RoutedResidencyGuard {
    fn proof(&self) -> &onnx_runtime_ep_api::RoutedResidencyProof {
        &self.proof
    }
}

impl Drop for RoutedResidencyGuard {
    fn drop(&mut self) {
        self.residency
            .routed_guards_active
            .fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) struct PhysicalAdmission {
    pub(super) allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
    pub(super) governor: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync>,
}

pub(super) struct RouteWeightReservation {
    pub(super) identity: FinalizedExpertWeight,
    pub(super) allocator: Arc<crate::vmm_allocator::CudaVmmAllocator>,
    pub(super) health: Arc<RouteReservationHealth>,
    pub(super) ptr: CUdeviceptr,
    pub(super) len: usize,
}

pub(super) struct RouteReservationSet {
    pub(super) by_key: HashMap<u64, Arc<RouteWeightReservation>>,
    pub(super) catalogs: HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog>,
    pub(super) allocators: HashMap<ValueId, Arc<crate::vmm_allocator::CudaVmmAllocator>>,
    pub(super) device_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
    pub(super) host_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
    pub(super) groups: Vec<onnx_runtime_ep_api::ExpertWeightGroup>,
    pub(super) health: Arc<RouteReservationHealth>,
}

#[derive(Debug)]
pub(crate) struct RouteReservationRetirementResources {
    pub(super) _allocators: Vec<Arc<crate::vmm_allocator::CudaVmmAllocator>>,
    pub(super) _device_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
    pub(super) _host_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
}

#[doc(hidden)]
pub struct RouteReservationHealth {
    pub(super) identity: Option<RouteReservationIdentity>,
    pub(super) lifecycle: AtomicU64,
    pub(super) reason: Mutex<Option<String>>,
    pub(super) retirement_cleanup: Mutex<Option<Box<dyn RouteReservationRetirementCleanup>>>,
    pub(super) retirement_counters: Arc<RouteReservationRetirementCounters>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RouteReservationIdentity {
    pub(super) provider: ExecutorArtifactProviderId,
    pub(super) executor: ExecutorInstanceId,
    pub(super) artifact_generation: ExecutorArtifactGeneration,
    pub(super) device_ordinal: u32,
    pub(super) reservation_generation: u64,
}

pub(super) const ROUTE_HEALTH_POISONED: u64 = 1;
pub(super) const ROUTE_HEALTH_TRANSITIONING: u64 = 1 << 1;
pub(super) const ROUTE_HEALTH_RETIRING: u64 = 1 << 2;
pub(super) const ROUTE_HEALTH_RETIRED: u64 = 1 << 3;
pub(super) const ROUTE_HEALTH_USE: u64 = 1 << 4;
pub(super) static NEXT_ROUTE_RESERVATION_GENERATION: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_route_reservation_generation(counter: &AtomicU64) -> Option<u64> {
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |next| {
            next.checked_add(1)
        })
        .ok()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteReservationRetirementStats {
    pub retirements_started: u64,
    pub deferred_cleanups: u64,
    pub cleanups_scheduled: u64,
    pub cleanups_executed: u64,
}

#[derive(Debug, Default)]
pub(crate) struct RouteReservationRetirementCounters {
    pub(super) retirements_started: AtomicU64,
    pub(super) deferred_cleanups: AtomicU64,
    pub(super) cleanups_scheduled: AtomicU64,
    pub(super) cleanups_executed: AtomicU64,
}

impl RouteReservationRetirementCounters {
    pub(super) fn snapshot(&self) -> RouteReservationRetirementStats {
        RouteReservationRetirementStats {
            retirements_started: self.retirements_started.load(Ordering::Acquire),
            deferred_cleanups: self.deferred_cleanups.load(Ordering::Acquire),
            cleanups_scheduled: self.cleanups_scheduled.load(Ordering::Acquire),
            cleanups_executed: self.cleanups_executed.load(Ordering::Acquire),
        }
    }

    pub(crate) fn record_cleanup_executed(&self) {
        self.cleanups_executed.fetch_add(1, Ordering::AcqRel);
    }
}

pub(crate) trait RouteReservationRetirementCleanup: Send + std::fmt::Debug {
    /// Transfer cleanup to a non-blocking reclamation authority.
    ///
    /// This runs from the final use/transition guard's `Drop`, so it must not
    /// wait for a thread, stream, condition variable, or externally held guard.
    fn schedule(self: Box<Self>);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RouteReservationRetirementStart {
    Started,
    AlreadyRetiring,
    Retired,
}

pub(crate) struct RouteReservationUseGuard {
    pub(super) health: Arc<RouteReservationHealth>,
}

impl onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactUseGuard
    for RouteReservationUseGuard
{
}

impl Drop for RouteReservationUseGuard {
    fn drop(&mut self) {
        self.health
            .lifecycle
            .fetch_sub(ROUTE_HEALTH_USE, Ordering::AcqRel);
        self.health.try_schedule_retirement_cleanup();
    }
}

pub(crate) struct RouteReservationTransitionGuard {
    pub(super) health: Arc<RouteReservationHealth>,
    pub(super) completed: bool,
}

impl RouteReservationTransitionGuard {
    pub(crate) fn complete(mut self) {
        self.completed = true;
        self.health
            .lifecycle
            .fetch_and(!ROUTE_HEALTH_TRANSITIONING, Ordering::AcqRel);
        self.health.try_schedule_retirement_cleanup();
    }

    pub(crate) fn poison(mut self, reason: String) {
        self.health.mark_unusable(reason);
        self.completed = true;
        self.health
            .lifecycle
            .fetch_and(!ROUTE_HEALTH_TRANSITIONING, Ordering::Release);
        self.health.try_schedule_retirement_cleanup();
    }
}

impl Drop for RouteReservationTransitionGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.health.mark_unusable(
                "reservation transition authority exited without publishing a terminal outcome"
                    .to_string(),
            );
            self.health
                .lifecycle
                .fetch_and(!ROUTE_HEALTH_TRANSITIONING, Ordering::Release);
            self.health.try_schedule_retirement_cleanup();
        }
    }
}

pub(crate) struct RouteReservationRequirement {
    pub(super) health: Arc<RouteReservationHealth>,
    pub(super) identity: RouteReservationIdentity,
}

impl onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactRequirementState
    for RouteReservationRequirement
{
    fn acquire_use(
        &self,
    ) -> onnx_runtime_ep_api::Result<
        Box<dyn onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactUseGuard>,
    > {
        self.health
            .acquire_use_identity(self.identity)
            .map(|guard| {
                Box::new(guard)
                    as Box<dyn onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactUseGuard>
            })
            .map_err(|reason| {
                onnx_runtime_ep_api::EpError::KernelFailed(format!(
                    "cuda_ep: executor {} CUDA:{} route-bank reservation is unusable \
                     (generation {}): {reason}; tear down and rebuild the executor before \
                     dispatch, capture, or replay",
                    self.identity.executor.get(),
                    self.identity.device_ordinal,
                    self.identity.reservation_generation
                ))
            })
    }
}

impl RouteReservationHealth {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            identity: None,
            lifecycle: AtomicU64::new(0),
            reason: Mutex::new(None),
            retirement_cleanup: Mutex::new(None),
            retirement_counters: Arc::new(RouteReservationRetirementCounters::default()),
        })
    }

    pub(super) fn new_scoped(
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        device_ordinal: u32,
        retirement_counters: Arc<RouteReservationRetirementCounters>,
    ) -> Option<Arc<Self>> {
        let reservation_generation =
            next_route_reservation_generation(&NEXT_ROUTE_RESERVATION_GENERATION)?;
        Some(Arc::new(Self {
            identity: Some(RouteReservationIdentity {
                provider,
                executor,
                artifact_generation,
                device_ordinal,
                reservation_generation,
            }),
            lifecycle: AtomicU64::new(0),
            reason: Mutex::new(None),
            retirement_cleanup: Mutex::new(None),
            retirement_counters,
        }))
    }

    pub(crate) fn generation(&self) -> Option<u64> {
        self.identity
            .map(|identity| identity.reservation_generation)
    }

    pub(crate) fn requirement_state(
        self: &Arc<Self>,
    ) -> Result<
        Arc<dyn onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactRequirementState>,
        String,
    > {
        let identity = self.identity.ok_or_else(|| {
            "reservation health has no provider/executor/artifact/device/generation identity; \
             rebuild the executor"
                .to_string()
        })?;
        Ok(Arc::new(RouteReservationRequirement {
            health: Arc::clone(self),
            identity,
        })
            as Arc<
                dyn onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactRequirementState,
            >)
    }

    pub(crate) fn mark_unusable(&self, reason: String) {
        let mut stored = self
            .reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.lifecycle.load(Ordering::Acquire) & ROUTE_HEALTH_POISONED == 0 {
            *stored = Some(reason);
            self.lifecycle
                .fetch_or(ROUTE_HEALTH_POISONED, Ordering::Release);
        }
    }

    pub(crate) fn ensure_usable(&self) -> Result<(), String> {
        let state = self.lifecycle.load(Ordering::Acquire);
        if state & ROUTE_HEALTH_RETIRED != 0 {
            return Err("reservation is retired and its mappings are no longer launchable".into());
        }
        if state & ROUTE_HEALTH_RETIRING != 0 {
            return Err("reservation teardown is retiring its mappings".into());
        }
        if state & ROUTE_HEALTH_POISONED == 0 {
            return Ok(());
        }
        let reason = self
            .reason
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
            .unwrap_or_else(|| "reservation health was invalidated".to_string());
        Err(reason)
    }

    pub(super) fn validate_identity(
        &self,
        executor: ExecutorInstanceId,
        device_ordinal: u32,
        reservation_generation: u64,
    ) -> Result<RouteReservationIdentity, String> {
        let Some(identity) = self.identity else {
            return Err(
                "reservation health has no provider/executor/artifact/device/generation identity; \
                 rebuild the executor"
                    .to_string(),
            );
        };
        if identity.executor != executor
            || identity.device_ordinal != device_ordinal
            || identity.reservation_generation != reservation_generation
        {
            return Err(format!(
                "reservation generation {} belongs to executor {} on CUDA:{}, not executor {} on \
                 CUDA:{} generation {}",
                identity.reservation_generation,
                identity.executor.get(),
                identity.device_ordinal,
                executor.get(),
                device_ordinal,
                reservation_generation
            ));
        }
        Ok(identity)
    }

    pub(crate) fn validate_artifact_scope(
        &self,
        provider: ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        artifact_generation: ExecutorArtifactGeneration,
        device_ordinal: u32,
    ) -> Result<(), String> {
        let identity = self.identity.ok_or_else(|| {
            "reservation health has no provider/executor/artifact/device/generation identity; \
             rebuild the executor"
                .to_string()
        })?;
        if identity.provider != provider
            || identity.executor != executor
            || identity.artifact_generation != artifact_generation
            || identity.device_ordinal != device_ordinal
        {
            return Err(format!(
                "reservation belongs to provider {} executor {} artifact generation {} on CUDA:{}, \
                 not provider {} executor {} artifact generation {} on CUDA:{}",
                identity.provider.get(),
                identity.executor.get(),
                identity.artifact_generation.get(),
                identity.device_ordinal,
                provider.get(),
                executor.get(),
                artifact_generation.get(),
                device_ordinal,
            ));
        }
        Ok(())
    }

    pub(crate) fn acquire_use(
        self: &Arc<Self>,
        executor: ExecutorInstanceId,
        device_ordinal: u32,
        reservation_generation: u64,
    ) -> Result<RouteReservationUseGuard, String> {
        let identity = self.validate_identity(executor, device_ordinal, reservation_generation)?;
        self.acquire_use_identity(identity)
    }

    pub(super) fn acquire_use_identity(
        self: &Arc<Self>,
        identity: RouteReservationIdentity,
    ) -> Result<RouteReservationUseGuard, String> {
        if self.identity != Some(identity) {
            return Err(
                "baked route-reservation identity no longer matches its health owner".into(),
            );
        }
        loop {
            let state = self.lifecycle.load(Ordering::Acquire);
            if state & ROUTE_HEALTH_RETIRED != 0 {
                return Err(format!(
                    "reservation generation {} is retired; its mappings cannot be used",
                    identity.reservation_generation
                ));
            }
            if state & ROUTE_HEALTH_RETIRING != 0 {
                return Err(format!(
                    "reservation generation {} is retiring; no new launch may begin",
                    identity.reservation_generation
                ));
            }
            if state & ROUTE_HEALTH_POISONED != 0 {
                return Err(format!(
                    "reservation generation {} is poisoned: {}",
                    identity.reservation_generation,
                    self.ensure_usable().unwrap_err()
                ));
            }
            if state & ROUTE_HEALTH_TRANSITIONING != 0 {
                return Err(format!(
                    "reservation generation {} is in an atomic group transition; retry after the \
                     request boundary completes",
                    identity.reservation_generation
                ));
            }
            let next = state.checked_add(ROUTE_HEALTH_USE).ok_or_else(|| {
                format!(
                    "reservation generation {} use counter overflowed",
                    identity.reservation_generation
                )
            })?;
            if self
                .lifecycle
                .compare_exchange_weak(state, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(RouteReservationUseGuard {
                    health: Arc::clone(self),
                });
            }
        }
    }

    pub(crate) fn begin_transition(
        self: &Arc<Self>,
    ) -> Result<RouteReservationTransitionGuard, String> {
        match self.lifecycle.compare_exchange(
            0,
            ROUTE_HEALTH_TRANSITIONING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(RouteReservationTransitionGuard {
                health: Arc::clone(self),
                completed: false,
            }),
            Err(state) if state & ROUTE_HEALTH_POISONED != 0 => self
                .ensure_usable()
                .map(|_| unreachable!("poisoned reservation unexpectedly reported usable")),
            Err(state) if state & ROUTE_HEALTH_TRANSITIONING != 0 => {
                Err("another route-bank group transition is already active".to_string())
            }
            Err(state) if state & ROUTE_HEALTH_RETIRED != 0 => {
                Err("route-bank reservation is retired".to_string())
            }
            Err(state) if state & ROUTE_HEALTH_RETIRING != 0 => {
                Err("route-bank reservation teardown is in progress".to_string())
            }
            Err(state) => Err(format!(
                "{} reservation-backed dispatch/replay lease(s) are still active",
                state / ROUTE_HEALTH_USE
            )),
        }
    }

    pub(crate) fn begin_retirement(&self) -> RouteReservationRetirementStart {
        loop {
            let state = self.lifecycle.load(Ordering::Acquire);
            if state & ROUTE_HEALTH_RETIRED != 0 {
                return RouteReservationRetirementStart::Retired;
            }
            if state & ROUTE_HEALTH_RETIRING != 0 {
                return RouteReservationRetirementStart::AlreadyRetiring;
            }
            if self
                .lifecycle
                .compare_exchange_weak(
                    state,
                    state | ROUTE_HEALTH_RETIRING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            self.retirement_counters
                .retirements_started
                .fetch_add(1, Ordering::AcqRel);
            return RouteReservationRetirementStart::Started;
        }
    }

    pub(crate) fn install_retirement_cleanup(
        &self,
        cleanup: Box<dyn RouteReservationRetirementCleanup>,
    ) {
        let state = self.lifecycle.load(Ordering::Acquire);
        if state / ROUTE_HEALTH_USE != 0 || state & ROUTE_HEALTH_TRANSITIONING != 0 {
            self.retirement_counters
                .deferred_cleanups
                .fetch_add(1, Ordering::AcqRel);
        }
        let mut slot = self
            .retirement_cleanup
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.is_some() {
            self.mark_unusable(
                "reservation retirement attempted to install cleanup ownership twice".to_string(),
            );
            return;
        }
        *slot = Some(cleanup);
        drop(slot);
        self.try_schedule_retirement_cleanup();
    }

    pub(super) fn try_schedule_retirement_cleanup(&self) {
        let state = self.lifecycle.load(Ordering::Acquire);
        if state & ROUTE_HEALTH_RETIRING == 0
            || state & ROUTE_HEALTH_RETIRED != 0
            || state / ROUTE_HEALTH_USE != 0
            || state & ROUTE_HEALTH_TRANSITIONING != 0
        {
            return;
        }
        let cleanup = {
            let mut slot = self
                .retirement_cleanup
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let state = self.lifecycle.load(Ordering::Acquire);
            if state & ROUTE_HEALTH_RETIRING == 0
                || state & ROUTE_HEALTH_RETIRED != 0
                || state / ROUTE_HEALTH_USE != 0
                || state & ROUTE_HEALTH_TRANSITIONING != 0
            {
                return;
            }
            slot.take()
        };
        let Some(cleanup) = cleanup else {
            return;
        };
        self.retirement_counters
            .cleanups_scheduled
            .fetch_add(1, Ordering::AcqRel);
        cleanup.schedule();
    }

    pub(crate) fn complete_retirement(&self) {
        let poisoned = self.lifecycle.load(Ordering::Acquire) & ROUTE_HEALTH_POISONED;
        self.lifecycle
            .store(poisoned | ROUTE_HEALTH_RETIRED, Ordering::Release);
        self.retirement_counters.record_cleanup_executed();
    }

    pub(crate) fn retirement_status(&self) -> (bool, bool) {
        let state = self.lifecycle.load(Ordering::Acquire);
        (
            state & ROUTE_HEALTH_RETIRING != 0,
            state & ROUTE_HEALTH_RETIRED != 0,
        )
    }
}

#[derive(Clone)]
pub struct RouteReservationAuthorities {
    pub catalogs: HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog>,
    pub allocators: HashMap<ValueId, Arc<crate::vmm_allocator::CudaVmmAllocator>>,
    pub device_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
    pub host_pool: Arc<onnx_runtime_cuda_memory::virtual_memory::PhysicalHandlePool>,
    pub groups: Vec<onnx_runtime_ep_api::ExpertWeightGroup>,
    pub(crate) health: Arc<RouteReservationHealth>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteBankReservationReject {
    NoPhysicalAdmission,
    NoDeferredReleaseQueue,
    NoBanks,
    BlockQuantizedMoeUnavailable {
        node: NodeId,
    },
    MissingFinalizedMember {
        node: NodeId,
        value: ValueId,
    },
    UnexpectedFinalizedMember {
        node: NodeId,
        value: ValueId,
    },
    DuplicateValue {
        value: ValueId,
    },
    OverlappingExternalRange {
        first: ValueId,
        second: ValueId,
        start: usize,
        end: usize,
    },
    NonPageable {
        value: ValueId,
    },
    IdentityMismatch {
        value: ValueId,
        reason: String,
    },
    InconsistentExpertCount {
        node: NodeId,
    },
    InvalidDeviceOrdinal {
        ordinal: i32,
    },
    DeviceMismatch {
        expected: onnx_runtime_memory_api::DeviceKey,
        actual: onnx_runtime_memory_api::DeviceKey,
    },
    GranularityMismatch {
        device: usize,
        host: usize,
    },
    UnalignedExpertRange {
        value: ValueId,
        expert: usize,
        offset: usize,
        len: usize,
        granularity: usize,
    },
    ExistingReservationMismatch {
        reason: String,
    },
    Materialization {
        value: ValueId,
        reason: String,
    },
    Reservation(String),
}

impl std::fmt::Display for RouteBankReservationReject {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPhysicalAdmission => {
                write!(formatter, "weight residency has no VMM physical admission")
            }
            Self::NoDeferredReleaseQueue => {
                write!(
                    formatter,
                    "weight residency has no deferred reservation queue"
                )
            }
            Self::NoBanks => write!(formatter, "no finalized routed expert banks"),
            Self::BlockQuantizedMoeUnavailable { node } => write!(
                formatter,
                "BlockQuantizedMoE bank {node:?} has no finalized production telemetry/catalog contract"
            ),
            Self::MissingFinalizedMember { node, value } => {
                write!(
                    formatter,
                    "bank {node:?} is missing finalized member {value:?}"
                )
            }
            Self::UnexpectedFinalizedMember { node, value } => write!(
                formatter,
                "bank {node:?} contains unexpected finalized member {value:?}"
            ),
            Self::DuplicateValue { value } => {
                write!(
                    formatter,
                    "bank value {value:?} appears in more than one group"
                )
            }
            Self::OverlappingExternalRange {
                first,
                second,
                start,
                end,
            } => write!(
                formatter,
                "bank values {first:?} and {second:?} overlap external bytes {start}..{end}"
            ),
            Self::NonPageable { value } => {
                write!(formatter, "bank value {value:?} is not expert-pageable")
            }
            Self::IdentityMismatch { value, reason } => {
                write!(
                    formatter,
                    "bank value {value:?} identity mismatch: {reason}"
                )
            }
            Self::InconsistentExpertCount { node } => {
                write!(formatter, "bank {node:?} members disagree on expert count")
            }
            Self::InvalidDeviceOrdinal { ordinal } => {
                write!(formatter, "invalid CUDA device ordinal {ordinal}")
            }
            Self::DeviceMismatch { expected, actual } => write!(
                formatter,
                "route-bank reservation device mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::GranularityMismatch { device, host } => write!(
                formatter,
                "device granularity {device} differs from host-NUMA granularity {host}"
            ),
            Self::UnalignedExpertRange {
                value,
                expert,
                offset,
                len,
                granularity,
            } => write!(
                formatter,
                "bank value {value:?} expert {expert} range {offset}..{} is not aligned to VMM granularity {granularity}",
                offset.saturating_add(*len)
            ),
            Self::ExistingReservationMismatch { reason } => {
                write!(formatter, "existing route reservation mismatch: {reason}")
            }
            Self::Materialization { value, reason } => {
                write!(
                    formatter,
                    "bank value {value:?} materialization failed: {reason}"
                )
            }
            Self::Reservation(reason) => write!(formatter, "route reservation failed: {reason}"),
        }
    }
}

pub(super) fn validate_existing_route_reservations(
    set: &RouteReservationSet,
    banks: &[FinalizedExpertBank],
    device_ordinal: i32,
) -> Result<(), String> {
    let groups: Vec<_> = banks
        .iter()
        .filter(|bank| bank.lazy_members().is_some())
        .map(|bank| bank.group().clone())
        .collect();
    if set.groups != groups {
        return Err("expert-bank topology differs from the installed reservation set".into());
    }
    let member_count = banks
        .iter()
        .map(|bank| bank.lazy_members().unwrap_or(&[]).len())
        .sum::<usize>();
    if set.by_key.len() != member_count {
        return Err(format!(
            "installed reservation has {} values, finalized banks have {member_count}",
            set.by_key.len()
        ));
    }
    let expected_device = onnx_runtime_memory_api::DeviceKey::device(device_ordinal as u32);
    for member in banks
        .iter()
        .flat_map(|bank| bank.lazy_members().unwrap_or(&[]))
    {
        let Some(existing) = set.by_key.get(&(member.value.0 as u64)) else {
            return Err(format!(
                "finalized value {:?} has no installed reservation",
                member.value
            ));
        };
        if existing.identity.value != member.value
            || existing.identity.external_path != member.external_path
            || existing.identity.weight.boundary != member.weight.boundary
            || existing.identity.weight.dtype != member.weight.dtype
            || existing.identity.weight.shape != member.weight.shape
            || existing.identity.weight.regions != member.weight.regions
            || existing.identity.catalog != member.catalog
            || existing.len != member.catalog.tensor_len()
        {
            return Err(format!(
                "finalized value {:?} differs from its installed property identity",
                member.value
            ));
        }
        if existing.allocator.device_key() != expected_device {
            return Err(format!(
                "finalized value {:?} reservation is on {:?}, expected {expected_device:?}",
                member.value,
                existing.allocator.device_key()
            ));
        }
    }
    Ok(())
}
