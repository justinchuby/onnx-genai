use std::{fmt, sync::Arc};

use nxrt_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
use nxrt_memory_governor::{
    HolderId, LeaseLedger, LedgerGovernor, MappedAllowance, MappedGrowthGrant, MappedGrowthMetrics,
    MappedHolderRegistration, MemoryAuthorityId, MemoryGovernor, MemoryLease, ProcessMemoryManager,
    ReclaimableMappedHolder,
};
use nxrt_scheduler::{GovernorSnapshot, ResourceLimit, TierSnapshot};

/// Physical-device compatibility domain for a shared device memory authority.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DeviceCompatibilityDomain {
    Host,
    Cuda(u32),
    Accelerator { backend: String, index: u32 },
}

impl DeviceCompatibilityDomain {
    pub(crate) fn device_key(&self) -> DeviceKey {
        match self {
            Self::Host => DeviceKey::HOST,
            Self::Cuda(index) | Self::Accelerator { index, .. } => DeviceKey::device(*index),
        }
    }
}

impl fmt::Display for DeviceCompatibilityDomain {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Host => formatter.write_str("host"),
            Self::Cuda(index) => write!(formatter, "cuda:{index}"),
            Self::Accelerator { backend, index } => write!(formatter, "{backend}:{index}"),
        }
    }
}

/// One canonical pair of Host/Disk books. A serving provider retains and
/// returns this authority for every model/worker; standalone policies can
/// explicitly retain separate authorities. Cloning never creates a budget.
#[derive(Debug, Clone)]
pub struct HostMemoryAuthority {
    local: LedgerGovernor,
}
impl HostMemoryAuthority {
    pub fn new(host_bytes: u64, disk_bytes: u64) -> Self {
        Self {
            local: LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                host_bytes,
                disk_bytes,
            )),
        }
    }
    pub fn host_limit(&self) -> u64 {
        self.local.ledger().limit(Tier::Host)
    }
    pub fn disk_limit(&self) -> u64 {
        self.local.ledger().limit(Tier::Disk)
    }
    pub fn host_authority_id(&self) -> MemoryAuthorityId {
        self.local.authority_id(Tier::Host)
    }
    pub fn disk_authority_id(&self) -> MemoryAuthorityId {
        self.local.authority_id(Tier::Disk)
    }
    pub(crate) fn governor(&self) -> LedgerGovernor {
        self.local.clone()
    }
}

/// One device-tier ledger and its stable authority identity.
#[derive(Debug, Clone)]
pub struct DeviceMemoryAuthority {
    domain: DeviceCompatibilityDomain,
    governor: LedgerGovernor,
}

impl DeviceMemoryAuthority {
    pub fn new(domain: DeviceCompatibilityDomain, limit_bytes: u64) -> Self {
        let ledger = LeaseLedger::new_for_device(domain.device_key(), limit_bytes, 0, 0);
        Self {
            domain,
            governor: LedgerGovernor::new(ledger),
        }
    }

    pub fn domain(&self) -> &DeviceCompatibilityDomain {
        &self.domain
    }

    pub fn authority_id(&self) -> MemoryAuthorityId {
        self.governor.authority_id(Tier::Device)
    }

    pub fn limit_bytes(&self) -> u64 {
        self.governor.ledger().limit(Tier::Device)
    }

    pub fn used_bytes(&self) -> u64 {
        self.governor.used(Tier::Device)
    }

    pub fn headroom_bytes(&self) -> u64 {
        self.governor.available(Tier::Device)
    }

    pub fn growth_metrics(&self) -> MappedGrowthMetrics {
        self.governor.mapped_growth_metrics().unwrap_or_default()
    }

    fn pause_reconfiguration(&self) -> nxrt_memory_governor::LeaseLimitGuard<'_> {
        self.governor.ledger().pause_claims(Tier::Device)
    }

    fn pause_mapped_growth(
        &self,
    ) -> Result<nxrt_memory_governor::MappedGrowthOperationGuard, MemoryError> {
        self.governor.pause_mapped_growth()
    }

    fn trim_unmapped_bytes(&self, bytes: u64) -> anyhow::Result<u64> {
        #[cfg(feature = "native-cuda")]
        {
            nxrt_cuda_memory::virtual_memory::trim_physical_handle_pools(self.authority_id(), bytes)
                .map_err(anyhow::Error::new)
        }

        #[cfg(not(feature = "native-cuda"))]
        {
            let _ = bytes;
            Ok(0)
        }
    }

    fn releasable_unmapped_bytes(&self) -> u64 {
        #[cfg(feature = "native-cuda")]
        {
            nxrt_cuda_memory::virtual_memory::pooled_unmapped_bytes_for_authority(
                self.authority_id(),
            )
        }

        #[cfg(not(feature = "native-cuda"))]
        {
            0
        }
    }

    #[cfg(feature = "native-cuda")]
    fn physical_pool_operation_gate(&self) -> std::sync::Arc<std::sync::RwLock<()>> {
        nxrt_cuda_memory::virtual_memory::physical_pool_authority_gate(self.authority_id())
    }

    /// Lower the device limit after releasing any retained, unmapped CUDA
    /// handles. Mapped or otherwise leased bytes make the shrink fail without
    /// changing the old limit.
    pub fn try_set_limit_bytes(&self, bytes: u64) -> anyhow::Result<()> {
        let _mapped_growth = self.governor.pause_mapped_growth()?;
        let guard = self.pause_reconfiguration();
        #[cfg(feature = "native-cuda")]
        let pool_gate = self.physical_pool_operation_gate();
        #[cfg(feature = "native-cuda")]
        let _pool_operations = pool_gate
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let used = guard.used();
        if used > bytes {
            self.trim_unmapped_bytes(used - bytes)?;
        }
        if let Err(remaining) = guard.try_set_limit(bytes) {
            anyhow::bail!(
                "cannot satisfy lowered resource limit of {bytes} bytes: {} currently has \
                 {remaining} mapped or otherwise leased bytes",
                self.domain
            );
        }
        Ok(())
    }

    /// Apply a device limit policy to a set of distinct memory authorities.
    ///
    /// Resolve real device capacities and finish preflight on every ledger
    /// before trimming any pool. Leave unmeasured fractional limits unchanged.
    pub fn reconfigure_all<'a>(
        authorities: impl IntoIterator<Item = &'a Self>,
        limit: ResourceLimit,
    ) -> anyhow::Result<()> {
        let mut ordered: Vec<_> = authorities.into_iter().collect();
        // Use a stable lock order even when independent ledgers share a device.
        ordered.sort_by_cached_key(|authority| {
            (
                authority.domain().to_string(),
                authority.authority_id().to_string(),
            )
        });
        for pair in ordered.windows(2) {
            anyhow::ensure!(
                pair[0].authority_id() != pair[1].authority_id(),
                "duplicate device memory authority {}; supply each ledger only once before applying a limit",
                pair[0].authority_id()
            );
        }
        let resolved_limits = ordered
            .iter()
            .map(|authority| {
                let cuda_device_index = match authority.domain() {
                    DeviceCompatibilityDomain::Cuda(index) => Some(*index),
                    DeviceCompatibilityDomain::Host
                    | DeviceCompatibilityDomain::Accelerator { .. } => None,
                };
                crate::resolve_device_vram_limit_bytes(limit, cuda_device_index)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let _mapped_growth = ordered
            .iter()
            .map(|authority| authority.pause_mapped_growth())
            .collect::<Result<Vec<_>, _>>()?;
        let guards = ordered
            .iter()
            .map(|authority| authority.pause_reconfiguration())
            .collect::<Vec<_>>();
        #[cfg(feature = "native-cuda")]
        let pool_gates = ordered
            .iter()
            .map(|authority| authority.physical_pool_operation_gate())
            .collect::<Vec<_>>();
        #[cfg(feature = "native-cuda")]
        let _pool_operations = pool_gates
            .iter()
            .map(|gate| {
                gate.write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect::<Vec<_>>();
        let mut trim_plan = Vec::with_capacity(ordered.len());
        for ((authority, guard), resolved) in ordered.iter().zip(&guards).zip(&resolved_limits) {
            let Some(resolved) = *resolved else {
                trim_plan.push(None);
                continue;
            };
            let used = guard.used();
            let required = used.saturating_sub(resolved);
            let releasable = authority.releasable_unmapped_bytes();
            anyhow::ensure!(
                required <= releasable,
                "cannot satisfy lowered resource limit of {resolved} bytes: {} has {used} \
                 leased bytes but only {releasable} pooled-unmapped bytes are releasable",
                authority.domain()
            );
            trim_plan.push(Some(required));
        }
        for (((authority, guard), required), resolved) in ordered
            .iter()
            .zip(&guards)
            .zip(trim_plan)
            .zip(&resolved_limits)
        {
            let (Some(required), Some(resolved)) = (required, *resolved) else {
                continue;
            };
            let released = authority.trim_unmapped_bytes(required)?;
            anyhow::ensure!(
                released >= required && guard.used() <= resolved,
                "could not complete lowered resource limit of {resolved} bytes for {}: \
                 planned to release {required} pooled bytes, released {released}, and {} \
                 bytes remain leased; device limits remain unchanged",
                authority.domain(),
                guard.used()
            );
        }
        for ((authority, guard), resolved) in ordered.iter().zip(&guards).zip(resolved_limits) {
            if let Some(resolved) = resolved {
                guard.try_set_limit(resolved).map_err(|remaining| {
                    anyhow::anyhow!(
                        "cannot apply preflighted limit {resolved} bytes to {}: {remaining} bytes remain leased",
                        authority.domain()
                    )
                })?;
            }
        }
        Ok(())
    }
}

impl MemoryGovernor for DeviceMemoryAuthority {
    fn pressure_registry(&self, tier: Tier) -> Option<nxrt_memory_governor::PressureRegistry> {
        self.governor.pressure_registry(tier)
    }

    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.governor.authority_id(tier)
    }

    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.governor.reserve(tier, bytes, role, holder)
    }

    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: nxrt_memory_governor::CapacityRange,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<Option<MemoryLease>, MemoryError> {
        self.governor
            .try_reserve_range(tier, capacity, role, holder)
    }

    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.governor.record_committed(tier, bytes, role, holder)
    }

    fn reserve_mapped_allowance(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MappedAllowance, MemoryError> {
        self.governor
            .reserve_mapped_allowance(tier, bytes, role, holder)
    }

    fn register_reclaimable_mapped_holder(
        &self,
        holder: &Arc<dyn ReclaimableMappedHolder>,
    ) -> Result<MappedHolderRegistration, MemoryError> {
        self.governor.register_reclaimable_mapped_holder(holder)
    }

    fn prepare_mapped_growth(
        &self,
        requester: &MappedAllowance,
        bytes: u64,
    ) -> Result<MappedGrowthGrant, MemoryError> {
        self.governor.prepare_mapped_growth(requester, bytes)
    }

    fn mapped_growth_metrics(&self) -> Option<MappedGrowthMetrics> {
        self.governor.mapped_growth_metrics()
    }

    fn available(&self, tier: Tier) -> u64 {
        self.governor.available(tier)
    }

    fn oversubscribed_bytes(&self, tier: Tier) -> u64 {
        self.governor.oversubscribed_bytes(tier)
    }

    fn used(&self, tier: Tier) -> u64 {
        self.governor.used(tier)
    }
}

/// Server-owned factory for device authorities.
///
/// Standalone callers omit this provider and retain the historical behavior:
/// every engine constructs a unique device ledger.
pub trait MemoryAuthorityProvider: Send + Sync {
    /// One process manager shared by every authority/context this provider
    /// creates. The manager coordinates identity and transactions; authorities
    /// remain the budget-policy owners.
    fn process_memory_manager(&self) -> ProcessMemoryManager;

    /// Resolve the actual Host/Disk budget owner before planning/loading any
    /// payload. Shared serving policies must retain this authority, not merely
    /// return the same process-manager identity with fresh per-worker budgets.
    fn host_authority(
        &self,
        host_bytes: u64,
        disk_bytes: u64,
    ) -> anyhow::Result<HostMemoryAuthority>;

    fn validate_limit(
        &self,
        domain: &DeviceCompatibilityDomain,
        requested: ResourceLimit,
    ) -> anyhow::Result<()>;

    fn authority(
        &self,
        domain: &DeviceCompatibilityDomain,
        resolved_limit_bytes: u64,
    ) -> anyhow::Result<DeviceMemoryAuthority>;
}

pub(crate) type SharedMemoryAuthorityProvider = Arc<dyn MemoryAuthorityProvider>;

/// Engine view of the device and Host/Disk authorities selected by its provider.
#[derive(Debug, Clone)]
pub(crate) struct EngineMemoryGovernor {
    device: DeviceMemoryAuthority,
    local: LedgerGovernor,
}

impl EngineMemoryGovernor {
    pub(crate) fn new(device: DeviceMemoryAuthority, host_bytes: u64, disk_bytes: u64) -> Self {
        Self::with_local(
            device,
            LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                host_bytes,
                disk_bytes,
            )),
        )
    }

    /// Assemble the device view without replacing pre-admitted Host/Disk books.
    pub(crate) fn with_local(device: DeviceMemoryAuthority, local: LedgerGovernor) -> Self {
        Self { device, local }
    }

    pub(crate) fn device_authority(&self) -> DeviceMemoryAuthority {
        self.device.clone()
    }

    fn governor(&self, tier: Tier) -> &LedgerGovernor {
        match tier {
            Tier::Device => &self.device.governor,
            Tier::Host | Tier::Disk => &self.local,
        }
    }

    fn limit(&self, tier: Tier) -> u64 {
        match tier {
            Tier::Device => self.device.limit_bytes(),
            Tier::Host | Tier::Disk => self.local.ledger().limit(tier),
        }
    }
}

/// Read-only live view of the shared memory ledgers used by all model workers.
///
/// Cloning this handle does not create a budget. It keeps the same device,
/// host, and disk authorities reachable so server snapshots can report worker
/// allocation and release without asking any particular worker to execute.
#[derive(Debug, Clone)]
pub struct EngineMemoryAccounting {
    memory: EngineMemoryGovernor,
}

impl EngineMemoryAccounting {
    pub(crate) fn new(memory: EngineMemoryGovernor) -> Self {
        Self { memory }
    }

    /// Replace the tier usage in a governor snapshot with current shared-ledger
    /// values. Configuration and derived-policy fields remain the worker-0
    /// baseline because they are identical across the supported worker pool.
    pub fn refresh_snapshot(&self, snapshot: &mut GovernorSnapshot) {
        snapshot.vram = self.tier_snapshot(Tier::Device);
        snapshot.host_ram = self.tier_snapshot(Tier::Host);
        if let Some(disk) = snapshot.disk_spill.as_mut() {
            *disk = self.tier_snapshot(Tier::Disk);
        }
        if snapshot.resolved_limits.vram_bytes.is_some() {
            snapshot.resolved_limits.vram_bytes = Some(snapshot.vram.limit);
        }
    }

    /// Current aggregate device-tier usage for this authority.
    pub fn device_snapshot(&self) -> TierSnapshot {
        self.tier_snapshot(Tier::Device)
    }

    /// Current aggregate host-tier usage and headroom for this authority.
    pub fn host_snapshot(&self) -> TierSnapshot {
        self.tier_snapshot(Tier::Host)
    }

    /// Stable identity of the shared device authority.
    pub fn host_authority_id(&self) -> MemoryAuthorityId {
        self.memory.authority_id(Tier::Host)
    }

    pub fn disk_authority_id(&self) -> MemoryAuthorityId {
        self.memory.authority_id(Tier::Disk)
    }

    pub fn device_authority_id(&self) -> MemoryAuthorityId {
        self.memory.device_authority().authority_id()
    }

    fn tier_snapshot(&self, tier: Tier) -> TierSnapshot {
        let used = self.memory.used(tier);
        let limit = self.memory.limit(tier);
        TierSnapshot {
            used,
            limit,
            headroom: limit.saturating_sub(used),
        }
    }
}

impl MemoryGovernor for EngineMemoryGovernor {
    fn pressure_registry(&self, tier: Tier) -> Option<nxrt_memory_governor::PressureRegistry> {
        self.governor(tier).pressure_registry(tier)
    }

    fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
        self.governor(tier).authority_id(tier)
    }

    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.governor(tier).reserve(tier, bytes, role, holder)
    }

    fn try_reserve_range(
        &self,
        tier: Tier,
        capacity: nxrt_memory_governor::CapacityRange,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<Option<MemoryLease>, MemoryError> {
        self.governor(tier)
            .try_reserve_range(tier, capacity, role, holder)
    }

    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.governor(tier)
            .record_committed(tier, bytes, role, holder)
    }

    fn reserve_mapped_allowance(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MappedAllowance, MemoryError> {
        self.governor(tier)
            .reserve_mapped_allowance(tier, bytes, role, holder)
    }

    fn register_reclaimable_mapped_holder(
        &self,
        holder: &Arc<dyn ReclaimableMappedHolder>,
    ) -> Result<MappedHolderRegistration, MemoryError> {
        self.device.register_reclaimable_mapped_holder(holder)
    }

    fn prepare_mapped_growth(
        &self,
        requester: &MappedAllowance,
        bytes: u64,
    ) -> Result<MappedGrowthGrant, MemoryError> {
        self.device.prepare_mapped_growth(requester, bytes)
    }

    fn mapped_growth_metrics(&self) -> Option<MappedGrowthMetrics> {
        self.device.mapped_growth_metrics()
    }

    fn available(&self, tier: Tier) -> u64 {
        self.governor(tier).available(tier)
    }

    fn oversubscribed_bytes(&self, tier: Tier) -> u64 {
        self.governor(tier).oversubscribed_bytes(tier)
    }

    fn used(&self, tier: Tier) -> u64 {
        self.governor(tier).used(tier)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconfigure_all_rejects_duplicate_authorities_before_pausing_claims() {
        let authority = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Host, 100);
        let same_ledger = authority.clone();
        let error = DeviceMemoryAuthority::reconfigure_all(
            [&authority, &same_ledger],
            ResourceLimit::Bytes(50),
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("duplicate device memory authority")
        );
        assert_eq!(authority.limit_bytes(), 100);
    }

    #[cfg(feature = "native-cuda")]
    #[test]
    fn failed_multi_device_preflight_does_not_trim_an_earlier_pool() {
        use nxrt_cuda_memory::virtual_memory::{CudaVirtualBacking, PhysicalHandlePool};
        use nxrt_virtual_memory::ReservationBacking;

        let runtime = nxrt_ep_cuda::runtime::CudaRuntime::new(0).expect("CUDA device");
        let context = runtime.cuda_context();
        let probe = CudaVirtualBacking::new(Arc::clone(&context), 0);
        let granule = probe.granularity() as u64;
        let initial_limit = granule * 4;
        let first = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Cuda(0), initial_limit);
        let second = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Cuda(1), initial_limit);
        let pool = PhysicalHandlePool::get_or_create(
            context,
            0,
            (granule * 2) as usize,
            &first,
            HolderId::new(10),
            MemoryRole::Weights,
        )
        .expect("first-device pool");
        let stats = pool.stats();
        let backing = CudaVirtualBacking::with_physical_pool(pool);
        let mut reservation = backing
            .reserve((granule * 2) as usize)
            .expect("reservation");
        backing
            .commit(&mut reservation, 0, (granule * 2) as usize)
            .expect("commit pooled bytes");
        backing
            .release(&mut reservation, 0, (granule * 2) as usize)
            .expect("return pooled bytes");
        let _mapped_second = second
            .reserve(
                Tier::Device,
                granule * 2,
                MemoryRole::Weights,
                HolderId::new(11),
            )
            .expect("non-releasable second-device bytes");
        let before = stats.snapshot();

        DeviceMemoryAuthority::reconfigure_all([&first, &second], ResourceLimit::Bytes(granule))
            .expect_err("second device prevents shrink");
        let after = stats.snapshot();
        assert_eq!(after.releases, before.releases);
        assert_eq!(after.creates, before.creates);
        assert_eq!(after.pooled_unmapped_bytes, before.pooled_unmapped_bytes);
        assert_eq!(first.used_bytes(), granule * 2);
        assert_eq!(first.limit_bytes(), initial_limit);
        assert_eq!(second.limit_bytes(), initial_limit);
    }

    #[test]
    fn host_kv_growth_uses_the_host_pressure_capability_without_touching_device_or_other_engine_books()
     {
        use std::sync::{
            Mutex,
            atomic::{AtomicUsize, Ordering},
        };
        struct Idle {
            payload: Mutex<Option<(Vec<u8>, MemoryLease)>>,
            calls: AtomicUsize,
        }
        impl nxrt_memory_governor::PressureResponder for Idle {
            fn on_pressure(&self, tier: Tier, _want: u64) -> Result<u64, MemoryError> {
                assert_eq!(tier, Tier::Host);
                self.calls.fetch_add(1, Ordering::Relaxed);
                let retired = self.payload.lock().unwrap().take();
                let bytes = retired.as_ref().map_or(0, |payload| payload.0.len() as u64);
                drop(retired);
                Ok(bytes)
            }
        }
        let device = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Host, 100);
        let first = EngineMemoryGovernor::new(device.clone(), 16, 8);
        let second = EngineMemoryGovernor::new(device, 16, 8);
        let idle = Arc::new(Idle {
            payload: Mutex::new(Some((
                vec![1; 16],
                first
                    .reserve(Tier::Host, 16, MemoryRole::Weights, HolderId::new(1))
                    .unwrap(),
            ))),
            calls: AtomicUsize::new(0),
        });
        let registry = first.pressure_registry(Tier::Host).unwrap();
        registry
            .validate(first.authority_id(Tier::Host), Tier::Host)
            .unwrap();
        assert!(
            registry
                .validate(second.authority_id(Tier::Host), Tier::Host)
                .is_err()
        );
        let responder: Arc<dyn nxrt_memory_governor::PressureResponder> = idle.clone();
        let _registration = registry.register(&responder).unwrap();
        let other = second
            .reserve(Tier::Host, 16, MemoryRole::KvCache, HolderId::new(2))
            .unwrap();
        let device = first
            .reserve(Tier::Device, 100, MemoryRole::Weights, HolderId::new(3))
            .unwrap();
        let mut kv = first
            .reserve(Tier::Host, 0, MemoryRole::KvCache, HolderId::new(2))
            .unwrap();
        kv.grow(8).unwrap();
        assert_eq!(kv.bytes(), 8);
        assert_eq!(idle.calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.used(Tier::Host), 8);
        assert_eq!(second.used(Tier::Host), 16);
        assert_eq!(first.used(Tier::Device), 100);
        drop(kv);
        drop(other);
        drop(device);
        assert_eq!(first.used(Tier::Host), 0);
        assert_eq!(second.used(Tier::Host), 0);
        assert_eq!(first.used(Tier::Device), 0);
    }

    #[test]
    fn per_tier_governor_identity_matches_the_lease_accounting_books() {
        let first = EngineMemoryGovernor::new(
            DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Host, 100),
            100,
            80,
        );
        let cloned = first.clone();
        for tier in Tier::ALL {
            assert_eq!(first.authority_id(tier), cloned.authority_id(tier));
            let allowance = first
                .reserve_mapped_allowance(tier, 0, MemoryRole::Weights, HolderId::new(1))
                .unwrap();
            assert_eq!(
                first.authority_id(tier),
                allowance.authority(),
                "mapped tier={tier:?}"
            );
            let lease = first
                .reserve(tier, 0, MemoryRole::Weights, HolderId::new(1))
                .unwrap();
            assert_eq!(
                Some(first.authority_id(tier)),
                lease.authority_id(),
                "tier={tier:?}"
            );
        }
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn shared_device_keeps_cpu_host_grants_on_separate_books() {
        let device = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Host, 100);
        let first = EngineMemoryGovernor::new(device.clone(), 100, 80);
        let second = EngineMemoryGovernor::new(device, 100, 80);
        let holder = HolderId::new(13);
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(
            nxrt_ep_cpu::DerivedWeightMemory::governed(&first, holder).unwrap(),
            nxrt_ep_cpu::CpuWeightCacheLimits {
                expert_bytes: 8,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(resources.has_governed_weights());
        assert_eq!(
            first.used(Tier::Host),
            0,
            "an idle retention ceiling reserves no RAM"
        );
        assert_ne!(
            first.authority_id(Tier::Host),
            second.authority_id(Tier::Host)
        );
        let active = first
            .reserve(Tier::Host, 8, MemoryRole::Weights, holder)
            .unwrap();
        assert_eq!(first.used(Tier::Host), 8);
        assert_eq!(second.used(Tier::Host), 0);
        drop(active);
        assert_eq!(first.used(Tier::Host), 0);
    }

    #[test]
    fn shared_authority_combines_headroom_and_releases_per_lease() {
        let authority = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Cuda(0), 100);
        let first = authority
            .reserve(Tier::Device, 40, MemoryRole::Weights, HolderId::new(1))
            .unwrap();
        let second = authority
            .reserve(Tier::Device, 50, MemoryRole::KvCache, HolderId::new(2))
            .unwrap();

        assert_eq!(authority.used_bytes(), 90);
        assert_eq!(authority.headroom_bytes(), 10);
        assert!(
            authority
                .reserve(Tier::Device, 11, MemoryRole::Activation, HolderId::new(3))
                .is_err()
        );

        drop(first);
        assert_eq!(authority.used_bytes(), 50);
        assert_eq!(authority.headroom_bytes(), 50);
        drop(second);
        assert_eq!(authority.used_bytes(), 0);
    }

    #[test]
    fn cloned_engine_governors_share_host_and_disk_ceiling() {
        let first = EngineMemoryGovernor::new(
            DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Host, 100),
            100,
            80,
        );
        let second = first.clone();
        let accounting = EngineMemoryAccounting::new(first.clone());

        let device = second
            .reserve(Tier::Device, 20, MemoryRole::Weights, HolderId::new(0))
            .unwrap();
        let host = first
            .reserve(Tier::Host, 60, MemoryRole::KvCache, HolderId::new(1))
            .unwrap();
        assert!(
            second
                .reserve(Tier::Host, 41, MemoryRole::KvCache, HolderId::new(2))
                .is_err(),
            "workers must not each receive the full host-RAM budget"
        );
        let disk = second
            .reserve(Tier::Disk, 50, MemoryRole::KvCache, HolderId::new(3))
            .unwrap();
        assert!(
            first
                .reserve(Tier::Disk, 31, MemoryRole::KvCache, HolderId::new(4))
                .is_err(),
            "workers must not each receive the full disk-spill budget"
        );
        assert_eq!(accounting.tier_snapshot(Tier::Device).used, 20);
        assert_eq!(accounting.tier_snapshot(Tier::Host).used, 60);
        assert_eq!(accounting.tier_snapshot(Tier::Disk).used, 50);

        drop(device);
        drop(host);
        drop(disk);
        assert_eq!(accounting.tier_snapshot(Tier::Device).used, 0);
        assert_eq!(first.used(Tier::Host), 0);
        assert_eq!(second.used(Tier::Disk), 0);
    }

    #[test]
    fn compatibility_domains_receive_distinct_authorities() {
        let cuda0 = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Cuda(0), 100);
        let cuda1 = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Cuda(1), 100);
        let other = DeviceMemoryAuthority::new(
            DeviceCompatibilityDomain::Accelerator {
                backend: "webgpu".to_string(),
                index: 0,
            },
            100,
        );

        assert_ne!(cuda0.authority_id(), cuda1.authority_id());
        assert_ne!(cuda0.authority_id(), other.authority_id());
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn engine_cpu_workspace_range_uses_existing_host_books_and_leaves_device_untouched() {
        use nxrt_ep_api::ExecutionProvider;
        use nxrt_memory_governor::{CapacityRange, HostWorkspacePool, ProcessMemoryLimits};
        let device = DeviceMemoryAuthority::new(DeviceCompatibilityDomain::Cuda(0), 128);
        let memory = EngineMemoryGovernor::new(device.clone(), 48, 0);
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 96,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(memory.clone())).unwrap();
        assert_eq!(pool.authority_id(), Some(memory.authority_id(Tier::Host)));
        let weights =
            nxrt_ep_cpu::DerivedWeightMemory::governed(&memory, HolderId::new(7)).unwrap();
        let resources = nxrt_ep_cpu::CpuMemoryResources::new(weights, Default::default())
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
        let cpu = nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let loan = cpu
            .allocate_workspace(
                CapacityRange::new(16, 96).unwrap(),
                16,
                MemoryRole::Workspace { step_scoped: true },
            )
            .unwrap();
        assert_eq!(loan.len(), 48);
        assert_eq!(memory.used(Tier::Host), 48);
        assert_eq!(manager.process_used(Tier::Host), 48);
        assert_eq!(device.governor.used(Tier::Device), 0);
        cpu.deallocate_workspace(loan).unwrap();
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(memory.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}
