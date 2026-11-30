//! Coarse, synchronous Host workspace reuse over managed physical ownership.
//!
//! One checkout covers an execution's peak, not each kernel's temporary. Idle
//! slots retain their original charge. Growth replaces an idle slot before
//! admission; pressure releases only idle slots, outside every pool lock.
//! Device work with pending fences must keep its owner outside this Host pool.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use crate::{
    AllocationTransactionError, CapacityRange, ManagedAllocation, MemoryAuthorityId,
    PressureResponder, ProcessMemoryManager, RegisteredMemoryAuthority, RegisteredMemoryHolder,
    ScopedMemoryBinding,
};
use onnx_runtime_memory_api::{
    AllocationIdentity, AllocationReleaseOutcome, MemoryError, MemoryRole, Tier,
};

#[derive(Debug, thiserror::Error)]
pub enum WorkspacePoolError {
    #[error(
        "Host workspace rejects capacity {capacity:?} aligned to {alignment} for {role:?}; use nonempty addressable capacity bounds, power-of-two alignment and a Workspace role"
    )]
    InvalidRequest {
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
    },
    #[error(
        "Host workspace requires one Host domain, got authority {authority:?} ({authority_device:?}) and binding authority {binding_authority:?} ({binding_device:?}); bind both to the same registered Host authority"
    )]
    DomainMismatch {
        authority: crate::ProcessAuthorityId,
        binding_authority: crate::ProcessAuthorityId,
        authority_device: onnx_runtime_memory_api::DeviceKey,
        binding_device: onnx_runtime_memory_api::DeviceKey,
    },
    #[error("Host workspace transaction failed: {0}")]
    Transaction(#[from] AllocationTransactionError),
    #[error(
        "Host workspace release could not be prepared: {0}; the error retains its unchanged, funded allocation"
    )]
    ReleasePreparation(#[source] Box<crate::ManagedReleaseError>),
    #[error(
        "Host workspace {identity:?} release was incomplete ({outcome:?}); retained backing remains charged and cannot be reused"
    )]
    IncompleteRelease {
        identity: AllocationIdentity,
        outcome: Box<AllocationReleaseOutcome>,
    },
    #[error(
        "Host cold replacement requires an active backing mechanism, got {lifecycle:?}; retain the original owner and recreate or reactivate the Host resource domain"
    )]
    ColdReplacementUnavailable {
        lifecycle: onnx_runtime_memory_api::MechanismLifecycle,
    },
    #[error(
        "Host workspace {identity:?} cannot begin cold replacement: {reason}; the caller retains its unchanged owner"
    )]
    ReplacementPreflight {
        identity: AllocationIdentity,
        reason: String,
    },
    #[error(
        "Host workspace return belongs to a different binding, holder or resource role; return it to its original pool"
    )]
    ForeignReturn { allocation: Box<ManagedAllocation> },
    #[error(
        "Host workspace still has {views} owned view(s); release those views before returning its slot"
    )]
    BorrowedReturn {
        views: usize,
        allocation: Box<ManagedAllocation>,
    },
}

struct WorkspaceRequest {
    capacity: CapacityRange,
    alignment: usize,
    role: MemoryRole,
}
impl WorkspaceRequest {
    fn new(
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<Self, WorkspacePoolError> {
        if capacity.is_empty()
            || !matches!(role, MemoryRole::Workspace { .. })
            || !valid_layout(capacity, alignment)
        {
            return Err(WorkspacePoolError::InvalidRequest {
                capacity,
                alignment,
                role,
            });
        }
        Ok(Self {
            capacity,
            alignment,
            role,
        })
    }
}
fn valid_layout(capacity: CapacityRange, alignment: usize) -> bool {
    usize::try_from(capacity.preferred())
        .ok()
        .and_then(|bytes| std::alloc::Layout::from_size_align(bytes, alignment).ok())
        .is_some()
}

/// Validated, positive exact physical demand for a cold Host replacement.
/// Construct this before consuming the previous workspace owner.
pub struct TightWorkspaceRequest(WorkspaceRequest);
impl TightWorkspaceRequest {
    pub fn new(
        minimum: u64,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<Self, WorkspacePoolError> {
        WorkspaceRequest::new(CapacityRange::exact(minimum), alignment, role).map(Self)
    }

    fn preserving_geometry(self, bytes: usize, alignment: usize) -> Option<Self> {
        // Both input geometries are validated. Their combination may still
        // overflow Layout's rounded size; decline this optional optimization.
        Self::new(
            self.0.capacity.minimum().max(bytes as u64),
            self.0.alignment.max(alignment),
            self.0.role,
        )
        .ok()
    }
}

#[derive(Clone, Copy)]
enum ReturnRejection {
    Foreign,
    Borrowed(usize),
}

// Ordinary execution retains its peak. Tight replacement is an explicit cold
// admission operation, never a different interpretation of CapacityRange::exact.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReuseCapacity {
    AtLeastMinimum,
    ExactMinimum,
}

#[derive(Debug)]
struct IdleSlot {
    owner: Box<ManagedAllocation>,
    role: MemoryRole,
}
#[derive(Debug, Default)]
struct IdleSlots {
    slots: Mutex<VecDeque<IdleSlot>>,
}
impl IdleSlots {
    fn release(&self, want: u64) -> Result<u64, WorkspacePoolError> {
        let mut released = 0u64;
        while released < want {
            let slot = {
                let mut slots = self
                    .slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                // Pop in the same logical order without shifting all remaining
                // owners for every physical release in a pressure sweep.
                slots.pop_front()
            };
            let Some(slot) = slot else { break };
            released = released.saturating_add(self.release_slot(slot)?);
        }
        Ok(released)
    }
    fn release_slot(&self, slot: IdleSlot) -> Result<u64, WorkspacePoolError> {
        let identity = slot.owner.identity();
        let bytes = slot.owner.len() as u64;
        match (*slot.owner).release_now() {
            Ok(outcome) if outcome.is_complete() => Ok(bytes),
            Ok(outcome) => Err(WorkspacePoolError::IncompleteRelease {
                identity,
                outcome: Box::new(outcome),
            }),
            Err(error) => Err(WorkspacePoolError::ReleasePreparation(Box::new(error))),
        }
    }
}
#[derive(Debug)]
struct IdlePressure(Weak<IdleSlots>);
impl PressureResponder for IdlePressure {
    fn on_pressure(&self, tier: Tier, want: u64) -> Result<u64, MemoryError> {
        if tier != Tier::Host || want == 0 {
            return Ok(0);
        }
        self.0.upgrade().map_or(Ok(0), |idle| {
            idle.release(want)
                .map_err(|source| MemoryError::ReclaimFailed {
                    tier: tier.name(),
                    requested: want,
                    source: Box::new(source),
                })
        })
    }
}

#[derive(Debug)]
struct HostRegistration {
    manager: ProcessMemoryManager,
    context: crate::RegisteredMemoryContext,
    mechanism: crate::RegisteredMemoryMechanism,
}
impl Drop for HostRegistration {
    fn drop(&mut self) {
        if let Err(error) = self.manager.retire(&self.mechanism) {
            eprintln!(
                "Host workspace mechanism could not retire: {error}; finish outstanding managed operations before removal"
            );
            return;
        }
        if let Err(error) = self.manager.remove_mechanism(&self.mechanism) {
            eprintln!(
                "Host workspace registration remains pinned by outstanding ownership: {error}; finish managed releases before retiring its context"
            );
            return;
        }
        if let Err(error) = self.manager.remove_provider_context(&self.context) {
            eprintln!(
                "Host workspace context could not retire: {error}; finish outstanding context operations before removal"
            );
        }
    }
}

#[derive(Debug)]
struct PoolInner {
    manager: ProcessMemoryManager,
    binding: ScopedMemoryBinding,
    context_scope: crate::MemoryContextScope,
    holder: RegisteredMemoryHolder,
    authority: RegisteredMemoryAuthority,
    idle: Arc<IdleSlots>,
    _pressure: Arc<IdlePressure>,
    // Last: the scoped binding must drop before unregistering private backing.
    _registration: Option<HostRegistration>,
}
impl Drop for PoolInner {
    fn drop(&mut self) {
        if let Err(error) = self.idle.release(u64::MAX) {
            eprintln!("Host workspace shutdown: {error}");
        }
        // An outstanding owner/quarantine keeps its holder published. Its
        // manager settlement remains authoritative after this pool is gone.
        let _ = self.manager.unregister_holder(&self.holder);
    }
}

/// Shared Host execution-slot backing. Clones share idle storage, not a budget.
///
/// The supplied binding must use an allocator whose completed physical release
/// does not silently park uncharged backing in another cache. Use HostAllocator
/// for the initial CPU integration. Ordinary tensor allocators are independent.
#[derive(Clone, Debug)]
pub struct HostWorkspacePool(Arc<PoolInner>);
impl HostWorkspacePool {
    pub fn new(
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
        binding: ScopedMemoryBinding,
    ) -> Result<Self, WorkspacePoolError> {
        if authority.device().tier != Tier::Host
            || binding.identity().device().tier != Tier::Host
            || binding.authority() != authority.identity()
        {
            return Err(WorkspacePoolError::DomainMismatch {
                authority: authority.identity(),
                binding_authority: binding.authority(),
                authority_device: authority.device(),
                binding_device: binding.identity().device(),
            });
        }
        let idle = Arc::new(IdleSlots::default());
        let pressure = Arc::new(IdlePressure(Arc::downgrade(&idle)));
        let holder =
            manager.register_holder(authority, "execution workspace", Some(pressure.clone()))?;
        let context_scope = binding.context_scope();
        Ok(Self(Arc::new(PoolInner {
            manager: manager.clone(),
            binding,
            context_scope,
            holder,
            authority: authority.clone(),
            idle,
            _pressure: pressure,
            _registration: None,
        })))
    }
    /// Bind an uncached Host backing allocator to the caller's actual books.
    /// Registration is cold and clones share this one resource domain.
    pub fn governed(
        manager: &ProcessMemoryManager,
        governor: Arc<dyn crate::MemoryGovernor + Send + Sync>,
    ) -> Result<Self, WorkspacePoolError> {
        let authority = manager.register_authority(
            onnx_runtime_memory_api::DeviceKey::HOST,
            "Host workspace authority",
            Arc::new(()),
            governor,
        )?;
        Self::with_host_backing(manager, &authority)
    }

    /// Explicitly ungoverned Host workspace. The manager reports physical bytes
    /// as unattributed rather than inventing a private unlimited budget.
    pub fn ungoverned() -> Result<Self, WorkspacePoolError> {
        let manager = ProcessMemoryManager::new().map_err(AllocationTransactionError::Binding)?;
        let authority = manager.register_compatibility_authority(
            onnx_runtime_memory_api::DeviceKey::HOST,
            "ungoverned Host workspace",
            Arc::new(()),
        )?;
        Self::with_host_backing(&manager, &authority)
    }
    fn with_host_backing(
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
    ) -> Result<Self, WorkspacePoolError> {
        let context = manager
            .register_provider_context(
                onnx_runtime_memory_api::DeviceKey::HOST,
                "Host workspace",
                Arc::new(()),
            )
            .map_err(AllocationTransactionError::Binding)?;
        let mechanism = match manager.register_allocator(
            &context,
            authority,
            "uncached Host workspace backing",
            Arc::new(onnx_runtime_memory_api::HostAllocator),
        ) {
            Ok(mechanism) => mechanism,
            Err(error) => {
                let _ = manager.remove_provider_context(&context);
                return Err(error.into());
            }
        };
        let registration = HostRegistration {
            manager: manager.clone(),
            context,
            mechanism,
        };
        let binding = manager.bind_registered(&registration.mechanism)?;
        let mut pool = Self::new(manager, authority, binding)?;
        // No clone escapes construction; pressure holds only Weak<IdleSlots>.
        Arc::get_mut(&mut pool.0)
            .expect("new workspace domain is uniquely owned")
            ._registration = Some(registration);
        Ok(pool)
    }

    /// Whether this domain uses the exact supplied process manager instance.
    pub fn uses_process_manager(&self, manager: &ProcessMemoryManager) -> bool {
        self.0.manager.is_same_instance(manager)
    }

    pub fn authority_id(&self) -> Option<MemoryAuthorityId> {
        self.0.authority.memory_authority_id()
    }

    /// Obtain one exclusively owned slot, reusing a sufficient idle allocation.
    /// The boxed owner travels unchanged through the EP bridge and back, so an
    /// admitted warm checkout needs neither wrapper allocation nor authority callback.
    pub fn checkout(
        &self,
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
    ) -> Result<Box<ManagedAllocation>, WorkspacePoolError> {
        self.checkout_with_reuse(
            WorkspaceRequest::new(capacity, alignment, role)?,
            ReuseCapacity::AtLeastMinimum,
        )
    }

    /// Obtain exactly the physical minimum for an explicit cold admission retry.
    /// Unlike ordinary checkout, an oversized idle backing cannot be reused or
    /// retained as the replacement peak. Only idle owners may be retired; an
    /// active owner must be separately released by its exclusive caller first.
    /// Replacement can fail after retiring idle backing; no old owner is promised.
    pub fn checkout_tight(
        &self,
        request: TightWorkspaceRequest,
    ) -> Result<Box<ManagedAllocation>, WorkspacePoolError> {
        self.checkout_with_reuse(request.0, ReuseCapacity::ExactMinimum)
    }

    fn checkout_with_reuse(
        &self,
        request: WorkspaceRequest,
        reuse: ReuseCapacity,
    ) -> Result<Box<ManagedAllocation>, WorkspacePoolError> {
        let WorkspaceRequest {
            mut capacity,
            mut alignment,
            role,
        } = request;
        let minimum = capacity.minimum() as usize;
        let _operation = self.0.context_scope.enter()?;
        let replacement = {
            let mut slots = self
                .0
                .idle
                .slots
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(index) = slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| {
                    slot.role == role
                        && match reuse {
                            ReuseCapacity::AtLeastMinimum => slot.owner.len() >= minimum,
                            ReuseCapacity::ExactMinimum => slot.owner.len() == minimum,
                        }
                        && slot.owner.alignment() >= alignment
                })
                .min_by_key(|(_, slot)| {
                    (
                        slot.owner.len() < capacity.preferred() as usize,
                        slot.owner.len(),
                    )
                })
                .map(|(index, _)| index)
            {
                return Ok(slots
                    .swap_remove_back(index)
                    .expect("index came from the same locked idle queue")
                    .owner);
            }
            // Replace an existing lane instead of accumulating an idle slot
            // for every shape. Within one role, simultaneous checkouts add lanes.
            slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| slot.role == role)
                .max_by_key(|(_, slot)| slot.owner.len())
                .map(|(index, _)| index)
                .map(|index| {
                    slots
                        .swap_remove_back(index)
                        .expect("index came from the same locked idle queue")
                })
        };
        if let Some(old) = replacement {
            if reuse == ReuseCapacity::AtLeastMinimum {
                capacity = capacity.retaining_peak(old.owner.len() as u64);
                alignment = alignment.max(old.owner.alignment());
            }
            if !valid_layout(capacity, alignment) {
                self.0
                    .idle
                    .slots
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push_back(old);
                return Err(WorkspacePoolError::InvalidRequest {
                    capacity,
                    alignment,
                    role,
                });
            }
            self.0.idle.release_slot(old)?;
        }
        self.0
            .binding
            .allocate_host_workspace(capacity, alignment, role, self.0.holder.clone())
            .map(Box::new)
            .map_err(Into::into)
    }

    /// Return a completed execution's owner. It remains allocated and funded.
    /// Callers must retain active/pending/pinned owners instead of returning them.
    pub fn recycle_completed(
        &self,
        allocation: Box<ManagedAllocation>,
    ) -> Result<(), WorkspacePoolError> {
        let allocation = self.validate_return(allocation)?;
        let (_, role) = allocation.holder_and_role();
        self.0
            .idle
            .slots
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push_back(IdleSlot {
                owner: allocation,
                role,
            });
        Ok(())
    }
    fn return_rejection(&self, allocation: &ManagedAllocation) -> Option<ReturnRejection> {
        let (holder, role) = allocation.holder_and_role();
        if allocation.identity().binding() != self.0.binding.identity()
            || holder != self.0.holder.id()
            || !matches!(role, MemoryRole::Workspace { .. })
        {
            return Some(ReturnRejection::Foreign);
        }
        let views = allocation.owner_ref().outstanding_views();
        (views != 0).then_some(ReturnRejection::Borrowed(views))
    }

    fn validate_return(
        &self,
        allocation: Box<ManagedAllocation>,
    ) -> Result<Box<ManagedAllocation>, WorkspacePoolError> {
        match self.return_rejection(&allocation) {
            Some(ReturnRejection::Foreign) => Err(WorkspacePoolError::ForeignReturn { allocation }),
            Some(ReturnRejection::Borrowed(views)) => {
                Err(WorkspacePoolError::BorrowedReturn { views, allocation })
            }
            None => Ok(allocation),
        }
    }

    /// Replace one exclusively held, completed owner with exact physical demand.
    /// Context/domain/view/role refusals leave `old` unchanged. Once release
    /// begins, errors leave None and retain funded release errors/quarantine;
    /// a consumed owner is never recreated or retried.
    pub fn replace_tight(
        &self,
        old: &mut Option<Box<ManagedAllocation>>,
        request: TightWorkspaceRequest,
    ) -> Result<Box<ManagedAllocation>, WorkspacePoolError> {
        let _operation = self.0.context_scope.enter()?;
        self.validate_replacement(old.as_deref(), request.0.role)?;
        if let Some(owner) = old.take() {
            let (_, role) = owner.holder_and_role();
            self.0.idle.release_slot(IdleSlot { owner, role })?;
        }
        self.checkout_tight(request)
    }

    fn validate_replacement(
        &self,
        old: Option<&ManagedAllocation>,
        role: MemoryRole,
    ) -> Result<(), WorkspacePoolError> {
        let lifecycle = self.0.binding.mechanism_snapshot()?.lifecycle;
        if lifecycle != onnx_runtime_memory_api::MechanismLifecycle::Active {
            return Err(WorkspacePoolError::ColdReplacementUnavailable { lifecycle });
        }
        if let Some(owner) = old {
            let reason = match self.return_rejection(owner) {
                Some(ReturnRejection::Foreign) => {
                    Some("return the owner to its original Host binding/holder".to_string())
                }
                Some(ReturnRejection::Borrowed(views)) => Some(format!(
                    "finish its {views} outstanding owned views before replacing backing"
                )),
                None if owner.holder_and_role().1 != role => Some(format!(
                    "requested role {:?} differs from the owner's {:?}; preserve the original workspace lifetime",
                    role,
                    owner.holder_and_role().1
                )),
                None => None,
            };
            if let Some(reason) = reason {
                return Err(WorkspacePoolError::ReplacementPreflight {
                    identity: owner.identity(),
                    reason,
                });
            }
        }
        Ok(())
    }

    /// Attempt a complete optional owner while retaining the mandatory owner.
    /// Returns false on non-reclaiming capacity refusal. A sufficiently large,
    /// aligned owner is reused without admission. Success installs the candidate
    /// before retiring the old owner; if retirement fails, the candidate remains
    /// in `old` and the old backing remains charged through quarantine.
    pub fn try_upgrade(
        &self,
        old: &mut Option<Box<ManagedAllocation>>,
        target: TightWorkspaceRequest,
    ) -> Result<bool, WorkspacePoolError> {
        let _operation = self.0.context_scope.enter()?;
        self.validate_replacement(old.as_deref(), target.0.role)?;
        let Some(current) = old.as_ref() else {
            // Optional upgrades never manufacture a mandatory initial owner.
            return Ok(false);
        };
        if current.len() >= target.0.capacity.minimum() as usize
            && current.alignment() >= target.0.alignment
        {
            return Ok(true);
        }
        // An alignment-only upgrade must preserve the enclosing scope's
        // already-funded capacity, and a size upgrade its existing alignment.
        let Some(target) = target.preserving_geometry(current.len(), current.alignment()) else {
            return Ok(false);
        };
        let Some(candidate) = self.0.binding.try_allocate_host_workspace(
            target.0.capacity,
            target.0.alignment,
            target.0.role,
            self.0.holder.clone(),
        )?
        else {
            return Ok(false);
        };
        let previous = old.replace(Box::new(candidate));
        if let Some(owner) = previous {
            let (_, role) = owner.holder_and_role();
            self.0.idle.release_slot(IdleSlot { owner, role })?;
        }
        Ok(true)
    }

    /// Release idle backing and settle only verified physical release outcomes.
    pub fn trim_idle(&self, want: u64) -> Result<u64, WorkspacePoolError> {
        self.0.idle.release(want)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        HolderId, LeaseAccounting, LeaseLedger, LedgerGovernor, MemoryGovernor, MemoryLease,
        PressureRegistry,
    };
    use onnx_runtime_memory_api::{DeviceAllocator, DeviceKey, HostAllocator};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct Books {
        inner: LedgerGovernor,
        claims: AtomicUsize,
        releases: AtomicUsize,
    }
    #[derive(Clone, Debug)]
    struct Counting(Arc<Books>);
    impl Counting {
        fn new(bytes: u64) -> Self {
            Self(Arc::new(Books {
                inner: LedgerGovernor::new(LeaseLedger::new_for_device(
                    DeviceKey::HOST,
                    0,
                    bytes,
                    0,
                )),
                claims: AtomicUsize::new(0),
                releases: AtomicUsize::new(0),
            }))
        }
        fn callbacks(&self) -> (usize, usize) {
            (
                self.0.claims.load(Ordering::Relaxed),
                self.0.releases.load(Ordering::Relaxed),
            )
        }
    }
    impl LeaseAccounting for Books {
        fn authority_id(&self) -> Option<MemoryAuthorityId> {
            Some(self.inner.authority_id(Tier::Host))
        }
        fn try_claim(&self, tier: Tier, bytes: u64, role: MemoryRole) -> Result<(), MemoryError> {
            self.claims.fetch_add(1, Ordering::Relaxed);
            self.inner.ledger().try_claim(tier, bytes, role)
        }
        fn release(&self, tier: Tier, bytes: u64) {
            self.releases.fetch_add(1, Ordering::Relaxed);
            self.inner.ledger().release(tier, bytes);
        }
    }
    impl MemoryGovernor for Counting {
        fn authority_id(&self, tier: Tier) -> MemoryAuthorityId {
            self.0.inner.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: Tier,
            bytes: u64,
            role: MemoryRole,
            holder: HolderId,
        ) -> Result<MemoryLease, MemoryError> {
            self.0.try_claim(tier, bytes, role)?;
            Ok(MemoryLease::new(tier, bytes, role, holder, self.0.clone()))
        }
        fn try_reserve_range(
            &self,
            tier: Tier,
            capacity: CapacityRange,
            role: MemoryRole,
            holder: HolderId,
        ) -> Result<Option<MemoryLease>, MemoryError> {
            self.0.claims.fetch_add(1, Ordering::Relaxed);
            let bytes = self
                .0
                .inner
                .ledger()
                .try_claim_range_raw(tier, capacity, role)?;
            Ok(Some(MemoryLease::new(
                tier,
                bytes,
                role,
                holder,
                self.0.clone(),
            )))
        }
        fn pressure_registry(&self, tier: Tier) -> Option<PressureRegistry> {
            self.0.inner.pressure_registry(tier)
        }
        fn available(&self, tier: Tier) -> u64 {
            self.0.inner.available(tier)
        }
        fn used(&self, tier: Tier) -> u64 {
            self.0.inner.used(tier)
        }
    }
    fn fixture(
        bytes: u64,
    ) -> (
        Counting,
        ProcessMemoryManager,
        RegisteredMemoryAuthority,
        HostWorkspacePool,
    ) {
        let books = Counting::new(bytes);
        let manager = ProcessMemoryManager::new().unwrap();
        let context = manager
            .register_provider_context(DeviceKey::HOST, "workspace test", Arc::new(()))
            .unwrap();
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "shared host",
                Arc::new(()),
                Arc::new(books.clone()),
            )
            .unwrap();
        let mechanism = manager
            .register_allocator(
                &context,
                &authority,
                "uncached host backing",
                Arc::new(HostAllocator),
            )
            .unwrap();
        let pool = HostWorkspacePool::new(
            &manager,
            &authority,
            manager.bind_registered(&mechanism).unwrap(),
        )
        .unwrap();
        (books, manager, authority, pool)
    }
    const ROLE: MemoryRole = MemoryRole::Workspace { step_scoped: true };

    #[test]
    fn optional_combined_geometry_overflow_declines_without_allocation() {
        let old_bytes = isize::MAX as usize;
        assert!(std::alloc::Layout::from_size_align(old_bytes, 1).is_ok());
        let target = TightWorkspaceRequest::new(8, 64, ROLE).unwrap();
        assert!(target.preserving_geometry(old_bytes, 1).is_none());
    }

    #[test]
    fn optional_alignment_upgrade_never_shrinks_scope_capacity() {
        let (books, _, _, pool) = fixture(128);
        let mut owner = Some(pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap());
        assert!(
            pool.try_upgrade(&mut owner, TightWorkspaceRequest::new(8, 64, ROLE).unwrap())
                .unwrap()
        );
        assert_eq!(owner.as_ref().unwrap().len(), 64);
        assert_eq!(owner.as_ref().unwrap().alignment(), 64);
        assert_eq!(books.used(Tier::Host), 64);
        pool.recycle_completed(owner.take().unwrap()).unwrap();
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 64);
    }

    #[test]
    fn optional_upgrade_preserves_minimum_on_refusal_and_reuses_warm_owner() {
        let (books, manager, _, pool) = fixture(80);
        let mut old = Some(pool.checkout(CapacityRange::exact(16), 16, ROLE).unwrap());
        let identity = old.as_ref().unwrap().identity();
        assert!(
            !pool
                .try_upgrade(&mut old, TightWorkspaceRequest::new(80, 16, ROLE).unwrap())
                .unwrap()
        );
        assert_eq!(old.as_ref().unwrap().identity(), identity);
        assert_eq!(books.used(Tier::Host), 16);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        assert!(
            pool.try_upgrade(&mut old, TightWorkspaceRequest::new(64, 32, ROLE).unwrap())
                .unwrap()
        );
        let upgraded = old.as_ref().unwrap();
        assert_ne!(upgraded.identity(), identity);
        assert_eq!(upgraded.len(), 64);
        assert_eq!(upgraded.alignment(), 32);
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        let callbacks = books.callbacks();
        let identity = upgraded.identity();
        for _ in 0..128 {
            assert!(
                pool.try_upgrade(&mut old, TightWorkspaceRequest::new(64, 32, ROLE).unwrap())
                    .unwrap()
            );
            assert_eq!(old.as_ref().unwrap().identity(), identity);
        }
        assert_eq!(books.callbacks(), callbacks);
        pool.recycle_completed(old.take().unwrap()).unwrap();
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn warm_runs_reuse_peak_capacity_and_its_exact_original_grant() {
        let (books, manager, _, pool) = fixture(64);
        let owner = pool.checkout(CapacityRange::exact(16), 16, ROLE).unwrap();
        let first = owner.identity();
        let wrapper = std::ptr::from_ref(owner.as_ref());
        assert_eq!(books.used(Tier::Host), 16);
        pool.recycle_completed(owner).unwrap();
        let small = pool.checkout(CapacityRange::exact(8), 8, ROLE).unwrap();
        assert_eq!(small.identity(), first);
        assert_eq!(std::ptr::from_ref(small.as_ref()), wrapper);
        assert_eq!(small.len(), 16);
        pool.recycle_completed(small).unwrap();
        let before = books.callbacks();
        for _ in 0..4096 {
            let owner = pool.checkout(CapacityRange::exact(16), 16, ROLE).unwrap();
            assert_eq!(owner.identity(), first);
            assert_eq!(std::ptr::from_ref(owner.as_ref()), wrapper);
            pool.recycle_completed(owner).unwrap();
        }
        assert_eq!(
            books.callbacks(),
            before,
            "warm borrow/return must not call the issuer, including zero-byte accounting"
        );
        for (bytes, alignment) in [(usize::MAX, 16), (16, 1usize << (usize::BITS - 1))] {
            assert!(
                pool.checkout(CapacityRange::exact((bytes) as u64), alignment, ROLE)
                    .is_err()
            );
        }
        assert_eq!(books.callbacks(), before);
        let original = pool.checkout(CapacityRange::exact(16), 16, ROLE).unwrap();
        assert_eq!(original.identity(), first);
        pool.recycle_completed(original).unwrap();
        // Replacing a lane releases its old 16 bytes before claiming 64.
        let grown = pool.checkout(CapacityRange::exact(64), 32, ROLE).unwrap();
        assert_ne!(grown.identity(), first);
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 64);
        assert_eq!(books.callbacks(), (before.0 + 1, before.1 + 1));
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.allocations.len(), 1);
        assert_eq!(snapshot.allocations[0].role, ROLE);
        pool.recycle_completed(grown).unwrap();
        assert_eq!(pool.trim_idle(1).unwrap(), 64);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
        let before = books.callbacks();
        for (bytes, alignment, role) in
            [(0, 16, ROLE), (16, 3, ROLE), (16, 16, MemoryRole::Weights)]
        {
            assert!(
                pool.checkout(CapacityRange::exact((bytes) as u64), alignment, role)
                    .is_err()
            );
        }
        assert_eq!(books.callbacks(), before);
    }

    #[test]
    fn explicit_tight_retry_releases_peak_for_weights_and_keeps_warm_reuse() {
        let (books, manager, _, pool) = fixture(64);
        let peak = pool.checkout(CapacityRange::exact(48), 64, ROLE).unwrap();
        let peak_id = peak.identity();
        pool.recycle_completed(peak).unwrap();
        let normal = pool.checkout(CapacityRange::exact(8), 16, ROLE).unwrap();
        assert_eq!(normal.identity(), peak_id);
        assert_eq!(normal.len(), 48);
        assert!(
            books
                .reserve(Tier::Host, 40, MemoryRole::Weights, HolderId::new(99))
                .is_err()
        );
        pool.recycle_completed(normal).unwrap();
        let before = books.callbacks();
        let tight = pool
            .checkout_tight(TightWorkspaceRequest::new(8, 16, ROLE).unwrap())
            .unwrap();
        assert_ne!(tight.identity(), peak_id);
        assert_eq!(tight.len(), 8);
        assert_eq!(tight.alignment(), 16);
        assert_eq!(books.callbacks(), (before.0 + 1, before.1 + 1));
        let weight = books
            .reserve(Tier::Host, 40, MemoryRole::Weights, HolderId::new(99))
            .unwrap();
        assert_eq!(books.used(Tier::Host), 48);
        assert_eq!(manager.process_used(Tier::Host), 8);
        let tight_id = tight.identity();
        pool.recycle_completed(tight).unwrap();
        let warm = books.callbacks();
        for _ in 0..4096 {
            let owner = pool.checkout(CapacityRange::exact(8), 16, ROLE).unwrap();
            assert_eq!(owner.identity(), tight_id);
            pool.recycle_completed(owner).unwrap();
        }
        assert_eq!(books.callbacks(), warm);
        drop(weight);
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 8);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }

    #[test]
    fn tight_checkout_never_retires_active_or_invalid_request_backing() {
        let (books, manager, _, pool) = fixture(64);
        let active = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        let identity = active.identity();
        assert!(
            pool.checkout_tight(TightWorkspaceRequest::new(8, 16, ROLE).unwrap())
                .is_err()
        );
        assert_eq!(active.identity(), identity);
        assert_eq!(books.used(Tier::Host), 64);
        pool.recycle_completed(active).unwrap();
        let before = books.callbacks();
        for (minimum, alignment, role) in [
            (0, 16, ROLE),
            (8, 3, ROLE),
            (8, 16, MemoryRole::Weights),
            (u64::MAX, 16, ROLE),
        ] {
            assert!(TightWorkspaceRequest::new(minimum, alignment, role).is_err());
        }
        assert_eq!(books.callbacks(), before);
        let owner = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        assert_eq!(owner.identity(), identity);
        pool.recycle_completed(owner).unwrap();
        assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn partial_pressure_and_best_fit_reuse_preserve_idle_order_and_exact_charges() {
        let (books, manager, _, pool) = fixture(576);
        // Hold all lanes simultaneously so each has independent physical ownership.
        let owners: Vec<_> = (1..=8)
            .map(|n| {
                pool.checkout(CapacityRange::exact((n * 16) as u64), 16, ROLE)
                    .unwrap()
            })
            .collect();
        let identities: Vec<_> = owners.iter().map(|owner| owner.identity()).collect();
        let wrappers: Vec<_> = owners
            .iter()
            .map(|owner| std::ptr::from_ref(owner.as_ref()))
            .collect();
        for owner in owners {
            pool.recycle_completed(owner).unwrap();
        }
        let callbacks = books.callbacks();
        assert_eq!(books.used(Tier::Host), 576);
        // Release the first five slots, rounding to whole lane ownership.
        assert_eq!(pool.trim_idle(239).unwrap(), 240);
        assert_eq!(books.used(Tier::Host), 336);
        assert_eq!(manager.process_used(Tier::Host), 336);
        let remaining: Vec<_> = manager
            .snapshot()
            .unwrap()
            .allocations
            .iter()
            .map(|allocation| allocation.identity)
            .collect();
        assert_eq!(remaining.len(), 3);
        for identity in &identities[..5] {
            assert!(!remaining.contains(identity));
        }
        for identity in &identities[5..] {
            assert!(remaining.contains(identity));
        }
        let after_pressure = books.callbacks();
        assert_eq!(after_pressure, (callbacks.0, callbacks.1 + 5));
        let warm = pool.checkout(CapacityRange::exact(1), 16, ROLE).unwrap();
        assert_eq!(
            warm.identity(),
            identities[5],
            "best fit must reuse 96 bytes"
        );
        assert_eq!(std::ptr::from_ref(warm.as_ref()), wrappers[5]);
        pool.recycle_completed(warm).unwrap();
        assert_eq!(
            books.callbacks(),
            after_pressure,
            "warm use must not contact the issuer"
        );
        // Best-fit swap removal preserves the existing logical idle order:
        // [96,112,128] -> [128,112] -> [128,112,96].
        assert_eq!(pool.trim_idle(1).unwrap(), 128);
        assert_eq!(books.used(Tier::Host), 208);
        let remaining = manager.snapshot().unwrap();
        assert_eq!(remaining.allocations.len(), 2);
        assert!(
            !remaining
                .allocations
                .iter()
                .any(|a| a.identity == identities[7])
        );
        let before_warm = books.callbacks();
        for _ in 0..128 {
            let warm = pool.checkout(CapacityRange::exact(1), 16, ROLE).unwrap();
            assert_eq!(warm.identity(), identities[5]);
            assert_eq!(std::ptr::from_ref(warm.as_ref()), wrappers[5]);
            pool.recycle_completed(warm).unwrap();
        }
        assert_eq!(books.callbacks(), before_warm);
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 208);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.callbacks(), (callbacks.0, callbacks.1 + 8));
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }

    #[test]
    fn cold_replacement_refuses_retired_mechanism_without_consuming_owner() {
        let books = Counting::new(64);
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
        let mut old = Some(pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap());
        let identity = old.as_ref().unwrap().identity();
        let before = books.callbacks();
        manager
            .retire(&pool.0._registration.as_ref().unwrap().mechanism)
            .unwrap();
        let error = pool
            .replace_tight(&mut old, TightWorkspaceRequest::new(8, 16, ROLE).unwrap())
            .unwrap_err();
        assert_eq!(old.as_ref().unwrap().identity(), identity);
        assert_eq!(books.callbacks(), before);
        assert!(error.to_string().contains("Retired"), "{error}");
        // Retirement forbids new allocation but keeps original release authority.
        pool.recycle_completed(old.take().unwrap()).unwrap();
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn owned_host_registration_retires_after_idle_backing_and_its_binding() {
        let books = Counting::new(64);
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
        let mechanism = pool.0._registration.as_ref().unwrap().mechanism.clone();
        let owner = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        pool.recycle_completed(owner).unwrap();
        assert!(manager.mechanism_snapshot(&mechanism).is_ok());
        drop(pool);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
        assert!(
            manager.mechanism_snapshot(&mechanism).is_err(),
            "private backing mechanism must not accumulate after domains unload"
        );
    }

    #[test]
    fn alternating_capacity_alignment_and_owned_views_preserve_exclusive_warm_slots() {
        let (books, _, _, pool) = fixture(64);
        let initial = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        pool.recycle_completed(initial).unwrap();
        let aligned = pool.checkout(CapacityRange::exact(16), 128, ROLE).unwrap();
        assert_eq!(aligned.len(), 64);
        assert_eq!(aligned.alignment(), 128);
        let id = aligned.identity();
        let wrapper = std::ptr::from_ref(aligned.as_ref());
        let view = aligned.view(0, 16).unwrap();
        let error = pool.recycle_completed(aligned).unwrap_err();
        let WorkspacePoolError::BorrowedReturn { allocation, .. } = error else {
            panic!("owned views must keep the slot active")
        };
        assert_eq!(std::ptr::from_ref(allocation.as_ref()), wrapper);
        assert!(pool.checkout(CapacityRange::exact(64), 16, ROLE).is_err());
        drop(view);
        pool.recycle_completed(allocation).unwrap();
        let warm = books.callbacks();
        for _ in 0..32 {
            for (bytes, alignment) in [(64, 16), (16, 128)] {
                let owner = pool
                    .checkout(CapacityRange::exact((bytes) as u64), alignment, ROLE)
                    .unwrap();
                assert_eq!(owner.identity(), id);
                pool.recycle_completed(owner).unwrap();
            }
        }
        assert_eq!(books.callbacks(), warm);
        drop(pool);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn concurrent_runs_own_distinct_slots_and_only_idle_storage_yields_to_kv() {
        let (books, _, _, pool) = fixture(128);
        for round in 0..2 {
            let entered = Arc::new(std::sync::Barrier::new(3));
            let leave = Arc::new(std::sync::Barrier::new(3));
            let before = books.callbacks();
            std::thread::scope(|scope| {
                let mut handles = vec![];
                for _ in 0..2 {
                    let (pool, entered, leave) = (pool.clone(), entered.clone(), leave.clone());
                    handles.push(scope.spawn(move || {
                        let owner = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
                        let id = owner.identity();
                        entered.wait();
                        leave.wait();
                        pool.recycle_completed(owner).unwrap();
                        id
                    }));
                }
                entered.wait();
                assert_eq!(books.used(Tier::Host), 128);
                if round == 0 {
                    assert!(
                        books
                            .reserve(Tier::Host, 1, MemoryRole::KvCache, HolderId::new(99))
                            .is_err()
                    );
                } else {
                    assert_eq!(books.callbacks(), before);
                }
                leave.wait();
                let a = handles.remove(0).join().unwrap();
                let b = handles.remove(0).join().unwrap();
                assert_ne!(a, b);
            });
        }
        let live = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        let kv = books
            .reserve(Tier::Host, 64, MemoryRole::KvCache, HolderId::new(99))
            .unwrap();
        assert_eq!(books.used(Tier::Host), 128);
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 0);
        assert_eq!(live.len(), 64);
        drop(kv);
        pool.recycle_completed(live).unwrap();
        drop(pool);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn delegation_and_foreign_returns_do_not_duplicate_or_lose_charges() {
        let (books, manager, authority, pool) = fixture(128);
        manager
            .delegate_authority_capacity(&authority, Tier::Host, 128)
            .unwrap();
        let owner = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(manager.process_used(Tier::Host), 128);
        let (_, _, _, foreign) = fixture(128);
        let wrapper = std::ptr::from_ref(owner.as_ref());
        let error = foreign.recycle_completed(owner).unwrap_err();
        let WorkspacePoolError::ForeignReturn { allocation } = error else {
            panic!("return must preserve its original owner")
        };
        assert_eq!(std::ptr::from_ref(allocation.as_ref()), wrapper);
        assert_eq!(books.used(Tier::Host), 64);
        pool.recycle_completed(allocation).unwrap();
        assert_eq!(pool.trim_idle(u64::MAX).unwrap(), 64);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(
            manager.process_used(Tier::Host),
            128,
            "delegated process capacity belongs to the authority, not a workspace allocation"
        );
    }

    #[derive(Debug, Default)]
    struct RefuseRelease(Mutex<Option<(usize, usize, usize)>>);
    impl DeviceAllocator for RefuseRelease {
        fn allocate(
            &self,
            bytes: usize,
            alignment: usize,
        ) -> Result<std::ptr::NonNull<u8>, MemoryError> {
            let ptr = HostAllocator.allocate(bytes, alignment)?;
            *self.0.lock().unwrap() = Some((ptr.as_ptr() as usize, bytes, alignment));
            Ok(ptr)
        }
        unsafe fn deallocate(&self, ptr: std::ptr::NonNull<u8>, bytes: usize, alignment: usize) {
            unsafe { HostAllocator.deallocate(ptr, bytes, alignment) };
            self.0.lock().unwrap().take();
        }
        unsafe fn release(
            &self,
            _: std::ptr::NonNull<u8>,
            _: usize,
            _: usize,
        ) -> AllocationReleaseOutcome {
            AllocationReleaseOutcome::failed("injected backing release refusal")
        }
        fn device(&self) -> DeviceKey {
            DeviceKey::HOST
        }
    }
    #[test]
    fn incomplete_physical_release_never_refunds_or_reuses_the_backing() {
        for cold_replace in [false, true] {
            let books = Counting::new(64);
            let manager = ProcessMemoryManager::new().unwrap();
            let context = manager
                .register_provider_context(DeviceKey::HOST, "failure test", Arc::new(()))
                .unwrap();
            let authority = manager
                .register_authority(
                    DeviceKey::HOST,
                    "shared books",
                    Arc::new(()),
                    Arc::new(books.clone()),
                )
                .unwrap();
            let allocator = Arc::new(RefuseRelease::default());
            let mechanism = manager
                .register_allocator(&context, &authority, "release refusal", allocator.clone())
                .unwrap();
            let pool = HostWorkspacePool::new(
                &manager,
                &authority,
                manager.bind_registered(&mechanism).unwrap(),
            )
            .unwrap();
            let owner = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
            let failure = if cold_replace {
                let mut old = Some(owner);
                let result =
                    pool.replace_tight(&mut old, TightWorkspaceRequest::new(8, 16, ROLE).unwrap());
                assert!(
                    old.is_none(),
                    "retirement failure must not recreate a consumed old owner"
                );
                result.map(|_| ())
            } else {
                pool.recycle_completed(owner).unwrap();
                pool.trim_idle(64).map(|_| ())
            };
            assert!(matches!(
                failure,
                Err(WorkspacePoolError::IncompleteRelease { .. })
            ));
            assert_eq!(books.used(Tier::Host), 64);
            assert_eq!(books.callbacks(), (1, 0));
            assert_eq!(manager.process_used(Tier::Host), 64);
            assert!(pool.checkout(CapacityRange::exact(64), 16, ROLE).is_err());
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
            // Test-only teardown of deliberately quarantined physical memory. No
            // production settlement is fabricated and no later operation uses it.
            if let Some((ptr, bytes, alignment)) = allocator.0.lock().unwrap().take() {
                unsafe {
                    HostAllocator.deallocate(
                        std::ptr::NonNull::new(ptr as *mut u8).unwrap(),
                        bytes,
                        alignment,
                    )
                };
            }
        }
    }
    #[test]
    fn range_checkout_respects_both_books_and_warm_fit_never_chases_preferred() {
        for (process_limit, authority_limit, granted) in [(48, 96, 48), (96, 48, 48), (16, 16, 16)]
        {
            let books = Counting::new(authority_limit);
            let manager = ProcessMemoryManager::with_limits(crate::ProcessMemoryLimits {
                host_bytes: process_limit,
                ..crate::ProcessMemoryLimits::UNLIMITED
            })
            .unwrap();
            let pool = HostWorkspacePool::governed(&manager, Arc::new(books.clone())).unwrap();
            let range = CapacityRange::new(16, 96).unwrap();
            let owner = pool.checkout(range, 16, ROLE).unwrap();
            assert_eq!(owner.len(), granted as usize);
            assert_eq!(books.used(Tier::Host), granted);
            assert_eq!(manager.process_used(Tier::Host), granted);
            let identity = owner.identity();
            pool.recycle_completed(owner).unwrap();
            let calls = books.callbacks();
            for _ in 0..4096 {
                let owner = pool.checkout(range, 16, ROLE).unwrap();
                assert_eq!(owner.identity(), identity);
                assert_eq!(owner.len(), granted as usize);
                pool.recycle_completed(owner).unwrap();
            }
            assert_eq!(books.callbacks(), calls);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }

    #[test]
    fn warm_range_prefers_existing_capacity_without_expanding_a_fitting_owner() {
        let (books, _, _, pool) = fixture(128);
        let small = pool.checkout(CapacityRange::exact(16), 16, ROLE).unwrap();
        let large = pool.checkout(CapacityRange::exact(64), 16, ROLE).unwrap();
        let (small_id, large_id) = (small.identity(), large.identity());
        pool.recycle_completed(small).unwrap();
        pool.recycle_completed(large).unwrap();
        let calls = books.callbacks();
        let preferred = pool
            .checkout(CapacityRange::new(8, 48).unwrap(), 16, ROLE)
            .unwrap();
        assert_eq!(preferred.identity(), large_id);
        let minimum = pool
            .checkout(CapacityRange::new(8, 48).unwrap(), 16, ROLE)
            .unwrap();
        assert_eq!(minimum.identity(), small_id);
        assert_eq!(books.callbacks(), calls);
        pool.recycle_completed(preferred).unwrap();
        pool.recycle_completed(minimum).unwrap();
    }
    #[test]
    fn alignment_replacement_does_not_promote_an_optional_old_peak_to_required() {
        let (books, manager, _, pool) = fixture(112);
        let old = pool
            .checkout(CapacityRange::new(16, 64).unwrap(), 16, ROLE)
            .unwrap();
        assert_eq!(old.len(), 64);
        pool.recycle_completed(old).unwrap();
        let other = books
            .reserve(Tier::Host, 32, MemoryRole::Weights, HolderId::new(99))
            .unwrap();
        books.0.inner.ledger().set_limit(Tier::Host, 80);
        let new = pool.checkout(CapacityRange::exact(16), 128, ROLE).unwrap();
        assert_eq!(
            new.len(),
            48,
            "available capacity is sufficient for minimum but below the old optional peak"
        );
        assert!(new.alignment() >= 128);
        assert_eq!(books.used(Tier::Host), 80);
        assert_eq!(manager.process_used(Tier::Host), 48);
        pool.recycle_completed(new).unwrap();
        pool.trim_idle(u64::MAX).unwrap();
        drop(other);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn optional_only_zero_partial_and_full_owners_are_reused_without_issuer_calls() {
        for budget in [0, 32, 96] {
            let (books, manager, _, pool) = fixture(budget);
            let range = CapacityRange::new(0, 96).unwrap();
            assert!(!range.is_empty());
            assert!(CapacityRange::exact(0).is_empty());
            let invalid_calls = books.callbacks();
            for alignment in [0, 3] {
                assert!(pool.checkout(range, alignment, ROLE).is_err());
            }
            assert_eq!(books.callbacks(), invalid_calls);
            let owner = pool.checkout(range, 16, ROLE).unwrap();
            assert_eq!(owner.len(), budget as usize);
            let identity = owner.identity();
            let wrapper = std::ptr::from_ref(owner.as_ref());
            assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
            pool.recycle_completed(owner).unwrap();
            let control = books.callbacks();
            drop(
                books
                    .reserve(Tier::Host, 0, ROLE, HolderId::new(99))
                    .unwrap(),
            );
            books.0.release(Tier::Host, 0);
            assert_eq!(books.callbacks(), (control.0 + 1, control.1 + 1));
            let before = books.callbacks();
            for _ in 0..4096 {
                let owner = pool
                    .checkout(CapacityRange::new(0, 192).unwrap(), 16, ROLE)
                    .unwrap();
                assert_eq!(owner.identity(), identity);
                assert_eq!(std::ptr::from_ref(owner.as_ref()), wrapper);
                assert_eq!(owner.len(), budget as usize);
                pool.recycle_completed(owner).unwrap();
            }
            assert_eq!(
                books.callbacks(),
                before,
                "minimum-fit owners never chase preferred, including zero grants"
            );
            assert!(pool.checkout(CapacityRange::exact(0), 16, ROLE).is_err());
            assert_eq!(books.callbacks(), before);
            pool.trim_idle(u64::MAX).unwrap();
            assert!(manager.snapshot().unwrap().allocations.is_empty());
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
            let owner = pool.checkout(range, 16, ROLE).unwrap();
            assert_ne!(
                owner.identity(),
                identity,
                "retired owner permits a fresh coarse admission"
            );
            assert!(books.callbacks().0 > before.0);
            pool.recycle_completed(owner).unwrap();
            pool.trim_idle(u64::MAX).unwrap();
        }
    }
}
