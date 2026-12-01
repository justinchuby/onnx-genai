//! Shared physical release and pressure for completed managed Host owners.
use crate::{AllocationTransactionError, CapacityRange, ManagedAllocation, PressureResponder};
use onnx_runtime_memory_api::{
    AllocationIdentity, AllocationReleaseOutcome, MemoryError, MemoryRole, Tier,
};
use std::sync::Weak;

#[derive(Debug, thiserror::Error)]
pub enum HostPoolError {
    #[error(
        "Host pool rejects capacity {capacity:?} aligned to {alignment} for {role:?}; use nonempty addressable capacity bounds, power-of-two alignment and the Workspace resource role"
    )]
    InvalidRequest {
        capacity: CapacityRange,
        alignment: usize,
        role: MemoryRole,
    },
    #[error(
        "Host pool requires one Host domain, got authority {authority:?} ({authority_device:?}) and binding authority {binding_authority:?} ({binding_device:?}); bind both to the same registered Host authority"
    )]
    DomainMismatch {
        authority: crate::ProcessAuthorityId,
        binding_authority: crate::ProcessAuthorityId,
        authority_device: onnx_runtime_memory_api::DeviceKey,
        binding_device: onnx_runtime_memory_api::DeviceKey,
    },
    #[error("Host pool transaction failed: {0}")]
    Transaction(#[from] AllocationTransactionError),
    #[error(
        "Host pool release could not be prepared: {0}; the error retains its unchanged, funded allocation"
    )]
    ReleasePreparation(#[source] Box<crate::ManagedReleaseError>),
    #[error(
        "Host pool {identity:?} release was incomplete ({outcome:?}); retained backing remains charged and cannot be reused"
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
        "Host pool {identity:?} cannot begin cold replacement: {reason}; the caller retains its unchanged owner"
    )]
    ReplacementPreflight {
        identity: AllocationIdentity,
        reason: String,
    },
    #[error(
        "Host pool return belongs to a different binding, holder or resource role; return it to its original pool"
    )]
    ForeignReturn { allocation: Box<ManagedAllocation> },
    #[error(
        "Host pool still has {views} owned view(s); release those views before returning its slot"
    )]
    BorrowedReturn {
        views: usize,
        allocation: Box<ManagedAllocation>,
    },
}

/// Storage policies own the only authoritative collection of idle owners.
/// Pop under their lock; invoke physical release only after that lock is gone.
pub(crate) trait HostIdleOwners: Send + Sync {
    fn take_for_release(&self) -> Option<Box<ManagedAllocation>>;
    fn release(&self, want: u64) -> Result<u64, HostPoolError> {
        let mut released = 0u64;
        while released < want {
            let Some(owner) = self.take_for_release() else {
                break;
            };
            released = released.saturating_add(release_host_owner(owner)?);
        }
        Ok(released)
    }
}
pub(crate) fn release_host_owner(owner: Box<ManagedAllocation>) -> Result<u64, HostPoolError> {
    let identity = owner.identity();
    let bytes = owner.len() as u64;
    match (*owner).release_now() {
        Ok(outcome) if outcome.is_complete() => Ok(bytes),
        Ok(outcome) => Err(HostPoolError::IncompleteRelease {
            identity,
            outcome: Box::new(outcome),
        }),
        Err(error) => Err(HostPoolError::ReleasePreparation(Box::new(error))),
    }
}
#[derive(Debug)]
pub(crate) struct IdlePressure(Weak<dyn HostIdleOwners>);
impl IdlePressure {
    pub(crate) fn new(owner: Weak<dyn HostIdleOwners>) -> Self {
        Self(owner)
    }
}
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
