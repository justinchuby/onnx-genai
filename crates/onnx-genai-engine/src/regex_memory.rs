//! Bridge generic matcher allocation owners to the actual Engine caller scope.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use fancy_regex::budget::{AllocationAuthority, AllocationLease, BudgetError};
use std::sync::Arc;
struct Authority {
    scope: ProcessorAllocationScope,
}
struct Lease(ProcessorExternalAdmission);
impl AllocationLease for Lease {
    fn shrink_to(&mut self, retained_bytes: u64) {
        self.0.shrink_to(retained_bytes);
    }
}
impl AllocationAuthority for Authority {
    fn reserve(&self, bytes: u64) -> fancy_regex::Result<Box<dyn AllocationLease>> {
        self.scope
            .reserve_external(bytes, ProcessorAllocationRole::Scratch)
            .map(|admission| Box::new(Lease(admission)) as Box<dyn AllocationLease>)
            .map_err(|error| {
                fancy_regex::Error::Budget(BudgetError::AdmissionRejected(Arc::from(
                    error.into_boxed_dyn_error(),
                )))
            })
    }
}
pub(crate) fn authority(scope: &ProcessorAllocationScope) -> Arc<dyn AllocationAuthority> {
    Arc::new(Authority {
        scope: scope.clone(),
    })
}
