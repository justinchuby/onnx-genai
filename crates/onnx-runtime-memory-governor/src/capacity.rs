//! Validated bounds for one coarse best-effort capacity admission.

/// The minimum is required for correctness; preferred capacity is optional.
/// No caller may interpret a budget snapshot as a grant for this range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityRange {
    minimum: u64,
    preferred: u64,
}

#[derive(Debug, thiserror::Error)]
#[error(
    "capacity minimum {minimum} bytes exceeds preferred {preferred} bytes; set preferred to at least the required minimum"
)]
pub struct InvalidCapacityRange {
    pub minimum: u64,
    pub preferred: u64,
}

impl CapacityRange {
    pub const fn new(minimum: u64, preferred: u64) -> Result<Self, InvalidCapacityRange> {
        if minimum > preferred {
            Err(InvalidCapacityRange { minimum, preferred })
        } else {
            Ok(Self { minimum, preferred })
        }
    }

    pub const fn exact(bytes: u64) -> Self {
        Self {
            minimum: bytes,
            preferred: bytes,
        }
    }

    /// Capacity bounds covering either of two serial uses of the same lane.
    pub fn serial_peak(self, other: Self) -> Self {
        Self {
            minimum: self.minimum.max(other.minimum),
            preferred: self.preferred.max(other.preferred),
        }
    }

    /// Prefer retaining previously funded capacity without promoting it into
    /// a new correctness minimum when a replacement is necessary.
    pub fn retaining_peak(self, bytes: u64) -> Self {
        Self {
            minimum: self.minimum,
            preferred: self.preferred.max(bytes),
        }
    }

    /// No workspace at either tier. A zero minimum with a nonzero preference
    /// still requests one best-effort admission; an existing minimum-fit owner
    /// remains reusable even when its actual capacity is zero.
    pub const fn is_empty(self) -> bool {
        self.preferred == 0
    }

    pub const fn minimum(self) -> u64 {
        self.minimum
    }
    pub const fn preferred(self) -> u64 {
        self.preferred
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_peaks_never_increase_the_correctness_minimum() {
        assert_eq!(
            CapacityRange::exact(16).retaining_peak(64),
            CapacityRange::new(16, 64).unwrap()
        );
        assert_eq!(
            CapacityRange::new(16, 48).unwrap().retaining_peak(64),
            CapacityRange::new(16, 64).unwrap()
        );
        assert_eq!(
            CapacityRange::new(16, 96).unwrap().retaining_peak(64),
            CapacityRange::new(16, 96).unwrap()
        );
    }
    #[test]
    fn capacity_bounds_are_validated_without_losing_either_value() {
        let error = CapacityRange::new(9, 8).unwrap_err().to_string();
        assert!(error.contains("minimum 9") && error.contains("preferred 8"));
        for (minimum, preferred) in [(0, 0), (1, 1), (7, 31), (0, u64::MAX)] {
            let range = CapacityRange::new(minimum, preferred).unwrap();
            assert_eq!((range.minimum(), range.preferred()), (minimum, preferred));
        }
        assert_eq!(
            CapacityRange::exact(19),
            CapacityRange::new(19, 19).unwrap()
        );
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;
    use crate::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor, PressureResponder};
    use onnx_runtime_memory_api::{MemoryError, MemoryRole, Tier};
    use std::sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    };
    const ROLE: MemoryRole = MemoryRole::Workspace { step_scoped: true };

    #[derive(Debug, Default)]
    struct PressureCount(AtomicUsize);
    impl PressureResponder for PressureCount {
        fn on_pressure(&self, _: Tier, _: u64) -> Result<u64, MemoryError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(0)
        }
    }

    #[test]
    fn optional_range_admission_never_reclaims_for_either_bound() {
        let books = LedgerGovernor::new(LeaseLedger::new(0, 128, 0));
        let observed = Arc::new(PressureCount::default());
        let responder: Arc<dyn PressureResponder> = observed.clone();
        let _registration = books
            .pressure_registry(Tier::Host)
            .unwrap()
            .register(&responder)
            .unwrap();
        let live = books
            .reserve(Tier::Host, 96, ROLE, HolderId::new(1))
            .unwrap();
        let grant = books
            .try_reserve_range(
                Tier::Host,
                CapacityRange::new(16, 64).unwrap(),
                ROLE,
                HolderId::new(2),
            )
            .unwrap()
            .unwrap();
        assert_eq!(grant.bytes(), 32);
        assert_eq!(books.used(Tier::Host), 128);
        assert!(matches!(
            books.try_reserve_range(
                Tier::Host,
                CapacityRange::new(1, 64).unwrap(),
                ROLE,
                HolderId::new(3)
            ),
            Err(MemoryError::TierExhausted { requested: 1, .. })
        ));
        assert_eq!(observed.0.load(Ordering::SeqCst), 0);
        drop(grant);
        drop(live);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn concurrent_range_claims_do_not_sell_the_same_optional_capacity() {
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new(0, 128, 0)));
        let held = Arc::new(Barrier::new(9));
        let workers: Vec<_> = (0..8)
            .map(|id| {
                let books = books.clone();
                let held = held.clone();
                std::thread::spawn(move || {
                    let result = books.try_reserve_range(
                        Tier::Host,
                        CapacityRange::new(16, 64).unwrap(),
                        ROLE,
                        HolderId::new(id),
                    );
                    held.wait();
                    result
                })
            })
            .collect();
        held.wait();
        let leases: Vec<_> = workers
            .into_iter()
            .filter_map(|worker| match worker.join().unwrap() {
                Ok(Some(lease)) => Some(lease),
                Err(MemoryError::TierExhausted { .. }) => None,
                other => panic!("unexpected range outcome: {other:?}"),
            })
            .collect();
        assert_eq!(leases.len(), 2);
        assert_eq!(leases.iter().map(|lease| lease.bytes()).sum::<u64>(), 128);
        assert_eq!(books.used(Tier::Host), 128);
        drop(leases);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[test]
    fn preferred_overflow_is_capped_but_required_overflow_preserves_the_error() {
        let books = LedgerGovernor::new(LeaseLedger::new(0, 128, 0));
        let live = books
            .reserve(Tier::Host, 1, ROLE, HolderId::new(1))
            .unwrap();
        assert!(matches!(
            books.try_reserve_range(
                Tier::Host,
                CapacityRange::exact(u64::MAX),
                ROLE,
                HolderId::new(2)
            ),
            Err(MemoryError::InvalidRequest { .. })
        ));
        assert_eq!(books.used(Tier::Host), 1);
        let rest = books
            .try_reserve_range(
                Tier::Host,
                CapacityRange::new(1, u64::MAX).unwrap(),
                ROLE,
                HolderId::new(2),
            )
            .unwrap()
            .unwrap();
        assert_eq!(rest.bytes(), 127);
        drop(rest);
        drop(live);
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn range_admission_preserves_capacity_reserved_for_mapped_growth() {
        let ledger = LeaseLedger::new(128, 0, 0);
        let books = LedgerGovernor::new(ledger.clone());
        // Model an already admitted mapped-growth transaction. Range claims
        // must not sell that same capacity to an ordinary physical lease.
        ledger.mapped_growth_reserved[Tier::Device.index()].store(40, Ordering::Release);
        let lease = books
            .try_reserve_range(
                Tier::Device,
                CapacityRange::new(16, 128).unwrap(),
                ROLE,
                HolderId::new(1),
            )
            .unwrap()
            .unwrap();
        assert_eq!(lease.bytes(), 88);
        assert!(
            books
                .try_reserve_range(
                    Tier::Device,
                    CapacityRange::new(1, 128).unwrap(),
                    ROLE,
                    HolderId::new(2)
                )
                .is_err()
        );
        drop(lease);
        assert_eq!(books.used(Tier::Device), 0);
        ledger.mapped_growth_reserved[Tier::Device.index()].store(0, Ordering::Release);
    }
}
