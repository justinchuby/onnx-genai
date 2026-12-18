//! Assign one shared byte allowance across independently executable regions.
//! Each option describes the expected traffic over the same planning horizon.
//! The caller supplies positive savings relative to the already available
//! fallback, charging each retained allocation once across both phases.
use std::num::NonZeroU64;

#[derive(Debug, Clone, Copy)]
pub struct ResidencyOffer {
    pub bytes: NonZeroU64,
    pub prefill_savings_ns: u64,
    pub decode_savings_ns: u64,
    pub setup_ns: u64,
}

impl ResidencyOffer {
    fn benefit(self) -> u64 {
        self.prefill_savings_ns
            .saturating_add(self.decode_savings_ns)
            .saturating_sub(self.setup_ns)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct ResidencyPlan {
    /// Indices into the original offers, in admission order.
    pub selected: Vec<usize>,
    pub bytes: u64,
    pub savings_ns: u128,
}

/// Compare greedy benefit per byte against the best standalone choice.
/// This gives at least half the optimum for independent, additive savings
/// without an allocation proportional to the memory budget. Stable ties
/// preserve the caller's priority order.
pub fn plan_residency(offers: &[ResidencyOffer], budget: u64) -> ResidencyPlan {
    let mut order: Vec<_> = offers
        .iter()
        .enumerate()
        .filter(|(_, o)| o.bytes.get() <= budget && o.benefit() > 0)
        .map(|(i, _)| i)
        .collect();
    order.sort_by(|&i, &j| {
        let (a, b) = (offers[i], offers[j]);
        let lhs = u128::from(a.benefit()) * u128::from(b.bytes.get());
        let rhs = u128::from(b.benefit()) * u128::from(a.bytes.get());
        rhs.cmp(&lhs)
    });
    let mut plan = ResidencyPlan {
        selected: Vec::new(),
        bytes: 0,
        savings_ns: 0,
    };
    let mut best = None;
    for i in order {
        let offer = offers[i];
        if best.is_none_or(|j: usize| offers[j].benefit() < offer.benefit()) {
            best = Some(i)
        }
        if offer.bytes.get() <= budget - plan.bytes {
            plan.bytes += offer.bytes.get();
            plan.savings_ns += u128::from(offer.benefit());
            plan.selected.push(i);
        }
    }
    if let Some(i) = best
        && u128::from(offers[i].benefit()) > plan.savings_ns
    {
        return ResidencyPlan {
            selected: vec![i],
            bytes: offers[i].bytes.get(),
            savings_ns: u128::from(offers[i].benefit()),
        };
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    fn offer(bytes: u64, prefill: u64, decode: u64, setup: u64) -> ResidencyOffer {
        ResidencyOffer {
            bytes: NonZeroU64::new(bytes).unwrap(),
            prefill_savings_ns: prefill,
            decode_savings_ns: decode,
            setup_ns: setup,
        }
    }
    #[test]
    fn phases_share_one_allocation_and_setup_can_preclude_offload() {
        let options = [
            offer(5, 90, 0, 10),
            offer(5, 50, 60, 20),
            offer(2, 3, 0, 4),
            offer(7, 400, 400, 1),
        ];
        assert_eq!(
            plan_residency(&options, 6),
            ResidencyPlan {
                selected: vec![1],
                bytes: 5,
                savings_ns: 90
            }
        );
        assert!(plan_residency(&options, 0).selected.is_empty());
    }
    #[test]
    fn compare_indivisible_regions_and_break_ties_in_request_order() {
        assert_eq!(
            plan_residency(&[offer(1, 2, 0, 0), offer(100, 190, 0, 0)], 100).selected,
            vec![1]
        );
        assert_eq!(
            plan_residency(&[offer(10, 20, 0, 0); 3], 20).selected,
            vec![0, 1]
        );
        assert_eq!(
            plan_residency(&[offer(u64::MAX, u64::MAX, 0, 0); 2], u64::MAX).selected,
            vec![0]
        );
    }
}
