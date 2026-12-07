//! Immutable routed decisions shared by provider-local expert programs.
//!
//! Route selection stays with the operator that defines its semantics. This
//! module only groups an already completed snapshot: it never reruns TopK,
//! softmax, normalization or expert placement. Contribution slots retain the
//! original row/selection order independently of expert execution order.
//!
//! All grouping storage is borrowed from one admitted operation. The returned
//! snapshot freezes those buffers until every consumer has finished; grouping
//! and iteration allocate no payload, task queue or per-expert resource grant.
use crate::{EpError, Result};
use std::{mem::MaybeUninit, num::NonZeroUsize};

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("routed expert snapshot: {}", message.into()))
}

/// One already selected expert in original row/selection order. The weight is
/// opaque: preserve its bits, including signed zero and non-finite values.
/// A consumer applies its declared arithmetic contract; this layer must not
/// skip a selected expert merely because its weight compares equal to zero.
#[derive(Clone, Copy, Debug)]
pub struct RouteDecision {
    pub expert: usize,
    pub weight: f32,
}

/// Distinct ascending expert membership and assignment counts. Private fields
/// preserve validated membership. The standalone checked constructor also allows
/// zero counts for accounting; executable snapshots expose only active experts.
#[derive(Clone, Copy)]
pub struct ExpertGroupCounts<'a> {
    experts: &'a [usize],
    counts: &'a [usize],
    indices: Option<&'a [ExpertGroupIndex]>,
    assignments: usize,
}
impl ExpertGroupCounts<'_> {
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn len(&self) -> usize {
        self.indices
            .map_or(self.experts.len(), <[ExpertGroupIndex]>::len)
    }
    pub fn assignments(&self) -> usize {
        self.assignments
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + Clone {
        (0..self.len()).map(move |ordinal| {
            let index = self
                .indices
                .map_or(ordinal, |indices| indices[ordinal].get());
            (self.experts[index], self.counts[index])
        })
    }
    pub fn expert_ids(&self) -> impl ExactSizeIterator<Item = usize> + Clone {
        self.iter().map(|(expert, _)| expert)
    }
    /// Validate an accounting view, including zero-count membership. This does
    /// not prove an execution set: use `ExpertRoutes::selected_experts` from the
    /// snapshot actually consumed by expert bodies for precise residency.
    pub fn checked<'a>(experts: &'a [usize], counts: &'a [usize]) -> Result<ExpertGroupCounts<'a>> {
        if experts.len() != counts.len() || experts.windows(2).any(|p| p[0] >= p[1]) {
            return Err(error(
                "expert count membership must be distinct, ascending and match count lengths; supply one count per expert",
            ));
        }
        let assignments = counts
            .iter()
            .try_fold(0usize, |n, &c| n.checked_add(c))
            .ok_or_else(|| error("expert assignment count exceeds addressable capacity; reduce the per-expert counts"))?;
        Ok(ExpertGroupCounts {
            experts,
            counts,
            indices: None,
            assignments,
        })
    }
}

/// A completed immutable routing snapshot. Both residency selection and expert
/// execution must consume this value; obtaining a precise residency proof and
/// then invoking a kernel that reroutes internally is not a valid use.
pub struct ExpertRoutes<'a> {
    decisions: &'a [RouteDecision],
    order: &'a [usize],
    starts: &'a [usize],
    fanout: NonZeroUsize,
    counts: ExpertGroupCounts<'a>,
}
impl<'a> ExpertRoutes<'a> {
    /// Group a completed row-major decision snapshot into stable expert buckets.
    ///
    /// `order` has one uninitialized index per decision. The other three scratch
    /// slices have respectively E, E+1 and E entries for E experts. Only active
    /// prefixes are exposed. Errors may dirty scratch but never publish a plan.
    /// No consumer can mutate decisions or grouping buffers while the plan lives.
    pub fn group(
        decisions: &'a [RouteDecision],
        order: &'a mut [MaybeUninit<usize>],
        counts: &'a mut [usize],
        starts: &'a mut [usize],
        active_experts: &'a mut [usize],
        fanout: NonZeroUsize,
    ) -> Result<Self> {
        Self::group_selected(
            decisions,
            None,
            order,
            counts,
            starts,
            active_experts,
            fanout,
        )
    }

    /// Group exactly the caller's active-task mask, preserving full original
    /// row/selection slots. The operator computes this mask using its own
    /// semantics; grouping never guesses activity from zero/NaN/other weights.
    /// Only the initialized active prefix of `order` is exposed. All decision
    /// expert IDs are validated, including excluded slots. The mask is consumed
    /// now, not retained or reevaluated during expert execution.
    pub fn group_masked(
        decisions: &'a [RouteDecision],
        included: &[bool],
        order: &'a mut [MaybeUninit<usize>],
        counts: &'a mut [usize],
        starts: &'a mut [usize],
        active_experts: &'a mut [usize],
        fanout: NonZeroUsize,
    ) -> Result<Self> {
        Self::group_selected(
            decisions,
            Some(included),
            order,
            counts,
            starts,
            active_experts,
            fanout,
        )
    }

    fn group_selected(
        decisions: &'a [RouteDecision],
        included: Option<&[bool]>,
        order: &'a mut [MaybeUninit<usize>],
        counts: &'a mut [usize],
        starts: &'a mut [usize],
        active_experts: &'a mut [usize],
        fanout: NonZeroUsize,
    ) -> Result<Self> {
        if let Some(mask) = included
            && mask.len() != decisions.len()
        {
            return Err(error(format!(
                "active-task mask has {} slots for {} decisions; supply exactly one explicit activity bit per original contribution slot",
                mask.len(),
                decisions.len()
            )));
        }
        let experts = counts.len();
        if experts == 0
            || !decisions.len().is_multiple_of(fanout.get())
            || order.len() != decisions.len()
            || experts.checked_add(1) != Some(starts.len())
            || active_experts.len() != experts
        {
            return Err(error(format!(
                "grouping requires E>0, positive fanout, complete fanout-wide rows and scratch lengths [routes,E,E+1,E]; got routes={}, k={}, order={}, counts={}, starts={}, active={}; admit buffers for the current routing geometry",
                decisions.len(),
                fanout,
                order.len(),
                experts,
                starts.len(),
                active_experts.len()
            )));
        }
        counts.fill(0);
        for (slot, decision) in decisions.iter().enumerate() {
            let count = counts.get_mut(decision.expert).ok_or_else(|| error(format!(
                "decision slot {slot} selects expert {}, outside 0..{experts}; validate routed IDs before executing expert programs", decision.expert
            )))?;
            if included.is_none_or(|mask| mask[slot]) {
                *count += 1; // bounded by the addressable decision slice
            }
        }
        starts[0] = 0;
        let mut active = 0;
        for expert in 0..experts {
            if counts[expert] != 0 {
                active_experts[active] = expert;
                active += 1;
            }
            starts[expert + 1] = starts[expert] + counts[expert];
            counts[expert] = starts[expert];
        }
        for (slot, decision) in decisions.iter().enumerate() {
            if included.is_some_and(|mask| !mask[slot]) {
                continue;
            }
            order[counts[decision.expert]].write(slot);
            counts[decision.expert] += 1;
        }
        let assignments = starts[experts];
        // SAFETY: the prefix counts partition included decision indices. Each
        // increments exactly one cursor; every exposed bucket slot is initialized once.
        // The exclusive input loan becomes immutable for the returned lifetime.
        let order =
            unsafe { std::slice::from_raw_parts(order.as_ptr().cast::<usize>(), assignments) };
        for (ordinal, &expert) in active_experts[..active].iter().enumerate() {
            counts[ordinal] = starts[expert + 1] - starts[expert];
        }
        Ok(Self {
            decisions,
            order,
            starts,
            fanout,
            counts: ExpertGroupCounts {
                experts: &active_experts[..active],
                counts: &counts[..active],
                indices: None,
                assignments,
            },
        })
    }

    pub fn empty(k: usize) -> Result<Self> {
        let fanout = NonZeroUsize::new(k).ok_or_else(|| error("routing k must be positive"))?;
        Ok(Self {
            decisions: &[],
            order: &[],
            starts: &[0],
            fanout,
            counts: ExpertGroupCounts {
                experts: &[],
                counts: &[],
                indices: None,
                assignments: 0,
            },
        })
    }
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
    /// Number of active tasks, which can be smaller than the full original
    /// contribution-slot capacity when the source supplied an activity mask.
    pub fn route_count(&self) -> usize {
        self.order.len()
    }
    /// Exact ascending active expert IDs from the same snapshot as `groups`.
    /// This borrowed set is suitable for a pre-launch residency decision; it
    /// does not itself prove weights resident or authorize a rerouting kernel.
    pub fn selected_experts(&self) -> &[usize] {
        self.counts.experts
    }
    pub fn counts(&self) -> &ExpertGroupCounts<'_> {
        &self.counts
    }
    /// Original k-wide selections, including masked slots. Execution must use
    /// `groups()` for the frozen active set; this view preserves source order.
    pub fn row_selections(
        &self,
        row: usize,
    ) -> Result<impl ExactSizeIterator<Item = (usize, f32)> + Clone> {
        let start = row
            .checked_mul(self.fanout.get())
            .ok_or_else(|| error("routing row offset overflow"))?;
        let end = start
            .checked_add(self.fanout.get())
            .ok_or_else(|| error("routing row end overflow"))?;
        let decisions = self.decisions.get(start..end).ok_or_else(|| {
            error(format!(
                "routing row {row} is outside the prepared decision plan; use a valid input row"
            ))
        })?;
        Ok(decisions.iter().map(|d| (d.expert, d.weight)))
    }
    fn expert_group(&self, expert: usize) -> ExpertGroup<'_> {
        ExpertGroup {
            expert,
            decisions: self.decisions,
            order: &self.order[self.starts[expert]..self.starts[expert + 1]],
            fanout: self.fanout,
        }
    }
    pub fn groups(&self) -> impl ExactSizeIterator<Item = ExpertGroup<'_>> + Clone {
        self.counts
            .expert_ids()
            .map(move |expert| self.expert_group(expert))
    }
}
#[derive(Clone, Copy)]
pub struct RoutedTask {
    pub row: usize,
    pub slot: usize,
    pub weight: f32,
}
/// A nonempty expert group sealed by a completed routing snapshot. The expert
/// identity and its task mapping travel together; consumers must not supply a
/// separate expert ID alongside these tasks. Empty snapshots publish no groups.
#[derive(Clone, Copy)]
pub struct ExpertGroup<'a> {
    expert: usize,
    decisions: &'a [RouteDecision],
    order: &'a [usize],
    fanout: NonZeroUsize,
}
impl<'a> ExpertGroup<'a> {
    /// Identity of the complete expert program these tasks must execute.
    pub fn expert(&self) -> usize {
        self.expert
    }
    pub fn len(&self) -> usize {
        self.order.len()
    }
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
    /// Original contribution slots in this expert's stable bucket. Borrowing
    /// these indices lets vectorized dots consume the same routed snapshot
    /// without copying or rebuilding a per-expert occurrence list.
    pub fn slots(&self) -> &'a [usize] {
        self.order
    }
    /// Borrow this group's tasks for a token-row tile without rescanning its
    /// other tasks, copying indices, or changing global expert/slot identity.
    /// Stable buckets are ordered by original slot, so two binary searches
    /// find the exact intersection. An empty tile publishes no expert group.
    pub fn for_rows(&self, rows: std::ops::Range<usize>) -> Result<Option<ExpertGroup<'a>>> {
        let row_count = self.decisions.len() / self.fanout.get();
        if rows.start > rows.end || rows.end > row_count {
            return Err(error(format!(
                "expert {} row tile {:?} is outside 0..{row_count}; supply an ordered half-open range within the prepared snapshot",
                self.expert, rows
            )));
        }
        let start = self
            .order
            .partition_point(|&slot| slot / self.fanout.get() < rows.start);
        let end = self
            .order
            .partition_point(|&slot| slot / self.fanout.get() < rows.end);
        Ok((start != end).then_some(ExpertGroup {
            order: &self.order[start..end],
            ..*self
        }))
    }

    /// Full snapshot slot capacity for a disjoint contribution destination.
    /// A body result has `len()` rows, but each task writes its original slot.
    pub fn contribution_slots(&self) -> usize {
        self.decisions.len()
    }
    pub fn iter(&self) -> impl ExactSizeIterator<Item = RoutedTask> + Clone + '_ {
        self.order.iter().map(move |&slot| RoutedTask {
            row: slot / self.fanout.get(),
            slot,
            weight: self.decisions[slot].weight,
        })
    }
}

/// Position in this snapshot's ascending active expert groups, never an expert
/// ID or contribution slot. Validate a complete schedule before executing it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ExpertGroupIndex(usize);
impl ExpertGroupIndex {
    pub const fn new(index: usize) -> Self {
        Self(index)
    }
    pub const fn get(self) -> usize {
        self.0
    }
}

/// A borrowed view of real groups in one prepared routing snapshot. Counts and
/// tasks share the same selection; original contribution slots are unchanged.
#[derive(Clone, Copy)]
pub struct ExpertSubset<'a> {
    routes: &'a ExpertRoutes<'a>,
    counts: ExpertGroupCounts<'a>,
}
impl<'a> ExpertSubset<'a> {
    /// Resolve one active-group ordinal in this snapshot and partition. Sorted
    /// partition membership permits logarithmic lookup without scanning tasks.
    pub fn group(&self, index: ExpertGroupIndex) -> Option<ExpertGroup<'a>> {
        let &expert = self.routes.counts.experts.get(index.get())?;
        if self
            .counts
            .indices
            .is_some_and(|indices| indices.binary_search(&index).is_err())
        {
            return None;
        }
        Some(self.routes.expert_group(expert))
    }

    pub fn counts(&self) -> &ExpertGroupCounts<'_> {
        &self.counts
    }
    pub fn is_empty(&self) -> bool {
        self.counts.is_empty()
    }
    pub fn groups(&self) -> impl ExactSizeIterator<Item = ExpertGroup<'_>> + Clone {
        self.counts
            .expert_ids()
            .map(move |expert| self.routes.expert_group(expert))
    }
}

/// An immutable, complete assignment of active groups to coarse partitions.
/// Default All borrows original counts without scanning or allocating. Explicit
/// partitions are validated completely before any body or admission callback.
#[derive(Clone, Copy)]
pub struct ExpertSchedule<'a> {
    routes: &'a ExpertRoutes<'a>,
    partitions: Option<&'a [&'a [ExpertGroupIndex]]>,
}
impl<'a> ExpertSchedule<'a> {
    pub fn all(routes: &'a ExpertRoutes<'a>) -> Self {
        Self {
            routes,
            partitions: None,
        }
    }
    pub fn partitioned(
        routes: &'a ExpertRoutes<'a>,
        partitions: &'a [&'a [ExpertGroupIndex]],
    ) -> Result<Self> {
        let groups = routes.counts.len();
        let mut total = 0usize;
        for (partition, indices) in partitions.iter().enumerate() {
            if indices.windows(2).any(|p| p[0] >= p[1]) {
                return Err(error(format!(
                    "partition {partition} group indices must be distinct and ascending; use active-group ordinals rather than expert IDs"
                )));
            }
            if let Some(index) = indices.last()
                && index.get() >= groups
            {
                return Err(error(format!(
                    "partition {partition} group index {} is outside 0..{groups}; index this snapshot's active groups, not the expert bank",
                    index.get()
                )));
            }
            total = total.checked_add(indices.len()).ok_or_else(|| {
                error("partition membership count overflow; assign each active group once")
            })?;
        }
        if total != groups {
            return Err(error(format!(
                "partitions contain {total} group memberships, expected {groups}; cover every active expert group exactly once before dispatch"
            )));
        }
        // Sorted individual partitions plus no pairwise intersection and exact
        // cardinality prove complete coverage. Coarse partition metadata is
        // inspected once, without allocating a bitmap or per-expert owner.
        for left in 0..partitions.len() {
            for right in left + 1..partitions.len() {
                let (a, b) = (partitions[left], partitions[right]);
                let (mut i, mut j) = (0, 0);
                while i < a.len() && j < b.len() {
                    match a[i].cmp(&b[j]) {
                        std::cmp::Ordering::Less => i += 1,
                        std::cmp::Ordering::Greater => j += 1,
                        std::cmp::Ordering::Equal => {
                            return Err(error(format!(
                                "active group index {} (expert {}) is assigned to partitions {left} and {right}; assign each group to exactly one partition",
                                a[i].get(),
                                routes.counts.experts[a[i].get()]
                            )));
                        }
                    }
                }
            }
        }
        Ok(Self {
            routes,
            partitions: Some(partitions),
        })
    }
    pub fn subsets(&self) -> impl ExactSizeIterator<Item = ExpertSubset<'_>> + Clone {
        (0..self.partitions.map_or(1, <[&[ExpertGroupIndex]]>::len)).map(move |partition| {
            let mut counts = self.routes.counts;
            if let Some(partitions) = self.partitions {
                let indices = partitions[partition];
                counts.indices = Some(indices);
                // Selected positions are distinct and in range; their sum is
                // bounded by the original addressable route count.
                counts.assignments = indices.iter().map(|index| counts.counts[index.get()]).sum();
            }
            ExpertSubset {
                routes: self.routes,
                counts,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_consumers_execute_the_same_snapshot_in_independent_group_order() {
        // Per-row original selection order differs from ascending expert order.
        // A regrouped reduction would lose the small contribution in row zero.
        let decisions = [
            RouteDecision {
                expert: 2,
                weight: 1.0e20,
            },
            RouteDecision {
                expert: 0,
                weight: -1.0e20,
            },
            RouteDecision {
                expert: 1,
                weight: 3.25,
            },
            RouteDecision {
                expert: 1,
                weight: -0.0,
            },
            RouteDecision {
                expert: 2,
                weight: 0.5,
            },
            RouteDecision {
                expert: 0,
                weight: -2.0,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 6];
        let mut counts = [usize::MAX; 4];
        let mut starts = [usize::MAX; 5];
        let mut active = [usize::MAX; 4];
        let plan = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(3).unwrap(),
        )
        .unwrap();
        assert_eq!(plan.selected_experts(), &[0, 1, 2]);
        assert_eq!(
            plan.counts().iter().collect::<Vec<_>>(),
            [(0, 2), (1, 2), (2, 2)]
        );
        assert_eq!(plan.route_count(), 6);
        assert_eq!(
            plan.row_selections(1)
                .unwrap()
                .map(|(e, w)| (e, w.to_bits()))
                .collect::<Vec<_>>(),
            [
                (1, (-0.0f32).to_bits()),
                (2, 0.5f32.to_bits()),
                (0, (-2.0f32).to_bits())
            ]
        );
        let mut contributions = [f32::NAN; 6];
        let mut writes = [0; 6];
        let mut calls = [0; 2];
        // Two synchronous test consumers execute different complete expert
        // bodies, with consumer 1 preceding consumer 0. No consumer routes.
        // This verifies the shared contract, not real CPU/GPU execution.
        for consumer in [1, 0] {
            for tasks in plan.groups() {
                let expert = tasks.expert();
                if expert % 2 != consumer {
                    continue;
                }
                calls[consumer] += 1;
                for task in tasks.iter() {
                    let x = [1.0f32, 2.0][task.row];
                    let first = x * (expert + 1) as f32;
                    let activated = first.max(0.0);
                    let down = activated / (expert + 1) as f32;
                    contributions[task.slot] = down * task.weight;
                    writes[task.slot] += 1;
                }
            }
        }
        assert_eq!(calls, [2, 1]);
        assert_eq!(writes, [1; 6]);
        let result: Vec<_> = contributions
            .chunks_exact(3)
            .map(|row| row.iter().fold(0.0f32, |sum, &v| sum + v))
            .collect();
        assert_eq!(result, [3.25, -3.0]);
        assert_eq!(contributions[3].to_bits(), (-0.0f32).to_bits());
        assert!(plan.row_selections(2).is_err());
        assert!(plan.row_selections(usize::MAX).is_err());
    }

    #[test]
    fn masked_groups_keep_original_slots_and_use_only_the_explicit_activity_mask() {
        let decisions = [
            RouteDecision {
                expert: 9,
                weight: f32::from_bits(0x7fc00042),
            },
            RouteDecision {
                expert: 5,
                weight: 1e-9,
            },
            RouteDecision {
                expert: 9,
                weight: 0.25,
            },
            RouteDecision {
                expert: 5,
                weight: -0.0,
            },
            RouteDecision {
                expert: 2,
                weight: f32::INFINITY,
            },
            RouteDecision {
                expert: 2,
                weight: 0.75,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 6];
        let mut counts = [usize::MAX; 10];
        let mut starts = [usize::MAX; 11];
        let mut experts = [usize::MAX; 10];
        for mask in [
            [false, false, true, false, true, false],
            [false; 6],
            // The generic grouping contract must also preserve explicitly
            // included NaN, tiny and signed-zero weights without reclassification.
            [true, true, false, true, false, false],
        ] {
            let routes = ExpertRoutes::group_masked(
                &decisions,
                &mask,
                &mut order,
                &mut counts,
                &mut starts,
                &mut experts,
                NonZeroUsize::new(2).unwrap(),
            )
            .unwrap();
            let expected: Vec<_> = decisions
                .iter()
                .enumerate()
                .filter(|(slot, _)| mask[*slot])
                .map(|(slot, d)| (d.expert, slot, slot / 2, d.weight.to_bits()))
                .collect();
            let mut actual: Vec<_> = routes
                .groups()
                .flat_map(|group| {
                    assert_eq!(group.contribution_slots(), 6);
                    group
                        .iter()
                        .map(|task| (group.expert(), task.slot, task.row, task.weight.to_bits()))
                        .collect::<Vec<_>>()
                })
                .collect();
            actual.sort_by_key(|x| x.1);
            assert_eq!(actual, expected);
            assert_eq!(routes.route_count(), expected.len());
            assert_eq!(routes.counts().assignments(), expected.len());
            assert_eq!(routes.is_empty(), expected.is_empty());
            assert_eq!(
                routes
                    .row_selections(0)
                    .unwrap()
                    .next()
                    .unwrap()
                    .1
                    .to_bits(),
                decisions[0].weight.to_bits()
            );
            assert_eq!(routes.selected_experts().contains(&5), mask[1] || mask[3]);
        }
    }

    #[test]
    fn row_tiles_intersect_stable_buckets_without_rebasing_expert_or_slot_ids() {
        let decisions = [9, 2, 2, 9, 9, 5, 2, 9].map(|expert| RouteDecision { expert, weight: 1. });
        let mask = [true, true, true, false, true, true, true, true];
        let mut order = [MaybeUninit::uninit(); 8];
        let mut counts = [0; 10];
        let mut starts = [0; 11];
        let mut experts = [0; 10];
        let routes = ExpertRoutes::group_masked(
            &decisions,
            &mask,
            &mut order,
            &mut counts,
            &mut starts,
            &mut experts,
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        for group in routes.groups() {
            let full: Vec<_> = group.iter().map(|task| (task.row, task.slot)).collect();
            for (start, end) in [(0, 0), (0, 1), (1, 3), (3, 4), (4, 4), (0, 4)] {
                let expected: Vec<_> = full
                    .iter()
                    .copied()
                    .filter(|(row, _)| (start..end).contains(row))
                    .collect();
                let tile = group.for_rows(start..end).unwrap();
                if let Some(tile) = tile {
                    assert_eq!(tile.expert(), group.expert());
                    assert_eq!(tile.contribution_slots(), 8);
                    assert_eq!(
                        tile.slots(),
                        expected.iter().map(|(_, slot)| *slot).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        tile.iter()
                            .map(|task| (task.row, task.slot))
                            .collect::<Vec<_>>(),
                        expected
                    );
                    assert_eq!(
                        tile.for_rows(0..4).unwrap().unwrap().len(),
                        tile.len(),
                        "a wider second intersection must not resurrect excluded tasks"
                    );
                } else {
                    assert!(expected.is_empty());
                }
            }
            for (start, end) in [(3, 2), (0, 5), (usize::MAX, usize::MAX)] {
                let message = group.for_rows(start..end).err().unwrap().to_string();
                assert!(
                    message.contains("row tile") && message.contains("outside 0..4"),
                    "{message}"
                );
            }
        }
    }

    #[test]
    fn masked_group_rejects_wrong_mask_and_invalid_inactive_expert_ids() {
        for (mask, expert, reason) in [
            (&[][..], 0, "one explicit activity bit"),
            (&[false][..], 2, "slot 0 selects expert 2, outside 0..2"),
        ] {
            let decisions = [RouteDecision {
                expert,
                weight: f32::NAN,
            }];
            let mut order = [MaybeUninit::uninit(); 1];
            let mut counts = [0; 2];
            let mut starts = [0; 3];
            let mut experts = [0; 2];
            let message = ExpertRoutes::group_masked(
                &decisions,
                mask,
                &mut order,
                &mut counts,
                &mut starts,
                &mut experts,
                NonZeroUsize::new(1).unwrap(),
            )
            .err()
            .unwrap()
            .to_string();
            assert!(message.contains(reason), "{message}");
        }
    }

    #[test]
    fn repeated_routes_allow_fanout_larger_than_expert_count() {
        let decisions = [
            RouteDecision {
                expert: 0,
                weight: 1.0,
            },
            RouteDecision {
                expert: 1,
                weight: 2.0,
            },
            RouteDecision {
                expert: 0,
                weight: 3.0,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 3];
        let mut counts = [0; 2];
        let mut starts = [0; 3];
        let mut active = [0; 2];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(3).unwrap(),
        )
        .unwrap();
        let groups = routes
            .groups()
            .map(|g| {
                (
                    g.expert(),
                    g.iter().map(|t| (t.row, t.slot)).collect::<Vec<_>>(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(groups, [(0, vec![(0, 0), (0, 2)]), (1, vec![(0, 1)])]);
    }

    #[test]
    fn group_rejects_bad_geometry_and_expert_ids_without_publishing_a_plan() {
        let good = [RouteDecision {
            expert: 0,
            weight: 1.0,
        }];
        let bad = [RouteDecision {
            expert: 2,
            weight: 1.0,
        }];
        for case in 0..7 {
            let mut order = [MaybeUninit::uninit(); 2];
            let mut counts = [0; 2];
            let mut starts = [0; 3];
            let mut active = [0; 2];
            let (decisions, olen, clen, slen, alen, k) = match case {
                0 => (&good[..], 1, 0, 1, 0, 1),
                1 => (&good[..], 1, 2, 3, 2, 3),
                2 => (&good[..], 1, 2, 3, 2, 2),
                3 => (&good[..], 0, 2, 3, 2, 1),
                4 => (&good[..], 1, 2, 2, 2, 1),
                5 => (&good[..], 1, 2, 3, 1, 1),
                _ => (&bad[..], 1, 2, 3, 2, 1),
            };
            let error = match ExpertRoutes::group(
                decisions,
                &mut order[..olen],
                &mut counts[..clen],
                &mut starts[..slen],
                &mut active[..alen],
                NonZeroUsize::new(k).unwrap(),
            ) {
                Ok(_) => panic!("invalid case {case} published a snapshot"),
                Err(error) => error.to_string(),
            };
            assert!(error.contains("routed expert snapshot"), "{error}");
            if case == 6 {
                assert!(
                    error.contains("slot 0 selects expert 2, outside 0..2"),
                    "{error}"
                );
            } else {
                assert!(error.contains("admit buffers"), "{error}");
            }
        }
    }

    #[test]
    fn empty_group_and_dirty_scratch_reuse_publish_only_live_prefixes() {
        let mut order = [MaybeUninit::new(usize::MAX); 2];
        let mut counts = [usize::MAX; 3];
        let mut starts = [usize::MAX; 4];
        let mut active = [usize::MAX; 3];
        for decisions in [
            &[
                RouteDecision {
                    expert: 2,
                    weight: f32::from_bits(0x7fc00032),
                },
                RouteDecision {
                    expert: 2,
                    weight: f32::NEG_INFINITY,
                },
            ][..],
            &[],
            &[RouteDecision {
                expert: 0,
                weight: -0.0,
            }][..],
        ] {
            let plan = ExpertRoutes::group(
                decisions,
                &mut order[..decisions.len()],
                &mut counts,
                &mut starts,
                &mut active,
                NonZeroUsize::new(1).unwrap(),
            )
            .unwrap();
            assert_eq!(plan.route_count(), decisions.len());
            assert_eq!(plan.is_empty(), decisions.is_empty());
            assert_eq!(plan.counts().assignments(), decisions.len());
            let actual = plan
                .groups()
                .flat_map(|tasks| {
                    let expert = tasks.expert();
                    tasks
                        .iter()
                        .map(move |task| (expert, task.row, task.slot, task.weight.to_bits()))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let expected = decisions
                .iter()
                .enumerate()
                .map(|(slot, d)| (d.expert, slot, slot, d.weight.to_bits()))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            assert_eq!(
                plan.selected_experts().len(),
                usize::from(!decisions.is_empty())
            );
        }
        assert!(ExpertRoutes::empty(0).is_err());
        let empty = ExpertRoutes::empty(2).unwrap();
        assert!(empty.selected_experts().is_empty());
        assert_eq!(empty.groups().len(), 0);
        assert!(empty.row_selections(0).is_err());
    }
    #[test]
    fn partition_views_preserve_sparse_ids_counts_and_original_slots() {
        let decisions = [
            RouteDecision {
                expert: 9,
                weight: 0.1,
            },
            RouteDecision {
                expert: 2,
                weight: 0.9,
            },
            RouteDecision {
                expert: 5,
                weight: 0.4,
            },
            RouteDecision {
                expert: 9,
                weight: 0.6,
            },
            RouteDecision {
                expert: 2,
                weight: -0.5,
            },
            RouteDecision {
                expert: 5,
                weight: 1.5,
            },
        ];
        let mut order = [MaybeUninit::uninit(); 6];
        let mut counts = [0; 10];
        let mut starts = [0; 11];
        let mut active = [0; 10];
        let routes = ExpertRoutes::group(
            &decisions,
            &mut order,
            &mut counts,
            &mut starts,
            &mut active,
            NonZeroUsize::new(2).unwrap(),
        )
        .unwrap();
        let first = [ExpertGroupIndex::new(0), ExpertGroupIndex::new(2)];
        let second = [ExpertGroupIndex::new(1)];
        let parts = [&first[..], &[][..], &second[..]];
        let schedule = ExpertSchedule::partitioned(&routes, &parts).unwrap();
        assert_eq!(schedule.subsets().len(), 3);
        let mut ids = Vec::new();
        let mut slots = Vec::new();
        for (index, subset) in schedule.subsets().enumerate() {
            let expected = match index {
                0 => vec![(2, 2), (9, 2)],
                1 => vec![],
                _ => vec![(5, 2)],
            };
            assert_eq!(subset.counts().iter().collect::<Vec<_>>(), expected);
            assert_eq!(subset.counts().len(), expected.len());
            assert_eq!(
                subset.counts().assignments(),
                expected.iter().map(|(_, n)| n).sum::<usize>()
            );
            assert_eq!(subset.is_empty(), expected.is_empty());
            assert_eq!(subset.groups().len(), expected.len());
            for ordinal in [0, 1, 2, 3, usize::MAX] {
                let expected_expert = routes
                    .selected_experts()
                    .get(ordinal)
                    .copied()
                    .filter(|expert| expected.iter().any(|&(id, _)| id == *expert));
                let group = subset.group(ExpertGroupIndex::new(ordinal));
                assert_eq!(group.map(|group| group.expert()), expected_expert);
                if let Some(group) = group {
                    assert_eq!(group.contribution_slots(), decisions.len());
                    assert!(
                        group
                            .iter()
                            .all(|task| decisions[task.slot].expert == group.expert())
                    );
                }
            }

            for group in subset.groups() {
                ids.push(group.expert());
                for task in group.iter() {
                    slots.push(task.slot);
                    assert_eq!(task.row, task.slot / 2);
                    assert_eq!(task.weight.to_bits(), decisions[task.slot].weight.to_bits());
                    assert_eq!(group.expert(), decisions[task.slot].expert);
                    assert_eq!(group.contribution_slots(), 6);
                }
            }
        }
        assert_eq!(ids, [2, 9, 5]);
        assert_eq!(slots, [1, 4, 0, 3, 2, 5]);
        let all = ExpertSchedule::all(&routes);
        assert_eq!(all.subsets().len(), 1);
        assert_eq!(
            all.subsets()
                .next()
                .unwrap()
                .counts()
                .iter()
                .collect::<Vec<_>>(),
            [(2, 2), (5, 2), (9, 2)]
        );
    }
}
