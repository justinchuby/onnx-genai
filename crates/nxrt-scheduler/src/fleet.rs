//! Provider-independent planning for a fleet of staged executors.
//! Estimates propose experiments only. Admission and replay must validate
//! the actual executors before deploying their routes.
use crate::residency::{ResidencyBudget, ResidencyOffer};
use std::num::NonZeroUsize;
pub mod workload;

/// Exact measured prefill shapes, grouped by the executor that serves them.
/// A miss leaves the caller on its primary path. The table never extrapolates
/// to unseen lengths or chooses a device on behalf of a provider.
#[derive(Clone, Debug)]
pub struct PrefillRoutes<T> {
    index: std::collections::BTreeMap<NonZeroUsize, usize>,
    routes: Vec<T>,
}
impl<T> Default for PrefillRoutes<T> {
    fn default() -> Self {
        Self {
            index: Default::default(),
            routes: vec![],
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RouteError {
    #[error("empty prefill route. Supply at least one calibrated multi-token length")]
    Empty,
    #[error("invalid prefill length {0}. Supply strictly increasing multi-token lengths")]
    Invalid(NonZeroUsize),
    #[error("prefill length {0} already has a route. Assign each length to one executor")]
    Conflict(NonZeroUsize),
}

impl<T> PrefillRoutes<T> {
    /// Validate the entire group before adding any of its keys.
    pub fn insert(&mut self, rows: &[NonZeroUsize], route: T) -> Result<(), RouteError> {
        if rows.is_empty() {
            return Err(RouteError::Empty);
        }
        let mut previous = NonZeroUsize::MIN;
        for &n in rows {
            if n <= previous {
                return Err(RouteError::Invalid(n));
            }
            if self.index.contains_key(&n) {
                return Err(RouteError::Conflict(n));
            }
            previous = n;
        }
        self.index
            .extend(rows.iter().map(|&n| (n, self.routes.len())));
        self.routes.push(route);
        Ok(())
    }

    pub fn get_mut(&mut self, rows: usize) -> Option<&mut T> {
        self.routes
            .get_mut(*self.index.get(&NonZeroUsize::new(rows)?)?)
    }

    /// Transform each executor once, preserving every calibrated mapping.
    pub fn try_map<U, E>(&self, f: impl FnMut(&T) -> Result<U, E>) -> Result<PrefillRoutes<U>, E> {
        Ok(PrefillRoutes {
            index: self.index.clone(),
            routes: self.routes.iter().map(f).collect::<Result<_, _>>()?,
        })
    }
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> PrefillRoutes<U> {
        PrefillRoutes {
            index: self.index.clone(),
            routes: self.routes.iter().map(f).collect(),
        }
    }
}

/// Marginal benefit of an independently placeable region. Several regions
/// can first become available at the same one-based stage boundary.
#[derive(Clone, Copy, Debug)]
pub struct RegionCost {
    pub boundary: NonZeroUsize,
    pub offer: ResidencyOffer,
}

/// Whether to sample beyond the first region that cannot be funded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixCoverage {
    /// Independent regions may still pay off after an earlier miss.
    Partial,
    /// Every profitable region through the boundary must fit.
    Complete,
}

/// The caller supplies the per-owner grant from fleet admission. A prefix
/// must leave at least one stage for the suffix.
#[derive(Clone, Copy, Debug)]
pub struct PrefixSearch<'a> {
    pub boundaries: usize,
    pub budget: ResidencyBudget,
    pub coverage: PrefixCoverage,
    pub max_trials: NonZeroUsize,
    /// Already scheduled by the caller, outside this trial allowance.
    pub explicit: &'a [NonZeroUsize],
}

impl PrefixSearch<'_> {
    /// Spend the resident allowance in dependency order, preserving the
    /// caller's preference among regions at the same depth.
    pub fn propose(&self, regions: impl IntoIterator<Item = RegionCost>) -> Vec<NonZeroUsize> {
        sample(&self.funded_points(regions), self.max_trials, self.explicit)
    }

    /// Start at the deepest useful prefix, then use measured feasibility
    /// to probe the transition to shallower, lower-work placements.
    pub fn refine(&self, regions: impl IntoIterator<Item = RegionCost>) -> PrefixRefinement {
        let explicit: std::collections::HashSet<_> = self.explicit.iter().copied().collect();
        let depths = self
            .funded_points(regions)
            .into_iter()
            .map(|(depth, _)| depth)
            .filter(|depth| !explicit.contains(depth))
            .collect();
        PrefixRefinement::new(depths, self.max_trials)
    }

    fn funded_points(
        &self,
        regions: impl IntoIterator<Item = RegionCost>,
    ) -> Vec<(NonZeroUsize, u128)> {
        let mut ordered: Vec<_> = regions.into_iter().collect();
        ordered.sort_by_key(|r| r.boundary);
        let mut remaining = self.budget.bytes;
        let mut slots = self
            .budget
            .max_regions
            .map_or(usize::MAX, NonZeroUsize::get);
        let mut saved = 0u128;
        let mut points = vec![];
        'layers: for layer in ordered.chunk_by(|a, b| a.boundary == b.boundary) {
            let depth = layer[0].boundary;
            if depth.get() >= self.boundaries {
                break;
            }
            let before = saved;
            for r in layer {
                let gain = r.offer.benefit();
                if gain == 0 {
                    continue;
                }
                if slots == 0 || r.offer.bytes.get() > remaining {
                    if self.coverage == PrefixCoverage::Complete {
                        break 'layers;
                    }
                    continue;
                }
                slots -= 1;
                remaining -= r.offer.bytes.get();
                saved += u128::from(gain);
            }
            if saved > before {
                points.push((depth, saved));
            }
        }
        points
    }

    /// Estimate uniform density when dependency depths are unavailable.
    /// Aggregate costs cannot establish complete coverage.
    pub fn uniform(&self, offers: impl IntoIterator<Item = ResidencyOffer>) -> Vec<NonZeroUsize> {
        if self.coverage == PrefixCoverage::Complete
            || self.budget.bytes == 0
            || self.boundaries < 2
        {
            return vec![];
        }
        let (count, bytes) = offers
            .into_iter()
            .filter(|offer| offer.benefit() > 0)
            .fold((0u128, 0u128), |(count, bytes), offer| {
                (count + 1, bytes + u128::from(offer.bytes.get()))
            });
        if count == 0 {
            return vec![];
        }
        let boundaries = self.boundaries as u128;
        let mut upper = boundaries * u128::from(self.budget.bytes) / bytes;
        if let Some(limit) = self.budget.max_regions {
            upper = upper.min(boundaries * limit.get() as u128 / count);
        }
        let upper = upper.clamp(1, boundaries - 1) as usize;
        let points: Vec<_> = (1..=upper)
            .map(|i| (NonZeroUsize::new(i).unwrap(), i as u128))
            .collect();
        sample(&points, self.max_trials, self.explicit)
    }
}

/// Bounded search over funded boundaries. Feasibility need not be
/// monotone. Keep the opposite interval available for later trials.
pub struct PrefixRefinement {
    depths: Vec<NonZeroUsize>,
    remaining: usize,
    interval: std::ops::Range<usize>,
    index: usize,
    deferred: std::collections::BinaryHeap<(usize, usize)>,
}

impl PrefixRefinement {
    fn new(depths: Vec<NonZeroUsize>, limit: NonZeroUsize) -> Self {
        let len = depths.len();
        Self {
            depths,
            remaining: limit.get().min(len),
            interval: 0..len,
            index: len.saturating_sub(1),
            deferred: Default::default(),
        }
    }

    pub fn current(&self) -> Option<NonZeroUsize> {
        (self.remaining != 0).then(|| self.depths[self.index])
    }

    /// Favor less prefix work after a pass and more after a miss.
    /// When that interval is exhausted, try the widest unexplored gap.
    pub fn advance(&mut self, feasible: bool) -> Option<NonZeroUsize> {
        self.remaining = self.remaining.saturating_sub(1);
        if self.remaining == 0 {
            return None;
        }
        let left = self.interval.start..self.index;
        let right = self.index + 1..self.interval.end;
        let (preferred, other) = if feasible {
            (left, right)
        } else {
            (right, left)
        };
        if !other.is_empty() {
            self.deferred.push((other.len(), other.start));
        }
        self.interval = if preferred.is_empty() {
            let (len, start) = self.deferred.pop()?;
            start..start + len
        } else {
            preferred
        };
        self.index = self.interval.start + self.interval.len() / 2;
        self.current()
    }
}

/// Treat explicit cuts and the deepest useful boundary as anchors. Allocate
/// remaining trials to the widest unsampled intervals by predicted savings,
/// then space their targets evenly inside each interval.
fn sample(
    points: &[(NonZeroUsize, u128)],
    probes: NonZeroUsize,
    explicit: &[NonZeroUsize],
) -> Vec<NonZeroUsize> {
    use std::collections::{BinaryHeap, HashSet};
    let Some(&(last, _)) = points.last() else {
        return vec![];
    };
    let explicit: HashSet<_> = explicit.iter().copied().collect();
    let mut cuts = vec![];
    if !explicit.contains(&last) {
        cuts.push(last);
    }
    let mut gaps = BinaryHeap::new();
    let (mut start, mut base) = (0, 0);
    for (end, &(depth, cost)) in points.iter().enumerate() {
        if depth == last || explicit.contains(&depth) {
            if end > start {
                gaps.push((cost - base, start, end, 0usize));
            }
            start = end + 1;
            base = cost;
        }
    }
    let mut counts = vec![(0, 0); points.len()];
    for _ in cuts.len()..probes.get() {
        let Some((_, start, end, n)) = gaps.pop() else {
            break;
        };
        counts[end] = (start, n + 1);
        if n + 1 < end - start {
            let base = if start == 0 { 0 } else { points[start - 1].1 };
            gaps.push(((points[end].1 - base) / (n as u128 + 2), start, end, n + 1));
        }
    }
    for (end, (mut next, n)) in counts.into_iter().enumerate() {
        if n > 0 {
            let base = if next == 0 { 0 } else { points[next - 1].1 };
            let span = points[end].1 - base;
            for i in 1..=n {
                let denom = n as u128 + 1;
                let target = base + span / denom * i as u128 + (span % denom) * i as u128 / denom;
                let index = points
                    .partition_point(|&(_, cost)| cost <= target)
                    .saturating_sub(1)
                    .clamp(next, end - (n - i) - 1);
                cuts.push(points[index].0);
                next = index + 1;
            }
        }
    }
    cuts.sort_unstable();
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;
    fn n(v: usize) -> NonZeroUsize {
        NonZeroUsize::new(v).unwrap()
    }
    #[test]
    fn measured_prefixes_refine_both_sides_without_dropping_other_intervals() {
        let depths = || (1..=5).map(n).collect();
        let mut trials = PrefixRefinement::new(depths(), n(3));
        assert_eq!(trials.current(), Some(n(5)));
        assert_eq!(trials.advance(true), Some(n(3)));
        assert_eq!(trials.advance(false), Some(n(4)));
        assert_eq!(trials.advance(true), None);
        assert_eq!(trials.current(), None);
        let mut trials = PrefixRefinement::new(depths(), n(3));
        assert_eq!(trials.advance(true), Some(n(3)));
        assert_eq!(trials.advance(true), Some(n(2)));
        // Explore every combination of pass and miss, including a
        // non-monotone result and a larger budget than the useful set.
        for mask in 0..32 {
            let mut trials = PrefixRefinement::new(depths(), n(usize::MAX));
            let mut seen = vec![];
            while let Some(cut) = trials.current() {
                assert!(!seen.contains(&cut));
                seen.push(cut);
                trials.advance(mask & (1 << (cut.get() - 1)) != 0);
            }
            seen.sort_unstable();
            assert_eq!(seen, depths());
        }
        assert_eq!(PrefixRefinement::new(vec![], n(1)).current(), None);
    }

    #[test]
    fn routes_group_shapes_and_reject_conflicts_atomically() {
        let mut routes = PrefillRoutes::default();
        routes.insert(&[n(8), n(16)], "first").unwrap();
        routes.insert(&[n(4)], "second").unwrap();
        assert_eq!(
            routes.insert(&[n(3), n(8)], "third"),
            Err(RouteError::Conflict(n(8)))
        );
        assert_eq!(
            routes.insert(&[n(1)], "decode"),
            Err(RouteError::Invalid(n(1)))
        );
        assert_eq!(
            routes.insert(&[n(5), n(5)], "bad"),
            Err(RouteError::Invalid(n(5)))
        );
        assert_eq!(routes.insert(&[], "none"), Err(RouteError::Empty));
        for i in [0, 1, 3, 5, 9] {
            assert!(routes.get_mut(i).is_none());
        }
        routes.insert(&[n(3)], "third").unwrap();
        let mut calls = 0;
        let mut workers = routes
            .try_map(|&id| {
                calls += 1;
                Ok::<_, ()>(id.to_string())
            })
            .unwrap();
        assert_eq!(calls, 3);
        workers.get_mut(16).unwrap().push('!');
        assert_eq!(workers.get_mut(8).unwrap(), "first!");
        assert_eq!(workers.map(|s| s.len()).get_mut(3).copied(), Some(5));
        assert!(
            routes
                .try_map(|&id| if id == "second" { Err(id) } else { Ok(id) })
                .is_err()
        );
        assert_eq!(routes.get_mut(4).copied(), Some("second"));
    }

    #[test]
    fn sparse_boundaries_follow_marginal_cost_and_weight_budget() {
        let regions = [
            (9, 10, 3),
            (2, 20, 4),
            (5, 5, 1),
            (5, 15, 2),
            (7, 100, 50),
            (12, 10, 1),
        ]
        .map(|(depth, resident_bytes, savings_ns)| RegionCost {
            boundary: n(depth),
            offer: ResidencyOffer {
                bytes: std::num::NonZeroU64::new(resident_bytes).unwrap(),
                prefill_savings_ns: savings_ns,
                decode_savings_ns: 0,
                setup_ns: 0,
            },
        });
        let cuts = |resident_bytes, probes| {
            PrefixSearch {
                boundaries: 12,
                budget: ResidencyBudget {
                    bytes: resident_bytes,
                    max_regions: None,
                },
                coverage: PrefixCoverage::Partial,
                max_trials: n(probes),
                explicit: &[],
            }
            .propose(regions)
        };
        assert_eq!(cuts(50, 2), [n(2), n(9)]);
        assert_eq!(cuts(50, 8), [n(2), n(5), n(9)]);
        assert_eq!(cuts(40, 8), [n(2), n(5)]);
        assert!(cuts(4, 1).is_empty());
    }

    #[test]
    fn complete_prefix_stops_before_a_partly_funded_layer() {
        let regions = [
            // A zero net benefit cannot spend either resource.
            (1, 90, 5, 0, 5),
            (1, 10, 5, 1, 5),
            (2, 10, 5, 0, 0),
            (2, 20, 5, 0, 0),
            (3, 1, 5, 0, 0),
        ]
        .map(
            |(boundary, bytes, prefill_savings_ns, decode_savings_ns, setup_ns)| RegionCost {
                boundary: n(boundary),
                offer: ResidencyOffer {
                    bytes: std::num::NonZeroU64::new(bytes).unwrap(),
                    prefill_savings_ns,
                    decode_savings_ns,
                    setup_ns,
                },
            },
        );
        let cuts = |bytes, slots, coverage| {
            PrefixSearch {
                boundaries: 4,
                budget: ResidencyBudget {
                    bytes,
                    max_regions: Some(n(slots)),
                },
                coverage,
                max_trials: n(4),
                explicit: &[],
            }
            .propose(regions)
        };
        assert_eq!(cuts(39, 4, PrefixCoverage::Complete), [n(1)]);
        assert_eq!(cuts(39, 4, PrefixCoverage::Partial), [n(1), n(2), n(3)]);
        assert_eq!(cuts(41, 2, PrefixCoverage::Complete), [n(1)]);
        assert_eq!(cuts(41, 2, PrefixCoverage::Partial), [n(1), n(2)]);
        assert_eq!(cuts(40, 3, PrefixCoverage::Complete), [n(1), n(2)]);
        assert_eq!(cuts(41, 4, PrefixCoverage::Complete), [n(1), n(2), n(3)]);
    }

    #[test]
    fn uniform_trials_respect_slots_and_need_partial_coverage() {
        let mut search = PrefixSearch {
            boundaries: 10,
            budget: ResidencyBudget {
                bytes: 100,
                max_regions: Some(n(2)),
            },
            coverage: PrefixCoverage::Partial,
            max_trials: n(1),
            explicit: &[],
        };
        let mut offers = [ResidencyOffer {
            bytes: std::num::NonZeroU64::MIN,
            prefill_savings_ns: 1,
            decode_savings_ns: 0,
            setup_ns: 0,
        }; 6];
        offers[0].setup_ns = 1;
        assert_eq!(search.uniform(offers), [n(4)]);
        assert!(search.uniform([offers[0]]).is_empty());
        search.coverage = PrefixCoverage::Complete;
        assert!(search.uniform(offers).is_empty());
    }

    #[test]
    fn fill_uncovered_cost_intervals_without_repeating_explicit_cuts() {
        let points = (1..=20).map(|i| (n(i), i as u128)).collect::<Vec<_>>();
        assert_eq!(sample(&points, n(4), &[]), [n(5), n(10), n(15), n(20)]);
        assert_eq!(sample(&points, n(2), &[n(10)]), [n(15), n(20)]);
        assert_eq!(sample(&points, n(2), &[n(10), n(20)]), [n(5), n(15)]);
        for mask in 0..64 {
            let explicit = (0..6)
                .filter(|i| mask & (1 << i) != 0)
                .map(|i| n(i + 1))
                .collect::<Vec<_>>();
            for probes in 1..=8 {
                let chosen = sample(&points[..6], n(probes), &explicit);
                assert_eq!(chosen.len(), probes.min(6 - explicit.len()));
                assert!(chosen.windows(2).all(|w| w[0] < w[1]));
                assert!(chosen.iter().all(|i| !explicit.contains(i) && i.get() <= 6));
            }
        }
    }
}
