//! Select among measured, mutually compatible executors. The caller owns
//! admission, resource sharing and replay. A case can represent any workload
//! class, provided every route uses the same case order and time horizon.
use std::num::NonZeroU32;

/// One metric measured in the same round as the completion time.
/// A weight of 100 charges one millisecond per millisecond beyond target.
#[derive(Clone, Copy, Debug)]
pub struct LatencySample {
    pub observed_ms: f64,
    pub target_ms: f64,
    pub weight_percent: NonZeroU32,
}

/// Price a single joint observation before aggregating rounds. Keeping
/// the observations paired preserves correlation between queues and work.
/// Admission limits remain independent of this ranking objective.
pub fn round_cost_ms(
    wall_ms: f64,
    latencies: impl IntoIterator<Item = LatencySample>,
) -> Option<f64> {
    price_ms(wall_ms, latencies, f64::INFINITY)
}

/// Rank work that could move to another resource. Credit at most the
/// duration of this phase against each affected latency target. Pass only
/// metrics whose measured interval includes the phase. This optimistic
/// price is for prioritizing trials, never for admitting a placement.
pub fn phase_cost_ms(
    duration_ms: f64,
    latencies: impl IntoIterator<Item = LatencySample>,
) -> Option<f64> {
    price_ms(duration_ms, latencies, duration_ms)
}

fn price_ms(
    wall_ms: f64,
    latencies: impl IntoIterator<Item = LatencySample>,
    max_reduction_ms: f64,
) -> Option<f64> {
    if !valid(wall_ms) {
        return None;
    }
    let mut cost = wall_ms;
    for sample in latencies {
        if !valid(sample.observed_ms) || !valid(sample.target_ms) {
            return None;
        }
        let over = (sample.observed_ms - sample.target_ms).max(0.);
        cost += over.min(max_reduction_ms) * (f64::from(sample.weight_percent.get()) / 100.);
    }
    cost.is_finite().then_some(cost)
}

/// A missing measurement means that the route cannot serve this case.
pub struct RouteCost {
    pub cases_ms: Vec<Option<f64>>,
    /// One amortized charge for opening this route across the entire mix.
    pub setup_ms: f64,
}

#[derive(Debug, PartialEq)]
pub struct Assignment {
    /// Index in the supplied routes for each case, or None for the already
    /// available fallback. Stable ties prefer the fallback, then input order.
    pub routes: Vec<Option<usize>>,
    pub workload_ms: f64,
    pub setup_ms: f64,
}

fn valid(ms: f64) -> bool {
    ms.is_finite() && ms >= 0.
}

/// A missing or invalid measurement invalidates the entire weighted score.
pub fn weighted_mean(costs: &[(NonZeroU32, Option<f64>)]) -> Option<f64> {
    let mut total = 0.;
    let mut weight = 0.;
    for &(count, cost) in costs {
        let w = f64::from(count.get());
        total += w * cost.filter(|&ms| valid(ms))?;
        weight += w;
    }
    (weight > 0. && total.is_finite()).then(|| total / weight)
}

/// Minimize weighted execution time plus the setup of each retained route.
/// For a fixed set of open routes each case takes its cheapest measurement,
/// so only routes with a positive setup charge need subset enumeration.
/// Bound the extra work by one million route/case comparisons per proposal.
/// Larger tables retain the linear marginal-gain policy. The caller must
/// still replay the proposed assignment before deploying it.
pub fn assign(fallback: &[(NonZeroU32, Option<f64>)], routes: &[RouteCost]) -> Option<Assignment> {
    if fallback.is_empty()
        || fallback.iter().any(|(_, c)| c.is_some_and(|ms| !valid(ms)))
        || routes.iter().any(|r| {
            r.cases_ms.len() != fallback.len()
                || !valid(r.setup_ms)
                || r.cases_ms.iter().flatten().any(|&ms| !valid(ms))
        })
    {
        return None;
    }
    let paid = routes.iter().filter(|r| r.setup_ms > 0.).count();
    const MAX_COMPARISONS: usize = 1_000_000;
    let subsets = u32::try_from(paid)
        .ok()
        .and_then(|bits| 1usize.checked_shl(bits));
    let Some(subsets) =
        subsets.filter(|&n| n <= MAX_COMPARISONS / fallback.len() / routes.len().max(1))
    else {
        return marginal(fallback, routes);
    };
    let mut best: Option<Assignment> = None;
    let mut prices = Vec::with_capacity(fallback.len());
    let mut choices = vec![None; fallback.len()];
    for mut mask in 0..subsets {
        prices.clear();
        prices.extend_from_slice(fallback);
        choices.fill(None);
        let mut setup_ms = 0.;
        for (i, route) in routes.iter().enumerate() {
            if route.setup_ms > 0. {
                let open = mask & 1 != 0;
                mask >>= 1;
                if !open {
                    continue;
                }
                setup_ms += route.setup_ms;
            }
            apply(i, route, &mut prices, &mut choices);
        }
        let Some(workload_ms) = weighted_mean(&prices) else {
            continue;
        };
        let cost = workload_ms + setup_ms;
        // An unused paid route is strictly dominated by the subset without
        // it. Ascending masks also visit that subset first on rounded ties.
        if cost.is_finite()
            && best.as_ref().is_none_or(|b| {
                let old = b.workload_ms + b.setup_ms;
                cost < old || (cost == old && choices < b.routes)
            })
        {
            best = Some(Assignment {
                routes: choices.clone(),
                workload_ms,
                setup_ms,
            });
        }
    }
    best
}

fn apply(
    i: usize,
    route: &RouteCost,
    prices: &mut [(NonZeroU32, Option<f64>)],
    choices: &mut [Option<usize>],
) {
    for ((choice, (_, old)), &candidate) in choices.iter_mut().zip(prices).zip(&route.cases_ms) {
        if candidate.is_some_and(|ms| old.is_none_or(|base| ms < base)) {
            *choice = Some(i);
            *old = candidate;
        }
    }
}

fn marginal(fallback: &[(NonZeroU32, Option<f64>)], routes: &[RouteCost]) -> Option<Assignment> {
    let weight: f64 = fallback.iter().map(|(w, _)| f64::from(w.get())).sum();
    let mut prices = fallback.to_vec();
    let mut choices = vec![None; prices.len()];
    for (i, route) in routes.iter().enumerate() {
        let mut gain = 0.;
        let mut fills = false;
        for (&(w, old), &candidate) in prices.iter().zip(&route.cases_ms) {
            if let Some(ms) = candidate {
                if let Some(base) = old {
                    gain += (base - ms).max(0.) * f64::from(w.get());
                } else {
                    fills = true;
                }
            }
        }
        if !fills && gain <= route.setup_ms * weight {
            continue;
        }
        apply(i, route, &mut prices, &mut choices);
    }
    let workload_ms = weighted_mean(&prices)?;
    let mut used = vec![false; routes.len()];
    for &i in choices.iter().flatten() {
        used[i] = true;
    }
    let setup_ms: f64 = routes
        .iter()
        .zip(used)
        .filter(|(_, active)| *active)
        .map(|(r, _)| r.setup_ms)
        .sum();
    (setup_ms + workload_ms).is_finite().then_some(Assignment {
        routes: choices,
        workload_ms,
        setup_ms,
    })
}

/// Bounded forward selection over independently calibrated alternatives.
/// Each round adds one owner to the best measured combination of the
/// previous width. A proposal must be measured before it can seed a round.
pub struct JointSearch {
    width: usize,
    remaining: usize,
}

impl JointSearch {
    /// With n independent owners, at most n-1 pairs, n-2 triples, etc.
    /// can be measured. Variants of one owner compete for the same slot.
    pub fn new(owners: usize, budget: usize) -> Self {
        let n = owners as u128;
        let possible = n * n.saturating_sub(1) / 2;
        Self {
            width: 1,
            remaining: possible.min(budget as u128) as usize,
        }
    }

    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// Supply successful trials as (distinct owners, joint cost in ms,
    /// caller's handle). Equal costs retain input order. A handle identifies
    /// the entire measured variant, including any configuration choices.
    pub fn propose<'a, T: Copy>(
        &mut self,
        measured: impl IntoIterator<Item = (&'a [usize], f64, T)>,
    ) -> Vec<(T, T)> {
        if self.remaining == 0 {
            return vec![];
        }
        let mut trials: Vec<_> = measured
            .into_iter()
            .filter(|(owners, ms, _)| {
                valid(*ms) && (owners.len() == self.width || owners.len() == 1)
            })
            .collect();
        trials.sort_by(|a, b| a.1.total_cmp(&b.1));
        let Some(&(owners, _, anchor)) = trials.iter().find(|t| t.0.len() == self.width) else {
            return vec![];
        };
        let mut seen: std::collections::BTreeSet<_> = owners.iter().copied().collect();
        let proposals: Vec<_> = trials
            .into_iter()
            .filter_map(|(ids, _, extra)| {
                let &[id] = ids else { return None };
                seen.insert(id).then_some((anchor, extra))
            })
            .take(self.remaining)
            .collect();
        self.remaining -= proposals.len();
        self.width += 1;
        proposals
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn joint_search_uses_measured_winners_and_bounds_each_round() {
        let mut search = super::JointSearch::new(4, 4);
        let trials = [
            (&[0][..], 6., "slow"),
            (&[1], 4., "b"),
            (&[0], 3., "a"),
            (&[2], 4., "c"),
            (&[3], 5., "d"),
            (&[3], f64::NAN, "invalid"),
        ];
        assert_eq!(search.propose(trials), [("a", "b"), ("a", "c"), ("a", "d")]);
        // The second pair won in practice. Let that measurement, not the
        // ordering of the single-owner trials, decide the next anchor.
        let pairs = [(&[0, 1][..], 5., "ab"), (&[0, 2], 2., "ac")];
        assert_eq!(
            search.propose(trials.into_iter().chain(pairs)),
            [("ac", "b")]
        );
        assert_eq!(search.remaining(), 0);
        assert!(search.propose(trials).is_empty());
        let mut all = super::JointSearch::new(3, usize::MAX);
        assert_eq!(all.remaining(), 3);
        assert_eq!(all.propose(trials[..4].iter().copied()).len(), 2);
        assert!(all.propose(trials).is_empty());
        assert_eq!(super::JointSearch::new(1, usize::MAX).remaining(), 0);
    }

    use super::*;
    #[test]
    fn price_only_excess_latency_and_preserve_wall_only_by_default() {
        let sample = |observed_ms| LatencySample {
            observed_ms,
            target_ms: 50.,
            weight_percent: NonZeroU32::new(25).unwrap(),
        };
        assert_eq!(round_cost_ms(100., []), Some(100.));
        assert_eq!(round_cost_ms(100., [sample(40.), sample(50.)]), Some(100.));
        assert_eq!(round_cost_ms(100., [sample(54.), sample(70.)]), Some(106.));
        for bad in [-1., f64::NAN, f64::INFINITY] {
            assert!(round_cost_ms(bad, []).is_none());
            assert!(round_cost_ms(10., [sample(bad)]).is_none());
            assert!(
                round_cost_ms(
                    10.,
                    [LatencySample {
                        target_ms: bad,
                        ..sample(20.)
                    }]
                )
                .is_none()
            );
        }
        assert!(round_cost_ms(f64::MAX, [sample(f64::MAX)]).is_none());
    }

    #[test]
    fn phase_price_caps_each_penalty_at_the_work_that_can_move() {
        let sample = |observed_ms| LatencySample {
            observed_ms,
            target_ms: 50.,
            weight_percent: NonZeroU32::new(200).unwrap(),
        };
        let metrics = [sample(45.), sample(53.), sample(90.)];
        assert_eq!(phase_cost_ms(10., []), Some(10.));
        assert_eq!(phase_cost_ms(10., metrics), Some(36.));
        assert_eq!(round_cost_ms(10., metrics), Some(96.));
        assert_eq!(phase_cost_ms(0., metrics), Some(0.));
        assert_eq!(phase_cost_ms(f64::NAN, metrics), None);
        assert_eq!(phase_cost_ms(10., [sample(f64::INFINITY)]), None);
    }

    fn route<const N: usize>(setup_ms: f64, cases: [Option<f64>; N]) -> RouteCost {
        RouteCost {
            setup_ms,
            cases_ms: cases.into(),
        }
    }

    #[test]
    fn setup_can_outweigh_the_last_case_after_another_route_takes_over() {
        let fallback = [(NonZeroU32::MIN, Some(100.)); 2];
        let routes = [
            route(9., [Some(80.), Some(99.)]),
            route(3., [Some(70.), None]),
        ];
        // Opening the first route saves 10.5 ms initially but only 0.5 ms
        // after the second one wins the first case.
        let chosen = assign(&fallback, &routes).unwrap();
        assert_eq!(chosen.routes, [Some(1), None]);
        assert_eq!(chosen.workload_ms + chosen.setup_ms, 88.);
        let reversed = assign(
            &fallback,
            &[
                route(3., [Some(70.), None]),
                route(9., [Some(80.), Some(99.)]),
            ],
        )
        .unwrap();
        assert_eq!(reversed.routes, [Some(0), None]);
        assert_eq!(reversed.workload_ms + reversed.setup_ms, 88.);
    }

    #[test]
    fn prefer_a_slower_shared_route_when_no_fallback_meets_the_limits() {
        let fallback = [(NonZeroU32::MIN, None); 2];
        let routes = [
            route(8., [Some(10.), None]),
            route(8., [None, Some(10.)]),
            route(3., [Some(11.), Some(11.)]),
        ];
        let chosen = assign(&fallback, &routes).unwrap();
        assert_eq!(chosen.routes, [Some(2), Some(2)]);
        assert_eq!(chosen.setup_ms, 3.);
        assert_eq!(chosen.workload_ms, 11.);
    }

    #[test]
    fn small_tables_match_independent_case_enumeration() {
        // Enumerate assignments rather than open sets. Includes missing
        // measurements, expensive routes, ties, and imbalanced frequencies.
        let mut seed = 1u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = (seed >> 24) % 8;
            (x > 1).then_some(f64::from(x))
        };
        for _ in 0..256 {
            let fallback = [1, 2, 5].map(|w| (NonZeroU32::new(w).unwrap(), draw()));
            let routes = [0., 0.5, 2.].map(|charge| route(charge, [draw(), draw(), draw()]));
            let best = (0..64usize)
                .filter_map(|mut code| {
                    let mut used = [false; 3];
                    let mut cost = 0.;
                    for (i, (weight, base)) in fallback.iter().enumerate() {
                        let choice = code % 4;
                        code /= 4;
                        let ms = if choice == 0 {
                            *base
                        } else {
                            used[choice - 1] = true;
                            routes[choice - 1].cases_ms[i]
                        }?;
                        cost += ms * f64::from(weight.get()) / 8.;
                    }
                    for (active, r) in used.into_iter().zip(&routes) {
                        if active {
                            cost += r.setup_ms;
                        }
                    }
                    Some(cost)
                })
                .min_by(f64::total_cmp);
            assert_eq!(
                assign(&fallback, &routes).map(|a| a.workload_ms + a.setup_ms),
                best
            );
        }
    }

    #[test]
    fn large_tables_do_not_overflow_the_search_budget() {
        let routes = (0..128).map(|_| route(1., [Some(2.)])).collect::<Vec<_>>();
        let chosen = assign(&[(NonZeroU32::MIN, Some(10.))], &routes).unwrap();
        assert_eq!(chosen.routes, [Some(0)]);
        assert_eq!(chosen.setup_ms, 1.);
    }

    #[test]
    fn shared_setup_and_missing_fallback() {
        let one = NonZeroU32::MIN;
        let fallback = [
            (one, None),
            (one, Some(20.)),
            (one, Some(20.)),
            (one, Some(20.)),
        ];
        let plans = [
            route(5., [Some(19.), None, None, None]),
            route(1., [Some(10.), None, None, None]),
            route(2., [None, Some(10.), None, None]),
            route(1., [None, None, Some(10.), Some(20.)]),
            route(1., [None, None, None, Some(16.)]),
        ];
        assert_eq!(
            assign(&fallback, &plans),
            Some(Assignment {
                routes: vec![Some(1), Some(2), Some(3), None],
                workload_ms: 12.5,
                setup_ms: 4.
            })
        );
        assert!(assign(&fallback, &plans[2..]).is_none());
    }
    #[test]
    fn weight_controls_setup_and_invalid_data_fails_closed() {
        let one = NonZeroU32::MIN;
        let nine = NonZeroU32::new(9).unwrap();
        let routes = [route(2., [Some(10.), None])];
        let pick = |a, b| {
            assign(&[(a, Some(20.)), (b, Some(20.))], &routes)
                .unwrap()
                .routes
        };
        assert_eq!(pick(one, nine), [None, None]);
        assert_eq!(pick(nine, one), [Some(0), None]);
        assert!(assign(&[], &[]).is_none());
        let base = [(one, Some(10.))];
        assert!(assign(&base, &routes).is_none());
        for bad in [-1., f64::NAN, f64::INFINITY] {
            assert!(assign(&base, &[route(bad, [None])]).is_none());
            assert!(assign(&base, &[route(0., [Some(bad)])]).is_none());
            assert!(assign(&[(one, Some(bad))], &[]).is_none());
        }
    }
}
