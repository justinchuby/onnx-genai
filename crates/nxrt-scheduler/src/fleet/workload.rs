//! Select among measured, mutually compatible executors. The caller owns
//! admission, resource sharing and replay. A case can represent any workload
//! class, provided every route uses the same case order and time horizon.
use std::num::NonZeroU32;

/// One metric measured in the same round as the completion time.
/// A weight of 100 charges one millisecond per millisecond beyond target.
#[derive(Clone, Copy, Debug)]
pub struct LatencySample {
    pub observed_ms: f64,
    pub target_ms: u32,
    pub weight_percent: NonZeroU32,
}

/// Price a single joint observation before aggregating rounds. Keeping
/// the observations paired preserves correlation between queues and work.
/// Admission limits remain independent of this ranking objective.
pub fn round_cost_ms(
    wall_ms: f64,
    latencies: impl IntoIterator<Item = LatencySample>,
) -> Option<f64> {
    if !valid(wall_ms) {
        return None;
    }
    let mut cost = wall_ms;
    for sample in latencies {
        if !valid(sample.observed_ms) {
            return None;
        }
        let over = (sample.observed_ms - f64::from(sample.target_ms)).max(0.);
        cost += over * (f64::from(sample.weight_percent.get()) / 100.);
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

/// Greedy in caller preference order. Accept a route if it covers a hole
/// or its weighted marginal savings exceed its setup charge. Later routes
/// can displace earlier choices. Only surviving routes pay setup. This is
/// a proposal for replay, not an exhaustive subset search.
pub fn assign(fallback: &[(NonZeroU32, Option<f64>)], routes: &[RouteCost]) -> Option<Assignment> {
    if fallback.iter().any(|(_, c)| c.is_some_and(|ms| !valid(ms))) {
        return None;
    }
    let weight: f64 = fallback.iter().map(|(w, _)| f64::from(w.get())).sum();
    let mut prices = fallback.to_vec();
    let mut choices = vec![None; prices.len()];
    for (i, route) in routes.iter().enumerate() {
        if route.cases_ms.len() != prices.len() || !valid(route.setup_ms) {
            return None;
        }
        let mut gain = 0.;
        let mut fills = false;
        for (&(w, old), &candidate) in prices.iter().zip(&route.cases_ms) {
            if let Some(ms) = candidate {
                if !valid(ms) {
                    return None;
                }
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
        for ((choice, (_, old)), &candidate) in
            choices.iter_mut().zip(&mut prices).zip(&route.cases_ms)
        {
            if candidate.is_some_and(|ms| old.is_none_or(|base| ms < base)) {
                *choice = Some(i);
                *old = candidate;
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn price_only_excess_latency_and_preserve_wall_only_by_default() {
        let sample = |observed_ms| LatencySample {
            observed_ms,
            target_ms: 50,
            weight_percent: NonZeroU32::new(25).unwrap(),
        };
        assert_eq!(round_cost_ms(100., []), Some(100.));
        assert_eq!(round_cost_ms(100., [sample(40.), sample(50.)]), Some(100.));
        assert_eq!(round_cost_ms(100., [sample(54.), sample(70.)]), Some(106.));
        for bad in [-1., f64::NAN, f64::INFINITY] {
            assert!(round_cost_ms(bad, []).is_none());
            assert!(round_cost_ms(10., [sample(bad)]).is_none());
        }
        assert!(round_cost_ms(f64::MAX, [sample(f64::MAX)]).is_none());
    }

    fn route<const N: usize>(setup_ms: f64, cases: [Option<f64>; N]) -> RouteCost {
        RouteCost {
            setup_ms,
            cases_ms: cases.into(),
        }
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
