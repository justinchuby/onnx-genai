//! Measure every candidate over the same prompt distribution. A guard can
//! route individual lengths to its resident whole decoder without reloading.
use super::*;
use nxrt_scheduler::fleet::workload::{RouteCost, assign, weighted_mean};
use std::num::NonZeroU32;

struct Sample {
    weight: NonZeroU32,
    reference: Vec<Vec<u32>>,
    whole_ms: Option<f64>,
}

struct Trial {
    placement: Placement,
    regions: Vec<(u32, NonZeroUsize)>,
    costs: Vec<(NonZeroUsize, Option<f64>)>,
    setup: SetupCharge,
}

pub(super) struct Mix {
    whole_setup_ms: f64,
    trials: Vec<Trial>,
    model: usize,
    samples: Vec<Sample>,
}

impl Mix {
    pub(super) fn new(config: &Config) -> Option<Self> {
        let model = config.drift_search.as_ref()?.decode_guard?;
        let weights = config.models.get(model)?.guard_prompt_weights.as_ref()?;
        Some(Self {
            whole_setup_ms: 0.,
            trials: vec![],
            model,
            samples: weights
                .iter()
                .map(|&weight| Sample {
                    weight,
                    reference: vec![],
                    whole_ms: None,
                })
                .collect(),
        })
    }

    pub(super) fn needs_alternate(&self) -> bool {
        self.samples.iter().any(|s| s.whole_ms.is_none())
    }

    // Evaluate each measured owner without opening more sessions. Only one
    // proposed combination consumes a replay slot, regardless of its depth count.
    pub(super) fn combined(&self, config: &Config) -> Option<(Placement, Score)> {
        self.trials
            .iter()
            .filter_map(|owner| {
                let (placement, workload_ms, setup_ms) = self.combine(owner, &self.trials)?;
                Some((
                    placement,
                    Score {
                        schedules: config.schedules(),
                        workload_ms,
                        setup_ms,
                    },
                ))
            })
            .min_by(|a, b| a.1.total().total_cmp(&b.1.total()))
    }

    fn combine(&self, owner: &Trial, others: &[Trial]) -> Option<(Placement, f64, f64)> {
        use nxrt_apple_placement::fleet::{GuardPrefix, Regions};
        let depth = owner.placement.cut(self.model)?;
        let pool = nxrt_ep_ane::prefill::ProgramPool::default();
        let mut trials = vec![owner];
        for other in others {
            let Some(cut) = other.placement.cut(self.model) else {
                continue;
            };
            if cut >= depth {
                continue;
            }
            let mut comparable = other.placement.clone();
            for (model, value) in &mut comparable.cuts {
                if *model == self.model {
                    *value = depth;
                }
            }
            if comparable == owner.placement
                && other
                    .costs
                    .iter()
                    .map(|c| c.0)
                    .eq(owner.costs.iter().map(|c| c.0))
                && pool.prefix_view(&owner.regions, &other.regions).is_ok()
            {
                trials.push(other);
            }
        }
        if trials.len() < 2 {
            return None;
        }
        let fallback = self
            .samples
            .iter()
            .map(|s| (s.weight, s.whole_ms))
            .collect::<Vec<_>>();
        let costs = trials
            .iter()
            .enumerate()
            .map(|(i, trial)| RouteCost {
                cases_ms: trial.costs.iter().map(|c| c.1).collect(),
                // All combinations use this primary. The owner pays the
                // bank floor once. Each shorter route pays its own excess.
                setup_ms: if i == 0 { 0. } else { trial.setup.prefix_ms },
            })
            .collect::<Vec<_>>();
        let decision = assign(&fallback, &costs)?;
        let mut placement = owner.placement.clone();
        let mut groups = vec![vec![]; trials.len()];
        for (&(rows, _), choice) in owner.costs.iter().zip(decision.routes) {
            if let Some(i) = choice {
                groups[i].push(rows);
                placement.guarded_rows.push(rows);
            }
        }
        if groups[0].is_empty() {
            return None;
        }
        let mut prefixes = vec![];
        for (trial, mut rows) in trials.into_iter().zip(groups).skip(1) {
            if rows.is_empty() {
                continue;
            }
            rows.sort_unstable();
            prefixes.push(GuardPrefix {
                cut: trial.placement.cut(self.model)?,
                rows,
                regions: Regions(trial.regions.clone()),
            });
        }
        if prefixes.is_empty() {
            return None;
        }
        placement.guarded_rows.sort_unstable();
        placement.combination = Some(Combo {
            owner: owner.regions.clone(),
            prefixes,
        });
        Some((
            placement,
            decision.workload_ms,
            owner.setup.total_ms + decision.setup_ms,
        ))
    }

    pub(super) fn evaluate(
        &mut self,
        config: &Config,
        placement: &Placement,
        workers: &[Worker],
        assigned: &Assigned,
        ready: &[Ready],
        reopen: Option<&Score>,
    ) -> anyhow::Result<(Option<Score>, Vec<NonZeroUsize>)> {
        let validating = reopen.is_some();
        let entry = &ready[self.model];
        let guard = placement.decode_guard == Some(self.model);
        let baseline = placement.whole.len() == config.models.len();
        let margin = config
            .drift_search
            .as_ref()
            .and_then(|s| s.min_pipeline_gain_percent)
            .unwrap_or(3.);
        if let Some(combo) = &placement.combination {
            ensure!(
                assigned[self.model] == combo.owner,
                NoPlacement("reopened guard funding changed")
            );
        }
        let mut eligible = vec![];
        let mut approved = vec![];
        let mut costs = Vec::with_capacity(self.samples.len());
        let mut setup = SetupCharge::default();
        let mut primary_costs = vec![];
        ensure!(
            entry.extra_rows.len() + 1 == self.samples.len(),
            "model {} has {} extra lengths for {} weighted prompts. Recheck guard_prompts and weights",
            self.model,
            entry.extra_rows.len(),
            self.samples.len()
        );
        let base = NonZeroUsize::new(entry.tokens)
            .context("empty weighted prompt. Supply multiple tokens")?;
        for (index, (sample, rows)) in self
            .samples
            .iter_mut()
            .zip(std::iter::once(base).chain(entry.extra_rows.iter().copied()))
            .enumerate()
        {
            let force_whole = guard && validating && !placement.guarded_rows.contains(&rows);
            let case = PromptCase {
                extra: index.checked_sub(1),
                force_whole,
            };
            let branch = placement.combination.as_ref().and_then(|c| {
                c.prefixes
                    .iter()
                    .find(|b| b.rows.binary_search(&rows).is_ok())
            });
            let counters = if let Some(branch) = branch {
                &entry
                    .branches
                    .get(&branch.cut)
                    .context("missing guard counters. Reopen all calibrated prefixes")?
                    .1
            } else {
                &entry.counters
            };
            let calls = counters.snapshot().1;
            println!(
                "{}",
                json!({"weighted_prompt":index, "rows":rows, "weight":sample.weight, "validation":validating, "force_whole":force_whole})
            );
            if validating && guard && !force_whole {
                let pair = guard_prompts::compare(
                    config,
                    workers,
                    counters,
                    case.extra,
                    &mut sample.reference,
                )?;
                primary_costs.push((sample.weight, pair.whole));
                // Keep a losing length on its measured resident primary. A
                // missing cost on both paths still invalidates the whole mix.
                if pair.guard.is_some() {
                    approved.push(rows);
                }
                costs.push((sample.weight, pair.guard.or(pair.whole)));
                continue;
            }
            let result = measure(
                config,
                workers,
                assigned,
                &mut sample.reference,
                case,
                SetupBasis::for_placement(placement, self.whole_setup_ms),
                Calibration::Full,
            );
            let (score, charge) = match result {
                Err(e)
                    if guard
                        && !validating
                        && e.is::<PredictionMismatch>()
                        && !(index == 0
                            && config
                                .drift_search
                                .as_ref()
                                .is_some_and(|s| s.amortize_setup)) =>
                {
                    println!(
                        "{}",
                        json!({"rows":rows, "rejected":"prediction_mismatch", "reason":e.to_string()})
                    );
                    (None, SetupCharge::default())
                }
                other => other?,
            };
            // The whole reference is always first. Retain every token sequence
            // even if one of its latency limits rules out that route.
            let measured = score.as_ref().map(|s| s.workload_ms);
            if baseline && !validating {
                sample.whole_ms = measured;
            }
            if index == 0 {
                setup = charge;
            }
            let mut selected = measured;
            if force_whole {
                ensure!(
                    counters.snapshot().1 == calls,
                    "model {} dispatched ANE for {rows} rows on a Drift-only length. Check the forced primary route",
                    self.model
                );
                primary_costs.push((sample.weight, measured));
            } else if guard {
                let ran = counters.snapshot().1 > calls;
                let use_guard = ran && guard_prompts::admit(sample.whole_ms, measured, margin);
                eligible.push((rows, measured.filter(|_| use_guard)));
                if use_guard {
                    approved.push(rows);
                } else {
                    selected = sample.whole_ms;
                }
                println!(
                    "{}",
                    json!({"weighted_guard_rows":rows,"whole_ms":sample.whole_ms,"guard_ms":measured,"accepted":use_guard})
                );
            }
            costs.push((sample.weight, selected));
        }
        let mut setup_ms = setup.total_ms;
        if baseline && !validating {
            self.whole_setup_ms = setup_ms;
        }
        let workload = weighted_mean(&costs);
        if let Some(chosen) = reopen.filter(|_| guard) {
            // Retain both original cold-start estimates. Either executor may
            // already be warm by the time the first guarded length is replayed.
            setup_ms = chosen.setup_ms;
            let primary = weighted_mean(&primary_costs).map(|ms| ms + self.whole_setup_ms);
            let candidate = workload.map(|ms| ms + setup_ms);
            let accepted = !approved.is_empty() && guard_prompts::admit(primary, candidate, margin);
            println!(
                "{}",
                json!({"guard_replay":self.model,"retained_rows":approved,"whole_score_ms":primary,"guard_score_ms":candidate,
                "min_gain_percent":margin,"accepted":accepted})
            );
            ensure!(
                accepted,
                NoPlacement(
                    "reopened guard missed a per-length or weighted gain or latency target"
                )
            );
        }
        if !validating
            && !approved.is_empty()
            && placement.cut(self.model).is_some()
            && config
                .drift_search
                .as_ref()
                .is_some_and(|s| s.combine_guard_cuts)
        {
            self.trials.push(Trial {
                placement: placement.clone(),
                regions: assigned[self.model].clone(),
                costs: eligible,
                setup,
            });
        }
        approved.sort_unstable();
        let score = workload
            .filter(|_| !guard || validating || !approved.is_empty())
            .map(|workload_ms| Score {
                schedules: config.schedules(),
                workload_ms,
                setup_ms,
            });
        Ok((score, approved))
    }
}

#[test]
fn a_rare_length_can_veto_a_cut_but_cannot_dominate_its_score() {
    let one = NonZeroU32::MIN;
    let nine = NonZeroU32::new(9).unwrap();
    let wins = |short, long| {
        let whole = weighted_mean(&[(short, Some(100.)), (long, Some(200.))]);
        // The short prompt stays on the primary. Only the long one gains.
        let mixed = weighted_mean(&[(short, Some(100.)), (long, Some(180.))]);
        guard_prompts::admit(whole, mixed, 3.)
    };
    assert!(wins(one, nine));
    assert!(!wins(nine, one));
    assert_eq!(weighted_mean(&[(nine, Some(100.)), (one, None)]), None);
}

#[test]
fn combine_only_compatible_depths_with_distinct_winning_lengths() {
    let n = |i| NonZeroUsize::new(i).unwrap();
    let mut mix = Mix {
        model: 0,
        whole_setup_ms: 0.,
        trials: vec![],
        samples: (0..3)
            .map(|_| Sample {
                weight: NonZeroU32::MIN,
                reference: vec![],
                whole_ms: Some(100.),
            })
            .collect(),
    };
    let trial = |depth, last, prices: [Option<f64>; 3]| Trial {
        placement: Placement {
            decode_guard: Some(0),
            ..Default::default()
        }
        .with_cut(0, n(depth), true),
        regions: vec![(last, n(8))],
        costs: [n(4), n(8), n(6)].into_iter().zip(prices).collect(),
        setup: SetupCharge::default(),
    };
    let deep = trial(4, 7, [Some(70.), None, None]);
    let mut shallow = trial(2, 5, [Some(80.), Some(85.), None]);
    let (p, cost, _) = mix.combine(&deep, std::slice::from_ref(&shallow)).unwrap();
    assert_eq!(cost, 85.);
    assert_eq!(p.guarded_rows, [n(4), n(8)]);
    assert_eq!(p.combination.as_ref().unwrap().prefixes[0].rows, [n(8)]);
    assert!(p.replayed_guard(vec![n(4)]).is_err());
    assert!(p.replayed_guard(vec![n(8)]).is_err());
    assert!(p.replayed_guard(vec![n(4), n(6), n(8)]).is_err());
    let mut expanded = p.clone();
    expanded.guarded_rows = vec![n(2), n(4), n(6), n(8)];
    expanded.combination.as_mut().unwrap().prefixes[0].rows = vec![n(6), n(8)];
    assert_eq!(expanded.replayed_guard(vec![n(4), n(8)]).unwrap(), p);
    let mid = trial(3, 6, [None, None, Some(55.)]);
    let (multi, workload, _) = mix
        .combine(&deep, &[mid, trial(2, 5, [None, Some(85.), None])])
        .unwrap();
    assert_eq!(workload, 70.);
    assert_eq!(multi.combination.as_ref().unwrap().prefixes.len(), 2);
    assert_eq!(multi.replayed_guard(vec![n(4), n(6), n(8)]).unwrap(), multi);
    assert!(multi.replayed_guard(vec![n(4), n(6)]).is_err());
    assert!(multi.replayed_guard(vec![n(6), n(8)]).is_err());
    // The owner's total includes the primary. The compatible prefix
    // contributes its own measured first use but no duplicate bank floor.
    shallow.setup.total_ms = 40.;
    shallow.setup.prefix_ms = 1.;
    let mut owner = trial(4, 7, [Some(70.), None, None]);
    owner.setup.total_ms = 12.;
    let (_, _, charge) = mix.combine(&owner, std::slice::from_ref(&shallow)).unwrap();
    assert_eq!(charge, 13.);
    shallow.setup.prefix_ms = 6.;
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());
    shallow.setup = SetupCharge::default();
    shallow.placement.staged.push(0);
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());
    shallow.placement.staged.clear();
    shallow.regions[0].1 = n(9);
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());
    shallow.regions[0].1 = n(8);
    mix.samples[2].whole_ms = None;
    assert!(mix.combine(&deep, std::slice::from_ref(&shallow)).is_none());

    // The deepest trial has different execution settings. It must not
    // prevent compatible shallower owners from competing.
    mix.samples[2].whole_ms = Some(100.);
    let mut isolated = trial(8, 9, [None, None, Some(55.)]);
    isolated.placement.staged.push(0);
    mix.trials = vec![deep, shallow, isolated];
    let config = Config {
        cpu_cores: None,
        cpu_core_candidates: vec![],
        ane_weight_bytes: 8,
        ane_max_regions: None,
        setup_us_per_region: 0,
        runs: n(1),
        models: vec![],
        drift_search: None,
    };
    let (chosen, score) = mix.combined(&config).unwrap();
    assert_eq!(chosen, p);
    assert_eq!(score.total(), 85.);
}
