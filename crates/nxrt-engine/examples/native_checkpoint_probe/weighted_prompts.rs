//! Measure every candidate over the same prompt distribution. A guard can
//! route individual lengths to its resident whole decoder without reloading.
use super::*;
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
    setup_ms: f64,
}

pub(super) struct Mix {
    trials: Vec<Trial>,
    model: usize,
    samples: Vec<Sample>,
}

impl Mix {
    pub(super) fn new(config: &Config) -> Option<Self> {
        let model = config.drift_search.as_ref()?.decode_guard?;
        let weights = config.models.get(model)?.guard_prompt_weights.as_ref()?;
        Some(Self {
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

    // Keep search linear in the measured cuts. One deepest owner is
    // compared with compatible views, then only the best pair is reopened.
    pub(super) fn combined(&self, config: &Config) -> Option<(Placement, Score)> {
        let owner = self
            .trials
            .iter()
            .max_by_key(|t| t.placement.cut(self.model))?;
        self.trials
            .iter()
            .filter_map(|other| {
                let (placement, workload_ms) = self.combine(owner, other)?;
                // Conservatively charge both measured setup costs when enabled.
                Some((
                    placement,
                    Score {
                        schedules: config.schedules(),
                        workload_ms,
                        setup_ms: owner.setup_ms + other.setup_ms,
                    },
                ))
            })
            .min_by(|a, b| a.1.total().total_cmp(&b.1.total()))
    }

    fn combine(&self, owner: &Trial, other: &Trial) -> Option<(Placement, f64)> {
        use nxrt_engine::apple::fleet::{GuardPrefix, Regions};
        let cut = other.placement.cut(self.model)?;
        let mut comparable = other.placement.clone();
        comparable.cuts.clone_from(&owner.placement.cuts);
        if cut >= owner.placement.cut(self.model)?
            || comparable != owner.placement
            || nxrt_ep_ane::prefill::ProgramPool::default()
                .prefix_view(&owner.regions, &other.regions)
                .is_err()
        {
            return None;
        }
        let mut placement = owner.placement.clone();
        let mut rows = vec![];
        let mut costs = vec![];
        for ((&(length, deep), &(local, short)), sample) in
            owner.costs.iter().zip(&other.costs).zip(&self.samples)
        {
            if length != local {
                return None;
            }
            let selected = if short.is_some_and(|s| deep.is_none_or(|d| s < d)) {
                rows.push(length);
                short
            } else {
                deep
            };
            if selected.is_some() {
                placement.guarded_rows.push(length);
            }
            costs.push((sample.weight, selected.or(sample.whole_ms)));
        }
        if rows.is_empty() || rows.len() == placement.guarded_rows.len() {
            return None;
        }
        rows.sort_unstable();
        placement.guarded_rows.sort_unstable();
        placement.shorter = Some(Combo {
            owner: owner.regions.clone(),
            prefix: GuardPrefix {
                cut,
                rows,
                regions: Regions(other.regions.clone()),
            },
        });
        Some((placement, weighted_mean(&costs)?))
    }

    pub(super) fn evaluate(
        &mut self,
        config: &Config,
        placement: &Placement,
        workers: &[Worker],
        assigned: &Assigned,
        ready: &[Ready],
        validating: bool,
    ) -> anyhow::Result<(Option<Score>, Vec<NonZeroUsize>)> {
        let entry = &ready[self.model];
        let guard = placement.decode_guard == Some(self.model);
        let baseline = placement.whole.len() == config.models.len();
        let margin = config
            .drift_search
            .as_ref()
            .and_then(|s| s.min_pipeline_gain_percent)
            .unwrap_or(3.);
        if let Some(combo) = &placement.shorter {
            ensure!(
                assigned[self.model] == combo.owner,
                NoPlacement("reopened guard funding changed")
            );
        }
        let mut eligible = vec![];
        let mut approved = vec![];
        let mut costs = Vec::with_capacity(self.samples.len());
        let mut setup_ms = 0.;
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
            let counters = if placement
                .shorter
                .as_ref()
                .is_some_and(|c| c.prefix.rows.contains(&rows))
            {
                &entry
                    .shorter
                    .as_ref()
                    .context("missing shorter guard counters. Reopen both prefixes")?
                    .1
            } else {
                &entry.counters
            };
            let calls = counters.snapshot().1;
            println!(
                "{}",
                json!({"weighted_prompt":index, "rows":rows, "weight":sample.weight, "validation":validating, "force_whole":force_whole})
            );
            let result = measure(config, workers, assigned, &mut sample.reference, case);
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
                    (None, 0.)
                }
                other => other?,
            };
            // The whole reference is always first. Retain every token sequence
            // even if one of its latency limits rules out that route.
            let measured = score.as_ref().map(|s| s.workload_ms);
            if baseline && !validating {
                sample.whole_ms = measured;
            }
            setup_ms += charge;
            let mut selected = measured;
            if guard && !force_whole {
                let ran = counters.snapshot().1 > calls;
                if validating {
                    ensure!(
                        ran,
                        "model {} reopened guard did not dispatch ANE for {rows} rows. Recalibrate with a funded prefix",
                        self.model
                    );
                } else {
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
            }
            costs.push((sample.weight, selected));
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
                setup_ms,
            });
        }
        approved.sort_unstable();
        let score = weighted_mean(&costs)
            .filter(|_| !guard || validating || !approved.is_empty())
            .map(|workload_ms| Score {
                schedules: config.schedules(),
                workload_ms,
                setup_ms,
            });
        Ok((score, approved))
    }
}

fn weighted_mean(costs: &[(NonZeroU32, Option<f64>)]) -> Option<f64> {
    let mut total = 0.;
    let mut weight = 0.;
    for &(count, cost) in costs {
        let w = f64::from(count.get());
        total += w * cost?;
        weight += w;
    }
    (weight > 0.).then(|| total / weight)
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
        setup_ms: 0.,
    };
    let deep = trial(4, 7, [Some(70.), None, None]);
    let mut shallow = trial(2, 5, [Some(80.), Some(85.), None]);
    let (p, cost) = mix.combine(&deep, &shallow).unwrap();
    assert_eq!(cost, 85.);
    assert_eq!(p.guarded_rows, [n(4), n(8)]);
    assert_eq!(p.shorter.unwrap().prefix.rows, [n(8)]);
    shallow.placement.staged.push(0);
    assert!(mix.combine(&deep, &shallow).is_none());
    shallow.placement.staged.clear();
    shallow.regions[0].1 = n(9);
    assert!(mix.combine(&deep, &shallow).is_none());
    shallow.regions[0].1 = n(8);
    mix.samples[2].whole_ms = None;
    assert!(mix.combine(&deep, &shallow).is_none());
}
