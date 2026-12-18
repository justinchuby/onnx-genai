//! Measure every candidate over the same prompt distribution. A guard can
//! route individual lengths to its resident whole decoder without reloading.
use super::*;
use std::num::NonZeroU32;

struct Sample {
    weight: NonZeroU32,
    reference: Vec<Vec<u32>>,
    whole_ms: Option<f64>,
}

pub(super) struct Mix {
    model: usize,
    samples: Vec<Sample>,
}

impl Mix {
    pub(super) fn new(config: &Config) -> Option<Self> {
        let model = config.drift_search.as_ref()?.decode_guard?;
        let weights = config.models.get(model)?.guard_prompt_weights.as_ref()?;
        Some(Self {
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
            let calls = entry.counters.snapshot().1;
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
                let ran = entry.counters.snapshot().1 > calls;
                if validating {
                    ensure!(
                        ran,
                        "model {} reopened guard did not dispatch ANE for {rows} rows. Recalibrate with a funded prefix",
                        self.model
                    );
                } else {
                    let use_guard = ran && guard_prompts::admit(sample.whole_ms, measured, margin);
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
