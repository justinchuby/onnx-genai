//! Extend an already funded guard to other measured prompt lengths.
//! Reuse the winning sessions so no alternate can silently change its slots.
use super::*;

/// Project the funded fraction of the optimized full graph onto the
/// importer’s residual boundaries. This estimates uniform bytes per block
/// only for sampling. Each actual prefix is optimized and admitted afresh.
pub(super) fn suggest_cuts(
    ready: &Ready,
    assigned: &[(u32, NonZeroUsize)],
    probes: NonZeroUsize,
) -> Vec<NonZeroUsize> {
    let offered: u128 = ready
        .offers
        .iter()
        .map(|r| r.weight_bytes.get() as u128)
        .sum();
    let funded: u128 = assigned.iter().map(|(_, bytes)| bytes.get() as u128).sum();
    if offered == 0 || funded == 0 || ready.residuals < 2 || ready.tokens < 2 {
        return vec![];
    }
    let upper =
        ((ready.residuals as u128 * funded / offered) as usize).clamp(1, ready.residuals - 1);
    let count = probes.get().min(upper);
    (1..=count)
        .filter_map(|k| NonZeroUsize::new((k as u128 * upper as u128 / count as u128) as usize))
        .collect()
}

pub(super) fn check_lengths(
    model: &Model,
    base: usize,
    rows: &[NonZeroUsize],
) -> anyhow::Result<()> {
    let mut seen = std::collections::HashSet::from([base]);
    for r in rows {
        ensure!(
            r.get() > 1
                && r.get() <= model.context.get().saturating_sub(model.decode_steps)
                && seen.insert(r.get()),
            "invalid guard prompt length {r}. Supply distinct multi-row lengths including the base prompt and leave room for decode"
        );
    }
    Ok(())
}

pub(super) fn calibrate(
    config: &Config,
    workers: &[Worker],
    ready: &Ready,
    model: usize,
) -> anyhow::Result<Vec<NonZeroUsize>> {
    let mut accepted = vec![];
    for (index, &rows) in ready.extra_rows.iter().enumerate() {
        let mut reference = vec![];
        let selected = match compare(
            config,
            workers,
            &ready.counters,
            Some(index),
            &mut reference,
        ) {
            Err(e) if e.is::<PredictionMismatch>() => {
                println!(
                    "{}",
                    json!({"model":model,"rows":rows,"rejected":"prediction_mismatch","reason":e.to_string()})
                );
                false
            }
            result => result?.guard.is_some(),
        };
        println!(
            "{}",
            json!({"model":model,"guard_rows":rows,"accepted":selected})
        );
        if selected {
            accepted.push(rows);
        }
    }
    accepted.sort_unstable();
    Ok(accepted)
}

#[derive(Default)]
struct Samples {
    wall: Vec<f64>,
    latency: Vec<LatencySamples>,
}

/// A missing whole cost means Drift missed a latency limit. A missing
/// guard cost disqualifies this length, even when its warmup ran on ANE.
pub(super) struct Comparison {
    pub whole: Option<f64>,
    pub guard: Option<f64>,
}

pub(super) fn compare(
    config: &Config,
    workers: &[Worker],
    counters: &Counters,
    index: Option<usize>,
    reference: &mut Vec<Vec<u32>>,
) -> anyhow::Result<Comparison> {
    let case = PromptCase {
        extra: index,
        force_whole: false,
    };
    // The primary is the same mapped whole graph. Warm it even when
    // the first measured round happens to start with the alternate.
    trial_case(
        workers,
        Schedule::Isolated,
        "guard_reference",
        0,
        reference,
        PromptCase {
            force_whole: true,
            ..case
        },
    )?;
    trial_case(
        workers,
        Schedule::Serial,
        "guard_warmup",
        0,
        reference,
        case,
    )?;
    let mut dispatched = false;
    let mix = config
        .arrival_mix()
        .context("guard calibration requires an arrival mix")?;
    let mut costs = [0.; 2];
    let mut eligible = [true; 2];
    for arrival in mix {
        let mut pair = [Samples::default(), Samples::default()];
        for round in 0..config.runs.get() {
            for offset in 0..2 {
                let side = (round + offset) % 2;
                let calls = counters.snapshot().1;
                let (wall, requests) = trial_case(
                    workers,
                    arrival.schedule,
                    ["guard_whole", "guard_trial"][side],
                    round,
                    reference,
                    PromptCase {
                        force_whole: side == 0,
                        ..case
                    },
                )?;
                if counters.snapshot().1 > calls {
                    ensure!(
                        side == 1,
                        "whole Drift reference dispatched ANE for extra prompt {index:?} in round {round}. Check the forced primary route"
                    );
                    dispatched = true;
                }
                let sample = &mut pair[side];
                sample.wall.push(wall);
                sample
                    .latency
                    .resize_with(workers.len(), LatencySamples::default);
                for (stats, request) in sample.latency.iter_mut().zip(&requests) {
                    stats.record(request);
                }
            }
        }
        for (i, sample) in pair.iter_mut().enumerate() {
            costs[i] += median(&mut sample.wall) * f64::from(arrival.weight.get());
            eligible[i] &= meets_limits(
                config,
                &mut sample.latency,
                arrival.schedule,
                ["guard_whole", "guard_trial"][i],
            );
        }
    }
    let weight: f64 = mix.iter().map(|a| f64::from(a.weight.get())).sum();
    let [whole, guard] = costs.map(|v| v / weight);
    let margin = config
        .drift_search
        .as_ref()
        .and_then(|s| s.min_pipeline_gain_percent)
        .unwrap_or(3.);
    let primary = eligible[0].then_some(whole);
    let accepted = dispatched && admit(primary, eligible[1].then_some(guard), margin);
    println!(
        "{}",
        json!({"guard_prompt_index":index,"whole_ms":whole,"guard_ms":guard,"eligible":eligible,
         "timed_ane_dispatch":dispatched,"min_gain_percent":margin,"accepted":accepted})
    );
    Ok(Comparison {
        whole: primary,
        guard: accepted.then_some(guard),
    })
}

pub(super) fn admit(whole: Option<f64>, guard: Option<f64>, margin: f64) -> bool {
    guard.is_some_and(|cost| whole.is_none_or(|ms| cost < ms * (1. - margin / 100.)))
}

#[test]
fn extra_lengths_must_clear_latency_and_cost_gates_independently() {
    assert!(!admit(Some(100.), Some(97.), 3.));
    assert!(admit(Some(100.), Some(96.), 3.));
    assert!(!admit(Some(100.), None, 3.));
    assert!(admit(None, Some(110.), 3.));
    assert!(!admit(None, None, 3.));
}
