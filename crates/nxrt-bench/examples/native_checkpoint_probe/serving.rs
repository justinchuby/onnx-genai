//! Exercise independent decoder sessions under shared residency limits.
//! Each thread owns its decoder and KV state. Only plans and timings cross threads.
#[path = "fleet_prefix.rs"]
mod fleet_prefix;
#[cfg(feature = "ane")]
#[path = "guard_prompts.rs"]
mod guard_prompts;
#[cfg(feature = "ane")]
#[path = "prefix_cuts.rs"]
mod prefix_cuts;
#[path = "split_probes.rs"]
mod split_probes;
#[cfg(feature = "ane")]
#[path = "weighted_prompts.rs"]
mod weighted_prompts;
use super::apple;
use anyhow::{Context, ensure};
use nxrt_engine::{Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice};
use nxrt_ep_ane::prefill::{Admission, Counters, RegionEstimate};
use nxrt_scheduler::fleet::workload::{LatencySample, round_cost_ms};
use nxrt_scheduler::residency::{ResidencyBudget, ResidencyOffer, plan_residency};
use serde::Deserialize;
use serde_json::json;
use std::{
    num::{NonZeroU32, NonZeroU64, NonZeroUsize},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Instant,
};

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    cpu_cores: Option<NonZeroUsize>,
    #[serde(default)]
    cpu_core_candidates: Vec<NonZeroUsize>,
    ane_weight_bytes: u64,
    ane_max_regions: Option<NonZeroUsize>,
    setup_us_per_region: u64,
    runs: NonZeroUsize,
    models: Vec<Model>,
    drift_search: Option<DriftSearch>,
}

/// Enumerate all subsets up to the operator's whole-graph session limit.
/// Reject an oversized search before loading a single checkpoint.
#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct DriftSearch {
    library: PathBuf,
    eligible: Vec<usize>,
    max_sessions: NonZeroUsize,
    max_candidates: NonZeroUsize,
    /// Bound the number of distinct calibrated placements reopened per CPU budget.
    max_validation_candidates: Option<NonZeroUsize>,
    /// End a trial once even its best possible median cannot advance.
    #[serde(default)]
    prune_calibration: bool,
    #[serde(default)]
    include_split: bool,
    /// Probe this many single-owner splits after measuring the whole fleet.
    split_probes: Option<NonZeroUsize>,
    /// Additional measured trials combining qualified independent splits.
    joint_split_probes: Option<NonZeroUsize>,
    /// Additional smaller admissions per shortlisted split on prediction mismatch.
    split_retries: Option<NonZeroUsize>,
    /// Omit Host-only routes when every eligible model needs a plugin decoder.
    #[serde(default)]
    require_drift_decode: bool,
    min_pipeline_gain_percent: Option<f64>,
    /// Charge first-use work once per model over its expected requests.
    #[serde(default)]
    amortize_setup: bool,
    /// Also measure literal FP16 alternatives for blockwise models.
    #[serde(default)]
    compare_literal: bool,
    /// Also try staged input for models opting into direct normalization.
    #[serde(default)]
    compare_staged: bool,
    /// Also measure the baseline without linear prefill for opted-in models.
    #[serde(default)]
    compare_swiglu_only: bool,
    /// Replay an external arrival pattern. Other clients start when this
    /// model publishes its first token. The server does not enforce this order.
    arrival_after_prefill: Option<usize>,
    /// Mutually exclusive with a single leader. Each scenario is mandatory.
    arrival_mix: Option<Vec<Arrival>>,
    /// Also try this follower on Host prefill only during a peer decode.
    #[cfg(feature = "ane")]
    decode_guard: Option<usize>,
    /// Reserve this many measured prefill cuts per full guard variant.
    #[cfg(feature = "ane")]
    guard_cut_probes: Option<NonZeroUsize>,
    /// Reopen one combination of measured depths under the same bank budget.
    #[cfg(feature = "ane")]
    #[serde(default)]
    combine_guard_cuts: bool,
    /// Compare a bounded wait for concurrent arrivals with the immediate guard.
    #[cfg(feature = "ane")]
    peer_wait_us: Option<std::num::NonZeroU16>,
    /// Additional bounded waits to compare under the same arrival mix.
    #[cfg(feature = "ane")]
    #[serde(default)]
    peer_wait_candidates_us: Vec<std::num::NonZeroU16>,
    /// Use the all-Drift candidate as the exact reference and disqualify
    /// mismatching placements without suppressing execution errors.
    #[serde(default)]
    whole_reference: bool,
    /// Model indices with both prefill executors retained for online trials.
    #[cfg(feature = "ane")]
    #[serde(default)]
    adaptive_prefill: Vec<usize>,
}

#[cfg(feature = "ane")]
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct Combo {
    owner: Vec<(u32, NonZeroUsize)>,
    prefixes: Vec<nxrt_apple_placement::fleet::GuardPrefix>,
}

#[derive(Default, Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct Placement {
    #[cfg(feature = "ane")]
    #[serde(skip_serializing_if = "Option::is_none")]
    combination: Option<Combo>,
    #[cfg(feature = "ane")]
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_banks: Option<nxrt_apple_placement::fleet::Regions>,
    #[cfg(feature = "ane")]
    #[serde(skip_serializing_if = "Vec::is_empty")]
    guarded_rows: Vec<NonZeroUsize>,
    whole: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    cuts: Vec<(usize, NonZeroUsize)>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    prefill_only: Vec<usize>,
    decode_only: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    recovery: Option<split_probes::Recovery>,
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_guard: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    peer_wait_us: Option<std::num::NonZeroU16>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    literal: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    staged: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    swiglu_only: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tile_rows: Vec<(usize, NonZeroUsize)>,
}

impl Placement {
    #[cfg(feature = "ane")]
    fn replayed_guard(&self, rows: Vec<NonZeroUsize>) -> anyhow::Result<Self> {
        ensure!(
            !rows.is_empty()
                && rows.windows(2).all(|p| p[0] < p[1])
                && rows
                    .iter()
                    .all(|r| self.guarded_rows.binary_search(r).is_ok()),
            NoPlacement("replayed guard needs a nonempty subset of its calibrated lengths")
        );
        let mut result = self.clone();
        if let Some(combo) = &mut result.combination {
            let mut assigned = 0;
            for branch in &mut combo.prefixes {
                branch.rows.retain(|r| rows.binary_search(r).is_ok());
                ensure!(
                    !branch.rows.is_empty(),
                    NoPlacement("one prefill depth lost every length during replay")
                );
                assigned += branch.rows.len();
            }
            ensure!(
                assigned < rows.len(),
                NoPlacement("primary prefill depth lost every length during replay")
            );
        }
        result.guarded_rows = rows;
        Ok(result)
    }

    fn with_cut(&self, index: usize, cut: NonZeroUsize, prefill_only: bool) -> Self {
        let mut candidate = self.clone();
        candidate.whole.retain(|&j| j != index);
        candidate.decode_only.retain(|&j| j != index);
        candidate.cuts.push((index, cut));
        if prefill_only {
            candidate.prefill_only.push(index);
        }
        candidate
    }

    fn cut(&self, model: usize) -> Option<NonZeroUsize> {
        self.cuts
            .iter()
            .find_map(|&(i, c)| (i == model).then_some(c))
    }

    #[cfg(feature = "ane")]
    fn with_adaptive(&self, indices: &[usize]) -> Self {
        let mut result = self.clone();
        // Both routes consume the same primary session. Never promote
        // a Host-only model or consume another whole-graph slot.
        result.whole.retain(|i| {
            if indices.contains(i) {
                result.decode_only.push(*i);
                false
            } else {
                true
            }
        });
        result
    }
}

impl Config {
    fn validate_cores(&self, available: NonZeroUsize) -> anyhow::Result<()> {
        ensure!(
            self.cpu_core_candidates.is_empty() || self.cpu_cores.is_none(),
            "specify cpu_cores or cpu_core_candidates, not both"
        );
        ensure!(
            self.cpu_core_candidates.windows(2).all(|w| w[0] < w[1]),
            "cpu_core_candidates must increase strictly so the first feasible budget is the smallest"
        );
        ensure!(
            self.cpu_cores
                .iter()
                .chain(&self.cpu_core_candidates)
                .all(|&n| n <= available),
            "requested more than the available {available} CPU workers. Reduce cpu_cores or cpu_core_candidates"
        );
        Ok(())
    }

    fn arrival_mix(&self) -> Option<&[Arrival]> {
        self.drift_search.as_ref()?.arrival_mix.as_deref()
    }

    fn schedules(&self) -> Vec<Schedule> {
        if let Some(mix) = self.arrival_mix() {
            return mix.iter().map(|a| a.schedule).collect();
        }
        if let Some(i) = self
            .drift_search
            .as_ref()
            .and_then(|search| search.arrival_after_prefill)
        {
            return vec![Schedule::DuringDecode(i)];
        }
        // Model simultaneous arrivals by default for an HTTP deployment.
        // Serial and staggered scheduling are standalone experiments.
        #[cfg(feature = "ane")]
        if self.models.iter().any(|m| m.id.is_some()) {
            return vec![Schedule::Concurrent];
        }
        if self.models.len() == 1 {
            vec![Schedule::Serial]
        } else {
            vec![Schedule::Serial, Schedule::Concurrent, Schedule::Staggered]
        }
    }

    fn placements(&self) -> anyhow::Result<Vec<Placement>> {
        for (i, m) in self.models.iter().enumerate() {
            if m.dynamic_attention {
                ensure!(
                    m.pipeline_cuts.is_empty() && m.prefill_cuts.is_empty(),
                    "model {i} uses dynamic_attention. Remove pipeline and prefill cuts that require a fixed KV handoff"
                );
                #[cfg(feature = "ane")]
                if let Some(search) = &self.drift_search {
                    ensure!(
                        search.decode_guard != Some(i) && !search.adaptive_prefill.contains(&i),
                        "model {i} uses dynamic_attention. Remove it from adaptive_prefill and decode_guard because they require a fixed KV handoff"
                    );
                }
            }
            ensure!(
                self.drift_search.is_some() || m.ane_tile_candidates.is_empty(),
                "model {i} has ane_tile_candidates without drift_search. Configure a bounded search or set one ane_tile_rows width"
            );
            #[cfg(feature = "ane")]
            ensure!(
                m.guard_prompts.is_empty()
                    || self.drift_search.as_ref().and_then(|s| s.decode_guard) == Some(i),
                "model {i} guard_prompts require the same decode_guard index. Configure the guard or remove these prompts"
            );
            #[cfg(feature = "ane")]
            if let Some(weights) = &m.guard_prompt_weights {
                ensure!(
                    !m.guard_prompts.is_empty() && weights.len() == m.guard_prompts.len() + 1,
                    "model {i} guard_prompt_weights needs one positive weight for prompt followed by one per guard_prompts entry ({} supplied for {} prompts). Provide at least one extra prompt",
                    weights.len(),
                    m.guard_prompts.len() + 1
                );
            }
            if !m.pipeline_cuts.is_empty() || !m.prefill_cuts.is_empty() {
                ensure!(
                    (m.pipeline_cuts.is_empty() || m.ane_decode)
                        && m.decode_steps > 0
                        && self
                            .drift_search
                            .as_ref()
                            .is_some_and(|s| s.whole_reference && s.eligible.contains(&i)),
                    "model {i} cuts require positive decode_steps, Drift eligibility and whole_reference. Enable ane_decode for pipeline_cuts or use prefill_cuts"
                );
                for cuts in [&m.pipeline_cuts, &m.prefill_cuts] {
                    for (pos, cut) in cuts.iter().enumerate() {
                        ensure!(
                            !cuts[..pos].contains(cut),
                            "model {i} repeats cut {cut}. Supply distinct interior boundaries per phase"
                        );
                    }
                }
            }
            #[cfg(feature = "ane")]
            if m.split_cut_probes.is_some() {
                ensure!(
                    m.supports_split()
                        && self
                            .drift_search
                            .as_ref()
                            .is_some_and(|s| s.split_probes.is_some() && s.eligible.contains(&i)),
                    "model {i} split_cut_probes requires split_probes, Drift eligibility, fixed attention and positive decode_steps. Enable these or omit split_cut_probes"
                );
            }
            ensure!(
                m.ane_tile_probes.is_none() || m.ane_tile_search_max.is_some(),
                "model {i} ane_tile_probes requires ane_tile_search_max. Set an aligned tile cap or omit the probe count"
            );
            if let Some(max) = m.ane_tile_search_max {
                nxrt_ep_ane::prefill::Profile::validate_prefill_tile_limit(max)
                    .with_context(|| format!("model {i} ane_tile_search_max={max}"))?;
                ensure!(
                    m.supports_split()
                        && self
                            .drift_search
                            .as_ref()
                            .is_some_and(|s| s.split_probes.is_some() || m.weighted_guard())
                        && m.ane_tile_candidates.is_empty(),
                    "model {i} ane_tile_search_max={max} requires split_probes or weighted decode_guard, fixed attention and positive decode_steps. Omit ane_tile_candidates"
                );
            }
            let mut widths = std::collections::HashSet::new();
            for &rows in std::iter::once(&m.ane_tile_rows).chain(&m.ane_tile_candidates) {
                ensure!(
                    i32::try_from(rows.get()).is_ok() && widths.insert(rows),
                    "model {i} has duplicate or oversized ANE tile width {rows}. Use distinct positive signed 32-bit widths including the baseline ane_tile_rows={}",
                    m.ane_tile_rows
                );
            }
            ensure!(
                (m.max_decode_gap_ms.is_none()
                    && m.max_observed_decode_gap_ms.is_none()
                    && m.decode_gap_cost.is_none()
                    && m.decode_rate_cost.is_none()
                    && m.min_decode_tps.is_none()
                    && m.min_observed_decode_tps.is_none())
                    || m.decode_steps > 0,
                "model {i} needs positive decode_steps to measure decode gaps or sustained rates"
            );
        }
        let mut plans = vec![Placement::default()];
        let Some(search) = &self.drift_search else {
            return Ok(plans);
        };
        if let Some(mix) = self.arrival_mix() {
            validate_mix(mix, search.arrival_after_prefill)?;
        }
        for schedule in self.schedules() {
            match schedule {
                Schedule::Offset { first, .. } => ensure!(
                    self.models.len() > 1 && first < self.models.len(),
                    "Offset needs a valid zero-based first model and another client, got {first}"
                ),
                Schedule::DuringDecode(i) => ensure!(
                    self.models.len() > 1 && self.models.get(i).is_some_and(|m| m.decode_steps > 0),
                    "arrival_after_prefill or DuringDecode needs a valid zero-based model index, positive decode_steps and another client, got {i}"
                ),
                _ => {}
            }
        }
        ensure!(
            !search.eligible.is_empty(),
            "drift_search needs eligible model indices"
        );
        if search.split_probes.is_none() {
            ensure!(
                search.joint_split_probes.is_none(),
                "joint_split_probes requires split_probes. Set a shortlist of at least two models or omit joint_split_probes"
            );
            ensure!(
                search.split_retries.is_none(),
                "split_retries requires split_probes. Set a shortlist size or omit split_retries"
            );
        }
        #[cfg(feature = "ane")]
        for (pos, &i) in search.adaptive_prefill.iter().enumerate() {
            ensure!(
                search.include_split
                    && search.eligible.contains(&i)
                    && !search.adaptive_prefill[..pos].contains(&i)
                    && self
                        .models
                        .get(i)
                        .is_some_and(|m| m.id.is_some() && m.decode_steps > 0),
                "adaptive_prefill index {i} requires include_split, a unique eligible model with an HTTP id and positive decode_steps"
            );
        }
        ensure!(
            !search.require_drift_decode
                || (search.whole_reference && search.max_sessions.get() >= self.models.len()),
            "require_drift_decode needs whole_reference and a Drift session for every model"
        );
        ensure!(
            search
                .min_pipeline_gain_percent
                .is_none_or(|p| (0.0..100.).contains(&p)),
            "min_pipeline_gain_percent must be in [0, 100)"
        );
        for (pos, &model) in search.eligible.iter().enumerate() {
            ensure!(
                model < self.models.len() && !search.eligible[..pos].contains(&model),
                "drift_search.eligible must contain unique zero-based model indices, got {model}"
            );
            for i in 0..plans.len() {
                if plans[i].whole.len() + plans[i].decode_only.len() < search.max_sessions.get() {
                    // In constrained searches the whole route replaces Host
                    // in place. Never build the discarded Host combinations.
                    let split = search.split_probes.is_none()
                        && search.include_split
                        && self.models[model].supports_split();
                    let extra = usize::from(!search.require_drift_decode) + usize::from(split);
                    ensure!(
                        plans.len() + extra <= search.max_candidates.get(),
                        "drift_search exceeds max_candidates. Reduce eligible routes or raise max_candidates"
                    );
                    let alternate = split.then(|| plans[i].clone());
                    if search.require_drift_decode {
                        plans[i].whole.push(model);
                    } else {
                        let mut whole = plans[i].clone();
                        whole.whole.push(model);
                        plans.push(whole);
                    }
                    if let Some(mut next) = alternate {
                        next.decode_only.push(model);
                        plans.push(next);
                    }
                }
            }
        }
        #[cfg(feature = "ane")]
        if let Some(i) = search.decode_guard {
            ensure!(
                search.whole_reference
                    && search.adaptive_prefill.is_empty()
                    && self
                        .models
                        .get(i)
                        .is_some_and(|m| m.id.is_some() && m.decode_steps > 0)
                    && self.arrival_mix().is_some_and(|mix| {
                        mix.iter()
                            .any(|a| matches!(a.schedule, Schedule::DuringDecode(j) if j != i))
                            && mix.iter().any(|a| a.schedule == Schedule::Isolated)
                    }),
                "decode_guard index {i} needs whole_reference, an HTTP model with decode steps, no adaptive_prefill, and both Isolated and a peer DuringDecode in arrival_mix"
            );
            ensure!(
                plans.len() < search.max_candidates.get(),
                "decode_guard exceeds max_candidates. Raise the limit or omit decode_guard"
            );
            let whole = plans
                .iter()
                .find(|p| p.whole.len() == self.models.len())
                .context("decode_guard requires enough eligible Drift sessions for every model")?;
            let mut guarded = whole.with_adaptive(&[i]);
            guarded.decode_guard = Some(i);
            plans.push(guarded);
        }
        #[cfg(feature = "ane")]
        for us in search
            .peer_wait_us
            .into_iter()
            .chain(search.peer_wait_candidates_us.iter().copied())
        {
            ensure!(
                !plans.iter().any(|p| p.peer_wait_us == Some(us)),
                "duplicate peer wait {us} us. Provide unique values across peer_wait_us and peer_wait_candidates_us"
            );
            ensure!(
                search.decode_guard.is_some()
                    && self
                        .schedules()
                        .iter()
                        .any(|s| matches!(s, Schedule::Concurrent | Schedule::Offset { .. })),
                "peer_wait_us needs decode_guard and Concurrent or Offset in arrival_mix to measure the cost of waiting"
            );
            ensure!(
                plans.len() < search.max_candidates.get(),
                "peer_wait_us exceeds max_candidates. Raise the limit or remove a wait candidate"
            );
            let mut candidate = plans
                .iter()
                .find(|p| p.decode_guard.is_some())
                .context("peer_wait_us requires a guarded placement")?
                .clone();
            candidate.peer_wait_us = Some(us);
            plans.push(candidate);
        }
        // Replace one whole session at a time. An owner still uses one
        // primary plugin decoder; its prefix and suffix share the same KV.
        // Keep guarded plans limited to their measured whole-Drift peers.
        for (index, model) in self.models.iter().enumerate() {
            let prefix = plans.len();
            for (cut, prefill_only) in model
                .pipeline_cuts
                .iter()
                .map(|&c| (c, false))
                .chain(model.prefill_cuts.iter().map(|&c| (c, true)))
            {
                for i in 0..prefix {
                    // A guard can replace its full Host prefill by a measured
                    // prefix. Leave peer routes unchanged in that experiment.
                    let guarded = plans[i].decode_guard == Some(index) && prefill_only;
                    if !guarded
                        && (plans[i].decode_guard.is_some() || !plans[i].whole.contains(&index))
                    {
                        continue;
                    }
                    ensure!(
                        plans.len() < search.max_candidates.get(),
                        "model {index} layer cuts exceed max_candidates. Reduce cuts or raise the search limit"
                    );
                    plans.push(plans[i].with_cut(index, cut, prefill_only));
                }
            }
        }
        self.expand_variants(search, &mut plans)?;
        let reserved = split_probes::reserve(self, search, &plans)?;
        ensure!(
            reserved <= search.max_candidates.get() - plans.len(),
            "split_probes needs up to {reserved} additional placements beyond {} explicit candidates. Reduce probes or variants, or increase max_candidates={}",
            plans.len(),
            search.max_candidates
        );
        #[cfg(feature = "ane")]
        if search.combine_guard_cuts {
            ensure!(
                search
                    .decode_guard
                    .and_then(|i| self.models.get(i))
                    .is_some_and(|m| m.guard_prompt_weights.is_some())
                    && plans.len() + reserved < search.max_candidates.get(),
                "combine_guard_cuts requires weighted decode_guard and one spare candidate. Set guard_prompt_weights and increase max_candidates"
            );
        }
        #[cfg(feature = "ane")]
        ensure!(
            search.guard_cut_probes.is_none() || search.decode_guard.is_some(),
            "guard_cut_probes requires decode_guard. Choose the follower model to calibrate"
        );
        #[cfg(feature = "ane")]
        if let Some(i) = search.decode_guard {
            let variants = plans
                .iter()
                .filter(|p| p.decode_guard == Some(i) && p.cut(i).is_none())
                .count();
            let model = &self.models[i];
            let tiles = if model.weighted_guard() && model.ane_tile_search_max.is_some() {
                ensure!(
                    model.tile_probes() > 0,
                    "model {i} weighted guard needs positive ane_tile_probes. Omit the field to measure one alternative"
                );
                model.tile_probes()
            } else {
                0
            };
            let cuts = search.guard_cut_probes.map_or(0, NonZeroUsize::get);
            // Every additional full width can propose its own prefix cuts.
            let total = tiles
                .checked_add(1)
                .and_then(|widths| widths.checked_mul(cuts.checked_add(1)?))
                .and_then(|count| (count - 1).checked_mul(variants))
                .and_then(|extra| extra.checked_add(usize::from(search.combine_guard_cuts)))
                .and_then(|extra| (plans.len() + reserved).checked_add(extra));
            ensure!(
                total.is_some_and(|n| n <= search.max_candidates.get()),
                "guard_cut_probes={cuts} and ane_tile_probes={tiles} for {variants} guard variants exceed max_candidates={}. Reduce probes or raise the search limit",
                search.max_candidates
            );
        }
        if search.whole_reference {
            let index=plans.iter().position(|p|p.whole.len()==self.models.len()).context(
                "whole_reference requires all models eligible and enough max_sessions for whole Drift"
            )?;
            plans[..=index].rotate_right(1);
        }
        Ok(plans)
    }

    fn expand_variants(
        &self,
        search: &DriftSearch,
        plans: &mut Vec<Placement>,
    ) -> anyhow::Result<()> {
        // Independent alternatives form a bounded Cartesian product. A
        // whole Drift session uses neither ANE constants nor input surfaces.
        for (enabled, option, eligible, push) in [
            (
                search.compare_literal,
                "compare_literal / ane_blockwise",
                (|m: &Model| m.ane_blockwise) as fn(&Model) -> bool,
                (|p: &mut Placement, i| p.literal.push(i)) as fn(&mut Placement, usize),
            ),
            (
                search.compare_staged,
                "compare_staged / ane_direct_input",
                |m: &Model| m.ane_direct_input,
                |p: &mut Placement, i| p.staged.push(i),
            ),
            (
                search.compare_swiglu_only,
                "compare_swiglu_only / ane_linear",
                |m: &Model| m.ane_linear,
                |p: &mut Placement, i| p.swiglu_only.push(i),
            ),
        ] {
            if !enabled {
                continue;
            }
            ensure!(
                self.models.iter().any(eligible),
                "{option} requires at least one participating model. Enable the model field or disable the comparison"
            );
            for (index, model) in self.models.iter().enumerate() {
                if !eligible(model) {
                    continue;
                }
                for i in 0..plans.len() {
                    if plans[i].whole.contains(&index) {
                        continue;
                    }
                    ensure!(
                        plans.len() < search.max_candidates.get(),
                        "{option} alternatives exceed max_candidates. Reduce participating models or raise max_candidates"
                    );
                    let mut next = plans[i].clone();
                    push(&mut next, index);
                    plans.push(next);
                }
            }
        }
        // Each model chooses one width. Extend only the prefix built for
        // earlier models, so independent choices compose without retesting
        // a width on top of another width for the same model.
        for (index, model) in self.models.iter().enumerate() {
            let prefix = plans.len();
            for &width in &model.ane_tile_candidates {
                for i in 0..prefix {
                    if plans[i].whole.contains(&index) {
                        continue;
                    }
                    ensure!(
                        plans.len() < search.max_candidates.get(),
                        "model {index} ane_tile_candidates exceed max_candidates. Reduce the widths or raise the search limit"
                    );
                    let mut next = plans[i].clone();
                    next.tile_rows.push((index, width));
                    plans.push(next);
                }
            }
        }
        Ok(())
    }

    fn for_candidate(&self, placement: &Placement) -> std::borrow::Cow<'_, Self> {
        let mut config = std::borrow::Cow::Borrowed(self);
        if let Some(retry) = placement.recovery {
            config.to_mut().ane_max_regions = Some(retry.region_limit);
        }
        for &i in &placement.prefill_only {
            config.to_mut().models[i].ane_decode = false;
        }
        for &(i, width) in &placement.tile_rows {
            config.to_mut().models[i].ane_tile_rows = width;
        }
        for &i in &placement.swiglu_only {
            config.to_mut().models[i].ane_linear = false;
        }
        for &i in &placement.staged {
            config.to_mut().models[i].ane_direct_input = false;
        }
        for &i in &placement.literal {
            let model = &mut config.to_mut().models[i];
            model.ane_blockwise = false;
            // Literal weights use the fleet's ordinary setup estimate.
            model.setup_us_per_region = None;
        }
        config
    }
}

#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct DecodeRateCost {
    target_tps: NonZeroU32,
    weight_percent: NonZeroU32,
}

#[derive(Clone, Copy, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct LatencyCost {
    target_ms: u32,
    weight_percent: std::num::NonZeroU32,
}

impl LatencyCost {
    fn sample(self, observed_ms: f64) -> LatencySample {
        LatencySample {
            observed_ms,
            target_ms: f64::from(self.target_ms),
            weight_percent: self.weight_percent,
        }
    }
}

/// Calibration cases can tighten the model-wide response limits.
#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(
    untagged,
    deny_unknown_fields,
    expecting = "a prompt string or an object with text and optional positive integer max_first_token_ms, max_observed_first_token_ms, max_completion_ms and max_observed_completion_ms"
)]
enum Prompt {
    Text(String),
    Timed {
        text: String,
        max_first_token_ms: Option<NonZeroU64>,
        max_observed_first_token_ms: Option<NonZeroU64>,
        max_completion_ms: Option<NonZeroU64>,
        max_observed_completion_ms: Option<NonZeroU64>,
    },
}

impl Prompt {
    fn text(&self) -> &str {
        match self {
            Self::Text(text) | Self::Timed { text, .. } => text,
        }
    }
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Model {
    #[cfg(feature = "ane")]
    id: Option<String>,
    path: PathBuf,
    host_bytes: NonZeroU64,
    context: NonZeroUsize,
    prompt: Prompt,
    decode_steps: usize,
    expected_requests: NonZeroU64,
    first_token_cost: Option<LatencyCost>,
    decode_gap_cost: Option<LatencyCost>,
    decode_rate_cost: Option<DecodeRateCost>,
    min_decode_tps: Option<NonZeroU32>,
    min_observed_decode_tps: Option<NonZeroU32>,
    completion_cost: Option<LatencyCost>,
    max_completion_ms: Option<NonZeroU64>,
    max_observed_completion_ms: Option<NonZeroU64>,
    max_first_token_ms: Option<NonZeroU64>,
    max_observed_first_token_ms: Option<NonZeroU64>,
    max_decode_gap_ms: Option<NonZeroU64>,
    max_observed_decode_gap_ms: Option<NonZeroU64>,
    setup_us_per_region: Option<u64>,
    #[serde(default)]
    ane_blockwise: bool,
    #[serde(default)]
    ane_direct_input: bool,
    #[serde(default)]
    ane_linear: bool,
    #[serde(default = "default_tile_rows")]
    ane_tile_rows: NonZeroUsize,
    #[serde(default)]
    ane_tile_candidates: Vec<NonZeroUsize>,
    ane_tile_search_max: Option<NonZeroUsize>,
    ane_tile_probes: Option<usize>,
    ane_decode: bool,
    /// Preserve native decoder state when no fixed KV handoff is available.
    #[serde(default)]
    dynamic_attention: bool,
    #[serde(default)]
    pipeline_cuts: Vec<NonZeroUsize>,
    #[serde(default)]
    prefill_cuts: Vec<NonZeroUsize>,
    #[cfg(feature = "ane")]
    split_cut_probes: Option<NonZeroUsize>,
    #[cfg(feature = "ane")]
    #[serde(default)]
    guard_prompts: Vec<Prompt>,
    #[cfg(feature = "ane")]
    guard_prompt_weights: Option<Vec<std::num::NonZeroU32>>,
    drift_projection: Option<PathBuf>,
}

fn default_tile_rows() -> NonZeroUsize {
    apple::profile(false).tile_rows
}

impl Model {
    fn pipeline_scope(&self) -> nxrt_engine::engine::PipelineScope {
        use nxrt_engine::engine::PipelineScope;
        if self.ane_decode {
            PipelineScope::All
        } else {
            PipelineScope::Prefill
        }
    }

    fn weighted_guard(&self) -> bool {
        #[cfg(feature = "ane")]
        {
            self.guard_prompt_weights.is_some()
        }
        #[cfg(not(feature = "ane"))]
        {
            false
        }
    }

    fn tile_probes(&self) -> usize {
        self.ane_tile_probes.unwrap_or(1)
    }

    fn supports_split(&self) -> bool {
        !self.dynamic_attention && self.decode_steps > 0
    }

    fn profile(&self, decode: bool) -> nxrt_ep_ane::prefill::Profile {
        nxrt_ep_ane::prefill::Profile {
            tile_rows: self.ane_tile_rows,
            linear_prefill: self.ane_linear,
            ..apple::profile(decode)
        }
    }

    fn offer(&self, config: &Config, r: &RegionEstimate) -> anyhow::Result<ResidencyOffer> {
        let calls = self.expected_requests.get() as f64;
        Ok(ResidencyOffer {
            bytes: NonZeroU64::new(r.weight_bytes.get() as u64).context("empty projection")?,
            prefill_savings_ns: (r.prefill_saved_us * calls * 1000.) as u64,
            decode_savings_ns: (r.decode_saved_us * calls * self.decode_steps as f64 * 1000.)
                as u64,
            setup_ns: self.setup_us(config).checked_mul(1000).context(
                "setup_us_per_region overflows nanoseconds. Reduce the per-region setup estimate",
            )?,
        })
    }

    fn setup_us(&self, config: &Config) -> u64 {
        self.setup_us_per_region
            .unwrap_or(config.setup_us_per_region)
    }
}

struct Ready {
    #[cfg(feature = "ane")]
    branches: std::collections::BTreeMap<NonZeroUsize, (Arc<Admission>, Arc<Counters>)>,
    #[cfg(feature = "ane")]
    residuals: usize,
    #[cfg(feature = "ane")]
    offer_depths: Option<Vec<NonZeroUsize>>,
    prefix: Option<Arc<std::sync::OnceLock<fleet_prefix::Prepared>>>,
    #[cfg(feature = "ane")]
    identity: Option<[u8; 32]>,
    #[cfg(feature = "ane")]
    exact_prefill: Option<nxrt_ep_ane::prefill::ExactPrefill>,
    tile_offers: Vec<(NonZeroUsize, Vec<RegionEstimate>)>,
    offers: Vec<RegionEstimate>,
    admission: Arc<Admission>,
    counters: Arc<Counters>,
    tokens: usize,
    #[cfg(feature = "ane")]
    extra_rows: Vec<NonZeroUsize>,
}

#[derive(serde::Serialize)]
struct Measure {
    #[serde(skip_serializing_if = "Option::is_none")]
    guard_alternate: Option<bool>,
    queue_ms: f64,
    prefill_ms: f64,
    handoff_ms: f64,
    decode_ms: f64,
    worst_gap_ms: f64,
    predicted: Vec<u32>,
}

enum Event {
    Prefilled,
    Finished(Measure),
}
#[derive(Clone, Copy, Default)]
struct PromptCase {
    // Only the guarded model has additional inputs. Its peers replay their
    // original prompts while we vary its length.
    extra: Option<usize>,
    force_whole: bool,
}

struct Start {
    case: PromptCase,
    arrival: Instant,
    // Serial warms the alternate before any timed replay.
    alternate: bool,
}
struct Worker {
    start: mpsc::Sender<Start>,
    results: mpsc::Receiver<anyhow::Result<Event>>,
    ready: mpsc::Receiver<anyhow::Result<Ready>>,
}

enum Replay {
    Fixed,
    Guard(Arc<AtomicUsize>),
    DecodePeer(Arc<AtomicUsize>),
    Peer(Arc<nxrt_engine::native_decode::PrefillLoad>),
    Wait(
        Arc<nxrt_engine::native_decode::PrefillLoad>,
        std::num::NonZeroU16,
    ),
}

impl Replay {
    fn primary_prefill(&self, alternate: bool) -> bool {
        match self {
            Self::Guard(active) => !alternate && active.load(Ordering::Relaxed) == 0,
            Self::Wait(load, us) => !alternate && !load.wait_for_peer(*us),
            Self::Fixed | Self::Peer(_) | Self::DecodePeer(_) => false,
        }
    }

    // An offset can release the guarded client after a fast peer has
    // already entered decode. Sample actual forwards as in the HTTP guard.
    fn forward<T>(&self, step: usize, run: impl FnOnce() -> T) -> T {
        if let Self::DecodePeer(active) = self
            && step > 0
        {
            active.fetch_add(1, Ordering::Relaxed);
            let result = run();
            active.fetch_sub(1, Ordering::Relaxed);
            return result;
        }
        run()
    }
}

struct Target<'a> {
    #[cfg(feature = "ane")]
    combination: Option<&'a Combo>,
    #[cfg(feature = "ane")]
    approved: &'a [NonZeroUsize],
    drift: Option<&'a Path>,
    split: bool,
    tile_search: Option<NonZeroUsize>,
    cut: Option<NonZeroUsize>,
}

fn serve(
    model: &Model,
    Target {
        drift,
        split,
        tile_search,
        cut,
        #[cfg(feature = "ane")]
        approved,
        #[cfg(feature = "ane")]
        combination,
    }: Target<'_>,
    replay: Replay,
    ready: &mpsc::Sender<anyhow::Result<Ready>>,
    start: mpsc::Receiver<Start>,
    results: &mpsc::Sender<anyhow::Result<Event>>,
) -> anyhow::Result<()> {
    // The two phase-specific sessions share the declared per-model ceiling.
    let allowance = model.host_bytes.get() / if split { 2 } else { 1 };
    ensure!(
        allowance > 0,
        "split prefill/decode needs a positive allowance per session"
    );
    let config = || {
        let mut config = EngineConfig {
            decode_backend: EngineDecodeBackend::Native,
            native_device: Some(NativeDecodeDevice::Cpu),
            context_limit: Some(model.context),
            ..Default::default()
        };
        config.limits.host_ram_limit = nxrt_scheduler::ResourceLimit::Bytes(allowance);
        config.gguf_import.fixed_attention = drift.is_some() && !model.dynamic_attention;
        config
    };
    let admission = Arc::new(Admission::default());
    let mut target = config();
    if let Some(library) = drift {
        target.native_device = Some(NativeDecodeDevice::Plugin {
            library: library.to_owned(),
            registration_name: None,
            session_options: Default::default(),
            provider_name: "ml_drift:metal".into(),
            require_full_graph: true,
            dimension_overrides: Vec::new(),
            plugin_host_resources: Some(nxrt_engine::NativePluginHostResources::MappedWeights),
        });
    }
    let source = Engine::prepare_model_source(&model.path, &target, None, Default::default())?;
    let mut prefix = None;
    let prompt = source
        .tokenizer()?
        .encode(model.prompt.text())
        .map_err(|e| anyhow::anyhow!("tokenize serving prompt: {e}"))?;
    #[cfg(feature = "ane")]
    let extra = if model.guard_prompt_weights.is_some()
        || matches!(replay, Replay::Guard(_) | Replay::Wait(..))
    {
        model
            .guard_prompts
            .iter()
            .map(|prompt| {
                source
                    .tokenizer()?
                    .encode(prompt.text())
                    .map_err(|e| anyhow::anyhow!("tokenize additional guard prompt: {e}"))
            })
            .collect::<anyhow::Result<Vec<_>>>()?
    } else {
        vec![]
    };
    #[cfg(not(feature = "ane"))]
    let extra: Vec<Vec<nxrt_engine::TokenId>> = vec![];
    let extra_rows = extra
        .iter()
        .map(|v| {
            NonZeroUsize::new(v.len()).context("empty guard prompt. Supply multi-token prompts")
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    #[cfg(feature = "ane")]
    guard_prompts::check_lengths(model, prompt.len(), &extra_rows)?;
    let base = NonZeroUsize::new(prompt.len()).context("provide a nonempty serving prompt")?;
    let demand = fleet_prefix::Demand::single(base);
    #[cfg(feature = "ane")]
    let demand = if let Some(weights) = &model.guard_prompt_weights {
        fleet_prefix::Demand::weighted(base, &extra_rows, weights, approved)?
    } else {
        demand
    };
    #[cfg(feature = "ane")]
    let mut alternates = vec![];
    let mut guard_load = None;
    let mut profile = model.profile(model.ane_decode && !split);
    let lengths = if model.weighted_guard()
        && model.ane_tile_search_max.is_some()
        && matches!(replay, Replay::Guard(_) | Replay::Wait(..))
    {
        let mut lengths = extra_rows.clone();
        lengths.push(base);
        lengths
    } else {
        vec![]
    };
    let shapes = nxrt_ep_ane::prefill::ExactPrefill::new(&lengths);
    profile.exact_prefill = shapes.filter(|s| s.tile_rows() == profile.tile_rows);
    if let Some(cut) = cut {
        let rows = prompt.len();
        if matches!(replay, Replay::Guard(_) | Replay::Wait(..)) {
            // Replay already accounts for arrival waits. Present that decision
            // to the same row and slot checks as the online pipeline.
            let load = Arc::new(nxrt_engine::native_decode::PrefillLoad::default());
            let mut lengths = extra_rows.clone();
            lengths.push(
                NonZeroUsize::new(rows).context("empty guard prompt. Supply multiple tokens")?,
            );
            lengths.sort_unstable();
            target.prefill_load = Some(Arc::new(nxrt_engine::native_decode::PrefillParticipant {
                model: model.path.display().to_string(),
                load: load.clone(),
                estimate: None,
                decode_guard_rows: lengths,
                peer_wait_us: None,
            }));
            guard_load = Some(load);
        }
        ensure!(
            model.ane_decode || rows > 1,
            "prefill cut {cut} requires a multi-token prompt. Supply a longer calibration prompt"
        );
        let policy = fleet_prefix::Prefix::new(model, profile, demand.clone(), admission.clone());
        #[cfg(feature = "ane")]
        let policy = if let Some(combo) = combination {
            let mut policy = policy;
            let pool = Arc::new(nxrt_ep_ane::prefill::ProgramPool::default());
            for branch in &combo.prefixes {
                let alt = Arc::new(Admission::default());
                let mut other = fleet_prefix::Prefix::new(
                    model,
                    profile,
                    fleet_prefix::Demand::single(
                        *branch
                            .rows
                            .last()
                            .context("empty prefill prefix. Recalibrate guard lengths")?,
                    ),
                    alt.clone(),
                );
                other.pool = Some(Arc::new(pool.prefix_view(&combo.owner, &branch.regions.0)?));
                alternates.push((alt, Arc::new(other), branch));
            }
            policy.pool = Some(pool);
            policy
        } else {
            policy
        };
        prefix = Some(policy.ready.clone());
        let mut pipeline = nxrt_engine::engine::FixedPipeline::new(cut, Arc::new(policy), false);
        pipeline.scope = model.pipeline_scope();
        #[cfg(feature = "ane")]
        for (_, other, branch) in &alternates {
            pipeline.add_prefill_route(&branch.rows, branch.cut, other.clone())?;
        }
        target.fixed_pipeline = Some(pipeline);
    }
    let mut engine = if drift.is_some() {
        Some(Engine::from_prepared(source.clone(), target)?)
    } else {
        None
    };
    #[cfg(feature = "ane")]
    let state_layers = if split
        && (model.split_cut_probes.is_some()
            || matches!(replay, Replay::Guard(_) | Replay::Wait(..)))
    {
        match source.fixed_state_layers() {
            Ok(layers) => Some(layers),
            Err(error) => {
                eprintln!(
                    "{}: cannot infer pipeline state depths: {error:#}",
                    model.path.display()
                );
                None
            }
        }
    } else {
        None
    };
    let mut host;
    let (native, prompt, counters, mut decode) =
        if let Some(engine) = engine.as_mut().filter(|_| !split) {
            let native = engine
                .native_decode_session_mut()
                .context("missing Drift decoder")?;
            (native, prompt, Arc::default(), None)
        } else {
            let prepared = if split {
                Engine::prepare_model_source(&model.path, &config(), None, Default::default())?
            } else {
                source.clone()
            };
            let mut counters = None;
            host = prepared.open_host_staged_decoder(&[], |fallback| {
                let provider = apple::provider(
                    fallback,
                    profile,
                    model.drift_projection.as_deref().filter(|_| !split),
                )?
                .with_direct_normalization(model.ane_direct_input)
                .with_admission(admission.clone());
                let provider = if model.ane_blockwise {
                    provider.with_blockwise_weights()
                } else {
                    provider
                };
                counters = Some(provider.counters());
                Ok(Arc::new(provider))
            })?;
            (
                &mut host,
                prompt,
                counters.context("missing mixed provider counters")?,
                if split {
                    Some(
                        engine
                            .as_mut()
                            .and_then(|e| e.native_decode_session_mut())
                            .context("missing split decode session")?,
                    )
                } else {
                    None
                },
            )
        };
    if let Some(next) = decode.as_deref() {
        native.share_fixed_prefix_outputs_with(next)?;
    }
    ensure!(
        prompt
            .len()
            .checked_add(model.decode_steps)
            .is_some_and(|n| n <= model.context.get()),
        "prompt and decode steps exceed {} positions",
        model.context
    );
    let (offers, counters) = if let Some(handle) = &prefix {
        let prepared = handle.get().context(
            "missing optimized prefix. Check the fixed pipeline and plugin configuration",
        )?;
        (prepared.offers.clone(), prepared.counters.clone())
    } else if drift.is_some() && !split {
        (vec![], counters)
    } else {
        (
            demand
                .estimates(|rows| Ok(profile.estimate_regions(native.compiled_graph(), rows)?))?,
            counters,
        )
    };
    let mut tile_offers = Vec::new();
    if let Some(max) = tile_search
        && let Some(probes) = NonZeroUsize::new(model.tile_probes())
    {
        let widths = if model.weighted_guard() {
            profile.workload_tile_candidates(&lengths, max)?
        } else {
            profile.prefill_tile_candidates(demand.anchor, max, probes)?
        };
        for tile_rows in widths {
            let alternative = nxrt_ep_ane::prefill::Profile {
                tile_rows,
                exact_prefill: shapes.filter(|s| s.tile_rows() == tile_rows),
                ..profile
            };
            tile_offers.push((
                tile_rows,
                demand.estimates(|rows| {
                    Ok(alternative.estimate_regions(native.compiled_graph(), rows)?)
                })?,
            ));
        }
    }
    // Each worker owns fresh counters and terminates at the first failed
    // forward. Never attribute a peer's resource failure to this worker.
    #[cfg(not(feature = "ane"))]
    let loads = [counters.clone()];
    #[cfg(feature = "ane")]
    let mut loads = vec![counters.clone()];
    if ready
        .send(Ok(Ready {
            #[cfg(feature = "ane")]
            exact_prefill: profile.exact_prefill,
            tile_offers,
            #[cfg(feature = "ane")]
            branches: alternates
                .into_iter()
                .map(|(alt, other, branch)| -> anyhow::Result<_> {
                    let prepared = other
                        .ready
                        .get()
                        .context("missing alternate prefix. Reopen the guard")?;
                    let indices = branch.regions.resolve(&prepared.offers)?;
                    alt.commit(indices.iter().map(|&i| &prepared.offers[i]))?;
                    loads.push(prepared.counters.clone());
                    Ok((branch.cut, (alt, prepared.counters.clone())))
                })
                .collect::<anyhow::Result<_>>()?,
            prefix,
            #[cfg(feature = "ane")]
            identity: source.import_identity(),
            #[cfg(feature = "ane")]
            residuals: source.fixed_residual_count(),
            #[cfg(feature = "ane")]
            offer_depths: match state_layers {
                Some(layers) => prefix_cuts::offer_depths(
                    native.compiled_graph(),
                    &layers,
                    source.fixed_residual_count(),
                    &offers,
                )?,
                None => None,
            },
            offers,
            admission,
            counters,
            tokens: prompt.len(),
            #[cfg(feature = "ane")]
            extra_rows,
        }))
        .is_err()
    {
        return Ok(());
    }
    let mut forwards = [0u64; 3];
    while let Ok(Start {
        arrival,
        alternate,
        case,
    }) = start.recv()
    {
        let prompt = if let Some(index) = case.extra
            && !extra.is_empty()
        {
            extra
                .get(index)
                .context("unknown guard prompt index. Reopen the calibration workers")?
        } else {
            &prompt
        };
        let active_peer = match &replay {
            Replay::Peer(load) => Some(load.primary_request()),
            _ => None,
        };
        native.reset()?;
        if let Some(next) = decode.as_deref_mut() {
            next.reset()?;
        }
        let mut handoff_ms = 0.;
        let mut past = 0;
        let mut token = 0;
        let mut prefill_ms = 0.;
        let mut predicted = Vec::new();
        let before = Instant::now();
        let primary_prefill =
            (case.force_whole && !extra.is_empty()) || replay.primary_prefill(alternate);
        let mut first_token = before;
        let mut last_token = before;
        let mut worst_gap_ms = 0f64;
        for step in 0..=model.decode_steps {
            let input = if step == 0 {
                prompt.as_slice()
            } else {
                std::slice::from_ref(&token)
            };
            let active = if step == 0 && !primary_prefill {
                &mut *native
            } else {
                decode.as_deref_mut().unwrap_or(&mut *native)
            };
            let logits = replay
                .forward(step, || {
                    let _overlap = guard_load
                        .as_ref()
                        .filter(|_| step == 0 && !primary_prefill)
                        .map(|load| load.decode_forward());
                    active.decode_next_logits(input, past)
                })
                .map_err(|err| {
                    if loads.iter().any(|c| c.program_denials() > 0) {
                        err.context(ProgramPressure)
                    } else {
                        err
                    }
                })?;
            past += input.len();
            let row = logits.iter().next_back().context("no logits returned")?;
            token = super::greedy_token(row)
                .with_context(|| format!("serving logits at step {step}"))?;
            predicted.push(token);
            ensure!(
                active.current_len() == past,
                "KV length changed unexpectedly at step {step}"
            );
            drop(logits);
            if step == 0 {
                prefill_ms = before.elapsed().as_secs_f64() * 1000.;
                if !primary_prefill && let Some(next) = decode.as_deref_mut() {
                    let begin = Instant::now();
                    native.transfer_fixed_prefix_to(next)?;
                    handoff_ms = begin.elapsed().as_secs_f64() * 1000.;
                    ensure!(
                        native.current_len() == 0 && next.current_len() == past,
                        "prefix handoff lost cursor"
                    );
                }
                first_token = Instant::now();
                last_token = first_token;
                if results.send(Ok(Event::Prefilled)).is_err() {
                    return Ok(());
                }
            } else {
                let now = Instant::now();
                worst_gap_ms = worst_gap_ms.max((now - last_token).as_secs_f64() * 1000.);
                last_token = now;
            }
        }
        let decode_ms = (last_token - first_token).as_secs_f64() * 1000.;
        if let Some(cut) = cut {
            let whole = if primary_prefill {
                predicted.len() as u64
            } else if model.ane_decode {
                0
            } else {
                model.decode_steps as u64
            };
            forwards[0] += whole;
            forwards[1] += predicted.len() as u64 - whole;
            ensure!(
                native.fixed_pipeline_counts() == Some(forwards),
                "cut {cut} expected [whole, split, ineligible] counts {forwards:?}, got {:?}. Check Host alias support and fixed attention",
                native.fixed_pipeline_counts()
            );
        }
        drop(active_peer);
        if results
            .send(Ok(Event::Finished(Measure {
                guard_alternate: matches!(replay, Replay::Guard(_) | Replay::Wait(..))
                    .then_some(!primary_prefill),
                queue_ms: before.duration_since(arrival).as_secs_f64() * 1000.,
                prefill_ms,
                handoff_ms,
                decode_ms,
                worst_gap_ms,
                predicted,
            })))
            .is_err()
        {
            break;
        }
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
#[error(
    "model {0} has no funded pipeline regions. Check ane_weight_bytes and ane_max_regions or choose a different cut"
)]
struct UnfundedCut(usize);

type Assigned = Vec<Vec<(u32, NonZeroUsize)>>;

struct Allocation<'a> {
    offers: Vec<ResidencyOffer>,
    regions: Vec<(usize, &'a RegionEstimate)>,
    plan: nxrt_scheduler::residency::ResidencyPlan,
}

fn residency<'a>(
    config: &Config,
    owners: impl Iterator<Item = &'a [RegionEstimate]>,
) -> anyhow::Result<Allocation<'a>> {
    let mut offers = vec![];
    let mut regions = vec![];
    for (i, (estimates, model)) in owners.zip(&config.models).enumerate() {
        for r in estimates {
            offers.push(model.offer(config, r)?);
            regions.push((i, r));
        }
    }
    let plan = plan_residency(
        &offers,
        ResidencyBudget {
            bytes: config.ane_weight_bytes,
            max_regions: config.ane_max_regions,
        },
    );
    Ok(Allocation {
        offers,
        regions,
        plan,
    })
}

fn assign(config: &Config, ready: &[Ready]) -> anyhow::Result<(Assigned, Option<NonZeroUsize>)> {
    let Allocation {
        offers,
        regions,
        plan,
    } = residency(config, ready.iter().map(|entry| entry.offers.as_slice()))?;
    let mut selected = vec![vec![]; ready.len()];
    for &idx in &plan.selected {
        let (i, r) = regions[idx];
        selected[i].push(r);
    }
    let mut assigned = Vec::new();
    for (i, (entry, chosen)) in ready.iter().zip(selected).enumerate() {
        let weight_bytes: usize = chosen.iter().map(|r| r.weight_bytes.get()).sum();
        if let Some(prefix) = &entry.prefix {
            if chosen.is_empty() {
                return Err(UnfundedCut(i).into());
            }
            prefix
                .get()
                .context("missing prefix before admission. Reopen this candidate")?
                .reserve(weight_bytes as u64)?;
        }
        entry.admission.commit(chosen.iter().copied())?;
        #[cfg(feature = "ane")]
        let chosen = if let Some(prepared) = entry.prefix.as_ref().and_then(|p| p.get())
            && config
                .drift_search
                .as_ref()
                .is_some_and(|s| s.combine_guard_cuts && s.decode_guard == Some(i))
        {
            let mut ordered = chosen;
            fleet_prefix::order_banks(&mut ordered, &prepared.order);
            ordered
        } else {
            chosen
        };
        assigned.push(chosen.iter().map(|r| (r.node.0, r.weight_bytes)).collect());
        let nodes: Vec<_> = chosen.iter().map(|r| r.node.0).collect();
        println!(
            "{}",
            json!({"model":i,"tokens":entry.tokens,"regions":entry.offers.len(),"selected":nodes,"fp16_bytes":weight_bytes})
        );
    }
    println!(
        "{}",
        json!({"budget":config.ane_weight_bytes,"assigned":plan.bytes,"region_limit":config.ane_max_regions,"assigned_regions":plan.selected.len(),"estimated_savings_ms":plan.savings_ns as f64/1e6})
    );
    let smaller = config
        .drift_search
        .as_ref()
        .and_then(|s| s.split_retries)
        .and_then(|_| {
            nxrt_scheduler::residency::smaller_region_limit(
                plan.selected.iter().map(|&i| offers[i]),
            )
        });
    Ok((assigned, smaller))
}

#[derive(Clone, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Arrival {
    schedule: Schedule,
    weight: std::num::NonZeroU32,
}

#[derive(Clone, Copy, Debug, Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
enum Schedule {
    // Independent requests with no overlap or inherited queue time.
    Isolated,
    Serial,
    Concurrent,
    // Keep prefill single-flight while earlier decoders continue autoregressively.
    Staggered,
    DuringDecode(usize),
    // One request leads by wall time, independent of prefill completion.
    Offset {
        first: usize,
        delay_us: std::num::NonZeroU16,
    },
}
fn validate_mix(mix: &[Arrival], leader: Option<usize>) -> anyhow::Result<()> {
    ensure!(
        leader.is_none() && !mix.is_empty(),
        "provide a nonempty arrival_mix without arrival_after_prefill"
    );
    for (i, a) in mix.iter().enumerate() {
        ensure!(
            matches!(
                a.schedule,
                Schedule::Isolated
                    | Schedule::Concurrent
                    | Schedule::DuringDecode(_)
                    | Schedule::Offset { .. }
            ) && !mix[..i].iter().any(|b| b.schedule == a.schedule),
            "arrival_mix[{i}] needs a unique Isolated, Concurrent, Offset or DuringDecode scenario, got {:?}",
            a.schedule
        );
    }
    Ok(())
}

impl Worker {
    fn prefilled(&self) -> anyhow::Result<()> {
        ensure!(
            matches!(self.results.recv()??, Event::Prefilled),
            "expected a completed prefill before decode"
        );
        Ok(())
    }
    fn finished(&self) -> anyhow::Result<Measure> {
        match self.results.recv()?? {
            Event::Finished(result) => Ok(result),
            Event::Prefilled => anyhow::bail!("duplicate prefill on one decoder"),
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "ANE program resources exhausted. Reduce ane_max_regions or retry after releasing other programs"
)]
struct ProgramPressure;

#[derive(Debug, thiserror::Error)]
#[error(
    "model {model} greedy prediction changed at step {step} in {schedule:?} round {round}. Check precision or exclude the placement"
)]
struct PredictionMismatch {
    model: usize,
    step: usize,
    schedule: Schedule,
    round: usize,
}

fn trial(
    workers: &[Worker],
    schedule: Schedule,
    phase: &str,
    round: usize,
    reference: &mut Vec<Vec<u32>>,
) -> anyhow::Result<(f64, Vec<Measure>)> {
    trial_case(
        workers,
        schedule,
        phase,
        round,
        reference,
        PromptCase::default(),
    )
}

fn trial_case(
    workers: &[Worker],
    schedule: Schedule,
    phase: &str,
    round: usize,
    reference: &mut Vec<Vec<u32>>,
    case: PromptCase,
) -> anyhow::Result<(f64, Vec<Measure>)> {
    let mut measurements = Vec::with_capacity(workers.len());
    let start = Instant::now();
    let leader = match schedule {
        Schedule::DuringDecode(i) | Schedule::Offset { first: i, .. } => Some(i),
        _ => None,
    };
    let after_prefill = matches!(schedule, Schedule::DuringDecode(_));
    if let Some(index) = leader {
        let first = workers
            .get(index)
            .context("missing leading decoder in arrival replay")?;
        first.start.send(Start {
            case,
            arrival: start,
            alternate: false,
        })?;
        if let Schedule::Offset { delay_us, .. } = schedule {
            let delay = std::time::Duration::from_micros(u64::from(delay_us.get()));
            std::thread::sleep(delay.saturating_sub(start.elapsed()));
        } else {
            first.prefilled()?;
        }
    }
    // Waiting for the leader is outside the later clients' request clocks.
    let arrival = if leader.is_some() {
        Instant::now()
    } else {
        start
    };
    let serial = matches!(schedule, Schedule::Serial | Schedule::Isolated);
    for (i, worker) in workers.iter().enumerate() {
        if Some(i) == leader {
            continue;
        }
        worker.start.send(Start {
            case,
            alternate: after_prefill || schedule == Schedule::Serial,
            arrival: if schedule == Schedule::Isolated {
                Instant::now()
            } else {
                arrival
            },
        })?;
        if serial || schedule == Schedule::Staggered {
            worker.prefilled()?
        }
        if serial {
            measurements.push(worker.finished()?);
        }
    }
    if !serial {
        for (i, worker) in workers.iter().enumerate() {
            if schedule != Schedule::Staggered && !(after_prefill && Some(i) == leader) {
                worker.prefilled()?
            }
            measurements.push(worker.finished()?);
        }
    }
    let release_us = leader.map(|_| arrival.duration_since(start).as_micros() as u64);
    let wall_ms = start.elapsed().as_secs_f64() * 1000.;
    if reference.is_empty() {
        reference.extend(measurements.iter().map(|r| r.predicted.clone()));
    }
    for (i, result) in measurements.iter().enumerate() {
        if reference[i] != result.predicted {
            let step = reference[i]
                .iter()
                .zip(&result.predicted)
                .take_while(|(a, b)| a == b)
                .count();
            return Err(PredictionMismatch {
                model: i,
                step,
                schedule,
                round,
            }
            .into());
        }
    }
    println!(
        "{}",
        json!({"phase":phase,"round":round,"schedule":schedule,"followers_released_us":release_us,"wall_ms":wall_ms,"requests":measurements})
    );
    Ok((wall_ms, measurements))
}

impl Measure {
    // Both intervals contain prefill. Gaps between decode tokens do not.
    fn prefill_latencies(&self, model: &Model) -> [Option<LatencySample>; 2] {
        [
            model
                .first_token_cost
                .map(|c| c.sample(self.first_token_ms())),
            model
                .completion_cost
                .map(|c| c.sample(self.completion_ms())),
        ]
    }

    fn first_token_ms(&self) -> f64 {
        self.queue_ms + self.prefill_ms + self.handoff_ms
    }

    fn completion_ms(&self) -> f64 {
        self.queue_ms + self.service_ms()
    }

    fn service_ms(&self) -> f64 {
        self.prefill_ms + self.handoff_ms + self.decode_ms
    }
}

// A guard warms every primary before its serial alternate trial. Retain
// the whole-fleet observation from the reference instead of timing hot peers
// as if those resident decoders had no startup cost.
#[derive(Clone, Copy)]
enum SetupBasis {
    Standalone,
    Guard { model: usize, primary_ms: f64 },
}

impl SetupBasis {
    fn for_placement(placement: &Placement, primary_ms: f64) -> Self {
        match placement.decode_guard {
            Some(model) => Self::Guard { model, primary_ms },
            None => Self::Standalone,
        }
    }
}

#[derive(Clone, Default, Debug, PartialEq)]
struct SetupCharge {
    total_ms: f64,
    // A compatible prefix borrows both the primary and the funded bank.
    // Keep its measured first-use work, without another configured floor.
    #[cfg(feature = "ane")]
    prefix_ms: f64,
}

fn setup_charge(
    config: &Config,
    assigned: &Assigned,
    cold: &[Measure],
    warm: &[Measure],
    basis: SetupBasis,
) -> SetupCharge {
    let mut charge = SetupCharge::default();
    if let SetupBasis::Guard { primary_ms, .. } = basis {
        charge.total_ms = primary_ms;
    }
    for (i, model) in config.models.iter().enumerate() {
        if matches!(basis, SetupBasis::Guard { model, .. } if model != i) {
            continue;
        }
        let excess = (cold[i].service_ms() - warm[i].service_ms()).max(0.);
        let floor = model.setup_us(config) as f64 * assigned[i].len() as f64 / 1000.;
        let requests = model.expected_requests.get() as f64;
        let cost = excess.max(floor) / requests;
        #[cfg(feature = "ane")]
        if matches!(basis, SetupBasis::Guard { .. }) {
            charge.prefix_ms = excess / requests;
        }
        println!(
            "{}",
            json!({
                "model": i, "first_use_excess_ms": excess, "setup_floor_ms": floor,
                "expected_requests": model.expected_requests, "amortized_setup_ms": cost
            })
        );
        charge.total_ms += cost;
    }
    charge
}

/// Shared by calibration and resident replay so a changed objective
/// cannot select a cut under one price and admit it under another.
#[derive(Default)]
struct RoundSamples {
    costs: Vec<f64>,
    wall: Vec<f64>,
    latency: Vec<LatencySamples>,
}

impl RoundSamples {
    fn record(&mut self, config: &Config, wall: f64, requests: &[Measure]) -> anyhow::Result<()> {
        ensure!(
            config.models.len() == requests.len(),
            "expected {} model timings, got {}. Check the worker assignments",
            config.models.len(),
            requests.len()
        );
        let metrics = config
            .models
            .iter()
            .zip(requests)
            .flat_map(|(model, request)| {
                let [first, completion] = request.prefill_latencies(model);
                [
                    first,
                    model
                        .decode_gap_cost
                        .map(|c| c.sample(request.worst_gap_ms)),
                    model.decode_rate_cost.map(|cost| LatencySample {
                        observed_ms: request.decode_ms,
                        target_ms: model.decode_budget_ms(cost.target_tps),
                        weight_percent: cost.weight_percent,
                    }),
                    completion,
                ]
                .into_iter()
                .flatten()
            });
        self.costs.push(
            round_cost_ms(wall, metrics).context(
                "invalid round cost. Check request timings and configured latency weights",
            )?,
        );
        self.wall.push(wall);
        self.latency
            .resize_with(requests.len(), LatencySamples::default);
        for (stats, request) in self.latency.iter_mut().zip(requests) {
            stats.record(request);
        }
        Ok(())
    }

    fn summarize(
        &mut self,
        config: &Config,
        schedule: Schedule,
        phase: &str,
        extra: Option<usize>,
    ) -> (f64, bool) {
        let cost = median(&mut self.costs);
        let eligible = meets_limits(config, &mut self.latency, schedule, phase, extra);
        println!(
            "{}",
            json!({"round_cost":phase,"schedule":schedule,"median_wall_ms":median(&mut self.wall),"median_cost_ms":cost,"eligible":eligible})
        );
        (cost, eligible)
    }
}

#[derive(Clone, Default)]
struct LatencySamples {
    first: Vec<f64>,
    gaps: Vec<f64>,
    decode: Vec<f64>,
    completion: Vec<f64>,
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    (samples[samples.len() / 2] + samples[(samples.len() - 1) / 2]) * 0.5
}

struct LatencyBounds {
    median: Option<f64>,
    peak: Option<f64>,
}

struct LatencyCheck {
    median: f64,
    peak: f64,
    pass: bool,
}

impl LatencyBounds {
    fn milliseconds(median: Option<NonZeroU64>, peak: Option<NonZeroU64>) -> Self {
        Self {
            median: median.map(|n| n.get() as f64),
            peak: peak.map(|n| n.get() as f64),
        }
    }

    fn tighten(&mut self, median: Option<NonZeroU64>, peak: Option<NonZeroU64>) {
        let other = Self::milliseconds(median, peak);
        if let Some(limit) = other.median {
            self.median = Some(self.median.map_or(limit, |v| v.min(limit)));
        }
        if let Some(limit) = other.peak {
            self.peak = Some(self.peak.map_or(limit, |v| v.min(limit)));
        }
    }

    /// One peak violation or a strict majority of over-budget requests
    /// cannot be repaired by later samples, including with two middle values.
    #[cfg(feature = "ane")]
    fn impossible(&self, samples: &[f64], runs: usize) -> bool {
        self.peak
            .is_some_and(|limit| samples.iter().any(|&v| v > limit))
            || self.median.is_some_and(|limit| {
                samples.len() > runs / 2
                    && samples.iter().filter(|&&v| v > limit).count() > runs / 2
            })
    }

    fn check(&self, samples: &mut [f64]) -> LatencyCheck {
        let median = median(samples);
        // Computing the median sorts the same set of measured requests.
        let peak = samples[samples.len() - 1];
        let pass = self.median.is_none_or(|limit| median <= limit)
            && self.peak.is_none_or(|limit| peak <= limit);
        LatencyCheck { median, peak, pass }
    }
}

impl Model {
    // The first token comes from prefill. The remaining N predictions
    // span exactly N gaps, independent of prompt length or queue time.
    fn decode_budget_ms(&self, tps: NonZeroU32) -> f64 {
        self.decode_steps as f64 * 1000. / f64::from(tps.get())
    }

    fn latency_bounds(&self, extra: Option<usize>) -> [LatencyBounds; 4] {
        #[cfg(feature = "ane")]
        let prompt = extra
            .and_then(|i| self.guard_prompts.get(i))
            .unwrap_or(&self.prompt);
        #[cfg(not(feature = "ane"))]
        let _ = extra;
        #[cfg(not(feature = "ane"))]
        let prompt = &self.prompt;
        let mut first =
            LatencyBounds::milliseconds(self.max_first_token_ms, self.max_observed_first_token_ms);
        let mut completion =
            LatencyBounds::milliseconds(self.max_completion_ms, self.max_observed_completion_ms);
        if let Prompt::Timed {
            max_first_token_ms,
            max_observed_first_token_ms,
            max_completion_ms,
            max_observed_completion_ms,
            ..
        } = prompt
        {
            first.tighten(*max_first_token_ms, *max_observed_first_token_ms);
            completion.tighten(*max_completion_ms, *max_observed_completion_ms);
        }
        [
            first,
            LatencyBounds::milliseconds(self.max_decode_gap_ms, self.max_observed_decode_gap_ms),
            LatencyBounds {
                median: self.min_decode_tps.map(|tps| self.decode_budget_ms(tps)),
                peak: self
                    .min_observed_decode_tps
                    .map(|tps| self.decode_budget_ms(tps)),
            },
            completion,
        ]
    }
}

impl LatencySamples {
    #[cfg(feature = "ane")]
    fn impossible(&self, model: &Model, extra: Option<usize>, runs: usize) -> Option<&'static str> {
        let [first, gap, decode, completion] = model.latency_bounds(extra);
        [
            ("first_token", first, &self.first),
            ("decode_gap", gap, &self.gaps),
            ("decode_rate", decode, &self.decode),
            ("completion", completion, &self.completion),
        ]
        .into_iter()
        .find_map(|(name, bounds, values)| bounds.impossible(values, runs).then_some(name))
    }

    fn record(&mut self, request: &Measure) {
        self.first.push(request.first_token_ms());
        self.gaps.push(request.worst_gap_ms);
        self.decode.push(request.decode_ms);
        self.completion.push(request.completion_ms());
    }

    fn meets(
        &mut self,
        model: &Model,
        index: usize,
        schedule: Schedule,
        phase: &str,
        extra: Option<usize>,
    ) -> bool {
        let [first_limit, gap_limit, decode_limit, completion_limit] = model.latency_bounds(extra);
        let first = first_limit.check(&mut self.first);
        let gap = gap_limit.check(&mut self.gaps);
        let completion = completion_limit.check(&mut self.completion);
        let decode = decode_limit.check(&mut self.decode);
        let pass = first.pass && gap.pass && decode.pass && completion.pass;
        let rate = |ms: f64| {
            (model.decode_steps > 0 && ms > 0.).then(|| model.decode_steps as f64 * 1000. / ms)
        };
        println!(
            "{}",
            json!({
                "latency_check":phase,"model":index,"schedule":schedule,
                "first_token_cost":model.first_token_cost,"decode_gap_cost":model.decode_gap_cost,
                "median_first_token_ms":first.median,"median_worst_gap_ms":gap.median,
                "decode_rate_cost":model.decode_rate_cost,
                "median_decode_ms":decode.median,"decode_tps_at_median":rate(decode.median),
                "observed_min_decode_tps":rate(decode.peak),
                "min_decode_tps":model.min_decode_tps,"min_observed_decode_tps":model.min_observed_decode_tps,
                "completion_cost":model.completion_cost,
                "median_completion_ms":completion.median,"max_completion_ms":completion_limit.median,
                "observed_completion_ms":completion.peak,"max_observed_completion_ms":completion_limit.peak,
                "observed_first_token_ms":first.peak,"max_observed_first_token_ms":first_limit.peak,
                "observed_decode_gap_ms":gap.peak,"max_observed_decode_gap_ms":model.max_observed_decode_gap_ms,
                "max_first_token_ms":first_limit.median,"max_decode_gap_ms":model.max_decode_gap_ms,
                "eligible":pass
            })
        );
        pass
    }
}

fn meets_limits(
    config: &Config,
    samples: &mut [LatencySamples],
    schedule: Schedule,
    phase: &str,
    extra: Option<usize>,
) -> bool {
    let mut pass = true;
    for (i, (model, stats)) in config.models.iter().zip(samples).enumerate() {
        pass &= stats.meets(model, i, schedule, phase, extra);
    }
    pass
}

struct Score {
    schedules: Vec<Schedule>,
    workload_ms: f64,
    setup_ms: f64,
}

// Compare cuts once against the best feasible alternative. Latency or
// correctness failures have already removed infeasible baselines.
fn ranked_placements(
    mut scores: Vec<(Placement, Score)>,
    margin: f64,
) -> impl Iterator<Item = (Placement, Score)> {
    // Compare each more expensive execution strategy with the best
    // surviving alternative. Reopening a runner-up never relaxes a gate.
    let mut require_gain = |baseline: fn(&Placement) -> bool, candidate: fn(&Placement) -> bool| {
        let best = scores
            .iter()
            .filter(|(p, _)| baseline(p))
            .map(|(_, score)| score.total())
            .min_by(f64::total_cmp);
        if let Some(ms) = best {
            scores
                .retain(|(p, score)| !candidate(p) || score.total() < pipeline_ceiling(ms, margin));
        }
    };
    // A full guarded prefill also retains an alternate executor. A gain
    // on one rare length need not justify it across the prompt mix.
    #[cfg(feature = "ane")]
    require_gain(
        |p| p.cuts.is_empty() && p.decode_guard.is_none(),
        |p| p.cuts.is_empty() && !p.guarded_rows.is_empty(),
    );
    require_gain(|p| p.cuts.is_empty(), |p| !p.cuts.is_empty());
    scores.sort_by(|a, b| a.1.total().total_cmp(&b.1.total()));
    scores.into_iter()
}

fn validate_ranked(
    ranked: impl Iterator<Item = (Placement, Score)>,
    limit: NonZeroUsize,
    mut validate: impl FnMut(&Placement, &Score) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut last = NoPlacement("no measured placement passed prediction and latency checks").into();
    for (index, (placement, score)) in ranked.take(limit.get()).enumerate() {
        match validate(&placement, &score) {
            Err(error)
                if error.is::<NoPlacement>()
                    || error.is::<ProgramPressure>()
                    || error.is::<UnfundedCut>() =>
            {
                println!(
                    "{}",
                    json!({"validation_rank": index+1, "rejected_placement":placement,
                                      "reason":format!("{error:#}")})
                );
                last = error;
            }
            result => return result,
        }
    }
    Err(last)
}

impl Score {
    fn total(&self) -> f64 {
        self.workload_ms + self.setup_ms
    }

    fn report(&self, mut report: serde_json::Value, mix: Option<&[Arrival]>) -> serde_json::Value {
        if let Some(mix) = mix {
            report["arrival_mix"] = json!(mix);
            report["weighted_ms"] = json!(self.workload_ms);
        } else {
            report["selected_schedule"] = json!(self.schedules[0]);
            report["median_ms"] = json!(self.workload_ms);
        }
        report["amortized_setup_ms"] = json!(self.setup_ms);
        report["score_ms"] = json!(self.total());
        report
    }
}

fn rank_schedules(
    mix: Option<&[Arrival]>,
    schedules: Vec<Schedule>,
    medians: &[f64],
    eligible: &[bool],
    setup_ms: f64,
) -> Option<Score> {
    if let Some(mix) = mix {
        // Traffic frequencies affect cost, never the per-scenario latency gates.
        if !eligible.iter().all(|pass| *pass) {
            return None;
        }
        let weights = mix.iter().map(|a| f64::from(a.weight.get()));
        let workload_ms = weights
            .clone()
            .zip(medians)
            .map(|(w, ms)| w * ms)
            .sum::<f64>()
            / weights.sum::<f64>();
        return Some(Score {
            schedules,
            workload_ms,
            setup_ms,
        });
    }
    let (i, &workload_ms) = medians
        .iter()
        .enumerate()
        .filter(|(i, _)| eligible[*i])
        .min_by(|a, b| a.1.total_cmp(b.1))?;
    Some(Score {
        schedules: vec![schedules[i]],
        workload_ms,
        setup_ms,
    })
}

impl DriftSearch {
    fn validation_limit(&self) -> NonZeroUsize {
        self.max_validation_candidates.unwrap_or(NonZeroUsize::MIN)
    }

    fn pipeline_margin(&self) -> f64 {
        self.min_pipeline_gain_percent.unwrap_or(3.)
    }

    fn ceiling(&self, drift: &Placement, scores: &[(Placement, Score)]) -> Option<f64> {
        // Keep reference, retry and joint search measurements intact.
        if !self.prune_calibration
            || !self.whole_reference
            || ((self.split_retries.is_some() || self.joint_split_probes.is_some())
                && drift.cuts.is_empty())
            || drift.decode_guard.is_some()
            || drift.whole.len() == self.eligible.len()
        {
            return None;
        }
        // Only unguarded, uncut scores are immune to later gain gates.
        let mut stable: Vec<_> = scores
            .iter()
            .filter(|(p, _)| p.cuts.is_empty() && p.decode_guard.is_none())
            .map(|(_, s)| s.total())
            .collect();
        if !drift.cuts.is_empty() {
            let best = stable.into_iter().min_by(f64::total_cmp)?;
            return Some(pipeline_ceiling(best, self.pipeline_margin()));
        }
        let k = self.validation_limit().get();
        if stable.len() < k {
            return None;
        }
        Some(*stable.select_nth_unstable_by(k - 1, f64::total_cmp).1)
    }
}

fn pipeline_ceiling(best: f64, margin: f64) -> f64 {
    best * (1. - margin / 100.)
}

enum Calibration<'a, 'cfg> {
    Full,
    Probe(&'a mut split_probes::Samples<'cfg>),
    Bounded(f64),
    /// All arrivals are mandatory. Per-length comparisons exclude setup.
    #[cfg(feature = "ane")]
    Guard {
        ceiling: Option<f64>,
    },
}

fn score_floor(
    samples: &[RoundSamples],
    runs: usize,
    schedules: &[Schedule],
    mix: Option<&[Arrival]>,
    setup: f64,
) -> Option<f64> {
    // With a strict majority observed, even replacing every remaining
    // cost with zero cannot push either middle order statistic below
    // the smallest observation. Let every schedule pass its latency gates.
    if runs <= 2
        || samples.len() != schedules.len()
        || samples.iter().any(|s| s.costs.len() != runs / 2 + 1)
    {
        return None;
    }
    let floors = samples
        .iter()
        .map(|s| s.costs.iter().copied().min_by(f64::total_cmp))
        .collect::<Option<Vec<_>>>()?;
    rank_schedules(
        mix,
        schedules.to_vec(),
        &floors,
        &vec![true; schedules.len()],
        setup,
    )
    .map(|s| s.total())
}

fn measure(
    config: &Config,
    workers: &[Worker],
    assigned: &Assigned,
    reference: &mut Vec<Vec<u32>>,
    case: PromptCase,
    basis: SetupBasis,
    mut calibration: Calibration<'_, '_>,
) -> anyhow::Result<(Option<Score>, SetupCharge)> {
    let (_, cold) = trial_case(workers, Schedule::Serial, "warmup", 0, reference, case)?;
    let charge = if case.extra.is_none()
        && config
            .drift_search
            .as_ref()
            .is_some_and(|s| s.amortize_setup)
    {
        let (_, warm) = trial_case(
            workers,
            Schedule::Serial,
            "setup_baseline",
            0,
            reference,
            case,
        )?;
        setup_charge(config, assigned, &cold, &warm, basis)
    } else {
        SetupCharge::default()
    };
    let schedules = config.schedules();
    let mut samples: Vec<_> = schedules.iter().map(|_| RoundSamples::default()).collect();
    // Rotate the first candidate so one policy does not always follow warmup.
    for round in 0..config.runs.get() {
        for offset in 0..schedules.len() {
            let i = (round + offset) % schedules.len();
            let (wall, requests) =
                trial_case(workers, schedules[i], "calibration", round, reference, case)?;
            samples[i].record(config, wall, &requests)?;
            #[cfg(feature = "ane")]
            if matches!(calibration, Calibration::Guard { .. })
                && (round + 1 < config.runs.get() || offset + 1 < schedules.len())
                && config.arrival_mix().is_some()
                && let Some((model, metric)) = samples[i]
                    .latency
                    .iter()
                    .zip(&config.models)
                    .enumerate()
                    .find_map(|(index, (stats, model))| {
                        stats
                            .impossible(model, case.extra, config.runs.get())
                            .map(|metric| (index, metric))
                    })
            {
                println!(
                    "{}",
                    json!({"pruned_schedule":schedules[i],"observations":round+1,
                    "model":model,"unreachable_limit":metric})
                );
                return Ok((None, charge));
            }
            if let Calibration::Probe(probes) = &mut calibration {
                probes.record(i, &requests)?;
            }
        }
        let bound = match calibration {
            Calibration::Bounded(ceiling) => Some((ceiling, charge.total_ms)),
            #[cfg(feature = "ane")]
            Calibration::Guard { ceiling } => ceiling.map(|ms| (ms, 0.)),
            _ => None,
        };
        if let Some((ceiling, setup)) = bound
            && let Some(floor) = score_floor(
                &samples,
                config.runs.get(),
                &schedules,
                config.arrival_mix(),
                setup,
            )
            && floor > ceiling
        {
            println!(
                "{}",
                json!({"pruned_after_rounds":round+1, "score_floor_ms":floor, "ceiling_ms":ceiling})
            );
            return Ok((None, charge));
        }
    }
    let (medians, eligible): (Vec<_>, Vec<_>) = schedules
        .iter()
        .zip(&mut samples)
        .map(|(&schedule, sample)| sample.summarize(config, schedule, "calibration", case.extra))
        .unzip();
    let score = rank_schedules(
        config.arrival_mix(),
        schedules.clone(),
        &medians,
        &eligible,
        charge.total_ms,
    );
    println!(
        "{}",
        json!({"schedules":schedules,"median_ms":medians,"eligible":eligible,
        "selected_schedule":score.as_ref().filter(|_| config.arrival_mix().is_none()).map(|s|s.schedules[0])})
    );
    Ok((score, charge))
}

fn validate_latency(
    config: &Config,
    workers: &[Worker],
    schedule: Schedule,
    reference: &mut Vec<Vec<u32>>,
) -> anyhow::Result<()> {
    let constrained = config
        .models
        .iter()
        .flat_map(|m| m.latency_bounds(None))
        .any(|bounds| bounds.median.is_some() || bounds.peak.is_some());
    let mut samples = vec![LatencySamples::default(); workers.len()];
    let rounds = if constrained { config.runs.get() } else { 1 };
    for round in 0..rounds {
        let (_, requests) = trial(workers, schedule, "validation", round, reference)?;
        for (stats, request) in samples.iter_mut().zip(&requests) {
            stats.record(request);
        }
    }
    ensure!(
        meets_limits(config, &mut samples, schedule, "validation", None),
        NoPlacement("reopened placement exceeded model latency limits")
    );
    Ok(())
}

fn verify(config: &Config, ready: &[Ready], drift: &Placement) -> anyhow::Result<()> {
    for (i, entry) in ready.iter().enumerate() {
        let (compiled, calls, rows) = entry.counters.snapshot();
        entry.admission.verify_bindings()?;
        #[cfg(feature = "ane")]
        for (cut, (admission, counters)) in &entry.branches {
            admission.verify_bindings()?;
            println!(
                "{}",
                json!({"prefix_model":i,"cut":cut,"compiled_calls_rows":counters.snapshot(),"padding_rows":counters.padding_rows(),"staged_bytes":counters.staged_bytes()})
            );
        }
        ensure!(
            drift.cut(i).is_none() || calls > 0,
            "model {i} ran no ANE work on the funded prefix. Check the cut and prompt shape"
        );
        let packed = entry.counters.packed_calls();
        println!(
            "{}",
            json!({"model":i,"whole_drift":drift.whole.contains(&i),"pipeline_cut":drift.cut(i),"split":drift.decode_only.contains(&i),"compiled":compiled,"calls":calls,"rows":rows,"drift_calls":packed,"padding_rows":entry.counters.padding_rows(),"staged_bytes":entry.counters.staged_bytes()})
        );
        ensure!(
            drift.whole.contains(&i)
                || drift.cut(i).is_some()
                || drift.decode_only.contains(&i)
                || config.models[i].drift_projection.is_none()
                || packed > 0,
            "model {i} did not execute requested Drift projections"
        );
    }
    Ok(())
}

#[derive(Debug, thiserror::Error)]
#[error(
    "{0}. Review latency_check and candidate rejections, then adjust the budgets or eligible placements"
)]
struct NoPlacement(&'static str);

const INFEASIBLE: u8 = 3;

// Pools keep the width used at first initialization. Run each candidate
// in a fresh process, forwarding only a snapshot of the search inputs.
// All progress and the final validated plan stream directly to the caller.
pub fn run(path: &Path) -> anyhow::Result<()> {
    use std::process::{Command, Stdio};
    let mut config: Config = serde_json::from_reader(
        std::fs::File::open(path)
            .with_context(|| format!("open serving plan {}", path.display()))?,
    )
    .with_context(|| format!("parse serving plan {}", path.display()))?;
    config.validate_cores(std::thread::available_parallelism()?)?;
    if config.cpu_core_candidates.is_empty() {
        return run_budget(config);
    }
    let exe = std::env::current_exe()?;
    for cores in std::mem::take(&mut config.cpu_core_candidates) {
        config.cpu_cores = Some(cores);
        let mut child = Command::new(&exe)
            .arg("--serve-plan-worker")
            .stdin(Stdio::piped())
            .spawn()
            .with_context(|| format!("start calibration for {cores} CPU cores"))?;
        let input = child
            .stdin
            .take()
            .context("missing CPU calibration input pipe")?;
        let write = serde_json::to_writer(input, &config);
        let status = child.wait()?;
        write.context("send serving inputs to CPU calibration worker")?;
        if status.success() {
            return Ok(());
        }
        ensure!(
            status.code() == Some(i32::from(INFEASIBLE)),
            "CPU calibration worker for {cores} cores failed ({status}). Inspect its execution error before retrying"
        );
    }
    Err(NoPlacement("no CPU budget satisfied the serving limits").into())
}

pub fn run_worker() -> anyhow::Result<std::process::ExitCode> {
    let config: Config = serde_json::from_reader(std::io::stdin().lock())?;
    config.validate_cores(std::thread::available_parallelism()?)?;
    let cores = config
        .cpu_cores
        .context("use --serve-plan CONFIG.json to request CPU calibration")?;
    match run_budget(config) {
        Ok(()) => Ok(std::process::ExitCode::SUCCESS),
        Err(e) if e.is::<NoPlacement>() => {
            println!(
                "{}",
                json!({"cpu_cores":cores,"rejected_budget":e.to_string()})
            );
            Ok(std::process::ExitCode::from(INFEASIBLE))
        }
        Err(e) => Err(e),
    }
}

/// Return an optional budgeted retry. Unclassified failures abort calibration.
fn rejected_candidate(
    config: &Config,
    drift: &Placement,
    smaller: Option<NonZeroUsize>,
    err: anyhow::Error,
) -> anyhow::Result<Option<Placement>> {
    if let Some(cut) = err.downcast_ref::<UnfundedCut>() {
        println!(
            "{}",
            json!({"candidate":drift,"rejected":"unfunded_cut","model":cut.0})
        );
        return Ok(None);
    }
    if drift.whole.len() == config.models.len()
        || !config
            .drift_search
            .as_ref()
            .is_some_and(|search| search.whole_reference)
    {
        return Err(err);
    }
    let owner = if err.is::<ProgramPressure>() {
        println!(
            "{}",
            json!({"candidate":drift,"rejected":"ane_program_capacity","reason":format!("{err:#}")})
        );
        // Only single-owner trials have reserved smaller admissions.
        let [i] = drift.decode_only.as_slice() else {
            return Ok(None);
        };
        *i
    } else if let Some(mismatch) = err.downcast_ref::<PredictionMismatch>() {
        println!(
            "{}",
            json!({"candidate":drift,"rejected":"prediction_mismatch",
            "model":mismatch.model,"step":mismatch.step,"reason":err.to_string()})
        );
        mismatch.model
    } else {
        return Err(err);
    };
    Ok(split_probes::retry(config, drift, owner, smaller))
}

fn run_budget(config: Config) -> anyhow::Result<()> {
    if let Some(cores) = config.cpu_cores {
        nxrt_engine::interop::set_cpu_decode_thread_budget(Some(cores.get()))
            .map_err(anyhow::Error::msg)?;
        println!("{}", json!({"calibrating_cpu_cores":cores}));
    }
    ensure!(
        !config.models.is_empty(),
        "--serve-plan requires at least one model"
    );
    #[cfg(feature = "ane")]
    if config.models.iter().any(|m| m.id.is_some()) {
        let mut ids = std::collections::HashSet::new();
        for (i, m) in config.models.iter().enumerate() {
            ensure!(
                m.id.as_ref()
                    .is_some_and(|id| !id.trim().is_empty() && ids.insert(id)),
                "model {i} needs a unique nonempty id to export an HTTP placement"
            );
        }
    }
    let mut reference = vec![];
    let mut scores = Vec::new();
    let mut pending = std::collections::VecDeque::from(config.placements()?);
    let mut primary_setup_ms = 0.;
    #[cfg(feature = "ane")]
    let mut weighted = weighted_prompts::Mix::new(&config);
    #[cfg(feature = "ane")]
    let mut refinements = prefix_cuts::Refinements::default();
    #[cfg(feature = "ane")]
    // Reserve the combination itself before spending any slack on a
    // shared-bank measurement. Count failed and dynamic trials too.
    let mut shared_budget = config
        .drift_search
        .as_ref()
        .filter(|search| search.combine_guard_cuts)
        .map(|search| search.max_candidates.get() - 1);
    let mut joint = split_probes::joint_search(&config);
    loop {
        if pending.is_empty() {
            pending.extend(split_probes::combine(&mut joint, &scores));
        }
        #[cfg(feature = "ane")]
        if pending.is_empty()
            && shared_budget.take().is_some_and(|left| left > 0)
            && let Some(probe) = weighted.as_ref().and_then(|mix| mix.shared_probe(&scores))
        {
            pending.push_back(probe);
        }
        let Some(drift) = pending.pop_front() else {
            break;
        };
        #[cfg(feature = "ane")]
        if let Some(left) = &mut shared_budget {
            *left = left.saturating_sub(1);
        }
        #[cfg(feature = "ane")]
        let mut approved = vec![];
        let config = config.for_candidate(&drift);
        println!("{}", json!({"calibrating_drift":drift}));
        let mut smaller = None;
        let mut rejection = "latency_limits";
        let score = with_workers(
            &config,
            &drift,
            config.drift_search.is_none(),
            |workers, assigned, admission, _ready| {
                smaller = admission.smaller;
                pending.extend(split_probes::tile_candidates(&config, &drift, _ready)?);
                #[cfg(feature = "ane")]
                pending.extend(prefix_cuts::proposals(
                    &config,
                    &drift,
                    _ready,
                    assigned,
                    weighted
                        .as_ref()
                        .is_some_and(|mix| mix.needs_alternate())
                        .then_some(&mut refinements),
                )?);
                if let Some(i) = drift.decode_guard {
                    if assigned[i].is_empty() {
                        rejection = "no_funded_guard_regions";
                        return Ok(None);
                    }
                    trial(
                        workers,
                        Schedule::Isolated,
                        "primary_warmup",
                        0,
                        &mut reference,
                    )?;
                }
                #[cfg(feature = "ane")]
                if let Some(mix) = &mut weighted {
                    let result = mix.evaluate(&config, &drift, workers, assigned, _ready, None)?;
                    approved = result.1;
                    rejection = "no_feasible_prompt_mix";
                    return Ok(result.0);
                }
                let mut probes = split_probes::Samples::new(&config, &drift);
                let (score, charge) = measure(
                    &config,
                    workers,
                    assigned,
                    &mut reference,
                    PromptCase::default(),
                    SetupBasis::for_placement(&drift, primary_setup_ms),
                    if let Some(probes) = probes.as_mut() {
                        Calibration::Probe(probes)
                    } else if let Some(limit) = config
                        .drift_search
                        .as_ref()
                        .and_then(|s| s.ceiling(&drift, &scores))
                    {
                        rejection = "no_competitive_schedule";
                        Calibration::Bounded(limit)
                    } else {
                        Calibration::Full
                    },
                )?;
                if let Some(probes) = probes {
                    pending.extend(probes.propose(&drift, _ready)?);
                }
                if drift.whole.len() == config.models.len() {
                    primary_setup_ms = charge.total_ms;
                }
                if config.drift_search.is_none() {
                    let selected = score
                        .as_ref()
                        .ok_or(NoPlacement("no schedule met the model latency limits"))?;
                    validate_latency(&config, workers, selected.schedules[0], &mut reference)?;
                }
                Ok(score)
            },
        );
        #[cfg(feature = "ane")]
        if let Some(next) = refinements.observe(&drift, matches!(score, Ok(Some(_)))) {
            pending.push_back(next);
        }
        let score = match score {
            Ok(score) => score,
            Err(err) => {
                if let Some(candidate) = rejected_candidate(&config, &drift, smaller, err)? {
                    pending.push_back(candidate);
                }
                continue;
            }
        };
        if config.drift_search.is_none() {
            // with_workers already emitted the validated plan as the final line.
            return Ok(());
        }
        let Some(score) = score else {
            println!("{}", json!({"candidate":drift,"rejected":rejection}));
            continue;
        };
        #[cfg(feature = "ane")]
        let drift = Placement {
            guarded_rows: approved,
            ..drift
        };
        println!(
            "{}",
            score.report(json!({"candidate":drift}), config.arrival_mix())
        );
        scores.push((drift, score));
    }
    let Some(search) = &config.drift_search else {
        return Ok(());
    };
    let margin = search.pipeline_margin();
    #[cfg(feature = "ane")]
    if let Some((candidate, score)) = weighted.as_ref().and_then(|mix| mix.combined(&config)) {
        println!(
            "{}",
            score.report(
                json!({"candidate":candidate,"combined":true}),
                config.arrival_mix()
            )
        );
        scores.push((candidate, score));
    }
    let ranked = ranked_placements(scores, margin);
    let limit = search.validation_limit();
    let reopen = |drift: &Placement, selected: &Score| {
        println!(
            "{}",
            selected.report(
                json!({"selected_drift":drift,"min_pipeline_gain_percent":margin}),
                config.arrival_mix()
            )
        );
        let config = config.for_candidate(drift);
        // Reopen only the chosen sessions. No candidate KV or program pool
        // may leak into the validation workload.
        #[cfg(feature = "ane")]
        let deployed = drift.with_adaptive(&search.adaptive_prefill);
        #[cfg(not(feature = "ane"))]
        let deployed = drift.clone();
        if &deployed != drift {
            // Validate the winning primary before opening the additional
            // Host executors and ranking their regions under the same cap.
            with_workers(&config, drift, false, |workers, _, _, _| {
                for &schedule in &selected.schedules {
                    trial(workers, schedule, "primary_validation", 0, &mut reference)?;
                }
                Ok(())
            })?;
            println!("{}", json!({"validating_prefill_alternatives":deployed}));
        }
        with_workers(
            &config,
            &deployed,
            true,
            |workers, _assigned, _validation, _ready| {
                #[cfg(feature = "ane")]
                if let Some(mix) = &mut weighted {
                    let (score, rows) = mix.evaluate(
                        &config,
                        &deployed,
                        workers,
                        _assigned,
                        _ready,
                        Some(selected),
                    )?;
                    ensure!(
                        score.is_some(),
                        NoPlacement("reopened placement failed weighted prompt validation")
                    );
                    if deployed.decode_guard.is_some() {
                        _validation.guard = Some(deployed.replayed_guard(rows)?);
                    }
                    return Ok(());
                }
                let warmup = if deployed.decode_guard.is_some() {
                    trial(
                        workers,
                        Schedule::Serial,
                        "alternate_warmup",
                        0,
                        &mut reference,
                    )?;
                    Schedule::Isolated
                } else {
                    selected.schedules[0]
                };
                trial(workers, warmup, "validation_warmup", 0, &mut reference)?;
                for &schedule in &selected.schedules {
                    validate_latency(&config, workers, schedule, &mut reference)?;
                }
                #[cfg(feature = "ane")]
                if deployed
                    .decode_only
                    .iter()
                    .any(|i| search.adaptive_prefill.contains(i))
                {
                    // Simultaneous starts measure throughput. Compare live
                    // primary latency against a warm, uncontended alternate.
                    let mut samples = vec![[0u64; 3]; workers.len()];
                    for round in 0..3 {
                        let (_, results) = trial(
                            workers,
                            Schedule::Serial,
                            "prefill_cost",
                            round,
                            &mut reference,
                        )?;
                        for (sample, result) in samples.iter_mut().zip(results) {
                            sample[round] = ((result.prefill_ms + result.handoff_ms) * 1e6) as u64;
                        }
                    }
                    for (cost, mut sample) in _validation.host_ns.iter_mut().zip(samples) {
                        sample.sort_unstable();
                        *cost = NonZeroU64::new(sample[1]);
                    }
                }
                Ok(())
            },
        )
    };
    validate_ranked(ranked, limit, reopen)
}

struct Validation {
    smaller: Option<NonZeroUsize>,
    #[cfg(feature = "ane")]
    host_ns: Vec<Option<NonZeroU64>>,
    #[cfg(feature = "ane")]
    guard: Option<Placement>,
}

fn with_workers<T>(
    config: &Config,
    drift: &Placement,
    validated: bool,
    run: impl FnOnce(&[Worker], &Assigned, &mut Validation, &[Ready]) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    std::thread::scope(|scope| {
        let mut workers = vec![];
        let load = Arc::new(nxrt_engine::native_decode::PrefillLoad::default());
        let active = Arc::new(AtomicUsize::new(0));
        for (i, model) in config.models.iter().enumerate() {
            let library = config
                .drift_search
                .as_ref()
                .filter(|_| {
                    drift.whole.contains(&i)
                        || drift.decode_only.contains(&i)
                        || drift.cut(i).is_some()
                })
                .map(|s| s.library.as_path());
            let (ready_tx, ready) = mpsc::channel();
            let (start, rx) = mpsc::channel();
            let (tx, results) = mpsc::channel();
            let replay = match (drift.decode_guard == Some(i), drift.peer_wait_us) {
                (true, Some(us)) => Replay::Wait(load.clone(), us),
                (false, Some(_)) => Replay::Peer(load.clone()),
                (true, None) => Replay::Guard(active.clone()),
                (false, None) if drift.decode_guard.is_some() => Replay::DecodePeer(active.clone()),
                (false, None) => Replay::Fixed,
            };
            scope.spawn(move || {
                if let Err(err) = serve(
                    model,
                    Target {
                        #[cfg(feature = "ane")]
                        combination: drift
                            .combination
                            .as_ref()
                            .filter(|_| drift.decode_guard == Some(i)),
                        #[cfg(feature = "ane")]
                        approved: if drift.decode_guard == Some(i) {
                            &drift.guarded_rows
                        } else {
                            &[]
                        },
                        drift: library,
                        split: drift.decode_only.contains(&i),
                        tile_search: model.ane_tile_search_max.filter(|_| {
                            !validated && split_probes::tile_owner(config, drift) == Some(i)
                        }),
                        cut: drift.cut(i),
                    },
                    replay,
                    &ready_tx,
                    rx,
                    &tx,
                )
                .with_context(|| format!("serve {}", model.path.display()))
                {
                    // During setup the coordinator waits for Ready. After
                    // admission it waits for the next forward result.
                    let _ = ready_tx.send(Err(anyhow::anyhow!("{err:#}")));
                    let _ = tx.send(Err(err));
                }
            });
            workers.push(Worker {
                start,
                results,
                ready,
            });
        }
        let ready = workers
            .iter()
            .map(|w| w.ready.recv()?)
            .collect::<anyhow::Result<Vec<_>>>()?;
        #[cfg(feature = "ane")]
        let ready = {
            let mut ready = ready;
            if let (Some(i), Some(banks)) = (drift.decode_guard, &drift.prefix_banks) {
                let offers = &mut ready[i].offers;
                *offers = banks
                    .resolve(offers)?
                    .into_iter()
                    .map(|j| offers[j].clone())
                    .collect();
            }
            ready
        };
        let (assigned, smaller) = assign(config, &ready)?;
        let mut validation = Validation {
            smaller,
            #[cfg(feature = "ane")]
            host_ns: vec![None; workers.len()],
            #[cfg(feature = "ane")]
            guard: None,
        };
        let result = run(&workers, &assigned, &mut validation, &ready)?;
        verify(config, &ready, drift)?;
        #[cfg(feature = "ane")]
        if validated && config.models.iter().any(|m| m.id.is_some()) {
            use nxrt_apple_placement::fleet::{Assignment, FleetPlan, Regions, Route};
            let drift = validation.guard.as_ref().unwrap_or(drift);
            let mut models = vec![];
            for (i, slots) in assigned.into_iter().enumerate() {
                let m = &config.models[i];
                let regions = Regions(slots);
                let mut prompt_rows =
                    NonZeroUsize::new(ready[i].tokens).context("empty validation prompt")?;
                let route = if drift.whole.contains(&i) {
                    if m.dynamic_attention {
                        Route::DynamicDrift
                    } else {
                        Route::Drift
                    }
                } else if drift.decode_guard == Some(i) {
                    Route::DecodeGuard {
                        prefixes: drift
                            .combination
                            .as_ref()
                            .map(|c| c.prefixes.clone())
                            .unwrap_or_default(),
                        cut: drift.cut(i),
                        extra_rows: if let Some((&anchor, others)) = drift.guarded_rows.split_last()
                        {
                            prompt_rows = anchor;
                            others.to_vec()
                        } else {
                            guard_prompts::calibrate(config, &workers, &ready[i], i)?
                        },
                        regions,
                        peer_wait_us: drift.peer_wait_us,
                    }
                } else if let Some(cut) = drift.cut(i) {
                    Route::Pipeline {
                        cut,
                        regions,
                        scope: m.pipeline_scope(),
                    }
                } else if drift.decode_only.contains(&i) {
                    if config
                        .drift_search
                        .as_ref()
                        .is_some_and(|s| s.adaptive_prefill.contains(&i))
                    {
                        Route::Adaptive {
                            regions,
                            host_ns: validation.host_ns[i]
                                .context("adaptive route needs a positive measured prefill cost")?,
                        }
                    } else {
                        Route::Split { regions }
                    }
                } else {
                    Route::Host {
                        regions,
                        decode: m.ane_decode,
                        drift_projection: m.drift_projection.is_some(),
                    }
                };
                models.push(Assignment {
                    workers: drift.cut(i).map(|_| NonZeroUsize::MIN),
                    decode_pair_us: None,
                    identity: ready[i]
                        .identity
                        .context("Apple plan export requires an imported checkpoint")?,
                    ane_linear: m.ane_linear && !drift.whole.contains(&i),
                    ane_direct_input: m.ane_direct_input && !drift.whole.contains(&i),
                    ane_tile_rows: (!drift.whole.contains(&i)).then_some(m.ane_tile_rows),
                    ane_prefill_widths: ready[i]
                        .exact_prefill
                        .into_iter()
                        .flat_map(|s| s.widths())
                        .collect(),
                    ane_blockwise: m.ane_blockwise && !drift.whole.contains(&i),
                    id: m.id.clone().with_context(|| {
                        format!("supply an id for model {i} to export the validated placement")
                    })?,
                    path: m
                        .path
                        .canonicalize()
                        .with_context(|| format!("resolve {}", m.path.display()))?,
                    context: m.context,
                    prompt_rows,
                    route,
                });
            }
            let plan = FleetPlan {
                cpu_cores: config.cpu_cores,
                load: Default::default(),
                ane_weight_bytes: config.ane_weight_bytes,
                ane_max_regions: config.ane_max_regions,
                models,
            };
            plan.validate()?;
            println!("{}", serde_json::to_string(&plan)?);
        }
        Ok(result)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(expected_requests: u64) -> Model {
        Model {
            #[cfg(feature = "ane")]
            id: None,
            path: PathBuf::new(),
            host_bytes: NonZeroU64::MIN,
            context: NonZeroUsize::MIN,
            prompt: Prompt::Text("test".into()),
            decode_steps: 4,
            expected_requests: NonZeroU64::new(expected_requests).unwrap(),
            first_token_cost: None,
            decode_gap_cost: None,
            decode_rate_cost: None,
            min_decode_tps: None,
            min_observed_decode_tps: None,
            completion_cost: None,
            max_completion_ms: None,
            max_observed_completion_ms: None,
            max_first_token_ms: None,
            max_observed_first_token_ms: None,
            max_decode_gap_ms: None,
            max_observed_decode_gap_ms: None,
            setup_us_per_region: None,
            ane_blockwise: false,
            dynamic_attention: false,
            ane_linear: false,
            ane_direct_input: false,
            ane_tile_rows: default_tile_rows(),
            ane_tile_candidates: vec![],
            ane_tile_search_max: None,
            ane_tile_probes: None,
            ane_decode: true,
            pipeline_cuts: vec![],
            prefill_cuts: vec![],
            #[cfg(feature = "ane")]
            split_cut_probes: None,
            #[cfg(feature = "ane")]
            guard_prompts: vec![],
            #[cfg(feature = "ane")]
            guard_prompt_weights: None,
            drift_projection: None,
        }
    }

    #[cfg(feature = "ane")]
    #[test]
    fn guard_prompts_require_distinct_multi_row_inputs_with_decode_space() {
        let mut m = model(1);
        m.context = NonZeroUsize::new(16).unwrap();
        m.decode_steps = 4;
        let check = |rows: &[usize]| {
            let rows = rows
                .iter()
                .map(|&r| NonZeroUsize::new(r).unwrap())
                .collect::<Vec<_>>();
            guard_prompts::check_lengths(&m, 8, &rows)
        };
        assert!(check(&[12, 2, 6]).is_ok());
        for invalid in [&[1, 2], &[8, 4], &[3, 3], &[12, 13]] {
            assert!(check(invalid).is_err());
        }
    }

    fn ready() -> Ready {
        Ready {
            #[cfg(feature = "ane")]
            branches: Default::default(),
            prefix: None,
            #[cfg(feature = "ane")]
            identity: None,
            #[cfg(feature = "ane")]
            residuals: 0,
            #[cfg(feature = "ane")]
            offer_depths: None,
            #[cfg(feature = "ane")]
            exact_prefill: None,
            tile_offers: vec![],
            offers: vec![RegionEstimate {
                node: nxrt_ir::NodeId(42),
                weight_bytes: NonZeroUsize::new(100).unwrap(),
                prefill_saved_us: 5.,
                decode_saved_us: 1.,
            }],
            admission: Arc::default(),
            counters: Arc::default(),
            tokens: 8,
            #[cfg(feature = "ane")]
            extra_rows: vec![],
        }
    }
    #[cfg(feature = "ane")]
    #[test]
    fn weighted_prefill_funds_the_best_bank_across_models_and_keeps_replay_mass()
    -> anyhow::Result<()> {
        use fleet_prefix::Demand;
        use std::num::NonZeroU32;
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let weights = [9, 1].map(|w| NonZeroU32::new(w).unwrap());
        let offer = |node, prefill_saved_us| RegionEstimate {
            node: nxrt_ir::NodeId(node),
            weight_bytes: nz(100),
            prefill_saved_us,
            decode_saved_us: 1.,
        };
        let estimate = |rows| {
            Ok(if rows == nz(80) {
                vec![offer(2, 100.), offer(4, 30.)]
            } else {
                // Node 2 stays on the host, and node 3 cannot be bound at the anchor.
                vec![offer(3, 200.), offer(4, 20.)]
            })
        };
        let config: Config = serde_json::from_value(json!({
            "ane_weight_bytes":100, "setup_us_per_region":5, "runs":1,
            "models":[model(1),model(1)]
        }))?;
        let peer = [offer(8, 15.)];
        let winner = |d: Demand| -> anyhow::Result<_> {
            let offers = d.estimates(estimate)?;
            let allocation = residency(&config, [offers.as_slice(), &peer].into_iter())?;
            let [index] = allocation.plan.selected[..] else {
                anyhow::bail!("expected one funded region")
            };
            let (owner, r) = allocation.regions[index];
            Ok((owner, r.node.0, allocation.plan.savings_ns))
        };
        assert_eq!(winner(Demand::single(nz(80)))?, (0, 2, 99_000));
        let mix =
            |approved: &[NonZeroUsize]| Demand::weighted(nz(8), &[nz(80)], &weights, approved);
        let offers = mix(&[])?.estimates(estimate)?;
        assert_eq!(offers.len(), 2);
        assert_eq!(
            (offers[0].prefill_saved_us, offers[1].prefill_saved_us),
            (10., 21.)
        );
        // Four decode calls and a single setup charge, independent of the mix.
        assert_eq!(winner(mix(&[])?)?, (0, 4, 20_000));
        assert_eq!(winner(mix(&[nz(80)])?)?, (1, 8, 14_000));
        assert_eq!(mix(&[nz(8)])?.anchor, nz(8));
        assert!(
            mix(&[])?
                .estimates(|rows| {
                    let mut offers = estimate(rows)?;
                    if rows == nz(8) {
                        offers[1].weight_bytes = nz(101);
                    }
                    Ok(offers)
                })
                .is_err()
        );
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn guard_cut_sampling_uses_funded_bytes_and_interior_boundaries() {
        let mut full = ready();
        full.residuals = 12;
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let banks = [(42, nz(75)), (43, nz(5)), (44, nz(20))];
        full.offers = banks
            .iter()
            .map(|&(node, weight_bytes)| RegionEstimate {
                node: nxrt_ir::NodeId(node),
                weight_bytes,
                ..full.offers[0].clone()
            })
            .collect();
        let suggest_cuts = |ready: &Ready, banks: &[(u32, NonZeroUsize)], count: NonZeroUsize| {
            let config: Config = serde_json::from_value(json!({
                "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 3,
                "models": [model(1)],
                "drift_search": {
                    "library":"test.dylib", "eligible":[0], "max_sessions":1,
                    "decode_guard":0, "guard_cut_probes":count, "max_candidates":10
                }
            }))
            .unwrap();
            let guard = Placement {
                decode_guard: Some(0),
                ..Default::default()
            };
            prefix_cuts::proposals(
                &config,
                &guard,
                std::slice::from_ref(ready),
                &vec![banks.to_vec()],
                None,
            )
            .unwrap()
            .into_iter()
            .map(|p| p.cut(0).unwrap())
            .collect::<Vec<_>>()
        };
        assert_eq!(
            suggest_cuts(&full, &banks[..1], nz(3)),
            [nz(3), nz(6), nz(9)]
        );
        assert_eq!(suggest_cuts(&full, &banks, nz(1)), [nz(11)]);
        assert_eq!(suggest_cuts(&full, &banks[1..2], nz(4)), [nz(1)]);
        assert_eq!(suggest_cuts(&full, &banks[2..], nz(8)), [nz(1), nz(2)]);
        assert!(suggest_cuts(&full, &[], nz(2)).is_empty());
        full.residuals = 1;
        assert!(suggest_cuts(&full, &banks, nz(2)).is_empty());
        full.residuals = 12;
        full.tokens = 1;
        assert!(suggest_cuts(&full, &banks, nz(2)).is_empty());
    }

    #[cfg(feature = "ane")]
    #[test]
    fn guard_refinement_is_local_to_each_variant_and_respects_reserved_trials() -> anyhow::Result<()>
    {
        let n = |v| NonZeroUsize::new(v).unwrap();
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes":500,"setup_us_per_region":0,"runs":1,"models":[model(1)],
            "drift_search":{"library":"test.dylib","eligible":[0],"max_sessions":1,
                "decode_guard":0,"guard_cut_probes":3,"max_candidates":10}
        }))?;
        config.models[0].prefill_cuts = vec![n(2)];
        let mut full = ready();
        full.residuals = 12;
        full.offer_depths = Some([1, 2, 4, 6, 9, 11].map(n).to_vec());
        let bank = full.offers[0].clone();
        full.offers = (0..6)
            .map(|id| RegionEstimate {
                node: nxrt_ir::NodeId(id),
                ..bank.clone()
            })
            .collect();
        let grant = vec![(0..5).map(|i| (i, n(100))).collect()];
        let mut pending = prefix_cuts::Refinements::default();
        let mut propose = |width| {
            let p = Placement {
                decode_guard: Some(0),
                decode_only: vec![0],
                tile_rows: vec![(0, n(width))],
                ..Default::default()
            };
            prefix_cuts::proposals(
                &config,
                &p,
                std::slice::from_ref(&full),
                &grant,
                Some(&mut pending),
            )
        };
        let [a]: [Placement; 1] = propose(128)?.try_into().unwrap();
        let [b]: [Placement; 1] = propose(256)?.try_into().unwrap();
        // Depth 11 exceeds the grant. The explicit cut at 2 is already scheduled.
        assert_eq!(a.cut(0), Some(n(9)));
        let left = pending.observe(&a, true).unwrap();
        let right = pending.observe(&b, true).unwrap();
        assert_eq!(left.cut(0), Some(n(4)));
        assert_eq!(right.cut(0), Some(n(4)));
        assert!(pending.observe(&a, true).is_none());
        let shallow = pending.observe(&left, true).unwrap();
        let deep = pending.observe(&right, false).unwrap();
        assert_eq!(shallow.cut(0), Some(n(1)));
        assert_eq!(deep.cut(0), Some(n(6)));
        assert_eq!(shallow.tile_rows, a.tile_rows);
        assert_eq!(deep.tile_rows, b.tile_rows);
        assert!(pending.observe(&shallow, false).is_none());
        assert!(pending.observe(&deep, true).is_none());
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn fleet_export_compares_only_independently_released_requests() {
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 0,
            runs: NonZeroUsize::MIN,
            models: vec![model(1), model(1)],
            drift_search: None,
        };
        assert_eq!(config.schedules().len(), 3);
        for (i, m) in config.models.iter_mut().enumerate() {
            m.id = Some(i.to_string());
        }
        assert_eq!(config.schedules(), [Schedule::Concurrent]);
    }

    #[test]
    fn cpu_search_is_bounded_and_preserves_model_limits_across_processes() -> anyhow::Result<()> {
        let cores = |n| NonZeroUsize::new(n).unwrap();
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![cores(2), cores(4)],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 10,
            runs: cores(1),
            models: vec![model(2)],
            drift_search: None,
        };
        config.models[0].max_first_token_ms = NonZeroU64::new(100);
        config.models[0].max_observed_first_token_ms = NonZeroU64::new(125);
        config.validate_cores(cores(4))?;
        assert!(config.validate_cores(cores(3)).is_err());
        config.cpu_core_candidates.reverse();
        assert!(config.validate_cores(cores(4)).is_err());
        config.cpu_core_candidates[0] = cores(2);
        assert!(config.validate_cores(cores(4)).is_err());
        config.cpu_core_candidates.pop();
        config.cpu_cores = Some(cores(2));
        assert!(config.validate_cores(cores(4)).is_err());
        config.cpu_core_candidates.clear();
        let worker: Config = serde_json::from_slice(&serde_json::to_vec(&config)?)?;
        worker.validate_cores(cores(4))?;
        assert_eq!(worker.cpu_cores, Some(cores(2)));
        assert_eq!(worker.models[0].max_first_token_ms, NonZeroU64::new(100));
        assert_eq!(
            worker.models[0].max_observed_first_token_ms,
            NonZeroU64::new(125)
        );
        Ok(())
    }

    #[test]
    fn setup_charge_uses_funded_slots_and_excludes_queue_time() {
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 20_000,
            runs: NonZeroUsize::MIN,
            models: vec![model(2), model(10), model(1)],
            drift_search: None,
        };
        config.models[0].setup_us_per_region = Some(50_000);
        let slot = (42, NonZeroUsize::MIN);
        let slots = vec![vec![slot, (43, NonZeroUsize::MIN)], vec![slot], vec![]];
        let response = |queue_ms, prefill_ms, handoff_ms, decode_ms| Measure {
            guard_alternate: None,
            queue_ms,
            prefill_ms,
            handoff_ms,
            decode_ms,
            worst_gap_ms: 0.,
            predicted: vec![],
        };
        let cold = [
            response(0., 2., 0., 1.),
            response(999., 31., 10., 21.),
            response(500., 1., 0., 1.),
        ];
        let warm = [
            response(0., 4., 0., 1.),
            response(0., 1., 0., 1.),
            response(0., 1., 0., 1.),
        ];
        // Two funded regions priced at 50 ms each over two requests.
        // The next model shows 60 ms actual excess over ten requests.
        assert_eq!(
            setup_charge(&config, &slots, &cold, &warm, SetupBasis::Standalone).total_ms,
            56.
        );
        // The guard pays 7 ms for the shared resident fleet plus the
        // alternate's 50 ms floor. The hot peer's 6 ms must not recur.
        let guard = setup_charge(
            &config,
            &slots,
            &cold,
            &warm,
            SetupBasis::Guard {
                model: 0,
                primary_ms: 7.,
            },
        );
        assert_eq!(guard.total_ms, 57.);
        #[cfg(feature = "ane")]
        assert_eq!(guard.prefix_ms, 0.);
        let second = setup_charge(
            &config,
            &slots,
            &cold,
            &warm,
            SetupBasis::Guard {
                model: 1,
                primary_ms: 7.,
            },
        );
        assert_eq!(second.total_ms, 13.);
        // Saving 4 ms warm cannot cover the second model's 6 ms startup,
        // even though ignoring the retained primary would suggest a win.
        let ranked = ranked_placements(
            vec![scored_cut(0, 100., 7.), scored_cut(1, 96., second.total_ms)],
            1.,
        );
        assert_eq!(ranked.map(|(_, s)| s.total()).collect::<Vec<_>>(), [107.]);
        #[cfg(feature = "ane")]
        assert_eq!(second.prefix_ms, 6.);
        config.models[0].expected_requests = NonZeroU64::new(100).unwrap();
        assert_eq!(
            setup_charge(&config, &slots, &cold, &warm, SetupBasis::Standalone).total_ms,
            7.
        );
    }

    #[test]
    fn shared_budget_is_committed_per_model_after_setup_and_traffic() {
        let config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 10,
            runs: NonZeroUsize::MIN,
            models: vec![model(1), model(20)],
            drift_search: None,
        };
        let sessions = [ready(), ready()];
        let slots = assign(&config, &sessions).unwrap().0;
        assert!(slots[0].is_empty());
        assert_eq!(slots[1], [(42, NonZeroUsize::new(100).unwrap())]);
        // Only the second worker has a region left to bind.
        assert!(sessions[0].admission.verify_bindings().is_ok());
        assert!(sessions[1].admission.verify_bindings().is_err());
        let mut config = config;
        config.ane_weight_bytes = 200;
        config.setup_us_per_region = 0;
        let both = assign(&config, &[ready(), ready()]).unwrap().0;
        assert!(both.iter().all(|regions| regions.len() == 1));
        config.ane_max_regions = Some(NonZeroUsize::MIN);
        assert_eq!(assign(&config, &[ready(), ready()]).unwrap().0, slots);
        config.models[0].setup_us_per_region = Some(0);
        config.models[1].setup_us_per_region = Some(200);
        let slots = assign(&config, &[ready(), ready()]).unwrap().0;
        assert_eq!(slots[0].len(), 1);
        assert!(slots[1].is_empty());
    }

    fn scored_cut(cut: usize, workload_ms: f64, setup_ms: f64) -> (Placement, Score) {
        let mut plan = Placement::default();
        if let Some(layer) = NonZeroUsize::new(cut) {
            plan.cuts.push((0, layer));
        }
        (
            plan,
            Score {
                schedules: vec![Schedule::Concurrent],
                workload_ms,
                setup_ms,
            },
        )
    }

    #[test]
    fn calibration_ceiling_preserves_reopen_slots_and_retry_sources() -> anyhow::Result<()> {
        let mut search: DriftSearch = serde_json::from_value(json!({
            "library":"example.dylib","eligible":[0,1],"max_sessions":2,
            "max_candidates":8,"whole_reference":true,"max_validation_candidates":2
        }))?;
        let plain = Placement::default();
        let cut = scored_cut(1, 0., 0.).0;
        let mut scores = vec![scored_cut(0, 90., 10.), scored_cut(1, 60., 1.)];
        let mut guarded = scored_cut(0, 70., 0.);
        guarded.0.decode_guard = Some(1);
        scores.push(guarded);
        assert_eq!(search.ceiling(&cut, &scores), None);
        search.prune_calibration = true;
        assert_eq!(search.ceiling(&cut, &scores), Some(97.));
        assert_eq!(search.ceiling(&plain, &scores), None);
        scores.push(scored_cut(0, 100., 7.));
        assert_eq!(search.ceiling(&plain, &scores), Some(107.));
        assert_eq!(search.ceiling(&scores[2].0, &scores), None);
        let reference = Placement {
            whole: vec![0, 1],
            ..Default::default()
        };
        assert_eq!(search.ceiling(&reference, &scores), None);
        search.split_retries = Some(NonZeroUsize::MIN);
        assert_eq!(search.ceiling(&plain, &scores), None);
        assert_eq!(search.ceiling(&cut, &scores), Some(97.));
        search.whole_reference = false;
        assert_eq!(search.ceiling(&cut, &scores), None);
        Ok(())
    }

    #[test]
    fn majority_floor_prices_best_schedule_or_mandatory_mix() -> anyhow::Result<()> {
        let schedules = [Schedule::Isolated, Schedule::Concurrent];
        let mix: Vec<Arrival> = serde_json::from_value(json!([
            {"schedule":"Isolated","weight":3},
            {"schedule":"Concurrent","weight":1}
        ]))?;
        let samples = [vec![120., 100., 110.], vec![35., 22., 20.]].map(|costs| RoundSamples {
            costs,
            ..Default::default()
        });
        // Half the rounds can still pull down the lower middle statistic.
        assert_eq!(score_floor(&samples, 6, &schedules, None, 5.), None);
        for runs in [4, 5] {
            assert_eq!(score_floor(&samples, runs, &schedules, None, 5.), Some(25.));
            assert_eq!(
                score_floor(&samples, runs, &schedules, Some(&mix), 5.),
                Some(85.)
            );
        }
        Ok(())
    }

    #[test]
    fn pipeline_margin_uses_the_best_feasible_alternative_with_setup() {
        let measure = |ms| {
            ranked_placements(
                vec![
                    scored_cut(0, 120., 0.),
                    scored_cut(0, 100., 0.),
                    scored_cut(1, ms, 2.),
                    scored_cut(2, ms, 1.),
                ],
                3.,
            )
            .next()
            .unwrap()
            .0
        };
        assert!(measure(96.).cuts.is_empty());
        assert_eq!(measure(95.).cut(0).unwrap().get(), 2);
        assert!(
            ranked_placements(vec![scored_cut(1, 120., 0.)], 3.)
                .next()
                .is_some()
        );
    }

    #[test]
    #[cfg(feature = "ane")]
    fn full_guard_must_pay_for_itself_across_weighted_prompts() {
        let guard = |cost| {
            let (mut p, score) = scored_cut(0, cost, 1.);
            p.decode_guard = Some(0);
            p.guarded_rows.push(NonZeroUsize::new(84).unwrap());
            (p, score)
        };
        let ranked = ranked_placements(
            vec![
                guard(96.),
                guard(94.),
                scored_cut(0, 100., 0.),
                scored_cut(2, 94., 0.),
            ],
            3.,
        );
        // The 97 ms guard misses the strict margin. The 94 ms cut
        // cannot beat the admitted 95 ms full guard by 3%.
        assert_eq!(
            ranked.map(|(_, score)| score.total()).collect::<Vec<_>>(),
            [95., 100.]
        );
    }

    #[test]
    fn capacity_rejection_needs_a_reference_and_respects_retry_slots() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes":1024, "setup_us_per_region":0, "runs":1,
            "models":[model(1), model(1)],
            "drift_search":{"library":"test.dylib","eligible":[0,1],"max_sessions":2,
                "whole_reference":true,"include_split":true,"require_drift_decode":true,
                "split_probes":2,"split_retries":1,"joint_split_probes":1,"max_candidates":6}
        }))?;
        let whole = config.placements()?.remove(0);
        let single = Placement {
            whole: vec![0],
            decode_only: vec![1],
            ..Default::default()
        };
        let joint = Placement {
            decode_only: vec![1, 0],
            ..Default::default()
        };
        let pressure = || {
            anyhow::anyhow!("native cause")
                .context(ProgramPressure)
                .context("forward")
        };
        let smaller = NonZeroUsize::new(3);
        assert!(rejected_candidate(&config, &whole, smaller, pressure()).is_err());
        assert!(rejected_candidate(&config, &joint, smaller, pressure())?.is_none());
        let retry = rejected_candidate(&config, &single, smaller, pressure())?.unwrap();
        assert_eq!(config.for_candidate(&retry).ane_max_regions, smaller);
        assert!(
            rejected_candidate(&config, &retry, NonZeroUsize::MIN.into(), pressure())?.is_none()
        );
        let other = anyhow::anyhow!("no ANE resources");
        assert!(rejected_candidate(&config, &single, smaller, other).is_err());
        config.drift_search.as_mut().unwrap().whole_reference = false;
        let err = rejected_candidate(&config, &single, smaller, pressure()).unwrap_err();
        assert!(format!("{err:#}").contains("native cause"));
        Ok(())
    }

    #[test]
    fn reopen_in_cost_order_after_latency_or_capacity_rejection() {
        let ranked = || {
            ranked_placements(
                vec![
                    scored_cut(0, 100., 0.),
                    scored_cut(2, 98., 0.),
                    scored_cut(1, 80., 0.),
                ],
                3.,
            )
        };
        let mut attempts = vec![];
        let mut validate = |p: &Placement, _: &Score| {
            attempts.push(p.cut(0));
            if p.cuts.is_empty() {
                Ok(())
            } else {
                Err(NoPlacement("latency").into())
            }
        };
        assert!(
            validate_ranked(ranked(), NonZeroUsize::MIN, &mut validate)
                .unwrap_err()
                .is::<NoPlacement>()
        );
        validate_ranked(ranked(), NonZeroUsize::new(2).unwrap(), validate).unwrap();
        assert_eq!(attempts, [NonZeroUsize::new(1), NonZeroUsize::new(1), None]);
        validate_ranked(ranked(), NonZeroUsize::new(2).unwrap(), |p, _| {
            if p.cuts.is_empty() {
                Ok(())
            } else {
                Err(ProgramPressure.into())
            }
        })
        .unwrap();
        // Losing traffic on replay can leave no prefix with enough
        // expected savings to recover setup. Try the next measured plan.
        validate_ranked(ranked(), NonZeroUsize::new(2).unwrap(), |p, _| {
            if p.cuts.is_empty() {
                Ok(())
            } else {
                Err(UnfundedCut(0).into())
            }
        })
        .unwrap();
        let mut count = 0;
        let error = validate_ranked(ranked(), NonZeroUsize::new(2).unwrap(), |_, _| {
            count += 1;
            anyhow::bail!("device failure")
        })
        .unwrap_err();
        assert_eq!(count, 1);
        assert_eq!(error.to_string(), "device failure");
    }

    #[test]
    fn fleet_cuts_share_the_candidate_bound_and_require_funding() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 0, "setup_us_per_region": 0, "runs": 1,
            "models": [model(1), model(1)],
            "drift_search": {
                "library": "test.dylib", "eligible": [0,1], "max_sessions": 2,
                "max_candidates": 12, "whole_reference": true
            }
        }))?;
        let cut = |n| NonZeroUsize::new(n).unwrap();
        config.models[0].pipeline_cuts = vec![cut(1), cut(3)];
        config.models[1].pipeline_cuts = vec![cut(4)];
        let plans = config.placements()?;
        assert_eq!(plans.len(), 4 * 3);
        assert_eq!(plans[0].whole, [0, 1]);
        assert!(plans.iter().any(|p| p.cuts == [(0, cut(3)), (1, cut(4))]));
        for plan in plans {
            assert!(plan.whole.iter().all(|&i| plan.cut(i).is_none()));
        }
        let mut unfunded = ready();
        unfunded.prefix = Some(Arc::default());
        assert!(
            assign(&config, &[ready(), unfunded])
                .unwrap_err()
                .is::<UnfundedCut>()
        );
        config.drift_search.as_mut().unwrap().max_candidates = cut(11);
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().max_candidates = cut(12);
        config.drift_search.as_mut().unwrap().whole_reference = false;
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().whole_reference = true;
        let search = config.drift_search.as_mut().unwrap();
        search.require_drift_decode = true;
        search.max_candidates = cut(6);
        let constrained = config.placements()?;
        assert_eq!(constrained.len(), 3 * 2);
        assert!(
            constrained
                .iter()
                .all(|p| p.whole.len() + p.cuts.len() == 2)
        );
        let search = config.drift_search.as_mut().unwrap();
        search.max_candidates = cut(12);
        search.include_split = true;
        assert_eq!(config.placements()?.len(), 4 * 3);
        config.models[0].prefill_cuts = vec![cut(3)];
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().max_candidates = cut(15);
        let plans = config.placements()?;
        assert_eq!(plans.len(), 15);
        let trial = plans
            .iter()
            .find(|p| p.prefill_only == [0] && p.cut(1).is_some())
            .unwrap();
        let selected = config.for_candidate(trial);
        assert!(!selected.models[0].ane_decode && selected.models[1].ane_decode);
        assert!(config.models[0].ane_decode);
        config.models[0].pipeline_cuts[1] = cut(1);
        assert!(config.placements().is_err());
        Ok(())
    }

    #[test]
    fn split_retries_reserve_each_variant_and_only_reduce_the_failed_owner() -> anyhow::Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes":1024, "ane_max_regions":12, "setup_us_per_region":0, "runs":3,
            "models":[model(1),model(1)],
            "drift_search":{
                "library":"test.dylib", "eligible":[0,1], "max_sessions":2,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "split_probes":1, "split_retries":2, "max_candidates":6
            }
        }))?;
        config.models[0].ane_tile_search_max = Some(nz(256));
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("split_probes")
        );
        config.drift_search.as_mut().unwrap().max_candidates = nz(7);
        config.placements()?;
        let mut split = Placement {
            whole: vec![1],
            decode_only: vec![0],
            ..Default::default()
        };
        let retry = |p: &Placement, i, n| split_probes::retry(&config, p, i, NonZeroUsize::new(n));
        assert!(retry(&split, 1, 5).is_none());
        assert!(retry(&split, 0, 0).is_none());
        let first = retry(&split, 0, 5).unwrap();
        assert!(split_probes::tile_candidates(&config, &first, &[])?.is_empty());
        assert_eq!(config.for_candidate(&first).ane_max_regions, Some(nz(5)));
        assert_eq!(config.ane_max_regions, Some(nz(12)));
        assert!(retry(&retry(&first, 0, 3).unwrap(), 0, 1).is_none());
        split.tile_rows.push((0, nz(192)));
        assert_eq!(retry(&split, 0, 5).unwrap().tile_rows, split.tile_rows);
        split.cuts.push((0, nz(3)));
        assert!(retry(&split, 0, 5).is_none());
        config.models[0].ane_tile_search_max = None;
        config.drift_search.as_mut().unwrap().split_probes = None;
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("split_retries")
        );
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn guard_width_follows_request_mass_and_preserves_the_peer_route() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 100, "ane_max_regions": 1, "setup_us_per_region": 0,
            "runs": 1, "models": [model(1), model(1)]
        }))?;
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let guard = Placement {
            whole: vec![1],
            decode_only: vec![0],
            decode_guard: Some(0),
            ..Default::default()
        };
        for (weights, expected) in [([9, 1], 96), ([1, 9], 433)] {
            let weights = weights.map(|n| std::num::NonZeroU32::new(n).unwrap());
            config.models[0].guard_prompt_weights = Some(weights.to_vec());
            let demand = fleet_prefix::Demand::weighted(nz(96), &[nz(433)], &weights, &[])?;
            let mut inputs = [ready(), ready()];
            inputs[1].offers.clear();
            let bank = inputs[0].offers[0].clone();
            for width in [nz(96), nz(433)] {
                let offers = demand.estimates(|rows| {
                    Ok(vec![RegionEstimate {
                        prefill_saved_us: if rows == width { 20. } else { 4. },
                        ..bank.clone()
                    }])
                })?;
                inputs[0].tile_offers.push((width, offers));
            }
            let mut winner = guard.clone();
            winner.tile_rows.push((0, nz(expected)));
            assert_eq!(
                split_probes::tile_candidates(&config, &guard, &inputs)?,
                [winner]
            );
        }
        Ok(())
    }

    #[test]
    fn tile_search_ranks_strict_fleet_gains_within_the_probe_limit() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 300, "ane_max_regions": 1, "setup_us_per_region": 0,
            "runs": 3, "models": [model(1), model(2)]
        }))?;
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut inputs = [ready(), ready()];
        let split = Placement {
            decode_only: vec![0],
            ..Default::default()
        };
        let mut offer = inputs[0].offers[0].clone();
        offer.decode_saved_us = 0.;
        inputs[0].offers.clear();
        // The peer saves 2 * (5 + 4) us. A local win that cannot beat it
        // under a single slot must not consume the extra calibration run.
        for (width, gain) in [(160, 16.), (192, 18.), (224, 17.)] {
            offer.prefill_saved_us = gain;
            inputs[0].tile_offers.push((nz(width), vec![offer.clone()]));
        }
        assert!(split_probes::tile_candidates(&config, &split, &inputs)?.is_empty());
        config.ane_max_regions = Some(nz(2));
        let winners = split_probes::tile_candidates(&config, &split, &inputs)?;
        assert_eq!(winners.len(), 1);
        assert_eq!(winners[0].tile_rows, [(0, nz(192))]);
        config.models[0].ane_tile_probes = Some(2);
        let winners = split_probes::tile_candidates(&config, &split, &inputs)?;
        assert_eq!(winners.len(), 2);
        assert_eq!(winners[0].tile_rows, [(0, nz(192))]);
        assert_eq!(winners[1].tile_rows, [(0, nz(224))]);
        // Scoring never commits the baseline admission.
        let (assigned, _) = assign(&config, &inputs)?;
        assert!(assigned[0].is_empty());
        assert_eq!(assigned[1], [(42, nz(100))]);
        Ok(())
    }

    #[test]
    fn zero_extra_probes_choose_a_width_before_measuring_the_split() -> anyhow::Result<()> {
        let mut owner = model(1);
        owner.ane_tile_search_max = NonZeroUsize::new(256);
        owner.ane_tile_probes = Some(0);
        owner.ane_direct_input = true;
        let config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 1,
            "models": [model(1), owner],
            "drift_search": {
                "library":"test.dylib", "eligible":[0,1], "max_sessions":2,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "split_probes":1, "max_candidates":3, "compare_staged":true
            }
        }))?;
        let whole = config.placements()?.remove(0);
        let propose = |tokens| -> anyhow::Result<_> {
            let mut inputs = [ready(), ready()];
            inputs[1].tokens = tokens;
            let mut probes = split_probes::Samples::new(&config, &whole).unwrap();
            let request = |prefill_ms| Measure {
                guard_alternate: None,
                queue_ms: 0.,
                prefill_ms,
                handoff_ms: 0.,
                decode_ms: 0.,
                worst_gap_ms: 0.,
                predicted: vec![],
            };
            for i in 0..config.schedules().len() {
                probes.record(i, &[request(1.), request(2.)])?;
            }
            probes.propose(&whole, &inputs)
        };
        for (tokens, expected) in [(150, 150), (84, 84), (96, 128)] {
            let plans = propose(tokens)?;
            assert_eq!(plans.len(), 2);
            assert_eq!(plans[1].staged, [1]);
            for plan in plans {
                assert_eq!(plan.decode_only, [1]);
                assert!(split_probes::tile_owner(&config, &plan).is_none());
                let applied = config.for_candidate(&plan);
                assert_eq!(applied.models[1].ane_tile_rows.get(), expected);
                assert_eq!(applied.models[0].ane_tile_rows, default_tile_rows());
            }
        }
        assert!(propose(0).unwrap_err().to_string().contains("model 1"));
        Ok(())
    }

    #[test]
    fn split_tile_search_reserves_each_probe_and_replans_residency() -> anyhow::Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 3,
            "models": [model(1)],
            "drift_search": {
                "library":"test.dylib", "eligible":[0], "max_sessions":1,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "split_probes":1, "max_candidates":2
            }
        }))?;
        config.models[0].ane_tile_probes = Some(2);
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("ane_tile_probes")
        );
        config.models[0].ane_tile_search_max = Some(nz(255));
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("ane_tile_search_max=255")
        );
        config.models[0].ane_tile_search_max = Some(nz(256));
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("split_probes")
        );
        config.drift_search.as_mut().unwrap().max_candidates = nz(3);
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().max_candidates = nz(4);
        config.placements()?;
        config.models[0].ane_tile_probes = None;
        config.drift_search.as_mut().unwrap().max_candidates = nz(3);
        config.placements()?;
        let mut split = Placement {
            decode_only: vec![0],
            ..Default::default()
        };
        let mut inputs = [ready()];
        inputs[0].tokens = 379;
        let mut better = inputs[0].offers[0].clone();
        better.prefill_saved_us = 20.;
        inputs[0].tile_offers.push((nz(192), vec![better]));
        let probe = |c: &Config, p: &Placement| {
            split_probes::tile_candidates(c, p, &inputs).map(|mut plans| plans.pop())
        };
        let alternative = probe(&config, &split)?.unwrap();
        assert_eq!(alternative.tile_rows, [(0, nz(192))]);
        assert!(probe(&config, &alternative)?.is_none());
        // Only the alternative pays for setup. It still needs to fit the budget.
        config.setup_us_per_region = 12;
        assert!(probe(&config, &split)?.is_some());
        config.ane_weight_bytes = 99;
        assert!(probe(&config, &split)?.is_none());
        config.ane_weight_bytes = 1024;
        config.setup_us_per_region = 24;
        assert!(probe(&config, &split)?.is_none());
        config.setup_us_per_region = 0;
        split.decode_guard = Some(0);
        assert!(probe(&config, &split)?.is_none());
        config.models[0].ane_tile_candidates.push(nz(64));
        assert!(config.placements().is_err());
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn split_prefix_trials_share_the_shortlist_budget_and_keep_the_decoder() -> anyhow::Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 3,
            "models": [model(1),model(1)],
            "drift_search": {
                "library":"test.dylib", "eligible":[0,1], "max_sessions":2,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "split_retries":1, "split_probes":1, "max_candidates":8
            }
        }))?;
        config.models[1].ane_tile_search_max = Some(nz(256));
        config.models[1].split_cut_probes = Some(nz(2));
        // One reference plus two widths, each with a retry and two cuts.
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("split_probes")
        );
        config.drift_search.as_mut().unwrap().max_candidates = nz(9);
        let whole = config.placements()?.remove(0);
        let mut split = Placement {
            whole: vec![0],
            decode_only: vec![1],
            tile_rows: vec![(1, nz(192))],
            ..Default::default()
        };
        let mut inputs = [ready(), ready()];
        inputs[1].residuals = 8;
        let assigned = vec![vec![], vec![(42, nz(100))]];
        let propose = |c: &Config, p: &Placement, r: &[Ready]| {
            prefix_cuts::proposals(c, p, r, &assigned, None).unwrap()
        };
        assert!(propose(&config, &whole, &inputs).is_empty());
        assert!(propose(&config, &split, &inputs).is_empty());
        inputs[1].offer_depths = Some(vec![nz(3)]);
        // Reuse admission's traffic horizon and per-model setup override.
        inputs[1].offers[0].decode_saved_us = 0.;
        config.models[1].setup_us_per_region = Some(5);
        assert!(propose(&config, &split, &inputs).is_empty());
        config.models[1].expected_requests = NonZeroU64::new(2).unwrap();
        let cuts = propose(&config, &split, &inputs);
        assert_eq!(cuts.len(), 1);
        let cut = &cuts[0];
        assert_eq!(cut.whole, [0]);
        assert!(cut.decode_only.is_empty());
        assert_eq!(cut.prefill_only, [1]);
        assert_eq!(cut.cuts, [(1, nz(3))]);
        assert_eq!(cut.tile_rows, split.tile_rows);
        assert!(!config.for_candidate(cut).models[1].ane_decode);
        assert!(propose(&config, cut, &inputs).is_empty());
        split = split_probes::retry(&config, &split, 1, Some(nz(1))).unwrap();
        assert!(propose(&config, &split, &inputs).is_empty());
        split.recovery = None;
        config.models[1].prefill_cuts.push(nz(3));
        assert!(propose(&config, &split, &inputs).is_empty());
        config.models[1].prefill_cuts.clear();
        config.drift_search.as_mut().unwrap().split_probes = None;
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("split_cut_probes")
        );
        Ok(())
    }

    #[test]
    fn joint_probes_reserve_slots_and_carry_only_compatible_winners() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 3,
            "models": [model(1),model(1),model(1)],
            "drift_search": {
                "library":"test.dylib", "eligible":[0,1,2], "max_sessions":3,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "prune_calibration":true,"joint_split_probes":3,"max_candidates":6
            }
        }))?;
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("joint_split_probes")
        );
        config.drift_search.as_mut().unwrap().split_probes = NonZeroUsize::new(1);
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("two eligible")
        );
        config.drift_search.as_mut().unwrap().split_probes = NonZeroUsize::new(3);
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("max_candidates")
        );
        config.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(7).unwrap();
        let base = config.placements()?.remove(0);
        let single = |i| Placement {
            whole: base.whole.iter().copied().filter(|&j| j != i).collect(),
            decode_only: vec![i],
            ..Default::default()
        };
        let mut first = single(0);
        first.tile_rows.push((0, NonZeroUsize::new(96).unwrap()));
        let mut next = single(2);
        next.literal.push(2);
        next.staged.push(2);
        next.swiglu_only.push(2);
        let mut guard = single(1);
        guard.decode_guard = Some(1);
        let score = |ms, setup| scored_cut(0, ms, setup).1;
        let mut scores = vec![
            (base.clone(), score(100., 0.)),
            (single(0), score(10., 20.)),
            (first, score(12., 2.)),
            (single(1), score(50., 0.)),
            (next, score(15., 0.)),
            (guard, score(1., 0.)),
        ];
        assert_eq!(
            config
                .drift_search
                .as_ref()
                .unwrap()
                .ceiling(&single(1), &scores),
            None
        );
        let mut search = split_probes::joint_search(&config);
        let pairs = split_probes::combine(&mut search, &scores);
        assert_eq!(pairs.len(), 2);
        let best = &pairs[0];
        assert_eq!(best.whole, [1]);
        assert_eq!(best.decode_only, [0, 2]);
        assert!(split_probes::tile_owner(&config, best).is_none());
        let applied = config.for_candidate(best);
        assert_eq!(applied.models[0].ane_tile_rows.get(), 96);
        assert_eq!(best.literal, [2]);
        assert_eq!(best.staged, [2]);
        assert_eq!(best.swiglu_only, [2]);
        // Only the second pair qualified for further measurement.
        scores.push((pairs[1].clone(), score(9., 0.)));
        let triple = split_probes::combine(&mut search, &scores);
        assert_eq!(triple[0].decode_only, [0, 1, 2]);
        assert!(triple[0].whole.is_empty());
        assert_eq!(triple[0].staged, [2]);
        assert!(split_probes::combine(&mut search, &scores).is_empty());
        Ok(())
    }

    #[test]
    fn split_probes_price_only_the_latency_that_prefill_can_remove() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 3,
            "models": [model(1), model(1)],
            "drift_search": {
                "library":"test.dylib", "eligible":[0,1], "max_sessions":2,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "split_probes":1, "max_candidates":2,
                "arrival_mix":[{"schedule":"Concurrent","weight":1}]
            }
        }))?;
        let base = config.placements()?.remove(0);
        let cost = LatencyCost {
            target_ms: 20,
            weight_percent: std::num::NonZeroU32::new(1000).unwrap(),
        };
        config.models[1].first_token_cost = Some(cost);
        config.models[0].decode_gap_cost = Some(cost);
        config.models[0].decode_rate_cost = Some(DecodeRateCost {
            target_tps: NonZeroU32::new(500).unwrap(),
            weight_percent: cost.weight_percent,
        });
        let winner = |config: &Config, queues: [f64; 3]| -> anyhow::Result<_> {
            let mut probes = split_probes::Samples::new(config, &base).unwrap();
            let request = |prefill_ms, queue_ms| Measure {
                guard_alternate: None,
                queue_ms,
                prefill_ms,
                handoff_ms: 0.,
                decode_ms: 100.,
                worst_gap_ms: 100.,
                predicted: vec![],
            };
            for (prefill, queue) in [1., 10., 11.].into_iter().zip(queues) {
                probes.record(0, &[request(15., 0.), request(prefill, queue)])?;
            }
            let plans = probes.propose(&base, &[])?;
            assert_eq!(plans.len(), 1);
            Ok(plans[0].decode_only[0])
        };
        // Price paired rounds before the median. The 1 ms prefill can
        // remove only 1 ms of a long queue's excess. Prices are 11,10,121.
        assert_eq!(winner(&config, [100., 0., 100.])?, 0);
        // Moving the queue to the longer prefill changes the winning owner.
        // A decode gap penalty must never buy a prefill probe.
        assert_eq!(winner(&config, [0., 100., 100.])?, 1);
        config.models[1].first_token_cost = None;
        config.models[1].completion_cost = Some(cost);
        assert_eq!(winner(&config, [0.; 3])?, 1);
        Ok(())
    }

    #[test]
    fn split_probes_rank_warm_work_and_reserve_the_largest_variant_bundle() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 3,
            "models": [model(1),model(1),model(1),model(1)],
            "drift_search": {
                "library":"test.dylib", "eligible":[0,1,2,3], "max_sessions":4,
                "include_split":true, "require_drift_decode":true, "whole_reference":true,
                "split_probes":1, "max_candidates":2,
                "arrival_mix":[{"schedule":"Concurrent","weight":4},{"schedule":"Isolated","weight":1}]
            }
        }))?;
        config.models[2].dynamic_attention = true;
        config.models[3].decode_steps = 0;
        let whole = config.placements()?;
        assert_eq!(whole.len(), 1);
        assert_eq!(whole[0].whole, [0, 1, 2, 3]);
        config.models[1]
            .ane_tile_candidates
            .push(NonZeroUsize::new(64).unwrap());
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("split_probes")
        );
        config.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(3).unwrap();
        let base = config.placements()?.remove(0);
        let request = |prefill_ms| Measure {
            guard_alternate: None,
            queue_ms: 0.,
            prefill_ms,
            handoff_ms: 0.,
            decode_ms: 0.,
            worst_gap_ms: 0.,
            predicted: vec![],
        };
        let mut probes = split_probes::Samples::new(&config, &base).unwrap();
        for time in [5., 6., 1000.] {
            probes.record(
                0,
                &[request(time), request(20.), request(300.), request(400.)],
            )?;
            probes.record(
                1,
                &[request(50.), request(1.), request(300.), request(400.)],
            )?;
        }
        let plans = probes.propose(&base, &[])?;
        assert_eq!(plans.len(), 2);
        for plan in &plans {
            assert_eq!(plan.decode_only, [1]);
            assert_eq!(plan.whole, [0, 2, 3]);
            assert!(split_probes::Samples::new(&config, plan).is_none());
        }
        assert_eq!(plans[1].tile_rows, [(1, NonZeroUsize::new(64).unwrap())]);
        let mut tied = split_probes::Samples::new(&config, &base).unwrap();
        for s in 0..2 {
            tied.record(s, &[request(1.), request(1.), request(1.), request(1.)])?;
        }
        assert_eq!(tied.propose(&base, &[])?[0].decode_only, [0]);
        config.drift_search.as_mut().unwrap().include_split = false;
        assert!(config.placements().is_err());
        Ok(())
    }

    #[test]
    fn dynamic_models_keep_whole_routes_without_expanding_fixed_handoffs() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 1,
            "models": [model(1), model(1)],
            "drift_search": {
                "library": "test.dylib", "eligible": [0,1], "max_sessions": 2,
                "max_candidates": 2, "include_split": true, "whole_reference": true,
                "require_drift_decode": true
            }
        }))?;
        config.models[1].dynamic_attention = true;
        let candidates = config.placements()?;
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].whole, [0, 1]);
        assert_eq!(candidates[1].whole, [1]);
        assert_eq!(candidates[1].decode_only, [0]);
        let search = config.drift_search.as_mut().unwrap();
        search.require_drift_decode = false;
        search.max_candidates = NonZeroUsize::new(6).unwrap();
        let candidates = config.placements()?;
        assert_eq!(candidates.len(), 6);
        assert!(candidates.iter().all(|p| !p.decode_only.contains(&1)));
        config.models[1].prefill_cuts.push(NonZeroUsize::MIN);
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("dynamic_attention")
        );
        #[cfg(feature = "ane")]
        {
            config.models[1].prefill_cuts.clear();
            config
                .drift_search
                .as_mut()
                .unwrap()
                .adaptive_prefill
                .push(1);
            assert!(
                config
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("fixed KV")
            );
            let search = config.drift_search.as_mut().unwrap();
            search.adaptive_prefill.clear();
            search.decode_guard = Some(1);
            assert!(
                config
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("fixed KV")
            );
        }
        Ok(())
    }

    #[test]
    fn linear_search_preserves_decode_and_limits_alternatives_to_host_paths() -> anyhow::Result<()>
    {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 1,
            "models": [model(1), model(1)],
            "drift_search": {
                "library": "test.dylib", "eligible": [0,1], "max_sessions": 2,
                "max_candidates": 10, "include_split": true, "whole_reference": true,
                "require_drift_decode": true, "compare_swiglu_only": true
            }
        }))?;
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("ane_linear")
        );
        config.models[1].ane_linear = true;
        let width = NonZeroUsize::new(192).unwrap();
        config.models[1].ane_tile_candidates.push(width);
        let plans = config.placements()?;
        // Two routes for model zero. Model one has whole Drift or a split
        // with two tile widths and two projection policies.
        assert_eq!(plans.len(), 10);
        assert_eq!(plans.iter().filter(|p| p.whole.contains(&1)).count(), 2);
        assert_eq!(plans.iter().filter(|p| p.swiglu_only == [1]).count(), 4);
        for p in plans {
            let trial = config.for_candidate(&p);
            assert!(!trial.models[0].profile(false).linear_prefill);
            if p.whole.contains(&1) {
                assert!(p.swiglu_only.is_empty() && p.tile_rows.is_empty());
            } else {
                assert!(p.decode_only.contains(&1));
                let profile = trial.models[1].profile(false);
                assert_eq!(profile.linear_prefill, p.swiglu_only.is_empty());
                assert_eq!(profile.tile_rows == width, !p.tile_rows.is_empty());
                assert_eq!(profile.min_rows.get(), 2);
            }
        }
        assert!(config.models[1].ane_linear);
        config.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(9).unwrap();
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("max_candidates")
        );
        Ok(())
    }

    #[test]
    fn tile_search_is_per_model_bounded_and_skips_whole_drift() -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes": 1024, "setup_us_per_region": 0, "runs": 1,
            "models": [model(1), model(1)],
            "drift_search": {
                "library": "test.dylib", "eligible": [0,1], "max_sessions": 2,
                "max_candidates": 35, "include_split": true, "whole_reference": true
            }
        }))?;
        let width = |n| NonZeroUsize::new(n).unwrap();
        config.models[0].ane_tile_candidates = vec![width(64), width(192)];
        config.models[1].ane_tile_candidates = vec![width(256)];
        // Per model, one whole Drift option and two Host routes per width.
        let plans = config.placements()?;
        assert_eq!(plans.len(), 7 * 5);
        assert_eq!(plans[0].whole, [0, 1]);
        for plan in &plans {
            assert!(plan.tile_rows.iter().all(|(i, _)| !plan.whole.contains(i)));
            assert!(plan.tile_rows.windows(2).all(|pair| pair[0].0 < pair[1].0));
        }
        let both = plans
            .iter()
            .find(|p| p.decode_only == [0, 1] && p.tile_rows == [(0, width(192)), (1, width(256))])
            .unwrap();
        let trial = config.for_candidate(both);
        assert_eq!(trial.models[0].ane_tile_rows, width(192));
        assert_eq!(trial.models[1].ane_tile_rows, width(256));
        assert_eq!(config.models[0].ane_tile_rows, default_tile_rows());

        config.drift_search.as_mut().unwrap().max_candidates = width(34);
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("max_candidates")
        );
        config.models[0].ane_tile_candidates = vec![default_tile_rows()];
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("duplicate")
        );
        config.models[0].ane_tile_candidates = vec![width(i32::MAX as usize + 1)];
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("oversized")
        );
        config.drift_search = None;
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("without drift_search")
        );
        Ok(())
    }

    #[test]
    fn search_enumerates_eligible_subsets_and_enforces_both_limits() {
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 0,
            runs: NonZeroUsize::MIN,
            models: vec![model(1), model(2), model(3)],
            drift_search: None,
        };
        assert_eq!(config.placements().unwrap(), vec![Placement::default()]);
        let search = |eligible, limit, candidates| {
            Some(DriftSearch {
                library: "test.dylib".into(),
                eligible,
                max_sessions: NonZeroUsize::new(limit).unwrap(),
                max_candidates: NonZeroUsize::new(candidates).unwrap(),
                max_validation_candidates: None,
                prune_calibration: false,
                include_split: false,
                split_probes: None,
                joint_split_probes: None,
                split_retries: None,
                require_drift_decode: false,
                min_pipeline_gain_percent: None,
                amortize_setup: false,
                compare_literal: false,
                compare_swiglu_only: false,
                compare_staged: false,
                arrival_after_prefill: None,
                arrival_mix: None,
                #[cfg(feature = "ane")]
                decode_guard: None,
                #[cfg(feature = "ane")]
                combine_guard_cuts: false,
                #[cfg(feature = "ane")]
                guard_cut_probes: None,
                #[cfg(feature = "ane")]
                peer_wait_us: None,
                #[cfg(feature = "ane")]
                peer_wait_candidates_us: vec![],
                whole_reference: false,
                #[cfg(feature = "ane")]
                adaptive_prefill: vec![],
            })
        };
        let whole = |c: &Config| {
            c.placements()
                .unwrap()
                .into_iter()
                .map(|p| p.whole)
                .collect::<Vec<_>>()
        };
        config.drift_search = search(vec![0, 1, 2], 3, 8);
        config.drift_search.as_mut().unwrap().whole_reference = true;
        #[cfg(feature = "ane")]
        {
            let mut guarded = config.clone();
            guarded.models[0].id = Some("guarded".into());
            let search = guarded.drift_search.as_mut().unwrap();
            search.decode_guard = Some(0);
            search.arrival_mix = Some(
                serde_json::from_value(json!([
                    {"schedule":"Isolated","weight":2},
                    {"schedule":{"DuringDecode":1},"weight":1}
                ]))
                .unwrap(),
            );
            assert!(
                guarded
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("max_candidates")
            );
            guarded.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(9).unwrap();
            let plans = guarded.placements().unwrap();
            assert_eq!(plans.len(), 9);
            let extra = plans.iter().find(|p| p.decode_guard == Some(0)).unwrap();
            assert_eq!(extra.whole, [1, 2]);
            assert_eq!(extra.decode_only, [0]);
            let mut weighted = guarded.clone();
            let weights = |v| serde_json::from_value(v).unwrap();
            weighted.models[0].guard_prompt_weights = weights(json!([1]));
            assert!(weighted.placements().is_err());
            weighted.models[0]
                .guard_prompts
                .push(Prompt::Text("second prompt".into()));
            assert!(weighted.placements().is_err());
            weighted.models[0].guard_prompt_weights = weights(json!([1, 7]));
            assert_eq!(weighted.placements().unwrap(), plans);
            weighted.drift_search.as_mut().unwrap().combine_guard_cuts = true;
            assert!(weighted.placements().is_err());
            weighted.drift_search.as_mut().unwrap().guard_cut_probes = NonZeroUsize::new(2);
            weighted.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(11).unwrap();
            assert!(weighted.placements().is_err());
            weighted.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(12).unwrap();
            assert_eq!(weighted.placements().unwrap(), plans);
            weighted.models[0].ane_tile_search_max = NonZeroUsize::new(480);
            // One additional width plus both cuts, alongside the combined trial.
            weighted.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(14).unwrap();
            assert!(weighted.placements().is_err());
            weighted.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(15).unwrap();
            assert_eq!(weighted.placements().unwrap(), plans);
            assert_eq!(split_probes::tile_owner(&weighted, extra), Some(0));
            let mut alternative = extra.clone();
            alternative
                .tile_rows
                .push((0, NonZeroUsize::new(192).unwrap()));
            assert_eq!(split_probes::tile_owner(&weighted, &alternative), None);
            alternative.tile_rows.clear();
            alternative.decode_guard = None;
            assert_eq!(split_probes::tile_owner(&weighted, &alternative), None);
            weighted.models[0].ane_tile_probes = Some(usize::MAX);
            assert!(weighted.placements().is_err());
            assert!(serde_json::from_value::<Vec<std::num::NonZeroU32>>(json!([1, 0])).is_err());
            let mut auto = guarded.clone();
            auto.drift_search.as_mut().unwrap().guard_cut_probes = NonZeroUsize::new(2);
            assert!(
                auto.placements()
                    .unwrap_err()
                    .to_string()
                    .contains("guard_cut_probes")
            );
            auto.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(11).unwrap();
            assert_eq!(auto.placements().unwrap().len(), 9);
            let mut bounded = auto.clone();
            let s = bounded.drift_search.as_mut().unwrap();
            s.require_drift_decode = true;
            s.include_split = true;
            s.split_probes = NonZeroUsize::new(2);
            // Whole, one guard, two guard cuts and two independent splits.
            s.max_candidates = NonZeroUsize::new(5).unwrap();
            assert!(
                bounded
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("guard_cut_probes")
            );
            bounded.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(6).unwrap();
            assert_eq!(bounded.placements().unwrap().len(), 2);
            auto.drift_search.as_mut().unwrap().decode_guard = None;
            assert!(
                auto.placements()
                    .unwrap_err()
                    .to_string()
                    .contains("requires decode_guard")
            );
            let mut prefix = guarded.clone();
            prefix.models[0].prefill_cuts = vec![NonZeroUsize::MIN];
            assert!(prefix.placements().is_err());
            prefix.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(14).unwrap();
            let plans = prefix.placements().unwrap();
            assert_eq!(plans.len(), 14);
            let route = plans
                .iter()
                .find(|p| p.decode_guard == Some(0) && p.cut(0).is_some())
                .unwrap();
            assert_eq!(route.whole, [1, 2]);
            assert_eq!(route.prefill_only, [0]);
            assert!(route.decode_only.is_empty());
            assert!(!prefix.for_candidate(route).models[0].ane_decode);
            let mut window = guarded.clone();
            window.drift_search.as_mut().unwrap().peer_wait_us = std::num::NonZeroU16::new(1500);
            assert!(
                window
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("Concurrent")
            );
            window
                .drift_search
                .as_mut()
                .unwrap()
                .arrival_mix
                .as_mut()
                .unwrap()
                .push(Arrival {
                    schedule: Schedule::Concurrent,
                    weight: std::num::NonZeroU32::MIN,
                });
            assert!(
                window
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("max_candidates")
            );
            window.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(10).unwrap();
            let variants = window.placements().unwrap();
            assert_eq!(variants.len(), 10);
            assert!(variants.contains(extra));
            let mut waiting = extra.clone();
            waiting.peer_wait_us = std::num::NonZeroU16::new(1500);
            assert!(variants.contains(&waiting));
            let mut sweep = window.clone();
            let additional = std::num::NonZeroU16::new(3000).unwrap();
            sweep.drift_search.as_mut().unwrap().peer_wait_candidates_us = vec![additional];
            assert!(
                sweep
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("max_candidates")
            );
            sweep.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(11).unwrap();
            waiting.peer_wait_us = Some(additional);
            assert!(sweep.placements().unwrap().contains(&waiting));
            sweep
                .drift_search
                .as_mut()
                .unwrap()
                .peer_wait_candidates_us
                .push(additional);
            assert!(
                sweep
                    .placements()
                    .unwrap_err()
                    .to_string()
                    .contains("duplicate peer wait")
            );
            window.drift_search.as_mut().unwrap().decode_guard = None;
            assert!(window.placements().is_err());
            guarded
                .drift_search
                .as_mut()
                .unwrap()
                .arrival_mix
                .as_mut()
                .unwrap()
                .pop();
            assert!(guarded.placements().is_err());
        }
        let plans = config.placements().unwrap();
        assert_eq!(plans.len(), 8);
        assert_eq!(plans[0].whole, [0, 1, 2]);
        config.drift_search.as_mut().unwrap().max_sessions = NonZeroUsize::new(2).unwrap();
        assert!(config.placements().is_err());
        config.drift_search = search(vec![0, 2], 1, 3);
        assert_eq!(whole(&config), vec![vec![], vec![0], vec![2]]);
        config.drift_search = search(vec![0, 2], 2, 3);
        assert!(config.placements().is_err());
        config.drift_search = search(vec![0, 2], 2, 4);
        assert_eq!(whole(&config), vec![vec![], vec![0], vec![2], vec![0, 2]]);
        config.drift_search = search(vec![0, 2], 2, 9);
        config.drift_search.as_mut().unwrap().include_split = true;
        let plans = config.placements().unwrap();
        assert_eq!(plans.len(), 9);
        assert!(
            plans
                .iter()
                .all(|p| p.whole.iter().all(|i| !p.decode_only.contains(i)))
        );
        #[cfg(feature = "ane")]
        {
            config.drift_search.as_mut().unwrap().adaptive_prefill = vec![0];
            assert!(config.placements().is_err());
            config.models[0].id = Some("first".into());
            assert_eq!(config.placements().unwrap().len(), 9);
            let selected = Placement {
                whole: vec![0],
                decode_only: vec![2],
                ..Default::default()
            };
            let adapted = selected.with_adaptive(&[0, 1, 2]);
            assert_eq!(adapted.decode_only, [2, 0]);
            assert!(adapted.whole.is_empty());
            config.drift_search.as_mut().unwrap().adaptive_prefill = vec![0, 0];
            assert!(config.placements().is_err());
            config
                .drift_search
                .as_mut()
                .unwrap()
                .adaptive_prefill
                .clear();
        }
        config.drift_search.as_mut().unwrap().compare_literal = true;
        assert!(config.placements().is_err());
        config.models[0].ane_blockwise = true;
        config.models[0].setup_us_per_region = Some(500);
        assert!(config.placements().is_err()); // 9 slots cannot hold the six extra alternatives.
        config.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(15).unwrap();
        let plans = config.placements().unwrap();
        assert_eq!(plans.len(), 15);
        assert!(
            plans
                .iter()
                .filter(|p| p.whole.contains(&0))
                .all(|p| p.literal.is_empty())
        );
        let literal = plans
            .iter()
            .find(|p| p.literal == [0] && p.decode_only.contains(&0))
            .unwrap();
        let trial = config.for_candidate(literal);
        assert!(!trial.models[0].ane_blockwise);
        assert_eq!(trial.models[0].setup_us(&trial), config.setup_us_per_region);
        assert_eq!(config.models[0].setup_us(&config), 500);
        config.drift_search.as_mut().unwrap().compare_staged = true;
        assert!(config.placements().is_err());
        config.models[0].ane_direct_input = true;
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().max_candidates = NonZeroUsize::new(27).unwrap();
        let variants = config.placements().unwrap();
        assert_eq!(variants.len(), 27);
        assert!(
            variants
                .iter()
                .filter(|p| p.whole.contains(&0))
                .all(|p| p.staged.is_empty())
        );
        let both = variants
            .iter()
            .find(|p| p.staged == [0] && p.literal == [0])
            .unwrap();
        let m = &config.for_candidate(both).models[0];
        assert!(!m.ane_blockwise && !m.ane_direct_input);
        assert!(config.models[0].ane_direct_input);
        config.drift_search.as_mut().unwrap().compare_staged = false;
        config.drift_search.as_mut().unwrap().compare_literal = false;
        config.drift_search.as_mut().unwrap().arrival_after_prefill = Some(0);
        assert_eq!(config.schedules(), [Schedule::DuringDecode(0)]);
        assert!(config.placements().is_ok());
        config.models[0].decode_steps = 0;
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().arrival_after_prefill = Some(3);
        assert!(config.placements().is_err());
        config.drift_search.as_mut().unwrap().arrival_after_prefill = None;
        config.drift_search.as_mut().unwrap().arrival_mix = Some(vec![Arrival {
            schedule: Schedule::DuringDecode(0),
            weight: std::num::NonZeroU32::MIN,
        }]);
        assert!(config.placements().is_err());
        let mix = config
            .drift_search
            .as_mut()
            .unwrap()
            .arrival_mix
            .as_mut()
            .unwrap();
        mix[0].schedule = Schedule::Offset {
            first: 3,
            delay_us: std::num::NonZeroU16::MIN,
        };
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("Offset")
        );
        config.drift_search.as_mut().unwrap().arrival_mix = None;
        config.models[0].max_decode_gap_ms = NonZeroU64::new(10);
        assert!(config.placements().is_err());
        config.models[0].max_decode_gap_ms = None;
        config.models[0].max_observed_decode_gap_ms = NonZeroU64::new(10);
        assert!(config.placements().is_err());
        config.models[0].max_observed_decode_gap_ms = None;
        assert_eq!(config.placements().unwrap().len(), 6);
        for bad in [vec![], vec![0, 0], vec![3]] {
            config.drift_search = search(bad, 2, 4);
            assert!(config.placements().is_err());
        }
    }

    #[test]
    fn arrival_mix_ranks_by_frequency_and_requires_every_latency_gate() -> anyhow::Result<()> {
        let mix: Vec<Arrival> = serde_json::from_value(json!([
            {"schedule":"Isolated","weight":8},
            {"schedule":"Concurrent","weight":1},
            {"schedule":{"DuringDecode":1},"weight":1}
        ]))?;
        validate_mix(&mix, None)?;
        assert!(validate_mix(&mix, Some(0)).is_err());
        assert!(validate_mix(&[], None).is_err());
        assert!(validate_mix(&[mix[0].clone(), mix[0].clone()], None).is_err());
        for schedule in [Schedule::Serial, Schedule::Staggered] {
            assert!(
                validate_mix(
                    &[Arrival {
                        schedule,
                        ..mix[0].clone()
                    }],
                    None
                )
                .is_err()
            );
        }
        assert!(
            serde_json::from_value::<Arrival>(json!({"schedule":"Concurrent","weight":0})).is_err()
        );
        let rank = |pass| {
            rank_schedules(
                Some(&mix),
                mix.iter().map(|a| a.schedule).collect(),
                &[200., 80., 120.],
                &[true, true, pass],
                5.,
            )
        };
        assert!(rank(false).is_none());
        let score = rank(true).unwrap();
        assert_eq!(score.total(), 185.);
        assert_eq!(
            score.schedules,
            [
                Schedule::Isolated,
                Schedule::Concurrent,
                Schedule::DuringDecode(1)
            ]
        );
        let report = score.report(json!({}), Some(&mix));
        assert_eq!(report["weighted_ms"], 180.);
        assert!(report.get("median_ms").is_none());
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn guard_limits_can_only_prune_irrecoverable_medians_or_peaks() -> anyhow::Result<()> {
        let mut m = model(1);
        m.guard_prompts =
            serde_json::from_value(json!([{"text":"other","max_first_token_ms":10}]))?;
        let mut samples = LatencySamples {
            first: vec![11., 12.],
            ..Default::default()
        };
        assert_eq!(samples.impossible(&m, Some(0), 4), None);
        assert_eq!(samples.impossible(&m, Some(0), 3), Some("first_token"));
        assert_eq!(samples.impossible(&m, None, 3), None);
        samples.first.push(10.);
        assert_eq!(samples.impossible(&m, Some(0), 4), None);
        m.max_observed_decode_gap_ms = NonZeroU64::new(5);
        samples.gaps.push(6.);
        assert_eq!(samples.impossible(&m, None, 10), Some("decode_gap"));
        m.max_observed_decode_gap_ms = None;
        m.min_observed_decode_tps = NonZeroU32::new(100);
        samples.decode.push(41.);
        assert_eq!(samples.impossible(&m, None, 10), Some("decode_rate"));
        m.min_observed_decode_tps = None;
        m.max_completion_ms = NonZeroU64::new(50);
        samples.completion = vec![60., 50., 60.];
        assert_eq!(samples.impossible(&m, None, 3), Some("completion"));
        check_rounds(Calibration::Guard { ceiling: Some(1.) }, 3)?;
        check_rounds(Calibration::Guard { ceiling: None }, 5)
    }

    #[test]
    fn measurement_replays_the_selected_prompt_and_route_for_every_round() -> anyhow::Result<()> {
        check_rounds(Calibration::Full, 5)?;
        check_rounds(Calibration::Bounded(f64::MAX), 5)?;
        // The synthetic completion cost already exceeds the ceiling.
        check_rounds(Calibration::Bounded(1.), 3)
    }

    fn check_rounds(calibration: Calibration<'_, '_>, rounds: usize) -> anyhow::Result<()> {
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 0,
            runs: NonZeroUsize::new(5).unwrap(),
            models: vec![model(1)],
            drift_search: None,
        };
        config.models[0].completion_cost = Some(serde_json::from_value(json!({
            "target_ms":0, "weight_percent":100
        }))?);
        let (_, ready) = mpsc::channel();
        let (start, receive) = mpsc::channel();
        let (events, results) = mpsc::channel();
        let worker = Worker {
            ready,
            start,
            results,
        };
        let handle = std::thread::spawn(move || {
            for _ in 0..=rounds {
                let case = receive.recv().unwrap().case;
                assert_eq!(case.extra, Some(0));
                assert!(case.force_whole);
                events.send(Ok(Event::Prefilled)).unwrap();
                events
                    .send(Ok(Event::Finished(Measure {
                        guard_alternate: None,
                        queue_ms: 0.,
                        prefill_ms: 1.,
                        handoff_ms: 0.,
                        decode_ms: 1.,
                        worst_gap_ms: 1.,
                        predicted: vec![42],
                    })))
                    .unwrap();
            }
        });
        let mut reference = vec![];
        let (score, setup) = measure(
            &config,
            &[worker],
            &vec![vec![]],
            &mut reference,
            PromptCase {
                extra: Some(0),
                force_whole: true,
            },
            SetupBasis::Standalone,
            calibration,
        )?;
        handle.join().unwrap();
        assert_eq!(reference, [vec![42]]);
        assert_eq!(score.is_some(), rounds == config.runs.get());
        assert_eq!(setup, SetupCharge::default());
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn guard_replay_alternates_the_primary_and_requires_timed_ane_work() -> anyhow::Result<()> {
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 0,
            runs: NonZeroUsize::new(2).unwrap(),
            models: vec![model(1)],
            drift_search: Some(serde_json::from_value(json!({
                "library":"test.dylib","eligible":[0],"max_sessions":1,"max_candidates":2,
                "arrival_mix":[{"schedule":"Isolated","weight":1}]
            }))?),
        };
        config.models[0].first_token_cost = Some(LatencyCost {
            target_ms: 0,
            weight_percent: std::num::NonZeroU32::new(100).unwrap(),
        });
        let (_, ready) = mpsc::channel();
        let (start, receive) = mpsc::channel();
        let (events, results) = mpsc::channel();
        let worker = Worker {
            ready,
            start,
            results,
        };
        let handle = std::thread::spawn(move || {
            for extra in [None, Some(0)] {
                // Reference and warmup, then AB and BA.
                for (index, primary) in [true, false, true, false, false, true]
                    .into_iter()
                    .enumerate()
                {
                    let request = receive.recv().unwrap();
                    assert_eq!(request.case.extra, extra);
                    assert_eq!(request.case.force_whole, primary);
                    assert_eq!(request.alternate, index == 1);
                    events.send(Ok(Event::Prefilled)).unwrap();
                    events
                        .send(Ok(Event::Finished(Measure {
                            guard_alternate: Some(!primary),
                            queue_ms: 0.,
                            prefill_ms: 1.,
                            handoff_ms: 0.,
                            decode_ms: 1.,
                            worst_gap_ms: 1.,
                            predicted: vec![42],
                        })))
                        .unwrap();
                }
            }
        });
        for extra in [None, Some(0)] {
            let pair = guard_prompts::compare(
                &config,
                std::slice::from_ref(&worker),
                &Counters::default(),
                extra,
                &mut vec![vec![42]],
            )?;
            assert!(pair.whole.is_some_and(|cost| cost >= 1.));
            assert!(pair.guard.is_none());
        }
        handle.join().unwrap();
        Ok(())
    }

    #[test]
    fn isolated_requests_start_their_clocks_after_previous_completion() -> anyhow::Result<()> {
        let (tx, rx) = mpsc::channel();
        let mut workers = vec![];
        for i in 0..2 {
            let (_, ready) = mpsc::channel();
            let (start, receive) = mpsc::channel();
            let (events, results) = mpsc::channel();
            workers.push(Worker {
                ready,
                start,
                results,
            });
            let tx = tx.clone();
            std::thread::spawn(move || {
                let arrival = receive.recv().unwrap().arrival;
                events.send(Ok(Event::Prefilled)).unwrap();
                tx.send((i, arrival, Instant::now())).unwrap();
                events
                    .send(Ok(Event::Finished(Measure {
                        guard_alternate: None,
                        queue_ms: 0.,
                        prefill_ms: 1.,
                        handoff_ms: 0.,
                        decode_ms: 1.,
                        worst_gap_ms: 1.,
                        predicted: vec![i],
                    })))
                    .unwrap();
            });
        }
        trial(&workers, Schedule::Isolated, "test", 0, &mut vec![])?;
        let (first, _, finish) = rx.recv()?;
        let (second, arrival, _) = rx.recv()?;
        assert_eq!((first, second), (0, 1));
        assert!(arrival >= finish);
        Ok(())
    }

    #[test]
    fn sustained_decode_charges_only_post_prefill_time_and_checks_every_schedule()
    -> anyhow::Result<()> {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes":0, "runs":3, "setup_us_per_region":0,
            "models":[model(1)]
        }))?;
        let m = &mut config.models[0];
        m.decode_steps = 5;
        m.min_decode_tps = NonZeroU32::new(200);
        m.decode_rate_cost = Some(serde_json::from_value(
            json!({"target_tps":400,"weight_percent":200}),
        )?);
        let mut samples = RoundSamples::default();
        let request = |decode_ms| Measure {
            guard_alternate: None,
            queue_ms: 10.,
            prefill_ms: 30.,
            handoff_ms: 5.,
            decode_ms,
            worst_gap_ms: 9.,
            predicted: vec![42; 6],
        };
        // Five gaps have a 12.5 ms soft budget. Paired costs are
        // 117, 125 and 100. The median duration meets 200 tok/s exactly.
        for (wall, duration) in [(82., 30.), (100., 25.), (100., 12.)] {
            samples.record(&config, wall, &[request(duration)])?;
        }
        assert_eq!(
            samples.summarize(&config, Schedule::Concurrent, "calibration", None),
            (117., true)
        );
        config.models[0].min_observed_decode_tps = NonZeroU32::new(170);
        assert_eq!(
            samples.summarize(&config, Schedule::Concurrent, "guard_trial", None),
            (117., false)
        );
        config.models[0].min_observed_decode_tps = None;
        config.models[0].min_decode_tps = NonZeroU32::new(201);
        assert!(
            !samples
                .summarize(&config, Schedule::Concurrent, "validation", None)
                .1
        );
        config.models[0].decode_steps = 0;
        assert!(config.placements().is_err());
        assert!(
            serde_json::from_value::<DecodeRateCost>(json!({"target_tps":0,"weight_percent":1}))
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn response_cost_prices_paired_observations_before_the_median() -> anyhow::Result<()> {
        let mut config = Config {
            cpu_cores: None,
            cpu_core_candidates: vec![],
            ane_weight_bytes: 100,
            ane_max_regions: None,
            setup_us_per_region: 0,
            runs: NonZeroUsize::new(3).unwrap(),
            models: vec![model(1), model(2)],
            drift_search: None,
        };
        let target = |target_ms, weight_percent| {
            serde_json::from_value::<LatencyCost>(
                json!({"target_ms": target_ms, "weight_percent": weight_percent}),
            )
        };
        assert!(target(10, 0).is_err());
        config.models[0].first_token_cost = Some(target(10, 50)?);
        config.models[1].decode_gap_cost = Some(target(4, 200)?);
        let request = |prefill_ms, worst_gap_ms| Measure {
            guard_alternate: None,
            queue_ms: 2.,
            prefill_ms,
            handoff_ms: 3.,
            decode_ms: 15.,
            worst_gap_ms,
            predicted: vec![],
        };
        let mut samples = RoundSamples::default();
        assert!(samples.record(&config, 80., &[]).is_err());
        // Costs are 94, 90, 100. Summing independent medians gives 90.
        for (wall, prefill, gap) in [(80., 25., 6.), (90., 5., 4.), (100., 4., 3.)] {
            samples.record(&config, wall, &[request(prefill, 10.), request(30., gap)])?;
        }
        assert_eq!(
            samples.summarize(&config, Schedule::Concurrent, "calibration", None),
            (94., true)
        );
        config.models[0].max_observed_first_token_ms = NonZeroU64::new(29);
        assert_eq!(
            samples.summarize(&config, Schedule::Concurrent, "guard_trial", None),
            (94., false)
        );
        config.models[1].decode_steps = 0;
        assert!(
            config
                .placements()
                .unwrap_err()
                .to_string()
                .contains("positive decode_steps")
        );
        Ok(())
    }

    #[test]
    fn completion_prices_each_arrival_and_checks_the_same_request_end_to_end() -> anyhow::Result<()>
    {
        let mut config: Config = serde_json::from_value(json!({
            "ane_weight_bytes":0, "runs":3, "setup_us_per_region":0,
            "models":[model(1), model(1)]
        }))?;
        config.models[0].completion_cost = Some(serde_json::from_value(json!({
            "target_ms":20,"weight_percent":50
        }))?);
        config.models[0].max_completion_ms = NonZeroU64::new(30);
        config.models[0].max_observed_completion_ms = NonZeroU64::new(40);
        let request = |prefill_ms, decode_ms| Measure {
            guard_alternate: None,
            queue_ms: 2.,
            prefill_ms,
            handoff_ms: 3.,
            decode_ms,
            worst_gap_ms: decode_ms,
            predicted: vec![],
        };
        let mut samples = RoundSamples::default();
        // Completion times 40, 30, 20. Median prefill + median decode + 5 is 25.
        // Only request zero is priced. Paired round costs are 90, 105, 95.
        for (wall, prefill, decode) in [(80., 25., 10.), (100., 5., 20.), (95., 10., 5.)] {
            samples.record(
                &config,
                wall,
                &[request(prefill, decode), request(50., 20.)],
            )?;
        }
        let mut check =
            |config: &Config| samples.summarize(config, Schedule::Concurrent, "test", None);
        assert_eq!(check(&config), (95., true));
        config.models[0].max_completion_ms = NonZeroU64::new(29);
        assert_eq!(check(&config), (95., false));
        config.models[0].max_completion_ms = None;
        config.models[0].max_observed_completion_ms = NonZeroU64::new(39);
        assert_eq!(check(&config), (95., false));
        config.models[0].decode_steps = 0;
        config.placements()?;
        assert_eq!(request(9., 0.).completion_ms(), 14.);
        Ok(())
    }

    #[test]
    fn prompt_limits_preserve_strings_and_reject_invalid_budgets() -> anyhow::Result<()> {
        let mut doc = serde_json::to_value(model(1))?;
        assert_eq!(doc["prompt"], "test");
        for invalid in [
            json!({"text":"x","max_first_token_ms":0}),
            json!({"text":"x","max_first_tokens_ms":1}),
            json!({"max_completion_ms":10}),
        ] {
            doc["prompt"] = invalid;
            assert!(serde_json::from_value::<Model>(doc.clone()).is_err());
        }
        doc["prompt"] =
            json!({"text":"base","max_first_token_ms":55,"max_observed_completion_ms":80});
        let parsed: Model = serde_json::from_value(doc)?;
        assert_eq!(parsed.prompt.text(), "base");
        let [first, _, _, completion] = parsed.latency_bounds(None);
        assert_eq!(first.median, Some(55.));
        assert_eq!(completion.peak, Some(80.));
        Ok(())
    }

    #[cfg(feature = "ane")]
    #[test]
    fn prompt_limits_follow_the_measured_request_in_calibration_and_replay() -> anyhow::Result<()> {
        let mut m = model(1);
        m.max_first_token_ms = NonZeroU64::new(100);
        m.prompt = serde_json::from_value(json!({"text":"short","max_first_token_ms":55}))?;
        m.guard_prompts = serde_json::from_value(json!([
            {"text":"long","max_first_token_ms":150,"max_completion_ms":75},
            "plain",
            {"text":"peak","max_observed_first_token_ms":69},
            {"text":"completion","max_observed_completion_ms":84},
            {"text":"median","max_completion_ms":74}
        ]))?;
        let mut samples = LatencySamples::default();
        for prefill_ms in [55., 54., 65.] {
            samples.record(&Measure {
                guard_alternate: None,
                queue_ms: 2.,
                prefill_ms,
                handoff_ms: 3.,
                decode_ms: 15.,
                worst_gap_ms: 4.,
                predicted: vec![],
            });
        }
        assert_eq!(m.latency_bounds(Some(0))[0].median, Some(100.));
        for phase in ["calibration", "guard_trial", "guard_whole"] {
            let mut meets = |extra| samples.meets(&m, 0, Schedule::Concurrent, phase, extra);
            assert!(!meets(None));
            assert!(meets(Some(0)));
            assert!(meets(Some(1)));
            assert!(!meets(Some(2)));
            assert!(!meets(Some(3)));
            assert!(!meets(Some(4)));
        }
        // Peers always replay their base request during a guard comparison.
        m.guard_prompts.clear();
        assert!(!samples.meets(&m, 1, Schedule::Concurrent, "guard_trial", Some(0)));
        Ok(())
    }

    #[test]
    fn peak_first_token_is_independent_of_the_median_and_decode_steps() {
        let mut m = model(1);
        m.decode_steps = 0;
        let mut samples = LatencySamples::default();
        for prefill_ms in [12., 25., 11.] {
            samples.record(&Measure {
                guard_alternate: None,
                queue_ms: 2.,
                prefill_ms,
                handoff_ms: 3.,
                decode_ms: 0.,
                worst_gap_ms: 0.,
                predicted: vec![1],
            });
        }
        let mut meets = |m: &Model| samples.meets(m, 0, Schedule::Concurrent, "test", None);
        m.max_first_token_ms = NonZeroU64::new(17);
        assert!(meets(&m));
        m.max_observed_first_token_ms = NonZeroU64::new(29);
        assert!(!meets(&m));
        m.max_first_token_ms = None;
        assert!(!meets(&m));
        m.max_observed_first_token_ms = NonZeroU64::new(30);
        assert!(meets(&m));
    }

    #[test]
    fn first_token_counts_queue_and_handoff_and_gap_uses_median_of_maxima() {
        let mut model = model(1);
        let mut samples = LatencySamples::default();
        for worst_gap_ms in [9., 20., 3., 7.] {
            samples.record(&Measure {
                guard_alternate: None,
                queue_ms: 2.,
                prefill_ms: 12.,
                handoff_ms: 3.,
                decode_ms: 50.,
                worst_gap_ms,
                predicted: vec![],
            });
        }
        model.max_first_token_ms = NonZeroU64::new(17);
        model.max_decode_gap_ms = NonZeroU64::new(8);
        let meets = |samples: &mut LatencySamples, m: &Model| {
            samples.meets(m, 0, Schedule::Concurrent, "test", None)
        };
        assert!(meets(&mut samples, &model));
        model.max_observed_decode_gap_ms = NonZeroU64::new(19);
        assert!(!meets(&mut samples, &model));
        model.max_observed_decode_gap_ms = NonZeroU64::new(20);
        assert!(meets(&mut samples, &model));
        model.max_first_token_ms = NonZeroU64::new(16);
        assert!(!meets(&mut samples, &model));
        model.max_first_token_ms = None;
        model.max_decode_gap_ms = NonZeroU64::new(7);
        assert!(!meets(&mut samples, &model));
    }

    #[test]
    fn replay_releases_followers_after_prefill_and_keeps_model_order() -> anyhow::Result<()> {
        check_release(Schedule::DuringDecode(1))
    }

    #[test]
    fn immediate_guard_samples_only_in_flight_peer_decode() {
        let active = Arc::new(AtomicUsize::new(0));
        let guard = Replay::Guard(active.clone());
        let peer = Replay::DecodePeer(active);
        assert!(peer.forward(0, || guard.primary_prefill(false)));
        let result = peer.forward(1, || {
            assert!(!guard.primary_prefill(false));
            peer.forward(2, || assert!(!guard.primary_prefill(false)));
            assert!(!guard.primary_prefill(false));
            Err::<(), _>("failed forward")
        });
        assert!(result.is_err());
        assert!(guard.primary_prefill(false));
        assert!(!guard.primary_prefill(true));
    }

    #[test]
    fn offset_releases_peers_before_prefill_without_forcing_the_alternate() -> anyhow::Result<()> {
        let offset = |delay| json!({"Offset":{"first":1,"delay_us":delay}});
        assert!(serde_json::from_value::<Schedule>(offset(0)).is_err());
        check_release(serde_json::from_value(offset(500))?)
    }

    fn check_release(schedule: Schedule) -> anyhow::Result<()> {
        let mut workers = vec![];
        let mut channels = vec![];
        for _ in 0..3 {
            let (_, ready) = mpsc::channel();
            let (start, rx) = mpsc::channel();
            let (tx, results) = mpsc::channel();
            workers.push(Worker {
                ready,
                start,
                results,
            });
            channels.push((rx, tx));
        }
        let handle = std::thread::spawn(move || {
            let mut reference = vec![];
            trial(&workers, schedule, "test", 0, &mut reference)?;
            Ok::<_, anyhow::Error>(reference)
        });
        let receive = |i: usize| {
            channels[i]
                .0
                .recv_timeout(std::time::Duration::from_secs(5))
        };
        let start = receive(1)?;
        assert!(!start.alternate);
        let after_prefill = matches!(schedule, Schedule::DuringDecode(_));
        let earliest = if let Schedule::Offset { delay_us, .. } = schedule {
            start.arrival + std::time::Duration::from_micros(u64::from(delay_us.get()))
        } else {
            assert!(matches!(
                channels[0].0.try_recv(),
                Err(mpsc::TryRecvError::Empty)
            ));
            let release = Instant::now();
            channels[1].1.send(Ok(Event::Prefilled))?;
            release
        };
        let arrival = receive(0)?;
        assert!(arrival.arrival >= earliest);
        assert_eq!(arrival.alternate, after_prefill);
        let other = receive(2)?;
        assert_eq!(other.alternate, after_prefill);
        assert_eq!(arrival.arrival, other.arrival);
        for i in [2, 0, 1] {
            if i != 1 || !after_prefill {
                channels[i].1.send(Ok(Event::Prefilled))?;
            }
            channels[i].1.send(Ok(Event::Finished(Measure {
                guard_alternate: None,
                queue_ms: 0.,
                prefill_ms: 2.,
                handoff_ms: 0.,
                decode_ms: 1.,
                worst_gap_ms: 1.,
                predicted: vec![i as u32],
            })))?;
        }
        assert_eq!(handle.join().unwrap()?, [vec![0], vec![1], vec![2]]);
        Ok(())
    }

    #[test]
    fn divergence_reports_first_changed_token_after_matching_prefix() {
        let (_, ready) = mpsc::channel();
        let (start, _rx) = mpsc::channel();
        let (tx, results) = mpsc::channel();
        tx.send(Ok(Event::Prefilled)).unwrap();
        tx.send(Ok(Event::Finished(Measure {
            guard_alternate: None,
            queue_ms: 0.,
            prefill_ms: 1.,
            handoff_ms: 0.,
            decode_ms: 2.,
            worst_gap_ms: 1.,
            predicted: vec![5, 7, 8],
        })))
        .unwrap();
        let mut reference = vec![vec![5, 6, 7]];
        let result = trial(
            &[Worker {
                ready,
                start,
                results,
            }],
            Schedule::Concurrent,
            "test",
            2,
            &mut reference,
        );
        let error = result.err().unwrap();
        let mismatch = error.downcast_ref::<PredictionMismatch>().unwrap();
        assert_eq!((mismatch.model, mismatch.step, mismatch.round), (0, 1, 2));
        assert_eq!(reference, [vec![5, 6, 7]]);
    }

    #[test]
    fn worker_failure_propagates_before_any_decode_event() {
        let (ready_tx, ready) = mpsc::channel();
        let (start, rx) = mpsc::channel();
        let (tx, results) = mpsc::channel();
        let worker = Worker {
            ready,
            start,
            results,
        };
        tx.send(Err(anyhow::anyhow!("prefill failed"))).unwrap();
        assert_eq!(
            worker.prefilled().unwrap_err().to_string(),
            "prefill failed"
        );
        drop((ready_tx, rx));
    }
}
