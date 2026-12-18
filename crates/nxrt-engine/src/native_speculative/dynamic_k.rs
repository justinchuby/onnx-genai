//! Adaptive dynamic draft-width (`k`) controller for native speculative decoding.
//!
//! Adjusts the per-step proposal width `k` in `[0..=max_k]` from live target
//! acceptance feedback:
//! - Full acceptance (`accepted == proposed`) immediately expands `k` up to
//!   `max_k` (maximizing throughput on deterministic / repetitive stretches such
//!   as recitation, math derivation, or code editing).
//! - Low or zero acceptance shrinks `k` down to `1` to minimize MoE expert
//!   scatter in `S = 1 + k` verify batches.
//! - Sustained zero acceptance at `k == 1` triggers a brief plain-decode
//!   cooldown (`k = 0`) so high-entropy chat approaches full plain `S = 1`
//!   device-sampled throughput before re-probing at `k = 1`.
//!
//! Set `ONNX_GENAI_SPEC_DYNAMIC_K=0` to pin fixed `k = max_k` for deterministic
//! ablation benchmarks.

#[derive(Clone, Debug)]
pub(crate) struct DynamicDraftWidth {
    enabled: bool,
    allow_cooldown: bool,
    max_k: usize,
    /// Sorted, deduplicated discrete draft widths (`[1, min(3, max_k), max_k]`)
    /// matching the exact pre-warmed verify shapes (`S = 1 + k`) so adaptive
    /// transitions never trigger mid-decode Metal/plugin shader recompilation.
    rungs: Vec<usize>,
    rung_idx: usize,
    ema_accept_rate: f32,
    zero_streak: u32,
    cooldown_steps: u32,
}

impl DynamicDraftWidth {
    /// Discrete adaptive draft-width ladder for `max_k`: `[1, min(3, max_k), max_k]`
    /// sorted and deduplicated. Both runtime transitions and startup warmup derive
    /// their verify widths from this single source of truth.
    fn rungs(max_k: usize) -> Vec<usize> {
        let max_k = max_k.max(1);
        let mut rungs = Vec::with_capacity(3);
        for candidate in [1usize, max_k.min(3), max_k] {
            if !rungs.contains(&candidate) {
                rungs.push(candidate);
            }
        }
        rungs.sort_unstable();
        rungs
    }

    pub(crate) fn new(max_k: usize, allow_cooldown: bool) -> Self {
        Self::with_enabled(max_k, Self::env_enabled(), allow_cooldown)
    }

    pub(crate) fn with_enabled(max_k: usize, enabled: bool, allow_cooldown: bool) -> Self {
        let max_k = max_k.max(1);
        let rungs = Self::rungs(max_k);
        let initial_k = if enabled { max_k.min(3) } else { max_k };
        let rung_idx = rungs
            .iter()
            .position(|&k| k == initial_k)
            .unwrap_or(rungs.len() - 1);
        Self {
            enabled,
            allow_cooldown,
            max_k,
            rungs,
            rung_idx,
            ema_accept_rate: 0.65,
            zero_streak: 0,
            cooldown_steps: 0,
        }
    }

    pub(crate) fn env_enabled() -> bool {
        std::env::var_os("ONNX_GENAI_SPEC_DYNAMIC_K")
            .as_deref()
            .is_none_or(|v| v != "0" && v != "false")
    }

    /// Return the draft width `k` to propose on the upcoming step (`0` means
    /// skip drafting during a low-acceptance cooldown or when no pre-warmed
    /// rung fits `hard_cap`, running a plain `S=1` step while keeping sidecar
    /// state synchronized).
    pub(crate) fn next_k(&mut self, hard_cap: usize) -> usize {
        if hard_cap == 0 {
            return 0;
        }
        if !self.enabled {
            return if hard_cap >= self.max_k {
                self.max_k
            } else {
                1
            };
        }
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
            return 0;
        }
        let target = self.rungs[self.rung_idx].min(self.max_k);
        // Select the largest pre-warmed rung `<= min(target, hard_cap)` so
        // shrinking remaining token budget near `max_new_tokens` never selects
        // an off-rung cold verify width on plugin/Metal backends.
        let limit = target.min(hard_cap);
        self.rungs
            .iter()
            .rev()
            .copied()
            .find(|&r| r <= limit)
            .unwrap_or(0)
    }

    /// Record the outcome of a speculative verification pass (`0 <= accepted <= proposed`).
    pub(crate) fn observe(&mut self, proposed: usize, accepted: usize) {
        if !self.enabled || proposed == 0 {
            return;
        }
        let accepted = accepted.min(proposed);
        let rate = accepted as f32 / proposed as f32;
        self.ema_accept_rate = 0.7 * self.ema_accept_rate + 0.3 * rate;

        if accepted == proposed {
            self.zero_streak = 0;
            self.cooldown_steps = 0;
            if self.rung_idx + 1 < self.rungs.len() {
                self.rung_idx += 1;
            }
        } else if accepted == 0 {
            self.zero_streak = self.zero_streak.saturating_add(1);
            if self.rung_idx > 0 {
                self.rung_idx -= 1;
            } else if self.allow_cooldown && self.zero_streak >= 3 {
                self.cooldown_steps = 2;
                self.zero_streak = 0;
            }
        } else {
            self.zero_streak = 0;
            if self.ema_accept_rate < 0.35 && self.rung_idx > 0 {
                self.rung_idx -= 1;
            } else if self.ema_accept_rate > 0.75 && self.rung_idx + 1 < self.rungs.len() {
                self.rung_idx += 1;
            }
        }
    }

    /// Verify batch widths (`S = 1 + k`) that startup warmup should pre-compile
    /// for `max_k`: derived directly from `Self::rungs(max_k)` when dynamic-`k`
    /// is enabled (or `[2, 1 + max_k]` when pinned, covering both full width
    /// and the `k=1` tail-budget fallback), clamped to `max_verify_rows`.
    pub(crate) fn warmup_verify_widths(max_k: usize, max_verify_rows: usize) -> Vec<usize> {
        let max_k = max_k.max(1);
        let max_verify_rows = max_verify_rows.max(2);
        let enabled = Self::env_enabled();
        let candidates: Vec<usize> = if enabled {
            Self::rungs(max_k).into_iter().map(|k| 1 + k).collect()
        } else {
            vec![2, 1 + max_k]
        };
        let mut widths = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let clamped = candidate.min(max_verify_rows);
            if clamped >= 2 && !widths.contains(&clamped) {
                widths.push(clamped);
            }
        }
        widths
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_on_full_accept_and_shrinks_with_cooldown_on_zero_streak() {
        let mut ctl = DynamicDraftWidth::with_enabled(7, true, true);
        // Discrete rungs for max_k=7: [1, 3, 7], starting at 3.
        assert_eq!(ctl.next_k(7), 3);

        // Full accept climbs one pre-warmed rung to 7 and stays capped.
        ctl.observe(3, 3);
        assert_eq!(ctl.next_k(7), 7);
        ctl.observe(7, 7);
        assert_eq!(ctl.next_k(7), 7);
        // Remaining budget below rung 7 snaps down to warmed rung 3 (not cold 5/6).
        assert_eq!(ctl.next_k(5), 3);
        assert_eq!(ctl.next_k(2), 1);

        // Zero accepts step down along the discrete ladder 7 -> 3 -> 1, then cooldown.
        ctl.observe(7, 0);
        assert_eq!(ctl.next_k(7), 3);
        ctl.observe(3, 0);
        assert_eq!(ctl.next_k(7), 1);
        // zero_streak is 2 at k=1; one more zero reaches 3 and enters 2-step cooldown.
        ctl.observe(1, 0);
        assert_eq!(ctl.next_k(7), 0);
        assert_eq!(ctl.next_k(7), 0);
        // After cooldown expires, re-probes at k=1.
        assert_eq!(ctl.next_k(7), 1);
        // Accepting the probe immediately climbs back to the next pre-warmed rung (3).
        ctl.observe(1, 1);
        assert_eq!(ctl.next_k(7), 3);
    }

    #[test]
    fn every_emitted_k_matches_prewarmed_verify_widths() {
        for max_k in 1..=12 {
            let expected_widths: Vec<usize> = DynamicDraftWidth::rungs(max_k)
                .into_iter()
                .map(|k| 1 + k)
                .collect();
            let mut ctl = DynamicDraftWidth::with_enabled(max_k, true, true);
            for hard_cap in [max_k, max_k.saturating_sub(1), 2, 1] {
                for &(num, den) in &[(1, 1), (1, 1), (0, 1), (0, 1), (0, 1), (1, 1), (1, 2)] {
                    let k = ctl.next_k(hard_cap);
                    if k > 0 {
                        assert!(k <= hard_cap);
                        assert!(
                            expected_widths.contains(&(1 + k)),
                            "max_k={max_k} hard_cap={hard_cap} emitted unwarmed verify width {} not in {expected_widths:?}",
                            1 + k
                        );
                        ctl.observe(k, (k * num) / den);
                    }
                }
            }
        }
    }

    #[test]
    fn disabled_mode_pins_fixed_max_k() {
        let mut ctl = DynamicDraftWidth::with_enabled(4, false, true);
        assert_eq!(ctl.next_k(4), 4);
        ctl.observe(4, 0);
        ctl.observe(4, 0);
        ctl.observe(4, 0);
        assert_eq!(ctl.next_k(4), 4);
        // Tail budget below pinned max_k falls back to warmed k=1 (never cold k=2).
        assert_eq!(ctl.next_k(2), 1);
        assert_eq!(ctl.next_k(0), 0);
    }
}
