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
    current_k: usize,
    ema_accept_rate: f32,
    zero_streak: u32,
    cooldown_steps: u32,
}

impl DynamicDraftWidth {
    pub(crate) fn new(max_k: usize, allow_cooldown: bool) -> Self {
        let max_k = max_k.max(1);
        let enabled = Self::env_enabled();
        let initial_k = if enabled { max_k.min(3) } else { max_k };
        Self {
            enabled,
            allow_cooldown,
            max_k,
            current_k: initial_k,
            ema_accept_rate: 0.65,
            zero_streak: 0,
            cooldown_steps: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_enabled(max_k: usize, enabled: bool, allow_cooldown: bool) -> Self {
        let max_k = max_k.max(1);
        Self {
            enabled,
            allow_cooldown,
            max_k,
            current_k: if enabled { max_k.min(3) } else { max_k },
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
    /// skip drafting during a low-acceptance cooldown and run a plain `S=1`
    /// step while keeping sidecar state synchronized).
    pub(crate) fn next_k(&mut self, hard_cap: usize) -> usize {
        if hard_cap == 0 {
            return 0;
        }
        if !self.enabled {
            return self.max_k.min(hard_cap);
        }
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
            return 0;
        }
        self.current_k.min(self.max_k).min(hard_cap)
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
            self.current_k = (self.current_k + 1).min(self.max_k);
        } else if accepted == 0 {
            self.zero_streak = self.zero_streak.saturating_add(1);
            if self.current_k > 1 {
                self.current_k -= 1;
            } else if self.allow_cooldown && self.zero_streak >= 3 {
                self.cooldown_steps = 2;
                self.zero_streak = 0;
            }
        } else {
            self.zero_streak = 0;
            if self.ema_accept_rate < 0.35 && self.current_k > 1 {
                self.current_k -= 1;
            } else if self.ema_accept_rate > 0.75 && self.current_k < self.max_k {
                self.current_k += 1;
            }
        }
    }

    /// Verify batch widths (`S = 1 + k`) that startup warmup should pre-compile
    /// for `max_k`: always includes the initial adaptive width (`1 + initial_k`),
    /// `S = 2` (`k = 1` shrink floor), and `1 + max_k` (full expansion ceiling),
    /// deduplicated and clamped to `max_verify_rows`.
    pub(crate) fn warmup_verify_widths(max_k: usize, max_verify_rows: usize) -> Vec<usize> {
        let max_k = max_k.max(1);
        let max_verify_rows = max_verify_rows.max(2);
        let enabled = Self::env_enabled();
        let initial_k = if enabled { max_k.min(3) } else { max_k };
        let mut widths = Vec::with_capacity(3);
        for candidate in [1 + initial_k, 2, 1 + max_k] {
            let clamped = candidate.min(max_verify_rows);
            if clamped >= 2 && !widths.contains(&clamped) {
                widths.push(clamped);
            }
        }
        widths
    }

    #[cfg(test)]
    pub(crate) fn current_k(&self) -> usize {
        self.current_k
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expands_on_full_accept_and_shrinks_with_cooldown_on_zero_streak() {
        let mut ctl = DynamicDraftWidth::with_enabled(5, true, true);
        assert_eq!(ctl.next_k(5), 3);

        // Full accept climbs rapidly toward max_k.
        ctl.observe(3, 3);
        assert_eq!(ctl.next_k(5), 4);
        ctl.observe(4, 4);
        assert_eq!(ctl.next_k(5), 5);
        ctl.observe(5, 5);
        assert_eq!(ctl.next_k(5), 5);

        // Zero accepts shrink k down to 1, then enter a 2-step cooldown.
        for expected in [4, 3, 2, 1] {
            ctl.observe(ctl.current_k(), 0);
            assert_eq!(ctl.next_k(5), expected);
        }
        // Now at k=1 with zero_streak=4 (>= 3), next zero enters cooldown.
        ctl.observe(1, 0);
        assert_eq!(ctl.next_k(5), 0);
        assert_eq!(ctl.next_k(5), 0);
        // After cooldown expires, re-probes at k=1.
        assert_eq!(ctl.next_k(5), 1);
        // Accepting the probe immediately starts climbing again.
        ctl.observe(1, 1);
        assert_eq!(ctl.next_k(5), 2);
    }

    #[test]
    fn disabled_mode_pins_fixed_max_k() {
        let mut ctl = DynamicDraftWidth::with_enabled(4, false, true);
        assert_eq!(ctl.next_k(4), 4);
        ctl.observe(4, 0);
        ctl.observe(4, 0);
        ctl.observe(4, 0);
        assert_eq!(ctl.next_k(4), 4);
        assert_eq!(ctl.next_k(2), 2);
    }
}
