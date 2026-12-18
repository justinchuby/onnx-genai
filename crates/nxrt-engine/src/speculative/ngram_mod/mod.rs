//! Funded modulo-table proposer adapted from llama.cpp common/ngram-mod.cpp
//! and common/speculative.cpp at 918fe468dbaae80bcdaf975c1b368023f2578ead.
//! The upstream MIT notice is retained in ngram_map/LICENSE.llama.cpp.
use crate::{
    NgramModConfig, ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, TokenId,
};
use anyhow::Context as _;

pub(crate) mod checkpoint;
#[cfg(feature = "native-backend")]
pub(crate) mod proposer;

const TABLE_ENTRIES: usize = NgramModConfig::TABLE_ENTRIES;
const EMPTY: i32 = -1;

pub(crate) struct ModProposal {
    backing: ProcessorArray<TokenId>,
    start: usize,
    length: usize,
}
impl ModProposal {
    pub(crate) fn tokens(&self) -> &[TokenId] {
        &self.backing.as_slice()[self.start..self.start + self.length]
    }
}

/// Mutable transaction state. A copy must fund the full old-plus-new peak;
/// there is intentionally no infallible Clone implementation.
pub(crate) struct NgramMod {
    config: NgramModConfig,
    entries: ProcessorArray<i32>,
    scope: ProcessorAllocationScope,
    used: usize,
    last_inserted: usize,
    last_draft: usize,
    low_acceptance: u8,
}
impl NgramMod {
    pub(crate) fn new(
        config: NgramModConfig,
        scope: ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let mut entries = scope.allocate(TABLE_ENTRIES, ProcessorAllocationRole::History)
            .context("admit the 16 MiB ngram-mod table before allocation; increase the Host budget or disable ngram-mod")?;
        entries.as_mut_slice().fill(EMPTY);
        Ok(Self {
            config,
            entries,
            scope,
            used: 0,
            last_inserted: 0,
            last_draft: 0,
            low_acceptance: 0,
        })
    }
    pub(crate) fn try_clone(&self) -> anyhow::Result<Self> {
        Ok(Self {
            config: self.config,
            entries: self.entries.try_clone().context(
                "admit a provisional ngram-mod transaction while its committed table remains live",
            )?,
            scope: self.scope.clone(),
            used: self.used,
            last_inserted: self.last_inserted,
            last_draft: self.last_draft,
            low_acceptance: self.low_acceptance,
        })
    }
    fn validate(tokens: &[TokenId]) -> anyhow::Result<()> {
        if let Some(token) = tokens.iter().find(|&&token| token > i32::MAX as u32) {
            anyhow::bail!(
                "ngram-mod token {token} exceeds the signed upstream token domain; use a vocabulary with token IDs at most {}",
                i32::MAX
            );
        }
        Ok(())
    }
    fn index(tokens: &[TokenId]) -> usize {
        // The table is a power of two smaller than 32 bits, so the low bits
        // agree with upstream size_t arithmetic on both 32- and 64-bit hosts.
        (tokens.iter().fold(0u64, |hash, &token| {
            hash.wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(u64::from(token))
        }) % TABLE_ENTRIES as u64) as usize
    }
    fn add(&mut self, window: &[TokenId]) {
        let n = self.config.key_width().get();
        let slot = Self::index(&window[..n]);
        if self.entries.as_slice()[slot] == EMPTY {
            self.used += 1;
        }
        // Collisions overwrite: upstream intentionally does not retain keys.
        self.entries.as_mut_slice()[slot] = window[n] as i32;
    }
    fn reset_table(&mut self) {
        self.entries.as_mut_slice().fill(EMPTY);
        self.used = 0;
    }
    pub(crate) fn begin(&mut self, prompt: &[TokenId]) -> anyhow::Result<()> {
        Self::validate(prompt)?;
        self.last_inserted = 0;
        self.last_draft = 0;
        let n = self.config.key_width().get();
        if prompt.len() < n {
            return Ok(());
        }
        for window in prompt.windows(n + 1) {
            self.add(window);
        }
        self.last_inserted = prompt.len() - n;
        // Upstream clears after inserting, rather than before inserting.
        if self.used > TABLE_ENTRIES / 4 {
            self.reset_table();
        }
        Ok(())
    }
    pub(crate) fn draft(
        &mut self,
        history: &[TokenId],
        last: TokenId,
    ) -> anyhow::Result<ModProposal> {
        Self::validate(history)?;
        Self::validate(&[last])?;
        let n = self.config.key_width().get();
        let eligible = history.len() >= n;
        let capacity = if eligible {
            n + self.config.maximum_draft().get()
        } else {
            0
        };
        // Admission precedes every mutation, including resetting feedback.
        let mut backing = self
            .scope
            .allocate(capacity, ProcessorAllocationRole::Scratch)
            .context("admit ngram-mod query and draft scratch before updating proposer state")?;
        self.last_draft = 0;
        if !eligible {
            return Ok(ModProposal {
                backing,
                start: 0,
                length: 0,
            });
        }
        if self
            .last_inserted
            .checked_add(32)
            .is_some_and(|end| end < history.len())
        {
            for window in history[self.last_inserted..].windows(n + 1) {
                self.add(window);
            }
            self.last_inserted = history.len() - n;
        }
        let values = backing.as_mut_slice();
        values[..n - 1].copy_from_slice(&history[history.len() - n + 1..]);
        values[n - 1] = last;
        let mut length = 0;
        for i in 0..self.config.maximum_draft().get() {
            let token = self.entries.as_slice()[Self::index(&values[i..i + n])];
            if token == EMPTY {
                if i < self.config.minimum_draft().get() {
                    length = 0;
                }
                break;
            }
            values[n + i] = token as TokenId;
            length += 1;
        }
        self.last_draft = length;
        Ok(ModProposal {
            backing,
            start: n,
            length,
        })
    }
    pub(crate) fn accept(&mut self, accepted: u16, other_strategy: bool) {
        if other_strategy || self.last_draft == 0 {
            return;
        }
        if usize::from(accepted) * 4 < self.last_draft {
            self.low_acceptance += 1;
            if self.low_acceptance >= 5 {
                self.reset_table();
                self.low_acceptance = 0;
                self.last_inserted = 0;
            }
        } else {
            self.low_acceptance = 0;
        }
    }
}

#[cfg(test)]
fn test_config(key: u16, minimum: u16, maximum: u16) -> anyhow::Result<NgramModConfig> {
    Ok(NgramModConfig::new(
        crate::NgramModMatchWidth::new(key)?,
        crate::NgramModMinimumDraft::new(minimum)?,
        crate::NgramModMaximumDraft::new(maximum)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    const TABLE_BYTES: usize = TABLE_ENTRIES * size_of::<i32>();

    fn config(minimum: u16, maximum: u16) -> anyhow::Result<NgramModConfig> {
        super::test_config(1, minimum, maximum)
    }

    #[test]
    fn modulo_collision_overwrites_without_exact_key_matching() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone((TABLE_BYTES + 64) as u64);
        let mut state = NgramMod::new(config(0, 4)?, scope)?;
        state.begin(&[1, 9, TABLE_ENTRIES as u32 + 1, 8])?;
        assert_eq!(state.draft(&[1], 1)?.tokens(), &[8]);
        // A hit followed by a miss before the configured minimum discards
        // the entire proposal, rather than retaining a short prefix.
        state.config = config(2, 4)?;
        assert!(state.draft(&[1], 1)?.tokens().is_empty());
        Ok(())
    }

    #[test]
    fn table_clone_and_scratch_admission_preserve_committed_owner() -> anyhow::Result<()> {
        let budget = TABLE_BYTES + 20;
        let scope = ProcessorAllocationScope::standalone(budget as u64);
        let mut state = NgramMod::new(config(0, 4)?, scope.clone())?;
        state.begin(&[1, 2, 1, 2, 1])?;
        assert!(state.try_clone().is_err());
        let pressure = scope.allocate::<u8>(20, ProcessorAllocationRole::Scratch)?;
        assert!(state.draft(&[1], 1).is_err());
        drop(pressure);
        let proposal = state.draft(&[1], 1)?;
        assert_eq!(proposal.tokens(), &[2, 1, 2, 1]);
        assert!(
            scope
                .allocate::<u8>(1, ProcessorAllocationRole::Scratch)
                .is_err()
        );
        drop(proposal);
        drop(state);
        drop(scope.allocate::<u8>(budget, ProcessorAllocationRole::Scratch)?);
        Ok(())
    }

    #[test]
    fn begin_preserves_low_acceptance_and_other_strategy_does_not_reset() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone((TABLE_BYTES + 64) as u64);
        let mut state = NgramMod::new(config(0, 4)?, scope)?;
        for round in 0..5 {
            state.begin(&[1, 2, 1, 2, 1])?;
            assert_eq!(state.draft(&[1], 1)?.tokens(), &[2, 1, 2, 1]);
            state.accept(0, true);
            assert_eq!(state.low_acceptance, round);
            state.accept(0, false);
        }
        assert_eq!(state.used, 0);
        assert_eq!(state.low_acceptance, 0);
        assert_eq!(state.last_inserted, 0);
        Ok(())
    }

    #[test]
    fn incremental_insertion_uses_strict_thirty_two_token_boundary() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone((TABLE_BYTES + 64) as u64);
        let mut state = NgramMod::new(config(0, 1)?, scope)?;
        state.begin(&[1, 2])?;
        let mut history = vec![3; 33];
        history[31] = 4;
        history[32] = 5;
        assert!(state.draft(&history, 4)?.tokens().is_empty());
        assert_eq!(state.last_inserted, 1);
        history.push(6);
        assert_eq!(state.draft(&history, 4)?.tokens(), &[5]);
        assert_eq!(state.last_inserted, 33);
        Ok(())
    }

    #[test]
    fn invalid_signed_token_domain_refuses_before_changing_state() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone((TABLE_BYTES + 64) as u64);
        let mut state = NgramMod::new(config(0, 4)?, scope)?;
        state.begin(&[1, 2, 1, 2, 1])?;
        assert_eq!(state.draft(&[1], 1)?.tokens(), &[2, 1, 2, 1]);
        let before = (
            state.used,
            state.last_inserted,
            state.last_draft,
            state.low_acceptance,
        );
        let error = state.begin(&[u32::MAX]).unwrap_err().to_string();
        assert!(
            error.contains("4294967295") && error.contains("2147483647"),
            "{error}"
        );
        assert!(state.draft(&[1], u32::MAX).is_err());
        assert_eq!(
            (
                state.used,
                state.last_inserted,
                state.last_draft,
                state.low_acceptance
            ),
            before
        );
        assert_eq!(state.draft(&[1], 1)?.tokens(), &[2, 1, 2, 1]);
        Ok(())
    }

    #[test]
    fn modulo_state_matches_actual_upstream_cpp_transitions() -> anyhow::Result<()> {
        use serde_json::{Value, json};
        let corpus: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/llama-ngram-mod-oracle.json"
        )))?;
        assert_eq!(
            corpus["upstream_commit"],
            "918fe468dbaae80bcdaf975c1b368023f2578ead"
        );
        fn input(value: &Value) -> Vec<TokenId> {
            if let Some(values) = value.as_array() {
                values
                    .iter()
                    .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                    .collect()
            } else {
                let start = u32::try_from(value["range"][0].as_u64().unwrap()).unwrap();
                let count = u32::try_from(value["range"][1].as_u64().unwrap()).unwrap();
                assert!(count <= 1_048_579);
                (start..start.checked_add(count).unwrap()).collect()
            }
        }
        let cases = corpus["cases"].as_array().unwrap();
        assert_eq!(cases.len(), 20);
        let mut transitions = 0;
        for case in cases {
            let config = super::test_config(
                u16::try_from(case["key"].as_u64().unwrap())?,
                u16::try_from(case["minimum"].as_u64().unwrap())?,
                u16::try_from(case["maximum"].as_u64().unwrap())?,
            )?;
            let scope = ProcessorAllocationScope::standalone((TABLE_BYTES + 65536) as u64);
            let mut state = NgramMod::new(config, scope)?;
            for (index, action) in case["actions"].as_array().unwrap().iter().enumerate() {
                let mut proposal = Vec::new();
                match action["op"].as_str().unwrap() {
                    "B" => state.begin(&input(&action["tokens"]))?,
                    "D" => proposal.extend_from_slice(
                        state
                            .draft(
                                &input(&action["tokens"]),
                                u32::try_from(action["last"].as_u64().unwrap())?,
                            )?
                            .tokens(),
                    ),
                    "A" => state.accept(
                        u16::try_from(action["accepted"].as_u64().unwrap())?,
                        action["other"].as_bool().unwrap(),
                    ),
                    op => panic!("unexpected corpus operation {op}"),
                }
                assert_eq!(
                    json!({"proposal":proposal,"used":state.used,
                    "last_inserted":state.last_inserted,"last_draft":state.last_draft,
                    "low_acceptance":state.low_acceptance}),
                    action["expected"],
                    "case {}, transition {index}",
                    case["id"]
                );
                transitions += 1;
            }
        }
        assert_eq!(transitions, 84);
        Ok(())
    }
}
