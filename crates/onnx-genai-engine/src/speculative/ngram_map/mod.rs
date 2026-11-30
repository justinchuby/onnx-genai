//! Stateful map-k/map-k4v selection, preserving the upstream map algorithm.
//!
//! Adapted from llama.cpp common/ngram-map.cpp and common/ngram-map.h,
//! commit 918fe468dbaae80bcdaf975c1b368023f2578ead (MIT). The original
//! copyright and permission notice is retained in LICENSE.llama.cpp here.
//!
//! Retained payloads use ProcessorArray. Drafts are ranges into the caller's
//! admitted history, so no unaccounted query or proposal vector is allocated.
//! This owner must be staged behind the Native transaction before publication.
pub(crate) mod checkpoint;
#[cfg(feature = "native-backend")]
pub(crate) mod proposer;
#[cfg(feature = "native-backend")]
pub(crate) mod publication;
mod storage;

use crate::{NgramDraftWidth, NgramKeyWidth, NgramMapConfig, NgramMapKind};
use anyhow::Context as _;
use storage::{FundedMapStorage, KeyRecord, ValueRecord};

const MAX_COUNT: u16 = 16_380;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MapConfig {
    n: NgramKeyWidth,
    m: NgramDraftWidth,
    min_hits: u16,
    kind: NgramMapKind,
    use_hash: bool,
}
impl MapConfig {
    #[cfg(test)]
    pub(crate) fn new(
        n: usize,
        m: usize,
        min_hits: usize,
        kind: NgramMapKind,
        use_hash: bool,
    ) -> anyhow::Result<Self> {
        let n = NgramKeyWidth::new(
            u16::try_from(n).context("n-gram map key width exceeds uint16; reduce size-n")?,
        )?;
        let m = NgramDraftWidth::new(
            u16::try_from(m).context("n-gram map draft width exceeds uint16; reduce size-m")?,
        )?;
        let min_hits = u16::try_from(min_hits)
            .context("n-gram map min-hits exceeds 65535; reduce min-hits")?;
        Ok(Self {
            n,
            m,
            min_hits,
            kind,
            use_hash,
        })
    }
}

impl From<NgramMapConfig> for MapConfig {
    fn from(config: NgramMapConfig) -> Self {
        Self {
            n: config.key_width(),
            m: config.draft_width(),
            min_hits: config.min_hits().effective(),
            kind: config.kind(),
            use_hash: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FeedbackSlot {
    key: usize,
    value: usize,
}

pub(crate) struct NgramMap {
    config: MapConfig,
    storage: FundedMapStorage,
    hash_last: u32,
    begin_size: usize,
    checked: usize,
    feedback: Option<FeedbackSlot>,
}
impl NgramMap {
    pub(crate) fn new(
        config: MapConfig,
        scope: crate::ProcessorAllocationScope,
        max_keys: usize,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            config,
            storage: FundedMapStorage::new(scope, max_keys, config.use_hash)?,
            hash_last: 0,
            begin_size: 0,
            checked: 0,
            feedback: None,
        })
    }
    /// A mutable transaction copy must admit its complete peak while the
    /// committed owner remains alive. There is intentionally no Clone trait.
    pub(crate) fn try_clone(&self) -> anyhow::Result<Self> {
        Ok(Self {
            config: self.config,
            storage: self.storage.try_clone()?,
            hash_last: self.hash_last,
            begin_size: self.begin_size,
            checked: self.checked,
            feedback: self.feedback,
        })
    }
    pub(crate) fn begin(&mut self, history: &[crate::TokenId]) -> anyhow::Result<()> {
        Self::validate_history_length(history.len())?;
        let size = history.len();
        let mut cleanup = self.begin_size;
        if cleanup > size {
            cleanup = size.saturating_sub(self.config.n.get() + self.config.m.get());
        }
        if size < self.checked {
            for entry in self.storage.hashes_mut() {
                if *entry != 0 && *entry as usize >= cleanup {
                    *entry = 0;
                }
            }
            if !self.storage.hashes().is_empty() {
                self.hash_last = cleanup.saturating_sub(1) as u32;
            }
            let mut index = 0;
            while index < self.storage.len() {
                let mut key = self.storage.get(index)?;
                if key.index >= cleanup {
                    self.storage.remove(index)?;
                    continue;
                }
                if self.config.kind == NgramMapKind::KeyFourValues {
                    for slot in (0..4).rev() {
                        if key.values[slot].index != 0 && key.values[slot].index >= cleanup {
                            key.values.copy_within(slot + 1..4, slot);
                            // The upstream cleanup retains the final accepted
                            // width; only the absent value's index/count clear.
                            key.values[3].index = 0;
                            key.values[3].count = 0;
                        }
                    }
                    if key.values[0].index == 0 {
                        self.storage.remove(index)?;
                        continue;
                    }
                    self.storage.replace(index, key)?;
                }
                index += 1;
            }
        }
        self.checked = size;
        self.begin_size = size;
        Ok(())
    }
    fn validate_history_length(length: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            length < u32::MAX as usize,
            "n-gram map history length {length} exceeds its u32 hash-index domain; reduce retained context or disable map speculation"
        );
        Ok(())
    }
    fn hash(tokens: impl IntoIterator<Item = crate::TokenId>) -> u32 {
        tokens.into_iter().fold(0u32, |hash, token| {
            hash.wrapping_mul(2_654_435_761).wrapping_add(token)
        })
    }
    fn query_matches(
        history: &[crate::TokenId],
        offset: usize,
        n: usize,
        sampled: crate::TokenId,
    ) -> bool {
        history.get(offset..offset + n - 1) == Some(&history[history.len() - n + 1..])
            && history.get(offset + n - 1) == Some(&sampled)
    }
    pub(crate) fn draft(
        &mut self,
        history: &[crate::TokenId],
        sampled: crate::TokenId,
    ) -> anyhow::Result<std::ops::Range<usize>> {
        self.feedback = None;
        let len = history.len();
        let (n, m) = (self.config.n.get(), self.config.m.get());
        if len < 2 * n + m {
            return Ok(0..0);
        }
        Self::validate_history_length(len)?;
        anyhow::ensure!(
            self.checked <= len && self.begin_size <= len,
            "n-gram map retained history shrank without begin; rebase this staged map before drafting"
        );
        self.checked = len;
        let upper = len - n - m - 1;
        let mut found = 0;
        if !self.storage.hashes().is_empty() {
            let hash = Self::hash(
                history[len - n + 1..]
                    .iter()
                    .copied()
                    .chain(std::iter::once(sampled)),
            );
            let candidate =
                self.storage.hashes()[hash as usize % self.storage.hashes().len()] as usize;
            if candidate != 0
                && candidate < upper
                && Self::query_matches(history, candidate, n, sampled)
            {
                found = candidate;
            }
        }
        if found == 0 && self.begin_size > n + m + 1 {
            for offset in ((self.hash_last as usize + 1)..=self.begin_size - n - m - 1).rev() {
                if Self::query_matches(history, offset, n, sampled) {
                    found = offset;
                    break;
                }
            }
        }
        if found == 0 {
            for offset in ((self.begin_size.max(self.hash_last as usize) + 1)..=upper).rev() {
                if Self::query_matches(history, offset, n, sampled) {
                    found = offset;
                    break;
                }
            }
        }
        if !self.storage.hashes().is_empty() {
            if self.begin_size > n + m + 1 {
                for offset in ((self.hash_last as usize + 1)..=self.begin_size - n - m - 1).rev() {
                    self.index_hash(history, offset, n);
                }
            }
            for offset in ((self.begin_size.max(self.hash_last as usize) + 1)..=upper).rev() {
                self.index_hash(history, offset, n);
            }
            self.hash_last = self.hash_last.max(upper as u32);
        }
        if found == 0 {
            return Ok(0..0);
        }
        let mut slot = None;
        for index in 0..self.storage.len() {
            let key = self.storage.get(index)?;
            if Self::query_matches(history, key.index, n, sampled) {
                slot = Some(index);
                break;
            }
        }
        let slot = match slot {
            Some(slot) => slot,
            None => self.storage.push(KeyRecord {
                index: found,
                statistics: 0,
                count: 0,
                values: [ValueRecord {
                    index: 0,
                    count: 0,
                    accepted: m as i16,
                }; 4],
            })?,
        };
        let mut key = self.storage.get(slot)?;
        key.count = key.count.saturating_add(1).min(MAX_COUNT);
        if self.config.kind == NgramMapKind::Key {
            let count = (m as i32).min(key.values[0].accepted as i32).max(0) as usize;
            self.storage.replace(slot, key)?;
            self.feedback = Some(FeedbackSlot {
                key: slot,
                value: 0,
            });
            return Ok(found + n..found + n + count);
        }
        if key.count < self.config.min_hits {
            self.storage.replace(slot, key)?;
            return Ok(0..0);
        }
        for offset in key.statistics..=found {
            if !Self::query_matches(history, offset, n, sampled) {
                continue;
            }
            let start = offset + n;
            let mut value_slot = None;
            for candidate in 0..4 {
                let existing = key.values[candidate].index;
                if existing == 0 {
                    key.values[candidate] = ValueRecord {
                        index: start,
                        count: 0,
                        accepted: m as i16,
                    };
                    value_slot = Some(candidate);
                    break;
                }
                if history[start..start + m] == history[existing..existing + m] {
                    value_slot = Some(candidate);
                    break;
                }
            }
            if let Some(value) = value_slot {
                key.values[value].count = key.values[value].count.saturating_add(1).min(MAX_COUNT);
            }
        }
        key.statistics = found;
        let mut max = 0u16;
        let mut best = 0;
        for (index, value) in key.values.iter().enumerate() {
            if value.count > max {
                max = value.count;
                best = index;
            }
        }
        let others: u32 = key
            .values
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != best)
            .map(|(_, value)| value.count as u32)
            .sum();
        let accepted = key.values[best].accepted;
        self.storage.replace(slot, key)?;
        if others > 0 && (max as u32) < 2 * others {
            return Ok(0..0);
        }
        let count = (m as i32).min(accepted as i32).max(0) as usize;
        self.feedback = Some(FeedbackSlot {
            key: slot,
            value: best,
        });
        // The dominant value sets the cap; upstream still copies from found.
        Ok(found + n..found + n + count)
    }
    fn index_hash(&mut self, history: &[crate::TokenId], offset: usize, n: usize) {
        let hash = Self::hash(history[offset..offset + n].iter().copied()) as usize
            % self.storage.hashes().len();
        if self.storage.hashes()[hash] == 0 {
            self.storage.hashes_mut()[hash] = offset as u32;
        }
    }
    pub(crate) fn accept(&mut self, verified_speculative_prefix: u16) -> anyhow::Result<()> {
        if let Some(slot) = self.feedback {
            let mut key=self.storage.get(slot.key).context("n-gram map feedback refers to a removed key; publish feedback with its matching staged proposal")?;
            key.values[slot.value].accepted = verified_speculative_prefix as i16;
            self.storage.replace(slot.key, key)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
