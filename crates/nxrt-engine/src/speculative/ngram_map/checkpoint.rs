//! Immutable map checkpoints and fallible isolated working owners.
//!
//! A checkpoint is an immutable candidate, not evidence of a physical commit.
//! Native's existing PendingNativeQuantum/CommittedNativeQuantum boundary must
//! control publication into NativeSessionState. No independent commit bit or
//! mutable shared map is introduced here.
use std::sync::Arc;

use super::{MapConfig, NgramMap};
use anyhow::Context as _;

/// Sharing a candidate retains its actual admitted map and token allocations.
#[derive(Clone)]
pub(crate) struct MapCheckpoint {
    map: Arc<NgramMap>,
    history: crate::TokenIds,
    max_keys: usize,
}

/// Every mutation belongs to one isolated provisional owner. There is no
/// Clone implementation; copying must admit the complete old+new payload peak.
pub(crate) struct WorkingMap {
    map: NgramMap,
    baseline: crate::TokenIds,
    max_keys: usize,
}

impl MapCheckpoint {
    #[cfg(feature = "native-backend")]
    pub(crate) fn with_equivalent_history(self, history: crate::TokenIds) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.history == history,
            "sealed n-gram map history changed without an admitted working quantum; prepare an isolated continuation before publishing different tokens"
        );
        Ok(Self { history, ..self })
    }

    /// Reuse only the same resolved algorithm and an actual matching prefix.
    /// A new model/session/configuration must explicitly create a fresh owner.
    pub(crate) fn try_response(
        &self,
        config: MapConfig,
        max_keys: usize,
        history: crate::TokenIds,
    ) -> anyhow::Result<Option<WorkingMap>> {
        let shared = self.history.len().min(history.len());
        if self.map.config != config
            || self.max_keys != max_keys
            || self.history[..shared] != history[..shared]
        {
            return Ok(None);
        }
        let mut map = self.map.try_clone().context(
            "admit isolated n-gram map response state while retaining the prior checkpoint",
        )?;
        map.begin(&history)?;
        Ok(Some(WorkingMap {
            map,
            baseline: history,
            max_keys,
        }))
    }

    /// Continuing a response preserves its original begin boundary. Calling
    /// begin for every quantum would change upstream map statistics/searches.
    pub(crate) fn try_continuation(&self) -> anyhow::Result<WorkingMap> {
        Ok(WorkingMap {
            map: self.map.try_clone().context(
                "admit isolated n-gram map quantum while retaining the committed checkpoint",
            )?,
            baseline: self.history.clone(),
            max_keys: self.max_keys,
        })
    }
}

impl WorkingMap {
    pub(crate) fn new(
        config: MapConfig,
        scope: crate::ProcessorAllocationScope,
        max_keys: usize,
        history: crate::TokenIds,
    ) -> anyhow::Result<Self> {
        let mut map = NgramMap::new(config, scope, max_keys)?;
        map.begin(&history)?;
        Ok(Self {
            map,
            baseline: history,
            max_keys,
        })
    }

    pub(crate) fn draft(
        &mut self,
        history: &[crate::TokenId],
        sampled: crate::TokenId,
    ) -> anyhow::Result<std::ops::Range<usize>> {
        self.map.draft(history, sampled)
    }

    /// Accept a verified speculative prefix, before stop/EOS can shorten the
    /// published token batch. A guaranteed target seed is not speculative.
    pub(crate) fn accept(&mut self, verified_speculative_prefix: u16) -> anyhow::Result<()> {
        self.map.accept(verified_speculative_prefix)
    }

    /// Seal all fallible validation before Native physical commit. Publication
    /// remains the responsibility of the existing typed Native receipt path.
    pub(crate) fn seal(self, history: crate::TokenIds) -> anyhow::Result<MapCheckpoint> {
        anyhow::ensure!(
            history.starts_with(&self.baseline),
            "n-gram map candidate history changed its retained prefix; abort the provisional turn and prepare a fresh matching map"
        );
        anyhow::ensure!(
            self.map.checked <= history.len(),
            "n-gram map candidate checked {} tokens but publication retains only {}; rebase before sealing the Native turn",
            self.map.checked,
            history.len()
        );
        Ok(MapCheckpoint {
            map: Arc::new(self.map),
            history,
            max_keys: self.max_keys,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NgramMapKind;
    use crate::{ProcessorAllocationRole, ProcessorAllocationScope, TokenIds};

    fn tokens(
        scope: &ProcessorAllocationScope,
        ids: &[crate::TokenId],
    ) -> anyhow::Result<TokenIds> {
        TokenIds::copy_from_slices(scope.clone(), ids, &[], ProcessorAllocationRole::History)
    }
    fn history() -> Vec<crate::TokenId> {
        let mut ids = vec![9];
        ids.extend([1, 2, 3].into_iter().cycle().take(26));
        ids
    }

    #[test]
    fn ngram_map_candidate_drop_does_not_publish_feedback_to_shared_checkpoint()
    -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(65536);
        let config = MapConfig::new(1, 1, 1, NgramMapKind::Key, false)?;
        let ids = history();
        let mut initial = WorkingMap::new(config, scope.clone(), 128, tokens(&scope, &ids)?)?;
        let draft = initial.draft(&ids, 3)?;
        assert_eq!(&ids[draft], &[1]);
        initial.accept(0)?;
        let checkpoint = initial.seal(tokens(&scope, &ids)?)?;
        let sibling = checkpoint.clone();
        let original = checkpoint.map.storage.get(0)?;
        let mut aborted = checkpoint.try_continuation()?;
        aborted.accept(1)?;
        assert_ne!(aborted.map.storage.get(0)?, original);
        drop(aborted);
        assert_eq!(checkpoint.map.storage.get(0)?, original);
        assert_eq!(sibling.map.storage.get(0)?, original);
        let mut next = checkpoint.try_continuation()?;
        next.accept(1)?;
        let candidate = next.seal(tokens(&scope, &ids)?)?;
        assert_ne!(candidate.map.storage.get(0)?, original);
        assert_eq!(sibling.map.storage.get(0)?, original);
        Ok(())
    }

    #[test]
    fn ngram_map_response_reuse_requires_matching_history_config_and_limit() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(65536);
        let config = MapConfig::new(1, 1, 1, NgramMapKind::Key, false)?;
        let ids = history();
        let mut initial = WorkingMap::new(config, scope.clone(), 128, tokens(&scope, &ids)?)?;
        assert!(!initial.draft(&ids, 3)?.is_empty());
        let checkpoint = initial.seal(tokens(&scope, &ids)?)?;
        let mut changed = ids.clone();
        changed[0] = 8;
        assert!(
            checkpoint
                .try_response(config, 128, tokens(&scope, &changed)?)?
                .is_none()
        );
        assert!(
            checkpoint
                .try_response(config, 64, tokens(&scope, &ids)?)?
                .is_none()
        );
        let other = MapConfig::new(1, 1, 1, NgramMapKind::KeyFourValues, false)?;
        assert!(
            checkpoint
                .try_response(other, 128, tokens(&scope, &ids)?)?
                .is_none()
        );
        let rebased = checkpoint
            .try_response(config, 128, tokens(&scope, &ids[..18])?)?
            .unwrap();
        assert_eq!(rebased.map.begin_size, 18);
        assert!(rebased.map.storage.is_empty());
        assert_eq!(checkpoint.map.storage.len(), 1);
        let continued = checkpoint.try_continuation()?;
        assert_eq!(continued.map.begin_size, ids.len());
        assert_eq!(continued.map.storage.len(), 1);
        assert!(continued.seal(tokens(&scope, &changed)?).is_err());
        assert_eq!(checkpoint.map.storage.len(), 1);
        Ok(())
    }
}
