//! Isolated provisional modulo-table mutations and immutable history bindings.
//! Sealing is not a physical commit; Native's turn receipt must govern cache
//! publication, just as it does for the map-based proposer.
use super::{ModProposal, NgramMod};
use crate::{NgramModConfig, ProcessorAllocationScope, TokenId, TokenIds};
use anyhow::Context as _;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) struct ModCheckpoint {
    state: Arc<NgramMod>,
    history: TokenIds,
}

pub(crate) struct WorkingMod {
    state: NgramMod,
    baseline: TokenIds,
}

impl ModCheckpoint {
    pub(crate) fn try_response(
        &self,
        config: NgramModConfig,
        history: TokenIds,
    ) -> anyhow::Result<Option<WorkingMod>> {
        let shared = self.history.len().min(history.len());
        if self.state.config != config || self.history[..shared] != history[..shared] {
            return Ok(None);
        }
        let mut state = self.state.try_clone().context(
            "admit isolated ngram-mod response state while retaining its committed table",
        )?;
        state.begin(&history)?;
        Ok(Some(WorkingMod {
            state,
            baseline: history,
        }))
    }

    pub(crate) fn try_continuation(&self) -> anyhow::Result<WorkingMod> {
        Ok(WorkingMod {
            state: self
                .state
                .try_clone()
                .context("admit isolated ngram-mod quantum before changing its committed table")?,
            baseline: self.history.clone(),
        })
    }

    pub(crate) fn with_equivalent_history(self, history: TokenIds) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.history == history,
            "sealed ngram-mod history changed without an isolated working quantum; prepare a matching continuation before publishing different tokens"
        );
        Ok(Self { history, ..self })
    }
}

impl WorkingMod {
    pub(crate) fn new(
        config: NgramModConfig,
        scope: ProcessorAllocationScope,
        history: TokenIds,
    ) -> anyhow::Result<Self> {
        let mut state = NgramMod::new(config, scope)?;
        state.begin(&history)?;
        Ok(Self {
            state,
            baseline: history,
        })
    }

    pub(crate) fn draft(
        &mut self,
        history: &[TokenId],
        last: TokenId,
    ) -> anyhow::Result<ModProposal> {
        self.state.draft(history, last)
    }

    pub(crate) fn accept(&mut self, accepted: u16) {
        self.state.accept(accepted, false);
    }

    pub(crate) fn seal(self, history: TokenIds) -> anyhow::Result<ModCheckpoint> {
        anyhow::ensure!(
            history.starts_with(&self.baseline),
            "ngram-mod candidate changed its retained history prefix; abort the provisional turn and prepare a new matching owner"
        );
        anyhow::ensure!(
            self.state.last_inserted <= history.len(),
            "ngram-mod candidate inserted through {} but publication retains only {} tokens; rebase before sealing the Native turn",
            self.state.last_inserted,
            history.len()
        );
        Ok(ModCheckpoint {
            state: Arc::new(self.state),
            history,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProcessorAllocationRole;

    fn tokens(scope: &ProcessorAllocationScope, ids: &[TokenId]) -> anyhow::Result<TokenIds> {
        TokenIds::copy_from_slices(scope.clone(), ids, &[], ProcessorAllocationRole::History)
    }

    #[test]
    fn aborted_modulo_feedback_does_not_change_committed_siblings() -> anyhow::Result<()> {
        let scope = ProcessorAllocationScope::standalone(2 * 16 * 1024 * 1024 + 1024);
        let config = super::super::test_config(1, 0, 4)?;
        let ids = tokens(&scope, &[1, 2, 1, 2, 1])?;
        let mut initial = WorkingMod::new(config, scope.clone(), ids.clone())?;
        assert_eq!(initial.draft(&ids, 1)?.tokens(), &[2, 1, 2, 1]);
        let committed = initial.seal(ids.clone())?;
        let sibling = committed.clone();
        let mut provisional = committed.try_continuation()?;
        provisional.accept(0);
        assert_eq!(provisional.state.low_acceptance, 1);
        assert_eq!(committed.state.low_acceptance, 0);
        drop(provisional);
        assert_eq!(sibling.state.low_acceptance, 0);
        let mut next = sibling.try_continuation()?;
        next.accept(0);
        let candidate = next.seal(ids)?;
        assert_eq!(candidate.state.low_acceptance, 1);
        assert_eq!(committed.state.low_acceptance, 0);
        Ok(())
    }

    #[test]
    fn modulo_checkpoint_refuses_changed_config_prefix_and_unprepared_history() -> anyhow::Result<()>
    {
        let scope = ProcessorAllocationScope::standalone(2 * 16 * 1024 * 1024 + 1024);
        let config = super::super::test_config(1, 0, 4)?;
        let history = tokens(&scope, &[1, 2, 1, 2, 1])?;
        let checkpoint = WorkingMod::new(config, scope.clone(), history.clone())?.seal(history)?;
        let changed = tokens(&scope, &[7, 2, 1, 2, 1])?;
        assert!(checkpoint.try_response(config, changed.clone())?.is_none());
        let different = super::super::test_config(2, 0, 4)?;
        assert!(
            checkpoint
                .try_response(different, checkpoint.history.clone())?
                .is_none()
        );
        assert!(checkpoint.clone().with_equivalent_history(changed).is_err());
        let continuation = checkpoint.try_continuation()?;
        assert!(continuation.seal(tokens(&scope, &[1, 2])?).is_err());
        Ok(())
    }
}
