//! One response's working modulo table and immutable inter-quantum checkpoints.
use super::{
    ModProposal,
    checkpoint::{ModCheckpoint, WorkingMod},
};
use crate::{NgramModConfig, ProcessorAllocationScope, TokenId, TokenIds};

pub(crate) struct NativeModProposer {
    phase: Phase,
}
enum Phase {
    Working(Box<WorkingMod>),
    Checkpoint(ModCheckpoint),
}
impl NativeModProposer {
    pub(crate) fn new(
        config: NgramModConfig,
        scope: ProcessorAllocationScope,
        history: TokenIds,
        prior: Option<&ModCheckpoint>,
    ) -> anyhow::Result<Self> {
        let reused = prior
            .map(|prior| prior.try_response(config, history.clone()))
            .transpose()?
            .flatten();
        let working = match reused {
            Some(state) => state,
            None => WorkingMod::new(config, scope, history)?,
        };
        Ok(Self {
            phase: Phase::Working(Box::new(working)),
        })
    }
    pub(crate) fn prepare_quantum(&mut self) -> anyhow::Result<()> {
        if let Phase::Checkpoint(checkpoint) = &self.phase {
            self.phase = Phase::Working(Box::new(checkpoint.try_continuation()?));
        }
        Ok(())
    }
    fn working(&mut self) -> anyhow::Result<&mut WorkingMod> {
        match &mut self.phase {
            Phase::Working(working) => Ok(working),
            Phase::Checkpoint(_) => anyhow::bail!(
                "ngram-mod quantum is sealed; admit an isolated continuation before proposing or accepting tokens"
            ),
        }
    }
    pub(crate) fn draft(
        &mut self,
        history: &[TokenId],
        last: TokenId,
    ) -> anyhow::Result<ModProposal> {
        self.working()?.draft(history, last)
    }
    pub(crate) fn accept(&mut self, accepted: u16) -> anyhow::Result<()> {
        self.working()?.accept(accepted);
        Ok(())
    }
    pub(crate) fn seal(self, history: TokenIds) -> anyhow::Result<(Self, ModCheckpoint)> {
        let checkpoint = match self.phase {
            Phase::Working(working) => (*working).seal(history)?,
            Phase::Checkpoint(checkpoint) => checkpoint.with_equivalent_history(history)?,
        };
        Ok((
            Self {
                phase: Phase::Checkpoint(checkpoint.clone()),
            },
            checkpoint,
        ))
    }
}
