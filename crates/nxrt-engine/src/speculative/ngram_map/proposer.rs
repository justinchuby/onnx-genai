//! Response-local mutations and immutable checkpoints between Native quanta.
use super::{
    MapConfig,
    checkpoint::{MapCheckpoint, WorkingMap},
};

pub(crate) struct NativeMapProposer {
    phase: Phase,
}
enum Phase {
    Working(Box<WorkingMap>),
    Checkpoint(MapCheckpoint),
}
impl NativeMapProposer {
    pub(crate) fn new(
        config: crate::NgramMapConfig,
        scope: crate::ProcessorAllocationScope,
        max_keys: usize,
        history: crate::TokenIds,
        prior: Option<&MapCheckpoint>,
    ) -> anyhow::Result<Self> {
        let config = MapConfig::from(config);
        let reused = prior
            .map(|prior| prior.try_response(config, max_keys, history.clone()))
            .transpose()?
            .flatten();
        let working = match reused {
            Some(working) => working,
            None => WorkingMap::new(config, scope, max_keys, history)?,
        };
        Ok(Self {
            phase: Phase::Working(Box::new(working)),
        })
    }

    /// Admit a separate mutable owner before another physical forward. Reusing
    /// this checkpoint must not repeat upstream's per-response begin callback.
    pub(crate) fn prepare_quantum(&mut self) -> anyhow::Result<()> {
        if let Phase::Checkpoint(checkpoint) = &self.phase {
            let working = checkpoint.try_continuation()?;
            self.phase = Phase::Working(Box::new(working));
        }
        Ok(())
    }
    fn working(&mut self) -> anyhow::Result<&mut WorkingMap> {
        match &mut self.phase {
            Phase::Working(working) => Ok(working),
            Phase::Checkpoint(_) => anyhow::bail!(
                "n-gram map quantum is sealed; admit an isolated continuation before proposing or accepting tokens"
            ),
        }
    }
    pub(crate) fn draft(
        &mut self,
        history: &[crate::TokenId],
        sampled: crate::TokenId,
    ) -> anyhow::Result<std::ops::Range<usize>> {
        self.working()?.draft(history, sampled)
    }
    pub(crate) fn accept(&mut self, verified_prefix: u16) -> anyhow::Result<()> {
        self.working()?.accept(verified_prefix)
    }
    pub(crate) fn seal(self, history: crate::TokenIds) -> anyhow::Result<(Self, MapCheckpoint)> {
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
