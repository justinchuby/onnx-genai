//! A sealed algorithm checkpoint is provisional until its physical turn commits.
use super::ngram_map::checkpoint::MapCheckpoint;
use super::ngram_mod::checkpoint::ModCheckpoint;

/// The algorithm is part of the checkpoint identity. A modulo table must never
/// be interpreted as a map table when a request changes strategy.
#[derive(Clone)]
pub(crate) enum NgramCheckpoint {
    Map(MapCheckpoint),
    Mod(ModCheckpoint),
}
impl NgramCheckpoint {
    pub(crate) fn as_map(&self) -> Option<&MapCheckpoint> {
        match self {
            Self::Map(state) => Some(state),
            Self::Mod(_) => None,
        }
    }
    pub(crate) fn as_mod(&self) -> Option<&ModCheckpoint> {
        match self {
            Self::Mod(state) => Some(state),
            Self::Map(_) => None,
        }
    }
}
use crate::engine::{NativeCommittedTurn, NativeTurnOutputAuthority};
use crate::native_decode::NativeLogicalStateIdentity;

/// Prepared state cannot be cloned or installed as a committed session cache.
pub(crate) struct PreparedNgramPublication {
    checkpoint: NgramCheckpoint,
    authority: NativeTurnOutputAuthority,
}

/// Immutable cache with an actual successful Native turn in its provenance.
/// The generation identity prevents reuse after reset or in a sibling session.
#[derive(Clone)]
pub(crate) struct CommittedNgramCheckpoint {
    checkpoint: NgramCheckpoint,
    identity: NativeLogicalStateIdentity,
    physical_origin: std::sync::Arc<()>,
}
impl PreparedNgramPublication {
    pub(crate) fn new(checkpoint: NgramCheckpoint, authority: NativeTurnOutputAuthority) -> Self {
        Self {
            checkpoint,
            authority,
        }
    }

    pub(crate) fn commit(
        self,
        physical: &NativeCommittedTurn,
    ) -> anyhow::Result<CommittedNgramCheckpoint> {
        let identity = self.authority.logical_identity();
        anyhow::ensure!(
            self.authority.matches(physical),
            "n-gram checkpoint for Native session {} generation {} belongs to another physical turn; commit its exact admitted Native participant before publishing the proposer state",
            identity.session_id,
            identity.generation
        );
        Ok(CommittedNgramCheckpoint {
            checkpoint: self.checkpoint,
            identity,
            physical_origin: self.authority.physical_origin().clone(),
        })
    }
}
impl CommittedNgramCheckpoint {
    pub(crate) fn matching_checkpoint(
        &self,
        identity: NativeLogicalStateIdentity,
        native: &crate::native_decode::NativeDecodeSession,
    ) -> Option<&NgramCheckpoint> {
        (self.identity == identity
            && std::sync::Arc::ptr_eq(&self.physical_origin, native.physical_output_origin()))
        .then_some(&self.checkpoint)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::ngram_map::{MapConfig, checkpoint::WorkingMap};
    use crate::{
        Engine, EngineConfig, EngineDecodeBackend, NativeDecodeDevice, ProcessorAllocationRole,
        ProcessorAllocationScope, TokenIds,
    };

    fn engine() -> anyhow::Result<Engine> {
        Engine::from_dir(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-engine"),
            EngineConfig {
                decode_backend: EngineDecodeBackend::Native,
                native_device: Some(NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
    }
    fn checkpoint() -> anyhow::Result<NgramCheckpoint> {
        let scope = ProcessorAllocationScope::standalone(4 * 1024 * 1024);
        let history = TokenIds::copy_from_slices(
            scope.clone(),
            &[9, 1, 2, 1, 2, 1, 2],
            &[],
            ProcessorAllocationRole::History,
        )?;
        let config = MapConfig::from(crate::NgramMapConfig::new(
            crate::NgramMapKind::Key,
            crate::NgramKeyWidth::new(1)?,
            crate::NgramDraftWidth::new(2)?,
            crate::NgramMapMinHits::new(1)?,
        ));
        WorkingMap::new(config, scope, 32, history.clone())?
            .seal(history)
            .map(NgramCheckpoint::Map)
    }

    #[test]
    fn ngram_map_publication_requires_its_exact_committed_native_turn() -> anyhow::Result<()> {
        let mut engine = engine()?;
        let own = engine.admit_native_cursor_test_turn()?;
        let identity = own.output_authority().logical_identity();
        let staged = PreparedNgramPublication::new(checkpoint()?, own.output_authority().clone());
        let unrelated = engine.admit_native_cursor_test_turn()?;
        let error = staged
            .commit(&unrelated.commit()?)
            .err()
            .expect("a different successful turn cannot publish this map");
        assert!(
            error
                .to_string()
                .contains("belongs to another physical turn")
        );
        own.abort(
            &mut engine,
            crate::pipeline::TurnAbortReason::ExecutionFailure,
        )?;
        assert!(
            engine.native_sessions[&identity.session_id]
                .ngram_checkpoint
                .is_none()
        );

        let retry = engine.admit_native_cursor_test_turn()?;
        let staged = PreparedNgramPublication::new(checkpoint()?, retry.output_authority().clone());
        let committed = staged.commit(&retry.commit()?)?;
        engine
            .native_sessions
            .get_mut(&identity.session_id)
            .unwrap()
            .ngram_checkpoint = Some(committed);
        let native = engine.native_session.as_ref().unwrap();
        assert!(
            engine.native_sessions[&identity.session_id]
                .ngram_checkpoint
                .as_ref()
                .unwrap()
                .matching_checkpoint(identity, native)
                .is_some()
        );
        Ok(())
    }

    #[test]
    fn ngram_map_committed_cache_rejects_other_sessions_decoders_and_reset_generations()
    -> anyhow::Result<()> {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<CommittedNgramCheckpoint>();
        let mut engine = engine()?;
        let sibling = engine.create_session()?;
        let turn = engine.admit_native_cursor_test_turn()?;
        let identity = turn.output_authority().logical_identity();
        let candidate =
            PreparedNgramPublication::new(checkpoint()?, turn.output_authority().clone());
        let committed = candidate.commit(&turn.commit()?)?;
        let native = engine.native_session.as_ref().unwrap();
        assert!(committed.matching_checkpoint(identity, native).is_some());
        assert!(
            committed
                .matching_checkpoint(
                    NativeLogicalStateIdentity {
                        session_id: sibling,
                        ..identity
                    },
                    native
                )
                .is_none()
        );
        assert!(
            committed
                .matching_checkpoint(
                    NativeLogicalStateIdentity {
                        generation: identity.generation + 1,
                        ..identity
                    },
                    native
                )
                .is_none()
        );
        let other = self::engine()?;
        assert!(
            committed
                .matching_checkpoint(identity, other.native_session.as_ref().unwrap())
                .is_none()
        );
        engine
            .native_sessions
            .get_mut(&identity.session_id)
            .unwrap()
            .ngram_checkpoint = Some(committed);
        engine.reset_session(identity.session_id)?;
        assert!(
            engine.native_sessions[&identity.session_id]
                .ngram_checkpoint
                .is_none()
        );
        assert_eq!(
            engine.native_sessions[&identity.session_id].generation,
            identity.generation + 1
        );
        Ok(())
    }
}
