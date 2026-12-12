//! Real, funded Native core boundaries. No token execution occurs while preparing
//! or publishing a child; inactive owners require an actual retained capsule.
use super::*;
use crate::engine::model::{NativeRetainedExecution, NativeSessionCommitVersion};

pub(super) struct PreparedNativeFork {
    pub(super) origin: SessionForkOrigin,
    source_generation: u64,
    source_version: NativeSessionCommitVersion,
    tokens: TokenIds,
    boundary: NativeRetainedExecution,
}

fn snapshot_error(source: SessionId, reason: impl std::fmt::Display) -> SessionForkError {
    SessionForkError::SnapshotFailed {
        participant: "native.complete_execution".into(),
        state: source.to_string(),
        state_type: "funded host KV/carry/hidden/typed semantic kernel capsule".into(),
        backend: "native-host".into(),
        reason: reason.to_string(),
    }
}

impl Engine {
    pub(in crate::engine) fn plan_native_checkpoint(
        &mut self,
        source: SessionId,
        position: SessionPosition,
    ) -> Result<crate::engine::NativeSessionCheckpoint, SessionForkError> {
        let logical = self
            .native_sessions
            .get(&source)
            .ok_or(SessionForkError::SessionNotFound { session: source })?;
        validate_requested_position(
            source,
            position.get(),
            logical.tokens.len(),
            "complete Native semantic boundary",
        )?;
        if let Some(reason) = &logical.poison {
            return Err(snapshot_error(
                source,
                format!(
                    "source reset epoch {} is poisoned after rollback failure: {reason}; reset the source before capturing its state",
                    logical.generation
                ),
            ));
        }
        // These participants are separately mutable and are not part of a core
        // capsule. Derived, untrusted ngram caches can start cold on the child.
        if self.draft.is_some() || self.eagle3.is_some() {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "native.proposer_execution".into(), state: source.to_string(),
                state_type: "separately owned draft/Eagle execution state".into(), backend: "native".into(),
                reason: "the proposer needs its own complete fork participant; disable that proposer or use a runtime with its admitted snapshot implementation".into(),
            });
        }
        super::super::native_proposer_state::NativeProposerState::require_supported(
            self.native_proposer.as_ref(),
        )
        .map_err(|error| {
            snapshot_error(
                source,
                format!("admit complete proposer participant: {error:#}"),
            )
        })?;
        let tokens = logical.tokens.clone();
        let ngram = logical.ngram_checkpoint.clone();
        let source_generation = logical.generation;
        let source_version = logical.commit_version;
        let native = self.native_session.as_mut().ok_or_else(|| {
            snapshot_error(source, "Native decoder is absent; reload this engine")
        })?;
        if !native.supports_past_snapshots() {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "native.complete_execution".into(), state: source.to_string(),
                state_type: "device-owned KV/semantic state".into(), backend: "native-device".into(),
                reason: "this provider has no complete host-owned snapshot participant; select a host-state provider or implement an explicit device fork instead of replaying tokens or copying devices implicitly".into(),
            });
        }
        let boundary = if self.native_active_session == Some(source) {
            native
                .ensure_logical_state_owner(crate::native_decode::NativeLogicalStateIdentity {
                    session_id: source,
                    generation: source_generation,
                })
                .map_err(|error| {
                    snapshot_error(
                        source,
                        format!("validate actual Native owner before capture: {error:#}"),
                    )
                })?;
            let bytes = native.snapshot_reservation_bytes().map_err(|error| {
                snapshot_error(source, format!("inventory capture funding: {error:#}"))
            })?;
            let lease =
                super::super::native_session_snapshot::reserve(self.governor.memory(), bytes)
                    .map_err(|error| {
                        snapshot_error(
                            source,
                            format!("admit complete source capsule before capture: {error:#}"),
                        )
                    })?;
            let state = native.snapshot_past().map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture actual executable source without token replay: {error:#}"),
                )
            })?;
            let proposer = super::super::native_proposer_state::NativeProposerState::capture(
                self.native_proposer.as_ref(),
            )
            .map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture complete source proposer: {error:#}"),
                )
            })?;
            NativeRetainedExecution::new(
                state,
                proposer,
                Some(lease),
                native.physical_output_origin().clone(),
            )
        } else if let Some(retained) = &logical.retained_execution {
            retained
                .ensure_origin(native.physical_output_origin())
                .map_err(|error| {
                    snapshot_error(
                        source,
                        format!("validate dormant capsule provider: {error:#}"),
                    )
                })?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())
                .map_err(|error| {
                    snapshot_error(
                        source,
                        format!("validate dormant proposer provider: {error:#}"),
                    )
                })?;
            retained.clone()
        } else if tokens.is_empty() && source_version == NativeSessionCommitVersion::initial() {
            // This generation has never committed a physical turn. Its declared
            // initial codec states are the actual initial boundary, not a replay.
            let state = native.empty_past_snapshot().map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture declared initial boundary: {error:#}"),
                )
            })?;
            let proposer = super::super::native_proposer_state::NativeProposerState::initial(
                self.native_proposer.as_ref(),
            )
            .map_err(|error| {
                snapshot_error(
                    source,
                    format!("capture declared initial proposer: {error:#}"),
                )
            })?;
            NativeRetainedExecution::new(
                state,
                proposer,
                None,
                native.physical_output_origin().clone(),
            )
        } else {
            return Err(SessionForkError::UnsupportedParticipant {
                participant: "native.complete_execution".into(), state: source.to_string(),
                state_type: "inactive logical history without executable capsule".into(), backend: "native-host".into(),
                reason: "the source has no retained executable boundary; restore a saved checkpoint or reset the conversation before capturing its state; token replay cannot reproduce RNG/KV state".into(),
            });
        };
        let saved = boundary.snapshot();
        if saved.len() > tokens.len() {
            return Err(snapshot_error(
                source,
                "physical cursor exceeds logical history; reset or restore a consistent complete boundary",
            ));
        }
        crate::native_decode::sequence_state::SequenceState::validate_retained_host_cut(
            native,
            saved,
            tokens.len(),
        )
        .map_err(|error| {
            snapshot_error(source, format!("validate complete Host cut: {error:#}"))
        })?;
        Ok(crate::engine::NativeSessionCheckpoint {
            origin: self.session_fork_origin,
            source,
            epoch: source_generation,
            revision: source_version,
            tokens,
            boundary: super::super::native_session_snapshot::NativeCheckpointBoundary::Host(
                boundary,
            ),
            ngram,
        })
    }

    pub(super) fn prepare_native_session_fork(
        &mut self,
        source: SessionId,
        position: SessionPosition,
    ) -> Result<SessionForkPlan, SessionForkError> {
        let checkpoint = self.plan_native_checkpoint(source, position)?;
        let native = self
            .native_session
            .as_ref()
            .expect("planner admitted decoder");
        let has_fixed_state = native.has_recurrent_state();
        let has_kv = native.kv_layer_count() > 0;
        let crate::engine::NativeSessionCheckpoint {
            origin,
            epoch: source_generation,
            revision: source_version,
            tokens,
            boundary,
            ..
        } = checkpoint;
        let super::super::native_session_snapshot::NativeCheckpointBoundary::Host(boundary) =
            boundary
        else {
            unreachable!("native fork planner admits only host boundaries")
        };
        let saved = boundary.snapshot();
        let mut participants = vec![
            SessionForkParticipant::new(
                SessionForkParticipantKind::LogicalPosition,
                "native.logical_position",
                format!("{} committed logical tokens", tokens.len()),
                "native-host",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::ContinuationCursor,
                "native.continuation",
                format!(
                    "{} materialized tokens; pending selected tokens remain logical only",
                    saved.len()
                ),
                "native-host",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::RandomState,
                "turn_rng",
                "closed at the committed boundary; the next request supplies its sampler authority",
                "runtime",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::GrammarConstraint,
                "turn_constraints",
                "closed at the committed boundary; next turn constructs its own processors",
                "runtime",
            ),
            SessionForkParticipant::new(
                SessionForkParticipantKind::OutputPublication,
                "native.output",
                "closed committed output; no provisional delivery is copied",
                "runtime",
            ),
        ];
        if saved.tensor_state_entries() > 0 {
            participants.push(SessionForkParticipant::new(
                if has_kv {
                    SessionForkParticipantKind::Kv
                } else {
                    SessionForkParticipantKind::GenericFeatureState
                },
                "native.host_past",
                format!(
                    "{} complete host past/in-place KV entries",
                    saved.tensor_state_entries()
                ),
                "native-host",
            ));
        }
        if has_fixed_state {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::RecurrentOrConvolution,
                "native.fixed_state",
                "complete recurrent/convolution/compressed carries in the capsule",
                "native-host",
            ));
        }
        if saved.semantic_state_entries() > 0 {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::KernelExecutionState,
                "native.semantic_kernels",
                format!(
                    "{} typed node codec payloads, including persistent RNG progression",
                    saved.semantic_state_entries()
                ),
                "native-host",
            ));
        }
        if saved.hidden_state_elements() > 0 {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::GenericFeatureState,
                "native.hidden",
                "immutable hidden owner with its original physical funding",
                "native-host",
            ));
        }
        if let Some(name) = boundary.proposer().participant_name() {
            participants.push(SessionForkParticipant::new(
                SessionForkParticipantKind::SpeculativeCascade,
                name,
                "complete actual funded independent proposer capsule at its closed execution boundary",
                "native-host",
            ));
        }
        Ok(SessionForkPlan {
            source,
            position,
            participants,
            prepared: PreparedSessionFork::Native(PreparedNativeFork {
                origin,
                source_generation,
                source_version,
                tokens,
                boundary,
            }),
        })
    }

    pub(super) fn publish_native_session_fork(
        &mut self,
        source: SessionId,
        position: SessionPosition,
        prepared: PreparedNativeFork,
    ) -> Result<SessionId, SessionForkError> {
        let state = self
            .native_sessions
            .get(&source)
            .ok_or(SessionForkError::SessionNotFound { session: source })?;
        if state.poison.is_some()
            || state.generation != prepared.source_generation
            || state.commit_version != prepared.source_version
            || state.tokens.as_slice() != prepared.tokens.as_slice()
        {
            return Err(SessionForkError::StalePlan { session: source, position: position.get(), reason: "the source semantic commit/reset generation changed or became poisoned; token equality cannot stand in for its executable state version".into() });
        }
        let native = self.native_session.as_ref().ok_or_else(|| {
            snapshot_error(source, "Native decoder is absent; reload this engine")
        })?;
        prepared
            .boundary
            .ensure_origin(native.physical_output_origin())
            .map_err(|error| {
                snapshot_error(source, format!("validate publication provider: {error:#}"))
            })?;
        prepared
            .boundary
            .proposer()
            .validate(self.native_proposer.as_ref())
            .map_err(|error| {
                snapshot_error(source, format!("validate publication proposer: {error:#}"))
            })?;
        // The plan itself retains the actual funded boundary. An ordinary
        // source's advisory cache may retire under pressure after preparation;
        // that is not a new semantic commit and does not invalidate this proof.
        if self.native_max_sessions != 0 && self.native_sessions.len() >= self.native_max_sessions {
            return Err(SessionForkError::SessionLimit {
                session: source,
                maximum: self.native_max_sessions,
                backend: EngineDecodeBackend::Native,
            });
        }
        self.native_sessions.try_reserve(1).map_err(|error| SessionForkError::Publication(format!("reserve the Native child entry before publication: {error}; release host memory and retry")))?;
        let child = self.next_native_session_id();
        let last_access = self.touch_native_session();
        self.native_sessions.insert(
            child,
            NativeSessionState {
                commit_version: NativeSessionCommitVersion::initial(),
                retained_execution: Some(prepared.boundary),
                #[cfg(feature = "native-cuda")]
                parked_cuda_owner: None,
                tokens: prepared.tokens,
                ngram_checkpoint: None,
                last_access,
                generation: 1,
                poison: None,
            },
        );
        // No physical owner switch, token execution, or LRU eviction is needed.
        Ok(child)
    }
}

#[cfg(test)]
mod tests;
