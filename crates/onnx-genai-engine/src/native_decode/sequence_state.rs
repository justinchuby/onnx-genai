//! Exact checkpoints for replaceable, materialized CPU decoder state.
use super::state_bindings::ExactCpuUpdate;
use super::*;
use crate::generation_payload::TokenIds;

trait StateGroup {
    type Candidate;

    fn prepare_restore(&self, decoder: &NativeDecodeSession) -> anyhow::Result<Self::Candidate>;
}

impl StateGroup for NativePastMap {
    type Candidate = Self;

    fn prepare_restore(&self, _: &NativeDecodeSession) -> anyhow::Result<Self> {
        Ok(self.clone())
    }
}

impl StateGroup for NativeConditioningCheckpoint {
    type Candidate = Option<NativeConditioningOutputs>;

    fn prepare_restore(&self, decoder: &NativeDecodeSession) -> anyhow::Result<Self::Candidate> {
        decoder.validate_conditioning_checkpoint(self)?;
        Ok(self.outputs.clone())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaterializedPosition(pub(crate) usize);

struct LogicalPosition(usize);

struct LogicalPrefix {
    tokens: TokenIds,
    materialized: MaterializedPosition,
}

impl LogicalPrefix {
    fn position(&self) -> LogicalPosition {
        LogicalPosition(self.tokens.len())
    }

    fn continuation<'a>(&self, prompt: &'a [TokenId]) -> anyhow::Result<&'a [TokenId]> {
        anyhow::ensure!(
            prompt.get(..self.position().0) == Some(self.tokens.as_slice()),
            "prompt does not extend the saved logical prefix; retain the pending sampled token and all preceding tokens"
        );
        let suffix = &prompt[self.materialized.0..];
        anyhow::ensure!(
            !suffix.is_empty(),
            "checkpoint continuation has no forward inputs; extend the saved prompt"
        );
        Ok(suffix)
    }
}

pub(crate) struct SequenceState {
    origin: Arc<()>,
    prefix: LogicalPrefix,
    graph: NativePastMap,
    conditioning: NativeConditioningCheckpoint,
    identity: Option<NativeConditioningIdentity>,
}

impl SequenceState {
    pub(crate) fn capture(
        decoder: &mut NativeDecodeSession,
        tokens: TokenIds,
    ) -> anyhow::Result<Self> {
        Self::admit(decoder)?;
        let len = decoder.current_len;
        anyhow::ensure!(
            matches!(tokens.len().checked_sub(len), Some(0 | 1)),
            "logical history has {} tokens at materialized position {len}; retain the exact prefix and at most one pending sampled token",
            tokens.len()
        );
        for name in decoder.present_to_past.values() {
            let binding = decoder.state_bindings.get(name).with_context(|| {
                format!("state input '{name}' has no resolved transition; export declared append or replace state")
            })?;
            let value = decoder.past.get(name);
            match binding.exact_cpu_update {
                Some(ExactCpuUpdate::Append { token_axis })
                    if value.is_some_and(|tensor| tensor.shape.get(token_axis) == Some(&len))
                        || (len == 0 && value.is_none()) => {}
                Some(ExactCpuUpdate::Replace) if value.is_some() => {}
                _ => bail!(
                    "state input '{name}' has no exact retained append or replace boundary at {len}; capture a complete materialized CPU boundary"
                ),
            }
        }
        Ok(Self {
            origin: decoder.physical_output_origin.clone(),
            prefix: LogicalPrefix {
                tokens,
                materialized: MaterializedPosition(len),
            },
            graph: decoder.past.clone(),
            conditioning: decoder.capture_conditioning_checkpoint(),
            identity: decoder.conditioning_identity,
        })
    }

    fn admit(decoder: &mut NativeDecodeSession) -> anyhow::Result<()> {
        anyhow::ensure!(
            Self::eligible(decoder)?,
            "exact CPU checkpoints require materialized replaceable state without pooled bindings, compressed records, or semantic node state; retain the original executor state"
        );
        decoder.session.ensure_original_host_arena().context(
            "cannot restore exact CPU state while its original Host arena is unavailable; complete cleanup or reload the decoder",
        )
    }

    pub(crate) fn eligible(decoder: &mut NativeDecodeSession) -> anyhow::Result<bool> {
        Ok(decoder.session.device_id().device_type == DeviceType::Cpu
            && decoder.cuda.is_none()
            && decoder.cpu_kv.is_none()
            && decoder.shared_state_pool.is_none()
            && decoder.compressed_state.is_empty()
            && decoder.state_bindings.replacements().next().is_some()
            && decoder.present_to_past.values().all(|name| {
                decoder
                    .state_bindings
                    .get(name)
                    .is_some_and(|binding| binding.exact_cpu_update.is_some())
            })
            && !decoder.has_semantic_node_state()?)
    }

    pub(crate) fn continuation<'a>(
        &self,
        decoder: &NativeDecodeSession,
        anchor: MaterializedPosition,
        prompt: &'a [TokenId],
    ) -> anyhow::Result<&'a [TokenId]> {
        anyhow::ensure!(
            anchor == self.prefix.materialized,
            "no joint append/replace checkpoint at {}; restore the saved materialized boundary {}",
            anchor.0,
            self.prefix.materialized.0
        );
        let suffix = self.prefix.continuation(prompt)?;
        let identity = decoder.active_request_conditioning_identity();
        anyhow::ensure!(
            anchor.0 == 0 || identity == self.identity,
            "CPU checkpoint conditioning differs from this request; use the original conditioning inputs"
        );
        Ok(suffix)
    }

    #[cfg(test)]
    pub(super) fn restore_for_continuation<'a>(
        &self,
        decoder: &mut NativeDecodeSession,
        anchor: MaterializedPosition,
        prompt: &'a [TokenId],
    ) -> anyhow::Result<&'a [TokenId]> {
        let suffix = self.continuation(decoder, anchor, prompt)?;
        self.restore(decoder, decoder.active_request_conditioning_identity())?;
        Ok(suffix)
    }

    pub(crate) fn position(&self) -> usize {
        self.prefix.materialized.0
    }

    pub(crate) fn restore_aborted_turn(
        &self,
        decoder: &mut NativeDecodeSession,
        authority: &crate::engine::NativeTurnOutputAuthority,
    ) -> anyhow::Result<()> {
        authority.ensure_rollback_native(decoder)?;
        #[cfg(test)]
        decoder.check_rewind_failure_for_test()?;
        self.restore(decoder, self.identity)
    }

    fn restore(
        &self,
        decoder: &mut NativeDecodeSession,
        identity: Option<NativeConditioningIdentity>,
    ) -> anyhow::Result<()> {
        Self::admit(decoder)?;
        anyhow::ensure!(
            Arc::ptr_eq(&self.origin, &decoder.physical_output_origin),
            "CPU checkpoint belongs to a different decoder; restore on its original physical owner"
        );
        let graph = self.graph.prepare_restore(decoder)?;
        let outputs = self.conditioning.prepare_restore(decoder)?;
        #[cfg(test)]
        check_host_fixed_restore_stage(1, "conditioning")?;
        decoder.past = graph;
        decoder.last_conditioning = if self.position() == 0 { None } else { outputs };
        decoder.conditioning_identity = identity;
        decoder.current_len = self.position();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StableAddressMock {
        live: Box<[u8; 2]>,
        committed: MaterializedPosition,
        quarantined: bool,
    }

    impl StableAddressMock {
        fn restore(
            &mut self,
            next: [u8; 2],
            fail_second: bool,
            fail_undo_fence: bool,
        ) -> anyhow::Result<()> {
            anyhow::ensure!(
                !self.quarantined,
                "stable state is quarantined; discard the owner before forwarding"
            );
            let undo = *self.live;
            self.live[0] = next[0];
            if fail_second {
                *self.live = undo;
                if fail_undo_fence {
                    self.quarantined = true;
                    bail!(
                        "second stable write failed and rollback could not be fenced; discard the quarantined owner"
                    );
                }
                bail!(
                    "second stable write failed; fenced rollback preserved the previous boundary"
                );
            }
            self.live[1] = next[1];
            self.committed = MaterializedPosition(5);
            Ok(())
        }
    }

    #[test]
    fn cpu_hybrid_exact_checkpoint_stable_mock_rollback_or_quarantine() -> anyhow::Result<()> {
        let mut state = StableAddressMock {
            live: Box::new([2, 4]),
            committed: MaterializedPosition(3),
            quarantined: false,
        };
        let address = state.live.as_ptr();
        assert!(
            state
                .restore([9, 10], true, false)
                .unwrap_err()
                .to_string()
                .contains("fenced rollback")
        );
        assert_eq!(*state.live, [2, 4]);
        assert_eq!(state.live.as_ptr(), address);
        assert_eq!(state.committed.0, 3);
        state.restore([9, 10], false, false)?;
        assert_eq!(*state.live, [9, 10]);
        assert_eq!(state.live.as_ptr(), address);
        assert_eq!(state.committed.0, 5);
        assert!(
            state
                .restore([7, 8], true, true)
                .unwrap_err()
                .to_string()
                .contains("could not be fenced")
        );
        assert_eq!(state.committed.0, 5);
        assert!(
            state
                .restore([7, 8], false, false)
                .unwrap_err()
                .to_string()
                .contains("is quarantined")
        );
        Ok(())
    }
}
