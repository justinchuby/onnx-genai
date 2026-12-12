//! Exact checkpoints for replaceable, materialized CPU decoder state.
use super::state_bindings::ExactCpuUpdate;
use super::*;
use crate::generation_payload::TokenIds;

pub(super) trait StateGroup {
    type Candidate;

    fn prepare_restore(&self, decoder: &NativeDecodeSession) -> anyhow::Result<Self::Candidate>;
}

impl StateGroup for NativePastMap {
    type Candidate = Self;

    fn prepare_restore(&self, _: &NativeDecodeSession) -> anyhow::Result<Self> {
        self.require_host_completion()?;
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
        Self::require_source(decoder)?;
        Self::admit(decoder)?;
        let len = decoder.current_len;
        for compact in &decoder.compact_gqa {
            compact.validate_cut(&decoder.past, len)?;
        }
        if let Some(prefix) = &decoder.prefix_window {
            prefix.validate_cut(&decoder.past, len)?;
        }
        anyhow::ensure!(
            len == 0
                || decoder.exact_source_ports.is_empty()
                || decoder.request_conditioning_matches_materialized(),
            "cannot capture decoder state at {len} for a different encoder/cross source; bind the source that produced the materialized prefix"
        );
        Self::validate_cut(decoder, tokens.len(), len, &decoder.past)?;
        let conditioning = decoder.capture_conditioning_checkpoint();
        decoder.validate_conditioning_checkpoint(&conditioning)?;
        Ok(Self {
            origin: decoder.physical_output_origin.clone(),
            prefix: LogicalPrefix {
                tokens,
                materialized: MaterializedPosition(len),
            },
            graph: decoder.past.clone(),
            conditioning,
            identity: decoder.conditioning_identity,
        })
    }

    fn validate_cut(
        decoder: &NativeDecodeSession,
        logical_len: usize,
        len: usize,
        graph: &NativePastMap,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            matches!(logical_len.checked_sub(len), Some(0 | 1)),
            "logical history has {logical_len} tokens at materialized position {len}; retain the exact prefix and at most one pending sampled token"
        );
        for (output, name) in &decoder.present_to_past {
            if decoder
                .prefix_window
                .as_ref()
                .is_some_and(|binding| binding.contains(name))
            {
                continue;
            }
            if decoder
                .compact_gqa
                .iter()
                .any(|compact| compact.past.contains(name))
            {
                continue;
            }
            let value = graph.get(name);
            if let Some(transition) = decoder.compressed_state.transition_for_present(output) {
                use super::csa::CompressedStateTransitionSpec;
                let Some(tensor) = value else {
                    bail!(
                        "compressed state '{name}' is absent at materialized position {len}; capture after the complete coupled record and carry state has been materialized"
                    );
                };
                let facts = || (&***tensor).into();
                match transition {
                    CompressedStateTransitionSpec::Record(spec) => {
                        csa::validate_record_transition(spec, facts(), facts(), len, len, 1)?;
                    }
                    CompressedStateTransitionSpec::Carry(spec) => {
                        csa::validate_carry_transition(spec, facts(), facts(), 1)?;
                    }
                }
                continue;
            }
            let binding = decoder.state_bindings.get(name).with_context(|| {
                format!("state input '{name}' has no resolved transition; export declared append or replace state")
            })?;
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
        Ok(())
    }

    /// Validate the cut inside a complete Host capsule without using the
    /// decoder's live graph or requiring its dormant source inputs to be bound.
    pub(crate) fn validate_retained_host_cut(
        decoder: &mut NativeDecodeSession,
        snapshot: &NativePastSnapshot,
        logical_len: usize,
    ) -> anyhow::Result<()> {
        // Other storage modes and node codecs remain on the complete capsule's
        // own admission path, not the SequenceState path.
        if !Self::storage_eligible(decoder)? {
            return Ok(());
        }
        Self::require_host_arena(decoder)?;
        decoder.ensure_full_snapshot_context(snapshot.conditioning_identity)?;
        anyhow::ensure!(
            snapshot.len == 0
                || decoder.exact_source_ports.is_empty()
                || snapshot.conditioning_identity.is_some(),
            "cannot validate materialized Host state without its encoder/cross source identity; capture a boundary produced with the original source"
        );
        Self::validate_cut(decoder, logical_len, snapshot.len, &snapshot.past)?;
        decoder.validate_conditioning_snapshot(snapshot)
    }

    fn admit(decoder: &mut NativeDecodeSession) -> anyhow::Result<()> {
        anyhow::ensure!(
            Self::storage_eligible(decoder)?,
            "exact CPU checkpoints require supported materialized state without pooled bindings or semantic node state; retain the original executor state"
        );
        Self::require_host_arena(decoder)
    }

    fn require_host_arena(decoder: &NativeDecodeSession) -> anyhow::Result<()> {
        decoder.session.ensure_original_host_arena().context(
            "cannot restore exact CPU state while its original Host arena is unavailable; complete cleanup or reload the decoder",
        )
    }

    pub(crate) fn eligible(decoder: &mut NativeDecodeSession) -> anyhow::Result<bool> {
        Ok(Self::missing_source(decoder).is_none() && Self::storage_eligible(decoder)?)
    }

    fn storage_eligible(decoder: &mut NativeDecodeSession) -> anyhow::Result<bool> {
        Ok(decoder.session.device_id().device_type == DeviceType::Cpu
            && decoder.cuda.is_none()
            && decoder.cpu_kv.is_none()
            && decoder.shared_state_pool.is_none()
            && decoder
                .compressed_state
                .required_aliasing_groups()
                .is_empty()
            && decoder.present_to_past.iter().all(|(output, name)| {
                decoder
                    .prefix_window
                    .as_ref()
                    .is_some_and(|binding| binding.contains(name))
                    || decoder
                        .compact_gqa
                        .iter()
                        .any(|compact| compact.past.contains(name))
                    || decoder
                        .state_bindings
                        .get(name)
                        .is_some_and(|binding| binding.exact_cpu_update.is_some())
                    || decoder
                        .compressed_state
                        .transition_for_present(output)
                        .is_some()
            })
            && !decoder.has_semantic_node_state()?)
    }

    pub(crate) fn continuation<'a>(
        &self,
        decoder: &NativeDecodeSession,
        anchor: MaterializedPosition,
        prompt: &'a [TokenId],
    ) -> anyhow::Result<&'a [TokenId]> {
        Self::require_source(decoder)?;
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

    fn missing_source(decoder: &NativeDecodeSession) -> Option<&str> {
        decoder.exact_source_ports.iter().find_map(|name| {
            let ready = decoder.request_bindings.as_ref().is_some_and(|bindings| {
                bindings
                    .inputs
                    .iter()
                    .any(|(port, tensor)| port == name && !tensor.shape.contains(&0))
            });
            (!ready).then_some(name.as_str())
        })
    }

    fn require_source(decoder: &NativeDecodeSession) -> anyhow::Result<()> {
        if let Some(port) = Self::missing_source(decoder) {
            bail!(
                "exact CPU decoder state requires frozen encoder/cross source input '{port}'; bind the original encoder result before capturing or continuing"
            );
        }
        Ok(())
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

    /// Restore the same owner's exact boundary before a speculative branch is
    /// published. The caller still owns proposer rollback and output staging.
    pub(crate) fn restore_unpublished_proposal(
        &self,
        decoder: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        self.restore(decoder, self.identity)
    }

    pub(crate) fn validate_unpublished_extension(
        &self,
        decoder: &NativeDecodeSession,
        base: MaterializedPosition,
        history: &[TokenId],
    ) -> anyhow::Result<()> {
        self.require_owner(decoder)?;
        self.continuation(decoder, base, history)?;
        Ok(())
    }

    fn require_owner(&self, decoder: &NativeDecodeSession) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.origin, &decoder.physical_output_origin),
            "CPU checkpoint belongs to a different decoder; restore on its original physical owner"
        );
        Ok(())
    }

    fn restore(
        &self,
        decoder: &mut NativeDecodeSession,
        identity: Option<NativeConditioningIdentity>,
    ) -> anyhow::Result<()> {
        Self::admit(decoder)?;
        self.require_owner(decoder)?;
        let graph = self.graph.prepare_restore(decoder)?;
        for compact in &decoder.compact_gqa {
            compact.validate_cut(&graph, self.position())?;
        }
        if let Some(prefix) = &decoder.prefix_window {
            prefix.validate_cut(&graph, self.position())?;
        }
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
