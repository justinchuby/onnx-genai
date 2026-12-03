use super::funded_owner::FundedRc;
use crate::native_decode::{NativeDecodeSession, NativePastSnapshot, NativeReplayBoundary};
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
    TokenId,
};
use anyhow::Context;
use std::{mem::size_of, rc::Rc, sync::Arc};

struct HistoryOwner {
    values: crate::native_file_publication::NativeFilePayload<ProcessorArray<TokenId>>,
    // Last: both the typed history payload/header die before their admission.
    header: Rc<ProcessorExternalAdmission>,
}
#[derive(Clone)]
pub(super) struct FrozenMtpHistory(FundedRc<HistoryOwner>);
impl FrozenMtpHistory {
    pub(super) fn copy(
        scope: &ProcessorAllocationScope,
        values: &[TokenId],
    ) -> anyhow::Result<Self> {
        let header_bytes = size_of::<HistoryOwner>()
            .checked_add(2 * size_of::<usize>())
            .context("MTP history owner envelope overflows; shorten the prefix")?;
        let header = scope.reserve_external(u64::try_from(header_bytes)?, ProcessorAllocationRole::SemanticState)
            .context("admit MTP immutable input-history owner before copying; release Host headroom or shorten retained history")?;
        let mut owned = scope.allocate(values.len(), ProcessorAllocationRole::SemanticState)
            .context("admit and allocate the actual MTP input-history payload before any replay mutation")?;
        owned.as_mut_slice().copy_from_slice(values);
        Ok(Self({
            let owner_credit = Rc::new(header);
            FundedRc::new(
                owner_credit.clone(),
                HistoryOwner {
                    values: crate::native_file_publication::NativeFilePayload::new(owned, None),
                    header: owner_credit,
                },
            )?
        }))
    }
    pub(super) fn read_imported(
        reader: &mut impl std::io::Read,
        scope: &ProcessorAllocationScope,
        count: usize,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Self> {
        publication.verify_scope(scope)?;
        let header = scope
            .reserve_external(
                u64::try_from(size_of::<HistoryOwner>() + 2 * size_of::<usize>())?,
                ProcessorAllocationRole::SemanticState,
            )
            .context("admit imported MTP immutable history owner before reading")?;
        let mut values = crate::native_file_publication::NativeFilePayload::new(
            scope.allocate(count, ProcessorAllocationRole::SemanticState)?,
            Some(publication),
        );
        for value in values.as_mut_slice() {
            let mut bytes = [0; 4];
            reader
                .read_exact(&mut bytes)
                .context("read complete Native MTP actual replay history")?;
            *value = TokenId::from_le_bytes(bytes);
        }
        Ok(Self({
            let owner_credit = Rc::new(header);
            FundedRc::new(
                owner_credit.clone(),
                HistoryOwner {
                    values,
                    header: owner_credit,
                },
            )?
        }))
    }
    pub(super) fn values(&self) -> &[TokenId] {
        self.0.values.as_slice()
    }
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        let payload = self
            .values()
            .len()
            .checked_mul(size_of::<TokenId>())
            .context("MTP history payload size overflows; shorten retained history")?;
        u64::try_from(payload)?
            .checked_add(self.0.header.bytes())
            .context("MTP history retained charge overflows")
    }
}

/// No proposer capsule is nested here: that would retain this same MTP owner
/// through NativeRetainedExecution and create a cycle. All new snapshot copies
/// have their own intrinsic metadata/payload authority; the one legacy quota
/// funds only the target's explicitly reported nonsemantic snapshot payload.
pub(super) struct MtpTargetAnchor {
    state: AnchorState,
    history: FrozenMtpHistory,
    physical_origin: Arc<()>,
    loaded_identity: Option<[u8; 32]>,
    wrapper_bytes: u64,
    captured_legacy: Option<u64>,
    // Last: target backing, history and both identity references drop first.
    envelope_and_legacy_copy: Rc<ProcessorExternalAdmission>,
}
// Imported snapshots already carry the sealed decoder proof from portable
// preflight. Captured snapshots carry the same-decoder immutable-map proof.
enum AnchorState {
    Captured(NativeReplayBoundary),
    Imported(NativePastSnapshot),
}
impl AnchorState {
    fn state(&self) -> &NativePastSnapshot {
        match self {
            Self::Captured(boundary) => boundary.state(),
            Self::Imported(state) => state,
        }
    }
}
impl MtpTargetAnchor {
    pub(super) fn capture(
        target: &mut NativeDecodeSession,
        values: &[TokenId],
    ) -> anyhow::Result<FundedRc<Self>> {
        anyhow::ensure!(
            values.len() == target.current_len(),
            "MTP anchor history has {} inputs but the actual target cursor is {}; retain the real materialized prefix rather than emitted/turn counters",
            values.len(),
            target.current_len()
        );
        // Obtain the actual target's bound scope, including its process policy.
        // A governor id alone does not prove identical ProcessMemoryManager:
        // do not accept an arbitrary caller/head scope and compare only that id.
        let scope = target.semantic_payload_scope()?.clone();
        let history = FrozenMtpHistory::copy(&scope, values)?;
        let legacy = target.snapshot_reservation_bytes()?;
        // The sealed NativePastSnapshot capture factory already funds its own
        // inline header. Charge only this new wrapper plus its Rc header here.
        let wrapper = size_of::<Self>().checked_sub(NativePastSnapshot::descriptor_header_bytes())
            .and_then(|bytes| bytes.checked_add(2 * size_of::<usize>()))
            .context("MTP target-anchor wrapper geometry is inconsistent; preserve the sealed snapshot-header proof")?;
        let wrapper_bytes = u64::try_from(wrapper)?;
        let complete = legacy
            .checked_add(wrapper_bytes)
            .context("MTP target replay anchor quota overflows; shorten the retained prefix")?;
        let mut envelope_and_legacy_copy = scope.reserve_external(complete, ProcessorAllocationRole::SemanticState)
            .context("admit target-only MTP replay anchor wrapper and reported legacy copy before snapshot allocation; release Host headroom")?;
        let state = target.capture_replay_boundary().context(
            "capture the actual target-only MTP replay anchor without changing its kernels/KV/cursor")?;
        let actual = state
            .copied_reservation_bytes()?
            .checked_add(wrapper_bytes)
            .context("MTP target-anchor actual quota overflows after capture")?;
        anyhow::ensure!(
            actual <= envelope_and_legacy_copy.bytes(),
            "MTP target-anchor actual copy {actual} exceeds its prepared {} bytes; keep the original target and correct its snapshot inventory",
            envelope_and_legacy_copy.bytes()
        );
        envelope_and_legacy_copy.shrink_to(actual);
        Ok({
            let owner_credit = Rc::new(envelope_and_legacy_copy);
            FundedRc::new_with_embedded_snapshot(
                owner_credit.clone(),
                Self {
                    state: AnchorState::Captured(state),
                    history,
                    physical_origin: Arc::clone(target.physical_output_origin()),
                    loaded_identity: target.state_identity,
                    wrapper_bytes,
                    captured_legacy: Some(actual - wrapper_bytes),
                    envelope_and_legacy_copy: owner_credit,
                },
            )?
        })
    }
    pub(super) fn imported(
        target: &NativeDecodeSession,
        state: super::portable::ImportedAnchor,
        history: FrozenMtpHistory,
    ) -> anyhow::Result<FundedRc<Self>> {
        let state = state.into_state(target)?;
        anyhow::ensure!(
            history.values().len() == state.len(),
            "MTP imported target anchor history/cursor disagree; reject the complete frame"
        );
        let bytes = size_of::<Self>()
            .checked_sub(NativePastSnapshot::descriptor_header_bytes())
            .and_then(|n| n.checked_add(2 * size_of::<usize>()))
            .context("MTP imported target anchor envelope overflows")?;
        let wrapper_bytes = u64::try_from(bytes)?;
        let envelope_and_legacy_copy = target.semantic_payload_scope()?.reserve_external(wrapper_bytes, ProcessorAllocationRole::SemanticState)
            .context("admit imported MTP target anchor envelope; decoded snapshot retains its own payload/metadata grants")?;
        Ok({
            let owner_credit = Rc::new(envelope_and_legacy_copy);
            FundedRc::new_with_embedded_snapshot(
                owner_credit.clone(),
                Self {
                    state: AnchorState::Imported(state),
                    history,
                    physical_origin: Arc::clone(target.physical_output_origin()),
                    loaded_identity: target.state_identity,
                    wrapper_bytes,
                    captured_legacy: None,
                    envelope_and_legacy_copy: owner_credit,
                },
            )?
        })
    }
    /// Validation is read-only. The full MTP transaction must already own its
    /// complete live-target/private/kernel undo before it performs any restore.
    pub(super) fn validate_for_target(
        &self,
        target: &mut NativeDecodeSession,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            Arc::ptr_eq(&self.physical_origin, target.physical_output_origin())
                && self.loaded_identity == target.state_identity,
            "MTP replay anchor belongs to another actual target/provider; restore the original complete owner before replaying"
        );
        anyhow::ensure!(
            self.history.values().len() == self.state.state().len(),
            "MTP replay anchor cursor/history disagree; discard the damaged participant instead of synthesizing a prefix"
        );
        if let Some(legacy) = self.captured_legacy {
            anyhow::ensure!(
                legacy
                    == match &self.state {
                        AnchorState::Captured(boundary) => boundary.copied_reservation_bytes()?,
                        AnchorState::Imported(state) => state.reservation_bytes()?,
                    },
                "MTP captured target legacy quota no longer matches its actual backing"
            );
        }
        let required = self
            .captured_legacy
            .unwrap_or(0)
            .checked_add(self.wrapper_bytes)
            .context("MTP target-anchor funding geometry overflows")?;
        anyhow::ensure!(
            required <= self.envelope_and_legacy_copy.bytes(),
            "MTP target-anchor backing exceeds its original admission; restore an intact funded participant"
        );
        target.validate_past_snapshot(self.state.state())
    }
    pub(super) fn state(&self) -> &NativePastSnapshot {
        self.state.state()
    }
    pub(super) fn restore_complete(&self, target: &mut NativeDecodeSession) -> anyhow::Result<()> {
        self.validate_for_target(target)?;
        match &self.state {
            AnchorState::Captured(boundary) => target.restore_replay_boundary(boundary),
            AnchorState::Imported(state) => target.restore_past_snapshot(state),
        }
    }
    pub(super) fn history(&self) -> &FrozenMtpHistory {
        &self.history
    }
    pub(super) fn retained_bytes(&self) -> anyhow::Result<u64> {
        // Payload already appears in state.retained_bytes; do not count its
        // matching legacy admission a second time. This is a logical retained
        // charge, not unique process RSS when history/backing is shared.
        let history = self.history.retained_bytes()?;
        self.state
            .state()
            .retained_bytes()?
            .checked_add(self.wrapper_bytes)
            .and_then(|bytes| bytes.checked_add(history))
            .context("MTP target-anchor retained charge overflows")
    }
}

impl super::funded_owner::EmbeddedSnapshot for MtpTargetAnchor {
    fn inline_snapshot(&self) -> &NativePastSnapshot {
        self.state.state()
    }
}
