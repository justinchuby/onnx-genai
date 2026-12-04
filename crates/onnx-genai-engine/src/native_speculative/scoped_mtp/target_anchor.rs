use crate::native_decode::{NativeDecodeSession, NativePastSnapshot, NativeReplayBoundary};
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
    TokenId,
};
use anyhow::Context;
use std::{mem::size_of, rc::Rc, sync::Arc};

struct HistoryOwner {
    values: crate::native_file_publication::NativeFilePayload<ProcessorArray<TokenId>>,
}
#[derive(Clone)]
pub(super) struct FrozenMtpHistory(Rc<HistoryOwner>);
impl FrozenMtpHistory {
    pub(super) fn copy(
        scope: &ProcessorAllocationScope,
        values: &[TokenId],
    ) -> anyhow::Result<Self> {
        let mut owned = scope.allocate(values.len(), ProcessorAllocationRole::SemanticState)
            .context("admit and allocate the actual MTP input-history payload before any replay mutation")?;
        owned.as_mut_slice().copy_from_slice(values);
        Ok(Self(Rc::new(HistoryOwner {
            values: crate::native_file_publication::NativeFilePayload::new(owned, None),
        })))
    }
    pub(super) fn read_imported(
        reader: &mut impl std::io::Read,
        scope: &ProcessorAllocationScope,
        count: usize,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Self> {
        publication.verify_scope(scope)?;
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
        Ok(Self(Rc::new(HistoryOwner { values })))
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
        Ok(u64::try_from(payload)?)
    }
}

/// No proposer capsule is nested here: that would retain this same MTP owner
/// through NativeRetainedExecution and create a cycle. All new snapshot copies
/// have their own intrinsic payload authority; the coarse legacy quota
/// funds only the target's explicitly reported nonsemantic snapshot payload.
pub(super) struct MtpTargetAnchor {
    state: AnchorState,
    history: FrozenMtpHistory,
    physical_origin: Arc<()>,
    loaded_identity: Option<[u8; 32]>,
    captured_legacy: Option<u64>,
    // Last: actual captured backing drops before this coarse legacy payload lease.
    legacy_copy: Option<ProcessorExternalAdmission>,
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
    ) -> anyhow::Result<Rc<Self>> {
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
        // This is coarse numeric payload coverage, not a wrapper/Rc charge or hard RSS bound.
        // Some managed CPU backing is conservatively covered twice by the legacy contract.
        let mut legacy_copy = if legacy == 0 {
            None
        } else {
            Some(
                scope
                    .reserve_external(legacy, ProcessorAllocationRole::SemanticState)
                    .context(
                        "admit the reported legacy numeric target copy before snapshot capture",
                    )?,
            )
        };
        let state = target.capture_replay_boundary().context(
            "capture the actual target-only MTP replay anchor without changing its kernels/KV/cursor")?;
        let actual = state.copied_reservation_bytes()?;
        anyhow::ensure!(
            actual <= legacy,
            "MTP target-anchor actual legacy payload {actual} exceeds its prepared {legacy} bytes; preserve the original target and correct its snapshot inventory"
        );
        if let Some(lease) = legacy_copy.as_mut() {
            lease.shrink_to(actual);
        }
        Ok(Rc::new(Self {
            state: AnchorState::Captured(state),
            history,
            physical_origin: Arc::clone(target.physical_output_origin()),
            loaded_identity: target.state_identity,
            captured_legacy: Some(actual),
            legacy_copy,
        }))
    }

    pub(super) fn imported(
        target: &NativeDecodeSession,
        state: super::portable::ImportedAnchor,
        history: FrozenMtpHistory,
    ) -> anyhow::Result<Rc<Self>> {
        let state = state.into_state(target)?;
        anyhow::ensure!(
            history.values().len() == state.len(),
            "MTP imported target anchor history/cursor disagree; reject the complete frame"
        );
        Ok(Rc::new(Self {
            state: AnchorState::Imported(state),
            history,
            physical_origin: Arc::clone(target.physical_output_origin()),
            loaded_identity: target.state_identity,
            captured_legacy: None,
            legacy_copy: None,
        }))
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
        anyhow::ensure!(
            self.captured_legacy.unwrap_or(0)
                <= self.legacy_copy.as_ref().map_or(0, |lease| lease.bytes()),
            "MTP target-anchor legacy payload exceeds its original admission; restore an intact owning participant"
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
            .checked_add(history)
            .context("MTP target-anchor retained charge overflows")
    }
}
