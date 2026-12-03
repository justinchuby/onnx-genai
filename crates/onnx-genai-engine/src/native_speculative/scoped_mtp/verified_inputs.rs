use super::target_anchor::MtpTargetAnchor;
use crate::{TokenId, native_decode::NativeDecodeSession};
use anyhow::Context;

/// Borrowed proof is valid only while the caller retains the exact admitted
/// history and proposal trace. The controller copies persistent history using
/// its actual scope before releasing the proposal's scratch backing.
pub(super) struct VerifiedMtpInputs<'a> {
    inputs: &'a [TokenId],
    first_position: usize,
}
impl<'a> VerifiedMtpInputs<'a> {
    pub(super) fn from_target(
        anchor: &MtpTargetAnchor,
        target: &mut NativeDecodeSession,
        history: &'a [TokenId],
        actually_forwarded: &[TokenId],
    ) -> anyhow::Result<Self> {
        anchor.validate_for_target(target)?;
        let start = anchor.history().values().len();
        let materialized = target.current_len();
        anyhow::ensure!(
            materialized <= history.len() && history.len() - materialized <= 1,
            "MTP verifier history and actual target cursor disagree; preserve explicit final-selected-token lag"
        );
        anyhow::ensure!(
            start <= materialized && history[..start] == *anchor.history().values(),
            "MTP target branch does not extend its exact prepared anchor history; abort all proposal participants"
        );
        let proposed_end = start
            .checked_add(actually_forwarded.len())
            .context("actual MTP head input trace overflows; shorten proposal width")?;
        // Intersect two actual physical traces. In particular, the last draft
        // prediction is not a head input merely because the target accepted it.
        let end = materialized.min(proposed_end);
        let inputs = &history[start..end];
        anyhow::ensure!(
            inputs == &actually_forwarded[..inputs.len()],
            "verified MTP branch differs from the actual head input trace; replay from the complete anchor instead of retaining the rejected branch"
        );
        Ok(Self {
            inputs,
            first_position: start,
        })
    }
    pub(super) fn inputs(&self) -> &[TokenId] {
        self.inputs
    }
    pub(super) fn first_position(&self) -> usize {
        self.first_position
    }
}
