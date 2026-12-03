use crate::pipeline::{NativeGraphExecutionState, NativeProposerGraph};
use anyhow::Context;
use onnx_genai_metadata::MtpKernelStateLifetime;

/// The one prepared finish state preserves the distinction between an accepted
/// input stream and a successful proposal-attempt stream. No history parent
/// chain is retained: these are just this transaction's start/end capsules.
pub(super) enum ReplayKernelFinish {
    AcceptedPrefix,
    RestoreInitial(NativeGraphExecutionState),
    RestoreAttempt(NativeGraphExecutionState),
}
impl ReplayKernelFinish {
    /// Called after the full proposal and before any accepted-prefix replay.
    /// Every fallible capture occurs while the caller still owns its complete
    /// pre-proposal target/private/kernel undo and before publication.
    pub(super) fn prepare(
        head: &NativeProposerGraph,
        lifetime: MtpKernelStateLifetime,
        initial: &NativeGraphExecutionState,
    ) -> anyhow::Result<Self> {
        Ok(match lifetime {
            MtpKernelStateLifetime::AcceptedPrefix => Self::AcceptedPrefix,
            MtpKernelStateLifetime::ProposalLocal => Self::RestoreInitial(initial.clone()),
            MtpKernelStateLifetime::SessionRetained => Self::RestoreAttempt(
                head.capture_execution_state().context(
                    "retain the actual full-attempt MTP kernel stream before replaying accepted private inputs; abort the complete prepared proposal if admission fails",
                )?,
            ),
        })
    }
    pub(super) fn begin(
        &self,
        head: &NativeProposerGraph,
        actual_before: &NativeGraphExecutionState,
    ) -> anyhow::Result<()> {
        let start = match self {
            Self::RestoreInitial(initial) => initial,
            Self::AcceptedPrefix | Self::RestoreAttempt(_) => actual_before,
        };
        head.restore_execution_state(start).context(
            "restore the real MTP kernel replay start before any accepted head forward; abort the complete target/private/kernel transaction on failure",
        )
    }
    /// Called only after actual accepted inputs have been re-executed from the
    /// exact private base with their recorded proposal seed/HC carry. Replay
    /// forwards remain real execution observations; restoring the finish state
    /// does not subtract work or fabricate an acceptance counter.
    pub(super) fn finish(self, head: &NativeProposerGraph) -> anyhow::Result<()> {
        match self {
            Self::AcceptedPrefix => Ok(()),
            Self::RestoreInitial(initial) => head.restore_execution_state(&initial).context(
                "close proposal-local MTP kernels after accepted private replay; preserve complete undo until this succeeds",
            ),
            Self::RestoreAttempt(attempt) => head.restore_execution_state(&attempt).context(
                "restore the successful full-attempt MTP kernel stream after private accepted replay; preserve complete undo instead of advancing the stream twice",
            ),
        }
    }
}
