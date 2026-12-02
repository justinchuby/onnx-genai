//! Portable files for complete admitted generic Native CPU workflows.
use super::*;
use crate::pipeline::{WorkflowStateFileLimits, WorkflowStateFileSummary};

impl Engine {
    fn require_workflow_file_backend(&self) -> anyhow::Result<()> {
        self.require_workflow_execution_admitted()?;
        anyhow::ensure!(
            !self.holds_decode_core() && self.decode_backend == EngineDecodeBackend::Native,
            "generic workflow state files require an interpreted Native CPU workflow; use the Native decoder file API for decode-core packages"
        );
        Ok(())
    }
    /// Write one finite checksummed workflow file. A caller must stage the
    /// writer and atomically publish it; an I/O failure can leave partial bytes.
    /// Logical tokens are observed Engine accounting, never a guessed KV cursor.
    pub fn write_workflow_session_state(
        &self,
        session: SessionId,
        writer: &mut impl std::io::Write,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<WorkflowStateFileSummary> {
        self.require_workflow_file_backend()?;
        let tokens = *self.workflow_sessions.get(&session).with_context(|| format!(
            "cannot write workflow session {session}: destination is absent; create the session first"))?;
        self.workflow.write_session_file(
            &session.to_string(),
            tokens,
            writer,
            limits,
            &self.processor_allocation_scope()?,
        )
    }
    /// Restore a complete finite file across compatible Engine instances. Every
    /// manifest/payload/checksum/EOF and admission check precedes publication.
    /// Local destination incarnation is minted by the version authority; file
    /// data never supplies version/origin authority or a physical KV position.
    pub fn restore_workflow_session_state(
        &mut self,
        target: SessionId,
        reader: &mut impl std::io::Read,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<WorkflowStateFileSummary> {
        self.require_workflow_file_backend()?;
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&target),
            "cannot restore workflow session {target}: destination is absent; create it first"
        );
        let scope = self.processor_allocation_scope()?;
        let summary = self
            .workflow
            .restore_session_file(&target.to_string(), reader, limits, &scope)
            .with_context(|| {
                format!("restore complete workflow file into session {target} before publication")
            })?;
        // The exclusive Engine borrow retains this already-existing entry.
        *self
            .workflow_sessions
            .get_mut(&target)
            .expect("exclusive restore retains destination session") = summary.logical_tokens;
        Ok(summary)
    }
}
