//! Portable files for complete admitted generic Native CPU workflows.
use super::*;
use crate::pipeline::{WorkflowStateFileLimits, WorkflowStateFileSummary};
use std::io::{Seek, Write};

impl Engine {
    pub(super) fn workflow_file_identity(&self) -> anyhow::Result<[u8; 32]> {
        self.require_workflow_execution_admitted()?;
        anyhow::ensure!(
            !self.holds_decode_core() && self.decode_backend == EngineDecodeBackend::Native,
            "generic workflow state files require an interpreted Native CPU workflow; use the Native decoder file API for decode-core packages"
        );
        self.workflow.portable_identity()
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
        self.workflow_file_identity()?;
        let tokens = *self.workflow_sessions.get(&session).with_context(|| format!(
            "cannot write workflow session {session}: source is absent; create the session first"))?;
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
        self.workflow_file_identity()?;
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

    /// Move a committed Native workflow session into an existing session on
    /// a compatible engine, replacing the target. Owner-affine snapshots
    /// never cross engines: the transfer uses a bounded portable capsule in
    /// a private temporary file.
    ///
    /// If export or destination restore fails, neither session is removed
    /// or replaced. After destination publication, a source-close error
    /// leaves the destination committed and reports that cleanup is required.
    pub fn migrate_workflow_session_state(
        &mut self,
        source: SessionId,
        destination: &mut Self,
        target: SessionId,
        limits: WorkflowStateFileLimits,
    ) -> anyhow::Result<WorkflowStateFileSummary> {
        self.workflow_file_identity()?;
        destination.workflow_file_identity()?;
        anyhow::ensure!(
            destination.workflow_sessions.contains_key(&target),
            "cannot migrate workflow session {source}: destination session {target} is absent; create it first"
        );
        let mut capsule = tempfile::tempfile().context(
            "open a private temporary workflow migration capsule; check temporary disk access and capacity",
        )?;
        self.write_workflow_session_state(source, &mut capsule, limits)
            .with_context(|| format!("export workflow session {source} for migration"))?;
        capsule
            .flush()
            .context("flush staged workflow migration capsule before destination restore")?;
        capsule
            .rewind()
            .context("rewind staged workflow migration capsule before destination restore")?;
        let summary = destination
            .restore_workflow_session_state(target, &mut capsule, limits)
            .with_context(|| format!("migrate workflow session {source} into destination {target}; source remains open until destination commit"))?;
        // Release scratch storage before attempting the independently fallible source cleanup.
        drop(capsule);
        self.close_session(source).with_context(|| {
            format!(
                "workflow migration committed destination session {target}, but source session {source} could not be closed; use the destination and resolve source cleanup without retrying migration"
            )
        })?;
        Ok(summary)
    }
}
