//! Prepared owned numeric payloads. Construction happens before a chain mutates
//! logits, consumes RNG, or changes semantic processor state.
use crate::{ProcessorAllocationRole as Role, ProcessorAllocationScope, ProcessorArray};
use anyhow::Context as _;

/// The small vectors below contain allocation descriptors, never numeric model
/// payloads. Their number is bounded by the configured processor's fixed slots;
/// each vocabulary/history-sized allocation retains its own actual owner.
pub struct ProcessorWorkspace {
    scope: ProcessorAllocationScope,
    constraint: Option<crate::PreparedConstraint>,
    prepared_logits_len: Option<usize>,
    floats: Vec<Option<ProcessorArray<f32>>>,
    indices: Vec<Option<ProcessorArray<usize>>>,
    flags: Vec<Option<ProcessorArray<bool>>>,
    tokens: Vec<Option<ProcessorArray<u32>>>,
}
impl ProcessorWorkspace {
    pub fn empty(scope: &ProcessorAllocationScope) -> Self {
        Self {
            scope: scope.clone(),
            constraint: None,
            prepared_logits_len: None,
            floats: Vec::new(),
            indices: Vec::new(),
            flags: Vec::new(),
            tokens: Vec::new(),
        }
    }
    pub(crate) fn set_constraint(
        &mut self,
        prepared: crate::PreparedConstraint,
        logits_len: usize,
    ) {
        self.constraint = Some(prepared);
        self.prepared_logits_len = Some(logits_len);
    }
    pub(crate) fn validate_prepared_logits_len(&self, logits_len: usize) -> anyhow::Result<()> {
        if let Some(expected) = self.prepared_logits_len {
            anyhow::ensure!(
                expected == logits_len,
                "constraint workspace was prepared for {expected} candidate logits, not {logits_len}; prepare the processor for this exact logits row width"
            );
        }
        Ok(())
    }
    pub(crate) fn take_constraint(&mut self) -> anyhow::Result<crate::PreparedConstraint> {
        self.constraint.take().context("constraint workspace was not prepared or was consumed twice; prepare the same processor step before execution")
    }
    pub fn allocation_scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(crate) fn allocate(
        scope: &ProcessorAllocationScope,
        floats: &[(usize, Role)],
        indices: &[usize],
        flags: &[usize],
        tokens: &[usize],
    ) -> anyhow::Result<Self> {
        let mut workspace = Self::empty(scope);
        workspace
            .floats
            .try_reserve_exact(floats.len())
            .context("prepare processor float allocation descriptors; release memory")?;
        workspace
            .indices
            .try_reserve_exact(indices.len())
            .context("prepare processor index allocation descriptors; release memory")?;
        workspace
            .flags
            .try_reserve_exact(flags.len())
            .context("prepare processor mask allocation descriptors; release memory")?;
        workspace
            .tokens
            .try_reserve_exact(tokens.len())
            .context("prepare processor token allocation descriptors; release memory")?;
        for &(len, role) in floats {
            workspace.floats.push(Some(scope.allocate(len, role)?));
        }
        for &len in indices {
            workspace
                .indices
                .push(Some(scope.allocate(len, Role::Scratch)?));
        }
        for &len in flags {
            workspace
                .flags
                .push(Some(scope.allocate(len, Role::Scratch)?));
        }
        for &len in tokens {
            workspace
                .tokens
                .push(Some(scope.allocate(len, Role::History)?));
        }
        Ok(workspace)
    }
    pub(crate) fn take_floats(&mut self, slot: usize) -> anyhow::Result<ProcessorArray<f32>> {
        self.floats.get_mut(slot).and_then(Option::take).with_context(||format!("processor float workspace slot {slot} was not prepared or was consumed twice; prepare this processor for the same step before execution"))
    }
    pub(crate) fn take_indices(&mut self, slot: usize) -> anyhow::Result<ProcessorArray<usize>> {
        self.indices.get_mut(slot).and_then(Option::take).with_context(||format!("processor index workspace slot {slot} was not prepared or was consumed twice; prepare this processor for the same step before execution"))
    }
    pub(crate) fn take_flags(&mut self, slot: usize) -> anyhow::Result<ProcessorArray<bool>> {
        self.flags.get_mut(slot).and_then(Option::take).with_context(||format!("processor mask workspace slot {slot} was not prepared or was consumed twice; prepare this processor for the same step before execution"))
    }
    pub(crate) fn take_tokens(&mut self, slot: usize) -> anyhow::Result<ProcessorArray<u32>> {
        self.tokens.get_mut(slot).and_then(Option::take).with_context(||format!("processor token workspace slot {slot} was not prepared or was consumed twice; prepare this processor for the same step before execution"))
    }
}
