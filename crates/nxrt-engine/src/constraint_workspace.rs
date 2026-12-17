//! Uncommitted constraint replacements. Preparation owns new capacity without
//! publishing it, so a later stage's refusal releases every candidate.
use crate::{
    ProcessorAllocationScope, logits::ProcessorContext, processor_memory::PendingProcessorArray,
};
use anyhow::Context as _;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub(crate) struct ConstraintOwnerIdentity;
pub struct PreparedConstraint {
    scope: ProcessorAllocationScope,
    fingerprint: [u8; 32],
    identity: Option<Arc<ConstraintOwnerIdentity>>,
    history: Option<PendingProcessorArray<u32>>,
    consumed: bool,
    successor: Option<(usize, usize)>,
    content_capacity: Option<crate::response_constraint::PreparedContentCapacity>,
}
pub(crate) fn fingerprint(context: &ProcessorContext) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(context.prompt_tokens.len().to_le_bytes());
    for token in context.prompt_tokens {
        hash.update(token.to_le_bytes());
    }
    hash.update(context.generated_tokens.len().to_le_bytes());
    for token in context.generated_tokens {
        hash.update(token.to_le_bytes());
    }
    hash.update(context.generated_text.len().to_le_bytes());
    hash.update(context.generated_text.as_bytes());
    hash.update(context.step.to_le_bytes());
    hash.finalize().into()
}
impl PreparedConstraint {
    pub fn empty(context: &ProcessorContext, scope: &ProcessorAllocationScope) -> Self {
        Self {
            scope: scope.clone(),
            fingerprint: fingerprint(context),
            identity: None,
            history: None,
            consumed: false,
            successor: None,
            content_capacity: None,
        }
    }
    /// Reserve for one authored quantum without pretending its yet-unknown
    /// selected token is already part of the prepared context.
    pub(crate) fn for_successor(mut self, context: &ProcessorContext) -> Self {
        self.successor = Some((context.generated_tokens.len(), context.step));
        self
    }
    pub(crate) fn bind_successor(&mut self, context: &ProcessorContext) -> anyhow::Result<()> {
        let (length, step) = self.successor.context("completion proof was not prepared for an authored quantum; prepare before invoking Native")?;
        anyhow::ensure!(
            !self.consumed
                && context.generated_tokens.len() >= length
                && context.generated_tokens.len() - length <= 1,
            "completion proof permits at most one appended token; validate the authored quantum before completing its grammar"
        );
        let prefix = ProcessorContext {
            generated_tokens: &context.generated_tokens[..length],
            step,
            ..*context
        };
        anyhow::ensure!(
            self.fingerprint == fingerprint(&prefix)
                && Some(context.step) == step.checked_add(context.generated_tokens.len() - length),
            "completion proof history/text differs from the prepared quantum prefix; keep the response cursor immutable until Native returns"
        );
        self.fingerprint = fingerprint(context);
        self.successor = None;
        Ok(())
    }
    pub(crate) fn with_content_capacity(
        mut self,
        capacity: crate::response_constraint::PreparedContentCapacity,
    ) -> Self {
        self.content_capacity = Some(capacity);
        self
    }
    pub(crate) fn take_content_capacity(
        &mut self,
    ) -> anyhow::Result<crate::response_constraint::PreparedContentCapacity> {
        anyhow::ensure!(
            self.consumed,
            "nested content capacity requires a validated outer history proof; consume the prepared lazy constraint first"
        );
        self.content_capacity.take().context("lazy JSON content history capacity was not pre-admitted; prepare its outer constraint before decoder/parser mutation")
    }
    pub fn allocation_scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(crate) fn with_history(
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
        identity: Arc<ConstraintOwnerIdentity>,
        history: Option<PendingProcessorArray<u32>>,
    ) -> Self {
        let mut prepared = Self::empty(context, scope);
        prepared.identity = Some(identity);
        prepared.history = history;
        prepared
    }
    pub fn validate_context(&self, context: &ProcessorContext) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.consumed && self.successor.is_none() && self.fingerprint == fingerprint(context),
            "prepared constraint belongs to different or already-consumed history/text/step; prepare this exact context before computing a mask"
        );
        Ok(())
    }
    pub fn begin(&mut self, context: &ProcessorContext) -> anyhow::Result<()> {
        self.validate_context(context)?;
        self.consumed = true;
        Ok(())
    }
    pub(crate) fn take_history(
        &mut self,
        context: &ProcessorContext,
        identity: &Arc<ConstraintOwnerIdentity>,
    ) -> anyhow::Result<Option<PendingProcessorArray<u32>>> {
        self.validate_context(context)?;
        anyhow::ensure!(
            self.identity
                .as_ref()
                .is_some_and(|source| Arc::ptr_eq(source, identity)),
            "prepared committed history belongs to another constraint; prepare this constraint's exact context before computing a mask"
        );
        self.begin(context)?;
        Ok(self.history.take())
    }
}
