//! Uncommitted constraint replacements. Preparation owns new capacity without
//! publishing it, so a later stage's refusal releases every candidate.
use crate::{ProcessorAllocationScope, ProcessorArray, logits::ProcessorContext};
use anyhow::Context as _;
use sha2::{Digest, Sha256};
use std::sync::Arc;

pub(crate) struct ConstraintOwnerIdentity;
pub struct PreparedConstraint {
    scope: ProcessorAllocationScope,
    fingerprint: [u8; 32],
    identity: Option<Arc<ConstraintOwnerIdentity>>,
    history: Option<ProcessorArray<u32>>,
    consumed: bool,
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
        }
    }
    pub fn allocation_scope(&self) -> &ProcessorAllocationScope {
        &self.scope
    }
    pub(crate) fn with_history(
        context: &ProcessorContext,
        scope: &ProcessorAllocationScope,
        identity: Arc<ConstraintOwnerIdentity>,
        history: Option<ProcessorArray<u32>>,
    ) -> Self {
        let mut prepared = Self::empty(context, scope);
        prepared.identity = Some(identity);
        prepared.history = history;
        prepared
    }
    pub fn validate_context(&self, context: &ProcessorContext) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.consumed && self.fingerprint == fingerprint(context),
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
    ) -> anyhow::Result<Option<ProcessorArray<u32>>> {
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
