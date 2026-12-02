use super::*;

/// The private tensors and semantic kernels have separate declared lifetimes.
/// Every proposal closes its local tensor cache. Only an explicit retained
/// kernel stream survives a successful proposal; transaction abort still uses
/// the actual saved kernel capsule.
pub(crate) struct NativeScopedMtpProposer {
    inner: MtpProposer<'static, MtpEmbedder, MtpLmHead>,
    head: std::sync::Arc<crate::pipeline::NativeProposerGraph>,
    initial: crate::pipeline::NativeGraphExecutionState,
    lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
}
impl NativeScopedMtpProposer {
    pub(crate) fn new(
        inner: MtpProposer<'static, MtpEmbedder, MtpLmHead>,
        head: std::sync::Arc<crate::pipeline::NativeProposerGraph>,
        config: &crate::config::ResolvedMtpConfig,
    ) -> anyhow::Result<Self> {
        config.require_native_closed_state()?;
        let lifetime = config.kernel_state_lifetime;
        let initial = head.initial_execution_state()?;
        Ok(Self {
            inner,
            head,
            initial,
            lifetime,
        })
    }
    fn restore_failed_proposal(
        &self,
        saved: &crate::pipeline::NativeGraphExecutionState,
        error: anyhow::Error,
    ) -> anyhow::Error {
        match self.head.restore_execution_state(saved) {
            Ok(()) => error.context(
                "Native MTP proposal failed; its actual pre-proposal kernel boundary was restored",
            ),
            Err(undo) => {
                let reason = format!(
                    "Native MTP proposal failed: {error:#}; actual kernel rollback also failed: {undo:#}"
                );
                match self.head.poison_execution_state(reason) {
                    Ok(()) => error.context(format!("Native MTP kernel rollback failed: {undo:#}; reload this proposer before retrying")),
                    Err(poison) => error.context(format!("Native MTP rollback failed: {undo:#}; recording its poison also failed: {poison:#}; reload this proposer")),
                }
            }
        }
    }
}
impl SpeculativeProposer for NativeScopedMtpProposer {
    fn propose(
        &mut self,
        context: &SpeculativeProposerContext<'_>,
    ) -> anyhow::Result<SpeculativeProposal> {
        let saved = self.head.capture_execution_state()?;
        let local = self.lifetime == onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal;
        let mut result = (|| {
            if local {
                self.head.restore_execution_state(&self.initial)?;
            }
            self.inner.propose(context)
        })();
        // All cleanup operations execute, even if the provider/proposal failed.
        let private_close = self.inner.rewind(context.context_tokens);
        let kernel_close = if local {
            self.head.restore_execution_state(&self.initial)
        } else {
            Ok(())
        };
        if let Err(close) = private_close {
            result = Err(match result {
                Ok(_) => close,
                Err(error) => error.context(format!(
                    "closing MTP proposal-local tensors also failed: {close:#}"
                )),
            });
        }
        if let Err(close) = kernel_close {
            result = Err(match result {
                Ok(_) => close,
                Err(error) => error.context(format!(
                    "restoring MTP proposal-local kernels also failed: {close:#}"
                )),
            });
        }
        result.map_err(|error| self.restore_failed_proposal(&saved, error))
    }
    fn accept(
        &mut self,
        context: &crate::speculative::SpeculativeAcceptContext<'_>,
    ) -> anyhow::Result<()> {
        self.inner.accept(context)
    }
    fn rewind(&mut self, tokens: &[TokenId]) -> anyhow::Result<()> {
        self.inner.rewind(tokens)?;
        if self.lifetime == onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal {
            self.head.restore_execution_state(&self.initial)?;
        }
        Ok(())
    }
    fn name(&self) -> &str {
        self.inner.name()
    }
}
