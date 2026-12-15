//! Closed Native proposer ownership. Capsules retain their actual funded state.
use super::model::{MtpHeadModel, MtpModel, NativeProposerModel};
use anyhow::Context;

#[derive(Clone)]
pub(crate) enum NativeProposerState {
    None,
    Mtp(crate::native_speculative::NativeMtpState),
    Draft(super::native_proposer::NativeDraftState),
    Eagle(super::native_eagle::NativeEagleState),
}

pub(super) fn mtp_head(model: &MtpModel) -> anyhow::Result<&crate::pipeline::NativeProposerGraph> {
    match &model.session {
        MtpHeadModel::Native(head) => Ok(head),
        MtpHeadModel::Ort(_) => anyhow::bail!(
            "Native proposer ownership found an ORT MTP head; reload the package with a Native head rather than sharing a foreign execution backend"
        ),
    }
}

impl NativeProposerState {
    pub(crate) fn capture(model: Option<&NativeProposerModel>) -> anyhow::Result<Self> {
        match model {
            None => Ok(Self::None),
            Some(NativeProposerModel::Mtp(model)) => Ok(Self::Mtp(model.capture_native_state()?)),
            Some(NativeProposerModel::Eagle(model)) => Ok(Self::Eagle(model.capture_state()?)),
            Some(NativeProposerModel::Draft(model)) => Ok(Self::Draft(model.capture_state().context("capture complete Native draft KV, conditioning, cached logits and kernel state before the first state write")?)),
        }
    }
    pub(crate) fn capture_install_boundary(
        model: Option<&NativeProposerModel>,
    ) -> anyhow::Result<Self> {
        match model {
            Some(NativeProposerModel::Eagle(model)) => {
                Ok(Self::Eagle(model.retain_sealed_boundary()?))
            }
            _ => Self::capture(model),
        }
    }
    pub(crate) fn initial(model: Option<&NativeProposerModel>) -> anyhow::Result<Self> {
        match model {
            None => Ok(Self::None),
            Some(NativeProposerModel::Mtp(model)) => Ok(Self::Mtp(crate::native_speculative::NativeMtpState::private_initial(mtp_head(model)?.initial_execution_state().context("resolve the declared initial Native MTP state without rewinding another logical owner")?))),
            Some(NativeProposerModel::Eagle(model)) => Ok(Self::Eagle(model.initial_state()?)),
            Some(NativeProposerModel::Draft(model)) => Ok(Self::Draft(model.initial_state().context("resolve the complete declared initial Native draft state without changing its current owner")?)),
        }
    }
    pub(crate) fn requires_owner_retention(
        model: Option<&NativeProposerModel>,
    ) -> anyhow::Result<bool> {
        match model {
            None => Ok(false),
            Some(NativeProposerModel::Mtp(model)) => {
                let kernels = mtp_head(model)?.has_semantic_execution_state()?;
                // KV/fixed cells and alignment cursors require a retained owner
                // even when the actual loaded graph kernels are stateless.
                Ok(kernels
                    || model.runtime_config.cache_scope() == crate::MtpCacheScope::AcceptedPrefix
                    || model.runtime_config.kernel_state_lifetime
                        == onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix)
            }
            Some(NativeProposerModel::Eagle(model)) => {
                model.has_semantic_execution_state().map(|_| true)
            }
            Some(NativeProposerModel::Draft(model)) => {
                // Real inventory/health is checked, but absent node state is
                // not a rebuild proof for private KV, logits or conditioning.
                model.has_semantic_execution_state().map(|_| true)
            }
        }
    }
    pub(crate) fn require_supported(model: Option<&NativeProposerModel>) -> anyhow::Result<()> {
        match model {
            None => Ok(()),
            Some(NativeProposerModel::Mtp(model)) => model.require_native_execution_state(),
            Some(NativeProposerModel::Draft(model)) => model.require_execution_state(),
            Some(NativeProposerModel::Eagle(model)) => model.require_execution_state(),
        }
    }
    pub(crate) fn validate(&self, model: Option<&NativeProposerModel>) -> anyhow::Result<()> {
        match (self, model) {
            (Self::None, None) => Ok(()),
            (Self::Mtp(state), Some(NativeProposerModel::Mtp(model))) => {
                model.validate_native_state(state)
            }
            (Self::Eagle(state), Some(NativeProposerModel::Eagle(model))) => {
                model.validate_state(state)
            }
            (Self::Draft(state), Some(NativeProposerModel::Draft(model))) => {
                model.validate_state(state)
            }
            _ => anyhow::bail!(
                "Native proposer inventory differs from its executable boundary; restore the original loaded proposer and its complete capsule instead of replaying tokens"
            ),
        }
    }
    pub(crate) fn restore(&self, model: Option<&NativeProposerModel>) -> anyhow::Result<()> {
        self.validate(model)?;
        match (self, model) {
            (Self::None, None) => Ok(()),
            (Self::Mtp(state), Some(NativeProposerModel::Mtp(model))) => {
                model.restore_native_state(state)
            }
            (Self::Eagle(state), Some(NativeProposerModel::Eagle(model))) => {
                model.restore_state(state)
            }
            (Self::Draft(state), Some(NativeProposerModel::Draft(model))) => {
                model.restore_state(state)
            }
            _ => unreachable!("complete proposer inventory was validated before writes"),
        }
    }
    pub(crate) fn rollback(
        &self,
        model: Option<&NativeProposerModel>,
        operation: &str,
    ) -> anyhow::Result<()> {
        match super::native_state_boundary("proposer state restoration", || self.restore(model)) {
            Ok(()) => Ok(()),
            Err(error) => match super::native_state_boundary("proposer poison recording", || {
                Self::poison(model, format!("{operation}: {error:#}"))
            }) {
                Ok(()) => Err(error),
                Err(poison) => Err(error.context(format!(
                    "could not record Native proposer poison: {poison:#}; reload this model"
                ))),
            },
        }
    }
    pub(crate) fn poison(
        model: Option<&NativeProposerModel>,
        reason: String,
    ) -> anyhow::Result<()> {
        match model {
            None => Ok(()),
            Some(NativeProposerModel::Mtp(model)) => {
                mtp_head(model)?.poison_execution_state(reason)
            }
            Some(NativeProposerModel::Draft(model)) => model.poison_execution_state(reason),
            Some(NativeProposerModel::Eagle(model)) => model.poison_execution_state(reason),
        }
    }
    pub(crate) fn bytes(&self) -> anyhow::Result<u64> {
        match self {
            Self::None => Ok(0),
            Self::Mtp(state) => state.bytes(),
            Self::Draft(state) => state.bytes(),
            Self::Eagle(state) => state.bytes(),
        }
    }
    pub(crate) fn participant_name(&self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Mtp(_) => Some("native.mtp_head"),
            Self::Draft(_) => Some("native.draft"),
            Self::Eagle(_) => Some("native.eagle_head"),
        }
    }
}
#[cfg(test)]
mod tests;

mod portable;
pub(crate) use portable::NativeProposerPortableLayout;

/// A real separately mutable Native MTP participant for cross-participant
/// failure tests. Share the declared seeded fixture and its admission checks;
/// a request-level `None` still runs only the ordinary target.
#[cfg(test)]
pub(super) fn seeded_native_mtp_test_engine() -> anyhow::Result<(tempfile::TempDir, super::Engine)>
{
    let root = tests::fixture()?;
    let engine = tests::engine(root.path())?;
    Ok((root, *engine))
}
