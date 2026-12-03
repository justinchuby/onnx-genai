//! Portable codecs for exactly the independently loaded Native proposer.
use super::*;
use crate::native_decode::NativeStateFileLimits;
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
#[serde(
    tag = "kind",
    content = "state",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub(crate) enum NativeProposerPortableLayout {
    None,
    Eagle(crate::engine::native_eagle::NativeEaglePortableLayout),
    Mtp(crate::native_speculative::NativeMtpPortableLayout),
    Draft(crate::engine::native_proposer::NativeDraftPortableLayout),
}
pub(crate) enum ValidatedNativeProposerPortableLayout<'a> {
    None,
    Eagle(crate::engine::native_eagle::ValidatedNativeEaglePortableLayout),
    Mtp(crate::native_speculative::ValidatedNativeMtpPortableLayout<'a>),
    Draft(crate::engine::native_proposer::ValidatedNativeDraftPortableLayout),
}
impl NativeProposerPortableLayout {
    pub(crate) fn payload_bytes(&self) -> anyhow::Result<u64> {
        match self {
            Self::None => Ok(0),
            Self::Eagle(layout) => layout.payload_bytes(),
            Self::Mtp(layout) => layout.payload_bytes(),
            Self::Draft(layout) => layout.payload_bytes(),
        }
    }
    pub(crate) fn validate_history(&self, history: &[crate::TokenId]) -> anyhow::Result<()> {
        if let Self::Mtp(layout) = self {
            layout.validate_history(history)?;
        }
        if let Self::Eagle(layout) = self {
            anyhow::ensure!(
                layout.materialized_tokens() <= history.len(),
                "Native EAGLE private cursor exceeds complete logical history; restore the intact target/proposer frame"
            );
        }
        if let Self::Draft(layout) = self {
            anyhow::ensure!(
                layout.materialized_tokens() <= history.len(),
                "Native Draft portable cursor {} exceeds logical history {}; restore its complete accepted boundary rather than synthesizing missing prefix state",
                layout.materialized_tokens(),
                history.len()
            );
        }
        Ok(())
    }
}
impl NativeProposerState {
    pub(crate) fn require_portable_supported(
        model: Option<&NativeProposerModel>,
    ) -> anyhow::Result<()> {
        if let Some(NativeProposerModel::Eagle(model)) = model {
            model.require_portable_state()
        } else {
            Self::require_supported(model)
        }
    }

    pub(crate) fn validate_history(&self, history: &[crate::TokenId]) -> anyhow::Result<()> {
        if let Self::Mtp(state) = self {
            state.validate_history(history)?;
        }
        if let Self::Eagle(state) = self {
            anyhow::ensure!(
                history.starts_with(state.materialized_tokens()),
                "Native EAGLE private prefix differs from complete logical history; restore the original target/proposer pair"
            );
        }
        if let Self::Draft(state) = self {
            anyhow::ensure!(
                history.starts_with(state.materialized_tokens()),
                "Native Draft private prefix does not match the complete logical history; restore the original target/proposer pair instead of replaying or truncating the proposer"
            );
        }
        Ok(())
    }
    pub(crate) fn portable_layout(
        &self,
        model: Option<&NativeProposerModel>,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeProposerPortableLayout> {
        self.validate(model)?;
        match (self, model) {
            (Self::None, None) => Ok(NativeProposerPortableLayout::None),
            (Self::Eagle(state), Some(NativeProposerModel::Eagle(model))) => Ok(
                NativeProposerPortableLayout::Eagle(state.portable_layout(model, limits, memory)?),
            ),
            (Self::Mtp(state), Some(NativeProposerModel::Mtp(model))) => Ok(
                NativeProposerPortableLayout::Mtp(state.portable_layout(model, limits, memory)?),
            ),
            (Self::Draft(state), Some(NativeProposerModel::Draft(_))) => Ok(
                NativeProposerPortableLayout::Draft(state.portable_layout(limits, memory)?),
            ),
            _ => anyhow::bail!(
                "Native portable proposer differs from its loaded owner; capture the complete current package before exporting"
            ),
        }
    }
    pub(crate) fn write_portable_payload(
        &self,
        layout: &NativeProposerPortableLayout,
        writer: &mut impl Write,
    ) -> anyhow::Result<u64> {
        match (self, layout) {
            (Self::None, NativeProposerPortableLayout::None) => Ok(0),
            (Self::Eagle(state), NativeProposerPortableLayout::Eagle(layout)) => {
                state.write_portable_payload(layout, writer)
            }
            (Self::Mtp(state), NativeProposerPortableLayout::Mtp(layout)) => {
                state.write_portable_payload(layout, writer)
            }
            (Self::Draft(state), NativeProposerPortableLayout::Draft(layout)) => {
                state.write_portable_payload(layout, writer)
            }
            _ => anyhow::bail!(
                "Native portable payload inventory differs from its captured proposer; discard the staged file and capture a fresh complete boundary"
            ),
        }
    }
    pub(crate) fn validate_portable_layout<'a>(
        model: Option<&'a NativeProposerModel>,
        target: &'a crate::native_decode::NativeDecodeSession,
        layout: NativeProposerPortableLayout,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<ValidatedNativeProposerPortableLayout<'a>> {
        match (model, layout) {
            (
                Some(NativeProposerModel::Eagle(model)),
                NativeProposerPortableLayout::Eagle(layout),
            ) => Ok(ValidatedNativeProposerPortableLayout::Eagle(
                model.validate_portable_layout(layout, limits, memory)?,
            )),
            (None, NativeProposerPortableLayout::None) => {
                Ok(ValidatedNativeProposerPortableLayout::None)
            }
            (Some(NativeProposerModel::Mtp(model)), NativeProposerPortableLayout::Mtp(layout)) => {
                Ok(ValidatedNativeProposerPortableLayout::Mtp(
                    crate::native_speculative::validate_mtp_portable(
                        model, target, layout, limits, memory,
                    )?,
                ))
            }
            (
                Some(NativeProposerModel::Draft(model)),
                NativeProposerPortableLayout::Draft(layout),
            ) => Ok(ValidatedNativeProposerPortableLayout::Draft(
                model.validate_portable_layout(layout, limits, memory)?,
            )),
            _ => anyhow::bail!(
                "Native portable file omits, adds or replaces the loaded independent proposer; restore with the original complete target/proposer package"
            ),
        }
    }
    pub(crate) fn read_portable_payload(
        model: Option<&NativeProposerModel>,
        target: &crate::native_decode::NativeDecodeSession,
        proof: ValidatedNativeProposerPortableLayout<'_>,
        reader: &mut impl Read,
        memory: &dyn MemoryGovernor,
        raw_metadata: Arc<MemoryLease>,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<Self> {
        match (model, proof) {
            (
                Some(NativeProposerModel::Eagle(model)),
                ValidatedNativeProposerPortableLayout::Eagle(proof),
            ) => Ok(Self::Eagle(model.read_portable_payload(
                proof,
                reader,
                memory,
                raw_metadata,
                publication,
            )?)),
            (None, ValidatedNativeProposerPortableLayout::None) => Ok(Self::None),
            (
                Some(NativeProposerModel::Mtp(model)),
                ValidatedNativeProposerPortableLayout::Mtp(proof),
            ) => Ok(Self::Mtp(crate::native_speculative::read_mtp_portable(
                model,
                target,
                proof,
                reader,
                memory,
                raw_metadata,
                publication,
            )?)),
            (
                Some(NativeProposerModel::Draft(model)),
                ValidatedNativeProposerPortableLayout::Draft(proof),
            ) => Ok(Self::Draft(model.read_portable_payload(
                proof,
                reader,
                memory,
                raw_metadata,
                publication,
            )?)),
            _ => anyhow::bail!(
                "Native portable read proof belongs to a different loaded proposer; validate every complete participant before reading payloads"
            ),
        }
    }
}
