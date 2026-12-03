//! Independently framed Draft payload; the owning Engine supplies the outer frame.
use super::*;
use crate::native_decode::{NativePastPortableLayout, NativeStateFileLimits};
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeDraftPortableLayout {
    artifact: [u8; 32],
    vocabulary: [u8; 32],
    prefix_tokens: usize,
    logits: Option<usize>,
    native: NativePastPortableLayout,
}
impl NativeDraftPortableLayout {
    pub(crate) fn materialized_tokens(&self) -> usize {
        self.prefix_tokens
    }
    pub(crate) fn payload_bytes(&self) -> anyhow::Result<u64> {
        let scalars = self.prefix_tokens.checked_add(self.logits.unwrap_or(0))
            .context("Native Draft portable prefix/logits element count overflows; reduce the retained state")?;
        self.native.payload_bytes()?.checked_add(u64::try_from(scalars)?.checked_mul(4)
            .context("Native Draft portable prefix/logits byte count overflows; reduce the retained state")?)
            .context("Native Draft portable total payload overflows; reduce the retained state")
    }
}
// A proof belongs to this loaded executor. Reading revalidates under its lock;
// no proof borrowing the decoder is detached from that lock's lifetime.
pub(crate) struct ValidatedNativeDraftPortableLayout {
    owner: Arc<()>,
    layout: NativeDraftPortableLayout,
    limits: NativeStateFileLimits,
}
impl NativeDraftState {
    pub(crate) fn portable_layout(
        &self,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeDraftPortableLayout> {
        let layout = NativeDraftPortableLayout {
            artifact: self.0.artifact.context("Native Draft portable export requires fixed-at-load artifact identity; enable native_state_files when loading this package")?,
            vocabulary: self.0.vocabulary,
            prefix_tokens: self.0.prefix.len(),
            logits: self.0.logits.as_ref().map(|row| row.len()),
            native: self.0.snapshot.portable_layout(limits, memory)?,
        };
        anyhow::ensure!(
            layout.payload_bytes()? <= limits.max_bytes,
            "Native Draft complete payload exceeds max_bytes {}; reduce its retained prefix or increase explicit file limits",
            limits.max_bytes
        );
        Ok(layout)
    }
    pub(crate) fn write_portable_payload(
        &self,
        layout: &NativeDraftPortableLayout,
        writer: &mut impl Write,
    ) -> anyhow::Result<u64> {
        anyhow::ensure!(
            Some(layout.artifact) == self.0.artifact
                && layout.vocabulary == self.0.vocabulary
                && layout.prefix_tokens == self.0.prefix.len()
                && layout.logits == self.0.logits.as_ref().map(|row| row.len()),
            "Native Draft portable layout differs from captured artifact/vocabulary/prefix/logits; regenerate the layout from this exact capsule"
        );
        let bytes = layout.payload_bytes()?;
        self.0
            .snapshot
            .write_portable_payload(&layout.native, writer)?;
        for token in self.0.prefix.iter() {
            writer
                .write_all(&token.to_le_bytes())
                .context("write Native Draft private token prefix")?;
        }
        if let Some(row) = &self.0.logits {
            for value in row.as_slice() {
                writer
                    .write_all(&value.to_le_bytes())
                    .context("write Native Draft cached next-token logits")?;
            }
        }
        Ok(bytes)
    }
}
impl NativeDraftExecutor {
    pub(crate) fn validate_portable_layout(
        &self,
        layout: NativeDraftPortableLayout,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<ValidatedNativeDraftPortableLayout> {
        let physical = self.lock()?;
        Self::validate_portable_header(&physical, &layout, limits)?;
        let NativeDraftPortableLayout {
            artifact,
            vocabulary,
            prefix_tokens,
            logits,
            native,
        } = layout;
        let native = physical
            .decoder
            .validate_portable_layout(native, limits, memory)?
            .into_layout();
        Ok(ValidatedNativeDraftPortableLayout {
            owner: physical.decoder.physical_output_origin().clone(),
            layout: NativeDraftPortableLayout {
                artifact,
                vocabulary,
                prefix_tokens,
                logits,
                native,
            },
            limits,
        })
    }
    fn validate_portable_header(
        physical: &DraftPhysical,
        layout: &NativeDraftPortableLayout,
        limits: NativeStateFileLimits,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            physical.decoder.state_identity == Some(layout.artifact)
                && physical.vocabulary.identity == layout.vocabulary,
            "Native Draft portable artifact or token-ID vocabulary differs from this loaded proposer; restore using the original complete package"
        );
        anyhow::ensure!(
            layout.prefix_tokens == layout.native.materialized_tokens()
                && layout.prefix_tokens <= limits.max_tokens
                && physical
                    .context_limit
                    .is_none_or(|limit| layout.prefix_tokens <= limit)
                && layout.logits
                    == (layout.prefix_tokens != 0).then_some(physical.vocabulary.size.get())
                && layout.payload_bytes()? <= limits.max_bytes,
            "Native Draft portable prefix/cursor/logits or payload limits disagree with its actual model; restore an intact bounded capsule"
        );
        Ok(())
    }
    pub(crate) fn read_portable_payload(
        &self,
        validated: ValidatedNativeDraftPortableLayout,
        reader: &mut impl Read,
        memory: &dyn MemoryGovernor,
        raw_metadata: Arc<MemoryLease>,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<NativeDraftState> {
        let mut physical = self.lock()?;
        anyhow::ensure!(
            Arc::ptr_eq(&validated.owner, physical.decoder.physical_output_origin()),
            "Native Draft portable validation belongs to another loaded executor; validate the complete outer inventory against this proposer before reading payload"
        );
        Self::validate_portable_header(&physical, &validated.layout, validated.limits)?;
        publication.verify_scope(&physical.scope)?;
        let NativeDraftPortableLayout {
            artifact,
            vocabulary,
            prefix_tokens,
            logits,
            native,
        } = validated.layout;
        let proof = physical
            .decoder
            .validate_portable_layout(native, validated.limits, memory)?;
        let descriptors = physical.scope.reserve_external(
            u64::try_from(
                (std::mem::size_of::<DraftBoundary>()
                    - NativePastSnapshot::descriptor_header_bytes())
                .checked_add(std::mem::size_of::<DraftPortableFunding>())
                .context(
                    "Native Draft imported descriptor size overflows; reduce the retained state",
                )?,
            )?,
            ProcessorAllocationRole::SemanticState,
        )?;
        let mut prefix = crate::processor_memory::PendingProcessorArray::new(
            physical
                .scope
                .allocate::<TokenId>(prefix_tokens, ProcessorAllocationRole::SemanticState)?,
        );
        let mut row = logits
            .map(|width| {
                physical
                    .scope
                    .allocate::<f32>(width, ProcessorAllocationRole::SemanticState)
                    .map(crate::processor_memory::PendingProcessorArray::new)
            })
            .transpose()?;
        // Keep the complete state/grant envelope alive while private scalar
        // reads can still fail. Its backing fields precede every grant.
        let snapshot = physical.decoder.read_portable_payload(
            proof,
            reader,
            memory,
            Arc::clone(&raw_metadata),
            publication.clone(),
        )?;
        let mut scalar = [0u8; 4];
        for token in prefix.as_mut_slice() {
            reader
                .read_exact(&mut scalar)
                .context("read Native Draft private token prefix; restore an intact payload")?;
            *token = TokenId::from_le_bytes(scalar);
        }
        if let Some(row) = &mut row {
            for value in row.as_mut_slice() {
                reader.read_exact(&mut scalar).context(
                    "read Native Draft cached next-token logits; restore an intact payload",
                )?;
                *value = f32::from_le_bytes(scalar);
            }
        }
        let state = NativeDraftState(Arc::new(DraftBoundary {
            origin: physical.decoder.physical_output_origin().clone(),
            artifact: Some(artifact),
            vocabulary,
            snapshot,
            prefix: TokenIds::from_read_array(
                prefix.publish(),
                publication.clone(),
                &physical.scope,
            )?,
            logits: row
                .map(|row| {
                    crate::native_file_publication::NativeFileShared::imported(
                        row.publish(),
                        publication.clone(),
                        &physical.scope,
                    )
                })
                .transpose()?,
            descriptors,
            portable_funding: Some(Arc::new(DraftPortableFunding {
                _raw_metadata: raw_metadata,
            })),
        }));
        Self::validate_locked(&mut physical, &state)?;
        Ok(state)
    }
}
