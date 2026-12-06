//! Immutable package identity for portable workflow participants.
use super::NativeComponentSet;
use anyhow::Context;
use onnx_genai_model_io::Tokenizer;
use onnx_genai_ort::PipelineModels;
use sha2::{Digest, Sha256};

fn tokenizer(hash: &mut Sha256, tokenizer: &Tokenizer) -> anyhow::Result<()> {
    let encoded = tokenizer.inner().to_string(false).map_err(|error| {
        anyhow::anyhow!("serialize loaded workflow tokenizer identity: {error}")
    })?;
    crate::state_identity::canonical(hash, &serde_json::from_str(&encoded)?)?;
    crate::state_identity::canonical(
        hash,
        &serde_json::to_value(tokenizer.legacy_eos_token_ids())?,
    )
}

impl NativeComponentSet {
    /// Call once during package construction, while all mapped artifacts are
    /// immutable. Saving must use the returned digest rather than re-reading
    /// files which may no longer describe this worker's loaded state.
    pub(crate) fn portable_content_identity(
        &self,
        models: &PipelineModels,
        keyed: &crate::keyed_weights::GraphWeightFiles,
    ) -> anyhow::Result<[u8; 32]> {
        let mut hash = Sha256::new();
        crate::state_identity::part(&mut hash, b"nxrt.workflow-state.package.v1");
        // The typed metadata intentionally has no serialization API. Bind the
        // same immutable source the loader parsed, using its semantic identity
        // policy rather than Debug output or a second metadata serializer.
        let metadata = models
            .directory
            .metadata_path
            .as_ref()
            .context("portable workflow state identity requires the original native inference metadata; retain the canonical package declaration")?;
        let document = std::fs::read_to_string(&metadata).with_context(|| {
            format!("read workflow state identity metadata '{}'; retain the immutable metadata used to load this package", metadata.display())
        })?;
        crate::state_identity::part(
            &mut hash,
            onnx_genai_metadata::semantic_identity_of_str(&document)?.as_bytes(),
        );
        anyhow::ensure!(
            models.directory.model_paths.len() == self.components.len(),
            "portable workflow identity requires every declared component to be loaded; reload the complete Native package"
        );
        // Directory inventories are ordered by declared component identity,
        // never by HashMap order or the host's absolute package path.
        for (name, path) in &models.directory.model_paths {
            let component = self.components.get(name).with_context(|| {
                format!("portable workflow identity is missing loaded component '{name}'; reload the complete Native package")
            })?;
            crate::state_identity::part(&mut hash, name.as_bytes());
            crate::state_identity::hash_model_artifacts(
                &mut hash,
                path,
                &models.directory.root,
                component.session.graph(),
                keyed,
                &models.session_options().onnx_load_limits,
            )?;
        }
        crate::state_identity::part(&mut hash, b"shared-tokenizer");
        if let Some(shared) = &models.shared_tokenizer {
            hash.update([1]);
            tokenizer(&mut hash, shared)?;
        } else {
            hash.update([0]);
        }
        hash.update((models.tokenizers.len() as u64).to_le_bytes());
        for (name, loaded) in &models.tokenizers {
            crate::state_identity::part(&mut hash, name.as_bytes());
            tokenizer(&mut hash, loaded)?;
        }
        // This component loader currently uses Model precision. A future
        // configurable precision must bind its resolved value here too.
        crate::state_identity::part(&mut hash, b"native-cpu/model-precision");
        Ok(hash.finalize().into())
    }
}
