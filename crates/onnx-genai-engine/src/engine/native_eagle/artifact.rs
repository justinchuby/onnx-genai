//! Bind portable state to the actual admitted graph and loaded host assets.
use super::*;
use sha2::{Digest, Sha256};

pub(super) fn fixed_identity(
    head: &NativeProposerGraph,
    embedder: &LinearEmbedder,
    token_map: Option<&[TokenId]>,
    features: &[String],
    mode: onnx_genai_ort::Eagle3DraftKvMode,
    scope: &ProcessorAllocationScope,
) -> anyhow::Result<Option<[u8; 32]>> {
    let Some(graph) = head.portable_artifact_identity() else {
        return Ok(None);
    };
    if head.require_portable_execution_state().is_err() {
        return Ok(None);
    };
    let mut hash = Sha256::new();
    crate::state_identity::part(&mut hash, b"nxrt.native-eagle-complete-state.v1");
    crate::state_identity::part(&mut hash, &graph);
    hash.update(u64::try_from(embedder.vocab_size())?.to_le_bytes());
    hash.update(u64::try_from(embedder.hidden_size())?.to_le_bytes());
    // Hash the actual loaded matrix, never a second read of an asset file
    // which could disagree with the admitted immutable weight owner.
    let mut row =
        scope.allocate::<f32>(embedder.hidden_size(), ProcessorAllocationRole::Scratch)?;
    for token in 0..embedder.vocab_size() {
        let id=TokenId::try_from(token).context("Native EAGLE embedding row exceeds the supported token-ID range; export a supported vocabulary before enabling portable state")?;
        embedder.embed(id, row.as_mut_slice())?;
        for value in row.as_slice() {
            hash.update(value.to_le_bytes());
        }
    }
    match token_map {
        None => crate::state_identity::part(&mut hash, b"identity-token-map"),
        Some(map) => {
            crate::state_identity::part(&mut hash, b"explicit-token-map");
            hash.update(u64::try_from(map.len())?.to_le_bytes());
            for token in map {
                hash.update(token.to_le_bytes());
            }
        }
    }
    hash.update(u64::try_from(features.len())?.to_le_bytes());
    for name in features {
        crate::state_identity::part(&mut hash, name.as_bytes());
    }
    crate::state_identity::part(
        &mut hash,
        match mode {
            onnx_genai_ort::Eagle3DraftKvMode::GrowCache => b"grow-cache",
            onnx_genai_ort::Eagle3DraftKvMode::HiddenThreaded => b"hidden-threaded",
        },
    );
    Ok(Some(hash.finalize().into()))
}
