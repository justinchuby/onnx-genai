use anyhow::Context;
use base64::{Engine as _, engine::general_purpose::STANDARD};

use crate::types::InputAudio;

pub(crate) fn decode_chat_audio(input: &InputAudio) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(
        !input.format.trim().is_empty(),
        "input_audio.format must be a nonempty audio format label (e.g. wav, flac, mp3); encoded content determines the decoder"
    );
    STANDARD
        .decode(&input.data)
        .context("input_audio.data must contain valid base64 encoded audio")
}

/// Resolve an explicit audio policy against the engine's current host headroom.
pub(crate) async fn decode_limits(
    handle: &crate::registry::ModelHandle,
    maximum: std::num::NonZeroUsize,
) -> anyhow::Result<onnx_genai_preprocess::audio::AudioDecodeLimits> {
    let snapshot = handle
        .engine
        .resource_snapshot()
        .await
        .context("read host headroom before admitting decoded audio")?;
    onnx_genai_preprocess::audio::AudioDecodeLimits {
        mp4_packet_staging: onnx_genai_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
        max_decoded_bytes: maximum,
    }
    .within_host(snapshot.host_ram.headroom)
    .context("admit audio decoded PCM under host resource policy")
}
