use anyhow::Context;
use base64::{Engine as _, engine::general_purpose::STANDARD};

use crate::types::InputAudio;

pub fn decode_chat_audio(input: &InputAudio) -> anyhow::Result<Vec<u8>> {
    anyhow::ensure!(
        !input.format.trim().is_empty(),
        "input_audio.format must be a nonempty audio format label (e.g. wav, flac, mp3); encoded content determines the decoder"
    );
    STANDARD
        .decode(&input.data)
        .context("input_audio.data must contain valid base64 encoded audio")
}

/// Resolve an explicit audio policy against the engine's current host headroom.
pub async fn decode_limits(
    handle: &crate::registry::ModelHandle,
    maximum: std::num::NonZeroUsize,
) -> anyhow::Result<nxrt_preprocess::audio::AudioDecodeLimits> {
    let snapshot = handle
        .engine
        .resource_snapshot()
        .await
        .context("read host headroom before admitting decoded audio")?;
    nxrt_preprocess::audio::AudioDecodeLimits {
        mp4_packet_staging: nxrt_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
        max_decoded_bytes: maximum,
    }
    .within_host(snapshot.host_ram.headroom)
    .context("admit audio decoded PCM under host resource policy")
}

use crate::{
    RuntimeConfig,
    driver::{DriverGeneration, GenerateSubmitError},
    prompt::InputError,
    registry::ModelHandle,
};
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest, multimodal::MultimodalInput};
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
pub enum TranscriptionError {
    #[error(transparent)]
    Input(#[from] InputError),
    #[error("{0}")]
    Unsupported(String),
    #[error(
        "transcription submission failed ({0:?}), check worker capacity and model availability"
    )]
    Submit(GenerateSubmitError),
}

pub struct TranscriptionRequest {
    pub bytes: Vec<u8>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub requested_tokens: Option<usize>,
    pub stream: bool,
}

/// Frame decoders finish in one call. Generative decoders expose an
/// admission and event receiver plus a renderer for transcript boundaries.
#[allow(
    clippy::large_enum_variant,
    reason = "one response per request, moved directly to the transport without an extra allocation"
)]
pub enum Transcription {
    Frames(nxrt_engine::transcription::TranscriptionResult),
    Generative {
        generation: DriverGeneration,
        prompt_tokens: usize,
        output: nxrt_engine::transcription::generative::TranscriptRenderer,
    },
}

pub async fn transcribe(
    handle: &ModelHandle,
    config: &RuntimeConfig,
    request: TranscriptionRequest,
) -> Result<Transcription, TranscriptionError> {
    let TranscriptionRequest {
        bytes,
        language,
        prompt,
        requested_tokens,
        stream,
    } = request;
    let output_limit =
        std::num::NonZeroUsize::new(requested_tokens.unwrap_or(config.max_output_tokens))
            .filter(|limit| limit.get() <= config.max_output_tokens)
            .ok_or_else(|| {
                InputError::invalid_request(format!(
                    "max_tokens must be 1..={}; lower max_tokens or raise --max-output-tokens",
                    config.max_output_tokens
                ))
            })?;
    let decode_limits = crate::audio_input::decode_limits(handle, config.max_decoded_audio_bytes)
        .await
        .map_err(|error| {
            InputError::invalid_request(format!("transcription audio memory admission: {error:#}"))
        })?;
    if let Some(contract) = &handle.engine.transcription {
        if language.as_ref().is_some_and(|value| !value.is_empty())
            || prompt.as_ref().is_some_and(|value| !value.is_empty())
        {
            return Err(InputError::invalid_request(
                "this frame-decoding transcription profile declares no language/prompt conditioning; omit those fields or select a conditioned speech package",
            ).into());
        }
        let bytes=tokio::task::spawn_blocking(move ||nxrt_preprocess::audio::decode_audio(&bytes, decode_limits).map(|_|bytes)).await
            .map_err(|error|InputError::internal(format!("validate transcription file: decoding task stopped: {error}; retry or inspect server logs")))?
            .map_err(|error|InputError::invalid_request(format!("file is not supported audio: {error}; provide a supported encoded audio recording")))?;
        let limits=nxrt_engine::transcription::TranscriptionLimits {
            max_frames:config.max_transcription_frames,
            max_tokens:std::num::NonZeroUsize::new(config.max_output_tokens).ok_or_else(||InputError::internal("max_output_tokens is zero; configure a positive transcription output token allowance"))?,
            max_text_bytes:config.max_transcription_text_bytes,
        };
        let prepared = nxrt_engine::transcription::PreparedTranscription::prepare(
            Arc::clone(contract),
            bytes.into(),
            limits,
        )
        .and_then(|request| request.with_output_limit(output_limit))
        .map_err(|error| {
            InputError::invalid_request(format!("file transcription preparation: {error:#}"))
        })?;
        let result = handle
            .engine
            .transcribe(prepared)
            .await
            .map_err(TranscriptionError::Submit)?;
        return Ok(Transcription::Frames(result));
    }
    let spec = handle
        .multimodal
        .as_ref()
        .and_then(|multimodal| multimodal.audio.as_ref())
        .ok_or_else(|| {
            TranscriptionError::Unsupported(format!(
                "What: audio transcription was rejected for model '{}'. Why: its package declares neither a frame-transcription profile nor a generative audio input. How: serve a speech package with an explicit audio input contract.",handle.id))
        })?;
    let input = MultimodalInput::from_audio_bytes(spec, &bytes, decode_limits)
        .map_err(|err| InputError::invalid_request(format!("invalid audio input: {err:#}")))?;
    let max_tokens = output_limit.get();
    let contract = spec.transcription().ok_or_else(||TranscriptionError::Unsupported(format!("model '{}' has no generative transcription contract; author transcription_config.json with its exact decoder prompt and response boundaries",handle.id)))?;
    let input_limit = handle
        .model_max_context
        .map(|context| context.saturating_sub(max_tokens))
        .unwrap_or(config.max_transcription_input_tokens.get())
        .min(config.max_transcription_input_tokens.get());
    let input_limit = std::num::NonZeroUsize::new(input_limit).ok_or_else(|| {
        InputError::invalid_request(
            "max_tokens leaves no model context for the transcription prompt; lower max_tokens",
        )
    })?;
    let prepared = contract
        .prepare(
            &handle.tokenizer,
            language.as_deref(),
            prompt.as_deref(),
            nxrt_engine::transcription::generative::PromptLimits {
                max_input_tokens: input_limit,
                template: nxrt_model_io::TemplateLimits {
                    max_output_bytes: config.max_transcription_prompt_bytes,
                    max_operations: config.max_transcription_template_operations,
                },
                max_text_bytes: config.max_transcription_text_bytes,
            },
        )
        .map_err(|error| {
            InputError::invalid_request(format!("prepare transcription prompt: {error:#}"))
        })?;
    let prompt_tokens = prepared.token_ids.len();
    let output = prepared.output;
    let request = GenerateRequest {
        prompt: GeneratePrompt::TokenIds(prepared.token_ids),
        options: GenerateOptions {
            max_new_tokens: max_tokens,
            temperature: 0.0,
            max_context: handle.model_max_context,
            response_projection: prepared.projection,
            ..GenerateOptions::default()
        },
    };
    let generation = handle
        .engine
        .submit_generation(
            None,
            request,
            nxrt_engine::ToolCallPolicy::Disabled,
            Some(crate::driver::GenerationMedia::Tensors(input)),
            crate::driver::GenerationDelivery::from_stream(stream),
            None,
        )
        .await
        .map_err(TranscriptionError::Submit)?;

    Ok(Transcription::Generative {
        generation,
        prompt_tokens,
        output,
    })
}
