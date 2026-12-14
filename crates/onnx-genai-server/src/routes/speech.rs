use axum::{
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use onnx_genai_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};

use super::{ApiError, map_generate_submit_error, resolve_model};
use crate::{state::AppState, types::AudioSpeechRequest};

pub(crate) async fn audio_speech(
    State(state): State<AppState>,
    super::speech_request::SpeechRequestBody(mut body): super::speech_request::SpeechRequestBody,
) -> Result<Response, ApiError> {
    let sampling = super::speech_sampling::SpeechSampling::extract(&mut body)?;
    let request: AudioSpeechRequest =
        serde_path_to_error::deserialize(serde_json::Value::Object(body))
            .map_err(|e| ApiError::invalid_request(format!("invalid speech request: {e}")))?;
    let format = match request.response_format.to_ascii_lowercase().as_str() {
        "wav" => onnx_genai_engine::AudioOutputFormat::Wav,
        "pcm" => onnx_genai_engine::AudioOutputFormat::PcmS16Le,
        _ => {
            return Err(ApiError::invalid_request(
                "speech response_format must be wav or pcm (signed 16-bit little-endian samples)",
            ));
        }
    };
    synthesize(state, request, format, sampling).await
}

pub(super) async fn synthesize(
    state: AppState,
    request: AudioSpeechRequest,
    format: onnx_genai_engine::AudioOutputFormat,
    sampling: super::speech_sampling::SpeechSampling,
) -> Result<Response, ApiError> {
    if request.stream && matches!(format, onnx_genai_engine::AudioOutputFormat::Wav) {
        return Err(ApiError::invalid_request(
            "stream=true requires raw pcm (or Native pcm16); WAV streaming is not supported",
        ));
    }
    #[cfg(not(feature = "native-backend"))]
    if request.stream {
        return Err(ApiError::invalid_request(
            "stream=true speech requires the native-backend feature; use a Native build or stream=false",
        ));
    }
    let handle = resolve_model(&state.registry, &request.model).await?;
    let capability = handle.speech.as_ref().ok_or_else(|| {
        ApiError::invalid_request(format!(
            "model '{}' does not declare both a text-assembly adapter and compatible buffered PCM16 WAV output or raw streaming PCM output",
            handle.id
        ))
    })?;
    if request.stream && capability.delivery != crate::speech::SpeechOutputDelivery::RawStreaming {
        return Err(ApiError::invalid_request(format!(
            "model '{}' output '{}' is buffered-only; stream=true requires a declared raw streaming PCM output",
            handle.id, capability.audio_output
        )));
    }
    if capability.delivery == crate::speech::SpeechOutputDelivery::RawStreaming
        && matches!(format, onnx_genai_engine::AudioOutputFormat::Wav)
    {
        return Err(ApiError::invalid_request(format!(
            "model '{}' output '{}' declares raw PCM only; choose pcm (or Native pcm16), not wav",
            handle.id, capability.audio_output
        )));
    }
    let processor = &capability.processor;
    let prompt = if request.raw_prompt {
        if !request.instructions.is_empty() {
            return Err(ApiError::invalid_request(
                "raw_prompt=true bypasses text assembly; omit instructions or supply the complete assembled prompt as input",
            ));
        }
        request.input.clone()
    } else {
        processor
            .assemble(&request.input, &request.instructions)
            .map_err(|error| {
                ApiError::invalid_request(format!("invalid speech input: {error:#}"))
            })?
    };
    let token_ids = handle.tokenizer.encode(&prompt).map_err(|error| {
        ApiError::invalid_request(format!("failed to tokenize speech input: {error}"))
    })?;
    if token_ids.len() > processor.max_input_tokens {
        return Err(ApiError::invalid_request(format!(
            "speech prompt contains {} tokens, exceeding the declared maximum of {}",
            token_ids.len(),
            processor.max_input_tokens
        )));
    }
    let token_rows = processor.token_rows(token_ids).map_err(|error| {
        ApiError::invalid_request(format!("invalid speech guidance rows: {error:#}"))
    })?;
    let output_units = request
        .max_output_units
        .unwrap_or(processor.max_output_units);
    if output_units == 0 || output_units > processor.max_output_units {
        return Err(ApiError::invalid_request(format!(
            "max_output_units must be between 1 and {}",
            processor.max_output_units
        )));
    }
    let prompt = if request.stream {
        let [row]: [Vec<u32>; 1] = token_rows.try_into().map_err(|rows: Vec<Vec<u32>>| {
            ApiError::invalid_request(format!(
                "stream=true speech requires exactly one guidance row, got {}; use stream=false for multi-row guidance",
                rows.len()
            ))
        })?;
        GeneratePrompt::TokenIds(row)
    } else {
        GeneratePrompt::TokenRows(token_rows)
    };
    let mut generation = GenerateRequest {
        prompt,
        options: GenerateOptions {
            max_new_tokens: output_units.saturating_add(processor.state_advance_units),
            max_context: handle.model_max_context,
            ..GenerateOptions::default()
        },
    };
    sampling.apply(&mut generation.options);
    #[cfg(feature = "native-backend")]
    if request.stream {
        let mut stream = handle
            .engine
            .stream_speech(generation, capability.audio_output.clone(), format)
            .await
            .map_err(map_generate_submit_error)?;
        let admitted = stream.admitted().await.map_err(map_generate_submit_error)?;
        // Admission alone does not send headers: observe the first committed
        // PCM payload (or successful empty completion) before returning 200.
        let first = stream.next_audio().await.map_err(|failure| {
            map_generate_submit_error(crate::driver::GenerateSubmitError::Failed(failure))
        })?;
        let body = futures_util::stream::try_unfold(
            (first.is_none(), first, stream, state),
            |(finished, first, mut stream, state)| async move {
                if finished {
                    return Ok(None);
                }
                let audio = match first {
                    Some(audio) => Some(audio),
                    None => stream.next_audio().await?,
                };
                Ok::<_, crate::driver::DriverFailure>(audio.map(|audio| {
                    (
                        axum::body::Bytes::from(audio.bytes),
                        (false, None, stream, state),
                    )
                }))
            },
        );
        return Ok((
            StatusCode::OK,
            [(header::CONTENT_TYPE, admitted.content_type().to_owned())],
            axum::body::Body::from_stream(body),
        )
            .into_response());
    }
    let audio = handle
        .engine
        .synthesize_speech(generation, capability.audio_output.clone(), format)
        .await
        .map_err(map_generate_submit_error)?;
    Ok((
        StatusCode::OK,
        [(header::CONTENT_TYPE, audio.content_type)],
        audio.bytes,
    )
        .into_response())
}
