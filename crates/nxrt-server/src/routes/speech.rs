use axum::{
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};

#[cfg(feature = "native-backend")]
use super::map_generate_submit_error;
use super::{ApiError, resolve_model};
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
        "wav" => nxrt_engine::AudioOutputFormat::Wav,
        "pcm" => nxrt_engine::AudioOutputFormat::PcmS16Le,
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
    format: nxrt_engine::AudioOutputFormat,
    sampling: super::speech_sampling::SpeechSampling,
) -> Result<Response, ApiError> {
    crate::speech::validate_delivery(&request, format)?;
    let handle = resolve_model(&state.registry, &request.model).await?;
    let audio = match crate::speech::synthesize(&handle, &request, format, sampling).await? {
        crate::speech::Speech::Buffered(audio) => audio,
        #[cfg(feature = "native-backend")]
        crate::speech::Speech::Stream(mut stream) => {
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
    };
    Ok((
        StatusCode::OK,
        [(header::CONTENT_TYPE, audio.content_type)],
        audio.bytes,
    )
        .into_response())
}
