//! Compatible multi-ecosystem World Model, Video (+ Audio), and Action Policy routes.
//!
//! All routing and execution is driven purely by the loaded package's declared
//! workflow metadata (`WorldModelSpec`) rather than model names:
//! - `POST /v1/infer` — NVIDIA NIM Unified World Model Route (T2I, T2V, I2V, Sim-Transfer, Action Policy, Reason)
//! - `POST /v1/videos`, `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content` — OpenAI / SGLang / vLLM-Omni Async Video (+ Audio) Route
//! - `POST /v1/videos/sync` — Synchronous MP4 (+ Audio) direct stream route
//! - `POST /v1/actions/generations` — vLLM-Omni / Robotics Synchronous Action Policy Route

use std::collections::BTreeMap;
use std::sync::Arc;

use axum::{
    Json,
    body::Bytes,
    extract::{FromRequest, Multipart, Path as AxumPath, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::Response,
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::ImageFormat;
use onnx_genai_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};
use onnx_genai_metadata::{PixelValueRange, TensorDimension};
use onnx_genai_model_io::DataType;
use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};

use super::{ApiError, ApiJson, AppState, map_generate_submit_error, now_unix, resolve_model};
use crate::{
    mp4_mux::{
        AudioTrackInput, encode_rgb_image, extract_rgb_frames, float_audio_to_interleaved_i16,
        mux_mp4,
    },
    registry::ModelHandle,
    video_jobs::{VideoJobSnapshot, VideoJobStatus},
    world_model::{
        WorldExecutionRequest, WorldInputValue, WorldModelSpec, WorldWorkflowProgram,
        action_matrix_input, i64_vector_input, scalar_bool, scalar_f32, scalar_i64, token_input,
    },
};

const DEFAULT_FPS: f32 = 24.0;
const DEFAULT_VIDEO_SECONDS: f32 = 2.0;

// ---------------------------------------------------------------------------
// Shared request payloads
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WorldApplicationTensor {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<i64>,
    pub(crate) data_b64: String,
}

impl WorldApplicationTensor {
    fn lower(
        &self,
        contract: &onnx_genai_metadata::TensorContract,
        shape_symbols: &mut BTreeMap<String, i64>,
    ) -> Result<WorldInputValue, ApiError> {
        if self.dtype != contract.dtype {
            return Err(ApiError::invalid_request(format!(
                "application input dtype '{}' does not match metadata dtype '{}'",
                self.dtype, contract.dtype
            )));
        }
        if self.shape.len() != contract.rank() {
            return Err(ApiError::invalid_request(format!(
                "application input rank {} does not match metadata shape {:?} (rank {})",
                self.shape.len(),
                contract.shape,
                contract.rank()
            )));
        }
        let dtype = parse_dtype(&self.dtype)?;
        if self.shape.iter().any(|&d| d < 0) {
            return Err(ApiError::invalid_request(
                "application input shape dimensions must be non-negative",
            ));
        }
        for (axis, (actual, expected)) in self.shape.iter().zip(&contract.shape).enumerate() {
            match expected {
                TensorDimension::Fixed(exp) if actual != exp => {
                    return Err(ApiError::invalid_request(format!(
                        "application input shape {:?} does not match metadata shape {:?}: axis {axis} must be {exp}, got {actual}",
                        self.shape, contract.shape
                    )));
                }
                TensorDimension::Symbol(sym) => {
                    if let Some(bound) = shape_symbols.get(sym) {
                        if actual != bound {
                            return Err(ApiError::invalid_request(format!(
                                "application input shape {:?} violates metadata symbol '{sym}': expected {bound} at axis {axis}, got {actual}",
                                self.shape
                            )));
                        }
                    } else {
                        shape_symbols.insert(sym.clone(), *actual);
                    }
                }
                TensorDimension::Fixed(_) | TensorDimension::Any => {}
            }
        }
        let elements = self.shape.iter().try_fold(1usize, |acc, &d| {
            let dim = usize::try_from(d)
                .map_err(|_| ApiError::invalid_request("application input dimension overflow"))?;
            acc.checked_mul(dim)
                .ok_or_else(|| ApiError::invalid_request("application input element overflow"))
        })?;
        let expected_bytes = elements
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| ApiError::invalid_request("application input byte count overflow"))?;
        let bytes = STANDARD.decode(&self.data_b64).map_err(|e| {
            ApiError::invalid_request(format!("application input data_b64 is invalid: {e}"))
        })?;
        if bytes.len() != expected_bytes {
            return Err(ApiError::invalid_request(format!(
                "application input decoded to {} bytes, expected {expected_bytes} for dtype '{}' and shape {:?}",
                bytes.len(),
                self.dtype,
                self.shape
            )));
        }
        Ok(WorldInputValue::Raw {
            bytes,
            shape: self.shape.clone(),
            dtype,
        })
    }
}

fn parse_dtype(dtype: &str) -> Result<DataType, ApiError> {
    match dtype {
        "float32" | "fp32" => Ok(DataType::Float32),
        "float16" | "fp16" => Ok(DataType::Float16),
        "bfloat16" | "bf16" => Ok(DataType::BFloat16),
        "int64" => Ok(DataType::Int64),
        "int32" => Ok(DataType::Int32),
        "uint8" => Ok(DataType::Uint8),
        "bool" => Ok(DataType::Bool),
        other => Err(ApiError::invalid_request(format!(
            "unsupported application input dtype '{other}'; expected float32, float16, bfloat16, int64, int32, uint8, or bool"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. OpenAI / SGLang / vLLM-Omni Video Routes:
//    POST /v1/videos, GET /v1/videos/{id}, GET /v1/videos/{id}/content,
//    POST /v1/videos/sync
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub(crate) struct VideoGenerationRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    negative_prompt: String,
    #[serde(default)]
    input_reference: Option<String>,
    #[serde(default)]
    input_video: Option<String>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    seconds: Option<SecondsField>,
    #[serde(default)]
    num_frames: Option<usize>,
    #[serde(default)]
    fps: Option<f32>,
    #[serde(default, alias = "audio", alias = "enable_sound")]
    enable_audio: Option<bool>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default, alias = "num_inference_steps")]
    steps: Option<usize>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    condition_frame_indices: Option<Vec<i64>>,
    #[serde(default)]
    denoising_strength: Option<f32>,
    #[serde(default)]
    application_inputs: BTreeMap<String, WorldApplicationTensor>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum SecondsField {
    Number(f32),
    Text(String),
}

impl SecondsField {
    fn as_f32(&self) -> Result<f32, ApiError> {
        let value = match self {
            Self::Number(v) => *v,
            Self::Text(s) => s.trim().parse::<f32>().map_err(|_| {
                ApiError::invalid_request(format!(
                    "invalid `seconds` value '{s}'; provide a positive number such as 4 or \"4\""
                ))
            })?,
        };
        if !value.is_finite() || value <= 0.0 {
            return Err(ApiError::invalid_request(format!(
                "`seconds` must be finite and greater than zero, got {value}"
            )));
        }
        Ok(value)
    }
}

struct ParsedVideoInput {
    request: VideoGenerationRequest,
    reference_bytes: Option<(Vec<u8>, bool)>, // (bytes, is_video)
}

async fn parse_video_request(
    headers: &HeaderMap,
    request: Request,
) -> Result<ParsedVideoInput, ApiError> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    if content_type.starts_with("multipart/form-data") {
        let mut multipart = Multipart::from_request(request, &()).await.map_err(|e| {
            ApiError::invalid_request(format!("invalid multipart/form-data body: {e}"))
        })?;
        let mut req = VideoGenerationRequest::default();
        let mut reference_bytes: Option<(Vec<u8>, bool)> = None;
        while let Some(field) = multipart.next_field().await.map_err(|e| {
            ApiError::invalid_request(format!("failed to read multipart field: {e}"))
        })? {
            let name = field.name().unwrap_or("").to_string();
            let field_ct = field.content_type().unwrap_or("").to_ascii_lowercase();
            let file_name = field.file_name().unwrap_or("").to_ascii_lowercase();
            match name.as_str() {
                "model" => req.model = field.text().await.map_err(multipart_err)?,
                "prompt" => req.prompt = field.text().await.map_err(multipart_err)?,
                "negative_prompt" => {
                    req.negative_prompt = field.text().await.map_err(multipart_err)?
                }
                "size" => req.size = Some(field.text().await.map_err(multipart_err)?),
                "width" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.width = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `width` field '{t}'"))
                    })?);
                }
                "height" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.height = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `height` field '{t}'"))
                    })?);
                }
                "seconds" => {
                    req.seconds = Some(SecondsField::Text(
                        field.text().await.map_err(multipart_err)?,
                    ));
                }
                "num_frames" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.num_frames = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `num_frames` field '{t}'"))
                    })?);
                }
                "fps" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.fps = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `fps` field '{t}'"))
                    })?);
                }
                "enable_audio" | "audio" | "enable_sound" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.enable_audio = Some(parse_bool_str(&t)?);
                }
                "seed" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.seed = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `seed` field '{t}'"))
                    })?);
                }
                "steps" | "num_inference_steps" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.steps = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `steps` field '{t}'"))
                    })?);
                }
                "guidance_scale" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.guidance_scale = Some(t.trim().parse().map_err(|_| {
                        ApiError::invalid_request(format!("invalid `guidance_scale` field '{t}'"))
                    })?);
                }
                "input_reference" | "image" | "video" | "input_video" => {
                    let bytes = field.bytes().await.map_err(multipart_err)?;
                    if !bytes.is_empty() {
                        let is_video = name == "video"
                            || name == "input_video"
                            || field_ct.starts_with("video/")
                            || file_name.ends_with(".mp4")
                            || file_name.ends_with(".webm")
                            || file_name.ends_with(".mov");
                        reference_bytes = Some((bytes.to_vec(), is_video));
                    }
                }
                "application_inputs" => {
                    let t = field.text().await.map_err(multipart_err)?;
                    req.application_inputs = serde_json::from_str(&t).map_err(|e| {
                        ApiError::invalid_request(format!("invalid `application_inputs` JSON: {e}"))
                    })?;
                }
                _ => {}
            }
        }
        return Ok(ParsedVideoInput {
            request: req,
            reference_bytes,
        });
    }

    let bytes = Bytes::from_request(request, &())
        .await
        .map_err(|e| ApiError::invalid_request(format!("failed to read request body: {e}")))?;
    let req: VideoGenerationRequest = serde_json::from_slice(&bytes)
        .map_err(|e| ApiError::invalid_request(format!("invalid JSON body: {e}")))?;
    let reference_bytes = if let Some(ref vid) = req.input_video {
        Some((decode_media_payload(vid, "input_video")?, true))
    } else if let Some(ref media) = req.input_reference {
        let is_video = media.starts_with("data:video/");
        Some((decode_media_payload(media, "input_reference")?, is_video))
    } else {
        None
    };
    Ok(ParsedVideoInput {
        request: req,
        reference_bytes,
    })
}

fn multipart_err(e: impl std::fmt::Display) -> ApiError {
    ApiError::invalid_request(format!("failed to read multipart field: {e}"))
}

fn parse_bool_str(raw: &str) -> Result<bool, ApiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(ApiError::invalid_request(format!(
            "invalid boolean value '{other}'; expected true or false"
        ))),
    }
}

fn decode_media_payload(raw: &str, field: &str) -> Result<Vec<u8>, ApiError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::invalid_request(format!(
            "`{field}` must not be empty"
        )));
    }
    let payload = if let Some((_, b64)) = trimmed.split_once(";base64,") {
        b64
    } else {
        trimmed
    };
    STANDARD.decode(payload).map_err(|e| {
        ApiError::invalid_request(format!("`{field}` must be valid base64 or a data URI: {e}"))
    })
}

struct PreparedVideoRun {
    handle: Arc<ModelHandle>,
    workflow_label: String,
    audio_output_label: Option<String>,
    exec_request: WorldExecutionRequest,
    value_range: PixelValueRange,
    audio_source_sample_rate_hz: u32,
    audio_sample_rate_hz: u32,
    audio_channels: u16,
    fps: f32,
    size_label: String,
    seconds_label: String,
    want_audio: bool,
}

async fn prepare_video_run(
    state: &AppState,
    parsed: ParsedVideoInput,
) -> Result<PreparedVideoRun, ApiError> {
    let req = parsed.request;
    let handle = resolve_model(&state.registry, &req.model).await?;
    let spec = world_spec(&handle)?;
    let want_audio = req.enable_audio.unwrap_or(false);
    let (image_ref, video_ref) = match parsed.reference_bytes {
        Some((bytes, true)) => (None, Some(bytes)),
        Some((bytes, false)) => (Some(bytes), None),
        None => (None, None),
    };
    let program = spec
        .select_video_workflow(want_audio, image_ref.is_some(), video_ref.is_some(), false)
        .ok_or_else(|| {
            ApiError::invalid_request(format!(
                "loaded model '{}' cannot satisfy this video request (want_audio={}, has_image_ref={}, has_video_ref={}); declared workflows: [{}]",
                handle.id,
                want_audio,
                image_ref.is_some(),
                video_ref.is_some(),
                spec.describe_capabilities()
            ))
        })?;
    let video_out = program.video_output.as_ref().ok_or_else(|| {
        ApiError::internal("selected video workflow lacks a declared video output")
    })?;

    let (width, height) =
        resolve_size_override(req.size.as_deref(), req.width, req.height, program)?;
    let fps = req
        .fps
        .or_else(|| WorldWorkflowProgram::default_f32(program.fps.as_ref()))
        .unwrap_or(DEFAULT_FPS);
    if !fps.is_finite() || fps <= 0.0 {
        return Err(ApiError::invalid_request(format!(
            "`fps` must be finite and positive, got {fps}"
        )));
    }
    let seconds = req.seconds.as_ref().map(SecondsField::as_f32).transpose()?;
    let num_frames = if let Some(n) = req.num_frames {
        if n == 0 {
            return Err(ApiError::invalid_request("`num_frames` must be >= 1"));
        }
        Some(n as i64)
    } else if let Some(secs) = seconds {
        Some(((secs * fps).round() as i64).max(1))
    } else {
        WorldWorkflowProgram::default_i64(program.num_frames.as_ref())
    };
    let resolved_seconds = seconds.unwrap_or_else(|| {
        num_frames
            .map(|n| n as f32 / fps)
            .unwrap_or(DEFAULT_VIDEO_SECONDS)
    });

    let exec_request = build_world_execution_request(
        &handle,
        program,
        WorldCallParams {
            prompt: &req.prompt,
            negative_prompt: &req.negative_prompt,
            seed: req.seed,
            steps: req.steps,
            guidance_scale: req.guidance_scale,
            denoising_strength: req.denoising_strength,
            width,
            height,
            num_frames,
            fps: Some(fps),
            enable_audio: Some(want_audio),
            image_ref,
            video_ref,
            action_input: None,
            action_domain_id: None,
            action_chunk_size: None,
            condition_frame_indices: req.condition_frame_indices,
            application_inputs: &req.application_inputs,
        },
    )?;

    let value_range = video_out.value_range;
    let workflow_label = program
        .workflow_name
        .clone()
        .unwrap_or_else(|| "<root>".to_string());
    let audio_output_label = program.audio_output.as_ref().map(|a| a.name.clone());
    let (audio_source_sample_rate_hz, audio_sample_rate_hz, audio_channels) = program
        .audio_output
        .as_ref()
        .and_then(|a| a.media.as_ref())
        .map(|m| {
            let target = m.sample_rate_hz.unwrap_or(48_000);
            let source = m.source_sample_rate_hz.unwrap_or(target);
            (source, target, m.channels.unwrap_or(2))
        })
        .unwrap_or((48_000, 48_000, 2));

    let size_label = match (width, height) {
        (Some(w), Some(h)) => format!("{w}x{h}"),
        _ => "auto".to_string(),
    };
    let seconds_label = format!("{resolved_seconds:.2}")
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_string();

    Ok(PreparedVideoRun {
        handle,
        workflow_label,
        audio_output_label,
        exec_request,
        value_range,
        audio_source_sample_rate_hz,
        audio_sample_rate_hz,
        audio_channels,
        fps,
        size_label,
        seconds_label,
        want_audio,
    })
}

async fn execute_and_mux_video(
    prepared: PreparedVideoRun,
) -> Result<(Vec<u8>, u32, u32, usize, f32, Option<u32>, Option<Vec<u8>>), ApiError> {
    let produced = prepared
        .handle
        .engine
        .run_world_workflow(prepared.exec_request)
        .await
        .map_err(map_generate_submit_error)?
        .map_err(|e| ApiError::internal(format!("video generation failed: {e:#}")))?;

    let video_tensor = produced.video.ok_or_else(|| {
        ApiError::internal(format!(
            "video workflow '{}' completed without emitting its declared video output",
            prepared.workflow_label
        ))
    })?;
    let frames = extract_rgb_frames(
        &video_tensor.values,
        &video_tensor.shape,
        prepared.value_range,
    )
    .map_err(|e| ApiError::internal(format!("failed to decode video frames: {e:#}")))?;

    let (audio_pcm, audio_ch) = if prepared.want_audio {
        let audio_tensor = produced.audio.ok_or_else(|| {
            ApiError::internal(format!(
                "workflow '{}' was asked for audio (enable_audio=true) but did not emit declared audio output '{}'",
                prepared.workflow_label,
                prepared.audio_output_label.as_deref().unwrap_or("<audio>")
            ))
        })?;
        if audio_tensor.values.is_empty() {
            return Err(ApiError::internal(format!(
                "workflow '{}' emitted an empty audio waveform for '{}'",
                prepared.workflow_label,
                prepared.audio_output_label.as_deref().unwrap_or("<audio>")
            )));
        }
        let (values, shape) =
            if prepared.audio_source_sample_rate_hz != prepared.audio_sample_rate_hz {
                let channels = usize::from(prepared.audio_channels).max(1);
                let source_samples = audio_tensor.values.len() / channels;
                let resampled = onnx_genai_engine::pipeline::resample_planar(
                    &audio_tensor.values[..channels * source_samples],
                    channels,
                    source_samples,
                    prepared.audio_source_sample_rate_hz,
                    prepared.audio_sample_rate_hz,
                )
                .map_err(|e| {
                    ApiError::internal(format!(
                        "failed to resample audio from {} Hz to {} Hz: {e:#}",
                        prepared.audio_source_sample_rate_hz, prepared.audio_sample_rate_hz
                    ))
                })?;
                let new_samples = (resampled.len() / channels) as i64;
                (resampled, vec![1, channels as i64, new_samples])
            } else {
                (audio_tensor.values, audio_tensor.shape)
            };
        let (pcm, ch) =
            float_audio_to_interleaved_i16(&values, &shape, Some(prepared.audio_channels))
                .map_err(|e| {
                    ApiError::internal(format!("failed to decode audio waveform: {e:#}"))
                })?;
        (Some(pcm), ch)
    } else {
        (None, prepared.audio_channels)
    };

    let audio_track = audio_pcm.as_deref().map(|pcm| AudioTrackInput {
        pcm_i16: pcm,
        sample_rate_hz: prepared.audio_sample_rate_hz,
        channels: audio_ch,
    });
    let wav_bytes = audio_pcm
        .as_deref()
        .map(|pcm| encode_interleaved_pcm16_wav(pcm, prepared.audio_sample_rate_hz, audio_ch));

    let mp4 = mux_mp4(&frames, prepared.fps, audio_track)
        .map_err(|e| ApiError::internal(format!("failed to mux MP4 output: {e:#}")))?;
    let sr = audio_pcm.as_ref().map(|_| prepared.audio_sample_rate_hz);
    Ok((
        mp4,
        frames.width,
        frames.height,
        frames.frames.len(),
        prepared.fps,
        sr,
        wav_bytes,
    ))
}

/// `POST /v1/videos` — OpenAI / SGLang / vLLM-Omni Asynchronous Video (+ Audio) Route.
pub(crate) async fn create_video_job(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Request,
) -> Result<(StatusCode, Json<VideoJobSnapshot>), ApiError> {
    let parsed = parse_video_request(&headers, request).await?;
    let prepared = prepare_video_run(&state, parsed).await?;
    let job = state.video_jobs.create_queued(
        prepared.handle.id.clone(),
        now_unix(),
        prepared.size_label.clone(),
        prepared.seconds_label.clone(),
        prepared.fps,
        prepared.want_audio,
    );
    let job_id = job.id.clone();
    let store = state.video_jobs.clone();
    tokio::spawn(async move {
        store.mark_in_progress(&job_id);
        match execute_and_mux_video(prepared).await {
            Ok((mp4, width, height, _nframes, _fps, audio_sr, _wav)) => {
                store.mark_completed(
                    &job_id,
                    now_unix(),
                    format!("{width}x{height}"),
                    audio_sr.is_some(),
                    mp4,
                );
            }
            Err(error) => {
                store.mark_failed(
                    &job_id,
                    now_unix(),
                    "generation_failed",
                    error.message_text(),
                );
            }
        }
    });
    Ok((StatusCode::ACCEPTED, Json(job)))
}

/// `GET /v1/videos/{id}` — Retrieve async video job status.
pub(crate) async fn get_video_job(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Json<VideoJobSnapshot>, ApiError> {
    let snapshot = state.video_jobs.get(&id).ok_or_else(|| {
        ApiError::not_found(format!(
            "video job '{id}' was not found; it may have expired or never existed"
        ))
    })?;
    Ok(Json(snapshot))
}

/// `GET /v1/videos/{id}/content` — Download completed MP4 bytes.
pub(crate) async fn get_video_job_content(
    State(state): State<AppState>,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, ApiError> {
    let (snapshot, bytes) = state.video_jobs.get_content(&id).ok_or_else(|| {
        ApiError::not_found(format!(
            "video job '{id}' was not found; it may have expired or never existed"
        ))
    })?;
    match snapshot.status {
        VideoJobStatus::Queued | VideoJobStatus::InProgress => Err(ApiError::conflict(format!(
            "video job '{id}' is currently '{:?}'; poll GET /v1/videos/{id} until status is 'completed'",
            snapshot.status
        ))),
        VideoJobStatus::Failed => Err(ApiError::internal(format!(
            "video job '{id}' failed: {}",
            snapshot
                .error
                .as_ref()
                .map_or("unknown error", |e| e.message.as_str())
        ))),
        VideoJobStatus::Completed => {
            let payload = bytes.ok_or_else(|| {
                ApiError::internal(format!(
                    "video job '{id}' completed without retained MP4 bytes"
                ))
            })?;
            let mut resp = Response::new(axum::body::Body::from(payload.to_vec()));
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static("video/mp4"));
            resp.headers_mut().insert(
                header::CONTENT_DISPOSITION,
                HeaderValue::from_str(&format!("inline; filename=\"{id}.mp4\""))
                    .unwrap_or_else(|_| HeaderValue::from_static("inline; filename=\"video.mp4\"")),
            );
            Ok(resp)
        }
    }
}

/// `POST /v1/videos/sync` — Synchronous Video (+ Audio) Route streaming raw `video/mp4` bytes.
pub(crate) async fn create_video_sync(
    State(state): State<AppState>,
    headers: HeaderMap,
    request: Request,
) -> Result<Response, ApiError> {
    let parsed = parse_video_request(&headers, request).await?;
    let prepared = prepare_video_run(&state, parsed).await?;
    let (mp4, width, height, frame_count, fps, audio_sr, _wav) =
        execute_and_mux_video(prepared).await?;
    let mut resp = Response::new(axum::body::Body::from(mp4));
    let h = resp.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("video/mp4"));
    if let Ok(v) = HeaderValue::from_str(&width.to_string()) {
        h.insert("x-video-width", v);
    }
    if let Ok(v) = HeaderValue::from_str(&height.to_string()) {
        h.insert("x-video-height", v);
    }
    if let Ok(v) = HeaderValue::from_str(&frame_count.to_string()) {
        h.insert("x-video-frames", v);
    }
    if let Ok(v) = HeaderValue::from_str(&format!("{fps}")) {
        h.insert("x-video-fps", v);
    }
    if let Some(sr) = audio_sr
        && let Ok(v) = HeaderValue::from_str(&sr.to_string())
    {
        h.insert("x-audio-sample-rate", v);
    }
    Ok(resp)
}

// ---------------------------------------------------------------------------
// 2. vLLM-Omni / Robotics Synchronous Action Policy Route:
//    POST /v1/actions/generations
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub(crate) struct ActionGenerationRequest {
    #[serde(default)]
    model: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    negative_prompt: String,
    /// `"policy"` (default), `"forward_dynamics"`, or `"inverse_dynamics"`.
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    domain_name: Option<String>,
    #[serde(default)]
    domain_id: Option<i64>,
    #[serde(default)]
    chunk_size: Option<usize>,
    /// Conditioning image (base64 or data URI) for `policy` / `forward_dynamics`.
    #[serde(default, alias = "observation", alias = "input_image")]
    image: Option<String>,
    /// Conditioning video (base64 or data URI) for `inverse_dynamics`.
    #[serde(default, alias = "input_video")]
    video: Option<String>,
    /// Conditioning action trajectory `[T, D]` for `forward_dynamics` or robot state vectors.
    #[serde(default, alias = "raw_actions", alias = "robot_state")]
    actions: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    fps: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default, alias = "num_inference_steps")]
    steps: Option<usize>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    return_video: bool,
    #[serde(default)]
    application_inputs: BTreeMap<String, WorldApplicationTensor>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ActionGenerationResponse {
    created: u64,
    model: String,
    mode: String,
    data: Vec<ActionChunkResult>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ActionChunkResult {
    actions: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    domain_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    domain_id: Option<i64>,
    chunk_size: usize,
    action_dim: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    video_b64: Option<String>,
}

pub(crate) async fn action_generations(
    State(state): State<AppState>,
    ApiJson(req): ApiJson<ActionGenerationRequest>,
) -> Result<Json<ActionGenerationResponse>, ApiError> {
    let handle = resolve_model(&state.registry, &req.model).await?;
    let result = execute_action_request(&handle, req).await?;
    Ok(Json(result))
}

async fn execute_action_request(
    handle: &Arc<ModelHandle>,
    req: ActionGenerationRequest,
) -> Result<ActionGenerationResponse, ApiError> {
    let spec = world_spec(handle)?;
    let mode = req
        .mode
        .as_deref()
        .unwrap_or_else(|| {
            if req.actions.is_some() {
                "forward_dynamics"
            } else if req.video.is_some() {
                "inverse_dynamics"
            } else {
                "policy"
            }
        })
        .to_ascii_lowercase();
    if !matches!(
        mode.as_str(),
        "policy" | "forward_dynamics" | "inverse_dynamics"
    ) {
        return Err(ApiError::invalid_request(format!(
            "unsupported action mode '{mode}'; expected one of 'policy', 'forward_dynamics', or 'inverse_dynamics'"
        )));
    }
    let resolved_domain_id = match (req.domain_id, req.domain_name.as_deref()) {
        (Some(id), _) => {
            if id < 0 {
                return Err(ApiError::invalid_request(format!(
                    "`domain_id` must be a non-negative integer, got {id}"
                )));
            }
            Some(id)
        }
        (None, Some(name)) => {
            return Err(ApiError::invalid_request(format!(
                "embodiment `domain_name` '{name}' cannot be mapped because the server is model-agnostic and package '{}' declares no domain name map; pass an explicit integer `domain_id` instead",
                handle.id
            )));
        }
        (None, None) => None,
    };

    let image_ref = req
        .image
        .as_deref()
        .map(|s| decode_media_payload(s, "image"))
        .transpose()?;
    let video_ref = req
        .video
        .as_deref()
        .map(|s| decode_media_payload(s, "video"))
        .transpose()?;
    let needs_action_output = mode != "forward_dynamics";
    let needs_video_output = mode == "forward_dynamics" || req.return_video;

    let program = spec
        .select_action_workflow(
            needs_action_output,
            needs_video_output,
            image_ref.is_some(),
            video_ref.is_some(),
            req.actions.is_some(),
        )
        .ok_or_else(|| {
            ApiError::invalid_request(format!(
                "loaded model '{}' cannot satisfy action mode '{mode}' (needs_action={}, needs_video={}, has_image={}, has_video={}, has_actions={}); declared workflows: [{}]",
                handle.id,
                needs_action_output,
                needs_video_output,
                image_ref.is_some(),
                video_ref.is_some(),
                req.actions.is_some(),
                spec.describe_capabilities()
            ))
        })?;

    let chunk_size: Option<i64> = if let Some(c) = req.chunk_size {
        if c == 0 {
            return Err(ApiError::invalid_request("`chunk_size` must be at least 1"));
        }
        let val = i64::try_from(c).map_err(|_| {
            ApiError::invalid_request(format!(
                "`chunk_size` {c} exceeds the supported signed 64-bit integer range"
            ))
        })?;
        Some(val)
    } else if let Some(actions) = req.actions.as_ref() {
        let val = i64::try_from(actions.len()).map_err(|_| {
            ApiError::invalid_request("`actions` length exceeds supported integer range")
        })?;
        Some(val)
    } else {
        WorldWorkflowProgram::default_i64(program.action_chunk_size.as_ref())
    };
    let num_frames = chunk_size
        .map(|c| {
            c.checked_add(1).ok_or_else(|| {
                ApiError::invalid_request(format!(
                    "`chunk_size` {c} overflows frame count derivation (`chunk_size + 1`)"
                ))
            })
        })
        .transpose()?;
    let fps = req
        .fps
        .or_else(|| WorldWorkflowProgram::default_f32(program.fps.as_ref()))
        .unwrap_or(DEFAULT_FPS);

    let exec_req = build_world_execution_request(
        handle,
        program,
        WorldCallParams {
            prompt: &req.prompt,
            negative_prompt: &req.negative_prompt,
            seed: req.seed,
            steps: req.steps,
            guidance_scale: req.guidance_scale,
            denoising_strength: None,
            width: None,
            height: None,
            num_frames,
            fps: Some(fps),
            enable_audio: Some(false),
            image_ref,
            video_ref,
            action_input: req.actions.clone(),
            action_domain_id: resolved_domain_id,
            action_chunk_size: chunk_size,
            condition_frame_indices: None,
            application_inputs: &req.application_inputs,
        },
    )?;

    let produced = handle
        .engine
        .run_world_workflow(exec_req)
        .await
        .map_err(map_generate_submit_error)?
        .map_err(|e| ApiError::internal(format!("action generation failed: {e:#}")))?;

    let (actions_rows, action_dim) = if let Some(act) = produced.action {
        extract_action_chunks(&act.values, &act.shape)?
    } else if !needs_action_output {
        (Vec::new(), 0)
    } else {
        return Err(ApiError::internal(
            "action workflow completed without emitting its declared action output",
        ));
    };

    let video_b64 = if needs_video_output
        && let Some(video_tensor) = produced.video
        && let Some(video_out) = program.video_output.as_ref()
    {
        let seq = extract_rgb_frames(
            &video_tensor.values,
            &video_tensor.shape,
            video_out.value_range,
        )
        .map_err(|e| ApiError::internal(format!("failed to decode action video frames: {e:#}")))?;
        let mp4 = mux_mp4(&seq, fps, None)
            .map_err(|e| ApiError::internal(format!("failed to mux action video MP4: {e:#}")))?;
        Some(STANDARD.encode(mp4))
    } else {
        None
    };

    let resolved_chunk_size = actions_rows.len();
    Ok(ActionGenerationResponse {
        created: now_unix(),
        model: handle.id.clone(),
        mode,
        data: vec![ActionChunkResult {
            actions: actions_rows,
            domain_name: req.domain_name,
            domain_id: resolved_domain_id,
            chunk_size: resolved_chunk_size,
            action_dim,
            video_b64,
        }],
    })
}

fn extract_action_chunks(
    values: &[f32],
    shape: &[i64],
) -> Result<(Vec<Vec<f32>>, usize), ApiError> {
    let dims: Vec<usize> = shape
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| {
                ApiError::internal(format!("action output contains negative dim in {shape:?}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let (steps, dim) = match dims.as_slice() {
        [b, t, d] if *b >= 1 => (*t, *d),
        [t, d] => (*t, *d),
        [d] => (1, *d),
        _ => {
            return Err(ApiError::internal(format!(
                "unsupported action output shape {shape:?}; expected [B, T, D], [T, D], or [D]"
            )));
        }
    };
    let mut rows = Vec::with_capacity(steps);
    for t in 0..steps {
        let start = t * dim;
        let end = start + dim;
        let slice = values.get(start..end).ok_or_else(|| {
            ApiError::internal(format!(
                "action output tensor truncated at {end} (len={}, shape={shape:?})",
                values.len()
            ))
        })?;
        rows.push(slice.to_vec());
    }
    Ok((rows, dim))
}

// ---------------------------------------------------------------------------
// 3. NVIDIA NIM Unified World Model Route: POST /v1/infer
// ---------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
pub(crate) struct NimTransferParams {
    #[serde(default)]
    video: Option<String>,
    #[serde(default)]
    condition_frame_indices: Option<Vec<i64>>,
    #[serde(default)]
    denoising_strength: Option<f32>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct NimActionParams {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    domain_name: Option<String>,
    #[serde(default)]
    domain_id: Option<i64>,
    #[serde(default)]
    chunk_size: Option<usize>,
    #[serde(default, alias = "raw_actions")]
    actions: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    return_video: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
pub(crate) struct NimInferRequest {
    #[serde(default)]
    model: String,
    /// Explicit NIM mode selector: `t2i`, `image`, `t2v`, `i2v`, `v2v`, `transfer`,
    /// `sim_transfer`, `policy`, `forward_dynamics`, `inverse_dynamics`, `action`,
    /// `reason`, or `chat`. When omitted, inferred cleanly from the payload.
    #[serde(default)]
    model_mode: Option<String>,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    negative_prompt: String,
    #[serde(default, alias = "input_image", alias = "input_reference")]
    image: Option<String>,
    #[serde(default, alias = "input_video")]
    video: Option<String>,
    #[serde(default)]
    transfer: Option<NimTransferParams>,
    #[serde(default)]
    action_params: Option<NimActionParams>,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    num_frames: Option<usize>,
    #[serde(default)]
    seconds: Option<SecondsField>,
    #[serde(default)]
    fps: Option<f32>,
    #[serde(default, alias = "audio", alias = "enable_audio")]
    enable_sound: Option<bool>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default, alias = "num_inference_steps")]
    steps: Option<usize>,
    #[serde(default)]
    guidance_scale: Option<f32>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    messages: Option<Vec<crate::types::ChatMessage>>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    application_inputs: BTreeMap<String, WorldApplicationTensor>,
}

#[derive(Debug, Serialize)]
pub(crate) struct NimInferResponse {
    id: String,
    object: &'static str,
    model: String,
    mode: String,
    created: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    media: Option<NimMediaEnvelope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    actions: Option<ActionChunkResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct NimMediaEnvelope {
    mime_type: &'static str,
    b64: String,
    width: u32,
    height: u32,
    num_frames: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    fps: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_mime_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audio_sample_rate_hz: Option<u32>,
}

/// `POST /v1/infer` — NVIDIA NIM Unified World Model Route.
pub(crate) async fn nim_infer(
    State(state): State<AppState>,
    ApiJson(req): ApiJson<NimInferRequest>,
) -> Result<Json<NimInferResponse>, ApiError> {
    let created = now_unix();
    let req_id = format!("nim_{created}");
    let resolved_mode = resolve_nim_mode(&req)?;

    match resolved_mode.as_str() {
        "t2i" | "image" => {
            let handle = resolve_model(&state.registry, &req.model).await?;
            let spec = world_spec(&handle)?;
            let image_ref = req
                .image
                .as_deref()
                .map(|s| decode_media_payload(s, "image"))
                .transpose()?;
            let program = spec
                .select_image_workflow(image_ref.is_some())
                .ok_or_else(|| {
                    ApiError::invalid_request(format!(
                        "loaded model '{}' cannot serve NIM mode '{resolved_mode}'; declared workflows: [{}]",
                        handle.id,
                        spec.describe_capabilities()
                    ))
                })?;
            let (width, height) =
                resolve_size_override(req.size.as_deref(), req.width, req.height, program)?;
            let exec_req = build_world_execution_request(
                &handle,
                program,
                WorldCallParams {
                    prompt: &req.prompt,
                    negative_prompt: &req.negative_prompt,
                    seed: req.seed,
                    steps: req.steps,
                    guidance_scale: req.guidance_scale,
                    denoising_strength: None,
                    width,
                    height,
                    num_frames: Some(1),
                    fps: None,
                    enable_audio: Some(false),
                    image_ref,
                    video_ref: None,
                    action_input: None,
                    action_domain_id: None,
                    action_chunk_size: None,
                    condition_frame_indices: None,
                    application_inputs: &req.application_inputs,
                },
            )?;
            let produced = handle
                .engine
                .run_world_workflow(exec_req)
                .await
                .map_err(map_generate_submit_error)?
                .map_err(|e| ApiError::internal(format!("NIM image inference failed: {e:#}")))?;

            let (tensor, value_range) = match (produced.image, produced.video) {
                (Some(t), _) => (
                    t,
                    program
                        .image_output
                        .as_ref()
                        .map_or(PixelValueRange::NegativeOneToOne, |o| o.value_range),
                ),
                (None, Some(t)) => (
                    t,
                    program
                        .video_output
                        .as_ref()
                        .map_or(PixelValueRange::NegativeOneToOne, |o| o.value_range),
                ),
                (None, None) => {
                    return Err(ApiError::internal(
                        "workflow completed without emitting an image or video frame",
                    ));
                }
            };
            let seq =
                extract_rgb_frames(&tensor.values, &tensor.shape, value_range).map_err(|e| {
                    ApiError::internal(format!("failed to decode generated image: {e:#}"))
                })?;
            let (fmt, mime) = match req
                .output_format
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("jpeg" | "jpg") => (ImageFormat::Jpeg, "image/jpeg"),
                None | Some("png") => (ImageFormat::Png, "image/png"),
                Some(other) => {
                    return Err(ApiError::invalid_request(format!(
                        "unsupported `output_format` '{other}'; expected 'png' or 'jpeg'"
                    )));
                }
            };
            let encoded = encode_rgb_image(seq.width, seq.height, &seq.frames[0], fmt)
                .map_err(|e| ApiError::internal(format!("failed to encode image: {e:#}")))?;
            Ok(Json(NimInferResponse {
                id: req_id,
                object: "world.inference",
                model: handle.id.clone(),
                mode: "t2i".to_string(),
                created,
                media: Some(NimMediaEnvelope {
                    mime_type: mime,
                    b64: STANDARD.encode(encoded),
                    width: seq.width,
                    height: seq.height,
                    num_frames: 1,
                    fps: None,
                    audio_b64: None,
                    audio_mime_type: None,
                    audio_sample_rate_hz: None,
                }),
                actions: None,
                text: None,
            }))
        }
        "t2v" | "i2v" | "v2v" | "transfer" | "sim_transfer" => {
            let transfer_video = req.transfer.as_ref().and_then(|t| t.video.clone());
            let transfer_indices = req
                .transfer
                .as_ref()
                .and_then(|t| t.condition_frame_indices.clone());
            let transfer_strength = req.transfer.as_ref().and_then(|t| t.denoising_strength);
            let input_video = req.video.or(transfer_video);
            let reference_bytes = if let Some(ref vid) = input_video {
                Some((decode_media_payload(vid, "video")?, true))
            } else if let Some(ref img) = req.image {
                Some((decode_media_payload(img, "image")?, false))
            } else {
                None
            };
            let parsed = ParsedVideoInput {
                request: VideoGenerationRequest {
                    model: req.model,
                    prompt: req.prompt,
                    negative_prompt: req.negative_prompt,
                    input_reference: None,
                    input_video: None,
                    size: req.size,
                    width: req.width,
                    height: req.height,
                    seconds: req.seconds,
                    num_frames: req.num_frames,
                    fps: req.fps,
                    enable_audio: req.enable_sound,
                    seed: req.seed,
                    steps: req.steps,
                    guidance_scale: req.guidance_scale,
                    condition_frame_indices: transfer_indices,
                    denoising_strength: transfer_strength,
                    application_inputs: req.application_inputs,
                },
                reference_bytes,
            };
            let prepared = prepare_video_run(&state, parsed).await?;
            let model_id = prepared.handle.id.clone();
            let (mp4, width, height, frame_count, fps, audio_sr, wav_bytes) =
                execute_and_mux_video(prepared).await?;
            Ok(Json(NimInferResponse {
                id: req_id,
                object: "world.inference",
                model: model_id,
                mode: resolved_mode,
                created,
                media: Some(NimMediaEnvelope {
                    mime_type: "video/mp4",
                    b64: STANDARD.encode(mp4),
                    width,
                    height,
                    num_frames: frame_count,
                    fps: Some(fps),
                    audio_b64: wav_bytes.map(|w| STANDARD.encode(w)),
                    audio_mime_type: audio_sr.map(|_| "audio/wav"),
                    audio_sample_rate_hz: audio_sr,
                }),
                actions: None,
                text: None,
            }))
        }
        "policy" | "forward_dynamics" | "inverse_dynamics" | "action" => {
            let handle = resolve_model(&state.registry, &req.model).await?;
            let params = req.action_params.unwrap_or_default();
            let action_mode = params
                .mode
                .or_else(|| (resolved_mode != "action").then(|| resolved_mode.clone()));
            let action_req = ActionGenerationRequest {
                model: req.model,
                prompt: req.prompt,
                negative_prompt: req.negative_prompt,
                mode: action_mode,
                domain_name: params.domain_name,
                domain_id: params.domain_id,
                chunk_size: params.chunk_size,
                image: req.image,
                video: req.video,
                actions: params.actions,
                fps: req.fps,
                seed: req.seed,
                steps: req.steps,
                guidance_scale: req.guidance_scale,
                return_video: params.return_video.unwrap_or(false),
                application_inputs: req.application_inputs,
            };
            let mut resp = execute_action_request(&handle, action_req).await?;
            let chunk = resp.data.pop();
            let media = chunk.as_ref().and_then(|c| {
                c.video_b64.as_ref().map(|b64| NimMediaEnvelope {
                    mime_type: "video/mp4",
                    b64: b64.clone(),
                    width: 0,
                    height: 0,
                    num_frames: c.chunk_size + 1,
                    fps: req.fps.or(Some(DEFAULT_FPS)),
                    audio_b64: None,
                    audio_mime_type: None,
                    audio_sample_rate_hz: None,
                })
            });
            Ok(Json(NimInferResponse {
                id: req_id,
                object: "world.inference",
                model: resp.model,
                mode: resp.mode,
                created,
                media,
                actions: chunk,
                text: None,
            }))
        }
        "reason" | "chat" | "understand" => {
            // Delegate cleanly to the server's existing chat/reasoner completion path!
            let messages = req.messages.unwrap_or_else(|| {
                vec![crate::types::ChatMessage {
                    role: "user".to_string(),
                    content: Some(crate::types::ChatMessageContent::Text(req.prompt.clone())),
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                    reasoning_content: None,
                }]
            });
            let mut chat_map = serde_json::Map::new();
            chat_map.insert("model".to_string(), json!(req.model));
            chat_map.insert("messages".to_string(), json!(messages));
            chat_map.insert("stream".to_string(), json!(false));
            if let Some(max_tokens) = req.max_tokens {
                chat_map.insert("max_tokens".to_string(), json!(max_tokens));
            }
            let response = super::completions::chat_completions(
                State(state),
                HeaderMap::new(),
                ApiJson(chat_map),
            )
            .await?;
            let body_bytes = axum::body::to_bytes(response.into_body(), 16 * 1024 * 1024)
                .await
                .map_err(|e| ApiError::internal(format!("failed to read reason response: {e}")))?;
            let parsed: JsonValue = serde_json::from_slice(&body_bytes).map_err(|e| {
                ApiError::internal(format!("failed to decode reason response JSON: {e}"))
            })?;
            let model_name = parsed
                .get("model")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            let text = parsed
                .pointer("/choices/0/message/content")
                .and_then(JsonValue::as_str)
                .unwrap_or("")
                .to_string();
            Ok(Json(NimInferResponse {
                id: req_id,
                object: "world.inference",
                model: model_name,
                mode: "reason".to_string(),
                created,
                media: None,
                actions: None,
                text: Some(text),
            }))
        }
        other => Err(ApiError::invalid_request(format!(
            "unsupported NIM `model_mode` '{other}'; expected one of: t2i, t2v, i2v, v2v, transfer, sim_transfer, policy, forward_dynamics, inverse_dynamics, action, reason"
        ))),
    }
}

fn resolve_nim_mode(req: &NimInferRequest) -> Result<String, ApiError> {
    if let Some(mode) = &req.model_mode {
        return Ok(mode.trim().to_ascii_lowercase());
    }
    if let Some(action) = &req.action_params {
        return Ok(action
            .mode
            .as_deref()
            .map(str::to_ascii_lowercase)
            .unwrap_or_else(|| {
                if action.actions.is_some() {
                    "forward_dynamics".to_string()
                } else if req.video.is_some() {
                    "inverse_dynamics".to_string()
                } else {
                    "policy".to_string()
                }
            }));
    }
    if req.transfer.is_some() {
        return Ok("sim_transfer".to_string());
    }
    if req.messages.is_some() {
        return Ok("reason".to_string());
    }
    if req.num_frames == Some(1) {
        return Ok("t2i".to_string());
    }
    if req.video.is_some() {
        return Ok("v2v".to_string());
    }
    if req.image.is_some() {
        return Ok("i2v".to_string());
    }
    Ok("t2v".to_string())
}

// ---------------------------------------------------------------------------
// Shared workflow lowering helpers
// ---------------------------------------------------------------------------

pub(crate) fn world_spec(handle: &ModelHandle) -> Result<&WorldModelSpec, ApiError> {
    handle.world_model.as_ref().ok_or_else(|| {
        ApiError::invalid_request(format!(
            "model '{}' declares no image, video, audio, or action generation workflow in inference metadata",
            handle.id
        ))
    })
}

fn parse_size_str(raw: &str) -> Result<(u32, u32), ApiError> {
    let (w, h) = raw.split_once('x').ok_or_else(|| {
        ApiError::invalid_request(format!(
            "invalid `size` '{raw}'; expected '<width>x<height>' such as '1280x720'"
        ))
    })?;
    let width = w
        .trim()
        .parse::<u32>()
        .map_err(|_| ApiError::invalid_request(format!("invalid width in `size` '{raw}'")))?;
    let height = h
        .trim()
        .parse::<u32>()
        .map_err(|_| ApiError::invalid_request(format!("invalid height in `size` '{raw}'")))?;
    if width == 0 || height == 0 {
        return Err(ApiError::invalid_request(
            "`size` width and height must both be positive",
        ));
    }
    Ok((width, height))
}

fn resolve_size_override(
    size: Option<&str>,
    width: Option<u32>,
    height: Option<u32>,
    program: &WorldWorkflowProgram,
) -> Result<(Option<u32>, Option<u32>), ApiError> {
    let (mut w, mut h) = match size {
        Some(raw) => {
            let (sw, sh) = parse_size_str(raw)?;
            (Some(sw), Some(sh))
        }
        None => (width, height),
    };
    if w.is_none() {
        w = WorldWorkflowProgram::default_i64(program.width.as_ref())
            .and_then(|v| u32::try_from(v).ok());
    }
    if h.is_none() {
        h = WorldWorkflowProgram::default_i64(program.height.as_ref())
            .and_then(|v| u32::try_from(v).ok());
    }
    Ok((w, h))
}

pub(crate) struct WorldCallParams<'a> {
    pub(crate) prompt: &'a str,
    pub(crate) negative_prompt: &'a str,
    pub(crate) seed: Option<i64>,
    pub(crate) steps: Option<usize>,
    pub(crate) guidance_scale: Option<f32>,
    pub(crate) denoising_strength: Option<f32>,
    pub(crate) width: Option<u32>,
    pub(crate) height: Option<u32>,
    pub(crate) num_frames: Option<i64>,
    pub(crate) fps: Option<f32>,
    pub(crate) enable_audio: Option<bool>,
    pub(crate) image_ref: Option<Vec<u8>>,
    pub(crate) video_ref: Option<Vec<u8>>,
    pub(crate) action_input: Option<Vec<Vec<f32>>>,
    pub(crate) action_domain_id: Option<i64>,
    pub(crate) action_chunk_size: Option<i64>,
    pub(crate) condition_frame_indices: Option<Vec<i64>>,
    pub(crate) application_inputs: &'a BTreeMap<String, WorldApplicationTensor>,
}

/// Resolve the effective negative prompt when a caller (such as OpenAI
/// `POST /v1/images/generations`) omits `negative_prompt`:
/// 1. Explicit non-empty caller `negative_prompt` wins.
/// 2. Otherwise honor any metadata-declared string `default` on the binding.
/// 3. Otherwise, if `prompt` uses ChatML framing (`<|im_start|>user\n...<|im_end|>`),
///    preserve the exact surrounding system/assistant envelope with an empty
///    user turn so CFG negative conditioning stays in-distribution.
fn resolve_effective_negative_prompt(
    prompt: &str,
    negative_prompt: &str,
    metadata_default: Option<&str>,
) -> String {
    if !negative_prompt.is_empty() {
        return negative_prompt.to_owned();
    }
    if let Some(default) = metadata_default
        && !default.is_empty()
    {
        return default.to_owned();
    }
    const USER_OPEN: &str = "<|im_start|>user\n";
    const TURN_CLOSE: &str = "<|im_end|>";
    if let Some(u_start) = prompt.find(USER_OPEN) {
        let body_start = u_start + USER_OPEN.len();
        if let Some(rel_end) = prompt[body_start..].find(TURN_CLOSE) {
            let body_end = body_start + rel_end;
            let mut out = String::with_capacity(prompt.len() - rel_end);
            out.push_str(&prompt[..body_start]);
            out.push_str(&prompt[body_end..]);
            return out;
        }
    }
    String::new()
}

/// Render a model-authored Jinja `prompt_template` declared on a `WorkflowInput`
/// with generic workflow request variables. Returns `Ok(rendered)` cleanly or an
/// actionable `ApiError` identifying the input whose template failed.
pub(crate) fn render_workflow_prompt_template(
    input_name: &str,
    template_source: &str,
    context: &BTreeMap<String, serde_json::Value>,
) -> Result<String, ApiError> {
    let template = onnx_genai_model_io::ChatTemplate::from_source(template_source);
    template
        .render_with_limited_kwargs(
            &[],
            None,
            false,
            None,
            context,
            onnx_genai_model_io::TemplateLimits {
                max_output_bytes: std::num::NonZeroUsize::new(256 * 1024).expect("non-zero limit"),
                max_operations: std::num::NonZeroU64::new(100_000).expect("non-zero limit"),
            },
        )
        .map_err(|error| {
            ApiError::invalid_request(format!(
                "failed to render workflow input '{input_name}' prompt_template: {error}"
            ))
        })
}

pub(crate) fn build_world_execution_request(
    handle: &ModelHandle,
    program: &WorldWorkflowProgram,
    params: WorldCallParams<'_>,
) -> Result<WorldExecutionRequest, ApiError> {
    let mut inputs = Vec::new();
    let mut shape_symbols = BTreeMap::from([("batch".to_string(), 1i64)]);

    for (name, binding) in &program.application_inputs {
        if binding.required && !params.application_inputs.contains_key(name) {
            return Err(ApiError::invalid_request(format!(
                "required workflow application input '{name}' was not provided"
            )));
        }
    }
    for (name, tensor) in params.application_inputs {
        let binding = program.application_inputs.get(name).ok_or_else(|| {
            ApiError::invalid_request(format!(
                "application input '{name}' is not declared by the selected workflow"
            ))
        })?;
        inputs.push((
            name.clone(),
            tensor.lower(&binding.contract, &mut shape_symbols)?,
        ));
    }

    let resolved_width = params
        .width
        .map(i64::from)
        .or_else(|| WorldWorkflowProgram::default_i64(program.width.as_ref()));
    let resolved_height = params
        .height
        .map(i64::from)
        .or_else(|| WorldWorkflowProgram::default_i64(program.height.as_ref()));
    let resolved_num_frames = params
        .num_frames
        .or_else(|| WorldWorkflowProgram::default_i64(program.num_frames.as_ref()));
    let resolved_fps = params
        .fps
        .or_else(|| WorldWorkflowProgram::default_f32(program.fps.as_ref()));
    let resolved_steps = params
        .steps
        .map(|s| s as i64)
        .or_else(|| WorldWorkflowProgram::default_i64(program.steps.as_ref()))
        .unwrap_or(1)
        .max(1);
    let resolved_guidance = params
        .guidance_scale
        .or_else(|| WorldWorkflowProgram::default_f32(program.guidance_scale.as_ref()));

    let resolved_neg_seed = if !params.negative_prompt.is_empty() {
        params.negative_prompt
    } else {
        WorldWorkflowProgram::default_str(program.negative_prompt_tokens.as_ref()).unwrap_or("")
    };

    let build_template_context = || -> BTreeMap<String, serde_json::Value> {
        let mut ctx = BTreeMap::new();
        ctx.insert("prompt".to_string(), serde_json::json!(params.prompt));
        ctx.insert(
            "negative_prompt".to_string(),
            serde_json::json!(resolved_neg_seed),
        );
        if let Some(w) = resolved_width {
            ctx.insert("width".to_string(), serde_json::json!(w));
        }
        if let Some(h) = resolved_height {
            ctx.insert("height".to_string(), serde_json::json!(h));
        }
        if let Some(nf) = resolved_num_frames {
            ctx.insert("num_frames".to_string(), serde_json::json!(nf));
        }
        if let Some(fps) = resolved_fps {
            ctx.insert("fps".to_string(), serde_json::json!(fps));
            if let Some(nf) = resolved_num_frames
                && nf > 0
                && fps > 0.0
            {
                let secs = (nf as f64) / f64::from(fps);
                ctx.insert("seconds".to_string(), serde_json::json!(secs));
            }
        }
        if let Some(ea) = params.enable_audio {
            ctx.insert("enable_audio".to_string(), serde_json::json!(ea));
        }
        ctx.insert("steps".to_string(), serde_json::json!(resolved_steps));
        if let Some(gs) = resolved_guidance {
            ctx.insert("guidance_scale".to_string(), serde_json::json!(gs));
        }
        ctx
    };

    let mut prompt_tokens = Vec::new();
    if let Some(binding) = &program.prompt_tokens {
        let needs_ctx = binding.prompt_template.is_some()
            || program
                .negative_prompt_tokens
                .as_ref()
                .is_some_and(|neg| neg.prompt_template.is_some());
        let template_ctx = needs_ctx.then(build_template_context);
        let formatted_prompt = match (&binding.prompt_template, &template_ctx) {
            (Some(template), Some(ctx)) => {
                render_workflow_prompt_template(&binding.name, template, ctx)?
            }
            _ => params.prompt.to_owned(),
        };
        prompt_tokens = handle
            .tokenizer
            .encode(&formatted_prompt)
            .map_err(|e| ApiError::invalid_request(format!("failed to tokenize prompt: {e}")))?;
        if let Some(neg_binding) = &program.negative_prompt_tokens {
            let effective_neg = match (&neg_binding.prompt_template, &template_ctx) {
                (Some(template), Some(ctx)) => {
                    render_workflow_prompt_template(&neg_binding.name, template, ctx)?
                }
                _ => resolve_effective_negative_prompt(
                    &formatted_prompt,
                    params.negative_prompt,
                    WorldWorkflowProgram::default_str(Some(neg_binding)),
                ),
            };
            if !effective_neg.is_empty() || neg_binding.required {
                let mut neg_tokens = handle.tokenizer.encode(&effective_neg).map_err(|e| {
                    ApiError::invalid_request(format!("failed to tokenize negative_prompt: {e}"))
                })?;
                let pad = ["<pad>", "[PAD]", "<|pad|>", "<|endoftext|>"]
                    .into_iter()
                    .find_map(|tok| handle.tokenizer.token_id(tok))
                    .unwrap_or(0);
                let target = prompt_tokens.len().max(neg_tokens.len()).max(1);
                prompt_tokens.resize(target, pad);
                neg_tokens.resize(target, pad);
                inputs.push((
                    neg_binding.name.clone(),
                    token_input(neg_binding, &neg_tokens)
                        .map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
                ));
            }
        }
        inputs.push((
            binding.name.clone(),
            token_input(binding, &prompt_tokens)
                .map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }

    let seed = params
        .seed
        .filter(|&s| s >= 0)
        .or_else(|| WorldWorkflowProgram::default_i64(program.seed.as_ref()))
        .unwrap_or(0)
        .max(0);
    if let Some(binding) = &program.seed {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, seed).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }

    let steps = resolved_steps;
    if let Some(binding) = &program.steps {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, steps).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }

    if let Some(binding) = &program.guidance_scale
        && let Some(val) = resolved_guidance
    {
        inputs.push((
            binding.name.clone(),
            scalar_f32(binding, val).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.denoising_strength
        && let Some(val) = params
            .denoising_strength
            .or_else(|| WorldWorkflowProgram::default_f32(Some(binding)))
    {
        inputs.push((
            binding.name.clone(),
            scalar_f32(binding, val).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.width
        && let Some(w) = resolved_width
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, w).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.height
        && let Some(h) = resolved_height
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, h).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.num_frames
        && let Some(nf) = params.num_frames
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, nf).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.fps
        && let Some(fps) = params.fps
    {
        inputs.push((
            binding.name.clone(),
            scalar_f32(binding, fps).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.enable_audio
        && let Some(ea) = params.enable_audio
    {
        inputs.push((
            binding.name.clone(),
            scalar_bool(binding, ea).map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(bytes) = params.image_ref
        && let Some(binding) = &program.media
    {
        inputs.push((binding.name.clone(), WorldInputValue::Bytes(bytes)));
    }
    if let Some(bytes) = params.video_ref {
        if let Some(binding) = &program.video_media {
            inputs.push((binding.name.clone(), WorldInputValue::Bytes(bytes)));
        } else if let Some(binding) = &program.media {
            inputs.push((binding.name.clone(), WorldInputValue::Bytes(bytes)));
        }
    }
    if let Some(rows) = params.action_input
        && let Some(binding) = &program.action_input
    {
        inputs.push((
            binding.name.clone(),
            action_matrix_input(binding, &rows)
                .map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(domain_id) = params.action_domain_id
        && let Some(binding) = &program.action_domain_id
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, domain_id)
                .map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(chunk_size) = params.action_chunk_size
        && let Some(binding) = &program.action_chunk_size
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, chunk_size)
                .map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(indices) = params.condition_frame_indices
        && let Some(binding) = &program.condition_frame_indices
    {
        inputs.push((
            binding.name.clone(),
            i64_vector_input(binding, indices)
                .map_err(|e| ApiError::invalid_request(format!("{e:#}")))?,
        ));
    }

    Ok(WorldExecutionRequest {
        workflow_name: program.workflow_name.clone(),
        request: GenerateRequest {
            prompt: GeneratePrompt::TokenIds(prompt_tokens),
            options: GenerateOptions {
                max_new_tokens: usize::try_from(steps).unwrap_or(1),
                max_context: handle.model_max_context,
                seed: Some(seed as u64),
                ..GenerateOptions::default()
            },
        },
        inputs,
        image_output_name: program.image_output.as_ref().map(|o| o.name.clone()),
        video_output_name: program.video_output.as_ref().map(|o| o.name.clone()),
        audio_output_name: program.audio_output.as_ref().map(|o| o.name.clone()),
        action_output_name: program.action_output.as_ref().map(|o| o.name.clone()),
    })
}

fn encode_interleaved_pcm16_wav(pcm: &[i16], sample_rate_hz: u32, channels: u16) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let byte_rate = sample_rate_hz * u32::from(channels) * 2;
    let block_align = channels * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_be_bytes().map(|_| 0u8)); // overwritten below
    let riff_size = 36 + data_bytes;
    wav[4..8].copy_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate_hz.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in pcm {
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

/// Helper used by `/v1/images/generations` when an omnimodal model declares its
/// image generator in `additional_workflows` or via a `Video` workflow with `num_frames=1`.
pub(crate) async fn execute_world_image_for_openai(
    handle: &ModelHandle,
    prompt: &str,
    size: Option<&str>,
    seed: Option<i64>,
    output_format: ImageFormat,
    application_inputs: &BTreeMap<String, WorldApplicationTensor>,
) -> Result<Vec<u8>, ApiError> {
    let spec = world_spec(handle)?;
    let program = spec.select_image_workflow(false).ok_or_else(|| {
        ApiError::invalid_request(format!(
            "model '{}' declares no text-to-image workflow; declared workflows: [{}]",
            handle.id,
            spec.describe_capabilities()
        ))
    })?;
    let (width, height) = resolve_size_override(size, None, None, program)?;
    let exec_req = build_world_execution_request(
        handle,
        program,
        WorldCallParams {
            prompt,
            negative_prompt: "",
            seed,
            steps: None,
            guidance_scale: None,
            denoising_strength: None,
            width,
            height,
            num_frames: Some(1),
            fps: None,
            enable_audio: Some(false),
            image_ref: None,
            video_ref: None,
            action_input: None,
            action_domain_id: None,
            action_chunk_size: None,
            condition_frame_indices: None,
            application_inputs,
        },
    )?;
    let produced = handle
        .engine
        .run_world_workflow(exec_req)
        .await
        .map_err(map_generate_submit_error)?
        .map_err(|e| ApiError::internal(format!("image generation failed: {e:#}")))?;

    let (tensor, value_range) = match (produced.image, produced.video) {
        (Some(t), _) => (
            t,
            program
                .image_output
                .as_ref()
                .map_or(PixelValueRange::NegativeOneToOne, |o| o.value_range),
        ),
        (None, Some(t)) => (
            t,
            program
                .video_output
                .as_ref()
                .map_or(PixelValueRange::NegativeOneToOne, |o| o.value_range),
        ),
        (None, None) => {
            return Err(ApiError::internal(
                "image workflow completed without emitting its declared visual output",
            ));
        }
    };
    let seq = extract_rgb_frames(&tensor.values, &tensor.shape, value_range)
        .map_err(|e| ApiError::internal(format!("failed to decode generated image: {e:#}")))?;
    encode_rgb_image(seq.width, seq.height, &seq.frames[0], output_format)
        .map_err(|e| ApiError::internal(format!("failed to encode generated image: {e:#}")))
}

#[cfg(test)]
mod tests {
    use super::resolve_effective_negative_prompt;

    #[test]
    fn resolve_effective_negative_prompt_precedence_and_chatml_synthesis() {
        // Explicit caller negative prompt always wins.
        assert_eq!(
            resolve_effective_negative_prompt("hello", "blurry", Some("default neg")),
            "blurry"
        );
        // Metadata default is used when caller omits negative_prompt.
        assert_eq!(
            resolve_effective_negative_prompt("hello", "", Some("default neg")),
            "default neg"
        );
        // ChatML-framed prompt synthesizes matching empty-user envelope.
        let chatml = "<|im_start|>system\nYou are helpful.<|im_end|>\n\
                      <|im_start|>user\nA golden retriever puppy<|im_end|>\n\
                      <|im_start|>assistant\n";
        assert_eq!(
            resolve_effective_negative_prompt(chatml, "", None),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n\
             <|im_start|>user\n<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        // Plain prompt with no metadata default remains empty.
        assert_eq!(resolve_effective_negative_prompt("plain", "", None), "");
    }

    #[test]
    fn render_workflow_prompt_template_renders_conditioning_and_passthrough() {
        use std::collections::BTreeMap;

        let tmpl = "{% if '<|im_start|>' in prompt %}{{ prompt }}{% else %}<|im_start|>user\n{{ prompt }} {{ height }}x{{ width }} @ {{ fps }}fps ({{ seconds }}s)<|im_end|>{% endif %}";
        let ctx = BTreeMap::from([
            (
                "prompt".to_string(),
                serde_json::json!("Crashing ocean waves"),
            ),
            ("width".to_string(), serde_json::json!(384)),
            ("height".to_string(), serde_json::json!(224)),
            ("fps".to_string(), serde_json::json!(12)),
            ("seconds".to_string(), serde_json::json!(1.5)),
        ]);
        let rendered = super::render_workflow_prompt_template("request.prompt_ids", tmpl, &ctx)
            .expect("render plain prompt");
        assert_eq!(
            rendered,
            "<|im_start|>user\nCrashing ocean waves 224x384 @ 12fps (1.5s)<|im_end|>"
        );

        let raw_chatml = "<|im_start|>user\nAlready framed<|im_end|>";
        let ctx_chatml = BTreeMap::from([("prompt".to_string(), serde_json::json!(raw_chatml))]);
        let rendered_chatml =
            super::render_workflow_prompt_template("request.prompt_ids", tmpl, &ctx_chatml)
                .expect("passthrough pre-framed prompt");
        assert_eq!(rendered_chatml, raw_chatml);
    }
}
