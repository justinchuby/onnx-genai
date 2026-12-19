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

use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};

use super::{ApiError, ApiJson, AppState, map_generate_submit_error, now_unix, resolve_model};
use crate::{
    registry::ModelHandle,
    video_jobs::{VideoJobSnapshot, VideoJobStatus},
};

use crate::world_model::execution::{
    ActionChunkResult, ActionGenerationRequest, DEFAULT_FPS, EncodedVideo, PreparedVideoRun,
    SecondsField, VideoGenerationRequest, VideoReference, WorkflowError, decode_media_payload,
    execute_action, execute_and_mux_video, prepare_video,
};
impl From<WorkflowError> for ApiError {
    fn from(error: WorkflowError) -> Self {
        match error {
            WorkflowError::Input(error) => error.into(),
            WorkflowError::Submit(error) => map_generate_submit_error(error),
        }
    }
}
struct ParsedVideoInput {
    request: VideoGenerationRequest,
    reference_bytes: Option<VideoReference>,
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
        let mut reference_bytes: Option<VideoReference> = None;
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
                        reference_bytes = Some(if is_video {
                            VideoReference::Video(bytes.to_vec())
                        } else {
                            VideoReference::Image(bytes.to_vec())
                        });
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
        Some(VideoReference::Video(decode_media_payload(
            vid,
            "input_video",
        )?))
    } else if let Some(ref media) = req.input_reference {
        let is_video = media.starts_with("data:video/");
        Some(if is_video {
            VideoReference::Video(decode_media_payload(media, "input_reference")?)
        } else {
            VideoReference::Image(decode_media_payload(media, "input_reference")?)
        })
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

async fn prepare_video_run(
    state: &AppState,
    parsed: ParsedVideoInput,
) -> Result<PreparedVideoRun, ApiError> {
    let req = parsed.request;
    let handle = resolve_model(&state.registry, &req.model).await?;
    Ok(prepare_video(handle, req, parsed.reference_bytes)?)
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
            Ok(EncodedVideo {
                mp4,
                width,
                height,
                audio_sr,
                ..
            }) => {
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
                    ApiError::from(error).message_text(),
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
    let EncodedVideo {
        mp4,
        width,
        height,
        frame_count,
        fps,
        audio_sr,
        ..
    } = execute_and_mux_video(prepared).await?;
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

#[derive(Debug, Serialize)]
pub(crate) struct ActionGenerationResponse {
    created: u64,
    model: String,
    mode: String,
    data: Vec<ActionChunkResult>,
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
    let (mode, result) = execute_action(handle, req).await?;
    Ok(ActionGenerationResponse {
        created: now_unix(),
        model: handle.id.clone(),
        mode,
        data: vec![result],
    })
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
            let image_ref = req
                .image
                .as_deref()
                .map(|s| decode_media_payload(s, "image"))
                .transpose()?;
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

            let encoded = crate::world_model::execution::generate_image(
                &handle,
                crate::world_model::execution::ImageRequest {
                    prompt: &req.prompt,
                    negative_prompt: &req.negative_prompt,
                    seed: req.seed,
                    steps: req.steps,
                    guidance_scale: req.guidance_scale,
                    size: req.size.as_deref(),
                    width: req.width,
                    height: req.height,
                    image_ref,
                    application_inputs: &req.application_inputs,
                    format: fmt,
                },
            )
            .await?;
            Ok(Json(NimInferResponse {
                id: req_id,
                object: "world.inference",
                model: handle.id.clone(),
                mode: "t2i".to_string(),
                created,
                media: Some(NimMediaEnvelope {
                    mime_type: mime,
                    b64: STANDARD.encode(encoded.bytes),
                    width: encoded.width,
                    height: encoded.height,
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
                Some(VideoReference::Video(decode_media_payload(vid, "video")?))
            } else if let Some(ref img) = req.image {
                Some(VideoReference::Image(decode_media_payload(img, "image")?))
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
            let EncodedVideo {
                mp4,
                width,
                height,
                frame_count,
                fps,
                audio_sr,
                wav_bytes,
            } = execute_and_mux_video(prepared).await?;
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

use crate::world_model::lowering::WorldApplicationTensor;
