//! Video and action preparation, execution and postprocessing.
use super::{
    WorldExecutionRequest, WorldWorkflowProgram,
    lowering::{
        WorldApplicationTensor, WorldCallParams, build_world_execution_request,
        resolve_size_override, world_spec,
    },
};
use crate::{driver::GenerateSubmitError, prompt::InputError, registry::ModelHandle};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use nxrt_metadata::PixelValueRange;
use nxrt_preprocess::video::{
    AudioTrackInput, extract_rgb_frames, float_audio_to_interleaved_i16, mux_mp4,
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug, thiserror::Error)]
pub enum WorkflowError {
    #[error(transparent)]
    Input(#[from] InputError),
    #[error("workflow admission failed ({0:?}), check capacity or model availability")]
    Submit(GenerateSubmitError),
}
impl WorkflowError {
    fn invalid_request(message: impl Into<String>) -> Self {
        Self::Input(InputError::Invalid(message.into()))
    }
    pub(crate) fn internal(message: impl Into<String>) -> Self {
        Self::Input(InputError::Internal(message.into()))
    }
}

pub struct EncodedVideo {
    pub mp4: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub fps: f32,
    pub audio_sr: Option<u32>,
    pub wav_bytes: Option<Vec<u8>>,
}
pub const DEFAULT_FPS: f32 = 24.0;
const DEFAULT_VIDEO_SECONDS: f32 = 2.0;
#[derive(Debug, Default, Deserialize)]
pub struct VideoGenerationRequest {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    #[serde(default)]
    pub input_reference: Option<String>,
    #[serde(default)]
    pub input_video: Option<String>,
    #[serde(default)]
    pub size: Option<String>,
    #[serde(default)]
    pub width: Option<u32>,
    #[serde(default)]
    pub height: Option<u32>,
    #[serde(default)]
    pub seconds: Option<SecondsField>,
    #[serde(default)]
    pub num_frames: Option<usize>,
    #[serde(default)]
    pub fps: Option<f32>,
    #[serde(default, alias = "audio", alias = "enable_sound")]
    pub enable_audio: Option<bool>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default, alias = "num_inference_steps")]
    pub steps: Option<usize>,
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    #[serde(default)]
    pub condition_frame_indices: Option<Vec<i64>>,
    #[serde(default)]
    pub denoising_strength: Option<f32>,
    #[serde(default)]
    pub application_inputs: BTreeMap<String, WorldApplicationTensor>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum SecondsField {
    Number(f32),
    Text(String),
}

impl SecondsField {
    fn as_f32(&self) -> Result<f32, InputError> {
        let value = match self {
            Self::Number(v) => *v,
            Self::Text(s) => s.trim().parse::<f32>().map_err(|_| {
                InputError::invalid_request(format!(
                    "invalid `seconds` value '{s}'; provide a positive number such as 4 or \"4\""
                ))
            })?,
        };
        if !value.is_finite() || value <= 0.0 {
            return Err(InputError::invalid_request(format!(
                "`seconds` must be finite and greater than zero, got {value}"
            )));
        }
        Ok(value)
    }
}

pub fn decode_media_payload(raw: &str, field: &str) -> Result<Vec<u8>, InputError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InputError::invalid_request(format!(
            "`{field}` must not be empty"
        )));
    }
    let payload = if let Some((_, b64)) = trimmed.split_once(";base64,") {
        b64
    } else {
        trimmed
    };
    STANDARD.decode(payload).map_err(|e| {
        InputError::invalid_request(format!("`{field}` must be valid base64 or a data URI: {e}"))
    })
}

pub struct PreparedVideoRun {
    pub handle: Arc<ModelHandle>,
    workflow_label: String,
    audio_output_label: Option<String>,
    exec_request: WorldExecutionRequest,
    value_range: PixelValueRange,
    audio_source_sample_rate_hz: u32,
    audio_sample_rate_hz: u32,
    audio_channels: u16,
    pub fps: f32,
    pub size_label: String,
    pub seconds_label: String,
    pub want_audio: bool,
}

pub enum VideoReference {
    Image(Vec<u8>),
    Video(Vec<u8>),
}

pub fn prepare_video(
    handle: Arc<ModelHandle>,
    req: VideoGenerationRequest,
    reference_bytes: Option<VideoReference>,
) -> Result<PreparedVideoRun, InputError> {
    let spec = world_spec(&handle)?;
    let want_audio = req.enable_audio.unwrap_or(false);
    let (image_ref, video_ref) = match reference_bytes {
        Some(VideoReference::Video(bytes)) => (None, Some(bytes)),
        Some(VideoReference::Image(bytes)) => (Some(bytes), None),
        None => (None, None),
    };
    let program = spec
        .select_video_workflow(want_audio, image_ref.is_some(), video_ref.is_some(), false)
        .ok_or_else(|| {
            InputError::invalid_request(format!(
                "loaded model '{}' cannot satisfy this video request (want_audio={}, has_image_ref={}, has_video_ref={}); declared workflows: [{}]",
                handle.id,
                want_audio,
                image_ref.is_some(),
                video_ref.is_some(),
                spec.describe_capabilities()
            ))
        })?;
    let video_out = program.video_output.as_ref().ok_or_else(|| {
        InputError::internal("selected video workflow lacks a declared video output")
    })?;

    let (width, height) =
        resolve_size_override(req.size.as_deref(), req.width, req.height, program)?;
    let fps = req
        .fps
        .or_else(|| WorldWorkflowProgram::default_f32(program.fps.as_ref()))
        .unwrap_or(DEFAULT_FPS);
    if !fps.is_finite() || fps <= 0.0 {
        return Err(InputError::invalid_request(format!(
            "`fps` must be finite and positive, got {fps}"
        )));
    }
    let seconds = req.seconds.as_ref().map(SecondsField::as_f32).transpose()?;
    let num_frames = if let Some(n) = req.num_frames {
        if n == 0 {
            return Err(InputError::invalid_request("`num_frames` must be >= 1"));
        }
        Some(i64::try_from(n).map_err(|_| {
            InputError::invalid_request("num_frames exceeds the supported integer range")
        })?)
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

pub async fn execute_and_mux_video(
    prepared: PreparedVideoRun,
) -> Result<EncodedVideo, WorkflowError> {
    let produced = prepared
        .handle
        .engine
        .run_world_workflow(prepared.exec_request)
        .await
        .map_err(WorkflowError::Submit)?
        .map_err(|e| WorkflowError::internal(format!("video generation failed: {e:#}")))?;

    let video_tensor = produced.video.ok_or_else(|| {
        WorkflowError::internal(format!(
            "video workflow '{}' completed without emitting its declared video output",
            prepared.workflow_label
        ))
    })?;
    let frames = extract_rgb_frames(
        &video_tensor.values,
        &video_tensor.shape,
        prepared.value_range,
    )
    .map_err(|e| WorkflowError::internal(format!("failed to decode video frames: {e:#}")))?;

    let (audio_pcm, audio_ch) = if prepared.want_audio {
        let audio_tensor = produced.audio.ok_or_else(|| {
            WorkflowError::internal(format!(
                "workflow '{}' was asked for audio (enable_audio=true) but did not emit declared audio output '{}'",
                prepared.workflow_label,
                prepared.audio_output_label.as_deref().unwrap_or("<audio>")
            ))
        })?;
        if audio_tensor.values.is_empty() {
            return Err(WorkflowError::internal(format!(
                "workflow '{}' emitted an empty audio waveform for '{}'",
                prepared.workflow_label,
                prepared.audio_output_label.as_deref().unwrap_or("<audio>")
            )));
        }
        let (values, shape) =
            if prepared.audio_source_sample_rate_hz != prepared.audio_sample_rate_hz {
                let channels = usize::from(prepared.audio_channels).max(1);
                let source_samples = audio_tensor.values.len() / channels;
                let resampled = nxrt_engine::pipeline::resample_planar(
                    &audio_tensor.values[..channels * source_samples],
                    channels,
                    source_samples,
                    prepared.audio_source_sample_rate_hz,
                    prepared.audio_sample_rate_hz,
                )
                .map_err(|e| {
                    WorkflowError::internal(format!(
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
                    WorkflowError::internal(format!("failed to decode audio waveform: {e:#}"))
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
        .map_err(|e| WorkflowError::internal(format!("failed to mux MP4 output: {e:#}")))?;
    let sr = audio_pcm.as_ref().map(|_| prepared.audio_sample_rate_hz);
    Ok(EncodedVideo {
        mp4,
        width: frames.width,
        height: frames.height,
        frame_count: frames.frames.len(),
        fps: prepared.fps,
        audio_sr: sr,
        wav_bytes,
    })
}
#[derive(Debug, Default, Deserialize)]
pub struct ActionGenerationRequest {
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub negative_prompt: String,
    /// `"policy"` (default), `"forward_dynamics"`, or `"inverse_dynamics"`.
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub domain_name: Option<String>,
    #[serde(default)]
    pub domain_id: Option<i64>,
    #[serde(default)]
    pub chunk_size: Option<usize>,
    /// Conditioning image (base64 or data URI) for `policy` / `forward_dynamics`.
    #[serde(default, alias = "observation", alias = "input_image")]
    pub image: Option<String>,
    /// Conditioning video (base64 or data URI) for `inverse_dynamics`.
    #[serde(default, alias = "input_video")]
    pub video: Option<String>,
    /// Conditioning action trajectory `[T, D]` for `forward_dynamics` or robot state vectors.
    #[serde(default, alias = "raw_actions", alias = "robot_state")]
    pub actions: Option<Vec<Vec<f32>>>,
    #[serde(default)]
    pub fps: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default, alias = "num_inference_steps")]
    pub steps: Option<usize>,
    #[serde(default)]
    pub guidance_scale: Option<f32>,
    #[serde(default)]
    pub return_video: bool,
    #[serde(default)]
    pub application_inputs: BTreeMap<String, WorldApplicationTensor>,
}

#[derive(Debug, Serialize)]
pub struct ActionChunkResult {
    pub actions: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub domain_id: Option<i64>,
    pub chunk_size: usize,
    pub action_dim: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video_b64: Option<String>,
}

pub async fn execute_action(
    handle: &ModelHandle,
    req: ActionGenerationRequest,
) -> Result<(String, ActionChunkResult), WorkflowError> {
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
        return Err(WorkflowError::invalid_request(format!(
            "unsupported action mode '{mode}'; expected one of 'policy', 'forward_dynamics', or 'inverse_dynamics'"
        )));
    }
    let resolved_domain_id = match (req.domain_id, req.domain_name.as_deref()) {
        (Some(id), _) => {
            if id < 0 {
                return Err(WorkflowError::invalid_request(format!(
                    "`domain_id` must be a non-negative integer, got {id}"
                )));
            }
            Some(id)
        }
        (None, Some(name)) => {
            return Err(WorkflowError::invalid_request(format!(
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
            WorkflowError::invalid_request(format!(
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
            return Err(WorkflowError::invalid_request(
                "`chunk_size` must be at least 1",
            ));
        }
        let val = i64::try_from(c).map_err(|_| {
            WorkflowError::invalid_request(format!(
                "`chunk_size` {c} exceeds the supported signed 64-bit integer range"
            ))
        })?;
        Some(val)
    } else if let Some(actions) = req.actions.as_ref() {
        let val = i64::try_from(actions.len()).map_err(|_| {
            WorkflowError::invalid_request("`actions` length exceeds supported integer range")
        })?;
        Some(val)
    } else {
        WorldWorkflowProgram::default_i64(program.action_chunk_size.as_ref())
    };
    let num_frames = chunk_size
        .map(|c| {
            c.checked_add(1).ok_or_else(|| {
                WorkflowError::invalid_request(format!(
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
            action_input: req.actions,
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
        .map_err(WorkflowError::Submit)?
        .map_err(|e| WorkflowError::internal(format!("action generation failed: {e:#}")))?;

    let (actions_rows, action_dim) = if let Some(act) = produced.action {
        extract_action_chunks(&act.values, &act.shape)?
    } else if !needs_action_output {
        (Vec::new(), 0)
    } else {
        return Err(WorkflowError::internal(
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
        .map_err(|e| {
            WorkflowError::internal(format!("failed to decode action video frames: {e:#}"))
        })?;
        let mp4 = mux_mp4(&seq, fps, None).map_err(|e| {
            WorkflowError::internal(format!("failed to mux action video MP4: {e:#}"))
        })?;
        Some(STANDARD.encode(mp4))
    } else {
        None
    };

    let resolved_chunk_size = actions_rows.len();

    Ok((
        mode,
        ActionChunkResult {
            actions: actions_rows,
            domain_name: req.domain_name,
            domain_id: resolved_domain_id,
            chunk_size: resolved_chunk_size,
            action_dim,
            video_b64,
        },
    ))
}
fn extract_action_chunks(
    values: &[f32],
    shape: &[i64],
) -> Result<(Vec<Vec<f32>>, usize), InputError> {
    let dims: Vec<usize> = shape
        .iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| {
                InputError::internal(format!("action output contains negative dim in {shape:?}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let (steps, dim) = match dims.as_slice() {
        [b, t, d] if *b >= 1 => (*t, *d),
        [t, d] => (*t, *d),
        [d] => (1, *d),
        _ => {
            return Err(InputError::internal(format!(
                "unsupported action output shape {shape:?}; expected [B, T, D], [T, D], or [D]"
            )));
        }
    };
    let mut rows = Vec::with_capacity(steps);
    for t in 0..steps {
        let start = t * dim;
        let end = start + dim;
        let slice = values.get(start..end).ok_or_else(|| {
            InputError::internal(format!(
                "action output tensor truncated at {end} (len={}, shape={shape:?})",
                values.len()
            ))
        })?;
        rows.push(slice.to_vec());
    }
    Ok((rows, dim))
}
fn encode_interleaved_pcm16_wav(pcm: &[i16], sample_rate_hz: u32, channels: u16) -> Vec<u8> {
    let data_bytes = (pcm.len() * 2) as u32;
    let byte_rate = sample_rate_hz * u32::from(channels) * 2;
    let block_align = channels * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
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

pub struct ImageRequest<'a> {
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub seed: Option<i64>,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub size: Option<&'a str>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub image_ref: Option<Vec<u8>>,
    pub application_inputs: &'a BTreeMap<String, WorldApplicationTensor>,
    pub format: image::ImageFormat,
}

pub struct EncodedImage {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Resolve one image workflow, including single-frame video outputs.
pub async fn generate_image(
    handle: &ModelHandle,
    request: ImageRequest<'_>,
) -> Result<EncodedImage, WorkflowError> {
    let spec = world_spec(handle)?;
    let program = spec
        .select_image_workflow(request.image_ref.is_some())
        .ok_or_else(|| {
            WorkflowError::invalid_request(format!(
                "model '{}' declares no compatible image workflow; declared workflows: [{}]",
                handle.id,
                spec.describe_capabilities()
            ))
        })?;
    let (width, height) =
        resolve_size_override(request.size, request.width, request.height, program)?;
    let exec_req = build_world_execution_request(
        handle,
        program,
        WorldCallParams {
            prompt: request.prompt,
            negative_prompt: request.negative_prompt,
            seed: request.seed,
            steps: request.steps,
            guidance_scale: request.guidance_scale,
            denoising_strength: None,
            width,
            height,
            num_frames: Some(1),
            fps: None,
            enable_audio: Some(false),
            image_ref: request.image_ref,
            video_ref: None,
            action_input: None,
            action_domain_id: None,
            action_chunk_size: None,
            condition_frame_indices: None,
            application_inputs: request.application_inputs,
        },
    )?;
    let produced = handle
        .engine
        .run_world_workflow(exec_req)
        .await
        .map_err(WorkflowError::Submit)?
        .map_err(|e| WorkflowError::internal(format!("image generation failed: {e:#}")))?;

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
            return Err(WorkflowError::internal(
                "image workflow completed without emitting its declared visual output",
            ));
        }
    };
    let seq = extract_rgb_frames(&tensor.values, &tensor.shape, value_range)
        .map_err(|e| WorkflowError::internal(format!("failed to decode generated image: {e:#}")))?;
    let bytes = nxrt_preprocess::video::encode_rgb_image(
        seq.width,
        seq.height,
        &seq.frames[0],
        request.format,
    )
    .map_err(|e| WorkflowError::internal(format!("failed to encode generated image: {e:#}")))?;
    Ok(EncodedImage {
        bytes,
        width: seq.width,
        height: seq.height,
    })
}
