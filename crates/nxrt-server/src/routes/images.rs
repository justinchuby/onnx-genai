use std::collections::BTreeMap;

use axum::{Json, extract::State};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::ImageFormat;

use serde::{Deserialize, Serialize};
use serde_json::{Value as JsonValue, json};

use super::{ApiError, ApiJson, AppState, now_unix, resolve_model};

use crate::image_generation::{
    execution::{decode_base64_image, execute_with_format, generate_images, validate_count},
    lowering::{
        ApplicationTensor, NormalizedMediaRequest, image_spec, resolve_denoising_strength,
        resolve_dimensions, resolve_guidance, resolve_sampler, resolve_seed, resolve_steps,
    },
};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenAiMediaRequest {
    model: String,
    prompt: String,
    #[serde(default = "one")]
    n: usize,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    quality: Option<OpenAiQuality>,
    #[serde(default)]
    style: Option<OpenAiStyle>,
    #[serde(default)]
    response_format: OpenAiResponseFormat,
    #[serde(default)]
    output_format: Option<OpenAiOutputFormat>,
    #[serde(default)]
    background: Option<OpenAiBackground>,
    #[serde(default)]
    moderation: Option<OpenAiModeration>,
    #[serde(default)]
    user: Option<String>,
    /// Non-standard bridge for metadata-declared application inputs that the
    /// caller prepared outside the server (for example multimodal encoders).
    #[serde(default)]
    application_inputs: BTreeMap<String, ApplicationTensor>,
}

fn one() -> usize {
    1
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OpenAiQuality {
    Standard,
    Hd,
    Low,
    Medium,
    High,
    Auto,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OpenAiStyle {
    Natural,
    Vivid,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum OpenAiResponseFormat {
    #[default]
    B64Json,
    Url,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OpenAiOutputFormat {
    Png,
    Jpeg,
    Webp,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OpenAiBackground {
    Auto,
    Opaque,
    Transparent,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum OpenAiModeration {
    Auto,
    Low,
}

#[derive(Debug, Serialize)]
pub(crate) struct OpenAiImageResponse {
    created: u64,
    data: Vec<OpenAiImageData>,
}

#[derive(Debug, Serialize)]
struct OpenAiImageData {
    b64_json: String,
}

#[derive(Debug, Deserialize)]
pub(crate) struct A1111MediaRequest {
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    negative_prompt: String,
    #[serde(default = "default_seed")]
    seed: i64,
    #[serde(default = "default_subseed")]
    subseed: i64,
    #[serde(default)]
    subseed_strength: f32,
    #[serde(default)]
    steps: Option<usize>,
    #[serde(default)]
    cfg_scale: Option<f32>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    sampler_name: Option<String>,
    #[serde(default)]
    sampler_index: Option<String>,
    #[serde(default = "one")]
    batch_size: usize,
    #[serde(default = "one")]
    n_iter: usize,
    #[serde(default)]
    init_images: Vec<String>,
    #[serde(default)]
    denoising_strength: Option<f32>,
    #[serde(default = "default_true")]
    send_images: bool,
    #[serde(default)]
    save_images: bool,
    /// Model-agnostic typed inputs for metadata sources with kind
    /// `application`. These are explicit rather than silently inferred from
    /// A1111 fields when a package has no server-side preprocessor.
    #[serde(default)]
    application_inputs: BTreeMap<String, ApplicationTensor>,
    #[serde(default, flatten)]
    extra: BTreeMap<String, JsonValue>,
}

fn default_seed() -> i64 {
    -1
}

fn default_subseed() -> i64 {
    -1
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Serialize)]
pub(crate) struct A1111ImageResponse {
    images: Vec<String>,
    parameters: JsonValue,
    info: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct A1111Model {
    title: String,
    model_name: String,
    hash: Option<String>,
    sha256: Option<String>,
    filename: String,
    config: Option<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct A1111Sampler {
    name: String,
    aliases: Vec<String>,
    options: BTreeMap<String, String>,
}

pub(crate) async fn openai_images(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<OpenAiMediaRequest>,
) -> Result<Json<OpenAiImageResponse>, ApiError> {
    validate_count(request.n)?;
    if request.quality.is_some() {
        return Err(ApiError::invalid_request(
            "the loaded workflow declares no image quality runtime role; `quality` cannot be honored",
        ));
    }
    if request.style.is_some() {
        return Err(ApiError::invalid_request(
            "the loaded workflow declares no image style runtime role; `style` cannot be honored",
        ));
    }
    if matches!(request.response_format, OpenAiResponseFormat::Url) {
        return Err(ApiError::invalid_request(
            "`response_format: url` is unsupported because this server has no persistent image asset store; use `b64_json`",
        ));
    }
    if matches!(request.output_format, Some(OpenAiOutputFormat::Webp)) {
        return Err(ApiError::invalid_request(
            "only `output_format: png` and `output_format: jpeg` are supported by the loaded image encoder",
        ));
    }
    if matches!(request.background, Some(OpenAiBackground::Transparent)) {
        return Err(ApiError::invalid_request(
            "`background: transparent` cannot be honored because the workflow emits RGB without alpha",
        ));
    }
    if request.moderation.is_some() {
        return Err(ApiError::invalid_request(
            "`moderation` cannot be honored because no image moderation pipeline is configured",
        ));
    }
    if let Some(user) = request.user.as_deref() {
        tracing::info!(user, "OpenAI image generation request attribution");
    }

    let encoded_format = match request.output_format {
        Some(OpenAiOutputFormat::Jpeg) => ImageFormat::Jpeg,
        _ => ImageFormat::Png,
    };

    let handle = resolve_model(&state.registry, &request.model).await?;
    let mut data = Vec::with_capacity(request.n);
    generate_images(
        &handle,
        request.prompt,
        request.size.as_deref(),
        request.application_inputs,
        request.n,
        encoded_format,
        |encoded| {
            data.push(OpenAiImageData {
                b64_json: STANDARD.encode(encoded),
            });
            Ok(())
        },
    )
    .await?;
    Ok(Json(OpenAiImageResponse {
        created: now_unix(),
        data,
    }))
}

pub(crate) async fn a1111_txt2img(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<A1111MediaRequest>,
) -> Result<Json<A1111ImageResponse>, ApiError> {
    if !request.init_images.is_empty() || request.denoising_strength.is_some() {
        return Err(ApiError::invalid_request(
            "txt2img does not accept `init_images` or `denoising_strength`; use /sdapi/v1/img2img",
        ));
    }
    execute_a1111(state, request, false).await
}

pub(crate) async fn a1111_img2img(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<A1111MediaRequest>,
) -> Result<Json<A1111ImageResponse>, ApiError> {
    execute_a1111(state, request, true).await
}

async fn execute_a1111(
    state: AppState,
    request: A1111MediaRequest,
    img2img: bool,
) -> Result<Json<A1111ImageResponse>, ApiError> {
    reject_a1111_unsupported(&request)?;
    let count = request
        .batch_size
        .checked_mul(request.n_iter)
        .ok_or_else(|| ApiError::invalid_request("batch_size * n_iter overflowed"))?;
    validate_count(count)?;
    let handle = resolve_model(&state.registry, "").await?;
    let uses_application_inputs = !request.application_inputs.is_empty();
    let spec = image_spec(&handle, !uses_application_inputs)?;
    let sampler = resolve_sampler(
        spec,
        request.sampler_name.as_deref(),
        request.sampler_index.as_deref(),
    )?;
    let steps = resolve_steps(spec, request.steps)?;
    let guidance = resolve_guidance(spec, request.cfg_scale)?;
    let (width, height) = resolve_dimensions(spec, request.width, request.height)?;
    let init_image = if img2img {
        let _media = spec.media.as_ref().ok_or_else(|| {
            ApiError::invalid_request(
                "the loaded workflow declares no semantic image/media input, so img2img is unavailable",
            )
        })?;
        if request.init_images.len() != 1 {
            return Err(ApiError::invalid_request(
                "img2img requires exactly one base64 entry in `init_images`",
            ));
        }
        Some(decode_base64_image(&request.init_images[0])?)
    } else {
        None
    };
    let denoising_strength = resolve_denoising_strength(spec, img2img, request.denoising_strength)?;
    let first_seed = resolve_seed(request.seed)?;
    let mut images = Vec::with_capacity(count);
    let mut all_seeds = Vec::with_capacity(count);
    let mut actual_width = width;
    let mut actual_height = height;
    for index in 0..count {
        let seed = first_seed.wrapping_add(index as u64);
        let normalized = NormalizedMediaRequest {
            prompt: request.prompt.clone(),
            negative_prompt: request.negative_prompt.clone(),
            seed,
            steps,
            guidance_scale: guidance,
            width,
            height,
            sampler: sampler.clone(),
            init_image: init_image.clone(),
            denoising_strength,
            application_inputs: request.application_inputs.clone(),
        };
        let png = execute_with_format(&handle, spec, &normalized, ImageFormat::Png).await?;
        let decoded =
            image::load_from_memory_with_format(&png, ImageFormat::Png).map_err(|error| {
                ApiError::internal(format!("generated PNG validation failed: {error}"))
            })?;
        actual_width = Some(decoded.width());
        actual_height = Some(decoded.height());
        if request.send_images {
            images.push(STANDARD.encode(png));
        }
        all_seeds.push(seed);
    }
    let parameters = json!({
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "seed": first_seed,
        "subseed": request.subseed,
        "subseed_strength": request.subseed_strength,
        "steps": steps,
        "cfg_scale": guidance,
        "width": actual_width,
        "height": actual_height,
        "sampler_name": sampler,
        "batch_size": request.batch_size,
        "n_iter": request.n_iter,
        "denoising_strength": denoising_strength,
        "send_images": request.send_images,
        "save_images": request.save_images,
    });
    let info = json!({
        "seed": first_seed,
        "all_seeds": all_seeds,
        "width": actual_width,
        "height": actual_height,
        "sampler_name": sampler,
        "steps": steps,
        "cfg_scale": guidance,
    })
    .to_string();
    Ok(Json(A1111ImageResponse {
        images,
        parameters,
        info,
    }))
}

fn reject_a1111_unsupported(request: &A1111MediaRequest) -> Result<(), ApiError> {
    if request.save_images {
        return Err(ApiError::invalid_request(
            "`save_images: true` is unsupported because the server has no configured image asset store",
        ));
    }
    if request.subseed != -1 || request.subseed_strength != 0.0 {
        return Err(ApiError::invalid_request(
            "subseed variation is not exposed by the loaded workflow",
        ));
    }
    if !request.extra.is_empty() {
        return Err(ApiError::invalid_request(format!(
            "unsupported A1111 fields (scripts/extensions/control inputs are never silently ignored): {}",
            request.extra.keys().cloned().collect::<Vec<_>>().join(", ")
        )));
    }
    Ok(())
}

pub(crate) async fn a1111_models(
    State(state): State<AppState>,
) -> Result<Json<Vec<A1111Model>>, ApiError> {
    let handle = resolve_model(&state.registry, "").await?;
    Ok(Json(vec![A1111Model {
        title: handle.id.clone(),
        model_name: handle.id.clone(),
        hash: None,
        sha256: None,
        filename: handle.id.clone(),
        config: None,
    }]))
}

pub(crate) async fn a1111_samplers(
    State(state): State<AppState>,
) -> Result<Json<Vec<A1111Sampler>>, ApiError> {
    let handle = resolve_model(&state.registry, "").await?;
    let spec = image_spec(&handle, false)?;
    Ok(Json(
        spec.samplers
            .iter()
            .map(|name| A1111Sampler {
                name: name.clone(),
                aliases: Vec::new(),
                options: BTreeMap::new(),
            })
            .collect(),
    ))
}

pub(crate) async fn a1111_options(
    State(state): State<AppState>,
) -> Result<Json<JsonValue>, ApiError> {
    let handle = resolve_model(&state.registry, "").await?;
    let spec = image_spec(&handle, false)?;
    Ok(Json(json!({
        "sd_model_checkpoint": handle.id,
        "samples_format": "png",
        "save_images": false,
        "sampler_name": spec.samplers.first(),
    })))
}
