//! Bind a typed request against the selected model's declared input contracts.
use super::{
    ImageExecutionRequest, ImageInputValue, ImagePipelineSpec, scalar_f32, scalar_i64, token_input,
};
use crate::prompt::InputError;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};
use nxrt_metadata::TensorDimension;
use nxrt_model_io::DataType;
use serde::Deserialize;
use std::collections::BTreeMap;
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApplicationTensor {
    pub dtype: String,
    pub shape: Vec<i64>,
    pub data_b64: String,
}

impl ApplicationTensor {
    fn lower(
        &self,
        contract: &nxrt_metadata::TensorContract,
        shape_symbols: &mut BTreeMap<String, i64>,
    ) -> Result<ImageInputValue, InputError> {
        if self.dtype != contract.dtype {
            return Err(InputError::invalid_request(format!(
                "application input dtype '{}' does not match metadata dtype '{}'",
                self.dtype, contract.dtype
            )));
        }
        if self.shape.len() != contract.rank() {
            return Err(InputError::invalid_request(format!(
                "application input rank {} does not match required metadata shape {:?} (rank {})",
                self.shape.len(),
                contract.shape,
                contract.rank()
            )));
        }
        let dtype = parse_application_dtype(&self.dtype)?;
        if self.shape.iter().any(|dimension| *dimension < 0) {
            return Err(InputError::invalid_request(
                "application input shapes must contain only non-negative dimensions",
            ));
        }
        let contract_shape = &contract.shape;
        for (axis, (actual, expected)) in self.shape.iter().zip(contract_shape).enumerate() {
            match expected {
                TensorDimension::Fixed(expected) if actual != expected => {
                    return Err(InputError::invalid_request(format!(
                        "application input shape {:?} does not match metadata shape {:?}: axis {axis} must be {expected}, got {actual}",
                        self.shape, contract_shape
                    )));
                }
                TensorDimension::Symbol(symbol) => {
                    if let Some(bound) = shape_symbols.get(symbol) {
                        if actual != bound {
                            return Err(InputError::invalid_request(format!(
                                "application input shape {:?} violates metadata symbol '{symbol}': expected {bound} at axis {axis}, got {actual}",
                                self.shape
                            )));
                        }
                    } else {
                        shape_symbols.insert(symbol.clone(), *actual);
                    }
                }
                TensorDimension::Fixed(_) => {}
                TensorDimension::Any => {}
            }
        }
        let elements = self.shape.iter().try_fold(1_usize, |total, dimension| {
            let dimension = usize::try_from(*dimension).map_err(|_| {
                InputError::invalid_request("application input dimension is too large")
            })?;
            total.checked_mul(dimension).ok_or_else(|| {
                InputError::invalid_request("application input element count overflowed")
            })
        })?;
        let expected = elements.checked_mul(dtype.byte_size()).ok_or_else(|| {
            InputError::invalid_request("application input byte count overflowed")
        })?;
        let bytes = STANDARD.decode(&self.data_b64).map_err(|error| {
            InputError::invalid_request(format!("application input data_b64 is invalid: {error}"))
        })?;
        if bytes.len() != expected {
            return Err(InputError::invalid_request(format!(
                "application input contains {} decoded bytes, expected {expected} for dtype '{}' and shape {:?}",
                bytes.len(),
                self.dtype,
                self.shape
            )));
        }
        Ok(ImageInputValue::Raw {
            bytes,
            shape: self.shape.clone(),
            dtype,
        })
    }
}

#[derive(Debug, Clone)]
pub struct NormalizedMediaRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub seed: u64,
    pub steps: usize,
    pub guidance_scale: f32,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub sampler: Option<String>,
    pub init_image: Option<Vec<u8>>,
    pub denoising_strength: Option<f32>,
    pub application_inputs: BTreeMap<String, ApplicationTensor>,
}

pub fn image_spec(
    handle: &crate::registry::ModelHandle,
    require_http_roles: bool,
) -> Result<&ImagePipelineSpec, InputError> {
    let spec = handle.image_pipeline.as_ref().ok_or_else(|| {
        InputError::invalid_request(
            "the selected model does not declare a pipeline image output in inference metadata",
        )
    })?;
    if require_http_roles
        && (spec.prompt_tokens.is_none() || spec.steps.is_none() || spec.seed.is_none())
    {
        return Err(InputError::invalid_request(
            "the image workflow must declare prompt_tokens, max_iterations, and seed runtime roles for HTTP generation",
        ));
    }
    Ok(spec)
}

pub fn lower(
    handle: &crate::registry::ModelHandle,
    spec: &ImagePipelineSpec,
    request: &NormalizedMediaRequest,
) -> Result<ImageExecutionRequest, InputError> {
    if let Some(sampler) = request.sampler.as_deref()
        && !spec.samplers.iter().any(|declared| declared == sampler)
    {
        return Err(InputError::invalid_request(format!(
            "sampler '{sampler}' is not the solver declared by the loaded workflow"
        )));
    }
    let mut prompt = Vec::new();
    let mut inputs = Vec::with_capacity(request.application_inputs.len() + 8);
    let mut shape_symbols = BTreeMap::from([("batch".to_string(), 1)]);
    for (name, binding) in &spec.application_inputs {
        if binding.required && !request.application_inputs.contains_key(name) {
            return Err(InputError::invalid_request(format!(
                "required metadata application input '{name}' was not provided"
            )));
        }
    }
    for (name, tensor) in &request.application_inputs {
        let binding = spec.application_inputs.get(name).ok_or_else(|| {
            InputError::invalid_request(format!(
                "application input '{name}' is not declared by workflow metadata"
            ))
        })?;
        inputs.push((
            name.clone(),
            tensor.lower(&binding.contract, &mut shape_symbols)?,
        ));
    }
    let prompt_binding = spec.prompt_tokens.as_ref();
    let needs_template_ctx = prompt_binding.is_some_and(|b| b.prompt_template.is_some())
        || spec
            .negative_prompt_tokens
            .as_ref()
            .is_some_and(|b| b.prompt_template.is_some());
    let resolved_width = request
        .width
        .map(i64::from)
        .or_else(|| ImagePipelineSpec::default_i64(spec.width.as_ref()));
    let resolved_height = request
        .height
        .map(i64::from)
        .or_else(|| ImagePipelineSpec::default_i64(spec.height.as_ref()));
    let template_ctx = needs_template_ctx.then(|| {
        let mut ctx = BTreeMap::new();
        ctx.insert("prompt".to_string(), serde_json::json!(request.prompt));
        ctx.insert(
            "negative_prompt".to_string(),
            serde_json::json!(request.negative_prompt),
        );
        if let Some(w) = resolved_width {
            ctx.insert("width".to_string(), serde_json::json!(w));
        }
        if let Some(h) = resolved_height {
            ctx.insert("height".to_string(), serde_json::json!(h));
        }
        ctx.insert("steps".to_string(), serde_json::json!(request.steps));
        ctx.insert(
            "guidance_scale".to_string(),
            serde_json::json!(request.guidance_scale),
        );
        ctx
    });
    if let Some(binding) = prompt_binding {
        let formatted_prompt = match (&binding.prompt_template, &template_ctx) {
            (Some(template), Some(ctx)) => {
                crate::world_model::lowering::render_workflow_prompt_template(
                    &binding.name,
                    template,
                    ctx,
                )?
            }
            _ => request.prompt.clone(),
        };
        prompt = handle
            .tokenizer
            .encode(&formatted_prompt)
            .map_err(|error| {
                InputError::invalid_request(format!("failed to tokenize prompt: {error}"))
            })?;
        inputs.push((
            binding.name.clone(),
            token_input(binding, &prompt)
                .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
        ));
    } else if !request.prompt.is_empty() || request.application_inputs.is_empty() {
        return Err(InputError::invalid_request(
            "the image workflow declares no prompt_tokens runtime input; omit `prompt` and provide every required application input",
        ));
    }
    if !request.negative_prompt.is_empty() && spec.negative_prompt_tokens.is_none() {
        return Err(InputError::invalid_request(
            "the loaded workflow has no negative_prompt_tokens input; omit `negative_prompt`",
        ));
    }
    let mut negative_tokens = if let Some(binding) = spec.negative_prompt_tokens.as_ref() {
        let formatted_neg = match (&binding.prompt_template, &template_ctx) {
            (Some(template), Some(ctx)) => {
                crate::world_model::lowering::render_workflow_prompt_template(
                    &binding.name,
                    template,
                    ctx,
                )?
            }
            _ => request.negative_prompt.clone(),
        };
        if !formatted_neg.is_empty() || binding.required {
            let tokens = handle.tokenizer.encode(&formatted_neg).map_err(|error| {
                InputError::invalid_request(format!("failed to tokenize negative prompt: {error}"))
            })?;
            Some((binding, tokens))
        } else {
            None
        }
    } else {
        None
    };
    if let Some((_, negative)) = negative_tokens.as_mut() {
        let target = prompt.len().max(negative.len());
        let pad = ["<pad>", "[PAD]", "<|pad|>", "<|endoftext|>"]
            .into_iter()
            .find_map(|token| handle.tokenizer.token_id(token))
            .unwrap_or(0);
        prompt.resize(target, pad);
        negative.resize(target, pad);
    }
    let options = GenerateOptions {
        max_new_tokens: request.steps,
        seed: Some(request.seed),
        ..GenerateOptions::default()
    };
    let mut lowered = ImageExecutionRequest {
        request: GenerateRequest {
            prompt: GeneratePrompt::TokenIds(prompt.clone()),
            options,
        },
        inputs,
    };
    if let Some((binding, tokens)) = negative_tokens {
        lowered.inputs.push((
            binding.name.clone(),
            token_input(binding, &tokens)
                .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
        ));
    }
    if let Some(binding) = &spec.seed {
        lowered.inputs.push((
            binding.name.clone(),
            scalar_i64(binding, request.seed as i64)
                .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
        ));
    }
    if let Some(binding) = &spec.steps {
        lowered.inputs.push((
            binding.name.clone(),
            scalar_i64(binding, request.steps as i64)
                .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
        ));
    }
    if let Some(binding) = &spec.guidance_scale {
        lowered.inputs.push((
            binding.name.clone(),
            scalar_f32(binding, request.guidance_scale)
                .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
        ));
    }
    for (binding, value) in [
        (spec.width.as_ref(), request.width.map(i64::from)),
        (spec.height.as_ref(), request.height.map(i64::from)),
    ] {
        if let (Some(binding), Some(value)) = (binding, value) {
            lowered.inputs.push((
                binding.name.clone(),
                scalar_i64(binding, value)
                    .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
            ));
        }
    }
    if let Some(bytes) = &request.init_image {
        let binding = spec.media.as_ref().ok_or_else(|| {
            InputError::invalid_request("the loaded workflow declares no image/media input")
        })?;
        lowered
            .inputs
            .push((binding.name.clone(), ImageInputValue::Bytes(bytes.clone())));
    }
    if let (Some(binding), Some(value)) = (&spec.denoising_strength, request.denoising_strength) {
        lowered.inputs.push((
            binding.name.clone(),
            scalar_f32(binding, value)
                .map_err(|error| InputError::invalid_request(format!("{error:#}")))?,
        ));
    }
    Ok(lowered)
}

fn parse_application_dtype(dtype: &str) -> Result<DataType, InputError> {
    match dtype {
        "float32" => Ok(DataType::Float32),
        "float16" => Ok(DataType::Float16),
        "bfloat16" => Ok(DataType::BFloat16),
        "int8" => Ok(DataType::Int8),
        "int16" => Ok(DataType::Int16),
        "int32" => Ok(DataType::Int32),
        "int64" => Ok(DataType::Int64),
        "uint8" => Ok(DataType::Uint8),
        "uint16" => Ok(DataType::Uint16),
        "uint32" => Ok(DataType::Uint32),
        "uint64" => Ok(DataType::Uint64),
        "bool" => Ok(DataType::Bool),
        _ => Err(InputError::invalid_request(format!(
            "unsupported application input dtype '{dtype}'"
        ))),
    }
}

pub fn request_seed(spec: &ImagePipelineSpec) -> u64 {
    ImagePipelineSpec::default_i64(spec.seed.as_ref())
        .unwrap_or(0)
        .max(0) as u64
}

pub fn request_steps(spec: &ImagePipelineSpec) -> usize {
    ImagePipelineSpec::default_i64(spec.steps.as_ref())
        .unwrap_or(20)
        .max(1) as usize
}

pub fn request_guidance(spec: &ImagePipelineSpec) -> f32 {
    ImagePipelineSpec::default_f32(spec.guidance_scale.as_ref()).unwrap_or(7.0)
}

pub fn resolve_seed(seed: i64) -> Result<u64, InputError> {
    if seed >= 0 {
        return Ok(seed as u64);
    }
    if seed != -1 {
        return Err(InputError::invalid_request(
            "seed must be -1 or a non-negative integer",
        ));
    }
    let mut bytes = [0_u8; 8];
    getrandom::fill(&mut bytes).map_err(|error| {
        InputError::internal(format!("failed to generate random seed: {error}"))
    })?;
    Ok(u64::from_le_bytes(bytes) & i64::MAX as u64)
}

pub fn resolve_steps(spec: &ImagePipelineSpec, steps: Option<usize>) -> Result<usize, InputError> {
    if steps.is_some() && spec.steps.is_none() {
        return Err(InputError::invalid_request(
            "the loaded workflow exposes no max_iterations role, so requested `steps` cannot be bound",
        ));
    }
    let steps = steps.unwrap_or_else(|| request_steps(spec));
    if steps == 0 {
        return Err(InputError::invalid_request(
            "steps must be greater than zero",
        ));
    }
    Ok(steps)
}

pub fn resolve_guidance(spec: &ImagePipelineSpec, value: Option<f32>) -> Result<f32, InputError> {
    if value.is_some() && spec.guidance_scale.is_none() {
        return Err(InputError::invalid_request(
            "the loaded workflow exposes no guidance_scale role, so requested `cfg_scale` cannot be bound",
        ));
    }
    let value = value.unwrap_or_else(|| request_guidance(spec));
    if !value.is_finite() || value < 0.0 {
        return Err(InputError::invalid_request(
            "cfg_scale must be finite and non-negative",
        ));
    }
    Ok(value)
}

pub fn resolve_dimensions(
    spec: &ImagePipelineSpec,
    width: Option<u32>,
    height: Option<u32>,
) -> Result<(Option<u32>, Option<u32>), InputError> {
    match (width, height) {
        (None, None) => Ok((None, None)),
        (Some(width), Some(height)) if spec.width.is_some() && spec.height.is_some() => {
            if width == 0 || height == 0 {
                Err(InputError::invalid_request(
                    "width and height must be greater than zero",
                ))
            } else {
                Ok((Some(width), Some(height)))
            }
        }
        _ => Err(InputError::invalid_request(
            "requested width/height cannot be bound because the loaded workflow does not expose both semantic dimension roles",
        )),
    }
}

pub fn resolve_sampler(
    spec: &ImagePipelineSpec,
    sampler_name: Option<&str>,
    sampler_index: Option<&str>,
) -> Result<Option<String>, InputError> {
    if let (Some(name), Some(index)) = (sampler_name, sampler_index)
        && normalize_sampler(name) != normalize_sampler(index)
    {
        return Err(InputError::invalid_request(
            "`sampler_name` and `sampler_index` request different samplers",
        ));
    }
    let requested = sampler_name.or(sampler_index);
    let Some(requested) = requested else {
        return Ok(spec.samplers.first().cloned());
    };
    spec.samplers
        .iter()
        .find(|sampler| normalize_sampler(sampler) == normalize_sampler(requested))
        .cloned()
        .map(Some)
        .ok_or_else(|| {
            InputError::invalid_request(format!(
                "sampler '{requested}' is unsupported; available samplers: {}",
                spec.samplers.join(", ")
            ))
        })
}

fn normalize_sampler(value: &str) -> String {
    value
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

pub fn resolve_denoising_strength(
    spec: &ImagePipelineSpec,
    img2img: bool,
    value: Option<f32>,
) -> Result<Option<f32>, InputError> {
    if !img2img {
        return Ok(None);
    }
    let value = value.unwrap_or(0.75);
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(InputError::invalid_request(
            "denoising_strength must be between 0 and 1",
        ));
    }
    if spec.denoising_strength.is_none() {
        return Err(InputError::invalid_request(
            "the loaded workflow declares an image input but no denoising_strength runtime role",
        ));
    }
    Ok(Some(value))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn application_tensor_treats_each_any_dimension_independently() {
        let tensor = ApplicationTensor {
            dtype: "bfloat16".to_string(),
            shape: vec![1, 2],
            data_b64: STANDARD.encode([0_u8, 1, 2, 3]),
        };

        assert!(matches!(
            tensor
                .lower(&nxrt_metadata::TensorContract {
                    dtype: "bfloat16".to_string(),
                    shape: vec![TensorDimension::Any; 2],
                    optional: false,
                    batch_layout: Default::default(),
                    padding: Vec::new(),
                }, &mut BTreeMap::new())
                .unwrap(),
            ImageInputValue::Raw {
                bytes,
                shape,
                dtype: DataType::BFloat16,
            } if bytes == [0, 1, 2, 3] && shape == [1, 2]
        ));
    }

    #[test]
    fn application_tensor_rejects_wrong_byte_count() {
        let tensor = ApplicationTensor {
            dtype: "float32".to_string(),
            shape: vec![2],
            data_b64: STANDARD.encode([0_u8; 4]),
        };

        let error = tensor
            .lower(
                &nxrt_metadata::TensorContract {
                    dtype: "float32".to_string(),
                    shape: vec![TensorDimension::Any],
                    optional: false,
                    batch_layout: Default::default(),
                    padding: Vec::new(),
                },
                &mut BTreeMap::new(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("expected 8"));
    }

    #[test]
    fn application_tensor_rejects_fixed_and_symbolic_shape_mismatches() {
        let contract = nxrt_metadata::TensorContract {
            dtype: "float32".to_string(),
            shape: vec![
                TensorDimension::Symbol("batch".to_string()),
                TensorDimension::Fixed(4),
                TensorDimension::Symbol("height".to_string()),
                TensorDimension::Symbol("width".to_string()),
            ],
            optional: false,
            batch_layout: Default::default(),
            padding: Vec::new(),
        };
        let tensor = ApplicationTensor {
            dtype: "float32".to_string(),
            shape: vec![1, 5, 8, 8],
            data_b64: STANDARD.encode(vec![0_u8; 5 * 8 * 8 * 4]),
        };
        let mut symbols = BTreeMap::from([("batch".to_string(), 1)]);

        let error = tensor.lower(&contract, &mut symbols).unwrap_err();
        assert!(matches!(error, InputError::Invalid(_)));
        assert!(error.to_string().contains("axis 1 must be 4, got 5"));
    }
}
