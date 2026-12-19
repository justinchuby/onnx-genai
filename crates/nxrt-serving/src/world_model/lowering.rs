//! Bind a typed request against the selected model's declared input contracts.
use super::{
    WorldExecutionRequest, WorldInputValue, WorldModelSpec, WorldWorkflowProgram,
    action_matrix_input, i64_vector_input, scalar_bool, scalar_f32, scalar_i64, token_input,
};
use crate::prompt::InputError;
use crate::registry::ModelHandle;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};
use nxrt_metadata::TensorDimension;
use nxrt_model_io::DataType;
use serde::Deserialize;
use std::collections::BTreeMap;
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldApplicationTensor {
    pub dtype: String,
    pub shape: Vec<i64>,
    pub data_b64: String,
}

impl WorldApplicationTensor {
    fn lower(
        &self,
        contract: &nxrt_metadata::TensorContract,
        shape_symbols: &mut BTreeMap<String, i64>,
    ) -> Result<WorldInputValue, InputError> {
        if self.dtype != contract.dtype {
            return Err(InputError::invalid_request(format!(
                "application input dtype '{}' does not match metadata dtype '{}'",
                self.dtype, contract.dtype
            )));
        }
        if self.shape.len() != contract.rank() {
            return Err(InputError::invalid_request(format!(
                "application input rank {} does not match metadata shape {:?} (rank {})",
                self.shape.len(),
                contract.shape,
                contract.rank()
            )));
        }
        let dtype = parse_dtype(&self.dtype)?;
        if self.shape.iter().any(|&d| d < 0) {
            return Err(InputError::invalid_request(
                "application input shape dimensions must be non-negative",
            ));
        }
        for (axis, (actual, expected)) in self.shape.iter().zip(&contract.shape).enumerate() {
            match expected {
                TensorDimension::Fixed(exp) if actual != exp => {
                    return Err(InputError::invalid_request(format!(
                        "application input shape {:?} does not match metadata shape {:?}: axis {axis} must be {exp}, got {actual}",
                        self.shape, contract.shape
                    )));
                }
                TensorDimension::Symbol(sym) => {
                    if let Some(bound) = shape_symbols.get(sym) {
                        if actual != bound {
                            return Err(InputError::invalid_request(format!(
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
                .map_err(|_| InputError::invalid_request("application input dimension overflow"))?;
            acc.checked_mul(dim)
                .ok_or_else(|| InputError::invalid_request("application input element overflow"))
        })?;
        let expected_bytes = elements
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| InputError::invalid_request("application input byte count overflow"))?;
        let bytes = STANDARD.decode(&self.data_b64).map_err(|e| {
            InputError::invalid_request(format!("application input data_b64 is invalid: {e}"))
        })?;
        if bytes.len() != expected_bytes {
            return Err(InputError::invalid_request(format!(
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

fn parse_dtype(dtype: &str) -> Result<DataType, InputError> {
    match dtype {
        "float32" | "fp32" => Ok(DataType::Float32),
        "float16" | "fp16" => Ok(DataType::Float16),
        "bfloat16" | "bf16" => Ok(DataType::BFloat16),
        "int64" => Ok(DataType::Int64),
        "int32" => Ok(DataType::Int32),
        "uint8" => Ok(DataType::Uint8),
        "bool" => Ok(DataType::Bool),
        other => Err(InputError::invalid_request(format!(
            "unsupported application input dtype '{other}'; expected float32, float16, bfloat16, int64, int32, uint8, or bool"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Shared workflow lowering helpers
// ---------------------------------------------------------------------------

pub fn world_spec(handle: &ModelHandle) -> Result<&WorldModelSpec, InputError> {
    handle.world_model.as_ref().ok_or_else(|| {
        InputError::invalid_request(format!(
            "model '{}' declares no image, video, audio, or action generation workflow in inference metadata",
            handle.id
        ))
    })
}

fn parse_size_str(raw: &str) -> Result<(u32, u32), InputError> {
    let (w, h) = raw.split_once('x').ok_or_else(|| {
        InputError::invalid_request(format!(
            "invalid `size` '{raw}'; expected '<width>x<height>' such as '1280x720'"
        ))
    })?;
    let width = w
        .trim()
        .parse::<u32>()
        .map_err(|_| InputError::invalid_request(format!("invalid width in `size` '{raw}'")))?;
    let height = h
        .trim()
        .parse::<u32>()
        .map_err(|_| InputError::invalid_request(format!("invalid height in `size` '{raw}'")))?;
    if width == 0 || height == 0 {
        return Err(InputError::invalid_request(
            "`size` width and height must both be positive",
        ));
    }
    Ok((width, height))
}

pub fn resolve_size_override(
    size: Option<&str>,
    width: Option<u32>,
    height: Option<u32>,
    program: &WorldWorkflowProgram,
) -> Result<(Option<u32>, Option<u32>), InputError> {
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

pub struct WorldCallParams<'a> {
    pub prompt: &'a str,
    pub negative_prompt: &'a str,
    pub seed: Option<i64>,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub denoising_strength: Option<f32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub num_frames: Option<i64>,
    pub fps: Option<f32>,
    pub enable_audio: Option<bool>,
    pub image_ref: Option<Vec<u8>>,
    pub video_ref: Option<Vec<u8>>,
    pub action_input: Option<Vec<Vec<f32>>>,
    pub action_domain_id: Option<i64>,
    pub action_chunk_size: Option<i64>,
    pub condition_frame_indices: Option<Vec<i64>>,
    pub application_inputs: &'a BTreeMap<String, WorldApplicationTensor>,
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
/// actionable `InputError` identifying the input whose template failed.
pub fn render_workflow_prompt_template(
    input_name: &str,
    template_source: &str,
    context: &BTreeMap<String, serde_json::Value>,
) -> Result<String, InputError> {
    let template = nxrt_model_io::ChatTemplate::from_source(template_source);
    template
        .render_with_limited_kwargs(
            &[],
            None,
            false,
            None,
            context,
            nxrt_model_io::TemplateLimits {
                max_output_bytes: std::num::NonZeroUsize::new(256 * 1024).expect("non-zero limit"),
                max_operations: std::num::NonZeroU64::new(100_000).expect("non-zero limit"),
            },
        )
        .map_err(|error| {
            InputError::invalid_request(format!(
                "failed to render workflow input '{input_name}' prompt_template: {error}"
            ))
        })
}

pub fn build_world_execution_request(
    handle: &ModelHandle,
    program: &WorldWorkflowProgram,
    params: WorldCallParams<'_>,
) -> Result<WorldExecutionRequest, InputError> {
    let mut inputs = Vec::new();
    let mut shape_symbols = BTreeMap::from([("batch".to_string(), 1i64)]);

    for (name, binding) in &program.application_inputs {
        if binding.required && !params.application_inputs.contains_key(name) {
            return Err(InputError::invalid_request(format!(
                "required workflow application input '{name}' was not provided"
            )));
        }
    }
    for (name, tensor) in params.application_inputs {
        let binding = program.application_inputs.get(name).ok_or_else(|| {
            InputError::invalid_request(format!(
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
            .map_err(|e| InputError::invalid_request(format!("failed to tokenize prompt: {e}")))?;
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
                    InputError::invalid_request(format!("failed to tokenize negative_prompt: {e}"))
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
                        .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
                ));
            }
        }
        inputs.push((
            binding.name.clone(),
            token_input(binding, &prompt_tokens)
                .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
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
            scalar_i64(binding, seed).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }

    let steps = resolved_steps;
    if let Some(binding) = &program.steps {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, steps)
                .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }

    if let Some(binding) = &program.guidance_scale
        && let Some(val) = resolved_guidance
    {
        inputs.push((
            binding.name.clone(),
            scalar_f32(binding, val).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.denoising_strength
        && let Some(val) = params
            .denoising_strength
            .or_else(|| WorldWorkflowProgram::default_f32(Some(binding)))
    {
        inputs.push((
            binding.name.clone(),
            scalar_f32(binding, val).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.width
        && let Some(w) = resolved_width
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, w).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.height
        && let Some(h) = resolved_height
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, h).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.num_frames
        && let Some(nf) = params.num_frames
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, nf).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.fps
        && let Some(fps) = params.fps
    {
        inputs.push((
            binding.name.clone(),
            scalar_f32(binding, fps).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(binding) = &program.enable_audio
        && let Some(ea) = params.enable_audio
    {
        inputs.push((
            binding.name.clone(),
            scalar_bool(binding, ea).map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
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
                .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(domain_id) = params.action_domain_id
        && let Some(binding) = &program.action_domain_id
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, domain_id)
                .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(chunk_size) = params.action_chunk_size
        && let Some(binding) = &program.action_chunk_size
    {
        inputs.push((
            binding.name.clone(),
            scalar_i64(binding, chunk_size)
                .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
        ));
    }
    if let Some(indices) = params.condition_frame_indices
        && let Some(binding) = &program.condition_frame_indices
    {
        inputs.push((
            binding.name.clone(),
            i64_vector_input(binding, indices)
                .map_err(|e| InputError::invalid_request(format!("{e:#}")))?,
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
