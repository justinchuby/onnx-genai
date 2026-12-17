//! Generic, metadata-driven multi-modality workflow discovery and execution.
//!
//! Inspects `PipelineSpec` (both the root `workflow` and every entry in
//! `additional_workflows`) purely by declared `WorkflowOutputRole` and
//! `RuntimeInputRole` contracts — never by model family or workflow names.
//! Selecting the tightest matching workflow lets a unified omnimodal model
//! (e.g. a Mixture-of-Transformers world model) run only the components needed
//! for each request's modality combination while sharing immutable weights.

use std::collections::BTreeMap;

use anyhow::Context;
use onnx_genai_engine::GenerateRequest;
use onnx_genai_engine::PipelineGenerateRequest;
use onnx_genai_metadata::{
    LiteralValue, MediaOutputContract, PipelineSpec, PixelValueRange, RuntimeInputRole,
    ScalarValue, SemanticInputRole, TensorContract, WorkflowInputSource, WorkflowOutputRole,
    WorkflowSpec,
};
use onnx_genai_model_io::{DataType, Value};

/// Bound workflow input discovered from a `WorkflowSpec`.
#[derive(Debug, Clone)]
pub(crate) struct WorldInputBinding {
    pub(crate) name: String,
    pub(crate) contract: TensorContract,
    pub(crate) default: Option<LiteralValue>,
    pub(crate) required: bool,
    pub(crate) prompt_template: Option<String>,
}

/// Visual (image or video) output contract discovered from a `WorkflowSpec`.
#[derive(Debug, Clone)]
pub(crate) struct VisualOutputSpec {
    pub(crate) name: String,
    pub(crate) value_range: PixelValueRange,
}

/// Audio output contract discovered from a `WorkflowSpec`.
#[derive(Debug, Clone)]
pub(crate) struct AudioOutputSpec {
    pub(crate) name: String,
    pub(crate) media: Option<MediaOutputContract>,
}

/// Action output contract discovered from a `WorkflowSpec`.
#[derive(Debug, Clone)]
pub(crate) struct ActionOutputSpec {
    pub(crate) name: String,
}

/// One executable program (either the root `workflow` or a named entry in
/// `additional_workflows`) summarized purely by its declared I/O contracts.
#[derive(Debug, Clone)]
pub(crate) struct WorldWorkflowProgram {
    /// `None` = root `pipeline.workflow`; `Some(key)` = `pipeline.additional_workflows[key]`.
    pub(crate) workflow_name: Option<String>,
    pub(crate) image_output: Option<VisualOutputSpec>,
    pub(crate) video_output: Option<VisualOutputSpec>,
    pub(crate) audio_output: Option<AudioOutputSpec>,
    pub(crate) action_output: Option<ActionOutputSpec>,
    pub(crate) has_text_output: bool,

    pub(crate) prompt_tokens: Option<WorldInputBinding>,
    pub(crate) negative_prompt_tokens: Option<WorldInputBinding>,
    pub(crate) seed: Option<WorldInputBinding>,
    pub(crate) steps: Option<WorldInputBinding>,
    pub(crate) guidance_scale: Option<WorldInputBinding>,
    pub(crate) width: Option<WorldInputBinding>,
    pub(crate) height: Option<WorldInputBinding>,
    pub(crate) media: Option<WorldInputBinding>,
    pub(crate) video_media: Option<WorldInputBinding>,
    pub(crate) denoising_strength: Option<WorldInputBinding>,
    pub(crate) num_frames: Option<WorldInputBinding>,
    pub(crate) fps: Option<WorldInputBinding>,
    pub(crate) enable_audio: Option<WorldInputBinding>,
    pub(crate) action_input: Option<WorldInputBinding>,
    pub(crate) action_domain_id: Option<WorldInputBinding>,
    pub(crate) action_chunk_size: Option<WorldInputBinding>,
    pub(crate) condition_frame_indices: Option<WorldInputBinding>,
    pub(crate) application_inputs: BTreeMap<String, WorldInputBinding>,
}

impl WorldWorkflowProgram {
    fn from_workflow(workflow_name: Option<String>, workflow: &WorkflowSpec) -> Self {
        let image_output = workflow.outputs.iter().find_map(|(name, out)| {
            (out.role == WorkflowOutputRole::Image).then(|| VisualOutputSpec {
                name: name.clone(),
                value_range: out.value_range.unwrap_or(PixelValueRange::NegativeOneToOne),
            })
        });
        let video_output = workflow.outputs.iter().find_map(|(name, out)| {
            (out.role == WorkflowOutputRole::Video).then(|| VisualOutputSpec {
                name: name.clone(),
                value_range: out.value_range.unwrap_or(PixelValueRange::NegativeOneToOne),
            })
        });
        let audio_output = workflow.outputs.iter().find_map(|(name, out)| {
            (out.role == WorkflowOutputRole::Audio).then(|| AudioOutputSpec {
                name: name.clone(),
                media: out.media.clone(),
            })
        });
        let action_output = workflow.outputs.iter().find_map(|(name, out)| {
            (out.role == WorkflowOutputRole::Action)
                .then(|| ActionOutputSpec { name: name.clone() })
        });
        let has_text_output = workflow.outputs.values().any(|out| {
            matches!(
                out.role,
                WorkflowOutputRole::Tokens | WorkflowOutputRole::Text
            )
        });

        let find_role = |wanted: RuntimeInputRole| -> Option<WorldInputBinding> {
            workflow.inputs.iter().find_map(|(name, input)| {
                matches!(
                    &input.role,
                    SemanticInputRole::Runtime { role, .. } if *role == wanted
                )
                .then(|| WorldInputBinding {
                    name: name.clone(),
                    contract: input.contract.clone(),
                    default: input.default.clone(),
                    required: input.required,
                    prompt_template: input.prompt_template.clone(),
                })
            })
        };

        let application_inputs = workflow
            .inputs
            .values()
            .filter_map(|input| match (&input.source, &input.role) {
                (WorkflowInputSource::Application { name }, SemanticInputRole::Opaque) => Some((
                    name.clone(),
                    WorldInputBinding {
                        name: name.clone(),
                        contract: input.contract.clone(),
                        default: input.default.clone(),
                        required: input.required,
                        prompt_template: input.prompt_template.clone(),
                    },
                )),
                _ => None,
            })
            .collect();

        Self {
            workflow_name,
            image_output,
            video_output,
            audio_output,
            action_output,
            has_text_output,
            prompt_tokens: find_role(RuntimeInputRole::PromptTokens),
            negative_prompt_tokens: find_role(RuntimeInputRole::NegativePromptTokens),
            seed: find_role(RuntimeInputRole::Seed),
            steps: find_role(RuntimeInputRole::MaxIterations),
            guidance_scale: find_role(RuntimeInputRole::GuidanceScale),
            width: find_role(RuntimeInputRole::Width),
            height: find_role(RuntimeInputRole::Height),
            media: find_role(RuntimeInputRole::Media),
            video_media: find_role(RuntimeInputRole::VideoMedia),
            denoising_strength: find_role(RuntimeInputRole::DenoisingStrength),
            num_frames: find_role(RuntimeInputRole::NumFrames),
            fps: find_role(RuntimeInputRole::Fps),
            enable_audio: find_role(RuntimeInputRole::EnableAudio),
            action_input: find_role(RuntimeInputRole::ActionInput),
            action_domain_id: find_role(RuntimeInputRole::ActionDomainId),
            action_chunk_size: find_role(RuntimeInputRole::ActionChunkSize),
            condition_frame_indices: find_role(RuntimeInputRole::ConditionFrameIndices),
            application_inputs,
        }
    }

    pub(crate) fn default_i64(binding: Option<&WorldInputBinding>) -> Option<i64> {
        match binding?.default.as_ref()? {
            LiteralValue::Scalar(ScalarValue::Integer(value)) => Some(*value),
            _ => None,
        }
    }

    pub(crate) fn default_f32(binding: Option<&WorldInputBinding>) -> Option<f32> {
        match binding?.default.as_ref()? {
            LiteralValue::Scalar(ScalarValue::Float(value)) => Some(*value as f32),
            LiteralValue::Scalar(ScalarValue::Integer(value)) => Some(*value as f32),
            _ => None,
        }
    }

    pub(crate) fn default_str(binding: Option<&WorldInputBinding>) -> Option<&str> {
        match binding?.default.as_ref()? {
            LiteralValue::Scalar(ScalarValue::String(value)) => Some(value.as_str()),
            _ => None,
        }
    }

    pub(crate) fn output_modality_count(&self) -> usize {
        usize::from(self.image_output.is_some())
            + usize::from(self.video_output.is_some())
            + usize::from(self.audio_output.is_some())
            + usize::from(self.action_output.is_some())
    }
}

/// Complete capability inventory discovered across a package's root workflow
/// and all `additional_workflows`.
#[derive(Debug, Clone)]
pub(crate) struct WorldModelSpec {
    pub(crate) programs: Vec<WorldWorkflowProgram>,
}

impl WorldModelSpec {
    pub(crate) fn from_pipeline(spec: &PipelineSpec) -> Option<Self> {
        let mut programs = vec![WorldWorkflowProgram::from_workflow(None, &spec.workflow)];
        for (name, program) in &spec.additional_workflows {
            programs.push(WorldWorkflowProgram::from_workflow(
                Some(name.clone()),
                program,
            ));
        }
        let has_world_capability = programs.iter().any(|p| {
            p.image_output.is_some()
                || p.video_output.is_some()
                || p.audio_output.is_some()
                || p.action_output.is_some()
        });
        has_world_capability.then_some(Self { programs })
    }

    /// Describe declared workflows for actionable refusal messages (Rule 1).
    pub(crate) fn describe_capabilities(&self) -> String {
        self.programs
            .iter()
            .map(|p| {
                let name = p.workflow_name.as_deref().unwrap_or("<root>");
                let mut outs = Vec::new();
                if p.image_output.is_some() {
                    outs.push("image");
                }
                if p.video_output.is_some() {
                    outs.push("video");
                }
                if p.audio_output.is_some() {
                    outs.push("audio");
                }
                if p.action_output.is_some() {
                    outs.push("action");
                }
                if p.has_text_output {
                    outs.push("text");
                }
                format!("{name}:[{}]", outs.join(","))
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Select the tightest workflow capable of generating a still image.
    /// Prefers a dedicated `WorkflowOutputRole::Image` program; falls back to a
    /// `WorkflowOutputRole::Video` program declaring `num_frames` (run with 1 frame).
    pub(crate) fn select_image_workflow(
        &self,
        has_image_ref: bool,
    ) -> Option<&WorldWorkflowProgram> {
        let matches_ref = |p: &&WorldWorkflowProgram| -> bool {
            if has_image_ref {
                p.media.is_some()
            } else {
                !p.media.as_ref().is_some_and(|m| m.required)
            }
        };
        if let Some(best) = self
            .programs
            .iter()
            .filter(|p| p.image_output.is_some())
            .filter(matches_ref)
            .min_by_key(|p| {
                (
                    p.output_modality_count(),
                    usize::from(p.video_output.is_some()),
                )
            })
        {
            return Some(best);
        }
        self.programs
            .iter()
            .filter(|p| p.video_output.is_some() && p.num_frames.is_some())
            .filter(matches_ref)
            .min_by_key(|p| {
                (
                    usize::from(p.audio_output.is_some()),
                    p.output_modality_count(),
                )
            })
    }

    /// Check whether a candidate workflow can bind every supplied conditioning
    /// input and leave zero required inputs unbound.
    fn media_inputs_compatible(
        p: &WorldWorkflowProgram,
        has_image_ref: bool,
        has_video_ref: bool,
        has_action_in: bool,
    ) -> bool {
        if has_action_in {
            if p.action_input.is_none() {
                return false;
            }
        } else if p.action_input.as_ref().is_some_and(|a| a.required) {
            return false;
        }

        // Exact port binding rule (matching build_world_execution_request):
        // - `image_ref` binds `p.media`
        // - `video_ref` binds `p.video_media` if declared, else falls back to `p.media`
        let mut media_bound = false;
        let mut video_media_bound = false;
        if has_image_ref {
            if p.media.is_none() {
                return false;
            }
            media_bound = true;
        }
        if has_video_ref {
            if p.video_media.is_some() {
                video_media_bound = true;
            } else if p.media.is_some() && !media_bound {
                media_bound = true;
            } else {
                return false;
            }
        }
        if p.media.as_ref().is_some_and(|m| m.required) && !media_bound {
            return false;
        }
        if p.video_media.as_ref().is_some_and(|v| v.required) && !video_media_bound {
            return false;
        }
        true
    }

    /// Select the tightest workflow capable of generating video (and optional audio)
    /// given the caller's conditioning inputs.
    pub(crate) fn select_video_workflow(
        &self,
        want_audio: bool,
        has_image_ref: bool,
        has_video_ref: bool,
        has_action_in: bool,
    ) -> Option<&WorldWorkflowProgram> {
        self.programs
            .iter()
            .filter(|p| p.video_output.is_some())
            .filter(|p| !want_audio || p.audio_output.is_some())
            .filter(|p| {
                Self::media_inputs_compatible(p, has_image_ref, has_video_ref, has_action_in)
            })
            .min_by_key(|p| {
                // Prefer exact audio match so video-only requests skip the audio tower.
                let extra_audio = usize::from(
                    !want_audio && p.audio_output.is_some() && p.enable_audio.is_none(),
                );
                let extra_action = usize::from(!has_action_in && p.action_output.is_some());
                (extra_audio, extra_action, p.output_modality_count())
            })
    }

    /// Select the tightest workflow capable of action / policy / forward-dynamics execution.
    pub(crate) fn select_action_workflow(
        &self,
        needs_action_output: bool,
        needs_video_output: bool,
        has_image_ref: bool,
        has_video_ref: bool,
        has_action_in: bool,
    ) -> Option<&WorldWorkflowProgram> {
        self.programs
            .iter()
            .filter(|p| !needs_action_output || p.action_output.is_some())
            .filter(|p| !needs_video_output || p.video_output.is_some())
            .filter(|p| {
                Self::media_inputs_compatible(p, has_image_ref, has_video_ref, has_action_in)
            })
            .min_by_key(|p| {
                let extra_video = usize::from(!needs_video_output && p.video_output.is_some());
                let extra_audio = usize::from(p.audio_output.is_some());
                (extra_video, extra_audio, p.output_modality_count())
            })
    }
}

/// Typed input value sent across the server-to-driver channel.
#[derive(Debug)]
pub(crate) enum WorldInputValue {
    I64 {
        values: Vec<i64>,
        shape: Vec<i64>,
    },
    F32 {
        values: Vec<f32>,
        shape: Vec<i64>,
    },
    Bool {
        values: Vec<bool>,
        shape: Vec<i64>,
    },
    Bytes(Vec<u8>),
    Raw {
        bytes: Vec<u8>,
        shape: Vec<i64>,
        dtype: DataType,
    },
}

impl WorldInputValue {
    pub(crate) fn into_value(self) -> anyhow::Result<Value> {
        match self {
            Self::I64 { values, shape } => {
                Value::from_slice_i64(&values, &shape).map_err(Into::into)
            }
            Self::F32 { values, shape } => {
                Value::from_slice_f32(&values, &shape).map_err(Into::into)
            }
            Self::Bool { values, shape } => {
                let bytes: Vec<u8> = values.into_iter().map(u8::from).collect();
                Value::from_raw_bytes(bytes, &shape, DataType::Bool).map_err(Into::into)
            }
            Self::Bytes(bytes) => {
                let len = i64::try_from(bytes.len())?;
                Value::from_raw_bytes(bytes, &[len], DataType::Uint8).map_err(Into::into)
            }
            Self::Raw {
                bytes,
                shape,
                dtype,
            } => Value::from_raw_bytes(bytes, &shape, dtype).map_err(Into::into),
        }
    }
}

/// Server-prepared execution request targeting a specific root or named workflow.
#[derive(Debug)]
pub(crate) struct WorldExecutionRequest {
    pub(crate) workflow_name: Option<String>,
    pub(crate) request: GenerateRequest,
    pub(crate) inputs: Vec<(String, WorldInputValue)>,
    pub(crate) image_output_name: Option<String>,
    pub(crate) video_output_name: Option<String>,
    pub(crate) audio_output_name: Option<String>,
    pub(crate) action_output_name: Option<String>,
}

impl WorldExecutionRequest {
    pub(crate) fn into_pipeline(self) -> anyhow::Result<PipelineGenerateRequest> {
        let mut request = PipelineGenerateRequest::new(self.request);
        for (name, input) in self.inputs {
            request = request.with_input(name, input.into_value()?);
        }
        Ok(request)
    }
}

/// Raw floating-point tensor extracted from one declared workflow output.
#[derive(Debug, Clone)]
pub(crate) struct ProducedTensor {
    pub(crate) values: Vec<f32>,
    pub(crate) shape: Vec<i64>,
}

/// Structured outputs returned from executing a multi-modality world workflow.
#[derive(Debug, Clone, Default)]
pub(crate) struct ProducedWorldOutput {
    pub(crate) image: Option<ProducedTensor>,
    pub(crate) video: Option<ProducedTensor>,
    pub(crate) audio: Option<ProducedTensor>,
    pub(crate) action: Option<ProducedTensor>,
}

pub(crate) fn scalar_i64(
    binding: &WorldInputBinding,
    value: i64,
) -> anyhow::Result<WorldInputValue> {
    anyhow::ensure!(
        binding.contract.dtype == "int64",
        "workflow input '{}' has unsupported dtype '{}'; expected int64",
        binding.name,
        binding.contract.dtype
    );
    let shape = match binding.contract.rank() {
        0 => vec![],
        1 => vec![1],
        rank => anyhow::bail!(
            "scalar int64 workflow input '{}' must have rank 0 or 1, got {rank}",
            binding.name
        ),
    };
    Ok(WorldInputValue::I64 {
        values: vec![value],
        shape,
    })
}

pub(crate) fn scalar_f32(
    binding: &WorldInputBinding,
    value: f32,
) -> anyhow::Result<WorldInputValue> {
    anyhow::ensure!(
        matches!(binding.contract.dtype.as_str(), "float32" | "fp32"),
        "workflow input '{}' has unsupported dtype '{}'; expected float32",
        binding.name,
        binding.contract.dtype
    );
    let shape = match binding.contract.rank() {
        0 => vec![],
        1 => vec![1],
        rank => anyhow::bail!(
            "scalar float32 workflow input '{}' must have rank 0 or 1, got {rank}",
            binding.name
        ),
    };
    Ok(WorldInputValue::F32 {
        values: vec![value],
        shape,
    })
}

pub(crate) fn scalar_bool(
    binding: &WorldInputBinding,
    value: bool,
) -> anyhow::Result<WorldInputValue> {
    anyhow::ensure!(
        binding.contract.dtype == "bool",
        "workflow input '{}' has unsupported dtype '{}'; expected bool",
        binding.name,
        binding.contract.dtype
    );
    let shape = match binding.contract.rank() {
        0 => vec![],
        1 => vec![1],
        rank => anyhow::bail!(
            "scalar bool workflow input '{}' must have rank 0 or 1, got {rank}",
            binding.name
        ),
    };
    Ok(WorldInputValue::Bool {
        values: vec![value],
        shape,
    })
}

pub(crate) fn token_input(
    binding: &WorldInputBinding,
    tokens: &[u32],
) -> anyhow::Result<WorldInputValue> {
    anyhow::ensure!(
        binding.contract.dtype == "int64",
        "token workflow input '{}' has unsupported dtype '{}'; expected int64",
        binding.name,
        binding.contract.dtype
    );
    let values: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    let len = i64::try_from(values.len()).context("token sequence exceeds i64")?;
    let shape = match binding.contract.rank() {
        1 => vec![len],
        2 => vec![1, len],
        rank => anyhow::bail!(
            "token workflow input '{}' must have rank 1 or 2, got {rank}",
            binding.name
        ),
    };
    Ok(WorldInputValue::I64 { values, shape })
}

pub(crate) fn action_matrix_input(
    binding: &WorldInputBinding,
    rows: &[Vec<f32>],
) -> anyhow::Result<WorldInputValue> {
    anyhow::ensure!(
        matches!(binding.contract.dtype.as_str(), "float32" | "fp32"),
        "action workflow input '{}' has unsupported dtype '{}'; expected float32",
        binding.name,
        binding.contract.dtype
    );
    anyhow::ensure!(
        !rows.is_empty(),
        "action input must contain at least one step"
    );
    let width = rows[0].len();
    anyhow::ensure!(width > 0, "action input step vectors must be non-empty");
    anyhow::ensure!(
        rows.iter().all(|r| r.len() == width),
        "all action input steps must share the same dimensionality ({width})"
    );
    let steps = i64::try_from(rows.len())?;
    let dim = i64::try_from(width)?;
    let values: Vec<f32> = rows.iter().flatten().copied().collect();
    let shape = match binding.contract.rank() {
        2 => vec![steps, dim],
        3 => vec![1, steps, dim],
        rank => anyhow::bail!(
            "action workflow input '{}' must have rank 2 or 3, got {rank}",
            binding.name
        ),
    };
    Ok(WorldInputValue::F32 { values, shape })
}

pub(crate) fn i64_vector_input(
    binding: &WorldInputBinding,
    values: Vec<i64>,
) -> anyhow::Result<WorldInputValue> {
    anyhow::ensure!(
        binding.contract.dtype == "int64",
        "integer vector workflow input '{}' has unsupported dtype '{}'; expected int64",
        binding.name,
        binding.contract.dtype
    );
    let len = i64::try_from(values.len())?;
    let shape = match binding.contract.rank() {
        1 => vec![len],
        2 => vec![1, len],
        rank => anyhow::bail!(
            "integer vector workflow input '{}' must have rank 1 or 2, got {rank}",
            binding.name
        ),
    };
    Ok(WorldInputValue::I64 { values, shape })
}
