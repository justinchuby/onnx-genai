//! Admission and submission for raw prompts, prompt-only evaluation and
//! fill-in-the-middle generation with package-authored file context.
use crate::{
    RuntimeConfig,
    driver::{DriverGeneration, GenerateSubmitError, GenerationDelivery, SubmittedPrefill},
    prompt::{self, InputError, MixedPrompt},
    registry::ModelHandle,
    types::ChatCompletionRequest,
    worker::WorkerId,
};
use nxrt_engine::{GenerateOptions, GeneratePrompt, GenerateRequest};
use serde_json::Value;
use std::sync::Arc;

/// Caller-owned file labels and text, never server filesystem paths.
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct InfillFile {
    #[serde(default = "default_infill_filename")]
    pub filename: String,
    pub text: String,
}

fn default_infill_filename() -> String {
    "tmp".to_owned()
}

pub fn validate_infill_files(
    files: &[InfillFile],
    config: &RuntimeConfig,
) -> Result<(), InputError> {
    if files.len() > config.max_infill_files.get() {
        return Err(InputError::invalid_request(
            "input_extra exceeds max_infill_files; send fewer file contexts",
        ));
    }
    let mut bytes = 0usize;
    for (index, file) in files.iter().enumerate() {
        if file.filename.len() > config.max_infill_filename_bytes.get() {
            return Err(InputError::invalid_request(format!(
                "input_extra[{index}].filename exceeds max_infill_filename_bytes; shorten this caller-owned label"
            )));
        }
        bytes = bytes
            .checked_add(file.filename.len())
            .and_then(|total| total.checked_add(file.text.len()))
            .ok_or_else(|| {
                InputError::invalid_request(
                    "input_extra UTF-8 byte count overflows; reduce file contexts",
                )
            })?;
        if bytes > config.max_infill_context_bytes.get() {
            return Err(InputError::invalid_request(
                "input_extra exceeds max_infill_context_bytes; shorten the supplied file contexts",
            ));
        }
    }
    Ok(())
}

fn infill_context(
    files: &[InfillFile],
    fim: &nxrt_engine::FimConfig,
    config: &RuntimeConfig,
) -> Result<String, InputError> {
    let template = match fim.extra_context_template.as_ref() {
        Some(template) => template,
        None if files.is_empty() => return Ok(String::new()),
        None => {
            return Err(InputError::invalid_request(
                "input_extra requires package.infill.extra_context_template; select a package declaring file-context serialization or omit input_extra",
            ));
        }
    };
    validate_infill_files(files, config)?;
    let kwargs = [(
        "input_extra".to_owned(),
        serde_json::to_value(files).map_err(|error| {
            InputError::invalid_request(format!("encode input_extra context: {error}"))
        })?,
    )]
    .into_iter()
    .collect();
    let limits = nxrt_model_io::TemplateLimits {
        max_output_bytes: config.max_infill_context_bytes,
        max_operations: config.max_infill_template_operations,
    };
    nxrt_model_io::ChatTemplate::from_source(template.clone())
        .render_with_limited_kwargs(&[], None, false, None, &kwargs, limits)
        .map_err(|error| InputError::invalid_request(format!(
            "render package.infill.extra_context_template: {error:#}; repair the authored template or reduce input_extra"
        )))
}

#[derive(Clone, Copy, Default)]
pub struct NativeProbabilities {
    pub top: usize,
    pub post: bool,
}

/// Text and token IDs are accepted for raw prompts. Supplying a suffix
/// selects FIM and requires a text prefix.
pub struct NativeInput<'a> {
    pub sampling: &'a Arc<ChatCompletionRequest>,
    pub prompt: &'a MixedPrompt,
    pub suffix: Option<&'a str>,
    pub input_extra: &'a [InfillFile],
    pub probabilities: NativeProbabilities,
}

/// A single-use plan holds its admitted model across registry changes.
pub struct NativePlan {
    handle: Arc<ModelHandle>,
    sampling: Arc<ChatCompletionRequest>,
    worker: Option<WorkerId>,
    tokens: Vec<u32>,
    options: GenerateOptions,
    budget: usize,
    fim_config: Option<nxrt_engine::FimConfig>,
    prefill_only: bool,
}

/// Observe the driver's admission before publishing a response to callers.
pub enum NativeSubmission {
    Generate(DriverGeneration),
    Prefill(SubmittedPrefill),
}

impl NativePlan {
    pub fn prepare(
        config: &RuntimeConfig,
        handle: Arc<ModelHandle>,
        request: NativeInput<'_>,
    ) -> Result<Self, InputError> {
        if request.sampling.has_tool_context() {
            return Err(InputError::invalid_request(
                "native completions do not render tools; use chat for tool calling",
            ));
        }
        if request.suffix.is_some() && !matches!(request.prompt, MixedPrompt::Text(_)) {
            return Err(InputError::invalid_request("infill requires a text prefix"));
        }
        if request.suffix.is_none() && !request.input_extra.is_empty() {
            return Err(InputError::invalid_request(
                "input_extra requires infill with a text prefix and suffix",
            ));
        }
        let prefill_only = request
            .sampling
            .requested_output_budget()
            .is_some_and(|(field, budget)| field != "max_completion_tokens" && budget == 0);
        prompt::validate_request_with_prefill(
            request.sampling,
            config.max_output_tokens,
            prefill_only,
        )?;
        prompt::validate_extensions(request.sampling)?;
        let worker = prompt::selected_slot(request.sampling)?;
        prompt::validate_slot_selection(request.sampling, &handle)?;
        let tokens = match request.prompt {
            MixedPrompt::Text(text) if request.suffix.is_some() => {
                let fim = handle.fim_config.as_ref().ok_or_else(|| {
                    InputError::invalid_request(format!(
                        "model '{}' declares no FIM tokens; select an infill-capable model",
                        handle.id
                    ))
                })?;
                let mut prompt = infill_context(request.input_extra, fim, config)?;
                let framed = fim.format_prompt(text, request.suffix.unwrap_or_default());
                prompt.try_reserve_exact(framed.len()).map_err(|error| {
                    InputError::invalid_request(format!(
                        "allocate bounded FIM prompt: {error}; reduce input_extra/prefix/suffix"
                    ))
                })?;
                prompt.push_str(&framed);
                handle.tokenizer.encode(&prompt).map_err(|err| {
                    InputError::invalid_request(format!("infill tokenization failed: {err}"))
                })?
            }
            prompt => prompt.encode(
                &handle.tokenizer,
                nxrt_model_io::TokenizationOptions {
                    add_special: true,
                    parse_special: true,
                },
            )?,
        };
        let prompt_tokens = tokens.len();
        if tokens.is_empty() {
            return Err(InputError::invalid_request(
                "prompt must encode to at least one token; send nonempty text or token ids",
            ));
        }
        if prefill_only {
            let mut prefill_options = prompt::build_generate_options_with_tokenizer(
                request.sampling,
                &handle.tokenizer,
                1,
            )
            .map_err(|error| InputError::invalid_request(error.to_string()))?;
            crate::lora::apply_request(request.sampling, &handle, &mut prefill_options, false)?;
            if handle
                .model_max_context
                .is_some_and(|limit| prompt_tokens > limit)
            {
                return Err(InputError::invalid_request(format!(
                    "prefill prompt contains {prompt_tokens} tokens, exceeding model context {:?}; shorten the prompt",
                    handle.model_max_context
                )));
            }
            let cold_start = request
                .sampling
                .extensions
                .get("cache_prompt")
                .and_then(Value::as_bool)
                == Some(false);
            prefill_options.resolve_sampling_defaults(
                handle.generation_defaults.as_ref(),
                &prompt::chat_sampling_overrides(request.sampling),
            );
            prefill_options.cold_start = cold_start;
            return Ok(Self {
                handle,
                tokens,
                options: prefill_options,
                budget: 0,
                fim_config: None,
                worker,
                sampling: Arc::clone(request.sampling),
                prefill_only: true,
            });
        }
        let output_budget = prompt::admit_output_budget(
            request.sampling,
            prompt_tokens,
            request.sampling.output_budget(config.max_output_tokens),
            handle.model_max_context,
        )?;
        let mut options = prompt::build_generate_options_with_tokenizer(
            request.sampling,
            &handle.tokenizer,
            output_budget,
        )
        .map_err(|err| InputError::invalid_request(format!("{err:#}")))?;
        crate::lora::apply_request(request.sampling, &handle, &mut options, false)?;
        if request.probabilities.top > 0 {
            options.top_logprobs = Some(
                request
                    .probabilities
                    .top
                    .min(handle.tokenizer.inner().get_vocab_size(true)),
            );
            options.logprob_source = if request.probabilities.post {
                nxrt_engine::LogprobSource::Sampling
            } else {
                nxrt_engine::LogprobSource::Model
            };
        }
        options.max_constraint_bytes = config.output_buffer_bytes;
        options.resolve_sampling_defaults(
            handle.generation_defaults.as_ref(),
            &prompt::chat_sampling_overrides(request.sampling),
        );
        options.max_context = handle.model_max_context;
        crate::reasoning_request::ReasoningRequest::extract(request.sampling)
            .map(|controls| {
                controls.with_defaults(
                    &config.reasoning_defaults,
                    crate::reasoning_request::DefaultsContext::Raw,
                )
            })
            .and_then(|controls| {
                controls.apply(
                    &mut options,
                    &handle.tokenizer,
                    nxrt_engine::reasoning::BudgetContext::Raw,
                )
            })
            .map_err(|error| {
                InputError::invalid_request(format!("invalid native reasoning controls: {error:#}"))
            })?;
        if options.constraint.is_some() || options.reasoning_budget.is_some() {
            prompt::validate_request_processors(
                &options,
                &handle.tokenizer,
                prompt::ProcessorValidation::DriverOwnedBeforeSse,
            )
            .map_err(|error| {
                InputError::invalid_request(format!(
                    "invalid native completion constraint: {error:#}"
                ))
            })?;
        }

        let fim_config = request.suffix.and(handle.fim_config.clone());
        Ok(Self {
            handle,
            tokens,
            options,
            budget: output_budget,
            fim_config,
            worker,
            sampling: Arc::clone(request.sampling),
            prefill_only: false,
        })
    }

    /// Keep one selection across a batch even if an administrator changes the
    /// active adapter while later prompts are being prepared.
    pub fn prepare_sibling(
        &self,
        config: &RuntimeConfig,
        request: NativeInput<'_>,
    ) -> Result<Self, InputError> {
        if !Arc::ptr_eq(&self.sampling, request.sampling) {
            return Err(InputError::invalid_request(
                "batch prompts must share the first prompt's sampling controls",
            ));
        }
        let mut plan = Self::prepare(config, Arc::clone(&self.handle), request)?;
        plan.options.adapter_selection = self.options.adapter_selection.clone();
        Ok(plan)
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    pub fn options(&self) -> &GenerateOptions {
        &self.options
    }
    pub fn output_budget(&self) -> usize {
        self.budget
    }
    pub fn is_prefill(&self) -> bool {
        self.prefill_only
    }

    pub async fn submit(self) -> Result<NativeSubmission, GenerateSubmitError> {
        let Self {
            handle,
            tokens,
            options,
            fim_config,
            worker,
            sampling,
            prefill_only,
            ..
        } = self;
        if prefill_only {
            let input = nxrt_engine::PrefillRequest {
                prompt: GeneratePrompt::TokenIds(tokens),
                max_context: handle.model_max_context,
                cold_start: options.cold_start,
            };
            return handle
                .engine
                .prefill_on(input, worker)
                .await
                .map(NativeSubmission::Prefill);
        }
        let delivery = GenerationDelivery::from_stream(sampling.stream);
        let generation = if let Some(fim_config) = fim_config {
            handle
                .engine
                .generate_fim_on(tokens, fim_config, options, delivery, worker)
                .await?
        } else {
            handle
                .engine
                .generate_on(
                    None,
                    GenerateRequest {
                        prompt: GeneratePrompt::TokenIds(tokens),
                        options,
                    },
                    nxrt_engine::ToolCallPolicy::Disabled,
                    None,
                    delivery,
                    worker,
                )
                .await?
        };
        Ok(NativeSubmission::Generate(generation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_context_requires_a_template_and_bounds_utf8_input() {
        let files = [InfillFile {
            filename: "lib".into(),
            text: "é".into(),
        }];
        let mut fim = nxrt_engine::FimConfig::from_tokenizer_config(&serde_json::json!([
            "<PRE>", "<SUF>", "<MID>"
        ]))
        .unwrap();
        let config = RuntimeConfig::default();
        assert!(infill_context(&files, &fim, &config).is_err());
        assert_eq!(infill_context(&[], &fim, &config).unwrap(), "");
        fim.extra_context_template =
            Some("{{ input_extra[0].filename }}={{ input_extra[0].text }}".into());
        assert_eq!(infill_context(&files, &fim, &config).unwrap(), "lib=é");
        let small = RuntimeConfig {
            max_infill_context_bytes: std::num::NonZeroUsize::new(4).unwrap(),
            ..config
        };
        assert!(validate_infill_files(&files, &small).is_err());
    }
}
