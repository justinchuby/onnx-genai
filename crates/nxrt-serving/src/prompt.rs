//! Transport-independent prompt preparation shared by serving clients.
use crate::{
    registry::ModelHandle,
    state::{DEFAULT_MAX_OUTPUT_TOKENS, RuntimeConfig},
    tool_protocol::{self, ToolOutputConstraint, ToolProtocol},
    types::*,
};
use anyhow::Context;
use nxrt_engine::{
    DryConfig, GenerateConstraint, GenerateOptions, GeneratePrompt, GenerateRequest,
    MirostatConfig, MirostatVersion, NgramSimpleConfig, SamplingOverrides, SpeculativeMode,
    XtcConfig, multimodal::MultimodalInput, response_template,
};
use nxrt_metadata::GenerationDefaults;
use nxrt_model_io::{ChatMessage as TemplateChatMessage, ChatTemplate, Tokenizer};
use std::sync::Arc;
const MAX_CHAT_TOP_LOGPROBS: usize = 20;
#[derive(Debug, thiserror::Error)]
pub enum InputError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    TooManyRequests(String),
}
impl InputError {
    pub fn invalid_request(msg: impl Into<String>) -> Self {
        Self::Invalid(msg.into())
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self::Internal(msg.into())
    }
    pub fn too_many_requests(msg: impl Into<String>) -> Self {
        Self::TooManyRequests(msg.into())
    }
}
use nxrt_model_io::TokenizationOptions;
use serde::{Deserialize, Deserializer};
use serde_json::Value;

#[derive(Debug)]
pub enum PromptPart {
    Text(String),
    Token(u32),
}
#[derive(Debug)]
pub enum MixedPrompt {
    Text(String),
    Parts(Vec<PromptPart>),
}
impl<'de> Deserialize<'de> for MixedPrompt {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::parse(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
impl MixedPrompt {
    pub fn parse_completion(value: Value) -> Result<Self, String> {
        let Value::Object(mut object) = value else {
            return Self::parse(value);
        };
        let prompt = object.remove("prompt_string").ok_or_else(|| {
            "prompt object requires prompt_string containing text or a mixed text/token row"
                .to_owned()
        })?;
        if let Some(media) = object.remove("multimodal_data")
            && media != serde_json::json!([])
        {
            return Err("multimodal_data requires native media preparation; use the chat content API with declared model media inputs".into());
        }
        if !object.is_empty() {
            return Err(format!(
                "unsupported prompt object fields {:?}; send prompt_string and omit media",
                object.keys().collect::<Vec<_>>()
            ));
        }
        Self::parse(prompt)
    }
    pub fn parse(value: Value) -> Result<Self, String> {
        match value {
            Value::String(text) => Ok(Self::Text(text)),
            Value::Array(parts) => parts.into_iter().enumerate().map(|(index, part)| {
                match part {
                    Value::String(text) => Ok(PromptPart::Text(text)),
                    Value::Number(number) => number.as_u64().and_then(|id| u32::try_from(id).ok())
                        .map(PromptPart::Token)
                        .ok_or_else(||format!("input[{index}] must be an unsigned 32-bit token id; negative and fractional ids are invalid")),
                    _ => Err(format!("input[{index}] must be text or an unsigned token id; send a flat text/token row here")),
                }
            }).collect::<Result<Vec<_>, _>>().map(Self::Parts),
            _ => Err("input must be text or an array mixing text and unsigned token ids".into()),
        }
    }
    pub fn encode(
        &self,
        tokenizer: &Tokenizer,
        options: TokenizationOptions,
    ) -> Result<Vec<u32>, InputError> {
        let encode = |text: &str, add_special| {
            tokenizer.encode_with_options(text, TokenizationOptions {
            add_special, ..options
        }).map_err(|error|InputError::invalid_request(format!("prompt/content tokenization failed: {error}; check the package tokenizer.json")))
        };
        match self {
            Self::Text(text) => encode(text, options.add_special),
            Self::Parts(parts) => {
                let mut ids = Vec::new();
                for (index, part) in parts.iter().enumerate() {
                    match part {
                        PromptPart::Text(text) => {
                            ids.extend(encode(text, index == 0 && options.add_special)?)
                        }
                        PromptPart::Token(id) => {
                            if !tokenizer.token_id_inventory().contains(*id) {
                                return Err(InputError::invalid_request(format!(
                                    "input[{index}] token id {id} is absent from the selected model vocabulary; tokenize with the same model"
                                )));
                            }
                            ids.push(*id);
                        }
                    }
                }
                Ok(ids)
            }
        }
    }
}

/// Parse a wire speculative strategy name + optional `draft_max` into a
/// [`SpeculativeMode`].
pub fn parse_speculative_mode(
    kind: &str,
    draft_max: Option<usize>,
    ngram_n: Option<u16>,
) -> Result<SpeculativeMode, InputError> {
    let normalized = kind.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "none" | "plain" | "off" => Ok(SpeculativeMode::None),
        "mtp" | "qwen4-mtp" | "native-mtp" => {
            let k = draft_max.unwrap_or(3);
            if k == 0 || k > 11 {
                return Err(InputError::invalid_request(
                    "speculative.draft_max for mtp must be in 1..=11",
                ));
            }
            Ok(SpeculativeMode::GgufMtp { draft_max: k })
        }
        "dflash2" | "dflash" => {
            let k = draft_max.unwrap_or(7);
            if k == 0 || k > 11 {
                return Err(InputError::invalid_request(
                    "speculative.draft_max for dflash2 must be in 1..=11",
                ));
            }
            Ok(SpeculativeMode::DFlash2 { draft_max: k })
        }
        "dmtp" => {
            let k = draft_max.unwrap_or(7);
            if !(2..=11).contains(&k) {
                return Err(InputError::invalid_request(
                    "speculative.draft_max for dmtp must be in 2..=11",
                ));
            }
            Ok(SpeculativeMode::Dmtp { draft_max: k })
        }
        "eagle3" | "eagle" => {
            let k = draft_max.unwrap_or(4);
            if k == 0 || k > 11 {
                return Err(InputError::invalid_request(
                    "speculative.draft_max for eagle3 must be in 1..=11",
                ));
            }
            Ok(SpeculativeMode::GgufEagle3 { draft_max: k })
        }
        "ngram" | "ngram-simple" => {
            let n = ngram_n.unwrap_or(3);
            let m = u16::try_from(draft_max.unwrap_or(6)).map_err(|_| {
                InputError::invalid_request("speculative.draft_max for ngram-simple exceeds u16")
            })?;
            let cfg = NgramSimpleConfig::new(n, m, 1).map_err(|e| {
                InputError::invalid_request(format!(
                    "invalid ngram-simple speculative config: {e:#}"
                ))
            })?;
            Ok(SpeculativeMode::NgramSimple(cfg))
        }
        "prompt-lookup" | "lookup" => {
            let ngram = usize::from(ngram_n.unwrap_or(3));
            let max_tokens = draft_max.unwrap_or(6);
            if ngram == 0 || max_tokens == 0 {
                return Err(InputError::invalid_request(
                    "prompt-lookup requires positive ngram and draft_max",
                ));
            }
            Ok(SpeculativeMode::PromptLookup { ngram, max_tokens })
        }
        other => Err(InputError::invalid_request(format!(
            "unknown speculative type {other:?}; supported types are plain, mtp, dflash2, dmtp, eagle3, ngram-simple, prompt-lookup"
        ))),
    }
}
pub struct PreparedGenerateRequest {
    pub request: GenerateRequest,
    pub response_prefix: Option<String>,
    pub prompt_tokens: usize,
}
pub struct PreparedChatInput {
    pub prepared: PreparedGenerateRequest,
    pub pipeline_input: Option<nxrt_engine::GenerationMedia>,
}

// Inference and token counting must prepare the same tokenizer prompt and media
// expansion. Only inference reserves output context or opens a session.
pub async fn prepare_chat_input(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &RuntimeConfig,
    has_session: bool,
    output_budget: usize,
    media_reservation: usize,
) -> Result<PreparedChatInput, InputError> {
    tool_protocol::validate_request(
        request,
        handle.tool_protocol.as_ref(),
        handle.tool_protocol_metadata_path.as_deref(),
    )
    .map_err(|error| InputError::invalid_request(error.to_string()))?;
    let image_urls = request.image_urls();
    let input_audio = request.input_audio();
    #[cfg(feature = "native-backend")]
    if let Some(model) = handle
        .prepared_model
        .as_ref()
        .filter(|model| model.has_windowed_image_worker())
        && !image_urls.is_empty()
    {
        let [url] = image_urls.as_slice() else {
            return Err(InputError::invalid_request(
                "windowed CPU chat accepts one still image per request; split multiple images into separate requests",
            ));
        };
        if has_session || selected_slot(request)?.is_some() || !input_audio.is_empty() {
            return Err(InputError::invalid_request(
                "windowed CPU image chat requires a stateless, image-only conversation; omit the session or slot and remove audio attachments",
            ));
        }
        return prepare_windowed_chat_input(
            request,
            handle,
            config,
            model,
            url,
            output_budget,
            media_reservation,
        )
        .await;
    }
    nxrt_engine::multimodal::admit_attachments(
        handle.multimodal.as_ref(),
        &format!("model '{}'", handle.id),
        image_urls.len(),
        input_audio.len(),
    )
    .map_err(|err| InputError::invalid_request(format!("{err:#}")))?;
    let span_contract = handle
        .multimodal
        .as_ref()
        .and_then(|m| m.vision.as_ref())
        .and_then(|v| v.structured_span())
        .filter(|_| !image_urls.is_empty());
    if span_contract.is_some() && has_session {
        return Err(InputError::invalid_request(
            "structured image requests currently require the full stateless conversation; omit the persistent session header until media-span continuation is declared",
        ));
    }
    let placeholder = if span_contract.is_some() {
        None
    } else {
        positional_image_placeholder(request, handle)
    };
    let context = PromptContext {
        processor_validation: ProcessorValidation::DriverOwnedBeforeSse,
        reasoning_defaults: Some(&config.reasoning_defaults),
        chat_template: handle.chat_template.as_deref(),
        response_template: handle.response_template.as_ref(),
        tool_protocol: handle.tool_protocol.as_ref(),
        image_placeholder: placeholder.as_deref(),
        generation_defaults: handle.generation_defaults.as_ref(),
        default_reasoning_effort: config.default_reasoning_effort,
    };
    let (mut prepared, insertion) = if let Some(contract) = span_contract {
        let (before, after) = render_verified_image_chunks(request, &context).map_err(|e| {
            InputError::invalid_request(format!("model image template contract: {e:#}"))
        })?;
        let after = contract.suffix_with_end_marker(&after);
        let mut ids = handle
            .tokenizer
            .encode_with_options(
                &before,
                nxrt_model_io::TokenizationOptions {
                    add_special: handle.chat_template.is_none(),
                    parse_special: true,
                },
            )
            .map_err(|e| {
                InputError::invalid_request(format!("tokenize image prefix chunk: {e}"))
            })?;
        let insertion = ids.len();
        ids.extend(
            handle
                .tokenizer
                .encode_with_options(
                    &after,
                    nxrt_model_io::TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .map_err(|e| {
                    InputError::invalid_request(format!(
                        "tokenize image suffix chunk without duplicate BOS: {e}"
                    ))
                })?,
        );
        let maximum = nxrt_engine::multimodal::expansion_token_budget(
            handle.model_max_context,
            media_reservation,
        )
        .map_err(|e| InputError::invalid_request(format!("image context admission: {e:#}")))?;
        let minimum_positions = ids
            .len()
            .checked_add(contract.fixed_feature_positions().unwrap_or(0))
            .context("image-expanded prompt position count overflow")
            .map_err(|e| InputError::invalid_request(e.to_string()))?;
        if minimum_positions > maximum {
            return Err(InputError::invalid_request(format!(
                "structured image prompt needs at least {minimum_positions} positions, above its {maximum}-position prompt budget; shorten the text or output budget",
            )));
        }
        let textual_prefill = format!("{before}{after}");
        let prepared = prepare_generate_request_with_prompt(
            request,
            &handle.tokenizer,
            &context,
            output_budget,
            config.output_buffer_bytes,
            textual_prefill,
            ids,
        )
        .map_err(|e| {
            InputError::invalid_request(format!("prepare actual structured image chunks: {e:#}"))
        })?;
        (prepared, Some(insertion))
    } else {
        (
            prepare_generate_request(
                request,
                &handle.tokenizer,
                has_session,
                &context,
                output_budget,
                config.output_buffer_bytes,
            )
            .map_err(|err| {
                InputError::invalid_request(format!("prompt preparation failed: {err:#}"))
            })?,
            None,
        )
    };
    if !input_audio.is_empty() && handle.chat_template.is_none() {
        prepared = prepare_audio_generate_request(request, handle, config, output_budget)?;
    }
    crate::lora::apply_request(request, handle, &mut prepared.request.options, has_session)?;
    prepared.request.options.max_constraint_bytes = config.output_buffer_bytes;
    let mut pipeline_input = if !image_urls.is_empty() {
        Some(
            preprocess_chat_images(
                &image_urls,
                handle
                    .multimodal
                    .as_ref()
                    .and_then(|multimodal| multimodal.vision.as_ref())
                    .ok_or_else(|| {
                        InputError::invalid_request(
                            "image input requires a model with a declared vision input",
                        )
                    })?,
                &mut prepared,
                handle.model_max_context,
                media_reservation,
                insertion,
            )
            .await?,
        )
    } else {
        None
    };
    if let Some(audio) = input_audio.first() {
        let audio = preprocess_chat_audio(audio, handle, config.max_decoded_audio_bytes).await?;
        pipeline_input = Some(match pipeline_input {
            Some(image) => image.combine(audio).map_err(|error| {
                InputError::invalid_request(format!("combine declared media inputs: {error:#}"))
            })?,
            None => audio,
        });
    }
    Ok(PreparedChatInput {
        prepared,
        pipeline_input: pipeline_input.map(nxrt_engine::GenerationMedia::Tensors),
    })
}

#[cfg(feature = "native-backend")]
async fn prepare_windowed_chat_input(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &RuntimeConfig,
    model: &Arc<nxrt_engine::PreparedModel>,
    url: &str,
    output_budget: usize,
    media_reservation: usize,
) -> Result<PreparedChatInput, InputError> {
    let template = model.chat_template().ok_or_else(|| {
        InputError::invalid_request(
            "windowed CPU image chat requires the original decoder-owned chat template",
        )
    })?;
    let context = PromptContext {
        processor_validation: ProcessorValidation::DriverOwnedBeforeSse,
        reasoning_defaults: Some(&config.reasoning_defaults),
        chat_template: Some(template),
        response_template: handle.response_template.as_ref(),
        tool_protocol: handle.tool_protocol.as_ref(),
        image_placeholder: None,
        generation_defaults: handle.generation_defaults.as_ref(),
        default_reasoning_effort: config.default_reasoning_effort,
    };
    let render = |image| {
        render_prompt_with_messages(request, &context, |message| {
            use crate::types::{ChatMessageContent, ChatMessageContentPart};
            use nxrt_model_io::{TemplateContent, TemplateContentPart};
            let mut rendered = template_message(
                message,
                None,
                context.tool_protocol.map(|protocol| protocol.parsed()),
            )?;
            if let Some(ChatMessageContent::Parts(parts)) = &message.content
                && parts
                    .iter()
                    .any(|part| matches!(part, ChatMessageContentPart::ImageUrl { .. }))
            {
                rendered.content = TemplateContent::Parts(
                    parts
                        .iter()
                        .filter_map(|part| match part {
                            ChatMessageContentPart::Text { text } => {
                                Some(TemplateContentPart::Text { text: text.clone() })
                            }
                            ChatMessageContentPart::ToolReference { name } => {
                                Some(TemplateContentPart::ToolReference { name: name.clone() })
                            }
                            ChatMessageContentPart::ImageUrl { .. } if image => {
                                Some(TemplateContentPart::Image)
                            }
                            ChatMessageContentPart::ImageUrl { .. } => {
                                Some(TemplateContentPart::Text {
                                    text: String::new(),
                                })
                            }
                            ChatMessageContentPart::InputAudio { .. } => None,
                        })
                        .collect(),
                );
            }
            Ok(rendered)
        })
    };
    let invalid =
        |error| InputError::invalid_request(format!("prepare windowed CPU image chat: {error:#}"));
    let prompt = render(true).map_err(invalid)?;
    let control = render(false).map_err(invalid)?;
    let limit = nxrt_engine::multimodal::expansion_token_budget(
        handle.model_max_context,
        media_reservation,
    )
    .map_err(invalid)?;
    let plan = model
        .prepare_windowed_chat_prompt(&prompt, &control, limit)
        .map_err(invalid)?;
    let mut prepared = prepare_generate_request_with_prompt(
        request,
        &handle.tokenizer,
        &context,
        output_budget,
        config.output_buffer_bytes,
        prompt,
        plan.token_ids().to_vec(),
    )
    .map_err(invalid)?;
    crate::lora::apply_request(request, handle, &mut prepared.request.options, false)?;
    let encoded = crate::media_input::fetch_image(
        url,
        std::num::NonZeroUsize::new(crate::media_input::MAX_ENCODED_MEDIA_BYTES)
            .expect("positive encoded media limit"),
    )
    .await
    .map_err(invalid)?;
    let image = plan.bind_image(encoded).map_err(invalid)?;
    prepared.prompt_tokens = image.prompt_rows();
    Ok(PreparedChatInput {
        prepared,
        pipeline_input: Some(nxrt_engine::GenerationMedia::WindowedCpu(Box::new(image))),
    })
}

async fn preprocess_chat_audio(
    input: &InputAudio,
    handle: &ModelHandle,
    max_decoded_bytes: std::num::NonZeroUsize,
) -> Result<MultimodalInput, InputError> {
    let bytes = crate::audio_input::decode_chat_audio(input)
        .map_err(|err| InputError::invalid_request(format!("invalid audio input: {err:#}")))?;
    let spec = handle
        .multimodal
        .as_ref()
        .and_then(|multimodal| multimodal.audio.as_ref())
        .ok_or_else(|| {
            InputError::invalid_request("audio input requires a model with a declared audio input")
        })?;
    let limits = crate::audio_input::decode_limits(handle, max_decoded_bytes)
        .await
        .map_err(|error| {
            InputError::invalid_request(format!("audio memory admission: {error:#}"))
        })?;
    MultimodalInput::from_audio_bytes(spec, &bytes, limits)
        .map_err(|err| InputError::invalid_request(format!("invalid audio input: {err:#}")))
}

async fn preprocess_chat_images(
    image_urls: &[String],
    spec: &nxrt_engine::multimodal::VisionInputSpec,
    prepared: &mut PreparedGenerateRequest,
    model_max_context: Option<usize>,
    max_tokens: usize,
    insertion: Option<usize>,
) -> Result<MultimodalInput, InputError> {
    let max_prompt_tokens =
        nxrt_engine::multimodal::expansion_token_budget(model_max_context, max_tokens)
            .map_err(|err| InputError::invalid_request(format!("{err:#}")))?;
    let images = crate::media_input::fetch_images(image_urls)
        .await
        .map_err(|err| InputError::invalid_request(format!("invalid image input: {err:#}")))?;
    if let Some(contract) = spec.structured_span() {
        let insertion = insertion.ok_or_else(|| {
            InputError::invalid_request(
                "prepared image input lost its verified structured template boundary",
            )
        })?;
        let mut images = images.into_iter();
        let image = images.next().ok_or_else(|| {
            InputError::invalid_request("structured image binding requires one encoded image")
        })?;
        if images.next().is_some() {
            return Err(InputError::invalid_request(
                "structured paired image workflow accepts exactly one image per request",
            ));
        }
        let features = contract.feature_positions_for(&image).map_err(|e| {
            InputError::invalid_request(format!("resolve image feature grid: {e:#}"))
        })?;
        let positions = prepared
            .prompt_tokens
            .checked_add(features)
            .ok_or_else(|| {
                InputError::invalid_request("image-expanded prompt position count overflow")
            })?;
        if positions > max_prompt_tokens {
            return Err(InputError::invalid_request(format!(
                "structured image prompt needs {positions} positions including {features} image features, above its {max_prompt_tokens}-position budget; shorten the text or output budget, or use a smaller image"
            )));
        }
        prepared.prompt_tokens = positions;
        return MultimodalInput::from_structured_image(spec, image, insertion).map_err(|e| {
            InputError::invalid_request(format!("bind structured image span: {e:#}"))
        });
    }
    let GeneratePrompt::TokenIds(mut token_ids) = std::mem::replace(
        &mut prepared.request.prompt,
        GeneratePrompt::TokenIds(Vec::new()),
    ) else {
        return Err(InputError::internal(
            "What: image placeholder expansion received an untokenized prompt. Why: the server preprocessing order was violated. How: tokenize before preprocessing and expansion.",
        ));
    };
    let input = MultimodalInput::from_images(spec, &images, &mut token_ids, max_prompt_tokens)
        .map_err(|err| InputError::invalid_request(format!("invalid image input: {err:#}")))?;
    prepared.prompt_tokens = token_ids.len();
    prepared.request.prompt = GeneratePrompt::TokenIds(token_ids);
    Ok(input)
}

pub fn prepare_audio_generate_request(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &RuntimeConfig,
    output_budget: usize,
) -> Result<PreparedGenerateRequest, InputError> {
    let tokenizer = &handle.tokenizer;
    let mut options = build_generate_options_with_tokenizer(request, tokenizer, output_budget)
        .map_err(|error| {
            InputError::invalid_request(format!("invalid audio generation controls: {error:#}"))
        })?;
    let contract = handle.multimodal.as_ref().and_then(|specs|specs.audio.as_ref())
        .and_then(|audio|audio.transcription()).ok_or_else(||InputError::invalid_request("audio-only generation requires transcription_config.json with a declared decoder prompt; author the package contract"))?;
    let conditioning = request
        .messages
        .iter()
        .filter_map(|message| message.content.as_ref())
        .map(|content| content.text())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>();
    if !conditioning.is_empty()
        && (request.messages.len() != 1 || request.messages[0].role != "user")
    {
        return Err(InputError::invalid_request(
            "audio-only transcription prompting cannot interpret multi-turn text/role history; declare a chat_template for multimodal conversation or use /v1/audio/transcriptions prompt conditioning",
        ));
    }
    let rendered = contract
        .render(
            tokenizer,
            None,
            conditioning.first().map(String::as_str),
            nxrt_engine::transcription::generative::PromptLimits {
                max_input_tokens: config.max_transcription_input_tokens,
                template: nxrt_model_io::TemplateLimits {
                    max_output_bytes: config.max_transcription_prompt_bytes,
                    max_operations: config.max_transcription_template_operations,
                },
                max_text_bytes: config.max_transcription_text_bytes,
            },
        )
        .map_err(|error| {
            InputError::invalid_request(format!("prepare audio decoder prompt: {error:#}"))
        })?;
    crate::reasoning_request::ReasoningRequest::extract(request)
        .map(|controls| {
            controls.with_defaults(
                &config.reasoning_defaults,
                crate::reasoning_request::DefaultsContext::Chat,
            )
        })
        .and_then(|controls| {
            controls.apply(
                &mut options,
                tokenizer,
                nxrt_engine::reasoning::BudgetContext::Chat {
                    template: handle.response_template.as_deref(),
                    prompt: &rendered.text,
                },
            )
        })
        .map_err(|error| {
            InputError::invalid_request(format!("invalid audio reasoning controls: {error:#}"))
        })?;
    if options.reasoning_budget.is_some() {
        validate_request_processors(
            &options,
            tokenizer,
            ProcessorValidation::DriverOwnedBeforeSse,
        )
        .map_err(|error| {
            InputError::invalid_request(format!("invalid audio reasoning protocol: {error:#}"))
        })?;
    }
    if let Some(template) = &handle.response_template {
        options.response_projection = Some(
            nxrt_engine::response_template::ResponseProjection::resolve(
                template.clone(),
                rendered.text.clone(),
                config.output_buffer_bytes,
                Some(tokenizer),
            )
            .map_err(|error| {
                InputError::invalid_request(format!(
                    "prepare audio chat response projection: {error:#}"
                ))
            })?,
        );
    }
    let token_ids = rendered.token_ids;
    let prompt_tokens = token_ids.len();
    Ok(PreparedGenerateRequest {
        response_prefix: Some(rendered.text),
        request: GenerateRequest {
            prompt: GeneratePrompt::TokenIds(token_ids),
            options,
        },
        prompt_tokens,
    })
}

pub fn validate_request(
    request: &ChatCompletionRequest,
    config: &RuntimeConfig,
) -> Result<(), InputError> {
    validate_request_with_prefill(request, config.max_output_tokens, false)
}

pub fn validate_request_with_prefill(
    request: &ChatCompletionRequest,
    max_output_tokens: usize,
    prefill_only: bool,
) -> Result<(), InputError> {
    if request.messages.is_empty() {
        return Err(InputError::invalid_request("messages must not be empty"));
    }
    if let Some((field, requested)) = request.requested_output_budget() {
        if requested == 0 && !prefill_only {
            return Err(InputError::invalid_request(format!(
                "{field} must be greater than zero"
            )));
        }
        if requested > max_output_tokens {
            return Err(InputError::invalid_request(format!(
                "{field} must be less than or equal to the server cap of {max_output_tokens}"
            )));
        }
    }
    validate_sampling_range(request.temperature, "temperature")?;
    for (field, value) in [
        ("dynatemp_range", request.dynatemp_range),
        ("dynatemp_exponent", request.dynatemp_exponent),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(InputError::invalid_request(format!(
                "{field} must be finite and non-negative"
            )));
        }
    }
    if !(request.temperature.unwrap_or(NEUTRAL_SAMPLING) + request.dynatemp_range).is_finite() {
        return Err(InputError::invalid_request(
            "temperature + dynatemp_range must be finite; reduce the requested range",
        ));
    }
    if !request.top_n_sigma.is_finite() {
        return Err(InputError::invalid_request(
            "top_n_sigma must be finite; use a non-positive value to disable it",
        ));
    }
    nxrt_engine::AdaptivePConfig {
        target: request.adaptive_target,
        decay: request.adaptive_decay,
    }
    .validate()
    .map_err(|error| InputError::invalid_request(error.to_string()))?;
    validate_sampling_range(request.top_p, "top_p")?;
    if !request.min_p.is_finite() || !(0.0..=1.0).contains(&request.min_p) {
        return Err(InputError::invalid_request(
            "min_p must be finite and between 0 and 1",
        ));
    }
    if !request.top_a.is_finite() || !(0.0..=1.0).contains(&request.top_a) {
        return Err(InputError::invalid_request(
            "top_a must be finite and between 0 and 1",
        ));
    }
    if !request.typical_p.is_finite() || !(0.0..=1.0).contains(&request.typical_p) {
        return Err(InputError::invalid_request(
            "typ_p must be finite and between 0 and 1",
        ));
    }
    request
        .repetition_penalty()
        .map_err(|error| InputError::invalid_request(error.to_string()))?;
    if !request.frequency_penalty.is_finite() {
        return Err(InputError::invalid_request(
            "frequency_penalty must be finite",
        ));
    }
    if !request.presence_penalty.is_finite() {
        return Err(InputError::invalid_request(
            "presence_penalty must be finite",
        ));
    }
    if !request.dry_multiplier.is_finite() || request.dry_multiplier < 0.0 {
        return Err(InputError::invalid_request(
            "dry_multiplier must be finite and non-negative",
        ));
    }
    if !request.dry_base.is_finite() || request.dry_base < 1.0 {
        return Err(InputError::invalid_request(
            "dry_base must be finite and at least 1",
        ));
    }
    if request.dry_allowed_length == 0 {
        return Err(InputError::invalid_request(
            "dry_allowed_length must be greater than zero",
        ));
    }
    if request.mirostat > 2 {
        return Err(InputError::invalid_request("mirostat must be 0, 1, or 2"));
    }
    if !request.mirostat_tau.is_finite() || request.mirostat_tau <= 0.0 {
        return Err(InputError::invalid_request(
            "mirostat_tau must be finite and greater than zero",
        ));
    }
    if !request.mirostat_eta.is_finite() || request.mirostat_eta <= 0.0 {
        return Err(InputError::invalid_request(
            "mirostat_eta must be finite and greater than zero",
        ));
    }
    if !request.xtc_probability.is_finite() || !(0.0..=1.0).contains(&request.xtc_probability) {
        return Err(InputError::invalid_request(
            "xtc_probability must be finite and between 0 and 1",
        ));
    }
    if !request.xtc_threshold.is_finite() || !(0.0..=1.0).contains(&request.xtc_threshold) {
        return Err(InputError::invalid_request(
            "xtc_threshold must be finite and between 0 and 1",
        ));
    }
    if request
        .top_logprobs
        .is_some_and(|count| count > MAX_CHAT_TOP_LOGPROBS)
    {
        return Err(InputError::invalid_request(format!(
            "top_logprobs must be between 0 and {MAX_CHAT_TOP_LOGPROBS}"
        )));
    }
    if request.top_logprobs.is_some() && !request.logprobs {
        return Err(InputError::invalid_request(
            "top_logprobs requires logprobs to be true",
        ));
    }
    validate_tool_choice(request)?;
    Ok(())
}

/// The response budget this request may actually decode with, once the final
/// prompt length is known.
///
/// A caller that named a budget is told when it does not fit, because quietly
/// returning less than it asked for answers a question it did not ask. A caller
/// that named none asked for whatever fits, so its budget shrinks to the
/// context the prompt left behind rather than turning into a rejection — the
/// server's cap is a ceiling on generosity, not a reservation the caller made.
pub fn admit_output_budget(
    request: &ChatCompletionRequest,
    prompt_tokens: usize,
    budget: usize,
    model_max_context: Option<usize>,
) -> Result<usize, InputError> {
    if request.requested_output_budget().is_some() {
        enforce_context_cap(prompt_tokens, budget, model_max_context)?;
        return Ok(budget);
    }
    let Some(model_max_context) = model_max_context else {
        return Ok(budget);
    };
    let remaining = model_max_context
        .checked_sub(prompt_tokens)
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| {
            InputError::invalid_request(format!(
                "What: request admission exceeded the model context limit. \
                 Why: final prefill length ({prompt_tokens}) after placeholder expansion leaves no room to decode within {model_max_context}. \
                 How: shorten the prompt or reduce the image count/expansion size."
            ))
        })?;
    Ok(budget.min(remaining))
}

/// Tokens the caller explicitly reserved for its response, which is what image
/// placeholder expansion must leave free. An unnamed budget reserves nothing,
/// because it yields to whatever the prompt turns out to need.
pub fn reserved_output_tokens(request: &ChatCompletionRequest, cap: usize) -> usize {
    request
        .requested_output_budget()
        .map_or(0, |_| request.output_budget(cap))
}

pub fn enforce_context_cap(
    prompt_tokens: usize,
    max_tokens: usize,
    model_max_context: Option<usize>,
) -> Result<(), InputError> {
    let Some(model_max_context) = model_max_context else {
        return Ok(());
    };
    let total = prompt_tokens
        .checked_add(max_tokens)
        .ok_or_else(|| {
            InputError::invalid_request(
                "What: request admission length overflowed. Why: final prefill length plus max_tokens does not fit usize. How: reduce the prompt, image expansion size, or max_tokens.",
            )
        })?;
    if total > model_max_context {
        return Err(InputError::invalid_request(format!(
            "What: request admission exceeded the model context limit. \
             Why: final prefill length ({prompt_tokens}) after placeholder expansion plus max_tokens ({max_tokens}) is {total}, above {model_max_context}. \
             How: reduce the prompt, image count/expansion size, or max_tokens."
        )));
    }
    Ok(())
}

pub fn validate_tool_choice(request: &ChatCompletionRequest) -> Result<(), InputError> {
    let Some(tool_choice) = &request.tool_choice else {
        return Ok(());
    };
    match tool_choice {
        ToolChoice::Mode(ToolChoiceMode::Required) => {
            if !request
                .tools
                .as_ref()
                .is_some_and(|tools| tools.iter().any(|tool| tool.kind == "function"))
            {
                return Err(InputError::invalid_request(
                    "tool_choice required requires at least one function tool",
                ));
            }
        }
        ToolChoice::Specific(choice) => {
            if choice.kind != "function" {
                return Err(InputError::invalid_request(
                    "specific tool_choice type must be function",
                ));
            }
            if !request.tools.as_ref().is_some_and(|tools| {
                tools.iter().any(|tool| {
                    tool.kind == "function" && tool.function.name == choice.function.name
                })
            }) {
                return Err(InputError::invalid_request(format!(
                    "tool_choice function '{}' was not provided in tools",
                    choice.function.name
                )));
            }
        }
        ToolChoice::Mode(ToolChoiceMode::Auto | ToolChoiceMode::None) => {}
    }
    Ok(())
}

/// Builds a generation request without a server in hand, so an unspecified
/// output budget falls back to the default cap a server would have applied.
pub fn build_generate_request(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
) -> anyhow::Result<GenerateRequest> {
    request.validate_plain_continuation()?;
    Ok(GenerateRequest {
        prompt: GeneratePrompt::Text(build_prompt(request)?),
        options: build_generate_options_with_tokenizer(
            request,
            tokenizer,
            request.output_budget(DEFAULT_MAX_OUTPUT_TOKENS),
        )?,
    })
}

/// Build options for one already-resolved package protocol.
///
/// Callers that do not have package admission state must use
/// [`build_generate_request`], which intentionally never guesses a protocol.
pub fn build_generate_request_with_protocol(
    request: &ChatCompletionRequest,
    protocol: &ToolProtocol,
    tokenizer: &Tokenizer,
) -> anyhow::Result<GenerateRequest> {
    request.validate_plain_continuation()?;
    let mut options = build_generate_options_with_tokenizer(
        request,
        tokenizer,
        request.output_budget(DEFAULT_MAX_OUTPUT_TOKENS),
    )?;
    apply_tool_output_constraint(&mut options, protocol, request)?;
    let rendered = protocol.render(request)?;
    Ok(GenerateRequest {
        prompt: GeneratePrompt::Text(build_prompt_with_tool_prefix(
            request,
            &rendered.fallback_prefix,
            None,
            Some(protocol.parsed()),
        )?),
        options,
    })
}

/// The text spelling of this model's image placeholder, if it declares one.
///
/// Decoded from the declared token id rather than hardcoded, so the prompt
/// carries whatever token this package actually uses. It re-tokenizes to the
/// same id because a placeholder is always a distinct vocabulary entry.
pub fn image_placeholder_text(handle: &ModelHandle) -> Option<String> {
    let token = handle
        .multimodal
        .as_ref()
        .and_then(|multimodal| multimodal.vision.as_ref())
        .and_then(|vision| vision.placeholder_token_id())?;
    handle.tokenizer.decode_with_special_tokens(&[token]).ok()
}

/// The placeholder to render at each image part's position, or `None` when the
/// request positions its images some other way.
///
/// A caller who writes the placeholder into the text has already said where the
/// images go; rendering another one per image part would double the count and
/// the request would be rejected. So a hand-written placeholder wins, and
/// automatic positioning applies only when the text contains none.
pub fn positional_image_placeholder(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
) -> Option<String> {
    let placeholder = image_placeholder_text(handle)?;
    let already_positioned = request.messages.iter().any(|message| {
        message
            .content
            .as_ref()
            .is_some_and(|content| content.text().contains(&placeholder))
    });
    (!already_positioned).then_some(placeholder)
}

/// What the loaded model and the server's configuration contribute to a prompt,
/// as opposed to what the request itself carries.
///
/// These travel together to every prompt that is built, and a request that
/// dropped one of them would render against the wrong defaults rather than
/// fail, so they are passed as one value instead of four positional arguments.
/// A real driver acknowledges admission only after owned compilation/reservation.
/// Pure request builders retain eager standalone validation and never forge this policy.
#[derive(Clone, Copy)]
pub enum ProcessorValidation {
    Standalone,
    DriverOwnedBeforeSse,
}
pub fn validate_request_processors(
    options: &nxrt_engine::GenerateOptions,
    tokenizer: &Tokenizer,
    policy: ProcessorValidation,
) -> anyhow::Result<()> {
    match (policy, options.processor_admission_requirement(tokenizer)?) {
        (
            ProcessorValidation::DriverOwnedBeforeSse,
            nxrt_engine::ProcessorAdmissionRequirement::DriverOwnedProcessors,
        ) => Ok(()),
        _ => options.validate_processors(tokenizer),
    }
}

#[derive(Clone, Copy)]
pub struct PromptContext<'a> {
    pub processor_validation: ProcessorValidation,
    pub reasoning_defaults: Option<&'a crate::ReasoningDefaults>,
    pub chat_template: Option<&'a ChatTemplate>,
    pub response_template: Option<&'a Arc<response_template::ResponseTemplate>>,
    pub tool_protocol: Option<&'a ToolProtocol>,
    pub image_placeholder: Option<&'a str>,
    pub generation_defaults: Option<&'a GenerationDefaults>,
    /// Applied when the request omits `reasoning_effort`.
    pub default_reasoning_effort: Option<ReasoningEffort>,
}

pub fn prepare_generate_request(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
    session: bool,
    context: &PromptContext<'_>,
    output_budget: usize,
    response_buffer_bytes: usize,
) -> anyhow::Result<PreparedGenerateRequest> {
    anyhow::ensure!(
        !session || !request.continue_final_message.is_enabled(),
        "continue_final_message cannot append a replayed assistant prefix to a persistent inference session; omit the session header and send the full conversation"
    );
    let channel_xml = context
        .tool_protocol
        .is_some_and(|protocol| protocol.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1);
    let prompt = if session && !request.has_tool_context() && !channel_xml {
        build_session_prompt(&request.messages, context.image_placeholder)?
    } else {
        render_prompt(request, context)?
    };
    let token_ids = tokenizer
        .encode_with_options(
            &prompt,
            nxrt_model_io::TokenizationOptions {
                add_special: context.chat_template.is_none(),
                parse_special: true,
            },
        )
        .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))?;
    prepare_generate_request_with_prompt(
        request,
        tokenizer,
        context,
        output_budget,
        response_buffer_bytes,
        prompt,
        token_ids,
    )
}

pub fn prepare_generate_request_with_prompt(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
    context: &PromptContext<'_>,
    output_budget: usize,
    response_buffer_bytes: usize,
    prompt: String,
    token_ids: Vec<u32>,
) -> anyhow::Result<PreparedGenerateRequest> {
    let channel_xml = context
        .tool_protocol
        .is_some_and(|protocol| protocol.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1);
    let prompt_tokens = token_ids.len();
    let mut options = build_generate_options_with_tokenizer(request, tokenizer, output_budget)?;
    options.max_constraint_bytes = response_buffer_bytes;
    // Honor the model's declared sampling regime (e.g. a reasoning model that
    // ships do_sample=true); explicit request fields still win.
    options.resolve_sampling_defaults(
        context.generation_defaults,
        &chat_sampling_overrides(request),
    );
    if let Some(protocol) = context.tool_protocol {
        apply_tool_output_constraint(&mut options, protocol, request)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    if let Some(template) = context.response_template {
        if let Some(
            GenerateConstraint::Json { prefix }
            | GenerateConstraint::JsonSchema { prefix, .. }
            | GenerateConstraint::Regex { prefix, .. }
            | GenerateConstraint::Lark { prefix, .. }
            | GenerateConstraint::LarkCatalog { prefix, .. },
        ) = options.constraint.as_mut()
        {
            prefix.clear();
        }
        options.response_projection =
            Some(nxrt_engine::response_template::ResponseProjection::resolve(
                template.clone(),
                prompt.clone(),
                response_buffer_bytes,
                Some(tokenizer),
            )?);
    }
    if channel_xml {
        anyhow::ensure!(
            context.chat_template.is_some(),
            "channel-xml@v1 requires a declared chat template that renders its real assistant channel prefill; supply chat_template.jinja"
        );
        let policy = tool_protocol::request_policy(request, context.tool_protocol)?;
        let structured_final = request.response_schema().is_some();
        let framing = nxrt_metadata::tool_protocol::channel_xml::ChannelXmlOptions {
            input: nxrt_metadata::tool_protocol::channel_xml::ChannelXmlInput::SeededPrefill,
            max_bytes: response_buffer_bytes,
            extract_reasoning: request
                .extensions
                .get("reasoning_format")
                .and_then(serde_json::Value::as_str)
                != Some("none"),
            include_prefill_output: !request.continue_final_message.is_enabled(),
            structured_final,
            allow_tools: !structured_final && policy.observes_output(),
            require_calls: !structured_final
                && matches!(
                    policy.requirement(),
                    nxrt_engine::ToolCallPolicy::Required
                        | nxrt_engine::ToolCallPolicy::Specific { .. }
                ),
            max_calls: policy.maximum_calls(),
            specific_tool: match policy.requirement() {
                nxrt_engine::ToolCallPolicy::Specific { function } => Some(function.clone()),
                _ => None,
            },
        };
        options.response_projection = Some(
            nxrt_engine::response_template::ResponseProjection::channel_xml(
                prompt.clone(),
                framing,
                Some(tokenizer),
            )?
            .with_prefix_output(if request.continue_final_message.is_enabled() {
                response_template::PrefixOutput::Exclude
            } else {
                response_template::PrefixOutput::Include
            }),
        );
    }
    anyhow::ensure!(
        request.continuation_mode() != crate::types::ChatContinuation::Reasoning
            || options.constraint.is_none()
            || options.response_projection.is_some(),
        "reasoning continuation with constrained output requires declared response framing; provide a compatible response_template"
    );
    // Audio without a chat template is replaced by its declared transcription
    // prompt later. Other requests already have their final rendered prompt.
    if request.input_audio().is_empty() || context.chat_template.is_some() {
        let controls = crate::reasoning_request::ReasoningRequest::extract(request)?;
        let controls = match context.reasoning_defaults {
            Some(defaults) => {
                controls.with_defaults(defaults, crate::reasoning_request::DefaultsContext::Chat)
            }
            None => controls,
        };
        controls.apply(
            &mut options,
            tokenizer,
            nxrt_engine::reasoning::BudgetContext::Chat {
                template: context.response_template.map(std::sync::Arc::as_ref),
                prompt: &prompt,
            },
        )?;
    }
    if options.constraint.is_some() || options.reasoning_budget.is_some() {
        validate_request_processors(&options,tokenizer,context.processor_validation)
            .context("resolve requested output constraint against the model tokenizer and declared response template")?;
    }
    Ok(PreparedGenerateRequest {
        response_prefix: Some(prompt),
        request: GenerateRequest {
            prompt: GeneratePrompt::TokenIds(token_ids),
            options,
        },
        prompt_tokens,
    })
}

pub fn requests_stochastic_sampling(request: &ChatCompletionRequest) -> bool {
    request.temperature.is_some()
        || request.samplers.is_some()
        || request.top_n_sigma > 0.0
        || request.dynatemp_range > 0.0
        || request.seed.is_some()
        || request.top_k.is_some_and(|top_k| top_k > 0)
        || request.min_p > 0.0
        || request.top_a > 0.0
        || request.typical_p < 1.0
        || request.mirostat > 0
        || request.xtc_probability > 0.0
}

pub fn build_generate_options(
    request: &ChatCompletionRequest,
    output_budget: usize,
) -> anyhow::Result<GenerateOptions> {
    // Chat historically used greedy decoding even with its default temperature
    // and top-p fields. Preserve that default while treating the newly exposed
    // stochastic controls as an explicit request to sample.
    let stochastic_sampling_requested = requests_stochastic_sampling(request);
    let mut options = GenerateOptions {
        // OpenAI routes report the original model distribution, matching
        // llama.cpp's default post_sampling_probs=false. Native completion
        // explicitly overrides this shared mapping from its own post flag.
        logprob_source: nxrt_engine::LogprobSource::Model,
        max_prediction_time: request.prediction_time_limit,
        minimum_indent: request.minimum_indent,
        max_new_tokens: output_budget,
        speculative_mode: request
            .speculative
            .as_ref()
            .map(|spec| parse_speculative_mode(&spec.kind, spec.draft_max, spec.ngram_n))
            .transpose()?,
        temperature: request.temperature.unwrap_or(NEUTRAL_SAMPLING),
        sampler_order: request.samplers.clone(),
        top_n_sigma: request.top_n_sigma,
        adaptive_p: nxrt_engine::AdaptivePConfig {
            target: request.adaptive_target,
            decay: request.adaptive_decay,
        },
        dynamic_temperature: (request.dynatemp_range > 0.0).then_some(
            nxrt_engine::DynamicTemperatureConfig {
                range: request.dynatemp_range,
                exponent: request.dynatemp_exponent,
            },
        ),
        top_p: request.top_p.unwrap_or(NEUTRAL_SAMPLING),
        top_k: request.top_k.unwrap_or(0),
        min_p: request.min_p,
        top_a: request.top_a,
        typical_p: request.typical_p,
        repetition_penalty: request.repetition_penalty()?,
        penalty_window: usize::try_from(request.repeat_last_n).ok(),
        frequency_penalty: request.frequency_penalty,
        presence_penalty: request.presence_penalty,
        greedy: !stochastic_sampling_requested,
        seed: request.seed,
        cold_start: request
            .extensions
            .get("cache_prompt")
            .and_then(serde_json::Value::as_bool)
            == Some(false),
        stop_on_eos: request
            .extensions
            .get("ignore_eos")
            .and_then(serde_json::Value::as_bool)
            != Some(true),
        dry: (request.dry_multiplier > 0.0).then(|| DryConfig {
            multiplier: request.dry_multiplier,
            base: request.dry_base,
            allowed_length: request.dry_allowed_length,
            sequence_breakers: Vec::new(),
            window: request
                .extensions
                .get("dry_penalty_last_n")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok()),
        }),
        mirostat: match request.mirostat {
            1 => Some(MirostatConfig {
                tau: request.mirostat_tau,
                eta: request.mirostat_eta,
                version: MirostatVersion::V1,
            }),
            2 => Some(MirostatConfig {
                tau: request.mirostat_tau,
                eta: request.mirostat_eta,
                version: MirostatVersion::V2,
            }),
            _ => None,
        },
        xtc: (request.xtc_probability > 0.0).then_some(XtcConfig {
            probability: request.xtc_probability,
            threshold: request.xtc_threshold,
        }),
        top_logprobs: request
            .logprobs
            .then_some(request.top_logprobs.unwrap_or(0)),
        ..GenerateOptions::default()
    };
    if let Some(stop) = request.stop.clone() {
        options.stop_sequences = stop.into_sequences();
    }
    if let Some(constraint) = response_format_constraint(request) {
        options.constraint = Some(constraint);
    }
    if let Some(grammar) = request
        .grammar
        .as_ref()
        .filter(|grammar| !grammar.is_empty())
    {
        options.constraint = Some(if grammar.starts_with("%llguidance") {
            GenerateConstraint::RawLark {
                grammar: grammar.clone(),
            }
        } else {
            GenerateConstraint::Gbnf {
                activation: None,
                grammar: grammar.clone(),
            }
        });
    }
    Ok(options)
}

pub fn apply_tool_output_constraint(
    options: &mut GenerateOptions,
    protocol: &ToolProtocol,
    request: &ChatCompletionRequest,
) -> Result<(), tool_protocol::ToolProtocolError> {
    match protocol.output_constraint(request)? {
        ToolOutputConstraint::Unchanged => {}
        ToolOutputConstraint::Set(constraint) => options.constraint = constraint,
    }
    Ok(())
}

/// The caller's *explicit* sampling selections for a chat completion, feeding
/// [`GenerateOptions::resolve_sampling_defaults`].
///
/// Mirrors [`build_generate_options`]'s greedy heuristic as the *explicit* half
/// of the precedence contract: `temperature: 0` forces greedy, any exposed
/// stochastic control (seed, top_k, min_p, top_a, typical_p, mirostat, xtc) is
/// an explicit request to sample, and a request that carries none of these
/// defers the greedy decision (`None`) to the model's declared `do_sample`.
///
/// Optional wire fields retain presence. Omission inherits model/preset
/// defaults; an explicitly supplied zero/default remains authoritative.
pub fn chat_sampling_overrides(request: &ChatCompletionRequest) -> SamplingOverrides {
    let requests_sampling = requests_stochastic_sampling(request);
    let greedy = if requests_sampling { Some(false) } else { None };
    SamplingOverrides {
        greedy,
        // An absent field is a caller with no opinion, not a caller choosing
        // the schema's documented default, so a package that declares its own
        // temperature or top-p keeps it. An agent client typically sends
        // neither; overriding both with 1.0 widened every such model to its
        // full distribution, which is how a long agent turn degenerates.
        temperature: request.temperature,
        top_p: request.top_p,
        // Presence is distinct from the disabled sentinel: an explicit zero
        // must clear a preset's positive top-k while omission inherits it.
        top_k: request.top_k,
    }
}

/// Neutral value for a sampling control the caller left unset, used only where
/// options are built without resolving them against the package's declaration.
pub const NEUTRAL_SAMPLING: f32 = 1.0;

/// Reject a sampling control the caller actually sent; an absent one is the
/// package's business rather than a value to judge.
fn validate_sampling_range(value: Option<f32>, field: &str) -> Result<(), InputError> {
    match value {
        Some(value) if !value.is_finite() || value < 0.0 => Err(InputError::invalid_request(
            format!("{field} must be finite and non-negative"),
        )),
        _ => Ok(()),
    }
}

pub fn response_format_constraint(request: &ChatCompletionRequest) -> Option<GenerateConstraint> {
    let schema = request.response_schema()?;
    Some(GenerateConstraint::JsonSchema {
        schema: schema.resolved_value().to_string(),
        prefix: if request.continue_final_message.is_enabled() {
            request
                .messages
                .last()
                .and_then(|message| message.content.as_ref())
                .map(|content| content.text())
                .unwrap_or_default()
        } else {
            String::new()
        },
    })
}

pub fn build_generate_options_with_tokenizer(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
    output_budget: usize,
) -> anyhow::Result<GenerateOptions> {
    request.validate_grammar()?;
    let mut options = build_generate_options(request, output_budget)?;
    if let Some(biases) = request.extensions.get("logit_bias") {
        use nxrt_engine::logits::LogitBias;
        let pairs: Vec<(serde_json::Value, serde_json::Value)> = match biases {
            serde_json::Value::Object(object) => object.iter().map(|(key,value)| (serde_json::json!(key),value.clone())).collect(),
            serde_json::Value::Array(items) => items.iter().enumerate().map(|(index,item)| {
                let pair = item.as_array().filter(|pair| pair.len()==2).ok_or_else(|| anyhow::anyhow!("logit_bias[{index}] must be [token_id or text, finite bias or false]"))?;
                Ok((pair[0].clone(),pair[1].clone()))
            }).collect::<anyhow::Result<_>>()?,
            _ => anyhow::bail!("logit_bias must be a token-id object or array of [token,bias] pairs"),
        };
        for (token, value) in pairs {
            let bias = if value == false {
                LogitBias::Ban
            } else {
                let value = value.as_f64().ok_or_else(|| {
                    anyhow::anyhow!("logit_bias for {token} must be a finite number or false")
                })?;
                anyhow::ensure!(
                    value.is_finite() && (value as f32).is_finite(),
                    "logit_bias for {token} exceeds the finite float range"
                );
                LogitBias::Add(value as f32)
            };
            let ids = if let Some(id) = token.as_u64().and_then(|id| u32::try_from(id).ok()) {
                vec![id]
            } else if let Some(text) = token.as_str() {
                if biases.is_object()
                    && !text.is_empty()
                    && text.bytes().all(|byte| byte.is_ascii_digit())
                {
                    vec![text.parse::<u32>().map_err(|_| {
                        anyhow::anyhow!(
                            "logit_bias token id '{text}' exceeds the unsigned 32-bit token range"
                        )
                    })?]
                } else {
                    tokenizer
                        .inner()
                        .encode(text, false)
                        .map_err(|err| {
                            anyhow::anyhow!(
                                "logit_bias text {text:?} could not be tokenized: {err}"
                            )
                        })?
                        .get_ids()
                        .to_vec()
                }
            } else {
                anyhow::bail!("logit_bias token {token} must be an unsigned token id or text");
            };
            anyhow::ensure!(
                !ids.is_empty(),
                "logit_bias token {token} encodes to no tokens; provide nonempty text"
            );
            for id in ids {
                anyhow::ensure!(
                    options.logit_bias.insert(id, bias).is_none(),
                    "logit_bias defines token id {id} more than once; combine its biases into one entry"
                );
            }
        }
    }
    for spelling in &request.preserved_tokens {
        let ids = tokenizer
            .encode_with_options(
                spelling,
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .with_context(|| {
                format!("preserved_tokens spelling {spelling:?} could not be tokenized")
            })?;
        if let [id] = ids.as_slice() {
            options.preserved_tokens.insert(*id);
        }
    }
    if let Some(activation) = request.grammar_activation()? {
        if request.grammar_lazy
            && let Some(GenerateConstraint::JsonSchema { schema, .. }) = &options.constraint
        {
            options.constraint = Some(GenerateConstraint::LazyJsonSchema {
                schema: schema.clone(),
                activation: activation.clone(),
            });
        }
        if matches!(
            options.constraint,
            Some(GenerateConstraint::Gbnf { .. } | GenerateConstraint::LazyJsonSchema { .. })
        ) {
            activation.validate_with_tokenizer(
                tokenizer,
                options.max_constraint_bytes,
                &options.effective_preserved_tokens(),
            )?;
            if request.grammar_lazy
                && let Some(GenerateConstraint::Gbnf {
                    activation: selected,
                    ..
                }) = &mut options.constraint
            {
                *selected = Some(activation);
            }
        } else {
            // The pinned raw-Lark sampler bypasses lazy token/pattern effects,
            // while common word-trigger resolution still checks preservation.
            activation
                .validate_words_with_tokenizer(tokenizer, &options.effective_preserved_tokens())?;
        }
    }
    options.validate_preserved_tokens(tokenizer)?;
    options.validate_logit_bias(tokenizer)?;
    if let Some(dry) = &mut options.dry {
        for (index, breaker) in request.dry_sequence_breakers.iter().enumerate() {
            let ids = tokenizer
                .inner()
                .encode(breaker.as_str(), false)
                .map_err(|err| {
                    anyhow::anyhow!("dry_sequence_breakers[{index}] could not be tokenized: {err}")
                })?;
            anyhow::ensure!(
                !ids.is_empty(),
                "dry_sequence_breakers[{index}] encodes to no tokens; use a nonempty breaker"
            );
            dry.sequence_breakers.push(ids.get_ids().to_vec());
        }
    }
    Ok(options)
}

pub fn build_session_prompt(
    messages: &[ChatMessage],
    image_placeholder: Option<&str>,
) -> anyhow::Result<String> {
    messages
        .last()
        .and_then(|message| message.content.as_ref())
        .map(|content| content.render(image_placeholder))
        .transpose()
        .map(|content| content.unwrap_or_default())
}

/// Translate one OpenAI chat message into the value a chat template renders.
///
/// Tool identity travels with the message because a tool-calling template names
/// each result from the `name`, or resolves it from the `tool_call_id` against
/// the assistant call it answers; dropping either renders an unnamed result.
pub fn template_message(
    message: &ChatMessage,
    image_placeholder: Option<&str>,
    protocol: Option<nxrt_metadata::ToolProtocol>,
) -> anyhow::Result<TemplateChatMessage> {
    let mut template_message = TemplateChatMessage::new(message.role.as_str(), "")
        .with_tool_result(message.name.clone(), message.tool_call_id.clone());
    if let Some(content) = &message.content {
        template_message.content = content.template_content(image_placeholder)?;
    }
    template_message.reasoning_content = message.reasoning_content.clone();
    if let Some(tool_calls) = &message.tool_calls {
        let calls = if matches!(
            protocol,
            Some(
                nxrt_metadata::ToolProtocol::FunctionKeyJsonV1
                    | nxrt_metadata::ToolProtocol::DeepSeekToolCallsV1
            )
        ) {
            // These authored dialects accept JSON text directly for
            // `function.arguments`; generic HF templates retain object views.
            serde_json::to_value(tool_calls)?
        } else {
            template_tool_calls(tool_calls)?
        };
        template_message = template_message.with_tool_calls(calls);
    }
    Ok(template_message)
}

/// Assistant tool calls in the shape Hugging Face chat templates expect.
///
/// OpenAI carries `function.arguments` as a JSON *string*, while chat templates
/// index it as a mapping (`args.items()`), and the jinja sandbox cannot parse a
/// string back into one. So decode the arguments here, where the wire format is
/// known, and leave anything that is not a JSON object as the original string
/// rather than guessing at a shape the caller did not send.
pub fn template_tool_calls(
    tool_calls: &[ChatMessageToolCall],
) -> anyhow::Result<serde_json::Value> {
    let mut value = serde_json::to_value(tool_calls)?;
    for call in value.as_array_mut().into_iter().flatten() {
        let Some(arguments) = call
            .pointer("/function/arguments")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        let Ok(decoded @ serde_json::Value::Object(_)) =
            serde_json::from_str::<serde_json::Value>(arguments)
        else {
            continue;
        };
        if let Some(slot) = call.pointer_mut("/function/arguments") {
            *slot = decoded;
        }
    }
    Ok(value)
}

pub fn render_model_prompt(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    default_reasoning_effort: Option<ReasoningEffort>,
) -> anyhow::Result<String> {
    let placeholder = positional_image_placeholder(request, handle);
    render_prompt(
        request,
        &PromptContext {
            processor_validation: ProcessorValidation::Standalone,
            reasoning_defaults: None,
            chat_template: handle.chat_template.as_deref(),
            response_template: handle.response_template.as_ref(),
            tool_protocol: handle.tool_protocol.as_ref(),
            image_placeholder: placeholder.as_deref(),
            generation_defaults: handle.generation_defaults.as_ref(),
            default_reasoning_effort,
        },
    )
}

pub fn render_prompt(
    request: &ChatCompletionRequest,
    context: &PromptContext<'_>,
) -> anyhow::Result<String> {
    render_prompt_with_messages(request, context, |message| {
        template_message(
            message,
            context.image_placeholder,
            context.tool_protocol.map(|protocol| protocol.parsed()),
        )
    })
}

pub fn render_prompt_with_messages(
    request: &ChatCompletionRequest,
    context: &PromptContext<'_>,
    message_for_template: impl FnMut(&ChatMessage) -> anyhow::Result<TemplateChatMessage>,
) -> anyhow::Result<String> {
    request.validate_continuation()?;
    let continuation = request.continuation_mode();
    ChatTemplate::validate_kwargs(&request.chat_template_kwargs)?;
    if continuation == crate::types::ChatContinuation::Reasoning {
        anyhow::ensure!(
            context.chat_template.is_some() && context.response_template.is_some(),
            "reasoning continuation requires a declared response_template and a chat template preserving reasoning_content; provide those model assets before resuming reasoning"
        );
    }
    if let Some(chat_template) = context.chat_template {
        let messages = request
            .messages
            .iter()
            .map(message_for_template)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let rendered_tools = context
            .tool_protocol
            .map(|protocol| protocol.render(request))
            .transpose()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let render = |messages: &[TemplateChatMessage]| {
            chat_template
                .render_with_protocol_kwargs(
                    messages,
                    rendered_tools
                        .as_ref()
                        .and_then(|rendered| rendered.tools_json.as_deref()),
                    request.effective_add_generation_prompt(),
                    request
                        .reasoning_effort
                        .or(context.default_reasoning_effort)
                        .map(ReasoningEffort::as_str),
                    &request.chat_template_kwargs,
                    context.tool_protocol.map(|protocol| protocol.parsed()),
                )
                .map_err(|err| anyhow::anyhow!("chat template render failed: {err}"))
        };
        let rendered = render(&messages)?;
        if !request.continue_final_message.is_enabled() {
            return Ok(rendered);
        }
        let selected_field = if continuation == crate::types::ChatContinuation::Reasoning {
            "reasoning_content"
        } else {
            "content"
        };
        // Prove which occurrence belongs to the final message. Searching just
        // for its text could accidentally select an earlier identical quote
        // when a template drops the final assistant turn.
        let mut probe = messages;
        static NEXT_BOUNDARY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let marker = format!(
            "NXRT_CONTINUATION_BOUNDARY_{}",
            NEXT_BOUNDARY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        anyhow::ensure!(
            !rendered.contains(&marker),
            "continuation template probe collides with literal prompt content; retry the request"
        );
        let final_message = probe
            .last_mut()
            .context("continue_final_message requires a final assistant message")?;
        if continuation == crate::types::ChatContinuation::Reasoning {
            final_message.reasoning_content = Some(marker.clone());
        } else {
            final_message.content = nxrt_model_io::TemplateContent::Text(marker.clone());
        }
        let probe = render(&probe)?;
        anyhow::ensure!(
            probe.matches(&marker).count() == 1,
            "continue_final_message requires a chat template that preserves the selected final assistant field exactly once (field {selected_field:?}); repair the template rather than dropping or duplicating that field"
        );
        let boundary = probe
            .find(&marker)
            .context("continuation template boundary disappeared")?;
        let prefix = &probe[..boundary];
        anyhow::ensure!(
            rendered.starts_with(prefix),
            "continue_final_message cannot prove the final assistant boundary because template framing changes with its content; use a template with stable assistant framing"
        );
        let prompt =
            continue_rendered_prompt(request, rendered, context.image_placeholder, boundary)?;
        if let Some(spec) = context.response_template {
            response_template::ResponseParser::new(
                None,
                spec.clone(),
                &prompt,
                response_template::PrefixOutput::Exclude,
                prompt.len().max(1),
            )?
            .require_open_text_channel(selected_field)?;
        }
        return Ok(prompt);
    }
    request.validate_plain_continuation()?;
    let prefix = context
        .tool_protocol
        .map(|protocol| protocol.render(request))
        .transpose()
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .map_or_else(String::new, |rendered| rendered.fallback_prefix);
    build_prompt_with_tool_prefix(
        request,
        &prefix,
        context.image_placeholder,
        context.tool_protocol.map(|p| p.parsed()),
    )
}

/// Remove the template's closing framing after the last assistant content.
/// Never guess an EOS spelling: the actual rendered content must be preserved.
fn continue_rendered_prompt(
    request: &ChatCompletionRequest,
    mut prompt: String,
    image_placeholder: Option<&str>,
    boundary: usize,
) -> anyhow::Result<String> {
    if request.continue_final_message.is_enabled() {
        let last = request
            .messages
            .last()
            .context("continue_final_message requires a final assistant message")?;
        let content = if request.continuation_mode() == crate::types::ChatContinuation::Reasoning {
            last.reasoning_content
                .clone()
                .context("continue_final_message requires final assistant reasoning_content")?
        } else {
            last.content
                .as_ref()
                .context("continue_final_message requires final assistant content")?
                .render(image_placeholder)?
        };
        // Validate the proven boundary against either literal or HF-trimmed
        // content, then restore the original prefix bytes for continuation.
        anyhow::ensure!(
            !content.trim().is_empty(),
            "continue_final_message requires a nonempty selected assistant field"
        );
        anyhow::ensure!(
            prompt[boundary..].starts_with(&content)
                || prompt[boundary..].starts_with(content.trim()),
            "continue_final_message requires the final assistant text to be preserved by the chat template; remove content-transforming filters or use a preserving template"
        );
        prompt.truncate(boundary);
        prompt.push_str(&content);
    }
    Ok(prompt)
}

/// Build the Phase 2 chat prompt with a simple role-tagged template:
/// `<|role|>\n{content}\n` for every message, followed by `<|assistant|>\n`.
/// Model-specific templates will replace this once tokenizer chat templates are wired.
pub fn build_prompt(request: &ChatCompletionRequest) -> anyhow::Result<String> {
    build_prompt_with_tool_prefix(request, "", None, None)
}

pub fn build_prompt_with_tool_prefix(
    request: &ChatCompletionRequest,
    tool_prefix: &str,
    image_placeholder: Option<&str>,
    protocol: Option<nxrt_metadata::ToolProtocol>,
) -> anyhow::Result<String> {
    let mut prompt = String::new();
    prompt.push_str(tool_prefix);
    for (index, message) in request.messages.iter().enumerate() {
        prompt.push_str("<|");
        prompt.push_str(message.role.trim());
        prompt.push_str("|>\n");
        if let Some(tool_call_id) = &message.tool_call_id {
            prompt.push_str("tool_call_id: ");
            prompt.push_str(tool_call_id);
            prompt.push('\n');
        }
        if let Some(content) = &message.content {
            prompt.push_str(&content.render(image_placeholder)?);
        }
        if let Some(tool_calls) = &message.tool_calls {
            if message.content.is_some() {
                prompt.push('\n');
            }
            if protocol == Some(nxrt_metadata::ToolProtocol::FunctionKeyJsonV1) {
                let calls = tool_calls
                    .iter()
                    .map(|call| nxrt_metadata::ToolCall {
                        id: call.id.clone(),
                        name: call.function.name.clone(),
                        arguments: call.function.arguments.clone(),
                    })
                    .collect::<Vec<_>>();
                prompt.push_str(&nxrt_metadata::tool_protocol::encode_function_key_calls(
                    &calls,
                )?);
            } else {
                prompt.push_str(
                    &serde_json::to_string(tool_calls).unwrap_or_else(|_| "[]".to_string()),
                );
            }
        }
        if !request.continue_final_message.is_enabled() || index + 1 != request.messages.len() {
            prompt.push('\n');
        }
    }
    if request.effective_add_generation_prompt() {
        prompt.push_str("<|assistant|>\n");
    }
    Ok(prompt)
}

fn fresh_media_boundary() -> anyhow::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e|anyhow::anyhow!("cannot obtain unpredictable media-boundary entropy: {e}; restore OS randomness before rendering media"))?;
    // Let templates recognize media while still proving the span's origin.
    Ok(format!(
        "<__media_nxrt_{}__>",
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    ))
}
fn verified_media_chunks<'a>(
    first: &'a str,
    marker: &str,
    second: &str,
    probe: &str,
) -> anyhow::Result<(&'a str, &'a str)> {
    anyhow::ensure!(
        marker != probe,
        "independent media boundary probes unexpectedly match; regenerate them"
    );
    anyhow::ensure!(
        first.matches(marker).count() == 1 && second.matches(probe).count() == 1,
        "the model chat template must preserve exactly one structured image content part; it dropped, duplicated or rewrote the media boundary. Supply its actual image-capable template rather than embedding a guessed vocabulary marker"
    );
    let (before, after) = first
        .split_once(marker)
        .context("verified media marker disappeared")?;
    let (other_before, other_after) = second
        .split_once(probe)
        .context("verified media probe disappeared")?;
    anyhow::ensure!(
        before == other_before
            && after == other_after
            && !first.contains(probe)
            && !second.contains(marker),
        "the model template changed content around the independently identified image boundary; declare a stable media-chunk template rather than scanning user-visible marker text"
    );
    Ok((before, after))
}

#[cfg(test)]
mod structured_media_span_tests {
    use super::*;
    #[test]
    fn actual_template_preserves_image_origin_amid_literal_marker_text_and_unicode() {
        let request:ChatCompletionRequest=serde_json::from_value(serde_json::json!({"model":"paired","messages":[{"role":"user","content":[{"type":"text","text":"before <__media__> 雪 "},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":" after"}]}]})).unwrap();
        let template=ChatTemplate::builtin_default().with_source_override("{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}");
        let render = |marker: &str| {
            render_prompt(
                &request,
                &PromptContext {
                    processor_validation: ProcessorValidation::Standalone,
                    reasoning_defaults: None,
                    chat_template: Some(&template),
                    response_template: None,
                    tool_protocol: None,
                    image_placeholder: Some(marker),
                    generation_defaults: None,
                    default_reasoning_effort: None,
                },
            )
            .unwrap()
        };
        let first = fresh_media_boundary().unwrap();
        let probe = fresh_media_boundary().unwrap();
        let a = render(&first);
        let b = render(&probe);
        let (before, after) = verified_media_chunks(&a, &first, &b, &probe).unwrap();
        assert_eq!(before, "user:before <__media__> 雪 ");
        assert_eq!(after, " afterassistant:");
        assert!(verified_media_chunks("dropped", &first, &b, &probe).is_err());
        assert!(verified_media_chunks(&format!("{first}{first}"), &first, &b, &probe).is_err());
        assert!(
            verified_media_chunks(&a, &first, &format!("changed{probe}suffix"), &probe).is_err()
        );
    }

    #[test]
    fn structured_media_probe_uses_the_template_visible_marker_syntax() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"paired",
            "messages":[{"role":"user","content":[
                {"type":"text","text":"caption"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}
            ]}]
        }))
        .unwrap();
        let template = ChatTemplate::builtin_default().with_source_override(
            "{% set parts = messages[0].content.split('<__media_') %}\
             {% if parts|length == 2 and parts[1].endswith('__>') %}\
             [INST]<__media_{{ parts[1] }}{{ parts[0] }}[/INST]\
             {% else %}{{ messages[0].content }}{% endif %}",
        );
        let context = PromptContext {
            processor_validation: ProcessorValidation::Standalone,
            reasoning_defaults: None,
            chat_template: Some(&template),
            response_template: None,
            tool_protocol: None,
            image_placeholder: None,
            generation_defaults: None,
            default_reasoning_effort: None,
        };
        let (before, after) = render_verified_image_chunks(&request, &context).unwrap();
        assert_eq!(before, "[INST]");
        assert_eq!(after, "caption[/INST]");
    }
}

fn render_verified_image_chunks(
    request: &ChatCompletionRequest,
    context: &PromptContext<'_>,
) -> anyhow::Result<(String, String)> {
    let marker = fresh_media_boundary()?;
    let probe = fresh_media_boundary()?;
    let first = render_prompt(
        request,
        &PromptContext {
            image_placeholder: Some(&marker),
            ..*context
        },
    )?;
    let second = render_prompt(
        request,
        &PromptContext {
            image_placeholder: Some(&probe),
            ..*context
        },
    )?;
    let (before, after) = verified_media_chunks(&first, &marker, &second, &probe)?;
    Ok((before.into(), after.into()))
}
/// Stable public display marker from pinned mtmd.h's media chunk contract.
/// It is neither a tokenizer ID nor the private boundary used for rendering.
const MEDIA_PREVIEW_MARKER: &str = "<__media__>";
#[derive(serde::Serialize)]
pub struct MediaPromptPreview {
    prompt: String,
    media_spans: Vec<MediaPromptSpan>,
    text_tokens: usize,
    prompt_positions: Option<usize>,
}
#[derive(serde::Serialize)]
struct MediaPromptSpan {
    kind: &'static str,
    image_index: usize,
    byte_offset: usize,
    marker_bytes: usize,
    token_boundary: usize,
    feature_positions: Option<usize>,
}
pub fn render_model_media_preview(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    default_reasoning_effort: Option<ReasoningEffort>,
) -> anyhow::Result<Option<MediaPromptPreview>> {
    let Some(contract) = handle
        .multimodal
        .as_ref()
        .and_then(|m| m.vision.as_ref())
        .and_then(|v| v.structured_span())
        .filter(|_| !request.image_urls().is_empty())
    else {
        return Ok(None);
    };
    anyhow::ensure!(
        request.image_urls().len() == 1,
        "prepared image preview currently accepts one structured image span; provide exactly one image content part"
    );
    let context = PromptContext {
        processor_validation: ProcessorValidation::Standalone,
        reasoning_defaults: None,
        chat_template: handle.chat_template.as_deref(),
        response_template: handle.response_template.as_ref(),
        tool_protocol: handle.tool_protocol.as_ref(),
        image_placeholder: None,
        generation_defaults: handle.generation_defaults.as_ref(),
        default_reasoning_effort,
    };
    let (before, after) = render_verified_image_chunks(request, &context)?;
    let after = contract.suffix_with_end_marker(&after);
    let prefix = handle.tokenizer.encode_with_options(
        &before,
        nxrt_model_io::TokenizationOptions {
            add_special: handle.chat_template.is_none(),
            parse_special: true,
        },
    )?;
    let suffix = handle.tokenizer.encode_with_options(
        &after,
        nxrt_model_io::TokenizationOptions {
            add_special: false,
            parse_special: true,
        },
    )?;
    let text_tokens = prefix
        .len()
        .checked_add(suffix.len())
        .context("preview text token count overflow")?;
    // Template previews never retrieve external media.
    let feature_positions = contract.fixed_feature_positions();
    let prompt_positions = feature_positions
        .map(|count| {
            text_tokens
                .checked_add(count)
                .context("preview expanded image position count overflow")
        })
        .transpose()?;
    Ok(Some(MediaPromptPreview {
        prompt: format!("{before}{MEDIA_PREVIEW_MARKER}{after}"),
        media_spans: vec![MediaPromptSpan {
            kind: "image",
            image_index: 0,
            byte_offset: before.len(),
            marker_bytes: MEDIA_PREVIEW_MARKER.len(),
            token_boundary: prefix.len(),
            feature_positions,
        }],
        text_tokens,
        prompt_positions,
    }))
}

pub fn validate_slot_selection(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
) -> Result<(), InputError> {
    if let Some(worker) = selected_slot(request)? {
        // Request routing selects an admitted processing owner. Retained KV
        // snapshots are a separate capability, as declared by endpoint_slots.
        handle.engine.workers.sender_for(worker).map_err(|error| {
            InputError::invalid_request(format!(
                "id_slot={} is unavailable for model '{}': {error}; select an admitted worker below /props total_slots or use id_slot=-1",
                worker.index(), handle.id
            ))
        })?;
    }
    Ok(())
}

pub fn selected_slot(
    request: &ChatCompletionRequest,
) -> Result<Option<crate::worker::WorkerId>, InputError> {
    match request
        .extensions
        .get("id_slot")
        .and_then(serde_json::Value::as_i64)
    {
        None | Some(-1) => Ok(None),
        Some(value) => usize::try_from(value)
            .map(crate::worker::WorkerId::new)
            .map(Some)
            .map_err(|_| {
                InputError::invalid_request(
                    "id_slot must be -1 or a nonnegative physical slot ID; list GET /slots",
                )
            }),
    }
}

pub struct PreparedCompletion {
    pub generation: CompletionGeneration,
    pub prompt_tokens: usize,
}

pub enum CompletionGeneration {
    Plain(GenerateRequest),
    Fim {
        tokens: Vec<u32>,
        options: GenerateOptions,
    },
}
impl CompletionGeneration {
    pub fn options_mut(&mut self) -> &mut GenerateOptions {
        match self {
            Self::Plain(request) => &mut request.options,
            Self::Fim { options, .. } => options,
        }
    }
}
pub fn prepare_completion(
    request: &CompletionRequest,
    handle: &ModelHandle,
    config: &RuntimeConfig,
) -> Result<PreparedCompletion, InputError> {
    validate_slot_selection(&request.sampling, handle)?;
    let mut options = build_generate_options_with_tokenizer(
        &request.sampling,
        &handle.tokenizer,
        request.sampling.output_budget(config.max_output_tokens),
    )
    .map_err(|error| {
        InputError::invalid_request(format!("invalid completion generation controls: {error:#}"))
    })?;
    crate::lora::apply_request(&request.sampling, handle, &mut options, false)?;
    options.max_context = handle.model_max_context;
    // Honor the model's declared sampling regime (e.g. a reasoning model that
    // ships do_sample=true); explicit request fields still win.
    options.resolve_sampling_defaults(
        handle.generation_defaults.as_ref(),
        &chat_sampling_overrides(&request.sampling),
    );
    crate::reasoning_request::ReasoningRequest::extract(&request.sampling)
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
            InputError::invalid_request(format!("invalid completion reasoning controls: {error:#}"))
        })?;
    if let Some(suffix) = request.suffix.as_ref() {
        let fim_config = handle
            .fim_config
            .as_ref()
            .ok_or_else(|| InputError::invalid_request("FIM is not supported by this model"))?;
        let MixedPrompt::Text(prefix) = &request.prompt else {
            return Err(InputError::invalid_request(
                "suffix requires a text prompt; send text for FIM or omit suffix for token input",
            ));
        };
        let prompt = fim_config.format_prompt(prefix, suffix);
        let tokens = handle.tokenizer.encode(&prompt).map_err(|error| {
            InputError::invalid_request(format!(
                "FIM tokenization failed: {error}; repair the package tokenizer"
            ))
        })?;
        let prompt_tokens = tokens.len();
        Ok(PreparedCompletion {
            generation: CompletionGeneration::Fim { tokens, options },
            prompt_tokens,
        })
    } else {
        let token_ids = request.prompt.encode(
            &handle.tokenizer,
            nxrt_model_io::TokenizationOptions {
                add_special: true,
                parse_special: true,
            },
        )?;
        if token_ids.is_empty() {
            return Err(InputError::invalid_request(
                "prompt must encode to at least one token; send nonempty text or token ids",
            ));
        }
        let prompt_tokens = token_ids.len();
        Ok(PreparedCompletion {
            generation: CompletionGeneration::Plain(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(token_ids),
                options,
            }),
            prompt_tokens,
        })
    }
}

/// Count the same expanded prompt positions used for inference, with no
/// output reservation, KV allocation or session creation.
pub async fn count_model_input_tokens(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &RuntimeConfig,
) -> Result<usize, InputError> {
    validate_request(request, config)?;
    validate_extensions(request)?;
    Ok(prepare_chat_input(request, handle, config, false, 1, 0)
        .await?
        .prepared
        .prompt_tokens)
}

use nxrt_engine::GenerateResult;
#[derive(Debug)]
pub struct StopBoundaryBuffer {
    stop_sequences: Vec<String>,
    minimum_indent: usize,
    indent_prefix: Option<usize>,
    indent_holding: bool,
    published: String,
    state: StopBoundaryState,
}

#[derive(Debug)]
enum StopBoundaryState {
    Holding(String),
    Stopped,
}

impl StopBoundaryBuffer {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        Self {
            stop_sequences: stop_sequences
                .into_iter()
                .filter(|sequence| !sequence.is_empty())
                .collect(),
            minimum_indent: 0,
            indent_prefix: None,
            indent_holding: false,
            published: String::new(),
            state: StopBoundaryState::Holding(String::new()),
        }
    }

    pub fn with_minimum_indent(mut self, minimum: usize) -> Self {
        self.minimum_indent = minimum;
        self
    }

    pub fn push(&mut self, text: &str) -> String {
        let safe = self.push_stops(text);
        let end = if self.minimum_indent == 0 {
            safe.len()
        } else if self.indent_holding {
            0
        } else {
            let mut end = safe.len();
            for (offset, character) in safe.char_indices() {
                if let Some(count) = self.indent_prefix {
                    if matches!(character, ' ' | '\t') {
                        self.indent_prefix = Some(count.saturating_add(1));
                    } else if count < self.minimum_indent {
                        // Future observations may invalidate this line, even
                        // when its first bytes arrived inside an earlier token.
                        self.indent_holding = true;
                        end = offset;
                        break;
                    } else if character == '\n' {
                        self.indent_prefix = Some(0);
                    } else {
                        self.indent_prefix = None;
                    }
                } else if character == '\n' {
                    self.indent_prefix = Some(0);
                }
            }
            end
        };
        let emitted = safe[..end].to_owned();
        self.published.push_str(&emitted);
        emitted
    }

    /// Resolve withheld text against the authoritative committed final output.
    pub fn finish(&mut self, final_text: &str) -> anyhow::Result<String> {
        let final_text = text_before_stop(final_text, &self.stop_sequences);
        let tail = final_text.strip_prefix(&self.published).context(
            "committed final text does not preserve its published stream prefix; repair incremental decoding/output-boundary consistency"
        )?.to_owned();
        self.published.push_str(&tail);
        self.state = StopBoundaryState::Stopped;
        self.indent_holding = true;
        Ok(tail)
    }

    fn push_stops(&mut self, text: &str) -> String {
        let StopBoundaryState::Holding(pending) = &mut self.state else {
            return String::new();
        };
        if self.stop_sequences.is_empty() {
            return text.to_owned();
        }
        pending.push_str(text);
        let boundary = nxrt_engine::logits::text_stop_boundary(
            pending,
            self.stop_sequences
                .iter()
                .enumerate()
                .map(|(index, stop)| (index, stop.as_str())),
        );
        if boundary.matched_sequence.is_some() {
            let safe = pending[..boundary.visible_bytes].to_owned();
            self.state = StopBoundaryState::Stopped;
            return safe;
        }
        let emit_len = boundary.visible_bytes;
        let safe = pending[..emit_len].to_owned();
        pending.drain(..emit_len);
        safe
    }

    pub fn discard_pending(&mut self) {
        if let StopBoundaryState::Holding(pending) = &mut self.state {
            pending.clear();
        }
    }
}

pub fn text_before_stop<'a>(text: &'a str, stops: &[String]) -> &'a str {
    let cutoff = nxrt_engine::logits::first_text_stop(
        text,
        stops
            .iter()
            .enumerate()
            .map(|(index, stop)| (index, stop.as_str())),
        0,
    )
    .map_or(text.len(), |(position, _)| position);
    &text[..cutoff]
}

/// A resolved declaration plus the exact prompt that was actually rendered.
#[derive(Clone)]
pub struct ChatProjection {
    tool_protocol: Option<nxrt_metadata::ToolProtocol>,
    typed_protocol: bool,
    minimum_indent: usize,
    template: Option<Arc<response_template::ResponseTemplate>>,
    prefix: Arc<str>,
    prefix_output: response_template::PrefixOutput,
    max_bytes: usize,
    stop_sequences: Vec<String>,
}
impl ChatProjection {
    pub fn new(
        handle: &ModelHandle,
        prepared: &PreparedGenerateRequest,
        request: &ChatCompletionRequest,
        max_bytes: usize,
    ) -> Result<Self, InputError> {
        let prefix = if handle.response_template.is_some() {
            prepared.response_prefix.as_deref().ok_or_else(|| {
                InputError::invalid_request(
                    "this workflow did not publish the textual prefill needed by its response_template; use a workflow with a declared text-prefix contract",
                )
            })?
        } else {
            ""
        };
        Ok(Self {
            tool_protocol: handle
                .tool_protocol
                .as_ref()
                .filter(|_| request.has_tool_context())
                .map(ToolProtocol::parsed),
            typed_protocol: prepared
                .request
                .options
                .response_projection
                .as_ref()
                .is_some_and(|projection| projection.channel_xml_options().is_some()),
            minimum_indent: request.minimum_indent,
            template: handle.response_template.clone(),
            prefix: Arc::from(prefix),
            prefix_output: if request.continue_final_message.is_enabled() {
                response_template::PrefixOutput::Exclude
            } else {
                response_template::PrefixOutput::Include
            },
            max_bytes,
            stop_sequences: prepared
                .request
                .options
                .stop_sequences
                .iter()
                .filter_map(|stop| match stop {
                    nxrt_engine::StopSequence::Text(text) => Some(text.clone()),
                    nxrt_engine::StopSequence::Tokens(_) => None,
                })
                .collect(),
        })
    }
    pub fn start(&self) -> anyhow::Result<ChannelGate> {
        Ok(ChannelGate {
            envelope: self
                .tool_protocol
                .filter(|_| !self.typed_protocol)
                .map(|protocol| (protocol, String::new())),
            typed_protocol: self.typed_protocol,
            parser: (!self.typed_protocol)
                .then_some(self)
                .and_then(|this| this.template.as_ref())
                .map(|template| {
                    response_template::ResponseParser::new(
                        None,
                        template.clone(),
                        &self.prefix,
                        self.prefix_output,
                        self.max_bytes,
                    )
                })
                .transpose()?,
            stop_buffer: StopBoundaryBuffer::new(self.stop_sequences.clone())
                .with_minimum_indent(self.minimum_indent),
        })
    }
    /// Expose only visible text. Committed calls live on the result itself.
    pub fn buffered(&self, result: &GenerateResult) -> anyhow::Result<ChannelDelta> {
        let mut output = self.buffered_channels(result)?;
        if !self.typed_protocol && !result.tool_calls.is_empty() {
            output.content = self
                .tool_protocol
                .context("committed tool calls require the model's declared tool protocol")?
                .surrounding_content(&output.content)?
                .unwrap_or_default();
        }
        Ok(output)
    }
    fn buffered_channels(&self, result: &GenerateResult) -> anyhow::Result<ChannelDelta> {
        if self.typed_protocol {
            let channels = result
                .channels
                .as_ref()
                .context("channel-xml result has no committed Engine channel output")?;
            return Ok(ChannelDelta {
                content: channels.content.as_str().to_owned(),
                reasoning: channels.reasoning.as_str().to_owned(),
            });
        }

        let Some(template) = &self.template else {
            return Ok(ChannelDelta {
                content: text_before_stop(&result.text, &self.stop_sequences).to_owned(),
                reasoning: String::new(),
            });
        };
        let mut parser = response_template::ResponseParser::new(
            None,
            template.clone(),
            &self.prefix,
            self.prefix_output,
            self.max_bytes,
        )?;
        let output = parser.preview(text_before_stop(&result.text, &self.stop_sequences), true)?;
        Ok(ChannelDelta {
            content: output.content,
            reasoning: output.reasoning,
        })
    }
}

pub struct ChannelGate {
    envelope: Option<(nxrt_metadata::ToolProtocol, String)>,
    typed_protocol: bool,
    stop_buffer: StopBoundaryBuffer,
    parser: Option<response_template::ResponseParser>,
}
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ChannelDelta {
    pub content: String,
    pub reasoning: String,
}
impl ChannelGate {
    /// Stream visible text without leaking incomplete tool arguments. For
    /// protocols that wrap calls in text, publish reasoning immediately but
    /// defer content until the engine commits the calls or rules them out.
    pub fn push_visible(
        &mut self,
        token: &nxrt_engine::GenerateToken,
    ) -> anyhow::Result<ChannelDelta> {
        let mut delta = self.push_token(token)?;
        if let Some((_, pending)) = &mut self.envelope {
            pending.push_str(&delta.content);
            delta.content.clear();
        }
        Ok(delta)
    }
    /// Finish a stream started with [Self::push_visible]. The committed
    /// result decides whether held text is ordinary content or a tool envelope.
    pub fn finish_visible(mut self, result: &GenerateResult) -> anyhow::Result<ChannelDelta> {
        let envelope = self.envelope.take();
        let mut delta = self.finish(&result.text)?;
        if let Some((protocol, mut pending)) = envelope {
            pending.push_str(&delta.content);
            delta.content = if result.tool_calls.is_empty() {
                pending
            } else {
                protocol.surrounding_content(&pending)?.unwrap_or_default()
            };
        }
        Ok(delta)
    }

    /// Low-level channel events for adapters that project tool fragments and
    /// preserve the order of content around tool calls themselves.
    pub fn push_token(
        &mut self,
        token: &nxrt_engine::GenerateToken,
    ) -> anyhow::Result<ChannelDelta> {
        if self.typed_protocol {
            let channels = token
                .channels
                .as_ref()
                .context("channel-xml token lacks its precommitted Engine channel events")?;
            return Ok(ChannelDelta {
                content: channels.content.as_str().to_owned(),
                reasoning: channels.reasoning.as_str().to_owned(),
            });
        }
        self.push_text(&token.text)
    }
    pub fn push_text(&mut self, text: &str) -> anyhow::Result<ChannelDelta> {
        let safe = self.stop_buffer.push(text);
        let Some(parser) = &mut self.parser else {
            return Ok(ChannelDelta {
                content: safe,
                reasoning: String::new(),
            });
        };
        let delta = parser.feed(&safe)?;
        Ok(ChannelDelta {
            content: delta.content,
            reasoning: delta.reasoning,
        })
    }
    pub fn finish(mut self, final_text: &str) -> anyhow::Result<ChannelDelta> {
        if self.typed_protocol {
            return Ok(ChannelDelta::default());
        }
        let safe = self.stop_buffer.finish(final_text)?;
        let Some(mut parser) = self.parser.take() else {
            return Ok(ChannelDelta {
                content: safe,
                reasoning: String::new(),
            });
        };
        let mut output = parser.feed(&safe)?;
        let end = parser.finish()?;
        output.content.push_str(&end.content);
        output.reasoning.push_str(&end.reasoning);
        Ok(ChannelDelta {
            content: output.content,
            reasoning: output.reasoning,
        })
    }
}

#[cfg(test)]
mod channel_gate_tests {
    fn fixture_text(text: &str) -> nxrt_engine::Utf8Text {
        nxrt_engine::Utf8Text::copy_from(
            nxrt_engine::ProcessorAllocationScope::standalone(text.len() as u64),
            text,
            nxrt_engine::ProcessorAllocationRole::Output,
        )
        .unwrap()
    }

    use super::*;
    #[test]
    fn declared_channels_use_the_rendered_prefix_and_never_echo_it() {
        let template = response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor":"<assistant>",
            "fields": {
                "reasoning_content":{"open":"<think>","close":"</think>","content":"text"},
                "content":{"content":"text"}
            }
        }))
        .unwrap();
        let mut parser = response_template::ResponseParser::new(
            None,
            template,
            "history<assistant><think>prior",
            response_template::PrefixOutput::Exclude,
            4096,
        )
        .unwrap();
        let mut content = String::new();
        let mut reasoning = String::new();
        for text in ["new", "</thi", "nk>answer"] {
            let delta = parser.feed(text).unwrap();
            content.push_str(&delta.content);
            reasoning.push_str(&delta.reasoning);
        }
        let tail = parser.finish().unwrap();
        content.push_str(&tail.content);
        reasoning.push_str(&tail.reasoning);
        assert_eq!(content, "answer");
        assert_eq!(reasoning, "new");
    }
    #[test]
    fn buffered_projection_resolves_final_replacements_without_streaming_retractions() {
        let template = response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor":"[a]", "fields":{"content":{"open_pattern":"<c>\\s*","close":"</c>"}}
        }))
        .unwrap();
        let projection = ChatProjection {
            tool_protocol: None,
            typed_protocol: false,
            minimum_indent: 0,
            template: Some(template),
            prefix: Arc::from("[a]<c>old"),
            prefix_output: response_template::PrefixOutput::Include,
            max_bytes: 4096,
            stop_sequences: Vec::new(),
        };
        let result = GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: nxrt_engine::TokenTextFragments::empty(),
            preserved_tokens: Default::default(),
            text: fixture_text("</c><c>"),
            token_ids: nxrt_engine::TokenIds::empty(),
            finish_reason: nxrt_engine::FinishReason::MaxTokens,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        };
        assert_eq!(
            projection.buffered(&result).unwrap(),
            ChannelDelta::default()
        );
    }

    #[test]
    fn visible_text_waits_for_tool_commit_and_matches_buffered() {
        let projection = ChatProjection {
            tool_protocol: Some(nxrt_metadata::ToolProtocol::TaggedJsonV1),
            typed_protocol: false,
            minimum_indent: 0,
            template: None,
            prefix: Arc::from(""),
            prefix_output: response_template::PrefixOutput::Include,
            max_bytes: 4096,
            stop_sequences: Vec::new(),
        };
        for committed in [false, true] {
            let text = if committed {
                "<tool_call>\n{\"name\":\"lookup\",\"arguments\":{}}\n</tool_call>"
            } else {
                "ordinary content"
            };
            let result = GenerateResult {
                channels: None,
                channel_fragments: Default::default(),
                timings: None,
                retained_cache_tokens: 0,
                text_fragments: nxrt_engine::TokenTextFragments::empty(),
                preserved_tokens: Default::default(),
                text: fixture_text(text),
                token_ids: nxrt_engine::TokenIds::empty(),
                finish_reason: if committed {
                    nxrt_engine::FinishReason::ToolCalls
                } else {
                    nxrt_engine::FinishReason::MaxTokens
                },
                tool_calls: if committed {
                    vec![nxrt_metadata::ToolCall {
                        id: "call_0".into(),
                        name: "lookup".into(),
                        arguments: "{}".into(),
                    }]
                } else {
                    vec![]
                },
                prefix_cache_hit_len: 0,
                logprobs: None,
                budget_cap: None,
            };
            let mut gate = projection.start().unwrap();
            for fragment in [&text[..4], &text[4..]] {
                let token = nxrt_engine::GenerateToken {
                    channels: None,
                    timings: None,
                    logprob: None,
                    token_id: 0,
                    text: fixture_text(fragment),
                    finish_reason: None,
                };
                assert_eq!(gate.push_visible(&token).unwrap(), ChannelDelta::default());
            }
            let final_output = gate.finish_visible(&result).unwrap();
            assert_eq!(final_output.content, if committed { "" } else { text });
            assert_eq!(final_output, projection.buffered(&result).unwrap());
        }
    }

    #[test]
    fn undeclared_protocol_is_not_interpreted() {
        let projection = ChatProjection {
            tool_protocol: None,
            typed_protocol: false,
            minimum_indent: 0,
            template: None,
            prefix: Arc::from(""),
            prefix_output: response_template::PrefixOutput::Include,
            max_bytes: 4096,
            stop_sequences: Vec::new(),
        };
        let mut gate = projection.start().unwrap();
        let text = "to=self<|message|>ordinary text";
        assert_eq!(gate.push_text(text).unwrap().content, text);
        assert_eq!(gate.finish(text).unwrap(), ChannelDelta::default());
    }
}

/// Controls that do not change inference may be safely accepted. Every other
/// unknown field is rejected, rather than reporting success with ignored settings.
pub fn validate_extensions(request: &ChatCompletionRequest) -> Result<(), InputError> {
    request
        .repetition_penalty()
        .map_err(|error| InputError::invalid_request(error.to_string()))?;
    request
        .validate_grammar()
        .map_err(|error| InputError::invalid_request(format!("{error:#}")))?;
    if request.repeat_last_n != -1 && usize::try_from(request.repeat_last_n).is_err() {
        return Err(InputError::invalid_request(
            "repeat_last_n must be -1 for full history, 0 to disable all penalties, or a non-negative token count supported by this host",
        ));
    }
    ChatTemplate::validate_kwargs(&request.chat_template_kwargs)
        .map_err(|err| InputError::invalid_request(err.to_string()))?;
    crate::reasoning_request::ReasoningRequest::extract(request).map_err(|error| {
        InputError::invalid_request(format!("invalid reasoning controls: {error:#}"))
    })?;
    for (key, value) in &request.extensions {
        if crate::reasoning_request::ReasoningRequest::is_field(key) {
            continue;
        }
        let accepted = match key.as_str() {
            // The shared resolver validates the selected spelling. A non-null
            // canonical repeat_penalty deliberately shadows even a malformed alias.
            "repetition_penalty" => true,
            "reasoning_format" => value == "auto" || value == "deepseek",
            // These opt into optional progress/control facilities, not a different decoding algorithm.
            "return_progress" | "timings_per_token" => value.is_boolean(),
            // Transport-only options are parsed by the caller.
            "sse_ping_interval" => true,
            "cache_prompt" | "ignore_eos" => value.is_boolean(),
            "n_predict" => request.prediction_budget().is_some(),
            "logit_bias" => value.is_object() || value.is_array(),
            "dry_penalty_last_n" => value
                .as_i64()
                .is_some_and(|n| n == -1 || usize::try_from(n).is_ok()),
            "backend_sampling" => value == false,
            "lora" => value.is_array(),
            "id_slot" => value.as_i64().is_some_and(|id| id >= -1),
            "n" => value == 1,
            "user" => value.is_string(),
            _ => false,
        };
        if !accepted {
            return Err(InputError::invalid_request(format!(
                "generation request field '{key}' value {value} is unsupported; remove it or use a supported setting (see /props)"
            )));
        }
    }
    request
        .validate_continuation()
        .map_err(|error| InputError::invalid_request(format!("{error:#}")))?;
    Ok(())
}
