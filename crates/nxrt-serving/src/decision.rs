//! Model-declared set and single-question decision execution.
use crate::{RuntimeConfig, media_input::TaskError, prompt::InputError, registry::ModelHandle};
use nxrt_engine::decision::{
    DecisionBatchQuestion, DecisionBatchRequest, DecisionBatchResult, DecisionInput,
    DecisionLimits, DecisionMedia, DecisionQuestion, DecisionResult, PreparedDecision,
};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, num::NonZeroUsize};

#[derive(Deserialize)]
pub struct DecisionRequest {
    #[serde(default)]
    pub model: String,
    #[serde(deserialize_with = "present_value")]
    pub state: Value,
    pub questions: BTreeMap<String, Value>,
    #[serde(default)]
    pub files: Option<Vec<Value>>,
    #[serde(default)]
    pub images: Option<Vec<Value>>,
    #[serde(default)]
    pub audio: Option<Vec<Value>>,
    #[serde(default)]
    pub videos: Option<Vec<Value>>,
}
fn present_value<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Value, D::Error> {
    Value::deserialize(deserializer)
}
struct MediaUrl {
    kind: nxrt_metadata::EncodedMediaKind,
    source: String,
    field: String,
}
fn media_uri(value: &Value, field: &str) -> Result<MediaUrl, InputError> {
    let source = value.as_str().ok_or_else(|| {
        InputError::invalid_request(format!("{field} must be an image/audio data URI string"))
    })?;
    let kind = if source.starts_with("data:image/") {
        nxrt_metadata::EncodedMediaKind::Image
    } else if source.starts_with("data:audio/") {
        nxrt_metadata::EncodedMediaKind::Audio
    } else {
        return Err(InputError::invalid_request(format!(
            "{field} must be a data:image/... or data:audio/... base64 URI; remote URLs and video are not supported by this decision media contract"
        )));
    };
    Ok(MediaUrl {
        kind,
        source: source.to_owned(),
        field: field.to_owned(),
    })
}
fn audio_url(value: &Value, field: &str) -> Result<MediaUrl, InputError> {
    let source = value
        .get("data")
        .or_else(|| value.get("url"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            InputError::invalid_request(format!(
                "{field}.data or .url must contain base64 supported encoded audio bytes or an audio data URI"
            ))
        })?;
    if source.contains("://")
        || source.starts_with("file:")
        || (source.starts_with("data:") && !source.starts_with("data:audio/"))
    {
        return Err(InputError::invalid_request(format!(
            "{field} must contain base64 supported encoded audio; remote/file URLs and non-audio data URIs are not fetched"
        )));
    }
    Ok(MediaUrl {
        kind: nxrt_metadata::EncodedMediaKind::Audio,
        source: source.to_owned(),
        field: field.to_owned(),
    })
}
fn spoken_url(question: &Value, id: &str) -> Result<Option<MediaUrl>, InputError> {
    let Some(instructions) = question
        .get("instructions")
        .filter(|v| v.get("type").and_then(Value::as_str) == Some("input_audio"))
    else {
        return Ok(None);
    };
    let value = instructions.get("input_audio").ok_or_else(|| {
        InputError::invalid_request(format!(
            "questions.{id}.instructions.input_audio is required for spoken instructions"
        ))
    })?;
    audio_url(value, &format!("questions.{id}.instructions.input_audio")).map(Some)
}
/// Upstream order: files, images alias, audio alias, then chat-state media parts.
fn state_media(request: &mut DecisionRequest) -> Result<Vec<MediaUrl>, InputError> {
    if request.videos.as_ref().is_some_and(|v| !v.is_empty()) {
        return Err(InputError::invalid_request(
            "videos need a declared executable video decision contract; this transport currently admits image/audio state only",
        ));
    }
    let mut media = Vec::new();
    for (field, values) in [
        ("files", &request.files),
        ("images", &request.images),
        ("audio", &request.audio),
    ] {
        for (index, value) in values.iter().flatten().enumerate() {
            media.push(media_uri(value, &format!("{field}[{index}]"))?);
        }
    }
    let messages = match &mut request.state {
        Value::Object(object) => object.get_mut("messages"),
        value @ Value::Array(_) => Some(value),
        _ => None,
    };
    if let Some(Value::Array(messages)) = messages {
        for (index, message) in messages.iter_mut().enumerate() {
            let Some(Value::Array(parts)) = message.get_mut("content") else {
                continue;
            };
            let mut text = Vec::new();
            for (part_index, part) in std::mem::take(parts).into_iter().enumerate() {
                let field = format!("state.messages[{index}].content[{part_index}]");
                match part.get("type").and_then(Value::as_str) {
                    Some("image_url") => {
                        let value = part.get("image_url").ok_or_else(|| {
                            InputError::invalid_request(format!("{field}.image_url is required"))
                        })?;
                        let entry = media_uri(
                            value.get("url").unwrap_or(value),
                            &format!("{field}.image_url"),
                        )?;
                        if entry.kind != nxrt_metadata::EncodedMediaKind::Image {
                            return Err(InputError::invalid_request(format!(
                                "{field}.image_url must contain image data; use input_audio for audio"
                            )));
                        }
                        media.push(entry);
                    }
                    Some("input_audio") => {
                        let value = part.get("input_audio").ok_or_else(|| {
                            InputError::invalid_request(format!("{field}.input_audio is required"))
                        })?;
                        media.push(audio_url(value, &format!("{field}.input_audio"))?);
                    }
                    Some("video_url") => {
                        return Err(InputError::invalid_request(format!(
                            "{field} requires executable video decision support; image/audio profiles cannot consume video"
                        )));
                    }
                    _ => text.push(part),
                }
            }
            *parts = text;
        }
    }
    Ok(media)
}

pub enum Decisions {
    Set {
        ids: Vec<String>,
        result: DecisionBatchResult,
    },
    Individual {
        answers: Vec<(String, DecisionResult)>,
        tokens: usize,
    },
}

/// Structural checks run before the caller resolves or loads the model.
pub struct ValidatedDecision {
    request: DecisionRequest,
    media_urls: Vec<MediaUrl>,
}

impl DecisionRequest {
    pub fn validate(mut self, config: &RuntimeConfig) -> Result<ValidatedDecision, InputError> {
        if self.questions.is_empty() || self.questions.len() > config.max_decision_questions.get() {
            return Err(InputError::invalid_request(format!(
                "questions must contain 1..={} entries; split the request or raise --max-decision-questions",
                config.max_decision_questions
            )));
        }
        let media_urls = state_media(&mut self)?;
        Ok(ValidatedDecision {
            request: self,
            media_urls,
        })
    }
}

impl ValidatedDecision {
    pub fn model(&self) -> &str {
        &self.request.model
    }
    pub async fn execute(
        self,
        handle: &ModelHandle,
        config: &RuntimeConfig,
    ) -> Result<Decisions, TaskError> {
        let Self {
            request,
            mut media_urls,
        } = self;
        let contract=handle.engine.decision.as_ref().ok_or_else(||TaskError::Unsupported(format!("model '{}' declares no decision profile; select a package with profiles.<name>.kind: decision and a calibrated probability workflow",handle.id)))?;
        if contract.spec().set.as_ref().is_some_and(|set| {
            set.media_order == nxrt_metadata::DecisionSetMediaOrder::GroupedKinds
        }) {
            media_urls.sort_by_key(|media| match media.kind {
                nxrt_metadata::EncodedMediaKind::Image => 0,
                nxrt_metadata::EncodedMediaKind::Audio => 1,
            });
        }
        if let Some(max) = contract.input_policy().max_questions
            && request.questions.len() > max.get()
        {
            return Err(TaskError::invalid_request(format!(
                "questions exceeds model profile '{}' max_questions {max}; split the request",
                contract.profile(),
            )));
        }
        contract
            .admit_media(&media_urls.iter().map(|url| url.kind).collect::<Vec<_>>())
            .map_err(|error| TaskError::invalid_request(error.to_string()))?;
        let questions = request
            .questions
            .into_iter()
            .map(|(id, value)| {
                let spoken = spoken_url(&value, &id)?;
                DecisionQuestion::from_value(contract, value, config.max_decision_options)
                    .map(|q| (id.clone(), q, spoken))
                    .map_err(|error| {
                        TaskError::invalid_request(format!("questions.{id}: {error:#}"))
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let limit = NonZeroUsize::new(
            config
                .max_decision_input_tokens
                .get()
                .min(handle.model_max_context.unwrap_or(usize::MAX)),
        )
        .ok_or_else(|| {
            TaskError::internal(
                "decision input budget resolved to zero; repair model context metadata",
            )
        })?;
        let mut owner = crate::media_input::MediaRequest::new(
            config.max_decision_media_bytes,
            "--max-decision-media-bytes",
            if media_urls
                .iter()
                .any(|url| url.kind == nxrt_metadata::EncodedMediaKind::Audio)
            {
                crate::audio_input::decode_limits(handle, config.max_decoded_audio_bytes)
                    .await
                    .map_err(|error| {
                        TaskError::invalid_request(format!(
                            "media audio memory admission: {error:#}"
                        ))
                    })?
            } else {
                nxrt_preprocess::audio::AudioDecodeLimits {
                    mp4_packet_staging:
                        nxrt_preprocess::audio::Mp4PacketStagingLimit::APPLICATION_POLICY,
                    max_decoded_bytes: config.max_decoded_audio_bytes,
                }
            },
        );
        let mut media = Vec::with_capacity(media_urls.len());
        for url in &media_urls {
            media.push(DecisionMedia {
                kind: url.kind,
                bytes: owner.load_one(url.kind, &url.source, &url.field).await?,
            });
        }
        let mut spoken_inputs = Vec::with_capacity(questions.len());
        for (_, _, url) in &questions {
            spoken_inputs.push(match url {
                Some(url) => Some(owner.load_one(url.kind, &url.source, &url.field).await?),
                None => None,
            });
        }
        if contract.spec().set.is_some() {
            let mut ids = Vec::with_capacity(questions.len());
            let questions = questions
                .into_iter()
                .zip(spoken_inputs)
                .map(|((id, question, _), spoken)| {
                    ids.push(id);
                    DecisionBatchQuestion { question, spoken }
                })
                .collect();
            let result = handle
                .engine
                .decide_batch(DecisionBatchRequest {
                    state: request.state,
                    media,
                    questions,
                    limits: DecisionLimits {
                        max_input_tokens: limit,
                        template: nxrt_model_io::TemplateLimits {
                            max_output_bytes: config.max_decision_prompt_bytes,
                            max_operations: config.max_decision_template_operations,
                        },
                    },
                })
                .await
                .map_err(TaskError::submit)?;
            if result.answers().len() != ids.len() {
                return Err(TaskError::internal(
                    "decision batch returned a different question cardinality; reload the declared set workflow",
                ));
            }
            return Ok(Decisions::Set { ids, result });
        }
        // Prepare all variants/questions before admitting any model work.
        let prepared = questions
            .into_iter()
            .zip(spoken_inputs)
            .map(|((id, q, _), spoken)| {
                PreparedDecision::prepare(
                    &handle.tokenizer,
                    DecisionInput {
                        state: &request.state,
                        media: &media,
                        spoken: spoken.as_ref(),
                    },
                    q,
                    DecisionLimits {
                        max_input_tokens: limit,
                        template: nxrt_model_io::TemplateLimits {
                            max_output_bytes: config.max_decision_prompt_bytes,
                            max_operations: config.max_decision_template_operations,
                        },
                    },
                )
                .map(|q| (id.clone(), q))
                .map_err(|e| TaskError::invalid_request(format!("questions.{id}: {e:#}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut answers = Vec::with_capacity(prepared.len());
        let mut tokens = 0usize;
        for (id, q) in prepared {
            let result = handle
                .engine
                .decide(q)
                .await
                .map_err(|error| TaskError::Submit {
                    question: Some(id.clone()),
                    error,
                })?;
            tokens = tokens.checked_add(result.prompt_tokens()).ok_or_else(|| {
                TaskError::internal("decision input usage overflow; split questions")
            })?;
            answers.push((id, result));
        }
        Ok(Decisions::Individual { answers, tokens })
    }
}
