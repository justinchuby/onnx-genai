use anyhow::Context as _;
use std::collections::BTreeMap;

use onnx_genai_engine::StopSequence;
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioSpeechRequest {
    pub model: String,
    pub input: String,
    /// Bypass declared text assembly when the caller supplies the complete raw prompt.
    #[serde(default)]
    pub raw_prompt: bool,
    #[serde(default)]
    pub instructions: String,
    #[serde(default = "default_wav_response_format")]
    pub response_format: String,
    #[serde(default)]
    pub stream: bool,
    /// Optional bounded workflow-unit budget for buffered or raw streaming speech.
    #[serde(default)]
    pub max_output_units: Option<usize>,
}

fn default_wav_response_format() -> String {
    "wav".to_string()
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: EmbeddingInput,
    #[serde(default)]
    pub encoding_format: EmbeddingEncodingFormat,
    #[serde(default)]
    pub dimensions: Option<usize>,
    #[serde(flatten)]
    pub extensions: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    String(String),
    Strings(Vec<String>),
    Tokens(Vec<u32>),
    TokenArrays(Vec<Vec<u32>>),
}

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum EmbeddingEncodingFormat {
    #[default]
    Float,
    Base64,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub embedding: EmbeddingVector,
    pub index: usize,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    Float(Vec<f32>),
    Base64(String),
}

impl EmbeddingVector {
    pub fn from_floats(values: Vec<f32>, format: EmbeddingEncodingFormat) -> Self {
        match format {
            EmbeddingEncodingFormat::Float => Self::Float(values),
            EmbeddingEncodingFormat::Base64 => {
                use base64::{Engine as _, engine::general_purpose::STANDARD};

                let mut bytes = Vec::with_capacity(values.len() * size_of::<f32>());
                for value in values {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                Self::Base64(STANDARD.encode(bytes))
            }
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

/// Native llama.cpp trigger tags are numeric. Keep malformed tags and missing
/// token IDs out of the typed inference request instead of deferring JSON errors
/// into sampling or treating an unknown trigger as inactive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarTriggerRequest {
    Token(u32),
    Word(String),
    Pattern(String),
    PatternFull(String),
}
impl<'de> Deserialize<'de> for GrammarTriggerRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Wire {
            #[serde(rename = "type")]
            kind: u8,
            value: String,
            #[serde(default)]
            token: Option<u32>,
        }
        let wire = Wire::deserialize(deserializer)?;
        match wire.kind {
            0 => wire.token.map(Self::Token).ok_or_else(|| {
                D::Error::custom(
                    "grammar_triggers type 0 requires a non-negative u32 token ID in 'token'",
                )
            }),
            1 => Ok(Self::Word(wire.value)),
            2 => Ok(Self::Pattern(wire.value)),
            3 => Ok(Self::PatternFull(wire.value)),
            kind => Err(D::Error::custom(format!(
                "grammar_triggers type {kind} is unknown; use 0 (token), 1 (word), 2 (pattern) or 3 (full pattern)"
            ))),
        }
    }
}
impl GrammarTriggerRequest {
    fn lower(&self) -> onnx_genai_engine::config::GrammarTrigger {
        use onnx_genai_engine::config::GrammarTrigger;
        match self {
            Self::Token(id) => GrammarTrigger::Token(*id),
            Self::Word(word) => GrammarTrigger::Word(word.clone()),
            Self::Pattern(pattern) => GrammarTrigger::Pattern(pattern.clone()),
            Self::PatternFull(pattern) => GrammarTrigger::PatternFull(pattern.clone()),
        }
    }
}

fn deserialize_prediction_time<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<std::time::Duration>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    let milliseconds = parse_llama_integer(&value, "t_max_predict_ms", i64::MAX)
        .map_err(<D::Error as serde::de::Error>::custom)?;
    Ok(milliseconds
        .filter(|number| *number > 0)
        .map(|number| std::time::Duration::from_millis(number as u64)))
}

/// Pinned field_num signed integer semantics, without unsafe overflow casts.
/// A null field is absent; each caller retains its configured default.
pub(crate) fn parse_llama_integer(
    value: &serde_json::Value,
    field: &str,
    maximum: i64,
) -> Result<Option<i64>, String> {
    if value.is_null() {
        return Ok(None);
    }
    // Match field_num<int64_t>: floating numbers truncate toward zero before
    // the inclusive lower bound is checked. Reject representations that cannot
    // be converted safely rather than relying on an out-of-range C++ cast.
    let number = value
        .as_i64()
        .or_else(|| {
            value.as_f64().filter(|number| {
                number.is_finite()
                    && number.trunc() >= -1.0
                    && number.trunc() < 9_223_372_036_854_775_808.0
            }).map(|number| number.trunc() as i64)
        })
        .filter(|number| *number >= -1 && *number <= maximum)
        .ok_or_else(|| format!("{field} must be numeric and truncate to an integer from -1 through {maximum}; use -1 or 0 to disable, or null to inherit the configured default"))?;
    Ok(Some(number))
}

fn deserialize_minimum_indent<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<usize, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    let minimum = parse_llama_integer(&value, "n_indent", i64::from(i32::MAX))
        .map_err(|_| serde::de::Error::custom("n_indent must be numeric and truncate to an integer from 0 through 2147483647; use 0 or null to disable indentation stopping"))?
        .unwrap_or(0);
    usize::try_from(minimum).map_err(|_| serde::de::Error::custom(
        "n_indent must truncate to an integer from 0 through 2147483647; use 0 or null to disable indentation stopping"
    ))
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    /// Trusted HTTP-side owner, never accepted from or serialized to JSON.
    #[serde(skip)]
    pub(crate) startup_constraint: Option<crate::OutputConstraintDefault>,
    /// Optional per-request speculative decoding override for zero-reload hot-switching.
    #[serde(default)]
    pub speculative: Option<crate::routes::speculative::WireSpeculativeOverride>,
    #[serde(
        rename = "n_indent",
        default,
        deserialize_with = "deserialize_minimum_indent"
    )]
    pub minimum_indent: usize,
    #[serde(
        rename = "t_max_predict_ms",
        default,
        deserialize_with = "deserialize_prediction_time"
    )]
    pub prediction_time_limit: Option<std::time::Duration>,
    #[serde(default)]
    pub model: String,
    pub messages: Vec<ChatMessage>,
    /// Deprecated OpenAI output budget; superseded by `max_completion_tokens`.
    #[serde(default, deserialize_with = "deserialize_token_budget")]
    pub max_tokens: Option<usize>,
    /// Output budget covering both reasoning and answer tokens.
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    /// Absent when the caller left sampling to the model. See
    /// [`Self::sampling_overrides`].
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub dynatemp_range: f32,
    #[serde(default = "default_typical_p")]
    pub dynatemp_exponent: f32,
    #[serde(default)]
    pub samplers: Option<onnx_genai_engine::SamplerSequence>,
    #[serde(default = "default_top_n_sigma")]
    pub top_n_sigma: f32,
    #[serde(default = "default_adaptive_target")]
    pub adaptive_target: f32,
    #[serde(default = "default_adaptive_decay")]
    pub adaptive_decay: f32,
    /// Absent when the caller left sampling to the model. See
    /// [`Self::sampling_overrides`].
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Absent defers to the model/preset; explicit zero disables top-k.
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub min_p: f32,
    #[serde(default)]
    pub top_a: f32,
    #[serde(default = "default_typical_p", rename = "typ_p")]
    pub typical_p: f32,
    /// Canonical spelling wins over the alias; null behaves like omission.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default = "default_repeat_last_n")]
    pub repeat_last_n: i64,
    #[serde(default)]
    pub frequency_penalty: f32,
    #[serde(default)]
    pub presence_penalty: f32,
    #[serde(default, deserialize_with = "deserialize_seed")]
    pub seed: Option<u64>,
    #[serde(default)]
    pub dry_multiplier: f32,
    #[serde(default = "default_dry_base")]
    pub dry_base: f32,
    #[serde(default = "default_dry_allowed_length")]
    pub dry_allowed_length: usize,
    #[serde(default)]
    pub dry_sequence_breakers: Vec<String>,
    /// `0` disables Mirostat; `1` and `2` select the corresponding algorithm.
    #[serde(default)]
    pub mirostat: u8,
    #[serde(default = "default_mirostat_tau")]
    pub mirostat_tau: f32,
    #[serde(default = "default_mirostat_eta")]
    pub mirostat_eta: f32,
    #[serde(default)]
    pub xtc_probability: f32,
    #[serde(default = "default_xtc_threshold")]
    pub xtc_threshold: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop: Option<StopInput>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Legacy llama.cpp JSON Schema field, shared by chat and completion routes.
    #[serde(default)]
    pub json_schema: Option<JsonSchemaDocument>,
    /// llama.cpp GBNF over the raw newly generated stream.
    #[serde(default)]
    pub grammar: Option<String>,
    /// Delay raw GBNF until a declared grammar trigger is accepted.
    #[serde(default)]
    pub grammar_lazy: bool,
    #[serde(default)]
    pub grammar_triggers: Vec<GrammarTriggerRequest>,
    /// nxrt extension: explicit classic-locale bracket collation.
    #[serde(default, deserialize_with = "deserialize_grammar_collation")]
    pub grammar_trigger_collation: Option<onnx_genai_engine::GrammarCollation>,
    #[serde(default)]
    pub preserved_tokens: Vec<String>,
    #[serde(default)]
    pub tools: Option<Vec<ChatTool>>,
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    /// None/true permits the bounded protocol batch; false permits one call.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub logprobs: bool,
    #[serde(default)]
    pub top_logprobs: Option<usize>,
    /// How much a reasoning model should think before answering; `None` leaves
    /// the model's chat template on its own default.
    #[serde(default)]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(default)]
    pub chat_template_kwargs: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub stream_options: StreamOptions,
    #[serde(default = "default_true")]
    pub add_generation_prompt: bool,
    #[serde(default)]
    pub continue_final_message: ChatContinuation,
    /// Retain extensions so unsupported active controls cannot silently disappear.
    #[serde(flatten)]
    pub extensions: BTreeMap<String, serde_json::Value>,
}

/// llama.cpp's explicit final-message continuation intent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ChatContinuation {
    #[default]
    None,
    Auto,
    Content,
    Reasoning,
}

impl ChatContinuation {
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }
}

impl<'de> Deserialize<'de> for ChatContinuation {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::Null | serde_json::Value::Bool(false) => Ok(Self::None),
            serde_json::Value::Bool(true) => Ok(Self::Auto),
            serde_json::Value::String(mode) if mode == "content" => Ok(Self::Content),
            serde_json::Value::String(mode) if mode == "reasoning_content" => Ok(Self::Reasoning),
            _ => Err(D::Error::custom(
                "continue_final_message must be null, a boolean, \"content\" or \"reasoning_content\"; select a supported continuation mode",
            )),
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

fn default_true() -> bool {
    true
}

fn deserialize_token_budget<'de, D: Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    let value = Option::<i64>::deserialize(d)?;
    match value {
        None | Some(-1) => Ok(None),
        Some(value) => usize::try_from(value).map(Some).map_err(|_| {
            D::Error::custom("max_tokens must be -1 (server limit) or a non-negative integer")
        }),
    }
}

pub(crate) struct WireChatCompletionRequest(ChatCompletionRequest);

impl WireChatCompletionRequest {
    pub(crate) fn into_request(self) -> ChatCompletionRequest {
        self.0
    }
}

impl<'de> Deserialize<'de> for WireChatCompletionRequest {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let mut body = serde_json::Map::<String, serde_json::Value>::deserialize(d)?;
        let budget = WireOutputBudget::take::<D::Error>(&mut body)?;
        let mut request: ChatCompletionRequest =
            serde_path_to_error::deserialize(serde_json::Value::Object(body))
                .map_err(D::Error::custom)?;
        match budget {
            WireOutputBudget::Inherit => {}
            WireOutputBudget::MaxCompletionTokens(count) => {
                request.max_completion_tokens = Some(count);
            }
            WireOutputBudget::MaxTokens(count) => request.max_tokens = Some(count),
            WireOutputBudget::Predict(count) => {
                request.extensions.insert("n_predict".into(), count.into());
            }
        }
        Ok(Self(request))
    }
}

enum WireOutputBudget {
    Inherit,
    MaxCompletionTokens(usize),
    MaxTokens(usize),
    Predict(usize),
}

impl WireOutputBudget {
    fn take<E: serde::de::Error>(
        body: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<Self, E> {
        let mut take = |key| body.remove(key).filter(|value| !value.is_null());
        let max_completion_tokens = take("max_completion_tokens");
        let n_predict = take("n_predict");
        let max_tokens = take("max_tokens");
        if let Some(value) = max_completion_tokens {
            let count = usize::deserialize(value).map_err(|_| {
                E::custom(
                    "max_completion_tokens must be a non-negative integer; send null to use a legacy budget field",
                )
            })?;
            return Ok(Self::MaxCompletionTokens(count));
        }
        if let Some(value) = n_predict {
            const MAX: i64 = i32::MAX as i64;
            let invalid = || {
                E::custom(format_args!(
                    "n_predict must be numeric and truncate toward zero to an integer from -1 through {MAX}; use -1 for the server limit or send a non-negative token count"
                ))
            };
            let count = parse_llama_integer(&value, "n_predict", MAX).map_err(|_| invalid())?;
            return match count {
                Some(-1) | None => Ok(Self::Inherit),
                Some(count) => usize::try_from(count)
                    .map(Self::Predict)
                    .map_err(|_| invalid()),
            };
        }
        if let Some(value) = max_tokens {
            return deserialize_token_budget(value)
                .map_err(E::custom)
                .map(|count| count.map_or(Self::Inherit, Self::MaxTokens));
        }
        Ok(Self::Inherit)
    }
}

fn deserialize_seed<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u64>, D::Error> {
    let value = Option::<serde_json::Number>::deserialize(d)?;
    match value {
        None => Ok(None),
        Some(value) if value.as_i64() == Some(-1) => Ok(None),
        Some(value) => value.as_u64().map(Some).ok_or_else(|| {
            D::Error::custom("seed must be -1 (random) or an unsigned 64-bit integer")
        }),
    }
}

/// One completion input after HTTP batch classification, with shared controls.
#[derive(Debug)]
pub struct CompletionRequest {
    pub prompt: crate::request_builder::MixedPrompt,
    pub suffix: Option<String>,
    pub logprobs: Option<usize>,
    pub sampling: std::sync::Arc<ChatCompletionRequest>,
}
impl<'de> Deserialize<'de> for CompletionRequest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut body = serde_json::Map::<String, serde_json::Value>::deserialize(deserializer)?;
        let prompt = body
            .remove("prompt")
            .ok_or_else(|| D::Error::custom("prompt is required for completions"))?;
        let prompt = crate::request_builder::MixedPrompt::parse_completion(prompt)
            .map_err(D::Error::custom)?;
        let suffix = body
            .remove("suffix")
            .map(serde_json::from_value::<Option<String>>)
            .transpose()
            .map_err(D::Error::custom)?
            .flatten();
        let logprobs = body
            .remove("logprobs")
            .map(serde_json::from_value::<Option<usize>>)
            .transpose()
            .map_err(|error| {
                D::Error::custom(format!(
                    "logprobs must be a non-negative integer or null: {error}"
                ))
            })?
            .flatten();
        for field in [
            "messages",
            "top_logprobs",
            "chat_template_kwargs",
            "add_generation_prompt",
        ] {
            if body.contains_key(field) {
                return Err(D::Error::custom(format!(
                    "{field} is not a raw text completion field; use /v1/chat/completions for chat rendering and use integer logprobs for legacy token probabilities"
                )));
            }
        }
        if let Some(echo) = body.remove("echo")
            && echo != false
        {
            return Err(D::Error::custom(
                "echo=true is unsupported; omit echo or send false to return only generated text",
            ));
        }
        body.insert(
            "messages".into(),
            serde_json::json!([{"role":"user","content":""}]),
        );
        body.insert("logprobs".into(), serde_json::json!(logprobs.is_some()));
        if let Some(count) = logprobs {
            body.insert("top_logprobs".into(), serde_json::json!(count));
        }
        let sampling = serde_path_to_error::deserialize::<_, WireChatCompletionRequest>(
            serde_json::Value::Object(body),
        )
        .map_err(D::Error::custom)?
        .into_request();
        if sampling.has_tool_context() || sampling.reasoning_effort.is_some() {
            return Err(D::Error::custom(
                "tools and reasoning_effort require /v1/chat/completions; raw completions do not render a chat template",
            ));
        }
        Ok(Self {
            prompt,
            suffix,
            logprobs,
            sampling: std::sync::Arc::new(sampling),
        })
    }
}

/// How much a reasoning model should think before answering, in OpenAI's
/// `reasoning_effort` vocabulary.
///
/// A closed set rather than a free string so an unsupported spelling is
/// rejected with the accepted values instead of silently leaving the model on
/// its own default, which for a reasoning model is often maximal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }
}

fn deserialize_grammar_collation<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<onnx_genai_engine::GrammarCollation>, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    if !value.is_null() && !value.is_string() {
        return Err(D::Error::custom(
            r#"grammar_trigger_collation must be null, "libcxx" or "libstdcxx"; use a string to select the classic-locale bracket profile"#,
        ));
    }
    serde_json::from_value(value).map_err(|error| D::Error::custom(format!(
        r#"grammar_trigger_collation must be null, "libcxx" or "libstdcxx"; select the C++ classic-locale bracket profile: {error}"#
    )))
}

impl ChatCompletionRequest {
    pub(crate) fn repetition_penalty(&self) -> anyhow::Result<f32> {
        let (field, value) = if let Some(value) = self.repeat_penalty {
            ("repeat_penalty", value)
        } else if let Some(value) = self
            .extensions
            .get("repetition_penalty")
            .filter(|v| !v.is_null())
        {
            let value = f32::deserialize(value).map_err(|error| anyhow::anyhow!(
                "repetition_penalty must be a positive finite number; send a number or null to inherit the default: {error}"
            ))?;
            ("repetition_penalty", value)
        } else {
            ("repeat_penalty", default_repetition_penalty())
        };
        anyhow::ensure!(
            value.is_finite() && value > 0.0,
            "{field} must be finite and greater than zero; send a positive numeric penalty or null to inherit the default"
        );
        Ok(value)
    }

    pub(crate) fn grammar_activation(
        &self,
    ) -> anyhow::Result<Option<onnx_genai_engine::config::GrammarActivation>> {
        anyhow::ensure!(
            !self.grammar_lazy || !self.grammar_triggers.is_empty(),
            "grammar_lazy=true requires nonempty grammar_triggers; provide a token, word or pattern trigger"
        );
        if self.grammar_triggers.is_empty() {
            return Ok(None);
        }
        onnx_genai_engine::config::GrammarActivation::new(
            self.grammar_triggers
                .iter()
                .map(GrammarTriggerRequest::lower)
                .collect(),
            self.grammar_trigger_collation.unwrap_or_default(),
        )
        .map(Some)
    }
    pub(crate) fn validate_grammar(&self) -> anyhow::Result<()> {
        self.grammar_activation()?;
        if self.grammar_lazy && self.response_schema().is_some() {
            anyhow::ensure!(
                !matches!(
                    self.tool_choice,
                    Some(ToolChoice::Mode(ToolChoiceMode::Required) | ToolChoice::Specific(_))
                ),
                "grammar_lazy JSON constraint (response_format/json_schema) conflicts with forced tool_choice; use tool_choice auto/none or disable lazy JSON"
            );
            anyhow::ensure!(
                self.extensions.get("ignore_eos") != Some(&serde_json::Value::Bool(true)),
                "grammar_lazy JSON constraint (response_format/json_schema) cannot be combined with ignore_eos=true; allow JSON completion to terminate generation"
            );
        }
        let Some(grammar) = self
            .grammar
            .as_deref()
            .filter(|grammar| !grammar.is_empty())
        else {
            return Ok(());
        };
        anyhow::ensure!(
            self.response_schema().is_none(),
            "grammar conflicts with response_format or json_schema; supply only a grammar or a JSON response constraint"
        );
        anyhow::ensure!(
            !matches!(
                self.tool_choice,
                Some(ToolChoice::Mode(ToolChoiceMode::Required) | ToolChoice::Specific(_))
            ),
            "grammar conflicts with forced tool_choice; use grammar with tool_choice auto/none or omit grammar"
        );
        anyhow::ensure!(
            self.extensions.get("ignore_eos") != Some(&serde_json::Value::Bool(true)),
            "grammar cannot be combined with ignore_eos=true; allow grammar completion to terminate the generation"
        );
        if grammar.starts_with("%llguidance") {
            let max_bytes = onnx_genai_engine::GenerateOptions::default().max_constraint_bytes;
            anyhow::ensure!(
                grammar.len() <= max_bytes,
                "raw Lark grammar exceeds its {max_bytes}-byte budget; shorten grammar"
            );
            // Vocabulary-aware parsing runs during request preparation, before SSE.
            return Ok(());
        }
        onnx_genai_engine::gbnf::validate_gbnf(
            grammar,
            onnx_genai_engine::GenerateOptions::default().max_constraint_bytes,
        )
    }

    pub(crate) fn continuation_mode(&self) -> ChatContinuation {
        match self.continue_final_message {
            ChatContinuation::Auto => {
                let reasoning_only = self.messages.last().is_some_and(|last| {
                    let empty = last.content.as_ref().is_none_or(|content| match content {
                        ChatMessageContent::Text(text) => text.is_empty(),
                        ChatMessageContent::Parts(parts) => parts.is_empty(),
                    });
                    empty
                        && last
                            .reasoning_content
                            .as_ref()
                            .is_some_and(|text| !text.is_empty())
                });
                if reasoning_only {
                    ChatContinuation::Reasoning
                } else {
                    ChatContinuation::Content
                }
            }
            mode => mode,
        }
    }

    pub(crate) fn validate_continuation(&self) -> anyhow::Result<()> {
        if !self.continue_final_message.is_enabled() {
            return Ok(());
        }
        let last=self.messages.last().filter(|message|message.role.trim()=="assistant")
            .ok_or_else(||anyhow::anyhow!("continue_final_message requires a final assistant message; append the assistant text to continue"))?;
        anyhow::ensure!(
            !last
                .content
                .as_ref()
                .is_some_and(ChatMessageContent::has_tool_references),
            "continue_final_message cannot resume tool_reference content as a text prefix; disable continuation and provide the full typed conversation"
        );
        anyhow::ensure!(
            !last
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty()),
            "continue_final_message cannot resume an assistant message containing tool_calls; finish the tool results before continuing"
        );
        match self.continuation_mode() {
            ChatContinuation::Reasoning => {
                anyhow::ensure!(
                    last.reasoning_content
                        .as_ref()
                        .is_some_and(|text| !text.trim().is_empty()),
                    "continue_final_message reasoning_content requires nonempty final assistant reasoning_content; provide the reasoning prefix to resume"
                );
            }
            _ => {
                anyhow::ensure!(
                    last.content
                        .as_ref()
                        .is_some_and(|content| !content.text().trim().is_empty()),
                    "continue_final_message content requires nonempty final assistant content; provide the answer prefix to resume"
                );
                if self.consumes_json_prefill() {
                    let prefix = last
                        .content
                        .as_ref()
                        .map(|content| content.text())
                        .unwrap_or_default();
                    onnx_genai_engine::validate_json_prefix(&prefix)
                        .context("continue_final_message JSON prefix rejected")?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn effective_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt && !self.continue_final_message.is_enabled()
    }

    pub(crate) fn validate_plain_continuation(&self) -> anyhow::Result<()> {
        self.validate_continuation()?;
        anyhow::ensure!(
            self.continuation_mode() != ChatContinuation::Reasoning,
            "reasoning continuation requires a declared response_template and a chat template preserving reasoning_content; use model-aware server preparation rather than the plain prompt builder"
        );
        Ok(())
    }

    /// How many tokens this turn may decode, given the server's cap.
    ///
    /// `max_completion_tokens` supersedes the legacy budget fields. A client
    /// that sends no explicit limit has asked for no limit of its own — OpenAI decodes
    /// until the model stops or the context runs out — so the budget falls back
    /// to the server's cap rather than to a small fixed default. That
    /// distinction matters most for a reasoning model, whose private thinking
    /// spends the same budget as its answer: too small a fallback truncates the
    /// turn mid-thought and returns nothing at all.
    pub(crate) fn output_budget(&self, cap: usize) -> usize {
        self.requested_output_budget()
            .map_or(cap, |(_, requested)| requested)
            .min(cap)
    }

    /// The output budget the client asked for and the field it used, or `None`
    /// when the budget is left to the server.
    pub(crate) fn requested_output_budget(&self) -> Option<(&'static str, usize)> {
        self.max_completion_tokens
            .map(|count| ("max_completion_tokens", count))
            .or_else(|| self.prediction_budget().map(|count| ("n_predict", count)))
            .or_else(|| self.max_tokens.map(|count| ("max_tokens", count)))
    }

    pub(crate) fn prediction_budget(&self) -> Option<usize> {
        // The HTTP adapter stores only the checked, effective llama.cpp alias.
        let count = self.extensions.get("n_predict")?.as_u64()?;
        if count > i32::MAX as u64 {
            return None;
        }
        usize::try_from(count).ok()
    }

    pub(crate) fn response_schema(&self) -> Option<std::borrow::Cow<'_, JsonSchemaDocument>> {
        use std::borrow::Cow;
        match self.response_format.as_ref() {
            Some(
                ResponseFormat::JsonSchema { schema }
                | ResponseFormat::JsonObject {
                    schema: Some(schema),
                },
            ) => Some(Cow::Borrowed(schema)),
            Some(ResponseFormat::JsonObject { schema: None }) => {
                Some(self.json_schema.as_ref().map_or_else(
                    || Cow::Owned(JsonSchemaDocument::Object(Default::default())),
                    Cow::Borrowed,
                ))
            }
            None | Some(ResponseFormat::Text) => self.json_schema.as_ref().map(Cow::Borrowed),
        }
    }

    pub(crate) fn consumes_json_prefill(&self) -> bool {
        !self.grammar_lazy && self.response_schema().is_some()
    }

    pub(crate) fn has_tool_references(&self) -> bool {
        self.messages.iter().any(|message| {
            message
                .content
                .as_ref()
                .is_some_and(ChatMessageContent::has_tool_references)
        })
    }

    pub(crate) fn has_tool_context(&self) -> bool {
        self.has_tool_references()
            || self.tools.as_ref().is_some_and(|tools| !tools.is_empty())
            || self.tool_choice.is_some()
            || self.messages.iter().any(|message| {
                message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                    || message.tool_call_id.is_some()
                    || message.role == "tool"
            })
    }

    pub(crate) fn image_urls(&self) -> Vec<String> {
        self.messages
            .iter()
            .filter_map(|message| message.content.as_ref())
            .flat_map(ChatMessageContent::image_urls)
            .map(ToString::to_string)
            .collect()
    }

    pub(crate) fn input_audio(&self) -> Vec<&InputAudio> {
        self.messages
            .iter()
            .filter_map(|message| message.content.as_ref())
            .flat_map(ChatMessageContent::input_audio)
            .collect()
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<ChatMessageContent>,
    /// The model's private thinking, carried beside the answer rather than
    /// inside it so a client can show its progress without the two being
    /// mistaken for one another.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatMessageToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// OpenAI's optional message `name`; on a `tool` message it names the
    /// function that produced the result, which tool templates render.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ChatMessageContent {
    Text(String),
    Parts(Vec<ChatMessageContentPart>),
}

/// Content part `type` values this server understands, quoted in every
/// rejection so a client learns the accepted set from the error alone.
const SUPPORTED_CONTENT_PART_TYPES: &str =
    "\"text\", \"image_url\", \"input_audio\", \"tool_reference\"";

/// OpenAI's chat `content` is either a plain string or an array of typed parts.
///
/// This is deserialized by hand rather than with `#[serde(untagged)]` because
/// an untagged enum collapses every inner failure into "data did not match any
/// variant", discarding which part was wrong and why. Multimodal requests carry
/// the most structure and therefore fail in the most ways, so each one reports
/// its own index, its `type`, and the accepted shape.
impl<'de> Deserialize<'de> for ChatMessageContent {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(text) => Ok(Self::Text(text)),
            serde_json::Value::Array(items) => {
                let mut parts = Vec::with_capacity(items.len());
                for (index, item) in items.into_iter().enumerate() {
                    parts.push(content_part(index, item).map_err(D::Error::custom)?);
                }
                Ok(Self::Parts(parts))
            }
            other => Err(D::Error::custom(format!(
                "What: a chat message's `content` was rejected. \
                 Why: it is {}, but content must be a string or an array of typed parts. \
                 How: send \"content\": \"...\" for plain text, or an array of parts with `type` in {SUPPORTED_CONTENT_PART_TYPES}.",
                json_kind(&other)
            ))),
        }
    }
}

/// Human name for a JSON value's kind, for use in rejection messages.
fn json_kind(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "a boolean",
        serde_json::Value::Number(_) => "a number",
        serde_json::Value::String(_) => "a string",
        serde_json::Value::Array(_) => "an array",
        serde_json::Value::Object(_) => "an object",
    }
}

/// Parse one content part, naming the offending index and `type` on failure.
fn content_part(index: usize, value: serde_json::Value) -> Result<ChatMessageContentPart, String> {
    let object = value.as_object().ok_or_else(|| {
        format!(
            "What: chat message content part {index} was rejected. \
             Why: it is {}, but every content part must be an object carrying a `type` field. \
             How: send {{\"type\": \"text\", \"text\": \"...\"}} or another part whose `type` is in {SUPPORTED_CONTENT_PART_TYPES}.",
            json_kind(&value)
        )
    })?;
    let part_type = object
        .get("type")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| {
            format!(
                "What: chat message content part {index} was rejected. \
                 Why: it has no string `type` field, so the server cannot tell text from image or audio. \
                 How: add a `type` of {SUPPORTED_CONTENT_PART_TYPES}."
            )
        })?
        .to_string();
    let shape = match part_type.as_str() {
        "text" => "{\"type\": \"text\", \"text\": \"...\"}",
        "image_url" => {
            "{\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,...\" | \"https://...\"}}"
        }
        "input_audio" => {
            "{\"type\": \"input_audio\", \"input_audio\": {\"data\": \"<base64>\", \"format\": \"wav\"}}"
        }
        "tool_reference" => "{\"type\": \"tool_reference\", \"name\": \"request_function_name\"}",
        other => {
            return Err(format!(
                "What: chat message content part {index} was rejected. \
                 Why: its `type` is \"{other}\", which this server does not implement. \
                 How: use a supported part type: {SUPPORTED_CONTENT_PART_TYPES}."
            ));
        }
    };
    serde_json::from_value(value).map_err(|error| {
        format!(
            "What: chat message content part {index} (type \"{part_type}\") was rejected. \
             Why: {error}. \
             How: send it as {shape}."
        )
    })
}

impl ChatMessageContent {
    pub(crate) fn text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    ChatMessageContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect(),
        }
    }

    pub(crate) fn has_tool_references(&self) -> bool {
        matches!(self, Self::Parts(parts) if parts.iter().any(|part| matches!(part, ChatMessageContentPart::ToolReference { .. })))
    }

    pub(crate) fn template_content(
        &self,
        image_placeholder: Option<&str>,
    ) -> anyhow::Result<onnx_genai_model_io::TemplateContent> {
        use onnx_genai_model_io::{TemplateContent, TemplateContentPart};
        if !self.has_tool_references() {
            return self.render(image_placeholder).map(TemplateContent::Text);
        }
        let Self::Parts(parts) = self else {
            return self.render(image_placeholder).map(TemplateContent::Text);
        };
        Ok(TemplateContent::Parts(
            parts
                .iter()
                .filter_map(|part| match part {
                    ChatMessageContentPart::Text { text } => {
                        Some(TemplateContentPart::Text { text: text.clone() })
                    }
                    ChatMessageContentPart::ToolReference { name } => {
                        Some(TemplateContentPart::ToolReference { name: name.clone() })
                    }
                    ChatMessageContentPart::ImageUrl { .. } => image_placeholder
                        .map(|text| TemplateContentPart::MediaMarker { text: text.into() }),
                    ChatMessageContentPart::InputAudio { .. } => None,
                })
                .collect(),
        ))
    }

    /// Render the parts as prompt text, writing `image_placeholder` wherever an
    /// image sits.
    ///
    /// OpenAI content parts are ordered, and that order carries meaning: in
    /// "compare [A] with [B]" the images belong where they are written.
    /// Dropping them and re-attaching the placeholders elsewhere would silently
    /// re-associate the text with the wrong picture, so each image is rendered
    /// in place. Without a placeholder (a model with no image contract) the
    /// parts are dropped as before — the request is rejected shortly after.
    pub(crate) fn render(&self, image_placeholder: Option<&str>) -> anyhow::Result<String> {
        anyhow::ensure!(
            !self.has_tool_references(),
            "tool_reference content requires a model-authored chat template that renders typed references; provide a template instead of a plain prompt"
        );
        Ok(match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    ChatMessageContentPart::Text { text } => Some(text.as_str()),
                    ChatMessageContentPart::ImageUrl { .. } => image_placeholder,
                    ChatMessageContentPart::InputAudio { .. }
                    | ChatMessageContentPart::ToolReference { .. } => None,
                })
                .collect::<Vec<_>>()
                .join(""),
        })
    }

    pub(crate) fn image_urls(&self) -> impl Iterator<Item = &str> {
        match self {
            Self::Text(_) => [].as_slice(),
            Self::Parts(parts) => parts.as_slice(),
        }
        .iter()
        .filter_map(|part| match part {
            ChatMessageContentPart::ImageUrl { image_url } => Some(image_url.url.as_str()),
            ChatMessageContentPart::Text { .. }
            | ChatMessageContentPart::InputAudio { .. }
            | ChatMessageContentPart::ToolReference { .. } => None,
        })
    }

    pub(crate) fn input_audio(&self) -> impl Iterator<Item = &InputAudio> {
        match self {
            Self::Text(_) => [].as_slice(),
            Self::Parts(parts) => parts.as_slice(),
        }
        .iter()
        .filter_map(|part| match part {
            ChatMessageContentPart::InputAudio { input_audio } => Some(input_audio),
            ChatMessageContentPart::Text { .. }
            | ChatMessageContentPart::ImageUrl { .. }
            | ChatMessageContentPart::ToolReference { .. } => None,
        })
    }
}

impl From<String> for ChatMessageContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ChatMessageContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
    InputAudio { input_audio: InputAudio },
    ToolReference { name: String },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ImageUrl {
    pub url: String,
    /// OpenAI's fidelity hint (`auto`, `low`, `high`). Accepted for client
    /// compatibility but not acted on: how an image is resized and tiled is
    /// declared by the model package's `preprocessing.image` program, never
    /// chosen by the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InputAudio {
    pub data: String,
    /// Client container/encoding label; content autodetection selects the decoder.
    pub format: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum TranscriptResponse {
    #[serde(rename = "transcript.text.delta")]
    Delta { delta: String },
    #[serde(rename = "transcript.text.done")]
    Done {
        text: String,
        usage: TranscriptTokenUsage,
    },
}
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "tokens")]
pub struct TranscriptTokenUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
    pub input_tokens_details: TranscriptInputTokenDetails,
}
#[derive(Debug, Serialize)]
pub struct TranscriptInputTokenDetails {
    pub cached_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_frames: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ChatMessageToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ChatMessageToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct ChatMessageToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatTool {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ChatToolFunction,
}

impl<'de> Deserialize<'de> for ChatTool {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut wire = serde_json::Value::deserialize(deserializer)?;
        let object = wire.as_object_mut().ok_or_else(|| {
            D::Error::custom(
                "each tool must be an object with type=function and a function definition",
            )
        })?;
        let sibling = object.remove("defer_loading");
        let function = object.get_mut("function").and_then(serde_json::Value::as_object_mut).ok_or_else(|| D::Error::custom(
            "tools.function must be an object containing the function name and optional parameters"
        ))?;
        let from_function = function.contains_key("defer_loading");
        if let Some(value) = function.get("defer_loading").or(sibling.as_ref()) {
            let field = if from_function {
                "tools.function.defer_loading"
            } else {
                "tools.defer_loading"
            };
            if !value.is_boolean() {
                return Err(D::Error::custom(format!(
                    "{field} must be a boolean, received {}; use true or false",
                    json_kind(value)
                )));
            }
        }
        if !from_function && let Some(value) = sibling {
            function.insert("defer_loading".into(), value);
        }
        #[derive(Deserialize)]
        struct CanonicalTool {
            #[serde(rename = "type")]
            kind: String,
            function: ChatToolFunction,
        }
        let parsed: CanonicalTool = serde_path_to_error::deserialize(wire).map_err(|error| {
            D::Error::custom(format!(
                "invalid tool definition at {}: {}",
                error.path(),
                error.inner()
            ))
        })?;
        Ok(Self {
            kind: parsed.kind,
            function: parsed.function,
        })
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatToolFunction {
    pub name: String,
    /// Deferred definitions remain available to the model-authored template;
    /// discovery and execution belong to the external harness.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub defer_loading: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Mode(ToolChoiceMode),
    Specific(ToolChoiceSpecific),
}

#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoiceMode {
    Auto,
    None,
    Required,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolChoiceSpecific {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolChoiceFunction,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolChoiceFunction {
    pub name: String,
}

/// Resolved response constraint; wire wrappers do not change schema semantics.
#[derive(Debug, Clone)]
pub enum ResponseFormat {
    Text,
    JsonObject { schema: Option<JsonSchemaDocument> },
    JsonSchema { schema: JsonSchemaDocument },
}

/// JSON Schema documents are objects or booleans, never arbitrary JSON values.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(untagged)]
pub enum JsonSchemaDocument {
    Boolean(bool),
    Object(serde_json::Map<String, serde_json::Value>),
}

impl<'de> Deserialize<'de> for JsonSchemaDocument {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        Self::from_value(serde_json::Value::deserialize(deserializer)?)
            .map_err(|error| D::Error::custom(format!("json_schema: {error}")))
    }
}

impl JsonSchemaDocument {
    fn from_value(value: serde_json::Value) -> Result<Self, &'static str> {
        match value {
            serde_json::Value::Bool(value) => Ok(Self::Boolean(value)),
            serde_json::Value::Object(object) => Ok(Self::Object(object)),
            _ => Err("JSON Schema must be an object or boolean; supply a JSON Schema document"),
        }
    }

    /// Startup sampler callbacks compile the authored schema directly. Chat
    /// wire conversion applies its separate empty-object policy below.
    pub(crate) fn into_raw_value(self) -> serde_json::Value {
        match self {
            Self::Boolean(value) => serde_json::Value::Bool(value),
            Self::Object(object) => serde_json::Value::Object(object),
        }
    }

    pub(crate) fn resolved_value(&self) -> serde_json::Value {
        match self {
            Self::Boolean(value) => serde_json::Value::Bool(*value),
            Self::Object(object) if object.is_empty() => serde_json::json!({"type":"object"}),
            Self::Object(object) => serde_json::Value::Object(object.clone()),
        }
    }
}

impl<'de> Deserialize<'de> for ResponseFormat {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        use serde_json::Value;
        let mut object = serde_json::Map::<String, Value>::deserialize(deserializer)?;
        let kind = match object.remove("type") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(kind)) => kind,
            Some(_) => {
                return Err(D::Error::custom(
                    "response_format.type must be a string; choose text, json_object or json_schema",
                ));
            }
        };
        let is_object = kind == "json_object";
        let schema = match kind.as_str() {
            "" | "text" => return Ok(Self::Text),
            "json_object" => object.remove("schema"),
            "json_schema" => match object.remove("json_schema") {
                Some(Value::Object(mut wrapper)) => wrapper.remove("schema"),
                Some(Value::Null) => None,
                Some(_) => {
                    return Err(D::Error::custom(
                        "response_format.json_schema must be an object containing schema; use the nested wrapper or response_format.schema",
                    ));
                }
                None => object.remove("schema"),
            },
            _ => {
                return Err(D::Error::custom(format!(
                    "unsupported response_format.type {kind:?}; choose text, json_object or json_schema"
                )));
            }
        };
        if is_object && schema.is_none() {
            return Ok(Self::JsonObject { schema: None });
        }
        let schema = match schema {
            None | Some(Value::Null) => JsonSchemaDocument::Object(Default::default()),
            Some(value) => JsonSchemaDocument::from_value(value)
                .map_err(|error| D::Error::custom(format!("response_format schema: {error}")))?,
        };
        Ok(if is_object {
            Self::JsonObject {
                schema: Some(schema),
            }
        } else {
            Self::JsonSchema { schema }
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopInput {
    One(String),
    Many(Vec<String>),
}

impl StopInput {
    pub(crate) fn into_texts(self) -> Vec<String> {
        match self {
            Self::One(value) => vec![value],
            Self::Many(values) => values,
        }
    }

    pub(crate) fn into_sequences(self) -> Vec<StopSequence> {
        self.into_texts()
            .into_iter()
            .map(StopSequence::Text)
            .collect()
    }
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<serde_json::Value>,
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_token_count: Option<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub workflow_outputs: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub finish_reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
    pub logprobs: Option<ChatLogprobs>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatLogprobs {
    pub content: Vec<ChatTokenLogprob>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatTokenLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<ChatTopLogprob>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatTopLogprob {
    pub token: String,
    pub logprob: f32,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct CompletionResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub timings: Option<serde_json::Value>,
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub workflow_outputs: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub finish_reason: &'static str,
    pub logprobs: Option<CompletionLogprobs>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionLogprobs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<f32>,
    pub top_logprobs: Vec<BTreeMap<String, f32>>,
    pub text_offset: Vec<usize>,
}

pub(crate) const DEFAULT_REPEAT_LAST_N: i64 = 64;
fn default_repeat_last_n() -> i64 {
    DEFAULT_REPEAT_LAST_N
}
fn default_adaptive_target() -> f32 {
    -1.0
}
fn default_adaptive_decay() -> f32 {
    0.9
}
fn default_top_n_sigma() -> f32 {
    -1.0
}
fn default_typical_p() -> f32 {
    1.0
}
fn default_repetition_penalty() -> f32 {
    1.0
}
fn default_dry_base() -> f32 {
    1.75
}
fn default_dry_allowed_length() -> usize {
    2
}
fn default_mirostat_tau() -> f32 {
    5.0
}
fn default_mirostat_eta() -> f32 {
    0.1
}
fn default_xtc_threshold() -> f32 {
    0.1
}

#[cfg(test)]
mod response_format_tests {
    use super::*;
    use serde_json::{Value, json};
    fn request(fields: Value) -> ChatCompletionRequest {
        let mut value = json!({"messages":[]});
        value
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        serde_json::from_value(value).unwrap()
    }
    fn schema(fields: Value) -> Option<Value> {
        request(fields)
            .response_schema()
            .map(|schema| schema.resolved_value())
    }
    #[test]
    fn response_format_empty_schemas_resolve_to_objects_in_every_wrapper() {
        for fields in [
            json!({"json_schema":{}}),
            json!({"response_format":{"type":"json_object"}}),
            json!({"response_format":{"type":"json_object","schema":{}}}),
            json!({"response_format":{"type":"json_schema"}}),
            json!({"response_format":{"type":"json_schema","schema":{}}}),
            json!({"response_format":{"type":"json_schema","json_schema":{}}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"n","schema":{},"strict":true}}}),
        ] {
            assert_eq!(
                schema(fields.clone()),
                Some(json!({"type":"object"})),
                "{fields}"
            );
        }
        for fields in [
            json!({}),
            json!({"response_format":{}}),
            json!({"response_format":{"type":"text"}}),
        ] {
            assert_eq!(schema(fields), None);
        }
    }
    #[test]
    fn response_format_keeps_boolean_and_explicit_scalar_schemas() {
        for document in [
            json!(true),
            json!(false),
            json!({"type":"integer"}),
            json!({"const":[1,2]}),
        ] {
            for fields in [
                json!({"json_schema":document}),
                json!({"response_format":{"type":"json_object","schema":document}}),
                json!({"response_format":{"type":"json_schema","schema":document}}),
                json!({"response_format":{"type":"json_schema","json_schema":{"schema":document}}}),
            ] {
                assert_eq!(schema(fields.clone()), Some(document.clone()), "{fields}");
            }
        }
    }
    #[test]
    fn response_format_schema_precedence_matches_pinned_chat_conversion() {
        let number = json!({"type":"integer"});
        assert_eq!(
            schema(json!({"json_schema":number,"response_format":{"type":"json_object"}})),
            Some(number.clone())
        );
        assert_eq!(
            schema(json!({"json_schema":number,"response_format":{"type":"text"}})),
            Some(number.clone())
        );
        assert_eq!(
            schema(
                json!({"json_schema":number,"response_format":{"type":"json_object","schema":null}})
            ),
            Some(json!({"type":"object"}))
        );
        assert_eq!(
            schema(
                json!({"json_schema":number,"response_format":{"type":"json_schema","schema":false,"json_schema":{"schema":true}}})
            ),
            Some(json!(true))
        );
        assert_eq!(
            schema(json!({"json_schema":number,"response_format":{"type":"json_schema"}})),
            Some(json!({"type":"object"}))
        );
    }
    #[test]
    fn response_format_rejects_invalid_documents_and_preserves_grammar_guards() {
        for fields in [
            json!({"json_schema":[]}),
            json!({"response_format":{"type":"json_object","schema":1}}),
            json!({"response_format":{"type":"json_schema","schema":"bad"}}),
            json!({"response_format":{"type":"json_schema","json_schema":false}}),
            json!({"response_format":{"type":1}}),
        ] {
            let mut value = json!({"messages":[]});
            value
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            assert!(
                serde_json::from_value::<ChatCompletionRequest>(value).is_err(),
                "{fields}"
            );
        }
        let raw = request(json!({"json_schema":true,"grammar":"root ::= \"x\""}));
        assert!(
            raw.validate_grammar()
                .unwrap_err()
                .to_string()
                .contains("json_schema")
        );
        let lazy = request(
            json!({"json_schema":true,"grammar_lazy":true,"grammar_triggers":[{"type":2,"value":"x"}],"ignore_eos":true}),
        );
        assert!(
            lazy.validate_grammar()
                .unwrap_err()
                .to_string()
                .contains("ignore_eos")
        );
    }
}

#[cfg(test)]
mod continuation_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn continuation_wire_modes_match_upstream_values_and_reject_unknown_forms() {
        for (wire, expected) in [
            (json!(null), ChatContinuation::None),
            (json!(false), ChatContinuation::None),
            (json!(true), ChatContinuation::Auto),
            (json!("content"), ChatContinuation::Content),
            (json!("reasoning_content"), ChatContinuation::Reasoning),
        ] {
            assert_eq!(
                serde_json::from_value::<ChatContinuation>(wire).unwrap(),
                expected
            );
        }
        for wire in [
            json!(1),
            json!([]),
            json!({}),
            json!("auto"),
            json!("CONTENT"),
        ] {
            let error = serde_json::from_value::<ChatContinuation>(wire)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("continue_final_message") && error.contains("reasoning_content"),
                "{error}"
            );
        }
    }
    #[test]
    fn continuation_auto_resolves_content_before_reasoning_without_treating_parts_as_empty_text() {
        let request = |content: serde_json::Value,
                       mode: serde_json::Value|
         -> ChatCompletionRequest {
            serde_json::from_value(json!({"continue_final_message":mode,"messages":[{"role":"assistant","content":content,"reasoning_content":"thought"}]})).unwrap()
        };
        assert_eq!(
            request(json!("answer"), json!(true)).continuation_mode(),
            ChatContinuation::Content
        );
        assert_eq!(
            request(json!(""), json!(true)).continuation_mode(),
            ChatContinuation::Reasoning
        );
        assert_eq!(
            request(json!([]), json!(true)).continuation_mode(),
            ChatContinuation::Reasoning
        );
        assert_eq!(
            request(json!([{"type":"text","text":""}]), json!(true)).continuation_mode(),
            ChatContinuation::Content
        );
        assert_eq!(
            request(json!(""), json!("content")).continuation_mode(),
            ChatContinuation::Content
        );
        assert_eq!(
            request(json!("answer"), json!("reasoning_content")).continuation_mode(),
            ChatContinuation::Reasoning
        );
    }
}

#[cfg(test)]
mod deferred_tool_tests {
    use super::*;
    use serde_json::{Value, json};

    #[test]
    fn deferred_function_flag_wins_and_serializes_one_canonical_boolean() {
        for (function_flag, sibling_flag, expected) in [
            (None, None, false),
            (None, Some(json!(true)), true),
            (None, Some(json!(false)), false),
            (Some(json!(false)), Some(json!(true)), false),
            (Some(json!(true)), Some(json!(false)), true),
            (Some(json!(false)), Some(json!("ignored sibling")), false),
        ] {
            let mut wire = json!({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}});
            if let Some(flag) = function_flag {
                wire["function"]["defer_loading"] = flag;
            }
            if let Some(flag) = sibling_flag {
                wire["defer_loading"] = flag;
            }
            let tool: ChatTool = serde_json::from_value(wire).unwrap();
            assert_eq!(tool.function.defer_loading, expected);
            let canonical = serde_json::to_value(tool).unwrap();
            assert!(canonical.get("defer_loading").is_none());
            assert_eq!(
                canonical["function"].get("defer_loading"),
                expected.then_some(&Value::Bool(true))
            );
        }
    }

    #[test]
    fn active_deferred_flag_rejects_non_boolean_with_field_context() {
        for value in [Value::Null, json!(0), json!("true"), json!([]), json!({})] {
            for at_function in [false, true] {
                let mut wire = json!({"type":"function","function":{"name":"lookup"}});
                if at_function {
                    wire["function"]["defer_loading"] = value.clone();
                    wire["defer_loading"] = json!(false);
                } else {
                    wire["defer_loading"] = value.clone();
                }
                let error = serde_json::from_value::<ChatTool>(wire)
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains(if at_function {
                        "tools.function.defer_loading"
                    } else {
                        "tools.defer_loading"
                    }),
                    "{error}"
                );
                assert!(
                    error.contains("boolean") && error.contains("true or false"),
                    "{error}"
                );
            }
        }
    }
}

#[cfg(test)]
mod reasoning_effort_value_tests {
    use super::*;
    #[test]
    fn declared_effort_values_roundtrip_without_collapsing_off_into_omission() {
        for value in ["off", "minimal", "low", "medium", "high", "xhigh"] {
            let parsed: ReasoningEffort = serde_json::from_value(serde_json::json!(value)).unwrap();
            assert_eq!(parsed.as_str(), value);
            assert_eq!(serde_json::to_value(parsed).unwrap(), value);
            assert_eq!(
                <ReasoningEffort as clap::ValueEnum>::from_str(value, false)
                    .unwrap()
                    .as_str(),
                value
            );
        }
        assert!(
            serde_json::from_value::<Option<ReasoningEffort>>(serde_json::Value::Null)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            serde_json::from_value::<Option<ReasoningEffort>>(serde_json::json!("off")).unwrap(),
            Some(ReasoningEffort::Off)
        ));
        assert!(serde_json::from_value::<ReasoningEffort>(serde_json::json!("none")).is_err());
        assert!(serde_json::from_value::<ReasoningEffort>(serde_json::json!("maximum")).is_err());
    }
}
