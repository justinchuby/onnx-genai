//! Hugging Face chat-template rendering.

use std::borrow::Cow;
use std::fmt;
use std::path::Path;

use minijinja::{Environment, context};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::{ModelIoError, Result};

mod python_values;

const DEFAULT_CHAT_TEMPLATE: &str = r#"{% for message in messages %}{{ message.role }}: {{ message.content }}
{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}"#;

/// A loaded chat template for a model directory.
#[derive(Debug, Clone)]
pub struct ChatTemplate {
    template: String,
    tool_template: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
}

/// Caller-owned bounds for model-authored template execution.
#[derive(Debug, Clone, Copy)]
pub struct TemplateLimits {
    pub max_output_bytes: std::num::NonZeroUsize,
    pub max_operations: std::num::NonZeroU64,
}

/// A configured template output-byte or native VM-operation limit was reached.
/// Syntax, model-template errors and allocator failures remain distinct causes.
#[derive(Debug, thiserror::Error)]
#[error(
    "chat template exceeded configured limits (max_output_bytes={max_output_bytes}, max_operations={max_operations}): {source:#}"
)]
pub struct TemplateLimitError {
    pub max_output_bytes: usize,
    pub max_operations: u64,
    #[source]
    source: minijinja::Error,
}

/// Chat roles understood by common Hugging Face chat templates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
    Other(String),
}

impl ChatRole {
    pub fn as_str(&self) -> &str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::Other(role) => role,
        }
    }
}

impl fmt::Display for ChatRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl From<&str> for ChatRole {
    fn from(value: &str) -> Self {
        match value {
            "system" => Self::System,
            "user" => Self::User,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            other => Self::Other(other.to_string()),
        }
    }
}

impl From<String> for ChatRole {
    fn from(value: String) -> Self {
        Self::from(value.as_str())
    }
}

impl Serialize for ChatRole {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ChatRole {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        String::deserialize(deserializer).map(Self::from)
    }
}

/// Content passed to a model-authored Hugging Face template. References stay
/// typed rather than being concatenated into a string and silently lost.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TemplateContent {
    Text(String),
    Parts(Vec<TemplateContentPart>),
    Blocks(TemplateContentBlocks),
}
/// An explicitly selected assistant-history representation. Its structure is
/// data, not inferred from model identity or delimiters in caller text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateContentBlocks {
    pub blocks: Vec<TemplateAssistantBlock>,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TemplateAssistantBlock {
    Thoughts { text: String },
    Response { text: String },
    ToolCalls { calls: Vec<TemplateFunctionCall> },
    ToolOutputs { outputs: Vec<TemplateToolOutput> },
}
/// One model-declared result in a function-key assistant history block.
/// Call/result association is the block's authored order; no tool executes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateToolOutput {
    pub output: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateFunctionCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: TemplateFunction,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TemplateFunction {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum TemplateContentPart {
    Text {
        text: String,
    },
    /// One structural image slot. No bytes or fetchable locator enter the template.
    Image,
    MediaMarker {
        text: String,
    },
    ToolReference {
        name: String,
    },
}
impl TemplateContent {
    /// Plain prompt paths cannot interpret model-authored tool references.
    pub fn plain_text(&self) -> Result<Cow<'_, str>> {
        match self {
            Self::Text(text) => Ok(Cow::Borrowed(text)),
            Self::Blocks(_) => Err(ModelIoError::InvalidArgument("assistant content.blocks requires its declared chat template; it cannot be flattened into an untyped plain prompt".into())),
            Self::Parts(parts) => {
                let mut text = String::new();
                for part in parts {
                    match part {
                        TemplateContentPart::Text { text: value } | TemplateContentPart::MediaMarker { text: value } => text.push_str(value),
                        TemplateContentPart::Image => return Err(ModelIoError::InvalidArgument("a typed image slot requires a model-authored image template; do not flatten it into text".into())),
                        TemplateContentPart::ToolReference { .. } => return Err(ModelIoError::InvalidArgument("tool_reference content requires a chat template that renders typed references; provide a model-authored template instead of a plain prompt".into())),
                    }
                }
                Ok(Cow::Owned(text))
            }
        }
    }
}

/// A single chat message passed to a Hugging Face chat template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: TemplateContent,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    /// OpenAI's optional message `name`, which tool templates read to label a
    /// tool result with the function that produced it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The assistant tool call this message answers, which tool templates use
    /// to recover the function name when the caller sends no `name`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn new(role: impl Into<ChatRole>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: TemplateContent::Text(content.into()),
            reasoning_content: None,
            tool_calls: None,
            name: None,
            tool_call_id: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Self {
        Self::new(ChatRole::System, content)
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self::new(ChatRole::User, content)
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(ChatRole::Assistant, content)
    }

    pub fn with_content_parts(mut self, parts: Vec<TemplateContentPart>) -> Self {
        self.content = TemplateContent::Parts(parts);
        self
    }

    pub fn with_tool_calls(mut self, tool_calls: Value) -> Self {
        self.tool_calls = Some(tool_calls);
        self
    }

    /// Attach the OpenAI tool-result identity a template needs to name the
    /// function a `tool` message answers.
    pub fn with_tool_result(mut self, name: Option<String>, tool_call_id: Option<String>) -> Self {
        self.name = name;
        self.tool_call_id = tool_call_id;
        self
    }
}

impl ChatTemplate {
    /// The resolved base/default template source this model ships.
    ///
    /// Exposed so a front end can read the conventions a package declares —
    /// reasoning delimiters, for instance — from the model's own data rather
    /// than inferring them from its name.
    pub fn source(&self) -> &str {
        &self.template
    }

    /// The explicit tool-use source, if this package ships a separate variant.
    pub fn tool_source(&self) -> Option<&str> {
        self.tool_template.as_deref()
    }

    /// Attach an alternate tool-use Jinja template (e.g. GGUF
    /// `tokenizer.chat_template.tool_use`) while preserving base template and
    /// special tokens.
    pub fn with_tool_source(mut self, tool_template: impl Into<String>) -> Self {
        let source = tool_template.into();
        if !source.is_empty() {
            self.tool_template = Some(source);
        }
        self
    }

    /// A `ChatTemplate` backed by the built-in default (`DEFAULT_CHAT_TEMPLATE`).
    ///
    /// Model-independent — needs no model directory. Rendering this template is
    /// identical to what [`ChatTemplate::from_model_dir`] yields when a model ships
    /// no `chat_template.jinja` and no `chat_template` in `tokenizer_config.json`:
    /// it emits `role: content` lines plus an optional `assistant:` generation prompt.
    pub fn builtin_default() -> Self {
        Self {
            template: DEFAULT_CHAT_TEMPLATE.to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        }
    }

    /// A `ChatTemplate` backed by an explicit Jinja source, carrying no
    /// `bos_token`/`eos_token` of its own.
    ///
    /// Lets a caller render against a template it already holds — one embedded
    /// in a package manifest, say — instead of a model directory on disk.
    /// Override the rendering program while retaining the package's declared
    /// special tokens. An explicit program also replaces the alternate tool
    /// program, so tool messages use the operator-selected source.
    pub fn with_source_override(&self, template: impl Into<String>) -> Self {
        Self {
            template: template.into(),
            tool_template: None,
            bos_token: self.bos_token.clone(),
            eos_token: self.eos_token.clone(),
        }
    }

    pub fn from_source(template: impl Into<String>) -> Self {
        Self::from_source_with_special_tokens(template, None, None)
    }

    /// Construct from an admitted container's actual template and resolved
    /// boundary-token spellings, without discovering filesystem sidecars.
    pub fn from_source_with_special_tokens(
        template: impl Into<String>,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Self {
        Self {
            template: template.into(),
            tool_template: None,
            bos_token,
            eos_token,
        }
    }

    /// Load `chat_template.jinja` or `tokenizer_config.json` from a model directory.
    ///
    /// A standalone `chat_template.jinja` takes precedence to match ORT-GenAI.
    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        let tokenizer_config = model_dir.join("tokenizer_config.json");
        let tokenizer_config_value = if tokenizer_config.is_file() {
            let text = std::fs::read_to_string(&tokenizer_config)?;
            Some(serde_json::from_str::<Value>(&text).map_err(|err| {
                ModelIoError::InvalidArgument(format!(
                    "invalid JSON in {}: {err}",
                    tokenizer_config.display()
                ))
            })?)
        } else {
            None
        };
        if let Some(template) = Self::from_model_assets(model_dir, tokenizer_config_value.as_ref())?
        {
            return Ok(template);
        }
        let (bos_token, eos_token) = tokenizer_config_value
            .as_ref()
            .map(special_tokens)
            .unwrap_or_default();
        Ok(Self {
            template: DEFAULT_CHAT_TEMPLATE.into(),
            tool_template: None,
            bos_token,
            eos_token,
        })
    }

    /// Load declared single/named templates from one tokenizer-config snapshot.
    /// Independent Jinja assets take precedence over config entries. Absence is
    /// explicit so a caller may choose its own documented fallback formatter.
    pub fn from_model_assets(model_dir: &Path, config: Option<&Value>) -> Result<Option<Self>> {
        let (bos_token, eos_token) = config.map(special_tokens).unwrap_or_default();
        let mut templates = std::collections::BTreeMap::new();
        let base = model_dir.join("chat_template.jinja");
        if let Some(source) = read_optional_template(&base)? {
            templates.insert("default".to_owned(), source);
        }
        let directory = model_dir.join("chat_templates");
        match std::fs::read_dir(&directory) {
            Ok(entries) => {
                for entry in entries {
                    let entry = entry.map_err(|error| template_io_error(&directory, error))?;
                    let path = entry.path();
                    if path
                        .extension()
                        .is_none_or(|extension| extension != "jinja")
                    {
                        continue;
                    }
                    let name=path.file_stem().and_then(|name|name.to_str()).filter(|name|!name.is_empty())
                    .ok_or_else(||ModelIoError::InvalidArgument(format!("chat template {} needs a nonempty UTF-8 name; rename the Jinja file",path.display())))?;
                    let source = std::fs::read_to_string(&path)
                        .map_err(|error| template_io_error(&path, error))?;
                    if templates.insert(name.to_owned(), source).is_some() {
                        return Err(ModelIoError::InvalidArgument(format!(
                            "duplicate chat template name {name:?} in {}; keep one independent Jinja source for this name",
                            model_dir.display()
                        )));
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(template_io_error(&directory, error)),
        }
        if templates.is_empty() {
            let Some(value) = config
                .and_then(|config| config.get("chat_template"))
                .filter(|value| !value.is_null())
            else {
                return Ok(None);
            };
            if let Some(source) = value.as_str() {
                if source.is_empty() {
                    return Ok(None);
                }
                return Ok(Some(Self {
                    template: source.to_owned(),
                    tool_template: None,
                    bos_token,
                    eos_token,
                }));
            }
            let scope = format!(
                "{} chat_template",
                model_dir.join("tokenizer_config.json").display()
            );
            if let Some(map) = value.as_object() {
                for (name, source) in map {
                    insert_named_template(&mut templates, name, source, &scope)?;
                }
            } else if let Some(entries) = value.as_array() {
                for (index, entry) in entries.iter().enumerate() {
                    let entry_scope = format!("{scope}[{index}]");
                    let name=entry.get("name").and_then(Value::as_str).ok_or_else(||ModelIoError::InvalidArgument(format!("{entry_scope}.name must be a nonempty string; declare the template name")))?;
                    let source=entry.get("template").ok_or_else(||ModelIoError::InvalidArgument(format!("{entry_scope}.template must be a Jinja string; provide the named source")))?;
                    insert_named_template(&mut templates, name, source, &entry_scope)?;
                }
            } else {
                return Err(ModelIoError::InvalidArgument(format!(
                    "{scope} must be a Jinja string, name-to-source object or list of name/template objects; repair the declared templates"
                )));
            }
        }
        if templates.values().all(String::is_empty) {
            return Ok(None);
        }
        let template=templates.get("default").filter(|source|!source.is_empty()).or_else(||templates.get("tool_use").filter(|source|!source.is_empty()))
            .ok_or_else(||ModelIoError::InvalidArgument(format!("chat templates in {} need a default or tool_use source; available names are {:?}; provide chat_template.jinja or name the base template default",model_dir.display(),templates.keys().collect::<Vec<_>>())))?.clone();
        Ok(Some(Self {
            template,
            tool_template: templates
                .remove("tool_use")
                .filter(|source| !source.is_empty()),
            bos_token,
            eos_token,
        }))
    }

    /// Render chat messages using this template.
    ///
    /// `tools`, when present, must be a JSON object/array string and is exposed to
    /// templates as the `tools` variable. `add_generation_prompt` is exposed using
    /// the Hugging Face variable name.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<String> {
        self.render_with_reasoning_effort(messages, tools, add_generation_prompt, None)
    }

    /// Render chat messages, selecting how much the model should reason first.
    ///
    /// A reasoning model's template decides how much thinking to request from a
    /// keyword the caller supplies, defaulting to its own (often maximal) value
    /// when none arrives — which is why an agent's turn can otherwise spend its
    /// whole token budget thinking. There are two spellings of that keyword in
    /// the wild, `reasoning_effort` and `reasoning_strength`, for one concept,
    /// so the caller's choice is exposed under both and the template reads
    /// whichever it was authored against.
    pub fn render_with_reasoning_effort(
        &self,
        messages: &[ChatMessage],
        tools: Option<&str>,
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
    ) -> Result<String> {
        self.render_with_kwargs(
            messages,
            tools,
            add_generation_prompt,
            reasoning_effort,
            &Default::default(),
        )
    }

    /// Reject structural variable overrides before rendering or request admission.
    pub fn validate_kwargs(kwargs: &std::collections::BTreeMap<String, Value>) -> Result<()> {
        for key in [
            "messages",
            "tools",
            "add_generation_prompt",
            "bos_token",
            "eos_token",
        ] {
            if kwargs.contains_key(key) {
                return Err(ModelIoError::InvalidArgument(format!(
                    "chat_template_kwargs.{key} is reserved; set the corresponding request field instead"
                )));
            }
        }
        Ok(())
    }

    /// Render additional template variables supplied by a protocol client.
    /// Structural variables remain owned by the renderer.
    pub fn render_with_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&str>,
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
        kwargs: &std::collections::BTreeMap<String, Value>,
    ) -> Result<String> {
        self.render_controlled(
            messages,
            tools,
            add_generation_prompt,
            reasoning_effort,
            kwargs,
            None,
        )
    }

    /// Render an exact metadata-selected tool dialect with its owned typed
    /// history view. Unrelated protocols retain the original borrowing path.
    pub fn render_with_protocol_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&str>,
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
        kwargs: &std::collections::BTreeMap<String, Value>,
        protocol: Option<nxrt_metadata::ToolProtocol>,
    ) -> Result<String> {
        if protocol != Some(nxrt_metadata::ToolProtocol::FunctionKeyJsonV1) {
            return self.render_with_kwargs(
                messages,
                tools,
                add_generation_prompt,
                reasoning_effort,
                kwargs,
            );
        }
        let values = serde_json::to_value(messages).map_err(|error| {
            ModelIoError::InvalidArgument(format!(
                "serialize declared function-key history: {error}"
            ))
        })?;
        let source = values.as_array().ok_or_else(|| {
            ModelIoError::InvalidArgument("function-key message view must be an array".into())
        })?;
        let normalized = nxrt_metadata::tool_protocol::function_key_history_blocks(source)
            .map_err(|error| ModelIoError::InvalidArgument(error.to_string()))?;
        let typed: Vec<ChatMessage> = serde_json::from_value(Value::Array(normalized)).map_err(|error| ModelIoError::InvalidArgument(format!("admit typed function-key assistant history blocks: {error}; preserve declared blocks and function fields")))?;
        self.render_with_kwargs(
            &typed,
            tools,
            add_generation_prompt,
            reasoning_effort,
            kwargs,
        )
    }

    /// Render with explicit byte and interpreter-operation budgets.
    pub fn render_with_limited_kwargs(
        &self,
        messages: &[ChatMessage],
        tools: Option<&str>,
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
        kwargs: &std::collections::BTreeMap<String, Value>,
        limits: TemplateLimits,
    ) -> Result<String> {
        self.render_controlled(
            messages,
            tools,
            add_generation_prompt,
            reasoning_effort,
            kwargs,
            Some(limits),
        )
    }

    fn render_controlled(
        &self,
        messages: &[ChatMessage],
        tools: Option<&str>,
        add_generation_prompt: bool,
        reasoning_effort: Option<&str>,
        kwargs: &std::collections::BTreeMap<String, Value>,
        limits: Option<TemplateLimits>,
    ) -> Result<String> {
        Self::validate_kwargs(kwargs)?;
        let tools = match tools {
            Some(tools) => serde_json::from_str::<Value>(tools).map_err(|err| {
                ModelIoError::InvalidArgument(format!(
                    "invalid tools JSON for chat template: {err}"
                ))
            })?,
            None => Value::Null,
        };

        let mut env = Environment::new();
        if let Some(limits) = limits {
            env.set_fuel(Some(limits.max_operations.get()));
        }
        env.set_syntax(
            minijinja::syntax::SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .map_err(|error| {
                    ModelIoError::InvalidArgument(format!(
                        "cannot configure chat-template syntax: {error}"
                    ))
                })?,
        );
        // Hugging Face chat templates are authored for Jinja2 on Python, so they
        // freely call Python string methods (`startswith`, `endswith`, `split`,
        // `strip`/`lstrip`/`rstrip`, `title`, ...) that minijinja does not expose
        // natively. `minijinja-contrib`'s pycompat callback resolves those method
        // calls; without it real-world templates (e.g. qwen3) fail to render.
        env.set_unknown_method_callback(python_method);
        python_values::install(&mut env);
        env.add_filter("tojson", tojson);
        env.add_filter("replace", python_replace_filter);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        let has_tools=match &tools {
            Value::Null=>false,
            Value::Array(tools)=>!tools.is_empty(),
            Value::Object(tools)=>!tools.is_empty(),
            _=>return Err(ModelIoError::InvalidArgument("chat-template tools must be a JSON array, object or null; provide structured tool definitions".into())),
        };
        let source = if has_tools {
            self.tool_template.as_deref().unwrap_or(&self.template)
        } else {
            &self.template
        };
        let generation_source = normalize_hf_generation(source).map_err(|error| {
            ModelIoError::InvalidArgument(format!(
                "invalid chat-template generation block: {error}"
            ))
        })?;
        let template_source = normalize_hf_jinja(&generation_source);
        let template_source = python_values::normalize(&template_source, env.syntax().clone())
            .map_err(|error| {
                ModelIoError::InvalidArgument(format!(
                    "cannot normalize Python chat-template value semantics: {error}"
                ))
            })?;
        env.add_template("chat", &template_source).map_err(|err| {
            ModelIoError::InvalidArgument(format!("invalid chat template: {err}"))
        })?;
        let template = env.get_template("chat").map_err(|err| {
            ModelIoError::InvalidArgument(format!("invalid chat template: {err}"))
        })?;
        let omit_when_none = source.contains("reasoning_effort is not defined")
            || source.contains("reasoning_strength is not defined");
        let base_context = context! {
            messages => minijinja::value::Serde(messages),
            tools => minijinja::value::Serde(&tools),
            add_generation_prompt => add_generation_prompt,
            bos_token => self.bos_token.as_deref().unwrap_or_default(),
            eos_token => self.eos_token.as_deref().unwrap_or_default(),
            ..minijinja::Value::from(minijinja::value::Serde(kwargs)),
        };
        let context = if reasoning_effort.is_none() && omit_when_none {
            base_context
        } else {
            context! {
                reasoning_effort => reasoning_effort,
                reasoning_strength => reasoning_effort,
                ..base_context,
            }
        };
        if let Some(limits) = limits {
            struct Output {
                bytes: Vec<u8>,
                limit: usize,
                exceeded: bool,
            }
            impl std::io::Write for Output {
                fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                    if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
                        self.exceeded = true;
                        return Err(std::io::Error::other(format!(
                            "template exceeds {} output bytes",
                            self.limit
                        )));
                    }
                    self.bytes
                        .try_reserve(bytes.len())
                        .map_err(std::io::Error::other)?;
                    self.bytes.extend_from_slice(bytes);
                    Ok(bytes.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            let mut output = Output {
                bytes: Vec::new(),
                limit: limits.max_output_bytes.get(),
                exceeded: false,
            };
            template
                .render_captured_to(context, &mut output)
                .map_err(|error| {
                    let limited =
                        output.exceeded || error.kind() == minijinja::ErrorKind::OutOfFuel;
                    let source: Box<dyn std::error::Error + Send + Sync> = if limited {
                        Box::new(TemplateLimitError {
                            max_output_bytes: limits.max_output_bytes.get(),
                            max_operations: limits.max_operations.get(),
                            source: error,
                        })
                    } else {
                        Box::new(error)
                    };
                    ModelIoError::BackendExecution {
                        backend: "Jinja",
                        operation: "render model chat template".into(),
                        source,
                    }
                })?;
            String::from_utf8(output.bytes).map_err(|error| {
                ModelIoError::InvalidArgument(format!(
                    "chat template output is not UTF-8: {error}; repair the template"
                ))
            })
        } else {
            template.render(context).map_err(|err| {
                ModelIoError::InvalidArgument(format!("chat template render failed: {err}"))
            })
        }
    }
}

#[cfg(test)]
mod bounded_template_tests {
    use super::*;
    fn limits(bytes: usize, operations: u64) -> TemplateLimits {
        TemplateLimits {
            max_output_bytes: std::num::NonZeroUsize::new(bytes).unwrap(),
            max_operations: std::num::NonZeroU64::new(operations).unwrap(),
        }
    }
    #[test]
    fn replacement_growth_is_rejected_inside_the_callback_before_returning_a_value() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };
        for (content, expression) in [
            ("a".repeat(256), "content.replace('a', replacement)"),
            (
                "a".repeat(256),
                "content.replace('a', replacement, count=64)",
            ),
            (
                "é🦀".repeat(128),
                "content.replace('', replacement, count=64)",
            ),
        ] {
            let refused_inside_callback = Arc::new(AtomicBool::new(false));
            let observed = Arc::clone(&refused_inside_callback);
            let mut env = minijinja::Environment::new();
            env.set_fuel(Some(64));
            env.set_unknown_method_callback(move |state, value, method, args| {
                let result = python_method(state, value, method, args);
                observed.store(
                    result
                        .as_ref()
                        .is_err_and(|error| error.kind() == minijinja::ErrorKind::OutOfFuel),
                    Ordering::Relaxed,
                );
                result
            });
            let source = format!("{{{{ {expression} | length }}}}");
            env.add_template("growth", &source).unwrap();
            let error = env
                .get_template("growth")
                .unwrap()
                .render(minijinja::context!(
                    content => content, replacement => "x".repeat(128),
                ))
                .unwrap_err();
            assert_eq!(
                error.kind(),
                minijinja::ErrorKind::OutOfFuel,
                "{expression}"
            );
            // A later VM result-size failure also returns OutOfFuel, but would
            // leave this false: the expanded string had already been returned.
            assert!(
                refused_inside_callback.load(Ordering::Relaxed),
                "{expression}"
            );
        }
        let kwargs = std::collections::BTreeMap::from([
            ("content".into(), serde_json::json!("a".repeat(256))),
            ("replacement".into(), serde_json::json!("x".repeat(128))),
        ]);
        let template = ChatTemplate::from_source(
            "{{ content | replace('a', replacement, count=64) | length }}",
        );
        let error = template
            .render_with_limited_kwargs(&[], None, false, None, &kwargs, limits(64, 64))
            .unwrap_err()
            .to_string();
        assert!(error.to_lowercase().contains("fuel"), "{error}");
        let template = ChatTemplate::from_source("{{ 'é🦀'.replace('', 'x', count=2) }}");
        assert_eq!(
            template
                .render_with_limited_kwargs(
                    &[],
                    None,
                    false,
                    None,
                    &Default::default(),
                    limits(32, 100)
                )
                .unwrap(),
            "xéx🦀"
        );
    }
    #[test]
    fn bounded_template_enforces_rendered_bytes_and_interpreter_fuel() {
        let template = ChatTemplate::from_source("{% for i in range(1000) %}word{% endfor %}");
        let error = template
            .render_with_limited_kwargs(
                &[],
                None,
                false,
                None,
                &Default::default(),
                limits(32, 10000),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("max_output_bytes=32"), "{error}");
        let template = ChatTemplate::from_source(
            "{% for i in range(1000) %}{% set a = i + 1 %}{% endfor %}done",
        );
        let error = template
            .render_with_limited_kwargs(
                &[],
                None,
                false,
                None,
                &Default::default(),
                limits(100, 10),
            )
            .unwrap_err()
            .to_string();
        assert!(error.contains("max_operations=10"), "{error}");
        assert!(error.to_lowercase().contains("fuel"), "{error}");
        let template = ChatTemplate::from_source("{{ greeting }}");
        let kwargs =
            std::collections::BTreeMap::from([("greeting".into(), serde_json::json!("你好"))]);
        assert_eq!(
            template
                .render_with_limited_kwargs(&[], None, false, None, &kwargs, limits(6, 100))
                .unwrap(),
            "你好"
        );
        assert!(
            template
                .render_with_limited_kwargs(&[], None, false, None, &kwargs, limits(5, 100))
                .is_err()
        );
    }
}

#[derive(Debug, thiserror::Error)]
#[error(
    "read chat template asset {path}: {source}; check the asset path, UTF-8 encoding and read permissions"
)]
struct TemplateAssetReadError {
    path: std::path::PathBuf,
    #[source]
    source: std::io::Error,
}
fn template_io_error(path: &Path, error: std::io::Error) -> ModelIoError {
    std::io::Error::new(
        error.kind(),
        TemplateAssetReadError {
            path: path.to_owned(),
            source: error,
        },
    )
    .into()
}
fn read_optional_template(path: &Path) -> Result<Option<String>> {
    match std::fs::read_to_string(path) {
        Ok(source) => Ok(Some(source)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(template_io_error(path, error)),
    }
}
fn insert_named_template(
    templates: &mut std::collections::BTreeMap<String, String>,
    name: &str,
    source: &Value,
    scope: &str,
) -> Result<()> {
    if name.trim().is_empty() {
        return Err(ModelIoError::InvalidArgument(format!(
            "{scope} template name must not be empty; give each source a unique name"
        )));
    }
    let source = source.as_str().ok_or_else(|| {
        ModelIoError::InvalidArgument(format!(
            "{scope} template {name:?} must contain a Jinja string; repair its source"
        ))
    })?;
    if templates
        .insert(name.to_owned(), source.to_owned())
        .is_some()
    {
        return Err(ModelIoError::InvalidArgument(format!(
            "{scope} duplicates template {name:?}; keep one source per name"
        )));
    }
    Ok(())
}

/// HF generation blocks mark assistant-mask spans; this renderer returns text.
/// Rewrite real lexer statements only. Track the original block kinds so that
/// replacing generation with an always-true if cannot hide crossed delimiters.
fn normalize_hf_generation(source: &str) -> std::result::Result<Cow<'_, str>, minijinja::Error> {
    use minijinja::machinery::{Token, tokenize};
    if !source.contains("generation") {
        return Ok(Cow::Borrowed(source));
    }
    let mut tokens = tokenize(source, false, Default::default());
    let mut output = None::<String>;
    let mut copied = 0;
    let mut blocks = Vec::new();
    while let Some(token) = tokens.next() {
        if !matches!(token?.0, Token::BlockStart) {
            continue;
        }
        let Some(keyword) = tokens.next() else { break };
        let (Token::Ident(name), span) = keyword? else {
            continue;
        };
        let mut arguments = 0;
        let mut assignment = false;
        let mut nesting = 0usize;
        let mut complete = false;
        for token in tokens.by_ref() {
            let (token, _) = token?;
            if matches!(token, Token::BlockEnd) {
                complete = true;
                break;
            }
            assignment |= nesting == 0 && matches!(token, Token::Assign);
            match token {
                Token::ParenOpen | Token::BracketOpen | Token::BraceOpen => nesting += 1,
                Token::ParenClose | Token::BracketClose | Token::BraceClose => {
                    nesting = nesting.saturating_sub(1)
                }
                _ => {}
            }
            arguments += 1;
        }
        if !complete {
            break;
        }
        let replacement = match name {
            "generation" if arguments == 0 => Some("if true"),
            "endgeneration" if arguments == 0 => Some("endif"),
            _ => None,
        };
        if matches!(name, "else" | "elif") && blocks.last() == Some(&"generation") {
            return Err(minijinja::Error::new(
                minijinja::ErrorKind::SyntaxError,
                "chat-template generation is a transparent block and does not accept else/elif; use an explicit if block",
            ));
        }
        if name.starts_with("end") {
            let expected = name.strip_prefix("end").unwrap();
            if blocks.pop() != Some(expected) {
                return Err(minijinja::Error::new(
                    minijinja::ErrorKind::SyntaxError,
                    format!(
                        "mismatched chat-template block {name:?} at byte {}; close its original opening block first",
                        span.start_offset
                    ),
                ));
            }
        } else if matches!(
            name,
            "generation"
                | "if"
                | "for"
                | "with"
                | "filter"
                | "block"
                | "macro"
                | "call"
                | "autoescape"
        ) || (name == "set" && !assignment)
        {
            blocks.push(name);
        }
        if let Some(replacement) = replacement {
            let start = span.start_offset as usize;
            let end = span.end_offset as usize;
            let text = output.get_or_insert_with(|| String::with_capacity(source.len()));
            text.push_str(&source[copied..start]);
            text.push_str(replacement);
            copied = end;
        }
    }
    if blocks.contains(&"generation") {
        return Err(minijinja::Error::new(
            minijinja::ErrorKind::SyntaxError,
            "chat-template generation block has no matching endgeneration; close the block",
        ));
    }
    Ok(match output {
        Some(mut text) => {
            text.push_str(&source[copied..]);
            Cow::Owned(text)
        }
        None => Cow::Borrowed(source),
    })
}

/// Parenthesize the single-keyword conditional form emitted by some Hugging
/// Face templates, such as `namespace(name=value if value else '')`.
///
/// Jinja2 accepts that expression directly. MiniJinja parses the `if` as a new
/// call argument unless the conditional value is parenthesized.
fn normalize_hf_jinja(template: &str) -> Cow<'_, str> {
    let mut normalized = None::<String>;
    let mut copied = 0;
    let mut search_from = 0;

    while let Some(relative_start) = template[search_from..].find("namespace(") {
        let start = search_from + relative_start;
        let body_start = start + "namespace(".len();
        let Some(relative_end) = template[body_start..].find(')') else {
            break;
        };
        let end = body_start + relative_end;
        let body = &template[body_start..end];
        let Some((name, value)) = body.split_once('=') else {
            search_from = end + 1;
            continue;
        };
        let name = name.trim();
        let value = value.trim();
        let is_single_keyword = !name.is_empty()
            && name
                .chars()
                .all(|character| character == '_' || character.is_ascii_alphanumeric())
            && !value.contains(',');
        let is_unparenthesized_conditional = value.contains(" if ")
            && value.contains(" else ")
            && !(value.starts_with('(') && value.ends_with(')'));
        if !is_single_keyword || !is_unparenthesized_conditional {
            search_from = end + 1;
            continue;
        }

        let output = normalized.get_or_insert_with(|| String::with_capacity(template.len() + 2));
        output.push_str(&template[copied..body_start]);
        output.push_str(name);
        output.push_str("=(");
        output.push_str(value);
        output.push_str("))");
        copied = end + 1;
        search_from = end + 1;
    }

    match normalized {
        Some(mut normalized) => {
            normalized.push_str(&template[copied..]);
            Cow::Owned(normalized)
        }
        None => Cow::Borrowed(template),
    }
}

fn special_tokens(config: &Value) -> (Option<String>, Option<String>) {
    (
        special_token(config, "bos_token"),
        special_token(config, "eos_token"),
    )
}

fn special_token(config: &Value, key: &str) -> Option<String> {
    let value = config.get(key)?;
    value
        .as_str()
        .or_else(|| value.get("content").and_then(Value::as_str))
        .map(ToString::to_string)
}

fn raise_exception(message: String) -> std::result::Result<(), minijinja::Error> {
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        message,
    ))
}

/// Format current UTC timestamp for Hugging Face chat templates calling
/// `strftime_now(...)` (e.g. SmolLM3, Llama 3.1/3.2/3.3).
fn strftime_now(format: String) -> String {
    let dur = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    format_strftime_utc(&format, dur.as_secs(), dur.subsec_micros())
}

fn format_strftime_utc(format: &str, secs: u64, micros: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    // Howard Hinnant's civil-from-days algorithm (UTC, 1970-01-01 = day 0, Thursday).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy_mar = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy_mar + 2) / 153;
    let day = doy_mar - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as usize;
    let year = y + i64::from(month <= 2);
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    const CUM_DAYS: [u64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let day_of_year = CUM_DAYS[month - 1] + day + u64::from(is_leap && month > 2);
    let weekday = (days + 4).rem_euclid(7) as usize; // 0 = Sunday
    let hour12 = match hour % 12 {
        0 => 12,
        h => h,
    };
    let am_pm = if hour < 12 { "AM" } else { "PM" };
    const MONTHS_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MONTHS_LONG: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS_SHORT: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const DAYS_LONG: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let mut out = String::with_capacity(format.len() + 16);
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c == '%' {
            match chars.next() {
                Some('Y') => out.push_str(&format!("{year:04}")),
                Some('y') => out.push_str(&format!("{:02}", year.rem_euclid(100))),
                Some('m') => out.push_str(&format!("{month:02}")),
                Some('d') => out.push_str(&format!("{day:02}")),
                Some('e') => out.push_str(&format!("{day:2}")),
                Some('j') => out.push_str(&format!("{day_of_year:03}")),
                Some('b') | Some('h') => out.push_str(MONTHS_SHORT[month - 1]),
                Some('B') => out.push_str(MONTHS_LONG[month - 1]),
                Some('H') => out.push_str(&format!("{hour:02}")),
                Some('k') => out.push_str(&format!("{hour:2}")),
                Some('I') => out.push_str(&format!("{hour12:02}")),
                Some('l') => out.push_str(&format!("{hour12:2}")),
                Some('p') => out.push_str(am_pm),
                Some('M') => out.push_str(&format!("{minute:02}")),
                Some('S') => out.push_str(&format!("{second:02}")),
                Some('a') => out.push_str(DAYS_SHORT[weekday]),
                Some('A') => out.push_str(DAYS_LONG[weekday]),
                Some('w') => out.push_str(&format!("{weekday}")),
                Some('u') => out.push_str(&format!("{}", if weekday == 0 { 7 } else { weekday })),
                Some('f') => out.push_str(&format!("{micros:06}")),
                Some('D') => {
                    out.push_str(&format!("{month:02}/{day:02}/{:02}", year.rem_euclid(100)))
                }
                Some('F') => out.push_str(&format!("{year:04}-{month:02}-{day:02}")),
                Some('T') | Some('X') => {
                    out.push_str(&format!("{hour:02}:{minute:02}:{second:02}"))
                }
                Some('x') => {
                    out.push_str(&format!("{month:02}/{day:02}/{:02}", year.rem_euclid(100)))
                }
                Some('c') => out.push_str(&format!(
                    "{} {} {day:2} {hour:02}:{minute:02}:{second:02} {year:04}",
                    DAYS_SHORT[weekday],
                    MONTHS_SHORT[month - 1],
                )),
                Some('Z') => out.push_str("UTC"),
                Some('z') => out.push_str("+0000"),
                Some('%') => out.push('%'),
                Some(other) => {
                    out.push('%');
                    out.push(other);
                }
                None => out.push('%'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Keep Python's positional-only old/new and optional positional-or-keyword
/// count semantics, Python Unicode strip and upstream keyword rules. Delegate other
/// methods to the canonical contrib implementation.
fn python_method(
    state: &mut minijinja::State<'_, '_>,
    value: &minijinja::Value,
    method: &str,
    args: &[minijinja::Value],
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    use minijinja::value::{Kwargs, from_args};
    if let Some(text) = value
        .as_str()
        .filter(|_| matches!(method, "strip" | "lstrip" | "rstrip"))
    {
        return python_strip_method(text, method, args);
    }
    let Some(text) = value.as_str().filter(|_| method == "replace") else {
        return minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args);
    };
    let (positional_args, kwargs): (&[minijinja::Value], Kwargs) = from_args(args)?;
    let (old, new): (&str, &str) = from_args(&positional_args[..positional_args.len().min(2)])?;
    let count = replacement_count(
        &positional_args[positional_args.len().min(2)..],
        &kwargs,
        false,
    )?;
    Ok(minijinja::Value::from(replace_literal(
        state, text, old, new, count,
    )?))
}

fn python_strip_method(
    text: &str,
    method: &str,
    args: &[minijinja::Value],
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    use minijinja::value::{Kwargs, from_args};
    let (positional, kwargs): (&[minijinja::Value], Kwargs) = from_args(args)?;
    let (chars,): (Option<&minijinja::Value>,) = from_args(positional)?;
    if !positional.is_empty() && kwargs.has("chars") {
        return Err(minijinja::Error::new(
            minijinja::ErrorKind::TooManyArguments,
            format!(
                "str.{method} chars was supplied both positionally and by keyword; provide one chars argument"
            ),
        ));
    }
    let chars = if kwargs.has("chars") {
        Some(kwargs.get::<&minijinja::Value>("chars")?)
    } else {
        chars
    };
    kwargs.assert_all_used()?;
    let chars = match chars {
        None => None,
        Some(value) if value.is_none() => None,
        Some(value) => Some(value.as_str().ok_or_else(|| {
            minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                format!("str.{method} chars must be a string or None; provide a character set or omit chars for Python whitespace"),
            )
        })?),
    };
    // Python includes the four ASCII information separators U+001C..U+001F,
    // which Rust's Unicode White_Space predicate intentionally excludes.
    let matches = |c: char| match chars {
        Some(chars) => chars.contains(c),
        None => matches!(c,
            '\u{0009}'..='\u{000d}' | '\u{001c}'..='\u{0020}' |
            '\u{0085}' | '\u{00a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}' |
            '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}'),
    };
    let stripped = match method {
        "lstrip" => text.trim_start_matches(matches),
        "rstrip" => text.trim_end_matches(matches),
        _ => text.trim_matches(matches),
    };
    Ok(minijinja::Value::from(stripped))
}

// Keep MiniJinja's string conversion and the filter's String result/safety
// semantics. Chat templates disable HTML autoescaping; count=None follows
// Jinja 3.1.6 do_replace's unlimited default, unlike the Python string method.
fn python_replace_filter(
    state: &mut minijinja::State<'_, '_>,
    text: minijinja::value::StringInput<'_>,
    old: minijinja::value::StringInput<'_>,
    new: minijinja::value::StringInput<'_>,
    args: minijinja::value::Rest<minijinja::value::ValueOrKwargs>,
) -> std::result::Result<String, minijinja::Error> {
    use minijinja::value::{Kwargs, from_args};
    let args = args.into_values();
    let (positional, kwargs): (&[minijinja::Value], Kwargs) = from_args(&args)?;
    let count = replacement_count(positional, &kwargs, true)?;
    if count < 0 {
        return minijinja::filters::replace(state, text, old, new).map(|value| value.to_string());
    }
    replace_literal(state, text.as_str(), old.as_str(), new.as_str(), count)
}

fn replacement_count(
    positional: &[minijinja::Value],
    kwargs: &minijinja::value::Kwargs,
    none_is_all: bool,
) -> std::result::Result<i64, minijinja::Error> {
    use minijinja::value::from_args;
    let positional = if positional.is_empty() {
        None
    } else {
        Some(from_args::<(&minijinja::Value,)>(positional)?.0)
    };
    if positional.is_some() && kwargs.has("count") {
        return Err(minijinja::Error::new(
            minijinja::ErrorKind::TooManyArguments,
            "replace count was supplied both positionally and by keyword; provide one count",
        ));
    }
    let keyword = if kwargs.has("count") {
        Some(kwargs.get::<&minijinja::Value>("count")?)
    } else {
        None
    };
    kwargs.assert_all_used()?;
    match positional.or(keyword) {
        None => Ok(-1),
        Some(value) if none_is_all && value.is_none() => Ok(-1),
        Some(value) => python_replace_count(value),
    }
}

fn replace_literal(
    state: &minijinja::State<'_, '_>,
    text: &str,
    old: &str,
    new: &str,
    count: i64,
) -> std::result::Result<String, minijinja::Error> {
    let maximum = usize::try_from(count).unwrap_or(usize::MAX);
    if new.len() > old.len() {
        // Count actual non-overlapping UTF-8 matches, including character
        // boundaries for an empty pattern, without allocating the result.
        let growth = text
            .matches(old)
            .take(maximum)
            .count()
            .checked_mul(new.len() - old.len())
            .filter(|growth| {
                text.len().checked_add(*growth).is_some_and(|bytes| {
                    std::alloc::Layout::array::<u8>(bytes).is_ok()
                })
            })
            .ok_or_else(|| minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                "literal replacement exceeds the host address range; reduce the input, replacement or count",
            ))?;
        // Match contrib's pre-allocation charge: the VM's later result-size
        // charge alone cannot stop an oversized intermediate allocation.
        state.consume_fuel(u64::try_from(growth / 64).unwrap_or(u64::MAX))?;
    }
    Ok(if count < 0 {
        text.replace(old, new)
    } else {
        // A count beyond this platform's address space replaces every possible
        // occurrence, just as Python does; never truncate it by casting.
        text.replacen(old, new, maximum)
    })
}

fn python_replace_count(value: &minijinja::Value) -> std::result::Result<i64, minijinja::Error> {
    if value.kind() == minijinja::value::ValueKind::Bool {
        return Ok(i64::from(value.is_true()));
    }
    if !value.is_integer() {
        return Err(minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "str.replace count must be an integer (or bool), not a float, string or None; provide an integer count",
        ));
    }
    minijinja::value::from_args::<(i64,)>(std::slice::from_ref(value))
        .map(|(count,)| count)
        .map_err(|error| minijinja::Error::new(error.kind(),
            "replace count exceeds the supported signed 64-bit integer range; provide an integer from -9223372036854775808 to 9223372036854775807")
            .with_source(error))
}

/// `tojson` that emits plain JSON, the way Hugging Face chat templates expect.
///
/// MiniJinja's built-in filter escapes `<`, `>` and `&` as `\u003c`, `\u003e`
/// and `\u0026` so the output is safe to embed in HTML, and writes compact
/// `{"a":1}` separators. A chat prompt is not HTML: Transformers registers a
/// `tojson` backed by `json.dumps`, and llama.cpp mirrors it, so a tool schema
/// containing those characters -- which any shell or glob tool description has
/// -- reaches the model verbatim and spaced there but mangled here. Models
/// trained on the unescaped form can then fail to recognize their own tool
/// definitions and never stop reasoning.
///
/// This matches `json.dumps`: unescaped text, `", "` / `": "` separators when
/// compact, and the document's own key order (serde_json is built with
/// `preserve_order`).
fn tojson(
    value: minijinja::Value,
    kwargs: minijinja::value::Kwargs,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    let indent: Option<usize> = kwargs.get("indent")?;
    kwargs.assert_all_used()?;
    let to_error = |err: serde_json::Error| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "cannot serialize to JSON",
        )
        .with_source(err)
    };
    let mut buffer = Vec::new();
    match indent {
        Some(indent) => {
            let indent = " ".repeat(indent);
            let formatter = serde_json::ser::PrettyFormatter::with_indent(indent.as_bytes());
            let mut serializer = serde_json::Serializer::with_formatter(&mut buffer, formatter);
            serde::Serialize::serialize(&value, &mut serializer).map_err(to_error)?;
        }
        None => {
            let mut serializer =
                serde_json::Serializer::with_formatter(&mut buffer, PythonCompactFormatter);
            serde::Serialize::serialize(&value, &mut serializer).map_err(to_error)?;
        }
    }
    let rendered = String::from_utf8(buffer).map_err(|err| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            "JSON serialization produced invalid UTF-8",
        )
        .with_source(err)
    })?;
    Ok(minijinja::Value::from_safe_string(rendered))
}

/// serde_json formatter matching Python's default `json.dumps` separators.
///
/// `json.dumps` writes `", "` between items and `": "` after a key unless an
/// indent is requested; serde_json's default omits both spaces. Chat templates
/// splice tool schemas straight into the prompt, so that whitespace is part of
/// what the model was trained to see.
struct PythonCompactFormatter;

impl serde_json::ser::Formatter for PythonCompactFormatter {
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(b": ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn sample_messages() -> Vec<ChatMessage> {
        vec![ChatMessage::system("be brief"), ChatMessage::user("hello")]
    }

    #[test]
    fn typed_references_and_deferred_definitions_reach_model_template_in_order() {
        let template = ChatTemplate::builtin_default().with_source_override("{% for p in messages[0].content %}{% if p.type == 'text' %}{{ p.text }}{% elif p.type == 'media_marker' %}{{ p.text }}{% elif p.type == 'tool_reference' %}{% for t in tools if t.function.name == p.name %}[{{ t.function.name }}:{{ t.function.defer_loading }}]{% endfor %}{% endif %}{% endfor %}");
        let message = ChatMessage::new("tool", "").with_content_parts(vec![
            TemplateContentPart::Text {
                text: "before".into(),
            },
            TemplateContentPart::ToolReference {
                name: "lookup".into(),
            },
            TemplateContentPart::MediaMarker {
                text: "<image>".into(),
            },
            TemplateContentPart::Text {
                text: "after".into(),
            },
        ]);
        let rendered = template
            .render(
                std::slice::from_ref(&message),
                Some(r#"[{"type":"function","function":{"name":"lookup","defer_loading":true}}]"#),
                true,
            )
            .unwrap();
        assert_eq!(rendered, "before[lookup:True]<image>after");
        let wire = serde_json::to_value(&message).unwrap();
        assert_eq!(
            wire["content"][1],
            serde_json::json!({"type":"tool_reference","name":"lookup"})
        );
        let recovered: ChatMessage = serde_json::from_value(wire).unwrap();
        assert_eq!(recovered, message);
        assert!(
            message
                .content
                .plain_text()
                .unwrap_err()
                .to_string()
                .contains("tool_reference")
        );
        assert_eq!(
            ChatMessage::user("plain").content.plain_text().unwrap(),
            "plain"
        );
    }

    #[test]
    fn builtin_default_matches_from_model_dir_default_path() {
        // A directory with no template files yields the built-in default from
        // `from_model_dir`; a non-existent path exercises that same fallback
        // without touching the filesystem.
        let from_dir =
            ChatTemplate::from_model_dir(Path::new("nonexistent-model-dir-for-test")).unwrap();
        let builtin = ChatTemplate::builtin_default();

        let messages = sample_messages();
        for add_generation_prompt in [false, true] {
            assert_eq!(
                builtin
                    .render(&messages, None, add_generation_prompt)
                    .unwrap(),
                from_dir
                    .render(&messages, None, add_generation_prompt)
                    .unwrap(),
            );
        }
    }

    #[test]
    fn builtin_default_renders_role_content_lines_and_generation_prompt() {
        let messages = sample_messages();
        let without = ChatTemplate::builtin_default()
            .render(&messages, None, false)
            .unwrap();
        assert_eq!(without, "system: be brief\nuser: hello\n");

        let with = ChatTemplate::builtin_default()
            .render(&messages, None, true)
            .unwrap();
        assert_eq!(with, "system: be brief\nuser: hello\nassistant: ");
    }

    #[test]
    fn named_templates_select_declared_default_and_nonempty_tool_variants() {
        let dir = tempfile::tempdir().unwrap();
        let base = "{{ bos_token }}plain:{{ messages[0].content }}";
        let tool = "{{ bos_token }}tools={{ tools|length }}:{{ messages[0].content }}";
        for named in [
            serde_json::json!({"default":base,"tool_use":tool}),
            serde_json::json!([
                {"name":"default","template":base},{"name":"tool_use","template":tool}
            ]),
        ] {
            let config = serde_json::json!({"chat_template":named,"bos_token":{"content":"<B>"}});
            let template = ChatTemplate::from_model_assets(dir.path(), Some(&config))
                .unwrap()
                .unwrap();
            assert_eq!(template.source(), base);
            assert_eq!(template.tool_source(), Some(tool));
            let messages = [ChatMessage::user("hello")];
            for tools in [None, Some("[]"), Some("{}"), Some("null")] {
                assert_eq!(
                    template.render(&messages, tools, false).unwrap(),
                    "<B>plain:hello"
                );
            }
            assert_eq!(
                template
                    .render(&messages, Some(r#"[{"type":"function"}]"#), false)
                    .unwrap(),
                "<B>tools=1:hello"
            );
            for invalid in ["42", "true", "[invalid"] {
                assert!(
                    template
                        .render(&messages, Some(invalid), false)
                        .unwrap_err()
                        .to_string()
                        .contains("tools")
                );
            }
        }
    }

    #[test]
    fn named_template_assets_override_config_and_tool_only_assets_supply_the_base() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("chat_templates")).unwrap();
        std::fs::write(
            dir.path().join("chat_template.jinja"),
            "{{ bos_token }}file-base",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("chat_templates/tool_use.jinja"),
            "file-tools",
        )
        .unwrap();
        let config = serde_json::json!({"chat_template":false,"bos_token":"<B>"});
        let loaded = ChatTemplate::from_model_assets(dir.path(), Some(&config))
            .unwrap()
            .unwrap();
        assert_eq!(loaded.render(&[], None, false).unwrap(), "<B>file-base");
        assert_eq!(
            loaded.render(&[], Some("[{}]"), false).unwrap(),
            "file-tools"
        );
        std::fs::remove_file(dir.path().join("chat_template.jinja")).unwrap();
        let loaded = ChatTemplate::from_model_assets(dir.path(), Some(&config))
            .unwrap()
            .unwrap();
        assert_eq!(loaded.source(), "file-tools");
        assert_eq!(loaded.render(&[], None, false).unwrap(), "file-tools");
    }

    #[test]
    fn named_template_configuration_errors_name_the_source_and_repair() {
        let dir = tempfile::tempdir().unwrap();
        for (named, expected) in [
            (serde_json::json!(42), "must be a Jinja string"),
            (
                serde_json::json!({"default":42}),
                "must contain a Jinja string",
            ),
            (serde_json::json!([{ "template":"base"}]), ".name must be"),
            (
                serde_json::json!([{ "name":"default"}]),
                ".template must be",
            ),
            (
                serde_json::json!([{ "name":"default","template":"a"},{"name":"default","template":"b"}]),
                "duplicates template",
            ),
            (serde_json::json!({"":"base"}), "name must not be empty"),
            (serde_json::json!({"custom":"base"}), "available names"),
        ] {
            let error = ChatTemplate::from_model_assets(
                dir.path(),
                Some(&serde_json::json!({"chat_template":named})),
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(expected), "{named}: {error}");
            assert!(error.contains(&dir.path().display().to_string()), "{error}");
        }
        let loaded = ChatTemplate::from_model_assets(
            dir.path(),
            Some(&serde_json::json!({"chat_template":{"default":"base","tool_use":""}})),
        )
        .unwrap()
        .unwrap();
        assert_eq!(loaded.tool_source(), None);
        assert_eq!(loaded.render(&[], Some("[{}]"), false).unwrap(), "base");
    }

    #[test]
    fn empty_named_template_assets_remain_absent() {
        let dir = tempfile::tempdir().unwrap();
        for declaration in [
            serde_json::json!(""),
            serde_json::json!([]),
            serde_json::json!({}),
            serde_json::json!({"default":"","tool_use":""}),
        ] {
            assert!(
                ChatTemplate::from_model_assets(
                    dir.path(),
                    Some(&serde_json::json!({"chat_template":declaration}))
                )
                .unwrap()
                .is_none()
            );
        }
        std::fs::write(dir.path().join("chat_template.jinja"), "").unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"bos_token":"<B>","chat_template":42}"#,
        )
        .unwrap();
        let fallback = ChatTemplate::from_model_dir(dir.path()).unwrap();
        assert_eq!(fallback.source(), DEFAULT_CHAT_TEMPLATE);
        assert_eq!(fallback.bos_token.as_deref(), Some("<B>"));
    }

    #[test]
    fn named_template_asset_errors_preserve_the_io_cause() {
        use std::error::Error as _;
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("chat_template.jinja")).unwrap();
        let error = ChatTemplate::from_model_assets(dir.path(), None).unwrap_err();
        assert!(matches!(error, ModelIoError::Io(_)));
        assert!(error.to_string().contains("chat_template.jinja"));
        assert!(error.source().is_some());
        std::fs::remove_dir(dir.path().join("chat_template.jinja")).unwrap();
        std::fs::write(dir.path().join("chat_template.jinja"), "base").unwrap();
        std::fs::create_dir(dir.path().join("chat_templates")).unwrap();
        std::fs::write(dir.path().join("chat_templates/default.jinja"), "duplicate").unwrap();
        assert!(
            ChatTemplate::from_model_assets(dir.path(), None)
                .unwrap_err()
                .to_string()
                .contains("duplicate chat template name")
        );
    }

    #[test]
    fn standalone_template_loads_string_and_object_special_tokens() {
        let dir = test_dir("special-tokens");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("chat_template.jinja"),
            "{{ bos_token }}|{{ eos_token }}",
        )
        .unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token":{"content":"<bos>","lstrip":false},"eos_token":"<eos>"}"#,
        )
        .unwrap();

        let rendered = ChatTemplate::from_model_dir(&dir)
            .unwrap()
            .render(&[], None, false)
            .unwrap();
        assert_eq!(rendered, "<bos>|<eos>");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn render_supports_python_string_methods_used_by_hf_templates() {
        // Real HF templates (qwen3, etc.) call Python str methods that minijinja
        // lacks natively; the pycompat callback must resolve them.
        let template = ChatTemplate {
            template: concat!(
                "{{ 'hello world' is string }}",
                "|{{ '<tool_response>x</tool_response>'.startswith('<tool_response>') }}",
                "|{{ '<tool_response>x</tool_response>'.endswith('</tool_response>') }}",
                "|{{ 'a</think>b'.split('</think>')[-1] }}",
                "|{{ '\n keep \n'.strip('\n') }}"
            )
            .to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };

        assert_eq!(
            template.render(&[], None, false).unwrap(),
            "True|True|True|b| keep "
        );
    }

    #[test]
    fn render_strip_methods_preserve_unicode_and_upstream_argument_rules() {
        let render = |text: &str, expression: &str| {
            ChatTemplate {
                template: format!("{{{{ messages[0].content.{expression} }}}}"),
                tool_template: None,
                bos_token: None,
                eos_token: None,
            }
            .render(&[ChatMessage::new(ChatRole::User, text)], None, false)
        };
        let whitespace = "\t\n\u{000b}\u{000c}\r\u{001c}\u{001d}\u{001e}\u{001f} \u{0085}\u{00a0}\u{1680}\u{2000}\u{2001}\u{2002}\u{2003}\u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}";
        let content = "中\u{200b}é";
        let padded = format!("{whitespace}{content}{whitespace}");
        for expression in ["strip()", "strip(None)", "strip(chars=None)"] {
            assert_eq!(
                render(&padded, expression).unwrap(),
                content,
                "{expression}"
            );
        }
        assert_eq!(
            render(&padded, "lstrip()").unwrap(),
            format!("{content}{whitespace}")
        );
        assert_eq!(
            render(&padded, "rstrip()").unwrap(),
            format!("{whitespace}{content}")
        );
        for (expression, expected) in [
            ("strip('é🦀')", "text"),
            ("strip(chars='é🦀')", "text"),
            ("lstrip(chars='é🦀')", "text🦀é"),
            ("rstrip(chars='é🦀')", "é🦀text"),
            ("strip('')", "é🦀text🦀é"),
        ] {
            assert_eq!(
                render("é🦀text🦀é", expression).unwrap(),
                expected,
                "{expression}"
            );
        }
        for expression in [
            "strip(1)",
            "lstrip(false)",
            "rstrip([])",
            "strip(None, chars='x')",
            "strip(other='x')",
            "strip('x', 'y')",
        ] {
            assert!(render("xtextx", expression).is_err(), "{expression}");
        }
        assert_eq!(
            render("\u{200b}x\u{200b}", "strip()").unwrap(),
            "\u{200b}x\u{200b}"
        );
    }

    // Tool-calling templates name each result from the message's `name`, or
    // resolve it from `tool_call_id` against the assistant call it answers.
    // Both must survive into the render context.
    #[test]
    fn render_exposes_tool_result_identity() {
        let template = ChatTemplate {
            template: "{% for m in messages %}{{ m.get('name') or m.get('tool_call_id') or '?' }}|{% endfor %}"
                .to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };
        let messages = [
            ChatMessage::new(ChatRole::Tool, "named")
                .with_tool_result(Some("get_weather".to_string()), None),
            ChatMessage::new(ChatRole::Tool, "by id")
                .with_tool_result(None, Some("call_0".to_string())),
            ChatMessage::user("plain"),
        ];

        assert_eq!(
            template.render(&messages, None, false).unwrap(),
            "get_weather|call_0|?|"
        );
    }

    // Reasoning templates read one of two spellings of the same keyword, and a
    // template that reads neither is unaffected by the caller's choice.
    #[test]
    fn render_exposes_reasoning_effort_under_both_spellings() {
        let template = ChatTemplate {
            template: concat!(
                "{{ reasoning_effort if reasoning_effort is defined and reasoning_effort else 'unset' }}",
                "|{{ reasoning_strength if reasoning_strength is defined and reasoning_strength else 'unset' }}"
            )
            .to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };

        assert_eq!(
            template
                .render_with_reasoning_effort(&[], None, false, Some("low"))
                .unwrap(),
            "low|low"
        );
        // An unset effort leaves the template on its own default.
        assert_eq!(template.render(&[], None, false).unwrap(), "unset|unset");

        // Templates checking `reasoning_effort is none` must continue receiving null when unset.
        let is_none_style = ChatTemplate {
            template:
                "{% if reasoning_effort is none %}none{% else %}{{ reasoning_effort }}{% endif %}"
                    .to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };
        assert_eq!(is_none_style.render(&[], None, false).unwrap(), "none");
        assert_eq!(
            is_none_style
                .render_with_reasoning_effort(&[], None, false, Some("low"))
                .unwrap(),
            "low"
        );

        // Templates using `{% if reasoning_effort is not defined %}` (e.g. gpt-oss)
        // must see an undefined variable when `reasoning_effort` is `None`.
        let gpt_oss_style = ChatTemplate {
            template: "{% if reasoning_effort is not defined %}{% set reasoning_effort = 'medium' %}{% endif %}Reasoning: {{ reasoning_effort }}".to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };
        assert_eq!(
            gpt_oss_style.render(&[], None, false).unwrap(),
            "Reasoning: medium"
        );
        assert_eq!(
            gpt_oss_style
                .render_with_reasoning_effort(&[], None, false, Some("high"))
                .unwrap(),
            "Reasoning: high"
        );
    }

    #[test]
    fn strftime_now_formats_utc_date_directives() {
        let template = ChatTemplate {
            template: "{{ strftime_now('%Y-%m-%d %d %b %Y %%') }}".to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };
        let rendered = template
            .render(&[], None, true)
            .expect("strftime_now must render without error");
        assert!(rendered.ends_with(" %"), "rendered={rendered:?}");
        assert_eq!(rendered.split('-').count(), 3, "rendered={rendered:?}");

        // Fixed UTC timestamp: 2026-12-16 10:48:00.123456 UTC (Wednesday, ISO day 3, day 350).
        let fixed_secs = 1_797_418_080u64;
        assert_eq!(
            format_strftime_utc(
                "%d %b %Y %I:%M %p (day %j, %a %u, .%f %Z)",
                fixed_secs,
                123_456
            ),
            "16 Dec 2026 10:48 AM (day 350, Wed 3, .123456 UTC)"
        );
    }

    #[test]
    fn render_supports_hf_conditional_namespace_keyword() {
        let template = ChatTemplate {
            template: concat!(
                "{% set tcid = 'call-1' %}",
                "{% set state = namespace(name=tcid if tcid else '') %}",
                "{{ state.name }}"
            )
            .to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };

        assert_eq!(template.render(&[], None, false).unwrap(), "call-1");
        assert_eq!(
            template.source(),
            concat!(
                "{% set tcid = 'call-1' %}",
                "{% set state = namespace(name=tcid if tcid else '') %}",
                "{{ state.name }}"
            ),
            "compatibility normalization must not mutate the model template"
        );
    }

    #[test]
    fn tojson_does_not_html_escape_tool_schemas() {
        // A tool description carrying shell syntax must reach the model as the
        // author wrote it; escaping `<`, `>` or `&` corrupts the definitions the
        // model was trained to recognize.
        let template = ChatTemplate {
            template: "{{ tools | tojson }}".to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };
        let tools = r#"[{"description":"run `cd <dir> && ls`"}]"#;

        let rendered = template.render(&[], Some(tools), false).unwrap();

        assert_eq!(rendered, r#"[{"description": "run `cd <dir> && ls`"}]"#);
    }

    #[test]
    fn tojson_honors_the_indent_argument() {
        let template = ChatTemplate {
            template: "{{ tools | tojson(indent=2) }}".to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };

        let rendered = template.render(&[], Some(r#"["a&b"]"#), false).unwrap();

        assert_eq!(rendered, "[\n  \"a&b\"\n]");
    }

    #[test]
    fn raise_exception_returns_render_error() {
        let template = ChatTemplate {
            template: "{{ raise_exception('invalid messages') }}".to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };

        let error = template.render(&[], None, false).unwrap_err();
        assert!(error.to_string().contains("invalid messages"));
    }

    #[test]
    fn render_uses_hugging_face_block_whitespace_controls() {
        let template = ChatTemplate {
            template: "before\n    {% if true %}\n    value\n    {% endif %}\nafter".to_string(),
            tool_template: None,
            bos_token: None,
            eos_token: None,
        };

        assert_eq!(
            template.render(&[], None, false).unwrap(),
            "before\n    value\nafter"
        );
    }

    #[test]
    fn template_kwargs_and_assistant_reasoning_reach_the_same_renderer() {
        let template = ChatTemplate::from_source(
            "{{ enable_thinking }}|{{ messages[0].reasoning_content }}|{{ add_generation_prompt }}",
        );
        let mut message = ChatMessage::assistant("answer");
        message.reasoning_content = Some("reason".into());
        let kwargs = std::collections::BTreeMap::from([(
            "enable_thinking".to_string(),
            serde_json::json!(false),
        )]);
        assert_eq!(
            template
                .render_with_kwargs(&[message], None, true, None, &kwargs)
                .unwrap(),
            "False|reason|True"
        );
        let kwargs =
            std::collections::BTreeMap::from([("messages".to_string(), serde_json::json!([]))]);
        let error = template
            .render_with_kwargs(&[], None, false, None, &kwargs)
            .unwrap_err()
            .to_string();
        assert!(error.contains("chat_template_kwargs.messages"));
        assert!(error.contains("reserved"));
    }

    #[test]
    fn explicit_template_override_retains_special_tokens_and_replaces_tool_program() {
        let original = ChatTemplate {
            template: "old".into(),
            tool_template: Some("old tool program".into()),
            bos_token: Some("<declared-bos>".into()),
            eos_token: Some("<declared-eos>".into()),
        };
        let tools = r#"[{"type":"function","function":{"name":"external_lookup","parameters":{"type":"object","properties":{}}}}]"#;
        assert_eq!(original.render(&[], None, false).unwrap(), "old");
        assert_eq!(original.render(&[], Some("[]"), false).unwrap(), "old");
        let selected = original
            .with_source_override("{{ bos_token }}{{ messages[0].content }}{{ eos_token }}");
        for tools in [None, Some("[]"), Some(tools)] {
            assert_eq!(
                selected
                    .render(&[ChatMessage::user("hello")], tools, false)
                    .unwrap(),
                "<declared-bos>hello<declared-eos>"
            );
        }
        assert_eq!(
            original.render(&[], Some(tools), false).unwrap(),
            "old tool program"
        );
    }

    fn test_dir(name: &str) -> PathBuf {
        std::env::current_dir().unwrap().join(format!(
            "chat-template-test-{}-{}",
            std::process::id(),
            name
        ))
    }
    #[test]
    fn function_key_real_upstream_template_renders_typed_history_and_tool_result_roundtrip() {
        let template = ChatTemplate::from_source(include_str!(
            "../tests/fixtures/function-key-apertus-upstream.jinja"
        ));
        let messages: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role":"system","content":"policy"},
            {"role":"user","content":"weather"},
            {"role":"assistant","content":"Calling tools","reasoning_content":"Need tool results","tool_calls":[
                {"id":"api-0","type":"function","function":{"name":"special_function","arguments":"{\"arg1\": 1}"}},
                {"id":"api-1","type":"function","function":{"name":"special_function_with_opt","arguments":"{\"arg1\": 2, \"arg2\": 3}"}}
            ]},
            {"role":"tool","content":"Sunny","name":"special_function","tool_call_id":"api-0"},
            {"role":"tool","content":"Rainy","name":"special_function_with_opt","tool_call_id":"api-1"},
            {"role":"assistant","content":"Weather checked."},
            {"role":"user","content":"Follow up"}
        ])).unwrap();
        let before = serde_json::to_value(&messages).unwrap();
        let tools = serde_json::json!([
            {"type":"function","function":{"name":"special_function","description":"first","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"special_function_with_opt","description":"second","parameters":{"type":"object"}}}
        ]).to_string();
        let output = template
            .render_with_protocol_kwargs(
                &messages,
                Some(&tools),
                true,
                None,
                &Default::default(),
                Some(nxrt_metadata::ToolProtocol::FunctionKeyJsonV1),
            )
            .unwrap();
        // Frozen upstream test-chat.cpp multi_tool_history_inputs oracle, not a
        // serde-only assertion or a replacement simplified authored template.
        let expected = concat!(
            "<|assistant_start|><|inner_prefix|>Need tool results<|inner_suffix|>Calling tools",
            "<|tools_prefix|>[{\"special_function\": {\"arg1\": 1}}, ",
            "{\"special_function_with_opt\": {\"arg1\": 2, \"arg2\": 3}}]<|tools_suffix|>",
            "<|tool_output_start|>Sunny, Rainy<|tool_output_end|>Weather checked.<|assistant_end|>",
            "<|user_start|>Follow up<|user_end|><|assistant_start|>"
        );
        assert!(output.ends_with(expected), "{output}");
        assert!(output.starts_with("<|system_start|>policy<|system_end|>"));
        assert_eq!(
            serde_json::to_value(&messages).unwrap(),
            before,
            "caller history and API call/result ids survive unchanged"
        );
    }
    #[test]
    fn function_key_real_template_keeps_reasoning_and_content_continuation_prefixes() {
        let template = ChatTemplate::from_source(include_str!(
            "../tests/fixtures/function-key-apertus-upstream.jinja"
        ));
        let mut kwargs = std::collections::BTreeMap::new();
        kwargs.insert("continue_assistant_message".into(), serde_json::json!(true));
        for (reasoning, content, expected) in [
            ("I'm", "", "<|assistant_start|><|inner_prefix|>I'm"),
            (
                "I'm thinking",
                "Hello, ",
                "<|assistant_start|><|inner_prefix|>I'm thinking<|inner_suffix|>Hello, ",
            ),
        ] {
            let mut assistant = ChatMessage::assistant(content);
            assistant.reasoning_content = Some(reasoning.into());
            let messages = vec![
                ChatMessage::system("policy"),
                ChatMessage::user("hello"),
                assistant,
            ];
            let output = template
                .render_with_protocol_kwargs(
                    &messages,
                    None,
                    false,
                    None,
                    &kwargs,
                    Some(nxrt_metadata::ToolProtocol::FunctionKeyJsonV1),
                )
                .unwrap();
            assert!(output.ends_with(expected), "{output}");
        }
    }
    #[test]
    fn function_key_real_upstream_template_renders_tool_outputs_blocks_in_order() {
        let template = ChatTemplate::from_source(include_str!(
            "../tests/fixtures/function-key-apertus-upstream.jinja"
        ));
        let messages: Vec<ChatMessage> = serde_json::from_value(serde_json::json!([
            {"role":"system","content":"policy"},
            {"role":"user","content":"weather"},
            {"role":"assistant","content":{"blocks":[
                {"type":"tool_calls","calls":[{"id":"api-0","type":"function","function":{"name":"weather","arguments":"{}"}}]},
                {"type":"tool_outputs","outputs":[{"output":"Sunny"},{"output":"Rainy"}]},
                {"type":"response","text":"Weather checked."}
            ]}}
        ])).unwrap();
        let before = serde_json::to_value(&messages).unwrap();
        let output = template
            .render_with_protocol_kwargs(
                &messages,
                None,
                false,
                None,
                &Default::default(),
                Some(nxrt_metadata::ToolProtocol::FunctionKeyJsonV1),
            )
            .unwrap();
        let expected = concat!(
            "<|assistant_start|><|tools_prefix|>[{\"weather\": {}}]<|tools_suffix|>",
            "<|tool_output_start|>Sunny, Rainy<|tool_output_end|>Weather checked.<|assistant_end|>"
        );
        assert!(output.ends_with(expected), "{output}");
        assert_eq!(serde_json::to_value(&messages).unwrap(), before);
        let blocks = match &messages[2].content {
            TemplateContent::Blocks(content) => &content.blocks,
            other => panic!("typed assistant blocks were lost: {other:?}"),
        };
        assert!(
            matches!(&blocks[1], TemplateAssistantBlock::ToolOutputs { outputs } if outputs[0].output=="Sunny" && outputs[1].output=="Rainy")
        );
    }
}

#[cfg(test)]
mod generation_block_tests {
    use super::*;

    #[test]
    fn generation_blocks_preserve_whitespace_and_rendered_text() {
        let source = " left {%- generation -%}{{ value }}{%- endgeneration -%} right ";
        let normalized = normalize_hf_generation(source).unwrap();
        assert_eq!(
            normalized,
            " left {%- if true -%}{{ value }}{%- endif -%} right "
        );
        let mut environment = Environment::new();
        environment.add_template("generation", &normalized).unwrap();
        assert_eq!(
            environment
                .get_template("generation")
                .unwrap()
                .render(context!(value => "answer"))
                .unwrap(),
            " leftanswerright "
        );
    }

    #[test]
    fn generation_spelling_in_raw_comments_and_strings_is_not_a_statement() {
        for source in [
            "{% raw %}{% generation %}{% endgeneration %}{% endraw %}",
            "{# {% generation %} #}ordinary",
            "{{ '{% generation %}' }}",
            "{% set value = 'generation' %}{{ value }}",
        ] {
            assert!(matches!(
                normalize_hf_generation(source).unwrap(),
                Cow::Borrowed(_)
            ));
        }
    }

    #[test]
    fn malformed_generation_arguments_and_unclosed_blocks_still_fail() {
        for source in [
            "{% generation invalid %}body{% endgeneration %}",
            "{% generation %}body",
            "{% endgeneration %}",
            "{% generation %}{% if true %}{% endgeneration %}{% endif %}",
            "{% generation %}yes{% else %}no{% endgeneration %}",
        ] {
            if let Ok(normalized) = normalize_hf_generation(source) {
                assert!(
                    Environment::new()
                        .add_template("invalid", &normalized)
                        .is_err()
                );
            }
        }
    }
}

#[cfg(test)]
mod upstream_generation_tests {
    use super::*;

    // Exact original Git blob from llama.cpp c1d374661d60cfe7c5902daa29324c1c70aa4b1a.
    const SOURCE: &str = include_str!("../tests/fixtures/channel-xml-upstream.jinja");

    #[test]
    fn original_channel_template_renders_open_and_disabled_generation_prefix() {
        let template = ChatTemplate::from_source(SOURCE);
        let messages = [ChatMessage::user("hello")];
        let open = template
            .render_with_reasoning_effort(&messages, None, true, Some("medium"))
            .unwrap();
        assert!(open.contains(
            "<|im_start|>user<|channel_start|>text<|content|>hello<|channel_end|><|im_end|>"
        ));
        assert!(open.ends_with("<|im_start|>assistant<|channel_start|>analysis<|content|>"));
        let closed = template
            .render_with_reasoning_effort(&messages, None, true, Some("disabled"))
            .unwrap();
        assert!(
            closed.ends_with(
                "<|im_start|>assistant<|channel_start|>analysis<|content|><|channel_end|>"
            )
        );
    }

    #[test]
    fn original_channel_template_preserves_tool_id_object_arguments_and_result_history() {
        let template = ChatTemplate::from_source(SOURCE);
        let messages = [
            ChatMessage::user("weather"),
            ChatMessage::assistant("").with_tool_calls(serde_json::json!([
                {"id":"weather_42","function":{"name":"weather","arguments":{"city":"Paris"}}}
            ])),
            ChatMessage::new("tool", "Sunny")
                .with_tool_result(Some("weather".into()), Some("weather_42".into())),
        ];
        let text = template.render(&messages, None, true).unwrap();
        assert!(text.contains("<call id=\"weather_42\"><name>weather</name><arguments>"));
        let arguments = text
            .split_once("<arguments>")
            .unwrap()
            .1
            .split_once("</arguments>")
            .unwrap()
            .0;
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            serde_json::json!({"city":"Paris"})
        );
        let metadata = text
            .split_once("<|channel_start|>metadata<|content|>")
            .unwrap()
            .1
            .split_once("<|channel_end|>")
            .unwrap()
            .0;
        assert_eq!(
            serde_json::from_str::<Value>(metadata).unwrap(),
            serde_json::json!({"name":"weather","id":"weather_42"})
        );
        assert!(text.contains("<|channel_start|>tool_output<|content|>Sunny<|channel_end|>"));
    }
}
