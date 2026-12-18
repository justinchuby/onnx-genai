//! Exact-version, transport-neutral tool-call protocol parsing.
//!
//! Packages declare a single identity/version pair.  This module resolves that
//! pair without parser probing and classifies incremental model output before a
//! transport turns it into an API-specific tool-call shape.

use std::{collections::BTreeSet, fmt, path::Path};

use crate::{
    ToolProtocolDeclaration,
    extensions::{
        ATEM_XML_V1, CHANNEL_XML_V1, DEEPSEEK_TOOL_CALLS_V1, ExtensionConsumerSupport,
        ExtensionSurface, FUNCTION_KEY_JSON_V1, GEMMA4_CALL_V1, GLM_ARG_XML_V1,
        GRANITE_TOOL_CALL_V1, HARMONY_CALL_V1, MISTRAL_TOOL_CALLS_V1, PYTHONIC_CALL_V1,
        SEED_FUNCTION_XML_V1, TAGGED_FUNCTION_XML_V1, TAGGED_JSON_V1, admit_exact,
    },
};

pub mod channel_xml;

mod function_key;
pub use function_key::{encode_function_key_calls, function_key_history_blocks};

mod gguf_dialects;
mod tagged_function_xml;

mod canonical_xml;
pub use canonical_xml::{CanonicalXmlPrefix, canonical_xml_argument_schema, canonical_xml_prefix};

mod fragments;
pub use fragments::ToolCallFragment;

mod grammar_source;
pub use grammar_source::{function_key_tool_grammar_source, tagged_tool_grammar_source};

/// Maximum complete protocol envelope size accepted from a model.
pub const MAX_TOOL_PAYLOAD_BYTES: usize = 64 * 1024;
/// Maximum calls in one completed protocol envelope sequence.
pub const MAX_TOOL_CALLS: usize = 32;
/// Maximum UTF-8 byte size of a tool name.
pub const MAX_TOOL_NAME_BYTES: usize = 256;
/// Maximum UTF-8 byte size of a protocol call identifier.
pub const MAX_TOOL_CALL_ID_BYTES: usize = 256;

/// A parsed function call independent of a request or response transport.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Canonical JSON encoding of the required object arguments.
    pub arguments: String,
}

/// Committed text surrounding a single tool envelope. Keeping the two parts
/// separate preserves reasoning→prefix→calls→suffix event order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolContentParts {
    pub prefix: String,
    pub suffix: String,
}

/// A result while consuming model output one arbitrary chunk at a time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolParseOutcome {
    /// This protocol's opening envelope has not appeared.
    NoCall,
    /// An opening envelope appeared but cannot yet be decided.
    Incomplete,
    /// Complete calls have been parsed, but no independent generation boundary
    /// has committed them. More calls or surrounding content may still follow.
    CompleteSoFar(Vec<ToolCall>),
    /// The independent generation boundary ended a valid envelope sequence.
    TerminalComplete(Vec<ToolCall>),
    /// The envelope is complete enough to reject, with an actionable reason.
    Malformed(String),
}

/// Exact protocol implementation selected by metadata declaration.
///
/// The enum deliberately has no fallback or trial order: an identity/version
/// pair selects exactly one parser before any generated text is examined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolProtocol {
    TaggedJsonV1,
    TaggedFunctionXmlV1,
    SeedFunctionXmlV1,
    GlmArgXmlV1,
    Gemma4CallV1,
    HarmonyCallV1,
    MistralToolCallsV1,
    DeepSeekToolCallsV1,
    GraniteToolCallV1,
    PythonicCallV1,
    AtemXmlV1,
    FunctionKeyJsonV1,
    /// Requires an explicitly seeded canonical channel cursor.
    ChannelXmlV1,
}

const TAGGED_JSON_MARKERS: &[&str] = &["<tool_call>", "</tool_call>"];
const ATEM_XML_MARKERS: &[&str] = &[
    "<atem:invoke",
    "</atem:invoke>",
    "<atem:parameter",
    "</atem:parameter>",
];

impl ToolProtocol {
    /// Wire delimiters whose added-token IDs must survive text decoding.
    pub fn syntax_markers(self) -> &'static [&'static str] {
        match self {
            Self::TaggedJsonV1 => TAGGED_JSON_MARKERS,
            Self::TaggedFunctionXmlV1 => tagged_function_xml::MARKERS,
            Self::SeedFunctionXmlV1 => tagged_function_xml::SEED_MARKERS,
            Self::GlmArgXmlV1 => gguf_dialects::GLM_MARKERS,
            Self::Gemma4CallV1 => gguf_dialects::GEMMA4_MARKERS,
            Self::HarmonyCallV1 => gguf_dialects::HARMONY_MARKERS,
            Self::MistralToolCallsV1 => gguf_dialects::MISTRAL_MARKERS,
            Self::DeepSeekToolCallsV1 => gguf_dialects::DEEPSEEK_MARKERS,
            Self::GraniteToolCallV1 => gguf_dialects::GRANITE_MARKERS,
            Self::PythonicCallV1 => gguf_dialects::PYTHONIC_MARKERS,
            Self::AtemXmlV1 => ATEM_XML_MARKERS,
            Self::FunctionKeyJsonV1 => function_key::MARKERS,
            Self::ChannelXmlV1 => channel_xml::MARKERS,
        }
    }

    fn gguf_dialect(self) -> Option<gguf_dialects::Dialect> {
        Some(match self {
            Self::GlmArgXmlV1 => gguf_dialects::Dialect::GlmArgXml,
            Self::Gemma4CallV1 => gguf_dialects::Dialect::Gemma4,
            Self::HarmonyCallV1 => gguf_dialects::Dialect::Harmony,
            Self::MistralToolCallsV1 => gguf_dialects::Dialect::Mistral,
            Self::DeepSeekToolCallsV1 => gguf_dialects::Dialect::DeepSeek,
            Self::GraniteToolCallV1 => gguf_dialects::Dialect::Granite,
            Self::PythonicCallV1 => gguf_dialects::Dialect::Pythonic,
            _ => return None,
        })
    }

    /// Return surrounding assistant content for protocols whose envelope can
    /// coexist with ordinary answer text. Older tool-only encodings keep null.
    pub fn surrounding_content_parts(
        self,
        input: &str,
    ) -> Result<Option<ToolContentParts>, ToolProtocolError> {
        if let Some(dialect) = self.gguf_dialect() {
            return gguf_dialects::content_parts(dialect, input).map(Some);
        }
        match self {
            Self::FunctionKeyJsonV1 => function_key::content_parts(input).map(Some),
            Self::TaggedFunctionXmlV1 => tagged_function_xml::content_parts(input).map(Some),
            Self::SeedFunctionXmlV1 => tagged_function_xml::content_parts_with_tags(
                input,
                tagged_function_xml::SEED_OPEN_CALL,
                tagged_function_xml::SEED_CLOSE_CALL,
            )
            .map(Some),
            Self::TaggedJsonV1 | Self::AtemXmlV1 => Ok(None),
            Self::ChannelXmlV1 => Err(ToolProtocolError("channel-xml@v1 surrounding content requires the actual seeded ChannelXmlCursor; consume its typed channels".into())),
            _ => unreachable!("handled by gguf_dialect"),
        }
    }
    pub fn surrounding_content(self, input: &str) -> Result<Option<String>, ToolProtocolError> {
        self.surrounding_content_parts(input)
            .map(|parts| parts.map(|parts| parts.prefix + &parts.suffix))
    }

    pub fn declaration(self) -> (&'static str, &'static str) {
        match self {
            Self::TaggedJsonV1 => ("tagged-json", "v1"),
            Self::TaggedFunctionXmlV1 => ("tagged-function-xml", "v1"),
            Self::SeedFunctionXmlV1 => ("seed-function-xml", "v1"),
            Self::GlmArgXmlV1 => ("glm-arg-xml", "v1"),
            Self::Gemma4CallV1 => ("gemma4-call", "v1"),
            Self::HarmonyCallV1 => ("harmony-call", "v1"),
            Self::MistralToolCallsV1 => ("mistral-tool-calls", "v1"),
            Self::DeepSeekToolCallsV1 => ("deepseek-tool-calls", "v1"),
            Self::GraniteToolCallV1 => ("granite-tool-call", "v1"),
            Self::PythonicCallV1 => ("pythonic-call", "v1"),
            Self::AtemXmlV1 => ("atem-xml", "v1"),
            Self::FunctionKeyJsonV1 => ("function-key-json", "v1"),
            Self::ChannelXmlV1 => ("channel-xml", "v1"),
        }
    }

    /// Derive a tool-call protocol strictly from explicit wire-format markers
    /// present in a model-authored chat template (for self-contained GGUF
    /// sources without an external `metadata.json`).
    pub fn from_chat_template_source(source: &str) -> Option<Self> {
        if source.contains("<|channel_start|>tools<|content|>") && source.contains("<toolcalls>") {
            return Some(Self::ChannelXmlV1);
        }
        if source.contains("<|tool_call>call:") && source.contains("<tool_call|>") {
            return Some(Self::Gemma4CallV1);
        }
        if source.contains("<|call|>")
            && (source.contains("to=functions.")
                || (source.contains("<|channel|>") && source.contains("<|message|>")))
        {
            return Some(Self::HarmonyCallV1);
        }
        if source.contains("<seed:tool_call>")
            && source.contains("</seed:tool_call>")
            && source.contains("<function=")
            && source.contains("</function>")
        {
            return Some(Self::SeedFunctionXmlV1);
        }
        if source.contains("<tool_call>")
            && source.contains("</tool_call>")
            && source.contains("<function=")
            && source.contains("</function>")
            && source.contains("<parameter=")
            && source.contains("</parameter>")
        {
            return Some(Self::TaggedFunctionXmlV1);
        }
        if source.contains("<tool_call>")
            && source.contains("</tool_call>")
            && source.contains("<arg_key>")
            && source.contains("</arg_key>")
            && source.contains("<arg_value>")
            && source.contains("</arg_value>")
        {
            return Some(Self::GlmArgXmlV1);
        }
        if source.contains("<tool_call>") && source.contains("</tool_call>") {
            return Some(Self::TaggedJsonV1);
        }
        if source.contains("<｜tool▁call▁begin｜>") && source.contains("<｜tool▁call▁end｜>")
        {
            return Some(Self::DeepSeekToolCallsV1);
        }
        if source.contains("[TOOL_CALLS]") {
            return Some(Self::MistralToolCallsV1);
        }
        if source.contains("<|tool_call|>") {
            return Some(Self::GraniteToolCallV1);
        }
        if (source.contains("<|tool_call_start|>") && source.contains("<|tool_call_end|>"))
            || (source.contains("<|tool_list_start|>")
                && source.contains("<|tool_response_start|>"))
            || source.contains("<|python_tag|>")
            || source.contains("tool_call.name + '('")
            || source.contains("tool_call.name + \"(\"")
        {
            return Some(Self::PythonicCallV1);
        }
        None
    }

    pub fn parse(self, input: &str) -> ToolParseOutcome {
        self.parse_with_schemas(input, None)
    }

    pub fn parse_with_schemas(
        self,
        input: &str,
        schemas: Option<&std::collections::BTreeMap<String, serde_json::Value>>,
    ) -> ToolParseOutcome {
        if input.len() > MAX_TOOL_PAYLOAD_BYTES {
            return ToolParseOutcome::Malformed(format!(
                "tool output exceeds the {MAX_TOOL_PAYLOAD_BYTES}-byte protocol limit; reduce the model envelope"
            ));
        }
        if let Some(dialect) = self.gguf_dialect() {
            return gguf_dialects::parse_with_schemas(dialect, input, false, schemas);
        }
        match self {
            Self::TaggedJsonV1 => parse_tagged_json(input),
            Self::TaggedFunctionXmlV1 => tagged_function_xml::parse_with_schemas(input, schemas),
            Self::SeedFunctionXmlV1 => tagged_function_xml::parse_with_schemas_and_tags(
                input,
                schemas,
                tagged_function_xml::SEED_OPEN_CALL,
                tagged_function_xml::SEED_CLOSE_CALL,
            ),
            Self::AtemXmlV1 => parse_atem_xml(input),
            Self::FunctionKeyJsonV1 => function_key::parse(input),
            Self::ChannelXmlV1 => channel_xml::parse_document(input, false),
            _ => unreachable!("handled by gguf_dialect"),
        }
    }

    fn parse_terminal_with_schemas(
        self,
        input: &str,
        schemas: Option<&std::collections::BTreeMap<String, serde_json::Value>>,
    ) -> ToolParseOutcome {
        if let Some(dialect) = self.gguf_dialect() {
            return gguf_dialects::parse_with_schemas(dialect, input, true, schemas);
        }
        match self {
            Self::ChannelXmlV1 => channel_xml::parse_document(input, true),
            Self::FunctionKeyJsonV1 => function_key::parse_terminal(input),
            Self::TaggedFunctionXmlV1 => {
                tagged_function_xml::parse_terminal_with_schemas(input, schemas)
            }
            Self::SeedFunctionXmlV1 => tagged_function_xml::parse_terminal_with_schemas_and_tags(
                input,
                schemas,
                tagged_function_xml::SEED_OPEN_CALL,
                tagged_function_xml::SEED_CLOSE_CALL,
            ),
            Self::TaggedJsonV1 | Self::AtemXmlV1 => self.parse(input),
            _ => unreachable!("handled by gguf_dialect"),
        }
    }
    /// Borrow safe text before a fully recognized explicit envelope trigger.
    /// A provisional transport calls this only after argument-prefix admission.
    pub fn content_prefix_before_envelope(self, input: &str) -> Option<&str> {
        if let Some(dialect) = self.gguf_dialect() {
            return gguf_dialects::prefix(dialect, input);
        }
        match self {
            Self::FunctionKeyJsonV1 => function_key::prefix(input),
            Self::TaggedFunctionXmlV1 => tagged_function_xml::prefix(input),
            Self::SeedFunctionXmlV1 => {
                tagged_function_xml::prefix_with_tag(input, tagged_function_xml::SEED_OPEN_CALL)
            }
            _ => None,
        }
    }

    /// Convert a terminal parser outcome into a protocol-specific error at the
    /// boundary where complete model output is known.
    pub fn output_error(
        self,
        outcome: &ToolParseOutcome,
        boundary: &str,
    ) -> Option<ToolProtocolError> {
        let (identity, version) = self.declaration();
        match outcome {
            ToolParseOutcome::NoCall
            | ToolParseOutcome::CompleteSoFar(_)
            | ToolParseOutcome::TerminalComplete(_) => None,
            ToolParseOutcome::Incomplete => Some(ToolProtocolError(format!(
                "declared tool protocol {identity}@{version} produced an incomplete envelope at the {boundary}; the opening envelope reached end of output"
            ))),
            ToolParseOutcome::Malformed(reason) => Some(ToolProtocolError(format!(
                "declared tool protocol {identity}@{version} produced a malformed envelope at the {boundary}: {reason}"
            ))),
        }
    }

    /// Reject only failures that are terminal while more chunks may arrive.
    pub fn incremental_output_error(
        self,
        outcome: &ToolParseOutcome,
        boundary: &str,
    ) -> Option<ToolProtocolError> {
        matches!(outcome, ToolParseOutcome::Malformed(_))
            .then(|| self.output_error(outcome, boundary))
            .flatten()
    }

    pub fn from_declaration(
        declaration: &ToolProtocolDeclaration,
    ) -> Result<Self, ToolProtocolError> {
        resolve(
            declaration,
            Path::new("the supplied tool protocol declaration"),
        )
    }
}

/// Incremental parsing state. Chunk boundaries have no semantic effect.
#[derive(Debug, Default, Clone)]
pub struct ToolCallStream {
    input: String,
    terminal_error: Option<String>,
}

impl ToolCallStream {
    pub fn push(&mut self, protocol: ToolProtocol, chunk: &str) -> ToolParseOutcome {
        self.push_with_schemas(protocol, chunk, None)
    }

    pub fn push_with_schemas(
        &mut self,
        protocol: ToolProtocol,
        chunk: &str,
        schemas: Option<&std::collections::BTreeMap<String, serde_json::Value>>,
    ) -> ToolParseOutcome {
        if let Some(error) = &self.terminal_error {
            return ToolParseOutcome::Malformed(error.clone());
        }
        if self.input.len().saturating_add(chunk.len()) > MAX_TOOL_PAYLOAD_BYTES {
            let error = format!(
                "tool output exceeds the {MAX_TOOL_PAYLOAD_BYTES}-byte protocol limit; reduce the model envelope"
            );
            self.terminal_error = Some(error.clone());
            return ToolParseOutcome::Malformed(error);
        }
        self.input.push_str(chunk);
        let outcome = protocol.parse_with_schemas(&self.input, schemas);
        if let ToolParseOutcome::Malformed(error) = &outcome {
            self.terminal_error = Some(error.clone());
        }
        outcome
    }

    /// Read cumulative provisional argument prefixes. These are not executable
    /// calls: transports must validate prefixes and complete batch admission.
    pub fn fragments(
        &self,
        protocol: ToolProtocol,
    ) -> Result<Vec<ToolCallFragment>, ToolProtocolError> {
        self.fragments_with_schemas(protocol, None)
    }

    pub fn fragments_with_schemas(
        &self,
        protocol: ToolProtocol,
        schemas: Option<&std::collections::BTreeMap<String, serde_json::Value>>,
    ) -> Result<Vec<ToolCallFragment>, ToolProtocolError> {
        if let Some(error) = &self.terminal_error {
            return Err(ToolProtocolError(error.clone()));
        }
        fragments::snapshot_with_schemas(protocol, &self.input, schemas).map_err(ToolProtocolError)
    }

    pub fn finish(self, protocol: ToolProtocol) -> ToolParseOutcome {
        self.finish_with_schemas(protocol, None)
    }

    pub fn finish_with_schemas(
        self,
        protocol: ToolProtocol,
        schemas: Option<&std::collections::BTreeMap<String, serde_json::Value>>,
    ) -> ToolParseOutcome {
        if let Some(error) = self.terminal_error {
            return ToolParseOutcome::Malformed(error);
        }
        match protocol.parse_terminal_with_schemas(&self.input, schemas) {
            ToolParseOutcome::CompleteSoFar(calls) => ToolParseOutcome::TerminalComplete(calls),
            outcome => outcome,
        }
    }
}

/// Invalid protocol declaration, tool argument schema, or generated output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolProtocolError(pub String);

impl fmt::Display for ToolProtocolError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for ToolProtocolError {}

/// Constrain tool arguments to objects without moving schema-root definitions
/// or references. A missing or unrestricted schema permits any object.
pub fn object_argument_schema(
    schema: Option<&serde_json::Value>,
) -> Result<serde_json::Value, ToolProtocolError> {
    use serde_json::{Value, json};
    let domain = json!({"type":"object"});
    match schema {
        None | Some(Value::Null | Value::Bool(true)) => Ok(domain),
        Some(Value::Bool(false)) => Ok(Value::Bool(false)),
        Some(Value::Object(original)) => {
            let mut object = original.clone();
            let needs_domain = !matches!(object.get("type"), Some(Value::String(kind)) if kind == "object");
            match object.get_mut("allOf") {
                Some(Value::Array(terms)) => {
                    if needs_domain {
                        terms.push(domain);
                    }
                }
                Some(_) => return Err(ToolProtocolError("tool parameters.allOf must be an array of schemas; supply a valid JSON Schema object or boolean".into())),
                None => {
                    if needs_domain {
                        object.insert("allOf".into(), json!([domain]));
                    }
                }
            }
            Ok(Value::Object(object))
        }
        Some(_) => Err(ToolProtocolError("tool parameters must be a JSON Schema object or boolean; omit it (or use null) for unconstrained object arguments".into())),
    }
}

/// Resolve the exact declaration supplied by metadata, without fallback or
/// parser probing.
pub fn resolve(
    declaration: &ToolProtocolDeclaration,
    metadata_path: &Path,
) -> Result<ToolProtocol, ToolProtocolError> {
    let admitted = admit_exact(
        ExtensionSurface::ToolProtocol,
        &declaration.identity,
        &declaration.version,
        format!("{}.package.tool_protocol", metadata_path.display()),
        ExtensionConsumerSupport::Supported {
            scope: "transport-neutral incremental parsing and request rendering",
        },
        "Use a registered tool protocol exact pair implemented by this runtime; do not add required_capabilities or a core capability flag.",
    )
    .map_err(|error| ToolProtocolError(error.to_string()))?;
    match admitted.descriptor.id {
        TAGGED_JSON_V1 => Ok(ToolProtocol::TaggedJsonV1),
        TAGGED_FUNCTION_XML_V1 => Ok(ToolProtocol::TaggedFunctionXmlV1),
        SEED_FUNCTION_XML_V1 => Ok(ToolProtocol::SeedFunctionXmlV1),
        GLM_ARG_XML_V1 => Ok(ToolProtocol::GlmArgXmlV1),
        GEMMA4_CALL_V1 => Ok(ToolProtocol::Gemma4CallV1),
        HARMONY_CALL_V1 => Ok(ToolProtocol::HarmonyCallV1),
        MISTRAL_TOOL_CALLS_V1 => Ok(ToolProtocol::MistralToolCallsV1),
        DEEPSEEK_TOOL_CALLS_V1 => Ok(ToolProtocol::DeepSeekToolCallsV1),
        GRANITE_TOOL_CALL_V1 => Ok(ToolProtocol::GraniteToolCallV1),
        PYTHONIC_CALL_V1 => Ok(ToolProtocol::PythonicCallV1),
        ATEM_XML_V1 => Ok(ToolProtocol::AtemXmlV1),
        FUNCTION_KEY_JSON_V1 => Ok(ToolProtocol::FunctionKeyJsonV1),
        CHANNEL_XML_V1 => Ok(ToolProtocol::ChannelXmlV1),
        _ => unreachable!("registry admitted an unsupported tool protocol consumer"),
    }
}

fn parse_tagged_json(input: &str) -> ToolParseOutcome {
    fragments::parse_json(input)
}

fn parse_atem_xml(input: &str) -> ToolParseOutcome {
    fragments::parse_xml(input)
}

fn xml_attribute(tag: &str, attribute: &str) -> Option<String> {
    if !tag.chars().next().is_some_and(char::is_whitespace) {
        return None;
    }
    let mut rest = tag.trim_start();
    let mut seen = BTreeSet::new();
    let mut selected = None;
    while !rest.is_empty() {
        let end = rest.find(|c: char| c.is_whitespace() || c == '=')?;
        let key = &rest[..end];
        if key.is_empty() || !seen.insert(key) {
            return None;
        }
        rest = rest[end..].trim_start().strip_prefix('=')?.trim_start();
        let quote = rest.chars().next()?;
        if !matches!(quote, '\'' | '"') {
            return None;
        }
        let (raw, after) = rest[1..].split_once(quote)?;
        if !after.is_empty() && !after.chars().next().is_some_and(char::is_whitespace) {
            return None;
        }
        if key == attribute {
            let value = xml_unescape(raw);
            if value.is_empty() || value.len() > MAX_TOOL_NAME_BYTES {
                return None;
            }
            selected = Some(value);
        }
        rest = after.trim_start();
    }
    selected
}

fn xml_unescape(value: &str) -> String {
    value
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn values_to_calls(protocol: &str, values: Vec<serde_json::Value>) -> ToolParseOutcome {
    if values.is_empty() || values.len() > MAX_TOOL_CALLS {
        return ToolParseOutcome::Malformed(format!(
            "{protocol} must contain from 1 to {MAX_TOOL_CALLS} calls"
        ));
    }
    let mut ids = BTreeSet::new();
    let mut calls = Vec::with_capacity(values.len());
    for (index, value) in values.into_iter().enumerate() {
        let Some(name) = value.get("name").and_then(serde_json::Value::as_str) else {
            return ToolParseOutcome::Malformed(format!(
                "{protocol} call {index} is missing a string name"
            ));
        };
        if name.is_empty() || name.len() > MAX_TOOL_NAME_BYTES {
            return ToolParseOutcome::Malformed(format!(
                "{protocol} call {index} name must contain 1 to {MAX_TOOL_NAME_BYTES} bytes"
            ));
        }
        let id = value
            .get("id")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("call_{index}"));
        if id.is_empty() || id.len() > MAX_TOOL_CALL_ID_BYTES || !ids.insert(id.clone()) {
            return ToolParseOutcome::Malformed(format!(
                "{protocol} call {index} has an empty, oversized, or duplicate id"
            ));
        }
        let Some(arguments) = value.get("arguments").or_else(|| value.get("parameters")) else {
            return ToolParseOutcome::Malformed(format!(
                "{protocol} call {index} is missing required arguments or parameters"
            ));
        };
        if !arguments.is_object() {
            return ToolParseOutcome::Malformed(format!(
                "{protocol} call {index} arguments or parameters must be a JSON object"
            ));
        }
        let arguments = match serde_json::to_string(arguments) {
            Ok(arguments) if arguments.len() <= MAX_TOOL_PAYLOAD_BYTES => arguments,
            Ok(_) => {
                return ToolParseOutcome::Malformed(format!(
                    "{protocol} call {index} arguments exceed the {MAX_TOOL_PAYLOAD_BYTES}-byte limit"
                ));
            }
            Err(error) => {
                return ToolParseOutcome::Malformed(format!(
                    "{protocol} call {index} arguments cannot be encoded: {error}"
                ));
            }
        };
        calls.push(ToolCall {
            id,
            name: name.to_string(),
            arguments,
        });
    }
    ToolParseOutcome::CompleteSoFar(calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn protocol(identity: &str) -> ToolProtocol {
        ToolProtocol::from_declaration(&ToolProtocolDeclaration {
            identity: identity.to_string(),
            version: "v1".to_string(),
        })
        .unwrap()
    }

    #[test]
    fn chunk_boundaries_do_not_change_declared_protocol_outcomes() {
        for (identity, input) in [
            (
                "tagged-json",
                "<tool_call>{\"id\":\"weather-1\",\"name\":\"weather\",\"arguments\":{\"city\":\"A\\\\\\\"B\"}}</tool_call>",
            ),
            (
                "atem-xml",
                "<atem:invoke name=\"weather\"><atem:parameter name=\"city\">\"Paris\"</atem:parameter></atem:invoke>",
            ),
        ] {
            let resolved = protocol(identity);
            let expected = resolved.parse(input);
            for split in 0..=input.len() {
                if !input.is_char_boundary(split) {
                    continue;
                }
                let mut stream = ToolCallStream::default();
                stream.push(resolved, &input[..split]);
                assert_eq!(
                    stream.push(resolved, &input[split..]),
                    expected,
                    "{identity} split at {split}"
                );
            }
        }
    }

    #[test]
    fn exact_identity_and_version_select_one_parser() {
        for declaration in [
            ToolProtocolDeclaration {
                identity: "tagged-json".to_string(),
                version: "v1".to_string(),
            },
            ToolProtocolDeclaration {
                identity: "atem-xml".to_string(),
                version: "v1".to_string(),
            },
        ] {
            assert!(resolve(&declaration, Path::new("fixture.yaml")).is_ok());
        }
        let error = resolve(
            &ToolProtocolDeclaration {
                identity: "tagged-json".to_string(),
                version: "v2".to_string(),
            },
            Path::new("fixture.yaml"),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("fixture.yaml"), "{error}");
        assert!(error.contains("'tagged-json@v2'"), "{error}");
        assert!(error.contains("version is not registered"), "{error}");
        assert!(
            error.contains("do not add required_capabilities"),
            "{error}"
        );
    }

    #[test]
    fn incomplete_is_nonterminal_until_finish_and_malformed_latches() {
        let protocol = protocol("tagged-json");
        let mut stream = ToolCallStream::default();
        assert_eq!(
            stream.push(protocol, "<tool_cal"),
            ToolParseOutcome::Incomplete
        );
        assert_eq!(stream.finish(protocol), ToolParseOutcome::Incomplete);
        let mut stream = ToolCallStream::default();
        assert_eq!(
            stream.push(
                protocol,
                r#"<tool_call>{"name":"read","arguments":{"path":"src/"#
            ),
            ToolParseOutcome::Incomplete
        );
        assert!(
            protocol
                .incremental_output_error(&ToolParseOutcome::Incomplete, "chunk")
                .is_none()
        );
        assert!(matches!(
            stream.push(protocol, r#"lib.rs"}}</tool_call>"#),
            ToolParseOutcome::CompleteSoFar(_)
        ));

        let mut malformed = ToolCallStream::default();
        assert!(matches!(
            malformed.push(protocol, "<tool_call>{bad}</tool_call>"),
            ToolParseOutcome::Malformed(_)
        ));
        assert!(matches!(
            malformed.push(protocol, "<tool_call>{}</tool_call>"),
            ToolParseOutcome::Malformed(_)
        ));
    }

    #[test]
    fn empty_output_is_a_terminal_no_call_for_every_protocol() {
        for identity in ["tagged-json", "atem-xml"] {
            let protocol = protocol(identity);
            assert_eq!(protocol.parse(" \n\t"), ToolParseOutcome::NoCall);
            assert_eq!(
                ToolCallStream::default().finish(protocol),
                ToolParseOutcome::NoCall
            );
        }
    }

    #[test]
    fn tagged_json_requires_object_arguments_and_atem_requires_envelope_only_text() {
        let tagged = protocol("tagged-json");
        for input in [
            r#"<tool_call>{"name":"read"}</tool_call>"#,
            r#"<tool_call>{"name":"read","arguments":null}</tool_call>"#,
            r#"<tool_call>{"name":"read","arguments":[]}</tool_call>"#,
        ] {
            assert!(matches!(
                tagged.parse(input),
                ToolParseOutcome::Malformed(_)
            ));
        }
        assert!(matches!(
            tagged.parse(r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#),
            ToolParseOutcome::CompleteSoFar(_)
        ));

        let atem = protocol("atem-xml");
        let call = r#"<atem:invoke name="read"></atem:invoke>"#;
        for input in [format!("junk{call}"), format!("{call}junk")] {
            assert!(matches!(atem.parse(&input), ToolParseOutcome::Malformed(_)));
        }
    }

    #[test]
    fn multiple_calls_and_the_payload_bound_are_enforced() {
        let protocol = protocol("tagged-json");
        let input = concat!(
            r#"<tool_call>{"id":"one","name":"read","arguments":{}}</tool_call>"#,
            "\n",
            r#"<tool_call>{"id":"two","name":"write","parameters":{"path":"x"}}</tool_call>"#
        );
        let ToolParseOutcome::CompleteSoFar(calls) = protocol.parse(input) else {
            panic!("multiple calls must parse");
        };
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].name, "write");
        assert!(matches!(
            protocol.parse(&"x".repeat(MAX_TOOL_PAYLOAD_BYTES + 1)),
            ToolParseOutcome::Malformed(message) if message.contains("byte protocol limit")
        ));
    }

    #[test]
    fn adjacent_calls_are_chunk_independent_and_only_finish_makes_them_terminal() {
        for (identity, envelope) in [
            (
                "tagged-json",
                r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#,
            ),
            ("atem-xml", r#"<atem:invoke name="read"></atem:invoke>"#),
        ] {
            let protocol = protocol(identity);
            let input = format!("{envelope}\n{envelope}\t{envelope}");
            let mut stream = ToolCallStream::default();
            for character in input.chars() {
                stream.push(protocol, &character.to_string());
            }
            assert!(matches!(
                protocol.parse(&input),
                ToolParseOutcome::CompleteSoFar(ref calls) if calls.len() == 3
            ));
            assert!(matches!(
                stream.finish(protocol),
                ToolParseOutcome::TerminalComplete(ref calls) if calls.len() == 3
            ));
        }
    }

    #[test]
    fn a_complete_envelope_followed_by_a_partial_one_stays_incomplete() {
        for (identity, complete, partial) in [
            (
                "tagged-json",
                r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#,
                "<tool_call>",
            ),
            (
                "atem-xml",
                r#"<atem:invoke name="read"></atem:invoke>"#,
                "<atem:invoke",
            ),
        ] {
            let protocol = protocol(identity);
            let mut stream = ToolCallStream::default();
            assert!(matches!(
                stream.push(protocol, complete),
                ToolParseOutcome::CompleteSoFar(ref calls) if calls.len() == 1
            ));
            assert_eq!(stream.push(protocol, partial), ToolParseOutcome::Incomplete);
            assert_eq!(stream.finish(protocol), ToolParseOutcome::Incomplete);
        }
    }

    #[test]
    fn stream_byte_limit_covers_the_whole_pending_call_sequence() {
        let protocol = protocol("tagged-json");
        let envelope = r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#;
        let mut stream = ToolCallStream::default();
        assert!(matches!(
            stream.push(protocol, envelope),
            ToolParseOutcome::CompleteSoFar(ref calls) if calls.len() == 1
        ));
        assert!(matches!(
            stream.push(protocol, &" ".repeat(MAX_TOOL_PAYLOAD_BYTES - envelope.len())),
            ToolParseOutcome::CompleteSoFar(ref calls) if calls.len() == 1
        ));
        assert!(matches!(
            stream.push(protocol, " "),
            ToolParseOutcome::Malformed(message) if message.contains("byte protocol limit")
        ));
    }

    #[test]
    fn from_chat_template_source_distinguishes_tagged_xml_tagged_json_and_plain_templates() {
        let qwen4 = r#"
{%- if tools %}
<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
</function>
</tool_call>
{%- endif %}
"#;
        assert_eq!(
            ToolProtocol::from_chat_template_source(qwen4),
            Some(ToolProtocol::TaggedFunctionXmlV1)
        );

        let qwen3_json = r#"
{%- if tools %}
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>
{%- endif %}
"#;
        assert_eq!(
            ToolProtocol::from_chat_template_source(qwen3_json),
            Some(ToolProtocol::TaggedJsonV1)
        );

        let plain = "{%- for m in messages %}{{ m.content }}{%- endfor %}";
        assert_eq!(ToolProtocol::from_chat_template_source(plain), None);
    }
}
