//! Incremental and terminal tool-call parsers for modern GGUF chat-template
//! wire protocols:
//! - `gemma4-call@v1` (`<|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>`)
//! - `harmony-call@v1` (`to=functions.name ... <|message|>{...}<|call|>`, GPT-OSS)
//! - `mistral-tool-calls@v1` (`[TOOL_CALLS]name[ARGS]{...}` and `[TOOL_CALLS][{...}]`)
//! - `glm-arg-xml@v1` (`<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`)
//! - `deepseek-tool-calls@v1` (`<｜tool▁call▁begin｜>...<｜tool▁call▁end｜>`)
//! - `granite-tool-call@v1` (`<|tool_call|>[{...}]` / `<|tool_call|>{...}`)
//! - `pythonic-call@v1` (`<|tool_call_start|>[fn(k="v")]<|tool_call_end|>`, `<|python_tag|>...`, `[fn(k="v")]`)

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use super::tagged_function_xml::{
    decode_parameter_value_with_schema, order_parameters, trailing_prefix_len,
};
use super::{
    MAX_TOOL_CALL_ID_BYTES, MAX_TOOL_CALLS, MAX_TOOL_NAME_BYTES, MAX_TOOL_PAYLOAD_BYTES, ToolCall,
    ToolCallFragment, ToolContentParts, ToolParseOutcome, ToolProtocolError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Dialect {
    Gemma4,
    Harmony,
    Mistral,
    GlmArgXml,
    DeepSeek,
    Granite,
    Pythonic,
}

pub(super) const GEMMA4_MARKERS: &[&str] = &["<|tool_call>", "<tool_call|>", "<|\"|>"];
pub(super) const HARMONY_MARKERS: &[&str] = &[
    "<|start|>",
    "<|end|>",
    "<|channel|>",
    "<|constrain|>",
    "<|message|>",
    "<|call|>",
    "<|return|>",
];
pub(super) const MISTRAL_MARKERS: &[&str] = &["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"];
pub(super) const GLM_MARKERS: &[&str] = &[
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
];
pub(super) const DEEPSEEK_MARKERS: &[&str] = &[
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜tool▁call▁begin｜>",
    "<｜tool▁call▁end｜>",
    "<｜tool▁sep｜>",
];
pub(super) const GRANITE_MARKERS: &[&str] = &["<|tool_call|>"];
pub(super) const PYTHONIC_MARKERS: &[&str] =
    &["<|tool_call_start|>", "<|tool_call_end|>", "<|python_tag|>"];

enum ScanResult {
    NoCall,
    Incomplete(Vec<ToolCallFragment>),
    Complete {
        calls: Vec<ToolCall>,
        prefix: String,
        suffix: String,
    },
}

/// Maximum nested container depth permitted in Gemma 4 and Pythonic parsers.
const MAX_NESTING_DEPTH: usize = 64;

fn dialect_name(dialect: Dialect) -> &'static str {
    match dialect {
        Dialect::Gemma4 => "gemma4-call@v1",
        Dialect::Harmony => "harmony-call@v1",
        Dialect::Mistral => "mistral-tool-calls@v1",
        Dialect::GlmArgXml => "glm-arg-xml@v1",
        Dialect::DeepSeek => "deepseek-tool-calls@v1",
        Dialect::Granite => "granite-tool-call@v1",
        Dialect::Pythonic => "pythonic-call@v1",
    }
}

fn triggers(dialect: Dialect) -> &'static [&'static str] {
    match dialect {
        Dialect::Gemma4 => &["<|tool_call>"],
        Dialect::Harmony => &["<|start|>assistant", "<|channel|>commentary"],
        Dialect::Mistral => &["[TOOL_CALLS]"],
        Dialect::GlmArgXml => &["<tool_call>"],
        Dialect::DeepSeek => &["<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>"],
        Dialect::Granite => &["<|tool_call|>"],
        Dialect::Pythonic => &["<|tool_call_start|>", "<|python_tag|>"],
    }
}

pub(super) fn prefix(dialect: Dialect, input: &str) -> Option<&str> {
    if dialect == Dialect::Harmony {
        if let Some(pos) = find_first_harmony_call_start(input) {
            let before = &input[..pos];
            return (!before.is_empty()).then_some(before);
        }
        let hold = triggers(dialect)
            .iter()
            .map(|t| trailing_prefix_len(input, t))
            .max()
            .unwrap_or(0);
        let safe = &input[..input.len() - hold];
        return (!safe.is_empty()).then_some(safe);
    }
    if dialect == Dialect::Pythonic {
        // Explicit delimiters hold back only their trigger prefix; bare `[fn(...)]`
        // or Llama 3 `{...}` starts at index 0 so leading prose stays visible.
        let mut earliest = None::<usize>;
        for trig in triggers(dialect) {
            if let Some(pos) = input.find(trig) {
                earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
            }
        }
        if let Some(pos) = earliest {
            let before = &input[..pos];
            return (!before.is_empty()).then_some(before);
        }
        let trimmed = input.trim_start();
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            return None;
        }
        let hold = triggers(dialect)
            .iter()
            .map(|t| trailing_prefix_len(input, t))
            .max()
            .unwrap_or(0);
        let safe = &input[..input.len() - hold];
        return (!safe.is_empty()).then_some(safe);
    }
    let mut earliest = None::<usize>;
    for trig in triggers(dialect) {
        if let Some(pos) = input.find(trig) {
            earliest = Some(earliest.map_or(pos, |cur| cur.min(pos)));
        }
    }
    if let Some(pos) = earliest {
        let before = &input[..pos];
        return (!before.is_empty()).then_some(before);
    }
    let hold = triggers(dialect)
        .iter()
        .map(|t| trailing_prefix_len(input, t))
        .max()
        .unwrap_or(0);
    let safe = &input[..input.len() - hold];
    (!safe.is_empty()).then_some(safe)
}

pub(super) fn parse_with_schemas(
    dialect: Dialect,
    input: &str,
    terminal: bool,
    schemas: Option<&BTreeMap<String, Value>>,
) -> ToolParseOutcome {
    match scan(dialect, input, terminal, schemas) {
        Ok(ScanResult::NoCall) => ToolParseOutcome::NoCall,
        Ok(ScanResult::Incomplete(_)) => ToolParseOutcome::Incomplete,
        Ok(ScanResult::Complete { calls, .. }) => {
            if terminal {
                ToolParseOutcome::TerminalComplete(calls)
            } else {
                ToolParseOutcome::CompleteSoFar(calls)
            }
        }
        Err(reason) => ToolParseOutcome::Malformed(reason),
    }
}

pub(super) fn fragments_with_schemas(
    dialect: Dialect,
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
) -> Result<Vec<ToolCallFragment>, String> {
    match scan(dialect, input, false, schemas)? {
        ScanResult::NoCall => Ok(Vec::new()),
        ScanResult::Incomplete(frags) => Ok(frags),
        ScanResult::Complete { calls, .. } => Ok(calls
            .into_iter()
            .enumerate()
            .map(|(index, call)| ToolCallFragment {
                index,
                id: Some(call.id),
                name: call.name,
                arguments: call.arguments,
                envelope_complete: true,
            })
            .collect()),
    }
}

pub(super) fn content_parts(
    dialect: Dialect,
    input: &str,
) -> Result<ToolContentParts, ToolProtocolError> {
    match scan(dialect, input, true, None).map_err(ToolProtocolError)? {
        ScanResult::Complete { prefix, suffix, .. } => Ok(ToolContentParts { prefix, suffix }),
        ScanResult::NoCall => Ok(ToolContentParts {
            prefix: input.to_owned(),
            suffix: String::new(),
        }),
        ScanResult::Incomplete(_) => Err(ToolProtocolError(format!(
            "{} envelope is incomplete",
            dialect_name(dialect)
        ))),
    }
}

fn validate_call(
    protocol: &str,
    index: usize,
    name: &str,
    id: Option<&str>,
    arguments: &Value,
    seen_ids: &mut BTreeSet<String>,
) -> Result<ToolCall, String> {
    if index >= MAX_TOOL_CALLS {
        return Err(format!(
            "{protocol} exceeds the {MAX_TOOL_CALLS}-call limit"
        ));
    }
    let name = name.trim();
    if name.is_empty() || name.len() > MAX_TOOL_NAME_BYTES {
        return Err(format!(
            "{protocol} call {index} name must contain 1 to {MAX_TOOL_NAME_BYTES} bytes"
        ));
    }
    let call_id = id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("call_{index}"));
    if call_id.len() > MAX_TOOL_CALL_ID_BYTES || !seen_ids.insert(call_id.clone()) {
        return Err(format!(
            "{protocol} call {index} has an empty, oversized, or duplicate id"
        ));
    }
    if !arguments.is_object() {
        return Err(format!(
            "{protocol} call {index} arguments must be a JSON object"
        ));
    }
    let encoded = serde_json::to_string(arguments)
        .map_err(|e| format!("{protocol} call {index} arguments cannot be encoded: {e}"))?;
    if encoded.len() > MAX_TOOL_PAYLOAD_BYTES {
        return Err(format!(
            "{protocol} call {index} arguments exceed the {MAX_TOOL_PAYLOAD_BYTES}-byte limit"
        ));
    }
    Ok(ToolCall {
        id: call_id,
        name: name.to_owned(),
        arguments: encoded,
    })
}

fn append_calls_from_json_value(
    protocol: &str,
    val: Value,
    out: &mut Vec<ToolCall>,
    seen_ids: &mut BTreeSet<String>,
) -> Result<(), String> {
    let items = match val {
        Value::Array(arr) => arr,
        obj @ Value::Object(_) => vec![obj],
        _ => {
            return Err(format!(
                "{protocol} payload must be a JSON call object or array of call objects"
            ));
        }
    };
    if items.is_empty() || out.len() + items.len() > MAX_TOOL_CALLS {
        return Err(format!(
            "{protocol} must contain from 1 to {MAX_TOOL_CALLS} calls"
        ));
    }
    for item in items {
        let index = out.len();
        let obj = item
            .as_object()
            .ok_or_else(|| format!("{protocol} call {index} must be a JSON object"))?;
        let inner = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        let name = inner
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{protocol} call {index} is missing a string name"))?;
        let id = match obj.get("id").or_else(|| inner.get("id")) {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => Some(s.as_str()),
            Some(_) => {
                return Err(format!(
                    "{protocol} call {index} explicit id must be a non-empty string"
                ));
            }
        };
        let raw_args = inner
            .get("arguments")
            .or_else(|| inner.get("parameters"))
            .ok_or_else(|| {
                format!("{protocol} call {index} is missing required arguments or parameters")
            })?;
        let parsed_args = match raw_args {
            Value::String(s) => serde_json::from_str::<Value>(s).map_err(|e| {
                format!("{protocol} call {index} stringified arguments are invalid JSON: {e}")
            })?,
            other => other.clone(),
        };
        out.push(validate_call(
            protocol,
            index,
            name,
            id,
            &parsed_args,
            seen_ids,
        )?);
    }
    Ok(())
}

fn calls_from_json_value(protocol: &str, val: Value) -> Result<Vec<ToolCall>, String> {
    let mut out = Vec::new();
    let mut seen_ids = BTreeSet::new();
    append_calls_from_json_value(protocol, val, &mut out, &mut seen_ids)?;
    Ok(out)
}

fn scan(
    dialect: Dialect,
    input: &str,
    terminal: bool,
    schemas: Option<&BTreeMap<String, Value>>,
) -> Result<ScanResult, String> {
    match dialect {
        Dialect::Gemma4 => scan_gemma4(input, terminal),
        Dialect::Harmony => scan_harmony(input, terminal),
        Dialect::Mistral => scan_mistral(input, terminal),
        Dialect::GlmArgXml => scan_glm_arg_xml(input, terminal, schemas),
        Dialect::DeepSeek => scan_deepseek(input, terminal),
        Dialect::Granite => scan_granite(input, terminal),
        Dialect::Pythonic => scan_pythonic(input, terminal),
    }
}

// ============================================================================
// 1. Google Gemma 4: <|tool_call>call:NAME{k:<|"|>v<|"|>,n:1}<tool_call|>
// ============================================================================

const GEMMA4_OPEN: &str = "<|tool_call>";
const GEMMA4_CLOSE: &str = "<tool_call|>";
const GEMMA4_QUOTE: &str = "<|\"|>";

fn scan_gemma4(input: &str, terminal: bool) -> Result<ScanResult, String> {
    let Some(first) = input.find(GEMMA4_OPEN) else {
        if !terminal && trailing_prefix_len(input, GEMMA4_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        return Ok(ScanResult::NoCall);
    };
    let prefix = input[..first].to_owned();
    let mut rest = &input[first..];
    let mut calls = Vec::new();
    let mut seen_ids = BTreeSet::new();

    while let Some(after_open) = rest.strip_prefix(GEMMA4_OPEN) {
        let Some(close_pos) = after_open.find(GEMMA4_CLOSE) else {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        };
        let body = after_open[..close_pos].trim();
        let (name, args) = parse_gemma4_call_body(body)?;
        calls.push(validate_call(
            "gemma4-call@v1",
            calls.len(),
            &name,
            None,
            &args,
            &mut seen_ids,
        )?);
        let after_close = &after_open[close_pos + GEMMA4_CLOSE.len()..];
        let trimmed = after_close.trim_start();
        if trimmed.starts_with(GEMMA4_OPEN) {
            rest = trimmed;
            continue;
        }
        if !terminal && trailing_prefix_len(trimmed, GEMMA4_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        }
        rest = after_close;
        break;
    }

    Ok(ScanResult::Complete {
        calls,
        prefix,
        suffix: rest.to_owned(),
    })
}

fn parse_gemma4_call_body(body: &str) -> Result<(String, Value), String> {
    let after_call = body
        .strip_prefix("call:")
        .ok_or_else(|| "gemma4-call@v1 envelope must start with `call:`".to_owned())?;
    let brace = after_call
        .find('{')
        .ok_or_else(|| "gemma4-call@v1 call is missing `{...}` argument object".to_owned())?;
    let name = after_call[..brace].trim().to_owned();
    let mut cursor = Gemma4Parser::new(&after_call[brace..]);
    let args = cursor.parse_object()?;
    cursor.skip_ws();
    if !cursor.is_eof() {
        return Err(format!(
            "gemma4-call@v1 has unexpected trailing text {:?} after arguments",
            cursor.rest()
        ));
    }
    Ok((name, Value::Object(args)))
}

struct Gemma4Parser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> Gemma4Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
        }
    }
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }
    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }
    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    fn parse_object(&mut self) -> Result<Map<String, Value>, String> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(format!(
                "gemma4-call@v1 exceeds maximum nesting depth {MAX_NESTING_DEPTH}"
            ));
        }
        self.depth += 1;
        let res = self.parse_object_inner();
        self.depth -= 1;
        res
    }
    fn parse_object_inner(&mut self) -> Result<Map<String, Value>, String> {
        self.skip_ws();
        if !self.rest().starts_with('{') {
            return Err("gemma4-call@v1 expected `{`".into());
        }
        self.pos += 1;
        let mut map = Map::new();
        self.skip_ws();
        if self.rest().starts_with('}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_key()?;
            self.skip_ws();
            if !self.rest().starts_with(':') {
                return Err(format!("gemma4-call@v1 expected `:` after key {key:?}"));
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
                self.skip_ws();
                if self.rest().starts_with('}') {
                    self.pos += 1;
                    return Ok(map);
                }
            } else if self.rest().starts_with('}') {
                self.pos += 1;
                return Ok(map);
            } else {
                return Err("gemma4-call@v1 expected `,` or `}` in object".into());
            }
        }
    }
    fn parse_key(&mut self) -> Result<String, String> {
        if self.rest().starts_with(GEMMA4_QUOTE) {
            return self.parse_gemma_string();
        }
        if self.rest().starts_with('"') {
            return self.parse_json_string();
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch == ':' || ch == '}' || ch == ',' || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let key = self.src[start..self.pos].trim();
        if key.is_empty() {
            return Err("gemma4-call@v1 encountered empty object key".into());
        }
        Ok(key.to_owned())
    }
    fn parse_gemma_string(&mut self) -> Result<String, String> {
        self.pos += GEMMA4_QUOTE.len();
        let Some(end) = self.rest().find(GEMMA4_QUOTE) else {
            return Err("gemma4-call@v1 unterminated `<|\"|>` string".into());
        };
        let s = self.rest()[..end].to_owned();
        self.pos += end + GEMMA4_QUOTE.len();
        Ok(s)
    }
    fn parse_json_string(&mut self) -> Result<String, String> {
        let mut de = serde_json::Deserializer::from_str(self.rest()).into_iter::<String>();
        let Some(Ok(s)) = de.next() else {
            return Err("gemma4-call@v1 malformed quoted string".into());
        };
        self.pos += de.byte_offset();
        Ok(s)
    }
    fn parse_array(&mut self) -> Result<Vec<Value>, String> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(format!(
                "gemma4-call@v1 exceeds maximum nesting depth {MAX_NESTING_DEPTH}"
            ));
        }
        self.depth += 1;
        let res = self.parse_array_inner();
        self.depth -= 1;
        res
    }
    fn parse_array_inner(&mut self) -> Result<Vec<Value>, String> {
        self.pos += 1; // `[`
        let mut items = Vec::new();
        self.skip_ws();
        if self.rest().starts_with(']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            self.skip_ws();
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
                self.skip_ws();
                if self.rest().starts_with(']') {
                    self.pos += 1;
                    return Ok(items);
                }
            } else if self.rest().starts_with(']') {
                self.pos += 1;
                return Ok(items);
            } else {
                return Err("gemma4-call@v1 expected `,` or `]` in array".into());
            }
        }
    }
    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        if self.rest().starts_with(GEMMA4_QUOTE) {
            return Ok(Value::String(self.parse_gemma_string()?));
        }
        if self.rest().starts_with('"') {
            return Ok(Value::String(self.parse_json_string()?));
        }
        if self.rest().starts_with('{') {
            return Ok(Value::Object(self.parse_object()?));
        }
        if self.rest().starts_with('[') {
            return Ok(Value::Array(self.parse_array()?));
        }
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if matches!(ch, ',' | '}' | ']') || ch.is_whitespace() {
                break;
            }
            self.pos += ch.len_utf8();
        }
        let raw = &self.src[start..self.pos];
        if raw.is_empty() {
            return Err("gemma4-call@v1 expected a value".into());
        }
        match raw {
            "true" | "True" => Ok(Value::Bool(true)),
            "false" | "False" => Ok(Value::Bool(false)),
            "null" | "None" => Ok(Value::Null),
            _ => serde_json::from_str::<Value>(raw)
                .map_err(|_| format!("gemma4-call@v1 invalid scalar value {raw:?}")),
        }
    }
}

// ============================================================================
// 2. OpenAI GPT-OSS Harmony: to=functions.NAME ... <|message|>{...}<|call|>
// ============================================================================

const HARMONY_START_ASST: &str = "<|start|>assistant";
const HARMONY_COMMENTARY: &str = "<|channel|>commentary";
const HARMONY_FN_PREFIX: &str = "to=functions.";
const HARMONY_MESSAGE: &str = "<|message|>";
const HARMONY_CALL_END: &str = "<|call|>";

/// Locate the next Harmony tool-call message header starting at or after
/// `from`. Only matches `to=functions.<name>` inside an actual Harmony header
/// (`<|start|>assistant...<|message|>` or `<|channel|>commentary...<|message|>`),
/// never inside `<|message|>...` body text.
fn find_next_harmony_header(input: &str, mut from: usize) -> Option<(usize, usize)> {
    while from < input.len() {
        let slice = &input[from..];
        let next_start = slice.find(HARMONY_START_ASST).map(|i| from + i);
        let next_comm = slice.find(HARMONY_COMMENTARY).map(|i| from + i);
        let hdr_start = match (next_start, next_comm) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        let hdr_tail = &input[hdr_start..];
        // Header spans up to `<|message|>` (or end-of-buffer while streaming).
        let msg_rel = hdr_tail.find(HARMONY_MESSAGE);
        let header_slice = match msg_rel {
            Some(m) => &hdr_tail[..m],
            None => hdr_tail,
        };
        if let Some(fn_rel) = header_slice.find(HARMONY_FN_PREFIX) {
            // Confirm `commentary` is also present when header is complete.
            if msg_rel.is_none() || header_slice.contains("commentary") {
                return Some((hdr_start, hdr_start + fn_rel));
            }
        }
        // Advance past this non-tool message's body (`<|end|>` or `<|return|>`),
        // or stop if the non-tool message has not yet closed.
        let m = msg_rel?;
        let body_start = hdr_start + m + HARMONY_MESSAGE.len();
        let body_tail = &input[body_start..];
        let rel = [
            body_tail.find("<|end|>").map(|i| i + "<|end|>".len()),
            body_tail.find("<|return|>").map(|i| i + "<|return|>".len()),
            body_tail
                .find(HARMONY_CALL_END)
                .map(|i| i + HARMONY_CALL_END.len()),
            body_tail.find(HARMONY_START_ASST),
        ]
        .into_iter()
        .flatten()
        .min()?;
        from = body_start + rel;
    }
    None
}

fn find_first_harmony_call_start(input: &str) -> Option<usize> {
    find_next_harmony_header(input, 0).map(|(start, _)| start)
}

fn scan_harmony(input: &str, terminal: bool) -> Result<ScanResult, String> {
    let Some((first_start, _)) = find_next_harmony_header(input, 0) else {
        if !terminal
            && triggers(Dialect::Harmony)
                .iter()
                .any(|t| trailing_prefix_len(input, t) > 0)
        {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        return Ok(ScanResult::NoCall);
    };
    let prefix = input[..first_start].to_owned();
    let mut cursor = first_start;
    let mut calls = Vec::new();
    let mut seen_ids = BTreeSet::new();

    while let Some((_hdr_start, fn_start)) = find_next_harmony_header(input, cursor) {
        let fn_pos = fn_start + HARMONY_FN_PREFIX.len();
        let after_fn = &input[fn_pos..];
        let name_end = after_fn
            .find(|c: char| c.is_whitespace() || c == '<')
            .unwrap_or(after_fn.len());
        let name = after_fn[..name_end].trim();
        let after_name = &after_fn[name_end..];
        let Some(msg_rel) = after_name.find(HARMONY_MESSAGE) else {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        };
        let body_start = fn_pos + name_end + msg_rel + HARMONY_MESSAGE.len();
        let after_msg = &input[body_start..];
        let Some(end_rel) = after_msg.find(HARMONY_CALL_END) else {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        };
        let json_body = after_msg[..end_rel].trim();
        let args: Value = serde_json::from_str(json_body)
            .map_err(|e| format!("harmony-call@v1 invalid JSON arguments for {name:?}: {e}"))?;
        calls.push(validate_call(
            "harmony-call@v1",
            calls.len(),
            name,
            None,
            &args,
            &mut seen_ids,
        )?);
        cursor = body_start + end_rel + HARMONY_CALL_END.len();
    }

    let suffix = &input[cursor..];
    if !terminal
        && triggers(Dialect::Harmony)
            .iter()
            .any(|t| trailing_prefix_len(suffix, t) > 0)
    {
        return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
    }
    Ok(ScanResult::Complete {
        calls,
        prefix,
        suffix: suffix.to_owned(),
    })
}

// ============================================================================
// 3. Mistral 3 / Ministral 3 / Devstral 2 / Mistral 4 / Nemo: [TOOL_CALLS]
// ============================================================================

const MISTRAL_OPEN: &str = "[TOOL_CALLS]";
const MISTRAL_ARGS: &str = "[ARGS]";
const MISTRAL_CALL_ID: &str = "[CALL_ID]";

fn scan_mistral(input: &str, terminal: bool) -> Result<ScanResult, String> {
    let Some(first) = input.find(MISTRAL_OPEN) else {
        if !terminal && trailing_prefix_len(input, MISTRAL_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        return Ok(ScanResult::NoCall);
    };
    let prefix = input[..first].to_owned();
    let mut rest = &input[first..];
    let mut calls = Vec::new();
    let mut seen_ids = BTreeSet::new();

    while let Some(after_open) = rest.strip_prefix(MISTRAL_OPEN) {
        let trimmed = after_open.trim_start();
        if trimmed.is_empty() {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        }
        if trimmed.starts_with('[') || trimmed.starts_with('{') {
            // Classic Mistral v3/v7 JSON array or object form.
            let Some((val, consumed)) = parse_leading_json_value(trimmed, terminal)? else {
                return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
            };
            append_calls_from_json_value("mistral-tool-calls@v1", val, &mut calls, &mut seen_ids)?;
            rest = &trimmed[consumed..];
            let next_trim = rest.trim_start();
            if next_trim.starts_with(MISTRAL_OPEN) {
                rest = next_trim;
                continue;
            }
            if !terminal && trailing_prefix_len(next_trim, MISTRAL_OPEN) > 0 {
                return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
            }
            break;
        }

        // Modern Mistral v11/v13 (`Ministral-3`, `Devstral-2`, `Mistral-4`):
        // `[TOOL_CALLS]name[CALL_ID]id[ARGS]{...}` or `[TOOL_CALLS]name[ARGS]{...}`.
        let Some(args_pos) = trimmed.find(MISTRAL_ARGS) else {
            return if terminal {
                Err("mistral-tool-calls@v1 call is missing `[ARGS]` delimiter".into())
            } else {
                Ok(ScanResult::Incomplete(calls_to_fragments(&calls)))
            };
        };
        let head = &trimmed[..args_pos];
        let (name, call_id) = if let Some((n, id)) = head.split_once(MISTRAL_CALL_ID) {
            (n.trim(), Some(id.trim()))
        } else {
            (head.trim(), None)
        };
        let after_args = trimmed[args_pos + MISTRAL_ARGS.len()..].trim_start();
        if after_args.is_empty() {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        }
        let Some((args_val, consumed)) = parse_leading_json_value(after_args, terminal)? else {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        };
        calls.push(validate_call(
            "mistral-tool-calls@v1",
            calls.len(),
            name,
            call_id,
            &args_val,
            &mut seen_ids,
        )?);
        rest = &after_args[consumed..];
        let next_trim = rest.trim_start();
        if next_trim.starts_with(MISTRAL_OPEN) {
            rest = next_trim;
            continue;
        }
        if !terminal && trailing_prefix_len(next_trim, MISTRAL_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        }
        break;
    }

    Ok(ScanResult::Complete {
        calls,
        prefix,
        suffix: rest.to_owned(),
    })
}

// ============================================================================
// 4. GLM-4.5 / 4.7: <tool_call>NAME\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>
// ============================================================================

const GLM_OPEN: &str = "<tool_call>";
const GLM_CLOSE: &str = "</tool_call>";
const GLM_KEY_OPEN: &str = "<arg_key>";
const GLM_KEY_CLOSE: &str = "</arg_key>";
const GLM_VAL_OPEN: &str = "<arg_value>";
const GLM_VAL_CLOSE: &str = "</arg_value>";

fn scan_glm_arg_xml(
    input: &str,
    terminal: bool,
    schemas: Option<&BTreeMap<String, Value>>,
) -> Result<ScanResult, String> {
    let Some(first) = input.find(GLM_OPEN) else {
        if !terminal && trailing_prefix_len(input, GLM_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        return Ok(ScanResult::NoCall);
    };
    let prefix = input[..first].to_owned();
    let mut rest = &input[first..];
    let mut calls = Vec::new();
    let mut seen_ids = BTreeSet::new();

    while let Some(after_open) = rest.strip_prefix(GLM_OPEN) {
        let Some(close_pos) = after_open.find(GLM_CLOSE) else {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        };
        let body = after_open[..close_pos].trim();
        let (name, mut arg_cursor) = if let Some(key_pos) = body.find(GLM_KEY_OPEN) {
            (body[..key_pos].trim(), &body[key_pos..])
        } else {
            (body.trim(), "")
        };
        if name.is_empty() || name.len() > MAX_TOOL_NAME_BYTES {
            return Err("glm-arg-xml@v1 call has empty or oversized function name".into());
        }
        let mut params = Map::new();
        while !arg_cursor.trim().is_empty() {
            let trimmed = arg_cursor.trim_start();
            let Some(after_ko) = trimmed.strip_prefix(GLM_KEY_OPEN) else {
                return Err("glm-arg-xml@v1 expected `<arg_key>`".into());
            };
            let Some(kc) = after_ko.find(GLM_KEY_CLOSE) else {
                return Err("glm-arg-xml@v1 missing `</arg_key>`".into());
            };
            let key = after_ko[..kc].trim();
            if key.is_empty() || key.len() > MAX_TOOL_NAME_BYTES {
                return Err("glm-arg-xml@v1 empty or oversized arg_key".into());
            }
            let after_kc = after_ko[kc + GLM_KEY_CLOSE.len()..].trim_start();
            let Some(after_vo) = after_kc.strip_prefix(GLM_VAL_OPEN) else {
                return Err(format!(
                    "glm-arg-xml@v1 missing `<arg_value>` for key {key:?}"
                ));
            };
            let Some(vc) = after_vo.find(GLM_VAL_CLOSE) else {
                return Err(format!(
                    "glm-arg-xml@v1 missing `</arg_value>` for key {key:?}"
                ));
            };
            let raw_val = &after_vo[..vc];
            let val = decode_parameter_value_with_schema(raw_val, schemas, name, key);
            params.insert(key.to_owned(), val);
            arg_cursor = &after_vo[vc + GLM_VAL_CLOSE.len()..];
        }
        let ordered = order_parameters(params, schemas, name);
        calls.push(validate_call(
            "glm-arg-xml@v1",
            calls.len(),
            name,
            None,
            &Value::Object(ordered),
            &mut seen_ids,
        )?);
        let after_close = &after_open[close_pos + GLM_CLOSE.len()..];
        let next_trim = after_close.trim_start();
        if next_trim.starts_with(GLM_OPEN) {
            rest = next_trim;
            continue;
        }
        if !terminal && trailing_prefix_len(next_trim, GLM_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        }
        rest = after_close;
        break;
    }

    Ok(ScanResult::Complete {
        calls,
        prefix,
        suffix: rest.to_owned(),
    })
}

// ============================================================================
// 5. DeepSeek-V2 / V3 / R1 / V3.1: <｜tool▁call▁begin｜>...<｜tool▁call▁end｜>
// ============================================================================

const DS_CALLS_BEGIN: &str = "<｜tool▁calls▁begin｜>";
const DS_CALLS_END: &str = "<｜tool▁calls▁end｜>";
const DS_CALL_BEGIN: &str = "<｜tool▁call▁begin｜>";
const DS_CALL_END: &str = "<｜tool▁call▁end｜>";
const DS_SEP: &str = "<｜tool▁sep｜>";

fn scan_deepseek(input: &str, terminal: bool) -> Result<ScanResult, String> {
    let first = match (input.find(DS_CALLS_BEGIN), input.find(DS_CALL_BEGIN)) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => {
            if !terminal
                && (trailing_prefix_len(input, DS_CALLS_BEGIN) > 0
                    || trailing_prefix_len(input, DS_CALL_BEGIN) > 0)
            {
                return Ok(ScanResult::Incomplete(Vec::new()));
            }
            return Ok(ScanResult::NoCall);
        }
    };
    let prefix = input[..first].to_owned();
    let mut rest = &input[first..];
    let has_outer = if let Some(after) = rest.strip_prefix(DS_CALLS_BEGIN) {
        rest = after;
        true
    } else {
        false
    };
    let mut calls = Vec::new();
    let mut seen_ids = BTreeSet::new();

    loop {
        let trimmed = rest.trim_start();
        if let Some(after_end) = trimmed.strip_prefix(DS_CALLS_END) {
            rest = after_end;
            break;
        }
        let Some(after_begin) = trimmed.strip_prefix(DS_CALL_BEGIN) else {
            if has_outer {
                return if terminal {
                    Err("deepseek-tool-calls@v1 missing closing `<｜tool▁calls▁end｜>`".into())
                } else {
                    Ok(ScanResult::Incomplete(calls_to_fragments(&calls)))
                };
            }
            if calls.is_empty() {
                return if terminal {
                    Err("deepseek-tool-calls@v1 expected `<｜tool▁call▁begin｜>`".into())
                } else {
                    Ok(ScanResult::Incomplete(calls_to_fragments(&calls)))
                };
            }
            if !terminal && trailing_prefix_len(trimmed, DS_CALL_BEGIN) > 0 {
                return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
            }
            break;
        };
        let Some(end_pos) = after_begin.find(DS_CALL_END) else {
            return Ok(ScanResult::Incomplete(calls_to_fragments(&calls)));
        };
        let body = &after_begin[..end_pos];
        let (name, args_raw) = parse_deepseek_call_body(body)?;
        let args: Value = serde_json::from_str(args_raw.trim()).map_err(|e| {
            format!("deepseek-tool-calls@v1 invalid JSON arguments for {name:?}: {e}")
        })?;
        calls.push(validate_call(
            "deepseek-tool-calls@v1",
            calls.len(),
            name,
            None,
            &args,
            &mut seen_ids,
        )?);
        rest = &after_begin[end_pos + DS_CALL_END.len()..];
    }

    if calls.is_empty() {
        return Ok(ScanResult::Incomplete(Vec::new()));
    }
    Ok(ScanResult::Complete {
        calls,
        prefix,
        suffix: rest.to_owned(),
    })
}

fn parse_deepseek_call_body(body: &str) -> Result<(&str, &str), String> {
    let Some((left, right)) = body.split_once(DS_SEP) else {
        return Err("deepseek-tool-calls@v1 call is missing `<｜tool▁sep｜>`".into());
    };
    let left_trim = left.trim();
    if left_trim == "function" {
        // V3/R1 form: `function<｜tool▁sep｜>NAME\n```json\n{...}\n````
        let right = right.trim_start();
        let (name, after_name) = right.split_once('\n').ok_or_else(|| {
            "deepseek-tool-calls@v1 missing newline after function name".to_owned()
        })?;
        let json_body = strip_markdown_fence(after_name.trim());
        Ok((name.trim(), json_body))
    } else {
        // V3.1 form: `NAME<｜tool▁sep｜>{...}`
        Ok((left_trim, strip_markdown_fence(right.trim())))
    }
}

fn strip_markdown_fence(s: &str) -> &str {
    let s = s.trim();
    if let Some(after) = s.strip_prefix("```") {
        let after = after.find('\n').map(|i| &after[i + 1..]).unwrap_or(after);
        after.strip_suffix("```").unwrap_or(after).trim()
    } else {
        s
    }
}

// ============================================================================
// 6. IBM Granite: <|tool_call|>[{"name": "...", "arguments": {...}}]
// ============================================================================

const GRANITE_OPEN: &str = "<|tool_call|>";

fn scan_granite(input: &str, terminal: bool) -> Result<ScanResult, String> {
    let Some(first) = input.find(GRANITE_OPEN) else {
        if !terminal && trailing_prefix_len(input, GRANITE_OPEN) > 0 {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        return Ok(ScanResult::NoCall);
    };
    let prefix = input[..first].to_owned();
    let after = input[first + GRANITE_OPEN.len()..].trim_start();
    if after.is_empty() {
        return Ok(ScanResult::Incomplete(Vec::new()));
    }
    let Some((val, consumed)) = parse_leading_json_value(after, terminal)? else {
        return Ok(ScanResult::Incomplete(Vec::new()));
    };
    let calls = calls_from_json_value("granite-tool-call@v1", val)?;
    Ok(ScanResult::Complete {
        calls,
        prefix,
        suffix: after[consumed..].to_owned(),
    })
}

// ============================================================================
// 7. Pythonic / LFM2-Tool / Llama 3.x & 4:
//    - <|tool_call_start|>[fn(k="v")]<|tool_call_end|>
//    - <|python_tag|>{"name":...} or <|python_tag|>fn(k="v")
//    - [fn(k="v")]
// ============================================================================

const LFM2_OPEN: &str = "<|tool_call_start|>";
const LFM2_CLOSE: &str = "<|tool_call_end|>";
const PYTHON_TAG: &str = "<|python_tag|>";

fn scan_pythonic(input: &str, terminal: bool) -> Result<ScanResult, String> {
    if let Some(first) = input.find(LFM2_OPEN) {
        let prefix = input[..first].to_owned();
        let after = &input[first + LFM2_OPEN.len()..];
        let Some(end) = after.find(LFM2_CLOSE) else {
            return Ok(ScanResult::Incomplete(Vec::new()));
        };
        let body = after[..end].trim();
        let calls = parse_pythonic_or_json_body("pythonic-call@v1", body)?;
        let suffix = after[end + LFM2_CLOSE.len()..].to_owned();
        return Ok(ScanResult::Complete {
            calls,
            prefix,
            suffix,
        });
    }
    if let Some(first) = input.find(PYTHON_TAG) {
        let prefix = input[..first].to_owned();
        let after = input[first + PYTHON_TAG.len()..].trim_start();
        if after.is_empty() {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        if after.starts_with('{') || after.starts_with('[') {
            if let Some((val, consumed)) = parse_leading_json_value(after, terminal)? {
                let calls = calls_from_json_value("pythonic-call@v1", val)?;
                return Ok(ScanResult::Complete {
                    calls,
                    prefix,
                    suffix: after[consumed..].to_owned(),
                });
            }
            if !terminal {
                return Ok(ScanResult::Incomplete(Vec::new()));
            }
        }
        if !terminal && !has_balanced_call_parens(after) {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        let calls = parse_pythonic_calls("pythonic-call@v1", after)?;
        return Ok(ScanResult::Complete {
            calls,
            prefix,
            suffix: String::new(),
        });
    }
    let trimmed = input.trim_start();
    if trimmed.starts_with('{') {
        // Llama 3 custom function calls emit bare `{"name": "...", "parameters": {...}}`.
        match parse_leading_json_value(trimmed, terminal) {
            Ok(Some((val, consumed))) => {
                if let Some(obj) = val.as_object()
                    && obj.get("name").and_then(Value::as_str).is_some()
                    && (obj.contains_key("parameters") || obj.contains_key("arguments"))
                    && trimmed[consumed..].trim().is_empty()
                {
                    let calls = calls_from_json_value("pythonic-call@v1", val)?;
                    return Ok(ScanResult::Complete {
                        calls,
                        prefix: String::new(),
                        suffix: String::new(),
                    });
                }
                return Ok(ScanResult::NoCall);
            }
            Ok(None) => return Ok(ScanResult::Incomplete(Vec::new())),
            Err(_) => return Ok(ScanResult::NoCall),
        }
    }
    if trimmed.starts_with('[') && looks_like_pythonic_call_list(trimmed) {
        let Some(end) = find_matching_bracket(trimmed) else {
            return if terminal {
                Err("pythonic-call@v1 unterminated `[...]` call list".into())
            } else {
                Ok(ScanResult::Incomplete(Vec::new()))
            };
        };
        let body = &trimmed[..=end];
        let calls = parse_pythonic_calls("pythonic-call@v1", body)?;
        return Ok(ScanResult::Complete {
            calls,
            prefix: String::new(),
            suffix: trimmed[end + 1..].to_owned(),
        });
    }
    if !terminal
        && (trailing_prefix_len(input, LFM2_OPEN) > 0 || trailing_prefix_len(input, PYTHON_TAG) > 0)
    {
        return Ok(ScanResult::Incomplete(Vec::new()));
    }
    Ok(ScanResult::NoCall)
}

fn looks_like_pythonic_call_list(s: &str) -> bool {
    let inner = s.strip_prefix('[').unwrap_or("").trim_start();
    let mut chars = inner.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    for ch in chars {
        if ch == '(' {
            return true;
        }
        if !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-')) {
            return false;
        }
    }
    false
}

/// Returns `true` when `s` contains at least one quote-balanced `(...)` call
/// with no unclosed string literal or parenthesis.
fn has_balanced_call_parens(s: &str) -> bool {
    let mut depth = 0usize;
    let mut seen_open = false;
    let mut quote = None::<u8>;
    let mut escape = false;
    for b in s.bytes() {
        if let Some(q) = quote {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'(' => {
                seen_open = true;
                depth += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    seen_open && quote.is_none() && depth == 0
}

fn find_matching_bracket(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut quote = None::<u8>;
    let mut escape = false;
    for (i, b) in s.bytes().enumerate() {
        if let Some(q) = quote {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == q {
                quote = None;
            }
            continue;
        }
        match b {
            b'"' | b'\'' => quote = Some(b),
            b'[' => depth += 1,
            b']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_pythonic_or_json_body(protocol: &str, body: &str) -> Result<Vec<ToolCall>, String> {
    if let Ok(val) = serde_json::from_str::<Value>(body)
        && (val.is_object()
            || (val.is_array()
                && val
                    .as_array()
                    .is_some_and(|a| a.first().is_some_and(Value::is_object))))
    {
        return calls_from_json_value(protocol, val);
    }
    parse_pythonic_calls(protocol, body)
}

fn parse_pythonic_calls(protocol: &str, src: &str) -> Result<Vec<ToolCall>, String> {
    let mut p = PyCallParser::new(src);
    p.skip_ws();
    let wrapped = p.rest().starts_with('[');
    if wrapped {
        p.pos += 1;
    }
    let mut calls = Vec::new();
    let mut seen_ids = BTreeSet::new();
    loop {
        p.skip_ws();
        if wrapped && p.rest().starts_with(']') {
            p.pos += 1;
            break;
        }
        if !wrapped && p.is_eof() {
            break;
        }
        let (name, args) = p.parse_call()?;
        calls.push(validate_call(
            protocol,
            calls.len(),
            &name,
            None,
            &Value::Object(args),
            &mut seen_ids,
        )?);
        p.skip_ws();
        if p.rest().starts_with(',') {
            p.pos += 1;
        } else if wrapped && p.rest().starts_with(']') {
            p.pos += 1;
            break;
        } else if !wrapped && (p.is_eof() || p.rest().starts_with(';')) {
            if p.rest().starts_with(';') {
                p.pos += 1;
            }
        } else {
            return Err(format!("{protocol} unexpected token near {:?}", p.rest()));
        }
    }
    p.skip_ws();
    if !p.is_eof() {
        return Err(format!(
            "{protocol} unexpected trailing content {:?}",
            p.rest()
        ));
    }
    if calls.is_empty() {
        return Err(format!("{protocol} call list is empty"));
    }
    Ok(calls)
}

struct PyCallParser<'a> {
    src: &'a str,
    pos: usize,
    depth: usize,
}

impl<'a> PyCallParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            pos: 0,
            depth: 0,
        }
    }
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }
    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }
    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }
    fn parse_ident(&mut self) -> Result<String, String> {
        let start = self.pos;
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '.' | '-') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        let ident = &self.src[start..self.pos];
        if ident.is_empty() {
            return Err(format!(
                "pythonic-call@v1 expected identifier near {:?}",
                self.rest()
            ));
        }
        Ok(ident.to_owned())
    }
    fn parse_call(&mut self) -> Result<(String, Map<String, Value>), String> {
        self.skip_ws();
        let name = self.parse_ident()?;
        self.skip_ws();
        if !self.rest().starts_with('(') {
            return Err(format!("pythonic-call@v1 expected `(` after {name:?}"));
        }
        self.pos += 1;
        let mut args = Map::new();
        self.skip_ws();
        if self.rest().starts_with(')') {
            self.pos += 1;
            return Ok((name, args));
        }
        loop {
            self.skip_ws();
            let key = self.parse_ident()?;
            self.skip_ws();
            if !self.rest().starts_with('=') {
                return Err(format!(
                    "pythonic-call@v1 expected `=` after parameter {key:?}"
                ));
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_value()?;
            args.insert(key, val);
            self.skip_ws();
            if self.rest().starts_with(',') {
                self.pos += 1;
                self.skip_ws();
                if self.rest().starts_with(')') {
                    self.pos += 1;
                    return Ok((name, args));
                }
            } else if self.rest().starts_with(')') {
                self.pos += 1;
                return Ok((name, args));
            } else {
                return Err("pythonic-call@v1 expected `,` or `)` in call arguments".into());
            }
        }
    }
    fn parse_string(&mut self) -> Result<String, String> {
        let quote = self.rest().as_bytes()[0];
        self.pos += 1;
        let mut out = String::new();
        while !self.is_eof() {
            let ch = self.rest().chars().next().unwrap();
            self.pos += ch.len_utf8();
            if ch as u32 == u32::from(quote) {
                return Ok(out);
            }
            if ch == '\\' {
                let Some(esc) = self.rest().chars().next() else {
                    return Err("pythonic-call@v1 unterminated escape sequence".into());
                };
                self.pos += esc.len_utf8();
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '\\' => out.push('\\'),
                    '"' => out.push('"'),
                    '\'' => out.push('\''),
                    other => out.push(other),
                }
            } else {
                out.push(ch);
            }
        }
        Err("pythonic-call@v1 unterminated string literal".into())
    }
    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        let Some(first) = self.rest().as_bytes().first().copied() else {
            return Err("pythonic-call@v1 expected argument value".into());
        };
        match first {
            b'"' | b'\'' => Ok(Value::String(self.parse_string()?)),
            b'[' => {
                if self.depth >= MAX_NESTING_DEPTH {
                    return Err(format!(
                        "pythonic-call@v1 exceeds maximum nesting depth {MAX_NESTING_DEPTH}"
                    ));
                }
                self.depth += 1;
                let res = (|| {
                    self.pos += 1;
                    let mut items = Vec::new();
                    self.skip_ws();
                    if self.rest().starts_with(']') {
                        self.pos += 1;
                        return Ok(Value::Array(items));
                    }
                    loop {
                        self.skip_ws();
                        items.push(self.parse_value()?);
                        self.skip_ws();
                        if self.rest().starts_with(',') {
                            self.pos += 1;
                            self.skip_ws();
                            if self.rest().starts_with(']') {
                                self.pos += 1;
                                return Ok(Value::Array(items));
                            }
                        } else if self.rest().starts_with(']') {
                            self.pos += 1;
                            return Ok(Value::Array(items));
                        } else {
                            return Err("pythonic-call@v1 expected `,` or `]` in list".into());
                        }
                    }
                })();
                self.depth -= 1;
                res
            }
            b'{' => {
                if self.depth >= MAX_NESTING_DEPTH {
                    return Err(format!(
                        "pythonic-call@v1 exceeds maximum nesting depth {MAX_NESTING_DEPTH}"
                    ));
                }
                self.depth += 1;
                let res = (|| {
                    self.pos += 1;
                    let mut map = Map::new();
                    self.skip_ws();
                    if self.rest().starts_with('}') {
                        self.pos += 1;
                        return Ok(Value::Object(map));
                    }
                    loop {
                        self.skip_ws();
                        let key = if matches!(self.rest().as_bytes().first(), Some(b'"' | b'\'')) {
                            self.parse_string()?
                        } else {
                            self.parse_ident()?
                        };
                        self.skip_ws();
                        if !self.rest().starts_with(':') {
                            return Err("pythonic-call@v1 expected `:` in dict literal".into());
                        }
                        self.pos += 1;
                        self.skip_ws();
                        let val = self.parse_value()?;
                        map.insert(key, val);
                        self.skip_ws();
                        if self.rest().starts_with(',') {
                            self.pos += 1;
                            self.skip_ws();
                            if self.rest().starts_with('}') {
                                self.pos += 1;
                                return Ok(Value::Object(map));
                            }
                        } else if self.rest().starts_with('}') {
                            self.pos += 1;
                            return Ok(Value::Object(map));
                        } else {
                            return Err(
                                "pythonic-call@v1 expected `,` or `}` in dict literal".into()
                            );
                        }
                    }
                })();
                self.depth -= 1;
                res
            }
            _ => {
                let start = self.pos;
                while let Some(ch) = self.rest().chars().next() {
                    if matches!(ch, ',' | ')' | ']' | '}') || ch.is_whitespace() {
                        break;
                    }
                    self.pos += ch.len_utf8();
                }
                let raw = &self.src[start..self.pos];
                match raw {
                    "True" | "true" => Ok(Value::Bool(true)),
                    "False" | "false" => Ok(Value::Bool(false)),
                    "None" | "null" => Ok(Value::Null),
                    _ => serde_json::from_str::<Value>(raw)
                        .map_err(|_| format!("pythonic-call@v1 invalid literal {raw:?}")),
                }
            }
        }
    }
}

// ============================================================================
// Shared helpers
// ============================================================================

fn parse_leading_json_value(src: &str, terminal: bool) -> Result<Option<(Value, usize)>, String> {
    let mut de = serde_json::Deserializer::from_str(src).into_iter::<Value>();
    match de.next() {
        Some(Ok(val)) => Ok(Some((val, de.byte_offset()))),
        Some(Err(err)) if !terminal && err.is_eof() => Ok(None),
        Some(Err(err)) => Err(format!("invalid JSON tool payload: {err}")),
        None => Ok(None),
    }
}

fn calls_to_fragments(calls: &[ToolCall]) -> Vec<ToolCallFragment> {
    calls
        .iter()
        .enumerate()
        .map(|(index, call)| ToolCallFragment {
            index,
            id: Some(call.id.clone()),
            name: call.name.clone(),
            arguments: call.arguments.clone(),
            envelope_complete: true,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::{ToolCallStream, ToolParseOutcome, ToolProtocol};
    use serde_json::json;
    use std::collections::BTreeMap;

    fn run_char_stream(protocol: ToolProtocol, text: &str) -> ToolParseOutcome {
        let mut stream = ToolCallStream::default();
        let mut buf = [0u8; 4];
        for ch in text.chars() {
            let _ = stream.push(protocol, ch.encode_utf8(&mut buf));
        }
        stream.finish(protocol)
    }

    #[test]
    fn from_chat_template_source_detects_all_added_gguf_model_families() {
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "{{- '<|tool_call>call:' + fn['name'] + '{...}<tool_call|>' -}}"
            ),
            Some(ToolProtocol::Gemma4CallV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "{{- '<|start|>assistant to=functions.' + tool_call.name + '<|channel|>commentary json<|message|>' + args + '<|call|>' -}}"
            ),
            Some(ToolProtocol::HarmonyCallV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "{{- '[TOOL_CALLS]' + tool['function']['name'] + '[ARGS]' + arguments -}}"
            ),
            Some(ToolProtocol::MistralToolCallsV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "<tool_call>fn\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>"
            ),
            Some(ToolProtocol::GlmArgXmlV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>fn\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
            ),
            Some(ToolProtocol::DeepSeekToolCallsV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "<|tool_call|> followed by a JSON list of tools"
            ),
            Some(ToolProtocol::GraniteToolCallV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "List of tools: <|tool_list_start|>[...]<|tool_list_end|> <|tool_response_start|>"
            ),
            Some(ToolProtocol::PythonicCallV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source("{{- tool_call.name + '(' -}}"),
            Some(ToolProtocol::PythonicCallV1)
        );
        assert_eq!(
            ToolProtocol::from_chat_template_source(
                "<seed:tool_call>\n<function=f>\n<parameter=x>1</parameter>\n</function>\n</seed:tool_call>"
            ),
            Some(ToolProtocol::SeedFunctionXmlV1)
        );
    }

    #[test]
    fn gemma4_parses_nested_args_quotes_and_parallel_calls_incrementally() {
        let sample = concat!(
            "Checking now.\n",
            "<|tool_call>call:get_weather{city:<|\"|>San Francisco<|\"|>,days:3,metric:true,tags:[<|\"|>rain<|\"|>,null]}<tool_call|>",
            "<|tool_call>call:get_time{tz:<|\"|>UTC<|\"|>}<tool_call|>"
        );
        let ToolParseOutcome::TerminalComplete(calls) =
            run_char_stream(ToolProtocol::Gemma4CallV1, sample)
        else {
            panic!("expected TerminalComplete for Gemma 4");
        };
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap(),
            json!({"city": "San Francisco", "days": 3, "metric": true, "tags": ["rain", null]})
        );
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[1].arguments).unwrap(),
            json!({"tz": "UTC"})
        );
        let parts = ToolProtocol::Gemma4CallV1
            .surrounding_content_parts(sample)
            .unwrap()
            .unwrap();
        assert_eq!(parts.prefix, "Checking now.\n");
        assert_eq!(parts.suffix, "");
    }

    #[test]
    fn harmony_gpt_oss_parses_both_header_orderings() {
        let sample = concat!(
            "<|channel|>commentary to=functions.lookup <|constrain|>json<|message|>{\"q\":\"rust\"}<|call|>",
            "<|start|>assistant to=functions.calc<|channel|>commentary json<|message|>{\"x\":42}<|call|>"
        );
        let ToolParseOutcome::TerminalComplete(calls) =
            run_char_stream(ToolProtocol::HarmonyCallV1, sample)
        else {
            panic!("expected TerminalComplete for GPT-OSS Harmony");
        };
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "lookup");
        assert_eq!(calls[0].arguments, "{\"q\":\"rust\"}");
        assert_eq!(calls[1].name, "calc");
        assert_eq!(calls[1].arguments, "{\"x\":42}");
    }

    #[test]
    fn mistral_parses_v11_args_and_v3_json_array_forms() {
        let v11 = "Sure.[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{\"city\":\"Paris\"}[TOOL_CALLS]get_time[ARGS]{}";
        let ToolParseOutcome::TerminalComplete(calls) =
            run_char_stream(ToolProtocol::MistralToolCallsV1, v11)
        else {
            panic!("expected TerminalComplete for Mistral v11");
        };
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "abc123");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments, "{\"city\":\"Paris\"}");
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].arguments, "{}");

        let v3 = "[TOOL_CALLS][{\"name\":\"search\",\"arguments\":{\"q\":\"onnx\"}}]";
        let ToolParseOutcome::TerminalComplete(v3_calls) =
            run_char_stream(ToolProtocol::MistralToolCallsV1, v3)
        else {
            panic!("expected TerminalComplete for Mistral v3");
        };
        assert_eq!(v3_calls.len(), 1);
        assert_eq!(v3_calls[0].name, "search");
        assert_eq!(v3_calls[0].arguments, "{\"q\":\"onnx\"}");
    }

    #[test]
    fn glm_arg_xml_parses_typed_values_and_schema_coercion() {
        let sample = "<tool_call>book_flight\n<arg_key>code</arg_key>\n<arg_value>007</arg_value>\n<arg_key>seats</arg_key>\n<arg_value>2</arg_value>\n</tool_call>";
        let schemas = BTreeMap::from([(
            "book_flight".to_owned(),
            json!({
                "type": "object",
                "properties": {
                    "code": {"type": "string"},
                    "seats": {"type": "integer"}
                }
            }),
        )]);
        let mut stream = ToolCallStream::default();
        stream.push_with_schemas(ToolProtocol::GlmArgXmlV1, sample, Some(&schemas));
        let ToolParseOutcome::TerminalComplete(calls) =
            stream.finish_with_schemas(ToolProtocol::GlmArgXmlV1, Some(&schemas))
        else {
            panic!("expected TerminalComplete for GLM");
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "book_flight");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap(),
            json!({"code": "007", "seats": 2})
        );
    }

    #[test]
    fn deepseek_v3_and_v31_and_granite_and_pythonic_and_seed_parse_cleanly() {
        let ds_v3 = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{\"k\":1}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let ToolParseOutcome::TerminalComplete(ds_calls) =
            run_char_stream(ToolProtocol::DeepSeekToolCallsV1, ds_v3)
        else {
            panic!("expected DeepSeek V3 parse");
        };
        assert_eq!(ds_calls[0].name, "search");
        assert_eq!(ds_calls[0].arguments, "{\"k\":1}");

        let granite = "Calling tool.<|tool_call|>[{\"name\":\"ping\",\"arguments\":{\"host\":\"localhost\"}}]";
        let ToolParseOutcome::TerminalComplete(g_calls) =
            run_char_stream(ToolProtocol::GraniteToolCallV1, granite)
        else {
            panic!("expected Granite parse");
        };
        assert_eq!(g_calls[0].name, "ping");
        assert_eq!(g_calls[0].arguments, "{\"host\":\"localhost\"}");

        let lfm2 = "<|tool_call_start|>[get_weather(city=\"Tokyo\", days=2, alerts=True)]<|tool_call_end|>";
        let ToolParseOutcome::TerminalComplete(p_calls) =
            run_char_stream(ToolProtocol::PythonicCallV1, lfm2)
        else {
            panic!("expected LFM2 Pythonic parse");
        };
        assert_eq!(p_calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&p_calls[0].arguments).unwrap(),
            json!({"city": "Tokyo", "days": 2, "alerts": true})
        );

        let llama4 = "[search(query='onnx runtime', limit=5)]";
        let ToolParseOutcome::TerminalComplete(l4_calls) =
            run_char_stream(ToolProtocol::PythonicCallV1, llama4)
        else {
            panic!("expected Llama 4 Pythonic parse");
        };
        assert_eq!(l4_calls[0].name, "search");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&l4_calls[0].arguments).unwrap(),
            json!({"query": "onnx runtime", "limit": 5})
        );

        let seed = "<seed:tool_call>\n<function=sum>\n<parameter=a>3</parameter>\n<parameter=b>4</parameter>\n</function>\n</seed:tool_call>";
        let ToolParseOutcome::TerminalComplete(s_calls) =
            run_char_stream(ToolProtocol::SeedFunctionXmlV1, seed)
        else {
            panic!("expected Seed-OSS XML parse");
        };
        assert_eq!(s_calls[0].name, "sum");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&s_calls[0].arguments).unwrap(),
            json!({"a": 3, "b": 4})
        );
    }

    #[test]
    fn harmony_ignores_to_functions_inside_final_and_analysis_prose() {
        let prose =
            "<|channel|>final<|message|>Use to=functions.get_weather when needed.<|return|>";
        let ToolParseOutcome::NoCall = run_char_stream(ToolProtocol::HarmonyCallV1, prose) else {
            panic!("expected plain text for Harmony final message mentioning to=functions.");
        };

        let mixed = concat!(
            "<|channel|>analysis<|message|>I should route to=functions.foo next.<|end|>",
            "<|start|>assistant<|channel|>commentary to=functions.foo <|constrain|>json<|message|>{\"a\":1}<|call|>"
        );
        let ToolParseOutcome::TerminalComplete(calls) =
            run_char_stream(ToolProtocol::HarmonyCallV1, mixed)
        else {
            panic!("expected Harmony commentary call after analysis prose");
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "foo");
        assert_eq!(calls[0].arguments, "{\"a\":1}");
    }

    #[test]
    fn mistral_multiple_json_envelopes_synthesize_unique_ids_and_reject_empty_id() {
        let two = "[TOOL_CALLS][{\"name\":\"a\",\"arguments\":{}}][TOOL_CALLS][{\"name\":\"b\",\"arguments\":{}}]";
        let ToolParseOutcome::TerminalComplete(calls) =
            run_char_stream(ToolProtocol::MistralToolCallsV1, two)
        else {
            panic!("expected two Mistral calls");
        };
        assert_eq!(calls.len(), 2);
        assert_ne!(calls[0].id, calls[1].id);

        let empty_id = "[TOOL_CALLS][{\"name\":\"a\",\"id\":\"\",\"arguments\":{}}]";
        assert!(matches!(
            run_char_stream(ToolProtocol::MistralToolCallsV1, empty_id),
            ToolParseOutcome::Malformed(_)
        ));
    }

    #[test]
    fn deepseek_wrapped_batch_requires_closing_calls_end_tag() {
        let unclosed = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>search\n```json\n{\"k\":1}\n```<｜tool▁call▁end｜>";
        assert!(matches!(
            run_char_stream(ToolProtocol::DeepSeekToolCallsV1, unclosed),
            ToolParseOutcome::Malformed(_)
        ));
    }

    #[test]
    fn pythonic_handles_quoted_parens_streaming_trailing_garbage_and_llama3_bare_json() {
        // Streaming char-by-char across `)` inside a quoted argument must not fail early.
        let quoted = "<|python_tag|>lookup(q=\"a)b\", n=2)";
        let ToolParseOutcome::TerminalComplete(calls) =
            run_char_stream(ToolProtocol::PythonicCallV1, quoted)
        else {
            panic!("expected quote-aware Pythonic stream parse");
        };
        assert_eq!(calls[0].name, "lookup");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap(),
            json!({"q": "a)b", "n": 2})
        );

        // Trailing non-whitespace garbage after `]` inside `<|tool_call_start|>` must be rejected.
        let garbage = "<|tool_call_start|>[lookup(q=\"x\")] junk<|tool_call_end|>";
        assert!(matches!(
            run_char_stream(ToolProtocol::PythonicCallV1, garbage),
            ToolParseOutcome::Malformed(_)
        ));

        // Llama 3 custom bare JSON object with `parameters`.
        let llama3 = "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}";
        let ToolParseOutcome::TerminalComplete(l3_calls) =
            run_char_stream(ToolProtocol::PythonicCallV1, llama3)
        else {
            panic!("expected Llama 3 bare JSON tool call");
        };
        assert_eq!(l3_calls[0].name, "get_weather");
        assert_eq!(l3_calls[0].arguments, "{\"city\":\"Paris\"}");
    }

    #[test]
    fn gemma4_and_pythonic_reject_excessive_nesting_depth() {
        let deep_gemma = format!(
            "<|tool_call>call:f{{x:{}{}}}<tool_call|>",
            "[".repeat(80),
            "]".repeat(80)
        );
        assert!(matches!(
            run_char_stream(ToolProtocol::Gemma4CallV1, &deep_gemma),
            ToolParseOutcome::Malformed(_)
        ));

        let deep_py = format!(
            "<|tool_call_start|>[f(x={}{})]<|tool_call_end|>",
            "[".repeat(80),
            "]".repeat(80)
        );
        assert!(matches!(
            run_char_stream(ToolProtocol::PythonicCallV1, &deep_py),
            ToolParseOutcome::Malformed(_)
        ));
    }
}
