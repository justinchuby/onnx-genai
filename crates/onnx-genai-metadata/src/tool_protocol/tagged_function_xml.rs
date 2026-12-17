//! Incremental and terminal parsing for `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`.
//!
//! Leading assistant text before the first `<tool_call>` is preserved as
//! surrounding content. Multiple `<tool_call>...</tool_call>` envelopes may
//! follow separated by whitespace, up to `MAX_TOOL_CALLS`.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::{
    MAX_TOOL_CALLS, MAX_TOOL_NAME_BYTES, ToolCall, ToolCallFragment, ToolContentParts,
    ToolParseOutcome, ToolProtocolError,
};

pub(super) const OPEN_CALL: &str = "<tool_call>";
pub(super) const CLOSE_CALL: &str = "</tool_call>";
pub(super) const SEED_OPEN_CALL: &str = "<seed:tool_call>";
pub(super) const SEED_CLOSE_CALL: &str = "</seed:tool_call>";
const OPEN_FUNCTION: &str = "<function=";
const CLOSE_FUNCTION: &str = "</function>";
const OPEN_PARAMETER: &str = "<parameter=";
const CLOSE_PARAMETER: &str = "</parameter>";

pub(super) const MARKERS: &[&str] = &[OPEN_CALL, CLOSE_CALL];
pub(super) const SEED_MARKERS: &[&str] = &[SEED_OPEN_CALL, SEED_CLOSE_CALL];

/// Length of the longest suffix of `text` that is a non-empty strict prefix of
/// `needle` (or equal to `needle`). Used to hold back partial `<tool_call>`
/// triggers during incremental streaming so they never leak into `content`.
pub(super) fn trailing_prefix_len(text: &str, needle: &str) -> usize {
    let max_len = text.len().min(needle.len());
    for len in (1..=max_len).rev() {
        if text.is_char_boundary(text.len() - len)
            && needle.as_bytes()[..len] == text.as_bytes()[text.len() - len..]
        {
            return len;
        }
    }
    0
}

/// Safe visible content strictly before the first `open_call` (or partial
/// trailing prefix of `open_call`).
pub(super) fn prefix_with_tag<'a>(input: &'a str, open_call: &str) -> Option<&'a str> {
    if let Some(pos) = input.find(open_call) {
        let before = &input[..pos];
        return (!before.is_empty()).then_some(before);
    }
    let hold = trailing_prefix_len(input, open_call);
    let safe = &input[..input.len() - hold];
    (!safe.is_empty()).then_some(safe)
}

pub(super) fn prefix(input: &str) -> Option<&str> {
    prefix_with_tag(input, OPEN_CALL)
}

enum ScanResult {
    NoCall,
    Incomplete(Vec<ToolCallFragment>),
    Complete {
        fragments: Vec<ToolCallFragment>,
        prefix: String,
        suffix: String,
    },
}

fn unwrap_parameter_body(raw: &str) -> &str {
    let s = raw
        .strip_prefix("\r\n")
        .or_else(|| raw.strip_prefix('\n'))
        .unwrap_or(raw);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

pub(super) fn order_parameters(
    mut params: Map<String, Value>,
    schemas: Option<&BTreeMap<String, Value>>,
    function_name: &str,
) -> Map<String, Value> {
    let Some(properties) = schemas
        .and_then(|map| map.get(function_name))
        .and_then(|schema| schema.get("properties"))
        .and_then(Value::as_object)
    else {
        return params;
    };
    let mut ordered = Map::with_capacity(params.len());
    for key in properties.keys() {
        if let Some(value) = params.shift_remove(key) {
            ordered.insert(key.clone(), value);
        }
    }
    for (key, value) in params {
        ordered.insert(key, value);
    }
    ordered
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExpectedParamType {
    String,
    Boolean,
    Other,
}

fn expected_param_type(
    schemas: Option<&BTreeMap<String, Value>>,
    function_name: &str,
    parameter_name: &str,
) -> ExpectedParamType {
    let Some(prop) = schemas
        .and_then(|map| map.get(function_name))
        .and_then(|schema| schema.get("properties"))
        .and_then(|props| props.get(parameter_name))
    else {
        return ExpectedParamType::Other;
    };
    match prop.get("type") {
        Some(Value::String(kind)) if kind == "string" => ExpectedParamType::String,
        Some(Value::String(kind)) if kind == "boolean" => ExpectedParamType::Boolean,
        Some(Value::Array(kinds)) => {
            let mut non_null = None;
            for kind in kinds {
                match kind.as_str() {
                    Some("null") => {}
                    Some(other) if non_null.is_none() || non_null == Some(other) => {
                        non_null = Some(other);
                    }
                    _ => return ExpectedParamType::Other,
                }
            }
            match non_null {
                Some("string") => ExpectedParamType::String,
                Some("boolean") => ExpectedParamType::Boolean,
                _ => ExpectedParamType::Other,
            }
        }
        _ => ExpectedParamType::Other,
    }
}

pub(super) fn decode_parameter_value_with_schema(
    raw: &str,
    schemas: Option<&BTreeMap<String, Value>>,
    function_name: &str,
    parameter_name: &str,
) -> Value {
    let expected = expected_param_type(schemas, function_name, parameter_name);
    decode_parameter_value(raw, expected)
}

fn decode_parameter_value(raw: &str, expected: ExpectedParamType) -> Value {
    let body = unwrap_parameter_body(raw);
    if body.is_empty() || expected == ExpectedParamType::String {
        return Value::String(body.to_owned());
    }
    let trimmed = body.trim();
    if expected == ExpectedParamType::Boolean {
        if trimmed.eq_ignore_ascii_case("true") {
            return Value::Bool(true);
        }
        if trimmed.eq_ignore_ascii_case("false") {
            return Value::Bool(false);
        }
    }
    // Emit typed JSON scalars/containers when the unwrapped text is valid
    // non-string JSON (numbers, booleans, null, arrays, objects). Keep quoted
    // strings verbatim as string data because the wire template emits strings
    // unquoted and non-strings via `tojson`.
    if !trimmed.is_empty()
        && !trimmed.starts_with('"')
        && let Ok(parsed) = serde_json::from_str::<Value>(trimmed)
        && !matches!(parsed, Value::String(_))
    {
        return parsed;
    }
    Value::String(body.to_owned())
}

fn validate_tag_name(raw: &str, what: &str) -> Result<String, String> {
    let name = raw.trim();
    if name.is_empty()
        || name.len() > MAX_TOOL_NAME_BYTES
        || name.contains('<')
        || name.contains('>')
        || name.contains('\n')
        || name.contains('\r')
    {
        return Err(format!(
            "tagged-function-xml@v1 {what} name {raw:?} is empty, malformed, or exceeds {MAX_TOOL_NAME_BYTES} bytes"
        ));
    }
    Ok(name.to_owned())
}

fn scan(
    input: &str,
    terminal: bool,
    schemas: Option<&BTreeMap<String, Value>>,
) -> Result<ScanResult, String> {
    scan_with_tags(input, terminal, schemas, OPEN_CALL, CLOSE_CALL)
}

fn scan_with_tags(
    input: &str,
    terminal: bool,
    schemas: Option<&BTreeMap<String, Value>>,
    open_call: &str,
    close_call: &str,
) -> Result<ScanResult, String> {
    let Some(first_call) = input.find(open_call) else {
        if !terminal && trailing_prefix_len(input, open_call) > 0 {
            return Ok(ScanResult::Incomplete(Vec::new()));
        }
        return Ok(ScanResult::NoCall);
    };

    let leading = &input[..first_call];
    let mut rest = &input[first_call..];
    let mut fragments = Vec::new();

    loop {
        if fragments.len() == MAX_TOOL_CALLS {
            return Err(format!(
                "tagged-function-xml@v1 exceeds {MAX_TOOL_CALLS} calls"
            ));
        }
        let after_open_call = rest
            .strip_prefix(open_call)
            .expect("checked opening call tag")
            .trim_start();

        if after_open_call.is_empty() || OPEN_FUNCTION.starts_with(after_open_call) {
            if terminal {
                return Err(
                    "tagged-function-xml@v1 <tool_call> closed without <function=...>".into(),
                );
            }
            return Ok(ScanResult::Incomplete(fragments));
        }
        let Some(after_fn_prefix) = after_open_call.strip_prefix(OPEN_FUNCTION) else {
            return Err("tagged-function-xml@v1 <tool_call> must open with <function=name>".into());
        };
        let Some(fn_tag_end) = after_fn_prefix.find('>') else {
            if terminal {
                return Err("tagged-function-xml@v1 <function=...> tag is not closed".into());
            }
            if after_fn_prefix.len() > MAX_TOOL_NAME_BYTES
                || after_fn_prefix.contains('<')
                || after_fn_prefix.contains('\n')
            {
                return Err(
                    "tagged-function-xml@v1 <function=...> name is malformed or too long".into(),
                );
            }
            return Ok(ScanResult::Incomplete(fragments));
        };
        let name = validate_tag_name(&after_fn_prefix[..fn_tag_end], "function")?;
        let mut body = &after_fn_prefix[fn_tag_end + 1..];

        let mut params = Map::new();
        let mut fn_closed = false;

        loop {
            body = body.trim_start();
            if body.is_empty() {
                break;
            }
            if let Some(after_close_fn) = body.strip_prefix(CLOSE_FUNCTION) {
                body = after_close_fn;
                fn_closed = true;
                break;
            }
            if CLOSE_FUNCTION.starts_with(body) || OPEN_PARAMETER.starts_with(body) {
                if terminal {
                    return Err(
                        "tagged-function-xml@v1 <function> ended with an incomplete tag".into(),
                    );
                }
                break;
            }
            let Some(after_param_prefix) = body.strip_prefix(OPEN_PARAMETER) else {
                return Err(
                    "tagged-function-xml@v1 <function> contains text outside <parameter=...> tags"
                        .into(),
                );
            };
            let Some(param_tag_end) = after_param_prefix.find('>') else {
                if terminal {
                    return Err("tagged-function-xml@v1 <parameter=...> tag is not closed".into());
                }
                if after_param_prefix.len() > MAX_TOOL_NAME_BYTES
                    || after_param_prefix.contains('<')
                    || after_param_prefix.contains('\n')
                {
                    return Err(
                        "tagged-function-xml@v1 <parameter=...> name is malformed or too long"
                            .into(),
                    );
                }
                break;
            };
            let key = validate_tag_name(&after_param_prefix[..param_tag_end], "parameter")?;
            let after_key = &after_param_prefix[param_tag_end + 1..];
            let Some((raw_val, after_close_param)) = after_key.split_once(CLOSE_PARAMETER) else {
                if terminal {
                    return Err(format!(
                        "tagged-function-xml@v1 parameter {key:?} is missing </parameter>"
                    ));
                }
                if after_key.contains(OPEN_PARAMETER) {
                    return Err(format!(
                        "tagged-function-xml@v1 parameter {key:?} is missing </parameter> before the next tag"
                    ));
                }
                break;
            };
            if raw_val.contains(OPEN_PARAMETER) {
                return Err(format!(
                    "tagged-function-xml@v1 does not allow nested <parameter=> inside {key:?}"
                ));
            }
            if params.contains_key(&key) {
                return Err(format!(
                    "tagged-function-xml@v1 function {name:?} has duplicate parameter {key:?}"
                ));
            }
            let value = decode_parameter_value(raw_val, expected_param_type(schemas, &name, &key));
            params.insert(key, value);
            body = after_close_param;
        }

        if !fn_closed {
            if terminal {
                return Err(format!(
                    "tagged-function-xml@v1 function {name:?} is missing </function>"
                ));
            }
            // Hold back parameter keys until `</function>` closes so XML
            // parameters arriving out of canonical schema key order are
            // emitted once in sorted JSON order and stay a monotonic prefix.
            fragments.push(ToolCallFragment {
                index: fragments.len(),
                id: None,
                name,
                arguments: "{".to_owned(),
                envelope_complete: false,
            });
            return Ok(ScanResult::Incomplete(fragments));
        }

        let ordered = order_parameters(params, schemas, &name);
        let arguments =
            serde_json::to_string(&Value::Object(ordered)).map_err(|error| error.to_string())?;
        let after_fn = body.trim_start();
        let Some(after_close_call) = after_fn.strip_prefix(close_call) else {
            if !terminal && (after_fn.is_empty() || close_call.starts_with(after_fn)) {
                fragments.push(ToolCallFragment {
                    index: fragments.len(),
                    id: None,
                    name,
                    arguments,
                    envelope_complete: false,
                });
                return Ok(ScanResult::Incomplete(fragments));
            }
            return Err(format!(
                "tagged-function-xml@v1 requires {close_call} after </function>"
            ));
        };

        fragments.push(ToolCallFragment {
            index: fragments.len(),
            id: None,
            name,
            arguments,
            envelope_complete: true,
        });

        let trimmed_after = after_close_call.trim_start();
        if trimmed_after.is_empty() {
            return Ok(ScanResult::Complete {
                fragments,
                prefix: leading.to_owned(),
                suffix: String::new(),
            });
        }
        if trimmed_after.starts_with(open_call) {
            rest = trimmed_after;
            continue;
        }
        if !terminal && open_call.starts_with(trimmed_after) {
            if fragments.len() == MAX_TOOL_CALLS {
                return Err(format!(
                    "tagged-function-xml@v1 exceeds {MAX_TOOL_CALLS} calls"
                ));
            }
            return Ok(ScanResult::Incomplete(fragments));
        }
        if trimmed_after.contains(open_call) {
            return Err(format!(
                "tagged-function-xml@v1 has non-whitespace text between {open_call} envelopes"
            ));
        }
        if !terminal && trailing_prefix_len(trimmed_after, open_call) > 0 {
            return Ok(ScanResult::Incomplete(fragments));
        }
        return Ok(ScanResult::Complete {
            fragments,
            prefix: leading.to_owned(),
            suffix: after_close_call.to_owned(),
        });
    }
}

fn fragments_to_calls(fragments: Vec<ToolCallFragment>) -> Result<Vec<ToolCall>, String> {
    let mut calls = Vec::with_capacity(fragments.len());
    for (index, fragment) in fragments.into_iter().enumerate() {
        let parsed: Value = serde_json::from_str(&fragment.arguments).map_err(|error| {
            format!("tagged-function-xml@v1 could not encode parsed arguments: {error}")
        })?;
        let Value::Object(map) = parsed else {
            return Err("tagged-function-xml@v1 arguments must be a JSON object".into());
        };
        let canonical = serde_json::to_string(&Value::Object(Map::from_iter(map)))
            .map_err(|error| error.to_string())?;
        calls.push(ToolCall {
            id: fragment.id.unwrap_or_else(|| format!("call_{index}")),
            name: fragment.name,
            arguments: canonical,
        });
    }
    Ok(calls)
}

#[cfg(test)]
fn parse(input: &str) -> ToolParseOutcome {
    parse_with_schemas(input, None)
}

pub(super) fn parse_with_schemas(
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
) -> ToolParseOutcome {
    match scan(input, false, schemas) {
        Ok(ScanResult::NoCall) => ToolParseOutcome::NoCall,
        Ok(ScanResult::Incomplete(_)) => ToolParseOutcome::Incomplete,
        Ok(ScanResult::Complete { fragments, .. }) => match fragments_to_calls(fragments) {
            Ok(calls) => ToolParseOutcome::CompleteSoFar(calls),
            Err(error) => ToolParseOutcome::Malformed(error),
        },
        Err(error) => ToolParseOutcome::Malformed(error),
    }
}

#[cfg(test)]
fn parse_terminal(input: &str) -> ToolParseOutcome {
    parse_terminal_with_schemas(input, None)
}

pub(super) fn parse_terminal_with_schemas(
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
) -> ToolParseOutcome {
    match scan(input, true, schemas) {
        Ok(ScanResult::NoCall) => ToolParseOutcome::NoCall,
        Ok(ScanResult::Incomplete(_)) => {
            ToolParseOutcome::Malformed("tagged-function-xml@v1 envelope did not close".into())
        }
        Ok(ScanResult::Complete { fragments, .. }) => match fragments_to_calls(fragments) {
            Ok(calls) => ToolParseOutcome::CompleteSoFar(calls),
            Err(error) => ToolParseOutcome::Malformed(error),
        },
        Err(error) => ToolParseOutcome::Malformed(error),
    }
}

pub(super) fn fragments_with_schemas(
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
) -> Result<Vec<ToolCallFragment>, String> {
    match scan(input, false, schemas)? {
        ScanResult::NoCall => Ok(Vec::new()),
        ScanResult::Incomplete(fragments) | ScanResult::Complete { fragments, .. } => Ok(fragments),
    }
}

pub(super) fn content_parts(input: &str) -> Result<ToolContentParts, ToolProtocolError> {
    content_parts_with_tags(input, OPEN_CALL, CLOSE_CALL)
}

pub(super) fn parse_with_schemas_and_tags(
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
    open_call: &str,
    close_call: &str,
) -> ToolParseOutcome {
    match scan_with_tags(input, false, schemas, open_call, close_call) {
        Ok(ScanResult::NoCall) => ToolParseOutcome::NoCall,
        Ok(ScanResult::Incomplete(_)) => ToolParseOutcome::Incomplete,
        Ok(ScanResult::Complete { fragments, .. }) => match fragments_to_calls(fragments) {
            Ok(calls) => ToolParseOutcome::CompleteSoFar(calls),
            Err(error) => ToolParseOutcome::Malformed(error),
        },
        Err(error) => ToolParseOutcome::Malformed(error),
    }
}

pub(super) fn parse_terminal_with_schemas_and_tags(
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
    open_call: &str,
    close_call: &str,
) -> ToolParseOutcome {
    match scan_with_tags(input, true, schemas, open_call, close_call) {
        Ok(ScanResult::NoCall) => ToolParseOutcome::NoCall,
        Ok(ScanResult::Incomplete(_)) => {
            ToolParseOutcome::Malformed("tagged-function-xml@v1 envelope did not close".into())
        }
        Ok(ScanResult::Complete { fragments, .. }) => match fragments_to_calls(fragments) {
            Ok(calls) => ToolParseOutcome::CompleteSoFar(calls),
            Err(error) => ToolParseOutcome::Malformed(error),
        },
        Err(error) => ToolParseOutcome::Malformed(error),
    }
}

pub(super) fn fragments_with_schemas_and_tags(
    input: &str,
    schemas: Option<&BTreeMap<String, Value>>,
    open_call: &str,
    close_call: &str,
) -> Result<Vec<ToolCallFragment>, String> {
    match scan_with_tags(input, false, schemas, open_call, close_call)? {
        ScanResult::NoCall => Ok(Vec::new()),
        ScanResult::Incomplete(fragments) | ScanResult::Complete { fragments, .. } => Ok(fragments),
    }
}

pub(super) fn content_parts_with_tags(
    input: &str,
    open_call: &str,
    close_call: &str,
) -> Result<ToolContentParts, ToolProtocolError> {
    match scan_with_tags(input, true, None, open_call, close_call) {
        Ok(ScanResult::NoCall) => Ok(ToolContentParts {
            prefix: input.to_owned(),
            suffix: String::new(),
        }),
        Ok(ScanResult::Complete { prefix, suffix, .. }) => Ok(ToolContentParts { prefix, suffix }),
        Ok(ScanResult::Incomplete(_)) => Err(ToolProtocolError(
            "tagged-function-xml@v1 envelope did not close".into(),
        )),
        Err(error) => Err(ToolProtocolError(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_protocol::{ToolCallStream, ToolProtocol};

    #[test]
    fn parses_single_and_parallel_qwen4_xml_calls_chunk_independently() {
        let sample = concat!(
            "Let me check both cities.\n",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=city>\n",
            "Paris\n",
            "</parameter>\n",
            "<parameter=days>\n",
            "3\n",
            "</parameter>\n",
            "<parameter=metric>\n",
            "true\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>\n",
            "<tool_call>\n",
            "<function=get_time>\n",
            "</function>\n",
            "</tool_call>"
        );
        let mut stream = ToolCallStream::default();
        for ch in sample.chars() {
            let mut buf = [0u8; 4];
            let outcome = stream.push(ToolProtocol::TaggedFunctionXmlV1, ch.encode_utf8(&mut buf));
            assert!(
                !matches!(outcome, ToolParseOutcome::Malformed(_)),
                "unexpected malformed during streaming: {outcome:?}"
            );
        }
        let fragments = stream.fragments(ToolProtocol::TaggedFunctionXmlV1).unwrap();
        assert_eq!(fragments.len(), 2);
        assert!(fragments.iter().all(|f| f.envelope_complete));
        let ToolParseOutcome::TerminalComplete(calls) =
            stream.finish(ToolProtocol::TaggedFunctionXmlV1)
        else {
            panic!("expected TerminalComplete");
        };
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
            serde_json::json!({"city": "Paris", "days": 3, "metric": true})
        );
        assert_eq!(calls[1].name, "get_time");
        assert_eq!(calls[1].arguments, "{}");

        let parts = ToolProtocol::TaggedFunctionXmlV1
            .surrounding_content_parts(sample)
            .unwrap()
            .unwrap();
        assert_eq!(parts.prefix, "Let me check both cities.\n");
        assert_eq!(
            ToolProtocol::TaggedFunctionXmlV1.content_prefix_before_envelope(sample),
            Some(parts.prefix.as_str())
        );
        assert_eq!(parts.suffix, "");
    }

    #[test]
    fn parameter_containing_literal_close_function_tag_is_chunk_boundary_invariant() {
        let sample = "<tool_call>\n<function=edit>\n<parameter=code>\n</function>\n</parameter>\n</function>\n</tool_call>";
        for split in 0..=sample.len() {
            let mut stream = ToolCallStream::default();
            let first = stream.push(ToolProtocol::TaggedFunctionXmlV1, &sample[..split]);
            assert!(
                !matches!(first, ToolParseOutcome::Malformed(_)),
                "split={split}: {first:?}"
            );
            let second = stream.push(ToolProtocol::TaggedFunctionXmlV1, &sample[split..]);
            assert!(
                !matches!(second, ToolParseOutcome::Malformed(_)),
                "split={split}: {second:?}"
            );
            let ToolParseOutcome::TerminalComplete(calls) =
                stream.finish(ToolProtocol::TaggedFunctionXmlV1)
            else {
                panic!("split={split}: expected TerminalComplete");
            };
            assert_eq!(
                serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
                serde_json::json!({"code": "</function>"})
            );
        }
    }

    #[test]
    fn schema_aware_parsing_preserves_json_looking_string_parameters() {
        let mut schemas = BTreeMap::new();
        schemas.insert(
            "lookup".to_string(),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "zip": {"type": "string"},
                    "query": {"type": ["string", "null"]},
                    "limit": {"type": "integer"},
                    "active": {"type": "boolean"}
                }
            }),
        );
        let sample = concat!(
            "<tool_call>\n<function=lookup>\n",
            "<parameter=zip>\n12345\n</parameter>\n",
            "<parameter=query>\ntrue\n</parameter>\n",
            "<parameter=limit>\n10\n</parameter>\n",
            "<parameter=active>\nTrue\n</parameter>\n",
            "</function>\n</tool_call>"
        );
        let mut stream = ToolCallStream::default();
        let outcome =
            stream.push_with_schemas(ToolProtocol::TaggedFunctionXmlV1, sample, Some(&schemas));
        assert!(matches!(outcome, ToolParseOutcome::CompleteSoFar(_)));
        let ToolParseOutcome::TerminalComplete(calls) =
            stream.finish_with_schemas(ToolProtocol::TaggedFunctionXmlV1, Some(&schemas))
        else {
            panic!("expected TerminalComplete");
        };
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
            serde_json::json!({
                "zip": "12345",
                "query": "true",
                "limit": 10,
                "active": true
            })
        );
    }

    #[test]
    fn holds_back_partial_open_tag_and_allows_literal_less_than_at_eof() {
        assert_eq!(prefix("hello <tool_"), Some("hello "));
        assert_eq!(prefix("<tool_c"), None);
        assert_eq!(
            prefix("hello <tool_call>\n<function=f></function></tool_call>"),
            Some("hello ")
        );
        assert_eq!(parse("a < b"), ToolParseOutcome::NoCall);
        assert_eq!(parse("a <"), ToolParseOutcome::Incomplete);
        assert_eq!(parse_terminal("a <"), ToolParseOutcome::NoCall);
    }

    #[test]
    fn preserves_multiline_string_parameters_and_rejects_unclosed_or_duplicate_params() {
        let multiline = "<tool_call>\n<function=write_file>\n<parameter=content>\nline 1\nline 2\n</parameter>\n</function>\n</tool_call>";
        let ToolParseOutcome::CompleteSoFar(calls) = parse(multiline) else {
            panic!("expected CompleteSoFar");
        };
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].arguments).unwrap(),
            serde_json::json!({"content": "line 1\nline 2"})
        );

        let dup = "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n<parameter=x>\n2\n</parameter>\n</function>\n</tool_call>";
        assert!(matches!(parse(dup), ToolParseOutcome::Malformed(_)));

        let unclosed = "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>";
        assert_eq!(parse(unclosed), ToolParseOutcome::Incomplete);
        assert!(matches!(
            parse_terminal(unclosed),
            ToolParseOutcome::Malformed(_)
        ));
    }
}
