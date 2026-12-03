//! Function-name-as-key JSON envelopes. Metadata, never a model identity,
//! selects this spelling. One scan owns both final parsing and provisional
//! snapshots; duplicate outer keys cannot disappear through a serde Value map.
use super::{
    MAX_TOOL_CALLS, MAX_TOOL_NAME_BYTES, MAX_TOOL_PAYLOAD_BYTES, ToolCall, ToolCallFragment,
    ToolParseOutcome,
};
use serde_json::Value;

pub(super) const MARKERS: &[&str] = &["<|tools_prefix|>", "<|tools_suffix|>"];
struct Scan {
    fragments: Vec<ToolCallFragment>,
    array_closed: bool,
    end: usize,
}
fn prefix_value(input: &str) -> Result<Option<(Value, usize)>, String> {
    let mut values = serde_json::Deserializer::from_str(input).into_iter::<Value>();
    match values.next() {
        None => Ok(None),
        Some(Ok(value)) => Ok(Some((value, values.byte_offset()))),
        Some(Err(error)) if error.is_eof() => Ok(None),
        Some(Err(error)) => Err(format!("function-key-json@v1 invalid JSON: {error}")),
    }
}
fn scan(input: &str) -> Result<Option<Scan>, String> {
    if input.len() > MAX_TOOL_PAYLOAD_BYTES {
        return Err(format!(
            "function-key-json@v1 exceeds {MAX_TOOL_PAYLOAD_BYTES} UTF-8 bytes; reduce the envelope"
        ));
    }
    // Reasoning projection remains the existing engine's responsibility. Text
    // in the projected content before/after this explicit trigger is content.
    let Some(start) = input.find(MARKERS[0]) else {
        return Ok(None);
    };
    let mut rest = input[start + MARKERS[0].len()..].trim_start();
    let mut state = Scan {
        fragments: Vec::new(),
        array_closed: false,
        end: input.len(),
    };
    macro_rules! pending {
        () => {
            return Ok(Some(state))
        };
    }
    if rest.is_empty() {
        pending!();
    }
    rest = rest
        .strip_prefix('[')
        .ok_or("function-key-json@v1 tools trigger requires a JSON array")?
        .trim_start();
    if rest.is_empty() {
        pending!();
    }
    // At least one call: an empty tools section is not a valid call envelope.
    if rest.starts_with(']') {
        return Err("function-key-json@v1 tools array requires at least one call".into());
    }
    loop {
        if state.fragments.len() == MAX_TOOL_CALLS {
            return Err(format!(
                "function-key-json@v1 exceeds {MAX_TOOL_CALLS} calls"
            ));
        }
        if rest.is_empty() {
            pending!();
        }
        rest = rest
            .strip_prefix('{')
            .ok_or("function-key-json@v1 each call must be a one-key JSON object")?
            .trim_start();
        if rest.is_empty() {
            pending!();
        }
        if rest.starts_with('}') {
            return Err(
                "function-key-json@v1 call object must contain exactly one function key".into(),
            );
        }
        let Some((key, end)) = prefix_value(rest)? else {
            pending!();
        };
        let name = key
            .as_str()
            .ok_or("function-key-json@v1 function key must be a JSON string")?
            .to_owned();
        if name.is_empty() || name.len() > MAX_TOOL_NAME_BYTES {
            return Err(format!(
                "function-key-json@v1 function name requires 1 to {MAX_TOOL_NAME_BYTES} UTF-8 bytes"
            ));
        }
        rest = rest[end..].trim_start();
        if rest.is_empty() {
            pending!();
        }
        rest = rest
            .strip_prefix(':')
            .ok_or("function-key-json@v1 complete function key requires ':'")?
            .trim_start();
        // The full JSON string and colon are atomic identity admission: a
        // shared-prefix function name never leaks a provisional shorter name.
        if rest.is_empty() {
            pending!();
        }
        if !rest.starts_with('{') {
            return Err(format!(
                "function-key-json@v1 arguments for {name:?} must be a JSON object"
            ));
        }
        let args = prefix_value(rest)?;
        let raw = &rest[..args.as_ref().map_or(rest.len(), |(_, end)| *end)];
        let index = state.fragments.len();
        state.fragments.push(ToolCallFragment {
            index,
            id: None,
            name,
            arguments: raw.into(),
            envelope_complete: false,
        });
        let Some((Value::Object(_), end)) = args else {
            pending!();
        };
        rest = rest[end..].trim_start();
        if rest.is_empty() {
            pending!();
        }
        if rest.starts_with(',') {
            return Err("function-key-json@v1 call object contains multiple or duplicate function keys; emit one object per call".into());
        }
        rest = rest.strip_prefix('}').ok_or("function-key-json@v1 function arguments must be followed by the single-key object close")?.trim_start();
        state
            .fragments
            .last_mut()
            .expect("inserted current fragment")
            .envelope_complete = true;
        if rest.is_empty() {
            pending!();
        }
        if let Some(after) = rest.strip_prefix(',') {
            rest = after.trim_start();
            if rest.starts_with(']') {
                return Err(
                    "function-key-json@v1 tools array cannot end with a trailing comma".into(),
                );
            }
            continue;
        }
        rest = rest
            .strip_prefix(']')
            .ok_or("function-key-json@v1 tools array requires ',' or ']' after each call")?
            .trim_start();
        state.array_closed = true;
        state.end = input.len() - rest.len();
        if rest.is_empty() {
            return Ok(Some(state));
        }
        if rest.starts_with(MARKERS[1]) {
            state.end += MARKERS[1].len();
            return Ok(Some(state));
        }
        // The official dialect permits content following a complete call
        // array even when its optional suffix is absent. Do not consume it as
        // an argument prefix or invent another call from its JSON text.
        return Ok(Some(state));
    }
}
pub(super) fn parse_terminal(input: &str) -> ToolParseOutcome {
    if !input.contains(MARKERS[0]) {
        ToolParseOutcome::NoCall
    } else {
        parse(input)
    }
}
pub(super) fn prefix(input: &str) -> Option<&str> {
    input.find(MARKERS[0]).map(|at| &input[..at])
}

pub(super) fn fragments(input: &str) -> Result<Vec<ToolCallFragment>, String> {
    Ok(scan(input)?.map_or_else(Vec::new, |state| state.fragments))
}
pub(super) fn parse(input: &str) -> ToolParseOutcome {
    let state = match scan(input) {
        Ok(None) => {
            // Withhold a possible trigger split across arbitrary chunks. At an
            // independent EOS the absent full trigger is ordinary content.
            if (1..MARKERS[0].len()).any(|n| input.ends_with(&MARKERS[0][..n])) {
                return ToolParseOutcome::Incomplete;
            }
            return ToolParseOutcome::NoCall;
        }
        Ok(Some(state)) => state,
        Err(error) => return ToolParseOutcome::Malformed(error),
    };
    if !state.array_closed {
        return ToolParseOutcome::Incomplete;
    }
    let calls = state
        .fragments
        .into_iter()
        .map(|part| {
            let args: Value =
                serde_json::from_str(&part.arguments).expect("scan accepted complete object");
            ToolCall {
                id: format!("call_{}", part.index),
                name: part.name,
                arguments: serde_json::to_string(&args).expect("JSON object serialization"),
            }
        })
        .collect();
    ToolParseOutcome::CompleteSoFar(calls)
}

/// Content outside the single explicit call envelope. JSON lexical boundaries,
/// not delimiter search in argument strings, determine its closing position.
pub(super) fn content_parts(
    input: &str,
) -> Result<super::ToolContentParts, super::ToolProtocolError> {
    let Some(state) = scan(input).map_err(super::ToolProtocolError)? else {
        return Ok(super::ToolContentParts {
            prefix: input.to_owned(),
            suffix: String::new(),
        });
    };
    if !state.array_closed {
        return Err(super::ToolProtocolError(
            "function-key-json@v1 cannot publish content from an incomplete call envelope".into(),
        ));
    }
    let start = input.find(MARKERS[0]).expect("scan found trigger");
    Ok(super::ToolContentParts {
        prefix: input[..start].to_owned(),
        suffix: input[state.end..].to_owned(),
    })
}

/// Canonical historical spelling, independent of a template or transport.
/// IDs remain in the API's call/result relation; this wire dialect has no id.
/// No tool executes here, and caller-owned call objects are never modified.
pub fn encode_function_key_calls(calls: &[ToolCall]) -> Result<String, super::ToolProtocolError> {
    if calls.is_empty() || calls.len() > MAX_TOOL_CALLS {
        return Err(super::ToolProtocolError(format!(
            "function-key-json@v1 history requires 1 to {MAX_TOOL_CALLS} calls"
        )));
    }
    let mut items = Vec::with_capacity(calls.len());
    for call in calls {
        if call.name.is_empty() || call.name.len() > MAX_TOOL_NAME_BYTES {
            return Err(super::ToolProtocolError(
                "function-key-json@v1 history has an empty or oversized function name".into(),
            ));
        }
        let arguments: Value = serde_json::from_str(&call.arguments).map_err(|error| {
            super::ToolProtocolError(format!(
                "function-key-json@v1 history function {:?} arguments: {error}",
                call.name
            ))
        })?;
        if !arguments.is_object() {
            return Err(super::ToolProtocolError(
                "function-key-json@v1 history arguments must be objects".into(),
            ));
        }
        let mut object = serde_json::Map::new();
        object.insert(call.name.clone(), arguments);
        items.push(Value::Object(object));
    }
    let body = serde_json::to_string(&items)
        .map_err(|error| super::ToolProtocolError(error.to_string()))?;
    let output = format!("{}{}{}", MARKERS[0], body, MARKERS[1]);
    if output.len() > MAX_TOOL_PAYLOAD_BYTES {
        return Err(super::ToolProtocolError(
            "function-key-json@v1 encoded history exceeds the envelope byte budget".into(),
        ));
    }
    Ok(output)
}

/// Explicitly selected content-block history representation. Tool result ids
/// stay on their original messages, and function arguments stay structured or
/// already-validated JSON text as the authored template expects.
/// This helper must only be called by the exact protocol's template bridge.
pub fn function_key_history_blocks(
    messages: &[Value],
) -> Result<Vec<Value>, super::ToolProtocolError> {
    let error = |reason: String| {
        super::ToolProtocolError(format!("function-key-json@v1 history: {reason}"))
    };
    let mut normalized = Vec::with_capacity(messages.len());
    for (index, message) in messages.iter().enumerate() {
        let mut object = message
            .as_object()
            .ok_or_else(|| error(format!("messages[{index}] must be an object")))?
            .clone();
        if object.get("role").and_then(Value::as_str) != Some("assistant") {
            normalized.push(Value::Object(object));
            continue;
        }
        if object
            .get("content")
            .and_then(Value::as_object)
            .is_some_and(|v| v.contains_key("blocks"))
        {
            if object
                .get("reasoning_content")
                .is_some_and(|v| !v.is_null())
                || object.get("tool_calls").is_some_and(|v| !v.is_null())
            {
                return Err(error(format!(
                    "messages[{index}] mixes content.blocks with top-level reasoning/tool calls; choose one representation"
                )));
            }
            let blocks = object["content"]["blocks"].as_array().ok_or_else(|| {
                error(format!("messages[{index}].content.blocks must be an array"))
            })?;
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("thoughts" | "response")
                        if block.get("text").is_some_and(Value::is_string) => {}
                    Some("tool_outputs") => {
                        let outputs = block.get("outputs").and_then(Value::as_array).ok_or_else(|| {
                            error(format!("messages[{index}].content.blocks tool_outputs requires an outputs array"))
                        })?;
                        for (output_index, output) in outputs.iter().enumerate() {
                            if !output.get("output").is_some_and(Value::is_string) {
                                return Err(error(format!(
                                    "messages[{index}].content.blocks tool_outputs.outputs[{output_index}].output must be text; preserve structured results in their declared message representation"
                                )));
                            }
                        }
                    }
                    Some("tool_calls") => {
                        let calls = block
                            .get("calls")
                            .ok_or_else(|| error("tool_calls block requires calls".into()))?;
                        function_key_history_blocks(&[
                            serde_json::json!({"role":"assistant","content":null,"tool_calls":calls}),
                        ])?;
                    }
                    _ => {
                        return Err(error(format!(
                            "messages[{index}] has an unknown or malformed assistant block"
                        )));
                    }
                }
            }
            normalized.push(Value::Object(object));
            continue;
        }
        let mut blocks = Vec::new();
        for (field, kind) in [("reasoning_content", "thoughts"), ("content", "response")] {
            match object.get(field) {
                None | Some(Value::Null) => {}
                Some(Value::String(text)) if text.is_empty() => {}
                Some(Value::String(text)) => {
                    blocks.push(serde_json::json!({"type":kind,"text":text}))
                }
                Some(Value::Array(parts)) if field == "content" => {
                    let mut text = String::new();
                    for part in parts {
                        if part.get("type").and_then(Value::as_str) != Some("text") {
                            return Err(error(format!(
                                "messages[{index}].content has a non-text assistant part; this block encoding cannot discard media or tool references"
                            )));
                        }
                        let value = part.get("text").and_then(Value::as_str).ok_or_else(|| {
                            error("assistant text part requires a text string".into())
                        })?;
                        text.try_reserve(value.len()).map_err(|e| {
                            error(format!(
                                "reserve normalized assistant text: {e}; reduce message size"
                            ))
                        })?;
                        text.push_str(value);
                    }
                    if !text.is_empty() {
                        blocks.push(serde_json::json!({"type":kind,"text":text}));
                    }
                }
                Some(_) => {
                    return Err(error(format!(
                        "messages[{index}].{field} must be text/null for this content-block dialect; do not discard structured media"
                    )));
                }
            }
        }
        if let Some(value) = object.get("tool_calls").filter(|v| !v.is_null()) {
            let calls = value
                .as_array()
                .ok_or_else(|| error(format!("messages[{index}].tool_calls must be an array")))?;
            if calls.is_empty() || calls.len() > MAX_TOOL_CALLS {
                return Err(error(format!(
                    "messages[{index}].tool_calls must contain 1 to {MAX_TOOL_CALLS} calls"
                )));
            }
            for (call_index, call) in calls.iter().enumerate() {
                if call.get("type").and_then(Value::as_str) != Some("function") {
                    return Err(error(format!(
                        "messages[{index}].tool_calls[{call_index}].type must be function"
                    )));
                }
                let function = call.get("function").ok_or_else(|| {
                    error(format!(
                        "messages[{index}].tool_calls[{call_index}] lacks function"
                    ))
                })?;
                let name = function
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| error("historical function name must be a string".into()))?;
                let arguments =
                    match function.get("arguments") {
                        Some(Value::String(text)) => text.clone(),
                        Some(value) if value.is_object() => value.to_string(),
                        _ => return Err(error(
                            "historical arguments must be object-valued JSON or JSON object text"
                                .into(),
                        )),
                    };
                encode_function_key_calls(&[ToolCall {
                    id: String::new(),
                    name: name.into(),
                    arguments,
                }])?;
            }
            blocks.push(serde_json::json!({"type":"tool_calls","calls":calls}));
        }
        object.insert("content".into(), serde_json::json!({"blocks":blocks}));
        object.remove("reasoning_content");
        object.remove("tool_calls");
        normalized.push(Value::Object(object));
    }
    Ok(normalized)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ToolCallStream, ToolProtocol};
    const P: ToolProtocol = ToolProtocol::FunctionKeyJsonV1;
    #[test]
    fn function_key_chunk_boundaries_preserve_atomic_names_and_arguments() {
        let input = "<|tools_prefix|>[{\"read\":{\"text\":\"é<|tools_suffix|>\"}},{\"read_more\":{\"n\":2}}]<|tools_suffix|>";
        let ToolParseOutcome::CompleteSoFar(expected) = P.parse(input) else {
            panic!("real function-key envelope rejected")
        };
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            let mut stream = ToolCallStream::default();
            stream.push(P, &input[..split]);
            stream.push(P, &input[split..]);
            assert_eq!(
                stream.finish(P),
                ToolParseOutcome::TerminalComplete(expected.clone()),
                "split={split}"
            );
        }
        for prefix in ["<|tools_prefix|>[{\"read", "<|tools_prefix|>[{\"read\""] {
            assert!(fragments(prefix).unwrap().is_empty());
        }
        let parts = fragments("<|tools_prefix|>[{\"read_more\":{\"n\":").unwrap();
        assert_eq!(parts[0].name, "read_more");
        assert_eq!(parts[0].arguments, "{\"n\":");
        assert!(!parts[0].envelope_complete);
    }
    #[test]
    fn function_key_duplicate_multikey_empty_scalar_and_trailing_comma_are_terminal() {
        for input in [
            "[{}]",
            "[{\"f\":{},\"f\":{}}]",
            "[{\"f\":{},\"g\":{}}]",
            "[{\"f\":[]}]",
            "[{\"f\":{0:1}}]",
            "[{\"f\":{}},]",
            "[]",
        ] {
            let text = format!("{}{}{}", MARKERS[0], input, MARKERS[1]);
            assert!(
                matches!(P.parse(&text), ToolParseOutcome::Malformed(_)),
                "{text}"
            );
            let mut stream = ToolCallStream::default();
            assert!(matches!(
                stream.push(P, &text),
                ToolParseOutcome::Malformed(_)
            ));
            assert!(stream.fragments(P).is_err());
        }
    }
    #[test]
    fn function_key_eos_recovery_requires_complete_array_and_history_roundtrips() {
        let source = vec![ToolCall {
            id: "original-api-id".into(),
            name: "f\"é".into(),
            arguments: "{\"x\":1}".into(),
        }];
        let encoded = encode_function_key_calls(&source).unwrap();
        let ToolParseOutcome::CompleteSoFar(calls) = P.parse(&encoded) else {
            panic!("history rejected")
        };
        assert_eq!(calls[0].name, source[0].name);
        assert_eq!(calls[0].arguments, source[0].arguments);
        assert_eq!(source[0].id, "original-api-id");
        let body = encoded.strip_suffix(MARKERS[1]).unwrap();
        assert!(matches!(P.parse(body), ToolParseOutcome::CompleteSoFar(_)));
        let mut stream = ToolCallStream::default();
        stream.push(P, body);
        assert!(matches!(
            stream.finish(P),
            ToolParseOutcome::TerminalComplete(_)
        ));
        assert!(matches!(
            P.parse("<|tools_prefix|>[{\"f\":{}}"),
            ToolParseOutcome::Incomplete
        ));
        assert!(matches!(
            P.parse("<|tools_prefix|>[{\"f\":{}}]<|tools_suf"),
            ToolParseOutcome::CompleteSoFar(_)
        ));
    }
    #[test]
    fn function_key_history_blocks_keep_call_result_ids_and_reject_mixed_or_media() {
        let history = serde_json::json!([
            {"role":"user","content":"look up"},
            {"role":"assistant","content":"I will look","reasoning_content":"thought","tool_calls":[{"id":"api-7","type":"function","function":{"name":"read_more","arguments":"{\"x\":2}"}}]},
            {"role":"tool","tool_call_id":"api-7","content":"result"}
        ]);
        let before = history.clone();
        let normalized = function_key_history_blocks(history.as_array().unwrap()).unwrap();
        assert_eq!(history, before, "caller history is immutable");
        assert_eq!(normalized[1]["content"]["blocks"][0]["type"], "thoughts");
        assert_eq!(normalized[1]["content"]["blocks"][1]["type"], "response");
        assert_eq!(
            normalized[1]["content"]["blocks"][2]["calls"][0]["id"],
            "api-7"
        );
        assert!(normalized[1].get("tool_calls").is_none());
        assert_eq!(normalized[2]["tool_call_id"], "api-7");
        assert_eq!(
            function_key_history_blocks(&normalized).unwrap(),
            normalized
        );
        for invalid in [
            serde_json::json!({"role":"assistant","content":{"blocks":[]},"tool_calls":[]}),
            serde_json::json!({"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}),
        ] {
            assert!(function_key_history_blocks(&[invalid]).is_err());
        }
    }

    #[test]
    fn function_key_metadata_pair_selects_the_complete_protocol_explicitly() {
        let declaration = crate::ToolProtocolDeclaration {
            identity: "function-key-json".into(),
            version: "v1".into(),
        };
        assert_eq!(ToolProtocol::from_declaration(&declaration).unwrap(), P);
        assert_eq!(P.declaration(), ("function-key-json", "v1"));
    }

    #[test]
    fn function_key_content_projection_keeps_surrounding_text_and_uses_json_boundary() {
        for suffix in ["", "<|tools_suffix|>"] {
            let text = format!(
                "before<|tools_prefix|>[{{\"f\":{{\"text\":\"<|tools_suffix|>\"}}}}]{suffix}after"
            );
            assert!(matches!(P.parse(&text), ToolParseOutcome::CompleteSoFar(_)));
            assert_eq!(
                P.surrounding_content(&text).unwrap().as_deref(),
                Some("beforeafter")
            );
        }
        assert_eq!(
            P.surrounding_content("normal text").unwrap().as_deref(),
            Some("normal text")
        );
    }
    #[test]
    fn function_key_partial_trigger_is_withheld_incrementally_but_literal_at_eos() {
        for end in 1..MARKERS[0].len() {
            let prefix = format!("before{}", &MARKERS[0][..end]);
            let mut stream = ToolCallStream::default();
            assert_eq!(stream.push(P, &prefix), ToolParseOutcome::Incomplete);
            assert!(stream.fragments(P).unwrap().is_empty());
            assert_eq!(stream.finish(P), ToolParseOutcome::NoCall);
        }
    }
    #[test]
    fn function_key_tool_outputs_blocks_preserve_order_empty_text_and_caller_history() {
        let messages = serde_json::json!([{"role":"assistant","content":{"blocks":[
            {"type":"tool_outputs","outputs":[{"output":"Sunny"},{"output":""},{"output":"Rainy"}]},
            {"type":"response","text":"Weather checked."}
        ]}}]);
        let input = messages.as_array().unwrap();
        assert_eq!(function_key_history_blocks(input).unwrap(), *input);
        for outputs in [
            serde_json::json!({"output":"x"}),
            serde_json::json!([{"output":17}]),
            serde_json::json!([{}]),
        ] {
            let invalid = serde_json::json!({"role":"assistant","content":{"blocks":[{"type":"tool_outputs","outputs":outputs}]}});
            let error = function_key_history_blocks(&[invalid]).unwrap_err();
            assert!(error.to_string().contains("tool_outputs"), "{error}");
        }
    }
}
