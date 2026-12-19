//! Responses and Anthropic are wire adapters over the same chat transaction.
//! Model admission, media processing, tool validation and sampling stay in chat.
use super::*;
use axum::body::{Body, to_bytes};
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use tokio_stream::StreamExt;

#[derive(Clone, Copy)]
enum Protocol {
    Responses,
    Anthropic,
}

pub(crate) async fn responses(
    State(state): State<AppState>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<Map<String, Value>>,
) -> Result<Response, ApiError> {
    super::completion_samples::reject_multiple(&body)?;
    let handle = super::completions::resolve_body_model(&state, &body).await?;
    let request = response_request(body, handle.output_constraint.as_ref())?;
    serve(state, headers, request, handle, Protocol::Responses).await
}
pub(crate) async fn messages(
    State(state): State<AppState>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<Map<String, Value>>,
) -> Result<Response, ApiError> {
    super::completion_samples::reject_multiple(&body)?;
    let handle = super::completions::resolve_body_model(&state, &body).await?;
    let request = anthropic_request(body, handle.output_constraint.as_ref())?;
    serve(state, headers, request, handle, Protocol::Anthropic).await
}
pub(crate) async fn responses_tokens(
    State(state): State<AppState>,
    ApiJson(body): ApiJson<Map<String, Value>>,
) -> Result<Json<Value>, ApiError> {
    super::completion_samples::reject_multiple(&body)?;
    let handle = super::completions::resolve_body_model(&state, &body).await?;
    let request = response_request(body, handle.output_constraint.as_ref())?;
    #[cfg(feature = "native-backend")]
    reject_windowed_chat_images(&handle, &request)?;
    super::llama::validate_extensions(&request)?;
    Ok(Json(
        json!({"object":"response.input_tokens", "input_tokens":super::completions::count_model_input_tokens(&request, &handle, &state.runtime.config).await?}),
    ))
}
pub(crate) async fn messages_tokens(
    State(state): State<AppState>,
    ApiJson(mut body): ApiJson<Map<String, Value>>,
) -> Result<Json<Value>, ApiError> {
    super::completion_samples::reject_multiple(&body)?;
    body.entry("max_tokens").or_insert(json!(1));
    let handle = super::completions::resolve_body_model(&state, &body).await?;
    let request = anthropic_request(body, handle.output_constraint.as_ref())?;
    #[cfg(feature = "native-backend")]
    reject_windowed_chat_images(&handle, &request)?;
    super::llama::validate_extensions(&request)?;
    Ok(Json(
        json!({"input_tokens": super::completions::count_model_input_tokens(&request, &handle, &state.runtime.config).await?}),
    ))
}

fn anthropic_error_kind(status: StatusCode) -> &'static str {
    match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::SERVICE_UNAVAILABLE => "overloaded_error",
        status if status.is_client_error() => "invalid_request_error",
        _ => "api_error",
    }
}

/// Wrap handler and extractor failures alike in the Messages error envelope.
pub(crate) async fn anthropic_error_response(response: Response) -> Response {
    if !response.status().is_client_error() && !response.status().is_server_error() {
        return response;
    }
    let (mut parts, body) = response.into_parts();
    let message = match to_bytes(body,8*1024*1024).await {
        Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
            Ok(value) => value["error"]["message"].as_str().unwrap_or("server returned an error without a message; inspect server logs before retrying").to_owned(),
            Err(err) => { parts.status=StatusCode::INTERNAL_SERVER_ERROR; format!("could not encode the Messages error response: invalid internal error JSON: {err}; inspect server logs") },
        },
        Err(err) => { parts.status=StatusCode::INTERNAL_SERVER_ERROR; format!("could not read the Messages error response: {err}; reduce request size or inspect server logs") },
    };
    let value = json!({"type":"error","error":{"type":anthropic_error_kind(parts.status),"message":message}});
    parts.headers.remove(header::CONTENT_LENGTH);
    parts.headers.insert(
        header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("application/json"),
    );
    Response::from_parts(parts, Body::from(value.to_string()))
}

fn required(body: &mut Map<String, Value>, key: &str) -> Result<Value, ApiError> {
    body.remove(key)
        .ok_or_else(|| ApiError::invalid_request(format!("request field '{key}' is required")))
}
fn string<'a>(value: &'a Value, field: &str) -> Result<&'a str, ApiError> {
    value
        .as_str()
        .ok_or_else(|| ApiError::invalid_request(format!("{field} must be a string")))
}
fn array(value: Value, field: &str) -> Result<Vec<Value>, ApiError> {
    value
        .as_array()
        .cloned()
        .ok_or_else(|| ApiError::invalid_request(format!("{field} must be an array")))
}
fn chat(
    mut body: Map<String, Value>,
    default: Option<&crate::OutputConstraintDefault>,
) -> Result<ChatCompletionRequest, ApiError> {
    let selected_default = default.and_then(|default| default.apply_chat(&mut body));
    let mut request =
        serde_path_to_error::deserialize::<_, WireChatCompletionRequest>(Value::Object(body))
            .map_err(|err| {
                ApiError::invalid_request(format!(
                    "invalid generation request: {err}; check messages, tools and sampling fields"
                ))
                .with_startup_constraint(selected_default.as_ref())
            })?
            .into_request();
    request.startup_constraint = selected_default;
    Ok(request)
}

fn neutral(body: &mut Map<String, Value>, key: &str, accepted: &Value) -> Result<(), ApiError> {
    if let Some(value) = body.remove(key)
        && !value.is_null()
        && &value != accepted
    {
        return Err(ApiError::invalid_request(format!(
            "{key}={value} is unsupported; omit it or use {accepted}"
        )));
    }
    Ok(())
}

fn response_request(
    mut body: Map<String, Value>,
    default: Option<&crate::OutputConstraintDefault>,
) -> Result<ChatCompletionRequest, ApiError> {
    let input = required(&mut body, "input")?;
    let mut messages = Vec::new();
    if let Some(instructions) = body.remove("instructions")
        && !instructions.is_null()
    {
        messages.push(json!({"role":"system","content":string(&instructions,"instructions")?}));
    }
    match input {
        Value::String(text) => messages.push(json!({"role":"user","content":text})),
        Value::Array(items) => {
            for item in items {
                match item.get("type").and_then(Value::as_str).unwrap_or("message") {
                "message" => {
                    let role = string(&item["role"],"input message role")?;
                    let message = json!({"role":role,"content":response_content(&item["content"], ResponsesContent::Message)?});
                    if role == "assistant" { push_assistant(&mut messages, message); } else { messages.push(message); }
                }
                "reasoning" => {
                    if item.get("encrypted_content").is_some_and(|value| !value.is_null()) {
                        return Err(ApiError::invalid_request("encrypted reasoning cannot be rendered by this package; provide visible summary text"));
                    }
                    let mut text = String::new();
                    for part in array(item.get("summary").cloned().unwrap_or_else(|| json!([])), "reasoning.summary")? {
                        if part["type"] != "summary_text" { return Err(ApiError::invalid_request("reasoning.summary requires summary_text items")); }
                        text.push_str(string(&part["text"], "reasoning.summary.text")?);
                    }
                    if !text.is_empty() { push_assistant(&mut messages, json!({"role":"assistant","content":null,"reasoning_content":text})); }
                }
                "function_call" => push_assistant(&mut messages, json!({"role":"assistant","content":null,"tool_calls":[{
                    "id":string(&item["call_id"],"function_call.call_id")?,"type":"function","function":{
                        "name":string(&item["name"],"function_call.name")?,"arguments":string(&item["arguments"],"function_call.arguments")?
                    }}]})),
                "function_call_output" => messages.push(json!({"role":"tool","tool_call_id":string(&item["call_id"],"function_call_output.call_id")?,"content":response_content(&item["output"], ResponsesContent::ToolOutput)?})),
                other => return Err(ApiError::invalid_request(format!("Responses input item type '{other}' is unsupported; use message/reasoning/function_call/function_call_output"))),
            }
            }
        }
        _ => {
            return Err(ApiError::invalid_request(
                "input must be text or a Responses item array",
            ));
        }
    }
    body.insert("messages".into(), json!(messages));
    if let Some(budget) = body.remove("max_output_tokens") {
        body.insert("max_completion_tokens".into(), budget);
    }
    if let Some(reasoning) = body.remove("reasoning") {
        let mut reasoning = reasoning
            .as_object()
            .cloned()
            .ok_or_else(|| ApiError::invalid_request("reasoning must be an object"))?;
        if let Some(effort) = reasoning.remove("effort") {
            body.insert("reasoning_effort".into(), effort);
        }
        neutral(&mut reasoning, "summary", &json!("auto"))?;
        if !reasoning.is_empty() {
            return Err(ApiError::invalid_request(
                "unsupported reasoning fields; use reasoning.effort and optional summary=auto",
            ));
        }
    }
    if let Some(text) = body.remove("text") {
        let format = text.get("format").ok_or_else(|| {
            ApiError::invalid_request("text.format is required when text settings are supplied")
        })?;
        let format = if format["type"] == "json_schema" {
            json!({"type":"json_schema","json_schema":format})
        } else {
            format.clone()
        };
        body.insert("response_format".into(), format);
    }
    if let Some(tools) = body.remove("tools") {
        let lowered = crate::tool_protocol::responses_tools(tools)
            .map_err(|error| ApiError::invalid_request(error.to_string()))?;
        body.insert("tools".into(), lowered);
    }

    if let Some(choice) = body.remove("tool_choice") {
        let choice = if choice.is_object() {
            json!({"type":"function","function":{"name":string(&choice["name"],"tool_choice.name")?}})
        } else {
            choice
        };
        body.insert("tool_choice".into(), choice);
    }
    neutral(&mut body, "store", &json!(false))?;
    neutral(&mut body, "background", &json!(false))?;
    neutral(&mut body, "truncation", &json!("disabled"))?;
    let include_logprobs = match body.remove("include") {
        None | Some(Value::Null) => false,
        Some(Value::Array(items)) => {
            for item in &items {
                if item.as_str() != Some("message.output_text.logprobs") {
                    return Err(ApiError::invalid_request(
                        "Responses include currently supports message.output_text.logprobs only; tool results and encrypted reasoning require their own declared executor",
                    ));
                }
            }
            !items.is_empty()
        }
        Some(_) => {
            return Err(ApiError::invalid_request(
                "Responses include must be an array of supported field names",
            ));
        }
    };
    let has_top = body
        .get("top_logprobs")
        .is_some_and(|value| !value.is_null());
    if include_logprobs || has_top {
        if body.get("logprobs") == Some(&Value::Bool(false)) {
            return Err(ApiError::invalid_request(
                "Responses include/top_logprobs conflicts with logprobs=false",
            ));
        }
        body.insert("logprobs".into(), Value::Bool(true));
    }
    neutral(&mut body, "previous_response_id", &Value::Null)?;
    chat(body, default)
}
// Responses splits one assistant turn into reasoning/message/call items. Rejoin
// adjacent items before validating the shared chat tool transaction.
fn push_assistant(messages: &mut Vec<Value>, message: Value) {
    if let Some(previous) = messages
        .last_mut()
        .filter(|item| item["role"] == "assistant")
    {
        if let Some(reasoning) = message["reasoning_content"].as_str() {
            previous["reasoning_content"] = json!(format!(
                "{}{reasoning}",
                previous["reasoning_content"].as_str().unwrap_or_default()
            ));
        }
        if let Some(calls) = message["tool_calls"].as_array() {
            if !previous["tool_calls"].is_array() {
                previous["tool_calls"] = json!([]);
            }
            if let Some(existing) = previous["tool_calls"].as_array_mut() {
                existing.extend(calls.iter().cloned());
            }
        }
        if !message["content"].is_null() {
            let mut parts = previous["content"].as_array().cloned().unwrap_or_default();
            if let Some(text) = previous["content"].as_str() {
                parts.push(json!({"type":"text","text":text}));
            }
            if let Some(new_parts) = message["content"].as_array() {
                parts.extend(new_parts.iter().cloned());
            } else if let Some(text) = message["content"].as_str() {
                parts.push(json!({"type":"text","text":text}));
            }
            previous["content"] = json!(parts);
        }
    } else {
        messages.push(message);
    }
}
#[derive(Clone, Copy)]
enum ResponsesContent {
    Message,
    ToolOutput,
}
fn response_content(content: &Value, kind: ResponsesContent) -> Result<Value, ApiError> {
    if content.is_string() {
        return Ok(content.clone());
    }
    let field = match kind {
        ResponsesContent::Message => "message.content",
        ResponsesContent::ToolOutput => "function_call_output.output",
    };
    let mut parts = Vec::new();
    for part in array(content.clone(), field)? {
        parts.push(match part["type"].as_str() {
            Some("input_text") => json!({"type":"text","text":string(&part["text"],"content.text")?}),
            Some("input_image") => json!({"type":"image_url","image_url":{"url":string(&part["image_url"],"input_image.image_url")?}}),
            Some("output_text") if matches!(kind, ResponsesContent::Message) => json!({"type":"text","text":string(&part["text"],"content.text")?}),
            Some("input_audio") if matches!(kind, ResponsesContent::Message) => json!({"type":"input_audio","input_audio":part["input_audio"]}),
            _ => return Err(ApiError::invalid_request(match kind {
                ResponsesContent::Message => "unsupported Responses message content; use input_text, output_text, input_image or input_audio",
                ResponsesContent::ToolOutput => "unsupported function_call_output.output block; use input_text or input_image, or provide a plain output string",
            })),
        });
    }
    Ok(json!(parts))
}
fn anthropic_image(part: &Value) -> Result<Value, ApiError> {
    let source = &part["source"];
    let url = match source["type"].as_str() {
        Some("base64") => format!(
            "data:{};base64,{}",
            source
                .get("media_type")
                .map(|value| string(value, "image.source.media_type"))
                .transpose()?
                .unwrap_or("image/jpeg"),
            string(&source["data"], "image.source.data")?
        ),
        Some("url") => string(&source["url"], "image.source.url")?.to_owned(),
        _ => {
            return Err(ApiError::invalid_request(
                "image.source.type must be base64 or url; supply a declared image source",
            ));
        }
    };
    Ok(json!({"type":"image_url","image_url":{"url":url}}))
}
fn anthropic_tool_content(content: Option<&Value>) -> Result<Value, ApiError> {
    let Some(content) = content.filter(|value| !value.is_null()) else {
        return Ok(json!(""));
    };
    if content.is_string() {
        return Ok(content.clone());
    }
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut keep_parts = false;
    for part in array(content.clone(), "tool_result.content")? {
        match part["type"].as_str() {
            Some("text") => {
                let value = string(&part["text"], "tool_result.content.text")?;
                text.push_str(value);
                parts.push(json!({"type":"text","text":value}));
            }
            Some("image") => {
                keep_parts = true;
                parts.push(anthropic_image(&part)?);
            }
            Some("tool_reference") => {
                keep_parts = true;
                parts.push(json!({"type":"tool_reference","name":string(&part["tool_name"], "tool_result.content.tool_reference.tool_name")?}));
            }
            _ => {
                return Err(ApiError::invalid_request(
                    "unsupported tool_result.content block; use text, image or tool_reference blocks, or provide a plain content string",
                ));
            }
        }
    }
    Ok(if keep_parts {
        json!(parts)
    } else {
        json!(text)
    })
}
fn anthropic_request(
    mut body: Map<String, Value>,
    default: Option<&crate::OutputConstraintDefault>,
) -> Result<ChatCompletionRequest, ApiError> {
    let input = array(required(&mut body, "messages")?, "messages")?;
    let mut messages = Vec::new();
    if let Some(system) = body.remove("system") {
        messages.push(json!({"role":"system","content":text_blocks(&system,"system")?}));
    }
    for message in input {
        let role = string(&message["role"], "messages.role")?;
        if message["content"].is_string() {
            messages.push(json!({"role":role,"content":message["content"]}));
            continue;
        }
        let mut parts = Vec::new();
        let mut calls = Vec::new();
        let mut thinking = String::new();
        let mut results = Vec::new();
        for part in array(message["content"].clone(), "messages.content")? {
            match part["type"].as_str() {
                Some("text") => parts.push(json!({"type":"text","text":string(&part["text"],"text block.text")?})),
                Some("image") => {
                    parts.push(anthropic_image(&part)?);
                }
                Some("tool_use") => calls.push(json!({"id":string(&part["id"],"tool_use.id")?,"type":"function","function":{
                    "name":string(&part["name"],"tool_use.name")?,"arguments":part["input"].to_string()}})),
                Some("tool_result") => {
                    let content = anthropic_tool_content(part.get("content"))?;
                    results.push(json!({"role":"tool","tool_call_id":string(&part["tool_use_id"],"tool_result.tool_use_id")?,"content":content}));
                }
                Some("thinking") => thinking.push_str(string(&part["thinking"],"thinking.thinking")?),
                _ => return Err(ApiError::invalid_request("unsupported Anthropic content block; use text, image, thinking, tool_use or tool_result")),
            }
        }
        if !parts.is_empty() || !calls.is_empty() || !thinking.is_empty() {
            let mut lowered =
                json!({"role":role,"content":if parts.is_empty(){Value::Null}else{json!(parts)}});
            if !calls.is_empty() {
                lowered["tool_calls"] = json!(calls);
            }
            if !thinking.is_empty() {
                lowered["reasoning_content"] = json!(thinking);
            }
            messages.push(lowered);
        }
        messages.extend(results);
    }
    body.insert("messages".into(), json!(messages));
    if !body.contains_key("max_tokens") {
        return Err(ApiError::invalid_request(
            "max_tokens is required for Anthropic Messages",
        ));
    }
    if let Some(stops) = body.remove("stop_sequences") {
        body.insert("stop".into(), stops);
    }
    if let Some(tools) = body.remove("tools") {
        let mut lowered = Vec::new();
        for tool in array(tools, "tools")? {
            let mut definition = json!({"type":"function","function":{
            "name":string(&tool["name"],"tools.name")?,"description":tool.get("description"),"parameters":tool["input_schema"]}});
            if let Some(deferred) = tool.get("defer_loading") {
                definition["defer_loading"] = deferred.clone();
            }
            lowered.push(definition);
        }
        body.insert("tools".into(), json!(lowered));
    }
    if let Some(choice) = body.remove("tool_choice") {
        if let Some(value) = choice
            .get("disable_parallel_tool_use")
            .filter(|value| !value.is_null())
        {
            let disabled = value.as_bool().ok_or_else(||ApiError::invalid_request("tool_choice.disable_parallel_tool_use must be a boolean; use true for one call or false for the protocol batch bound"))?;
            let canonical = json!(!disabled);
            if body
                .get("parallel_tool_calls")
                .is_some_and(|previous| !previous.is_null() && previous != &canonical)
            {
                return Err(ApiError::invalid_request(
                    "parallel_tool_calls conflicts with tool_choice.disable_parallel_tool_use; supply one consistent call-count policy",
                ));
            }
            body.insert("parallel_tool_calls".into(), canonical);
        }
        let choice = match choice["type"].as_str() {
            Some("auto") => json!("auto"),
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => {
                json!({"type":"function","function":{"name":string(&choice["name"],"tool_choice.name")?}})
            }
            _ => {
                return Err(ApiError::invalid_request(
                    "tool_choice.type must be auto, any, none or tool",
                ));
            }
        };
        body.insert("tool_choice".into(), choice);
    }
    if let Some(thinking) = body.remove("thinking") {
        match thinking["type"].as_str() {
            Some("disabled") => {
                body.insert(
                    "chat_template_kwargs".into(),
                    json!({"enable_thinking":false}),
                );
            }
            Some("enabled") => {
                let budget = thinking
                    .get("budget_tokens")
                    .filter(|value| !value.is_null())
                    .cloned()
                    .unwrap_or_else(|| json!(10000));
                if !budget
                    .as_i64()
                    .is_some_and(|value| (-1..=i64::from(i32::MAX)).contains(&value))
                {
                    return Err(ApiError::invalid_request(
                        "thinking.budget_tokens must be -1 or a non-negative integer no greater than 2147483647",
                    ));
                }
                body.insert("thinking_budget_tokens".into(), budget);
            }
            Some("adaptive") => {}
            _ => {
                return Err(ApiError::invalid_request(
                    "thinking.type must be disabled, adaptive or enabled; use thinking.budget_tokens with enabled",
                ));
            }
        }
    }
    if let Some(metadata) = body.remove("metadata") {
        let mut metadata = metadata
            .as_object()
            .cloned()
            .ok_or_else(|| ApiError::invalid_request("metadata must be an object"))?;
        if let Some(user) = metadata.remove("user_id") {
            body.insert("user".into(), user);
        }
        if !metadata.is_empty() {
            return Err(ApiError::invalid_request(
                "Anthropic metadata supports user_id only",
            ));
        }
    }
    chat(body, default)
}
fn text_blocks(value: &Value, field: &str) -> Result<String, ApiError> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_string());
    }
    let mut result = String::new();
    for part in array(value.clone(), field)? {
        if part["type"] != "text" {
            return Err(ApiError::invalid_request(format!(
                "{field} must contain text blocks; convert other attachments to text first"
            )));
        }
        result.push_str(string(&part["text"], field)?);
    }
    Ok(result)
}

// Disabled FunctionKey/ordinary tool declarations do not project plain text.
// ChannelXml still owns analysis/final framing even when its tools are disabled.
fn responses_probability_projection_required(
    request: &ChatCompletionRequest,
    response_template: bool,
    protocol: Option<&crate::tool_protocol::ToolProtocol>,
) -> Result<bool, ApiError> {
    let policy = crate::tool_protocol::request_policy(request, protocol)
        .map_err(|error| ApiError::invalid_request(error.to_string()))?;
    Ok(response_template
        || protocol.is_some_and(|p| p.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1)
        || policy.observes_output()
        || request
            .stop
            .as_ref()
            .is_some_and(|stop| !stop.clone().into_sequences().is_empty())
        || request.minimum_indent > 0)
}

async fn serve(
    state: AppState,
    headers: HeaderMap,
    mut request: ChatCompletionRequest,
    handle: Arc<ModelHandle>,
    protocol: Protocol,
) -> Result<Response, ApiError> {
    #[cfg(feature = "native-backend")]
    reject_windowed_chat_images(&handle, &request)?;
    if matches!(protocol, Protocol::Responses) && request.logprobs {
        let transformed = responses_probability_projection_required(
            &request,
            handle.response_template.is_some(),
            handle.tool_protocol.as_ref(),
        )?;
        if transformed {
            return Err(ApiError::invalid_request(
                "Responses output-text logprobs need canonical per-token final-domain receipts for response templates, tool protocols/tools, stop or indentation projection; this executor has raw token probabilities only, so omit logprobs or use a plain text request until that declared projection is supported",
            ));
        }
    }
    let streaming = request.stream;
    let ping = crate::SsePingInterval::resolve(&request, state.config.sse_ping_interval)?;
    request.stream_options.include_usage = true;
    let response =
        super::completions::chat_completions_prepared(state, headers, request, handle).await?;
    if !streaming {
        let bytes = to_bytes(response.into_body(), 16 * 1024 * 1024)
            .await
            .map_err(|err| ApiError::internal(format!("chat response conversion failed: {err}")))?;
        let body: Value = serde_json::from_slice(&bytes)
            .map_err(|err| ApiError::internal(format!("chat response JSON was invalid: {err}")))?;
        return Ok(Json(buffered(&body, protocol, None)?).into_response());
    }
    Ok(stream_response(response, protocol, ping))
}

#[cfg(feature = "native-backend")]
fn reject_windowed_chat_images(
    handle: &ModelHandle,
    request: &ChatCompletionRequest,
) -> Result<(), ApiError> {
    if handle
        .prepared_model
        .as_ref()
        .is_some_and(|model| model.has_windowed_image_worker())
        && !request.image_urls().is_empty()
    {
        return Err(ApiError::invalid_request(
            "windowed CPU images are supported only by /v1/chat/completions and its input_tokens endpoint; send the image as a Chat Completions image_url part",
        ));
    }
    Ok(())
}

fn response_full_logprobs(value: &Value) -> Result<Option<Vec<Value>>, String> {
    if value.is_null() {
        return Ok(None);
    }
    let records = value
        .as_array()
        .ok_or("chat token logprobs must be an array")?;
    for record in records {
        let selected = record["logprob"].as_f64().filter(|v| v.is_finite());
        if record["token"].as_str().is_none()
            || selected.is_none()
            || record["bytes"].as_array().is_none()
            || record["top_logprobs"].as_array().is_none()
        {
            return Err("chat token probability lacks its actual token/bytes/finite model score/top alternatives".into());
        }
        for top in record["top_logprobs"].as_array().expect("validated") {
            if top["token"].as_str().is_none()
                || top["bytes"].as_array().is_none()
                || top["logprob"].as_f64().is_none_or(|v| !v.is_finite())
            {
                return Err(
                    "chat top probability lacks its actual token/bytes/finite model score".into(),
                );
            }
        }
    }
    Ok(Some(records.clone()))
}
fn response_event_logprobs(records: &[Value]) -> Vec<Value> {
    records
        .iter()
        .map(|record| {
            json!({"token":record["token"],"logprob":record["logprob"],
        "top_logprobs":record["top_logprobs"].as_array().expect("validated full scores").iter()
            .map(|top|json!({"token":top["token"],"logprob":top["logprob"]})).collect::<Vec<_>>() })
        })
        .collect()
}

fn buffered(
    chat: &Value,
    protocol: Protocol,
    admission: Option<&super::completions::FinalToolAdmission>,
) -> Result<Value, ApiError> {
    let message = &chat["choices"][0]["message"];
    let usage = &chat["usage"];
    let calls = message["tool_calls"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let incomplete = chat["choices"][0]["finish_reason"] == "length";
    let mut output = Vec::new();
    match protocol {
        Protocol::Responses => {
            let logprobs = response_full_logprobs(&chat["choices"][0]["logprobs"]["content"])
                .map_err(|error| {
                    ApiError::internal(format!("Responses probability conversion failed: {error}"))
                })?;
            if let Some(reasoning) = message["reasoning_content"].as_str() {
                output.push(json!({"id":format!("rs_{}",chat["id"].as_str().unwrap_or_default()),"type":"reasoning","summary":[{"type":"summary_text","text":reasoning}]}));
            }
            if let Some(text) = message["content"].as_str()
                && (!text.is_empty()
                    || logprobs.as_ref().is_some_and(|records| !records.is_empty()))
            {
                let mut part = json!({"type":"output_text","text":text,"annotations":[]});
                if let Some(records) = logprobs {
                    part["logprobs"] = json!(records);
                }
                output.push(json!({"id":format!("msg_{}",chat["id"].as_str().unwrap_or_default()),"type":"message","status":if incomplete{"incomplete"}else{"completed"},"role":"assistant","content":[part]}));
            }
            for (index, call) in calls.into_iter().enumerate() {
                let committed =
                    !incomplete || admission.is_none_or(|authority| authority.admits(&call, index));
                output.push(json!({"id":format!("fc_{}",call["id"].as_str().unwrap_or_default()),"type":"function_call","call_id":call["id"],"name":call["function"]["name"],"arguments":call["function"]["arguments"],"status":if committed{"completed"}else{"incomplete"}}));
            }
            Ok(
                json!({"id":format!("resp_{}",chat["id"].as_str().unwrap_or_default()),"object":"response","created_at":chat["created"],"model":chat["model"],
                "status":if incomplete{"incomplete"}else{"completed"},"output":output,
                "incomplete_details":if incomplete{json!({"reason":"max_output_tokens"})}else{Value::Null},
                "error":null,"usage":{"input_tokens":usage["prompt_tokens"],"output_tokens":usage["completion_tokens"],"total_tokens":usage["total_tokens"]}}),
            )
        }
        Protocol::Anthropic => {
            if let Some(reasoning) = message["reasoning_content"].as_str() {
                output.push(json!({"type":"thinking","thinking":reasoning}));
            }
            if let Some(text) = message["content"].as_str()
                && !text.is_empty()
            {
                output.push(json!({"type":"text","text":text}));
            }
            for call in &calls {
                let args = call["function"]["arguments"].as_str().unwrap_or("{}");
                let input: Value = match serde_json::from_str(args) {
                    Ok(input) => input,
                    // Streaming may have published a provisional JSON prefix.
                    // Preserve its deltas and max_tokens status; never fabricate
                    // a completed input object or turn a lawful limit into 500.
                    Err(_) if incomplete => continue,
                    Err(err) => {
                        return Err(ApiError::internal(format!(
                            "committed tool arguments were invalid JSON: {err}"
                        )));
                    }
                };
                output.push(json!({"type":"tool_use","id":call["id"],"name":call["function"]["name"],"input":input}));
            }
            let reason = if incomplete {
                "max_tokens"
            } else if !calls.is_empty() {
                "tool_use"
            } else if chat["choices"][0]["stop_sequence"].is_string() {
                "stop_sequence"
            } else {
                "end_turn"
            };
            let mut response = json!({"id":format!("msg_{}",chat["id"].as_str().unwrap_or_default()),"type":"message","role":"assistant","model":chat["model"],"content":output,
                "stop_reason":reason,"stop_sequence":chat["choices"][0]["stop_sequence"],"usage":{"input_tokens":usage["prompt_tokens"],"output_tokens":usage["completion_tokens"]}});
            if let Some(timings) = chat.get("timings").filter(|value| !value.is_null()) {
                response["timings"] = timings.clone();
            }
            Ok(response)
        }
    }
}

/// Structured until a complete source chunk has identified its final event.
/// Rendering never buffers across source chunks or delays a committed delta.
#[derive(Debug)]
struct AdaptedEvent {
    kind: &'static str,
    data: Value,
}
impl AdaptedEvent {
    fn into_event(self) -> Event {
        Event::default()
            .event(self.kind)
            .data(self.data.to_string())
    }
}

struct StreamEncoder {
    protocol: Protocol,
    id: String,
    model: String,
    created: u64,
    text: String,
    text_logprobs: Option<Vec<Value>>,
    reasoning: String,
    calls: BTreeMap<usize, Value>,
    usage: Value,
    final_timings: Option<Value>,
    finish: String,
    stop_sequence: Value,
    started: bool,
    text_started: bool,
    reasoning_started: bool,
    sequence: usize,
    positions: Vec<String>,
    input_tokens: Option<usize>,
    open_block: Option<usize>,
    retained_bytes: usize,
    admission: super::completions::FinalToolAdmission,
}
impl StreamEncoder {
    fn new(protocol: Protocol, input_tokens: Option<usize>) -> Self {
        Self {
            protocol,
            id: String::new(),
            model: String::new(),
            created: 0,
            text: String::new(),
            text_logprobs: None,
            reasoning: String::new(),
            calls: BTreeMap::new(),
            usage: Value::Null,
            final_timings: None,
            finish: String::new(),
            stop_sequence: Value::Null,
            started: false,
            text_started: false,
            reasoning_started: false,
            sequence: 0,
            positions: Vec::new(),
            input_tokens,
            open_block: None,
            retained_bytes: 0,
            admission: super::completions::FinalToolAdmission::default(),
        }
    }
    fn position(&mut self, key: String) -> usize {
        if let Some(index) = self.positions.iter().position(|item| item == &key) {
            return index;
        }
        let index = self.positions.len();
        self.positions.push(key);
        index
    }
    fn start_block(&mut self, position: usize, events: &mut Vec<AdaptedEvent>) {
        if matches!(self.protocol, Protocol::Anthropic)
            && let Some(previous) = self.open_block.replace(position)
        {
            events.push(self.event("content_block_stop", json!({"index":previous})));
        }
    }
    fn retain(&mut self, bytes: usize) -> Result<(), String> {
        self.retained_bytes = self
            .retained_bytes
            .checked_add(bytes)
            .ok_or("adapted response byte count overflow")?;
        if self.retained_bytes > 16 * 1024 * 1024 {
            return Err("adapted response exceeded 16 MiB; reduce max_output_tokens".into());
        }
        Ok(())
    }
    fn event(&mut self, kind: &'static str, mut value: Value) -> AdaptedEvent {
        value["type"] = json!(kind);
        if matches!(self.protocol, Protocol::Responses) {
            value["sequence_number"] = json!(self.sequence);
            self.sequence += 1;
        }
        AdaptedEvent { kind, data: value }
    }
    fn chunk(&mut self, chunk: Value) -> Result<Vec<AdaptedEvent>, String> {
        let mut events = Vec::new();
        if !self.started {
            if matches!(self.protocol, Protocol::Anthropic) {
                self.input_tokens = chunk["nxrt_prompt_tokens"]
                    .as_u64()
                    .and_then(|count| usize::try_from(count).ok())
                    .or(self.input_tokens);
                if self.input_tokens.is_none() {
                    return Err("admitted chat stream lacks its exact prompt token count".into());
                }
            }
            self.id = chunk["id"]
                .as_str()
                .ok_or("chat stream initial chunk has no id")?
                .to_string();
            self.model = chunk["model"].as_str().unwrap_or_default().to_string();
            self.created = chunk["created"].as_u64().unwrap_or(0);
            self.started = true;
            match self.protocol {
                Protocol::Responses=>{
                    let response=json!({"id":format!("resp_{}",self.id),"object":"response","status":"in_progress","model":self.model,"output":[]});
                    events.push(self.event("response.created",json!({"response":response})));
                    events.push(self.event("response.in_progress",json!({"response":response})));
                }
                Protocol::Anthropic=>events.push(self.event("message_start",json!({"message":{"id":format!("msg_{}",self.id),"type":"message","role":"assistant","model":self.model,"content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":self.input_tokens,"output_tokens":0}}}))),
            }
        }
        let initial_events = events.len();
        let terminal = chunk["choices"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|choice| choice["finish_reason"].is_string());
        if !chunk["usage"].is_null() {
            self.usage = chunk["usage"].clone();
        }
        for choice in chunk["choices"].as_array().into_iter().flatten() {
            if let Some(reason) = choice["finish_reason"].as_str() {
                self.finish = reason.to_string();
                self.stop_sequence = choice["stop_sequence"].clone();
                // A per-token sample is not a committed terminal measurement.
                // Preserve only the canonical finish chunk's actual statistics.
                self.final_timings = chunk
                    .get("timings")
                    .filter(|value| !value.is_null())
                    .cloned();
            }
            let delta = &choice["delta"];
            let scores = if matches!(self.protocol, Protocol::Responses) {
                response_full_logprobs(&choice["logprobs"]["content"])?
            } else {
                None
            };
            let has_scores = scores.as_ref().is_some_and(|records| !records.is_empty());
            if let Some(records) = &scores {
                self.retain(
                    serde_json::to_vec(records)
                        .map_err(|error| format!("serialize actual token scores: {error}"))?
                        .len(),
                )?;
                self.text_logprobs
                    .get_or_insert_with(Vec::new)
                    .extend(records.iter().cloned());
            }
            if let Some(text) = delta["content"].as_str().or(has_scores.then_some(""))
                && (!text.is_empty() || has_scores)
            {
                let position = self.position("text".into());
                self.retain(text.len())?;
                if !self.text_started {
                    self.start_block(position, &mut events);
                    self.text_started = true;
                    match self.protocol {
                        Protocol::Responses => {
                            events.push(self.event("response.output_item.added",json!({"output_index":position,"item":{"id":format!("msg_{}",self.id),"type":"message","status":"in_progress","role":"assistant","content":[]}})));
                            events.push(self.event("response.content_part.added",json!({"output_index":position,"item_id":format!("msg_{}",self.id),"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}})));
                        }
                        Protocol::Anthropic => events.push(self.event(
                            "content_block_start",
                            json!({"index":position,"content_block":{"type":"text","text":""}}),
                        )),
                    }
                }
                self.text.push_str(text);
                match self.protocol {
                    Protocol::Responses=>events.push(self.event("response.output_text.delta",json!({"output_index":position,"item_id":format!("msg_{}",self.id),"content_index":0,"delta":text,"logprobs":response_event_logprobs(scores.as_deref().unwrap_or(&[]))}))),
                    Protocol::Anthropic=>events.push(self.event("content_block_delta",json!({"index":position,"delta":{"type":"text_delta","text":text}}))),
                }
            }
            if let Some(reasoning) = delta["reasoning_content"].as_str()
                && !reasoning.is_empty()
            {
                let position = self.position("reasoning".into());
                self.retain(reasoning.len())?;
                if !self.reasoning_started {
                    self.start_block(position, &mut events);
                    self.reasoning_started = true;
                    if matches!(self.protocol, Protocol::Responses) {
                        events.push(self.event("response.output_item.added", json!({"output_index":position,"item":{"id":format!("rs_{}",self.id),"type":"reasoning","summary":[]}})));
                        events.push(self.event("response.reasoning_summary_part.added", json!({"output_index":position,"item_id":format!("rs_{}",self.id),"summary_index":0,"part":{"type":"summary_text","text":""}})));
                    }
                    if matches!(self.protocol, Protocol::Anthropic) {
                        events.push(self.event(
                            "content_block_start",
                            json!({"index":position,"content_block":{"type":"thinking","thinking":""}}),
                        ));
                    }
                }
                self.reasoning.push_str(reasoning);
                if matches!(self.protocol, Protocol::Responses) {
                    events.push(self.event("response.reasoning_summary_text.delta", json!({"output_index":position,"item_id":format!("rs_{}",self.id),"summary_index":0,"delta":reasoning})));
                }
                if matches!(self.protocol, Protocol::Anthropic) {
                    events.push(self.event(
                        "content_block_delta",
                        json!({"index":position,"delta":{"type":"thinking_delta","thinking":reasoning}}),
                    ));
                }
            }
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let index =
                    usize::try_from(call["index"].as_u64().ok_or("tool delta lacks index")?)
                        .map_err(|_| "tool index exceeds platform capacity")?;
                let position = self.position(format!("tool:{index}"));
                let new = !self.calls.contains_key(&index);
                self.retain(call.to_string().len())?;
                if new {
                    self.start_block(position, &mut events);
                }
                let current = self.calls.entry(index).or_insert_with(
                    || json!({"id":"","type":"function","function":{"name":"","arguments":""}}),
                );
                if let Some(id) = call["id"].as_str() {
                    current["id"] = json!(id);
                }
                if let Some(name) = call["function"]["name"].as_str() {
                    current["function"]["name"] = json!(name);
                }
                let arguments = call["function"]["arguments"].as_str().unwrap_or("");
                let previous = current["function"]["arguments"].as_str().unwrap_or("");
                current["function"]["arguments"] = json!(format!("{previous}{arguments}"));
                let id = current["id"].clone();
                let name = current["function"]["name"].clone();
                if new {
                    match self.protocol {
                    Protocol::Responses=>events.push(self.event("response.output_item.added",json!({"output_index":position,"item":{"id":format!("fc_{}",id.as_str().unwrap_or_default()),"type":"function_call","call_id":id,"name":name,"arguments":"","status":"in_progress"}}))),
                    Protocol::Anthropic=>events.push(self.event("content_block_start",json!({"index":position,"content_block":{"type":"tool_use","id":id,"name":name,"input":{}}}))),
                }
                }
                if !arguments.is_empty() {
                    match self.protocol {
                    Protocol::Responses=>events.push(self.event("response.function_call_arguments.delta",json!({"output_index":position,"item_id":format!("fc_{}",id.as_str().unwrap_or_default()),"delta":arguments}))),
                    Protocol::Anthropic=>events.push(self.event("content_block_delta",json!({"index":position,"delta":{"type":"input_json_delta","partial_json":arguments}}))),
                }
                }
            }
        }
        if matches!(self.protocol, Protocol::Responses)
            && !terminal
            && events.len() > initial_events
            && let Some(timings) = chunk.get("timings").filter(|value| !value.is_null())
            && let Some(last) = events.last_mut()
        {
            last.data["timings"] = timings.clone();
        }
        Ok(events)
    }
    fn done(&mut self) -> Result<Vec<AdaptedEvent>, String> {
        if self.finish.is_empty() || self.usage.is_null() {
            return Err("chat stream ended without a committed finish reason and usage".into());
        }
        let mut chat = json!({"id":self.id,"created":self.created,"model":self.model,"usage":self.usage,"choices":[{"finish_reason":self.finish,"stop_sequence":self.stop_sequence,"message":{"content":self.text,"reasoning_content":if self.reasoning.is_empty(){Value::Null}else{json!(self.reasoning)},"tool_calls":self.calls.values().collect::<Vec<_>>()}}]});
        if let Some(records) = &self.text_logprobs {
            chat["choices"][0]["logprobs"] = json!({"content":records});
        }
        if let Some(timings) = &self.final_timings {
            chat["timings"] = timings.clone();
        }
        let mut final_value =
            buffered(&chat, self.protocol, Some(&self.admission)).map_err(|err| err.message)?;
        let field = match self.protocol {
            Protocol::Responses => "output",
            Protocol::Anthropic => "content",
        };
        if let Some(items) = final_value[field].as_array_mut() {
            items.sort_by_key(|item| {
                let key = match item["type"].as_str() {
                    Some("message" | "text") => "text".to_string(),
                    Some("reasoning" | "thinking") => "reasoning".to_string(),
                    _ => {
                        let id = if matches!(self.protocol, Protocol::Responses) {
                            &item["call_id"]
                        } else {
                            &item["id"]
                        };
                        self.calls
                            .iter()
                            .find(|(_, call)| &call["id"] == id)
                            .map(|(index, _)| format!("tool:{index}"))
                            .unwrap_or_default()
                    }
                };
                self.positions
                    .iter()
                    .position(|position| position == &key)
                    .unwrap_or(usize::MAX)
            });
        }
        let mut events = Vec::new();
        match self.protocol {
            Protocol::Responses => {
                for (index, item) in final_value["output"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .enumerate()
                {
                    if item["type"] == "message" {
                        events.push(self.event("response.output_text.done",json!({"output_index":index,"item_id":item["id"],"content_index":0,"text":self.text,"logprobs":response_event_logprobs(self.text_logprobs.as_deref().unwrap_or(&[]))})));
                        events.push(self.event("response.content_part.done",json!({"output_index":index,"item_id":item["id"],"content_index":0,"part":item["content"][0]})));
                    } else if item["type"] == "reasoning" {
                        events.push(self.event("response.reasoning_summary_text.done",json!({"output_index":index,"item_id":item["id"],"summary_index":0,"text":self.reasoning})));
                        events.push(self.event("response.reasoning_summary_part.done",json!({"output_index":index,"item_id":item["id"],"summary_index":0,"part":item["summary"][0]})));
                    } else if item["type"] == "function_call" && item["status"] == "completed" {
                        events.push(self.event("response.function_call_arguments.done",json!({"output_index":index,"item_id":item["id"],"arguments":item["arguments"]})));
                    }
                    events.push(self.event(
                        "response.output_item.done",
                        json!({"output_index":index,"item":item}),
                    ));
                }
                let kind = if final_value["status"] == "incomplete" {
                    "response.incomplete"
                } else {
                    "response.completed"
                };
                let mut completed = json!({"response":final_value});
                if let Some(timings) = &self.final_timings {
                    completed["timings"] = timings.clone();
                }
                events.push(self.event(kind, completed));
            }
            Protocol::Anthropic => {
                if let Some(position) = self.open_block.take() {
                    events.push(self.event("content_block_stop", json!({"index":position})));
                }
                let mut delta = json!({"delta":{"stop_reason":final_value["stop_reason"],"stop_sequence":final_value["stop_sequence"]},"usage":final_value["usage"]});
                if let Some(timings) = final_value.get("timings") {
                    delta["timings"] = timings.clone();
                }
                events.push(self.event("message_delta", delta));
                events.push(self.event("message_stop", json!({})));
            }
        }
        Ok(events)
    }
}
struct AdaptedStreamFailure {
    status: StatusCode,
    kind: Option<String>,
    message: String,
}
impl From<String> for AdaptedStreamFailure {
    fn from(message: String) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            kind: None,
            message,
        }
    }
}
impl From<&str> for AdaptedStreamFailure {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

fn stream_response(
    response: Response,
    protocol: Protocol,
    ping: crate::SsePingInterval,
) -> Response {
    let admission = response
        .extensions()
        .get::<super::completions::FinalToolAdmission>()
        .cloned()
        .unwrap_or_default();
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(16);
    tokio::spawn(async move {
        let mut source = response.into_body().into_data_stream();
        let mut pending = Vec::new();
        let mut encoder = StreamEncoder::new(protocol, None);
        encoder.admission = admission;
        let mut completed = false;
        let outcome: Result<(), AdaptedStreamFailure> = async {
            loop {
                let next = tokio::select! {_ = tx.closed()=>return Ok(()),next=source.next()=>next};
                let Some(bytes) = next else { break };
                let bytes = bytes.map_err(|err| format!("chat stream body failed: {err}"))?;
                pending.extend_from_slice(&bytes);
                if pending.len() > 2 * 1024 * 1024 {
                    return Err("chat SSE event exceeded 2 MiB; reduce response size".into());
                }
                while let Some(end) = pending.windows(2).position(|pair| pair == b"\n\n") {
                    let frame = pending.drain(..end + 2).collect::<Vec<_>>();
                    let frame = std::str::from_utf8(&frame)
                        .map_err(|err| format!("invalid chat SSE UTF-8: {err}"))?;
                    let data = frame
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .collect::<Vec<_>>()
                        .join("\n");
                    if data.is_empty() {
                        continue;
                    }
                    let events = if data == "[DONE]" {
                        completed = true;
                        encoder.done()?
                    } else {
                        let value: Value = serde_json::from_str(&data)
                            .map_err(|err| format!("invalid chat SSE JSON: {err}"))?;
                        if !value["error"].is_null() {
                            let status=value["error"]["code"].as_u64().and_then(|code| u16::try_from(code).ok()).and_then(|code| StatusCode::from_u16(code).ok()).filter(|status| status.is_client_error() || status.is_server_error()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                            return Err(AdaptedStreamFailure {status,kind:value["error"]["type"].as_str().map(str::to_owned),message:value["error"]["message"].as_str().unwrap_or("chat generation failed; inspect the server log before retrying").to_string()});
                        }
                        encoder.chunk(value)?
                    };
                    for event in events {
                        if tx.send(Ok(event.into_event())).await.is_err() {
                            return Ok(());
                        }
                    }
                }
            }
            if !completed {
                return Err("chat stream ended before [DONE]; retry the request".into());
            }
            Ok(())
        }
        .await;
        if let Err(failure) = outcome {
            let kind = match protocol {
                Protocol::Anthropic => anthropic_error_kind(failure.status),
                Protocol::Responses => failure.kind.as_deref().unwrap_or("server_error"),
            };
            let mut error = json!({"type":kind,"message":failure.message});
            if matches!(protocol, Protocol::Responses) {
                error["code"] = json!(failure.status.as_u16());
            }
            let event = encoder.event("error", json!({"error":error}));
            let _ = tx.send(Ok(event.into_event())).await;
        }
    });
    ping.response(ReceiverStream::new(rx))
}

#[cfg(test)]
mod transport_tests {
    use super::*;

    #[test]
    fn responses_disabled_function_protocol_plain_text_needs_no_projection_receipt() {
        let protocol = crate::tool_protocol::ToolProtocol::from_declaration(
            &nxrt_metadata::ToolProtocolDeclaration {
                identity: "function-key-json".into(),
                version: "v1".into(),
            },
        )
        .unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"m","messages":[{"role":"user","content":"x"}]
        }))
        .unwrap();
        assert!(
            !responses_probability_projection_required(&request, false, Some(&protocol)).unwrap()
        );
        assert!(
            responses_probability_projection_required(&request, true, Some(&protocol)).unwrap()
        );
    }

    #[tokio::test]
    async fn responses_multiple_score_deltas_empty_piece_and_final_records_are_not_cumulative() {
        let mut encoder = StreamEncoder::new(Protocol::Responses, None);
        let mut events = Vec::new();
        let samples = [
            ("one", vec![111, 110, 101], -10.5),
            ("", vec![], -7.25),
            ("forty", vec![102, 111, 114, 116, 121], -4.5),
        ];
        for (token, bytes, score) in &samples {
            let records = serde_json::json!([{"token":token,"bytes":bytes,"logprob":score,"top_logprobs":[]}]);
            events.extend(
                encoder
                    .chunk(serde_json::json!({"id":"x","model":"m","choices":[{
                "delta":{"content":token},"logprobs":{"content":records}}]}))
                    .unwrap(),
            );
        }
        events.extend(
            encoder
                .chunk(
                    serde_json::json!({"choices":[{"delta":{},"finish_reason":"length"}],
            "usage":{"prompt_tokens":1,"completion_tokens":3,"total_tokens":4}}),
                )
                .unwrap(),
        );
        events.extend(encoder.done().unwrap());
        let text = wire(events).await;
        let values = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        let deltas = values
            .iter()
            .filter(|v| v["type"] == "response.output_text.delta")
            .collect::<Vec<_>>();
        assert_eq!(deltas.len(), samples.len());
        for (delta, (token, _, score)) in deltas.iter().zip(&samples) {
            assert_eq!(delta["delta"], *token);
            let records = delta["logprobs"].as_array().unwrap();
            assert_eq!(
                records.len(),
                1,
                "each delta carries only its actual sample"
            );
            assert_eq!(records[0]["token"], *token);
            assert_eq!(records[0]["logprob"].as_f64(), Some(*score));
        }
        let done = values
            .iter()
            .find(|v| v["type"] == "response.output_text.done")
            .unwrap();
        assert_eq!(done["text"], "oneforty");
        let terminal = values
            .iter()
            .find(|v| v["type"] == "response.incomplete")
            .unwrap();
        let full = terminal["response"]["output"][0]["content"][0]["logprobs"]
            .as_array()
            .unwrap();
        assert_eq!(full.len(), 3);
        assert_eq!(done["logprobs"].as_array().unwrap().len(), 3);
        for (record, (token, bytes, score)) in full.iter().zip(&samples) {
            assert_eq!(record["token"], *token);
            assert_eq!(record["bytes"], serde_json::json!(bytes));
            assert_eq!(record["logprob"].as_f64(), Some(*score));
        }
    }

    #[test]
    fn responses_probability_records_preserve_actual_scores_and_event_schema() {
        let full = json!([{ "token":"one", "bytes":[111,110,101], "logprob":-10.5,
            "top_logprobs":[{"token":"forty","bytes":[102,111,114,116,121],"logprob":-4.5}] }]);
        let records = response_full_logprobs(&full).unwrap().unwrap();
        assert_eq!(json!(records), full);
        let event = response_event_logprobs(&records);
        assert_eq!(
            json!(event),
            json!([{"token":"one","logprob":-10.5,
            "top_logprobs":[{"token":"forty","logprob":-4.5}]}])
        );
        let chat = json!({"id":"x","created":1,"model":"m","choices":[{
            "message":{"content":"one"},"finish_reason":"length","logprobs":{"content":full}}],
            "usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}});
        let result = buffered(&chat, Protocol::Responses, None).unwrap();
        assert_eq!(result["status"], "incomplete");
        assert_eq!(result["output"][0]["content"][0]["logprobs"], full);
        let mut malformed = full.clone();
        malformed[0]["logprob"] = Value::Null;
        assert!(response_full_logprobs(&malformed).is_err());
        assert!(response_full_logprobs(&Value::Null).unwrap().is_none());
    }

    #[test]
    fn responses_standard_logprob_include_and_top_count_map_without_extra_client_field() {
        for body in [
            json!({"input":"x","include":["message.output_text.logprobs"]}),
            json!({"input":"x","top_logprobs":0}),
            json!({"input":"x","top_logprobs":20}),
        ] {
            assert!(
                response_request(body.as_object().unwrap().clone(), None)
                    .unwrap()
                    .logprobs
            );
        }
        for include in [
            json!("message.output_text.logprobs"),
            json!([false]),
            json!(["reasoning.encrypted_content"]),
            json!(["file_search_call.results"]),
        ] {
            assert!(
                response_request(
                    json!({"input":"x","include":include})
                        .as_object()
                        .unwrap()
                        .clone(),
                    None
                )
                .is_err()
            );
        }
        assert!(
            response_request(
                json!({"input":"x","include":["message.output_text.logprobs"],"logprobs":false})
                    .as_object()
                    .unwrap()
                    .clone(),
                None
            )
            .is_err()
        );
    }

    #[test]
    fn responses_shared_execution_mapping_keeps_model_logprob_source_at_temperature_zero() {
        let request = response_request(
            json!({"input":"hello","max_output_tokens":1,
            "temperature":0,"include":["message.output_text.logprobs"],"top_logprobs":1,"logit_bias":{"4":1000}})
            .as_object()
            .unwrap()
            .clone(),
            None,
        )
        .unwrap();
        let tokenizer = Tokenizer::from_json_bytes(
            include_bytes!(
                "../../../../tests/fixtures/onnx_genai_workflows/hosted_token_policy/tokenizer.json"
            ),
            "shared Responses execution fixture",
        )
        .unwrap();
        let options =
            nxrt_serving::prompt::build_generate_options_with_tokenizer(&request, &tokenizer, 1)
                .unwrap();
        assert_eq!(options.logprob_source, nxrt_engine::LogprobSource::Model);
        assert_eq!(options.top_logprobs, Some(1));
        assert!(options.logit_bias.contains_key(&4));
        // This verifies the actual normalized request/shared execution leaf,
        // not currently missing Responses logprob wire serialization/include.
    }

    #[test]
    fn length_keeps_provisional_tool_items_incomplete_and_never_fabricates_anthropic_input() {
        for args in ["{\"v\":1}", "{\"v\":"] {
            let chat = json!({"id":"test","created":1,"model":"fixture","usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2},"choices":[{"finish_reason":"length","message":{"content":null,"tool_calls":[{"id":"real","type":"function","function":{"name":"lookup","arguments":args}}]}}]});
            let uncommitted = super::super::completions::FinalToolAdmission::default();
            let response = buffered(&chat, Protocol::Responses, Some(&uncommitted)).unwrap();
            assert_eq!(response["status"], "incomplete");
            assert_eq!(response["output"][0]["status"], "incomplete");
            let message = buffered(&chat, Protocol::Anthropic, None).unwrap();
            assert_eq!(message["stop_reason"], "max_tokens");
            if args.ends_with('}') {
                assert_eq!(message["content"][0]["input"], json!({"v":1}));
            } else {
                assert!(message["content"].as_array().unwrap().is_empty());
            }
            for protocol in [Protocol::Responses, Protocol::Anthropic] {
                let mut encoder = StreamEncoder::new(protocol, None);
                encoder.chunk(json!({"id":"test","created":1,"model":"fixture","nxrt_prompt_tokens":1,"choices":[{"delta":{"tool_calls":[{"index":0,"id":"real","type":"function","function":{"name":"lookup","arguments":args}}]}}]})).unwrap();
                encoder.chunk(json!({"id":"test","choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}})).unwrap();
                let events = encoder.done().unwrap();
                assert!(
                    !events
                        .iter()
                        .any(|event| event.data["type"] == "response.function_call_arguments.done")
                );
                match protocol {
                    Protocol::Responses => assert!(
                        events
                            .iter()
                            .any(|event| event.data["type"] == "response.incomplete")
                    ),
                    Protocol::Anthropic => assert!(
                        events
                            .iter()
                            .any(|event| event.data["type"] == "message_delta"
                                && event.data["delta"]["stop_reason"] == "max_tokens")
                    ),
                }
            }
        }
    }
    #[test]
    fn anthropic_disable_parallel_maps_one_canonical_count_policy_and_rejects_conflict() {
        for disabled in [true, false] {
            let request=anthropic_request(json!({"messages":[{"role":"user","content":"x"}],"max_tokens":4,"tool_choice":{"type":"auto","disable_parallel_tool_use":disabled}}).as_object().unwrap().clone(),None).unwrap();
            assert_eq!(request.parallel_tool_calls, Some(!disabled));
        }
        for body in [
            json!({"messages":[{"role":"user","content":"x"}],"max_tokens":4,"tool_choice":{"type":"auto","disable_parallel_tool_use":"true"}}),
            json!({"messages":[{"role":"user","content":"x"}],"max_tokens":4,"parallel_tool_calls":true,"tool_choice":{"type":"auto","disable_parallel_tool_use":true}}),
        ] {
            assert!(anthropic_request(body.as_object().unwrap().clone(), None).is_err());
        }
    }

    #[test]
    fn responses_parallel_call_flag_is_typed_and_preserved_for_canonical_policy() {
        for value in [
            serde_json::json!(false),
            serde_json::json!(true),
            serde_json::Value::Null,
        ] {
            let request = response_request(
                serde_json::json!({"input":"hello","parallel_tool_calls":value})
                    .as_object()
                    .unwrap()
                    .clone(),
                None,
            )
            .unwrap();
            assert_eq!(request.parallel_tool_calls, value.as_bool());
        }
        assert!(
            response_request(
                serde_json::json!({"input":"hello","parallel_tool_calls":"false"})
                    .as_object()
                    .unwrap()
                    .clone(),
                None
            )
            .is_err()
        );
    }

    #[test]
    fn startup_schema_flows_through_protocol_translation_and_text_overrides_it() {
        let default = crate::OutputConstraintDefault::json_schema(r#"{"const":"world"}"#).unwrap();
        let response = response_request(
            json!({"input":"hello"}).as_object().unwrap().clone(),
            Some(&default),
        )
        .unwrap();
        assert_eq!(
            response.response_schema().unwrap().resolved_value(),
            json!({"const":"world"})
        );
        let response = response_request(
            json!({"input":"hello","text":{"format":{"type":"text"}}})
                .as_object()
                .unwrap()
                .clone(),
            Some(&default),
        )
        .unwrap();
        assert!(response.response_schema().is_none());
        let request = anthropic_request(
            json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":8})
                .as_object()
                .unwrap()
                .clone(),
            Some(&default),
        )
        .unwrap();
        assert_eq!(
            request.response_schema().unwrap().resolved_value(),
            json!({"const":"world"})
        );
    }

    #[test]
    fn protocols_lower_history_and_reject_unsupported_state() {
        let request = response_request(json!({"input":[{"type":"function_call","call_id":"call1","name":"weather","arguments":"{}"},{"type":"function_call_output","call_id":"call1","output":"sunny"}],"instructions":"help","max_output_tokens":12}).as_object().unwrap().clone(), None).unwrap();
        assert_eq!(request.messages.len(), 3);
        assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("call1"));
        assert!(
            response_request(
                json!({"input":"hi","previous_response_id":"old"})
                    .as_object()
                    .unwrap()
                    .clone(),
                None
            )
            .is_err()
        );
        let request = anthropic_request(json!({"messages":[{"role":"user","content":"hi"}],"max_tokens":12,"system":[{"type":"text","text":"help"}]}).as_object().unwrap().clone(), None).unwrap();
        assert_eq!(request.messages.len(), 2);
        assert!(anthropic_request(json!({"messages":[],"max_tokens":12,"thinking":{"type":"enabled","budget_tokens":-2}}).as_object().unwrap().clone(), None).is_err());
    }

    #[test]
    fn anthropic_tool_references_keep_typed_order_and_original_result_id() {
        let request = anthropic_request(json!({"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"model_call","content":[{"type":"text","text":"before"},{"type":"tool_reference","tool_name":"lookup"},{"type":"image","source":{"type":"url","url":"data:image/png;base64,YQ=="}},{"type":"text","text":"after"}]}]}],"max_tokens":8}).as_object().unwrap().clone(), None).unwrap();
        assert_eq!(
            request.messages[0].tool_call_id.as_deref(),
            Some("model_call")
        );
        assert_eq!(
            serde_json::to_value(&request.messages[0].content).unwrap(),
            json!([
                {"type":"text","text":"before"},{"type":"tool_reference","name":"lookup"},{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},{"type":"text","text":"after"}
            ])
        );
        assert!(request.has_tool_references());
        assert!(
            request.messages[0]
                .content
                .as_ref()
                .unwrap()
                .render(Some("<image>"))
                .unwrap_err()
                .to_string()
                .contains("tool_reference")
        );
        assert_eq!(
            serde_json::to_value(
                request.messages[0]
                    .content
                    .as_ref()
                    .unwrap()
                    .template_content(Some("<image>"))
                    .unwrap()
            )
            .unwrap(),
            json!([
                {"type":"text","text":"before"},{"type":"tool_reference","name":"lookup"},{"type":"media_marker","text":"<image>"},{"type":"text","text":"after"}
            ])
        );
        assert!(
            anthropic_tool_content(Some(&json!([{"type":"tool_reference"}])))
                .unwrap_err()
                .message
                .contains("tool_name")
        );
    }

    #[test]
    fn deferred_tool_flags_survive_responses_and_anthropic_normalization() {
        for deferred in [false, true] {
            let responses = response_request(json!({"input":"hello","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"},"defer_loading":deferred}]}).as_object().unwrap().clone(), None).unwrap();
            let messages = anthropic_request(json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":8,"tools":[{"name":"lookup","input_schema":{"type":"object"},"defer_loading":deferred}]}).as_object().unwrap().clone(), None).unwrap();
            for request in [responses, messages] {
                let tools = request.tools.unwrap();
                assert_eq!(tools.len(), 1);
                assert_eq!(tools[0].function.defer_loading, deferred);
                assert_eq!(tools[0].function.name, "lookup");
            }
        }
        let bad = json!({"messages":[],"max_tokens":8,"tools":[{"name":"lookup","input_schema":{},"defer_loading":"true"}]});
        assert!(
            anthropic_request(bad.as_object().unwrap().clone(), None)
                .unwrap_err()
                .message
                .contains("defer_loading")
        );
        let bad = json!({"input":"hello","tools":[{"type":"function","name":"lookup","defer_loading":null}]});
        assert!(
            response_request(bad.as_object().unwrap().clone(), None)
                .unwrap_err()
                .message
                .contains("defer_loading")
        );
    }

    #[test]
    fn responses_tool_outputs_preserve_typed_content_and_reject_noninput_blocks() {
        let output = json!([
            {"type":"input_text","text":"first"},
            {"type":"input_image","image_url":"data:image/png;base64,YQ=="},
            {"type":"input_text","text":"last"}
        ]);
        let request = response_request(json!({"input":[{"type":"function_call_output","call_id":"model_call","output":output}]}).as_object().unwrap().clone(), None).unwrap();
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].role, "tool");
        assert_eq!(
            request.messages[0].tool_call_id.as_deref(),
            Some("model_call")
        );
        assert_eq!(
            serde_json::to_value(&request.messages[0].content).unwrap(),
            json!([
                {"type":"text","text":"first"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}},
                {"type":"text","text":"last"}
            ])
        );
        assert_eq!(request.image_urls(), ["data:image/png;base64,YQ=="]);
        for kind in ["output_text", "input_audio", "unknown"] {
            let error = response_content(&json!([{"type":kind}]), ResponsesContent::ToolOutput)
                .unwrap_err();
            assert!(
                error.message.contains("function_call_output.output"),
                "{}",
                error.message
            );
            assert!(error.message.contains("input_text or input_image"));
        }
        let error = response_content(&json!(3), ResponsesContent::ToolOutput).unwrap_err();
        assert!(error.message.contains("function_call_output.output"));
        assert!(
            response_content(
                &json!([{"type":"input_image"}]),
                ResponsesContent::ToolOutput
            )
            .unwrap_err()
            .message
            .contains("image_url")
        );
    }

    #[test]
    fn anthropic_tool_results_preserve_images_message_order_and_error_text() {
        let request = anthropic_request(json!({"max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"a","is_error":true,"content":[{"type":"text","text":"not "},{"type":"text","text":"found"}]},
            {"type":"text","text":"context before results"},
            {"type":"tool_result","tool_use_id":"b","content":[{"type":"text","text":"file"},{"type":"image","source":{"type":"base64","data":"YQ=="}},{"type":"image","source":{"type":"url","url":"https://example.invalid/image.png"}}]},
            {"type":"tool_result","tool_use_id":"c","content":null}
        ]}]}).as_object().unwrap().clone(), None).unwrap();
        assert_eq!(request.messages.len(), 4);
        assert_eq!(
            request
                .messages
                .iter()
                .map(|message| message.role.as_str())
                .collect::<Vec<_>>(),
            ["user", "tool", "tool", "tool"]
        );
        assert_eq!(
            serde_json::to_value(&request.messages[0].content).unwrap(),
            json!([{"type":"text","text":"context before results"}])
        );
        assert_eq!(
            serde_json::to_value(&request.messages[1].content).unwrap(),
            "not found"
        );
        assert_eq!(request.messages[1].tool_call_id.as_deref(), Some("a"));
        assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("b"));
        assert_eq!(
            serde_json::to_value(&request.messages[2].content).unwrap(),
            json!([
                {"type":"text","text":"file"},
                {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,YQ=="}},
                {"type":"image_url","image_url":{"url":"https://example.invalid/image.png"}}
            ])
        );
        assert_eq!(
            serde_json::to_value(&request.messages[3].content).unwrap(),
            ""
        );
        assert_eq!(request.image_urls().len(), 2);
        assert!(
            anthropic_tool_content(Some(&json!([{"type":"image","source":{"type":"other"}}])))
                .unwrap_err()
                .message
                .contains("image.source.type")
        );
        assert!(
            anthropic_tool_content(Some(&json!([{"type":"unknown"}])))
                .unwrap_err()
                .message
                .contains("tool_result.content")
        );
    }

    async fn wire(events: Vec<AdaptedEvent>) -> String {
        let response = Sse::new(tokio_stream::iter(
            events
                .into_iter()
                .map(|event| Ok::<_, Infallible>(event.into_event())),
        ))
        .into_response();
        String::from_utf8(
            to_bytes(response.into_body(), 1024 * 1024)
                .await
                .unwrap()
                .to_vec(),
        )
        .unwrap()
    }

    #[test]
    fn anthropic_buffered_timings_preserve_real_source_fields_and_unset_absence() {
        let actual = json!({"prompt_n":7,"predicted_n":4,"prompt_ms":12.25,"draft_n":9,"draft_n_accepted":8,"source_extension":17});
        for timings in [None, Some(Value::Null), Some(actual.clone())] {
            let mut chat = json!({"id":"x","model":"fixture","choices":[{"message":{"content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":4,"total_tokens":11}});
            if let Some(value) = &timings {
                chat["timings"] = value.clone();
            }
            let response = buffered(&chat, Protocol::Anthropic, None).unwrap();
            assert_eq!(
                response.get("timings"),
                timings.as_ref().filter(|value| !value.is_null())
            );
            assert_eq!(response["content"][0]["text"], "hello");
            assert_eq!(response["usage"]["output_tokens"], 4);
            assert!(
                buffered(&chat, Protocol::Responses, None)
                    .unwrap()
                    .get("timings")
                    .is_none()
            );
        }
    }

    #[tokio::test]
    async fn anthropic_sse_timings_use_only_committed_final_sample_and_never_message_stop() {
        let actual = json!({"prompt_n":7,"predicted_n":4,"prompt_ms":12.25,"draft_n":9,"draft_n_accepted":8});
        for timings in [None, Some(Value::Null), Some(actual.clone())] {
            let mut encoder = StreamEncoder::new(Protocol::Anthropic, Some(7));
            let mut events = encoder.chunk(json!({"id":"x","model":"fixture","created":1,"choices":[{"delta":{"content":"hello"}}],"timings":{"predicted_n":1,"prompt_ms":999}})).unwrap();
            let mut terminal = json!({"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":7,"completion_tokens":4,"total_tokens":11}});
            if let Some(value) = &timings {
                terminal["timings"] = value.clone();
            }
            events.extend(encoder.chunk(terminal).unwrap());
            events.extend(encoder.done().unwrap());
            let text = wire(events).await;
            let values = text
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|line| serde_json::from_str::<Value>(line).unwrap())
                .collect::<Vec<_>>();
            let deltas = values
                .iter()
                .filter(|value| value["type"] == "message_delta")
                .collect::<Vec<_>>();
            assert_eq!(deltas.len(), 1);
            assert_eq!(
                deltas[0].get("timings"),
                timings.as_ref().filter(|value| !value.is_null())
            );
            assert_eq!(deltas[0]["delta"]["stop_reason"], "max_tokens");
            assert_eq!(deltas[0]["usage"]["output_tokens"], 4);
            assert_eq!(values.last(), Some(&json!({"type":"message_stop"})));
            assert!(
                values
                    .iter()
                    .filter(|value| value["type"] != "message_delta")
                    .all(|value| value.get("timings").is_none())
            );
        }
    }

    #[test]
    fn responses_sse_timings_belong_to_last_actual_partial_and_completed_event_data() {
        let partial = json!({"predicted_n":2,"source":"actual-partial"});
        let committed = json!({"predicted_n":3,"source":"actual-final"});
        for partial in [None, Some(Value::Null), Some(partial)] {
            for committed in [None, Some(Value::Null), Some(committed.clone())] {
                let mut encoder = StreamEncoder::new(Protocol::Responses, None);
                encoder
                    .chunk(json!({"id":"x","model":"m","choices":[{"delta":{"role":"assistant"}}]}))
                    .unwrap();
                assert!(
                    encoder
                        .chunk(json!({"choices":[],"timings":{"predicted_n":99}}))
                        .unwrap()
                        .is_empty()
                );
                let mut chunk = json!({"choices":[{"delta":{"reasoning_content":"think","content":"hello","tool_calls":[{"index":0,"id":"c","function":{"name":"lookup","arguments":"{}"}}]}}]});
                if let Some(value) = &partial {
                    chunk["timings"] = value.clone();
                }
                let events = encoder.chunk(chunk).unwrap();
                assert_eq!(
                    events.last().unwrap().kind,
                    "response.function_call_arguments.delta"
                );
                assert!(
                    events[..events.len() - 1]
                        .iter()
                        .all(|event| event.data.get("timings").is_none())
                );
                assert_eq!(
                    events.last().unwrap().data.get("timings"),
                    partial.as_ref().filter(|value| !value.is_null())
                );
                let mut final_chunk = json!({"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}});
                if let Some(value) = &committed {
                    final_chunk["timings"] = value.clone();
                }
                assert!(encoder.chunk(final_chunk).unwrap().is_empty());
                let finished = encoder.done().unwrap();
                let final_event = finished.last().unwrap();
                assert_eq!(final_event.kind, "response.completed");
                assert_eq!(
                    final_event.data.get("timings"),
                    committed.as_ref().filter(|value| !value.is_null())
                );
                assert!(final_event.data["response"].get("timings").is_none());
                assert!(
                    finished[..finished.len() - 1]
                        .iter()
                        .all(|event| event.data.get("timings").is_none())
                );
            }
        }
    }

    #[tokio::test]
    async fn streaming_indices_usage_and_stop_sequence_survive_conversion() {
        for protocol in [Protocol::Responses, Protocol::Anthropic] {
            let mut encoder = StreamEncoder::new(protocol, Some(19));
            let mut events = encoder.chunk(json!({"id":"x","model":"fixture","created":1,"choices":[{"delta":{"reasoning_content":"think"}}]})).unwrap();
            events.extend(
                encoder
                    .chunk(json!({"choices":[{"delta":{"content":"hello"}}]}))
                    .unwrap(),
            );
            events.extend(encoder.chunk(json!({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c","function":{"name":"weather","arguments":"{}"}}]}}]})).unwrap());
            events.extend(encoder.chunk(json!({"choices":[{"delta":{},"finish_reason":"stop","stop_sequence":"END"}],"usage":{"prompt_tokens":19,"completion_tokens":7,"total_tokens":26}})).unwrap());
            assert_eq!(encoder.positions, vec!["reasoning", "text", "tool:0"]);
            events.extend(encoder.done().unwrap());
            let result = wire(events).await;
            assert!(result.contains("\"input_tokens\":19"));
            match protocol {
                Protocol::Responses => {
                    assert!(result.contains("response.reasoning_summary_text.delta"));
                    assert!(result.contains("\"output_index\":2"));
                    assert!(result.contains("response.completed"));
                }
                Protocol::Anthropic => {
                    assert!(result.contains("\"index\":2"));
                    assert!(result.contains("\"stop_reason\":\"tool_use\""));
                    assert!(result.contains("\"stop_sequence\":\"END\""));
                    assert!(result.contains("message_stop"));
                }
            }
        }
    }

    #[test]
    fn responses_rejoins_reasoning_and_parallel_calls_into_one_assistant_turn() {
        let body = json!({"input":[
            {"type":"reasoning","summary":[{"type":"summary_text","text":"checking"}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"I will check"}]},
            {"type":"function_call","call_id":"a","name":"weather","arguments":"{}"},
            {"type":"function_call","call_id":"b","name":"time","arguments":"{}"},
            {"type":"function_call_output","call_id":"b","output":"noon"},
            {"type":"function_call_output","call_id":"a","output":"sunny"}
        ]});
        let request = response_request(body.as_object().unwrap().clone(), None).unwrap();
        assert_eq!(request.messages.len(), 3);
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("checking")
        );
        assert_eq!(request.messages[0].tool_calls.as_ref().unwrap().len(), 2);
        assert_eq!(request.messages[1].tool_call_id.as_deref(), Some("b"));
    }

    #[tokio::test]
    async fn messages_error_conversion_preserves_retry_headers_and_valid_content_length() {
        let response = (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, "3")],
            Json(json!({"error":{"message":"queue is full","type":"resource_limit_error"}})),
        )
            .into_response();
        let response = anthropic_error_response(response).await;
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[header::RETRY_AFTER], "3");
        let body = to_bytes(response.into_body(), 4096).await.unwrap();
        let value: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["error"]["type"], "rate_limit_error");
        assert_eq!(value["error"]["message"], "queue is full");
        let mut encoder = StreamEncoder::new(Protocol::Anthropic, Some(1));
        let event=encoder.event("error",json!({"error":{"type":anthropic_error_kind(StatusCode::INTERNAL_SERVER_ERROR),"message":"failed"}}));
        let event = wire(vec![event]).await;
        assert!(event.contains("\"type\":\"api_error\""));
    }

    #[tokio::test]
    async fn adapted_stream_errors_preserve_source_status_and_protocol_kind() {
        for protocol in [Protocol::Responses, Protocol::Anthropic] {
            let source = Response::new(Body::from(
                "event: error\ndata: {\"error\":{\"code\":429,\"type\":\"resource_limit_error\",\"message\":\"capacity exhausted\"}}\n\n",
            ));
            let response = stream_response(source, protocol, crate::SsePingInterval::default());
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            let text = std::str::from_utf8(&bytes).unwrap();
            let value: Value = serde_json::from_str(
                text.lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(value["type"], "error");
            assert_eq!(value["error"]["message"], "capacity exhausted");
            match protocol {
                Protocol::Responses => {
                    assert_eq!(value["error"]["type"], "resource_limit_error");
                    assert_eq!(value["error"]["code"], 429);
                }
                Protocol::Anthropic => {
                    assert_eq!(value["error"]["type"], "rate_limit_error");
                    assert!(value["error"].get("code").is_none());
                }
            }
            assert!(!text.contains("response.completed"));
        }
    }

    #[test]
    fn incomplete_upstream_stream_is_never_reported_as_success() {
        let mut encoder = StreamEncoder::new(Protocol::Responses, None);
        encoder.chunk(json!({"id":"x","model":"fixture","created":1,"choices":[{"delta":{"content":"partial"}}]})).unwrap();
        assert!(
            encoder
                .done()
                .unwrap_err()
                .contains("finish reason and usage")
        );
    }
}

#[cfg(test)]
mod reasoning_budget_tests {
    use super::*;
    #[test]
    fn reasoning_budget_anthropic_enabled_preserves_budget_and_upstream_default() {
        for (thinking, expected) in [
            (json!({"type":"enabled","budget_tokens":0}), 0),
            (json!({"type":"enabled"}), 10000),
            (json!({"type":"enabled","budget_tokens":null}), 10000),
        ] {
            let body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":12000,"thinking":thinking});
            let request = anthropic_request(body.as_object().unwrap().clone(), None).unwrap();
            assert_eq!(request.extensions["thinking_budget_tokens"], expected);
        }
        let body = json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":12,"thinking":{"type":"enabled","budget_tokens":-2}});
        let error = anthropic_request(body.as_object().unwrap().clone(), None).unwrap_err();
        assert!(error.message.contains("thinking.budget_tokens"));
    }
}
