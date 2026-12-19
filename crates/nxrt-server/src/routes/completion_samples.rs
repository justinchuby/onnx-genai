//! HTTP sample orchestration. Every branch uses the existing single-generation
//! transaction, decoder and driver owner. One live branch bounds concurrency even
//! when a model has only one physical owner; count is an input-item guardrail.
use super::*;
use axum::body::to_bytes;
use serde_json::{Map, Value, json};
use std::num::NonZeroUsize;
use tokio_stream::StreamExt;

#[derive(Clone, Copy)]
pub(super) enum Endpoint {
    Chat,
    Completion,
    Native,
    Infill,
}
impl Endpoint {
    fn native(self) -> bool {
        matches!(self, Self::Native | Self::Infill)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompletionCount(NonZeroUsize);
impl CompletionCount {
    fn select(body: &Map<String, Value>) -> Result<Self, ApiError> {
        // Canonical non-null wins, including when a shadowed alias is invalid.
        let selected = ["n_cmpl", "n"].into_iter().find_map(|key| {
            body.get(key)
                .filter(|value| !value.is_null())
                .map(|v| (key, v))
        });
        let Some((key, value)) = selected else {
            return Ok(Self(NonZeroUsize::MIN));
        };
        let count = value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| {
                ApiError::invalid_request(format!(
                    "{key} must be a positive integer sample count; use 1 for one completion"
                ))
            })?;
        Ok(Self(count))
    }
    fn get(self) -> usize {
        self.0.get()
    }
}

pub(super) fn reject_multiple(body: &Map<String, Value>) -> Result<(), ApiError> {
    if CompletionCount::select(body)?.get() > 1 {
        return Err(ApiError::invalid_request(
            "n_cmpl/n greater than 1 requires a completions endpoint with indexed choices; Responses and Messages accept one completion per request",
        ));
    }
    Ok(())
}

fn sample_seed(seed: u64, ordinal: usize) -> u64 {
    if let Ok(seed) = u32::try_from(seed) {
        u64::from(seed.wrapping_add(ordinal as u32))
    } else {
        seed.wrapping_add(ordinal as u64)
    }
}

struct SampleBranches {
    body: Map<String, Value>,
    prompts: Vec<Option<Value>>,
    count: CompletionCount,
    next: usize,
    total: usize,
}
impl Iterator for SampleBranches {
    type Item = (usize, Map<String, Value>);
    fn next(&mut self) -> Option<Self::Item> {
        if self.next >= self.total {
            return None;
        }
        let index = self.next;
        self.next += 1;
        let ordinal = index % self.count.get();
        let mut body = self.body.clone();
        if let Some(prompt) = &self.prompts[index / self.count.get()] {
            body.insert("prompt".into(), prompt.clone());
        }
        if let Some(seed) = self.body.get("seed").and_then(Value::as_u64) {
            body.insert("seed".into(), json!(sample_seed(seed, ordinal)));
        }
        if ordinal != 0 {
            body.remove("id_slot");
        }
        Some((index, body))
    }
}

pub(super) async fn serve(
    state: AppState,
    headers: HeaderMap,
    mut body: Map<String, Value>,
    endpoint: Endpoint,
) -> Result<Response, ApiError> {
    let count = CompletionCount::select(&body)?;
    body.remove("n");
    body.remove("n_cmpl");
    if state.runtime.config.speculative_aliases {
        let exact_model_registered = body
            .get("model")
            .and_then(Value::as_str)
            .is_some_and(|id| state.registry.lookup_loaded(id).ok().flatten().is_some());
        if !exact_model_registered {
            super::speculative::rewrite_model_speculative_alias(&mut body);
        }
    }
    if count.get() == 1 {
        let handle = super::completions::resolve_body_model(&state, &body).await?;
        let _model_lease = handle.acquire_lease();
        return single(state, headers, body, handle, endpoint).await;
    }
    if headers.contains_key(SESSION_ID_HEADER)
        || headers.contains_key("x-conversation-id")
        || body.get("conv_id").is_some_and(|v| !v.is_null())
        || body
            .get("reasoning_control")
            .is_some_and(|v| v != &Value::Bool(false) && !v.is_null())
    {
        return Err(ApiError::invalid_request(
            "n_cmpl/n greater than 1 has independent histories and producer IDs; remove X-Session-Id, X-Conversation-Id, conv_id and reasoning_control, or use n=1",
        ));
    }
    // Preserve full final/index information privately until orchestration has
    // consumed it. Apply the existing native projection only at the wire edge.
    let projection = Arc::new(super::native::ResponseFields(if endpoint.native() {
        match body.remove("response_fields") {
            None => Vec::new(),
            Some(value) => serde_json::from_value(value).map_err(|error| ApiError::invalid_request(format!("response_fields must be an array of string paths; use [] to return every field: {error}")))?,
        }
    } else {
        Vec::new()
    }));
    let limit = state.runtime.config.max_completion_prompts.get();
    if count.get() > limit {
        return Err(ApiError::invalid_request(format!(
            "n_cmpl/n={} exceeds max_completion_prompts={limit} sample-item limit; reduce n or raise that coarse limit",
            count.get()
        )));
    }
    let prompts = if matches!(endpoint, Endpoint::Completion | Endpoint::Native) {
        let prompt = body.remove("prompt").ok_or_else(|| {
            ApiError::invalid_request(
                "prompt is required for completions; send text, token IDs or a prompt batch",
            )
        })?;
        let super::prompt::PromptBatch { first, rest } =
            super::prompt::PromptBatch::parse(prompt, state.runtime.config.max_completion_prompts)?;
        std::iter::once(first)
            .chain(rest)
            .map(Some)
            .collect::<Vec<_>>()
    } else {
        vec![None]
    };
    let total = prompts.len().checked_mul(count.get()).filter(|n| *n <= limit)
        .ok_or_else(|| ApiError::invalid_request(format!(
            "prompt_count times n_cmpl/n exceeds max_completion_prompts={limit} completion-output item limit; reduce prompts or n"
        )))?;
    let ping = body
        .get("sse_ping_interval")
        .map(crate::SsePingInterval::parse)
        .transpose()?
        .flatten()
        .unwrap_or(state.config.sse_ping_interval);
    // Independent count/expansion/header/projection/ping admission above must
    // finish before resolving a possibly unloaded model into an actual owner.
    let handle = super::completions::resolve_body_model(&state, &body).await?;
    let _model_lease = handle.acquire_lease();
    #[cfg(feature = "native-backend")]
    if matches!(endpoint, Endpoint::Chat)
        && handle
            .prepared_model
            .as_ref()
            .is_some_and(|model| model.has_windowed_image_worker())
        && let Some(messages) = body.get("messages")
    {
        let messages: Vec<ChatMessage> =
            serde_path_to_error::deserialize(messages).map_err(|error| {
                ApiError::invalid_request(format!(
                    "invalid chat messages: {error}; check message roles and content parts"
                ))
            })?;
        if messages
            .iter()
            .filter_map(|message| message.content.as_ref())
            .flat_map(ChatMessageContent::image_urls)
            .next()
            .is_some()
        {
            return Err(ApiError::invalid_request(
                "windowed CPU image chat supports one completion per request; set n or n_cmpl to 1",
            ));
        }
    }
    // Resolve mutable adapter defaults once. Explicit caller values still pass
    // through the original selection validator in each actual transaction.
    if !body.contains_key("lora")
        && let Some(adapters) = &handle.engine.adapters
    {
        body.insert(
            "lora".into(),
            serde_json::to_value(adapters.list().map_err(crate::lora::api_error)?)
                .map_err(|e| ApiError::internal(format!("snapshot sample LoRA defaults: {e}")))?,
        );
    }
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    // Keep the bounded original request once; materialize only the branch
    // currently entering its actual transaction, never n full chat/media bodies.
    let mut branches = SampleBranches {
        body,
        prompts,
        count,
        next: 0,
        total,
    };
    let (index, first) = branches
        .next()
        .ok_or_else(|| ApiError::internal("sample plan is empty; retry the request"))?;
    // The first actual driver admission happens before HTTP headers are sent.
    let first = single(
        state.clone(),
        headers.clone(),
        first,
        handle.clone(),
        endpoint,
    )
    .await?;
    if !stream {
        return buffered(
            state,
            headers,
            handle,
            SampleRender {
                endpoint,
                count,
                projection,
            },
            first,
            branches,
        )
        .await;
    }
    let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(16);
    tokio::spawn(async move {
        let mut response = first;
        let mut index = index;
        let mut response_identity = None;
        loop {
            if !forward(
                response,
                index,
                endpoint,
                &tx,
                &mut response_identity,
                &projection,
            )
            .await
            {
                return;
            }
            let Some((next_index, body)) = branches.next() else {
                break;
            };
            let next = tokio::select! {
                biased;
                _ = tx.closed() => return,
                next = single(state.clone(), headers.clone(), body, handle.clone(), endpoint) => next,
            };
            match next {
                Ok(next) => {
                    response = next;
                    index = next_index;
                }
                Err(error) => {
                    send_api_error(&tx, error, next_index).await;
                    return;
                }
            }
        }
        if !endpoint.native() {
            let _ = tx.send(Ok(Event::default().data("[DONE]"))).await;
        }
    });
    Ok(ping.response(ReceiverStream::new(rx)))
}

async fn single(
    state: AppState,
    headers: HeaderMap,
    body: Map<String, Value>,
    handle: Arc<ModelHandle>,
    endpoint: Endpoint,
) -> Result<Response, ApiError> {
    match endpoint {
        Endpoint::Chat => {
            super::completions::chat_completions_single(state, headers, body, handle).await
        }
        Endpoint::Completion => {
            super::completions::completions_single(state, headers, body, handle).await
        }
        Endpoint::Native => super::native::completions_single(state, body, handle).await,
        Endpoint::Infill => super::native::infill_single(state, body, handle).await,
    }
}

fn reindex(value: &mut Value, index: usize, endpoint: Endpoint) {
    if endpoint.native() {
        value["index"] = json!(index);
    } else if let Some(choices) = value.get_mut("choices").and_then(Value::as_array_mut) {
        for choice in choices {
            choice["index"] = json!(index);
        }
    }
}

fn index_publications(value: &mut Value, index: usize) {
    if let Some(outputs) = value
        .get_mut("workflow_outputs")
        .and_then(Value::as_array_mut)
    {
        for output in outputs {
            *output = json!({"prompt_index": index, "publication": output.take()});
        }
    }
}

fn add_usage(total: &mut Value, next: &Value, add_prompt: bool) -> Result<(), ApiError> {
    let mut add = |key: &str, enabled: bool| -> Result<(), ApiError> {
        let current = total[key].as_u64().ok_or_else(|| {
            ApiError::internal(format!("sample usage.{key} is missing; retry the request"))
        })?;
        let n = next[key].as_u64().ok_or_else(|| {
            ApiError::internal(format!("sample usage.{key} is missing; retry the request"))
        })?;
        total[key] = json!(
            current
                .checked_add(if enabled { n } else { 0 })
                .ok_or_else(|| ApiError::internal("sample usage overflows; reduce sample count"))?
        );
        Ok(())
    };
    add("prompt_tokens", add_prompt)?;
    add("completion_tokens", true)?;
    let sum = total["prompt_tokens"]
        .as_u64()
        .and_then(|p| {
            total["completion_tokens"]
                .as_u64()
                .and_then(|c| p.checked_add(c))
        })
        .ok_or_else(|| ApiError::internal("sample total_tokens overflows; reduce sample count"))?;
    total["total_tokens"] = json!(sum);
    Ok(())
}

struct SampleRender {
    endpoint: Endpoint,
    count: CompletionCount,
    projection: Arc<super::native::ResponseFields>,
}

async fn buffered(
    state: AppState,
    headers: HeaderMap,
    handle: Arc<ModelHandle>,
    render: SampleRender,
    first: Response,
    branches: impl Iterator<Item = (usize, Map<String, Value>)>,
) -> Result<Response, ApiError> {
    let SampleRender {
        endpoint,
        count,
        projection,
    } = render;
    let mut response = read_json(first).await?;
    reindex(&mut response, 0, endpoint);
    index_publications(&mut response, 0);
    let mut native = Vec::new();
    if endpoint.native() {
        native.push(projection.project(response.take()));
    }
    for (index, body) in branches {
        let mut next = read_json(
            single(
                state.clone(),
                headers.clone(),
                body,
                handle.clone(),
                endpoint,
            )
            .await?,
        )
        .await?;
        reindex(&mut next, index, endpoint);
        index_publications(&mut next, index);
        if endpoint.native() {
            native.push(projection.project(next));
        } else {
            add_usage(
                &mut response["usage"],
                &next["usage"],
                index % count.get() == 0,
            )?;
            let choices = next
                .get_mut("choices")
                .and_then(Value::as_array_mut)
                .ok_or_else(|| {
                    ApiError::internal("sample response has no choices array; retry the request")
                })?;
            response["choices"]
                .as_array_mut()
                .ok_or_else(|| {
                    ApiError::internal("sample response has no choices array; retry the request")
                })?
                .append(choices);
            if let Some(outputs) = next
                .get_mut("workflow_outputs")
                .and_then(Value::as_array_mut)
            {
                response
                    .as_object_mut()
                    .ok_or_else(|| {
                        ApiError::internal("sample response must be an object; retry the request")
                    })?
                    .entry("workflow_outputs")
                    .or_insert_with(|| json!([]))
                    .as_array_mut()
                    .ok_or_else(|| {
                        ApiError::internal(
                            "sample workflow_outputs must be an array; retry the request",
                        )
                    })?
                    .append(outputs);
            }
        }
    }
    Ok(Json(if endpoint.native() {
        json!(native)
    } else {
        response
    })
    .into_response())
}

async fn read_json(response: Response) -> Result<Value, ApiError> {
    // Only n>1 traverses this extra wire merge. Existing output/context admission
    // remains authoritative; cap one serialized branch to bound malformed output.
    let bytes = to_bytes(response.into_body(), 64 * 1024 * 1024)
        .await
        .map_err(|e| {
            ApiError::internal(format!(
                "read actual completion response (64 MiB branch limit): {e}"
            ))
        })?;
    serde_json::from_slice(&bytes)
        .map_err(|e| ApiError::internal(format!("decode actual completion response: {e}")))
}

async fn send_api_error(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    error: ApiError,
    index: usize,
) {
    let _ = tx.send(Ok(Event::default().event("error").data(json!({"error":{"message":error.message,"type":error.kind,"code":error.status.as_u16()},"index":index}).to_string()))).await;
}

async fn send_error(tx: &mpsc::Sender<Result<Event, Infallible>>, message: String) {
    let _ = tx
        .send(Ok(Event::default().event("error").data(
            json!({"error":{"message":message,"type":"server_error","code":500}}).to_string(),
        )))
        .await;
}

async fn forward(
    response: Response,
    index: usize,
    endpoint: Endpoint,
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    identity: &mut Option<(Value, Value)>,
    projection: &super::native::ResponseFields,
) -> bool {
    let mut source = response.into_body().into_data_stream();
    let mut pending = Vec::new();
    let mut finished = false;
    let mut failed = false;
    let result: Result<(), String> = async {
        loop {
            let next = tokio::select! { biased; _ = tx.closed() => return Ok(()), next = source.next() => next };
            let Some(bytes) = next else { break };
            let bytes = bytes.map_err(|e| format!("sample {index} SSE body failed: {e}"))?;
            pending.extend_from_slice(&bytes);
            if pending.len() > 2 * 1024 * 1024 { return Err(format!("sample {index} SSE event exceeds 2 MiB; reduce output size")); }
            while let Some(end) = pending.windows(2).position(|p| p == b"\n\n") {
                let frame = pending.drain(..end + 2).collect::<Vec<_>>();
                let frame = std::str::from_utf8(&frame).map_err(|e| format!("sample {index} SSE UTF-8: {e}"))?;
                let data = frame.lines().filter_map(|line| line.strip_prefix("data: ")).collect::<Vec<_>>().join("\n");
                if data.is_empty() { continue; }
                if data == "[DONE]" { finished = true; continue; }
                let mut value: Value = serde_json::from_str(&data).map_err(|e| format!("sample {index} SSE JSON: {e}"))?;
                let event_name = frame.lines().find_map(|line| line.strip_prefix("event: "));
                if event_name == Some("workflow_output") {
                    let publication = json!({"prompt_index":index,"publication":value});
                    if tx.send(Ok(Event::default().event("workflow_output").data(publication.to_string()))).await.is_err() { return Ok(()); }
                    continue;
                }
                if !value["error"].is_null() {
                    value["index"] = json!(index);
                    let _ = tx.send(Ok(Event::default().event("error").data(value.to_string()))).await;
                    failed = true;
                    return Ok(());
                }
                if endpoint.native() && value["stop"] == true { finished = true; }
                if !endpoint.native() {
                    let (id, created) = identity.get_or_insert_with(|| (value["id"].clone(), value["created"].clone()));
                    value["id"] = id.clone();
                    value["created"] = created.clone();
                }
                reindex(&mut value, index, endpoint);
                let value = if endpoint.native() { projection.project(value) } else { value };
                let mut event = Event::default();
                if let Some(name) = event_name { event = event.event(name); }
                if tx.send(Ok(event.data(value.to_string()))).await.is_err() { return Ok(()); }
            }
        }
        if !pending.is_empty() || !finished { return Err(format!("sample {index} stream ended without its final result; retry the request")); }
        Ok(())
    }.await;
    match result {
        Ok(()) => !failed && !tx.is_closed(),
        Err(error) => {
            send_error(tx, error).await;
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn count_selection_null_precedence_and_integer_contract() {
        for (body, expected) in [
            (json!({}), 1),
            (json!({"n":2}), 2),
            (json!({"n_cmpl":3,"n":"bad"}), 3),
            (json!({"n_cmpl":null,"n":2}), 2),
            (json!({"n_cmpl":null,"n":null}), 1),
        ] {
            assert_eq!(
                CompletionCount::select(body.as_object().unwrap())
                    .unwrap()
                    .get(),
                expected
            );
        }
        for value in [
            json!(0),
            json!(-1),
            json!(1.5),
            json!(true),
            json!("2"),
            serde_json::from_str("18446744073709551616").unwrap(),
        ] {
            assert!(CompletionCount::select(json!({"n":value}).as_object().unwrap()).is_err());
        }
    }
    #[tokio::test]
    async fn publication_event_before_first_chunk_preserves_type_index_and_response_identity() {
        let events = [
            Event::default().event("workflow_output").data(json!({"name":"actual-publication"}).to_string()),
            Event::default().data(json!({"id":"actual-branch-id","created":7,"choices":[{"index":0,"text":"actual-text"}]}).to_string()),
            Event::default().data("[DONE]"),
        ];
        let response = Sse::new(tokio_stream::iter(
            events.into_iter().map(Ok::<_, Infallible>),
        ))
        .into_response();
        let (tx, rx) = mpsc::channel(16);
        let mut identity = None;
        assert!(
            forward(
                response,
                3,
                Endpoint::Completion,
                &tx,
                &mut identity,
                &super::super::native::ResponseFields::default()
            )
            .await
        );
        drop(tx);
        assert_eq!(identity, Some((json!("actual-branch-id"), json!(7))));
        let bytes = to_bytes(
            Sse::new(ReceiverStream::new(rx))
                .into_response()
                .into_body(),
            4096,
        )
        .await
        .unwrap();
        let wire = std::str::from_utf8(&bytes).unwrap();
        assert!(wire.contains("event: workflow_output\n"), "{wire}");
        let values = wire
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str::<Value>(data).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(values.len(), 2);
        assert_eq!(
            values[0],
            json!({"prompt_index":3,"publication":{"name":"actual-publication"}})
        );
        assert_eq!(values[1]["id"], "actual-branch-id");
        assert_eq!(values[1]["choices"][0]["index"], 3);
        assert_eq!(values[1]["choices"][0]["text"], "actual-text");
    }

    #[test]
    fn sample_seed_wraps_within_original_wire_width() {
        assert_eq!(sample_seed(u64::from(u32::MAX), 1), 0);
        assert_eq!(sample_seed(u64::MAX, 1), 0);
        assert_eq!(sample_seed(42, 0), 42);
    }
    #[test]
    fn usage_counts_each_logical_prompt_once_and_every_completion() {
        let mut usage = json!({"prompt_tokens":3,"completion_tokens":2,"total_tokens":5});
        add_usage(
            &mut usage,
            &json!({"prompt_tokens":3,"completion_tokens":4}),
            false,
        )
        .unwrap();
        add_usage(
            &mut usage,
            &json!({"prompt_tokens":5,"completion_tokens":1}),
            true,
        )
        .unwrap();
        assert_eq!(
            usage,
            json!({"prompt_tokens":8,"completion_tokens":7,"total_tokens":15})
        );
    }
}
