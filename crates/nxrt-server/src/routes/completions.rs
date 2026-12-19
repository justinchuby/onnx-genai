use super::*;
#[cfg(test)]
use crate::state::ServerConfig;
#[cfg(test)]
use crate::tool_protocol;
#[cfg(test)]
use crate::tool_protocol::ToolProtocol;
#[cfg(test)]
use nxrt_engine::response_template;
use nxrt_serving::conversation::{CompletionPlan, SubmittedCompletion};
#[cfg(test)]
use nxrt_serving::prompt::*;
use nxrt_serving::prompt::{ChannelGate, ChatProjection};
pub use nxrt_serving::prompt::{
    build_generate_request, build_generate_request_with_protocol, build_prompt,
};
pub(super) use nxrt_serving::prompt::{
    count_model_input_tokens, render_model_media_preview, render_model_prompt,
};

pub(crate) async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<serde_json::Map<String, serde_json::Value>>,
) -> Result<Response, ApiError> {
    super::completion_samples::serve(
        state,
        headers,
        body,
        super::completion_samples::Endpoint::Completion,
    )
    .await
}

pub(super) async fn completions_single(
    state: AppState,
    headers: HeaderMap,
    mut body: serde_json::Map<String, serde_json::Value>,
    handle: Arc<ModelHandle>,
) -> Result<Response, ApiError> {
    let selected_default = crate::output_defaults::apply_completion_defaults(
        &mut body,
        handle.output_constraint.as_ref(),
    );
    let request_default = selected_default.clone();
    let result = async move {
    let prompt = body
        .remove("prompt")
        .ok_or_else(|| ApiError::invalid_request("prompt is required for completions"))?;
    let super::prompt::PromptBatch { first, rest } =
        super::prompt::PromptBatch::parse(prompt, state.runtime.config.max_completion_prompts)?;
    let session_id = session_id_from_headers(&headers)?;
    if !rest.is_empty() && session_id.is_some() {
        return Err(ApiError::invalid_request(
            "X-Session-Id requires a single prompt; send independent batch prompts without a conversation header",
        ));
    }
    body.insert("prompt".into(), first);
    let mut first: CompletionRequest =
        serde_path_to_error::deserialize(serde_json::Value::Object(body)).map_err(|error| {
            ApiError::invalid_request(format!("invalid completion request: {error}"))
        })?;
    Arc::get_mut(&mut first.sampling).ok_or_else(|| ApiError::internal("fresh completion controls unexpectedly have another owner; retain unique deserialization ownership"))?.startup_constraint = request_default;
    validate_completion_request(&first, &state.runtime.config)?;
    let mut requests = Vec::with_capacity(rest.len());
    for (index, prompt) in rest.into_iter().enumerate() {
        requests.push(CompletionRequest {
            prompt: super::prompt::MixedPrompt::parse_completion(prompt).map_err(|error| {
                ApiError::invalid_request(format!("prompt[{}]: {error}", index + 1))
            })?,
            suffix: first.suffix.clone(),
            logprobs: first.logprobs,
            sampling: Arc::clone(&first.sampling),
        });
    }
    if first.suffix.is_some() && handle.fim_config.is_none() {
        return Err(ApiError::invalid_request(
            "suffix requires a model declaring FIM tokens; choose a FIM-capable package or omit suffix",
        ));
    }
    if first.suffix.is_some() && session_id.is_some() {
        return Err(ApiError::invalid_request(
            "X-Session-Id is not supported for FIM completions",
        ));
    }
    let first_prepared=CompletionPlan::prepare(&state.runtime,&handle,&first)?;
    let mut rest=Vec::with_capacity(requests.len());
    for (index,request) in requests.into_iter().enumerate(){
        let prepared=first_prepared.prepare_sibling(&state.runtime,&request).map_err(|e| {
            let error=ApiError::from(e);
            ApiError{ message:format!("prompt[{}]: {}",index+1,error.message),..error }
        })?;
        rest.push((request,prepared));
    }
    if first.sampling.stream {
        return Ok(
            stream_completions(state, handle, (first, first_prepared), rest, session_id)
                .await?
                .into_response(),
        );
    }
    let is_batch = !rest.is_empty();
    let mut response = run_completion(
        &state,
        &handle,
        first,
        first_prepared,
        session_id.as_deref(),
    )
    .await?;
    if is_batch {
        response.workflow_outputs = index_completion_publications(response.workflow_outputs, 0);
    }
    for (index, (request, prepared)) in rest.into_iter().enumerate() {
        let next = run_completion(&state, &handle, request, prepared, None).await?;
        add_completion_usage(&mut response.usage, &next.usage)?;
        response
            .choices
            .extend(next.choices.into_iter().map(|mut choice| {
                choice.index = index + 1;
                choice
            }));
        response
            .workflow_outputs
            .extend(index_completion_publications(
                next.workflow_outputs,
                index + 1,
            ));
    }
    Ok(Json(response).into_response())
    }.await;
    result.map_err(|error: ApiError| error.with_startup_constraint(selected_default.as_ref()))
}

pub(crate) async fn embeddings(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<EmbeddingRequest>,
) -> Result<Json<EmbeddingResponse>, ApiError> {
    let handle = resolve_model(&state.registry, &request.model).await?;
    let model = request.model;
    let encoding_format = request.encoding_format;
    let batch = nxrt_serving::embeddings::embed(
        &handle,
        request.input,
        request.dimensions,
        request.extensions.get("lora"),
    )
    .await?;
    let total_tokens = batch.prompt_tokens;
    let data = batch
        .vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| EmbeddingData {
            object: "embedding",
            embedding: EmbeddingVector::from_floats(vector, encoding_format),
            index,
        })
        .collect();
    Ok(Json(EmbeddingResponse {
        object: "list",
        data,
        model,
        usage: EmbeddingUsage {
            prompt_tokens: total_tokens,
            total_tokens,
        },
    }))
}

fn index_completion_publications(
    publications: Vec<serde_json::Value>,
    index: usize,
) -> Vec<serde_json::Value> {
    publications
        .into_iter()
        .map(|publication| serde_json::json!({"prompt_index":index,"publication":publication}))
        .collect()
}
struct StartedCompletion {
    minimum_indent: usize,
    return_progress: bool,
    timings_per_token: bool,
    _registration: crate::completion_control::Registration,
    events: crate::driver::DriverEventReceiver,
    prompt_tokens: usize,
}
fn add_completion_usage(total: &mut Usage, next: &Usage) -> Result<(), ApiError> {
    let overflow = || {
        ApiError::internal(
            "completion batch usage overflow; reduce the prompt count or output budget",
        )
    };
    total.prompt_tokens = total
        .prompt_tokens
        .checked_add(next.prompt_tokens)
        .ok_or_else(overflow)?;
    total.completion_tokens = total
        .completion_tokens
        .checked_add(next.completion_tokens)
        .ok_or_else(overflow)?;
    total.total_tokens = total
        .prompt_tokens
        .checked_add(total.completion_tokens)
        .ok_or_else(overflow)?;
    Ok(())
}
async fn start_completion(
    state: &AppState,
    id: &str,
    request: &CompletionRequest,
    prepared: CompletionPlan,
    client_session_id: Option<&str>,
) -> Result<StartedCompletion, ApiError> {
    let SubmittedCompletion {
        generation,
        registration,
        prompt_tokens,
        prefilled_tokens,
    } = prepared
        .submit(&state.runtime, id, client_session_id)
        .await?;
    await_driver_admission(generation.admission).await?;
    crate::metrics::add_prompt_tokens(prefilled_tokens);
    Ok(StartedCompletion {
        minimum_indent: request.sampling.minimum_indent,
        return_progress: request
            .sampling
            .extensions
            .get("return_progress")
            .and_then(serde_json::Value::as_bool)
            == Some(true),
        timings_per_token: request
            .sampling
            .extensions
            .get("timings_per_token")
            .and_then(serde_json::Value::as_bool)
            == Some(true),
        _registration: registration,
        events: generation.events,
        prompt_tokens,
    })
}
async fn run_completion(
    state: &AppState,
    handle: &ModelHandle,
    request: CompletionRequest,
    prepared: CompletionPlan,
    client_session_id: Option<&str>,
) -> Result<CompletionResponse, ApiError> {
    let id = text_completion_id()?;
    let created = now_unix();
    let started = start_completion(state, &id, &request, prepared, client_session_id).await?;
    let collected = collect_generation_with_publications(started.events)
        .await
        .map_err(generation_failure)?;
    let result = collected.result;
    let completion_tokens = result.token_ids.len();
    let stops = request
        .sampling
        .stop
        .clone()
        .map(StopInput::into_texts)
        .unwrap_or_default();
    let logprobs = completion_logprobs(&result, request.logprobs)
        .map_err(|error| ApiError::internal(format!("logprobs conversion failed: {error:#}")))?;
    Ok(CompletionResponse {
        timings: result.timings.map(crate::timings::render),
        id,
        object: "text_completion",
        created,
        model: handle.id.clone(),
        choices: vec![CompletionChoice {
            text: text_before_stop(&result.text, &stops).to_owned(),
            index: 0,
            finish_reason: finish_reason_label(&result.finish_reason),
            logprobs,
        }],
        usage: Usage {
            prompt_tokens: started.prompt_tokens,
            completion_tokens,
            total_tokens: started.prompt_tokens + completion_tokens,
        },
        workflow_outputs: collected.publications,
    })
}
enum CompletionDelivery {
    Finished(Usage),
    Failed(DriverFailure),
    Disconnected,
}
async fn deliver_completion(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    response: (&str, u64, &str, usize),
    mut started: StartedCompletion,
    logprobs: Option<usize>,
    stops: &[String],
    is_batch: bool,
) -> anyhow::Result<CompletionDelivery> {
    let (id, created, model, index) = response;
    let mut stop_buffer =
        StopBoundaryBuffer::new(stops.to_vec()).with_minimum_indent(started.minimum_indent);
    let mut emitted = false;
    let result = loop {
        match tokio::select! { _=tx.closed()=>return Ok(CompletionDelivery::Disconnected),event=started.events.recv()=>event }
        {
            Some(DriverEvent::Token(token)) => {
                if started.timings_per_token
                    && let Some(sample) = token.timings
                {
                    send_completion_stream_chunk(
                        tx,
                        completion_chunk(id, created, model, index, String::new(), None)
                            .with_timings(Some(sample)),
                    )
                    .await?;
                }
                if logprobs.is_some() {
                    continue;
                }
                let text = stop_buffer.push(&token.text);
                if !text.is_empty() {
                    emitted = true;
                    send_completion_stream_chunk(
                        tx,
                        completion_chunk(id, created, model, index, text, None),
                    )
                    .await?;
                }
                if matches!(token.finish_reason, Some(FinishReason::StopSequence { .. })) {
                    stop_buffer.discard_pending();
                }
            }
            Some(DriverEvent::PromptProgress(progress)) => {
                if started.return_progress {
                    send_completion_stream_chunk(
                        tx,
                        completion_chunk(id, created, model, index, String::new(), None)
                            .with_prompt_progress(progress),
                    )
                    .await?;
                }
            }
            Some(DriverEvent::WorkflowPublications(publications)) => {
                let publications = if is_batch {
                    index_completion_publications(publications, index)
                } else {
                    publications
                };
                send_workflow_publications(tx, &publications).await?
            }
            Some(DriverEvent::Finished(result)) => break result,
            Some(DriverEvent::Error(error)) => return Ok(CompletionDelivery::Failed(error)),
            None => {
                return Ok(CompletionDelivery::Failed(DriverFailure::internal(
                    "generation stream ended before its final result; retry the request",
                )));
            }
        }
    };
    if let Some(logprobs) = logprobs {
        send_completion_logprob_chunks(tx, response, &result, logprobs, stops).await?;
    } else if !emitted {
        let text = text_before_stop(&result.text, stops).to_owned();
        if !text.is_empty() {
            send_completion_stream_chunk(
                tx,
                completion_chunk(id, created, model, index, text, None),
            )
            .await?;
        }
    } else {
        let text = stop_buffer.finish(&result.text)?;
        if !text.is_empty() {
            send_completion_stream_chunk(
                tx,
                completion_chunk(id, created, model, index, text, None),
            )
            .await?;
        }
    }
    send_completion_stream_chunk(
        tx,
        completion_done_chunk(
            id,
            created,
            model,
            index,
            finish_reason_label(&result.finish_reason),
        )
        .with_timings(result.timings),
    )
    .await?;
    let completion_tokens = result.token_ids.len();
    Ok(CompletionDelivery::Finished(Usage {
        prompt_tokens: started.prompt_tokens,
        completion_tokens,
        total_tokens: started.prompt_tokens + completion_tokens,
    }))
}
async fn send_completion_error(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    error: ApiError,
    index: usize,
) -> anyhow::Result<()> {
    tx.send(Ok(Event::default().event("error").data(serde_json::json!({"error":{"code":error.status.as_u16(),"message":error.message,"type":error.kind},"index":index}).to_string())))
        .await.context("completion error receiver closed")?;
    Ok(())
}
async fn stream_completions(
    state: AppState,
    handle: Arc<ModelHandle>,
    first: (CompletionRequest, CompletionPlan),
    rest: Vec<(CompletionRequest, CompletionPlan)>,
    client_session_id: Option<String>,
) -> Result<Response, ApiError> {
    let is_batch = !rest.is_empty();
    let (request, prepared) = first;
    let ping = crate::SsePingInterval::resolve(&request.sampling, state.config.sse_ping_interval)?;
    let id = text_completion_id()?;
    let started = start_completion(
        &state,
        &id,
        &request,
        prepared,
        client_session_id.as_deref(),
    )
    .await?;
    let include_usage = request.sampling.stream_options.include_usage;
    let logprobs = request.logprobs;
    let stops = request
        .sampling
        .stop
        .clone()
        .map(StopInput::into_texts)
        .unwrap_or_default();
    let created = now_unix();
    let model = handle.id.clone();
    let model_lease = handle.acquire_lease();
    let (tx, rx) = mpsc::channel(16);
    let selected_default = request.sampling.startup_constraint.clone();
    tokio::spawn(async move {
        let _model_lease = model_lease;
        let mut current = started;
        let mut rest = rest.into_iter();
        let mut index = 0;
        let mut total = Usage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        };
        let mut failed = false;
        loop {
            match deliver_completion(
                &tx,
                (&id, created, &model, index),
                current,
                logprobs,
                &stops,
                is_batch,
            )
            .await
            {
                Ok(CompletionDelivery::Finished(usage)) => {
                    if let Err(error) = add_completion_usage(&mut total, &usage) {
                        send_completion_error(
                            &tx,
                            error.with_startup_constraint(selected_default.as_ref()),
                            index,
                        )
                        .await?;
                        failed = true;
                        break;
                    }
                }
                Ok(CompletionDelivery::Disconnected) => return Ok(()),
                Ok(CompletionDelivery::Failed(error)) => {
                    send_completion_error(
                        &tx,
                        generation_failure(error)
                            .with_startup_constraint(selected_default.as_ref()),
                        index,
                    )
                    .await?;
                    failed = true;
                    break;
                }
                Err(error) => {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    send_completion_error(&tx,ApiError::internal(format!(
                        "completion output conversion failed for prompt {index}: {error:#}; check the package tokenizer and output contract"
                    )),index).await?;
                    failed = true;
                    break;
                }
            }
            let Some((request, prepared)) = rest.next() else {
                break;
            };
            index += 1;
            let started = tokio::select! { biased; _=tx.closed()=>return Ok(()),started=start_completion(&state,&id,&request,prepared,None)=>started };
            match started {
                Ok(started) => current = started,
                Err(error) => {
                    send_completion_error(
                        &tx,
                        error.with_startup_constraint(selected_default.as_ref()),
                        index,
                    )
                    .await?;
                    failed = true;
                    break;
                }
            }
        }
        if include_usage && !failed {
            let usage = CompletionResponse {
                timings: None,
                id,
                object: "text_completion",
                created,
                model,
                choices: Vec::new(),
                usage: total,
                workflow_outputs: Vec::new(),
            };
            tx.send(Ok(Event::default().data(serde_json::to_string(&usage)?)))
                .await
                .context("completion usage receiver closed")?;
        }
        tx.send(Ok(Event::default().data("[DONE]")))
            .await
            .context("completion receiver closed")?;
        Ok::<(), anyhow::Error>(())
    });
    Ok(ping.response(ReceiverStream::new(rx)))
}

/// Resolve once on the original object; lowering and execution hold this same
/// loaded incarnation even if a concurrent unload/reload changes the registry.
pub(super) async fn resolve_body_model(
    state: &AppState,
    body: &serde_json::Map<String, serde_json::Value>,
) -> Result<Arc<ModelHandle>, ApiError> {
    let model = match body.get("model") {
        None => "",
        Some(serde_json::Value::String(model)) => model,
        Some(_) => {
            return Err(ApiError::invalid_request(
                "model must be a string model identifier; omit it to select the default loaded model",
            ));
        }
    };
    resolve_model(&state.registry, model).await
}

pub(crate) async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    ApiJson(body): ApiJson<serde_json::Map<String, serde_json::Value>>,
) -> Result<Response, ApiError> {
    super::completion_samples::serve(
        state,
        headers,
        body,
        super::completion_samples::Endpoint::Chat,
    )
    .await
}

pub(super) async fn chat_completions_single(
    state: AppState,
    headers: HeaderMap,
    mut body: serde_json::Map<String, serde_json::Value>,
    handle: Arc<ModelHandle>,
) -> Result<Response, ApiError> {
    let selected_default = handle
        .output_constraint
        .as_ref()
        .and_then(|default| default.apply_chat(&mut body));
    let mut request = serde_path_to_error::deserialize::<_, WireChatCompletionRequest>(serde_json::Value::Object(body))
        .map_err(|error| ApiError::invalid_request(format!("invalid chat generation parameters: {error}; check messages, tools and output constraints")).with_startup_constraint(selected_default.as_ref()))?
        .into_request();
    request.startup_constraint = selected_default;
    chat_completions_prepared(state, headers, request, handle).await
}

pub(super) async fn chat_completions_prepared(
    state: AppState,
    headers: HeaderMap,
    mut request: ChatCompletionRequest,
    handle: Arc<ModelHandle>,
) -> Result<Response, ApiError> {
    let selected_default = request.startup_constraint.clone();
    let result = async move {
        validate_request(&request, &state.runtime.config)?;
        super::llama::validate_extensions(&request)?;
        super::llama::validate_slot_selection(&request, &handle)?;
        request.model = handle.id.clone();
        let requested_session_id = session_id_from_headers(&headers)?;
        // The session header names a conversation. Which runtime state continues it
        // — a decode core's paged KV sequence, or the interpreter's session-scoped
        // cells — is the engine's business, and it resolves that itself.
        let session_id = requested_session_id;
        if request.stream {
            Ok(stream_chat_completion(state, handle, request, session_id)
                .await?
                .into_response())
        } else {
            let response = run_chat_completion(state, handle, request, session_id).await?;
            Ok(Json(response).into_response())
        }
    }
    .await;
    result.map_err(|error: ApiError| error.with_startup_constraint(selected_default.as_ref()))
}

async fn run_chat_completion(
    state: AppState,
    handle: Arc<ModelHandle>,
    request: ChatCompletionRequest,
    client_session_id: Option<String>,
) -> Result<ChatCompletionResponse, ApiError> {
    let id = completion_id()?;
    let created = now_unix();
    let model = request.model.clone();
    let requested_top_logprobs = request
        .logprobs
        .then_some(request.top_logprobs.unwrap_or(0));
    let nxrt_serving::conversation::SubmittedChat {
        generation,
        projection,
        registration,
        prompt_tokens,
        prefilled_tokens,
        placement: session_for_count,
        ..
    } = nxrt_serving::conversation::submit_chat(
        &state.runtime,
        &handle,
        &request,
        client_session_id.as_deref(),
        &id,
        crate::driver::GenerationDelivery::Buffered,
    )
    .await?;
    let result = collect_generation_with_publications(generation.events)
        .await
        .map_err(generation_failure);
    drop(registration);
    crate::metrics::add_prompt_tokens(prefilled_tokens);

    let session_token_count = if let Some(session) = session_for_count {
        Some(
            handle
                .engine
                .session_token_count(session)
                .await
                .map_err(|err| ApiError::internal(format!("session token count failed: {err}")))?,
        )
    } else {
        None
    };

    let collected = result?;
    let workflow_outputs = collected.publications;
    let result = collected.result;
    let stop_sequence = if let FinishReason::StopSequence { index } = &result.finish_reason {
        request
            .stop
            .as_ref()
            .and_then(|stop| stop.clone().into_texts().get(*index).cloned())
    } else {
        None
    };
    let finish_reason = finish_reason_label(&result.finish_reason);
    let completion_tokens = result.token_ids.len();
    let logprobs = chat_logprobs(&result, requested_top_logprobs)
        .map_err(|error| ApiError::internal(format!("logprobs conversion failed: {error}")))?;
    let output = projection
        .buffered(&result)
        .map_err(|error| ApiError::internal(format!("response parsing failed: {error:#}")))?;
    let tool_calls = committed_chat_tool_calls(&result);
    let content = Some(output.content).filter(|text| {
        !text.is_empty()
            || (tool_calls.is_none()
                && !handle
                    .tool_protocol
                    .as_ref()
                    .is_some_and(|p| p.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1))
    });
    let reasoning = Some(output.reasoning).filter(|thought| !thought.is_empty());
    let total_tokens = prompt_tokens + completion_tokens;
    Ok(ChatCompletionResponse {
        timings: result.timings.map(crate::timings::render),
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".to_string(),
                content: content.map(ChatMessageContent::Text),
                reasoning_content: reasoning,
                tool_calls,
                tool_call_id: None,
                name: None,
            },
            finish_reason,
            stop_sequence,
            logprobs,
        }],
        usage: Some(Usage {
            prompt_tokens,
            completion_tokens,
            total_tokens,
        }),
        session_id: client_session_id,
        session_token_count,
        workflow_outputs,
    })
}

async fn stream_chat_completion(
    state: AppState,
    handle: Arc<ModelHandle>,
    request: ChatCompletionRequest,
    client_session_id: Option<String>,
) -> Result<Response, ApiError> {
    let ping = crate::SsePingInterval::resolve(&request, state.config.sse_ping_interval)?;
    let id = completion_id()?;
    let created = now_unix();
    let model = request.model.clone();
    let requested_top_logprobs = request
        .logprobs
        .then_some(request.top_logprobs.unwrap_or(0));
    let user_stop_sequences = request
        .stop
        .clone()
        .map(StopInput::into_texts)
        .unwrap_or_default();
    let nxrt_serving::conversation::SubmittedChat {
        generation,
        projection,
        registration,
        prompt_tokens,
        prefilled_tokens,
        initial_gate,
        ..
    } = nxrt_serving::conversation::submit_chat(
        &state.runtime,
        &handle,
        &request,
        client_session_id.as_deref(),
        &id,
        crate::driver::GenerationDelivery::Streaming,
    )
    .await?;
    let (tx, rx) = mpsc::channel(16);
    await_driver_admission(generation.admission).await?;
    let mut driver_rx = generation.events;
    crate::metrics::add_prompt_tokens(prefilled_tokens);

    let final_admission = FinalToolAdmission::default();
    let producer_admission = final_admission.clone();
    let model_lease = handle.acquire_lease();
    tokio::spawn(async move {
        let _model_lease = model_lease;
        let _registration = registration;
        send_stream_chunk(&tx, role_chunk(&id, created, &model, prompt_tokens)).await?;

        if request.has_tool_context() {
            return stream_declared_tool_chat_completion(
                &tx,
                (&id, created, &model),
                &projection,
                handle
                    .tool_protocol
                    .as_ref()
                    .map(|protocol| protocol.parsed()),
                initial_gate,
                requested_top_logprobs,
                &user_stop_sequences,
                &mut driver_rx,
                prompt_tokens,
                request.stream_options.include_usage,
                request
                    .extensions
                    .get("timings_per_token")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true),
                request
                    .extensions
                    .get("return_progress")
                    .and_then(serde_json::Value::as_bool)
                    == Some(true),
                request.startup_constraint.as_ref(),
                &producer_admission,
            )
            .await;
        }

        let mut channel_gate = initial_gate;
        let result = loop {
            match tokio::select! {
                _ = tx.closed() => return Ok(()),
                event = driver_rx.recv() => event,
            } {
                Some(DriverEvent::Token(token)) => {
                    let sample = request
                        .extensions
                        .get("timings_per_token")
                        .and_then(serde_json::Value::as_bool)
                        .filter(|enabled| *enabled)
                        .and(token.timings);
                    let revealed = match channel_gate.push_token(&token) {
                        Ok(delta) => delta,
                        Err(error) => break Err(StreamOutputFailure::Projection(error)),
                    };
                    let reasoning = (!revealed.reasoning.is_empty())
                        .then(|| reasoning_chunk(&id, created, &model, revealed.reasoning));
                    let content = (requested_top_logprobs.is_none()
                        && !revealed.content.is_empty())
                    .then(|| content_chunk(&id, created, &model, revealed.content, None));
                    crate::sse::send_measured_chat_deltas(
                        &tx,
                        [reasoning, content].into_iter().flatten(),
                        sample,
                    )
                    .await?;
                }
                Some(DriverEvent::PromptProgress(progress)) => {
                    if request
                        .extensions
                        .get("return_progress")
                        .and_then(serde_json::Value::as_bool)
                        == Some(true)
                    {
                        send_stream_chunk(
                            &tx,
                            crate::sse::role_chunk(&id, created, &model, progress.total)
                                .with_prompt_progress(progress),
                        )
                        .await?;
                    }
                }
                Some(DriverEvent::WorkflowPublications(publications)) => {
                    if let Err(error) = send_workflow_publications(&tx, &publications).await {
                        break Err(StreamOutputFailure::Delivery(error));
                    }
                }
                Some(DriverEvent::Finished(result)) => break Ok(result),
                Some(DriverEvent::Error(error)) => break Err(StreamOutputFailure::Driver(error)),
                None => {
                    break Err(StreamOutputFailure::Driver(DriverFailure::internal(
                        "generation stream ended before result",
                    )));
                }
            }
        };

        match result {
            Ok(result) => {
                producer_admission.publish(&result.tool_calls)?;
                if let Some(requested_top_logprobs) = requested_top_logprobs {
                    if !send_chat_logprob_chunks(
                        &tx,
                        (&id, created, &model),
                        &result,
                        requested_top_logprobs,
                        &projection,
                        (request
                            .extensions
                            .get("timings_per_token")
                            .and_then(serde_json::Value::as_bool)
                            == Some(true))
                        .then_some(result.timings)
                        .flatten(),
                    )
                    .await?
                    {
                        send_stream_end(&tx).await?;
                        return Ok(());
                    }
                    send_stream_chunk(
                        &tx,
                        crate::sse::done_chunk_with_stop(
                            &id,
                            created,
                            &model,
                            &result.finish_reason,
                            &user_stop_sequences,
                        )
                        .with_timings(result.timings),
                    )
                    .await?;
                } else {
                    let remaining = match channel_gate.finish(&result.text) {
                        Ok(delta) => delta,
                        Err(error) => {
                            send_projection_error(&tx, error).await?;
                            send_stream_end(&tx).await?;
                            return Ok(());
                        }
                    };
                    let reasoning = (!remaining.reasoning.is_empty())
                        .then(|| reasoning_chunk(&id, created, &model, remaining.reasoning));
                    let content = (!remaining.content.is_empty())
                        .then(|| content_chunk(&id, created, &model, remaining.content, None));
                    let sample = (request
                        .extensions
                        .get("timings_per_token")
                        .and_then(serde_json::Value::as_bool)
                        == Some(true))
                    .then_some(result.timings)
                    .flatten();
                    crate::sse::send_measured_chat_deltas(
                        &tx,
                        [reasoning, content].into_iter().flatten(),
                        sample,
                    )
                    .await?;
                    send_stream_chunk(
                        &tx,
                        crate::sse::done_chunk_with_stop(
                            &id,
                            created,
                            &model,
                            &result.finish_reason,
                            &user_stop_sequences,
                        )
                        .with_timings(result.timings),
                    )
                    .await?;
                }
                if request.stream_options.include_usage {
                    send_usage(
                        &tx,
                        (&id, created, &model),
                        prompt_tokens,
                        result.token_ids.len(),
                    )
                    .await?;
                }
            }
            Err(StreamOutputFailure::Driver(err)) => {
                let error = generation_failure(err)
                    .with_startup_constraint(request.startup_constraint.as_ref());
                tx.send(Ok(Event::default().event("error").data(
                    serde_json::to_string(&ErrorResponse {
                        error: ErrorBody {
                            code: error.status.as_u16(),
                            message: error.message,
                            kind: error.kind,
                        },
                    })?,
                )))
                .await
                .context("stream receiver closed")?;
            }
            Err(StreamOutputFailure::Projection(error)) => {
                send_projection_error(&tx, error).await?;
            }
            Err(StreamOutputFailure::Delivery(error)) => return Err(error),
        }

        tx.send(Ok(Event::default().data("[DONE]")))
            .await
            .context("stream receiver closed")?;
        Ok::<(), anyhow::Error>(())
    });

    let mut response = ping.response(ReceiverStream::new(rx));
    response.extensions_mut().insert(final_admission);
    Ok(response)
}

#[allow(clippy::too_many_arguments)]
async fn stream_declared_tool_chat_completion(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    response: (&str, u64, &str),
    projection: &ChatProjection,
    protocol: Option<nxrt_metadata::ToolProtocol>,
    mut channel_gate: ChannelGate,
    requested_top_logprobs: Option<usize>,
    user_stop_sequences: &[String],
    driver_rx: &mut crate::driver::DriverEventReceiver,
    prompt_tokens: usize,
    include_usage: bool,
    timings_per_token: bool,
    return_progress: bool,
    selected_default: Option<&crate::OutputConstraintDefault>,
    final_admission: &FinalToolAdmission,
) -> anyhow::Result<()> {
    let (id, created, model) = response;
    let typed_protocol = protocol == Some(nxrt_metadata::ToolProtocol::ChannelXmlV1);
    let mut sent_fragments = std::collections::BTreeMap::new();
    let mut buffered_text = String::new();
    let result = loop {
        match tokio::select! {
            _ = tx.closed() => return Ok(()),
            event = driver_rx.recv() => event,
        } {
            Some(DriverEvent::Token(token)) => {
                let revealed = match channel_gate.push_token(&token) {
                    Ok(delta) => delta,
                    Err(error) => break Err(StreamOutputFailure::Projection(error)),
                };
                let reasoning = (!revealed.reasoning.is_empty())
                    .then(|| reasoning_chunk(id, created, model, revealed.reasoning));
                crate::sse::send_measured_chat_deltas(
                    tx,
                    reasoning,
                    timings_per_token.then_some(token.timings).flatten(),
                )
                .await?;
                if typed_protocol {
                    if !revealed.content.is_empty() {
                        send_stream_chunk(
                            tx,
                            content_chunk(id, created, model, revealed.content.clone(), None),
                        )
                        .await?;
                    }
                    if let Some(snapshot) = token
                        .channels
                        .as_ref()
                        .and_then(|channels| channels.protocol.as_ref())
                    {
                        for fragment in &snapshot.fragments {
                            if let Some(chunk) = crate::sse::tool_fragment_delta_chunk(
                                id,
                                created,
                                model,
                                fragment,
                                sent_fragments.get(&fragment.index),
                            )? {
                                send_stream_chunk(tx, chunk).await?;
                            }
                            sent_fragments.insert(fragment.index, fragment.clone());
                        }
                    }
                }
                buffered_text.push_str(&revealed.content);
            }
            Some(DriverEvent::PromptProgress(progress)) => {
                if return_progress {
                    send_stream_chunk(
                        tx,
                        crate::sse::role_chunk(id, created, model, progress.total)
                            .with_prompt_progress(progress),
                    )
                    .await?;
                }
            }
            Some(DriverEvent::WorkflowPublications(publications)) => {
                if let Err(error) = send_workflow_publications(tx, &publications).await {
                    break Err(StreamOutputFailure::Delivery(error));
                }
            }
            Some(DriverEvent::Finished(result)) => break Ok(result),
            Some(DriverEvent::Error(error)) => break Err(StreamOutputFailure::Driver(error)),
            None => {
                break Err(StreamOutputFailure::Driver(DriverFailure::internal(
                    "generation stream ended before result",
                )));
            }
        }
    };

    match result {
        Ok(result) => {
            final_admission.publish(&result.tool_calls)?;
            let remaining = match channel_gate.finish(&result.text) {
                Ok(delta) => delta,
                Err(error) => {
                    send_projection_error(tx, error).await?;
                    send_stream_end(tx).await?;
                    return Ok(());
                }
            };
            let tool_calls = committed_chat_tool_calls(&result);
            let reasoning = ((requested_top_logprobs.is_none() || tool_calls.is_some())
                && !remaining.reasoning.is_empty())
            .then(|| reasoning_chunk(id, created, model, remaining.reasoning));
            buffered_text.push_str(&remaining.content);
            if typed_protocol {
                if tool_calls.is_some() {
                    anyhow::ensure!(
                        result
                            .channels
                            .as_ref()
                            .and_then(|channels| channels.protocol.as_ref())
                            .is_some_and(|snapshot| snapshot.terminal),
                        "channel XML tools were not finalized by the Engine transaction"
                    );
                }
                send_stream_chunk(
                    tx,
                    crate::sse::done_chunk_with_stop(
                        id,
                        created,
                        model,
                        &result.finish_reason,
                        user_stop_sequences,
                    )
                    .with_timings(result.timings),
                )
                .await?;
            } else if let Some(tool_calls) = tool_calls {
                let content = protocol
                    .map(|protocol| protocol.surrounding_content_parts(&buffered_text))
                    .transpose()?
                    .flatten();
                send_tool_call_deltas(
                    tx,
                    response,
                    tool_calls,
                    result.timings,
                    timings_per_token,
                    ToolCallDeltaContext {
                        reasoning,
                        content,
                        finish_reason: &result.finish_reason,
                        stop_sequences: user_stop_sequences,
                    },
                )
                .await?;
            } else if let Some(requested_top_logprobs) = requested_top_logprobs {
                if !send_chat_logprob_chunks(
                    tx,
                    response,
                    &result,
                    requested_top_logprobs,
                    projection,
                    timings_per_token.then_some(result.timings).flatten(),
                )
                .await?
                {
                    send_stream_end(tx).await?;
                    return Ok(());
                }
                send_stream_chunk(
                    tx,
                    crate::sse::done_chunk_with_stop(
                        id,
                        created,
                        model,
                        &result.finish_reason,
                        user_stop_sequences,
                    )
                    .with_timings(result.timings),
                )
                .await?;
            } else {
                let content = (!buffered_text.is_empty())
                    .then(|| content_chunk(id, created, model, buffered_text, None));
                crate::sse::send_measured_chat_deltas(
                    tx,
                    [reasoning, content].into_iter().flatten(),
                    timings_per_token.then_some(result.timings).flatten(),
                )
                .await?;
                send_stream_chunk(
                    tx,
                    crate::sse::done_chunk_with_stop(
                        id,
                        created,
                        model,
                        &result.finish_reason,
                        user_stop_sequences,
                    )
                    .with_timings(result.timings),
                )
                .await?;
            }
            if include_usage {
                send_usage(tx, response, prompt_tokens, result.token_ids.len()).await?;
            }
        }
        Err(StreamOutputFailure::Driver(err)) => {
            let error = generation_failure(err).with_startup_constraint(selected_default);
            tx.send(Ok(Event::default().event("error").data(
                serde_json::to_string(&ErrorResponse {
                    error: ErrorBody {
                        code: error.status.as_u16(),
                        message: error.message,
                        kind: error.kind,
                    },
                })?,
            )))
            .await
            .context("stream receiver closed")?;
        }
        Err(StreamOutputFailure::Projection(error)) => {
            send_projection_error(tx, error).await?;
        }
        Err(StreamOutputFailure::Delivery(error)) => return Err(error),
    }

    tx.send(Ok(Event::default().data("[DONE]")))
        .await
        .context("stream receiver closed")?;
    Ok(())
}

pub(super) async fn await_driver_admission(
    admission: oneshot::Receiver<Result<(), DriverFailure>>,
) -> Result<(), ApiError> {
    match admission.await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(generation_failure(error)),
        Err(_) => Err(ApiError::internal(
            "generation driver stopped before admission completed",
        )),
    }
}

#[cfg(test)]
mod stream_admission_tests {
    use super::*;
    use axum::body::to_bytes;

    fn memory_overload() -> DriverFailure {
        DriverFailure {
            message: "request_id=7 seq_id=9 available=1024 shortfall=2048".to_string(),
            kind: DriverFailureKind::MemoryOverload,
        }
    }

    async fn assert_streaming_overload_response() {
        let (tx, rx) = oneshot::channel();
        tx.send(Err(memory_overload())).unwrap();

        let error = match await_driver_admission(rx).await {
            Err(error) => error,
            Ok(()) => panic!("memory refusal must happen before constructing SSE"),
        };
        let response = error.into_response();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        let body: serde_json::Value =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(body["error"]["type"], "resource_limit_error");
        assert_eq!(body["error"]["message"], MEMORY_OVERLOAD_MESSAGE);
        assert!(!body.to_string().contains("request_id"));
    }

    #[tokio::test]
    async fn streaming_completion_refusal_is_http_overload_before_sse() {
        assert_streaming_overload_response().await;
    }

    #[tokio::test]
    async fn streaming_chat_refusal_is_http_overload_before_role_chunk() {
        assert_streaming_overload_response().await;
    }

    #[tokio::test]
    async fn accepted_stream_does_not_wait_for_first_token() {
        let (admission_tx, admission_rx) = oneshot::channel();
        let (_events_tx, mut events_rx) = crate::driver::driver_event_channel(1);
        admission_tx.send(Ok(())).unwrap();

        tokio::time::timeout(
            std::time::Duration::from_millis(50),
            await_driver_admission(admission_rx),
        )
        .await
        .expect("admission must not wait for output")
        .unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(10), events_rx.recv())
                .await
                .is_err(),
            "the test driver deliberately delays its first event"
        );
    }

    #[tokio::test]
    async fn dropped_admission_sender_fails_without_hanging() {
        let (tx, rx) = oneshot::channel::<Result<(), DriverFailure>>();
        drop(tx);

        let error = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            await_driver_admission(rx),
        )
        .await
        .expect("dropped sender must resolve promptly")
        .unwrap_err();
        assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
    }

    #[tokio::test]
    async fn continuous_row_refusal_is_internal_not_memory_overload() {
        let (tx, rx) = oneshot::channel();
        tx.send(Err(DriverFailure::internal(
            "continuous decode row assignment failed",
        )))
        .unwrap();

        let error = await_driver_admission(rx).await.unwrap_err();
        assert_eq!(error.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(error.kind, "server_error");
        assert_eq!(error.retry_after_secs, None);
    }
}

pub(crate) async fn collect_generation_result(
    rx: crate::driver::DriverEventReceiver,
) -> Result<GenerateResult, DriverFailure> {
    collect_generation_with_publications(rx)
        .await
        .map(|collected| collected.result)
}

struct CollectedGeneration {
    result: GenerateResult,
    publications: Vec<serde_json::Value>,
}

async fn collect_generation_with_publications(
    mut rx: crate::driver::DriverEventReceiver,
) -> Result<CollectedGeneration, DriverFailure> {
    let mut publications = Vec::new();
    while let Some(event) = rx.recv().await {
        match event {
            DriverEvent::Token(_) => {}
            DriverEvent::PromptProgress(_) => {}
            DriverEvent::WorkflowPublications(committed) => publications.extend(committed),
            DriverEvent::Finished(result) => {
                return Ok(CollectedGeneration {
                    result,
                    publications,
                });
            }
            DriverEvent::Error(error) => return Err(error),
        }
    }
    Err(DriverFailure::internal(
        "generation stream ended before result",
    ))
}

fn validate_completion_request(
    request: &CompletionRequest,
    config: &nxrt_serving::RuntimeConfig,
) -> Result<(), ApiError> {
    if request
        .logprobs
        .is_some_and(|count| count > MAX_COMPLETION_LOGPROBS)
    {
        return Err(ApiError::invalid_request(format!(
            "logprobs must be between 0 and {MAX_COMPLETION_LOGPROBS}"
        )));
    }
    validate_request(&request.sampling, config)?;
    super::llama::validate_extensions(&request.sampling)?;
    Ok(())
}

fn session_id_from_headers(headers: &HeaderMap) -> Result<Option<String>, ApiError> {
    let Some(value) = headers.get(SESSION_ID_HEADER) else {
        return Ok(None);
    };
    let session_id = value
        .to_str()
        .map_err(|_| ApiError::invalid_request("X-Session-Id must be valid UTF-8"))?
        .trim();
    if session_id.is_empty() {
        return Err(ApiError::invalid_request("X-Session-Id must not be empty"));
    }
    if session_id.len() > MAX_SESSION_ID_LEN {
        return Err(ApiError::invalid_request(format!(
            "X-Session-Id must be at most {MAX_SESSION_ID_LEN} bytes"
        )));
    }
    Ok(Some(session_id.to_string()))
}

#[cfg(test)]
pub(crate) fn prepare_completion(
    request: &CompletionRequest,
    handle: &ModelHandle,
    config: &ServerConfig,
) -> Result<PreparedCompletion, ApiError> {
    nxrt_serving::prompt::prepare_completion(request, handle, &config.runtime_config())
        .map_err(Into::into)
}

enum StreamOutputFailure {
    Driver(DriverFailure),
    Delivery(anyhow::Error),
    Projection(anyhow::Error),
}

/// Private completion authority for in-process wire adapters. Never serialized.
/// A final length label and provisional JSON do not prove tool admission.
#[derive(Clone, Default)]
pub(super) struct FinalToolAdmission(
    std::sync::Arc<std::sync::OnceLock<Vec<nxrt_metadata::ToolCall>>>,
);
impl FinalToolAdmission {
    fn publish(&self, calls: &[nxrt_metadata::ToolCall]) -> anyhow::Result<()> {
        self.0.set(calls.to_vec()).map_err(|_|anyhow::anyhow!("chat completion tool admission was finalized twice; retain one Engine result per response"))
    }
    pub(super) fn admits(&self, call: &serde_json::Value, index: usize) -> bool {
        self.0
            .get()
            .and_then(|calls| calls.get(index))
            .is_some_and(|actual| {
                actual.id == call["id"].as_str().unwrap_or_default()
                    && actual.name == call["function"]["name"].as_str().unwrap_or_default()
                    && serde_json::from_str::<serde_json::Value>(&actual.arguments)
                        .ok()
                        .zip(
                            call["function"]["arguments"].as_str().and_then(|args| {
                                serde_json::from_str::<serde_json::Value>(args).ok()
                            }),
                        )
                        .is_some_and(|(actual, wire)| actual == wire)
            })
    }
}

fn committed_chat_tool_calls(result: &GenerateResult) -> Option<Vec<ChatMessageToolCall>> {
    (!result.tool_calls.is_empty()).then(|| {
        result
            .tool_calls
            .iter()
            .map(|call| ChatMessageToolCall {
                id: call.id.clone(),
                kind: "function".to_string(),
                function: crate::types::ChatMessageToolCallFunction {
                    name: call.name.clone(),
                    arguments: call.arguments.clone(),
                },
            })
            .collect()
    })
}

fn chat_logprobs(
    result: &GenerateResult,
    requested_top_logprobs: Option<usize>,
) -> anyhow::Result<Option<ChatLogprobs>> {
    let Some(requested_top_logprobs) = requested_top_logprobs else {
        return Ok(None);
    };
    let logprobs = result
        .logprobs
        .as_ref()
        .context("engine did not return requested logprobs")?;
    if logprobs.len() != result.token_ids.len() {
        anyhow::bail!(
            "engine returned {} logprob records for {} generated tokens",
            logprobs.len(),
            result.token_ids.len()
        );
    }
    let content = logprobs
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let text = logprobs.text_fragments().get(index).context("scored token lost its precommitted text owner; preserve the engine probability capability")?;
            chat_token_logprob(entry, text.as_str(), requested_top_logprobs)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(Some(ChatLogprobs { content }))
}

fn chat_token_logprob(
    entry: &TokenLogprob,
    selected_text: &str,
    requested_top_logprobs: usize,
) -> anyhow::Result<ChatTokenLogprob> {
    let token = selected_text.to_owned();
    let top_logprobs = entry
        .top()
        .iter()
        .take(requested_top_logprobs)
        .enumerate()
        .map(|(index, (_, logprob))| {
            let token = entry
                .alternative_text(index)?
                .map_or(selected_text, |text| text.as_str())
                .to_owned();
            Ok(ChatTopLogprob {
                bytes: token.as_bytes().to_vec(),
                token,
                logprob,
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(ChatTokenLogprob {
        bytes: token.as_bytes().to_vec(),
        token,
        logprob: entry.logprob(),
        top_logprobs,
    })
}

fn completion_logprobs(
    result: &GenerateResult,
    requested_top_logprobs: Option<usize>,
) -> anyhow::Result<Option<CompletionLogprobs>> {
    let Some(requested_top_logprobs) = requested_top_logprobs else {
        return Ok(None);
    };
    let logprobs = result
        .logprobs
        .as_ref()
        .context("engine did not return requested logprobs")?;
    if logprobs.len() != result.token_ids.len() {
        anyhow::bail!(
            "engine returned {} logprob records for {} generated tokens",
            logprobs.len(),
            result.token_ids.len()
        );
    }

    let mut tokens = Vec::with_capacity(logprobs.len());
    let mut token_logprobs = Vec::with_capacity(logprobs.len());
    let mut top_logprobs = Vec::with_capacity(logprobs.len());
    let mut text_offset = Vec::with_capacity(logprobs.len());
    let mut offset = 0;
    for (index, entry) in logprobs.iter().enumerate() {
        let token = logprobs.text_fragments().get(index).context("completion score lost its precommitted token text; preserve the engine probability capability")?.as_str().to_owned();
        text_offset.push(offset);
        offset += token.len();
        tokens.push(token);
        token_logprobs.push(entry.logprob());
        let selected_text = tokens.last().map(String::as_str).unwrap_or_default();
        let mut alternatives = std::collections::BTreeMap::<String, f32>::new();
        for (index, (_, score)) in entry.top().iter().take(requested_top_logprobs).enumerate() {
            let text = entry
                .alternative_text(index)?
                .map_or(selected_text, |text| text.as_str());
            alternatives
                .entry(text.to_owned())
                .and_modify(|previous| {
                    if score.total_cmp(previous).is_gt() {
                        *previous = score;
                    }
                })
                .or_insert(score);
        }
        // Legacy JSON keys cannot distinguish IDs with the same visible delta.
        // Keep the selected score for its key, even if a pending-byte candidate
        // collides with it. Other collisions retain the highest score.
        if let Some(score) = alternatives.get_mut(selected_text) {
            *score = entry.logprob();
        }
        top_logprobs.push(alternatives);
    }
    Ok(Some(CompletionLogprobs {
        tokens,
        token_logprobs,
        top_logprobs,
        text_offset,
    }))
}

async fn send_completion_logprob_chunks(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    response: (&str, u64, &str, usize),
    result: &GenerateResult,
    requested_top_logprobs: usize,
    stop_sequences: &[String],
) -> anyhow::Result<()> {
    let (id, created, model, choice_index) = response;
    let logprobs = completion_logprobs(result, Some(requested_top_logprobs))?
        .context("requested completion logprobs were not built")?;
    let prepared = result
        .logprobs
        .as_ref()
        .context("requested completion probabilities are unavailable from the selected executor")?;
    let visible_text =
        truncate_tokens_at_stop(prepared.text_fragments().as_slice(), stop_sequences);
    for (index, text) in visible_text.into_iter().enumerate() {
        send_completion_stream_chunk(
            tx,
            completion_chunk(
                id,
                created,
                model,
                choice_index,
                text,
                Some(CompletionLogprobs {
                    tokens: vec![logprobs.tokens[index].clone()],
                    token_logprobs: vec![logprobs.token_logprobs[index]],
                    top_logprobs: vec![logprobs.top_logprobs[index].clone()],
                    text_offset: vec![logprobs.text_offset[index]],
                }),
            ),
        )
        .await?;
    }
    Ok(())
}

async fn send_chat_logprob_chunks(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    response: (&str, u64, &str),
    result: &GenerateResult,
    requested_top_logprobs: usize,
    projection: &ChatProjection,
    sample: Option<nxrt_engine::GenerationTimings>,
) -> anyhow::Result<bool> {
    let (id, created, model) = response;
    let logprobs = chat_logprobs(result, Some(requested_top_logprobs))?
        .context("requested chat logprobs were not built")?;
    // Logprobs are per token, so the visible text is gated per token too: a
    // token inside a private channel contributes an empty string and keeps its
    // logprob entry aligned by index, rather than being dropped here.
    let prepare = || -> anyhow::Result<(Vec<String>, String)> {
        let mut gate = projection.start()?;
        let prepared = result
            .logprobs
            .as_ref()
            .context("requested chat probabilities are unavailable from the selected executor")?;
        let plain = prepared.text_fragments().as_slice();
        let mut reasoning = String::new();
        let mut text = Vec::with_capacity(result.token_ids.len());
        for plain in plain {
            let delta = gate.push_text(plain)?;
            text.push(delta.content);
        }
        let tail = gate.finish(&result.text)?;
        if let Some(last) = text.last_mut() {
            last.push_str(&tail.content);
        }
        reasoning.push_str(&tail.reasoning);
        Ok((text, reasoning))
    };
    let (stream_text, reasoning) = match prepare() {
        Ok(output) => output,
        Err(error) => {
            send_projection_error(tx, error).await?;
            return Ok(false);
        }
    };
    let last_visible = stream_text.iter().rposition(|text| !text.is_empty());
    if !reasoning.is_empty() {
        send_stream_chunk(
            tx,
            reasoning_chunk(id, created, model, reasoning)
                .with_timings(if last_visible.is_none() { sample } else { None }),
        )
        .await?;
    }
    let visible_text = stream_text;
    for (index, content) in visible_text.into_iter().enumerate() {
        send_stream_chunk(
            tx,
            content_chunk(
                id,
                created,
                model,
                content,
                Some(ChatLogprobs {
                    content: vec![logprobs.content[index].clone()],
                }),
            )
            .with_timings(if last_visible == Some(index) {
                sample
            } else {
                None
            }),
        )
        .await?;
    }
    Ok(true)
}

fn truncate_tokens_at_stop(
    tokens: &[nxrt_engine::Utf8Text],
    stop_sequences: &[String],
) -> Vec<String> {
    let text = tokens
        .iter()
        .map(|token| token.as_str())
        .collect::<String>();
    let cutoff = text_before_stop(&text, stop_sequences).len();
    let mut cursor = 0;
    let mut visible = Vec::new();
    for token in tokens {
        if cursor >= cutoff {
            if token.is_empty() && cutoff == text.len() {
                visible.push(String::new());
                continue;
            }
            break;
        }
        let mut end = (cutoff - cursor).min(token.len());
        while !token.is_char_boundary(end) {
            end -= 1;
        }
        visible.push(token[..end].to_string());
        cursor += token.len();
    }
    visible
}

fn finish_reason_label(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::MaxTokens
        | FinishReason::Length
        | FinishReason::IndentationLimit
        | FinishReason::PredictionTimeLimit => "length",
        FinishReason::EosToken | FinishReason::StopSequence { .. } => "stop",
        FinishReason::ToolCalls => "tool_calls",
        _ => "stop",
    }
}

#[cfg(test)]
mod finish_reason_tests {
    use super::*;

    #[test]
    fn openai_mapping_reports_model_probs_without_changing_rust_default() {
        let request:ChatCompletionRequest=serde_json::from_value(serde_json::json!({"model":"mapping-fixture",
            "messages":[{"role":"user","content":"hello"}],"temperature":0,"logprobs":true,"top_logprobs":5})).unwrap();
        let options = build_generate_options(&request, 1).unwrap();
        assert_eq!(options.logprob_source, nxrt_engine::LogprobSource::Model);
        assert_eq!(options.top_logprobs, Some(5));
        assert_eq!(
            GenerateOptions::default().logprob_source,
            nxrt_engine::LogprobSource::Processed
        );
    }

    #[test]
    fn tool_call_stop_maps_only_to_the_openai_tool_calls_label() {
        assert_eq!(finish_reason_label(&FinishReason::ToolCalls), "tool_calls");
    }
}

struct ToolCallDeltaContext<'a> {
    reasoning: Option<crate::sse::ChatCompletionChunk>,
    content: Option<nxrt_metadata::ToolContentParts>,
    finish_reason: &'a FinishReason,
    stop_sequences: &'a [String],
}

async fn send_tool_call_deltas(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    response: (&str, u64, &str),
    tool_calls: Vec<ChatMessageToolCall>,
    sample: Option<nxrt_engine::GenerationTimings>,
    per_token: bool,
    context: ToolCallDeltaContext<'_>,
) -> anyhow::Result<()> {
    let (id, created, model) = response;
    let (prefix, suffix) = context
        .content
        .map(|parts| {
            (
                (!parts.prefix.is_empty())
                    .then(|| content_chunk(id, created, model, parts.prefix, None)),
                (!parts.suffix.is_empty())
                    .then(|| content_chunk(id, created, model, parts.suffix, None)),
            )
        })
        .unwrap_or_default();
    crate::sse::send_measured_chat_deltas(
        tx,
        context
            .reasoning
            .into_iter()
            .chain(prefix)
            .chain(tool_call_delta_chunks(id, created, model, tool_calls))
            .chain(suffix),
        per_token.then_some(sample).flatten(),
    )
    .await?;
    send_stream_chunk(
        tx,
        crate::sse::done_chunk_with_stop(
            id,
            created,
            model,
            context.finish_reason,
            context.stop_sequences,
        )
        .with_timings(sample),
    )
    .await
}

fn completion_id() -> Result<String, ApiError> {
    crate::completion_control::new_id("chatcmpl-").map_err(Into::into)
}

fn text_completion_id() -> Result<String, ApiError> {
    crate::completion_control::new_id("cmpl-").map_err(Into::into)
}

#[cfg(test)]
mod prompt_rendering_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn audio_reasoning_fixture_declares_single_decoder_and_causal_wav_features() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let directory = nxrt_model_io::PipelineModelDirectory::load_if_declared(
            &root,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap()
        .expect("fixture must declare its typed workflow");
        let classification = nxrt_metadata::classify_workflow(&directory.spec.workflow);
        let decoder = classification
            .contracted_single_decoder()
            .expect("audio features must not disguise the decoder as an uncontracted composite");
        let abi = nxrt_metadata::decoder_abi(&directory.spec.workflow, decoder).unwrap();
        assert_eq!(abi.audio_features_input.as_deref(), Some("audio_features"));
        let setup = nxrt_engine::multimodal::load(&root, &nxrt_loader::OnnxLoadLimits::default())
            .unwrap()
            .expect("single-decoder topology must retain declared audio input setup");
        let spec = setup.multimodal.audio.unwrap();
        assert_eq!(spec.endpoint, "request.audio_features");
        assert_eq!(spec.feature_shape(), Some([1, 7, 4]));
        let limits = nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY
            .within_host(1024 * 1024)
            .unwrap();
        let mut means = Vec::new();
        for amplitude in [0.0, 0.5] {
            let samples: Vec<f32> = (0..512)
                .map(|i| amplitude * (i as f32 * 0.23).sin())
                .collect();
            let wav = nxrt_preprocess::audio::encode_wav_f32(&samples, 16000, 1).unwrap();
            let features = nxrt_engine::multimodal::preprocess_audio(&wav, &spec, limits).unwrap();
            assert_eq!(features.endpoint, spec.endpoint);
            assert_eq!(features.shape, [1, 7, 4]);
            assert_eq!(features.data.len(), 28);
            assert!(features.data.iter().all(|value| value.is_finite()));
            means.push(features.data.iter().sum::<f32>() / features.data.len() as f32);
        }
        assert!(means[0] < -9.0 && means[1] >= -9.0, "{means:?}");
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn audio_reasoning_single_decoder_handle_keeps_public_media_contract() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let state = crate::AppState::load_with_config(
            &root,
            Some("audio-reasoning".into()),
            ServerConfig {
                engine_config: nxrt_engine::EngineConfig {
                    decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                    native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let handle = state
            .registry
            .lookup_loaded("audio-reasoning")
            .unwrap()
            .unwrap();
        assert!(handle.engine.runtime_sampling);
        let audio = handle
            .multimodal
            .as_ref()
            .and_then(|spec| spec.audio.as_ref())
            .expect("a Native single decoder must retain its declared public audio feature port");
        assert_eq!(audio.endpoint, "request.audio_features");
        assert_eq!(audio.feature_shape(), Some([1, 7, 4]));
    }

    #[cfg(feature = "native-backend")]
    #[tokio::test]
    async fn audio_prompt_reasoning_defaults_use_declared_protocol_after_render() {
        use base64::Engine as _;
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/transcription_projected");
        let scratch = tempfile::tempdir().unwrap();
        for name in [
            "inference_metadata.yaml",
            "tokenizer.json",
            "model.onnx.textproto",
        ] {
            std::fs::copy(source.join(name), scratch.path().join(name)).unwrap();
        }
        let response_template = json!({"start_anchor":"hello","fields":{
            "reasoning_content":{"open":"tok22","close":"tok23"},"content":{}
        }});
        std::fs::write(
            scratch.path().join("tokenizer_config.json"),
            json!({"response_template":response_template}).to_string(),
        )
        .unwrap();
        std::fs::write(
            scratch.path().join("transcription_config.json"),
            json!({"version":1,"prompt_template":"hello tok22","prompt_conditioning":true,
                "response_template":response_template})
            .to_string(),
        )
        .unwrap();
        let config = ServerConfig {
            engine_config: nxrt_engine::EngineConfig {
                decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            reasoning_defaults: crate::ReasoningDefaults {
                budget: crate::ReasoningBudgetTokens::new(1).unwrap(),
                message: "tok24".into(),
            },
            ..Default::default()
        };
        let state = crate::AppState::load_with_config(
            scratch.path(),
            Some("audio-reasoning".into()),
            config.clone(),
        )
        .unwrap();
        let handle = state
            .registry
            .lookup_loaded("audio-reasoning")
            .unwrap()
            .unwrap();
        assert!(handle.chat_template.is_none());
        assert!(
            handle
                .response_template
                .as_ref()
                .unwrap()
                .has_reasoning_channel()
        );
        let wav = nxrt_preprocess::audio::encode_wav_f32(&[0.0; 256], 16000, 1).unwrap();
        let mut body = json!({"messages":[{"role":"user","content":[{"type":"input_audio",
            "input_audio":{"format":"wav","data":base64::engine::general_purpose::STANDARD.encode(wav)}}]}],"max_tokens":4});
        for fields in [
            json!({}),
            json!({"reasoning_budget_tokens":-1}),
            json!({"thinking_budget_tokens":-1}),
            json!({"reasoning_budget_tokens":0}),
            json!({"thinking_budget_tokens":2}),
            json!({"reasoning_budget_message":""}),
        ] {
            let mut value = body.clone();
            value
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            let request: ChatCompletionRequest = serde_json::from_value(value).unwrap();
            let prepared =
                prepare_audio_generate_request(&request, &handle, &config.runtime_config(), 4)
                    .unwrap();
            assert!(
                prepared.request.options.reasoning_budget.is_some(),
                "{fields}"
            );
            assert_eq!(prepared.response_prefix.as_deref(), Some("hello tok22"));
            assert!(
                matches!(prepared.request.prompt, GeneratePrompt::TokenIds(ref ids) if ids == &[4,22])
            );
        }
        let mut unrestricted = config.clone();
        unrestricted.reasoning_defaults.budget = crate::ReasoningBudgetTokens::new(-1).unwrap();
        let request: ChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        assert!(
            prepare_audio_generate_request(&request, &handle, &unrestricted.runtime_config(), 4)
                .unwrap()
                .request
                .options
                .reasoning_budget
                .is_none()
        );
        body["generation_prompt"] = json!("tok21");
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let error = prepare_audio_generate_request(&request, &handle, &config.runtime_config(), 4)
            .err()
            .expect("a conflicting assistant prefix must reject audio chat preparation");
        assert!(error.to_string().contains("generation_prompt"), "{error}");
    }

    #[test]
    fn declared_template_owns_prompt_special_tokens() {
        let tokenizer = Tokenizer::from_file(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        let template = ChatTemplate::from_source("hello");
        let request: ChatCompletionRequest =
            serde_json::from_value(json!({"messages":[{"role":"user","content":"hello"}]}))
                .unwrap();
        let prepared = prepare_generate_request(
            &request,
            &tokenizer,
            false,
            &context(&template, None),
            8,
            crate::state::ServerConfig::default().replay_buffer_bytes,
        )
        .unwrap();
        let expected = tokenizer
            .encode_with_options(
                "hello",
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .unwrap();
        assert_ne!(expected, tokenizer.encode("hello").unwrap());
        let GeneratePrompt::TokenIds(actual) = prepared.request.prompt else {
            panic!("rendered chat must be encoded once")
        };
        assert_eq!(actual, expected);
        assert_eq!(prepared.prompt_tokens, actual.len());
        assert_eq!(prepared.response_prefix.as_deref(), Some("hello"));
    }

    // A tool result reaches the template with the identity the caller sent, so
    // a tool-calling template can name the function it answers.
    #[test]
    fn typed_tool_references_reach_template_and_reject_plain_or_partial_prompt_paths() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({"messages":[{"role":"tool","tool_call_id":"original_call","content":[{"type":"text","text":"before"},{"type":"tool_reference","name":"lookup"},{"type":"text","text":"after"}]}]})).unwrap();
        assert!(request.has_tool_context() && request.has_tool_references());
        let message = template_message(&request.messages[0], None, None).unwrap();
        assert_eq!(message.tool_call_id.as_deref(), Some("original_call"));
        assert_eq!(
            serde_json::to_value(&message.content).unwrap(),
            json!([{"type":"text","text":"before"},{"type":"tool_reference","name":"lookup"},{"type":"text","text":"after"}])
        );
        assert!(
            build_prompt(&request)
                .unwrap_err()
                .to_string()
                .contains("tool_reference")
        );
        assert!(
            build_session_prompt(&request.messages, None)
                .unwrap_err()
                .to_string()
                .contains("tool_reference")
        );
        let partial: ChatCompletionRequest = serde_json::from_value(json!({"messages":[{"role":"assistant","content":[{"type":"text","text":"prefix"},{"type":"tool_reference","name":"lookup"}]}],"continue_final_message":true})).unwrap();
        assert!(
            partial
                .validate_continuation()
                .unwrap_err()
                .to_string()
                .contains("tool_reference")
        );
    }

    #[test]
    fn tool_result_identity_reaches_the_template() {
        let message: ChatMessage = serde_json::from_value(json!({
            "role": "tool",
            "content": "42",
            "tool_call_id": "call_0",
            "name": "get_weather"
        }))
        .unwrap();

        let rendered = template_message(&message, None, None).unwrap();

        assert_eq!(rendered.name.as_deref(), Some("get_weather"));
        assert_eq!(rendered.tool_call_id.as_deref(), Some("call_0"));
    }

    // Chat templates index `function.arguments` as a mapping, so the JSON
    // string OpenAI puts on the wire is decoded before rendering.
    #[test]
    fn assistant_tool_call_arguments_render_as_a_mapping() {
        let message: ChatMessage = serde_json::from_value(json!({
            "role": "assistant",
            "tool_calls": [{
                "id": "call_0",
                "type": "function",
                "function": {"name": "bash", "arguments": "{\"command\":\"ls\"}"}
            }, {
                "id": "call_1",
                "type": "function",
                "function": {"name": "echo", "arguments": "not json"}
            }]
        }))
        .unwrap();

        let rendered = template_message(&message, None, None).unwrap();
        let calls = rendered.tool_calls.expect("tool calls");

        assert_eq!(calls[0]["function"]["arguments"]["command"], "ls");
        assert_eq!(calls[1]["function"]["arguments"], "not json");
    }

    // A reasoning model's template reads the caller's effort; without it the
    // template stays on its own default, which is often maximal.
    /// A prompt context carrying only a template and an optional server-side
    /// effort default, which is all these cases vary.
    fn context<'a>(
        template: &'a ChatTemplate,
        default_reasoning_effort: Option<ReasoningEffort>,
    ) -> PromptContext<'a> {
        PromptContext {
            processor_validation: ProcessorValidation::Standalone,
            reasoning_defaults: None,
            chat_template: Some(template),
            response_template: None,
            tool_protocol: None,
            image_placeholder: None,
            generation_defaults: None,
            default_reasoning_effort,
        }
    }

    #[test]
    fn production_generate_preparation_uses_the_declared_atem_adapter() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "fixture",
            "messages": [{"role": "user", "content": "use weather"}],
            "tools": [{"type": "function", "function": {
                "name": "weather", "parameters": {"type": "object"}
            }}],
            "tool_choice": "required",
            "response_format": {"type": "json_object"}
        }))
        .expect("request");
        let protocol = ToolProtocol::from_declaration(&nxrt_metadata::ToolProtocolDeclaration {
            identity: "atem-xml".to_string(),
            version: "v1".to_string(),
        })
        .expect("declared ATEM adapter");
        let tokenizer_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).expect("fixture tokenizer");
        let prepared = prepare_generate_request(
            &request,
            &tokenizer,
            false,
            &PromptContext {
                processor_validation: ProcessorValidation::Standalone,
                reasoning_defaults: None,
                chat_template: None,
                response_template: None,
                tool_protocol: Some(&protocol),
                image_placeholder: None,
                generation_defaults: None,
                default_reasoning_effort: None,
            },
            DEFAULT_MAX_OUTPUT_TOKENS,
            crate::state::ServerConfig::default().replay_buffer_bytes,
        )
        .expect("production preparation");

        assert!(matches!(
            prepared.request.options.constraint,
            Some(GenerateConstraint::LarkCatalog { .. })
        ));
        assert_eq!(
            tool_protocol::request_policy(&request, Some(&protocol)).unwrap(),
            nxrt_engine::ToolCallPolicy::Required.with_parameter_schemas(
                std::collections::BTreeMap::from([(
                    "weather".to_string(),
                    json!({
                        "type": "object",
                        "x-guidance": {
                            "root_object_key_policy": {"min": 1, "max": 256}
                        }
                    }),
                )])
            )
        );
    }

    #[test]
    fn continuation_checks_the_selected_declared_parser_channel() {
        let template = ChatTemplate::from_source(
            "A[r]{{ messages[0].reasoning_content }}[/r]{{ messages[0].content }}Z",
        );
        let request:ChatCompletionRequest=serde_json::from_value(json!({"messages":[{"role":"assistant","reasoning_content":"old","content":"answer"}],"continue_final_message":"content"})).unwrap();
        let spec =
            response_template::ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{}
            }}))
            .unwrap();
        let mut context = context(&template, None);
        context.response_template = Some(&spec);
        assert_eq!(
            render_prompt(&request, &context).unwrap(),
            "A[r]old[/r]answer"
        );
        let mismatched =
            response_template::ResponseTemplate::compile(&json!({"start_anchor":"A","fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]"},"content":{"open":"[c]"}
            }}))
            .unwrap();
        context.response_template = Some(&mismatched);
        let error = render_prompt(&request, &context).unwrap_err().to_string();
        assert!(
            error.contains("field \"content\" open") && error.contains("active field is None"),
            "{error}"
        );
        let mut reasoning = request;
        reasoning.continue_final_message = crate::types::ChatContinuation::Reasoning;
        let dropping = ChatTemplate::from_source("A{{ messages[0].content }}Z");
        context.chat_template = Some(&dropping);
        let error = render_prompt(&reasoning, &context).unwrap_err().to_string();
        assert!(
            error.contains("exactly once") && error.contains("reasoning_content"),
            "{error}"
        );
    }

    #[test]
    fn assistant_continuation_removes_only_final_framing_and_proves_content_position() {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[{"role":"user","content":"café"},{"role":"assistant","content":" café  "}],
            "continue_final_message":true,"add_generation_prompt":false
        }))
        .unwrap();
        let template = ChatTemplate::from_source(
            "{% for message in messages %}[{{ message.role }}]{{ message.content | trim }}[end]{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}",
        );
        assert_eq!(
            render_prompt(&request, &context(&template, None)).unwrap(),
            "[user]café[end][assistant] café  "
        );
        let dropping = ChatTemplate::from_source(
            "{% for message in messages %}{% if message.role != 'assistant' %}{{ message.content }}{% endif %}{% endfor %}",
        );
        assert!(
            render_prompt(&request, &context(&dropping, None))
                .unwrap_err()
                .to_string()
                .contains("preserves the selected final assistant field exactly once")
        );
        let duplicated = ChatTemplate::from_source(
            "{% for message in messages %}{{ message.content }}{{ message.content }}{% endfor %}",
        );
        assert!(
            render_prompt(&request, &context(&duplicated, None))
                .unwrap_err()
                .to_string()
                .contains("exactly once")
        );
        let transforming = ChatTemplate::from_source(
            "{% for message in messages %}[{{ message.role }}]{{ message.content | upper }}[end]{% endfor %}",
        );
        assert!(
            render_prompt(&request, &context(&transforming, None))
                .unwrap_err()
                .to_string()
                .contains("preserved")
        );
        let builtin = PromptContext {
            processor_validation: ProcessorValidation::Standalone,
            reasoning_defaults: None,
            chat_template: None,
            response_template: None,
            tool_protocol: None,
            image_placeholder: None,
            generation_defaults: None,
            default_reasoning_effort: None,
        };
        assert_eq!(
            render_prompt(&request, &builtin).unwrap(),
            "<|user|>\ncafé\n<|assistant|>\n café  "
        );
    }

    #[test]
    fn off_and_xhigh_are_exact_template_values_and_override_server_defaults() {
        let template = ChatTemplate::from_source(
            "{{ reasoning_effort if reasoning_effort is not none else 'absent' }}|{{ reasoning_strength if reasoning_strength is not none else 'absent' }}",
        );
        for (wire, expected) in [
            ("off", "off|off"),
            ("xhigh", "xhigh|xhigh"),
            ("medium", "medium|medium"),
        ] {
            let request: ChatCompletionRequest=serde_json::from_value(json!({"model":"m","messages":[{"role":"user","content":"a"}],"reasoning_effort":wire})).unwrap();
            assert_eq!(
                render_prompt(&request, &context(&template, Some(ReasoningEffort::High))).unwrap(),
                expected
            );
        }
        let request: ChatCompletionRequest =
            serde_json::from_value(json!({"model":"m","messages":[{"role":"user","content":"a"}]}))
                .unwrap();
        assert_eq!(
            render_prompt(&request, &context(&template, Some(ReasoningEffort::Off))).unwrap(),
            "off|off"
        );
        assert_eq!(
            render_prompt(&request, &context(&template, None)).unwrap(),
            "absent|absent"
        );
    }
    #[test]
    fn reasoning_effort_reaches_the_template() {
        let template = ChatTemplate::from_source(
            "{{ reasoning_strength if reasoning_strength is defined and reasoning_strength else 'default' }}",
        );
        let request = |extra: serde_json::Value| -> ChatCompletionRequest {
            let mut body = json!({ "model": "m", "messages": [{"role": "user", "content": "hi"}] });
            let object = body.as_object_mut().unwrap();
            for (key, value) in extra.as_object().unwrap() {
                object.insert(key.clone(), value.clone());
            }
            serde_json::from_value(body).unwrap()
        };

        assert_eq!(
            render_prompt(
                &request(json!({ "reasoning_effort": "low" })),
                &context(&template, None),
            )
            .unwrap(),
            "low"
        );
        assert_eq!(
            render_prompt(&request(json!({})), &context(&template, None)).unwrap(),
            "default"
        );
    }

    // An agent client that never sends `reasoning_effort` would otherwise leave
    // the model on its own default and can burn a whole token budget thinking
    // without emitting an answer, so the operator can supply a floor. A client
    // that does ask still wins.
    #[test]
    fn server_default_reasoning_effort_fills_in_only_when_the_request_is_silent() {
        let template = ChatTemplate::from_source(
            "{{ reasoning_strength if reasoning_strength is defined and reasoning_strength else 'model-default' }}",
        );
        let request = |extra: serde_json::Value| -> ChatCompletionRequest {
            let mut body = json!({ "model": "m", "messages": [{"role": "user", "content": "hi"}] });
            let object = body.as_object_mut().unwrap();
            for (key, value) in extra.as_object().unwrap() {
                object.insert(key.clone(), value.clone());
            }
            serde_json::from_value(body).unwrap()
        };

        // Silent request takes the server default.
        assert_eq!(
            render_prompt(
                &request(json!({})),
                &context(&template, Some(ReasoningEffort::Low)),
            )
            .unwrap(),
            "low"
        );
        // An explicit request value outranks the server default.
        assert_eq!(
            render_prompt(
                &request(json!({ "reasoning_effort": "high" })),
                &context(&template, Some(ReasoningEffort::Low)),
            )
            .unwrap(),
            "high"
        );
        // No server default configured leaves the model on its own default.
        assert_eq!(
            render_prompt(&request(json!({})), &context(&template, None)).unwrap(),
            "model-default"
        );
    }
}

#[cfg(test)]
mod sampling_resolution_tests {
    use super::*;
    use serde_json::json;

    fn declared(do_sample: Option<bool>, temperature: Option<f32>) -> GenerationDefaults {
        GenerationDefaults {
            do_sample,
            temperature,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            num_beams: None,
            num_return_sequences: None,
            min_length: None,
            max_length: None,
            length_penalty: None,
            no_repeat_ngram_size: None,
            diversity_penalty: None,
            early_stopping: None,
        }
    }

    fn declared_top_k(top_k: usize) -> GenerationDefaults {
        GenerationDefaults {
            top_k: Some(top_k),
            ..declared(Some(true), None)
        }
    }

    fn chat_request(extra: serde_json::Value) -> ChatCompletionRequest {
        let mut body = json!({ "model": "m", "messages": [{"role": "user", "content": "hi"}] });
        let object = body.as_object_mut().unwrap();
        for (key, value) in extra.as_object().unwrap() {
            object.insert(key.clone(), value.clone());
        }
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn indentation_control_matches_pinned_numeric_bounds() {
        for (value, expected) in [
            (json!(null), 0),
            (json!(0), 0),
            (json!(-0.5), 0),
            (json!(2.9), 2),
            (json!(i32::MAX), i32::MAX as usize),
        ] {
            let request = chat_request(json!({"n_indent":value}));
            assert_eq!(
                build_generate_options(&request, 10).unwrap().minimum_indent,
                expected
            );
        }
        for value in [
            json!(-1),
            json!(-2.0),
            json!(2147483648_u64),
            json!("2"),
            json!(true),
            json!([]),
        ] {
            let error = serde_json::from_value::<ChatCompletionRequest>(
                json!({"messages":[],"n_indent":value}),
            )
            .unwrap_err();
            assert!(error.to_string().contains("n_indent"), "{error}");
            assert!(
                error.to_string().contains("0 through 2147483647"),
                "{error}"
            );
        }
    }

    #[test]
    fn prediction_time_limit_maps_wire_milliseconds_without_counting_disabled_values() {
        for milliseconds in [-1, 0, 1, i64::MAX] {
            let request = chat_request(json!({"t_max_predict_ms":milliseconds}));
            let expected =
                (milliseconds > 0).then(|| std::time::Duration::from_millis(milliseconds as u64));
            assert_eq!(
                build_generate_options(&request, 4)
                    .unwrap()
                    .max_prediction_time,
                expected
            );
        }
        for value in [json!(null), json!(0.5), json!(-1.9)] {
            let request = chat_request(json!({"t_max_predict_ms":value}));
            assert_eq!(
                build_generate_options(&request, 4)
                    .unwrap()
                    .max_prediction_time,
                None
            );
        }
        let request = chat_request(json!({"t_max_predict_ms":1.5}));
        assert_eq!(
            build_generate_options(&request, 4)
                .unwrap()
                .max_prediction_time,
            Some(std::time::Duration::from_millis(1))
        );
        for value in [
            json!(-2),
            json!(-2.1),
            json!(true),
            json!("1"),
            json!(u64::MAX),
        ] {
            let body = json!({"messages":[],"t_max_predict_ms":value});
            assert!(serde_json::from_value::<ChatCompletionRequest>(body).is_err());
        }
    }

    #[test]
    fn dynamic_temperature_controls_request_sampling_at_zero_base_temperature() {
        let request = chat_request(json!({"dynatemp_range":0.4,"dynatemp_exponent":2.0}));
        let mut options = build_generate_options(&request, 4).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared(Some(false), Some(0.8))),
            &chat_sampling_overrides(&request),
        );
        assert!(!options.greedy);
        assert_eq!(options.temperature, 0.8);
        assert_eq!(
            options.dynamic_temperature.unwrap(),
            nxrt_engine::DynamicTemperatureConfig {
                range: 0.4,
                exponent: 2.0
            }
        );
        let request = chat_request(json!({"temperature":0.0,"dynatemp_range":0.4}));
        let options = build_generate_options(&request, 4).unwrap();
        assert!(
            !options.selects_greedily(),
            "a positive dynamic interval can sample even when its base temperature is zero"
        );
    }

    // A silent chat request against a model that declares do_sample=true now
    // samples instead of being forced greedy — the server inherits the fix.
    #[test]
    fn silent_chat_request_honors_model_do_sample() {
        let request = chat_request(json!({}));
        let mut options = build_generate_options(&request, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        assert!(options.greedy, "the base chat default is greedy");
        options.resolve_sampling_defaults(
            Some(&declared(Some(true), Some(0.6))),
            &chat_sampling_overrides(&request),
        );
        assert!(!options.greedy, "model do_sample=true must disable greedy");
        assert_eq!(
            options.temperature, 0.6,
            "a silent request keeps the declared temperature"
        );
    }

    // An explicit sampling control keeps its meaning against a greedy model, and
    // temperature 0 still forces greedy regardless of the model.
    #[test]
    fn explicit_chat_controls_win_over_model() {
        let seeded = chat_request(json!({ "seed": 7 }));
        let mut options = build_generate_options(&seeded, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared(Some(false), None)),
            &chat_sampling_overrides(&seeded),
        );
        assert!(!options.greedy, "an explicit seed requests sampling");

        let cold = chat_request(json!({ "temperature": 0.0 }));
        let mut options = build_generate_options(&cold, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared(Some(true), Some(0.6))),
            &chat_sampling_overrides(&cold),
        );
        assert!(
            options.selects_greedily(),
            "temperature zero selects a point mass after preceding stages"
        );
    }

    // `top_k` is absent from the OpenAI schema, so a client that never mentions
    // it must not disable a model's declared top_k with the 0 sentinel.
    #[test]
    fn silent_chat_request_keeps_model_top_k() {
        let request = chat_request(json!({}));
        let mut options = build_generate_options(&request, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared_top_k(64)),
            &chat_sampling_overrides(&request),
        );
        assert_eq!(options.top_k, 64, "a silent request keeps declared top_k");

        let explicit = chat_request(json!({ "top_k": 5 }));
        let mut options = build_generate_options(&explicit, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared_top_k(64)),
            &chat_sampling_overrides(&explicit),
        );
        assert_eq!(options.top_k, 5, "an explicit top_k still wins");
        let disabled = chat_request(json!({ "top_k": 0 }));
        let mut options = build_generate_options(&disabled, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared_top_k(64)),
            &chat_sampling_overrides(&disabled),
        );
        assert_eq!(
            options.top_k, 0,
            "explicit zero must disable the model/preset default rather than look absent"
        );
    }

    // A silent completion request likewise adopts the model's declared regime.
    #[test]
    fn silent_completion_request_honors_model_do_sample() {
        let request: CompletionRequest =
            serde_json::from_value(json!({ "model": "m", "prompt": "hi" })).unwrap();
        let mut options = GenerateOptions {
            temperature: request.sampling.temperature.unwrap_or(NEUTRAL_SAMPLING),
            top_p: request.sampling.top_p.unwrap_or(NEUTRAL_SAMPLING),
            ..GenerateOptions::default()
        };
        assert!(options.greedy, "completions default to greedy");
        options.resolve_sampling_defaults(
            Some(&declared(Some(true), Some(0.6))),
            &chat_sampling_overrides(&request.sampling),
        );
        assert!(!options.greedy, "model do_sample=true must disable greedy");
        assert_eq!(
            options.temperature, 0.6,
            "a silent request keeps the declared temperature"
        );
    }

    // An agent client sends neither field, and the schema's documented 1.0
    // defaults used to be forwarded as the caller's choice, silently widening
    // every such model to its full distribution.
    #[test]
    fn a_silent_request_keeps_the_declared_temperature_and_top_p() {
        let silent = chat_sampling_overrides(&chat_request(json!({})));
        assert_eq!(silent.temperature, None);
        assert_eq!(silent.top_p, None);

        let explicit = chat_sampling_overrides(&chat_request(json!({
            "temperature": 0.2,
            "top_p": 0.5
        })));
        assert_eq!(explicit.temperature, Some(0.2));
        assert_eq!(explicit.top_p, Some(0.5));
    }

    // Zero temperature is still how OpenAI clients ask for determinism, and it
    // has to keep winning over a package that declares sampling.
    #[test]
    fn an_explicit_zero_temperature_still_selects_a_point_mass() {
        let request = chat_request(json!({ "temperature": 0.0 }));
        let mut options = build_generate_options(&request, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared(Some(true), Some(0.6))),
            &chat_sampling_overrides(&request),
        );

        assert!(
            options.selects_greedily(),
            "an explicit zero-temperature stage selects a point mass"
        );
        assert_eq!(options.temperature, 0.0);
    }

    // The subtle case the Option distinction exists for: a caller that sends the
    // schema's own default value (1.0) has still made an explicit choice, so it
    // must override a package that declares a different temperature — absent is
    // "no opinion", a sent 1.0 is an opinion that happens to equal the default.
    #[test]
    fn an_explicit_default_valued_temperature_still_overrides_the_package() {
        let request = chat_request(json!({ "temperature": 1.0 }));
        assert_eq!(
            chat_sampling_overrides(&request).temperature,
            Some(1.0),
            "an explicitly sent 1.0 is a choice, not absence"
        );
        let mut options = build_generate_options(&request, DEFAULT_MAX_OUTPUT_TOKENS).unwrap();
        options.resolve_sampling_defaults(
            Some(&declared(Some(true), Some(0.6))),
            &chat_sampling_overrides(&request),
        );
        assert_eq!(
            options.temperature, 1.0,
            "a caller's explicit 1.0 wins over the package's declared 0.6"
        );
    }
}

#[cfg(test)]
mod output_budget_tests {
    use super::*;
    use serde_json::json;

    fn request(budget: serde_json::Value) -> ChatCompletionRequest {
        let mut body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        });
        for (field, value) in budget.as_object().expect("budget fields") {
            body[field] = value.clone();
        }
        serde_json::from_value::<WireChatCompletionRequest>(body)
            .expect("request")
            .into_request()
    }

    // A reasoning model spends the same budget on thinking as on its answer, so
    // a client that names no budget must get the server's cap rather than a
    // small fixed default that truncates the turn mid-thought.
    #[test]
    fn an_unspecified_budget_is_the_server_cap() {
        assert_eq!(request(json!({})).output_budget(4096), 4096);
        assert_eq!(request(json!({})).requested_output_budget(), None);
    }

    // OpenAI deprecated max_tokens for chat and accepts only
    // max_completion_tokens for reasoning models, so the newer field wins.
    #[test]
    fn max_completion_tokens_supersedes_max_tokens() {
        let both = request(json!({"max_tokens": 16, "max_completion_tokens": 2048}));
        assert_eq!(both.output_budget(4096), 2048);
        assert_eq!(
            both.requested_output_budget(),
            Some(("max_completion_tokens", 2048))
        );
        assert_eq!(request(json!({"max_tokens": 16})).output_budget(4096), 16);
    }

    #[test]
    fn llama_prediction_budget_handles_sentinel_and_modern_field_precedence() {
        let unlimited = request(json!({"n_predict": -1.9, "max_tokens": 16}));
        assert_eq!(unlimited.requested_output_budget(), None);
        assert_eq!(unlimited.output_budget(128), 128);
        let modern = request(json!({"n_predict": "ignored", "max_completion_tokens": 2}));
        assert_eq!(
            modern.requested_output_budget(),
            Some(("max_completion_tokens", 2))
        );
        let null =
            request(json!({"max_completion_tokens": null, "n_predict": null, "max_tokens": 16}));
        assert_eq!(null.requested_output_budget(), Some(("max_tokens", 16)));
    }

    // The server cap bounds whatever the client asked for.
    #[test]
    fn the_server_cap_bounds_a_requested_budget() {
        assert_eq!(
            request(json!({"max_completion_tokens": 99_999})).output_budget(4096),
            4096
        );
    }

    // A rejection names the field the client actually sent, so the caller can
    // find it in its own request.
    #[test]
    fn a_rejected_budget_names_the_field_the_client_sent() {
        let config = nxrt_serving::RuntimeConfig {
            max_output_tokens: 128,
            ..Default::default()
        };
        let error = validate_request(&request(json!({"max_completion_tokens": 4096})), &config)
            .expect_err("over cap");
        assert!(
            error.message.contains("max_completion_tokens"),
            "{}",
            error.message
        );
        let error =
            validate_request(&request(json!({"max_tokens": 0})), &config).expect_err("zero");
        assert!(error.message.contains("max_tokens"), "{}", error.message);
        validate_request(&request(json!({})), &config).expect("an unspecified budget is valid");
    }

    // The cap-sized fallback is a ceiling, not a reservation: a short-context
    // model must still answer a request that named no budget, instead of
    // rejecting every one of them because cap plus prompt exceeds its context.
    #[test]
    fn an_unspecified_budget_yields_to_the_prompt() {
        let budget = admit_output_budget(&request(json!({})), 3000, 4096, Some(4096))
            .expect("an unspecified budget never rejects a prompt that fits");

        assert_eq!(budget, 1096);
    }

    // A caller that named a budget asked a question, and returning less than it
    // asked for would answer a different one, so it is told instead.
    #[test]
    fn a_requested_budget_that_does_not_fit_is_rejected() {
        let error = admit_output_budget(
            &request(json!({"max_completion_tokens": 2048})),
            3000,
            2048,
            Some(4096),
        )
        .expect_err("2048 requested tokens do not fit after a 3000 token prompt");

        assert!(error.to_string().contains("2048"), "{}", error);
    }

    // A prompt that fills the context leaves nothing to decode, which is a real
    // rejection rather than a budget of zero that would return an empty turn.
    #[test]
    fn a_prompt_that_fills_the_context_is_rejected() {
        let error = admit_output_budget(&request(json!({})), 4096, 4096, Some(4096))
            .expect_err("a full context leaves no room to decode");

        assert!(error.to_string().contains("4096"), "{}", error);
    }

    // Image expansion has to leave room for the response the caller reserved,
    // and an unnamed budget reserves nothing because it yields to the prompt.
    #[test]
    fn only_a_named_budget_reserves_room_for_expansion() {
        assert_eq!(reserved_output_tokens(&request(json!({})), 4096), 0);
        assert_eq!(
            reserved_output_tokens(&request(json!({"max_tokens": 512})), 4096),
            512
        );
    }
}

async fn send_stream_end(tx: &mpsc::Sender<Result<Event, Infallible>>) -> anyhow::Result<()> {
    tx.send(Ok(Event::default().data("[DONE]")))
        .await
        .context("stream receiver closed before terminal event")
}

async fn send_projection_error(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    error: anyhow::Error,
) -> anyhow::Result<()> {
    let body = ErrorResponse {
        error: ErrorBody {
            code: 500,
            message: format!(
                "response_template could not project generated output: {error:#}; check the declared delimiters and text fields"
            ),
            kind: "server_error",
        },
    };
    tx.send(Ok(Event::default()
        .event("error")
        .data(serde_json::to_string(&body)?)))
        .await
        .context("stream receiver closed before response-template error delivery")
}

async fn send_usage(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    (id, created, model): (&str, u64, &str),
    prompt_tokens: usize,
    completion_tokens: usize,
) -> anyhow::Result<()> {
    let data = serde_json::json!({
        "id": id, "object": "chat.completion.chunk", "created": created,
        "model": model, "choices": [], "usage": {
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens
        }
    });
    tx.send(Ok(Event::default().data(data.to_string())))
        .await
        .context("stream receiver closed before usage delivery")
}

#[cfg(test)]
mod completion_delivery_tests {
    use super::*;
    #[tokio::test]
    async fn failed_or_truncated_completion_delivery_never_claims_finished_usage() {
        let controls = crate::completion_control::CompletionControls::new(1);
        for explicit_error in [false, true] {
            let (source, events) = crate::driver::driver_event_channel(2);
            if explicit_error {
                source
                    .send(DriverEvent::Error(DriverFailure::internal(
                        "fixture forward failed; retry with a valid input",
                    )))
                    .await
                    .unwrap();
            }
            drop(source);
            let (tx, mut rx) = mpsc::channel(2);
            let delivery = deliver_completion(
                &tx,
                ("id", 1, "model", 3),
                StartedCompletion {
                    return_progress: false,
                    timings_per_token: false,
                    minimum_indent: 0,
                    _registration: controls
                        .register(
                            "id",
                            crate::completion_control::ActiveCompletion::unarmed("model"),
                        )
                        .unwrap(),
                    events,
                    prompt_tokens: 3,
                },
                None,
                &[],
                false,
            )
            .await
            .unwrap();
            let released = controls
                .register(
                    "id",
                    crate::completion_control::ActiveCompletion::unarmed("model"),
                )
                .unwrap();
            drop(released);
            let CompletionDelivery::Failed(error) = delivery else {
                panic!("unfinished source must fail instead of claiming completed usage");
            };
            assert!(error.message.contains(if explicit_error {
                "fixture forward"
            } else {
                "final result"
            }));
            assert!(
                rx.try_recv().is_err(),
                "an incomplete input must not publish a choice finish frame"
            );
        }
    }
    #[tokio::test]
    async fn disconnected_completion_delivery_releases_its_source_without_finishing() {
        let controls = crate::completion_control::CompletionControls::new(1);
        let (source, events) = crate::driver::driver_event_channel(2);
        let (tx, rx) = mpsc::channel(2);
        drop(rx);
        let delivery = deliver_completion(
            &tx,
            ("id", 1, "model", 0),
            StartedCompletion {
                return_progress: false,
                timings_per_token: false,
                minimum_indent: 0,
                _registration: controls
                    .register(
                        "id",
                        crate::completion_control::ActiveCompletion::unarmed("model"),
                    )
                    .unwrap(),
                events,
                prompt_tokens: 3,
            },
            None,
            &[],
            false,
        )
        .await
        .unwrap();
        assert!(matches!(delivery, CompletionDelivery::Disconnected));
        let released = controls
            .register(
                "id",
                crate::completion_control::ActiveCompletion::unarmed("model"),
            )
            .unwrap();
        drop(released);
        assert!(source.is_closed());
    }
}

#[cfg(test)]
mod measured_tool_delivery_tests {
    use super::*;
    use axum::body::to_bytes;

    #[tokio::test]
    async fn committed_tool_delivery_preserves_final_measurement_and_unset_absence() {
        let measured = nxrt_engine::GenerationTimings {
            speculative: None,
            prompt_tokens: 3,
            cached_prompt_tokens: 0,
            generated_tokens: 2,
            prompt_elapsed: std::time::Duration::from_millis(4),
            generation_elapsed: std::time::Duration::from_millis(5),
        };
        for sample in [None, Some(measured)] {
            for per_token in [false, true] {
                for (finish_reason, expected_finish, expected_stop) in [
                    (FinishReason::ToolCalls, "tool_calls", None),
                    (FinishReason::MaxTokens, "length", None),
                    (FinishReason::Length, "length", None),
                    (FinishReason::IndentationLimit, "length", None),
                    (FinishReason::PredictionTimeLimit, "length", None),
                    (FinishReason::EosToken, "stop", None),
                    (
                        FinishReason::StopSequence { index: 0 },
                        "stop",
                        Some("<end>"),
                    ),
                ] {
                    let stops = ["<end>".to_owned()];
                    let call: ChatMessageToolCall = serde_json::from_value(serde_json::json!({"id":"call1","type":"function","function":{"name":"lookup","arguments":"{}"}})).unwrap();
                    let (tx, mut rx) = mpsc::channel(8);
                    send_tool_call_deltas(
                        &tx,
                        ("x", 1, "m"),
                        vec![call],
                        sample,
                        per_token,
                        ToolCallDeltaContext {
                            reasoning: Some(reasoning_chunk("x", 1, "m", "think".into())),
                            content: None,
                            finish_reason: &finish_reason,
                            stop_sequences: &stops,
                        },
                    )
                    .await
                    .unwrap();
                    let mut events = Vec::new();
                    while let Ok(event) = rx.try_recv() {
                        events.push(event);
                    }
                    let response = Sse::new(tokio_stream::iter(events)).into_response();
                    let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
                    let values = std::str::from_utf8(&bytes)
                        .unwrap()
                        .lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                        .collect::<Vec<_>>();
                    assert_eq!(values.len(), 4);
                    assert!(
                        values[..2]
                            .iter()
                            .all(|value| value.get("timings").is_none())
                    );
                    assert_eq!(
                        values[2].get("timings"),
                        per_token
                            .then_some(sample)
                            .flatten()
                            .map(crate::timings::render)
                            .as_ref()
                    );
                    assert_eq!(values[3]["choices"][0]["finish_reason"], expected_finish);
                    assert_eq!(
                        values[3]["choices"][0]
                            .get("stop_sequence")
                            .and_then(serde_json::Value::as_str),
                        expected_stop
                    );
                    assert_eq!(
                        values[3].get("timings"),
                        sample.map(crate::timings::render).as_ref()
                    );
                }
            }
        }
    }
}

pub(super) fn validate_request(
    request: &ChatCompletionRequest,
    config: &nxrt_serving::RuntimeConfig,
) -> Result<(), ApiError> {
    nxrt_serving::prompt::validate_request_with_prefill(request, config.max_output_tokens, false)
        .map_err(Into::into)
}
