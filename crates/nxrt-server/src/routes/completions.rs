use super::*;
use crate::tool_protocol::{self, ToolOutputConstraint, ToolProtocol};
use nxrt_engine::response_template;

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
        super::prompt::PromptBatch::parse(prompt, state.config.max_completion_prompts)?;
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
    validate_completion_request(&first, &state.config)?;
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
    let prepare = |request: &CompletionRequest| -> Result<PreparedCompletion, ApiError> {
        let mut prepared = prepare_completion(request, &handle, &state.config)?;
        let prompt_tokens = prepared.prompt_tokens;
        admit_completion_output(
            &mut prepared,
            request,
            prompt_tokens,
            &state.config,
            handle.model_max_context,
        )?;
        if prepared.generation.options_mut().constraint.is_some()
            || prepared.generation.options_mut().reasoning_budget.is_some()
        {
            validate_request_processors(
                prepared.generation.options_mut(),
                &handle.tokenizer,
                ProcessorValidation::DriverOwnedBeforeSse,
            )
            .map_err(|error| {
                ApiError::invalid_request(format!("invalid completion constraint: {error:#}"))
            })?;
        }
        Ok(prepared)
    };
    let mut first_prepared = prepare(&first)?;
    let adapter_selection = first_prepared
        .generation
        .options_mut()
        .adapter_selection
        .clone();
    let mut rest = Vec::with_capacity(requests.len());
    for (index, request) in requests.into_iter().enumerate() {
        let mut prepared = prepare(&request).map_err(|error| ApiError {
            message: format!("prompt[{}]: {}", index + 1, error.message),
            ..error
        })?;
        prepared.generation.options_mut().adapter_selection = adapter_selection.clone();
        rest.push((request, prepared));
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
    let _model_lease = handle.acquire_lease();
    validate_embedding_request(&request, &handle.tokenizer)?;

    let adapter_selection = crate::lora::resolve_request(request.extensions.get("lora"), &handle)?;
    if adapter_selection
        .as_ref()
        .is_some_and(|selection| selection.rows.iter().any(|row| !row.is_empty()))
        && handle
            .engine
            .adapters
            .as_ref()
            .is_some_and(|state| !state.capabilities.embeddings)
    {
        return Err(ApiError::invalid_request(
            "adapter-aware embeddings require an embedding v1 workflow profile; declare profiles.<name>.outputs.embedding on this model",
        ));
    }
    let options = EmbeddingOptions {
        adapter_selection,
        ..Default::default()
    };
    let encoding_format = request.encoding_format;
    let model = request.model.clone();

    let inputs: Vec<Vec<u32>> = match request.input {
        EmbeddingInput::String(text) => {
            let tokens = handle
                .tokenizer
                .encode(&text)
                .map_err(|err| ApiError::internal(format!("input tokenization failed: {err}")))?;
            vec![tokens]
        }
        EmbeddingInput::Strings(texts) => {
            let mut all = Vec::with_capacity(texts.len());
            for text in &texts {
                let tokens = handle.tokenizer.encode(text).map_err(|err| {
                    ApiError::internal(format!("input tokenization failed: {err}"))
                })?;
                all.push(tokens);
            }
            all
        }
        EmbeddingInput::Tokens(tokens) => vec![tokens],
        EmbeddingInput::TokenArrays(arrays) => arrays,
    };

    let total_tokens: usize = inputs.iter().map(|ids| ids.len()).sum();

    let mut data = Vec::with_capacity(inputs.len());
    for (index, input_ids) in inputs.into_iter().enumerate() {
        let vector = handle
            .engine
            .embed(input_ids, options.clone())
            .await
            .map_err(|err| ApiError::internal(format!("embedding failed: {err:#}")))?;
        data.push(EmbeddingData {
            object: "embedding",
            embedding: EmbeddingVector::from_floats(vector, encoding_format),
            index,
        });
    }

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

fn validate_embedding_request(
    request: &EmbeddingRequest,
    tokenizer: &Tokenizer,
) -> Result<(), ApiError> {
    if request.dimensions == Some(0) {
        return Err(ApiError::invalid_request(
            "dimensions must be greater than zero",
        ));
    }

    let validate_tokens = |tokens: &[u32]| {
        if tokens.is_empty() {
            Err(ApiError::invalid_request(
                "embedding input must contain at least one token",
            ))
        } else {
            Ok(())
        }
    };
    match &request.input {
        EmbeddingInput::String(input) => {
            let tokens = tokenizer.encode(input).map_err(|err| {
                ApiError::invalid_request(format!("input tokenization failed: {err}"))
            })?;
            validate_tokens(&tokens)
        }
        EmbeddingInput::Strings(inputs) => {
            if inputs.is_empty() {
                return Err(ApiError::invalid_request(
                    "embedding input array must not be empty",
                ));
            }
            for input in inputs {
                let tokens = tokenizer.encode(input).map_err(|err| {
                    ApiError::invalid_request(format!("input tokenization failed: {err}"))
                })?;
                validate_tokens(&tokens)?;
            }
            Ok(())
        }
        EmbeddingInput::Tokens(tokens) => validate_tokens(tokens),
        EmbeddingInput::TokenArrays(inputs) => {
            if inputs.is_empty() {
                return Err(ApiError::invalid_request(
                    "embedding input array must not be empty",
                ));
            }
            for tokens in inputs {
                validate_tokens(tokens)?;
            }
            Ok(())
        }
    }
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
fn admit_completion_output(
    prepared: &mut PreparedCompletion,
    request: &CompletionRequest,
    prompt_tokens: usize,
    config: &ServerConfig,
    max_context: Option<usize>,
) -> Result<(), ApiError> {
    prepared.generation.options_mut().max_constraint_bytes = config.replay_buffer_bytes;
    prepared.generation.options_mut().max_new_tokens = admit_output_budget(
        &request.sampling,
        prompt_tokens,
        request.sampling.output_budget(config.max_output_tokens),
        max_context,
    )?;
    Ok(())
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
    handle: &ModelHandle,
    request: &CompletionRequest,
    mut prepared: PreparedCompletion,
    client_session_id: Option<&str>,
) -> Result<StartedCompletion, ApiError> {
    let conversational = conversational_session_id(&prepared.generation, client_session_id);
    let lease = lease_bound_session(handle, &state.sessions, conversational)?;
    let carried_tokens = carried_session_tokens(handle, lease.as_ref()).await?;
    let prompt_tokens = carried_tokens.attended + prepared.prompt_tokens;
    admit_completion_output(
        &mut prepared,
        request,
        prompt_tokens,
        &state.config,
        handle.model_max_context,
    )?;
    let registration = state.completion_controls.register_request(
        id,
        handle,
        &request.sampling,
        prepared.generation.options_mut(),
    )?;
    let session = open_session_after_admission(
        state,
        handle,
        conversational,
        lease,
        super::llama::selected_slot(&request.sampling)?,
    )
    .await?;
    let generation = submit_completion(
        handle,
        prepared.generation,
        session,
        crate::driver::GenerationDelivery::from_stream(request.sampling.stream),
        super::llama::selected_slot(&request.sampling)?,
    )
    .await?;
    await_driver_admission(generation.admission).await?;
    crate::metrics::add_prompt_tokens(carried_tokens.reprefilled + prepared.prompt_tokens);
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
    prepared: PreparedCompletion,
    client_session_id: Option<&str>,
) -> Result<CompletionResponse, ApiError> {
    let id = text_completion_id()?;
    let created = now_unix();
    let started =
        start_completion(state, &id, handle, &request, prepared, client_session_id).await?;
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
    first: (CompletionRequest, PreparedCompletion),
    rest: Vec<(CompletionRequest, PreparedCompletion)>,
    client_session_id: Option<String>,
) -> Result<Response, ApiError> {
    let is_batch = !rest.is_empty();
    let (request, prepared) = first;
    let ping = crate::SsePingInterval::resolve(&request.sampling, state.config.sse_ping_interval)?;
    let id = text_completion_id()?;
    let started = start_completion(
        &state,
        &id,
        &handle,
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
            let started = tokio::select! { biased; _=tx.closed()=>return Ok(()),started=start_completion(&state,&id,&handle,&request,prepared,None)=>started };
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
        validate_request(&request, &state.config)?;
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

struct PreparedChatInput {
    prepared: PreparedGenerateRequest,
    pipeline_input: Option<crate::driver::GenerationMedia>,
}

// Inference and token counting must prepare the same tokenizer prompt and media
// expansion. Only inference reserves output context or opens a session.
async fn prepare_chat_input(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &ServerConfig,
    has_session: bool,
    output_budget: usize,
    media_reservation: usize,
) -> Result<PreparedChatInput, ApiError> {
    tool_protocol::validate_request(
        request,
        handle.tool_protocol.as_ref(),
        handle.tool_protocol_metadata_path.as_deref(),
    )
    .map_err(|error| ApiError::invalid_request(error.to_string()))?;
    let image_urls = request.image_urls();
    let input_audio = request.input_audio();
    #[cfg(feature = "native-backend")]
    if let Some(model) = handle
        .prepared_model
        .as_ref()
        .filter(|model| model.has_windowed_image_worker())
        && !image_urls.is_empty()
    {
        let [url] = image_urls.as_slice() else {
            return Err(ApiError::invalid_request(
                "windowed CPU chat accepts one still image per request; split multiple images into separate requests",
            ));
        };
        if has_session || super::llama::selected_slot(request)?.is_some() || !input_audio.is_empty()
        {
            return Err(ApiError::invalid_request(
                "windowed CPU image chat requires a stateless, image-only conversation; omit the session or slot and remove audio attachments",
            ));
        }
        return prepare_windowed_chat_input(
            request,
            handle,
            config,
            model,
            url,
            output_budget,
            media_reservation,
        )
        .await;
    }
    nxrt_engine::multimodal::admit_attachments(
        handle.multimodal.as_ref(),
        &format!("model '{}'", handle.id),
        image_urls.len(),
        input_audio.len(),
    )
    .map_err(|err| ApiError::invalid_request(format!("{err:#}")))?;
    let span_contract = handle
        .multimodal
        .as_ref()
        .and_then(|m| m.vision.as_ref())
        .and_then(|v| v.structured_span())
        .filter(|_| !image_urls.is_empty());
    if span_contract.is_some() && has_session {
        return Err(ApiError::invalid_request(
            "structured image requests currently require the full stateless conversation; omit the persistent session header until media-span continuation is declared",
        ));
    }
    let placeholder = if span_contract.is_some() {
        None
    } else {
        positional_image_placeholder(request, handle)
    };
    let context = PromptContext {
        processor_validation: ProcessorValidation::DriverOwnedBeforeSse,
        reasoning_defaults: Some(&config.reasoning_defaults),
        chat_template: handle.chat_template.as_deref(),
        response_template: handle.response_template.as_ref(),
        tool_protocol: handle.tool_protocol.as_ref(),
        image_placeholder: placeholder.as_deref(),
        generation_defaults: handle.generation_defaults.as_ref(),
        default_reasoning_effort: config.default_reasoning_effort,
    };
    let (mut prepared, insertion) = if let Some(contract) = span_contract {
        let (before, after) = render_verified_image_chunks(request, &context).map_err(|e| {
            ApiError::invalid_request(format!("model image template contract: {e:#}"))
        })?;
        let after = contract.suffix_with_end_marker(&after);
        let mut ids = handle
            .tokenizer
            .encode_with_options(
                &before,
                nxrt_model_io::TokenizationOptions {
                    add_special: handle.chat_template.is_none(),
                    parse_special: true,
                },
            )
            .map_err(|e| ApiError::invalid_request(format!("tokenize image prefix chunk: {e}")))?;
        let insertion = ids.len();
        ids.extend(
            handle
                .tokenizer
                .encode_with_options(
                    &after,
                    nxrt_model_io::TokenizationOptions {
                        add_special: false,
                        parse_special: true,
                    },
                )
                .map_err(|e| {
                    ApiError::invalid_request(format!(
                        "tokenize image suffix chunk without duplicate BOS: {e}"
                    ))
                })?,
        );
        let maximum = nxrt_engine::multimodal::expansion_token_budget(
            handle.model_max_context,
            media_reservation,
        )
        .map_err(|e| ApiError::invalid_request(format!("image context admission: {e:#}")))?;
        let minimum_positions = ids
            .len()
            .checked_add(contract.fixed_feature_positions().unwrap_or(0))
            .context("image-expanded prompt position count overflow")
            .map_err(|e| ApiError::invalid_request(e.to_string()))?;
        if minimum_positions > maximum {
            return Err(ApiError::invalid_request(format!(
                "structured image prompt needs at least {minimum_positions} positions, above its {maximum}-position prompt budget; shorten the text or output budget",
            )));
        }
        let textual_prefill = format!("{before}{after}");
        let prepared = prepare_generate_request_with_prompt(
            request,
            &handle.tokenizer,
            &context,
            output_budget,
            config.replay_buffer_bytes,
            textual_prefill,
            ids,
        )
        .map_err(|e| {
            ApiError::invalid_request(format!("prepare actual structured image chunks: {e:#}"))
        })?;
        (prepared, Some(insertion))
    } else {
        (
            prepare_generate_request(
                request,
                &handle.tokenizer,
                has_session,
                &context,
                output_budget,
                config.replay_buffer_bytes,
            )
            .map_err(|err| {
                ApiError::invalid_request(format!("prompt preparation failed: {err:#}"))
            })?,
            None,
        )
    };
    if !input_audio.is_empty() && handle.chat_template.is_none() {
        prepared = prepare_audio_generate_request(request, handle, config, output_budget)?;
    }
    crate::lora::apply_request(request, handle, &mut prepared.request.options, has_session)?;
    prepared.request.options.max_constraint_bytes = config.replay_buffer_bytes;
    let mut pipeline_input = if !image_urls.is_empty() {
        Some(
            preprocess_chat_images(
                &image_urls,
                handle
                    .multimodal
                    .as_ref()
                    .and_then(|multimodal| multimodal.vision.as_ref())
                    .ok_or_else(|| {
                        ApiError::invalid_request(
                            "image input requires a model with a declared vision input",
                        )
                    })?,
                &mut prepared,
                handle.model_max_context,
                media_reservation,
                insertion,
            )
            .await?,
        )
    } else {
        None
    };
    if let Some(audio) = input_audio.first() {
        let audio = preprocess_chat_audio(audio, handle, config.max_decoded_audio_bytes).await?;
        pipeline_input = Some(match pipeline_input {
            Some(image) => image.combine(audio).map_err(|error| {
                ApiError::invalid_request(format!("combine declared media inputs: {error:#}"))
            })?,
            None => audio,
        });
    }
    Ok(PreparedChatInput {
        prepared,
        pipeline_input: pipeline_input.map(crate::driver::GenerationMedia::Tensors),
    })
}

#[cfg(feature = "native-backend")]
async fn prepare_windowed_chat_input(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &ServerConfig,
    model: &Arc<nxrt_engine::PreparedModel>,
    url: &str,
    output_budget: usize,
    media_reservation: usize,
) -> Result<PreparedChatInput, ApiError> {
    let template = model.chat_template().ok_or_else(|| {
        ApiError::invalid_request(
            "windowed CPU image chat requires the original decoder-owned chat template",
        )
    })?;
    let context = PromptContext {
        processor_validation: ProcessorValidation::DriverOwnedBeforeSse,
        reasoning_defaults: Some(&config.reasoning_defaults),
        chat_template: Some(template),
        response_template: handle.response_template.as_ref(),
        tool_protocol: handle.tool_protocol.as_ref(),
        image_placeholder: None,
        generation_defaults: handle.generation_defaults.as_ref(),
        default_reasoning_effort: config.default_reasoning_effort,
    };
    let render = |image| {
        render_prompt_with_messages(request, &context, |message| {
            use crate::types::{ChatMessageContent, ChatMessageContentPart};
            use nxrt_model_io::{TemplateContent, TemplateContentPart};
            let mut rendered = template_message(
                message,
                None,
                context.tool_protocol.map(|protocol| protocol.parsed()),
            )?;
            if let Some(ChatMessageContent::Parts(parts)) = &message.content
                && parts
                    .iter()
                    .any(|part| matches!(part, ChatMessageContentPart::ImageUrl { .. }))
            {
                rendered.content = TemplateContent::Parts(
                    parts
                        .iter()
                        .filter_map(|part| match part {
                            ChatMessageContentPart::Text { text } => {
                                Some(TemplateContentPart::Text { text: text.clone() })
                            }
                            ChatMessageContentPart::ToolReference { name } => {
                                Some(TemplateContentPart::ToolReference { name: name.clone() })
                            }
                            ChatMessageContentPart::ImageUrl { .. } if image => {
                                Some(TemplateContentPart::Image)
                            }
                            ChatMessageContentPart::ImageUrl { .. } => {
                                Some(TemplateContentPart::Text {
                                    text: String::new(),
                                })
                            }
                            ChatMessageContentPart::InputAudio { .. } => None,
                        })
                        .collect(),
                );
            }
            Ok(rendered)
        })
    };
    let invalid =
        |error| ApiError::invalid_request(format!("prepare windowed CPU image chat: {error:#}"));
    let prompt = render(true).map_err(invalid)?;
    let control = render(false).map_err(invalid)?;
    let limit = nxrt_engine::multimodal::expansion_token_budget(
        handle.model_max_context,
        media_reservation,
    )
    .map_err(invalid)?;
    let plan = model
        .prepare_windowed_chat_prompt(&prompt, &control, limit)
        .map_err(invalid)?;
    let mut prepared = prepare_generate_request_with_prompt(
        request,
        &handle.tokenizer,
        &context,
        output_budget,
        config.replay_buffer_bytes,
        prompt,
        plan.token_ids().to_vec(),
    )
    .map_err(invalid)?;
    crate::lora::apply_request(request, handle, &mut prepared.request.options, false)?;
    let encoded = crate::media_input::fetch_image(
        url,
        std::num::NonZeroUsize::new(crate::media_input::MAX_ENCODED_MEDIA_BYTES)
            .expect("positive encoded media limit"),
    )
    .await
    .map_err(invalid)?;
    let image = plan.bind_image(encoded).map_err(invalid)?;
    prepared.prompt_tokens = image.prompt_rows();
    Ok(PreparedChatInput {
        prepared,
        pipeline_input: Some(crate::driver::GenerationMedia::WindowedCpu(Box::new(image))),
    })
}

pub(super) async fn count_model_input_tokens(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &ServerConfig,
) -> Result<usize, ApiError> {
    validate_request(request, config)?;
    Ok(prepare_chat_input(request, handle, config, false, 1, 0)
        .await?
        .prepared
        .prompt_tokens)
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
    let output_budget = request.output_budget(state.config.max_output_tokens);
    let PreparedChatInput {
        prepared,
        pipeline_input,
    } = prepare_chat_input(
        &request,
        &handle,
        &state.config,
        client_session_id.is_some(),
        output_budget,
        reserved_output_tokens(&request, state.config.max_output_tokens),
    )
    .await?;
    // The conversation is counted before admission, because the tokens this
    // turn is prefilled with are the conversation plus the request. The session
    // itself is opened after, so a rejected request neither strands one nor
    // evicts somebody else's on its way in.
    // Taken before anything this request does can queue behind the turn it would
    // conflict with — including the carry read below, which is itself a command
    // to the worker running that turn.
    let lease = lease_bound_session(&handle, &state.sessions, client_session_id.as_deref())?;
    let carried_tokens = carried_session_tokens(&handle, lease.as_ref()).await?;
    let prompt_tokens = carried_tokens.attended + prepared.prompt_tokens;
    let output_budget = admit_output_budget(
        &request,
        prompt_tokens,
        output_budget,
        handle.model_max_context,
    )?;
    let projection = ChatProjection::new(
        &handle,
        &prepared,
        &request,
        state.config.replay_buffer_bytes,
    )?;
    projection.start().map_err(|error| {
        ApiError::invalid_request(format!("response prefix is invalid: {error:#}"))
    })?;
    let registration = state.completion_controls.register_request(
        &id,
        &handle,
        &request,
        &prepared.request.options,
    )?;
    let mut generation_request = prepared.request;
    generation_request.options.max_new_tokens = output_budget;
    generation_request.options.max_context = handle.model_max_context;
    let tool_call_policy = tool_protocol::request_policy(&request, handle.tool_protocol.as_ref())
        .map_err(|error| {
        ApiError::invalid_request(format!("admit declared tool call policy: {error}"))
    })?;
    let session_lookup = open_session_after_admission(
        &state,
        &handle,
        client_session_id.as_deref(),
        lease,
        super::llama::selected_slot(&request)?,
    )
    .await?;

    // The placement outlives the guard on purpose: the guard is moved into the
    // command that carries the turn, and the token count is read after that turn
    // has ended and released it.
    let session_for_count = session_lookup.as_ref().map(SessionLeaseGuard::placement);
    // One submission. The driver resolves how to execute it from the runtime it
    // owns, so this route no longer branches on which package shape was loaded.
    let generation = handle
        .engine
        .submit_generation(
            session_lookup,
            generation_request,
            tool_call_policy,
            pipeline_input,
            crate::driver::GenerationDelivery::from_stream(request.stream),
            super::llama::selected_slot(&request)?,
        )
        .await
        .map_err(map_generate_submit_error)?;
    let result = collect_generation_with_publications(generation.events)
        .await
        .map_err(generation_failure);
    drop(registration);
    crate::metrics::add_prompt_tokens(carried_tokens.reprefilled + prepared.prompt_tokens);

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
    let content = if handle
        .tool_protocol
        .as_ref()
        .is_some_and(|protocol| protocol.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1)
    {
        Some(output.content).filter(|text| !text.is_empty())
    } else if tool_calls.is_some() {
        handle
            .tool_protocol
            .as_ref()
            .map(|p| p.parsed().surrounding_content(&output.content))
            .transpose()
            .map_err(|error| {
                ApiError::internal(format!("project committed tool envelope content: {error}"))
            })?
            .flatten()
            .filter(|text| !text.is_empty())
    } else {
        Some(output.content)
    };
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
    let output_budget = request.output_budget(state.config.max_output_tokens);
    let PreparedChatInput {
        prepared,
        pipeline_input,
    } = prepare_chat_input(
        &request,
        &handle,
        &state.config,
        client_session_id.is_some(),
        output_budget,
        reserved_output_tokens(&request, state.config.max_output_tokens),
    )
    .await?;
    // Taken before anything this request does can queue behind the turn it would
    // conflict with — including the carry read below, which is itself a command
    // to the worker running that turn.
    let lease = lease_bound_session(&handle, &state.sessions, client_session_id.as_deref())?;
    let carried_tokens = carried_session_tokens(&handle, lease.as_ref()).await?;
    let prompt_tokens = carried_tokens.attended + prepared.prompt_tokens;
    let output_budget = admit_output_budget(
        &request,
        prompt_tokens,
        output_budget,
        handle.model_max_context,
    )?;
    let projection = ChatProjection::new(
        &handle,
        &prepared,
        &request,
        state.config.replay_buffer_bytes,
    )?;
    let initial_gate = projection.start().map_err(|error| {
        ApiError::invalid_request(format!("response prefix is invalid: {error:#}"))
    })?;
    let registration = state.completion_controls.register_request(
        &id,
        &handle,
        &request,
        &prepared.request.options,
    )?;
    let mut generation_request = prepared.request;
    generation_request.options.max_new_tokens = output_budget;
    generation_request.options.max_context = handle.model_max_context;
    let tool_call_policy = tool_protocol::request_policy(&request, handle.tool_protocol.as_ref())
        .map_err(|error| {
        ApiError::invalid_request(format!("admit declared tool call policy: {error}"))
    })?;
    let (tx, rx) = mpsc::channel(16);
    let session_lookup = open_session_after_admission(
        &state,
        &handle,
        client_session_id.as_deref(),
        lease,
        super::llama::selected_slot(&request)?,
    )
    .await?;
    // One submission. The driver resolves how to execute it from the runtime it
    // owns, so this route no longer branches on which package shape was loaded.
    let generation = handle
        .engine
        .submit_generation(
            session_lookup,
            generation_request,
            tool_call_policy,
            pipeline_input,
            crate::driver::GenerationDelivery::from_stream(request.stream),
            super::llama::selected_slot(&request)?,
        )
        .await
        .map_err(map_generate_submit_error)?;
    await_driver_admission(generation.admission).await?;
    let mut driver_rx = generation.events;
    crate::metrics::add_prompt_tokens(carried_tokens.reprefilled + prepared.prompt_tokens);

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

async fn preprocess_chat_audio(
    input: &InputAudio,
    handle: &ModelHandle,
    max_decoded_bytes: std::num::NonZeroUsize,
) -> Result<MultimodalInput, ApiError> {
    let bytes = crate::audio_input::decode_chat_audio(input)
        .map_err(|err| ApiError::invalid_request(format!("invalid audio input: {err:#}")))?;
    let spec = handle
        .multimodal
        .as_ref()
        .and_then(|multimodal| multimodal.audio.as_ref())
        .ok_or_else(|| {
            ApiError::invalid_request("audio input requires a model with a declared audio input")
        })?;
    let limits = crate::audio_input::decode_limits(handle, max_decoded_bytes)
        .await
        .map_err(|error| ApiError::invalid_request(format!("audio memory admission: {error:#}")))?;
    MultimodalInput::from_audio_bytes(spec, &bytes, limits)
        .map_err(|err| ApiError::invalid_request(format!("invalid audio input: {err:#}")))
}

async fn preprocess_chat_images(
    image_urls: &[String],
    spec: &nxrt_engine::multimodal::VisionInputSpec,
    prepared: &mut PreparedGenerateRequest,
    model_max_context: Option<usize>,
    max_tokens: usize,
    insertion: Option<usize>,
) -> Result<MultimodalInput, ApiError> {
    let max_prompt_tokens =
        nxrt_engine::multimodal::expansion_token_budget(model_max_context, max_tokens)
            .map_err(|err| ApiError::invalid_request(format!("{err:#}")))?;
    let images = crate::media_input::fetch_images(image_urls)
        .await
        .map_err(|err| ApiError::invalid_request(format!("invalid image input: {err:#}")))?;
    if let Some(contract) = spec.structured_span() {
        let insertion = insertion.ok_or_else(|| {
            ApiError::invalid_request(
                "prepared image input lost its verified structured template boundary",
            )
        })?;
        let mut images = images.into_iter();
        let image = images.next().ok_or_else(|| {
            ApiError::invalid_request("structured image binding requires one encoded image")
        })?;
        if images.next().is_some() {
            return Err(ApiError::invalid_request(
                "structured paired image workflow accepts exactly one image per request",
            ));
        }
        let features = contract
            .feature_positions_for(&image)
            .map_err(|e| ApiError::invalid_request(format!("resolve image feature grid: {e:#}")))?;
        let positions = prepared
            .prompt_tokens
            .checked_add(features)
            .ok_or_else(|| {
                ApiError::invalid_request("image-expanded prompt position count overflow")
            })?;
        if positions > max_prompt_tokens {
            return Err(ApiError::invalid_request(format!(
                "structured image prompt needs {positions} positions including {features} image features, above its {max_prompt_tokens}-position budget; shorten the text or output budget, or use a smaller image"
            )));
        }
        prepared.prompt_tokens = positions;
        return MultimodalInput::from_structured_image(spec, image, insertion)
            .map_err(|e| ApiError::invalid_request(format!("bind structured image span: {e:#}")));
    }
    let GeneratePrompt::TokenIds(mut token_ids) = std::mem::replace(
        &mut prepared.request.prompt,
        GeneratePrompt::TokenIds(Vec::new()),
    ) else {
        return Err(ApiError::internal(
            "What: image placeholder expansion received an untokenized prompt. Why: the server preprocessing order was violated. How: tokenize before preprocessing and expansion.",
        ));
    };
    let input = MultimodalInput::from_images(spec, &images, &mut token_ids, max_prompt_tokens)
        .map_err(|err| ApiError::invalid_request(format!("invalid image input: {err:#}")))?;
    prepared.prompt_tokens = token_ids.len();
    prepared.request.prompt = GeneratePrompt::TokenIds(token_ids);
    Ok(input)
}

fn prepare_audio_generate_request(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    config: &ServerConfig,
    output_budget: usize,
) -> Result<PreparedGenerateRequest, ApiError> {
    let tokenizer = &handle.tokenizer;
    let mut options = build_generate_options_with_tokenizer(request, tokenizer, output_budget)
        .map_err(|error| {
            ApiError::invalid_request(format!("invalid audio generation controls: {error:#}"))
        })?;
    let contract = handle.multimodal.as_ref().and_then(|specs|specs.audio.as_ref())
        .and_then(|audio|audio.transcription()).ok_or_else(||ApiError::invalid_request("audio-only generation requires transcription_config.json with a declared decoder prompt; author the package contract"))?;
    let conditioning = request
        .messages
        .iter()
        .filter_map(|message| message.content.as_ref())
        .map(|content| content.text())
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>();
    if !conditioning.is_empty()
        && (request.messages.len() != 1 || request.messages[0].role != "user")
    {
        return Err(ApiError::invalid_request(
            "audio-only transcription prompting cannot interpret multi-turn text/role history; declare a chat_template for multimodal conversation or use /v1/audio/transcriptions prompt conditioning",
        ));
    }
    let rendered = contract
        .render(
            tokenizer,
            None,
            conditioning.first().map(String::as_str),
            nxrt_engine::transcription::generative::PromptLimits {
                max_input_tokens: config.max_transcription_input_tokens,
                template: nxrt_model_io::TemplateLimits {
                    max_output_bytes: config.max_transcription_prompt_bytes,
                    max_operations: config.max_transcription_template_operations,
                },
                max_text_bytes: config.max_transcription_text_bytes,
            },
        )
        .map_err(|error| {
            ApiError::invalid_request(format!("prepare audio decoder prompt: {error:#}"))
        })?;
    crate::reasoning_request::ReasoningRequest::extract(request)
        .map(|controls| {
            controls.with_defaults(
                &config.reasoning_defaults,
                crate::reasoning_request::DefaultsContext::Chat,
            )
        })
        .and_then(|controls| {
            controls.apply(
                &mut options,
                tokenizer,
                nxrt_engine::reasoning::BudgetContext::Chat {
                    template: handle.response_template.as_deref(),
                    prompt: &rendered.text,
                },
            )
        })
        .map_err(|error| {
            ApiError::invalid_request(format!("invalid audio reasoning controls: {error:#}"))
        })?;
    if options.reasoning_budget.is_some() {
        validate_request_processors(
            &options,
            tokenizer,
            ProcessorValidation::DriverOwnedBeforeSse,
        )
        .map_err(|error| {
            ApiError::invalid_request(format!("invalid audio reasoning protocol: {error:#}"))
        })?;
    }
    if let Some(template) = &handle.response_template {
        options.response_projection = Some(
            nxrt_engine::response_template::ResponseProjection::resolve(
                template.clone(),
                rendered.text.clone(),
                config.replay_buffer_bytes,
                Some(tokenizer),
            )
            .map_err(|error| {
                ApiError::invalid_request(format!(
                    "prepare audio chat response projection: {error:#}"
                ))
            })?,
        );
    }
    let token_ids = rendered.token_ids;
    let prompt_tokens = token_ids.len();
    Ok(PreparedGenerateRequest {
        response_prefix: Some(rendered.text),
        request: GenerateRequest {
            prompt: GeneratePrompt::TokenIds(token_ids),
            options,
        },
        prompt_tokens,
    })
}

pub(super) fn validate_request(
    request: &ChatCompletionRequest,
    config: &ServerConfig,
) -> Result<(), ApiError> {
    validate_request_with_prefill(request, config, false)
}

pub(super) fn validate_request_with_prefill(
    request: &ChatCompletionRequest,
    config: &ServerConfig,
    prefill_only: bool,
) -> Result<(), ApiError> {
    if request.messages.is_empty() {
        return Err(ApiError::invalid_request("messages must not be empty"));
    }
    if let Some((field, requested)) = request.requested_output_budget() {
        if requested == 0 && !prefill_only {
            return Err(ApiError::invalid_request(format!(
                "{field} must be greater than zero"
            )));
        }
        if requested > config.max_output_tokens {
            return Err(ApiError::invalid_request(format!(
                "{field} must be less than or equal to the server cap of {}",
                config.max_output_tokens
            )));
        }
    }
    validate_sampling_range(request.temperature, "temperature")?;
    for (field, value) in [
        ("dynatemp_range", request.dynatemp_range),
        ("dynatemp_exponent", request.dynatemp_exponent),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(ApiError::invalid_request(format!(
                "{field} must be finite and non-negative"
            )));
        }
    }
    if !(request.temperature.unwrap_or(NEUTRAL_SAMPLING) + request.dynatemp_range).is_finite() {
        return Err(ApiError::invalid_request(
            "temperature + dynatemp_range must be finite; reduce the requested range",
        ));
    }
    if !request.top_n_sigma.is_finite() {
        return Err(ApiError::invalid_request(
            "top_n_sigma must be finite; use a non-positive value to disable it",
        ));
    }
    nxrt_engine::AdaptivePConfig {
        target: request.adaptive_target,
        decay: request.adaptive_decay,
    }
    .validate()
    .map_err(|error| ApiError::invalid_request(error.to_string()))?;
    validate_sampling_range(request.top_p, "top_p")?;
    if !request.min_p.is_finite() || !(0.0..=1.0).contains(&request.min_p) {
        return Err(ApiError::invalid_request(
            "min_p must be finite and between 0 and 1",
        ));
    }
    if !request.top_a.is_finite() || !(0.0..=1.0).contains(&request.top_a) {
        return Err(ApiError::invalid_request(
            "top_a must be finite and between 0 and 1",
        ));
    }
    if !request.typical_p.is_finite() || !(0.0..=1.0).contains(&request.typical_p) {
        return Err(ApiError::invalid_request(
            "typ_p must be finite and between 0 and 1",
        ));
    }
    request
        .repetition_penalty()
        .map_err(|error| ApiError::invalid_request(error.to_string()))?;
    if !request.frequency_penalty.is_finite() {
        return Err(ApiError::invalid_request(
            "frequency_penalty must be finite",
        ));
    }
    if !request.presence_penalty.is_finite() {
        return Err(ApiError::invalid_request("presence_penalty must be finite"));
    }
    if !request.dry_multiplier.is_finite() || request.dry_multiplier < 0.0 {
        return Err(ApiError::invalid_request(
            "dry_multiplier must be finite and non-negative",
        ));
    }
    if !request.dry_base.is_finite() || request.dry_base < 1.0 {
        return Err(ApiError::invalid_request(
            "dry_base must be finite and at least 1",
        ));
    }
    if request.dry_allowed_length == 0 {
        return Err(ApiError::invalid_request(
            "dry_allowed_length must be greater than zero",
        ));
    }
    if request.mirostat > 2 {
        return Err(ApiError::invalid_request("mirostat must be 0, 1, or 2"));
    }
    if !request.mirostat_tau.is_finite() || request.mirostat_tau <= 0.0 {
        return Err(ApiError::invalid_request(
            "mirostat_tau must be finite and greater than zero",
        ));
    }
    if !request.mirostat_eta.is_finite() || request.mirostat_eta <= 0.0 {
        return Err(ApiError::invalid_request(
            "mirostat_eta must be finite and greater than zero",
        ));
    }
    if !request.xtc_probability.is_finite() || !(0.0..=1.0).contains(&request.xtc_probability) {
        return Err(ApiError::invalid_request(
            "xtc_probability must be finite and between 0 and 1",
        ));
    }
    if !request.xtc_threshold.is_finite() || !(0.0..=1.0).contains(&request.xtc_threshold) {
        return Err(ApiError::invalid_request(
            "xtc_threshold must be finite and between 0 and 1",
        ));
    }
    if request
        .top_logprobs
        .is_some_and(|count| count > MAX_CHAT_TOP_LOGPROBS)
    {
        return Err(ApiError::invalid_request(format!(
            "top_logprobs must be between 0 and {MAX_CHAT_TOP_LOGPROBS}"
        )));
    }
    if request.top_logprobs.is_some() && !request.logprobs {
        return Err(ApiError::invalid_request(
            "top_logprobs requires logprobs to be true",
        ));
    }
    validate_tool_choice(request)?;
    Ok(())
}

fn validate_completion_request(
    request: &CompletionRequest,
    config: &ServerConfig,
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

/// The response budget this request may actually decode with, once the final
/// prompt length is known.
///
/// A caller that named a budget is told when it does not fit, because quietly
/// returning less than it asked for answers a question it did not ask. A caller
/// that named none asked for whatever fits, so its budget shrinks to the
/// context the prompt left behind rather than turning into a rejection — the
/// server's cap is a ceiling on generosity, not a reservation the caller made.
pub(super) fn admit_output_budget(
    request: &ChatCompletionRequest,
    prompt_tokens: usize,
    budget: usize,
    model_max_context: Option<usize>,
) -> Result<usize, ApiError> {
    if request.requested_output_budget().is_some() {
        enforce_context_cap(prompt_tokens, budget, model_max_context)?;
        return Ok(budget);
    }
    let Some(model_max_context) = model_max_context else {
        return Ok(budget);
    };
    let remaining = model_max_context
        .checked_sub(prompt_tokens)
        .filter(|remaining| *remaining > 0)
        .ok_or_else(|| {
            ApiError::invalid_request(format!(
                "What: request admission exceeded the model context limit. \
                 Why: final prefill length ({prompt_tokens}) after placeholder expansion leaves no room to decode within {model_max_context}. \
                 How: shorten the prompt or reduce the image count/expansion size."
            ))
        })?;
    Ok(budget.min(remaining))
}

/// Tokens the caller explicitly reserved for its response, which is what image
/// placeholder expansion must leave free. An unnamed budget reserves nothing,
/// because it yields to whatever the prompt turns out to need.
fn reserved_output_tokens(request: &ChatCompletionRequest, cap: usize) -> usize {
    request
        .requested_output_budget()
        .map_or(0, |_| request.output_budget(cap))
}

fn enforce_context_cap(
    prompt_tokens: usize,
    max_tokens: usize,
    model_max_context: Option<usize>,
) -> Result<(), ApiError> {
    let Some(model_max_context) = model_max_context else {
        return Ok(());
    };
    let total = prompt_tokens
        .checked_add(max_tokens)
        .ok_or_else(|| {
            ApiError::invalid_request(
                "What: request admission length overflowed. Why: final prefill length plus max_tokens does not fit usize. How: reduce the prompt, image expansion size, or max_tokens.",
            )
        })?;
    if total > model_max_context {
        return Err(ApiError::invalid_request(format!(
            "What: request admission exceeded the model context limit. \
             Why: final prefill length ({prompt_tokens}) after placeholder expansion plus max_tokens ({max_tokens}) is {total}, above {model_max_context}. \
             How: reduce the prompt, image count/expansion size, or max_tokens."
        )));
    }
    Ok(())
}

fn validate_tool_choice(request: &ChatCompletionRequest) -> Result<(), ApiError> {
    let Some(tool_choice) = &request.tool_choice else {
        return Ok(());
    };
    match tool_choice {
        ToolChoice::Mode(ToolChoiceMode::Required) => {
            if !request
                .tools
                .as_ref()
                .is_some_and(|tools| tools.iter().any(|tool| tool.kind == "function"))
            {
                return Err(ApiError::invalid_request(
                    "tool_choice required requires at least one function tool",
                ));
            }
        }
        ToolChoice::Specific(choice) => {
            if choice.kind != "function" {
                return Err(ApiError::invalid_request(
                    "specific tool_choice type must be function",
                ));
            }
            if !request.tools.as_ref().is_some_and(|tools| {
                tools.iter().any(|tool| {
                    tool.kind == "function" && tool.function.name == choice.function.name
                })
            }) {
                return Err(ApiError::invalid_request(format!(
                    "tool_choice function '{}' was not provided in tools",
                    choice.function.name
                )));
            }
        }
        ToolChoice::Mode(ToolChoiceMode::Auto | ToolChoiceMode::None) => {}
    }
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

/// Take this turn's exclusive lease on an already-bound session, before the
/// request does anything a busy session would make it wait for.
///
/// This is the first thing a session-bearing request does, and deliberately so.
/// Everything below it — reading the conversation's carry, charging admission,
/// building a command, enqueuing it — either round-trips to the worker that is
/// still running the turn in flight, or occupies a slot behind it. A refusal
/// decided after any of that would arrive as a slow 200's worth of waiting
/// followed by a 409, which is not what refusing means.
///
/// A client id that names no session yet takes no lease here, because there is
/// no conversation to overlap with. That turn's lease is taken where the
/// session is opened, by [`open_session_after_admission`].
fn lease_bound_session(
    handle: &ModelHandle,
    sessions: &SessionRegistry,
    client_session_id: Option<&str>,
) -> Result<Option<SessionLeaseGuard>, ApiError> {
    let Some(client_id) = client_session_id else {
        return Ok(None);
    };
    let Some(binding) = sessions.get(client_id).map_err(session_registry_failure)? else {
        return Ok(None);
    };
    ensure_session_belongs_to_model(handle, &binding, client_id)?;
    sessions
        .acquire(binding, client_id)
        .map(Some)
        .map_err(package_execution_failure)
}

/// Refuse a session id that names a conversation inside a *different* model.
///
/// A binding is a model plus a placement, and a placement means nothing outside
/// the engine that issued it: every engine numbers its sessions from its own
/// counter, so model B's engine almost certainly has a session with model A's
/// session's id, holding an unrelated conversation. Continuing A's session on B
/// would therefore not fail — it would silently generate into whatever B had
/// there, and write the result back over it.
///
/// The refusal is a 409 because the request is well formed and the session is
/// real; what conflicts is the pairing. Sending the same request to the model
/// the session belongs to succeeds.
fn ensure_session_belongs_to_model(
    handle: &ModelHandle,
    binding: &ModelSessionPlacement,
    client_id: &str,
) -> Result<(), ApiError> {
    handle
        .engine
        .validate_session_binding(binding)
        .map_err(|error| ApiError::conflict(format!("session {client_id}: {error:#}")))
}

/// What the session contributes to context accounting and prefill work, without
/// opening a session.
///
/// A session is deliberately *not* created here. A request that then fails
/// admission would leave an engine session nobody uses, and — once the registry
/// is full — would evict and close another client's live conversation on its way
/// in. The session is opened after admission, by the submit path.
///
/// Read under this turn's lease rather than through a second registry lookup:
/// the carry is what the next prompt is built against, so reading it from a
/// conversation another turn is rewriting would misreport the prompt this turn
/// is actually charged for.
async fn carried_session_tokens(
    handle: &ModelHandle,
    lease: Option<&SessionLeaseGuard>,
) -> Result<nxrt_engine::SessionPrefillCarry, ApiError> {
    let Some(lease) = lease else {
        return Ok(nxrt_engine::SessionPrefillCarry::default());
    };
    handle
        .engine
        .session_prefill_carry(lease.placement())
        .await
        .map_err(|err| ApiError::internal(format!("session prefill carry failed: {err}")))
}

/// Open the client's session once the request has been admitted, and hold its
/// lease for the turn.
///
/// `held` is the lease already taken for a session that was bound when the
/// request arrived; it is passed straight through, because a turn takes its
/// session's lease exactly once.
async fn open_session_after_admission(
    state: &AppState,
    handle: &ModelHandle,
    client_session_id: Option<&str>,
    held: Option<SessionLeaseGuard>,
    worker: Option<crate::worker::WorkerId>,
) -> Result<Option<SessionLeaseGuard>, ApiError> {
    if let Some(lease) = held {
        ensure_slot_matches(worker, lease.placement().worker)?;
        return Ok(Some(lease));
    }
    match client_session_id {
        Some(client_id) => get_or_create_session(state, handle, client_id, worker)
            .await
            .map(Some),
        None => Ok(None),
    }
}

/// The session id a completion should be accounted and submitted under.
///
/// A fill-in-the-middle completion is not a turn in a conversation: the FIM
/// submit path takes no session at all. Opening one for it would claim an LRU
/// slot — closing another client's live conversation once the registry is full —
/// for a request that never touches it, and would charge that conversation's
/// tokens to a prefill FIM does not perform.
fn conversational_session_id<'a>(
    generation: &CompletionGeneration,
    client_session_id: Option<&'a str>,
) -> Option<&'a str> {
    match generation {
        CompletionGeneration::Plain(_) => client_session_id,
        CompletionGeneration::Fim { .. } => None,
    }
}

/// Bind the client id to a session and take this turn's lease on it.
///
/// Returns the guard rather than the placement, so a caller cannot hold a
/// session id it has not proved it may take a turn on.
fn ensure_slot_matches(
    selected: Option<crate::worker::WorkerId>,
    owner: crate::worker::WorkerId,
) -> Result<(), ApiError> {
    if selected.is_some_and(|worker| worker != owner) {
        return Err(ApiError::invalid_request(format!(
            "id_slot={} conflicts with session owner slot {}; retain its slot or start a new session",
            selected.unwrap().index(),
            owner.index()
        )));
    }
    Ok(())
}

async fn get_or_create_session(
    state: &AppState,
    handle: &ModelHandle,
    client_id: &str,
    worker: Option<crate::worker::WorkerId>,
) -> Result<SessionLeaseGuard, ApiError> {
    let sessions = &state.sessions;
    // Bound in the window since the request last looked: this is another
    // request's session now, and taking a turn on it is subject to its lease.
    if let Some(binding) = sessions.get(client_id).map_err(session_registry_failure)? {
        ensure_session_belongs_to_model(handle, &binding, client_id)?;
        ensure_slot_matches(worker, binding.placement().worker)?;
        return sessions
            .acquire(binding, client_id)
            .map_err(package_execution_failure);
    }

    let opened = handle
        .engine
        .create_session_on(worker)
        .await
        .map_err(session_create_failure)?;
    let binding = handle.engine.binding(opened);
    // Nothing else can name a session this request has not published yet, so
    // this cannot conflict — and taking it here means the session is leased
    // from the moment it exists, whichever way the claim below resolves.
    let lease = sessions
        .acquire_unpublished(binding.clone(), client_id)
        .map_err(package_execution_failure)?;
    // Claim decides; a caller that lost the race, and a caller the registry
    // refused outright, both close the session they opened rather than leaving
    // it to accumulate a conversation nobody will read.
    match sessions.claim(client_id.to_string(), binding) {
        Ok(crate::session::SessionClaim::Existing(existing)) => {
            close_leased_session(&state.registry, lease).await?;
            ensure_session_belongs_to_model(handle, &existing, client_id)?;
            ensure_slot_matches(worker, existing.placement().worker)?;
            sessions
                .acquire(existing, client_id)
                .map_err(package_execution_failure)
        }
        Ok(crate::session::SessionClaim::Claimed { evicted }) => {
            close_evicted_session(&state.registry, evicted).await?;
            Ok(lease)
        }
        Err(error) => {
            close_leased_session(&state.registry, lease).await?;
            Err(session_registry_failure(error))
        }
    }
}

/// Builds a generation request without a server in hand, so an unspecified
/// output budget falls back to the default cap a server would have applied.
pub fn build_generate_request(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
) -> anyhow::Result<GenerateRequest> {
    request.validate_plain_continuation()?;
    Ok(GenerateRequest {
        prompt: GeneratePrompt::Text(build_prompt(request)?),
        options: build_generate_options_with_tokenizer(
            request,
            tokenizer,
            request.output_budget(DEFAULT_MAX_OUTPUT_TOKENS),
        )?,
    })
}

/// Build options for one already-resolved package protocol.
///
/// Callers that do not have package admission state must use
/// [`build_generate_request`], which intentionally never guesses a protocol.
pub fn build_generate_request_with_protocol(
    request: &ChatCompletionRequest,
    protocol: &ToolProtocol,
    tokenizer: &Tokenizer,
) -> anyhow::Result<GenerateRequest> {
    request.validate_plain_continuation()?;
    let mut options = build_generate_options_with_tokenizer(
        request,
        tokenizer,
        request.output_budget(DEFAULT_MAX_OUTPUT_TOKENS),
    )?;
    apply_tool_output_constraint(&mut options, protocol, request)?;
    let rendered = protocol.render(request)?;
    Ok(GenerateRequest {
        prompt: GeneratePrompt::Text(build_prompt_with_tool_prefix(
            request,
            &rendered.fallback_prefix,
            None,
            Some(protocol.parsed()),
        )?),
        options,
    })
}

pub(crate) fn prepare_completion(
    request: &CompletionRequest,
    handle: &ModelHandle,
    config: &ServerConfig,
) -> Result<PreparedCompletion, ApiError> {
    super::llama::validate_slot_selection(&request.sampling, handle)?;
    let mut options = build_generate_options_with_tokenizer(
        &request.sampling,
        &handle.tokenizer,
        request.sampling.output_budget(config.max_output_tokens),
    )
    .map_err(|error| {
        ApiError::invalid_request(format!("invalid completion generation controls: {error:#}"))
    })?;
    crate::lora::apply_request(&request.sampling, handle, &mut options, false)?;
    options.max_context = handle.model_max_context;
    // Honor the model's declared sampling regime (e.g. a reasoning model that
    // ships do_sample=true); explicit request fields still win.
    options.resolve_sampling_defaults(
        handle.generation_defaults.as_ref(),
        &chat_sampling_overrides(&request.sampling),
    );
    crate::reasoning_request::ReasoningRequest::extract(&request.sampling)
        .map(|controls| {
            controls.with_defaults(
                &config.reasoning_defaults,
                crate::reasoning_request::DefaultsContext::Raw,
            )
        })
        .and_then(|controls| {
            controls.apply(
                &mut options,
                &handle.tokenizer,
                nxrt_engine::reasoning::BudgetContext::Raw,
            )
        })
        .map_err(|error| {
            ApiError::invalid_request(format!("invalid completion reasoning controls: {error:#}"))
        })?;
    if let Some(suffix) = request.suffix.as_ref() {
        let fim_config = handle
            .fim_config
            .as_ref()
            .ok_or_else(|| ApiError::invalid_request("FIM is not supported by this model"))?;
        let super::prompt::MixedPrompt::Text(prefix) = &request.prompt else {
            return Err(ApiError::invalid_request(
                "suffix requires a text prompt; send text for FIM or omit suffix for token input",
            ));
        };
        let prompt = fim_config.format_prompt(prefix, suffix);
        let tokens = handle.tokenizer.encode(&prompt).map_err(|error| {
            ApiError::invalid_request(format!(
                "FIM tokenization failed: {error}; repair the package tokenizer"
            ))
        })?;
        let prompt_tokens = tokens.len();
        Ok(PreparedCompletion {
            generation: CompletionGeneration::Fim { tokens, options },
            prompt_tokens,
        })
    } else {
        let token_ids = request.prompt.encode(
            &handle.tokenizer,
            nxrt_model_io::TokenizationOptions {
                add_special: true,
                parse_special: true,
            },
        )?;
        if token_ids.is_empty() {
            return Err(ApiError::invalid_request(
                "prompt must encode to at least one token; send nonempty text or token ids",
            ));
        }
        let prompt_tokens = token_ids.len();
        Ok(PreparedCompletion {
            generation: CompletionGeneration::Plain(GenerateRequest {
                prompt: GeneratePrompt::TokenIds(token_ids),
                options,
            }),
            prompt_tokens,
        })
    }
}

async fn submit_completion(
    handle: &ModelHandle,
    generation: CompletionGeneration,
    session: Option<SessionLeaseGuard>,
    delivery_mode: crate::driver::GenerationDelivery,
    selected_worker: Option<crate::worker::WorkerId>,
) -> Result<DriverGeneration, ApiError> {
    match generation {
        CompletionGeneration::Plain(request) => handle
            .engine
            .generate_on(
                session,
                request,
                nxrt_engine::ToolCallPolicy::Disabled,
                None,
                delivery_mode,
                selected_worker,
            )
            .await
            .map_err(map_generate_submit_error),
        CompletionGeneration::Fim { tokens, options } => {
            let fim_config = handle
                .fim_config
                .clone()
                .ok_or_else(|| ApiError::invalid_request("FIM is not supported by this model"))?;
            handle
                .engine
                .generate_fim_on(tokens, fim_config, options, delivery_mode, selected_worker)
                .await
                .map_err(map_generate_submit_error)
        }
    }
}

/// The text spelling of this model's image placeholder, if it declares one.
///
/// Decoded from the declared token id rather than hardcoded, so the prompt
/// carries whatever token this package actually uses. It re-tokenizes to the
/// same id because a placeholder is always a distinct vocabulary entry.
pub(crate) fn image_placeholder_text(handle: &ModelHandle) -> Option<String> {
    let token = handle
        .multimodal
        .as_ref()
        .and_then(|multimodal| multimodal.vision.as_ref())
        .and_then(|vision| vision.placeholder_token_id())?;
    handle.tokenizer.decode_with_special_tokens(&[token]).ok()
}

/// The placeholder to render at each image part's position, or `None` when the
/// request positions its images some other way.
///
/// A caller who writes the placeholder into the text has already said where the
/// images go; rendering another one per image part would double the count and
/// the request would be rejected. So a hand-written placeholder wins, and
/// automatic positioning applies only when the text contains none.
fn positional_image_placeholder(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
) -> Option<String> {
    let placeholder = image_placeholder_text(handle)?;
    let already_positioned = request.messages.iter().any(|message| {
        message
            .content
            .as_ref()
            .is_some_and(|content| content.text().contains(&placeholder))
    });
    (!already_positioned).then_some(placeholder)
}

/// What the loaded model and the server's configuration contribute to a prompt,
/// as opposed to what the request itself carries.
///
/// These travel together to every prompt that is built, and a request that
/// dropped one of them would render against the wrong defaults rather than
/// fail, so they are passed as one value instead of four positional arguments.
/// A real driver acknowledges admission only after owned compilation/reservation.
/// Pure request builders retain eager standalone validation and never forge this policy.
#[derive(Clone, Copy)]
pub(super) enum ProcessorValidation {
    Standalone,
    DriverOwnedBeforeSse,
}
pub(super) fn validate_request_processors(
    options: &nxrt_engine::GenerateOptions,
    tokenizer: &Tokenizer,
    policy: ProcessorValidation,
) -> anyhow::Result<()> {
    match (policy, options.processor_admission_requirement(tokenizer)?) {
        (
            ProcessorValidation::DriverOwnedBeforeSse,
            nxrt_engine::ProcessorAdmissionRequirement::DriverOwnedProcessors,
        ) => Ok(()),
        _ => options.validate_processors(tokenizer),
    }
}

#[derive(Clone, Copy)]
struct PromptContext<'a> {
    processor_validation: ProcessorValidation,
    reasoning_defaults: Option<&'a crate::ReasoningDefaults>,
    chat_template: Option<&'a ChatTemplate>,
    response_template: Option<&'a Arc<response_template::ResponseTemplate>>,
    tool_protocol: Option<&'a ToolProtocol>,
    image_placeholder: Option<&'a str>,
    generation_defaults: Option<&'a GenerationDefaults>,
    /// Applied when the request omits `reasoning_effort`.
    default_reasoning_effort: Option<ReasoningEffort>,
}

enum StreamOutputFailure {
    Driver(DriverFailure),
    Delivery(anyhow::Error),
    Projection(anyhow::Error),
}

fn prepare_generate_request(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
    session: bool,
    context: &PromptContext<'_>,
    output_budget: usize,
    response_buffer_bytes: usize,
) -> anyhow::Result<PreparedGenerateRequest> {
    anyhow::ensure!(
        !session || !request.continue_final_message.is_enabled(),
        "continue_final_message cannot append a replayed assistant prefix to a persistent inference session; omit the session header and send the full conversation"
    );
    let channel_xml = context
        .tool_protocol
        .is_some_and(|protocol| protocol.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1);
    let prompt = if session && !request.has_tool_context() && !channel_xml {
        build_session_prompt(&request.messages, context.image_placeholder)?
    } else {
        render_prompt(request, context)?
    };
    let token_ids = tokenizer
        .encode_with_options(
            &prompt,
            nxrt_model_io::TokenizationOptions {
                add_special: context.chat_template.is_none(),
                parse_special: true,
            },
        )
        .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))?;
    prepare_generate_request_with_prompt(
        request,
        tokenizer,
        context,
        output_budget,
        response_buffer_bytes,
        prompt,
        token_ids,
    )
}

fn prepare_generate_request_with_prompt(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
    context: &PromptContext<'_>,
    output_budget: usize,
    response_buffer_bytes: usize,
    prompt: String,
    token_ids: Vec<u32>,
) -> anyhow::Result<PreparedGenerateRequest> {
    let channel_xml = context
        .tool_protocol
        .is_some_and(|protocol| protocol.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1);
    let prompt_tokens = token_ids.len();
    let mut options = build_generate_options_with_tokenizer(request, tokenizer, output_budget)?;
    options.max_constraint_bytes = response_buffer_bytes;
    // Honor the model's declared sampling regime (e.g. a reasoning model that
    // ships do_sample=true); explicit request fields still win.
    options.resolve_sampling_defaults(
        context.generation_defaults,
        &chat_sampling_overrides(request),
    );
    if let Some(protocol) = context.tool_protocol {
        apply_tool_output_constraint(&mut options, protocol, request)
            .map_err(|error| anyhow::anyhow!("{error}"))?;
    }
    if let Some(template) = context.response_template {
        if let Some(
            GenerateConstraint::Json { prefix }
            | GenerateConstraint::JsonSchema { prefix, .. }
            | GenerateConstraint::Regex { prefix, .. }
            | GenerateConstraint::Lark { prefix, .. }
            | GenerateConstraint::LarkCatalog { prefix, .. },
        ) = options.constraint.as_mut()
        {
            prefix.clear();
        }
        options.response_projection =
            Some(nxrt_engine::response_template::ResponseProjection::resolve(
                template.clone(),
                prompt.clone(),
                response_buffer_bytes,
                Some(tokenizer),
            )?);
    }
    if channel_xml {
        anyhow::ensure!(
            context.chat_template.is_some(),
            "channel-xml@v1 requires a declared chat template that renders its real assistant channel prefill; supply chat_template.jinja"
        );
        let policy = tool_protocol::request_policy(request, context.tool_protocol)?;
        let structured_final = request.response_schema().is_some();
        let framing = nxrt_metadata::tool_protocol::channel_xml::ChannelXmlOptions {
            input: nxrt_metadata::tool_protocol::channel_xml::ChannelXmlInput::SeededPrefill,
            max_bytes: response_buffer_bytes,
            extract_reasoning: request
                .extensions
                .get("reasoning_format")
                .and_then(serde_json::Value::as_str)
                != Some("none"),
            include_prefill_output: !request.continue_final_message.is_enabled(),
            structured_final,
            allow_tools: !structured_final && policy.observes_output(),
            require_calls: !structured_final
                && matches!(
                    policy.requirement(),
                    nxrt_engine::ToolCallPolicy::Required
                        | nxrt_engine::ToolCallPolicy::Specific { .. }
                ),
            max_calls: policy.maximum_calls(),
            specific_tool: match policy.requirement() {
                nxrt_engine::ToolCallPolicy::Specific { function } => Some(function.clone()),
                _ => None,
            },
        };
        options.response_projection = Some(
            nxrt_engine::response_template::ResponseProjection::channel_xml(
                prompt.clone(),
                framing,
                Some(tokenizer),
            )?
            .with_prefix_output(if request.continue_final_message.is_enabled() {
                response_template::PrefixOutput::Exclude
            } else {
                response_template::PrefixOutput::Include
            }),
        );
    }
    anyhow::ensure!(
        request.continuation_mode() != crate::types::ChatContinuation::Reasoning
            || options.constraint.is_none()
            || options.response_projection.is_some(),
        "reasoning continuation with constrained output requires declared response framing; provide a compatible response_template"
    );
    // Audio without a chat template is replaced by its declared transcription
    // prompt later. Other requests already have their final rendered prompt.
    if request.input_audio().is_empty() || context.chat_template.is_some() {
        let controls = crate::reasoning_request::ReasoningRequest::extract(request)?;
        let controls = match context.reasoning_defaults {
            Some(defaults) => {
                controls.with_defaults(defaults, crate::reasoning_request::DefaultsContext::Chat)
            }
            None => controls,
        };
        controls.apply(
            &mut options,
            tokenizer,
            nxrt_engine::reasoning::BudgetContext::Chat {
                template: context.response_template.map(std::sync::Arc::as_ref),
                prompt: &prompt,
            },
        )?;
    }
    if options.constraint.is_some() || options.reasoning_budget.is_some() {
        validate_request_processors(&options,tokenizer,context.processor_validation)
            .context("resolve requested output constraint against the model tokenizer and declared response template")?;
    }
    Ok(PreparedGenerateRequest {
        response_prefix: Some(prompt),
        request: GenerateRequest {
            prompt: GeneratePrompt::TokenIds(token_ids),
            options,
        },
        prompt_tokens,
    })
}

fn requests_stochastic_sampling(request: &ChatCompletionRequest) -> bool {
    request.temperature.is_some()
        || request.samplers.is_some()
        || request.top_n_sigma > 0.0
        || request.dynatemp_range > 0.0
        || request.seed.is_some()
        || request.top_k.is_some_and(|top_k| top_k > 0)
        || request.min_p > 0.0
        || request.top_a > 0.0
        || request.typical_p < 1.0
        || request.mirostat > 0
        || request.xtc_probability > 0.0
}

fn build_generate_options(
    request: &ChatCompletionRequest,
    output_budget: usize,
) -> anyhow::Result<GenerateOptions> {
    // Chat historically used greedy decoding even with its default temperature
    // and top-p fields. Preserve that default while treating the newly exposed
    // stochastic controls as an explicit request to sample.
    let stochastic_sampling_requested = requests_stochastic_sampling(request);
    let mut options = GenerateOptions {
        // OpenAI routes report the original model distribution, matching
        // llama.cpp's default post_sampling_probs=false. Native completion
        // explicitly overrides this shared mapping from its own post flag.
        logprob_source: nxrt_engine::LogprobSource::Model,
        max_prediction_time: request.prediction_time_limit,
        minimum_indent: request.minimum_indent,
        max_new_tokens: output_budget,
        speculative_mode: request
            .speculative
            .as_ref()
            .map(|spec| {
                super::speculative::parse_speculative_mode(&spec.kind, spec.draft_max, spec.ngram_n)
            })
            .transpose()?,
        temperature: request.temperature.unwrap_or(NEUTRAL_SAMPLING),
        sampler_order: request.samplers.clone(),
        top_n_sigma: request.top_n_sigma,
        adaptive_p: nxrt_engine::AdaptivePConfig {
            target: request.adaptive_target,
            decay: request.adaptive_decay,
        },
        dynamic_temperature: (request.dynatemp_range > 0.0).then_some(
            nxrt_engine::DynamicTemperatureConfig {
                range: request.dynatemp_range,
                exponent: request.dynatemp_exponent,
            },
        ),
        top_p: request.top_p.unwrap_or(NEUTRAL_SAMPLING),
        top_k: request.top_k.unwrap_or(0),
        min_p: request.min_p,
        top_a: request.top_a,
        typical_p: request.typical_p,
        repetition_penalty: request.repetition_penalty()?,
        penalty_window: usize::try_from(request.repeat_last_n).ok(),
        frequency_penalty: request.frequency_penalty,
        presence_penalty: request.presence_penalty,
        greedy: !stochastic_sampling_requested,
        seed: request.seed,
        cold_start: request
            .extensions
            .get("cache_prompt")
            .and_then(serde_json::Value::as_bool)
            == Some(false),
        stop_on_eos: request
            .extensions
            .get("ignore_eos")
            .and_then(serde_json::Value::as_bool)
            != Some(true),
        dry: (request.dry_multiplier > 0.0).then(|| DryConfig {
            multiplier: request.dry_multiplier,
            base: request.dry_base,
            allowed_length: request.dry_allowed_length,
            sequence_breakers: Vec::new(),
            window: request
                .extensions
                .get("dry_penalty_last_n")
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| usize::try_from(value).ok()),
        }),
        mirostat: match request.mirostat {
            1 => Some(MirostatConfig {
                tau: request.mirostat_tau,
                eta: request.mirostat_eta,
                version: MirostatVersion::V1,
            }),
            2 => Some(MirostatConfig {
                tau: request.mirostat_tau,
                eta: request.mirostat_eta,
                version: MirostatVersion::V2,
            }),
            _ => None,
        },
        xtc: (request.xtc_probability > 0.0).then_some(XtcConfig {
            probability: request.xtc_probability,
            threshold: request.xtc_threshold,
        }),
        top_logprobs: request
            .logprobs
            .then_some(request.top_logprobs.unwrap_or(0)),
        ..GenerateOptions::default()
    };
    if let Some(stop) = request.stop.clone() {
        options.stop_sequences = stop.into_sequences();
    }
    if let Some(constraint) = response_format_constraint(request) {
        options.constraint = Some(constraint);
    }
    if let Some(grammar) = request
        .grammar
        .as_ref()
        .filter(|grammar| !grammar.is_empty())
    {
        options.constraint = Some(if grammar.starts_with("%llguidance") {
            GenerateConstraint::RawLark {
                grammar: grammar.clone(),
            }
        } else {
            GenerateConstraint::Gbnf {
                activation: None,
                grammar: grammar.clone(),
            }
        });
    }
    Ok(options)
}

fn apply_tool_output_constraint(
    options: &mut GenerateOptions,
    protocol: &ToolProtocol,
    request: &ChatCompletionRequest,
) -> Result<(), tool_protocol::ToolProtocolError> {
    match protocol.output_constraint(request)? {
        ToolOutputConstraint::Unchanged => {}
        ToolOutputConstraint::Set(constraint) => options.constraint = constraint,
    }
    Ok(())
}

/// The caller's *explicit* sampling selections for a chat completion, feeding
/// [`GenerateOptions::resolve_sampling_defaults`].
///
/// Mirrors [`build_generate_options`]'s greedy heuristic as the *explicit* half
/// of the precedence contract: `temperature: 0` forces greedy, any exposed
/// stochastic control (seed, top_k, min_p, top_a, typical_p, mirostat, xtc) is
/// an explicit request to sample, and a request that carries none of these
/// defers the greedy decision (`None`) to the model's declared `do_sample`.
///
/// Optional wire fields retain presence. Omission inherits model/preset
/// defaults; an explicitly supplied zero/default remains authoritative.
pub(super) fn chat_sampling_overrides(request: &ChatCompletionRequest) -> SamplingOverrides {
    let requests_sampling = requests_stochastic_sampling(request);
    let greedy = if requests_sampling { Some(false) } else { None };
    SamplingOverrides {
        greedy,
        // An absent field is a caller with no opinion, not a caller choosing
        // the schema's documented default, so a package that declares its own
        // temperature or top-p keeps it. An agent client typically sends
        // neither; overriding both with 1.0 widened every such model to its
        // full distribution, which is how a long agent turn degenerates.
        temperature: request.temperature,
        top_p: request.top_p,
        // Presence is distinct from the disabled sentinel: an explicit zero
        // must clear a preset's positive top-k while omission inherits it.
        top_k: request.top_k,
    }
}

/// Neutral value for a sampling control the caller left unset, used only where
/// options are built without resolving them against the package's declaration.
const NEUTRAL_SAMPLING: f32 = 1.0;

/// Reject a sampling control the caller actually sent; an absent one is the
/// package's business rather than a value to judge.
fn validate_sampling_range(value: Option<f32>, field: &str) -> Result<(), ApiError> {
    match value {
        Some(value) if !value.is_finite() || value < 0.0 => Err(ApiError::invalid_request(
            format!("{field} must be finite and non-negative"),
        )),
        _ => Ok(()),
    }
}

fn response_format_constraint(request: &ChatCompletionRequest) -> Option<GenerateConstraint> {
    let schema = request.response_schema()?;
    Some(GenerateConstraint::JsonSchema {
        schema: schema.resolved_value().to_string(),
        prefix: if request.continue_final_message.is_enabled() {
            request
                .messages
                .last()
                .and_then(|message| message.content.as_ref())
                .map(|content| content.text())
                .unwrap_or_default()
        } else {
            String::new()
        },
    })
}

pub(super) fn build_generate_options_with_tokenizer(
    request: &ChatCompletionRequest,
    tokenizer: &Tokenizer,
    output_budget: usize,
) -> anyhow::Result<GenerateOptions> {
    request.validate_grammar()?;
    let mut options = build_generate_options(request, output_budget)?;
    if let Some(biases) = request.extensions.get("logit_bias") {
        use nxrt_engine::logits::LogitBias;
        let pairs: Vec<(serde_json::Value, serde_json::Value)> = match biases {
            serde_json::Value::Object(object) => object.iter().map(|(key,value)| (serde_json::json!(key),value.clone())).collect(),
            serde_json::Value::Array(items) => items.iter().enumerate().map(|(index,item)| {
                let pair = item.as_array().filter(|pair| pair.len()==2).ok_or_else(|| anyhow::anyhow!("logit_bias[{index}] must be [token_id or text, finite bias or false]"))?;
                Ok((pair[0].clone(),pair[1].clone()))
            }).collect::<anyhow::Result<_>>()?,
            _ => anyhow::bail!("logit_bias must be a token-id object or array of [token,bias] pairs"),
        };
        for (token, value) in pairs {
            let bias = if value == false {
                LogitBias::Ban
            } else {
                let value = value.as_f64().ok_or_else(|| {
                    anyhow::anyhow!("logit_bias for {token} must be a finite number or false")
                })?;
                anyhow::ensure!(
                    value.is_finite() && (value as f32).is_finite(),
                    "logit_bias for {token} exceeds the finite float range"
                );
                LogitBias::Add(value as f32)
            };
            let ids = if let Some(id) = token.as_u64().and_then(|id| u32::try_from(id).ok()) {
                vec![id]
            } else if let Some(text) = token.as_str() {
                if biases.is_object()
                    && !text.is_empty()
                    && text.bytes().all(|byte| byte.is_ascii_digit())
                {
                    vec![text.parse::<u32>().map_err(|_| {
                        anyhow::anyhow!(
                            "logit_bias token id '{text}' exceeds the unsigned 32-bit token range"
                        )
                    })?]
                } else {
                    tokenizer
                        .inner()
                        .encode(text, false)
                        .map_err(|err| {
                            anyhow::anyhow!(
                                "logit_bias text {text:?} could not be tokenized: {err}"
                            )
                        })?
                        .get_ids()
                        .to_vec()
                }
            } else {
                anyhow::bail!("logit_bias token {token} must be an unsigned token id or text");
            };
            anyhow::ensure!(
                !ids.is_empty(),
                "logit_bias token {token} encodes to no tokens; provide nonempty text"
            );
            for id in ids {
                anyhow::ensure!(
                    options.logit_bias.insert(id, bias).is_none(),
                    "logit_bias defines token id {id} more than once; combine its biases into one entry"
                );
            }
        }
    }
    for spelling in &request.preserved_tokens {
        let ids = tokenizer
            .encode_with_options(
                spelling,
                nxrt_model_io::TokenizationOptions {
                    add_special: false,
                    parse_special: true,
                },
            )
            .with_context(|| {
                format!("preserved_tokens spelling {spelling:?} could not be tokenized")
            })?;
        if let [id] = ids.as_slice() {
            options.preserved_tokens.insert(*id);
        }
    }
    if let Some(activation) = request.grammar_activation()? {
        if request.grammar_lazy
            && let Some(GenerateConstraint::JsonSchema { schema, .. }) = &options.constraint
        {
            options.constraint = Some(GenerateConstraint::LazyJsonSchema {
                schema: schema.clone(),
                activation: activation.clone(),
            });
        }
        if matches!(
            options.constraint,
            Some(GenerateConstraint::Gbnf { .. } | GenerateConstraint::LazyJsonSchema { .. })
        ) {
            activation.validate_with_tokenizer(
                tokenizer,
                options.max_constraint_bytes,
                &options.effective_preserved_tokens(),
            )?;
            if request.grammar_lazy
                && let Some(GenerateConstraint::Gbnf {
                    activation: selected,
                    ..
                }) = &mut options.constraint
            {
                *selected = Some(activation);
            }
        } else {
            // The pinned raw-Lark sampler bypasses lazy token/pattern effects,
            // while common word-trigger resolution still checks preservation.
            activation
                .validate_words_with_tokenizer(tokenizer, &options.effective_preserved_tokens())?;
        }
    }
    options.validate_preserved_tokens(tokenizer)?;
    options.validate_logit_bias(tokenizer)?;
    if let Some(dry) = &mut options.dry {
        for (index, breaker) in request.dry_sequence_breakers.iter().enumerate() {
            let ids = tokenizer
                .inner()
                .encode(breaker.as_str(), false)
                .map_err(|err| {
                    anyhow::anyhow!("dry_sequence_breakers[{index}] could not be tokenized: {err}")
                })?;
            anyhow::ensure!(
                !ids.is_empty(),
                "dry_sequence_breakers[{index}] encodes to no tokens; use a nonempty breaker"
            );
            dry.sequence_breakers.push(ids.get_ids().to_vec());
        }
    }
    Ok(options)
}

fn build_session_prompt(
    messages: &[ChatMessage],
    image_placeholder: Option<&str>,
) -> anyhow::Result<String> {
    messages
        .last()
        .and_then(|message| message.content.as_ref())
        .map(|content| content.render(image_placeholder))
        .transpose()
        .map(|content| content.unwrap_or_default())
}

/// Translate one OpenAI chat message into the value a chat template renders.
///
/// Tool identity travels with the message because a tool-calling template names
/// each result from the `name`, or resolves it from the `tool_call_id` against
/// the assistant call it answers; dropping either renders an unnamed result.
fn template_message(
    message: &ChatMessage,
    image_placeholder: Option<&str>,
    protocol: Option<nxrt_metadata::ToolProtocol>,
) -> anyhow::Result<TemplateChatMessage> {
    let mut template_message = TemplateChatMessage::new(message.role.as_str(), "")
        .with_tool_result(message.name.clone(), message.tool_call_id.clone());
    if let Some(content) = &message.content {
        template_message.content = content.template_content(image_placeholder)?;
    }
    template_message.reasoning_content = message.reasoning_content.clone();
    if let Some(tool_calls) = &message.tool_calls {
        let calls = if matches!(
            protocol,
            Some(
                nxrt_metadata::ToolProtocol::FunctionKeyJsonV1
                    | nxrt_metadata::ToolProtocol::DeepSeekToolCallsV1
            )
        ) {
            // These authored dialects accept JSON text directly for
            // `function.arguments`; generic HF templates retain object views.
            serde_json::to_value(tool_calls)?
        } else {
            template_tool_calls(tool_calls)?
        };
        template_message = template_message.with_tool_calls(calls);
    }
    Ok(template_message)
}

/// Assistant tool calls in the shape Hugging Face chat templates expect.
///
/// OpenAI carries `function.arguments` as a JSON *string*, while chat templates
/// index it as a mapping (`args.items()`), and the jinja sandbox cannot parse a
/// string back into one. So decode the arguments here, where the wire format is
/// known, and leave anything that is not a JSON object as the original string
/// rather than guessing at a shape the caller did not send.
fn template_tool_calls(tool_calls: &[ChatMessageToolCall]) -> anyhow::Result<serde_json::Value> {
    let mut value = serde_json::to_value(tool_calls)?;
    for call in value.as_array_mut().into_iter().flatten() {
        let Some(arguments) = call
            .pointer("/function/arguments")
            .and_then(serde_json::Value::as_str)
        else {
            continue;
        };
        let Ok(decoded @ serde_json::Value::Object(_)) =
            serde_json::from_str::<serde_json::Value>(arguments)
        else {
            continue;
        };
        if let Some(slot) = call.pointer_mut("/function/arguments") {
            *slot = decoded;
        }
    }
    Ok(value)
}

pub(super) fn render_model_prompt(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    default_reasoning_effort: Option<ReasoningEffort>,
) -> anyhow::Result<String> {
    let placeholder = positional_image_placeholder(request, handle);
    render_prompt(
        request,
        &PromptContext {
            processor_validation: ProcessorValidation::Standalone,
            reasoning_defaults: None,
            chat_template: handle.chat_template.as_deref(),
            response_template: handle.response_template.as_ref(),
            tool_protocol: handle.tool_protocol.as_ref(),
            image_placeholder: placeholder.as_deref(),
            generation_defaults: handle.generation_defaults.as_ref(),
            default_reasoning_effort,
        },
    )
}

fn render_prompt(
    request: &ChatCompletionRequest,
    context: &PromptContext<'_>,
) -> anyhow::Result<String> {
    render_prompt_with_messages(request, context, |message| {
        template_message(
            message,
            context.image_placeholder,
            context.tool_protocol.map(|protocol| protocol.parsed()),
        )
    })
}

fn render_prompt_with_messages(
    request: &ChatCompletionRequest,
    context: &PromptContext<'_>,
    message_for_template: impl FnMut(&ChatMessage) -> anyhow::Result<TemplateChatMessage>,
) -> anyhow::Result<String> {
    request.validate_continuation()?;
    let continuation = request.continuation_mode();
    ChatTemplate::validate_kwargs(&request.chat_template_kwargs)?;
    if continuation == crate::types::ChatContinuation::Reasoning {
        anyhow::ensure!(
            context.chat_template.is_some() && context.response_template.is_some(),
            "reasoning continuation requires a declared response_template and a chat template preserving reasoning_content; provide those model assets before resuming reasoning"
        );
    }
    if let Some(chat_template) = context.chat_template {
        let messages = request
            .messages
            .iter()
            .map(message_for_template)
            .collect::<anyhow::Result<Vec<_>>>()?;
        let rendered_tools = context
            .tool_protocol
            .map(|protocol| protocol.render(request))
            .transpose()
            .map_err(|error| anyhow::anyhow!("{error}"))?;
        let render = |messages: &[TemplateChatMessage]| {
            chat_template
                .render_with_protocol_kwargs(
                    messages,
                    rendered_tools
                        .as_ref()
                        .and_then(|rendered| rendered.tools_json.as_deref()),
                    request.effective_add_generation_prompt(),
                    request
                        .reasoning_effort
                        .or(context.default_reasoning_effort)
                        .map(ReasoningEffort::as_str),
                    &request.chat_template_kwargs,
                    context.tool_protocol.map(|protocol| protocol.parsed()),
                )
                .map_err(|err| anyhow::anyhow!("chat template render failed: {err}"))
        };
        let rendered = render(&messages)?;
        if !request.continue_final_message.is_enabled() {
            return Ok(rendered);
        }
        let selected_field = if continuation == crate::types::ChatContinuation::Reasoning {
            "reasoning_content"
        } else {
            "content"
        };
        // Prove which occurrence belongs to the final message. Searching just
        // for its text could accidentally select an earlier identical quote
        // when a template drops the final assistant turn.
        let mut probe = messages;
        static NEXT_BOUNDARY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let marker = format!(
            "NXRT_CONTINUATION_BOUNDARY_{}",
            NEXT_BOUNDARY.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        );
        anyhow::ensure!(
            !rendered.contains(&marker),
            "continuation template probe collides with literal prompt content; retry the request"
        );
        let final_message = probe
            .last_mut()
            .context("continue_final_message requires a final assistant message")?;
        if continuation == crate::types::ChatContinuation::Reasoning {
            final_message.reasoning_content = Some(marker.clone());
        } else {
            final_message.content = nxrt_model_io::TemplateContent::Text(marker.clone());
        }
        let probe = render(&probe)?;
        anyhow::ensure!(
            probe.matches(&marker).count() == 1,
            "continue_final_message requires a chat template that preserves the selected final assistant field exactly once (field {selected_field:?}); repair the template rather than dropping or duplicating that field"
        );
        let boundary = probe
            .find(&marker)
            .context("continuation template boundary disappeared")?;
        let prefix = &probe[..boundary];
        anyhow::ensure!(
            rendered.starts_with(prefix),
            "continue_final_message cannot prove the final assistant boundary because template framing changes with its content; use a template with stable assistant framing"
        );
        let prompt =
            continue_rendered_prompt(request, rendered, context.image_placeholder, boundary)?;
        if let Some(spec) = context.response_template {
            response_template::ResponseParser::new(
                None,
                spec.clone(),
                &prompt,
                response_template::PrefixOutput::Exclude,
                prompt.len().max(1),
            )?
            .require_open_text_channel(selected_field)?;
        }
        return Ok(prompt);
    }
    request.validate_plain_continuation()?;
    let prefix = context
        .tool_protocol
        .map(|protocol| protocol.render(request))
        .transpose()
        .map_err(|error| anyhow::anyhow!("{error}"))?
        .map_or_else(String::new, |rendered| rendered.fallback_prefix);
    build_prompt_with_tool_prefix(
        request,
        &prefix,
        context.image_placeholder,
        context.tool_protocol.map(|p| p.parsed()),
    )
}

/// Remove the template's closing framing after the last assistant content.
/// Never guess an EOS spelling: the actual rendered content must be preserved.
fn continue_rendered_prompt(
    request: &ChatCompletionRequest,
    mut prompt: String,
    image_placeholder: Option<&str>,
    boundary: usize,
) -> anyhow::Result<String> {
    if request.continue_final_message.is_enabled() {
        let last = request
            .messages
            .last()
            .context("continue_final_message requires a final assistant message")?;
        let content = if request.continuation_mode() == crate::types::ChatContinuation::Reasoning {
            last.reasoning_content
                .clone()
                .context("continue_final_message requires final assistant reasoning_content")?
        } else {
            last.content
                .as_ref()
                .context("continue_final_message requires final assistant content")?
                .render(image_placeholder)?
        };
        // Validate the proven boundary against either literal or HF-trimmed
        // content, then restore the original prefix bytes for continuation.
        anyhow::ensure!(
            !content.trim().is_empty(),
            "continue_final_message requires a nonempty selected assistant field"
        );
        anyhow::ensure!(
            prompt[boundary..].starts_with(&content)
                || prompt[boundary..].starts_with(content.trim()),
            "continue_final_message requires the final assistant text to be preserved by the chat template; remove content-transforming filters or use a preserving template"
        );
        prompt.truncate(boundary);
        prompt.push_str(&content);
    }
    Ok(prompt)
}

/// Build the Phase 2 chat prompt with a simple role-tagged template:
/// `<|role|>\n{content}\n` for every message, followed by `<|assistant|>\n`.
/// Model-specific templates will replace this once tokenizer chat templates are wired.
pub fn build_prompt(request: &ChatCompletionRequest) -> anyhow::Result<String> {
    build_prompt_with_tool_prefix(request, "", None, None)
}

fn build_prompt_with_tool_prefix(
    request: &ChatCompletionRequest,
    tool_prefix: &str,
    image_placeholder: Option<&str>,
    protocol: Option<nxrt_metadata::ToolProtocol>,
) -> anyhow::Result<String> {
    let mut prompt = String::new();
    prompt.push_str(tool_prefix);
    for (index, message) in request.messages.iter().enumerate() {
        prompt.push_str("<|");
        prompt.push_str(message.role.trim());
        prompt.push_str("|>\n");
        if let Some(tool_call_id) = &message.tool_call_id {
            prompt.push_str("tool_call_id: ");
            prompt.push_str(tool_call_id);
            prompt.push('\n');
        }
        if let Some(content) = &message.content {
            prompt.push_str(&content.render(image_placeholder)?);
        }
        if let Some(tool_calls) = &message.tool_calls {
            if message.content.is_some() {
                prompt.push('\n');
            }
            if protocol == Some(nxrt_metadata::ToolProtocol::FunctionKeyJsonV1) {
                let calls = tool_calls
                    .iter()
                    .map(|call| nxrt_metadata::ToolCall {
                        id: call.id.clone(),
                        name: call.function.name.clone(),
                        arguments: call.function.arguments.clone(),
                    })
                    .collect::<Vec<_>>();
                prompt.push_str(&nxrt_metadata::tool_protocol::encode_function_key_calls(
                    &calls,
                )?);
            } else {
                prompt.push_str(
                    &serde_json::to_string(tool_calls).unwrap_or_else(|_| "[]".to_string()),
                );
            }
        }
        if !request.continue_final_message.is_enabled() || index + 1 != request.messages.len() {
            prompt.push('\n');
        }
    }
    if request.effective_add_generation_prompt() {
        prompt.push_str("<|assistant|>\n");
    }
    Ok(prompt)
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

/// A resolved declaration plus the exact prompt that was actually rendered.
#[derive(Clone)]
struct ChatProjection {
    typed_protocol: bool,
    minimum_indent: usize,
    template: Option<Arc<response_template::ResponseTemplate>>,
    prefix: Arc<str>,
    prefix_output: response_template::PrefixOutput,
    max_bytes: usize,
    stop_sequences: Vec<String>,
}
impl ChatProjection {
    fn new(
        handle: &ModelHandle,
        prepared: &PreparedGenerateRequest,
        request: &ChatCompletionRequest,
        max_bytes: usize,
    ) -> Result<Self, ApiError> {
        let prefix = if handle.response_template.is_some() {
            prepared.response_prefix.as_deref().ok_or_else(||ApiError::invalid_request("this workflow did not publish the textual prefill needed by its response_template; use a workflow with a declared text-prefix contract"))?
        } else {
            ""
        };
        Ok(Self {
            typed_protocol: prepared
                .request
                .options
                .response_projection
                .as_ref()
                .is_some_and(|projection| projection.channel_xml_options().is_some()),
            minimum_indent: request.minimum_indent,
            template: handle.response_template.clone(),
            prefix: Arc::from(prefix),
            prefix_output: if request.continue_final_message.is_enabled() {
                response_template::PrefixOutput::Exclude
            } else {
                response_template::PrefixOutput::Include
            },
            max_bytes,
            stop_sequences: prepared
                .request
                .options
                .stop_sequences
                .iter()
                .filter_map(|stop| match stop {
                    nxrt_engine::StopSequence::Text(text) => Some(text.clone()),
                    nxrt_engine::StopSequence::Tokens(_) => None,
                })
                .collect(),
        })
    }
    fn start(&self) -> anyhow::Result<ChannelGate> {
        Ok(ChannelGate {
            typed_protocol: self.typed_protocol,
            parser: (!self.typed_protocol)
                .then_some(self)
                .and_then(|this| this.template.as_ref())
                .map(|template| {
                    response_template::ResponseParser::new(
                        None,
                        template.clone(),
                        &self.prefix,
                        self.prefix_output,
                        self.max_bytes,
                    )
                })
                .transpose()?,
            stop_buffer: StopBoundaryBuffer::new(self.stop_sequences.clone())
                .with_minimum_indent(self.minimum_indent),
        })
    }
    fn buffered(&self, result: &GenerateResult) -> anyhow::Result<ChannelDelta> {
        if self.typed_protocol {
            let channels = result
                .channels
                .as_ref()
                .context("channel-xml result has no committed Engine channel output")?;
            return Ok(ChannelDelta {
                content: channels.content.as_str().to_owned(),
                reasoning: channels.reasoning.as_str().to_owned(),
            });
        }

        let Some(template) = &self.template else {
            return Ok(ChannelDelta {
                content: text_before_stop(&result.text, &self.stop_sequences).to_owned(),
                reasoning: String::new(),
            });
        };
        let mut parser = response_template::ResponseParser::new(
            None,
            template.clone(),
            &self.prefix,
            self.prefix_output,
            self.max_bytes,
        )?;
        let output = parser.preview(text_before_stop(&result.text, &self.stop_sequences), true)?;
        Ok(ChannelDelta {
            content: output.content,
            reasoning: output.reasoning,
        })
    }
}

struct ChannelGate {
    typed_protocol: bool,
    stop_buffer: StopBoundaryBuffer,
    parser: Option<response_template::ResponseParser>,
}
#[derive(Debug, Default, PartialEq, Eq)]
struct ChannelDelta {
    content: String,
    reasoning: String,
}
impl ChannelGate {
    fn push_token(&mut self, token: &nxrt_engine::GenerateToken) -> anyhow::Result<ChannelDelta> {
        if self.typed_protocol {
            let channels = token
                .channels
                .as_ref()
                .context("channel-xml token lacks its precommitted Engine channel events")?;
            return Ok(ChannelDelta {
                content: channels.content.as_str().to_owned(),
                reasoning: channels.reasoning.as_str().to_owned(),
            });
        }
        self.push_text(&token.text)
    }
    fn push_text(&mut self, text: &str) -> anyhow::Result<ChannelDelta> {
        let safe = self.stop_buffer.push(text);
        let Some(parser) = &mut self.parser else {
            return Ok(ChannelDelta {
                content: safe,
                reasoning: String::new(),
            });
        };
        let delta = parser.feed(&safe)?;
        Ok(ChannelDelta {
            content: delta.content,
            reasoning: delta.reasoning,
        })
    }
    fn finish(mut self, final_text: &str) -> anyhow::Result<ChannelDelta> {
        if self.typed_protocol {
            return Ok(ChannelDelta::default());
        }
        let safe = self.stop_buffer.finish(final_text)?;
        let Some(mut parser) = self.parser.take() else {
            return Ok(ChannelDelta {
                content: safe,
                reasoning: String::new(),
            });
        };
        let mut output = parser.feed(&safe)?;
        let end = parser.finish()?;
        output.content.push_str(&end.content);
        output.reasoning.push_str(&end.reasoning);
        Ok(ChannelDelta {
            content: output.content,
            reasoning: output.reasoning,
        })
    }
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
    crate::completion_control::new_id("chatcmpl-")
}

fn text_completion_id() -> Result<String, ApiError> {
    crate::completion_control::new_id("cmpl-")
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
            let prepared = prepare_audio_generate_request(&request, &handle, &config, 4).unwrap();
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
            prepare_audio_generate_request(&request, &handle, &unrestricted, 4)
                .unwrap()
                .request
                .options
                .reasoning_budget
                .is_none()
        );
        body["generation_prompt"] = json!("tok21");
        let request: ChatCompletionRequest = serde_json::from_value(body).unwrap();
        let error = prepare_audio_generate_request(&request, &handle, &config, 4)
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
        let config = ServerConfig {
            max_output_tokens: 128,
            ..ServerConfig::default()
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

        assert!(error.message.contains("2048"), "{}", error.message);
    }

    // A prompt that fills the context leaves nothing to decode, which is a real
    // rejection rather than a budget of zero that would return an empty turn.
    #[test]
    fn a_prompt_that_fills_the_context_is_rejected() {
        let error = admit_output_budget(&request(json!({})), 4096, 4096, Some(4096))
            .expect_err("a full context leaves no room to decode");

        assert!(error.message.contains("4096"), "{}", error.message);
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

#[cfg(test)]
mod channel_gate_tests {
    fn fixture_text(text: &str) -> nxrt_engine::Utf8Text {
        nxrt_engine::Utf8Text::copy_from(
            nxrt_engine::ProcessorAllocationScope::standalone(text.len() as u64),
            text,
            nxrt_engine::ProcessorAllocationRole::Output,
        )
        .unwrap()
    }

    use super::*;
    #[test]
    fn declared_channels_use_the_rendered_prefix_and_never_echo_it() {
        let template = response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor":"<assistant>",
            "fields": {
                "reasoning_content":{"open":"<think>","close":"</think>","content":"text"},
                "content":{"content":"text"}
            }
        }))
        .unwrap();
        let mut parser = response_template::ResponseParser::new(
            None,
            template,
            "history<assistant><think>prior",
            response_template::PrefixOutput::Exclude,
            4096,
        )
        .unwrap();
        let mut content = String::new();
        let mut reasoning = String::new();
        for text in ["new", "</thi", "nk>answer"] {
            let delta = parser.feed(text).unwrap();
            content.push_str(&delta.content);
            reasoning.push_str(&delta.reasoning);
        }
        let tail = parser.finish().unwrap();
        content.push_str(&tail.content);
        reasoning.push_str(&tail.reasoning);
        assert_eq!(content, "answer");
        assert_eq!(reasoning, "new");
    }
    #[test]
    fn buffered_projection_resolves_final_replacements_without_streaming_retractions() {
        let template = response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor":"[a]", "fields":{"content":{"open_pattern":"<c>\\s*","close":"</c>"}}
        }))
        .unwrap();
        let projection = ChatProjection {
            typed_protocol: false,
            minimum_indent: 0,
            template: Some(template),
            prefix: Arc::from("[a]<c>old"),
            prefix_output: response_template::PrefixOutput::Include,
            max_bytes: 4096,
            stop_sequences: Vec::new(),
        };
        let result = GenerateResult {
            channels: None,
            channel_fragments: Default::default(),
            timings: None,
            retained_cache_tokens: 0,
            text_fragments: nxrt_engine::TokenTextFragments::empty(),
            preserved_tokens: Default::default(),
            text: fixture_text("</c><c>"),
            token_ids: nxrt_engine::TokenIds::empty(),
            finish_reason: nxrt_engine::FinishReason::MaxTokens,
            tool_calls: Vec::new(),
            prefix_cache_hit_len: 0,
            logprobs: None,
            budget_cap: None,
        };
        assert_eq!(
            projection.buffered(&result).unwrap(),
            ChannelDelta::default()
        );
    }

    #[test]
    fn undeclared_protocol_is_not_interpreted() {
        let projection = ChatProjection {
            typed_protocol: false,
            minimum_indent: 0,
            template: None,
            prefix: Arc::from(""),
            prefix_output: response_template::PrefixOutput::Include,
            max_bytes: 4096,
            stop_sequences: Vec::new(),
        };
        let mut gate = projection.start().unwrap();
        let text = "to=self<|message|>ordinary text";
        assert_eq!(gate.push_text(text).unwrap().content, text);
        assert_eq!(gate.finish(text).unwrap(), ChannelDelta::default());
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
                            crate::completion_control::ActiveCompletion::unarmed_for_test("model"),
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
                    crate::completion_control::ActiveCompletion::unarmed_for_test("model"),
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
                        crate::completion_control::ActiveCompletion::unarmed_for_test("model"),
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
                crate::completion_control::ActiveCompletion::unarmed_for_test("model"),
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

fn fresh_media_boundary() -> anyhow::Result<String> {
    let mut bytes = [0u8; 16];
    getrandom::fill(&mut bytes).map_err(|e|anyhow::anyhow!("cannot obtain unpredictable media-boundary entropy: {e}; restore OS randomness before rendering media"))?;
    // Let templates recognize media while still proving the span's origin.
    Ok(format!(
        "<__media_nxrt_{}__>",
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    ))
}
fn verified_media_chunks<'a>(
    first: &'a str,
    marker: &str,
    second: &str,
    probe: &str,
) -> anyhow::Result<(&'a str, &'a str)> {
    anyhow::ensure!(
        marker != probe,
        "independent media boundary probes unexpectedly match; regenerate them"
    );
    anyhow::ensure!(
        first.matches(marker).count() == 1 && second.matches(probe).count() == 1,
        "the model chat template must preserve exactly one structured image content part; it dropped, duplicated or rewrote the media boundary. Supply its actual image-capable template rather than embedding a guessed vocabulary marker"
    );
    let (before, after) = first
        .split_once(marker)
        .context("verified media marker disappeared")?;
    let (other_before, other_after) = second
        .split_once(probe)
        .context("verified media probe disappeared")?;
    anyhow::ensure!(
        before == other_before
            && after == other_after
            && !first.contains(probe)
            && !second.contains(marker),
        "the model template changed content around the independently identified image boundary; declare a stable media-chunk template rather than scanning user-visible marker text"
    );
    Ok((before, after))
}

#[cfg(test)]
mod structured_media_span_tests {
    use super::*;
    #[test]
    fn actual_template_preserves_image_origin_amid_literal_marker_text_and_unicode() {
        let request:ChatCompletionRequest=serde_json::from_value(serde_json::json!({"model":"paired","messages":[{"role":"user","content":[{"type":"text","text":"before <__media__> 雪 "},{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}},{"type":"text","text":" after"}]}]})).unwrap();
        let template=ChatTemplate::builtin_default().with_source_override("{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}");
        let render = |marker: &str| {
            render_prompt(
                &request,
                &PromptContext {
                    processor_validation: ProcessorValidation::Standalone,
                    reasoning_defaults: None,
                    chat_template: Some(&template),
                    response_template: None,
                    tool_protocol: None,
                    image_placeholder: Some(marker),
                    generation_defaults: None,
                    default_reasoning_effort: None,
                },
            )
            .unwrap()
        };
        let first = fresh_media_boundary().unwrap();
        let probe = fresh_media_boundary().unwrap();
        let a = render(&first);
        let b = render(&probe);
        let (before, after) = verified_media_chunks(&a, &first, &b, &probe).unwrap();
        assert_eq!(before, "user:before <__media__> 雪 ");
        assert_eq!(after, " afterassistant:");
        assert!(verified_media_chunks("dropped", &first, &b, &probe).is_err());
        assert!(verified_media_chunks(&format!("{first}{first}"), &first, &b, &probe).is_err());
        assert!(
            verified_media_chunks(&a, &first, &format!("changed{probe}suffix"), &probe).is_err()
        );
    }

    #[test]
    fn structured_media_probe_uses_the_template_visible_marker_syntax() {
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model":"paired",
            "messages":[{"role":"user","content":[
                {"type":"text","text":"caption"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}
            ]}]
        }))
        .unwrap();
        let template = ChatTemplate::builtin_default().with_source_override(
            "{% set parts = messages[0].content.split('<__media_') %}\
             {% if parts|length == 2 and parts[1].endswith('__>') %}\
             [INST]<__media_{{ parts[1] }}{{ parts[0] }}[/INST]\
             {% else %}{{ messages[0].content }}{% endif %}",
        );
        let context = PromptContext {
            processor_validation: ProcessorValidation::Standalone,
            reasoning_defaults: None,
            chat_template: Some(&template),
            response_template: None,
            tool_protocol: None,
            image_placeholder: None,
            generation_defaults: None,
            default_reasoning_effort: None,
        };
        let (before, after) = render_verified_image_chunks(&request, &context).unwrap();
        assert_eq!(before, "[INST]");
        assert_eq!(after, "caption[/INST]");
    }
}

fn render_verified_image_chunks(
    request: &ChatCompletionRequest,
    context: &PromptContext<'_>,
) -> anyhow::Result<(String, String)> {
    let marker = fresh_media_boundary()?;
    let probe = fresh_media_boundary()?;
    let first = render_prompt(
        request,
        &PromptContext {
            image_placeholder: Some(&marker),
            ..*context
        },
    )?;
    let second = render_prompt(
        request,
        &PromptContext {
            image_placeholder: Some(&probe),
            ..*context
        },
    )?;
    let (before, after) = verified_media_chunks(&first, &marker, &second, &probe)?;
    Ok((before.into(), after.into()))
}
/// Stable public display marker from pinned mtmd.h's media chunk contract.
/// It is neither a tokenizer ID nor the private boundary used for rendering.
const MEDIA_PREVIEW_MARKER: &str = "<__media__>";
#[derive(serde::Serialize)]
pub(super) struct MediaPromptPreview {
    prompt: String,
    media_spans: Vec<MediaPromptSpan>,
    text_tokens: usize,
    prompt_positions: Option<usize>,
}
#[derive(serde::Serialize)]
struct MediaPromptSpan {
    kind: &'static str,
    image_index: usize,
    byte_offset: usize,
    marker_bytes: usize,
    token_boundary: usize,
    feature_positions: Option<usize>,
}
pub(super) fn render_model_media_preview(
    request: &ChatCompletionRequest,
    handle: &ModelHandle,
    default_reasoning_effort: Option<ReasoningEffort>,
) -> anyhow::Result<Option<MediaPromptPreview>> {
    let Some(contract) = handle
        .multimodal
        .as_ref()
        .and_then(|m| m.vision.as_ref())
        .and_then(|v| v.structured_span())
        .filter(|_| !request.image_urls().is_empty())
    else {
        return Ok(None);
    };
    anyhow::ensure!(
        request.image_urls().len() == 1,
        "prepared image preview currently accepts one structured image span; provide exactly one image content part"
    );
    let context = PromptContext {
        processor_validation: ProcessorValidation::Standalone,
        reasoning_defaults: None,
        chat_template: handle.chat_template.as_deref(),
        response_template: handle.response_template.as_ref(),
        tool_protocol: handle.tool_protocol.as_ref(),
        image_placeholder: None,
        generation_defaults: handle.generation_defaults.as_ref(),
        default_reasoning_effort,
    };
    let (before, after) = render_verified_image_chunks(request, &context)?;
    let after = contract.suffix_with_end_marker(&after);
    let prefix = handle.tokenizer.encode_with_options(
        &before,
        nxrt_model_io::TokenizationOptions {
            add_special: handle.chat_template.is_none(),
            parse_special: true,
        },
    )?;
    let suffix = handle.tokenizer.encode_with_options(
        &after,
        nxrt_model_io::TokenizationOptions {
            add_special: false,
            parse_special: true,
        },
    )?;
    let text_tokens = prefix
        .len()
        .checked_add(suffix.len())
        .context("preview text token count overflow")?;
    // Template previews never retrieve external media.
    let feature_positions = contract.fixed_feature_positions();
    let prompt_positions = feature_positions
        .map(|count| {
            text_tokens
                .checked_add(count)
                .context("preview expanded image position count overflow")
        })
        .transpose()?;
    Ok(Some(MediaPromptPreview {
        prompt: format!("{before}{MEDIA_PREVIEW_MARKER}{after}"),
        media_spans: vec![MediaPromptSpan {
            kind: "image",
            image_index: 0,
            byte_offset: before.len(),
            marker_bytes: MEDIA_PREVIEW_MARKER.len(),
            token_boundary: prefix.len(),
            feature_positions,
        }],
        text_tokens,
        prompt_positions,
    }))
}
