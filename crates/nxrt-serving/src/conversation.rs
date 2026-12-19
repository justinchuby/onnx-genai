//! Conversation ownership and lease-safe admission across worker instances.
use crate::{
    Runtime,
    lease::{ModelSessionPlacement, SessionLeaseGuard},
    prompt::CompletionGeneration,
    registry::{ModelHandle, ModelRegistry, RegistryError},
    session::{SessionCloseError, SessionRegistry, SessionRegistryError},
};
#[derive(Debug, thiserror::Error)]
pub enum ConversationError {
    #[error(transparent)]
    Input(#[from] crate::prompt::InputError),
    #[error(transparent)]
    Submission(#[from] crate::driver::GenerateSubmitError),

    #[error(transparent)]
    Registry(#[from] RegistryError),
    #[error(transparent)]
    Session(#[from] SessionRegistryError),
    #[error(transparent)]
    Package(#[from] nxrt_engine::PackageExecutionError),
    #[error("session creation failed: {0}")]
    Create(#[source] anyhow::Error),
    #[error("session fork failed: {0}")]
    Fork(#[source] anyhow::Error),
    #[error("cannot close session {0}: {1}")]
    Close(String, #[source] SessionCloseError),
    #[error("{0}")]
    Internal(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("{0}")]
    Invalid(String),
}
use ConversationError as Error;
pub async fn create_session(state: &Runtime) -> Result<String, Error> {
    let handle = state
        .registry
        .resolve("")
        .map_err(Error::Registry)?
        .ok_or_else(|| Error::Internal("no model loaded".into()))?;
    let client_id = state
        .sessions
        .next_client_id()
        .map_err(|err| Error::Internal(format!("session id generation failed: {err}")))?;
    let placement = handle
        .engine
        .create_session()
        .await
        .map_err(Error::Create)?;
    // Model-qualified from the moment it exists: the binding names the engine
    // that issued this placement, so every later decision about it — a turn, an
    // eviction, a close — reaches that engine and no other.
    let binding = handle.engine.binding(placement);

    let evicted = match state.sessions.insert(client_id.clone(), binding.clone()) {
        Ok(evicted) => evicted,
        Err(error) => {
            // The registry refused, so nothing names this session. Close it
            // rather than leaving the engine holding a conversation no client
            // can reach — its lease is uncontested, because nothing else has
            // ever seen this placement.
            if let Ok(lease) = state.sessions.acquire_unpublished(binding, &client_id) {
                close_leased_session(&state.registry, lease).await?;
            }
            return Err(Error::Session(error));
        }
    };
    close_evicted_session(&state.registry, evicted).await?;

    Ok(client_id)
}
pub async fn fork_session(
    state: &Runtime,
    source_id: &str,
    position: nxrt_engine::SessionPosition,
) -> Result<String, Error> {
    let binding = state
        .sessions
        .get(source_id)
        .map_err(Error::Session)?
        .ok_or_else(|| Error::NotFound(format!("session {source_id} not found")))?;
    let lease = state
        .sessions
        .acquire(binding.clone(), source_id)
        .map_err(Error::Package)?;
    let model = binding.model().as_str().to_string();
    let handle = state
        .registry
        .resolve(&model)
        .map_err(Error::Registry)?
        .ok_or_else(|| {
            Error::Unavailable(format!(
                "session {source_id} belongs to unloaded model '{model}'"
            ))
        })?;
    handle
        .engine
        .validate_session_binding(&binding)
        .map_err(|error| Error::Conflict(format!("session {source_id}: {error:#}")))?;
    let child_id = state.sessions.next_client_id().map_err(|error| {
        Error::Internal(format!("forked session id generation failed: {error}"))
    })?;
    let publication = handle
        .engine
        .fork_session(lease, position)
        .await
        .map_err(Error::Fork)?;
    let child_binding = handle.engine.binding(publication.placement());
    if let Err(error) = state
        .sessions
        .insert_fork(child_id.clone(), child_binding.clone())
    {
        // Cancellation closes the acknowledgement before waiting. Even if
        // this await is cancelled, the worker closes the child under the actual
        // source lease; no caller-owned cleanup future can orphan it.
        publication.cancel().await.map_err(|error| {
            Error::Unavailable(format!("session fork cleanup failed: {error:#}"))
        })?;
        return Err(Error::Session(error));
    }
    if let Err(error) = publication.commit().await {
        if let Ok(lease) = state.sessions.take_for_close(&child_id) {
            drop(lease);
        }
        return Err(Error::Unavailable(format!(
            "session fork publication failed: {error:#}"
        )));
    }
    Ok(child_id)
}
/// Acquire an exclusive lease before removing the registry entry. Keep
/// the lease until the owner confirms closure, preventing premature reuse.
pub async fn delete_session(state: &Runtime, client_id: &str) -> Result<(), Error> {
    let lease = state
        .sessions
        .take_for_close(client_id)
        .map_err(|error| Error::Close(client_id.to_owned(), error))?;
    close_leased_session(&state.registry, lease).await?;

    Ok(())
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
pub fn lease_bound_session(
    handle: &ModelHandle,
    sessions: &SessionRegistry,
    client_session_id: Option<&str>,
) -> Result<Option<SessionLeaseGuard>, Error> {
    let Some(client_id) = client_session_id else {
        return Ok(None);
    };
    let Some(binding) = sessions.get(client_id).map_err(Error::Session)? else {
        return Ok(None);
    };
    ensure_session_belongs_to_model(handle, &binding, client_id)?;
    sessions
        .acquire(binding, client_id)
        .map(Some)
        .map_err(Error::Package)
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
) -> Result<(), Error> {
    handle
        .engine
        .validate_session_binding(binding)
        .map_err(|error| Error::Conflict(format!("session {client_id}: {error:#}")))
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
pub async fn carried_session_tokens(
    handle: &ModelHandle,
    lease: Option<&SessionLeaseGuard>,
) -> Result<nxrt_engine::SessionPrefillCarry, Error> {
    let Some(lease) = lease else {
        return Ok(nxrt_engine::SessionPrefillCarry::default());
    };
    handle
        .engine
        .session_prefill_carry(lease.placement())
        .await
        .map_err(|err| Error::Internal(format!("session prefill carry failed: {err}")))
}

/// Open the client's session once the request has been admitted, and hold its
/// lease for the turn.
///
/// `held` is the lease already taken for a session that was bound when the
/// request arrived; it is passed straight through, because a turn takes its
/// session's lease exactly once.
pub async fn open_session_after_admission(
    state: &Runtime,
    handle: &ModelHandle,
    client_session_id: Option<&str>,
    held: Option<SessionLeaseGuard>,
    worker: Option<crate::worker::WorkerId>,
) -> Result<Option<SessionLeaseGuard>, Error> {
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
pub fn conversational_session_id<'a>(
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
) -> Result<(), Error> {
    if selected.is_some_and(|worker| worker != owner) {
        return Err(Error::Invalid(format!(
            "id_slot={} conflicts with session owner slot {}; retain its slot or start a new session",
            selected.unwrap().index(),
            owner.index()
        )));
    }
    Ok(())
}

async fn get_or_create_session(
    state: &Runtime,
    handle: &ModelHandle,
    client_id: &str,
    worker: Option<crate::worker::WorkerId>,
) -> Result<SessionLeaseGuard, Error> {
    let sessions = &state.sessions;
    // Bound in the window since the request last looked: this is another
    // request's session now, and taking a turn on it is subject to its lease.
    if let Some(binding) = sessions.get(client_id).map_err(Error::Session)? {
        ensure_session_belongs_to_model(handle, &binding, client_id)?;
        ensure_slot_matches(worker, binding.placement().worker)?;
        return sessions.acquire(binding, client_id).map_err(Error::Package);
    }

    let opened = handle
        .engine
        .create_session_on(worker)
        .await
        .map_err(Error::Create)?;
    let binding = handle.engine.binding(opened);
    // Nothing else can name a session this request has not published yet, so
    // this cannot conflict — and taking it here means the session is leased
    // from the moment it exists, whichever way the claim below resolves.
    let lease = sessions
        .acquire_unpublished(binding.clone(), client_id)
        .map_err(Error::Package)?;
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
                .map_err(Error::Package)
        }
        Ok(crate::session::SessionClaim::Claimed { evicted }) => {
            close_evicted_session(&state.registry, evicted).await?;
            Ok(lease)
        }
        Err(error) => {
            close_leased_session(&state.registry, lease).await?;
            Err(Error::Session(error))
        }
    }
}

/// Close a session the registry let go of, on the model that owns it, under the
/// lease it was handed back holding.
///
/// The engine is resolved from the guard rather than passed in. That is the
/// whole point of the guard carrying a model: the registry spans every loaded
/// model, so the conversation an eviction hands back is routinely *not* the one
/// the evicting request is working on. Closing it on the caller's engine would
/// have destroyed whatever conversation happened to share its placement there —
/// and two engines sharing a placement is the normal case, since every engine
/// numbers its sessions from its own counter.
///
/// The guard is consumed here, so the lease is released exactly when the engine
/// has answered — never earlier, which would let a turn start on a session that
/// is being closed, and never later, which would strand the id.
async fn close_leased_session(
    registry: &ModelRegistry,
    lease: SessionLeaseGuard,
) -> Result<(), Error> {
    let model = lease.model().as_str().to_string();
    let Some(handle) = registry.resolve(&model).map_err(Error::Registry)? else {
        // The model was unloaded while this conversation was bound to it. Its
        // engine — and therefore the session — is already gone, so there is
        // nothing left to close; dropping the guard frees the lease.
        tracing::warn!(
            model = %model,
            "session's model is no longer loaded; its engine session went with it",
        );
        return Ok(());
    };
    if lease.placement().instance() != handle.engine.workers.model_instance() {
        // No current engine can interpret a retired pool's local ids. An old
        // in-flight handle retains its own state until that owner is released.
        tracing::debug!(model=%model,"retired session removed without touching the current model instance");
        return Ok(());
    }
    handle.engine.close_session(lease).await.map_err(|err| {
        err.chain()
            .find_map(|source| source.downcast_ref::<crate::worker::WorkerUnavailable>())
            .map_or_else(
                || Error::Internal(format!("session close failed: {err}")),
                |unavailable| Error::Unavailable(unavailable.to_string()),
            )
    })
}

/// Close an evicted binding, if the registry handed one back.
async fn close_evicted_session(
    registry: &ModelRegistry,
    evicted: Option<SessionLeaseGuard>,
) -> Result<(), Error> {
    match evicted {
        Some(evicted) => close_leased_session(registry, evicted).await,
        None => Ok(()),
    }
}

use crate::{
    completion_control::Registration,
    driver::{DriverGeneration, GenerationDelivery},
    prompt::{self, ChannelGate, ChatProjection, PreparedChatInput},
    types::ChatCompletionRequest,
    worker::SessionPlacement,
};

/// An enqueued turn. Keep the registration alive through the final event.
/// Await the driver's admission before exposing a successful streaming response.
pub struct SubmittedChat {
    pub generation: DriverGeneration,
    pub projection: ChatProjection,
    pub initial_gate: ChannelGate,
    pub registration: Registration,
    /// Positions charged against the attention window, including carried history.
    pub prompt_tokens: usize,
    /// Actual prefill work, excluding reused positions.
    pub prefilled_tokens: usize,
    pub placement: Option<SessionPlacement>,
}

/// Apply the model's prompt and media contracts, admit the context and
/// enqueue one chat turn. The id must be unique among live completions.
/// A rejected prompt never creates a conversation or evicts a live one.
pub async fn submit_chat(
    runtime: &Runtime,
    handle: &ModelHandle,
    request: &ChatCompletionRequest,
    client_session_id: Option<&str>,
    id: &str,
    delivery: GenerationDelivery,
) -> Result<SubmittedChat, ConversationError> {
    let config = &runtime.config;
    prompt::validate_request(request, config)?;
    prompt::validate_extensions(request)?;
    prompt::validate_slot_selection(request, handle)?;
    let worker = prompt::selected_slot(request)?;
    let budget = request.output_budget(config.max_output_tokens);
    let PreparedChatInput {
        prepared,
        pipeline_input,
    } = prompt::prepare_chat_input(
        request,
        handle,
        config,
        client_session_id.is_some(),
        budget,
        prompt::reserved_output_tokens(request, config.max_output_tokens),
    )
    .await?;
    // The lease covers the carry read and the subsequent submission. Opening a
    // fresh session is delayed until every fallible input check has succeeded.
    let lease = lease_bound_session(handle, &runtime.sessions, client_session_id)?;
    let carry = carried_session_tokens(handle, lease.as_ref()).await?;
    let count = |history: usize| {
        history.checked_add(prepared.prompt_tokens)
        .ok_or_else(|| Error::Invalid("prompt plus carried session tokens overflowed, shorten the input or start a fresh session".into()))
    };
    let prompt_tokens = count(carry.attended)?;
    let prefilled_tokens = count(carry.reprefilled)?;
    let budget =
        prompt::admit_output_budget(request, prompt_tokens, budget, handle.model_max_context)?;
    let projection = ChatProjection::new(handle, &prepared, request, config.output_buffer_bytes)?;
    let initial_gate = projection
        .start()
        .map_err(|e| Error::Invalid(format!("response prefix is invalid: {e:#}")))?;
    let registration = runtime.completion_controls.register_request(
        id,
        handle,
        request,
        &prepared.request.options,
    )?;
    let mut generation_request = prepared.request;
    generation_request.options.max_new_tokens = budget;
    generation_request.options.max_context = handle.model_max_context;
    let policy = crate::tool_protocol::request_policy(request, handle.tool_protocol.as_ref())
        .map_err(|e| Error::Invalid(format!("admit declared tool call policy: {e}")))?;
    let session =
        open_session_after_admission(runtime, handle, client_session_id, lease, worker).await?;
    let placement = session.as_ref().map(SessionLeaseGuard::placement);
    let generation = handle
        .engine
        .submit_generation(
            session,
            generation_request,
            policy,
            pipeline_input,
            delivery,
            worker,
        )
        .await
        .map_err(Error::Submission)?;
    Ok(SubmittedChat {
        generation,
        projection,
        initial_gate,
        registration,
        prompt_tokens,
        prefilled_tokens,
        placement,
    })
}

use crate::{
    prompt::{InputError, PreparedCompletion, admit_output_budget},
    types::CompletionRequest,
};
use std::sync::Arc;

/// An admitted raw completion. Keep its resolved model and sampling controls
/// with it so a hot reload cannot change the tokenizer or execution owner.
pub struct CompletionPlan {
    model: Arc<ModelHandle>,
    sampling: Arc<ChatCompletionRequest>,
    prepared: PreparedCompletion,
}
pub struct SubmittedCompletion {
    pub generation: DriverGeneration,
    pub registration: Registration,
    pub prompt_tokens: usize,
    pub prefilled_tokens: usize,
}
impl CompletionPlan {
    pub fn prepare(
        runtime: &Runtime,
        model: &Arc<ModelHandle>,
        request: &CompletionRequest,
    ) -> Result<Self, InputError> {
        prompt::validate_request(&request.sampling, &runtime.config)?;
        prompt::validate_extensions(&request.sampling)?;
        let mut prepared = prompt::prepare_completion(request, model, &runtime.config)?;
        let prompt_tokens = prepared.prompt_tokens;
        admit_completion_output(
            &mut prepared,
            &request.sampling,
            prompt_tokens,
            &runtime.config,
            model.model_max_context,
        )?;
        let options = prepared.generation.options_mut();
        if options.constraint.is_some() || options.reasoning_budget.is_some() {
            prompt::validate_request_processors(
                options,
                &model.tokenizer,
                prompt::ProcessorValidation::DriverOwnedBeforeSse,
            )
            .map_err(|e| {
                InputError::invalid_request(format!("invalid completion constraint: {e:#}"))
            })?;
        }
        Ok(Self {
            model: Arc::clone(model),
            sampling: Arc::clone(&request.sampling),
            prepared,
        })
    }
    /// Each member of one prompt batch inherits the first selection, even if
    /// a concurrent admin request changes the active adapter.
    pub fn prepare_sibling(
        &self,
        runtime: &Runtime,
        request: &CompletionRequest,
    ) -> Result<Self, InputError> {
        if !Arc::ptr_eq(&self.sampling, &request.sampling) {
            return Err(InputError::invalid_request(
                "batch prompts must share the first prompt's sampling controls; submit separate batches for independent controls",
            ));
        }
        let mut plan = Self::prepare(runtime, &self.model, request)?;
        let options = match &self.prepared.generation {
            CompletionGeneration::Plain(req) => &req.options,
            CompletionGeneration::Fim { options, .. } => options,
        };
        plan.prepared.generation.options_mut().adapter_selection =
            options.adapter_selection.clone();
        Ok(plan)
    }
    pub async fn submit(
        self,
        runtime: &Runtime,
        id: &str,
        client_session_id: Option<&str>,
    ) -> Result<SubmittedCompletion, Error> {
        let Self {
            model,
            sampling,
            mut prepared,
        } = self;
        let conversational = conversational_session_id(&prepared.generation, client_session_id);
        if client_session_id.is_some() && conversational.is_none() {
            return Err(Error::Invalid(
                "FIM completions are stateless; remove the session id".into(),
            ));
        }
        let lease = lease_bound_session(&model, &runtime.sessions, conversational)?;
        let carried = carried_session_tokens(&model, lease.as_ref()).await?;
        let count = |n: usize| {
            n.checked_add(prepared.prompt_tokens)
            .ok_or_else(||Error::Invalid("prompt plus session length overflowed; shorten the prompt or begin a new session".into()))
        };
        let prompt_tokens = count(carried.attended)?;
        let prefilled_tokens = count(carried.reprefilled)?;
        admit_completion_output(
            &mut prepared,
            &sampling,
            prompt_tokens,
            &runtime.config,
            model.model_max_context,
        )?;
        let registration = runtime.completion_controls.register_request(
            id,
            &model,
            &sampling,
            prepared.generation.options_mut(),
        )?;
        let worker = prompt::selected_slot(&sampling)?;
        let session =
            open_session_after_admission(runtime, &model, conversational, lease, worker).await?;
        let generation = submit_completion(
            &model,
            prepared.generation,
            session,
            GenerationDelivery::from_stream(sampling.stream),
            worker,
        )
        .await?;
        Ok(SubmittedCompletion {
            generation,
            registration,
            prompt_tokens,
            prefilled_tokens,
        })
    }
}
fn admit_completion_output(
    prepared: &mut PreparedCompletion,
    request: &ChatCompletionRequest,
    prompt_tokens: usize,
    config: &crate::RuntimeConfig,
    max_context: Option<usize>,
) -> Result<(), InputError> {
    prepared.generation.options_mut().max_constraint_bytes = config.output_buffer_bytes;
    prepared.generation.options_mut().max_new_tokens = admit_output_budget(
        request,
        prompt_tokens,
        request.output_budget(config.max_output_tokens),
        max_context,
    )?;
    Ok(())
}
async fn submit_completion(
    handle: &ModelHandle,
    generation: CompletionGeneration,
    session: Option<SessionLeaseGuard>,
    delivery_mode: crate::driver::GenerationDelivery,
    selected_worker: Option<crate::worker::WorkerId>,
) -> Result<DriverGeneration, Error> {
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
            .map_err(Error::Submission),
        CompletionGeneration::Fim { tokens, options } => {
            let fim_config = handle
                .fim_config
                .clone()
                .ok_or_else(|| Error::Invalid("FIM is not supported by this model".into()))?;
            handle
                .engine
                .generate_fim_on(tokens, fim_config, options, delivery_mode, selected_worker)
                .await
                .map_err(Error::Submission)
        }
    }
}
