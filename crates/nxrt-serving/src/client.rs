//! Async entry points shared by applications with different transports.
use crate::{
    ParallelWorkerCount, Runtime, RuntimeConfig,
    completion_control::{Registration, new_id},
    conversation::{SubmittedChat, submit_chat},
    driver::{DriverEvent, DriverEventReceiver, DriverGeneration, GenerationDelivery},
    prompt::{ChannelDelta, ChannelGate},
    registry::ModelRequestLease,
    types::{ChatCompletionRequest, ChatMessage},
};
use anyhow::{Context, Result};
use nxrt_engine::{GenerateRequest, GenerateResult, ToolCallPolicy};
use std::path::PathBuf;

/// Configure a single model. Use Runtime::load_from_specs for a catalog.
#[derive(Default)]
pub struct RuntimeBuilder {
    path: Option<PathBuf>,
    parallel: Option<usize>,
    config: RuntimeConfig,
}
impl RuntimeBuilder {
    pub fn model(mut self, path: impl Into<PathBuf>) -> Self {
        self.path = Some(path.into());
        self
    }
    pub fn config(mut self, config: RuntimeConfig) -> Self {
        self.config = config;
        self
    }
    pub fn parallel(mut self, count: usize) -> Self {
        self.parallel = Some(count);
        self
    }
    pub fn max_batch(mut self, rows: usize) -> Self {
        self.config.max_batch = Some(rows);
        self
    }
    /// Keep model initialization and owner handshakes off async executor threads.
    pub async fn build(mut self) -> Result<Runtime> {
        if let Some(count) = self.parallel {
            self.config.parallel = ParallelWorkerCount::new(count).map_err(anyhow::Error::msg)?;
        }
        let path = self
            .path
            .context("missing model directory, call .model(path) before build")?;
        tokio::task::spawn_blocking(move || Runtime::load_with_config(&path, None, self.config))
            .await
            .context("model initialization worker stopped")?
    }
}

impl Runtime {
    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::default()
    }
    pub fn chat(&self, messages: Vec<ChatMessage>) -> Chat<'_> {
        self.chat_request(ChatCompletionRequest::new(messages))
    }
    pub fn chat_request(&self, request: ChatCompletionRequest) -> Chat<'_> {
        Chat {
            runtime: self,
            request,
            session: None,
        }
    }
    /// Run a raw prompt on the default model. The caller owns sampling options.
    pub async fn generate(&self, request: GenerateRequest) -> Result<Generation> {
        self.generate_on("", request).await
    }
    pub async fn generate_on(&self, model: &str, request: GenerateRequest) -> Result<Generation> {
        anyhow::ensure!(
            request.options.max_new_tokens <= self.config.max_output_tokens,
            "max_new_tokens exceeds the configured output limit of {}, reduce the request budget",
            self.config.max_output_tokens
        );
        let handle = self.registry.resolve_or_load(model).await?;
        let _lease = handle.acquire_lease();
        let generation = handle
            .engine
            .generate_on(
                None,
                request,
                ToolCallPolicy::Disabled,
                None,
                GenerationDelivery::Buffered,
                None,
            )
            .await?;
        collect(admit(generation).await?).await
    }
}

/// Terminal generation and any committed auxiliary workflow records.
pub struct Generation {
    pub result: GenerateResult,
    pub publications: Vec<serde_json::Value>,
}

async fn admit(generation: DriverGeneration) -> Result<DriverEventReceiver> {
    generation
        .admission
        .await
        .context("model worker exited before admission, check worker status")??;
    Ok(generation.events)
}

async fn collect(mut events: DriverEventReceiver) -> Result<Generation> {
    let mut publications = Vec::new();
    while let Some(event) = events.recv().await {
        match event {
            DriverEvent::PromptProgress(_) | DriverEvent::Token(_) => {}
            DriverEvent::WorkflowPublications(batch) => publications.extend(batch),
            DriverEvent::Finished(result) => {
                return Ok(Generation {
                    result,
                    publications,
                });
            }
            DriverEvent::Error(error) => return Err(error.into()),
        }
    }
    anyhow::bail!(
        "generation ended without a terminal result, check worker health and output backpressure"
    )
}

pub struct Chat<'a> {
    runtime: &'a Runtime,
    request: ChatCompletionRequest,
    session: Option<String>,
}
impl Chat<'_> {
    pub fn model(mut self, id: impl Into<String>) -> Self {
        self.request.model = id.into();
        self
    }
    pub fn session(mut self, id: impl Into<String>) -> Self {
        self.session = Some(id.into());
        self
    }
    pub fn max_tokens(mut self, limit: usize) -> Self {
        self.request.max_completion_tokens = Some(limit);
        self
    }
    async fn submit(
        mut self,
        delivery: GenerationDelivery,
    ) -> Result<(String, ModelRequestLease, SubmittedChat)> {
        let handle = self
            .runtime
            .registry
            .resolve_or_load(&self.request.model)
            .await?;
        let lease = handle.acquire_lease();
        self.request.model = handle.id.clone();
        self.request.stream = delivery == GenerationDelivery::Streaming;
        if let Some(default) = &handle.output_constraint {
            default.apply_typed_chat(&mut self.request)?;
        }
        let id = new_id("chatcmpl-")?;
        let turn = submit_chat(
            self.runtime,
            &handle,
            &self.request,
            self.session.as_deref(),
            &id,
            delivery,
        )
        .await?;
        Ok((id, lease, turn))
    }
    pub async fn generate(self) -> Result<ChatResponse> {
        let (_, _lease, turn) = self.submit(GenerationDelivery::Buffered).await?;
        let events = admit(turn.generation).await?;
        crate::metrics::add_prompt_tokens(turn.prefilled_tokens);
        let generation = collect(events).await?;
        let output = turn.projection.buffered(&generation.result)?;
        Ok(ChatResponse {
            output,
            generation,
            prompt_tokens: turn.prompt_tokens,
        })
    }
    /// Dropping the stream closes the bounded receiver, signalling cancellation
    /// to the owner. No relay task or unbounded per-token channel is created.
    pub async fn stream(self) -> Result<ChatStream> {
        let (id, lease, turn) = self.submit(GenerationDelivery::Streaming).await?;
        let events = admit(turn.generation).await?;
        crate::metrics::add_prompt_tokens(turn.prefilled_tokens);
        Ok(ChatStream {
            id,
            prompt_tokens: turn.prompt_tokens,
            active: Some(Active {
                events,
                gate: turn.initial_gate,
                _registration: turn.registration,
                _lease: lease,
            }),
            finished: None,
            publications: Vec::new(),
        })
    }
}
pub struct ChatResponse {
    pub output: ChannelDelta,
    pub generation: Generation,
    pub prompt_tokens: usize,
}

struct Active {
    events: DriverEventReceiver,
    gate: ChannelGate,
    _registration: Registration,
    _lease: ModelRequestLease,
}

pub struct ChatStream {
    pub id: String,
    pub prompt_tokens: usize,
    active: Option<Active>,
    finished: Option<GenerateResult>,
    publications: Vec<serde_json::Value>,
}
impl ChatStream {
    /// Yield only visible channel deltas. The final call flushes incomplete
    /// stop boundaries. Errors terminate the stream and release the route.
    pub async fn next(&mut self) -> Option<Result<ChannelDelta>> {
        loop {
            let active = self.active.as_mut()?;
            let delta = match active.events.recv().await {
                Some(DriverEvent::PromptProgress(_)) => continue,
                Some(DriverEvent::WorkflowPublications(batch)) => {
                    self.publications.extend(batch);
                    continue;
                }
                Some(DriverEvent::Token(token)) => active.gate.push_visible(&token),
                Some(DriverEvent::Finished(result)) => {
                    let last = self.active.take()?.gate.finish_visible(&result);
                    if last.is_ok() {
                        self.finished = Some(result);
                    }
                    last
                }
                Some(DriverEvent::Error(error)) => Err(error.into()),
                None => Err(anyhow::anyhow!(
                    "chat stream closed before completion, check the model worker and consumer speed"
                )),
            };
            if delta.is_err() {
                self.active = None;
            }
            if delta
                .as_ref()
                .is_ok_and(|d| d.content.is_empty() && d.reasoning.is_empty())
            {
                continue;
            }
            return Some(delta);
        }
    }
    /// Available after the terminal event, including token IDs, timings and tool calls.
    pub fn result(&self) -> Option<&GenerateResult> {
        self.finished.as_ref()
    }
    pub fn publications(&self) -> &[serde_json::Value] {
        &self.publications
    }
}
