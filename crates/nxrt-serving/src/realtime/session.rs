//! Transport-independent realtime connection and event processing.
use super::{
    RealtimeConnection, RealtimeInputOwned, RealtimeLimits,
    conditioning::{Conditioning, PromptOperation},
    conversation::{CompletedToolCall, Conversation, ItemId, ResponseId, ResponseKind},
    events::{ResponseEnd, ResponseEvents, TranscriptionEvents},
    pcm::PcmInput,
    settings::{Capabilities, Modalities, OutputBudget, ResponseOptions, SessionSettings},
    tools::ToolArguments,
};
use crate::registry::ModelHandle;
use anyhow::{Context, ensure};
use nxrt_engine::{realtime::RealtimeTokenBudget, tokenization::TokenTextDecoder};
use nxrt_metadata::{RealtimeMode, ToolCallStream, ToolParseOutcome, realtime::RealtimeContract};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    num::{NonZeroU32, NonZeroUsize},
    sync::Arc,
};
use tokio::sync::{mpsc, oneshot};

pub enum WireOutput {
    Event(Value),
    Close,
}
pub struct Outgoing {
    pub value: WireOutput,
    pub flushed: Option<oneshot::Sender<()>>,
}
pub type Incoming = Result<Value, String>;
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("{0}")]
    Internal(String),
}
impl RealtimeSession {
    /// Reserve a native owner and prepare a realtime conversation. Dropping
    /// the session cancels its worker and releases the slot after cleanup.
    pub async fn open(
        model: Arc<ModelHandle>,
        limits: RealtimeLimits,
        max_output_tokens: usize,
    ) -> Result<Self, OpenError> {
        let contract=model.engine.realtime.clone().ok_or_else(||OpenError::Invalid("selected model has no realtime profile; load a package declaring native realtime session quanta".into()))?;

        if contract.spec().input_frame_samples > limits.native_samples.get() {
            return Err(OpenError::Invalid(
            "model realtime input frame exceeds ServerConfig.realtime.native_samples; select a smaller frame or increase that audio memory budget".into(),
        ));
        }
        let rate = NonZeroU32::new(contract.spec().input_sample_rate_hz).ok_or_else(|| {
            OpenError::Internal(
                "admitted realtime profile has zero input rate; repair the package".into(),
            )
        })?;
        let budget =
            NonZeroU32::new(max_output_tokens.min(i32::MAX as usize) as u32).ok_or_else(|| {
                OpenError::Internal("server max_output_tokens must be positive".into())
            })?;
        let settings = SessionSettings::new(
            contract.spec().default_mode,
            rate,
            OutputBudget::Tokens(budget),
        );
        let conditioning = Conditioning::new(
            contract.spec(),
            nxrt_model_io::TemplateLimits {
                max_output_bytes: limits.prompt_bytes,
                max_operations: limits.template_operations,
            },
            limits.prompt_tokens,
        );
        let initial_tokens = conditioning
            .tokens(
                &model.tokenizer,
                &contract,
                &settings,
                PromptOperation::SessionStart,
                "",
                None,
            )
            .map_err(|error| {
                OpenError::Internal(format!("admit model realtime prompting: {error:#}"))
            })?;
        let (native, initial_output) = model
            .engine
            .open_realtime(settings.mode, initial_tokens, limits.text)
            .await
            .map_err(|error| {
                OpenError::Unavailable(format!("open native realtime session: {error:#}"))
            })?;
        let id = id("sess_").map_err(|error| OpenError::Internal(error.to_string()))?;

        let runner = RealtimeSession {
            model,
            contract,
            limits,
            settings,
            conditioning,
            native,
            id,
            conversation: Conversation::default(),
            pcm: None,
            active: None,
            configured: true,
            needs_input: initial_output.needs_input,
            pending_commit: false,
            tool_arguments: ToolArguments::default(),
        };

        Ok(runner)
    }
}
fn id(prefix: &str) -> anyhow::Result<String> {
    crate::completion_control::new_id(prefix)
        .map_err(|error| anyhow::anyhow!("allocate realtime ID from host randomness: {error:?}"))
}
fn string<'a>(object: &'a Value, key: &str) -> anyhow::Result<&'a str> {
    object
        .get(key)
        .and_then(Value::as_str)
        .with_context(|| format!("realtime field {key} must be a string"))
}
enum FailureKind {
    Protocol(super::conversation::ProtocolErrorKind),
    Native,
    Admission,
}
struct Failure {
    message: String,
    kind: FailureKind,
}
impl Failure {
    fn fatal(&self) -> bool {
        matches!(self.kind, FailureKind::Native)
    }
    fn error_type(&self) -> &'static str {
        match self.kind {
            FailureKind::Protocol(kind) => kind.error_type(),
            FailureKind::Native | FailureKind::Admission => "server_error",
        }
    }
    fn invalid(error: impl std::fmt::Display) -> Self {
        Self {
            message: error.to_string(),
            kind: FailureKind::Protocol(super::conversation::ProtocolErrorKind::InvalidRequest),
        }
    }
    fn admission(error: anyhow::Error) -> Self {
        if error
            .chain()
            .any(|source| source.is::<nxrt_engine::ProcessorConfigurationError>())
        {
            return Self::invalid(format!("{error:#}"));
        }
        Self {
            message: format!("{error:#}"),
            kind: FailureKind::Admission,
        }
    }
    fn native(error: anyhow::Error) -> Self {
        Self {
            message: format!("{error:#}"),
            kind: FailureKind::Native,
        }
    }
}
impl From<super::conversation::ProtocolError> for Failure {
    fn from(error: super::conversation::ProtocolError) -> Self {
        Self {
            kind: FailureKind::Protocol(error.kind),
            message: error.to_string(),
        }
    }
}
struct ToolText {
    protocol: nxrt_metadata::ToolProtocol,
    stream: ToolCallStream,
    channel: Option<nxrt_metadata::tool_protocol::channel_xml::ChannelXmlCursor>,
    raw: String,
    published: usize,
    bindings: Vec<ToolBinding>,
}
struct ToolBinding {
    wire_id: String,
    item_id: String,
    name: String,
    model_id: Option<String>,
}
impl ToolText {
    fn fragments(
        &mut self,
        parameters: &ToolArguments,
        renderer: &mut ResponseEvents,
        text_enabled: bool,
    ) -> anyhow::Result<Vec<Value>> {
        let legacy;
        let snapshots = if let Some(channel) = &self.channel {
            channel.borrowed_fragments()
        } else {
            legacy = self.stream.fragments(self.protocol)?;
            &legacy
        };
        let admitted = parameters.admit_fragments(snapshots)?;
        let mut events = Vec::new();
        let prefix = self
            .channel
            .as_ref()
            .map(|cursor| cursor.borrowed_content())
            .or_else(|| self.protocol.content_prefix_before_envelope(&self.raw));
        if let Some(prefix) = prefix {
            ensure!(
                self.published <= prefix.len(),
                "realtime function-key trigger was published as plain text before its identity completed; invalidate this response"
            );
            if text_enabled {
                events.extend(renderer.text(&prefix[self.published..])?);
            }
            self.published = prefix.len();
        }
        for proof in admitted {
            let fragment = proof.fragment();
            if self.bindings.len() == fragment.index {
                let wire_id = match &fragment.id {
                    Some(id) => id.clone(),
                    None => id("call_")?,
                };
                ensure!(
                    !self
                        .bindings
                        .iter()
                        .any(|binding| binding.wire_id == wire_id),
                    "realtime model call ID collides with an already projected call; emit distinct function IDs"
                );
                self.bindings.push(ToolBinding {
                    wire_id,
                    item_id: id("item_")?,
                    name: fragment.name.clone(),
                    model_id: fragment.id.clone(),
                });
            }
            let binding = self.bindings.get_mut(fragment.index)
                .context("realtime function fragment skipped a preceding call identity; repair the model protocol parser")?;
            ensure!(
                binding.name == fragment.name
                    && binding
                        .model_id
                        .as_ref()
                        .is_none_or(|model_id| fragment.id.as_ref() == Some(model_id)),
                "realtime function fragment changed an already decoded model identity; repair the model tool protocol"
            );
            if binding.model_id.is_none() {
                binding.model_id.clone_from(&fragment.id);
            }
            events.extend(renderer.tool_fragment(&proof, &binding.wire_id, &binding.item_id)?);
        }
        Ok(events)
    }
}
enum Rendered {
    Response(ResponseEvents),
    Transcription(TranscriptionEvents),
}
struct Active {
    id: ResponseId,
    renderer: Rendered,
    tools: Option<ToolText>,
    tool_arguments: ToolArguments,
    budget: OutputBudget,
    used: u64,
    text_enabled: bool,
    audio_enabled: bool,
    // Own the publication lease until renderer/tool buffers have dropped.
    decoder: TokenTextDecoder,
}
pub struct RealtimeSession {
    model: Arc<ModelHandle>,
    contract: Arc<RealtimeContract>,
    limits: RealtimeLimits,
    settings: SessionSettings,
    conditioning: Conditioning,
    native: RealtimeConnection,
    id: String,
    conversation: Conversation,
    pcm: Option<PcmInput>,
    active: Option<Active>,
    configured: bool,
    needs_input: bool,
    pending_commit: bool,
    tool_arguments: ToolArguments,
}
impl RealtimeSession {
    async fn emit(&self, out: &mpsc::Sender<Outgoing>, value: Value) -> anyhow::Result<()> {
        out.send(Outgoing {
            value: WireOutput::Event(value),
            flushed: None,
        })
        .await
        .context("realtime output writer closed")
    }
    async fn error(&self, out: &mpsc::Sender<Outgoing>, failure: &Failure) -> anyhow::Result<()> {
        let value = json!({"type":"error","error":{"type":failure.error_type(),"code":null,"message":failure.message,"param":null}});
        if failure.fatal() {
            let (flushed, reply) = oneshot::channel();
            out.send(Outgoing {
                value: WireOutput::Event(value),
                flushed: Some(flushed),
            })
            .await
            .context("realtime error writer closed")?;
            let _ = tokio::time::timeout(self.limits.write_timeout, reply).await;
            return Ok(());
        }
        self.emit(out, value).await
    }
    /// Drive JSON events over bounded channels. Acknowledge a requested
    /// flush after delivery so fatal errors reach the caller before shutdown.
    pub async fn run(
        mut self,
        input: &mut mpsc::Receiver<Incoming>,
        out: &mpsc::Sender<Outgoing>,
    ) -> anyhow::Result<()> {
        self.emit(out,json!({"type":"session.created","session":self.settings.snapshot(&self.id,&self.model.id,&self.contract)})).await?;
        loop {
            let asr_active = self
                .conversation
                .active()
                .is_some_and(|active| matches!(active.kind, ResponseKind::Transcription { .. }));
            if !(asr_active && self.pending_commit) {
                match input.try_recv() {
                    Ok(event) => {
                        if !self.event_result(event, out).await? {
                            return Ok(());
                        }
                        continue;
                    }
                    Err(mpsc::error::TryRecvError::Disconnected) => return Ok(()),
                    Err(mpsc::error::TryRecvError::Empty) => {}
                }
            }
            match self.drive_ready(asr_active, out).await {
                Ok(true) => continue,
                Ok(false) => {}
                Err(failure) => {
                    self.error(out, &failure).await?;
                    if failure.fatal() {
                        return Ok(());
                    }
                }
            }
            let Some(event) = input.recv().await else {
                return Ok(());
            };
            if !self.event_result(event, out).await? {
                return Ok(());
            }
        }
    }
    async fn drive_ready(
        &mut self,
        asr_active: bool,
        out: &mpsc::Sender<Outgoing>,
    ) -> Result<bool, Failure> {
        if self.budget_exhausted() {
            self.quantum(RealtimeInputOwned::Cancel, false, out).await?;
            return Ok(true);
        }
        if !asr_active {
            let frame = self
                .pcm
                .as_mut()
                .map(PcmInput::next_frame)
                .transpose()
                .map_err(Failure::native)?
                .flatten();
            if let Some(frame) = frame {
                self.configure().await?;
                self.quantum(RealtimeInputOwned::Audio(frame), false, out)
                    .await?;
                return Ok(true);
            }
            if self.pending_commit {
                self.pending_commit = false;
                self.commit(out).await?;
                return Ok(true);
            }
        }
        if self.active.is_some() && !self.needs_input {
            self.quantum(RealtimeInputOwned::Poll, false, out).await?;
            return Ok(true);
        }
        Ok(false)
    }
    async fn event_result(
        &mut self,
        event: Incoming,
        out: &mpsc::Sender<Outgoing>,
    ) -> anyhow::Result<bool> {
        if self.budget_exhausted()
            && let Err(failure) = self.quantum(RealtimeInputOwned::Cancel, false, out).await
        {
            self.error(out, &failure).await?;
            return Ok(false);
        }
        let result = match event {
            Ok(event) => self.event(event, out).await,
            Err(error) => Err(Failure::invalid(error)),
        };
        if let Err(failure) = result {
            self.error(out, &failure).await?;
            return Ok(!failure.fatal());
        }
        Ok(true)
    }
    async fn configure(&mut self) -> Result<(), Failure> {
        if self.configured {
            return Ok(());
        }
        let tokens = self
            .conditioning
            .tokens(
                &self.model.tokenizer,
                &self.contract,
                &self.settings,
                PromptOperation::SessionStart,
                "",
                None,
            )
            .map_err(Failure::native)?;
        self.native.set_budget(RealtimeTokenBudget::Unlimited);
        let output = self
            .native
            .step(RealtimeInputOwned::Configure {
                mode: self.settings.mode,
                tokens,
            })
            .await
            .map_err(Failure::native)?;
        self.needs_input = output.needs_input;
        self.configured = true;
        Ok(())
    }
    fn response_constraint(
        &self,
        arguments: &ToolArguments,
        options: &ResponseOptions,
    ) -> anyhow::Result<Option<nxrt_engine::GenerateConstraint>> {
        let request: crate::types::ChatCompletionRequest = serde_json::from_value(json!({
            "messages": [],
            "tools": crate::tool_protocol::responses_tools(Value::Array(arguments.definitions().to_vec()))?,
            "tool_choice": super::settings::choice_name(&options.tool_choice),
        }))?;
        match self
            .model
            .tool_protocol
            .as_ref()
            .map(|protocol| protocol.output_constraint(&request))
            .transpose()?
        {
            Some(crate::tool_protocol::ToolOutputConstraint::Set(constraint)) => Ok(constraint),
            _ => Ok(None),
        }
    }
    fn duplex_constraint(&self) -> Result<Option<nxrt_engine::GenerateConstraint>, Failure> {
        let constraint = self
            .response_constraint(&self.tool_arguments, &self.settings.response)
            .map_err(Failure::invalid)?;
        if self.settings.response.tool_choice == crate::types::ToolChoiceMode::Required {
            if constraint.is_none() {
                return Err(Failure::invalid(
                    "input-driven duplex tool_choice=required needs a declared protocol with native constraint-guided sampling; this protocol has no supported forcing plan",
                ));
            }
            if self.contract.spec().inputs.token_mask.is_none() {
                return Err(Failure::invalid(format!(
                    "input-driven duplex tool_choice=required needs profiles.{}.realtime.inputs.token_mask; export a workflow consuming the mask before selecting text tokens",
                    self.contract.profile()
                )));
            }
        }
        Ok(constraint)
    }
    fn new_pcm(&self) -> anyhow::Result<PcmInput> {
        PcmInput::new(
            self.settings.input_rate,
            NonZeroU32::new(self.contract.spec().input_sample_rate_hz)
                .context("admitted realtime native rate is zero")?,
            NonZeroUsize::new(self.contract.spec().input_frame_samples)
                .context("admitted realtime native frame is zero")?,
            self.limits.source_bytes,
            self.limits.native_samples,
        )
    }
    fn channel_contract(
        &self,
        arguments: &ToolArguments,
        options: &ResponseOptions,
        actual_prefill: Option<&str>,
    ) -> anyhow::Result<
        Option<(
            super::ChannelContract,
            nxrt_metadata::tool_protocol::channel_xml::ChannelXmlCursor,
        )>,
    > {
        use nxrt_metadata::tool_protocol::channel_xml as wire;
        if self
            .model
            .tool_protocol
            .as_ref()
            .map(|protocol| protocol.parsed())
            != Some(nxrt_metadata::ToolProtocol::ChannelXmlV1)
        {
            return Ok(None);
        }
        let input = match self
            .contract
            .spec()
            .text_framing
            .context("channel-xml realtime requires declared text_framing")?
        {
            nxrt_metadata::RealtimeTextFraming::CompleteDocument => {
                wire::ChannelXmlInput::CompleteDocument
            }
            nxrt_metadata::RealtimeTextFraming::ResponsePrompt => {
                wire::ChannelXmlInput::SeededPrefill
            }
        };
        let prefix = if input == wire::ChannelXmlInput::CompleteDocument {
            ""
        } else {
            actual_prefill.context("response_prompt channel framing requires the actual response_start text forwarded to Native")?
        };
        let request: crate::types::ChatCompletionRequest = serde_json::from_value(json!({
            "messages":[], "tools":crate::tool_protocol::responses_tools(Value::Array(arguments.definitions().to_vec()))?,
            "tool_choice":super::settings::choice_name(&options.tool_choice),
        }))?;
        let policy =
            crate::tool_protocol::request_policy(&request, self.model.tool_protocol.as_ref())?;
        let framing = wire::ChannelXmlOptions {
            input,
            max_bytes: self.limits.text.output_bytes.get(),
            extract_reasoning: true,
            include_prefill_output: false,
            structured_final: false,
            allow_tools: policy.observes_output(),
            require_calls: matches!(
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
        let cursor = wire::ChannelXmlCursor::seed(framing.clone(), prefix.as_bytes())?;
        let projection = nxrt_engine::response_template::ResponseProjection::channel_xml(
            prefix.to_owned(),
            framing,
            Some(&self.model.tokenizer),
        )?
        .with_prefix_output(nxrt_engine::response_template::PrefixOutput::Exclude);
        Ok(Some((
            super::ChannelContract { projection, policy },
            cursor,
        )))
    }
    async fn admitted_decoder(
        &mut self,
        options: &ResponseOptions,
        realtime: bool,
    ) -> Result<TokenTextDecoder, Failure> {
        let mut preserved = BTreeSet::new();
        if realtime
            && (self.model.tool_protocol.as_ref().is_some_and(|protocol| {
                protocol.parsed() == nxrt_metadata::ToolProtocol::ChannelXmlV1
            }) || (!self.tool_arguments.definitions().is_empty()
                && options.tool_choice != crate::types::ToolChoiceMode::None))
        {
            let protocol = self
                .model
                .tool_protocol
                .as_ref()
                .context("realtime tools require their admitted package protocol")
                .map_err(Failure::native)?
                .parsed();
            for marker in protocol.syntax_markers() {
                preserved.extend(
                    self.model
                        .tokenizer
                        .encode_with_options(marker, Default::default())
                        .map_err(anyhow::Error::new)
                        .map_err(Failure::native)?,
                );
            }
        }
        self.native
            .prepare_decoder(preserved)
            .await
            .map_err(Failure::admission)
    }
    async fn open_output(
        &mut self,
        out: &mpsc::Sender<Outgoing>,
        decoder: TokenTextDecoder,
        channel: Option<nxrt_metadata::tool_protocol::channel_xml::ChannelXmlCursor>,
    ) -> Result<(), Failure> {
        let active = self
            .conversation
            .active()
            .context("native response has no admitted conversation response")
            .map_err(Failure::native)?
            .clone();
        let has_channel = channel.is_some();
        let tools = if matches!(active.kind, ResponseKind::Realtime)
            && (has_channel
                || (!self.tool_arguments.definitions().is_empty()
                    && active.options.tool_choice != crate::types::ToolChoiceMode::None))
        {
            let protocol = self
                .model
                .tool_protocol
                .as_ref()
                .context("realtime tools need a package.tool_protocol declaration")
                .map_err(Failure::native)?
                .parsed();
            Some(ToolText {
                protocol,
                stream: ToolCallStream::default(),
                channel,
                raw: String::new(),
                published: 0,
                bindings: Vec::new(),
            })
        } else {
            None
        };
        let renderer = match &active.kind {
            ResponseKind::Realtime => {
                let (renderer, created) = ResponseEvents::new(
                    active.id.as_str().into(),
                    id("item_").map_err(Failure::native)?,
                    active.options.modalities.json(),
                    self.limits.text.output_bytes,
                    self.limits.audio_event_samples,
                );
                self.emit(out, created).await.map_err(Failure::native)?;
                Rendered::Response(renderer)
            }
            ResponseKind::Transcription { item } => Rendered::Transcription(
                TranscriptionEvents::new(item.as_str().into(), self.limits.text.output_bytes),
            ),
        };
        self.active = Some(Active {
            id: active.id,
            renderer,
            decoder,
            tools,
            tool_arguments: self.tool_arguments.clone(),
            budget: active.options.budget,
            used: 0,
            text_enabled: !matches!(active.options.modalities, Modalities::Audio),
            audio_enabled: !matches!(active.options.modalities, Modalities::Text),
        });
        Ok(())
    }
    async fn drain_pcm(&mut self, out: &mpsc::Sender<Outgoing>) -> Result<(), Failure> {
        loop {
            if self.budget_exhausted() {
                self.quantum(RealtimeInputOwned::Cancel, false, out).await?;
            }
            let frame = self
                .pcm
                .as_mut()
                .map(PcmInput::next_frame)
                .transpose()
                .map_err(Failure::native)?
                .flatten();
            let Some(frame) = frame else {
                break;
            };
            self.quantum(RealtimeInputOwned::Audio(frame), false, out)
                .await?;
        }
        Ok(())
    }
    async fn commit(&mut self, out: &mpsc::Sender<Outgoing>) -> Result<(), Failure> {
        if self.settings.mode == RealtimeMode::Duplex {
            return Err(Failure::invalid(
                "input_audio_buffer.commit: duplex models answer while listening; there is no turn to commit",
            ));
        }
        self.conversation.validate_audio_commit()?;
        let response_options = self.settings.response.clone();
        let decoder = if self.settings.mode == RealtimeMode::Transcription {
            Some(self.admitted_decoder(&response_options, false).await?)
        } else {
            None
        };
        let item = ItemId::new(id("item_").map_err(Failure::native)?);
        let events = self.conversation.commit_audio(item.clone())?;
        self.configure().await?;
        self.pcm
            .as_mut()
            .context("committable audio has no PCM buffer")
            .map_err(Failure::native)?
            .commit()
            .map_err(Failure::invalid)?;
        self.drain_pcm(out).await?;
        self.pcm = None;
        if let Some(decoder) = decoder {
            self.conversation.begin_transcription(
                ResponseId::new(id("resp_").map_err(Failure::native)?),
                item,
                &self.settings,
            )?;
            self.open_output(out, decoder, None).await?;
        }
        for event in events {
            self.emit(out, event).await.map_err(Failure::native)?;
        }
        self.quantum(RealtimeInputOwned::Commit, false, out).await
    }
    async fn event(&mut self, event: Value, out: &mpsc::Sender<Outgoing>) -> Result<(), Failure> {
        let kind = string(&event, "type").map_err(Failure::invalid)?;
        match kind {
            "session.update" | "transcription_session.update" => {
                let mut next = self.settings.clone();
                let caps = Capabilities {
                    contract: &self.contract,
                    tool_protocol: self.model.tool_protocol.as_ref(),
                };
                next.update(
                    event
                        .get("session")
                        .context("session.update requires session")
                        .map_err(Failure::invalid)?,
                    &caps,
                    self.conversation.started(),
                )
                .map_err(Failure::invalid)?;
                let tool_arguments = if next.tools != self.settings.tools {
                    Some(
                        ToolArguments::compile(&next.tools, self.limits.text.output_bytes.get())
                            .map_err(Failure::invalid)?,
                    )
                } else {
                    None
                };
                if !self.conversation.started() {
                    self.conditioning
                        .tokens(
                            &self.model.tokenizer,
                            &self.contract,
                            &next,
                            PromptOperation::SessionStart,
                            "",
                            None,
                        )
                        .map_err(Failure::invalid)?;
                }
                if next.input_rate != self.settings.input_rate && self.pcm.is_some() {
                    if self.conversation.active().is_some_and(|active| {
                        matches!(active.kind, ResponseKind::Transcription { .. })
                    }) {
                        return Err(Failure::invalid(
                            "finish the active transcription before changing the rate of queued next-turn PCM; retry after its completed event",
                        ));
                    }
                    self.configure().await?;
                    self.drain_pcm(out).await?;
                    self.pcm
                        .as_mut()
                        .context("PCM rate change lost its buffer")
                        .map_err(Failure::native)?
                        .change_input_rate(next.input_rate)
                        .map_err(Failure::invalid)?;
                }
                if !self.conversation.started() {
                    self.configured = false;
                }
                if let Some(tool_arguments) = tool_arguments {
                    self.tool_arguments = tool_arguments;
                }
                self.settings = next;
                self.emit(out,json!({"type":"session.updated","session":self.settings.snapshot(&self.id,&self.model.id,&self.contract)})).await.map_err(Failure::native)?;
            }
            "input_audio_buffer.append" => {
                self.conversation
                    .validate_audio_append(self.settings.mode)?;
                let audio = string(&event, "audio").map_err(Failure::invalid)?;
                let starts_duplex = self.settings.mode == RealtimeMode::Duplex
                    && !audio.is_empty()
                    && self.conversation.active().is_none();
                let channel = if starts_duplex {
                    self.channel_contract(&self.tool_arguments, &self.settings.response, None)
                        .map_err(Failure::admission)?
                } else {
                    None
                };
                let constraint = if starts_duplex && channel.is_none() {
                    self.duplex_constraint()?
                } else {
                    None
                };
                let response_options = self.settings.response.clone();
                let decoder = if starts_duplex {
                    Some(self.admitted_decoder(&response_options, true).await?)
                } else {
                    None
                };
                // A channel plan is a separate native forcing capability, not
                // a legacy GenerateConstraint. Compile its actual sampler mask
                // before accepting PCM or opening the conversation response.
                self.configure().await?;
                let cursor = if starts_duplex {
                    if let Some((contract, cursor)) = channel {
                        self.native
                            .arm_channel(contract)
                            .await
                            .map_err(Failure::admission)?;
                        Some(cursor)
                    } else {
                        self.native
                            .arm_constraint(constraint)
                            .await
                            .map_err(Failure::admission)?;
                        None
                    }
                } else {
                    None
                };
                if self.pcm.is_none() {
                    self.pcm = Some(self.new_pcm().map_err(Failure::invalid)?);
                }
                self.pcm
                    .as_mut()
                    .context("new PCM buffer was not installed")
                    .map_err(Failure::native)?
                    .append(audio)
                    .map_err(Failure::invalid)?;
                if !audio.is_empty() {
                    self.conversation.audio_appended(true);
                }
                if starts_duplex
                    && self.conversation.begin_duplex(
                        ResponseId::new(id("resp_").map_err(Failure::native)?),
                        &self.settings,
                    )?
                {
                    self.open_output(
                        out,
                        decoder
                            .context("duplex publication decoder was not admitted")
                            .map_err(Failure::native)?,
                        cursor,
                    )
                    .await?;
                }
            }
            "input_audio_buffer.clear" => {
                self.conversation.validate_audio_clear(self.settings.mode)?;
                self.emit(out, self.conversation.clear_audio())
                    .await
                    .map_err(Failure::native)?;
            }
            "input_audio_buffer.commit" => {
                if self.conversation.has_audio_to_commit()
                    && self.conversation.active().is_some_and(|active| {
                        matches!(active.kind, ResponseKind::Transcription { .. })
                    })
                {
                    self.pending_commit = true;
                } else {
                    self.commit(out).await?;
                }
            }
            "conversation.item.create" => {
                let item = event
                    .get("item")
                    .context("conversation.item.create requires item")
                    .map_err(Failure::invalid)?;
                let item_id = ItemId::new(match item.get("id") {
                    Some(value) => value
                        .as_str()
                        .context("item.id must be a string")
                        .map_err(Failure::invalid)?
                        .into(),
                    None => id("item_").map_err(Failure::native)?,
                });
                let (text, call_id, events, operation) = match item
                    .get("type")
                    .and_then(Value::as_str)
                {
                    Some("message") => {
                        ensure_user_role(item).map_err(Failure::invalid)?;
                        let mut text = String::new();
                        for part in item
                            .get("content")
                            .and_then(Value::as_array)
                            .context("user item.content must be an input_text array")
                            .map_err(Failure::invalid)?
                        {
                            if part.get("type") != Some(&json!("input_text")) {
                                return Err(Failure::invalid(
                                    "user item content supports input_text only; send audio through input_audio_buffer.append",
                                ));
                            }
                            text.push_str(string(part, "text").map_err(Failure::invalid)?);
                        }
                        let events = self
                            .conversation
                            .user_text(item_id, &text, &self.settings)?;
                        (text, None, events, PromptOperation::UserText)
                    }
                    Some("function_call_output") => {
                        let call_id = string(item, "call_id")
                            .map_err(Failure::invalid)?
                            .to_owned();
                        let text = string(item, "output").map_err(Failure::invalid)?.to_owned();
                        let events = self.conversation.tool_result(
                            item_id,
                            &call_id,
                            &text,
                            &self.settings,
                        )?;
                        (
                            text,
                            Some(events.model_call_id),
                            events.events,
                            PromptOperation::ToolResult,
                        )
                    }
                    _ => {
                        return Err(Failure::invalid(
                            "conversation.item.create supports user messages and external function_call_output items only",
                        ));
                    }
                };
                self.configure().await?;
                let tokens = self
                    .conditioning
                    .tokens(
                        &self.model.tokenizer,
                        &self.contract,
                        &self.settings,
                        operation,
                        &text,
                        call_id.as_deref(),
                    )
                    .map_err(Failure::native)?;
                self.native.set_budget(RealtimeTokenBudget::Unlimited);
                let _ = self
                    .native
                    .step(RealtimeInputOwned::Text(tokens))
                    .await
                    .map_err(Failure::native)?;
                for event in events {
                    self.emit(out, event).await.map_err(Failure::native)?;
                }
            }
            "response.create" => {
                let response_options = self.conversation.response_options(
                    &self.settings,
                    event.get("response").unwrap_or(&json!({})),
                    self.contract.spec().output_sample_rate_hz.is_some(),
                )?;
                let decoder = self.admitted_decoder(&response_options, true).await?;
                let mut settings = self.settings.clone();
                settings.response = response_options.clone();
                let constraint = if self.contract.spec().inputs.token_mask.is_some() {
                    self.response_constraint(&self.tool_arguments, &settings.response)
                        .map_err(Failure::native)?
                } else {
                    None
                };
                let prompt = self
                    .conditioning
                    .prepare(
                        &self.model.tokenizer,
                        &self.contract,
                        &settings,
                        PromptOperation::ResponseStart,
                        "",
                        None,
                    )
                    .map_err(Failure::native)?;
                let channel = self
                    .channel_contract(&self.tool_arguments, &settings.response, Some(&prompt.text))
                    .map_err(Failure::admission)?;
                let (contract, cursor) = match channel {
                    Some((contract, cursor)) => (Some(contract), Some(cursor)),
                    None => (None, None),
                };
                // Input commitment is independent of response admission. Do it
                // before installing a channel mask, so Commit cannot be mistaken
                // for completion of an empty generated channel document.
                if contract.is_some() && self.conversation.has_audio_to_commit() {
                    self.commit(out).await?;
                }
                let constraint = if let Some(contract) = contract {
                    self.configure().await?;
                    self.native
                        .arm_channel(contract)
                        .await
                        .map_err(Failure::admission)?;
                    super::ResponseConstraint::PreparedChannel
                } else {
                    super::ResponseConstraint::Prepare(constraint)
                };
                let admission = self.conversation.begin_response(
                    ResponseId::new(id("resp_").map_err(Failure::native)?),
                    ItemId::new(id("item_").map_err(Failure::native)?),
                    &self.settings,
                    event.get("response").unwrap_or(&json!({})),
                    self.contract.spec().output_sample_rate_hz.is_some(),
                )?;
                self.configure().await?;
                if admission.commit_input {
                    self.pcm
                        .as_mut()
                        .context("pending audio response has no PCM buffer")
                        .map_err(Failure::native)?
                        .commit()
                        .map_err(Failure::invalid)?;
                    self.drain_pcm(out).await?;
                    self.pcm = None;
                    let _ = self
                        .native
                        .step(RealtimeInputOwned::Commit)
                        .await
                        .map_err(Failure::native)?;
                }
                for event in admission.events {
                    self.emit(out, event).await.map_err(Failure::native)?;
                }
                self.open_output(out, decoder, cursor).await?;
                self.quantum(
                    RealtimeInputOwned::Generate {
                        tokens: prompt.tokens,
                        constraint,
                    },
                    false,
                    out,
                )
                .await?;
            }
            "response.cancel" => {
                // Upstream cancellation is idempotent: an idle response has
                // nothing to cancel and emits no acknowledgement or error.
                if self.active.is_some() {
                    self.quantum(RealtimeInputOwned::Cancel, true, out).await?;
                }
            }
            _ => {
                return Err(Failure::invalid(format!(
                    "unknown realtime event type {kind:?}; use session.update, input_audio_buffer.*, conversation.item.create or response.create/cancel"
                )));
            }
        }
        Ok(())
    }
    fn budget_exhausted(&self) -> bool {
        self.active
            .as_ref()
            .is_some_and(|active| active.budget.exhausted(active.used))
    }
    async fn quantum(
        &mut self,
        mut input: RealtimeInputOwned,
        mut cancelled: bool,
        out: &mpsc::Sender<Outgoing>,
    ) -> Result<(), Failure> {
        let budget = match self.active.as_ref() {
            Some(active) => match active.budget {
                OutputBudget::Unlimited => RealtimeTokenBudget::Unlimited,
                OutputBudget::Tokens(limit) => {
                    let remaining = u64::from(limit.get()).saturating_sub(active.used);
                    if remaining == 0
                        && matches!(
                            input,
                            RealtimeInputOwned::Generate { .. } | RealtimeInputOwned::Poll
                        )
                    {
                        input = RealtimeInputOwned::Cancel;
                        cancelled = false;
                    }
                    RealtimeTokenBudget::Remaining(remaining)
                }
            },
            None => RealtimeTokenBudget::Unlimited,
        };
        let cancelling = matches!(input, RealtimeInputOwned::Cancel);
        self.native.set_budget(budget);
        let output = self.native.step(input).await.map_err(Failure::native)?;
        self.needs_input = output.needs_input;
        if cancelling && !output.done {
            return Err(Failure::native(anyhow::anyhow!(
                "native realtime Cancel did not complete its response; repair the workflow's control-operation contract"
            )));
        }
        let Some(mut active) = self.active.take() else {
            return Ok(());
        };
        active.used = active
            .used
            .checked_add(
                u64::try_from(output.output_tokens)
                    .map_err(anyhow::Error::new)
                    .map_err(Failure::native)?,
            )
            .context("realtime output usage overflow")
            .map_err(Failure::native)?;
        let mut text = String::new();
        for token in output.tokens {
            text.push_str(
                &active
                    .decoder
                    .step(&self.model.tokenizer, token)
                    .map_err(Failure::native)?,
            );
        }
        if output.done {
            text.push_str(
                &active
                    .decoder
                    .finish(&self.model.tokenizer)
                    .map_err(Failure::native)?,
            );
        }
        let mut events = Vec::new();
        match &mut active.renderer {
            Rendered::Response(renderer) => {
                renderer
                    .usage(output.output_tokens)
                    .map_err(Failure::native)?;
                if let Some(tools) = active.tools.as_mut() {
                    if tools.raw.len().saturating_add(text.len())
                        > self.limits.text.output_bytes.get()
                    {
                        return Err(Failure::native(anyhow::anyhow!(
                            "realtime tool/text stream exceeds its retained text budget; request a shorter response"
                        )));
                    }
                    tools.raw.push_str(&text);
                    if let Some(channel) = tools.channel.as_mut() {
                        channel
                            .push_unpublished(text.as_bytes(), false)
                            .map_err(|error| Failure::native(error.into()))?;
                    } else {
                        match tools.stream.push(tools.protocol, &text) {
                            ToolParseOutcome::NoCall if !tools.raw.trim().is_empty() => {
                                if active.text_enabled {
                                    events.extend(
                                        renderer
                                            .text(&tools.raw[tools.published..])
                                            .map_err(Failure::native)?,
                                    );
                                }
                                tools.published = tools.raw.len();
                            }
                            ToolParseOutcome::Malformed(error) => {
                                return Err(Failure::native(anyhow::anyhow!(
                                    "realtime model tool protocol is malformed: {error}"
                                )));
                            }
                            _ => {}
                        }
                    }
                    events.extend(
                        tools
                            .fragments(&active.tool_arguments, renderer, active.text_enabled)
                            .map_err(Failure::native)?,
                    );
                } else if active.text_enabled {
                    events.extend(renderer.text(&text).map_err(Failure::native)?);
                }
                if active.audio_enabled {
                    events.extend(renderer.audio(&output.audio).map_err(Failure::native)?);
                }
            }
            Rendered::Transcription(renderer) => {
                if let Some(event) = renderer.text(&text).map_err(Failure::native)? {
                    events.push(event);
                }
                if !output.done && output.needs_input {
                    return Err(Failure::native(anyhow::anyhow!(
                        "committed transcription requested more input before completing; repair the realtime transcription workflow"
                    )));
                }
            }
        }
        for event in events {
            self.emit(out, event).await.map_err(Failure::native)?;
        }
        if !output.done {
            self.active = Some(active);
            return Ok(());
        }
        let end = if cancelled {
            ResponseEnd::Cancelled
        } else if cancelling || output.output_limit_reached == Some(true) {
            ResponseEnd::TokenLimit
        } else if output.output_limit_reached.is_none() && active.budget.exhausted(active.used) {
            ResponseEnd::LimitReached
        } else {
            ResponseEnd::Model
        };
        let mut calls = Vec::new();
        let mut completed_calls = Vec::new();
        let final_events = match active.renderer {
            Rendered::Response(mut renderer) => {
                if let Some(tools) = active.tools {
                    let mut tools = tools;
                    let (final_fragments, outcome) = if let Some(channel) = tools.channel.as_mut() {
                        let complete = channel.can_terminate();
                        if !end.permits_unfinished_tools() || complete {
                            channel
                                .push_unpublished(&[], true)
                                .map_err(|error| Failure::native(error.into()))?;
                        }
                        let fragments = channel.borrowed_fragments().to_vec();
                        let parsed: Vec<nxrt_metadata::ToolCall> = channel
                            .borrowed_calls()
                            .map(|call| nxrt_metadata::ToolCall {
                                id: call.id.to_owned(),
                                name: call.name.to_owned(),
                                arguments: call.arguments.to_owned(),
                            })
                            .collect();
                        let outcome = if !complete && end.permits_unfinished_tools() {
                            ToolParseOutcome::Incomplete
                        } else if parsed.is_empty() {
                            ToolParseOutcome::NoCall
                        } else {
                            ToolParseOutcome::TerminalComplete(parsed)
                        };
                        (fragments, outcome)
                    } else {
                        let fragments = tools
                            .stream
                            .fragments(tools.protocol)
                            .map_err(|error| Failure::native(error.into()))?;
                        (fragments, tools.stream.finish(tools.protocol))
                    };
                    match outcome {
                        ToolParseOutcome::NoCall => {
                            if active.text_enabled && tools.channel.is_none() {
                                for event in renderer
                                    .text(&tools.raw[tools.published..])
                                    .map_err(Failure::native)?
                                {
                                    self.emit(out, event).await.map_err(Failure::native)?;
                                }
                            }
                        }
                        ToolParseOutcome::TerminalComplete(parsed) => {
                            calls = parsed;
                            active
                                .tool_arguments
                                .admit_projected(&calls, &final_fragments)
                                .map_err(Failure::native)?;
                            if tools.bindings.len() != calls.len() {
                                return Err(Failure::native(anyhow::anyhow!(
                                    "realtime completed batch differs from the projected function identities; repair the model tool protocol parser"
                                )));
                            }
                            let mut call_events = Vec::new();
                            for (call, binding) in calls.iter().zip(&tools.bindings) {
                                if call.name != binding.name
                                    || !binding
                                        .model_id
                                        .as_ref()
                                        .is_none_or(|model_id| *model_id == call.id)
                                {
                                    return Err(Failure::native(anyhow::anyhow!(
                                        "realtime completed tool call changed its projected model identity; repair the model protocol"
                                    )));
                                }
                                let wire_call = nxrt_metadata::ToolCall {
                                    id: binding.wire_id.clone(),
                                    name: call.name.clone(),
                                    arguments: call.arguments.clone(),
                                };
                                call_events.extend(
                                    renderer
                                        .tool_call(&wire_call, binding.item_id.clone())
                                        .map_err(Failure::native)?,
                                );
                                completed_calls.push(CompletedToolCall {
                                    wire_id: binding.wire_id.clone(),
                                    model_call: call.clone(),
                                });
                            }
                            for event in call_events {
                                self.emit(out, event).await.map_err(Failure::native)?;
                            }
                            if active.text_enabled
                                && tools.channel.is_none()
                                && let Some(parts) = tools
                                    .protocol
                                    .surrounding_content_parts(&tools.raw)
                                    .map_err(|error| Failure::native(error.into()))?
                            {
                                if tools.published != parts.prefix.len() {
                                    return Err(Failure::native(anyhow::anyhow!(
                                        "realtime committed tool prefix differs from its published text; invalidate response before suffix publication"
                                    )));
                                }
                                for event in
                                    renderer.text(&parts.suffix).map_err(Failure::native)?
                                {
                                    self.emit(out, event).await.map_err(Failure::native)?;
                                }
                            }
                        }
                        ToolParseOutcome::Incomplete if end.permits_unfinished_tools() => {}
                        other => {
                            return Err(Failure::native(anyhow::anyhow!(
                                "realtime tool protocol did not finish a valid envelope: {other:?}"
                            )));
                        }
                    }
                }
                if !end.permits_unfinished_tools()
                    && self.conversation.active().is_some_and(|response| {
                        response.options.tool_choice == crate::types::ToolChoiceMode::Required
                    })
                    && calls.is_empty()
                {
                    return Err(Failure::native(anyhow::anyhow!(
                        "native realtime response did not satisfy tool_choice=required; repair the model tool constraint workflow"
                    )));
                }
                renderer.finish(end)
            }
            Rendered::Transcription(renderer) => {
                self.configured = false;
                vec![renderer.finish()]
            }
        };
        let last = final_events
            .last()
            .and_then(|event| event.get("response"))
            .and_then(|response| response.get("output"))
            .and_then(Value::as_array)
            .and_then(|items| items.last())
            .and_then(|item| item.get("id"))
            .and_then(Value::as_str)
            .map(|id| ItemId::new(id.into()));
        self.conversation
            .complete(&active.id, &completed_calls, last)?;
        if self.settings.mode == RealtimeMode::Duplex {
            // llama.cpp's duplex cancel resets stream/gen and its next audio
            // starts a fresh KV/codec stream. Never replay queued old PCM.
            self.pcm = None;
            self.configured = false;
            self.conversation.discard_duplex_input();
        }
        for event in final_events {
            self.emit(out, event).await.map_err(Failure::native)?;
        }
        Ok(())
    }
}
fn ensure_user_role(item: &Value) -> anyhow::Result<()> {
    ensure!(
        item.get("role") == Some(&json!("user")),
        "conversation.item.create message.role must be user"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tool_batch_admission_rejects_a_late_undeclared_call_before_publication() {
        let tools = json!([{"type":"function","name":"lookup"}]);
        let mut calls = vec![nxrt_metadata::ToolCall {
            id: "call_1".into(),
            name: "lookup".into(),
            arguments: "{}".into(),
        }];
        let admitted = ToolArguments::compile(&tools, 4096).unwrap();
        admitted.admit(&calls).unwrap();
        calls.push(nxrt_metadata::ToolCall {
            id: "call_2".into(),
            name: "undeclared".into(),
            arguments: "{}".into(),
        });
        let error = admitted.admit(&calls).unwrap_err().to_string();
        assert!(
            error.contains("undeclared realtime tool \"undeclared\""),
            "{error}"
        );
    }

    #[test]
    fn function_key_realtime_split_trigger_never_leaks_markup_and_preserves_text_call_text() {
        let protocol = nxrt_metadata::ToolProtocol::FunctionKeyJsonV1;
        let arguments=ToolArguments::compile(&json!([{"name":"read","parameters":{"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false}}]),16384).unwrap();
        let (mut renderer, _) = ResponseEvents::new(
            "response".into(),
            "message".into(),
            json!(["text"]),
            NonZeroUsize::new(16384).unwrap(),
            NonZeroUsize::new(160).unwrap(),
        );
        let mut tools = ToolText {
            protocol,
            stream: ToolCallStream::default(),
            channel: None,
            raw: String::new(),
            published: 0,
            bindings: Vec::new(),
        };
        let mut events = Vec::new();
        for chunk in [
            "before<|to",
            "ols_prefix|>[{\"rea",
            "d\":{\"x\":1}}]",
            "<|tools_suffix|>after",
        ] {
            tools.raw.push_str(chunk);
            let outcome = tools.stream.push(protocol, chunk);
            assert!(!matches!(outcome, ToolParseOutcome::Malformed(_)));
            events.extend(tools.fragments(&arguments, &mut renderer, true).unwrap());
        }
        let fragments = tools.stream.fragments(protocol).unwrap();
        let ToolParseOutcome::TerminalComplete(calls) = tools.stream.clone().finish(protocol)
        else {
            panic!("complete array did not finish")
        };
        arguments.admit_projected(&calls, &fragments).unwrap();
        for (call, binding) in calls.iter().zip(&tools.bindings) {
            let call = nxrt_metadata::ToolCall {
                id: binding.wire_id.clone(),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
            };
            events.extend(renderer.tool_call(&call, binding.item_id.clone()).unwrap());
        }
        let parts = protocol
            .surrounding_content_parts(&tools.raw)
            .unwrap()
            .unwrap();
        assert_eq!(tools.published, parts.prefix.len());
        events.extend(renderer.text(&parts.suffix).unwrap());
        let text: Vec<_> = events
            .iter()
            .enumerate()
            .filter(|(_, e)| e["type"] == "response.output_text.delta")
            .collect();
        assert_eq!(text.len(), 2);
        assert_eq!(text[0].1["delta"], "before");
        assert_eq!(text[1].1["delta"], "after");
        let call = events
            .iter()
            .position(|e| e["type"] == "response.function_call_arguments.delta")
            .unwrap();
        assert!(text[0].0 < call && call < text[1].0);
        assert!(
            !text
                .iter()
                .any(|(_, e)| e["delta"].as_str().unwrap().contains("<|tools_"))
        );
    }
}
