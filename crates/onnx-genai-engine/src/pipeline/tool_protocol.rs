//! Transactional observation of staged generated tool-call output.
//!
//! This is deliberately below serving: it decodes the canonical generated
//! token stream and invokes the shared exact parser, but never publishes a
//! transport event or executes a tool.

use onnx_genai_metadata::{ToolCall, ToolCallStream, ToolParseOutcome, ToolProtocol};
use onnx_genai_model_io::Tokenizer;

use crate::{FinishReason, TokenId, ToolCallPolicy};

/// A normal host stop that prevents a later workflow-loop body entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerationStopReason {
    IndentationLimit,
    StopSequence { index: usize },
    PredictionTimeLimit,
    BudgetExhausted,
    EosCommitted,
    ContextExhausted,
    ToolCallsReady(Vec<ToolCall>),
}

impl GenerationStopReason {
    /// The transport-facing completion label for this committed normal stop.
    pub fn finish_reason(&self) -> FinishReason {
        match self {
            Self::IndentationLimit => FinishReason::IndentationLimit,
            Self::StopSequence { index } => FinishReason::StopSequence { index: *index },
            Self::PredictionTimeLimit => FinishReason::PredictionTimeLimit,
            Self::BudgetExhausted => FinishReason::MaxTokens,
            Self::EosCommitted => FinishReason::EosToken,
            Self::ContextExhausted => FinishReason::Length,
            Self::ToolCallsReady(_) => FinishReason::ToolCalls,
        }
    }
}

/// Result of observing provisional generated output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagedOutputObservation {
    Continue,
    CompleteSoFar(Vec<ToolCall>),
    TerminalComplete(Vec<ToolCall>),
}

/// An output protocol failure observed before semantic turn commit.
#[derive(Debug, thiserror::Error)]
pub enum StagedOutputObservationError {
    #[error(
        "failed to decode staged generated tokens for tool protocol {identity}@{version}: {source}"
    )]
    Decode {
        identity: &'static str,
        version: &'static str,
        #[source]
        source: anyhow::Error,
    },
    #[error("project declared response content for tool protocol {identity}@{version}: {source:#}")]
    Projection {
        identity: &'static str,
        version: &'static str,
        #[source]
        source: anyhow::Error,
    },
    #[error("validate staged tool arguments for {identity}@{version}: {source:#}")]
    Arguments {
        identity: &'static str,
        version: &'static str,
        #[source]
        source: anyhow::Error,
    },
    #[error(
        "declared tool protocol {identity}@{version} produced malformed staged output: {reason}"
    )]
    Malformed {
        identity: &'static str,
        version: &'static str,
        reason: String,
    },
    #[error(
        "declared tool protocol {identity}@{version} produced incomplete staged output at {boundary}"
    )]
    Incomplete {
        identity: &'static str,
        version: &'static str,
        boundary: &'static str,
    },
    #[error(
        "declared tool protocol {identity}@{version} violated the request tool policy at \
         {boundary}: {reason}"
    )]
    Policy {
        identity: &'static str,
        version: &'static str,
        boundary: &'static str,
        reason: String,
    },
}

#[derive(Debug, Clone, Copy, Default)]
enum ProjectedInput {
    #[default]
    Unset,
    Text,
    Tokens,
}
#[derive(Clone)]
enum ProjectionTokenCodec {
    Bytes(std::sync::Arc<crate::byte_stream::ByteStreamContract>),
    Canonical(std::sync::Arc<Tokenizer>),
    Deferred {
        tokenizer: std::sync::Arc<Tokenizer>,
        reason: std::sync::Arc<anyhow::Error>,
    },
}
impl std::fmt::Debug for ProjectionTokenCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bytes(_) => f.write_str("ByteTokens"),
            Self::Canonical(_) => f.write_str("CanonicalTokens"),
            Self::Deferred { reason, .. } => f
                .debug_struct("DeferredCanonicalTokens")
                .field("reason", reason)
                .finish(),
        }
    }
}

/// Replayable decoder and parser state captured at a transaction boundary.
///
/// It contains canonical token decoding state as well as the parser's
/// incremental input. Restoring it before retry ensures token/chunk grouping
/// cannot leak an incomplete envelope into a later turn.
#[derive(Debug, Clone)]
pub struct StagedOutputCheckpoint {
    tokens: Vec<TokenId>,
    text: String,
    raw: Vec<u8>,
    input: ProjectedInput,
    stream: ToolCallStream,
    terminal: Option<Vec<ToolCall>>,
    channel_cursor: Option<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlCursor>,
}

/// Shared-protocol observer owned by a generation host while its turn is
/// provisional.
#[derive(Debug, Clone)]
pub struct ToolCallStagedOutputObserver {
    protocol: ToolProtocol,
    policy: ToolCallPolicy,
    argument_cursors: Option<std::sync::Arc<crate::tool_catalog::PreparedToolArgumentCatalog>>,
    tokens: Vec<TokenId>,
    text: String,
    raw: Vec<u8>,
    input: ProjectedInput,
    stream: ToolCallStream,
    terminal: Option<Vec<ToolCall>>,
    channel_cursor: Option<onnx_genai_metadata::tool_protocol::channel_xml::ChannelXmlCursor>,
    baseline: Option<StagedOutputCheckpoint>,
    projection: Option<crate::response_template::ResponseProjection>,
    codec: Option<ProjectionTokenCodec>,
    preserved_tokens: std::collections::BTreeSet<u32>,
}

impl ToolCallStagedOutputObserver {
    pub fn new(
        protocol: ToolProtocol,
        policy: ToolCallPolicy,
        preserved_tokens: std::collections::BTreeSet<u32>,
    ) -> Self {
        debug_assert!(policy.observes_output());
        Self {
            protocol,
            policy,
            argument_cursors: None,
            tokens: Vec::new(),
            text: String::new(),
            raw: Vec::new(),
            input: ProjectedInput::Unset,
            stream: ToolCallStream::default(),
            terminal: None,
            channel_cursor: None,
            baseline: None,
            projection: None,
            codec: None,
            preserved_tokens,
        }
    }

    /// Consume the actual request's already prepared graph, never compile a second one.
    pub(crate) fn bind_parameter_catalog(
        mut self,
        execution: Option<&std::sync::Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Self> {
        if self.policy.parameter_schemas().is_some() {
            let execution = execution.ok_or_else(|| anyhow::anyhow!("tool argument observer requires the actual request text execution owner; prepare its catalog before constructing the observer"))?;
            let catalog = execution.prepared_tool_catalog()?;
            catalog.validate_requirement(&self.policy)?;
            self.argument_cursors = Some(catalog);
        }
        Ok(self)
    }

    #[cfg(test)]
    fn prepare_test_catalog(self, max_argument_bytes: usize) -> anyhow::Result<Self> {
        let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
        let options = crate::GenerateOptions {
            max_constraint_bytes: max_argument_bytes,
            ..Default::default()
        };
        let execution = crate::text_execution::PreparedTextExecution::prepare(
            None,
            None,
            options.text_resources()?,
            &scope,
        )?;
        execution.prepare_tool_catalog(&options, &self.policy)?;
        self.bind_parameter_catalog(Some(&execution))
    }

    /// Apply an already validated response channel definition before observation
    /// starts. Tools are parsed only from its content, including assistant prefill.
    /// Bind the model tokenizer for token observation; None is for text hosts.
    /// Unsupported contextual byte decoders defer tool parsing until terminal
    /// cumulative decode, retaining the reason in this observer's Debug state.
    pub fn with_projection(
        mut self,
        projection: crate::response_template::ResponseProjection,
        tokenizer: Option<&Tokenizer>,
    ) -> Result<Self, StagedOutputObservationError> {
        self.require_parameter_admission()?;
        if !self.raw.is_empty()
            || !self.tokens.is_empty()
            || self.baseline.is_some()
            || self.projection.is_some()
        {
            return Err(self.projection_error(anyhow::anyhow!("response projection must be configured before tool observation starts; create a fresh observer")));
        }
        if let Some(ids) = projection.preserved_tokens() {
            self.preserved_tokens.extend(ids);
        }
        if let Some(tokenizer) = tokenizer {
            projection
                .validate_tokenizer(tokenizer)
                .map_err(|source| self.projection_error(source))?;
        }
        let content = if projection.channel_xml_options().is_some() {
            String::new()
        } else {
            projection
                .project(b"", false)
                .map_err(|source| self.projection_error(source))?
        };
        self.codec =
            tokenizer.map(
                |tokenizer| match crate::byte_stream::ByteStreamContract::resolve_output(
                    tokenizer,
                    &self.preserved_tokens,
                ) {
                    Ok(Some(contract)) => {
                        ProjectionTokenCodec::Bytes(std::sync::Arc::new(contract))
                    }
                    Ok(None) => {
                        ProjectionTokenCodec::Canonical(std::sync::Arc::new(tokenizer.clone()))
                    }
                    Err(reason) => ProjectionTokenCodec::Deferred {
                        tokenizer: std::sync::Arc::new(tokenizer.clone()),
                        reason: std::sync::Arc::new(reason),
                    },
                },
            );
        if self.protocol == ToolProtocol::ChannelXmlV1
            && matches!(self.codec, Some(ProjectionTokenCodec::Deferred { .. }))
        {
            return Err(self.projection_error(anyhow::anyhow!("channel-xml live tool observation requires the tokenizer's canonical incremental byte decoder; this decoder has no admitted prefix contract")));
        }
        self.projection = Some(projection);
        if self.protocol == ToolProtocol::ChannelXmlV1 {
            self.channel_cursor = self
                .projection
                .as_ref()
                .expect("projection installed")
                .channel_xml_cursor()
                .map_err(|source| self.projection_error(source))?;
            if self.channel_cursor.is_none() {
                return Err(self.projection_error(anyhow::anyhow!(
                    "channel-xml tool observation requires its declared channel plan"
                )));
            }
            self.observe_channel_cursor(false)?;
        } else {
            self.replace_content(content)?;
        }
        Ok(self)
    }

    fn projected_token_bytes(
        &self,
        terminal: bool,
    ) -> Result<Option<Vec<u8>>, StagedOutputObservationError> {
        let decoded = match &self.codec {
            Some(ProjectionTokenCodec::Bytes(contract)) => {
                let mut decoder = contract.new_state();
                let mut bytes = Vec::new();
                let limit = self.projection.as_ref().expect("projected token codec owns a projection").max_bytes();
                for &id in &self.tokens {
                    let piece = contract.pieces.get(id as usize).ok_or_else(|| self.projection_error(anyhow::anyhow!("tool observation token {id} is absent from the bound tokenizer vocabulary; use IDs from that model")))?;
                    let delta = decoder.step(piece,contract.kinds[id as usize],limit.saturating_sub(bytes.len())).map_err(|error|self.projection_error(error))?;
                    if bytes.len().checked_add(delta.len()).and_then(|size|size.checked_add(decoder.retained_bytes())).is_none_or(|size| size > limit) {
                        return Err(self.projection_error(anyhow::anyhow!("projected tool output exceeds its {limit}-byte response buffer; reduce max_tokens or increase the response buffer")));
                    }
                    bytes.extend_from_slice(&delta);
                }
                if terminal {
                    let tail = decoder.finish(limit.saturating_sub(bytes.len())).map_err(|error|self.projection_error(error))?;
                    if bytes.len().checked_add(tail.len()).is_none_or(|size| size > limit) {
                        return Err(self.projection_error(anyhow::anyhow!("terminal projected tool output exceeds its {limit}-byte response buffer; reduce max_tokens or increase the response buffer")));
                    }
                    bytes.extend(tail);
                }
                bytes
            }
            Some(ProjectionTokenCodec::Canonical(tokenizer)) => self.decode_tokens(tokenizer)?.into_bytes(),
            Some(ProjectionTokenCodec::Deferred { tokenizer, .. }) if terminal => self.decode_tokens(tokenizer)?.into_bytes(),
            Some(ProjectionTokenCodec::Deferred { .. }) => return Ok(None),
            None => return Err(self.projection_error(anyhow::anyhow!("token observation requires a tokenizer bound by with_projection; provide the model tokenizer before observing token IDs"))),
        };
        Ok(Some(decoded))
    }

    fn projection_error(&self, source: anyhow::Error) -> StagedOutputObservationError {
        let (identity, version) = self.protocol.declaration();
        StagedOutputObservationError::Projection {
            identity,
            version,
            source,
        }
    }

    fn advance_channel(
        &mut self,
        bytes: Vec<u8>,
        terminal: bool,
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        if !bytes.starts_with(&self.raw) {
            self.channel_cursor = self
                .projection
                .as_ref()
                .expect("channel projection installed")
                .channel_xml_cursor()
                .map_err(|source| self.projection_error(source))?;
            self.raw.clear();
        }
        let offset = self.raw.len();
        let result = self
            .channel_cursor
            .as_mut()
            .expect("channel cursor installed")
            .push_unpublished(&bytes[offset..], terminal);
        result.map_err(|source| self.projection_error(source.into()))?;
        self.raw = bytes;
        self.observe_channel_cursor(terminal)
    }

    fn observe_channel_cursor(
        &mut self,
        terminal: bool,
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        let cursor = self
            .channel_cursor
            .as_ref()
            .expect("channel cursor installed");
        let calls: Vec<ToolCall> = cursor
            .borrowed_calls()
            .map(|call| ToolCall {
                id: call.id.to_owned(),
                name: call.name.to_owned(),
                arguments: call.arguments.to_owned(),
            })
            .collect();
        let outcome = if calls.is_empty() {
            ToolParseOutcome::NoCall
        } else if terminal {
            ToolParseOutcome::TerminalComplete(calls.clone())
        } else {
            ToolParseOutcome::CompleteSoFar(calls.clone())
        };
        if terminal || !calls.is_empty() {
            self.validate_policy(&outcome, "canonical channel observation")?;
        }
        if terminal && !calls.is_empty() {
            self.terminal = Some(calls.clone());
            Ok(StagedOutputObservation::TerminalComplete(calls))
        } else if calls.is_empty() {
            Ok(StagedOutputObservation::Continue)
        } else {
            Ok(StagedOutputObservation::CompleteSoFar(calls))
        }
    }

    fn replace_content(
        &mut self,
        content: String,
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        if let Some(chunk) = content.strip_prefix(&self.text) {
            let chunk = chunk.to_owned();
            self.text = content;
            self.observe_stream(&chunk)
        } else {
            self.text = content;
            self.stream = ToolCallStream::default();
            self.observe_stream(&self.text.clone())
        }
    }

    pub fn protocol(&self) -> ToolProtocol {
        self.protocol
    }

    pub fn policy(&self) -> &ToolCallPolicy {
        &self.policy
    }

    pub fn committed_calls(&self) -> Vec<ToolCall> {
        self.terminal.clone().unwrap_or_default()
    }

    /// The normal terminal condition, retained for the host after observation.
    pub fn stop_reason(&self) -> Option<GenerationStopReason> {
        self.terminal
            .as_ref()
            .map(|calls| GenerationStopReason::ToolCallsReady(calls.clone()))
    }

    /// Observe a text chunk already canonicalized by the generation runtime.
    ///
    /// This is useful to a host whose generation unit is text rather than one
    /// token. Complete calls remain provisional until an independent generation
    /// boundary; another adjacent call or surrounding content may still follow.
    pub fn observe_text(
        &mut self,
        chunk: &str,
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        self.require_parameter_admission()?;
        if self.projection.is_some() && matches!(self.input, ProjectedInput::Tokens) {
            return Err(self.projection_error(anyhow::anyhow!("cannot mix text and token observation in one projected turn; use one input representation")));
        }
        self.input = ProjectedInput::Text;
        if self.channel_cursor.is_some() {
            let result = self
                .channel_cursor
                .as_mut()
                .expect("channel cursor installed")
                .push_unpublished(chunk.as_bytes(), false);
            result.map_err(|source| self.projection_error(source.into()))?;
            self.raw.extend_from_slice(chunk.as_bytes());
            return self.observe_channel_cursor(false);
        }
        self.raw.extend_from_slice(chunk.as_bytes());
        if let Some(projection) = &self.projection {
            let content = projection
                .project(&self.raw, false)
                .map_err(|source| self.projection_error(source))?;
            self.replace_content(content)
        } else {
            self.text.push_str(chunk);
            self.observe_stream(chunk)
        }
    }

    /// Decode and observe generated tokens before output publication.
    ///
    /// Tokenizers can finalize text differently as a later token completes a
    /// byte sequence. The observer therefore reparses the canonical cumulative
    /// decode whenever it is not an append-only extension, rather than treating
    /// independently decoded token fragments as protocol authority.
    pub fn observe_tokens(
        &mut self,
        tokenizer: &Tokenizer,
        tokens: &[TokenId],
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        self.require_parameter_admission()?;
        if self.projection.is_some() && matches!(self.input, ProjectedInput::Text) {
            return Err(self.projection_error(anyhow::anyhow!("cannot mix text and token observation in one projected turn; use one input representation")));
        }
        self.input = ProjectedInput::Tokens;
        self.tokens.extend_from_slice(tokens);
        if self.channel_cursor.is_some() {
            let bytes = self.projected_token_bytes(false)?.ok_or_else(|| {
                self.projection_error(anyhow::anyhow!(
                    "channel-xml requires an incremental token decode"
                ))
            })?;
            return self.advance_channel(bytes, false);
        }
        if let Some(projection) = &self.projection {
            let Some(bytes) = self.projected_token_bytes(false)? else {
                // Contextual byte decoders are authoritative at terminal
                // cumulative decode; provisional replacement glyphs stay out
                // of tool syntax and response framing.
                return Ok(StagedOutputObservation::Continue);
            };

            let content = projection
                .project(&bytes, false)
                .map_err(|source| self.projection_error(source))?;
            self.raw = bytes;
            self.replace_content(content)
        } else {
            let decoded = self.decode_tokens(tokenizer)?;
            self.raw = decoded.as_bytes().to_vec();
            self.replace_content(decoded)
        }
    }

    /// Validate the terminal boundary. Only an unfinished envelope fails here;
    /// ordinary text remains a valid no-call completion.
    pub fn finish(
        &mut self,
        boundary: &'static str,
        finish_reason: Option<&FinishReason>,
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        self.require_parameter_admission()?;
        if self.channel_cursor.is_some() {
            let bytes = if matches!(self.input, ProjectedInput::Tokens) {
                self.projected_token_bytes(true)?
                    .expect("terminal token decoding returns bytes")
            } else {
                self.raw.clone()
            };
            // Repeated semantic-finalization hooks may observe the same
            // already completed cursor; its terminal transition is idempotent.
            if bytes == self.raw
                && self
                    .channel_cursor
                    .as_ref()
                    .expect("channel cursor installed")
                    .can_terminate()
            {
                return self.advance_channel(bytes, true);
            }
            self.advance_channel(bytes, false)?;
            if finish_reason.is_some_and(FinishReason::permits_incomplete_channel)
                && !self
                    .channel_cursor
                    .as_ref()
                    .expect("channel cursor installed")
                    .can_terminate()
            {
                self.terminal = None;
                return Ok(StagedOutputObservation::Continue);
            }
            return self.advance_channel(self.raw.clone(), true);
        }
        if matches!(self.input, ProjectedInput::Tokens) && self.projection.is_some() {
            self.raw = self
                .projected_token_bytes(true)?
                .expect("terminal token decoding returns bytes");
        }
        if let Some(projection) = &self.projection {
            let content = projection
                .project(&self.raw, true)
                .map_err(|source| self.projection_error(source))?;
            self.replace_content(content)?;
        }
        let outcome = self
            .stream
            .clone()
            .finish_with_schemas(self.protocol, self.policy.parameter_schemas());
        match &outcome {
            ToolParseOutcome::NoCall => {
                self.validate_policy(&outcome, boundary)?;
                Ok(StagedOutputObservation::Continue)
            }
            ToolParseOutcome::TerminalComplete(calls) => {
                self.validate_policy(&outcome, boundary)?;
                self.terminal = Some(calls.clone());
                Ok(StagedOutputObservation::TerminalComplete(calls.clone()))
            }
            ToolParseOutcome::CompleteSoFar(_) => {
                unreachable!("finish marks complete calls terminal")
            }
            ToolParseOutcome::Incomplete => {
                let (identity, version) = self.protocol.declaration();
                Err(StagedOutputObservationError::Incomplete {
                    identity,
                    version,
                    boundary,
                })
            }
            ToolParseOutcome::Malformed(reason) => {
                let (identity, version) = self.protocol.declaration();
                Err(StagedOutputObservationError::Malformed {
                    identity,
                    version,
                    reason: reason.clone(),
                })
            }
        }
    }

    /// Snapshot state at admission so a failed provisional turn can retry from
    /// exactly its committed decoder/parser baseline.
    pub fn begin_turn(&mut self) {
        self.baseline = Some(self.checkpoint());
    }

    pub fn checkpoint(&self) -> StagedOutputCheckpoint {
        StagedOutputCheckpoint {
            tokens: self.tokens.clone(),
            text: self.text.clone(),
            raw: self.raw.clone(),
            input: self.input,
            stream: self.stream.clone(),
            terminal: self.terminal.clone(),
            channel_cursor: self.channel_cursor.clone(),
        }
    }

    pub fn restore(&mut self, checkpoint: StagedOutputCheckpoint) {
        self.tokens = checkpoint.tokens;
        self.text = checkpoint.text;
        self.raw = checkpoint.raw;
        self.input = checkpoint.input;
        self.stream = checkpoint.stream;
        self.terminal = checkpoint.terminal;
        self.channel_cursor = checkpoint.channel_cursor;
    }

    pub fn abort_turn(&mut self) {
        if let Some(baseline) = self.baseline.take() {
            self.restore(baseline);
        }
    }

    pub fn commit_turn(&mut self) {
        self.baseline = None;
    }

    fn observe_stream(
        &mut self,
        chunk: &str,
    ) -> Result<StagedOutputObservation, StagedOutputObservationError> {
        let schemas = self.policy.parameter_schemas();
        let outcome = self.stream.push_with_schemas(self.protocol, chunk, schemas);
        if !matches!(outcome, ToolParseOutcome::Malformed(_)) {
            let fragments = self
                .stream
                .fragments_with_schemas(self.protocol, schemas)
                .map_err(|error| {
                    let (identity, version) = self.protocol.declaration();
                    StagedOutputObservationError::Malformed {
                        identity,
                        version,
                        reason: error.to_string(),
                    }
                })?;
            self.validate_call_count(fragments.len(), "provisional argument publication")?;
            if let Some(cursors) = &self.argument_cursors {
                for fragment in &fragments {
                    let admitted =
                        cursors
                            .preview(&fragment.name, &fragment.arguments)
                            .map_err(|error| {
                                self.argument_validation_error(error.context(format!(
                                    "function {:?} argument prefix",
                                    fragment.name
                                )))
                            })?;
                    if !matches!(admitted, Some(crate::byte_grammar::GrammarCandidate::Viable {complete}) if !fragment.envelope_complete || complete)
                    {
                        return Err(self.argument_error(format!("function {:?} arguments do not satisfy its offered schema prefix, or function was not offered", fragment.name)));
                    }
                }
            }
        }
        match outcome {
            ToolParseOutcome::NoCall | ToolParseOutcome::Incomplete => {
                Ok(StagedOutputObservation::Continue)
            }
            ToolParseOutcome::CompleteSoFar(calls) => {
                Ok(StagedOutputObservation::CompleteSoFar(calls))
            }
            ToolParseOutcome::TerminalComplete(_) => {
                unreachable!("incremental parsing cannot invent a terminal boundary")
            }
            ToolParseOutcome::Malformed(reason) => {
                let (identity, version) = self.protocol.declaration();
                Err(StagedOutputObservationError::Malformed {
                    identity,
                    version,
                    reason,
                })
            }
        }
    }

    fn decode_tokens(&self, tokenizer: &Tokenizer) -> Result<String, StagedOutputObservationError> {
        crate::tokenization::decode_output(tokenizer, &self.tokens, &self.preserved_tokens)
        .map_err(|source| self.decode_error(source.context(format!(
            "decode staged tool token {:?} through tokenizer.decoder ({} generated tokens); repair the decoder or vocabulary",
            self.tokens.last(), self.tokens.len()
        ))))
    }

    fn decode_error(&self, source: anyhow::Error) -> StagedOutputObservationError {
        let (identity, version) = self.protocol.declaration();
        StagedOutputObservationError::Decode {
            identity,
            version,
            source,
        }
    }

    fn require_parameter_admission(&self) -> Result<(), StagedOutputObservationError> {
        if self.policy.parameter_schemas().is_some() && self.argument_cursors.is_none() {
            return Err(self.argument_error("parameter schemas have not been compiled at cold admission; bind the prepared request catalog before observing or executing a generation".into()));
        }
        Ok(())
    }

    fn argument_validation_error(&self, source: anyhow::Error) -> StagedOutputObservationError {
        let (identity, version) = self.protocol.declaration();
        StagedOutputObservationError::Arguments {
            identity,
            version,
            source,
        }
    }

    fn argument_error(&self, reason: String) -> StagedOutputObservationError {
        let (identity, version) = self.protocol.declaration();
        StagedOutputObservationError::Policy {
            identity,
            version,
            boundary: "tool argument admission before publication",
            reason,
        }
    }

    fn validate_call_count(
        &self,
        count: usize,
        boundary: &'static str,
    ) -> Result<(), StagedOutputObservationError> {
        if count <= self.policy.maximum_calls() {
            return Ok(());
        }
        let (identity, version) = self.protocol.declaration();
        Err(StagedOutputObservationError::Policy {
            identity,
            version,
            boundary,
            reason: format!(
                "generated {count} calls exceeds this request's maximum {}; parallel_tool_calls:false permits exactly one call",
                self.policy.maximum_calls()
            ),
        })
    }

    fn validate_policy(
        &self,
        outcome: &ToolParseOutcome,
        boundary: &'static str,
    ) -> Result<(), StagedOutputObservationError> {
        if let ToolParseOutcome::CompleteSoFar(calls) | ToolParseOutcome::TerminalComplete(calls) =
            outcome
        {
            self.validate_call_count(calls.len(), boundary)?;
            if let Some(cursors) = &self.argument_cursors {
                for call in calls {
                    let admitted =
                        cursors
                            .preview(&call.name, &call.arguments)
                            .map_err(|error| {
                                self.argument_validation_error(error.context(format!(
                                    "function {:?} complete arguments",
                                    call.name
                                )))
                            })?;
                    if !matches!(
                        admitted,
                        Some(crate::byte_grammar::GrammarCandidate::Viable { complete: true })
                    ) {
                        return Err(self.argument_error(format!("function {:?} completed arguments do not satisfy its offered schema, or function was not offered", call.name)));
                    }
                }
            }
        }
        let reason = match (self.policy.requirement(), outcome) {
            (ToolCallPolicy::Required, ToolParseOutcome::NoCall) => {
                Some("the model produced no tool call, but at least one was required".to_string())
            }
            (ToolCallPolicy::Specific { function }, ToolParseOutcome::NoCall) => Some(format!(
                "the model produced no tool call, but function {function:?} was required"
            )),
            (
                ToolCallPolicy::Specific { function },
                ToolParseOutcome::CompleteSoFar(calls) | ToolParseOutcome::TerminalComplete(calls),
            ) => {
                let observed = calls
                    .iter()
                    .map(|call| call.name.as_str())
                    .collect::<std::collections::BTreeSet<_>>();
                (!(observed.len() == 1 && observed.contains(function.as_str()))).then(|| {
                    format!(
                        "function {function:?} was required, but parsed function name(s) were \
                         {observed:?}"
                    )
                })
            }
            _ => None,
        };
        let Some(reason) = reason else {
            return Ok(());
        };
        let (identity, version) = self.protocol.declaration();
        Err(StagedOutputObservationError::Policy {
            identity,
            version,
            boundary,
            reason,
        })
    }
}

#[cfg(test)]
mod tests {
    fn admit_projection_for_test(
        mut projection: crate::response_template::ResponseProjection,
        tokenizer: Option<&Tokenizer>,
    ) -> anyhow::Result<(
        crate::response_template::ResponseProjection,
        std::sync::Arc<crate::text_execution::PreparedTextExecution>,
    )> {
        let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
        let options = crate::GenerateOptions {
            max_constraint_bytes: projection.max_bytes(),
            ..Default::default()
        };
        let resources = options.text_resources()?;
        let execution = crate::text_execution::PreparedTextExecution::prepare(
            Some(projection.template().clone()),
            tokenizer,
            resources,
            &scope,
        )?;
        projection.prepare_request(tokenizer, resources, execution.clone())?;
        Ok((projection, execution))
    }

    use super::*;
    use std::path::Path;

    fn protocol(identity: &str) -> ToolProtocol {
        ToolProtocol::from_declaration(&onnx_genai_metadata::ToolProtocolDeclaration {
            identity: identity.to_string(),
            version: "v1".to_string(),
        })
        .unwrap()
    }

    fn projected_observer(prefix: &str) -> ToolCallStagedOutputObserver {
        let template = crate::response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor":"A", "fields":{
                "reasoning_content":{"open":"[r]","close":"[/r]"},
                "content":{"optional":false}
            }
        }))
        .unwrap();
        let projection = crate::response_template::ResponseProjection::resolve(
            template,
            prefix.to_owned(),
            4096,
            None,
        )
        .unwrap();
        let (projection, execution) = admit_projection_for_test(projection, None).unwrap();
        ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        )
        .bind_parameter_catalog(Some(&execution))
        .unwrap()
        .with_projection(projection, None)
        .unwrap()
    }

    #[test]
    fn projected_tool_observer_ignores_reasoning_and_restores_both_text_histories() {
        let mut observer = projected_observer("A[r]prefill");
        observer.begin_turn();
        let fake = r#"<tool_call>{"name":"example","arguments":{}}</tool_call>"#;
        assert_eq!(
            observer.observe_text(fake).unwrap(),
            StagedOutputObservation::Continue
        );
        let checkpoint = observer.checkpoint();
        observer
            .observe_text(r#"[/r]<tool_call>{"name":"read","arguments":{}}</tool_call>"#)
            .unwrap();
        assert!(
            matches!(observer.finish("EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="read")
        );
        observer.restore(checkpoint);
        observer
            .observe_text(r#"[/r]<tool_call>{"name":"write","arguments":{}}</tool_call>"#)
            .unwrap();
        assert!(
            matches!(observer.finish("EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="write")
        );
        observer.abort_turn();
        assert!(observer.committed_calls().is_empty());
        observer
            .observe_text(
                r#"different thought[/r]<tool_call>{"name":"retry","arguments":{}}</tool_call>"#,
            )
            .unwrap();
        assert!(
            matches!(observer.finish("retry EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="retry")
        );
    }

    #[test]
    fn projected_tool_observer_consumes_assistant_tool_prefill_and_special_closers() {
        let mut observer =
            projected_observer(r#"A[r]thought[/r]<tool_call>{"name":"read","arguments":{"#);
        observer.observe_text("}}</tool_call>").unwrap();
        assert!(
            matches!(observer.finish("EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="read")
        );
        let tokenizer = Tokenizer::from_file(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-tool-call/tokenizer.json"),
        )
        .unwrap();
        let template = crate::response_template::ResponseTemplate::compile(&serde_json::json!({
            "start_anchor":"A","fields":{"reasoning_content":{"open":"[r]","close":"<eos>"},"content":{}}
        })).unwrap();
        let projection = crate::response_template::ResponseProjection::resolve(
            template,
            "A[r]thought".to_owned(),
            4096,
            Some(&tokenizer),
        )
        .unwrap();
        let pending = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        )
        .with_projection(projection.clone(), Some(&tokenizer))
        .unwrap_err();
        assert!(
            format!("{pending:#}").contains("pending actual Engine request admission"),
            "{pending:#}"
        );
        let (projection, execution) =
            admit_projection_for_test(projection, Some(&tokenizer)).unwrap();
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        )
        .bind_parameter_catalog(Some(&execution))
        .unwrap()
        .with_projection(projection, Some(&tokenizer))
        .unwrap();
        assert_eq!(
            observer.observe_tokens(&tokenizer, &[3]).unwrap(),
            StagedOutputObservation::Continue
        );
        observer.observe_tokens(&tokenizer, &[22]).unwrap();
        assert!(
            matches!(observer.finish("EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="weather")
        );
    }

    #[test]
    fn projected_tool_observer_preserves_required_field_and_buffer_error_causes() {
        let mut observer = projected_observer("A[r]thought");
        observer.observe_text("x").unwrap();
        let error = observer.finish("EOS", None).unwrap_err();
        assert!(format!("{error:#}").contains("required field"), "{error:#}");
        let mut observer = projected_observer("A[r]thought");
        observer.begin_turn();
        let error = observer.observe_text(&"x".repeat(4096)).unwrap_err();
        assert!(format!("{error:#}").contains("4096"), "{error:#}");
        assert!(std::error::Error::source(&error).is_some());
        observer.abort_turn();
        observer
            .observe_text(r#"retry[/r]<tool_call>{"name":"retry","arguments":{}}</tool_call>"#)
            .unwrap();
        assert!(
            matches!(observer.finish("retry EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls[0].name=="retry")
        );
    }

    #[test]
    fn projected_tool_observer_retains_split_unicode_boundaries_and_deferred_decoders() {
        use serde_json::json;
        for byte_level in [false, true] {
            for deferred in [false, true] {
                let mut tokenizer: serde_json::Value = serde_json::from_str(include_str!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../tests/fixtures/tiny-llm/tokenizer.json"
                )))
                .unwrap();
                let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
                for (id, text) in [
                    (4, if byte_level { "Ã" } else { "<0xC3>" }),
                    (5, if byte_level { "©" } else { "<0xA9>" }),
                    (
                        7,
                        if deferred {
                            "<tool_call>{\"name\":\"weather\",\"arguments\":{}}</tool_call>x"
                        } else {
                            "<tool_call>{\"name\":\"weather\",\"arguments\":{}}</tool_call>"
                        },
                    ),
                ] {
                    let old = vocab
                        .iter()
                        .find(|(_, value)| **value == json!(id))
                        .unwrap()
                        .0
                        .clone();
                    vocab.remove(&old);
                    vocab.insert(text.to_owned(), json!(id));
                }
                tokenizer["model"] = json!({"type":"BPE","unk_token":"<unk>","vocab":tokenizer["model"]["vocab"],"merges":[],"byte_fallback":!byte_level});
                let decoder = if byte_level {
                    json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})
                } else {
                    json!({"type":"ByteFallback"})
                };
                tokenizer["decoder"] = if deferred {
                    json!({"type":"Sequence","decoders":[decoder,{"type":"Replace","pattern":{"Regex":"x+"},"content":""}]})
                } else {
                    decoder
                };
                let scratch = tempfile::tempdir().unwrap();
                let path = scratch.path().join("tokenizer.json");
                std::fs::write(&path, tokenizer.to_string()).unwrap();
                let tokenizer = Tokenizer::from_file(path).unwrap();
                let template = crate::response_template::ResponseTemplate::compile(
                    &json!({"start_anchor":"A","fields":{"content":{"close":"é"}}}),
                )
                .unwrap();
                let projection = crate::response_template::ResponseProjection::resolve(
                    template,
                    "A".to_owned(),
                    4096,
                    Some(&tokenizer),
                )
                .unwrap();
                let (projection, execution) =
                    admit_projection_for_test(projection, Some(&tokenizer)).unwrap();
                let mut observer = ToolCallStagedOutputObserver::new(
                    protocol("tagged-json"),
                    ToolCallPolicy::Auto,
                    Default::default(),
                )
                .bind_parameter_catalog(Some(&execution))
                .unwrap()
                .with_projection(projection, Some(&tokenizer))
                .unwrap();
                let observed = observer.observe_tokens(&tokenizer, &[7]).unwrap();
                if deferred {
                    assert_eq!(observed, StagedOutputObservation::Continue);
                    assert!(format!("{observer:?}").contains("DeferredCanonicalTokens"));
                } else {
                    assert!(
                        matches!(observed, StagedOutputObservation::CompleteSoFar(ref calls) if calls[0].name=="weather")
                    );
                    observer.observe_tokens(&tokenizer, &[4]).unwrap();
                    let checkpoint = observer.checkpoint();
                    observer.observe_tokens(&tokenizer, &[5]).unwrap();
                    assert!(
                        matches!(observer.finish("EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls[0].name=="weather")
                    );
                    observer.restore(checkpoint);
                    observer.observe_tokens(&tokenizer, &[5]).unwrap();
                }
                assert!(
                    matches!(observer.finish("EOS", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="weather")
                );
            }
        }
    }

    #[test]
    fn projected_tool_observer_rejects_mixed_inputs_and_fences_decoder_panics() {
        let tokenizer = Tokenizer::from_file(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )
        .unwrap();
        let mut value: serde_json::Value =
            serde_json::from_str(&tokenizer.inner().to_string(false).unwrap()).unwrap();
        value["model"]["vocab"]
            .as_object_mut()
            .unwrap()
            .remove("hello");
        value["model"]["vocab"]["x"] = serde_json::json!(4);
        value["decoder"] = serde_json::json!({"type":"Strip","content":"x","start":0,"stop":100});
        let scratch = tempfile::tempdir().unwrap();
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, value.to_string()).unwrap();
        let tokenizer = Tokenizer::from_file(path).unwrap();
        let broken_frame = crate::response_template::ResponseTemplate::compile(
            &serde_json::json!({"start_anchor":"A","fields":{"content":{"open":"x"}}}),
        )
        .unwrap();
        let pending = crate::response_template::ResponseProjection::resolve(
            broken_frame,
            "A".to_owned(),
            4096,
            Some(&tokenizer),
        )
        .unwrap();
        let error = admit_projection_for_test(pending, Some(&tokenizer)).unwrap_err();
        assert!(
            format!("{error:#}").contains("tokenizer.decoder"),
            "{error:#}"
        );
        let template = crate::response_template::ResponseTemplate::compile(
            &serde_json::json!({"start_anchor":"A","fields":{"content":{}}}),
        )
        .unwrap();
        assert!(
            crate::response_template::ResponseProjection::resolve(
                template.clone(),
                "A".to_owned(),
                0,
                Some(&tokenizer)
            )
            .unwrap_err()
            .to_string()
            .contains("positive")
        );
        let projection = crate::response_template::ResponseProjection::resolve(
            template,
            "A".to_owned(),
            4096,
            Some(&tokenizer),
        )
        .unwrap();
        let (projection, execution) =
            admit_projection_for_test(projection, Some(&tokenizer)).unwrap();
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        )
        .bind_parameter_catalog(Some(&execution))
        .unwrap()
        .with_projection(projection.clone(), Some(&tokenizer))
        .unwrap();
        let error = observer.observe_tokens(&tokenizer, &[4]).unwrap_err();
        assert!(matches!(error, StagedOutputObservationError::Decode { .. }));
        assert!(
            format!("{error:#}").contains("tokenizer.decoder"),
            "{error:#}"
        );
        assert!(format!("{error:#}").contains("Some(4)"), "{error:#}");
        assert!(
            observer
                .observe_text("text")
                .unwrap_err()
                .to_string()
                .contains("cannot mix")
        );
        let observer = projected_observer("A[r]thought");
        assert!(
            observer
                .with_projection(projection, None)
                .unwrap_err()
                .to_string()
                .contains("fresh observer")
        );
    }

    #[test]
    fn incomplete_staged_text_keeps_the_loop_running() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        assert_eq!(
            observer
                .observe_text(r#"<tool_call>{"name":"read","arguments":{"path":"src/"#)
                .unwrap(),
            StagedOutputObservation::Continue
        );
        assert!(matches!(
            observer.finish("semantic commit", None),
            Err(StagedOutputObservationError::Incomplete { .. })
        ));
    }

    #[test]
    fn complete_calls_are_pending_until_an_independent_terminal_boundary() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        let StagedOutputObservation::CompleteSoFar(calls) = observer
            .observe_text(r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#)
            .unwrap()
        else {
            panic!("complete envelope must remain pending");
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert!(observer.stop_reason().is_none());
        assert!(matches!(
            observer.finish("EOS boundary", None).unwrap(),
            StagedOutputObservation::TerminalComplete(ref calls) if calls.len() == 1
        ));
        assert_eq!(
            observer.stop_reason().unwrap().finish_reason(),
            FinishReason::ToolCalls
        );

        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        let StagedOutputObservation::CompleteSoFar(calls) = observer
            .observe_text(concat!(
                r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#,
                "\n",
                r#"<tool_call>{"name":"write","arguments":{"path":"x"}}</tool_call>"#
            ))
            .unwrap()
        else {
            panic!("complete envelope sequence must remain pending");
        };
        assert_eq!(calls.len(), 2);
        assert!(matches!(
            observer.finish("semantic commit", None).unwrap(),
            StagedOutputObservation::TerminalComplete(ref calls) if calls.len() == 2
        ));
    }

    #[test]
    fn malformed_text_is_a_typed_precommit_failure() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        assert!(matches!(
            observer.observe_text("<tool_call>{bad}</tool_call>"),
            Err(StagedOutputObservationError::Malformed { .. })
        ));
    }

    #[test]
    fn text_after_a_complete_envelope_remains_malformed() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        assert!(matches!(
            observer.observe_text(r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#),
            Ok(StagedOutputObservation::CompleteSoFar(_))
        ));
        assert!(matches!(
            observer.observe_text("not a tool envelope"),
            Err(StagedOutputObservationError::Malformed { .. })
        ));
    }

    #[test]
    fn abort_restores_incremental_decoder_and_parser_state_for_retry() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        observer.begin_turn();
        assert_eq!(
            observer
                .observe_text(r#"<tool_call>{"name":"read","arguments":{"path":"src/"#)
                .unwrap(),
            StagedOutputObservation::Continue
        );
        observer.abort_turn();
        let StagedOutputObservation::CompleteSoFar(calls) = observer
            .observe_text(r#"<tool_call>{"name":"write","arguments":{}}</tool_call>"#)
            .unwrap()
        else {
            panic!("retry must not inherit the aborted partial envelope");
        };
        assert_eq!(calls[0].name, "write");
    }

    #[test]
    fn abort_after_complete_call_does_not_duplicate_the_retry() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        observer.begin_turn();
        assert!(matches!(
            observer.observe_text(r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#),
            Ok(StagedOutputObservation::CompleteSoFar(_))
        ));
        observer.abort_turn();
        assert!(observer.stop_reason().is_none());
        let StagedOutputObservation::CompleteSoFar(calls) = observer
            .observe_text(r#"<tool_call>{"name":"write","arguments":{}}</tool_call>"#)
            .unwrap()
        else {
            panic!("retry must not retain an aborted complete call");
        };
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write");
    }

    #[test]
    fn request_policy_is_enforced_only_at_the_terminal_boundary() {
        let mut required = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Required,
            Default::default(),
        );
        assert_eq!(
            required.observe_text("ordinary assistant text").unwrap(),
            StagedOutputObservation::Continue
        );
        assert!(matches!(
            required.finish("semantic commit", None),
            Err(StagedOutputObservationError::Policy { ref reason, .. })
                if reason.contains("at least one was required")
        ));

        let mut specific = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Specific {
                function: "weather".to_string(),
            },
            Default::default(),
        );
        specific
            .observe_text(r#"<tool_call>{"name":"calendar","arguments":{}}</tool_call>"#)
            .unwrap();
        assert!(matches!(
            specific.finish("semantic commit", None),
            Err(StagedOutputObservationError::Policy { ref reason, .. })
                if reason.contains("weather") && reason.contains("calendar")
        ));

        let mut auto = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        auto.observe_text("ordinary assistant text").unwrap();
        assert!(auto.finish("semantic commit", None).is_ok());
    }

    #[test]
    fn oversized_staged_output_fails_before_commit() {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        let oversized = "x".repeat(onnx_genai_metadata::MAX_TOOL_PAYLOAD_BYTES + 1);
        assert!(matches!(
            observer.observe_text(&oversized),
            Err(StagedOutputObservationError::Malformed { ref reason, .. })
                if reason.contains("byte protocol limit")
        ));
    }

    #[test]
    fn token_boundaries_match_single_decode_result() -> anyhow::Result<()> {
        let tokenizer = Tokenizer::from_file(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-llm/tokenizer.json"),
        )?;
        let text = r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#;
        let tokens = tokenizer.encode(text)?;
        let expected = {
            let mut observer = ToolCallStagedOutputObserver::new(
                protocol("tagged-json"),
                ToolCallPolicy::Auto,
                Default::default(),
            );
            observer.observe_tokens(&tokenizer, &tokens)?
        };
        for split in 0..=tokens.len() {
            let mut observer = ToolCallStagedOutputObserver::new(
                protocol("tagged-json"),
                ToolCallPolicy::Auto,
                Default::default(),
            );
            observer.observe_tokens(&tokenizer, &tokens[..split])?;
            assert_eq!(
                observer.observe_tokens(&tokenizer, &tokens[split..])?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn complete_so_far_never_requests_host_stop_before_finish() -> anyhow::Result<()> {
        let mut observer = ToolCallStagedOutputObserver::new(
            protocol("tagged-json"),
            ToolCallPolicy::Auto,
            Default::default(),
        );
        for chunk in [
            r#"<tool_call>{"name":"read","arguments":{}}</tool_call>"#,
            "\n<tool_call>",
            r#"{"name":"write","arguments":{}}</tool_call>"#,
        ] {
            observer.observe_text(chunk)?;
            assert!(
                observer.stop_reason().is_none(),
                "a chunk boundary cannot terminate a v1 call sequence"
            );
        }
        assert!(matches!(
            observer.finish("committed EOS", None).unwrap(),
            StagedOutputObservation::TerminalComplete(ref calls)
                if calls.iter().map(|call| call.name.as_str()).eq(["read", "write"])
        ));
        assert!(matches!(
            observer.stop_reason(),
            Some(GenerationStopReason::ToolCallsReady(ref calls)) if calls.len() == 2
        ));
        Ok(())
    }
    #[test]
    fn function_key_staged_split_turn_abort_and_same_observer_retry_preserve_parser_baseline() {
        let mut observer = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            ToolCallPolicy::Required,
            Default::default(),
        );
        let before = format!("{:?}", observer.checkpoint());
        observer.begin_turn();
        observer
            .observe_text("<|tools_prefix|>[{\"read_more\":{\"x\":")
            .unwrap();
        assert!(matches!(
            observer.finish("failed provisional turn", None),
            Err(StagedOutputObservationError::Incomplete { .. })
        ));
        observer.abort_turn();
        assert_eq!(format!("{:?}", observer.checkpoint()), before);
        observer.begin_turn();
        for chunk in [
            "<|tools_prefix|>[{\"rea",
            "d\":{\"x\":1}},{\"read_more\":",
            "{\"x\":2}}]",
        ] {
            observer.observe_text(chunk).unwrap();
        }
        let StagedOutputObservation::TerminalComplete(calls) =
            observer.finish("EOS", None).unwrap()
        else {
            panic!("EOS did not admit complete function-key sequence")
        };
        assert_eq!(
            calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            ["read", "read_more"]
        );
        observer.commit_turn();
    }

    #[test]
    fn function_key_staged_required_specific_and_auto_keep_existing_policy_boundaries() {
        for policy in [
            ToolCallPolicy::Required,
            ToolCallPolicy::Specific {
                function: "read".into(),
            },
        ] {
            let mut observer = ToolCallStagedOutputObserver::new(
                ToolProtocol::FunctionKeyJsonV1,
                policy,
                Default::default(),
            );
            observer.observe_text("ordinary response").unwrap();
            assert!(matches!(
                observer.finish("EOS", None),
                Err(StagedOutputObservationError::Policy { .. })
            ));
        }
        let mut observer = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            ToolCallPolicy::Specific {
                function: "read_more".into(),
            },
            Default::default(),
        );
        observer
            .observe_text("<|tools_prefix|>[{\"read\":{}}]")
            .unwrap();
        assert!(matches!(
            observer.finish("EOS", None),
            Err(StagedOutputObservationError::Policy { .. })
        ));
        let mut observer = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            ToolCallPolicy::Auto,
            Default::default(),
        );
        observer.observe_text("ordinary response").unwrap();
        assert_eq!(
            observer.finish("EOS", None).unwrap(),
            StagedOutputObservation::Continue
        );
    }

    #[test]
    fn function_key_single_call_bound_refuses_second_fragment_before_commit_and_retry_restores_baseline()
     {
        let schemas = std::collections::BTreeMap::from([
            (
                "read".into(),
                serde_json::json!({"type":"object","properties":{"x":{"const":1}},"required":["x"],"additionalProperties":false}),
            ),
            (
                "read_more".into(),
                serde_json::json!({"type":"object","properties":{"x":{"const":2}},"required":["x"],"additionalProperties":false}),
            ),
        ]);
        let policy = ToolCallPolicy::Required
            .bounded(std::num::NonZeroUsize::new(1).unwrap())
            .with_parameter_schemas(schemas);
        let mut observer = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            policy,
            Default::default(),
        )
        .prepare_test_catalog(32768)
        .unwrap();
        let before = format!("{:?}", observer.checkpoint());
        observer.begin_turn();
        observer
            .observe_text("before<|tools_prefix|>[{\"read\":{\"x\":1}},")
            .unwrap();
        let error = observer.observe_text("{\"read_more\":{").unwrap_err();
        assert!(error.to_string().contains("maximum 1"), "{error}");
        observer.abort_turn();
        assert_eq!(format!("{:?}", observer.checkpoint()), before);
        observer.begin_turn();
        assert!(
            observer
                .observe_text("<|tools_prefix|>[{\"read\":{\"x\":2}}]")
                .is_err(),
            "offered schema is enforced in auto/forced paths alike"
        );
        observer.abort_turn();
        assert_eq!(format!("{:?}", observer.checkpoint()), before);
        observer.begin_turn();
        observer
            .observe_text("before<|tools_prefix|>[{\"read_more\":{\"x\":2}}]<|tools_suffix|>after")
            .unwrap();
        assert!(
            matches!(observer.finish("semantic commit", None).unwrap(), StagedOutputObservation::TerminalComplete(ref calls) if calls.len()==1 && calls[0].name=="read_more")
        );
        observer.commit_turn();
    }
    #[test]
    fn function_key_unrelated_offered_tools_preserve_argument_byte_limit() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": false
        });
        let arguments = r#"{"text":"abcdefghijklmnop"}"#;
        assert!(arguments.len() > 16 && arguments.len() <= 32);
        let output = format!("<|tools_prefix|>[{{\"read\":{arguments}}}]");
        for unrelated in [false, true] {
            let mut schemas = std::collections::BTreeMap::from([("read".into(), schema.clone())]);
            if unrelated {
                schemas.insert("unrelated".into(), schema.clone());
            }
            let policy = ToolCallPolicy::Auto.with_parameter_schemas(schemas);
            let mut observer = ToolCallStagedOutputObserver::new(
                ToolProtocol::FunctionKeyJsonV1,
                policy,
                std::collections::BTreeSet::new(),
            )
            .prepare_test_catalog(32)
            .unwrap();
            assert!(matches!(
                observer.observe_text(&output),
                Ok(StagedOutputObservation::CompleteSoFar(_))
            ));
        }
    }

    #[test]
    fn cold_argument_catalog_retains_typed_generation_capability_error() {
        let schemas = std::collections::BTreeMap::from([(
            "read".into(),
            serde_json::json!({
                "const":{"":1},
                "x-guidance":{"root_object_key_policy":{"min":1,"max":256}}
            }),
        )]);
        let error = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            ToolCallPolicy::Required.with_parameter_schemas(schemas),
            Default::default(),
        )
        .prepare_test_catalog(128)
        .unwrap_err();
        assert!(
            error.is::<onnx_genai_llguidance::RootObjectKeyPolicyError>(),
            "{error:#}"
        );
        assert!(!error.is::<onnx_genai_llguidance::UnsatisfiableSchemaError>());
        assert!(error.to_string().contains("before generation"));
    }

    #[test]
    fn forced_tool_catalog_refuses_proven_empty_selection_at_cold_admission() {
        let schemas =
            std::collections::BTreeMap::from([("impossible".into(), serde_json::json!(false))]);
        for requirement in [
            ToolCallPolicy::Required,
            ToolCallPolicy::Specific {
                function: "impossible".into(),
            },
        ] {
            let result = ToolCallStagedOutputObserver::new(
                ToolProtocol::FunctionKeyJsonV1,
                requirement.with_parameter_schemas(schemas.clone()),
                Default::default(),
            )
            .prepare_test_catalog(128);
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("compiler-proven empty")
            );
        }
        let schemas = std::collections::BTreeMap::from([
            ("impossible".into(), serde_json::json!(false)),
            ("usable".into(), serde_json::json!({"type":"object"})),
        ]);
        assert!(
            ToolCallStagedOutputObserver::new(
                ToolProtocol::FunctionKeyJsonV1,
                ToolCallPolicy::Required.with_parameter_schemas(schemas),
                Default::default(),
            )
            .prepare_test_catalog(128)
            .is_ok()
        );
    }

    #[test]
    fn function_key_cold_catalog_refuses_uncompiled_use_and_keeps_false_schema_unusable() {
        let policy = ToolCallPolicy::Auto.with_parameter_schemas(std::collections::BTreeMap::from(
            [("impossible".into(), serde_json::json!(false))],
        ));
        let mut uncompiled = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            policy.clone(),
            Default::default(),
        );
        let baseline = format!("{:?}", uncompiled.checkpoint());
        assert!(
            uncompiled
                .observe_text("ordinary")
                .unwrap_err()
                .to_string()
                .contains("cold admission")
        );
        assert_eq!(format!("{:?}", uncompiled.checkpoint()), baseline);
        let mut compiled = ToolCallStagedOutputObserver::new(
            ToolProtocol::FunctionKeyJsonV1,
            policy,
            Default::default(),
        )
        .prepare_test_catalog(16384)
        .unwrap();
        compiled.observe_text("ordinary response").unwrap();
        assert_eq!(
            compiled.finish("EOS", None).unwrap(),
            StagedOutputObservation::Continue
        );
        compiled.begin_turn();
        assert!(
            compiled
                .observe_text("<|tools_prefix|>[{\"impossible\":{")
                .is_err()
        );
        compiled.abort_turn();
    }

    #[test]
    fn tagged_function_xml_staged_observer_admits_out_of_order_and_string_typed_parameters() {
        // Test BOTH alphabetical and non-alphabetical `properties` orders with
        // the model emitting XML parameters in the opposite order.
        let cases = [
            serde_json::json!({
                "type": "object",
                "properties": {
                    "include_city": {"type": "boolean"},
                    "zip": {"type": "string"}
                },
                "required": ["include_city", "zip"],
                "additionalProperties": false
            }),
            serde_json::json!({
                "type": "object",
                "properties": {
                    "zip": {"type": "string"},
                    "include_city": {"type": "boolean"}
                },
                "required": ["zip", "include_city"],
                "additionalProperties": false
            }),
        ];
        let xmls = [
            concat!(
                "<tool_call>\n<function=lookup_postal>\n",
                "<parameter=zip>\n12345\n</parameter>\n",
                "<parameter=include_city>\nTrue\n</parameter>\n",
                "</function>\n</tool_call>"
            ),
            concat!(
                "<tool_call>\n<function=lookup_postal>\n",
                "<parameter=include_city>\ntrue\n</parameter>\n",
                "<parameter=zip>\n12345\n</parameter>\n",
                "</function>\n</tool_call>"
            ),
        ];
        for (schema, xml) in cases.into_iter().zip(xmls) {
            let schemas = std::collections::BTreeMap::from([("lookup_postal".into(), schema)]);
            let policy = ToolCallPolicy::Auto.with_parameter_schemas(schemas);
            let mut observer = ToolCallStagedOutputObserver::new(
                ToolProtocol::TaggedFunctionXmlV1,
                policy,
                Default::default(),
            )
            .prepare_test_catalog(16384)
            .unwrap();
            for ch in xml.chars() {
                let mut buf = [0u8; 4];
                observer
                    .observe_text(ch.encode_utf8(&mut buf))
                    .expect("out-of-order XML parameter chunk should stay viable");
            }
            let StagedOutputObservation::TerminalComplete(calls) =
                observer.finish("EOS", None).unwrap()
            else {
                panic!("expected TerminalComplete");
            };
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "lookup_postal");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&calls[0].arguments).unwrap(),
                serde_json::json!({"include_city": true, "zip": "12345"})
            );
        }
    }
}
