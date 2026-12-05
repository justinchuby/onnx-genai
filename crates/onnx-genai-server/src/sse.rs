use onnx_genai_engine::FinishReason;
use std::convert::Infallible;

use anyhow::Context;
use axum::response::sse::Event;
use base64::{Engine as _, engine::general_purpose::STANDARD};
use onnx_genai_engine::pipeline::{
    OutputFinality, TurnAbortReason, TypedRevisionOperation, WorkflowOutputPublication,
};
use serde::Serialize;
use tokio::sync::mpsc;

use crate::types::{ChatLogprobs, ChatMessageToolCall, CompletionLogprobs};

#[derive(Debug, Serialize)]
pub(crate) struct CompletionChunk {
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_progress: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<serde_json::Value>,
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<CompletionChunkChoice>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CompletionChunkChoice {
    text: String,
    index: usize,
    finish_reason: Option<&'static str>,
    logprobs: Option<CompletionLogprobs>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ChatCompletionChunk {
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_progress: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    timings: Option<serde_json::Value>,
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nxrt_prompt_tokens: Option<usize>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ChunkChoice {
    index: usize,
    delta: Delta,
    logprobs: Option<ChatLogprobs>,
    finish_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequence: Option<String>,
}

#[derive(Debug, Default, Serialize)]
pub(crate) struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    /// The model's private thinking, carried beside the answer rather than
    /// inside it so a client can show its progress without the two being
    /// mistaken for one another.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ChunkToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ChunkToolCall {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type")]
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    function: ChunkToolCallFunction,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ChunkToolCallFunction {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    arguments: Option<String>,
}
#[derive(Debug)]
pub(crate) struct StopBoundaryBuffer {
    stop_sequences: Vec<String>,
    minimum_indent: usize,
    indent_prefix: Option<usize>,
    indent_holding: bool,
    published: String,
    state: StopBoundaryState,
}

#[derive(Debug)]
enum StopBoundaryState {
    Holding(String),
    Stopped,
}

impl StopBoundaryBuffer {
    pub(crate) fn new(stop_sequences: Vec<String>) -> Self {
        Self {
            stop_sequences: stop_sequences
                .into_iter()
                .filter(|sequence| !sequence.is_empty())
                .collect(),
            minimum_indent: 0,
            indent_prefix: None,
            indent_holding: false,
            published: String::new(),
            state: StopBoundaryState::Holding(String::new()),
        }
    }

    pub(crate) fn with_minimum_indent(mut self, minimum: usize) -> Self {
        self.minimum_indent = minimum;
        self
    }

    pub(crate) fn push(&mut self, text: &str) -> String {
        let safe = self.push_stops(text);
        let end = if self.minimum_indent == 0 {
            safe.len()
        } else if self.indent_holding {
            0
        } else {
            let mut end = safe.len();
            for (offset, character) in safe.char_indices() {
                if let Some(count) = self.indent_prefix {
                    if matches!(character, ' ' | '\t') {
                        self.indent_prefix = Some(count.saturating_add(1));
                    } else if count < self.minimum_indent {
                        // Future observations may invalidate this line, even
                        // when its first bytes arrived inside an earlier token.
                        self.indent_holding = true;
                        end = offset;
                        break;
                    } else if character == '\n' {
                        self.indent_prefix = Some(0);
                    } else {
                        self.indent_prefix = None;
                    }
                } else if character == '\n' {
                    self.indent_prefix = Some(0);
                }
            }
            end
        };
        let emitted = safe[..end].to_owned();
        self.published.push_str(&emitted);
        emitted
    }

    /// Resolve withheld text against the authoritative committed final output.
    pub(crate) fn finish(&mut self, final_text: &str) -> anyhow::Result<String> {
        let final_text = text_before_stop(final_text, &self.stop_sequences);
        let tail = final_text.strip_prefix(&self.published).context(
            "committed final text does not preserve its published stream prefix; repair incremental decoding/output-boundary consistency"
        )?.to_owned();
        self.published.push_str(&tail);
        self.state = StopBoundaryState::Stopped;
        self.indent_holding = true;
        Ok(tail)
    }

    fn push_stops(&mut self, text: &str) -> String {
        let StopBoundaryState::Holding(pending) = &mut self.state else {
            return String::new();
        };
        if self.stop_sequences.is_empty() {
            return text.to_owned();
        }
        pending.push_str(text);
        let boundary = onnx_genai_engine::logits::text_stop_boundary(
            pending,
            self.stop_sequences
                .iter()
                .enumerate()
                .map(|(index, stop)| (index, stop.as_str())),
        );
        if boundary.matched_sequence.is_some() {
            let safe = pending[..boundary.visible_bytes].to_owned();
            self.state = StopBoundaryState::Stopped;
            return safe;
        }
        let emit_len = boundary.visible_bytes;
        let safe = pending[..emit_len].to_owned();
        pending.drain(..emit_len);
        safe
    }

    pub(crate) fn discard_pending(&mut self) {
        if let StopBoundaryState::Holding(pending) = &mut self.state {
            pending.clear();
        }
    }
}

pub(crate) async fn send_stream_chunk(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    chunk: ChatCompletionChunk,
) -> anyhow::Result<()> {
    tx.send(Ok(Event::default().data(serde_json::to_string(&chunk)?)))
        .await
        .context("stream receiver closed")
}

/// Publish one actual token or committed publication batch without delaying it.
/// Only the last real delta carries its actual measurement; an empty batch
/// never manufactures a timing-only event.
pub(crate) async fn send_measured_chat_deltas(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    chunks: impl IntoIterator<Item = ChatCompletionChunk>,
    sample: Option<onnx_genai_engine::GenerationTimings>,
) -> anyhow::Result<()> {
    let mut chunks = chunks.into_iter().peekable();
    while let Some(mut chunk) = chunks.next() {
        chunk = chunk.with_timings(if chunks.peek().is_none() {
            sample
        } else {
            None
        });
        send_stream_chunk(tx, chunk).await?;
    }
    Ok(())
}

pub(crate) async fn send_completion_stream_chunk(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    chunk: CompletionChunk,
) -> anyhow::Result<()> {
    tx.send(Ok(Event::default().data(serde_json::to_string(&chunk)?)))
        .await
        .context("stream receiver closed")
}

/// Render a transport-neutral publication into a buffered JSON representation.
///
/// This is intentionally a mechanical encoding: identity, ordering, revision
/// lineage, and finality are already decided by the workflow runtime. Tensor
/// bytes retain their dtype and shape instead of being interpreted as server
/// text or a server-specific semantic event.
pub(crate) fn buffered_workflow_publication(
    publication: &WorkflowOutputPublication,
) -> anyhow::Result<serde_json::Value> {
    fn finality(finality: OutputFinality) -> &'static str {
        match finality {
            OutputFinality::Provisional => "provisional",
            OutputFinality::Final => "final",
        }
    }
    fn operation(operation: TypedRevisionOperation) -> &'static str {
        match operation {
            TypedRevisionOperation::Append => "append",
            TypedRevisionOperation::Replace => "replace",
            TypedRevisionOperation::Retract => "retract",
            TypedRevisionOperation::Finalize => "finalize",
        }
    }
    fn abort_reason(reason: TurnAbortReason) -> &'static str {
        match reason {
            TurnAbortReason::ExecutionFailure => "execution_failure",
            TurnAbortReason::Cancellation => "cancellation",
            TurnAbortReason::CommitFailure => "commit_failure",
        }
    }
    fn payload(value: &onnx_genai_model_io::Value) -> anyhow::Result<serde_json::Value> {
        Ok(serde_json::json!({
            "dtype": format!("{:?}", value.dtype()),
            "shape": value.shape(),
            "bytes": STANDARD.encode(value.to_raw_bytes()?),
        }))
    }

    match publication {
        WorkflowOutputPublication::Materialized {
            output,
            operation: publication_operation,
            payload: publication_payload,
            finality: publication_finality,
        } => Ok(serde_json::json!({
            "output": output,
            "operation": operation(*publication_operation),
            "payload": payload(publication_payload)?,
            "finality": finality(*publication_finality),
        })),
        WorkflowOutputPublication::Event {
            output,
            stream,
            sequence,
            payload: publication_payload,
            finality: publication_finality,
        } => Ok(serde_json::json!({
            "output": output,
            "stream": stream.0,
            "sequence": sequence.0,
            "operation": "event",
            "payload": payload(publication_payload)?,
            "finality": finality(*publication_finality),
        })),
        WorkflowOutputPublication::Revision(envelope) => Ok(serde_json::json!({
            "version": envelope.version,
            "transaction": envelope.transaction.0,
            "output": envelope.output,
            "stream": envelope.stream.0,
            "sequence": envelope.sequence.0,
            "revision": envelope.revision.0,
            "lineage": envelope.lineage.0,
            "base": envelope.base.0,
            "operation": operation(envelope.operation),
            "payload": envelope.payload.as_ref().map(payload).transpose()?,
            "finality": finality(envelope.finality),
        })),
        WorkflowOutputPublication::TransactionCommitted {
            transaction,
            baseline,
        } => Ok(serde_json::json!({
            "operation": "commit",
            "transaction": transaction.0,
            "baseline": baseline.0,
        })),
        WorkflowOutputPublication::AbortToBaseline {
            transaction,
            baseline,
            reason,
            streams,
        } => Ok(serde_json::json!({
            "operation": "abort_to_baseline",
            "transaction": transaction.0,
            "baseline": baseline.0,
            "reason": abort_reason(*reason),
            "streams": streams.iter().map(|stream| {
                let mut facts = serde_json::json!({
                    "output": stream.output,
                    "stream": stream.stream.0,
                    "head": stream.head,
                    "sequence": stream.sequence,
                    "lineage": stream.lineage,
                    "closed": stream.closed,
                });
                if let Some(sequence) = stream.legacy_event_sequence {
                    facts.as_object_mut().expect("constructed an object").insert(
                        "legacy_event_sequence".to_string(), serde_json::json!(sequence.0),
                    );
                }
                facts
            }).collect::<Vec<_>>(),
        })),
    }
}

/// Render the same semantic record for an SSE data field. Delivery failure from
/// the caller of this function cannot change the already committed envelope.
pub(crate) fn text_before_stop<'a>(text: &'a str, stops: &[String]) -> &'a str {
    let cutoff = onnx_genai_engine::logits::first_text_stop(
        text,
        stops
            .iter()
            .enumerate()
            .map(|(index, stop)| (index, stop.as_str())),
        0,
    )
    .map_or(text.len(), |(position, _)| position);
    &text[..cutoff]
}

#[cfg(test)]
pub(crate) fn sse_workflow_publication_data(
    publication: &WorkflowOutputPublication,
) -> anyhow::Result<String> {
    serde_json::to_string(&buffered_workflow_publication(publication)?).map_err(Into::into)
}

#[cfg(test)]
pub(crate) fn workflow_publication_event(
    publication: &WorkflowOutputPublication,
) -> anyhow::Result<Event> {
    Ok(Event::default()
        .event("workflow_output")
        .data(sse_workflow_publication_data(publication)?))
}

pub(crate) async fn send_workflow_publications(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    publications: &[serde_json::Value],
) -> anyhow::Result<()> {
    for publication in publications {
        tx.send(Ok(Event::default()
            .event("workflow_output")
            .data(serde_json::to_string(publication)?)))
            .await
            .context(
                "workflow output delivery failed after semantic commit; the committed turn remains durable and will not be replayed",
            )?;
    }
    Ok(())
}

pub(crate) fn completion_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    text: String,
    logprobs: Option<CompletionLogprobs>,
) -> CompletionChunk {
    CompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        object: "text_completion",
        created,
        model: model.to_string(),
        choices: vec![CompletionChunkChoice {
            text,
            index,
            finish_reason: None,
            logprobs,
        }],
    }
}

pub(crate) fn completion_done_chunk(
    id: &str,
    created: u64,
    model: &str,
    index: usize,
    finish_reason: &'static str,
) -> CompletionChunk {
    CompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        object: "text_completion",
        created,
        model: model.to_string(),
        choices: vec![CompletionChunkChoice {
            text: String::new(),
            index,
            finish_reason: Some(finish_reason),
            logprobs: None,
        }],
    }
}

pub(crate) fn role_chunk(
    id: &str,
    created: u64,
    model: &str,
    prompt_tokens: usize,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        nxrt_prompt_tokens: Some(prompt_tokens),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: Some("assistant"),
                content: None,
                reasoning_content: None,
                tool_calls: None,
            },
            logprobs: None,
            finish_reason: None,
            stop_sequence: None,
        }],
    }
}

pub(crate) fn content_chunk(
    id: &str,
    created: u64,
    model: &str,
    content: String,
    logprobs: Option<ChatLogprobs>,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        nxrt_prompt_tokens: None,
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: None,
                content: Some(content),
                reasoning_content: None,
                tool_calls: None,
            },
            logprobs,
            finish_reason: None,
            stop_sequence: None,
        }],
    }
}

/// A chunk carrying the model's private thinking rather than its answer.
pub(crate) fn reasoning_chunk(
    id: &str,
    created: u64,
    model: &str,
    reasoning: String,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        nxrt_prompt_tokens: None,
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: None,
                content: None,
                reasoning_content: Some(reasoning),
                tool_calls: None,
            },
            logprobs: None,
            finish_reason: None,
            stop_sequence: None,
        }],
    }
}

pub(crate) fn tool_call_delta_chunks(
    id: &str,
    created: u64,
    model: &str,
    tool_calls: Vec<ChatMessageToolCall>,
) -> Vec<ChatCompletionChunk> {
    tool_calls
        .into_iter()
        .enumerate()
        .flat_map(|(index, call)| {
            [
                tool_call_delta_chunk(
                    id,
                    created,
                    model,
                    ChunkToolCall {
                        index,
                        id: Some(call.id),
                        kind: Some(call.kind),
                        function: ChunkToolCallFunction {
                            name: Some(call.function.name),
                            arguments: Some(String::new()),
                        },
                    },
                ),
                tool_call_delta_chunk(
                    id,
                    created,
                    model,
                    ChunkToolCall {
                        index,
                        id: None,
                        kind: None,
                        function: ChunkToolCallFunction {
                            name: None,
                            arguments: Some(call.function.arguments),
                        },
                    },
                ),
            ]
        })
        .collect()
}

/// Format already admitted Engine events without reparsing model text.
pub(crate) fn tool_fragment_delta_chunk(
    id: &str,
    created: u64,
    model: &str,
    fragment: &onnx_genai_metadata::ToolCallFragment,
    previous: Option<&onnx_genai_metadata::ToolCallFragment>,
) -> anyhow::Result<Option<ChatCompletionChunk>> {
    let arguments = if let Some(previous) = previous {
        anyhow::ensure!(
            previous.index == fragment.index
                && previous.id == fragment.id
                && previous.name == fragment.name,
            "committed tool fragment changed its wire identity; retain the Engine protocol checkpoint"
        );
        fragment
            .arguments
            .strip_prefix(&previous.arguments)
            .context("committed tool arguments retracted an already published prefix")?
    } else {
        fragment.arguments.as_str()
    };
    if previous.is_some() && arguments.is_empty() {
        return Ok(None);
    }
    Ok(Some(tool_call_delta_chunk(
        id,
        created,
        model,
        ChunkToolCall {
            index: fragment.index,
            id: previous.is_none().then(|| fragment.id.clone()).flatten(),
            kind: previous.is_none().then(|| "function".to_owned()),
            function: ChunkToolCallFunction {
                name: previous.is_none().then(|| fragment.name.clone()),
                arguments: Some(arguments.to_owned()),
            },
        },
    )))
}

fn tool_call_delta_chunk(
    id: &str,
    created: u64,
    model: &str,
    tool_call: ChunkToolCall,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        nxrt_prompt_tokens: None,
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta {
                role: None,
                content: None,
                reasoning_content: None,
                tool_calls: Some(vec![tool_call]),
            },
            logprobs: None,
            finish_reason: None,
            stop_sequence: None,
        }],
    }
}

pub(crate) fn done_chunk(
    id: &str,
    created: u64,
    model: &str,
    finish_reason: &'static str,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        prompt_progress: None,
        timings: None,
        id: id.to_string(),
        nxrt_prompt_tokens: None,
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: Delta::default(),
            logprobs: None,
            finish_reason: Some(finish_reason),
            stop_sequence: None,
        }],
    }
}

pub(crate) fn done_chunk_with_stop(
    id: &str,
    created: u64,
    model: &str,
    reason: &FinishReason,
    stops: &[String],
) -> ChatCompletionChunk {
    let mut chunk = done_chunk(
        id,
        created,
        model,
        match reason {
            FinishReason::MaxTokens
            | FinishReason::Length
            | FinishReason::IndentationLimit
            | FinishReason::PredictionTimeLimit => "length",
            FinishReason::ToolCalls => "tool_calls",
            _ => "stop",
        },
    );
    if let FinishReason::StopSequence { index } = reason {
        chunk.choices[0].stop_sequence = stops.get(*index).cloned();
    }
    chunk
}

#[cfg(test)]
mod reasoning_wire_tests {
    use super::{
        buffered_workflow_publication, content_chunk, reasoning_chunk, send_workflow_publications,
        sse_workflow_publication_data, workflow_publication_event,
    };
    use onnx_genai_engine::pipeline::{
        OutputFinality, OutputLineage, OutputRevision, OutputSequence, OutputStreamBaseline,
        OutputStreamId, TurnAbortReason, TurnBaselineId, TurnTransactionId, TypedRevisionEnvelope,
        TypedRevisionOperation, WorkflowOutputPublication,
    };

    // Reasoning rides on its own `reasoning_content` key and never touches
    // `content`, so an OpenAI-compatible client that ignores the extra field
    // sees the same answer stream as before while a reasoning-aware one can show
    // the model working.
    #[test]
    fn a_reasoning_chunk_carries_reasoning_content_and_no_content() {
        let chunk = reasoning_chunk("id", 0, "m", "weighing it".to_string());
        let json = serde_json::to_string(&chunk).expect("serialize");
        assert!(
            json.contains("\"reasoning_content\":\"weighing it\""),
            "{json}"
        );
        assert!(!json.contains("\"content\""), "{json}");
    }

    // An ordinary answer chunk omits `reasoning_content` entirely, so its wire
    // shape is byte for byte what it was before the channel existed.
    #[test]
    fn a_content_chunk_omits_reasoning_content() {
        let chunk = content_chunk("id", 0, "m", "Hi".to_string(), None);
        let json = serde_json::to_string(&chunk).expect("serialize");
        assert!(json.contains("\"content\":\"Hi\""), "{json}");
        assert!(!json.contains("reasoning_content"), "{json}");
    }

    #[test]
    fn buffered_and_sse_adapters_preserve_revision_envelope_order_and_finality() {
        let publication = |stream: &str, sequence, revision, lineage, base, operation, payload| {
            WorkflowOutputPublication::Revision(TypedRevisionEnvelope {
                version: "1".to_string(),
                transaction: TurnTransactionId(9),
                output: "answer".to_string(),
                stream: OutputStreamId(stream.to_string()),
                sequence: OutputSequence(sequence),
                revision: OutputRevision(revision),
                lineage: OutputLineage(lineage),
                base: OutputLineage(base),
                operation,
                payload,
                finality: OutputFinality::Final,
            })
        };
        let payload = |value| {
            Some(onnx_genai_model_io::Value::from_slice_i64(&[value], &[1]).expect("payload"))
        };
        let publications = [
            publication(
                "analysis",
                1,
                1,
                1,
                0,
                TypedRevisionOperation::Append,
                payload(1),
            ),
            publication(
                "final",
                1,
                1,
                1,
                0,
                TypedRevisionOperation::Replace,
                payload(2),
            ),
            publication("final", 2, 2, 1, 1, TypedRevisionOperation::Finalize, None),
            publication(
                "analysis",
                2,
                2,
                1,
                1,
                TypedRevisionOperation::Finalize,
                None,
            ),
        ];
        let buffered = publications
            .iter()
            .map(buffered_workflow_publication)
            .collect::<anyhow::Result<Vec<_>>>()
            .expect("buffered encoding");
        let sse = publications
            .iter()
            .map(sse_workflow_publication_data)
            .map(|encoded| {
                encoded.and_then(|encoded| serde_json::from_str(&encoded).map_err(Into::into))
            })
            .collect::<anyhow::Result<Vec<serde_json::Value>>>()
            .expect("SSE encoding");
        assert_eq!(sse, buffered);
        assert_eq!(buffered[0]["stream"], "analysis");
        assert_eq!(buffered[1]["stream"], "final");
        assert_eq!(buffered[2]["operation"], "finalize");
        assert_eq!(buffered[3]["finality"], "final");
        let _ = workflow_publication_event(&publications[0])
            .expect("SSE event accepts the same envelope");
    }

    #[test]
    fn sse_preserves_provisional_commit_and_abort_reconciliation_records() {
        let revision = WorkflowOutputPublication::Revision(TypedRevisionEnvelope {
            version: "1".to_string(),
            transaction: TurnTransactionId(15),
            output: "answer".to_string(),
            stream: OutputStreamId("analysis".to_string()),
            sequence: OutputSequence(1),
            revision: OutputRevision(1),
            lineage: OutputLineage(1),
            base: OutputLineage(0),
            operation: TypedRevisionOperation::Append,
            payload: Some(
                onnx_genai_model_io::Value::from_slice_i64(&[7], &[1]).expect("revision payload"),
            ),
            finality: OutputFinality::Provisional,
        });
        let committed = WorkflowOutputPublication::TransactionCommitted {
            transaction: TurnTransactionId(15),
            baseline: TurnBaselineId(15),
        };
        let aborted = WorkflowOutputPublication::AbortToBaseline {
            transaction: TurnTransactionId(16),
            baseline: TurnBaselineId(16),
            reason: TurnAbortReason::Cancellation,
            streams: vec![OutputStreamBaseline {
                output: "answer".to_string(),
                stream: OutputStreamId("analysis".to_string()),
                head: 3,
                sequence: 4,
                lineage: 3,
                closed: false,
                legacy_event_sequence: None,
            }],
        };

        let commit_sequence = [&revision, &committed]
            .into_iter()
            .map(buffered_workflow_publication)
            .collect::<anyhow::Result<Vec<_>>>()
            .expect("commit sequence encodes");
        assert_eq!(commit_sequence[0]["finality"], "provisional");
        assert_eq!(commit_sequence[1]["operation"], "commit");
        assert_eq!(commit_sequence[1]["transaction"], 15);

        let abort_sequence = [&revision, &aborted]
            .into_iter()
            .map(sse_workflow_publication_data)
            .collect::<anyhow::Result<Vec<_>>>()
            .expect("abort sequence encodes");
        let abort: serde_json::Value =
            serde_json::from_str(&abort_sequence[1]).expect("abort is JSON");
        assert_eq!(abort["operation"], "abort_to_baseline");
        assert_eq!(abort["reason"], "cancellation");
        assert_eq!(abort["streams"][0]["head"], 3);
        assert!(
            !abort_sequence
                .iter()
                .any(|event| event.contains("\"finality\":\"final\"")),
            "an aborted provisional turn cannot gain success-shaped finality"
        );
    }

    #[tokio::test]
    async fn post_commit_sse_disconnect_reports_delivery_without_replay() {
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        drop(rx);
        let publications = vec![serde_json::json!({
            "transaction": 9,
            "output": "answer",
            "stream": "analysis",
            "sequence": 1,
            "revision": 1,
            "lineage": 1,
            "operation": "append",
            "finality": "final"
        })];
        let error = send_workflow_publications(&tx, &publications)
            .await
            .expect_err("a disconnected client must report delivery failure");
        let message = format!("{error:#}");
        assert!(message.contains("after semantic commit"), "{message}");
        assert!(message.contains("will not be replayed"), "{message}");
    }

    #[tokio::test]
    async fn post_commit_sse_backpressure_preserves_one_ordered_delivery() {
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        tx.send(Ok(axum::response::sse::Event::default().data("earlier")))
            .await
            .expect("prime bounded transport");
        let publications = vec![serde_json::json!({
            "transaction": 9,
            "output": "answer",
            "stream": "final",
            "sequence": 2,
            "revision": 2,
            "lineage": 1,
            "operation": "finalize",
            "finality": "final"
        })];
        let sender =
            tokio::spawn(async move { send_workflow_publications(&tx, &publications).await });
        tokio::task::yield_now().await;
        assert!(
            !sender.is_finished(),
            "bounded transport must apply backpressure"
        );
        let _earlier = rx
            .recv()
            .await
            .expect("earlier event remains first")
            .expect("earlier event is valid");
        sender
            .await
            .expect("delivery task joins")
            .expect("publication delivery resumes");
        let delivered = rx.recv().await.expect("publication delivered once");
        assert!(delivered.is_ok());
        assert!(rx.try_recv().is_err(), "publication must not be replayed");
    }
    #[test]
    fn legacy_mixed_allocator_abort_facts_match_buffered_and_sse() -> anyhow::Result<()> {
        let publication = WorkflowOutputPublication::AbortToBaseline {
            transaction: TurnTransactionId(21),
            baseline: TurnBaselineId(21),
            reason: TurnAbortReason::ExecutionFailure,
            streams: vec![OutputStreamBaseline {
                output: "legacy".into(),
                stream: OutputStreamId("legacy".into()),
                head: 2,
                sequence: 2,
                lineage: 2,
                closed: false,
                legacy_event_sequence: Some(OutputSequence(5)),
            }],
        };
        let buffered = buffered_workflow_publication(&publication)?;
        let sse: serde_json::Value =
            serde_json::from_str(&sse_workflow_publication_data(&publication)?)?;
        assert_eq!(buffered, sse);
        assert_eq!(buffered["streams"][0]["head"], 2);
        assert_eq!(buffered["streams"][0]["sequence"], 2);
        assert_eq!(buffered["streams"][0]["legacy_event_sequence"], 5);
        Ok(())
    }
}

#[cfg(test)]
mod stop_boundary_tests {
    use super::*;
    #[test]
    fn indentation_publication_holds_only_potentially_retracted_content() {
        let mut buffer = StopBoundaryBuffer::new(vec![]).with_minimum_indent(2);
        assert_eq!(buffer.push("α\n bad"), "α\n ");
        assert_eq!(buffer.push("suffix"), "");
        assert_eq!(buffer.finish("α\n ").unwrap(), "");
        let mut buffer = StopBoundaryBuffer::new(vec![]).with_minimum_indent(2);
        assert_eq!(buffer.push("head\n\t body\n"), "head\n\t body\n");
        assert_eq!(buffer.push("\n"), "");
        assert_eq!(buffer.finish("head\n\t body\n").unwrap(), "");
        // Budget exhaustion before the delayed check retains the original line.
        let mut buffer = StopBoundaryBuffer::new(vec![]).with_minimum_indent(2);
        assert_eq!(buffer.push("head\n bad"), "head\n ");
        assert_eq!(buffer.finish("head\n bad").unwrap(), "bad");
    }

    #[test]
    fn final_projection_rejects_a_changed_already_published_prefix() {
        let mut buffer = StopBoundaryBuffer::new(vec![]).with_minimum_indent(2);
        assert_eq!(buffer.push("head\n "), "head\n ");
        assert!(
            buffer
                .finish("other")
                .unwrap_err()
                .to_string()
                .contains("published stream prefix")
        );
    }

    #[test]
    fn stop_boundaries_are_terminal_and_preserve_every_unicode_split() {
        let text = "hello停住hidden";
        for (split, _) in text
            .char_indices()
            .chain(std::iter::once((text.len(), ' ')))
        {
            let mut buffer = StopBoundaryBuffer::new(vec!["停住".into()]);
            let mut output = buffer.push(&text[..split]);
            output.push_str(&buffer.push(&text[split..]));
            output.push_str(&buffer.push("later bytes"));
            output.push_str(&buffer.finish(text).unwrap());
            assert_eq!(output, "hello", "split={split}");
        }
        let mut buffer = StopBoundaryBuffer::new(vec!["停住".into()]);
        assert_eq!(buffer.push("hello停"), "hello");
        assert_eq!(buffer.finish("hello停").unwrap(), "停");
    }
}

impl ChatCompletionChunk {
    pub(crate) fn with_prompt_progress(
        mut self,
        progress: onnx_genai_engine::pipeline::PromptProgress,
    ) -> Self {
        self.prompt_progress = Some(crate::timings::render_prompt_progress(progress));
        self
    }

    pub(crate) fn with_timings(
        mut self,
        sample: Option<onnx_genai_engine::GenerationTimings>,
    ) -> Self {
        self.timings = sample.map(crate::timings::render);
        self
    }
}

impl CompletionChunk {
    pub(crate) fn with_prompt_progress(
        mut self,
        progress: onnx_genai_engine::pipeline::PromptProgress,
    ) -> Self {
        self.prompt_progress = Some(crate::timings::render_prompt_progress(progress));
        self
    }

    pub(crate) fn with_timings(
        mut self,
        sample: Option<onnx_genai_engine::GenerationTimings>,
    ) -> Self {
        self.timings = sample.map(crate::timings::render);
        self
    }
}

#[cfg(test)]
mod measured_delta_tests {
    use super::*;
    use axum::{body::to_bytes, response::IntoResponse};
    use std::time::Duration;

    #[tokio::test]
    async fn measured_deltas_publish_immediately_with_only_the_last_actual_chunk_measured() {
        let sample = onnx_genai_engine::GenerationTimings {
            speculative: None,
            prompt_tokens: 2,
            cached_prompt_tokens: 1,
            generated_tokens: 3,
            prompt_elapsed: Duration::from_millis(4),
            generation_elapsed: Duration::from_millis(5),
        };
        for sample in [None, Some(sample)] {
            let (tx, mut rx) = mpsc::channel(8);
            tokio::time::timeout(
                Duration::from_secs(2),
                send_measured_chat_deltas(
                    &tx,
                    [
                        reasoning_chunk("x", 1, "m", "think".into()),
                        content_chunk("x", 1, "m", "answer".into(), None),
                    ],
                    sample,
                ),
            )
            .await
            .expect("an actual publication must not wait for another token")
            .unwrap();
            let events = [
                rx.try_recv().unwrap().unwrap(),
                rx.try_recv().unwrap().unwrap(),
            ];
            assert!(matches!(
                rx.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
            let response = axum::response::Sse::new(tokio_stream::iter(
                events.into_iter().map(Ok::<_, Infallible>),
            ))
            .into_response();
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            let values = std::str::from_utf8(&bytes)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
                .collect::<Vec<_>>();
            assert!(values[0].get("timings").is_none());
            assert_eq!(
                values[1].get("timings"),
                sample.map(crate::timings::render).as_ref()
            );
            send_measured_chat_deltas(&tx, std::iter::empty(), sample)
                .await
                .unwrap();
            assert!(
                matches!(rx.try_recv(), Err(mpsc::error::TryRecvError::Empty)),
                "no real delta must not manufacture a timing-only event"
            );
        }
    }
}
