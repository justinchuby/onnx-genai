use base64::{Engine as _, engine::general_purpose::STANDARD};
use nxrt_engine::pipeline::{
    OutputFinality, TurnAbortReason, TypedRevisionOperation, WorkflowOutputPublication,
};
/// Render a transport-neutral publication into a buffered JSON representation.
///
/// This is intentionally a mechanical encoding: identity, ordering, revision
/// lineage, and finality are already decided by the workflow runtime. Tensor
/// bytes retain their dtype and shape instead of being interpreted as server
/// text or a server-specific semantic event.
pub fn buffered_workflow_publication(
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
    fn payload(value: &nxrt_model_io::Value) -> anyhow::Result<serde_json::Value> {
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
                serde_json::json!({
                    "output": stream.output,
                    "stream": stream.stream.0,
                    "head": stream.head,
                    "sequence": stream.sequence,
                    "lineage": stream.lineage,
                    "closed": stream.closed,
                })
            }).collect::<Vec<_>>(),
        })),
    }
}
