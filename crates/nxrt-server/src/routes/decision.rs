//! SystemOne transport for non-generative workflows.
use super::*;
use nxrt_engine::decision::DecisionAnswer;
use nxrt_serving::decision::{DecisionRequest, Decisions};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) async fn decide(
    State(state): State<AppState>,
    ApiJson(request): ApiJson<DecisionRequest>,
) -> Result<Json<Value>, ApiError> {
    let request = request.validate(&state.runtime.config)?;
    let handle = resolve_model(&state.registry, request.model()).await?;
    let mut answers = serde_json::Map::new();
    let tokens = match request.execute(&handle, &state.runtime.config).await? {
        Decisions::Set { ids, result } => {
            for (id, answer) in ids.into_iter().zip(result.answers()) {
                answers.insert(
                    id,
                    format_answer(
                        answer.answer(),
                        answer.options(),
                        answer.probabilities(),
                        || answer.legend(),
                    )?,
                );
            }
            result.prompt_tokens()
        }
        Decisions::Individual {
            answers: individual,
            tokens,
        } => {
            for (id, answer) in individual {
                answers.insert(
                    id,
                    format_answer(
                        answer.answer(),
                        answer.options(),
                        answer.probabilities(),
                        || answer.legend(),
                    )?,
                );
            }
            tokens
        }
    };
    Ok(Json(
        json!({"model":handle.id,"answers":answers,"usage":{"input_tokens":tokens,"output_tokens":0}}),
    ))
}
fn format_answer(
    answer: &DecisionAnswer,
    options: &[nxrt_metadata::DecisionOption],
    probabilities: &[f64],
    legend: impl FnOnce() -> anyhow::Result<BTreeMap<String, Value>>,
) -> Result<Value, ApiError> {
    let probabilities = options
        .iter()
        .zip(probabilities)
        .map(|(option, p)| (option.key.clone(), json!(p)))
        .collect::<serde_json::Map<_, _>>();
    let value = match answer {
        DecisionAnswer::Choice { key, confidence } => {
            json!({"type":"choice","choice":key,"confidence":confidence,"probabilities":probabilities})
        }
        DecisionAnswer::Score { score, confidence } => {
            let legend = legend()
                .map_err(|e| ApiError::internal(format!("format decision score legend: {e:#}")))?;
            json!({"type":"score","score":score,"confidence":confidence,"probabilities":probabilities,"legend":legend})
        }
        DecisionAnswer::Noul { probability } => json!({"type":"noul","noul":probability}),
    };
    Ok(value)
}
use nxrt_serving::media_input::TaskError;
impl From<TaskError> for ApiError {
    fn from(value: TaskError) -> Self {
        match value {
            TaskError::Media(error) => error.into(),
            TaskError::Input(error) => error.into(),
            TaskError::Unsupported(message) => Self {
                status: axum::http::StatusCode::NOT_IMPLEMENTED,
                kind: "not_supported_error",
                message,
                retry_after_secs: None,
                startup_context: false,
            },
            TaskError::Submit { question, error } => {
                let mut error = crate::routes::map_generate_submit_error(error);
                if let Some(id) = question {
                    error.message = format!("questions.{id}: {}", error.message);
                }
                error
            }
        }
    }
}
