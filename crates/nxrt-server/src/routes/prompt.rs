use super::ApiError;
pub use nxrt_serving::prompt::{MixedPrompt, PromptPart};
use serde_json::Value;
/// A nonempty, bounded outer prompt batch, classified before model work.
pub(crate) struct PromptBatch {
    pub(crate) first: Value,
    pub(crate) rest: Vec<Value>,
}
impl PromptBatch {
    pub(crate) fn parse(value: Value, limit: std::num::NonZeroUsize) -> Result<Self, ApiError> {
        let prompts = match value {
            Value::Array(parts) if !parts.iter().any(Value::is_number) => parts,
            prompt => vec![prompt],
        };
        if prompts.is_empty() || prompts.len() > limit.get() {
            return Err(ApiError::invalid_request(format!(
                "prompt must contain 1..={limit} prompts; split the batch or raise --max-completion-prompts"
            )));
        }
        let mut prompts = prompts.into_iter();
        let first = prompts
            .next()
            .ok_or_else(|| ApiError::invalid_request("prompt batch must not be empty"))?;
        Ok(Self {
            first,
            rest: prompts.collect(),
        })
    }
}
