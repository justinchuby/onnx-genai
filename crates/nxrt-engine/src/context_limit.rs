//! Request-facing context-ceiling refusals, separate from backend/resource failures.
#[derive(Debug, thiserror::Error)]
pub enum ContextLimitError {
    #[error(
        "generation context_limit admits at most {maximum} total context tokens but the effective prompt plus carried conversation and feature positions has {prompt_tokens}, leaving no generation room; shorten the prompt, reset the session or reload with a larger supported context ceiling before generation"
    )]
    ExceededPrompt {
        maximum: usize,
        prompt_tokens: usize,
    },
    #[error(
        "EngineConfig.context_limit cannot govern this generation policy: {reason}; declare one hosted causal token-policy ABI or omit the generation ceiling and use explicit raw tensor invocation"
    )]
    UnsupportedPolicy { reason: String },
    #[error(
        "EngineConfig.context_limit cannot combine a provided prompt_tokens tensor with {carried_tokens} carried session tokens: their complete-history ownership is ambiguous; pass the new prompt through GeneratePrompt or use a fresh session with one complete prompt tensor"
    )]
    AmbiguousHistory { carried_tokens: usize },
}
