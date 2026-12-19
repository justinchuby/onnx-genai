//! Transport-independent serving. Load a model once, then share a Runtime
//! across callers. Engines stay on their owner threads.
#![forbid(unsafe_code)]
pub mod audio_input;
pub mod completion_control;
pub mod driver;
mod health;
pub use health::{RuntimeHealth, RuntimeHealthSnapshot};
pub mod image_generation;
pub mod lease;
pub mod lora;
pub mod media_input;
pub mod metrics;
pub mod model_cache;
pub mod model_hub;
pub mod model_management;
pub mod model_preset;
pub mod models_config;
pub mod output_defaults;
pub mod prompt;
pub mod realtime;
pub mod reasoning_defaults;
pub mod reasoning_request;
pub mod registry;
pub mod runtime_args;
pub mod session;
pub mod shutdown;
pub mod slot_storage;
pub mod slots;
pub mod speculation;
pub mod speech;
pub mod startup_constraint_arg;
pub mod startup_source;
pub mod state;
pub mod tool_protocol;
pub mod types;
pub mod worker;
mod worker_backing;
pub mod world_model;

pub use model_preset::ModelPresetRuntime;
pub use models_config::{ModelSpec, ModelsConfig, from_models_dir};
pub use output_defaults::OutputConstraintDefault;
pub use realtime::RealtimeLimits;
pub use reasoning_defaults::{ReasoningBudgetTokens, ReasoningDefaults};
pub use registry::EvictionPolicy;
#[cfg(test)]
pub(crate) use state::{AppState, ServerConfig};
pub use state::{ParallelWorkerCount, Runtime, RuntimeConfig};
pub use tool_protocol::{ToolProtocol, ToolProtocolError};
mod client;
pub mod conversation;
pub mod decision;
pub mod embeddings;
pub mod publication;
pub mod ranking;
#[cfg(all(test, feature = "native-backend"))]
mod tests;
pub mod timings;
pub use client::{Chat, ChatResponse, ChatStream, Generation, RuntimeBuilder};
pub use nxrt_engine::{
    EngineConfig, EngineDecodeBackend, GeneratePrompt, GenerateRequest, GenerateResult,
    NativeDecodeDevice,
};
pub use types::{ChatCompletionRequest, ChatMessage, ChatMessageContent};
pub mod infill;
pub mod profile;
