//! OpenAI-compatible HTTP server wiring for onnx-genai.
//!
//! The default-on `metrics` feature exposes the atomic registry at `GET /metrics`;
//! disable it with `--no-default-features` when Prometheus exposition is not needed.
//! `GET /v1/debug/trace` reports tracing integration status and links to the
//! Perfetto export at `GET /v1/debug/trace/perfetto`, which serves the recorded
//! decode timeline as a Chrome Trace Event Format document. It merges engine,
//! native-runtime, and execution-provider spans when available. OTLP span export
//! is intentionally deferred (see issue #13).

#![forbid(unsafe_code)]

use std::{net::SocketAddr, time::Instant};

use axum::{
    Router,
    extract::{DefaultBodyLimit, Request},
    middleware,
    middleware::Next,
    response::Response,
    routing::{delete, get, post},
};
use tracing::Instrument;

const MEDIA_UPLOAD_BODY_LIMIT: usize = 25 * 1024 * 1024;

use nxrt_serving::audio_input;
mod auth;
mod cli;
use nxrt_serving::model_preset;
mod startup_source;
pub use model_preset::ModelPresetRuntime;
mod completion_control;
use nxrt_serving::output_defaults;
pub use output_defaults::OutputConstraintDefault;
mod startup_constraint_arg;
mod startup_source_arg;
pub use startup_constraint_arg::{StartupConstraintArgs, StartupGrammar, StartupJsonSchema};
mod cors;
pub use cors::{CorsConnectionInfo, CorsListeningAddress, CorsPolicy};
use nxrt_serving::driver;
use nxrt_serving::image_generation;
#[cfg(test)]
use nxrt_serving::lease;
mod lora;
mod media_input;
mod metrics;
use nxrt_serving::model_cache;
use nxrt_serving::model_hub;
mod model_management;
use nxrt_serving::models_config;
mod ping;
pub use ping::SsePingInterval;
mod realtime;
use nxrt_serving::reasoning_defaults;
pub use reasoning_defaults::{ReasoningBudgetTokens, ReasoningDefaults};
#[cfg(test)]
mod reasoning_request;
mod registry;
mod replay;
mod routes;
pub mod runtime_args;
use nxrt_serving::session;
mod shutdown;
use nxrt_serving::slot_storage;
use nxrt_serving::slots;
use nxrt_serving::speculation;
use nxrt_serving::speech;
mod sse;
mod state;
mod timings;
use nxrt_serving::tool_protocol;
mod types;
mod video_jobs;
mod webui;
use nxrt_serving::worker;

use nxrt_serving::world_model;

pub use auth::ApiKeys;
pub use models_config::{ModelSpec, ModelsConfig, from_models_dir};
pub use nxrt_engine::multimodal::MultimodalSpecs;
pub use nxrt_serving::EvictionPolicy;
pub use realtime::RealtimeLimits;
pub use state::{
    AppState, ParallelWorkerCount, ServerConfig, default_node_id, parse_kv_cache_dtype,
};
pub use tool_protocol::{ToolProtocol, ToolProtocolError};

/// HTTP wire request/response DTOs for OpenAI-compatible endpoints.
pub mod api {
    pub use crate::types::{
        AudioSpeechRequest, ChatChoice, ChatCompletionRequest, ChatCompletionResponse,
        ChatContinuation, ChatLogprobs, ChatMessage, ChatMessageContent, ChatMessageContentPart,
        ChatMessageToolCall, ChatMessageToolCallFunction, ChatTokenLogprob, ChatTool,
        ChatToolFunction, ChatTopLogprob, CompletionChoice, CompletionLogprobs, CompletionRequest,
        CompletionResponse, EmbeddingData, EmbeddingEncodingFormat, EmbeddingInput,
        EmbeddingRequest, EmbeddingResponse, EmbeddingUsage, EmbeddingVector, ImageUrl, InputAudio,
        JsonSchemaDocument, ResponseFormat, StopInput, ToolChoice, ToolChoiceFunction,
        ToolChoiceMode, ToolChoiceSpecific, TranscriptInputTokenDetails, TranscriptResponse,
        TranscriptTokenUsage, Usage,
    };
}

/// CLI argument parsing and binary entrypoint helpers used by `nxrt-server`
/// and `nxrt-cli`.
pub mod cli_support {
    pub use crate::cli::{ServeArgs, ServeInvocation, run_serve};
    pub use crate::runtime_args::{
        CpuArgs, DeviceChoice, EngineArgs, decode_backend_name, parse_decode_backend, parse_device,
    };
    pub use crate::startup_source::normalize_server_args;
    #[cfg(feature = "native-backend")]
    pub use nxrt_engine::native_decode_device::parse_native_device;
}

/// Request translation helpers converting HTTP DTOs into engine requests.
pub mod request_builder {
    pub use crate::routes::prompt::{MixedPrompt, PromptPart};
    pub use crate::routes::{
        build_generate_request, build_generate_request_with_protocol, build_prompt,
    };
}

/// Declare an HTTP-upgrade protocol separately from ordinary GET contracts.
fn ws<H, T>(handler: H) -> axum::routing::MethodRouter<AppState>
where
    H: axum::handler::Handler<T, AppState>,
    T: 'static,
{
    get(handler)
}

pub fn app(state: AppState) -> Router {
    let mut router = Router::new()
        .route("/health", get(routes::health))
        .route("/v1/health", get(routes::health))
        .route(
            "/tools",
            get(routes::llama::disabled_tool_discovery).fallback(webui::serve),
        )
        .route("/v1/realtime", ws(realtime::websocket::upgrade))
        .route("/v1/responses", post(routes::transports::responses))
        .route("/responses", post(routes::transports::responses))
        .route(
            "/v1/messages",
            post(routes::transports::messages).layer(middleware::map_response(
                routes::transports::anthropic_error_response,
            )),
        )
        .route(
            "/v1/messages/count_tokens",
            post(routes::transports::messages_tokens).layer(middleware::map_response(
                routes::transports::anthropic_error_response,
            )),
        )
        .route(
            "/v1/responses/input_tokens",
            post(routes::transports::responses_tokens),
        )
        .route(
            "/responses/input_tokens",
            post(routes::transports::responses_tokens),
        )
        .route("/v1/stream", get(replay::get).delete(replay::delete))
        .route("/v1/streams/lookup", post(replay::lookup))
        .route(
            "/models",
            get(routes::models)
                .post(routes::model_management::download)
                .delete(routes::model_management::delete),
        )
        .route("/models/sse", get(routes::llama::model_events))
        .route(
            "/audio/transcriptions",
            post(routes::audio_transcriptions)
                .layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route("/audio/speech", post(routes::audio_speech))
        .route(
            "/props",
            get(routes::llama::props).post(routes::llama::post_props),
        )
        .route(
            "/v1/chat/completions/input_tokens",
            post(routes::llama::input_tokens),
        )
        .route(
            "/chat/completions/input_tokens",
            post(routes::llama::input_tokens),
        )
        .route(
            "/v1/chat/completions/control",
            post(completion_control::control),
        )
        // llama.cpp native completion dialect (`/completion`, `/completions`);
        // distinct from the OpenAI `/v1/completions` handler registered below.
        .route("/completion", post(routes::native::completions))
        .route("/completions", post(routes::native::completions))
        .route("/infill", post(routes::native::infill))
        .route("/tts", post(routes::native::tts))
        .route(
            "/reranking",
            post(routes::ranking::rerank).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/rerank",
            post(routes::ranking::rerank).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route("/v1/systemone", post(routes::decision::decide))
        .route("/v1/speculative", get(routes::speculative::get_speculative))
        .route(
            "/v1/rerank",
            post(routes::ranking::rerank).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/v1/reranking",
            post(routes::ranking::rerank).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route("/embedding", post(routes::native::embeddings))
        .route("/embeddings", post(routes::native::embeddings))
        .route(
            "/lora-adapters",
            get(routes::lora::list).post(routes::lora::set),
        )
        .route("/slots", get(routes::slots::list))
        .route("/slots/{id_slot}", post(routes::slots::action))
        .route("/tokenize", post(routes::llama::tokenize))
        .route("/detokenize", post(routes::llama::detokenize))
        .route("/apply-template", post(routes::llama::apply_template))
        // Unversioned alias for OpenAI `/v1/chat/completions` (same handler).
        .route("/chat/completions", post(routes::chat_completions))
        .route("/v1/models", get(routes::models))
        .route("/v1/status", get(routes::status))
        .route("/v1/resources", get(routes::resources))
        .route("/v1/sessions", post(routes::create_session))
        .route("/v1/sessions/{id}/fork", post(routes::fork_session))
        .route("/v1/sessions/{id}", delete(routes::delete_session))
        .route("/v1/completions", post(routes::completions))
        .route("/v1/embeddings", post(routes::embeddings))
        .route(
            "/v1/images/generations",
            post(routes::openai_images).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/v1/infer",
            post(routes::nim_infer).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/v1/videos",
            post(routes::create_video_job).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/v1/videos/sync",
            post(routes::create_video_sync).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route("/v1/videos/{id}", get(routes::get_video_job))
        .route(
            "/v1/videos/{id}/content",
            get(routes::get_video_job_content),
        )
        .route(
            "/v1/actions/generations",
            post(routes::action_generations).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/sdapi/v1/txt2img",
            post(routes::a1111_txt2img).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route(
            "/sdapi/v1/img2img",
            post(routes::a1111_img2img).layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route("/sdapi/v1/sd-models", get(routes::a1111_models))
        .route("/sdapi/v1/samplers", get(routes::a1111_samplers))
        .route("/sdapi/v1/options", get(routes::a1111_options))
        .route(
            "/v1/audio/transcriptions",
            post(routes::audio_transcriptions)
                .layer(DefaultBodyLimit::max(MEDIA_UPLOAD_BODY_LIMIT)),
        )
        .route("/v1/audio/speech", post(routes::audio_speech))
        .route("/v1/chat/completions", post(routes::chat_completions));
    if state.config.enable_debug_endpoints {
        router = router
            .route("/v1/debug/config", get(routes::debug_config))
            .route("/v1/debug/sessions", get(routes::debug_sessions))
            .route("/v1/debug/kv", get(routes::debug_kv))
            .route("/v1/debug/trace", get(routes::debug_trace))
            .route("/v1/debug/profile", get(routes::debug_profile))
            .route(
                "/v1/debug/trace/perfetto",
                get(routes::debug_trace_perfetto),
            );
    }
    // Compatibility model-management routes require an explicit policy opt-in
    // (`enable_model_management_endpoints` or `enable_admin_endpoints`); merely
    // configuring a model manager does not silently expose them.
    if state.config.enable_admin_endpoints || state.config.enable_model_management_endpoints {
        router = router
            .route("/models/load", post(routes::llama::load_model))
            .route("/models/unload", post(routes::llama::unload_model))
            .route(
                "/v1/speculative",
                post(routes::speculative::post_speculative),
            );
    }
    if state.config.enable_admin_endpoints {
        router = router
            .route("/v1/admin/models", get(routes::admin_list_models))
            .route("/v1/admin/models/{id}/load", post(routes::admin_load_model))
            .route(
                "/v1/admin/models/{id}/warm",
                post(routes::admin_warmup_model),
            )
            .route(
                "/v1/admin/models/{id}/pin",
                post(routes::admin_pin_model).delete(routes::admin_unpin_model),
            )
            .route("/v1/admin/models/{id}", delete(routes::admin_unload_model))
            .route("/v1/admin/reload", post(routes::admin_reload_models))
            .route(
                "/v1/admin/resources/vram-limit",
                post(routes::admin_set_vram_limit),
            );
    }
    let router = router.route("/metrics", get(routes::prometheus_metrics));
    let stopping_registry = state.registry.clone();
    let replays = state.replays.clone();
    let api_keys = state.config.api_keys.clone();
    let cors = state.config.cors.clone();
    router
        .fallback(webui::serve)
        .with_state(state)
        .layer(middleware::from_fn_with_state(replays, replay::intercept))
        .layer(middleware::from_fn_with_state(
            stopping_registry,
            shutdown::admission,
        ))
        .layer(middleware::from_fn_with_state(api_keys, auth::enforce))
        .layer(middleware::from_fn_with_state(cors, cors::enforce))
        .layer(middleware::from_fn(trace_request))
}

async fn trace_request(request: Request, next: Next) -> Response {
    let trace_id = metrics::request_started();
    let method = request.method().clone();
    let path = request.uri().path().to_string();
    let started = Instant::now();
    let span = tracing::info_span!(
        "http.request",
        trace_id = format_args!("{trace_id:016x}"),
        method = %method,
        path = %path,
        status = tracing::field::Empty,
        latency_ms = tracing::field::Empty,
    );
    async move {
        let response = next.run(request).await;
        let status = response.status();
        metrics::request_finished(&path, status);
        tracing::Span::current().record("status", status.as_u16());
        tracing::Span::current().record("latency_ms", started.elapsed().as_millis() as u64);
        response
    }
    .instrument(span)
    .await
}

pub async fn serve(addr: SocketAddr, state: AppState) -> anyhow::Result<()> {
    // Authentication is opt-in through ServerConfig.api_keys. The CLI defaults
    // to loopback; operators choose keys or an authenticated reverse proxy.
    let listener = tokio::net::TcpListener::bind(addr).await?;
    shutdown::serve(listener, state, shutdown::signals()).await?;
    Ok(())
}

// Both lifecycle serving and the wildcard-bind regression use this exact
// accepted-connection adapter. The latter leaves its stop future pending.
#[cfg(test)]
pub(crate) async fn serve_listener(
    listener: tokio::net::TcpListener,
    router: Router,
) -> std::io::Result<()> {
    serve_listener_with_shutdown(listener, router, std::future::pending()).await
}
pub(crate) async fn serve_listener_with_shutdown<F>(
    listener: tokio::net::TcpListener,
    router: Router,
    shutdown: F,
) -> std::io::Result<()>
where
    F: std::future::Future<Output = ()> + Send + 'static,
{
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<CorsConnectionInfo>(),
    )
    .with_graceful_shutdown(shutdown)
    .await
}

#[cfg(all(test, feature = "native-backend"))]
#[path = "../../../tests/fixtures/build_preset_native_decoder.rs"]
pub(crate) mod preset_native_decoder;

#[cfg(test)]
mod tests;

pub use startup_source_arg::StartupSourceArgs;
