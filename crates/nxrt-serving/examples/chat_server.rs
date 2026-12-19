//! A local text service using the same owners and admission path as nxrt-server.
//! cargo run -p nxrt-serving --example chat_server -- tests/fixtures/tiny-llm
use anyhow::{Context, Result};
use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::post,
};
use nxrt_serving::{
    ChatMessage, Runtime,
    driver::{DriverFailure, DriverFailureKind, GenerateSubmitError},
    prompt::InputError,
};
use std::sync::Arc;

fn status(error: anyhow::Error) -> StatusCode {
    if let Some(InputError::Invalid(_)) = error.downcast_ref() {
        return StatusCode::BAD_REQUEST;
    }
    if matches!(error.downcast_ref(), Some(GenerateSubmitError::Overloaded))
        || matches!(error.downcast_ref(), Some(InputError::TooManyRequests(_)))
    {
        return StatusCode::TOO_MANY_REQUESTS;
    }
    let failure = match error.downcast_ref::<GenerateSubmitError>() {
        Some(GenerateSubmitError::Failed(failure)) => Some(failure),
        Some(GenerateSubmitError::DriverStopped) => return StatusCode::SERVICE_UNAVAILABLE,
        _ => error.downcast_ref::<DriverFailure>(),
    };
    if let Some(failure) = failure {
        match &failure.kind {
            DriverFailureKind::InvalidRequest => return StatusCode::BAD_REQUEST,
            DriverFailureKind::MemoryOverload | DriverFailureKind::WorkerUnavailable => {
                return StatusCode::SERVICE_UNAVAILABLE;
            }
            _ => {}
        }
    }
    eprintln!("generation failed: {error:#}");
    StatusCode::INTERNAL_SERVER_ERROR
}

async fn chat(State(runtime): State<Arc<Runtime>>, prompt: String) -> Result<Body, StatusCode> {
    let stream = runtime
        .chat(vec![ChatMessage::user(prompt)])
        .max_tokens(4)
        .stream()
        .await
        .map_err(status)?;
    // Only expose assistant content. Dropping this HTTP body cancels generation.
    Ok(Body::from_stream(futures_util::stream::try_unfold(
        stream,
        |mut stream| async move {
            while let Some(delta) = stream.next().await {
                let text = delta?.content;
                if !text.is_empty() {
                    return Ok::<_, anyhow::Error>(Some((text, stream)));
                }
            }
            Ok(None)
        },
    )))
}

#[tokio::main]
async fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("pass a text model directory")?;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
    let runtime = Arc::new(
        Runtime::builder()
            .model(path)
            .parallel(1)
            .max_batch(2)
            .build()
            .await?,
    );
    let app = Router::new()
        .route("/chat", post(chat))
        .layer(DefaultBodyLimit::max(16 * 1024))
        .with_state(runtime.clone());
    eprintln!("POST plain text to http://127.0.0.1:8080/chat");
    let served = axum::serve(listener, app)
        .with_graceful_shutdown(async {
            if let Err(error) = tokio::signal::ctrl_c().await {
                eprintln!("shutdown signal failed: {error}");
            }
        })
        .await;
    runtime.shutdown().await?;
    Ok(served?)
}
