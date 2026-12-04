//! Cooperative stop barrier, shared by actual signal serving and lifecycle tests.
use axum::{
    body::Body,
    extract::{Request, State},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures_util::StreamExt;

#[derive(Debug, thiserror::Error)]
#[error("server is stopping; no new work is admitted; reconnect after the server restarts")]
pub(crate) struct ServerStopping;

pub(crate) async fn admission(
    State(registry): State<crate::registry::ModelRegistry>,
    request: Request,
    next: Next,
) -> Response {
    let stopping = registry.stop_receiver();
    if *stopping.borrow() {
        return crate::routes::ApiError::unavailable(ServerStopping.to_string()).into_response();
    }
    // Cancel slow/incomplete request-body reads without dropping a model-load
    // future: admitted handlers still await their real blocking owner teardown.
    let (parts, body) = request.into_parts();
    let request = Request::from_parts(parts, cancel_body(body, stopping.clone()));
    let response = next.run(request).await;
    if *stopping.borrow() && !response.status().is_success() {
        return crate::routes::ApiError::unavailable(ServerStopping.to_string()).into_response();
    }
    if !response
        .headers()
        .get(axum::http::header::CONTENT_TYPE)
        .and_then(|header| header.to_str().ok())
        .is_some_and(|value| value.starts_with("text/event-stream"))
    {
        return response;
    }
    let (parts, body) = response.into_parts();
    Response::from_parts(parts, cancel_body(body, stopping))
}
fn cancel_body(body: Body, stopping: tokio::sync::watch::Receiver<bool>) -> Body {
    Body::from_stream(futures_util::stream::unfold(
        (body.into_data_stream(), stopping),
        |(mut input, mut stopping)| async move {
            if *stopping.borrow() {
                return None;
            }
            tokio::select! { biased;
                _ = stopping.changed() => None,
                bytes = input.next() => bytes.map(|bytes|(bytes,(input,stopping))),
            }
        },
    ))
}

pub(crate) async fn signals() -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut interrupt = signal(SignalKind::interrupt())?;
        let mut terminate = signal(SignalKind::terminate())?;
        tokio::select! { _ = interrupt.recv() => {}, _ = terminate.recv() => {} }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await
    }
}

pub(crate) async fn serve<F>(
    listener: tokio::net::TcpListener,
    state: crate::AppState,
    signal: F,
) -> anyhow::Result<()>
where
    F: std::future::Future<Output = std::io::Result<()>> + Send + 'static,
{
    let registry = state.registry.clone();
    let load_registry = registry.clone();
    let replays = state.replays.clone();
    let manager = state.model_manager.clone();
    let (stopped_tx, stopped_rx) = tokio::sync::oneshot::channel();
    let router = crate::app(state);
    let serving = crate::serve_listener_with_shutdown(listener, router, async move {
        let signal_result = signal.await;
        let drivers = registry.begin_shutdown();
        replays.shutdown();
        let transfer_stop = manager
            .as_ref()
            .map(|manager| manager.request_shutdown())
            .transpose();
        let _ = stopped_tx.send((signal_result, drivers, transfer_stop, manager));
    })
    .await;
    // Axum has now drained admitted HTTP waiters. Their blocking constructors
    // were cancelled through the original ticket and awaited by their handlers.
    let (signal_result, drivers, transfer_stop, manager) = stopped_rx.await.map_err(|_| {
        anyhow::anyhow!("HTTP listener ended before its shutdown coordinator resolved")
    })?;
    let load_done = load_registry.finish_shutdown_loads().await;
    let retired_done = load_registry.finish_shutdown_retired().await;
    let transfer_done = match manager {
        Some(manager) => manager.finish_shutdown().await,
        None => Ok(()),
    };
    // All pools were withdrawn together before any join. No async executor
    // thread blocks while thread-affine model owners are destroyed.
    let joined = match drivers {
        Ok(drivers) => tokio::task::spawn_blocking(move || {
            for driver in drivers {
                driver.engine.join_shutdown();
            }
        })
        .await
        .map_err(anyhow::Error::from),
        Err(error) => Err(error),
    };
    joined?;
    retired_done?;
    load_done?;
    transfer_stop?;
    transfer_done?;
    signal_result?;
    serving?;
    tracing::info!(
        "server shutdown complete: HTTP drained, model transfers settled, engine owners exited"
    );
    Ok(())
}

#[cfg(all(test, feature = "native-backend"))]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    #[tokio::test]
    async fn pending_http_body_gets_503_and_retired_native_worker_is_joined_before_serve_returns() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let state = crate::AppState::load_with_config(
            &root,
            Some("shutdown-native".into()),
            crate::ServerConfig {
                parallel: crate::ParallelWorkerCount::ONE,
                engine_config: onnx_genai_engine::EngineConfig {
                    decode_backend: onnx_genai_engine::EngineDecodeBackend::Native,
                    native_device: Some(onnx_genai_engine::NativeDecodeDevice::Cpu),
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        let retained = state.registry.resolve("shutdown-native").unwrap().unwrap();
        let worker = retained.engine.workers.primary().clone();
        state.registry.unload("shutdown-native").unwrap();
        assert!(
            worker.is_running(),
            "ordinary unload preserves a live owner"
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel();
        let serving = tokio::spawn(serve(listener, state.clone(), async {
            stopped.await.unwrap();
            Ok(())
        }));
        let mut client = tokio::net::TcpStream::connect(address).await.unwrap();
        client.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nContent-Length: 100000\r\n\r\n{{").as_bytes()).await.unwrap();
        // A partial request is still a live HTTP waiter, not a closed socket.
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(30), client.read_u8())
                .await
                .is_err()
        );
        stop.send(()).unwrap();
        let mut bytes = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            client.read_to_end(&mut bytes),
        )
        .await
        .unwrap()
        .unwrap();
        let response = String::from_utf8(bytes).unwrap();
        assert!(
            response.starts_with("HTTP/1.1 503"),
            "pending HTTP did not resolve a typed stop response: {response}"
        );
        assert!(response.contains("server is stopping"), "{response}");
        tokio::time::timeout(std::time::Duration::from_secs(5), serving)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            worker.is_joined(),
            "serve returned before the actual retired Native worker joined"
        );
        assert!(!worker.is_running());
        assert!(state.registry.is_stopping());
        assert!(
            state
                .registry
                .load("shutdown-native")
                .await
                .err()
                .unwrap()
                .is::<ServerStopping>()
        );
    }
}
