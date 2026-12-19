//! Minimal local HTTP adapter for stateless, buffered text requests.
//! cargo run -p nxrt --example serving -- tests/fixtures/tiny-llm
//! curl --data-binary 'tok1 tok2' http://127.0.0.1:8080/generate
use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result};
use axum::{
    Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::post,
};
use nxrt::serving::{
    BatchReceiver, ContinuousBatchAdmission, ContinuousBatchEvent, ContinuousBatchHandle,
    ContinuousBatchManager, GenerationControl, ServingRequest,
};
use nxrt::{Engine, EngineConfig, GenerateRequest, GenerateResult};
use tokio::sync::mpsc;

type Reply = mpsc::Sender<Result<GenerateResult>>;
type Job = (GenerateRequest, Reply);

async fn generate(
    State(queue): State<mpsc::Sender<Job>>,
    prompt: String,
) -> Result<String, (StatusCode, String)> {
    let mut request = GenerateRequest::new(prompt);
    request.options.max_new_tokens = 4;
    let (send, mut recv) = mpsc::channel(1);
    queue.try_send((request, send)).map_err(|err| match err {
        mpsc::error::TrySendError::Full(_) => (
            StatusCode::TOO_MANY_REQUESTS,
            "queue full, retry later".into(),
        ),
        mpsc::error::TrySendError::Closed(_) => {
            (StatusCode::SERVICE_UNAVAILABLE, "engine stopped".into())
        }
    })?;
    match recv.recv().await {
        Some(Ok(result)) => Ok(result.text.to_string()),
        Some(Err(error)) => Err((StatusCode::INTERNAL_SERVER_ERROR, format!("{error:#}"))),
        None => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "engine worker exited".into(),
        )),
    }
}

#[derive(Default)]
struct Replies(HashMap<ContinuousBatchHandle, Reply>);

impl Replies {
    fn submit(&mut self, batch: &mut ContinuousBatchManager<'_>, (request, reply): Job) {
        if reply.is_closed() {
            return;
        }
        match batch.submit(request) {
            Ok(handle) => {
                self.0.insert(handle, reply);
            }
            Err(error) => {
                let _ = reply.try_send(Err(error));
            }
        }
    }

    fn finish(&mut self, handle: ContinuousBatchHandle, result: Result<GenerateResult>) {
        if let Some(reply) = self.0.remove(&handle) {
            let _ = reply.try_send(result);
        }
    }
}

impl BatchReceiver for Replies {
    fn admission(&mut self, admission: ContinuousBatchAdmission) {
        if let ContinuousBatchAdmission::Rejected { handle, error } = admission {
            self.finish(handle, Err(error));
        }
    }
    fn event(&mut self, event: ContinuousBatchEvent) {
        match event {
            ContinuousBatchEvent::Token { .. } => {} // buffered HTTP response
            ContinuousBatchEvent::Finished { handle, result } => self.finish(handle, Ok(result)),
            ContinuousBatchEvent::Aborted { handle, error, .. } => {
                self.finish(handle, Err(anyhow::Error::msg(error)))
            }
        }
    }
}

fn run(engine: &mut Engine, mut queue: mpsc::Receiver<Job>, width: usize) -> Result<()> {
    while let Some((request, reply)) = queue.blocking_recv() {
        if reply.is_closed() {
            continue;
        }
        // No artificial delay on a solo request. Use the ordinary decoder.
        if width == 1 || queue.is_empty() {
            let mut turn = ServingRequest::from(request);
            let client = reply.clone();
            turn.control = GenerationControl::from_cancellation_probe(move || client.is_closed());
            let result = engine.serve(turn, Default::default());
            let _ = reply.try_send(result);
            continue;
        }
        let mut batch = engine.continuous_batch_manager(width)?;
        let mut replies = Replies::default();
        replies.submit(&mut batch, (request, reply));
        loop {
            // Limit work per iteration even under sustained invalid arrivals.
            for _ in replies.0.len()..width {
                let Ok(job) = queue.try_recv() else { break };
                replies.submit(&mut batch, job);
            }
            let disconnected: Vec<_> = replies
                .0
                .iter()
                .filter_map(|(&h, r)| r.is_closed().then_some(h))
                .collect();
            for handle in disconnected {
                batch.cancel(handle)?;
                replies.0.remove(&handle);
            }
            batch.drive_step(&mut replies)?;
            if batch.is_idle() {
                break;
            }
        }
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = std::env::args_os()
        .nth(1)
        .context("pass a text model directory")?;
    let (queue, rx) = mpsc::channel::<Job>(32);
    let (ready, started) = tokio::sync::oneshot::channel();
    let owner = tokio::task::spawn_blocking(move || {
        let mut engine = Engine::from_dir(
            Path::new(&model),
            EngineConfig {
                native_decode_batch: Some(4),
                ..Default::default()
            },
        )?;
        let width = engine.batching_capability().effective_max_batch(4);
        if width > 1 {
            engine.continuous_batch_manager(width)?;
        }
        if ready.send(()).is_err() {
            return Ok(());
        }
        run(&mut engine, rx, width)
    });
    if started.await.is_err() {
        return owner.await?;
    }
    let app = Router::new()
        .route("/generate", post(generate))
        .layer(DefaultBodyLimit::max(16 * 1024))
        .with_state(queue);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
    eprintln!("POST text to http://127.0.0.1:8080/generate");
    tokio::select! {
        result=owner => result??,
        result=axum::serve(listener,app).into_future() => result?,
    }
    Ok(())
}
