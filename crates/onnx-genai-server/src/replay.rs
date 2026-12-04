//! Bounded, byte-exact replay for any opted-in SSE inference response.
//!
//! A conversation identifies one producer. HTTP readers do not own or cancel
//! that producer; replacement, explicit DELETE and failed admission do.
use crate::routes::{ApiError, ApiJson};
use axum::{
    Json,
    body::{Body, Bytes},
    extract::{Query, Request, State},
    http::{HeaderMap, Method, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    collections::{BTreeMap, VecDeque},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

const MAX_ID_BYTES: usize = 1024;
const READERS_PER_CONVERSATION: usize = 8;

pub(crate) fn reader_capacity(max_streams: usize) -> Option<usize> {
    max_streams
        .checked_mul(READERS_PER_CONVERSATION)
        .filter(|&capacity| capacity <= Semaphore::MAX_PERMITS)
}
const REPLAY_TTL: Duration = Duration::from_secs(300);
const READ_CHUNK: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct ByteOffset(usize);

struct Buffer {
    bytes: VecDeque<u8>,
    begin: ByteOffset,
    end: ByteOffset,
    completed: Option<(Instant, u64)>,
}
struct Replay {
    buffer: Mutex<Buffer>,
    changed: watch::Sender<()>,
    cancelled: watch::Sender<bool>,
    started_at: u64,
    capacity: usize,
    readers: Arc<Semaphore>,
    shared_readers: Arc<Semaphore>,
}
impl Replay {
    fn new(capacity: usize, shared_readers: Arc<Semaphore>) -> Self {
        Self {
            buffer: Mutex::new(Buffer {
                bytes: VecDeque::new(),
                begin: ByteOffset(0),
                end: ByteOffset(0),
                completed: None,
            }),
            changed: watch::channel(()).0,
            cancelled: watch::channel(false).0,
            started_at: unix_seconds(),
            capacity,
            readers: Arc::new(Semaphore::new(READERS_PER_CONVERSATION)),
            shared_readers,
        }
    }
    fn admit_reader(&self) -> Result<ReaderAdmission, ApiError> {
        let conversation = self.readers.clone().try_acquire_owned().map_err(|_| ApiError::too_many_requests("conversation already has eight replay readers; drain or close another connection before reconnecting"))?;
        let global = self.shared_readers.clone().try_acquire_owned().map_err(|_| ApiError::too_many_requests("server replay reader capacity (eight times max_replay_streams) is occupied, including retained readers of evicted conversations; drain or close an existing connection, or increase max_replay_streams"))?;
        Ok(ReaderAdmission {
            _permits: Arc::new(ReaderPermits {
                _conversation: conversation,
                _global: global,
            }),
        })
    }
    fn append(&self, bytes: &[u8]) -> Result<(), String> {
        let mut buffer = self
            .buffer
            .lock()
            .map_err(|_| "stream replay buffer lock is poisoned".to_string())?;
        let end = buffer
            .end
            .0
            .checked_add(bytes.len())
            .ok_or("stream replay byte offset overflow; start a new conversation")?;
        let keep = bytes.len().min(self.capacity);
        let old_keep = self.capacity.saturating_sub(keep);
        let discard = buffer.bytes.len().saturating_sub(old_keep);
        buffer.bytes.drain(..discard);
        buffer.bytes.extend(&bytes[bytes.len() - keep..]);
        buffer.end = ByteOffset(end);
        buffer.begin = ByteOffset(end - buffer.bytes.len());
        drop(buffer);
        self.changed.send_replace(());
        Ok(())
    }
    fn finish(&self) {
        if let Ok(mut buffer) = self.buffer.lock() {
            buffer
                .completed
                .get_or_insert_with(|| (Instant::now(), unix_seconds()));
        }
        self.changed.send_replace(());
    }
    fn cancel(&self) {
        self.cancelled.send_replace(true);
        if let Ok(mut buffer) = self.buffer.lock() {
            // Release retained payload promptly even when old HTTP readers exist.
            buffer.bytes = VecDeque::new();
            buffer.begin = buffer.end;
        }
        self.finish();
    }
    fn expired(&self) -> bool {
        self.buffer
            .lock()
            .map(|b| {
                b.completed
                    .is_some_and(|(at, _)| at.elapsed() >= REPLAY_TTL)
            })
            .unwrap_or(true)
    }
}

#[derive(Clone)]
pub(crate) struct ReplayRegistry {
    entries: Arc<Mutex<BTreeMap<String, Arc<Replay>>>>,
    max_streams: usize,
    buffer_bytes: usize,
    reaper_started: Arc<AtomicBool>,
    stopping: Arc<AtomicBool>,
    shared_readers: Arc<Semaphore>,
}
impl ReplayRegistry {
    pub(crate) fn new(max_streams: usize, buffer_bytes: usize) -> anyhow::Result<Self> {
        let capacity = reader_capacity(max_streams).ok_or_else(|| anyhow::anyhow!("max_replay_streams={max_streams} exceeds replay reader semaphore capacity; reduce max_replay_streams"))?;
        Ok(Self {
            entries: Arc::new(Mutex::new(BTreeMap::new())),
            max_streams,
            buffer_bytes,
            reaper_started: Arc::new(AtomicBool::new(false)),
            stopping: Arc::new(AtomicBool::new(false)),
            shared_readers: Arc::new(Semaphore::new(capacity)),
        })
    }
    fn begin(&self, id: &str) -> Result<(Arc<Replay>, ReaderAdmission), ApiError> {
        if self.stopping.load(Ordering::Acquire) {
            return Err(ApiError::unavailable(
                crate::shutdown::ServerStopping.to_string(),
            ));
        }
        validate_id(id)?;
        // Both permits belong to the fresh entry before it becomes visible.
        // A failed reservation must not evict history or cancel an old producer.
        let replay = Arc::new(Replay::new(self.buffer_bytes, self.shared_readers.clone()));
        let reader_admission = replay.admit_reader()?;
        self.start_reaper();
        let mut entries = self.entries.lock().map_err(|_| replay_lock_error())?;
        if self.stopping.load(Ordering::Acquire) {
            return Err(ApiError::unavailable(
                crate::shutdown::ServerStopping.to_string(),
            ));
        }
        entries.retain(|_, entry| !entry.expired());
        if !entries.contains_key(id) && entries.len() >= self.max_streams {
            let oldest = entries
                .iter()
                .filter_map(|(id, entry)| {
                    entry
                        .buffer
                        .lock()
                        .ok()?
                        .completed
                        .map(|(at, _)| (id.clone(), at))
                })
                .min_by_key(|(_, at)| *at)
                .map(|(id, _)| id);
            if let Some(id) = oldest {
                entries.remove(&id);
            } else {
                return Err(ApiError::too_many_requests(format!(
                    "replay stream capacity {} is occupied by active generations; stop an active conversation or retry without X-Conversation-Id",
                    self.max_streams
                )));
            }
        }
        if let Some(previous) = entries.insert(id.to_string(), replay.clone()) {
            previous.cancel();
        }
        Ok((replay, reader_admission))
    }
    #[cfg(test)]
    fn begin_without_reader(&self, id: &str) -> Result<Arc<Replay>, ApiError> {
        self.begin(id).map(|(replay, _unused_reader)| replay)
    }
    pub(crate) fn shutdown(&self) {
        let entries = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.stopping.store(true, Ordering::Release);
            std::mem::take(&mut *entries)
        };
        self.shared_readers.close();
        for entry in entries.into_values() {
            entry.cancel();
        }
    }
    fn start_reaper(&self) {
        if self.reaper_started.swap(true, Ordering::AcqRel) {
            return;
        }
        let entries = Arc::downgrade(&self.entries);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(REPLAY_TTL / 2).await;
                let Some(entries) = entries.upgrade() else {
                    return;
                };
                if let Ok(mut entries) = entries.lock() {
                    entries.retain(|_, entry| !entry.expired());
                }
            }
        });
    }
    fn get(&self, id: &str) -> Result<Arc<Replay>, ApiError> {
        validate_id(id)?;
        let mut entries = self.entries.lock().map_err(|_| replay_lock_error())?;
        entries.retain(|_, entry| !entry.expired());
        entries.get(id).cloned().ok_or_else(|| {
            ApiError::not_found(
                "stream not found or expired; start a new generation with X-Conversation-Id",
            )
        })
    }
    fn discard(&self, id: &str, replay: &Arc<Replay>) {
        if let Ok(mut entries) = self.entries.lock()
            && entries
                .get(id)
                .is_some_and(|entry| Arc::ptr_eq(entry, replay))
        {
            entries.remove(id);
        }
        replay.cancel();
    }
}

struct Admission {
    registry: ReplayRegistry,
    id: String,
    replay: Option<Arc<Replay>>,
}
impl Drop for Admission {
    fn drop(&mut self) {
        if let Some(replay) = self.replay.take() {
            self.registry.discard(&self.id, &replay);
        }
    }
}
struct Producer(Arc<Replay>);
impl Drop for Producer {
    fn drop(&mut self) {
        self.0.finish();
    }
}

pub(crate) async fn intercept(
    State(registry): State<ReplayRegistry>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() != Method::POST || !request.headers().contains_key("x-conversation-id") {
        return next.run(request).await;
    }
    let id = match conversation_header(request.headers()) {
        Ok(id) => id,
        Err(error) => return error.into_response(),
    };
    let (replay, reader_admission) = match registry.begin(&id) {
        Ok(admitted) => admitted,
        Err(error) => return error.into_response(),
    };
    let mut admission = Admission {
        registry,
        id,
        replay: Some(replay.clone()),
    };
    let response = next.run(request).await;
    let is_sse = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    if !response.status().is_success() || !is_sse {
        return response;
    }
    if *replay.cancelled.borrow() {
        return ApiError::conflict("conversation was stopped before generation admission completed; submit a new turn to restart").into_response();
    }
    let (parts, body) = response.into_parts();
    let reader = match reader_body_admitted(replay.clone(), ByteOffset(0), reader_admission) {
        Ok(body) => body,
        Err(error) => return error.into_response(),
    };
    let _ = admission.replay.take();
    tokio::spawn(async move {
        let producer = Producer(replay);
        let mut cancelled = producer.0.cancelled.subscribe();
        let mut source = body.into_data_stream();
        loop {
            if *cancelled.borrow() {
                break;
            }
            let next = tokio::select! {
                _ = cancelled.changed() => break,
                next = source.next() => next,
            };
            match next {
                Some(Ok(bytes)) => {
                    if let Err(error) = producer.0.append(&bytes) {
                        tracing::error!(%error, "stream replay append failed");
                        break;
                    }
                }
                Some(Err(error)) => {
                    tracing::warn!(%error, "replay source response failed");
                    break;
                }
                None => break,
            }
        }
        // Dropping the source body closes the original route's receiver, which
        // cancels its driver. Dropping Producer finalizes all remaining readers.
    });
    Response::from_parts(parts, reader)
}

#[derive(Clone)]
struct ReaderAdmission {
    _permits: Arc<ReaderPermits>,
}
struct ReaderPermits {
    _conversation: OwnedSemaphorePermit,
    _global: OwnedSemaphorePermit,
}

struct ReaderFrame {
    bytes: Vec<u8>,
    _admission: ReaderAdmission,
}
impl AsRef<[u8]> for ReaderFrame {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

/// A queued final frame still belongs to its HTTP reader after the copying
/// task exits. Keep both permits until the body is drained or disconnected.
struct ReaderStream {
    receiver: ReceiverStream<Result<Bytes, std::io::Error>>,
    admission: Option<ReaderAdmission>,
}
impl tokio_stream::Stream for ReaderStream {
    type Item = Result<Bytes, std::io::Error>;
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let next = tokio_stream::Stream::poll_next(Pin::new(&mut this.receiver), cx);
        if matches!(next, Poll::Ready(None)) {
            this.admission.take();
        }
        next
    }
}

fn reader_body(replay: Arc<Replay>, offset: ByteOffset) -> Result<Body, ApiError> {
    let admission = replay.admit_reader()?;
    reader_body_admitted(replay, offset, admission)
}

fn reader_body_admitted(
    replay: Arc<Replay>,
    mut offset: ByteOffset,
    admission: ReaderAdmission,
) -> Result<Body, ApiError> {
    {
        let buffer = replay.buffer.lock().map_err(|_| replay_lock_error())?;
        if offset < buffer.begin {
            return Err(offset_lost(buffer.begin));
        }
    }
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(1);
    let worker_admission = admission.clone();
    tokio::spawn(async move {
        // A disconnected response does not release its retained source while
        // this task is still waiting to observe the closed channel.
        let admission = worker_admission;
        let mut changed = replay.changed.subscribe();
        loop {
            let next = {
                match replay.buffer.lock() {
                    Err(_) => Err(std::io::Error::other(
                        "stream replay buffer lock is poisoned",
                    )),
                    Ok(buffer) => {
                        if *replay.cancelled.borrow() {
                            return;
                        }
                        if offset < buffer.begin {
                            Err(std::io::Error::other(
                                "stream offset lost while reading; reconnect from a retained offset or restart the generation",
                            ))
                        } else if offset < buffer.end {
                            let start = offset.0 - buffer.begin.0;
                            let bytes: Vec<_> = buffer
                                .bytes
                                .iter()
                                .skip(start)
                                .take(READ_CHUNK)
                                .copied()
                                .collect();
                            offset.0 += bytes.len();
                            Ok(Some(Bytes::from_owner(ReaderFrame {
                                bytes,
                                _admission: admission.clone(),
                            })))
                        } else if buffer.completed.is_some() {
                            return;
                        } else {
                            Ok(None)
                        }
                    }
                }
            };
            match next {
                Ok(Some(bytes)) => {
                    if tx.send(Ok(bytes)).await.is_err() {
                        return;
                    }
                }
                Err(error) => {
                    let _ = tx.send(Err(error)).await;
                    return;
                }
                Ok(None) => {
                    tokio::select! { _ = tx.closed() => return, result = changed.changed() => { if result.is_err() { return; } } }
                }
            }
        }
    });
    Ok(Body::from_stream(ReaderStream {
        receiver: ReceiverStream::new(rx),
        admission: Some(admission),
    }))
}

#[derive(Deserialize)]
pub(crate) struct ReplayQuery {
    conv_id: String,
    #[serde(default, rename = "from")]
    offset: usize,
}
fn query(
    query: Result<Query<ReplayQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<ReplayQuery, ApiError> {
    let Query(query) = query.map_err(|error| ApiError::invalid_request(format!(
        "invalid stream query: {error}; use conv_id=<conversation-id>&from=<non-negative byte offset>")))?;
    validate_id(&query.conv_id)?;
    Ok(query)
}
pub(crate) async fn get(
    State(state): State<crate::AppState>,
    query_input: Result<Query<ReplayQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Response, ApiError> {
    let query = query(query_input)?;
    let replay = state.replays.get(&query.conv_id)?;
    let body = reader_body(replay, ByteOffset(query.offset))?;
    Ok((
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        body,
    )
        .into_response())
}
pub(crate) async fn delete(
    State(state): State<crate::AppState>,
    query_input: Result<Query<ReplayQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<StatusCode, ApiError> {
    let query = query(query_input)?;
    let replay = state
        .replays
        .entries
        .lock()
        .map_err(|_| replay_lock_error())?
        .remove(&query.conv_id);
    if let Some(replay) = replay {
        replay.cancel();
    }
    Ok(StatusCode::NO_CONTENT)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LookupRequest {
    conversation_ids: Vec<String>,
}
pub(crate) async fn lookup(
    State(state): State<crate::AppState>,
    ApiJson(request): ApiJson<LookupRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    if request.conversation_ids.len() > 1024 {
        return Err(ApiError::invalid_request(
            "conversation_ids accepts at most 1024 identifiers per lookup; split the request",
        ));
    }
    for id in &request.conversation_ids {
        validate_id(id)?;
    }
    let mut entries = state
        .replays
        .entries
        .lock()
        .map_err(|_| replay_lock_error())?;
    entries.retain(|_, replay| !replay.expired());
    let mut result = Vec::new();
    for (id, replay) in entries.iter() {
        if !request.conversation_ids.iter().any(|requested| {
            id == requested
                || id
                    .strip_prefix(requested)
                    .is_some_and(|tail| tail.starts_with("::"))
        }) {
            continue;
        }
        let buffer = replay.buffer.lock().map_err(|_| replay_lock_error())?;
        result.push(json!({"conversation_id": id, "is_done": buffer.completed.is_some(), "total_bytes": buffer.end.0,
            "started_at": replay.started_at, "completed_at": buffer.completed.map_or(0, |(_, at)| at)}));
    }
    Ok(Json(json!(result)))
}
fn validate_id(id: &str) -> Result<(), ApiError> {
    if id.is_empty() || id.len() > MAX_ID_BYTES || id.chars().any(char::is_control) {
        return Err(ApiError::invalid_request(format!(
            "conversation id must contain 1..={MAX_ID_BYTES} bytes without control characters; supply X-Conversation-Id or conv_id"
        )));
    }
    Ok(())
}
fn conversation_header(headers: &HeaderMap) -> Result<String, ApiError> {
    let id = headers
        .get("x-conversation-id")
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| {
            ApiError::invalid_request("X-Conversation-Id must be a valid text header")
        })?;
    validate_id(id)?;
    Ok(id.to_string())
}
fn replay_lock_error() -> ApiError {
    ApiError::internal(
        "stream replay registry lock is poisoned; restart the server and retry the conversation",
    )
}
fn offset_lost(begin: ByteOffset) -> ApiError {
    ApiError::invalid_request(format!(
        "stream offset lost; retained bytes begin at {}; restart the generation or resume from a retained offset",
        begin.0
    ))
}
fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, body::to_bytes, routing::post};
    use std::convert::Infallible;
    use tokio::time::timeout;
    use tower::ServiceExt;

    #[tokio::test]
    async fn idle_ping_comments_preserve_exact_replay_offsets() {
        use axum::response::sse::Event;
        let registry = ReplayRegistry::new(2, 4096).unwrap();
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(2);
        let source = Arc::new(Mutex::new(Some(rx)));
        let router = Router::new()
            .route(
                "/produce",
                post(move || {
                    let source = source.clone();
                    async move {
                        let receiver = source.lock().unwrap().take().unwrap();
                        "1".parse::<crate::SsePingInterval>()
                            .unwrap()
                            .response(ReceiverStream::new(receiver))
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                registry.clone(),
                intercept,
            ));
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/produce")
                    .header("x-conversation-id", "ping-replay")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body().into_data_stream();
        let first = timeout(Duration::from_secs(5), body.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(first.starts_with(b":"));
        tx.send(Ok(Event::default().data("你好"))).await.unwrap();
        drop(tx);
        let mut actual = first.to_vec();
        while let Some(bytes) = timeout(Duration::from_secs(5), body.next()).await.unwrap() {
            actual.extend_from_slice(&bytes.unwrap());
        }
        assert!(std::str::from_utf8(&actual).unwrap().contains("你好"));
        let replay = registry.get("ping-replay").unwrap();
        for offset in [0, 1, actual.len() - 1] {
            let bytes = to_bytes(
                reader_body(replay.clone(), ByteOffset(offset)).unwrap(),
                usize::MAX,
            )
            .await
            .unwrap();
            assert_eq!(bytes.as_ref(), &actual[offset..]);
        }
    }

    #[tokio::test]
    async fn completed_copy_tasks_do_not_refund_unread_http_bodies() {
        let shared = Arc::new(Semaphore::new(8));
        let replay = Arc::new(Replay::new(4096, shared.clone()));
        replay.append(b"data: retained\n\n").unwrap();
        replay.finish();
        let mut bodies = Vec::new();
        for _ in 0..8 {
            bodies.push(reader_body(replay.clone(), ByteOffset(0)).unwrap());
        }
        timeout(Duration::from_secs(1), async {
            while Arc::strong_count(&replay) != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(shared.available_permits(), 0);
        assert_eq!(replay.readers.available_permits(), 0);
        assert_eq!(
            reader_body(replay.clone(), ByteOffset(0))
                .err()
                .unwrap()
                .status,
            StatusCode::TOO_MANY_REQUESTS
        );
        let mut stream = bodies.pop().unwrap().into_data_stream();
        let drained = stream.next().await.unwrap().unwrap();
        assert!(stream.next().await.is_none());
        drop(stream);
        assert_eq!(drained.as_ref(), b"data: retained\n\n");
        // The returned zero-copy frame still owns the admission until its last
        // Bytes clone is released, even though the HTTP body has reached EOF.
        assert_eq!(shared.available_permits(), 0);
        let clone = drained.clone();
        drop(drained);
        assert_eq!(shared.available_permits(), 0);
        drop(clone);
        assert_eq!(shared.available_permits(), 1);
        drop(bodies);
        assert_eq!(shared.available_permits(), 8);
        assert_eq!(replay.readers.available_permits(), 8);
    }

    #[tokio::test]
    async fn evicted_reader_owners_bound_global_retention_and_refuse_before_route_work() {
        use std::sync::atomic::AtomicUsize;
        let registry = ReplayRegistry::new(1, READ_CHUNK * 3).unwrap();
        let mut bodies = Vec::new();
        let mut retired = Vec::new();
        for index in 0..8 {
            let replay = registry
                .begin_without_reader(&format!("old-{index}"))
                .unwrap();
            replay.append(&vec![b'x'; READ_CHUNK * 3]).unwrap();
            replay.finish();
            retired.push(Arc::downgrade(&replay));
            bodies.push(reader_body(replay, ByteOffset(0)).unwrap());
        }
        assert_eq!(registry.entries.lock().unwrap().len(), 1);
        assert_eq!(registry.shared_readers.available_permits(), 0);
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let router = Router::new()
            .route(
                "/produce",
                post(move || {
                    let calls = called.clone();
                    async move {
                        calls.fetch_add(1, Ordering::Relaxed);
                        (
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            "data: retry\n\n",
                        )
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                registry.clone(),
                intercept,
            ));
        let request = || {
            Request::builder()
                .method("POST")
                .uri("/produce")
                .header("x-conversation-id", "retry")
                .body(Body::empty())
                .unwrap()
        };
        let original_history = registry.get("old-7").unwrap();
        let refused = router.clone().oneshot(request()).await.unwrap();
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let message = to_bytes(refused.into_body(), 4096).await.unwrap();
        assert!(
            std::str::from_utf8(&message)
                .unwrap()
                .contains("max_replay_streams")
        );
        assert!(registry.get("retry").is_err());
        assert!(
            Arc::ptr_eq(&registry.get("old-7").unwrap(), &original_history),
            "429 must not evict the existing completed history"
        );
        assert_eq!(
            original_history.buffer.lock().unwrap().end,
            ByteOffset(READ_CHUNK * 3)
        );
        drop(original_history);
        // Drop an evicted slow reader. Its task must observe the disconnect
        // before its budget is reusable; dropping only the registry was not enough.
        drop(bodies.remove(0));
        timeout(Duration::from_secs(1), async {
            while retired[0].upgrade().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(registry.shared_readers.available_permits(), 1);
        let healthy = router.oneshot(request()).await.unwrap();
        assert_eq!(healthy.status(), StatusCode::OK);
        assert_eq!(
            to_bytes(healthy.into_body(), 4096).await.unwrap().as_ref(),
            b"data: retry\n\n"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        drop(bodies);
        timeout(Duration::from_secs(1), async {
            while registry.shared_readers.available_permits() != 8 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn reader_pressure_does_not_cancel_the_existing_active_producer() {
        use std::sync::atomic::AtomicUsize;
        let registry = ReplayRegistry::new(1, 4096).unwrap();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(1);
        let source = Arc::new(Mutex::new(Some(rx)));
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let router = Router::new()
            .route(
                "/produce",
                post(move || {
                    let source = source.clone();
                    let calls = called.clone();
                    async move {
                        calls.fetch_add(1, Ordering::Relaxed);
                        let receiver = source.lock().unwrap().take().unwrap();
                        (
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            Body::from_stream(ReceiverStream::new(receiver)),
                        )
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                registry.clone(),
                intercept,
            ));
        let request = || {
            Request::builder()
                .method("POST")
                .uri("/produce")
                .header("x-conversation-id", "same")
                .body(Body::empty())
                .unwrap()
        };
        let first = router.clone().oneshot(request()).await.unwrap();
        assert_eq!(first.status(), StatusCode::OK);
        let original = registry.get("same").unwrap();
        tx.send(Ok(Bytes::from_static(b"data: original\n\n")))
            .await
            .unwrap();
        timeout(Duration::from_secs(1), async {
            while original.buffer.lock().unwrap().end == ByteOffset(0) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let mut bodies = vec![first.into_body()];
        for _ in 1..8 {
            bodies.push(reader_body(original.clone(), ByteOffset(0)).unwrap());
        }
        assert_eq!(registry.shared_readers.available_permits(), 0);
        let refused = router.oneshot(request()).await.unwrap();
        assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(Arc::ptr_eq(&registry.get("same").unwrap(), &original));
        assert!(!*original.cancelled.borrow());
        assert!(
            !tx.is_closed(),
            "refused replacement must preserve the original producer channel"
        );
        assert_eq!(
            original
                .buffer
                .lock()
                .unwrap()
                .bytes
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            b"data: original\n\n"
        );
        drop(bodies);
        registry.discard("same", &original);
        timeout(Duration::from_secs(1), tx.closed()).await.unwrap();
    }

    #[tokio::test]
    async fn rejected_offsets_refund_both_reader_limits() {
        let registry = ReplayRegistry::new(1, 4).unwrap();
        let replay = registry.begin_without_reader("truncated").unwrap();
        replay.append(b"abcdef").unwrap();
        assert_eq!(
            reader_body(replay.clone(), ByteOffset(0))
                .err()
                .unwrap()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(registry.shared_readers.available_permits(), 8);
        assert_eq!(replay.readers.available_permits(), 8);
    }

    #[test]
    fn replay_reader_capacity_rejects_semaphore_overflow_before_construction() {
        let too_many = Semaphore::MAX_PERMITS / READERS_PER_CONVERSATION + 1;
        assert!(reader_capacity(too_many).is_none());
        let error = ReplayRegistry::new(too_many, 1).err().unwrap().to_string();
        assert!(error.contains("max_replay_streams") && error.contains("reduce"));
    }

    #[tokio::test]
    async fn replay_readers_are_bounded_and_release_admission_on_disconnect() {
        let replay = Arc::new(Replay::new(4096, Arc::new(Semaphore::new(8))));
        let mut readers = Vec::new();
        for _ in 0..8 {
            readers.push(reader_body(replay.clone(), ByteOffset(0)).unwrap());
        }
        assert_eq!(
            reader_body(replay.clone(), ByteOffset(0))
                .err()
                .unwrap()
                .status,
            StatusCode::TOO_MANY_REQUESTS
        );
        readers.clear();
        tokio::time::timeout(Duration::from_secs(1), async {
            while replay.readers.available_permits() != 8 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(reader_body(replay, ByteOffset(0)).is_ok());
    }

    #[tokio::test]
    async fn replay_survives_reader_disconnect_and_preserves_exact_byte_offsets() {
        let registry = ReplayRegistry::new(2, 4096).unwrap();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(2);
        let source = Arc::new(Mutex::new(Some(rx)));
        let router = Router::new()
            .route(
                "/produce",
                post(move || {
                    let source = source.clone();
                    async move {
                        let receiver = source.lock().unwrap().take().unwrap();
                        (
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            Body::from_stream(ReceiverStream::new(receiver)),
                        )
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                registry.clone(),
                intercept,
            ));
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/produce")
                    .header("x-conversation-id", "chat::org/model")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        drop(response);
        let payload = "data: {\"content\":\"你好\"}\n\ndata: [DONE]\n\n".as_bytes();
        tx.send(Ok(Bytes::copy_from_slice(payload))).await.unwrap();
        drop(tx);
        let replay = registry.get("chat::org/model").unwrap();
        let actual = timeout(
            Duration::from_secs(5),
            to_bytes(
                reader_body(replay.clone(), ByteOffset(0)).unwrap(),
                usize::MAX,
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(actual.as_ref(), payload);
        let offset = 7;
        let suffix = to_bytes(reader_body(replay, ByteOffset(offset)).unwrap(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(suffix.as_ref(), &payload[offset..]);
    }

    #[tokio::test]
    async fn replacing_a_conversation_cancels_the_original_source_without_another_token() {
        let registry = ReplayRegistry::new(1, 4096).unwrap();
        let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(2);
        let source = Arc::new(Mutex::new(Some(rx)));
        let router = Router::new()
            .route(
                "/produce",
                post(move || {
                    let source = source.clone();
                    async move {
                        (
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            Body::from_stream(ReceiverStream::new(
                                source.lock().unwrap().take().unwrap(),
                            )),
                        )
                    }
                }),
            )
            .layer(axum::middleware::from_fn_with_state(
                registry.clone(),
                intercept,
            ));
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/produce")
                    .header("x-conversation-id", "chat")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        drop(response);
        let original = registry.get("chat").unwrap();
        let replacement = registry.begin_without_reader("chat").unwrap();
        assert!(*original.cancelled.borrow());
        assert!(!*replacement.cancelled.borrow());
        timeout(Duration::from_secs(5), tx.closed())
            .await
            .expect("Stop/replacement must drop the source receiver even while no tokens arrive");
        registry.discard("chat", &original);
        assert!(
            Arc::ptr_eq(&registry.get("chat").unwrap(), &replacement),
            "stale producer cleanup must not remove the replacement"
        );
    }

    #[tokio::test]
    async fn replay_bounds_history_capacity_and_expiry_are_real() {
        let registry = ReplayRegistry::new(1, 4).unwrap();
        let first = registry.begin_without_reader("one").unwrap();
        first.append(b"abcdef").unwrap();
        let buffer = first.buffer.lock().unwrap();
        assert_eq!(buffer.bytes.iter().copied().collect::<Vec<_>>(), b"cdef");
        assert_eq!(buffer.begin, ByteOffset(2));
        assert_eq!(buffer.end, ByteOffset(6));
        drop(buffer);
        assert_eq!(
            registry.begin_without_reader("two").err().unwrap().status,
            StatusCode::TOO_MANY_REQUESTS
        );
        first.finish();
        registry.begin_without_reader("two").unwrap();
        assert_eq!(
            registry.get("one").err().unwrap().status,
            StatusCode::NOT_FOUND
        );
        let second = registry.get("two").unwrap();
        second.buffer.lock().unwrap().completed =
            Some((Instant::now() - REPLAY_TTL - Duration::from_secs(1), 1));
        assert_eq!(
            registry.get("two").err().unwrap().status,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn evicted_offsets_fail_before_sse_headers_and_buffered_responses_leave_no_entry() {
        let replay = Arc::new(Replay::new(4, Arc::new(Semaphore::new(8))));
        replay.append(b"abcdef").unwrap();
        let error = reader_body(replay, ByteOffset(1)).err().unwrap();
        assert_eq!(error.status, StatusCode::BAD_REQUEST);
        assert!(error.message.contains("retained bytes begin at 2"));
        let registry = ReplayRegistry::new(1, 4096).unwrap();
        let router = Router::new()
            .route("/produce", post(|| async { Json(json!({"ok": true})) }))
            .layer(axum::middleware::from_fn_with_state(
                registry.clone(),
                intercept,
            ));
        let response = router
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/produce")
                    .header("x-conversation-id", "chat")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            registry.get("chat").err().unwrap().status,
            StatusCode::NOT_FOUND
        );
    }
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;
    #[tokio::test]
    async fn shutdown_wakes_retained_pending_reader_and_refuses_new_replay() {
        let registry = ReplayRegistry::new(2, 4096).unwrap();
        let (entry, reader) = registry.begin("shutdown-live-reader").unwrap();
        let body = reader_body_admitted(entry.clone(), ByteOffset(0), reader).unwrap();
        let waiting = tokio::spawn(async move { axum::body::to_bytes(body, 4096).await.unwrap() });
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        registry.shutdown();
        let bytes = tokio::time::timeout(Duration::from_secs(1), waiting)
            .await
            .unwrap()
            .unwrap();
        assert!(
            bytes.is_empty(),
            "shutdown must not fabricate successful SSE DONE"
        );
        assert!(
            *entry.cancelled.borrow(),
            "retained reader keeps the actual cancellation owner alive"
        );
        assert_eq!(
            registry
                .begin("after-stop")
                .err()
                .unwrap()
                .into_response()
                .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        registry.shutdown();
    }
}
