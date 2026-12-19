//! Engine worker identity, handles, and the pool that owns them.
//!
//! An [`Engine`](nxrt_engine::Engine) is thread-affine: its ORT sessions, KV
//! pages, and continuous-batch state are created, used, and destroyed on the
//! one thread that owns them. The server therefore never moves an engine
//! between threads — it moves *commands* to the thread that holds it.
//!
//! This module names that thread. A [`WorkerHandle`] is one engine-owning
//! thread plus the command channel that reaches it and the `JoinHandle` needed
//! to observe its exit; a [`WorkerPool`] is the set of those handles, addressed
//! by [`WorkerId`].
//!
//! The pool resolves Auto against the loaded Native CPU or ORT reference owner
//! capability. Explicit multi-owner requests fail closed without that proof. Session placements always name the worker that owns their KV state.
use std::{
    any::Any,
    fmt,
    panic::{self, AssertUnwindSafe},
    sync::{Arc, Mutex, MutexGuard, PoisonError, mpsc as std_mpsc},
    thread,
};

use crate::worker_backing::WorkerBacking;
use nxrt_engine::SessionId;
use tokio::sync::mpsc;

use crate::driver::DriverCommand;

/// Identifies one engine worker inside a [`WorkerPool`].
///
/// A worker id is not an engine [`SessionId`] and not an index into any other
/// collection, so it is a newtype rather than a bare integer (see `RULES.md`
/// rule 5): the two are transposable at every call site that carries both.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WorkerId(usize);

impl WorkerId {
    /// The first owner in every nonempty pool.
    pub const PRIMARY: Self = Self(0);

    pub const fn new(index: usize) -> Self {
        Self(index)
    }

    pub const fn index(self) -> usize {
        self.0
    }
}

impl fmt::Display for WorkerId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Authority for one loaded model's owner pool. Logical model names and local
/// session numbers can repeat after reload; this identity cannot. The maximum
/// value is reserved for synthetic test data and never minted at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelInstanceId(std::num::NonZeroU64);
impl ModelInstanceId {
    pub fn allocate() -> anyhow::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id=NEXT.try_update(std::sync::atomic::Ordering::Relaxed,std::sync::atomic::Ordering::Relaxed,|next|next.checked_add(1))
            .map_err(|_|anyhow::anyhow!("model instance authority space is exhausted; restart the server before loading another model"))?;
        Ok(Self(
            std::num::NonZeroU64::new(id).expect("runtime instance counter starts at one"),
        ))
    }
    #[cfg(any(test, feature = "test-support"))]
    pub const fn for_test() -> Self {
        Self(std::num::NonZeroU64::MAX)
    }
}

/// Where a client's conversation lives: the worker that owns it, and the engine
/// session id inside that worker.
///
/// An engine session id is only meaningful to the engine that issued it, so it
/// never travels alone. Carrying the pair means a later turn is routed back to
/// the thread that holds the conversation's KV state instead of being sent to
/// whichever worker answers first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SessionPlacement {
    /// The worker that owns this session.
    pub worker: WorkerId,
    /// The engine session id, valid only on `worker`.
    pub engine_session_id: SessionId,
    instance: ModelInstanceId,
}

impl SessionPlacement {
    pub const fn new(
        worker: WorkerId,
        engine_session_id: SessionId,
        instance: ModelInstanceId,
    ) -> Self {
        Self {
            worker,
            engine_session_id,
            instance,
        }
    }
    pub fn instance(self) -> ModelInstanceId {
        self.instance
    }
}

/// Why a command could not be handed to a worker.
///
/// Kept distinct from "the engine refused the work": nothing was attempted, and
/// the caller learns which worker was unreachable and why (see `RULES.md` rule 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerUnavailable {
    /// No worker with this id is in the pool.
    Unknown { worker: WorkerId, pool_size: usize },
    /// The worker's command channel has been shut down; its thread is exiting
    /// or has exited.
    Stopped(WorkerId),
    /// The worker thread panicked or otherwise failed after startup. Sessions
    /// owned by this worker are lost and are never migrated implicitly.
    Failed(WorkerId),
    /// A placement minted by another or retired model pool cannot authorize
    /// state access, even if its model name/worker/local id happen to match.
    ForeignInstance {
        worker: WorkerId,
        expected: ModelInstanceId,
        actual: ModelInstanceId,
    },
    /// A live realtime connection exclusively owns this worker.
    Busy(WorkerId),
}

impl fmt::Display for WorkerUnavailable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignInstance {
                worker,
                expected,
                actual,
            } => write!(
                formatter,
                "session slot {worker} belongs to another or retired model instance ({actual:?}, current {expected:?}); start a new X-Session-Id or DELETE the retired session before reusing its client ID"
            ),
            Self::Unknown { worker, pool_size } => write!(
                formatter,
                "engine worker {worker} is not in this pool ({pool_size} worker(s) loaded)"
            ),
            // Deliberately the wording every caller already surfaces for a
            // closed command channel: a stopped worker is a stopped driver as
            // far as a request is concerned.
            Self::Stopped(worker) => write!(
                formatter,
                "engine driver stopped for worker {worker}; reload the model before submitting another request"
            ),
            Self::Busy(worker) => write!(
                formatter,
                "engine worker {worker} is reserved or has active sessions/turns; retry after a realtime connection closes or configure more workers"
            ),
            Self::Failed(worker) => write!(
                formatter,
                "engine worker {worker} failed; sessions placed on this worker are unavailable \
                 and must be recreated"
            ),
        }
    }
}

impl std::error::Error for WorkerUnavailable {}

/// Why an engine worker could not become ready.
#[derive(Debug)]
pub enum WorkerStartError<E> {
    /// The worker thread could not be created.
    ThreadSpawn(std::io::Error),
    /// The worker thread ran the supplied initialization plan, which failed.
    Initialization(E),
    /// Initialization panicked after the worker thread started.
    InitializationPanicked(String),
    /// The worker exited without reporting either readiness or an error.
    InitializationChannelClosed,
}

impl<E: fmt::Display> fmt::Display for WorkerStartError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ThreadSpawn(error) => write!(formatter, "failed to spawn engine worker: {error}"),
            Self::Initialization(error) => {
                write!(formatter, "engine worker initialization failed: {error}")
            }
            Self::InitializationPanicked(message) => {
                write!(
                    formatter,
                    "engine worker initialization panicked: {message}"
                )
            }
            Self::InitializationChannelClosed => formatter
                .write_str("engine worker exited before reporting its initialization result"),
        }
    }
}

impl<E> std::error::Error for WorkerStartError<E>
where
    E: std::error::Error + 'static,
{
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::ThreadSpawn(error) => Some(error),
            Self::Initialization(error) => Some(error),
            Self::InitializationPanicked(_) | Self::InitializationChannelClosed => None,
        }
    }
}

/// One engine-owning thread, its command channel, and its `JoinHandle`.
///
/// Held behind an `Arc` so every clone of the driver addresses the same thread.
/// Both the sender and the join handle live behind mutexes because
/// [`shutdown`](Self::shutdown) has to be callable from any clone, any number of
/// times, and still mean "the engine has been destroyed" when it returns.
pub struct WorkerHandle {
    id: WorkerId,
    /// The one long-lived command sender. Dropping it (via `shutdown` or this
    /// handle's own `Drop`) closes the channel, which is how the worker loop is
    /// told to finish: it drains what is queued, returns, and destroys the
    /// engine on its own thread.
    commands: Mutex<Option<mpsc::Sender<DriverCommand>>>,
    /// `None` once the thread has been joined (or once this handle was dropped
    /// without an explicit shutdown, which detaches it).
    join: Mutex<Option<thread::JoinHandle<()>>>,
    state: Arc<WorkerState>,
}

#[derive(Clone)]
pub struct WorkerExitWitness {
    handle: std::sync::Weak<WorkerHandle>,
    state: std::sync::Weak<WorkerState>,
}
impl WorkerExitWitness {
    pub fn is_complete(&self) -> bool {
        self.state
            .upgrade()
            .is_none_or(|state| *state.exited.borrow())
    }
    pub fn request_shutdown(&self) {
        if let Some(handle) = self.handle.upgrade() {
            handle.request_shutdown();
        } else if let Some(state) = self.state.upgrade() {
            state.request_stop();
        }
    }
    pub async fn wait(self) -> anyhow::Result<()> {
        if let Some(handle) = self.handle.upgrade() {
            tokio::task::spawn_blocking(move || handle.shutdown())
                .await
                .map_err(|error| anyhow::anyhow!("join retired worker owner: {error}"))?;
        } else if let Some(state) = self.state.upgrade() {
            let mut exited = state.exited.subscribe();
            state.request_stop();
            exited.wait_for(|exited| *exited).await.map_err(|error| {
                anyhow::anyhow!("detached worker lost its actual backing-exit witness: {error}")
            })?;
        }
        Ok(())
    }
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_detached(&self) -> bool {
        self.handle.upgrade().is_none()
    }
}

struct WorkerExitGuard(Arc<WorkerState>);
impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.mark_failed();
        } else {
            self.0.mark_stopped();
        }
        self.0.exited.send_replace(true);
    }
}
fn run_worker_thread<State, Ready, Error, Initialize, Run>(
    thread_state: Arc<WorkerState>,
    thread_id: WorkerId,
    ready_tx: std_mpsc::SyncSender<Result<Ready, WorkerStartError<Error>>>,
    initialize: Initialize,
    run: Run,
) where
    Initialize: FnOnce() -> Result<(State, Ready), Error>,
    Run: FnOnce(State),
{
    let _exit = WorkerExitGuard(thread_state.clone());
    OWNER.with(|owner| {
        owner
            .set(Arc::downgrade(&thread_state))
            .expect("one owner per thread")
    });
    run_owned_worker(thread_state, thread_id, ready_tx, initialize, run);
}
fn run_owned_worker<State, Ready, Error, Initialize, Run>(
    thread_state: Arc<WorkerState>,
    thread_id: WorkerId,
    ready_tx: std_mpsc::SyncSender<Result<Ready, WorkerStartError<Error>>>,
    initialize: Initialize,
    run: Run,
) where
    Initialize: FnOnce() -> Result<(State, Ready), Error>,
    Run: FnOnce(State),
{
    // State is thread-affine and can be large. Keep its single
    // initialized owner here instead of carrying (State, Ready)
    // through every catch_unwind return-value frame while its
    // constructor is still running. The panic fence itself only
    // returns the small completion/error result.
    let mut initialized = None;
    let completion = panic::catch_unwind(AssertUnwindSafe(|| {
        initialized = Some(initialize()?);
        Ok::<(), Error>(())
    }));
    match completion {
        Ok(Ok(())) => {
            let (state, ready) =
                initialized.expect("successful worker initializer always transfers its state");
            thread_state.mark_healthy();
            if ready_tx.send(Ok(ready)).is_ok() {
                match panic::catch_unwind(AssertUnwindSafe(|| run(state))) {
                    Ok(()) => {
                        thread_state.mark_stopped();
                    }
                    Err(payload) => {
                        thread_state.mark_failed();
                        tracing::error!(
                            worker = %thread_id,
                            panic = %panic_message(payload),
                            "engine worker failed; its sessions are unavailable",
                        );
                    }
                }
            } else {
                drop(state);
                thread_state.mark_stopped();
            }
        }
        Ok(Err(error)) => {
            thread_state.mark_failed();
            let _ = ready_tx.send(Err(WorkerStartError::Initialization(error)));
        }
        Err(payload) => {
            thread_state.mark_failed();
            let _ = ready_tx.send(Err(WorkerStartError::InitializationPanicked(
                panic_message(payload),
            )));
        }
    }
}

thread_local! {
    static OWNER: std::cell::OnceCell<std::sync::Weak<WorkerState>> = const { std::cell::OnceCell::new() };
}

/// Time delivery backpressure as part of the callback, including error exits.
/// A worker delivers synchronously on its owner thread. No device fence or
/// lifecycle lock is needed to sample progress.
pub(crate) fn event_callback<T>(deliver: impl FnOnce() -> T) -> T {
    let Some(owner) = OWNER.with(|cell| cell.get().and_then(std::sync::Weak::upgrade)) else {
        return deliver();
    };
    struct Exit<'a>(&'a WorkerState);
    impl Drop for Exit<'_> {
        fn drop(&mut self) {
            self.0.progress();
            self.0
                .callbacks
                .fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    owner
        .callbacks
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _exit = Exit(&owner);
    deliver()
}

struct WorkerState {
    epoch: std::time::Instant,
    last_progress_ms: std::sync::atomic::AtomicU64,
    callbacks: std::sync::atomic::AtomicUsize,
    lifecycle: Mutex<WorkerLifecycle>,
    shutdown: tokio::sync::watch::Sender<bool>,
    exited: tokio::sync::watch::Sender<bool>,
    generation_stopping: Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>,
}

struct WorkerLifecycle {
    health: WorkerHealth,
    live_sessions: usize,
    pending_sessions: usize,
    active_turns: usize,
    realtime_reserved: bool,
    /// Held by the actual owner thread, including when its handle is detached.
    package: Option<Arc<crate::model_cache::PublishedPackage>>,
}

impl WorkerState {
    fn progress(&self) {
        self.last_progress_ms.fetch_max(
            self.epoch.elapsed().as_millis() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    fn new() -> Self {
        Self {
            epoch: std::time::Instant::now(),
            last_progress_ms: Default::default(),
            callbacks: Default::default(),
            lifecycle: Mutex::new(WorkerLifecycle {
                health: WorkerHealth::Starting,
                live_sessions: 0,
                pending_sessions: 0,
                active_turns: 0,
                realtime_reserved: false,
                package: None,
            }),
            shutdown: tokio::sync::watch::channel(false).0,
            exited: tokio::sync::watch::channel(false).0,
            generation_stopping: Mutex::new(None),
        }
    }

    fn request_stop(&self) {
        self.mark_stopping();
        if let Some(flag) = lock(&self.generation_stopping).as_ref() {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
        self.shutdown.send_replace(true);
    }
    fn health(&self) -> WorkerHealth {
        lock(&self.lifecycle).health
    }

    fn mark_healthy(&self) {
        lock(&self.lifecycle).health = WorkerHealth::Healthy;
    }

    fn mark_stopping(&self) {
        let mut lifecycle = lock(&self.lifecycle);
        if matches!(
            lifecycle.health,
            WorkerHealth::Starting | WorkerHealth::Healthy
        ) {
            lifecycle.health = WorkerHealth::Stopping;
        }
        // Retain active/pending counts and the package pin until actual owner exit.
    }

    fn mark_stopped(&self) {
        let mut lifecycle = lock(&self.lifecycle);
        if lifecycle.health != WorkerHealth::Failed {
            lifecycle.health = WorkerHealth::Stopped;
        }
        lifecycle.live_sessions = 0;
        lifecycle.pending_sessions = 0;
        lifecycle.active_turns = 0;
        lifecycle.package = None;
    }

    fn mark_failed(&self) {
        let mut lifecycle = lock(&self.lifecycle);
        lifecycle.health = WorkerHealth::Failed;
        lifecycle.live_sessions = 0;
        lifecycle.active_turns = 0;
        lifecycle.package = None;
    }

    fn placement_load(&self) -> Option<usize> {
        let lifecycle = lock(&self.lifecycle);
        (lifecycle.health == WorkerHealth::Healthy).then(|| {
            lifecycle
                .live_sessions
                .saturating_add(lifecycle.pending_sessions)
        })
    }

    fn reserve_session(
        self: &Arc<Self>,
        worker: WorkerId,
    ) -> Result<SessionPlacementReservation, WorkerUnavailable> {
        let mut lifecycle = lock(&self.lifecycle);
        match lifecycle.health {
            WorkerHealth::Healthy => {
                if lifecycle.realtime_reserved {
                    return Err(WorkerUnavailable::Busy(worker));
                }
                lifecycle.pending_sessions += 1;
                Ok(SessionPlacementReservation {
                    worker,
                    state: Arc::clone(self),
                    committed: false,
                })
            }
            WorkerHealth::Failed => Err(WorkerUnavailable::Failed(worker)),
            WorkerHealth::Starting | WorkerHealth::Stopping | WorkerHealth::Stopped => {
                Err(WorkerUnavailable::Stopped(worker))
            }
        }
    }

    fn commit_session(
        self: &Arc<Self>,
        worker: WorkerId,
    ) -> Result<CommittedSession, WorkerUnavailable> {
        let mut lifecycle = lock(&self.lifecycle);
        checked_decrement(&mut lifecycle.pending_sessions, worker, "pending-session");
        match lifecycle.health {
            WorkerHealth::Healthy => {
                lifecycle.live_sessions += 1;
                Ok(CommittedSession {
                    worker,
                    state: Arc::clone(self),
                    armed: true,
                })
            }
            WorkerHealth::Failed => Err(WorkerUnavailable::Failed(worker)),
            WorkerHealth::Starting | WorkerHealth::Stopping | WorkerHealth::Stopped => {
                Err(WorkerUnavailable::Stopped(worker))
            }
        }
    }

    fn release_pending_session(&self, worker: WorkerId) {
        checked_decrement(
            &mut lock(&self.lifecycle).pending_sessions,
            worker,
            "pending-session",
        );
    }

    fn reserve_turn(
        self: &Arc<Self>,
        worker: WorkerId,
    ) -> Result<WorkerTurnGuard, WorkerUnavailable> {
        let mut lifecycle = lock(&self.lifecycle);
        match lifecycle.health {
            WorkerHealth::Healthy => {
                if lifecycle.realtime_reserved {
                    return Err(WorkerUnavailable::Busy(worker));
                }
                if lifecycle.active_turns == 0 {
                    self.progress();
                }
                lifecycle.active_turns += 1;
                Ok(WorkerTurnGuard {
                    worker,
                    state: Arc::clone(self),
                })
            }
            WorkerHealth::Failed => Err(WorkerUnavailable::Failed(worker)),
            WorkerHealth::Starting | WorkerHealth::Stopping | WorkerHealth::Stopped => {
                Err(WorkerUnavailable::Stopped(worker))
            }
        }
    }

    fn accepts_turns(&self) -> bool {
        let lifecycle = lock(&self.lifecycle);
        lifecycle.health == WorkerHealth::Healthy && !lifecycle.realtime_reserved
    }

    fn reserve_realtime(
        self: &Arc<Self>,
        worker: WorkerId,
    ) -> Result<WorkerRealtimeGuard, WorkerUnavailable> {
        let mut lifecycle = lock(&self.lifecycle);
        match lifecycle.health {
            WorkerHealth::Failed => return Err(WorkerUnavailable::Failed(worker)),
            WorkerHealth::Starting | WorkerHealth::Stopping | WorkerHealth::Stopped => {
                return Err(WorkerUnavailable::Stopped(worker));
            }
            WorkerHealth::Healthy => {}
        }
        if lifecycle.realtime_reserved
            || lifecycle.active_turns != 0
            || lifecycle.live_sessions != 0
            || lifecycle.pending_sessions != 0
        {
            return Err(WorkerUnavailable::Busy(worker));
        }
        lifecycle.realtime_reserved = true;
        self.progress();
        lifecycle.active_turns = 1;
        Ok(WorkerRealtimeGuard {
            worker,
            state: Arc::clone(self),
        })
    }

    fn release_turn(&self, worker: WorkerId) {
        self.progress();
        checked_decrement(
            &mut lock(&self.lifecycle).active_turns,
            worker,
            "active-turn",
        );
    }

    fn release_live_session(&self, worker: WorkerId) {
        checked_decrement(
            &mut lock(&self.lifecycle).live_sessions,
            worker,
            "live-session",
        );
    }

    fn status(&self, id: WorkerId) -> WorkerStatusSnapshot {
        let lifecycle = lock(&self.lifecycle);
        WorkerStatusSnapshot {
            id,
            active_turns: lifecycle.active_turns,
            live_sessions: lifecycle.live_sessions,
            health: lifecycle.health,
            active_callbacks: self.callbacks.load(std::sync::atomic::Ordering::Relaxed),
            progress_age: self
                .epoch
                .elapsed()
                .saturating_sub(std::time::Duration::from_millis(
                    self.last_progress_ms
                        .load(std::sync::atomic::Ordering::Relaxed),
                )),
        }
    }
}

fn checked_decrement(value: &mut usize, worker: WorkerId, counter: &'static str) {
    if let Some(next) = value.checked_sub(1) {
        *value = next;
    } else {
        tracing::warn!(
            worker = %worker,
            counter,
            "ignored a stale worker counter release after lifecycle invalidation"
        );
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerHealth {
    Starting,
    Healthy,
    Stopping,
    Stopped,
    Failed,
}

impl WorkerHealth {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Healthy => "healthy",
            Self::Stopping => "stopping",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerStatusSnapshot {
    pub id: WorkerId,
    pub active_turns: usize,
    pub live_sessions: usize,
    pub health: WorkerHealth,
    pub active_callbacks: usize,
    pub progress_age: std::time::Duration,
}

/// One queued or active turn charged to a worker.
///
/// The counter is incremented before enqueue and released by `Drop`, so send
/// failure, cancellation, backend error, and normal completion share one exact
/// accounting path.
pub struct WorkerTurnGuard {
    worker: WorkerId,
    state: Arc<WorkerState>,
}

impl Drop for WorkerTurnGuard {
    fn drop(&mut self) {
        self.state.release_turn(self.worker);
    }
}

impl fmt::Debug for WorkerTurnGuard {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("WorkerTurnGuard")
    }
}

/// Exclusive ownership of one otherwise idle native worker. The command owns
/// this guard, so cancelling an async caller cannot release a running engine.
pub struct WorkerRealtimeGuard {
    worker: WorkerId,
    state: Arc<WorkerState>,
}
impl WorkerRealtimeGuard {
    #[cfg(any(test, feature = "test-support"))]
    pub fn worker(&self) -> WorkerId {
        self.worker
    }
    pub fn shutdown(&self) -> tokio::sync::watch::Receiver<bool> {
        self.state.shutdown.subscribe()
    }
}
impl Drop for WorkerRealtimeGuard {
    fn drop(&mut self) {
        let mut lifecycle = lock(&self.state.lifecycle);
        lifecycle.realtime_reserved = false;
        checked_decrement(&mut lifecycle.active_turns, self.worker, "realtime-turn");
    }
}

/// In-flight session placement. Dropping before commit rolls the pending load
/// back; committing moves it into the live-session count atomically with
/// respect to the placement policy.
pub struct SessionPlacementReservation {
    worker: WorkerId,
    state: Arc<WorkerState>,
    committed: bool,
}

pub struct CommittedSession {
    worker: WorkerId,
    state: Arc<WorkerState>,
    armed: bool,
}

impl CommittedSession {
    /// Transfer ownership of the live count to the persistent engine session.
    pub fn persist(mut self) {
        self.armed = false;
    }
}

impl Drop for CommittedSession {
    fn drop(&mut self) {
        if self.armed {
            self.state.release_live_session(self.worker);
        }
    }
}

pub struct SessionCloseAccounting {
    worker: WorkerId,
    state: Arc<WorkerState>,
}

impl SessionCloseAccounting {
    /// Release the persistent live-session count after the engine confirms close.
    pub fn session_closed(self) {
        self.state.release_live_session(self.worker);
    }
}

impl SessionPlacementReservation {
    pub fn worker(&self) -> WorkerId {
        self.worker
    }

    pub fn commit(mut self) -> Result<CommittedSession, WorkerUnavailable> {
        self.committed = true;
        self.state.commit_session(self.worker)
    }
}

impl Drop for SessionPlacementReservation {
    fn drop(&mut self) {
        if !self.committed {
            self.state.release_pending_session(self.worker);
        }
    }
}

impl WorkerHandle {
    /// Spawn a worker, initialize its thread-affine state there, and wait until
    /// it reports ready.
    ///
    /// `State` has no `Send` bound: it is created and consumed inside the new
    /// thread and therefore cannot cross the spawn boundary. Only the
    /// construction plan and the small `Ready` payload cross threads.
    pub(crate) fn spawn<State, Ready, Error, Initialize, Run>(
        id: WorkerId,
        thread_name: String,
        commands: mpsc::Sender<DriverCommand>,
        initialize: Initialize,
        run: Run,
    ) -> Result<(Arc<Self>, Ready), WorkerStartError<Error>>
    where
        Ready: Send + 'static,
        Error: Send + 'static,
        Initialize: FnOnce() -> Result<(State, Ready), Error> + Send + 'static,
        Run: FnOnce(State) + Send + 'static,
    {
        if thread_name.as_bytes().contains(&0) {
            return Err(WorkerStartError::ThreadSpawn(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "worker thread name contains an interior NUL byte",
            )));
        }
        let (ready_tx, ready_rx) = std_mpsc::sync_channel(1);
        let state = Arc::new(WorkerState::new());
        let thread_state = Arc::clone(&state);
        let thread_id = id;
        // Debug builds retain large unoptimized model initialization frames.
        let builder = thread::Builder::new().name(thread_name);
        #[cfg(debug_assertions)]
        let builder = builder.stack_size(16 * 1024 * 1024);
        let join = builder
            .spawn(move || run_worker_thread(thread_state, thread_id, ready_tx, initialize, run))
            .map_err(WorkerStartError::ThreadSpawn)?;
        let (join, ready) = await_initialization(ready_rx, join)?;
        Ok((
            Arc::new(Self {
                id,
                commands: Mutex::new(Some(commands)),
                join: Mutex::new(Some(join)),
                state,
            }),
            ready,
        ))
    }

    /// A handle to a worker that was never spawned, for tests that drive the
    /// command channel themselves and never start an engine.
    #[cfg(any(test, feature = "test-support"))]
    pub fn detached(id: WorkerId, commands: mpsc::Sender<DriverCommand>) -> Arc<Self> {
        Arc::new(Self {
            id,
            commands: Mutex::new(Some(commands)),
            join: Mutex::new(None),
            state: Arc::new(WorkerState {
                epoch: std::time::Instant::now(),
                last_progress_ms: Default::default(),
                callbacks: Default::default(),
                lifecycle: Mutex::new(WorkerLifecycle {
                    health: WorkerHealth::Healthy,
                    live_sessions: 0,
                    pending_sessions: 0,
                    active_turns: 0,
                    realtime_reserved: false,
                    package: None,
                }),
                shutdown: tokio::sync::watch::channel(false).0,
                exited: tokio::sync::watch::channel(true).0,
                generation_stopping: Mutex::new(None),
            }),
        })
    }

    pub fn bind_stopping(&self, flag: Arc<std::sync::atomic::AtomicBool>) -> anyhow::Result<()> {
        let mut current = lock(&self.state.generation_stopping);
        anyhow::ensure!(
            current
                .as_ref()
                .is_none_or(|existing| Arc::ptr_eq(existing, &flag)),
            "worker already belongs to another generation stop authority"
        );
        if *self.state.shutdown.borrow() {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
        *current = Some(flag);
        Ok(())
    }
    pub fn id(&self) -> WorkerId {
        self.id
    }

    /// A sender for this worker, or the reason it cannot be reached.
    ///
    /// Returns a clone rather than a borrow so a caller can `await` a send
    /// without holding the lock across the await point.
    pub fn sender(&self) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        match self.state.health() {
            WorkerHealth::Failed => return Err(WorkerUnavailable::Failed(self.id)),
            WorkerHealth::Stopping | WorkerHealth::Stopped => {
                return Err(WorkerUnavailable::Stopped(self.id));
            }
            WorkerHealth::Starting | WorkerHealth::Healthy => {}
        }
        if lock(&self.state.lifecycle).realtime_reserved {
            return Err(WorkerUnavailable::Busy(self.id));
        }
        lock(&self.commands)
            .clone()
            .ok_or(WorkerUnavailable::Stopped(self.id))
    }

    /// Whether this worker still accepts commands.
    pub fn is_running(&self) -> bool {
        self.state.health() == WorkerHealth::Healthy && lock(&self.commands).is_some()
    }

    /// Close the command channel and wait for the worker thread to exit.
    ///
    /// Idempotent, and safe to call from several threads at once: the second
    /// caller blocks on the same lock the joiner holds, so when *any* call
    /// returns, the thread is gone and the engine — with its ORT sessions, KV
    /// pages, and device allocations — has been destroyed on the thread that
    /// created it.
    ///
    /// **Blocking.** Never call this from an async task without
    /// `spawn_blocking`: it waits for the worker to finish the command it is
    /// running, which may be a full generation.
    pub fn shutdown(&self) {
        self.request_shutdown();
        self.join_shutdown();
    }

    fn request_shutdown(&self) {
        self.state.request_stop();
        if let Some(sender) = lock(&self.commands).take() {
            let _ = sender.try_send(DriverCommand::Shutdown);
        }
    }

    fn join_shutdown(&self) {
        let mut join = lock(&self.join);
        if let Some(handle) = join.take() {
            if handle.join().is_err() {
                tracing::error!(worker = %self.id,"engine worker thread panicked");
            } else {
                tracing::debug!(worker = %self.id,"engine worker stopped");
            }
        }
        self.state.mark_stopped();
    }

    /// Whether the worker thread has been joined by an explicit shutdown.
    #[cfg(any(test, feature = "test-support"))]
    pub fn is_joined(&self) -> bool {
        lock(&self.join).is_none()
    }

    fn placement_load(&self) -> usize {
        self.state.placement_load().unwrap_or(usize::MAX)
    }

    fn active_turns(&self) -> usize {
        self.status().active_turns
    }

    fn reserve_session(&self) -> Result<SessionPlacementReservation, WorkerUnavailable> {
        self.state.reserve_session(self.id)
    }

    fn reserve_turn(&self) -> Result<WorkerTurnGuard, WorkerUnavailable> {
        self.state.reserve_turn(self.id)
    }

    pub fn session_close_accounting(&self) -> SessionCloseAccounting {
        SessionCloseAccounting {
            worker: self.id,
            state: Arc::clone(&self.state),
        }
    }

    pub fn status(&self) -> WorkerStatusSnapshot {
        self.state.status(self.id)
    }
}

impl Drop for WorkerHandle {
    /// Release the worker without waiting for it.
    ///
    /// Dropping the sender closes the channel, so the thread still finishes its
    /// queued commands and destroys the engine on its own thread — the affinity
    /// contract holds either way. What an implicit drop does *not* give is
    /// ordering: the last owner may be an async task, and blocking a runtime
    /// thread on a generation-length join is not something a `Drop` should do
    /// behind the caller's back. Callers that need the engine gone before they
    /// continue — model unload, registry teardown — call
    /// [`shutdown`](Self::shutdown) explicitly.
    fn drop(&mut self) {
        self.request_shutdown();
        if lock(&self.join).is_some() {
            tracing::debug!(worker = %self.id, "engine worker released without a join; actual exit remains observable");
        }
    }
}

impl fmt::Debug for WorkerHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WorkerHandle")
            .field("id", &self.id)
            .field("running", &self.is_running())
            .finish()
    }
}

/// The set of engine workers a driver commands.
///
/// The pool is addressed by [`WorkerId`] rather than by "the sender", so every
/// session-bound command names the thread it must reach.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolAdmission {
    Running,
    Stopping,
}

#[derive(Clone, Debug)]
pub struct WorkerPool {
    instance: ModelInstanceId,
    workers: Arc<WorkerBacking<Arc<WorkerHandle>>>,
    selection: Arc<Mutex<PoolAdmission>>,
}

impl WorkerPool {
    pub fn model_instance(&self) -> ModelInstanceId {
        self.instance
    }
    pub fn validate_placement(&self, placement: SessionPlacement) -> Result<(), WorkerUnavailable> {
        if placement.instance != self.instance {
            return Err(WorkerUnavailable::ForeignInstance {
                worker: placement.worker,
                expected: self.instance,
                actual: placement.instance,
            });
        }
        self.worker(placement.worker).map(|_| ())
    }

    fn admission(&self) -> Result<MutexGuard<'_, PoolAdmission>, WorkerUnavailable> {
        let guard = lock(&self.selection);
        if *guard == PoolAdmission::Stopping {
            return Err(WorkerUnavailable::Stopped(WorkerId::PRIMARY));
        }
        Ok(guard)
    }

    pub fn bind_cached_package(
        &self,
        package: &Arc<crate::model_cache::PublishedPackage>,
    ) -> anyhow::Result<()> {
        let mut failure = None;
        // Bind every unbound owner before returning an error. Dropping a
        // partially initialized pool detaches its threads; they still need
        // their file capability until engine destruction finishes.
        for worker in self.workers.iter() {
            let mut state = lock(&worker.state.lifecycle);
            let health = state.health;
            if state.package.is_some() {
                failure.get_or_insert((worker.id, health));
                continue;
            }
            state.package = Some(Arc::clone(package));
            if health != WorkerHealth::Healthy {
                failure.get_or_insert((worker.id, health));
            }
        }
        if let Some((worker, health)) = failure {
            anyhow::bail!(
                "cannot bind cached model '{}' to worker {worker} in state {health:?}; reload the model with healthy unbound workers",
                package.id()
            );
        }
        Ok(())
    }

    /// A pool of exactly one worker, which owns the whole engine.
    #[cfg(any(test, feature = "test-support"))]
    pub fn single(worker: Arc<WorkerHandle>) -> Self {
        Self::new(
            WorkerBacking::for_test(vec![worker]),
            ModelInstanceId::for_test(),
        )
    }

    pub(crate) fn new(
        workers: WorkerBacking<Arc<WorkerHandle>>,
        instance: ModelInstanceId,
    ) -> Self {
        assert!(
            !workers.is_empty(),
            "worker pool is constructed with at least one worker"
        );
        for (index, worker) in workers.iter().enumerate() {
            assert_eq!(
                worker.id(),
                WorkerId::new(index),
                "worker ids are dense and ordered"
            );
        }
        Self {
            workers: Arc::new(workers),
            instance,
            selection: Arc::new(Mutex::new(PoolAdmission::Running)),
        }
    }

    pub fn len(&self) -> usize {
        self.workers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The worker a new session is placed on.
    ///
    /// With one worker this is that worker. It is a named method rather than an
    /// index so the placement policy has exactly one home when there is a
    /// choice to make.
    pub fn reserve_session_placement(
        &self,
    ) -> Result<SessionPlacementReservation, WorkerUnavailable> {
        let _selection = self.admission()?;
        loop {
            let worker = self
                .workers
                .iter()
                .filter(|worker| worker.is_running() && worker.state.accepts_turns())
                .min_by_key(|worker| (worker.placement_load(), worker.id()))
                .ok_or_else(|| self.no_running_worker_error())?;
            if let Ok(reservation) = worker.reserve_session() {
                return Ok(reservation);
            }
        }
    }

    /// Reserve a child session on the worker that owns its fork source.
    pub fn reserve_session_on(
        &self,
        worker: WorkerId,
    ) -> Result<SessionPlacementReservation, WorkerUnavailable> {
        let _selection = self.admission()?;
        self.worker(worker)?.reserve_session()
    }

    /// Reserve one stateless turn on the least-loaded healthy worker.
    pub fn reserve_stateless_turn(&self) -> Result<(WorkerId, WorkerTurnGuard), WorkerUnavailable> {
        let _selection = self.admission()?;
        loop {
            let worker = self
                .workers
                .iter()
                .filter(|worker| worker.is_running() && worker.state.accepts_turns())
                .min_by_key(|worker| (worker.active_turns(), worker.id()))
                .ok_or_else(|| self.no_running_worker_error())?;
            if let Ok(turn) = worker.reserve_turn() {
                return Ok((worker.id(), turn));
            }
        }
    }

    pub fn reserve_turn(&self, id: WorkerId) -> Result<WorkerTurnGuard, WorkerUnavailable> {
        let _selection = self.admission()?;
        let worker = self.worker(id)?;
        worker.sender()?;
        worker.reserve_turn()
    }

    pub fn reserve_realtime(&self) -> Result<WorkerRealtimeGuard, WorkerUnavailable> {
        let _selection = self.admission()?;
        for worker in self.workers.iter() {
            if worker.is_running()
                && let Ok(guard) = worker.state.reserve_realtime(worker.id())
            {
                return Ok(guard);
            }
        }
        Err(self.no_running_worker_error())
    }

    pub fn realtime_sender(
        &self,
        guard: &WorkerRealtimeGuard,
    ) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        let _selection = self.admission()?;
        let worker = self.worker(guard.worker)?;
        if !Arc::ptr_eq(&worker.state, &guard.state) {
            return Err(WorkerUnavailable::Unknown {
                worker: guard.worker,
                pool_size: self.workers.len(),
            });
        }
        if worker.state.health() != WorkerHealth::Healthy {
            return Err(WorkerUnavailable::Stopped(guard.worker));
        }
        lock(&worker.commands)
            .clone()
            .ok_or(WorkerUnavailable::Stopped(guard.worker))
    }

    fn no_running_worker_error(&self) -> WorkerUnavailable {
        if let Some(worker) = self.workers.iter().find(|worker| worker.is_running()) {
            return WorkerUnavailable::Busy(worker.id());
        }
        self.workers
            .iter()
            .find(|worker| worker.state.health() == WorkerHealth::Failed)
            .map_or(WorkerUnavailable::Stopped(WorkerId::PRIMARY), |worker| {
                WorkerUnavailable::Failed(worker.id())
            })
    }

    /// The pool's first worker, which every non-session command goes to.
    #[cfg(any(test, feature = "test-support"))]
    pub fn primary(&self) -> &Arc<WorkerHandle> {
        self.workers
            .first()
            .expect("worker pool is constructed with at least one worker")
    }

    pub fn worker(&self, id: WorkerId) -> Result<&Arc<WorkerHandle>, WorkerUnavailable> {
        self.workers
            .get(id.index())
            .filter(|worker| worker.id() == id)
            .ok_or(WorkerUnavailable::Unknown {
                worker: id,
                pool_size: self.len(),
            })
    }

    /// A sender for the worker that owns a session's state.
    pub fn sender_for(
        &self,
        id: WorkerId,
    ) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        let _selection = self.admission()?;
        self.worker(id)?.sender()
    }

    /// A sender for the worker that serves commands bound to no session.
    pub fn primary_sender(&self) -> Result<mpsc::Sender<DriverCommand>, WorkerUnavailable> {
        self.sender_for(WorkerId::PRIMARY)
    }

    pub fn statuses(&self) -> Vec<WorkerStatusSnapshot> {
        self.workers.iter().map(|worker| worker.status()).collect()
    }

    pub fn exit_witnesses(&self) -> Vec<WorkerExitWitness> {
        self.workers
            .iter()
            .map(|handle| WorkerExitWitness {
                handle: Arc::downgrade(handle),
                state: Arc::downgrade(&handle.state),
            })
            .collect()
    }
    pub fn bind_stopping(&self, flag: Arc<std::sync::atomic::AtomicBool>) -> anyhow::Result<()> {
        for worker in self.workers.iter() {
            worker.bind_stopping(flag.clone())?;
        }
        Ok(())
    }
    /// Shut down and join every worker in the pool.
    ///
    /// **Blocking**, and idempotent, with the same contract as
    /// [`WorkerHandle::shutdown`].
    pub fn shutdown(&self) {
        self.request_shutdown();
        self.join_shutdown();
    }
    pub fn request_shutdown(&self) {
        {
            let mut admission = lock(&self.selection);
            *admission = PoolAdmission::Stopping;
            // Withdraw the entire pool under the same lock used for every
            // reservation/sender lookup, before any potentially long join.
            for worker in self.workers.iter() {
                worker.request_shutdown();
            }
        }
    }
    pub fn join_shutdown(&self) {
        for worker in self.workers.iter() {
            worker.join_shutdown();
        }
    }
}

/// A worker lock is only ever held across a `take`, a `clone`, or the join
/// itself, so a poisoned lock carries state that is still sound to act on:
/// refusing to shut a worker down because an unrelated thread panicked would
/// leak the engine instead of destroying it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn await_initialization<Ready, Error>(
    ready_rx: std_mpsc::Receiver<Result<Ready, WorkerStartError<Error>>>,
    join: thread::JoinHandle<()>,
) -> Result<(thread::JoinHandle<()>, Ready), WorkerStartError<Error>> {
    match ready_rx.recv() {
        Ok(Ok(ready)) => Ok((join, ready)),
        Ok(Err(error)) => {
            let _ = join.join();
            Err(error)
        }
        Err(_) => match join.join() {
            Ok(()) => Err(WorkerStartError::InitializationChannelClosed),
            Err(payload) => Err(WorkerStartError::InitializationPanicked(panic_message(
                payload,
            ))),
        },
    }
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

#[cfg(test)]
mod tests {
    use std::{
        convert::Infallible,
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::*;

    struct DropThread(std_mpsc::SyncSender<thread::ThreadId>);

    impl Drop for DropThread {
        fn drop(&mut self) {
            let _ = self.0.send(thread::current().id());
        }
    }

    /// Spawn a worker whose "engine" is a counter, so a test can prove the
    /// thread ran and exited without loading a model.
    fn counting_worker(
        counter: Arc<AtomicUsize>,
    ) -> (Arc<WorkerHandle>, mpsc::Sender<DriverCommand>) {
        let (commands, mut rx) = mpsc::channel(4);
        let (worker, ()) = WorkerHandle::spawn(
            WorkerId::PRIMARY,
            "worker-test".to_string(),
            commands.clone(),
            || Ok::<_, Infallible>(((), ())),
            move |()| {
                while let Some(command) = rx.blocking_recv() {
                    if matches!(command, DriverCommand::Shutdown) {
                        break;
                    }
                    counter.fetch_add(1, Ordering::SeqCst);
                }
                counter.fetch_add(100, Ordering::SeqCst);
            },
        )
        .expect("spawn counting worker");
        (worker, commands)
    }

    #[test]
    fn callback_occupancy_is_visible_and_clears_after_unwind() {
        let (commands, _rx) = mpsc::channel(1);
        let (enter, entered) = std_mpsc::sync_channel(0);
        let (resume, wait) = std_mpsc::sync_channel(0);
        let (worker, ()) = WorkerHandle::spawn(
            WorkerId::PRIMARY,
            "callback-test".to_owned(),
            commands,
            || Ok::<_, Infallible>(((), ())),
            move |()| {
                let result = panic::catch_unwind(|| {
                    event_callback(|| {
                        enter.send(()).unwrap();
                        wait.recv_timeout(std::time::Duration::from_secs(5))
                            .unwrap();
                        panic!("injected delivery failure");
                    })
                });
                assert!(result.is_err());
            },
        )
        .unwrap();
        entered
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(worker.status().active_callbacks, 1);
        resume.send(()).unwrap();
        worker.shutdown();
        assert_eq!(worker.status().active_callbacks, 0);
        assert_eq!(worker.status().health, WorkerHealth::Stopped);
    }

    #[test]
    fn shutdown_joins_the_worker_thread_and_is_idempotent() {
        let counter = Arc::new(AtomicUsize::new(0));
        let (worker, extra_sender) = counting_worker(Arc::clone(&counter));
        drop(extra_sender);

        assert!(worker.is_running());
        assert!(!worker.is_joined());

        worker.shutdown();
        assert!(worker.is_joined(), "shutdown must join the worker thread");
        assert!(!worker.is_running());
        assert_eq!(
            counter.load(Ordering::SeqCst),
            100,
            "the worker loop must have returned before shutdown did",
        );

        // Second and third calls are no-ops rather than a double join panic.
        worker.shutdown();
        worker.shutdown();
        assert!(worker.is_joined());
    }

    #[test]
    fn a_stopped_worker_reports_a_stopped_driver() {
        let counter = Arc::new(AtomicUsize::new(0));
        let (worker, extra_sender) = counting_worker(counter);
        drop(extra_sender);
        worker.shutdown();

        let error = worker.sender().expect_err("a stopped worker has no sender");
        assert_eq!(error, WorkerUnavailable::Stopped(WorkerId::PRIMARY));
        assert_eq!(
            error.to_string(),
            "engine driver stopped for worker 0; reload the model before submitting another request"
        );
    }

    /// An implicit drop requests shutdown without joining the worker thread:
    /// dropping the handle returns immediately while the worker is still
    /// finishing in-flight work, and once unblocked the worker observes the
    /// shutdown signal and exits on its own thread even if a caller still holds
    /// a cloned sender.
    #[test]
    fn dropping_a_handle_closes_the_channel_without_joining() {
        let counter = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = std_mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std_mpsc::sync_channel::<()>(1);
        let (commands, mut rx) = mpsc::channel(4);
        let worker_counter = Arc::clone(&counter);
        let (worker, ()) = WorkerHandle::spawn(
            WorkerId::PRIMARY,
            "worker-drop-test".to_string(),
            commands.clone(),
            || Ok::<_, Infallible>(((), ())),
            move |()| {
                let _ = entered_tx.send(());
                let _ = release_rx.recv_timeout(std::time::Duration::from_secs(5));
                while let Some(command) = rx.blocking_recv() {
                    if matches!(command, DriverCommand::Shutdown) {
                        break;
                    }
                    worker_counter.fetch_add(1, Ordering::SeqCst);
                }
                worker_counter.fetch_add(100, Ordering::SeqCst);
            },
        )
        .expect("spawn gated worker");
        drop(commands);
        entered_rx.recv().expect("worker entered its loop");

        let sender = worker.sender().expect("worker is running");
        let exit = WorkerExitWitness {
            handle: Arc::downgrade(&worker),
            state: Arc::downgrade(&worker.state),
        };

        // Implicit drop must return without joining the blocked worker.
        drop(worker);
        assert!(exit.is_detached());
        assert!(!exit.is_complete());
        assert_eq!(counter.load(Ordering::SeqCst), 0);

        // Unblock the worker while `sender` is still held: Drop's shutdown
        // request wakes it and lets it exit on its own thread.
        release_tx.send(()).expect("release worker");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while counter.load(Ordering::SeqCst) != 100 || !exit.is_complete() {
            assert!(
                std::time::Instant::now() < deadline,
                "worker must exit on its own thread after handle drop",
            );
            thread::sleep(std::time::Duration::from_millis(5));
        }
        drop(sender);
    }

    #[test]
    fn a_pool_of_one_routes_by_worker_id() {
        let (commands, _rx) = mpsc::channel(1);
        let pool = WorkerPool::single(WorkerHandle::detached(WorkerId::PRIMARY, commands));

        assert_eq!(pool.len(), 1);
        let reservation = pool
            .reserve_session_placement()
            .expect("the primary worker accepts sessions");
        assert_eq!(reservation.worker(), WorkerId::PRIMARY);
        reservation.commit().unwrap().persist();
        assert!(pool.sender_for(WorkerId::PRIMARY).is_ok());

        let error = pool
            .sender_for(WorkerId::new(1))
            .expect_err("a pool of one has no second worker");
        assert_eq!(
            error,
            WorkerUnavailable::Unknown {
                worker: WorkerId::new(1),
                pool_size: 1,
            }
        );
        assert_eq!(
            error.to_string(),
            "engine worker 1 is not in this pool (1 worker(s) loaded)"
        );
    }

    fn detached_pool(size: usize) -> (WorkerPool, Vec<mpsc::Receiver<DriverCommand>>) {
        let mut receivers = Vec::with_capacity(size);
        let workers = (0..size)
            .map(|index| {
                let (commands, rx) = mpsc::channel(4);
                receivers.push(rx);
                WorkerHandle::detached(WorkerId::new(index), commands)
            })
            .collect();
        (
            WorkerPool::new(
                WorkerBacking::for_test(workers),
                ModelInstanceId::for_test(),
            ),
            receivers,
        )
    }

    #[test]
    fn realtime_reservation_excludes_other_work_and_releases_on_drop() {
        let (pool, _receivers) = detached_pool(2);
        let exclusive = pool.reserve_realtime().unwrap();
        assert_eq!(exclusive.worker(), WorkerId::new(0));
        assert!(matches!(
            pool.reserve_turn(WorkerId::new(0)),
            Err(WorkerUnavailable::Busy(_))
        ));
        assert!(matches!(
            pool.sender_for(WorkerId::new(0)),
            Err(WorkerUnavailable::Busy(_))
        ));
        assert!(pool.realtime_sender(&exclusive).is_ok());
        let (chosen, ordinary) = pool.reserve_stateless_turn().unwrap();
        assert_eq!(chosen, WorkerId::new(1));
        assert!(matches!(
            pool.reserve_realtime(),
            Err(WorkerUnavailable::Busy(_))
        ));
        drop(ordinary);
        let second = pool.reserve_realtime().unwrap();
        assert!(matches!(
            pool.reserve_stateless_turn(),
            Err(WorkerUnavailable::Busy(_))
        ));
        assert!(matches!(
            pool.reserve_session_placement(),
            Err(WorkerUnavailable::Busy(_))
        ));
        let (other, _other_receivers) = detached_pool(2);
        assert!(
            other.realtime_sender(&exclusive).is_err(),
            "a guard from another pool cannot authorize a same-numbered worker"
        );
        drop(exclusive);
        assert!(pool.reserve_turn(WorkerId::new(0)).is_ok());
        drop(second);
        assert_eq!(pool.statuses()[0].active_turns, 0);
    }

    #[test]
    fn realtime_reservation_does_not_strand_existing_persistent_sessions() {
        let (pool, _receivers) = detached_pool(1);
        let pending = pool.reserve_session_placement().unwrap();
        assert!(matches!(
            pool.reserve_realtime(),
            Err(WorkerUnavailable::Busy(_))
        ));
        let committed = pending.commit().unwrap();
        assert!(matches!(
            pool.reserve_realtime(),
            Err(WorkerUnavailable::Busy(_))
        ));
        drop(committed);
        assert!(pool.reserve_realtime().is_ok());
    }

    #[test]
    fn session_placement_is_least_loaded_with_lowest_id_ties() {
        let (pool, _receivers) = detached_pool(2);

        let first = pool.reserve_session_placement().unwrap();
        assert_eq!(first.worker(), WorkerId::new(0));
        first.commit().unwrap().persist();
        let second = pool.reserve_session_placement().unwrap();
        assert_eq!(second.worker(), WorkerId::new(1));
        second.commit().unwrap().persist();
        let tied = pool.reserve_session_placement().unwrap();
        assert_eq!(tied.worker(), WorkerId::new(0));
        drop(tied);

        let statuses = pool.statuses();
        assert_eq!(statuses[0].live_sessions, 1);
        assert_eq!(statuses[1].live_sessions, 1);
    }

    #[test]
    fn pending_session_reservations_participate_and_release_exactly() {
        let (pool, _receivers) = detached_pool(2);

        let pending = pool.reserve_session_placement().unwrap();
        assert_eq!(pending.worker(), WorkerId::new(0));
        let next = pool.reserve_session_placement().unwrap();
        assert_eq!(next.worker(), WorkerId::new(1));
        drop(pending);
        drop(next);

        assert_eq!(pool.statuses()[0].live_sessions, 0);
        assert_eq!(pool.statuses()[1].live_sessions, 0);
        assert_eq!(
            pool.reserve_session_placement().unwrap().worker(),
            WorkerId::new(0)
        );
    }

    #[test]
    fn stateless_turns_balance_and_cancellation_releases_counters() {
        let (pool, _receivers) = detached_pool(2);

        let (first_worker, first) = pool.reserve_stateless_turn().unwrap();
        let (second_worker, second) = pool.reserve_stateless_turn().unwrap();
        assert_eq!(first_worker, WorkerId::new(0));
        assert_eq!(second_worker, WorkerId::new(1));
        assert!(
            !pool
                .sender_for(first_worker)
                .unwrap()
                .same_channel(&pool.sender_for(second_worker).unwrap()),
            "different workers have distinct command loops and cannot share a continuous batch"
        );
        assert_eq!(pool.statuses()[0].active_turns, 1);
        assert_eq!(pool.statuses()[1].active_turns, 1);

        drop(first);
        assert_eq!(
            pool.reserve_stateless_turn().unwrap().0,
            WorkerId::new(0),
            "a cancelled turn must return its worker to the least-loaded set"
        );
        drop(second);
        assert_eq!(pool.statuses()[1].active_turns, 0);
    }

    #[test]
    fn failure_is_atomic_with_session_commit_and_stale_release() {
        let (pool, _receivers) = detached_pool(1);
        let worker = Arc::clone(pool.primary());
        let pending = pool.reserve_session_placement().unwrap();
        let turn = pool.reserve_turn(WorkerId::PRIMARY).unwrap();

        worker.state.mark_failed();

        assert!(matches!(
            pending.commit(),
            Err(WorkerUnavailable::Failed(WorkerId::PRIMARY))
        ));
        drop(turn);
        worker.session_close_accounting().session_closed();
        let status = worker.status();
        assert_eq!(status.health, WorkerHealth::Failed);
        assert_eq!(status.live_sessions, 0);
        assert_eq!(status.active_turns, 0);
    }

    #[test]
    fn shutting_down_a_pool_stops_every_worker() {
        let counter = Arc::new(AtomicUsize::new(0));
        let (worker, extra_sender) = counting_worker(Arc::clone(&counter));
        drop(extra_sender);
        let pool = WorkerPool::single(worker);

        pool.shutdown();

        assert_eq!(counter.load(Ordering::SeqCst), 100);
        assert!(matches!(
            pool.primary_sender(),
            Err(WorkerUnavailable::Stopped(WorkerId::PRIMARY))
        ));
        pool.shutdown();
    }

    #[test]
    fn graceful_shutdown_clears_worker_counts() {
        let counter = Arc::new(AtomicUsize::new(0));
        let (worker, extra_sender) = counting_worker(counter);
        drop(extra_sender);
        let pool = WorkerPool::single(Arc::clone(&worker));
        pool.reserve_session_placement()
            .unwrap()
            .commit()
            .unwrap()
            .persist();
        let turn = pool.reserve_turn(WorkerId::PRIMARY).unwrap();

        pool.shutdown();

        let status = worker.status();
        assert_eq!(status.health, WorkerHealth::Stopped);
        assert_eq!(status.live_sessions, 0);
        assert_eq!(status.active_turns, 0);
        drop(turn);
    }

    #[test]
    fn pool_shutdown_drops_each_worker_state_on_its_owner_thread() {
        let caller = thread::current().id();
        let (dropped_tx, dropped_rx) = std_mpsc::sync_channel(2);
        let workers = (0..2)
            .map(|index| {
                let id = WorkerId::new(index);
                let (commands, mut rx) = mpsc::channel(1);
                let drop_tx = dropped_tx.clone();
                WorkerHandle::spawn(
                    id,
                    format!("drop-probe-{id}"),
                    commands,
                    move || Ok::<_, Infallible>((DropThread(drop_tx), ())),
                    move |_state| while rx.blocking_recv().is_some() {},
                )
                .expect("start drop-probe worker")
                .0
            })
            .collect();
        drop(dropped_tx);
        let pool = WorkerPool::new(
            WorkerBacking::for_test(workers),
            ModelInstanceId::for_test(),
        );

        pool.shutdown();

        let first = dropped_rx.recv().expect("first worker dropped");
        let second = dropped_rx.recv().expect("second worker dropped");
        assert_ne!(first, caller);
        assert_ne!(second, caller);
        assert_ne!(first, second, "each worker owns a distinct OS thread");
    }

    #[test]
    fn initialization_error_is_returned_after_the_worker_exits() {
        let caller_thread = thread::current().id();
        let (dropped_tx, dropped_rx) = std_mpsc::sync_channel(1);
        let (commands, _rx) = mpsc::channel(1);
        let error = WorkerHandle::spawn(
            WorkerId::PRIMARY,
            "worker-init-error".to_string(),
            commands,
            move || {
                let _partial_state = DropThread(dropped_tx);
                Err::<((), ()), _>("fixture initialization failed")
            },
            |()| panic!("a failed worker must not enter its run loop"),
        )
        .expect_err("initialization failure must be returned to the caller");

        assert!(matches!(
            &error,
            WorkerStartError::Initialization(message)
                if *message == "fixture initialization failed"
        ));
        assert_eq!(
            error.to_string(),
            "engine worker initialization failed: fixture initialization failed"
        );
        assert_ne!(
            dropped_rx
                .recv()
                .expect("failed initialization drops its partial owner"),
            caller_thread,
            "error cleanup must complete on the owner thread before spawn returns"
        );
    }

    #[test]
    fn initialization_panic_unwinds_on_the_worker_and_is_returned() {
        let caller_thread = thread::current().id();
        let (dropped_tx, dropped_rx) = std_mpsc::sync_channel(1);
        let (commands, _rx) = mpsc::channel(1);
        let error = WorkerHandle::spawn(
            WorkerId::PRIMARY,
            "worker-init-panic".to_string(),
            commands,
            move || -> Result<((), ()), Infallible> {
                let _partial_state = DropThread(dropped_tx);
                panic!("fixture initializer panicked");
            },
            |()| panic!("a panicked worker must not enter its run loop"),
        )
        .expect_err("initialization panic must be returned to the caller");

        assert!(matches!(
            error,
            WorkerStartError::InitializationPanicked(ref message)
                if message == "fixture initializer panicked"
        ));
        assert_ne!(
            dropped_rx
                .recv()
                .expect("partial initialization state must be dropped"),
            caller_thread,
            "partial state must unwind on the worker thread",
        );
    }

    #[test]
    fn invalid_thread_configuration_is_returned_as_startup_failure() {
        let (commands, _rx) = mpsc::channel(1);
        let error = WorkerHandle::spawn(
            WorkerId::PRIMARY,
            "invalid\0worker-name".to_string(),
            commands,
            || Ok::<_, Infallible>(((), ())),
            |()| {},
        )
        .expect_err("a thread name containing NUL cannot be started");

        assert!(
            matches!(&error, WorkerStartError::ThreadSpawn(_)),
            "unexpected startup error: {error}"
        );
    }

    #[test]
    fn closed_initialization_channel_is_not_reported_as_ready() {
        let (ready_tx, ready_rx) =
            std_mpsc::sync_channel::<Result<(), WorkerStartError<Infallible>>>(1);
        drop(ready_tx);
        let join = thread::spawn(|| {});

        let error = await_initialization(ready_rx, join)
            .expect_err("a worker that never handshakes is not ready");

        assert!(matches!(
            error,
            WorkerStartError::InitializationChannelClosed
        ));
    }
}

#[cfg(all(test, feature = "native-backend"))]
mod exit_witness_tests {
    use super::*;
    struct HeldCapture {
        reached: std_mpsc::SyncSender<()>,
        release: std_mpsc::Receiver<()>,
        _backing: Arc<Vec<u8>>,
    }
    impl Drop for HeldCapture {
        fn drop(&mut self) {
            self.reached.send(()).unwrap();
            self.release
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
        }
    }
    #[test]
    fn failed_ready_waits_for_native_state_queue_and_unused_run_capture_drop() {
        let state = Arc::new(WorkerState::new());
        let observed = state.clone();
        let (ready, receiver) = std_mpsc::sync_channel(1);
        drop(receiver);
        let (reached, reached_rx) = std_mpsc::sync_channel(1);
        let (release, release_rx) = std_mpsc::sync_channel(1);
        let backing = Arc::new(vec![1u8; 1024]);
        let weak_capture = Arc::downgrade(&backing);
        let capture = HeldCapture {
            reached,
            release: release_rx,
            _backing: backing,
        };
        let payload = Arc::new(vec![2u8; 2048]);
        let weak_payload = Arc::downgrade(&payload);
        let (send, queue) = std_mpsc::channel();
        send.send(payload).unwrap();
        drop(send);
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let owner = thread::spawn(move || {
            run_worker_thread(
                state,
                WorkerId::PRIMARY,
                ready,
                move || {
                    let engine = nxrt_engine::Engine::from_dir(
                        &root,
                        nxrt_engine::EngineConfig {
                            decode_backend: nxrt_engine::EngineDecodeBackend::Native,
                            native_device: Some(nxrt_engine::NativeDecodeDevice::Cpu),
                            ..Default::default()
                        },
                    )?;
                    Ok::<_, anyhow::Error>(((engine, queue), ()))
                },
                move |_state| {
                    drop(capture);
                    panic!("abandoned ready receiver must never run");
                },
            )
        });
        reached_rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        assert!(
            weak_payload.upgrade().is_none(),
            "queued actual backing survives state drop"
        );
        assert!(weak_capture.upgrade().is_some());
        assert!(
            !*observed.exited.borrow(),
            "unused run closure still owns backing"
        );
        release.send(()).unwrap();
        owner.join().unwrap();
        assert!(weak_capture.upgrade().is_none());
        assert!(
            *observed.exited.borrow(),
            "completion survives an external state observer"
        );
    }
}
