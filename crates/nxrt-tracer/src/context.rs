//! The shared [`TraceContext`] and its RAII [`SpanGuard`] (§48.3 / §48.5).
//!
//! A [`TraceContext`] is the single instrumentation handle both the runtime and
//! genai layers hold. It bundles a shared [`TraceClock`], a
//! [`TraceSessionId`], the output [`collector`](TraceCollector), the default
//! [`TraceFormat`], and a [`TraceVerbosity`]. It is cheap to
//! [`clone`](Clone) (everything is behind an [`Arc`]) so the *same* context —
//! and therefore the *same* timeline and sink — can be handed to multiple
//! layers (§48.5).
//!
//! ## Enabled / disabled cost
//!
//! A context carries an atomic enable flag. When disabled — as with
//! [`TraceContext::noop`] — every entry point is a single relaxed atomic load
//! followed by an early return: **no clock read, no allocation, no lock, no
//! collector call**. In particular the metadata helpers check the flag
//! *before* converting their `impl Into<String>` arguments, so a disabled
//! context never allocates a name string. Production code can leave a disabled
//! context wired in at negligible cost and flip it on only when profiling.

use crate::args::{ARG_SOURCE, Args};
use crate::clock::{TraceClock, TraceSessionId};
use crate::collector::{MemoryCollector, NoopCollector, TraceCollector};
use crate::error::Result;
use crate::event::{TraceEvent, TracePhase};
use crate::format::{TraceFormat, TraceVerbosity};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

struct ActiveSpan {
    args: Weak<Mutex<Args>>,
    context: Weak<Inner>,
}
thread_local! {
    static ACTIVE_SPANS: RefCell<Vec<ActiveSpan>> = const { RefCell::new(Vec::new()) };
}

/// The process-wide ambient context, installed by whoever turns tracing on.
///
/// Thread-local span state cannot reach a worker thread: when a kernel fans a
/// node out over a thread pool, the pool's threads have no active span and no
/// way to obtain a [`TraceContext`] short of threading one through every kernel
/// signature. An execution provider therefore needs *some* ambient handle to
/// open spans on its own worker lanes. This is that handle.
static GLOBAL_CONTEXT: Mutex<Option<TraceContext>> = Mutex::new(None);
/// Fast path for [`global_context`] so the common (untraced) case never locks.
static GLOBAL_CONTEXT_SET: AtomicBool = AtomicBool::new(false);

/// Install the ambient [`TraceContext`] returned by [`global_context`].
///
/// Call once when tracing is enabled, before the traced work starts. Passing
/// `None` clears it, which callers should do when a traced run ends so a later
/// untraced run does not keep recording.
pub fn set_global_context(context: Option<TraceContext>) {
    let set = context.is_some();
    *GLOBAL_CONTEXT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = context;
    GLOBAL_CONTEXT_SET.store(set, Ordering::Release);
}

/// The ambient [`TraceContext`], if tracing has been turned on.
///
/// Returns `None` on the untraced path after a single relaxed atomic load, so
/// worker-lane instrumentation costs nothing when tracing is off.
#[must_use]
#[inline]
pub fn global_context() -> Option<TraceContext> {
    if !GLOBAL_CONTEXT_SET.load(Ordering::Acquire) {
        return None;
    }
    GLOBAL_CONTEXT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Whether the current thread has an active tracing span.
///
/// This is a cheap thread-local check with no allocation, locking, or argument
/// construction, intended for guarding optional hot-path instrumentation.
#[must_use]
#[inline]
pub fn tracing_active() -> bool {
    ACTIVE_SPANS.with(|spans| !spans.borrow().is_empty())
}

/// The innermost live span's context on this thread, without consulting the
/// process-global worker context. Same-thread child instrumentation therefore
/// retains the parent's collector, clock and session even for session-local
/// tracing. No active span means no context; there is no ambient fallback.
#[must_use]
#[inline]
pub fn current_context() -> Option<TraceContext> {
    ACTIVE_SPANS.with(|spans| {
        let mut spans = spans.borrow_mut();
        loop {
            let live = spans.last().and_then(|active| {
                active
                    .args
                    .upgrade()
                    .and_then(|_args| active.context.upgrade())
            });
            match live {
                Some(inner) => return Some(TraceContext { inner }),
                None if !spans.is_empty() => {
                    spans.pop();
                }
                None => return None,
            }
        }
    })
}

fn current_span_args() -> Option<Arc<Mutex<Args>>> {
    ACTIVE_SPANS.with(|spans| {
        let mut spans = spans.borrow_mut();
        loop {
            match spans.last().and_then(|active| active.args.upgrade()) {
                Some(active) => break Some(active),
                None if !spans.is_empty() => {
                    spans.pop();
                }
                None => break None,
            }
        }
    })
}

/// Merge metadata into the innermost active span on the current thread.
///
/// Kernel implementations use this to enrich the executor-created operation
/// span without needing a tracing handle in the kernel ABI. This is a no-op
/// when no enabled span is active.
pub fn annotate_current_span(args: Args) {
    annotate_current_span_with(|| args);
}

/// Lazily build and merge metadata into the current thread's active span.
///
/// `build_args` is not called when no span is active, so callers can put shape
/// scans and metric calculations inside the closure without disabled-path cost.
pub fn annotate_current_span_with(build_args: impl FnOnce() -> Args) {
    let Some(active) = current_span_args() else {
        return;
    };
    let args = build_args();
    active
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .merge(args);
}

struct Inner {
    enabled: AtomicBool,
    clock: Arc<TraceClock>,
    session_id: TraceSessionId,
    collector: Arc<dyn TraceCollector>,
    format: TraceFormat,
    /// Stored as an integer so it can be changed while tracing is live — an
    /// interactive session turns detail up and down between turns.
    verbosity: AtomicU8,
    pid: u64,
}

/// The shared tracing context (§48.3).
///
/// See the [module docs](crate::context) for the clone semantics and the
/// enabled/disabled cost model.
#[derive(Clone)]
pub struct TraceContext {
    inner: Arc<Inner>,
}

impl TraceContext {
    /// Build an **enabled** context around an explicit collector and format.
    ///
    /// Share `collector` (via [`Arc`]) if you also need typed access to it —
    /// e.g. keep an `Arc<MemoryCollector>` to read events back while also
    /// passing it here as `Arc<dyn TraceCollector>`.
    #[must_use]
    pub fn with_collector(collector: Arc<dyn TraceCollector>, format: TraceFormat) -> Self {
        Self {
            inner: Arc::new(Inner {
                enabled: AtomicBool::new(true),
                clock: Arc::new(TraceClock::new()),
                session_id: TraceSessionId::next(),
                collector,
                format,
                verbosity: AtomicU8::new(TraceVerbosity::default().as_u8()),
                pid: crate::process_id(),
            }),
        }
    }

    /// A **disabled**, zero-overhead context backed by a [`NoopCollector`]
    /// (§48.3). Nothing is recorded until [`set_enabled(true)`](TraceContext::set_enabled).
    ///
    /// This allocates only the small shared `Inner` once; the hot path is a
    /// single relaxed atomic load.
    #[must_use]
    pub fn noop() -> Self {
        Self {
            inner: Arc::new(Inner {
                enabled: AtomicBool::new(false),
                clock: Arc::new(TraceClock::new()),
                session_id: TraceSessionId::next(),
                collector: Arc::new(NoopCollector),
                format: TraceFormat::ChromeJson,
                verbosity: AtomicU8::new(TraceVerbosity::default().as_u8()),
                pid: crate::process_id(),
            }),
        }
    }

    /// Build an enabled context backed by a fresh [`MemoryCollector`], returning
    /// both the context and a shared handle to the collector so callers can read
    /// events back or export them.
    ///
    /// Defaults to [`TraceFormat::ChromeJson`].
    #[must_use]
    pub fn in_memory() -> (Self, Arc<MemoryCollector>) {
        let collector = Arc::new(MemoryCollector::new());
        let ctx = Self::with_collector(collector.clone(), TraceFormat::ChromeJson);
        (ctx, collector)
    }

    /// Set the default output format, consuming and returning the context for
    /// chaining. No-op if the context is shared (other clones keep the old
    /// format); call before cloning.
    #[must_use]
    pub fn with_format(mut self, format: TraceFormat) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            inner.format = format;
        }
        self
    }

    /// Set the capture verbosity, consuming and returning the context for
    /// chaining. No-op if the context is already shared.
    #[must_use]
    pub fn with_verbosity(self, verbosity: TraceVerbosity) -> Self {
        self.set_verbosity(verbosity);
        self
    }

    /// Change the capture verbosity. Safe to call while tracing is live and
    /// from any thread; shared clones see the new level.
    pub fn set_verbosity(&self, verbosity: TraceVerbosity) {
        self.inner
            .verbosity
            .store(verbosity.as_u8(), Ordering::Relaxed);
    }

    /// Whether recording is currently enabled.
    #[must_use]
    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.inner.enabled.load(Ordering::Relaxed)
    }

    /// Enable or disable recording. Cheap and safe to toggle from any thread.
    pub fn set_enabled(&self, enabled: bool) {
        self.inner.enabled.store(enabled, Ordering::Relaxed);
    }

    /// The session id stamped onto this context.
    #[must_use]
    pub fn session_id(&self) -> TraceSessionId {
        self.inner.session_id
    }

    /// The default output format.
    #[must_use]
    pub fn format(&self) -> TraceFormat {
        self.inner.format
    }

    /// The capture verbosity.
    #[must_use]
    pub fn verbosity(&self) -> TraceVerbosity {
        TraceVerbosity::from_u8(self.inner.verbosity.load(Ordering::Relaxed))
    }

    /// The shared clock.
    #[must_use]
    pub fn clock(&self) -> &Arc<TraceClock> {
        &self.inner.clock
    }

    /// The shared output collector.
    #[must_use]
    pub fn collector(&self) -> &Arc<dyn TraceCollector> {
        &self.inner.collector
    }

    /// The process id stamped onto every event from this context.
    #[must_use]
    pub fn pid(&self) -> u64 {
        self.inner.pid
    }

    /// The stable lane id assigned to the current OS thread.
    ///
    /// Process-wide rather than per-context ([`crate::thread_lane_id`]): a
    /// context that numbered its own threads from zero would put a thread on a
    /// different lane than another sink gave it, so one thread would show up as
    /// two and two as one.
    #[must_use]
    pub fn current_tid(&self) -> u64 {
        crate::thread_lane_id()
    }

    /// Flush the underlying collector, persisting any buffered events.
    ///
    /// # Errors
    ///
    /// Propagates any [`TracerError`](crate::TracerError) from the collector
    /// (e.g. a file write failure, with the path named).
    pub fn flush(&self) -> Result<()> {
        self.inner.collector.flush()
    }

    /// Emit an already-built event to the collector, honouring the enable flag.
    pub fn emit(&self, event: &TraceEvent) {
        if !self.is_enabled() {
            return;
        }
        self.inner.collector.emit(event);
    }

    /// Record a complete (`"X"`) event that started at `start` and lasted
    /// `dur`. No-op when the context is disabled.
    ///
    /// Use this when you already have explicit timing. For scoped timing,
    /// prefer [`span`](TraceContext::span), which measures duration for you.
    pub fn complete(
        &self,
        name: impl Into<String>,
        cat: impl Into<String>,
        start: Instant,
        dur: Duration,
        args: Option<Args>,
    ) {
        if !self.is_enabled() {
            return;
        }
        let tid = self.current_tid();
        let event = TraceEvent {
            name: name.into(),
            cat: cat.into(),
            ph: TracePhase::Complete,
            ts: self.inner.clock.micros_at(start),
            dur: Some(dur.as_micros() as u64),
            pid: self.inner.pid,
            tid,
            scope: None,
            args: args.map(Args::into_value),
        };
        self.inner.collector.emit(&event);
    }

    /// Record an instant (`"i"`) event at the current time with thread scope.
    /// No-op when the context is disabled.
    pub fn instant(&self, name: impl Into<String>, cat: impl Into<String>, args: Option<Args>) {
        if !self.is_enabled() {
            return;
        }
        let ts = self.inner.clock.now_micros();
        let tid = self.current_tid();
        let event = TraceEvent {
            name: name.into(),
            cat: cat.into(),
            ph: TracePhase::Instant,
            ts,
            dur: None,
            pid: self.inner.pid,
            tid,
            scope: Some('t'),
            args: args.map(Args::into_value),
        };
        self.inner.collector.emit(&event);
    }

    /// Open a scoped span. The returned [`SpanGuard`] records a complete event
    /// covering its lifetime when it is dropped (or [`finish`](SpanGuard::finish)ed).
    ///
    /// When the context is disabled the guard is inert: it holds no owned
    /// strings and does nothing on drop.
    ///
    /// The span records the source location that opened it, as a `source` arg.
    /// This is free: `#[track_caller]` resolves the location at compile time to
    /// a `&'static` the caller already passes, so nothing is captured, walked
    /// or symbolised at run time. Measured at 0.3ns against 5.1us for an
    /// unresolved runtime backtrace and 26.7us for a symbolised one — which is
    /// why a full stack is not recorded here: it would cost far more than the
    /// work most spans measure.
    #[track_caller]
    pub fn span(&self, name: impl Into<String>, cat: impl Into<String>) -> SpanGuard {
        if !self.is_enabled() {
            return SpanGuard::inert();
        }
        let args = Arc::new(Mutex::new(Args::new()));
        ACTIVE_SPANS.with(|spans| {
            spans.borrow_mut().push(ActiveSpan {
                args: Arc::downgrade(&args),
                context: Arc::downgrade(&self.inner),
            })
        });
        SpanGuard {
            state: Some(SpanState {
                ctx: self.clone(),
                name: name.into(),
                cat: cat.into(),
                start: Instant::now(),
                args,
                location: Some(std::panic::Location::caller()),
            }),
        }
    }

    /// Emit a `process_name` metadata (`"M"`) event naming this process lane.
    /// No-op when disabled — and it does **not** allocate the name in that case.
    pub fn set_process_name(&self, name: impl Into<String>) {
        if !self.is_enabled() {
            return;
        }
        self.metadata("process_name", name.into());
    }

    /// Emit a `thread_name` metadata (`"M"`) event naming the current thread's
    /// lane. No-op when disabled — and it does **not** allocate the name in that
    /// case.
    pub fn set_thread_name(&self, name: impl Into<String>) {
        if !self.is_enabled() {
            return;
        }
        self.metadata("thread_name", name.into());
    }

    /// Emit a metadata event. Callers must have already checked the enable flag
    /// (so the disabled fast path never allocates a name string).
    fn metadata(&self, kind: &str, name: String) {
        let tid = self.current_tid();
        let args = Args::new().with("name", name);
        let event = TraceEvent {
            name: kind.to_string(),
            cat: "__metadata".to_string(),
            ph: TracePhase::Metadata,
            ts: 0,
            dur: None,
            pid: self.inner.pid,
            tid,
            scope: None,
            args: Some(args.into_value()),
        };
        self.inner.collector.emit(&event);
    }
}

impl std::fmt::Debug for TraceContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TraceContext")
            .field("enabled", &self.is_enabled())
            .field("session_id", &self.inner.session_id)
            .field("format", &self.inner.format)
            .field("verbosity", &self.inner.verbosity)
            .field("pid", &self.inner.pid)
            .finish()
    }
}

/// The live state of an enabled span. Absent for inert (disabled) guards.
struct SpanState {
    ctx: TraceContext,
    name: String,
    cat: String,
    start: Instant,
    args: Arc<Mutex<Args>>,
    /// Where this span was opened. A `&'static` fixed at compile time, so
    /// holding it costs nothing; it is formatted only when the span records.
    /// `None` for sites that suppressed it — see [`SpanGuard::without_source`].
    location: Option<&'static std::panic::Location<'static>>,
}

/// An RAII guard that records a complete event covering its lifetime.
///
/// Created by [`TraceContext::span`]. The event is recorded when the guard is
/// dropped, or eagerly via [`finish`](SpanGuard::finish). Attach metadata
/// before the guard ends with [`set_args`](SpanGuard::set_args) or the chaining
/// [`with_args`](SpanGuard::with_args).
///
/// An inert guard (produced when the context was disabled) owns nothing and
/// does nothing on drop.
#[must_use = "a SpanGuard records its span only while it is alive; drop it at the end of the region to time"]
pub struct SpanGuard {
    state: Option<SpanState>,
}

impl SpanGuard {
    /// An inert guard that records nothing.
    fn inert() -> Self {
        Self { state: None }
    }

    /// Attach args to the span, consuming and returning the guard for chaining.
    pub fn with_args(mut self, args: Args) -> Self {
        if let Some(state) = self.state.as_mut() {
            *state
                .args
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = args;
        }
        self
    }

    /// Attach or replace the span's args in place.
    pub fn set_args(&mut self, args: Args) {
        if let Some(state) = self.state.as_mut() {
            *state
                .args
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = args;
        }
    }

    /// Merge additional args into the span without discarding args already
    /// attached by code running inside the span.
    pub fn merge_args(&mut self, args: Args) {
        if let Some(state) = self.state.as_mut() {
            state
                .args
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .merge(args);
        }
    }

    /// The clock epoch-relative start timestamp of this span in microseconds,
    /// or `None` for an inert guard.
    #[must_use]
    pub fn start_ts(&self) -> Option<u64> {
        self.state
            .as_ref()
            .map(|state| state.ctx.inner.clock.micros_at(state.start))
    }

    /// Drop the recorded source location from this span.
    ///
    /// For a site that opens a very large number of spans from one line. The
    /// location is then the same string on every event and carries no
    /// information, while still costing bytes on each one — suppressing it on
    /// the executor's per-operator span cut a real trace by 22%. Only use this
    /// where the span already identifies itself some better way.
    pub fn without_source(mut self) -> Self {
        if let Some(state) = self.state.as_mut() {
            state.location = None;
        }
        self
    }

    /// Finish the span now, recording its event immediately instead of on drop.
    pub fn finish(mut self) {
        self.record();
    }

    fn record(&mut self) {
        if let Some(state) = self.state.take() {
            ACTIVE_SPANS.with(|spans| {
                let mut spans = spans.borrow_mut();
                if let Some(index) = spans.iter().rposition(|active| {
                    active
                        .args
                        .upgrade()
                        .is_some_and(|args| Arc::ptr_eq(&args, &state.args))
                }) {
                    spans.remove(index);
                }
            });
            let dur = state.start.elapsed();
            let args = state
                .args
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            let args = match state.location {
                Some(location) => args.with(
                    ARG_SOURCE,
                    format!("{}:{}", location.file(), location.line()),
                ),
                None => args,
            };
            state.ctx.complete(
                state.name,
                state.cat,
                state.start,
                dur,
                (!args.is_empty()).then_some(args),
            );
        }
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        self.record();
    }
}

#[cfg(test)]
mod current_context_tests {
    use super::*;

    #[test]
    fn local_parent_routes_children_to_its_own_collector_without_global_configuration() {
        assert!(current_context().is_none());
        let (context, collector) = TraceContext::in_memory();
        let parent = context.span("local parent", "test");
        current_context()
            .unwrap()
            .instant("local child", "test", None);
        drop(parent);
        assert!(current_context().is_none());
        assert_eq!(
            collector
                .events()
                .into_iter()
                .map(|event| event.name)
                .collect::<Vec<_>>(),
            ["local child", "local parent"]
        );
    }

    #[test]
    fn nested_contexts_restore_the_actual_parent_and_non_lifo_drop_keeps_the_inner() {
        let (outer, outer_events) = TraceContext::in_memory();
        let (inner, inner_events) = TraceContext::in_memory();
        let a = outer.span("outer", "test");
        let b = inner.span("inner", "test");
        current_context()
            .unwrap()
            .instant("inner child", "test", None);
        drop(b);
        current_context()
            .unwrap()
            .instant("restored outer child", "test", None);
        let c = inner.span("inner after restore", "test");
        drop(a); // Finish an older guard while the inner guard is still live.
        current_context()
            .unwrap()
            .instant("non-LIFO inner child", "test", None);
        drop(c);
        assert!(current_context().is_none());
        let outer_names: Vec<_> = outer_events
            .events()
            .into_iter()
            .map(|event| event.name)
            .collect();
        let inner_names: Vec<_> = inner_events
            .events()
            .into_iter()
            .map(|event| event.name)
            .collect();
        assert_eq!(outer_names, ["restored outer child", "outer"]);
        assert_eq!(
            inner_names,
            [
                "inner child",
                "inner",
                "non-LIFO inner child",
                "inner after restore"
            ]
        );
    }

    #[test]
    fn expired_span_entries_cannot_leave_an_ambient_context_behind() {
        let (context, _) = TraceContext::in_memory();
        let args = Arc::new(Mutex::new(Args::new()));
        ACTIVE_SPANS.with(|spans| {
            spans.borrow_mut().push(ActiveSpan {
                args: Arc::downgrade(&args),
                context: Arc::downgrade(&context.inner),
            })
        });
        drop(args); // Context remains alive; only the span's lifetime expired.
        assert!(current_context().is_none());
        assert!(!tracing_active());
    }
}
