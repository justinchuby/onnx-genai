//! Execution-side Prometheus observations. This authority outlives model unload
//! and transaction rollback; HTTP publication never creates compute events.

use std::{
    cell::RefCell,
    marker::PhantomData,
    rc::Rc,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub use nxrt_ep_api::offload::GlobalOffloadStats;

/// Process-wide activity from a provider's public offload telemetry.
/// The engine supplies a stable metric namespace independent of model names.
#[derive(Debug, Clone, Copy)]
pub struct ProviderOffloadStats {
    pub provider: &'static str,
    pub stats: GlobalOffloadStats,
}

/// Prefer the linked provider when present. Never add counters from different
/// implementations or trigger plugin discovery during observation.
#[must_use]
pub fn provider_offload_stats() -> Option<ProviderOffloadStats> {
    #[cfg(feature = "native-cuda")]
    let stats = nxrt_ep_cuda::global_offload_stats();
    #[cfg(not(feature = "native-cuda"))]
    let stats = nxrt_ep_api::abi::cuda_plugin::loaded_cuda_offload_stats()?;
    Some(ProviderOffloadStats {
        provider: "cuda",
        stats,
    })
}

/// Snapshot of the native CUDA backend's process-wide weight-offload counters.
#[derive(Clone, Copy, Debug, Default)]
pub struct CudaOffloadSnapshot {
    pub page_ins: u64,
    pub hits: u64,
    pub evictions: u64,
    pub materialize_ns: u64,
    pub htod_ns: u64,
    pub admit_sync_ns: u64,
    pub staging_fill_bytes: u64,
    pub staging_fill_regions: u64,
    pub staging_fill_calls: u64,
    pub materialize_fallback_calls: u64,
    pub htod_bytes: u64,
    pub vram_alloc_ns: u64,
    pub vram_free_ns: u64,
    pub budget_bytes: u64,
    pub peak_resident_bytes: u64,
    pub content_resident_bytes: u64,
    pub mapped_physical_bytes: u64,
    pub physical_owned_bytes: u64,
    pub zero_copy_bytes: u64,
    pub zero_copy_reads: u64,
    pub zero_copy_binds: u64,
    pub host_registered_bytes: u64,
    pub hit_bytes: u64,
    pub bypassed_page_ins: u64,
    pub bypassed_page_in_bytes: u64,
    pub vram_free_sync_ns: u64,
    pub pinned_alloc_calls: u64,
    pub pinned_reuses: u64,
    pub byte_hit_rate: Option<f64>,
    pub zero_copy_byte_hit_rate: Option<f64>,
    pub bypassed_byte_share: Option<f64>,
}

/// Read the native CUDA backend's current weight-offload counters.
///
/// Returns an all-zero snapshot when built without `native-cuda`.
pub fn cuda_offload_stats() -> CudaOffloadSnapshot {
    #[cfg(feature = "native-cuda")]
    {
        let stats = nxrt_ep_cuda::global_offload_stats();
        CudaOffloadSnapshot {
            page_ins: stats.page_ins,
            hits: stats.hits,
            evictions: stats.evictions,
            materialize_ns: stats.materialize_ns,
            htod_ns: stats.htod_ns,
            admit_sync_ns: stats.admit_sync_ns,
            staging_fill_bytes: stats.staging_fill_bytes,
            staging_fill_regions: stats.staging_fill_regions,
            staging_fill_calls: stats.staging_fill_calls,
            materialize_fallback_calls: stats.materialize_fallback_calls,
            htod_bytes: stats.htod_bytes,
            vram_alloc_ns: stats.vram_alloc_ns,
            vram_free_ns: stats.vram_free_ns,
            budget_bytes: stats.budget_bytes,
            peak_resident_bytes: stats.peak_resident_bytes,
            content_resident_bytes: stats.content_resident_bytes,
            mapped_physical_bytes: stats.mapped_physical_bytes,
            physical_owned_bytes: stats.physical_owned_bytes,
            zero_copy_bytes: stats.zero_copy_bytes,
            zero_copy_reads: stats.zero_copy_reads,
            zero_copy_binds: stats.zero_copy_binds,
            host_registered_bytes: stats.host_registered_bytes,
            hit_bytes: stats.hit_bytes,
            bypassed_page_ins: stats.bypassed_page_ins,
            bypassed_page_in_bytes: stats.bypassed_page_in_bytes,
            vram_free_sync_ns: stats.vram_free_sync_ns,
            pinned_alloc_calls: stats.pinned_alloc_calls,
            pinned_reuses: stats.pinned_reuses,
            byte_hit_rate: stats.byte_hit_rate(),
            zero_copy_byte_hit_rate: stats.zero_copy_byte_hit_rate(),
            bypassed_byte_share: stats.bypassed_byte_share(),
        }
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        CudaOffloadSnapshot::default()
    }
}

/// Reset the process-wide CUDA weight-offload measurement window.
///
/// No-op when built without `native-cuda`.
pub fn reset_cuda_offload_stats() {
    #[cfg(feature = "native-cuda")]
    nxrt_ep_cuda::reset_global_offload_stats();
}

/// Return the number of pinned weight keys and their total bytes.
///
/// Returns `(0, 0)` when built without `native-cuda`.
pub fn cuda_pinned_hot_set() -> (u64, u64) {
    #[cfg(feature = "native-cuda")]
    {
        nxrt_ep_cuda::pinned_hot_set()
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        (0, 0)
    }
}

/// One key in the process-wide CUDA weight-paging trace.
pub struct CudaWeightPagingKeySnapshot {
    pub key: u64,
    pub len: u64,
    pub reads: u64,
    pub hits: u64,
    pub retained_page_ins: u64,
    pub bypass_page_ins: u64,
}

/// Read the CUDA weight-paging trace in descending order of bypassed bytes.
///
/// Returns an empty list when built without `native-cuda`.
pub fn cuda_weight_paging_key_trace() -> Vec<CudaWeightPagingKeySnapshot> {
    #[cfg(feature = "native-cuda")]
    {
        nxrt_ep_cuda::weight_paging_key_trace()
            .into_iter()
            .map(|(key, row)| CudaWeightPagingKeySnapshot {
                key,
                len: row.len,
                reads: row.reads(),
                hits: row.hits,
                retained_page_ins: row.retained_page_ins,
                bypass_page_ins: row.bypass_page_ins,
            })
            .collect()
    }
    #[cfg(not(feature = "native-cuda"))]
    {
        Vec::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionClass {
    Prompt,
    Generation,
    Speculative,
    Multimodal,
    Unclassified,
    /// A surrounding batch owner observes this same provider call once.
    NestedBatch,
}
#[derive(Clone, Copy, Debug)]
pub struct ExecutedTokens(pub usize);
#[derive(Clone, Copy, Debug)]
pub struct SequenceLength(pub usize);
#[derive(Clone, Copy, Debug)]
pub struct ForwardRows(pub usize);
#[derive(Clone, Debug, Default)]
pub struct ExecutionSnapshot {
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub prompt_ns: u64,
    pub predicted_tokens: u64,
    pub predicted_ns: u64,
    pub ordinary_forwards: u64,
    pub maximum_context: u64,
    pub busy_slots: u64,
    pub draft_tokens: u64,
    pub accepted_tokens: u64,
    pub verification_steps: u64,
    /// Actual successful target-provider input rows under a verification guard, including seeds.
    pub verification_input_tokens: u64,
    pub accepted_positions: Vec<u64>,
    pub processing: u64,
    pub deferred: u64,
    pub unclassified_forwards: u64,
    pub incomplete_observations: u64,
    pub window_prompt_tokens: u64,
    pub window_prompt_ns: u64,
    pub window_generation_steps: u64,
    pub window_generation_ns: u64,
}
#[derive(Debug)]
pub struct ExecutionMetrics {
    state: Mutex<ExecutionSnapshot>,
    started: u64,
}
impl Default for ExecutionMetrics {
    fn default() -> Self {
        Self {
            state: Mutex::new(ExecutionSnapshot::default()),
            started: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        }
    }
}
fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
fn add(value: &mut u64, n: u64) {
    *value = value.saturating_add(n);
}
fn ns(value: Duration) -> u64 {
    value.as_nanos().min(u128::from(u64::MAX)) as u64
}
impl ExecutionMetrics {
    pub fn started_unix_seconds(&self) -> u64 {
        self.started
    }
    pub fn snapshot(&self) -> ExecutionSnapshot {
        lock(&self.state).clone()
    }
    /// One linearization point partitions rate windows between concurrent scrapes.
    pub fn scrape(&self) -> ExecutionSnapshot {
        let mut s = lock(&self.state);
        let result = s.clone();
        s.window_prompt_tokens = 0;
        s.window_prompt_ns = 0;
        s.window_generation_steps = 0;
        s.window_generation_ns = 0;
        result
    }
    pub fn queued(self: &Arc<Self>) -> ExecutionRequest {
        add(&mut lock(&self.state).deferred, 1);
        ExecutionRequest {
            core: Arc::new(RequestCore {
                metrics: Arc::clone(self),
                stage: Mutex::new(RequestStage::Queued),
            }),
        }
    }
}
/// Disabled ordinary engines execute normally. Only an explicitly enabled
/// collector creates worker-authority obligations for its request tickets.
#[derive(Clone, Debug, Default)]
pub enum ExecutionObservation {
    #[default]
    Disabled,
    Enabled(Arc<ExecutionMetrics>),
}
impl ExecutionObservation {
    pub fn enter_worker(&self) -> WorkerObservation {
        let context = match self {
            Self::Disabled => None,
            Self::Enabled(metrics) => Some(WorkerContext {
                metrics: Arc::clone(metrics),
                active: Arc::new(AtomicU64::new(0)),
                class: ExecutionClass::Unclassified,
                rate: None,
                verification: None,
            }),
        };
        let previous = CONTEXT.with(|current| current.replace(context));
        WorkerObservation {
            previous,
            _thread: PhantomData,
        }
    }
}
struct WorkerContext {
    metrics: Arc<ExecutionMetrics>,
    active: Arc<AtomicU64>,
    class: ExecutionClass,
    rate: Option<Arc<RateOwner>>,
    verification: Option<Arc<VerificationCore>>,
}
thread_local! {static CONTEXT:RefCell<Option<WorkerContext>>=const{RefCell::new(None)};}
struct VerificationCore {
    metrics: Arc<ExecutionMetrics>,
    remaining: Mutex<usize>,
}
/// Counts a verification round at the final successful provider execution,
/// before output extraction, KV bookkeeping, mirrors or sampling can fail.
pub(crate) struct VerificationObservation {
    authority: Option<Arc<ExecutionMetrics>>,
    previous: Option<Arc<VerificationCore>>,
    _thread: PhantomData<Rc<()>>,
}
pub(crate) fn verification(tokens: ExecutedTokens) -> VerificationObservation {
    let mut authority = None;
    let mut previous = None;
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow_mut().as_mut() {
            authority = Some(Arc::clone(&c.metrics));
            previous = c.verification.replace(Arc::new(VerificationCore {
                metrics: Arc::clone(&c.metrics),
                remaining: Mutex::new(tokens.0),
            }));
        }
    });
    VerificationObservation {
        authority,
        previous,
        _thread: PhantomData,
    }
}
impl Drop for VerificationObservation {
    fn drop(&mut self) {
        if let Some(authority) = &self.authority {
            CONTEXT.with(|c| {
                if let Some(c) = c.borrow_mut().as_mut() {
                    if Arc::ptr_eq(authority, &c.metrics) {
                        c.verification = self.previous.take();
                    } else {
                        add(&mut lock(&authority.state).incomplete_observations, 1);
                        add(&mut lock(&c.metrics.state).incomplete_observations, 1);
                    }
                }
            });
        }
    }
}
fn verified_provider(core: &Option<Arc<VerificationCore>>, tokens: ExecutedTokens) {
    if let Some(core) = core {
        let mut remaining = lock(&core.remaining);
        if *remaining > 0 {
            add(
                &mut lock(&core.metrics.state).verification_input_tokens,
                tokens.0 as u64,
            );
            if tokens.0 > *remaining {
                add(&mut lock(&core.metrics.state).incomplete_observations, 1);
            }
            *remaining = remaining.saturating_sub(tokens.0);
            if *remaining == 0 {
                add(&mut lock(&core.metrics.state).verification_steps, 1);
            }
        }
    }
}
#[derive(Default)]
struct RateWindow {
    ns: u64,
    steps: u64,
}
struct RateOwner {
    metrics: Arc<ExecutionMetrics>,
    pending: Mutex<RateWindow>,
}
impl Drop for RateOwner {
    fn drop(&mut self) {
        let pending = lock(&self.pending);
        let mut state = lock(&self.metrics.state);
        add(&mut state.window_generation_ns, pending.ns);
        add(&mut state.window_generation_steps, pending.steps);
    }
}
/// Owns one forward/selection transaction. It may be retained between workflow
/// nodes without leaving a thread-local binding installed across a scheduler yield.
/// Last-owner drop atomically flushes rate work, including zero-output failures.
#[derive(Clone)]
pub(crate) struct RateStepObservation {
    owner: Option<Arc<RateOwner>>,
    _thread: PhantomData<Rc<()>>,
}
pub(crate) struct RateStepBinding {
    authority: Option<Arc<ExecutionMetrics>>,
    previous: Option<Arc<RateOwner>>,
    _thread: PhantomData<Rc<()>>,
}
pub(crate) fn rate_step() -> RateStepObservation {
    let owner = CONTEXT.with(|c| {
        c.borrow().as_ref().map(|c| {
            Arc::new(RateOwner {
                metrics: Arc::clone(&c.metrics),
                pending: Mutex::new(RateWindow::default()),
            })
        })
    });
    RateStepObservation {
        owner,
        _thread: PhantomData,
    }
}
impl RateStepObservation {
    pub(crate) fn enter(&self) -> RateStepBinding {
        let mut authority = None;
        let mut previous = None;
        if let Some(owner) = &self.owner {
            CONTEXT.with(|c| {
                if let Some(c) = c.borrow_mut().as_mut() {
                    if Arc::ptr_eq(&owner.metrics, &c.metrics) {
                        authority = Some(Arc::clone(&c.metrics));
                        previous = c.rate.replace(Arc::clone(owner));
                    } else {
                        add(&mut lock(&owner.metrics.state).incomplete_observations, 1);
                        add(&mut lock(&c.metrics.state).incomplete_observations, 1);
                    }
                } else {
                    add(&mut lock(&owner.metrics.state).incomplete_observations, 1);
                }
            });
        }
        RateStepBinding {
            authority,
            previous,
            _thread: PhantomData,
        }
    }
}
impl Drop for RateStepBinding {
    fn drop(&mut self) {
        if let Some(authority) = &self.authority {
            CONTEXT.with(|c| {
                if let Some(c) = c.borrow_mut().as_mut() {
                    if Arc::ptr_eq(authority, &c.metrics) {
                        c.rate = self.previous.take();
                    } else {
                        add(&mut lock(&authority.state).incomplete_observations, 1);
                        add(&mut lock(&c.metrics.state).incomplete_observations, 1);
                    }
                }
            });
        }
    }
}
fn generation_work(metrics: &Arc<ExecutionMetrics>, rate: &Option<Arc<RateOwner>>, elapsed: u64) {
    if let Some(rate) = rate {
        add(&mut lock(&rate.pending).ns, elapsed);
    } else {
        add(&mut lock(&metrics.state).incomplete_observations, 1);
    }
}
pub struct WorkerObservation {
    previous: Option<WorkerContext>,
    _thread: PhantomData<Rc<()>>,
}
impl Drop for WorkerObservation {
    fn drop(&mut self) {
        CONTEXT.with(|c| {
            c.replace(self.previous.take());
        });
    }
}
pub struct PhaseObservation {
    previous: Option<(Arc<ExecutionMetrics>, ExecutionClass)>,
    _thread: PhantomData<Rc<()>>,
}
/// Apply an explicit caller task phase on the engine-owning worker.
pub fn phase_for_worker_command(class: ExecutionClass) -> PhaseObservation {
    phase(class)
}
pub(crate) fn prompt_if_unclassified() -> PhaseObservation {
    let current = CONTEXT.with(|c| {
        c.borrow()
            .as_ref()
            .map_or(ExecutionClass::Unclassified, |c| c.class)
    });
    phase(if current == ExecutionClass::Unclassified {
        ExecutionClass::Prompt
    } else {
        current
    })
}
pub(crate) fn phase(class: ExecutionClass) -> PhaseObservation {
    let previous = CONTEXT.with(|c| {
        c.borrow_mut().as_mut().map(|context| {
            (
                Arc::clone(&context.metrics),
                std::mem::replace(&mut context.class, class),
            )
        })
    });
    PhaseObservation {
        previous,
        _thread: PhantomData,
    }
}
impl Drop for PhaseObservation {
    fn drop(&mut self) {
        if let Some((authority, previous)) = self.previous.take() {
            CONTEXT.with(|c| {
                if let Some(context) = c.borrow_mut().as_mut() {
                    if Arc::ptr_eq(&authority, &context.metrics) {
                        context.class = previous;
                    } else {
                        add(&mut lock(&authority.state).incomplete_observations, 1);
                        add(&mut lock(&context.metrics.state).incomplete_observations, 1);
                    }
                }
            });
        }
    }
}
enum RequestStage {
    Queued,
    Running(Arc<AtomicU64>),
    Finished,
}
pub struct ExecutionRequest {
    core: Arc<RequestCore>,
}
struct RequestCore {
    metrics: Arc<ExecutionMetrics>,
    stage: Mutex<RequestStage>,
}
/// Non-owning runtime-only request identity. It cannot extend a queued/active
/// request's lifetime, but the scheduler can start exactly its admitted owner.
#[derive(Clone)]
pub struct ExecutionTicket {
    core: Weak<RequestCore>,
}
impl std::fmt::Debug for ExecutionTicket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ExecutionTicket")
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObservationError {
    MissingWorker,
    ForeignAuthority,
    RetiredRequest,
}
impl std::fmt::Display for ObservationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self{Self::MissingWorker=>"execution metrics request has no worker observation authority; install its server authority on the engine-owning worker",Self::ForeignAuthority=>"execution metrics request reached a foreign server authority; route it to its owning worker",Self::RetiredRequest=>"execution metrics request owner retired before scheduler admission; retain its owner until execution ends"})
    }
}
impl std::error::Error for ObservationError {}
impl ExecutionRequest {
    pub fn start(&self) -> Result<(), ObservationError> {
        self.core.start()
    }
    pub fn ticket(&self) -> ExecutionTicket {
        ExecutionTicket {
            core: Arc::downgrade(&self.core),
        }
    }
}
impl ExecutionTicket {
    pub(crate) fn finish(&self) {
        if let Some(core) = self.core.upgrade() {
            core.finish();
        }
    }
    pub(crate) fn start(&self) -> Result<(), ObservationError> {
        self.core
            .upgrade()
            .ok_or(ObservationError::RetiredRequest)?
            .start()
    }
}
impl RequestCore {
    fn start(&self) -> Result<(), ObservationError> {
        let active = CONTEXT.with(|c| {
            let context = c.borrow();
            let c = context.as_ref().ok_or(ObservationError::MissingWorker)?;
            if !Arc::ptr_eq(&self.metrics, &c.metrics) {
                add(&mut lock(&c.metrics.state).incomplete_observations, 1);
                return Err(ObservationError::ForeignAuthority);
            }
            Ok(Arc::clone(&c.active))
        });
        let active = match active {
            Ok(active) => active,
            Err(error) => {
                add(&mut lock(&self.metrics.state).incomplete_observations, 1);
                return Err(error);
            }
        };
        let mut stage = lock(&self.stage);
        if matches!(*stage, RequestStage::Finished) {
            return Err(ObservationError::RetiredRequest);
        }
        if let RequestStage::Running(owner) = &*stage {
            if !Arc::ptr_eq(owner, &active) {
                add(&mut lock(&self.metrics.state).incomplete_observations, 1);
                return Err(ObservationError::ForeignAuthority);
            }
            return Ok(());
        }
        let mut s = lock(&self.metrics.state);
        s.deferred = s.deferred.saturating_sub(1);
        add(&mut s.processing, 1);
        active.fetch_add(1, Ordering::Relaxed);
        *stage = RequestStage::Running(active);
        Ok(())
    }
}
impl RequestCore {
    fn finish(&self) {
        let mut stage = lock(&self.stage);
        let mut s = lock(&self.metrics.state);
        match &*stage {
            RequestStage::Queued => s.deferred = s.deferred.saturating_sub(1),
            RequestStage::Running(active) => {
                s.processing = s.processing.saturating_sub(1);
                active.fetch_sub(1, Ordering::Relaxed);
            }
            RequestStage::Finished => return,
        }
        *stage = RequestStage::Finished;
    }
}
impl Drop for RequestCore {
    fn drop(&mut self) {
        self.finish();
    }
}
/// Construct immediately before a real provider call; report only after it
/// succeeds, before fallible output parsing or external publication.
pub(crate) struct ForwardObservation {
    started: Instant,
    tokens: ExecutedTokens,
    context: SequenceLength,
    capture: Option<ForwardCapture>,
    _thread: PhantomData<Rc<()>>,
}
struct ForwardCapture {
    metrics: Arc<ExecutionMetrics>,
    class: ExecutionClass,
    active: u64,
    rows: ForwardRows,
    rate: Option<Arc<RateOwner>>,
    verification: Option<Arc<VerificationCore>>,
}
impl ForwardObservation {
    pub(crate) fn new(tokens: ExecutedTokens, context: SequenceLength, rows: ForwardRows) -> Self {
        let capture = CONTEXT.with(|c| {
            c.borrow().as_ref().map(|c| ForwardCapture {
                metrics: Arc::clone(&c.metrics),
                class: c.class,
                active: c.active.load(Ordering::Relaxed),
                rows,
                rate: c.rate.clone(),
                verification: c.verification.clone(),
            })
        });
        Self {
            started: Instant::now(),
            tokens,
            context,
            capture,
            _thread: PhantomData,
        }
    }
    pub(crate) fn completed(self) {
        let Some(ForwardCapture {
            metrics,
            class,
            active,
            rows,
            rate,
            verification,
        }) = self.capture
        else {
            return;
        };
        if class == ExecutionClass::NestedBatch {
            return;
        }
        let elapsed = ns(self.started.elapsed());
        verified_provider(&verification, self.tokens);
        if matches!(
            class,
            ExecutionClass::Generation | ExecutionClass::Speculative
        ) {
            generation_work(&metrics, &rate, elapsed);
        }
        let mut s = lock(&metrics.state);
        s.maximum_context = s.maximum_context.max(self.context.0 as u64);
        if active < rows.0 as u64 {
            add(&mut s.incomplete_observations, 1);
        }
        match class {
            ExecutionClass::Prompt => {
                add(&mut s.prompt_tokens, self.tokens.0 as u64);
                add(&mut s.prompt_ns, elapsed);
                add(&mut s.window_prompt_tokens, self.tokens.0 as u64);
                add(&mut s.window_prompt_ns, elapsed);
            }
            ExecutionClass::Generation | ExecutionClass::Speculative => {
                add(&mut s.predicted_ns, elapsed);
            }
            ExecutionClass::Multimodal => add(&mut s.incomplete_observations, 1),
            ExecutionClass::Unclassified => add(&mut s.unclassified_forwards, 1),
            ExecutionClass::NestedBatch => {
                unreachable!("nested calls are owned by their batch observation")
            }
        }
        if matches!(class, ExecutionClass::Prompt | ExecutionClass::Generation) {
            add(&mut s.ordinary_forwards, 1);
            add(&mut s.busy_slots, active);
        }
    }
}
/// Captures the collector before an interpreted pass begins. Deferred coverage
/// failures must not attach to a different collector after callbacks or drops.
pub(crate) struct WorkflowCoverageObservation(Option<Arc<ExecutionMetrics>>);
impl WorkflowCoverageObservation {
    pub(crate) fn capture() -> Self {
        Self(CONTEXT.with(|context| {
            context
                .borrow()
                .as_ref()
                .map(|context| Arc::clone(&context.metrics))
        }))
    }
    pub(crate) fn incomplete(&self) {
        if let Some(metrics) = &self.0 {
            add(&mut lock(&metrics.state).incomplete_observations, 1);
        }
    }
}

/// The operation's declared workflow has no instrumented logical decoder
/// boundary. Keep execution honest rather than filling compatibility counters
/// with an unrelated graph/component or request count.
pub(crate) fn uncovered_operation() {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow().as_ref() {
            add(&mut lock(&c.metrics.state).incomplete_observations, 1);
        }
    });
}
pub(crate) fn cached(tokens: ExecutedTokens) {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow().as_ref() {
            add(&mut lock(&c.metrics.state).cached_tokens, tokens.0 as u64);
        }
    });
}
pub(crate) fn predicted(first: bool) {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow().as_ref() {
            let mut s = lock(&c.metrics.state);
            add(&mut s.predicted_tokens, 1);
            drop(s);
            if !first {
                if let Some(rate) = &c.rate {
                    add(&mut lock(&rate.pending).steps, 1);
                } else {
                    add(&mut lock(&c.metrics.state).incomplete_observations, 1);
                }
            }
        }
    });
}
pub(crate) fn speculative_proposed(proposed: usize) {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow().as_ref() {
            let mut s = lock(&c.metrics.state);
            add(&mut s.draft_tokens, proposed as u64);
            const MAX_POSITION_SERIES: usize = 4096;
            if proposed > MAX_POSITION_SERIES {
                add(&mut s.incomplete_observations, 1);
            } else {
                let positions = s.accepted_positions.len().max(proposed);
                s.accepted_positions.resize(positions, 0);
            }
        }
    });
}
pub(crate) fn speculative_accepted(accepted: usize) {
    CONTEXT.with(|c| {
        if let Some(c) = c.borrow().as_ref() {
            let mut s = lock(&c.metrics.state);
            add(&mut s.accepted_tokens, accepted as u64);
            for value in s.accepted_positions.iter_mut().take(accepted) {
                add(value, 1);
            }
        }
    });
}
/// Actual active scheduler set, independent of rows advancing in this forward.
pub(crate) struct BusyRequests(pub usize);
pub(crate) struct BatchForwardObservation {
    _thread: PhantomData<Rc<()>>,
    started: Instant,
    authority: Option<Arc<ExecutionMetrics>>,
    rate: Option<Arc<RateOwner>>,
    busy: BusyRequests,
    prompt: ExecutedTokens,
    generation_rows: ForwardRows,
    context: SequenceLength,
}
impl BatchForwardObservation {
    pub(crate) fn new(
        prompt: ExecutedTokens,
        generation_rows: ForwardRows,
        context: SequenceLength,
        busy: BusyRequests,
    ) -> Self {
        Self {
            started: Instant::now(),
            authority: CONTEXT.with(|c| c.borrow().as_ref().map(|c| Arc::clone(&c.metrics))),
            _thread: PhantomData,
            rate: CONTEXT.with(|c| c.borrow().as_ref().and_then(|c| c.rate.clone())),
            busy,
            prompt,
            generation_rows,
            context,
        }
    }
    pub(crate) fn completed(self) {
        if let Some(metrics) = self.authority {
            let elapsed = ns(self.started.elapsed());
            if self.generation_rows.0 > 0 {
                generation_work(&metrics, &self.rate, elapsed);
            }
            let mut s = lock(&metrics.state);
            add(&mut s.ordinary_forwards, 1);
            add(&mut s.busy_slots, self.busy.0 as u64);
            s.maximum_context = s.maximum_context.max(self.context.0 as u64);
            if self.prompt.0 > 0 {
                add(&mut s.prompt_tokens, self.prompt.0 as u64);
                add(&mut s.window_prompt_tokens, self.prompt.0 as u64);
                add(&mut s.prompt_ns, elapsed);
                add(&mut s.window_prompt_ns, elapsed);
            }
            if self.generation_rows.0 > 0 {
                add(&mut s.predicted_ns, elapsed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn authority() -> Arc<ExecutionMetrics> {
        Arc::new(ExecutionMetrics::default())
    }
    fn forward(tokens: usize, context: usize, duration: Duration) -> ForwardObservation {
        let mut observation = ForwardObservation::new(
            ExecutedTokens(tokens),
            SequenceLength(context),
            ForwardRows(1),
        );
        observation.started = Instant::now() - duration;
        observation
    }
    #[test]
    fn missing_or_foreign_worker_is_typed_and_never_creates_processing() {
        let a = authority();
        let request = a.queued();
        assert_eq!(request.start(), Err(ObservationError::MissingWorker));
        assert_eq!(a.snapshot().processing, 0);
        let b = authority();
        let _worker = ExecutionObservation::Enabled(Arc::clone(&b)).enter_worker();
        assert_eq!(request.start(), Err(ObservationError::ForeignAuthority));
        assert_eq!(b.snapshot().processing, 0);
        assert_eq!(a.snapshot().incomplete_observations, 2);
        assert_eq!(b.snapshot().incomplete_observations, 1);
        drop(request);
        assert_eq!(a.snapshot().deferred, 0);
    }
    #[test]
    fn forward_captures_authority_phase_and_real_occupancy_at_execution_start() {
        let a = authority();
        let worker = ExecutionObservation::Enabled(Arc::clone(&a)).enter_worker();
        let first = a.queued();
        let second = a.queued();
        first.start().unwrap();
        second.start().unwrap();
        let phase = phase(ExecutionClass::Prompt);
        let completed = forward(5, 9, Duration::from_millis(2));
        drop(phase);
        drop(second);
        drop(worker);
        let b = authority();
        let _foreign = ExecutionObservation::Enabled(Arc::clone(&b)).enter_worker();
        completed.completed();
        let snapshot = a.snapshot();
        assert_eq!(snapshot.prompt_tokens, 5);
        assert_eq!(snapshot.ordinary_forwards, 1);
        assert_eq!(snapshot.busy_slots, 2);
        assert_eq!(snapshot.maximum_context, 9);
        assert!(snapshot.prompt_ns >= 2_000_000);
        assert_eq!(b.snapshot().ordinary_forwards, 0);
        drop(first);
        assert_eq!(a.snapshot().processing, 0);
    }
    #[test]
    fn failed_forward_adds_nothing_and_completed_compute_survives_request_failure() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let request = metrics.queued();
        request.start().unwrap();
        let _phase = phase(ExecutionClass::Prompt);
        drop(forward(8, 8, Duration::from_millis(1)));
        assert_eq!(metrics.snapshot().ordinary_forwards, 0);
        forward(8, 8, Duration::from_millis(1)).completed();
        drop(request);
        assert_eq!(metrics.snapshot().prompt_tokens, 8);
        assert_eq!(metrics.snapshot().processing, 0);
    }
    #[test]
    fn scrape_windows_partition_once_without_resetting_lifetime_counters() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let request = metrics.queued();
        request.start().unwrap();
        {
            let _phase = phase(ExecutionClass::Prompt);
            forward(4, 4, Duration::from_millis(2)).completed();
        }
        predicted(true);
        let rate = rate_step();
        let binding = rate.enter();
        {
            let _phase = phase(ExecutionClass::Generation);
            forward(1, 5, Duration::from_millis(3)).completed();
        }
        predicted(false);
        drop(binding);
        drop(rate);
        cached(ExecutedTokens(7));
        let first = metrics.scrape();
        assert_eq!(first.predicted_tokens, 2);
        assert_eq!(first.window_generation_steps, 1);
        assert_eq!(first.window_prompt_tokens, 4);
        assert_eq!(first.cached_tokens, 7);
        let second = metrics.scrape();
        assert_eq!(second.window_generation_steps, 0);
        assert_eq!(second.window_prompt_ns, 0);
        assert_eq!(second.predicted_tokens, 2);
        assert_eq!(second.ordinary_forwards, 2);
    }
    #[test]
    fn ticket_tracks_actual_row_admission_and_retirement_not_manager_enqueue() {
        let metrics = authority();
        let owner = metrics.queued();
        let ticket = owner.ticket();
        assert_eq!(metrics.snapshot().deferred, 1);
        assert_eq!(metrics.snapshot().processing, 0);
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        ticket.start().unwrap();
        ticket.start().unwrap();
        assert_eq!(metrics.snapshot().processing, 1);
        assert_eq!(metrics.snapshot().deferred, 0);
        ticket.finish();
        assert_eq!(metrics.snapshot().processing, 0);
        assert_eq!(ticket.start(), Err(ObservationError::RetiredRequest));
        drop(owner);
        assert_eq!(metrics.snapshot().processing, 0);
    }
    #[test]
    fn busy_rows_are_not_invented_for_missing_occupancy() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let _phase = phase(ExecutionClass::Prompt);
        forward(3, 3, Duration::from_millis(1)).completed();
        assert_eq!(metrics.snapshot().busy_slots, 0);
        assert_eq!(metrics.snapshot().incomplete_observations, 1);
    }
    #[test]
    fn speculative_positions_use_actual_proposals_and_acceptance_with_bounded_series() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        speculative_proposed(3);
        let owner = metrics.queued();
        owner.start().unwrap();
        let _phase = phase(ExecutionClass::Speculative);
        let rate = rate_step();
        let binding = rate.enter();
        let verify = verification(ExecutedTokens(3));
        forward(3, 3, Duration::from_millis(1)).completed();
        drop(verify);
        drop(binding);
        drop(rate);
        speculative_accepted(2);
        let s = metrics.snapshot();
        assert_eq!(s.draft_tokens, 3);
        assert_eq!(s.accepted_tokens, 2);
        assert_eq!(s.verification_steps, 1);
        assert_eq!(s.accepted_positions, vec![1, 1, 0]);
        speculative_proposed(4097);
        assert_eq!(metrics.snapshot().incomplete_observations, 1);
        assert_eq!(metrics.snapshot().accepted_positions.len(), 3);
    }
    #[test]
    fn concurrent_scrapes_take_a_single_coherent_rate_window() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(Arc::clone(&metrics)).enter_worker();
        let owner = metrics.queued();
        owner.start().unwrap();
        let _phase = phase(ExecutionClass::Prompt);
        forward(6, 6, Duration::from_millis(1)).completed();
        let a = Arc::clone(&metrics);
        let b = Arc::clone(&metrics);
        let a = std::thread::spawn(move || a.scrape());
        let b = std::thread::spawn(move || b.scrape());
        let (a, b) = (a.join().unwrap(), b.join().unwrap());
        assert_eq!(a.window_prompt_tokens + b.window_prompt_tokens, 6);
        assert_eq!(a.prompt_tokens, b.prompt_tokens);
    }
    #[test]
    fn execution_tokens_are_thread_affine() {
        trait AmbiguousIfSend<A> {
            fn check() {}
        }
        impl<T: ?Sized> AmbiguousIfSend<()> for T {}
        impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
        let _ = <ForwardObservation as AmbiguousIfSend<_>>::check;
        let _ = <BatchForwardObservation as AmbiguousIfSend<_>>::check;
        let _ = <WorkerObservation as AmbiguousIfSend<_>>::check;
        let _ = <PhaseObservation as AmbiguousIfSend<_>>::check;
        let _ = <RateStepObservation as AmbiguousIfSend<_>>::check;
        let _ = <RateStepBinding as AmbiguousIfSend<_>>::check;
        let _ = <VerificationObservation as AmbiguousIfSend<_>>::check;
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn disabled_engine_executes_without_any_server_worker_context() {
        let _disabled = ExecutionObservation::Disabled.enter_worker();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let mut engine = crate::Engine::from_dir(
            &root,
            crate::EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![0]));
        request.options.max_new_tokens = 2;
        request.options.stop_on_eos = false;
        request.options.greedy = true;
        assert_eq!(engine.generate(request).unwrap().token_ids, vec![1, 1]);
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn explicitly_enabled_engine_ticket_refuses_missing_worker_before_compute() {
        let _disabled = ExecutionObservation::Disabled.enter_worker();
        let metrics = authority();
        let owner = metrics.queued();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-native-engine");
        let mut engine = crate::Engine::from_dir(
            &root,
            crate::EngineConfig {
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
        )
        .unwrap();
        let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![0]));
        request.options.execution_ticket = Some(owner.ticket());
        request.options.max_new_tokens = 1;
        request.options.stop_on_eos = false;
        let error = engine.generate(request).unwrap_err();
        assert!(
            error
                .chain()
                .any(|cause| cause.downcast_ref::<ObservationError>()
                    == Some(&ObservationError::MissingWorker)),
            "{error:#}"
        );
        assert_eq!(metrics.snapshot().ordinary_forwards, 0);
    }
    #[test]
    fn live_scrapes_cannot_split_second_forward_duration_from_selected_token() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
        let owner = metrics.queued();
        owner.start().unwrap();
        let _phase = phase(ExecutionClass::Generation);
        let step = rate_step();
        {
            let _binding = step.enter();
            forward(1, 2, Duration::from_millis(3)).completed();
        }
        let before_selection = metrics.scrape();
        assert!(before_selection.predicted_ns >= 3_000_000);
        assert_eq!(
            (
                before_selection.window_generation_ns,
                before_selection.window_generation_steps
            ),
            (0, 0)
        );
        {
            let _binding = step.enter();
            predicted(false);
        }
        let after_selection = metrics.scrape();
        assert_eq!(after_selection.predicted_tokens, 1);
        assert_eq!(
            (
                after_selection.window_generation_ns,
                after_selection.window_generation_steps
            ),
            (0, 0)
        );
        drop(step);
        let complete = metrics.scrape();
        assert!(complete.window_generation_ns >= 3_000_000);
        assert_eq!(complete.window_generation_steps, 1);
        assert_eq!(metrics.scrape().window_generation_ns, 0);
    }
    #[test]
    fn cancelled_or_sampling_failed_rate_step_flushes_real_cost_with_zero_output() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
        let owner = metrics.queued();
        owner.start().unwrap();
        let _phase = phase(ExecutionClass::Generation);
        let step = rate_step();
        {
            let _binding = step.enter();
            forward(1, 2, Duration::from_millis(3)).completed();
        }
        assert_eq!(metrics.scrape().window_generation_ns, 0);
        // Dropping an unselected outcome is the cancellation/error contract.
        drop(step);
        let failed = metrics.scrape();
        assert!(failed.window_generation_ns >= 3_000_000);
        assert_eq!(failed.window_generation_steps, 0);
        assert_eq!(failed.predicted_tokens, 0);
        assert_eq!(failed.incomplete_observations, 0);
    }
    #[test]
    fn actual_reference_sampler_scrape_between_forward_and_selection_preserves_rate_pair()
    -> anyhow::Result<()> {
        struct ScrapingSampler {
            metrics: Arc<ExecutionMetrics>,
            seen: Arc<Mutex<Vec<ExecutionSnapshot>>>,
        }
        impl crate::Sampler for ScrapingSampler {
            fn name(&self) -> &str {
                "scraping_real_greedy"
            }
            fn sample(
                &mut self,
                logits: &[f32],
                context: &crate::logits::ProcessorContext,
                scope: &crate::ProcessorAllocationScope,
            ) -> crate::TokenId {
                lock(&self.seen).push(self.metrics.scrape());
                crate::Sampler::sample(&mut crate::GreedySampler, logits, context, scope)
            }
        }
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let mut engine = crate::Engine::from_dir(
            &root,
            crate::EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Ort,
                ..Default::default()
            },
        )?;
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
        let owner = metrics.queued();
        let mut request = crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![4]));
        request.options.execution_ticket = Some(owner.ticket());
        request.options.max_new_tokens = 2;
        request.options.stop_on_eos = false;
        let seen = Arc::new(Mutex::new(Vec::new()));
        let result = engine.generate_with_sampler(
            request,
            Box::new(ScrapingSampler {
                metrics: metrics.clone(),
                seen: seen.clone(),
            }),
        )?;
        assert_eq!(result.token_ids.len(), 2);
        let seen = lock(&seen);
        assert_eq!(seen.len(), 2);
        assert!(
            seen[1].predicted_ns > 0,
            "the second real provider step completed before this sampler scrape"
        );
        assert_eq!(
            (
                seen[1].window_generation_ns,
                seen[1].window_generation_steps
            ),
            (0, 0)
        );
        let after_selection = metrics.scrape();
        assert!(after_selection.window_generation_ns > 0);
        assert_eq!(after_selection.window_generation_steps, 1);
        assert_eq!(after_selection.incomplete_observations, 0);
        Ok(())
    }
    #[test]
    fn shared_batch_pending_rows_flush_one_duration_with_all_row_selections() {
        let metrics = authority();
        let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
        let a = metrics.queued();
        let b = metrics.queued();
        a.start().unwrap();
        b.start().unwrap();
        let step = rate_step();
        {
            let _binding = step.enter();
            let mut execution = BatchForwardObservation::new(
                ExecutedTokens(0),
                ForwardRows(2),
                SequenceLength(3),
                BusyRequests(2),
            );
            execution.started = Instant::now() - Duration::from_millis(3);
            execution.completed();
        }
        let second_row = step.clone();
        {
            let _binding = step.enter();
            predicted(false);
        }
        drop(step);
        let between_rows = metrics.scrape();
        assert!(between_rows.predicted_ns >= 3_000_000);
        assert_eq!(
            (
                between_rows.window_generation_ns,
                between_rows.window_generation_steps
            ),
            (0, 0)
        );
        {
            let _binding = second_row.enter();
            predicted(false);
        }
        drop(second_row);
        let completed = metrics.scrape();
        assert!(completed.window_generation_ns >= 3_000_000);
        assert_eq!(completed.window_generation_steps, 2);
        assert_eq!(completed.ordinary_forwards, 1);
        assert_eq!(completed.busy_slots, 2);
    }
    #[test]
    fn actual_reference_normal_and_prioritized_finalization_preserve_prompt_provenance()
    -> anyhow::Result<()> {
        for prioritized in [false, true] {
            let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-native-engine");
            let mut engine = crate::Engine::from_dir(
                &root,
                crate::EngineConfig {
                    decode_backend: crate::EngineDecodeBackend::Ort,
                    ..Default::default()
                },
            )?;
            let metrics = authority();
            let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
            let owner = metrics.queued();
            let mut request =
                crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![0, 0]));
            request.options.execution_ticket = Some(owner.ticket());
            request.options.max_new_tokens = 2;
            request.options.stop_on_eos = false;
            request.options.greedy = true;
            let result = if prioritized {
                let id = engine.create_session()?;
                let mut result =
                    engine.drive_prioritized_requests(vec![crate::PrioritizedGenerateRequest {
                        session_id: id,
                        request,
                        priority: nxrt_scheduler::Priority::Normal,
                    }])?;
                assert_eq!(result.len(), 1);
                let result = result.remove(0).result;
                engine.close_session(id)?;
                result
            } else {
                engine.generate(request)?
            };
            assert_eq!(result.token_ids, vec![1, 1]);
            let observed = metrics.scrape();
            assert_eq!(
                observed.prompt_tokens, 2,
                "prioritized={prioritized}: generated KV-tail replay is not prompt input"
            );
            assert_eq!(observed.predicted_tokens, 2);
            assert_eq!(
                observed.ordinary_forwards, 3,
                "prompt + second-token step + generated-tail KV materialization"
            );
            assert_eq!(observed.busy_slots, 3);
            assert_eq!(observed.maximum_context, 4);
            assert!(observed.predicted_ns > 0);
            assert_eq!(
                observed.window_generation_steps, 1,
                "finalization performs work but selects no new prediction"
            );
            assert!(observed.window_generation_ns > 0);
            assert_eq!(observed.incomplete_observations, 0);
            assert_eq!(observed.unclassified_forwards, 0);
        }
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    mod cycle_decoder {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/build_ngram_decoder.rs"
        ));
    }
    #[cfg(feature = "native-backend")]
    fn cycle_engine(seeded: bool) -> anyhow::Result<(tempfile::TempDir, crate::Engine, [u32; 3])> {
        let root = tempfile::tempdir()?;
        let ids = cycle_decoder::build_cycle(
            root.path(),
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures"),
            ["tok22", "tok23", "tok24"],
        )?;
        let engine = crate::Engine::from_dir(
            root.path(),
            crate::EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Native,
                native_device: Some(crate::native_decode_device::NativeDecodeDevice::Cpu),
                speculative_mode: if seeded {
                    crate::SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(1, 2, 1)?)
                } else {
                    crate::SpeculativeMode::PromptLookup {
                        ngram: 1,
                        max_tokens: 2,
                    }
                },
                num_speculative_tokens: if seeded { 3 } else { 2 },
                ..Default::default()
            },
        )?;
        Ok((root, engine, ids))
    }
    #[cfg(feature = "native-backend")]
    fn cycle_request(
        ids: [u32; 3],
        seeded: bool,
        owner: &ExecutionRequest,
    ) -> crate::GenerateRequest {
        let [a, b, c] = ids;
        let mut request =
            crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![a, b, c, a, b, c]));
        request.options.execution_ticket = Some(owner.ticket());
        request.options.max_new_tokens = if seeded { 4 } else { 3 };
        request.options.greedy = true;
        request.options.stop_on_eos = false;
        request
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn actual_native_speculative_cancel_distinguishes_proposal_verify_and_selection()
    -> anyhow::Result<()> {
        for seeded in [false, true] {
            for boundary in [
                crate::GenerationBoundary::AfterProposer,
                crate::GenerationBoundary::AfterVerifier,
            ] {
                let (_root, mut engine, ids) = cycle_engine(seeded)?;
                let metrics = authority();
                let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
                let owner = metrics.queued();
                let request = cycle_request(ids, seeded, &owner);
                let control = crate::GenerationControl::new();
                let cancellation = control.clone();
                let control = control.with_checkpoint(move |at| {
                    if at == boundary {
                        cancellation.cancel();
                    }
                    Ok(())
                });
                let error = engine
                    .generate_with_control_callbacks(request, control, None, None)
                    .unwrap_err();
                assert!(
                    error
                        .chain()
                        .any(|cause| cause.downcast_ref::<crate::GenerationCancelled>().is_some()),
                    "{error:#}"
                );
                let observed = metrics.scrape();
                assert_eq!(
                    observed.draft_tokens, 2,
                    "the actual proposal survives cancellation"
                );
                assert_eq!(
                    observed.verification_steps,
                    if boundary == crate::GenerationBoundary::AfterVerifier {
                        if seeded { 2 } else { 1 }
                    } else {
                        0
                    }
                );
                assert_eq!(
                    observed.verification_input_tokens,
                    if boundary == crate::GenerationBoundary::AfterVerifier {
                        if seeded { 2 } else { 1 }
                    } else {
                        0
                    }
                );
                assert_eq!(
                    observed.accepted_tokens, 0,
                    "provisional selection is unobserved until the verifier checkpoint succeeds"
                );
                assert_eq!(observed.predicted_tokens, 0);
                assert_eq!(observed.incomplete_observations, 0);
                drop(owner);
                assert_eq!(metrics.snapshot().processing, 0);
                assert_eq!(metrics.snapshot().deferred, 0);
            }
        }
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn actual_native_speculative_stops_count_only_verified_prefix_and_publication_failure_keeps_matched_acceptance()
    -> anyhow::Result<()> {
        for seeded in [false, true] {
            for stop in [0, 1, 2] {
                let (_root, mut engine, ids) = cycle_engine(seeded)?;
                let metrics = authority();
                let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
                let owner = metrics.queued();
                let mut request = cycle_request(ids, seeded, &owner);
                if stop == 0 {
                    request.options.eos_token_ids = vec![ids[0]];
                    request.options.stop_on_eos = true;
                } else if stop == 1 {
                    request.options.stop_sequences =
                        vec![crate::StopSequence::Tokens(vec![ids[0]])];
                } else {
                    // One complete actual proposal block, without assuming a
                    // free bonus token or accidentally entering a second block.
                    request.options.max_new_tokens = if seeded { 3 } else { 2 };
                }
                let mut selected = Vec::new();
                let result = engine.generate_with_callback(
                    request,
                    Some(&mut |token| {
                        selected.push(token.token_id);
                        if stop == 2 {
                            anyhow::bail!("injected actual speculative publication failure");
                        }
                        Ok(())
                    }),
                );
                if stop == 2 {
                    assert!(
                        format!("{:#}", result.unwrap_err())
                            .contains("injected actual speculative publication failure")
                    );
                } else {
                    let result = result?;
                    assert_eq!(result.token_ids, vec![ids[0]]);
                    assert_eq!(
                        result.timings.unwrap().speculative.unwrap().accepted_tokens,
                        if seeded { 0 } else { 1 }
                    );
                }
                assert_eq!(selected, vec![ids[0]]);
                let observed = metrics.scrape();
                assert_eq!(observed.draft_tokens, 2);
                assert_eq!(
                    observed.accepted_tokens,
                    if stop == 2 {
                        2
                    } else if seeded {
                        0
                    } else {
                        1
                    },
                    "sequential stop verifies only its selected prefix; delivery failure follows the full actually verified block"
                );
                assert_eq!(
                    observed.accepted_positions,
                    if stop == 2 {
                        vec![1, 1]
                    } else if seeded {
                        vec![0, 0]
                    } else {
                        vec![1, 0]
                    }
                );
                assert_eq!(
                    observed.verification_steps,
                    if stop == 2 {
                        if seeded { 2 } else { 1 }
                    } else {
                        0
                    }
                );
                assert_eq!(
                    observed.verification_input_tokens,
                    if stop == 2 {
                        if seeded { 2 } else { 1 }
                    } else {
                        0
                    }
                );
                assert_eq!(
                    observed.predicted_tokens,
                    if stop == 2 {
                        if seeded { 3 } else { 2 }
                    } else {
                        1
                    },
                    "buffered delivery failure occurs after the real selected block committed"
                );
                assert_eq!(observed.incomplete_observations, 0);
            }
        }
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn actual_native_speculative_partial_acceptance_offsets_the_seed_position() -> anyhow::Result<()>
    {
        for seeded in [false, true] {
            let (root, _unused, ids) = cycle_engine(seeded)?;
            let [a, b, c] = ids;
            let tokenizer: serde_json::Value =
                serde_json::from_slice(&std::fs::read(root.path().join("tokenizer.json"))?)?;
            let width = tokenizer["model"]["vocab"].as_object().unwrap().len();
            let mut values = String::new();
            for row in 0..width {
                let mut next = ids
                    .iter()
                    .position(|&id| id as usize == row)
                    .map_or(a, |position| ids[(position + 1) % 3]);
                if seeded && row == b as usize {
                    next = a;
                }
                if !seeded && row == a as usize {
                    next = c;
                }
                for column in 0..width {
                    values.push_str(if column == next as usize {
                        " float_data:14"
                    } else {
                        " float_data:-14"
                    });
                }
            }
            let path = root.path().join("model.onnx.textproto");
            let source = std::fs::read_to_string(&path)?;
            let source=source.lines().map(|line|if line.contains("initializer {name:\"ngram_transition\"") {
                format!("  initializer {{name:\"ngram_transition\" dims:{width} dims:{width} data_type:1 {values}}}")
            } else {line.to_owned()}).collect::<Vec<_>>().join("\n");
            std::fs::write(path, source)?;
            let mut engine = crate::Engine::from_dir(
                root.path(),
                crate::EngineConfig {
                    decode_backend: crate::EngineDecodeBackend::Native,
                    native_device: Some(crate::native_decode_device::NativeDecodeDevice::Cpu),
                    speculative_mode: if seeded {
                        crate::SpeculativeMode::NgramSimple(crate::NgramSimpleConfig::new(1, 2, 1)?)
                    } else {
                        crate::SpeculativeMode::PromptLookup {
                            ngram: 1,
                            max_tokens: 2,
                        }
                    },
                    num_speculative_tokens: if seeded { 3 } else { 2 },
                    ..Default::default()
                },
            )?;
            let metrics = authority();
            let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
            let owner = metrics.queued();
            let mut request = cycle_request(ids, seeded, &owner);
            request.options.max_new_tokens = if seeded { 3 } else { 2 };
            let result = engine.generate(request)?;
            assert_eq!(
                result.token_ids,
                if seeded { vec![a, b, a] } else { vec![a, c] }
            );
            let observed = metrics.snapshot();
            assert_eq!(observed.draft_tokens, 2);
            assert_eq!(observed.accepted_tokens, 1);
            assert_eq!(observed.accepted_positions, vec![1, 0]);
            assert_eq!(observed.verification_steps, if seeded { 2 } else { 1 });
            assert_eq!(
                observed.verification_input_tokens,
                if seeded { 2 } else { 1 }
            );
            assert_eq!(
                result.timings.unwrap().speculative.unwrap().accepted_tokens,
                1
            );
            assert_eq!(observed.incomplete_observations, 0);
        }
        Ok(())
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn actual_native_chunked_verify_counts_full_physical_width_and_retains_completed_chunks()
    -> anyhow::Result<()> {
        for failed_last_chunk in [false, true] {
            let (_root, mut engine, [a, b, c]) = cycle_engine(true)?;
            let metrics = authority();
            let _worker = ExecutionObservation::Enabled(metrics.clone()).enter_worker();
            let owner = metrics.queued();
            owner.start()?;
            let native = engine.native_session.as_mut().unwrap();
            native.set_prefill_chunk_size(Some(2));
            {
                let _phase = phase(ExecutionClass::Prompt);
                native.decode(&[a, b, c, a, b, c], 0)?;
            }
            let step = rate_step();
            let _binding = step.enter();
            let _phase = phase(ExecutionClass::Speculative);
            let _verify = verification(ExecutedTokens(3));
            let result =
                native.decode_verify(&[a, b, if failed_last_chunk { u32::MAX } else { c }], 6);
            if failed_last_chunk {
                assert!(result.is_err());
            } else {
                assert!(result.is_ok());
            }
            let observed = metrics.snapshot();
            assert_eq!(observed.verification_steps, u64::from(!failed_last_chunk));
            assert_eq!(
                observed.verification_input_tokens,
                if failed_last_chunk { 2 } else { 3 }
            );
            assert!(
                observed.predicted_ns > 0,
                "successful actual chunks survive the failed trailing provider"
            );
            assert_eq!(observed.incomplete_observations, 0);
        }
        Ok(())
    }
}
