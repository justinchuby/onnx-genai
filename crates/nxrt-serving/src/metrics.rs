use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
pub const LATENCY_BUCKETS_NS: [u64; 14] = [
    5_000_000,
    10_000_000,
    25_000_000,
    50_000_000,
    75_000_000,
    100_000_000,
    150_000_000,
    200_000_000,
    300_000_000,
    500_000_000,
    750_000_000,
    1_000_000_000,
    2_500_000_000,
    5_000_000_000,
];

struct Histogram {
    buckets: [AtomicU64; LATENCY_BUCKETS_NS.len()],
    count: AtomicU64,
    sum_ns: AtomicU64,
}

impl Histogram {
    const fn new() -> Self {
        Self {
            buckets: [const { AtomicU64::new(0) }; LATENCY_BUCKETS_NS.len()],
            count: AtomicU64::new(0),
            sum_ns: AtomicU64::new(0),
        }
    }

    fn observe(&self, duration: Duration) {
        let ns = duration.as_nanos().min(u64::MAX as u128) as u64;
        self.count.fetch_add(1, Ordering::Relaxed);
        self.sum_ns.fetch_add(ns, Ordering::Relaxed);
        for (bound, bucket) in LATENCY_BUCKETS_NS.iter().zip(&self.buckets) {
            if ns <= *bound {
                bucket.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

struct Registry {
    prompt_tokens: AtomicU64,
    completion_tokens: AtomicU64,
    ttft: Histogram,
    e2e: Histogram,
    active_sessions: AtomicU64,
    pending: AtomicU64,
    batch_size: AtomicU64,
    codecoded_forward_steps: AtomicU64,
    codecoded_rows: AtomicU64,
    codecoded_rows_peak: AtomicU64,
    codecoded_max_batch: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_cache_lookups: AtomicU64,
}

impl Registry {
    const fn new() -> Self {
        Self {
            prompt_tokens: AtomicU64::new(0),
            completion_tokens: AtomicU64::new(0),
            ttft: Histogram::new(),
            e2e: Histogram::new(),
            active_sessions: AtomicU64::new(0),
            pending: AtomicU64::new(0),
            batch_size: AtomicU64::new(0),
            codecoded_forward_steps: AtomicU64::new(0),
            codecoded_rows: AtomicU64::new(0),
            codecoded_rows_peak: AtomicU64::new(0),
            codecoded_max_batch: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            prefix_cache_lookups: AtomicU64::new(0),
        }
    }
}

static REGISTRY: Registry = Registry::new();

pub struct GenerationMetrics {
    started: Instant,
    first_token_seen: bool,
}

impl GenerationMetrics {
    pub fn start() -> Self {
        decrement(&REGISTRY.pending);
        // NOTE (issue #750): this counts *admitted generations*, not sequences
        // that are actually co-decoded in one batched forward pass. On a backend
        // that cannot batch (native, or a legacy / non-shared-buffer ORT model)
        // this gauge still climbs with concurrent requests even though each is
        // decoded one at a time via the per-request fallback path. That is why
        // `onnx_genai_batch_size_current` alone never revealed the missing
        // batching — read `/v1/resources` `batching.supported` for the truth.
        REGISTRY.batch_size.fetch_add(1, Ordering::Relaxed);
        Self {
            started: Instant::now(),
            first_token_seen: false,
        }
    }

    pub fn token(&mut self) {
        if !self.first_token_seen {
            REGISTRY.ttft.observe(self.started.elapsed());
            self.first_token_seen = true;
        }
    }

    pub fn result(&mut self, completion_tokens: usize, prefix_cache_hit_len: usize) {
        if completion_tokens > 0 {
            self.token();
        }
        REGISTRY
            .completion_tokens
            .fetch_add(completion_tokens as u64, Ordering::Relaxed);
        REGISTRY
            .prefix_cache_lookups
            .fetch_add(1, Ordering::Relaxed);
        if prefix_cache_hit_len > 0 {
            REGISTRY.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for GenerationMetrics {
    fn drop(&mut self) {
        REGISTRY.e2e.observe(self.started.elapsed());
        decrement(&REGISTRY.batch_size);
    }
}

pub fn generation_queued() {
    REGISTRY.pending.fetch_add(1, Ordering::Relaxed);
}

pub fn generation_queue_cancelled() {
    decrement(&REGISTRY.pending);
}

pub fn add_prompt_tokens(count: usize) {
    REGISTRY
        .prompt_tokens
        .fetch_add(count as u64, Ordering::Relaxed);
}

pub fn active_sessions_added(count: usize) {
    REGISTRY
        .active_sessions
        .fetch_add(count as u64, Ordering::Relaxed);
}

pub fn active_sessions_removed(count: usize) {
    for _ in 0..count {
        decrement(&REGISTRY.active_sessions);
    }
}

pub fn snapshot() -> MetricsSnapshot {
    let prompt_tokens = REGISTRY.prompt_tokens.load(Ordering::Relaxed);
    let completion_tokens = REGISTRY.completion_tokens.load(Ordering::Relaxed);
    MetricsSnapshot {
        prompt_tokens,
        completion_tokens,
        active_sessions: REGISTRY.active_sessions.load(Ordering::Relaxed),
        pending_requests: REGISTRY.pending.load(Ordering::Relaxed),
        current_batch_size: REGISTRY.batch_size.load(Ordering::Relaxed),
        codecoded_forward_steps: REGISTRY.codecoded_forward_steps.load(Ordering::Relaxed),
        codecoded_rows: REGISTRY.codecoded_rows.load(Ordering::Relaxed),
        codecoded_rows_peak: REGISTRY.codecoded_rows_peak.load(Ordering::Relaxed),
        codecoded_max_batch: REGISTRY.codecoded_max_batch.load(Ordering::Relaxed),
        prefix_cache_hits: REGISTRY.prefix_cache_hits.load(Ordering::Relaxed),
        prefix_cache_lookups: REGISTRY.prefix_cache_lookups.load(Ordering::Relaxed),

        total_tokens: prompt_tokens.saturating_add(completion_tokens),
    }
}

/// Record the rows a batched forward actually carried.
///
/// This is the honest counterpart to `batch_size`: that gauge counts admitted
/// generations, which climbs with concurrency even on a backend that decodes
/// them one at a time, whereas this only moves when a single forward advanced
/// several sequences (issue #750).
///
/// `steps`/`rows` are cumulative sums, so a caller that only has totals can
/// report them without inventing a per-step series; `peak_rows` is tracked
/// separately because a mean cannot recover it.
pub fn batch_forwards_observed(steps: u64, rows: u64, peak_rows: usize, max_batch: usize) {
    if steps == 0 {
        return;
    }
    REGISTRY
        .codecoded_forward_steps
        .fetch_add(steps, Ordering::Relaxed);
    REGISTRY.codecoded_rows.fetch_add(rows, Ordering::Relaxed);
    REGISTRY
        .codecoded_rows_peak
        .fetch_max(peak_rows as u64, Ordering::Relaxed);
    REGISTRY
        .codecoded_max_batch
        .fetch_max(max_batch as u64, Ordering::Relaxed);
}

pub struct MetricsSnapshot {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub active_sessions: u64,
    pub pending_requests: u64,
    pub total_tokens: u64,
    pub current_batch_size: u64,
    pub codecoded_forward_steps: u64,
    pub codecoded_rows: u64,
    pub codecoded_rows_peak: u64,
    pub codecoded_max_batch: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
}

impl MetricsSnapshot {
    /// Mean fraction of the physical decode batch that carried a sequence, over
    /// every batched forward this process issued, or `None` before any ran.
    pub fn batch_utilization(&self) -> Option<f64> {
        if self.codecoded_forward_steps == 0 || self.codecoded_max_batch == 0 {
            return None;
        }
        let mean_rows = self.codecoded_rows as f64 / self.codecoded_forward_steps as f64;
        Some(mean_rows / self.codecoded_max_batch as f64)
    }
}
fn decrement(value: &AtomicU64) {
    let _ = value.try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_sub(1))
    });
}

pub struct LatencySnapshot {
    pub buckets: [u64; LATENCY_BUCKETS_NS.len()],
    pub count: u64,
    pub sum_ns: u64,
}
pub fn latency_snapshots() -> (LatencySnapshot, LatencySnapshot) {
    fn read(h: &Histogram) -> LatencySnapshot {
        LatencySnapshot {
            buckets: h.buckets.each_ref().map(|v| v.load(Ordering::Relaxed)),
            count: h.count.load(Ordering::Relaxed),
            sum_ns: h.sum_ns.load(Ordering::Relaxed),
        }
    }
    (read(&REGISTRY.ttft), read(&REGISTRY.e2e))
}

#[cfg(test)]
mod batch_occupancy_tests {
    use super::*;

    fn snapshot_with(steps: u64, rows: u64, peak: u64, max_batch: u64) -> MetricsSnapshot {
        MetricsSnapshot {
            prompt_tokens: 0,
            completion_tokens: 0,
            active_sessions: 0,
            pending_requests: 0,
            total_tokens: 0,
            current_batch_size: 0,
            codecoded_forward_steps: steps,
            codecoded_rows: rows,
            codecoded_rows_peak: peak,
            codecoded_max_batch: max_batch,
            prefix_cache_hits: 0,
            prefix_cache_lookups: 0,
        }
    }

    #[test]
    fn utilization_is_unknown_before_any_batched_forward() {
        // A backend that never batches must not report a fabricated 0.5.
        assert_eq!(snapshot_with(0, 0, 0, 8).batch_utilization(), None);
        assert_eq!(snapshot_with(4, 4, 1, 0).batch_utilization(), None);
    }

    #[test]
    fn utilization_is_mean_rows_over_the_physical_batch() {
        // 10 forwards carrying 40 rows on a batch of 8 -> mean 4 rows -> 0.5.
        assert_eq!(snapshot_with(10, 40, 8, 8).batch_utilization(), Some(0.5));
        // Serialized decode: every forward carried one row of eight.
        assert_eq!(snapshot_with(10, 10, 1, 8).batch_utilization(), Some(0.125));
        // Fully packed.
        assert_eq!(snapshot_with(10, 80, 8, 8).batch_utilization(), Some(1.0));
    }

    #[test]
    fn observing_forwards_accumulates_totals_and_keeps_the_peak() {
        // Cumulative deltas are added, but the peak is a maximum: averaging it
        // away would hide that a forward ever carried the whole batch.
        let before = snapshot();
        batch_forwards_observed(3, 9, 4, 8);
        batch_forwards_observed(2, 2, 1, 8);
        let after = snapshot();
        assert_eq!(
            after.codecoded_forward_steps - before.codecoded_forward_steps,
            5
        );
        assert_eq!(after.codecoded_rows - before.codecoded_rows, 11);
        assert!(after.codecoded_rows_peak >= 4);
        assert!(after.codecoded_max_batch >= 8);
    }

    #[test]
    fn a_zero_step_delta_records_nothing() {
        let before = snapshot();
        batch_forwards_observed(0, 0, 0, 8);
        let after = snapshot();
        assert_eq!(
            after.codecoded_forward_steps,
            before.codecoded_forward_steps
        );
    }
}
