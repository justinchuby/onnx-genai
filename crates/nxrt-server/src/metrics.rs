pub(crate) use nxrt_serving::metrics::*;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "metrics")]
use std::fmt::Write;

use axum::http::StatusCode;
#[cfg(feature = "metrics")]
use nxrt_engine::GovernorSnapshot;

const ENDPOINTS: [&str; 14] = [
    "/health",
    "/v1/models",
    "/v1/sessions",
    "/v1/sessions/{id}",
    "/v1/completions",
    "/v1/chat/completions",
    "/v1/status",
    "/metrics",
    "/v1/debug/config",
    "/v1/debug/sessions",
    "/v1/debug/kv",
    "/v1/debug/trace",
    "/v1/debug/trace/perfetto",
    "unknown",
];
const STATUS_CODES: usize = 600;
struct Registry {
    requests: [[AtomicU64; STATUS_CODES]; ENDPOINTS.len()],
    rejections: AtomicU64,
    trace_ids: AtomicU64,
}

impl Registry {
    const fn new() -> Self {
        Self {
            requests: [const { [const { AtomicU64::new(0) }; STATUS_CODES] }; ENDPOINTS.len()],
            rejections: AtomicU64::new(0),
            trace_ids: AtomicU64::new(1),
        }
    }

    fn request_finished(&self, path: &str, status: StatusCode) {
        let endpoint = endpoint_index(path);
        let code = usize::from(status.as_u16());
        if code < STATUS_CODES {
            self.requests[endpoint][code].fetch_add(1, Ordering::Relaxed);
        }
        if status == StatusCode::TOO_MANY_REQUESTS {
            self.rejections.fetch_add(1, Ordering::Relaxed);
        }
    }
}

static REGISTRY: Registry = Registry::new();

pub(crate) fn request_finished(path: &str, status: StatusCode) {
    REGISTRY.request_finished(path, status);
}

pub(crate) fn request_started() -> u64 {
    REGISTRY.trace_ids.fetch_add(1, Ordering::Relaxed)
}

pub(crate) fn latest_trace_id() -> u64 {
    REGISTRY.trace_ids.load(Ordering::Relaxed).saturating_sub(1)
}

#[cfg(feature = "metrics")]
pub(crate) fn encode_prometheus() -> String {
    let mut output = String::with_capacity(4096);
    output.push_str("# HELP onnx_genai_requests_total Total HTTP requests.\n");
    output.push_str("# TYPE onnx_genai_requests_total counter\n");
    for (endpoint_index, statuses) in REGISTRY.requests.iter().enumerate() {
        for (status, value) in statuses.iter().enumerate() {
            let value = value.load(Ordering::Relaxed);
            if value != 0 {
                writeln!(
                    output,
                    "onnx_genai_requests_total{{endpoint=\"{}\",status=\"{status}\"}} {value}",
                    ENDPOINTS[endpoint_index]
                )
                .expect("writing to String cannot fail");
            }
        }
    }
    let snapshot = snapshot();
    let (ttft, e2e) = latency_snapshots();
    counter(
        &mut output,
        "onnx_genai_prompt_tokens_total",
        "Prompt tokens processed.",
        snapshot.prompt_tokens,
    );
    counter(
        &mut output,
        "onnx_genai_completion_tokens_total",
        "Completion tokens generated.",
        snapshot.completion_tokens,
    );

    counter(
        &mut output,
        "onnx_genai_tokens_generated_total",
        "Total prompt and completion tokens processed.",
        snapshot.total_tokens,
    );
    histogram(
        &mut output,
        "onnx_genai_time_to_first_token_seconds",
        "Time to first generated token.",
        &ttft,
    );
    histogram(
        &mut output,
        "onnx_genai_e2e_request_latency_seconds",
        "End-to-end generation latency.",
        &e2e,
    );
    gauge(
        &mut output,
        "onnx_genai_sessions_active",
        "Currently active persistent sessions.",
        snapshot.active_sessions,
    );
    gauge(
        &mut output,
        "onnx_genai_requests_waiting",
        "Generation requests waiting for driver execution.",
        snapshot.pending_requests,
    );
    gauge(
        &mut output,
        "onnx_genai_batch_size_current",
        // Counts admitted generations, not sequences co-decoded in one batched
        // pass; it moves even on non-batching backends (issue #750).
        "Current number of admitted generations (not necessarily co-batched).",
        snapshot.current_batch_size,
    );
    counter(
        &mut output,
        "onnx_genai_batch_forward_steps_total",
        "Batched decode forward passes issued by the continuous batch driver.",
        snapshot.codecoded_forward_steps,
    );
    counter(
        &mut output,
        "onnx_genai_batch_rows_codecoded_total",
        "Sequences carried by those forward passes, summed over steps.",
        snapshot.codecoded_rows,
    );
    gauge(
        &mut output,
        "onnx_genai_batch_rows_peak",
        "Most sequences ever co-decoded in a single forward pass.",
        snapshot.codecoded_rows_peak,
    );
    let hits = snapshot.prefix_cache_hits;
    let lookups = snapshot.prefix_cache_lookups;
    counter(
        &mut output,
        "onnx_genai_prefix_cache_hits_total",
        "Generation requests with a prefix-cache hit.",
        hits,
    );
    counter(
        &mut output,
        "onnx_genai_prefix_cache_lookups_total",
        "Generation requests checked for prefix-cache reuse.",
        lookups,
    );
    output.push_str("# HELP onnx_genai_prefix_cache_hit_rate Prefix-cache hit ratio.\n");
    output.push_str("# TYPE onnx_genai_prefix_cache_hit_rate gauge\n");
    let rate = if lookups == 0 {
        0.0
    } else {
        hits as f64 / lookups as f64
    };
    writeln!(output, "onnx_genai_prefix_cache_hit_rate {rate}").expect("String write");
    counter(
        &mut output,
        "onnx_genai_rejections_total",
        "HTTP requests rejected for overload.",
        REGISTRY.rejections.load(Ordering::Relaxed),
    );
    if let Some(snapshot) = nxrt_engine::execution_metrics::provider_offload_stats() {
        encode_weight_offload(&mut output, snapshot);
    }
    output
}

#[cfg(feature = "metrics")]
fn encode_weight_offload(
    output: &mut String,
    snapshot: nxrt_engine::execution_metrics::ProviderOffloadStats,
) {
    let stats = snapshot.stats;
    let prefix = format!("onnx_genai_{}_weight_offload", snapshot.provider);
    for (suffix, help, value) in [
        (
            "page_ins_total",
            "Process-wide cumulative weight residency page-ins.",
            stats.page_ins,
        ),
        (
            "hits_total",
            "Process-wide cumulative weight residency cache hits.",
            stats.hits,
        ),
        (
            "evictions_total",
            "Process-wide cumulative weight residency evictions.",
            stats.evictions,
        ),
    ] {
        counter(output, &format!("{prefix}_{suffix}"), help, value);
    }
    for (suffix, help, value) in [
        (
            "content_resident_bytes",
            "Canonical weight content bytes currently held by residency caches.",
            stats.content_resident_bytes,
        ),
        (
            "physical_owned_bytes",
            "Physical bytes owned by the provider's memory authority.",
            stats.physical_owned_bytes,
        ),
        (
            "mapped_physical_bytes",
            "Physical bytes mapped and attributed to weight residency zones.",
            stats.mapped_physical_bytes,
        ),
    ] {
        gauge(output, &format!("{prefix}_{suffix}"), help, value);
    }
    let lookups = u128::from(stats.hits) + u128::from(stats.page_ins);
    let hit_rate = if lookups == 0 {
        0.0
    } else {
        stats.hits as f64 / lookups as f64
    };
    writeln!(output, "# HELP {prefix}_hit_rate Process-wide weight residency hit ratio derived from cumulative hits and page-ins.").expect("String write");
    writeln!(output, "# TYPE {prefix}_hit_rate gauge").expect("String write");
    writeln!(output, "{prefix}_hit_rate {hit_rate}").expect("String write");
}

/// Name of the gauge that says whether the governor family below is real.
///
/// Exported so the handler can emit the `0` case without duplicating the
/// string; a typo here would split one series into two and neither would
/// alarm.
#[cfg(feature = "metrics")]
pub(crate) const RESOURCE_GOVERNOR_AVAILABLE: &str = "onnx_genai_resource_governor_available";

#[cfg(feature = "metrics")]
const RESOURCE_GOVERNOR_AVAILABLE_HELP: &str = "1 when the resource governor was readable for this scrape and the \
     onnx_genai_vram_*/host_ram_*/kv_* gauges below are present; 0 when it was \
     not and those gauges are absent for that reason.";

/// Emits the availability marker alone, for scrapes where the governor could
/// not be read.
///
/// A Prometheus series that simply STOPS is indistinguishable from a scrape
/// gap, a restart, or a relabel: the graph just ends. Omitting the governor
/// family on error therefore hides the failure in the one shape an operator
/// reads as "nothing to see". This publishes the absence instead.
#[cfg(feature = "metrics")]
pub(crate) fn encode_resource_governor_unavailable() -> String {
    let mut output = String::new();
    gauge(
        &mut output,
        RESOURCE_GOVERNOR_AVAILABLE,
        RESOURCE_GOVERNOR_AVAILABLE_HELP,
        0,
    );
    output
}

#[cfg(feature = "metrics")]
const KV_PAGING_APPLICABLE: &str = "onnx_genai_kv_paging_applicable";
#[cfg(feature = "metrics")]
const KV_PAGING_APPLICABLE_HELP: &str = concat!(
    "Whether paged KV is the mechanism the decoder uses: ",
    "1 applicable, 0 not applicable, -1 not yet determined. ",
    "Every other kv_pages_* series is a truthful reading of a real pool even ",
    "when this is 0, so a non-zero capacity is not evidence the pool is in use."
);

/// Publish the KV page pool's aggregate state.
///
/// `applicable` is emitted first and deliberately, because the counters below
/// it are honest reads of a real structure even on a model that never consults
/// the pool. `onnx_genai_kv_pages_capacity` is *non-zero* on a continuous-batching
/// model, so a consumer that charted utilisation without checking applicability
/// would be charting a mechanism that is not running -- and nothing in the
/// numbers themselves would reveal it.
///
/// The pending state is `-1` rather than an omitted series: the decode path is
/// chosen asynchronously at startup, so a scrape can genuinely arrive before
/// the answer exists, and reporting `0` then would state "not applicable" with
/// full confidence about a pool that may well be paged.
#[cfg(feature = "metrics")]
pub(crate) fn encode_kv_telemetry(
    applicability: nxrt_engine::Applicability,
    snapshot: &nxrt_engine::KvTelemetrySnapshot,
) -> String {
    use nxrt_engine::Applicability;

    let mut output = String::new();
    let applicable = match applicability {
        Applicability::Applicable => 1i64,
        Applicability::NotApplicable => 0,
        Applicability::Unknown => -1,
    };
    signed_gauge(
        &mut output,
        KV_PAGING_APPLICABLE,
        KV_PAGING_APPLICABLE_HELP,
        applicable,
    );
    gauge(
        &mut output,
        "onnx_genai_kv_pages_in_use",
        "KV pages with at least one reference, on any tier. May exceed capacity: eviction demotes a page to the cold tier without dropping its reference.",
        snapshot.pages_in_use as u64,
    );
    gauge(
        &mut output,
        "onnx_genai_kv_pages_shared",
        "KV pages with more than one reference, i.e. shared by copy-on-write or prefix reuse.",
        snapshot.pages_shared as u64,
    );
    gauge(
        &mut output,
        "onnx_genai_kv_pages_capacity",
        "Hot-tier live KV page capacity.",
        snapshot.hot_capacity as u64,
    );
    gauge(
        &mut output,
        "onnx_genai_kv_page_size_tokens",
        "Token slots per KV page.",
        snapshot.page_size as u64,
    );
    counter(
        &mut output,
        "onnx_genai_kv_page_allocations_total",
        "KV pages handed out.",
        snapshot.allocations,
    );
    counter(
        &mut output,
        "onnx_genai_kv_page_allocation_failures_total",
        "KV page allocations that found no page. The honest signal that the pool is under real pressure.",
        snapshot.allocation_failures,
    );
    counter(
        &mut output,
        "onnx_genai_kv_page_frees_total",
        "KV pages returned to the free list.",
        snapshot.frees,
    );
    counter(
        &mut output,
        "onnx_genai_kv_hot_evictions_total",
        "KV pages demoted from the hot tier.",
        snapshot.hot_evictions,
    );
    counter(
        &mut output,
        "onnx_genai_kv_prefix_evictions_total",
        "KV pages dropped from the prefix cache.",
        snapshot.prefix_evictions,
    );
    output
}

#[cfg(feature = "metrics")]
pub(crate) fn encode_mapped_growth(metrics: &nxrt_engine::MappedGrowthMetrics) -> String {
    let values = [
        (
            "onnx_genai_mapped_growth_attempts_total",
            "Mapped growth grant attempts.",
            metrics.attempts,
            "counter",
        ),
        (
            "onnx_genai_mapped_growth_bytes_transferred_total",
            "Allowance bytes transferred by committed mapped growth grants.",
            metrics.bytes_transferred,
            "counter",
        ),
        (
            "onnx_genai_mapped_growth_failures_total",
            "Mapped growth grant preparation failures.",
            metrics.failures,
            "counter",
        ),
        (
            "onnx_genai_mapped_growth_rollbacks_total",
            "Mapped growth grants rolled back before commit.",
            metrics.rollbacks,
            "counter",
        ),
        (
            "onnx_genai_mapped_weight_bytes",
            "Currently mapped reloadable weight bytes.",
            metrics.weight_mapped,
            "gauge",
        ),
        (
            "onnx_genai_mapped_kv_bytes",
            "Currently mapped native KV bytes.",
            metrics.kv_mapped,
            "gauge",
        ),
        (
            "onnx_genai_mapped_workspace_bytes",
            "Currently mapped governed workspace bytes.",
            metrics.workspace_mapped,
            "gauge",
        ),
        (
            "onnx_genai_mapped_total_owned_bytes",
            "Total physical bytes owned by mapped-growth authorities.",
            metrics.total_owned,
            "gauge",
        ),
        (
            "onnx_genai_mapped_growth_registered_holders",
            "Live reclaimable mapped holders.",
            metrics.live_holders,
            "gauge",
        ),
    ];
    let mut output = String::new();
    for (name, help, value, metric_type) in values {
        let _ = writeln!(output, "# HELP {name} {help}");
        let _ = writeln!(output, "# TYPE {name} {metric_type}");
        let _ = writeln!(output, "{name} {value}");
    }
    output
}

#[cfg(feature = "metrics")]
pub(crate) fn encode_resource_governor(snapshot: &GovernorSnapshot) -> String {
    let mut output = String::new();
    gauge(
        &mut output,
        RESOURCE_GOVERNOR_AVAILABLE,
        RESOURCE_GOVERNOR_AVAILABLE_HELP,
        1,
    );
    gauge(
        &mut output,
        "onnx_genai_vram_used_bytes",
        "VRAM currently used.",
        snapshot.vram.used,
    );
    gauge(
        &mut output,
        "onnx_genai_vram_limit_bytes",
        "Configured VRAM ceiling.",
        snapshot.vram.limit,
    );
    gauge(
        &mut output,
        "onnx_genai_vram_headroom_bytes",
        "VRAM bytes below the configured ceiling.",
        snapshot.vram.headroom,
    );
    gauge(
        &mut output,
        "onnx_genai_host_ram_used_bytes",
        "Host RAM currently used.",
        snapshot.host_ram.used,
    );
    gauge(
        &mut output,
        "onnx_genai_host_ram_limit_bytes",
        "Configured host RAM ceiling.",
        snapshot.host_ram.limit,
    );
    gauge(
        &mut output,
        "onnx_genai_host_ram_headroom_bytes",
        "Host RAM bytes below the configured ceiling.",
        snapshot.host_ram.headroom,
    );
    if let Some(disk) = snapshot.disk_spill {
        gauge(
            &mut output,
            "onnx_genai_disk_spill_used_bytes",
            "Disk spill currently used.",
            disk.used,
        );
        gauge(
            &mut output,
            "onnx_genai_disk_spill_limit_bytes",
            "Configured disk spill ceiling.",
            disk.limit,
        );
        gauge(
            &mut output,
            "onnx_genai_disk_spill_headroom_bytes",
            "Disk spill bytes below the configured ceiling.",
            disk.headroom,
        );
    }
    gauge(
        &mut output,
        "onnx_genai_kv_budget_bytes",
        "Derived VRAM budget available to KV cache.",
        snapshot.derived_budget.kv_bytes,
    );
    output
}

#[cfg(feature = "metrics")]
pub(crate) fn encode_health(report: &nxrt_serving::RuntimeHealthSnapshot) -> String {
    use nxrt_serving::{RuntimeHealth, worker::WorkerHealth};
    let mut output = String::new();
    let mut inflight = 0;
    let mut callbacks = 0;
    let mut failed = 0;
    let mut age = 0;
    for (_, status) in &report.workers {
        let worker = status.worker;
        inflight += worker.active_turns as u64;
        callbacks += worker.active_callbacks as u64;
        failed += u64::from(worker.health == WorkerHealth::Failed);
        if worker.active_turns != 0 || worker.active_callbacks != 0 {
            age = age.max(worker.progress_age.as_secs());
        }
    }
    for state in [
        RuntimeHealth::Healthy,
        RuntimeHealth::Degraded,
        RuntimeHealth::Recovering,
        RuntimeHealth::Unhealthy,
    ] {
        gauge(
            &mut output,
            &format!("onnx_genai_runtime_{}", state.as_str()),
            "One when the runtime is in this health state.",
            u64::from(report.state == state),
        );
    }
    for (name, help, value) in [
        (
            "runtime_ready",
            "Default model can serve or lazy-load.",
            u64::from(report.ready),
        ),
        ("worker_failed", "Failed workers still registered.", failed),
        (
            "worker_inflight_requests",
            "Queued and active worker turns.",
            inflight,
        ),
        (
            "worker_active_callbacks",
            "Active worker event deliveries including backpressure.",
            callbacks,
        ),
        (
            "worker_last_progress_seconds",
            "Oldest busy worker progress age in seconds, zero when idle.",
            age,
        ),
        (
            "memory_quarantined_bytes",
            "Bytes retained by quarantined allocations.",
            report.quarantined_bytes,
        ),
        (
            "memory_quarantined_allocations",
            "Quarantined allocations.",
            report.quarantined_allocations as u64,
        ),
        (
            "memory_pending_release_bytes",
            "Original bytes pending release settlement.",
            report.pending_release_bytes,
        ),
        (
            "memory_oldest_pending_release_seconds",
            "Age of oldest unsettled release in seconds.",
            report.oldest_pending_release.as_secs(),
        ),
        (
            "device_lost_mechanisms",
            "Mechanisms awaiting context termination after loss.",
            report.lost_mechanisms as u64,
        ),
    ] {
        gauge(&mut output, &format!("onnx_genai_{name}"), help, value);
    }
    counter(
        &mut output,
        "onnx_genai_device_lost_total",
        "Device loss notifications to the process memory manager.",
        report.device_losses,
    );
    counter(
        &mut output,
        "onnx_genai_memory_completion_unknown_total",
        "Managed releases with unproven stream or DMA completion.",
        report.completion_unknown,
    );
    output
}

#[cfg(feature = "metrics")]
fn counter(output: &mut String, name: &str, help: &str, value: u64) {
    writeln!(output, "# HELP {name} {help}").expect("String write");
    writeln!(output, "# TYPE {name} counter").expect("String write");
    writeln!(output, "{name} {value}").expect("String write");
}

#[cfg(feature = "metrics")]
fn gauge(output: &mut String, name: &str, help: &str, value: u64) {
    writeln!(output, "# HELP {name} {help}").expect("String write");
    writeln!(output, "# TYPE {name} gauge").expect("String write");
    writeln!(output, "{name} {value}").expect("String write");
}

/// A gauge that can go negative, for tri-state values where the third state is
/// "not yet known" and must not be reported as either of the other two.
#[cfg(feature = "metrics")]
fn signed_gauge(output: &mut String, name: &str, help: &str, value: i64) {
    writeln!(output, "# HELP {name} {help}").expect("String write");
    writeln!(output, "# TYPE {name} gauge").expect("String write");
    writeln!(output, "{name} {value}").expect("String write");
}

#[cfg(test)]
mod request_metric_tests {
    use super::*;

    #[test]
    fn overload_response_increments_rejections_exactly_once() {
        let registry = Registry::new();

        registry.request_finished("/v1/chat/completions", StatusCode::TOO_MANY_REQUESTS);

        assert_eq!(registry.rejections.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn unrelated_error_does_not_increment_rejections() {
        let registry = Registry::new();

        registry.request_finished("/v1/chat/completions", StatusCode::INTERNAL_SERVER_ERROR);

        assert_eq!(registry.rejections.load(Ordering::Relaxed), 0);
    }
}

#[cfg(feature = "metrics")]
fn histogram(output: &mut String, name: &str, help: &str, histogram: &LatencySnapshot) {
    writeln!(output, "# HELP {name} {help}").expect("String write");
    writeln!(output, "# TYPE {name} histogram").expect("String write");
    for (bound, bucket) in LATENCY_BUCKETS_NS.iter().zip(&histogram.buckets) {
        writeln!(
            output,
            "{name}_bucket{{le=\"{}\"}} {}",
            *bound as f64 / 1_000_000_000.0,
            bucket
        )
        .expect("String write");
    }
    let count = histogram.count;
    writeln!(output, "{name}_bucket{{le=\"+Inf\"}} {count}").expect("String write");
    writeln!(
        output,
        "{name}_sum {}",
        histogram.sum_ns as f64 / 1_000_000_000.0
    )
    .expect("String write");
    writeln!(output, "{name}_count {count}").expect("String write");
}

fn endpoint_index(path: &str) -> usize {
    match path {
        "/health" => 0,
        "/v1/models" => 1,
        "/v1/sessions" => 2,
        path if path.starts_with("/v1/sessions/") => 3,
        "/v1/completions" => 4,
        "/v1/chat/completions" => 5,
        "/v1/status" => 6,
        "/metrics" => 7,
        "/v1/debug/config" => 8,
        "/v1/debug/sessions" => 9,
        "/v1/debug/kv" => 10,
        "/v1/debug/trace/perfetto" => 12,
        "/v1/debug/trace" => 11,
        _ => 13,
    }
}

#[cfg(all(test, feature = "metrics"))]
mod tests {
    use super::*;
    use nxrt_engine::{Applicability, KvTelemetrySnapshot};

    fn sample() -> KvTelemetrySnapshot {
        KvTelemetrySnapshot {
            pages_in_use: 12,
            pages_shared: 3,
            hot_capacity: 64,
            page_size: 16,
            allocations: 100,
            allocation_failures: 2,
            frees: 88,
            hot_evictions: 5,
            prefix_evictions: 1,
        }
    }

    #[test]
    fn every_snapshot_field_reaches_the_exposition() {
        // A field added to the snapshot but never emitted would be invisible
        // with no symptom at the point of the omission, so pin all of them.
        let output = encode_kv_telemetry(Applicability::Applicable, &sample());
        for expected in [
            "onnx_genai_kv_pages_in_use 12",
            "onnx_genai_kv_pages_shared 3",
            "onnx_genai_kv_pages_capacity 64",
            "onnx_genai_kv_page_size_tokens 16",
            "onnx_genai_kv_page_allocations_total 100",
            "onnx_genai_kv_page_allocation_failures_total 2",
            "onnx_genai_kv_page_frees_total 88",
            "onnx_genai_kv_hot_evictions_total 5",
            "onnx_genai_kv_prefix_evictions_total 1",
        ] {
            assert!(
                output.contains(expected),
                "missing {expected} in:\n{output}"
            );
        }
    }

    /// Every emitted metric name uses the documented `onnx_genai_` prefix.
    ///
    /// # Why the other tests do not cover this
    ///
    /// The exposition tests pin metric names as **literals**, so they agree
    /// with whatever the emitter spells and stay green under a prefix that no
    /// documentation mentions. The whole memory-governor and KV-paging family
    /// was emitted as `onnxgenai_` -- no underscore -- for long enough that
    /// nobody could scrape it: the numbers were real, correct, and exported
    /// under a name that appears zero times in `docs/`.
    ///
    /// This asserts the *convention* rather than a list, so a family added
    /// tomorrow with the wrong prefix fails here instead of quietly producing
    /// an empty Grafana panel.
    #[test]
    fn every_emitted_metric_name_uses_the_documented_prefix() {
        let mut exposition = String::new();
        exposition.push_str(&encode_prometheus());
        exposition.push_str(&encode_kv_telemetry(Applicability::Applicable, &sample()));
        exposition.push_str(&encode_resource_governor_unavailable());

        let mut offenders = Vec::new();
        for line in exposition.lines() {
            // `# HELP <name> ...` / `# TYPE <name> ...` carry the name in the
            // third field; a sample line carries it first, possibly followed
            // by `{labels}`.
            let name = if let Some(rest) = line
                .strip_prefix("# HELP ")
                .or_else(|| line.strip_prefix("# TYPE "))
            {
                rest.split_whitespace().next()
            } else if line.starts_with('#') || line.trim().is_empty() {
                None
            } else {
                line.split_whitespace()
                    .next()
                    .map(|token| token.split('{').next().unwrap_or(token))
            };
            if let Some(name) = name
                && !name.starts_with("onnx_genai_")
            {
                offenders.push(name.to_string());
            }
        }

        assert!(
            offenders.is_empty(),
            "these metric names do not use the documented `onnx_genai_` prefix, \
             so nothing scraping the documented names will find them: {offenders:?}"
        );
    }

    #[test]
    fn prometheus_does_not_export_non_aggregate_weight_offload_gauges() {
        let output = encode_prometheus();
        for stale_name in [
            "onnx_genai_cuda_weight_offload_budget_bytes",
            "onnx_genai_cuda_weight_offload_peak_resident_bytes",
        ] {
            assert!(
                !output.contains(stale_name),
                "{stale_name} is per-residency state, not process truth, and must not be exported"
            );
        }
    }

    #[test]
    fn provider_weight_offload_metrics_are_process_activity_only() {
        use nxrt_engine::execution_metrics::{GlobalOffloadStats, ProviderOffloadStats};
        let mut output = String::new();
        encode_weight_offload(
            &mut output,
            ProviderOffloadStats {
                provider: "test_ep",
                stats: GlobalOffloadStats::default(),
            },
        );
        assert!(output.contains("onnx_genai_test_ep_weight_offload_hit_rate 0\n"));
        assert!(!output.contains("onnx_genai_cuda_"));
        output.clear();
        encode_weight_offload(
            &mut output,
            ProviderOffloadStats {
                provider: "cuda",
                stats: GlobalOffloadStats {
                    hits: u64::MAX,
                    page_ins: u64::MAX,
                    ..Default::default()
                },
            },
        );
        assert!(output.contains("onnx_genai_cuda_weight_offload_hit_rate 0.5\n"));
        for expected in [
            "# TYPE onnx_genai_cuda_weight_offload_page_ins_total counter",
            "# TYPE onnx_genai_cuda_weight_offload_hits_total counter",
            "# TYPE onnx_genai_cuda_weight_offload_evictions_total counter",
            "# TYPE onnx_genai_cuda_weight_offload_hit_rate gauge",
        ] {
            assert!(
                output.contains(expected),
                "missing expected process-wide offload metric {expected} in:\n{output}"
            );
        }
        for stale_name in [
            "onnx_genai_cuda_weight_offload_budget_bytes",
            "onnx_genai_cuda_weight_offload_peak_resident_bytes",
        ] {
            assert!(
                !output.contains(stale_name),
                "{stale_name} is per-residency state, not process truth, and must not be exported"
            );
        }
    }

    #[test]
    fn applicability_is_tri_state_and_never_omitted() {
        // The pending state must be reported, not dropped. A series that simply
        // stops is read as a scrape gap; and reporting 0 while the decode path
        // is still being chosen would assert "not applicable" about a pool that
        // may well be paged.
        for (state, expected) in [
            (
                Applicability::Applicable,
                "onnx_genai_kv_paging_applicable 1",
            ),
            (
                Applicability::NotApplicable,
                "onnx_genai_kv_paging_applicable 0",
            ),
            (Applicability::Unknown, "onnx_genai_kv_paging_applicable -1"),
        ] {
            let output = encode_kv_telemetry(state, &sample());
            assert!(
                output.contains(expected),
                "expected {expected} for {state:?} in:\n{output}"
            );
        }
    }

    #[test]
    fn counters_and_gauges_are_typed_correctly() {
        // Cumulative totals must be counters, live readings gauges: Prometheus
        // rate() on a gauge, or a counter reset alarm on a gauge, are both
        // silent misreadings rather than errors.
        let output = encode_kv_telemetry(Applicability::Applicable, &sample());
        assert!(output.contains("# TYPE onnx_genai_kv_page_allocations_total counter"));
        assert!(output.contains("# TYPE onnx_genai_kv_page_allocation_failures_total counter"));
        assert!(output.contains("# TYPE onnx_genai_kv_pages_in_use gauge"));
        assert!(output.contains("# TYPE onnx_genai_kv_paging_applicable gauge"));
    }

    #[test]
    fn counters_are_still_published_when_not_applicable() {
        // The numbers stay truthful readings of a real pool; what changes is
        // that the applicability flag tells a consumer not to chart them as a
        // live mechanism. Dropping them instead would look like a scrape gap.
        let output = encode_kv_telemetry(Applicability::NotApplicable, &sample());
        assert!(output.contains("onnx_genai_kv_pages_capacity 64"));
        assert!(output.contains("onnx_genai_kv_paging_applicable 0"));
    }
}

/// llama.cpp b12843 names, backed by execution observations rather than aliases
/// of this module's request/result counters. Durations are provider active work.
#[cfg(feature = "metrics")]
pub(crate) fn encode_llama_execution(
    s: &nxrt_engine::execution_metrics::ExecutionSnapshot,
) -> String {
    fn item(
        output: &mut String,
        name: &str,
        kind: &str,
        help: &str,
        value: impl std::fmt::Display,
    ) {
        writeln!(
            output,
            "# HELP llamacpp:{name} {help}\n# TYPE llamacpp:{name} {kind}\nllamacpp:{name} {value}"
        )
        .expect("String write");
    }
    let mut output = String::new();
    let complete = s.incomplete_observations == 0 && s.unclassified_forwards == 0;
    gauge(
        &mut output,
        "onnx_genai_llama_metrics_complete",
        "Execution observation coverage is complete for all work observed by this server authority.",
        u64::from(complete),
    );
    counter(
        &mut output,
        "onnx_genai_llama_metrics_unclassified_forwards_total",
        "Real forwards lacking an explicit phase; llama families are unavailable instead of reporting fabricated zeros.",
        s.unclassified_forwards,
    );
    counter(
        &mut output,
        "onnx_genai_llama_metrics_incomplete_observations_total",
        "Missing or foreign execution authority/occupancy observations.",
        s.incomplete_observations,
    );
    if !complete {
        return output;
    }
    for (name, help, value) in [
        (
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            s.prompt_tokens,
        ),
        (
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            s.cached_tokens,
        ),
        (
            "tokens_predicted_total",
            "Number of generation tokens selected",
            s.predicted_tokens,
        ),
        (
            "n_decode_total",
            "Actual ordinary decoder forwards, excluding speculative verification and multimodal work",
            s.ordinary_forwards,
        ),
        (
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            s.maximum_context,
        ),
        (
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens actually proposed",
            s.draft_tokens,
        ),
        (
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target",
            s.accepted_tokens,
        ),
        (
            "spec_decode_num_drafts_total",
            "Speculative: Total completed target verification steps",
            s.verification_steps,
        ),
    ] {
        item(&mut output, name, "counter", help, value);
    }
    item(
        &mut output,
        "prompt_seconds_total",
        "counter",
        "Total active provider prompt processing seconds",
        s.prompt_ns as f64 / 1e9,
    );
    item(
        &mut output,
        "tokens_predicted_seconds_total",
        "counter",
        "Total active provider generation processing seconds",
        s.predicted_ns as f64 / 1e9,
    );
    let rate = |tokens: u64, nanos: u64| {
        if nanos == 0 {
            0.0
        } else {
            tokens as f64 * 1e9 / nanos as f64
        }
    };
    item(
        &mut output,
        "prompt_tokens_seconds",
        "gauge",
        "Prompt throughput over work since the preceding scrape",
        rate(s.window_prompt_tokens, s.window_prompt_ns),
    );
    item(
        &mut output,
        "predicted_tokens_seconds",
        "gauge",
        "Generation throughput excluding each request's first token, since the preceding scrape",
        rate(s.window_generation_steps, s.window_generation_ns),
    );
    item(
        &mut output,
        "requests_processing",
        "gauge",
        "Number of processing inference requests",
        s.processing,
    );
    item(
        &mut output,
        "requests_deferred",
        "gauge",
        "Number of queued inference requests",
        s.deferred,
    );
    item(
        &mut output,
        "n_busy_slots_per_decode",
        "gauge",
        "Actual busy requests sampled per ordinary decoder forward",
        s.busy_slots as f64 / s.ordinary_forwards.max(1) as f64,
    );
    if !s.accepted_positions.is_empty() {
        output.push_str("# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total Accepted tokens per actual draft position\n# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n");
        for (position, value) in s.accepted_positions.iter().enumerate() {
            writeln!(output,"llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position=\"{position}\"}} {value}").expect("String write");
        }
    }
    output
}
pub(crate) fn rejections() -> u64 {
    REGISTRY.rejections.load(Ordering::Relaxed)
}
