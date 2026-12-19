//! Profile and trace snapshots from the serving runtime and its providers.
pub use nxrt_ort::profile::{StageSnapshot, enabled, snapshot, tracing_enabled};
pub use nxrt_scheduler::TierSnapshot;

pub fn perfetto_trace_document() -> serde_json::Value {
    let mut document = nxrt_ort::profile::trace_document();
    let runtime_events = runtime_trace_events();
    if !runtime_events.is_empty()
        && let Some(events) = document
            .get_mut("traceEvents")
            .and_then(serde_json::Value::as_array_mut)
    {
        events.extend(runtime_events);
    }
    document
}

pub fn perfetto_event_count() -> usize {
    nxrt_ort::profile::trace_event_count() + runtime_trace_events().len()
}

/// Native runtime and execution-provider spans share the engine timeline when
/// the native backend is present. The server remains usable without it.
fn runtime_trace_events() -> Vec<serde_json::Value> {
    #[cfg(feature = "native-backend")]
    {
        nxrt_engine::runtime_trace::collected_events()
            .into_iter()
            .filter_map(|event| serde_json::to_value(event).ok())
            .collect()
    }
    #[cfg(not(feature = "native-backend"))]
    {
        Vec::new()
    }
}
