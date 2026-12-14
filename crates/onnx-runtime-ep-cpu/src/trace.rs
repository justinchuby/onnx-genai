use onnx_runtime_ep_api::{TensorMut, TensorView};

/// Record this kernel's device, bytes and flops on the active op span.
///
/// Delegates to the shared implementation in `onnx-runtime-ep-api` so every
/// provider reports the same keys with the same meaning; this wrapper only
/// pins the device name and keeps the call sites short.
#[cfg(feature = "tracing")]
#[inline]
pub(crate) fn record_kernel_metrics(
    inputs: &[TensorView<'_>],
    outputs: &[TensorMut<'_>],
    flops: impl FnOnce() -> u64,
) {
    onnx_runtime_ep_api::tracing_helpers::record_kernel_metrics("cpu", inputs, outputs, flops);
}

#[cfg(not(feature = "tracing"))]
#[inline]
pub(crate) fn record_kernel_metrics(
    _inputs: &[TensorView<'_>],
    _outputs: &[TensorMut<'_>],
    _flops: impl FnOnce() -> u64,
) {
}

/// Open a span for one worker's slice of a fanned-out node (`TraceVerbosity::Full`).
///
/// Returns `None` when tracing is off or below `Full`, so the decode path pays
/// one relaxed atomic load. See `onnx_runtime_ep_api::tracing_helpers::kernel_worker_span` for
/// why this is a separate span rather than an annotation.
#[cfg(feature = "tracing")]
#[inline]
pub(crate) fn worker_span(label: &'static str) -> Option<onnx_runtime_tracer::SpanGuard> {
    onnx_runtime_ep_api::tracing_helpers::kernel_worker_span(label)
}

#[cfg(not(feature = "tracing"))]
#[inline]
pub(crate) fn worker_span(_label: &'static str) -> Option<()> {
    None
}

/// One optional lookup per routed operation. No active parent means one TLS
/// lookup and no allocation, clock read or process-global context access.
#[cfg(feature = "tracing")]
#[inline]
pub(crate) fn expert_calibration_context() -> Option<onnx_runtime_tracer::TraceContext> {
    full_expert_context(onnx_runtime_tracer::current_context()?)
}
#[cfg(feature = "tracing")]
fn full_expert_context(
    context: onnx_runtime_tracer::TraceContext,
) -> Option<onnx_runtime_tracer::TraceContext> {
    (context.is_enabled()
        && context
            .verbosity()
            .includes(onnx_runtime_tracer::TraceVerbosity::Full))
    .then_some(context)
}

#[cfg(feature = "tracing")]
pub(crate) fn expert_selection(
    context: &onnx_runtime_tracer::TraceContext,
    expert: usize,
    rows: usize,
    fragments: usize,
    tile_rows: usize,
    target: bool,
    policy: &'static str,
) {
    context.instant(
        "cpu.expert.selection",
        "expert.calibration",
        Some(
            onnx_runtime_tracer::Args::new()
                .with("expert", expert)
                .with("rows", rows)
                .with("fragments", fragments)
                .with("tile_rows", tile_rows)
                .with("target", target)
                .with("policy", policy),
        ),
    );
}

/// Synchronous fragment latency, excluding route lookup and weighted folding.
/// A dropped unfinished span says `incomplete` for either error or unwinding.
/// Only `ok` fragments belonging to an entirely successful run may be fitted.
#[cfg(feature = "tracing")]
pub(crate) fn expert_fragment_span(
    context: &onnx_runtime_tracer::TraceContext,
    expert: usize,
    rows: usize,
    tile_start: usize,
    tile_end: usize,
    target: bool,
    backend: &str,
) -> onnx_runtime_tracer::SpanGuard {
    context
        .span("cpu.expert.fragment", "expert.calibration")
        .with_args(
            onnx_runtime_tracer::Args::new()
                .with("expert", expert)
                .with("rows", rows)
                .with("tile_start", tile_start)
                .with("tile_end", tile_end)
                .with("target", target)
                .with("backend", backend)
                .with("outcome", "incomplete"),
        )
}
#[cfg(feature = "tracing")]
pub(crate) fn expert_fragment_completed(span: Option<onnx_runtime_tracer::SpanGuard>) {
    if let Some(mut span) = span {
        span.merge_args(onnx_runtime_tracer::Args::new().with("outcome", "ok"));
        // Record before the common weighted fold or subsequent expert work.
        drop(span);
    }
}

#[cfg(all(test, feature = "tracing"))]
mod expert_calibration_tests {
    use super::*;
    use onnx_runtime_tracer::{TraceContext, TracePhase, TraceVerbosity};

    #[test]
    fn actual_calibration_entry_requires_a_thread_local_parent() {
        // This is thread-local, so other tests may trace on other threads. Do
        // not mutate the process-global context merely to test the default gate.
        assert!(!onnx_runtime_tracer::tracing_active());
        assert!(expert_calibration_context().is_none());
    }

    #[test]
    fn full_events_preserve_group_fields_and_synchronous_completion_outcomes() {
        let (context, collector) = TraceContext::in_memory();
        context.set_verbosity(TraceVerbosity::Full);
        let parent = context.span("routed operation", "test");
        let context =
            expert_calibration_context().expect("local Full parent supplies its own context");
        expert_selection(&context, 7, 3, 2, 2, true, "estimated_costs");
        let fragment = expert_fragment_span(&context, 7, 2, 0, 2, true, "target-test");
        expert_fragment_completed(Some(fragment));
        fn failed_fragment(context: &TraceContext) -> Result<(), &'static str> {
            let _incomplete = expert_fragment_span(context, 7, 1, 2, 4, false, "cpu");
            Err("body failure before contribution completion")
        }
        assert!(failed_fragment(&context).is_err());
        drop(parent);
        let events: Vec<_> = collector
            .events()
            .into_iter()
            .filter(|event| event.cat == "expert.calibration")
            .collect();
        assert_eq!(events.len(), 3);
        let selection = &events[0];
        assert_eq!(selection.name, "cpu.expert.selection");
        assert_eq!(selection.ph, TracePhase::Instant);
        assert_eq!(selection.args.as_ref().unwrap()["expert"], 7);
        assert_eq!(selection.args.as_ref().unwrap()["rows"], 3);
        assert_eq!(selection.args.as_ref().unwrap()["fragments"], 2);
        assert_eq!(selection.args.as_ref().unwrap()["tile_rows"], 2);
        assert_eq!(selection.args.as_ref().unwrap()["target"], true);
        assert_eq!(
            selection.args.as_ref().unwrap()["policy"],
            "estimated_costs"
        );
        for (event, outcome, rows, target, backend) in [
            (&events[1], "ok", 2, true, "target-test"),
            (&events[2], "incomplete", 1, false, "cpu"),
        ] {
            assert_eq!(event.name, "cpu.expert.fragment");
            assert_eq!(event.ph, TracePhase::Complete);
            assert!(event.dur.is_some());
            assert_eq!(event.args.as_ref().unwrap()["expert"], 7);
            assert_eq!(event.args.as_ref().unwrap()["rows"], rows);
            assert_eq!(event.args.as_ref().unwrap()["target"], target);
            assert_eq!(event.args.as_ref().unwrap()["backend"], backend);
            assert_eq!(event.args.as_ref().unwrap()["outcome"], outcome);
        }
        assert_eq!(events[1].args.as_ref().unwrap()["tile_start"], 0);
        assert_eq!(events[1].args.as_ref().unwrap()["tile_end"], 2);
        assert_eq!(events[2].args.as_ref().unwrap()["tile_start"], 2);
        assert_eq!(events[2].args.as_ref().unwrap()["tile_end"], 4);
    }

    #[test]
    fn disabled_and_below_full_contexts_record_no_expert_events() {
        for enabled in [false, true] {
            let (context, collector) = TraceContext::in_memory();
            context.set_enabled(enabled);
            context.set_verbosity(if enabled {
                TraceVerbosity::Ops
            } else {
                TraceVerbosity::Full
            });
            let parent = context.span("local operation", "test");
            if let Some(context) = expert_calibration_context() {
                expert_selection(&context, 1, 3, 2, 2, false, "static_eligible");
                expert_fragment_completed(Some(expert_fragment_span(
                    &context, 1, 3, 0, 4, false, "cpu",
                )));
            }
            drop(parent);
            assert!(
                collector
                    .events()
                    .iter()
                    .all(|event| event.cat != "expert.calibration")
            );
        }
    }
}
