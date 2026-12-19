use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

use anyhow::Context;
use nxrt_engine::{
    ContinuousBatchAdmission, ContinuousBatchEvent, ContinuousBatchHandle, ContinuousBatchManager,
    FimConfig, GenerationControl, GovernorSnapshot, PipelineGenerateRequest,
};
use nxrt_engine::{Engine, GenerateOptions, GenerateRequest, GenerateToken, SessionId};
use tokio::sync::{mpsc, oneshot};

use crate::image_generation::ProducedImage;
#[cfg(feature = "native-backend")]
use crate::lease::ModelSessionPlacement;
use crate::metrics::GenerationMetrics;
#[cfg(feature = "native-backend")]
use crate::worker::SessionPlacement;
use crate::world_model::{ProducedTensor, ProducedWorldOutput};

use super::*;

pub(super) fn run_engine_driver<DropProbe>(mut worker: EngineWorkerState<DropProbe>) {
    let commands = worker
        .commands
        .take()
        .expect("engine worker command receiver is present");
    // Which driver runs is a capability question the engine answers: a package
    // whose decode path can advance several rows per forward pass gets the
    // continuous-batch driver, and everything else — including a package whose
    // components own separate caches — gets the per-request one. Neither driver
    // asks what kind of package it holds.
    if worker.continuous_batch_supported {
        tracing::info!(
            max_batch = worker.max_batch,
            "continuous batch driver enabled"
        );
        run_static_engine_driver(
            &mut worker.engine,
            commands,
            worker.max_batch,
            MicrobatchAdmission {
                stopping: worker.stopping.as_ref(),
                max_queue_depth: worker.max_queue_depth,
                generation_capacity: &worker.generation_capacity,
                worker_count: worker.worker_count,
            },
            &worker.resource_snapshot,
        );
    } else {
        tracing::info!(
            batch_supported = false,
            effective_max_batch = 1,
            "continuous batch driver disabled; using per-request engine path (single-sequence decode)"
        );
        run_fallback_engine_driver(
            &mut worker.engine,
            commands,
            &worker.stopping,
            &worker.resource_snapshot,
            worker.native_slot.as_ref(),
        );
    }
}

pub(super) fn reject_shutdown_command(command: DriverCommand) {
    let failure = DriverFailure {
        message: crate::shutdown::ServerStopping.to_string(),
        kind: DriverFailureKind::WorkerUnavailable,
    };
    match command {
        DriverCommand::Generate {
            admission, events, ..
        } => {
            crate::metrics::generation_queue_cancelled();
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(DriverEvent::Error(failure));
        }
        #[cfg(feature = "native-backend")]
        DriverCommand::StreamSpeech {
            admission, events, ..
        } => {
            crate::metrics::generation_queue_cancelled();
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(SpeechEvent::Error(failure));
        }
        _ => {}
    }
}

pub(super) fn run_fallback_engine_driver(
    engine: &mut Engine,
    mut rx: mpsc::Receiver<DriverCommand>,
    stopping: &Arc<std::sync::atomic::AtomicBool>,
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    slot: Option<&Arc<crate::slots::NativeSlot>>,
) {
    while let Some(command) = rx.blocking_recv() {
        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            rx.close();
            reject_shutdown_command(command);
            while let Ok(command) = rx.try_recv() {
                reject_shutdown_command(command);
            }
            break;
        }
        let mut completion = slot.map(crate::slots::NativeSlot::begin);
        handle_driver_command(engine, command, &mut completion);
        // Covers closed consumers and commands with owner-side handshakes.
        // Published terminal paths already completed this guard, so this is a no-op.
        publish_slot_completion(engine, &mut completion);
        refresh_resource_snapshot(resource_snapshot, engine);
    }
}

pub(super) fn run_static_engine_driver(
    engine: &mut Engine,
    mut rx: mpsc::Receiver<DriverCommand>,
    max_batch: usize,
    batch_admission: MicrobatchAdmission<'_>,
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
) {
    let stopping = batch_admission.stopping;
    // The current ContinuousBatchManager API accepts GenerateRequest only.
    // X-Session-Id requests keep using the driver's per-request engine path so
    // persistent engine KV/session semantics are preserved until the manager
    // grows a SessionId-aware submit API.
    let mut deferred = std::collections::VecDeque::new();
    loop {
        while let Ok(command) = rx.try_recv() {
            match command {
                command @ DriverCommand::Generate {
                    session_id: None,
                    input: None,
                    ..
                } => deferred.push_back(command),
                command => deferred.push_back(command),
            }
        }

        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            rx.close();
            for command in deferred.drain(..) {
                reject_shutdown_command(command);
            }
            while let Ok(command) = rx.try_recv() {
                reject_shutdown_command(command);
            }
            return;
        }
        let Some(first) = deferred.pop_front().or_else(|| rx.blocking_recv()) else {
            break;
        };

        // A retained sender can wake an idle worker after the first stop check.
        // Recheck before dispatching any command, including slot/realtime work.
        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            rx.close();
            reject_shutdown_command(first);
            for command in deferred.drain(..) {
                reject_shutdown_command(command);
            }
            while let Ok(command) = rx.try_recv() {
                reject_shutdown_command(command);
            }
            return;
        }

        match first {
            DriverCommand::Generate {
                delivery_mode,
                session_id: None,
                lease,
                request,
                tool_call_policy,
                input: None,
                admission,
                events,
                permit,
            } if !tool_call_policy.observes_output() => {
                run_static_batch_until_idle(
                    engine,
                    &mut rx,
                    &mut deferred,
                    max_batch,
                    batch_admission,
                    resource_snapshot,
                    PendingGeneration {
                        delivery_mode,
                        request: *request,
                        tool_call_policy,
                        lease,
                        admission,
                        events,
                        permit,
                    },
                );
                refresh_resource_snapshot(resource_snapshot, engine);
            }
            command => {
                handle_driver_command(engine, command, &mut None);
                refresh_resource_snapshot(resource_snapshot, engine);
            }
        }
    }
}

pub(super) fn refresh_resource_snapshot(
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    engine: &Engine,
) {
    *resource_snapshot
        .lock()
        .expect("resource snapshot mirror lock poisoned") = Some(engine.resource_snapshot());
}

pub(super) fn run_static_batch_until_idle(
    engine: &mut Engine,
    rx: &mut mpsc::Receiver<DriverCommand>,
    deferred: &mut VecDeque<DriverCommand>,
    max_batch: usize,
    admission: MicrobatchAdmission<'_>,
    resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    first: PendingGeneration,
) {
    let stopping = admission.stopping;
    let mut initial = vec![first];

    let started = Instant::now();
    let hard_deadline = started + MICROBATCH_MAX_WAIT;
    let mut soft_deadline = started + MICROBATCH_MIN_WAIT;
    let mut saw_pending_sibling = false;
    loop {
        let mut accepted = 0_usize;
        while initial.len() < max_batch {
            match deferred.pop_front() {
                Some(DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                }) if !tool_call_policy.observes_output() => {
                    initial.push(PendingGeneration {
                        delivery_mode,
                        request: *request,
                        tool_call_policy,
                        lease,
                        admission,
                        events,
                        permit,
                    });
                    accepted += 1;
                }
                Some(command) => {
                    deferred.push_front(command);
                    break;
                }
                None => break,
            }
        }
        while initial.len() < max_batch {
            match rx.try_recv() {
                Ok(DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                }) if !tool_call_policy.observes_output() => {
                    initial.push(PendingGeneration {
                        delivery_mode,
                        request: *request,
                        tool_call_policy,
                        lease,
                        admission,
                        events,
                        permit,
                    });
                    accepted += 1;
                }
                Ok(command) => deferred.push_back(command),
                Err(_) => break,
            }
        }
        if accepted > 0 {
            let settle_deadline = Instant::now() + MICROBATCH_SETTLE_WAIT;
            soft_deadline = soft_deadline.max(settle_deadline.min(hard_deadline));
        }
        if initial.len() >= max_batch {
            break;
        }

        let expected_this_batch = if admission.worker_count == 1 {
            // Preserve the pre-sharding batching heuristic byte-for-byte for
            // the default configuration.
            let in_flight = admission
                .max_queue_depth
                .saturating_sub(admission.generation_capacity.available_permits());
            let deferred_permit_holders = deferred_permit_holder_count(deferred);
            in_flight
                .saturating_sub(deferred_permit_holders)
                .min(max_batch)
        } else {
            // The global admission semaphore also counts turns assigned to
            // other workers. They must never influence this worker's batch.
            initial.len()
        };
        // Re-evaluated every iteration rather than latched: a sibling that was
        // expected and then drained (or was never batchable to begin with)
        // must stop holding this request at the hard deadline. Latching meant
        // one transient over-count pinned a lone request to the slow path for
        // the rest of the window.
        saw_pending_sibling = expected_this_batch > initial.len();
        if saw_pending_sibling {
            soft_deadline = hard_deadline;
        }

        let now = Instant::now();
        if now >= hard_deadline {
            break;
        }
        let step = admission_step(
            initial.len(),
            expected_this_batch,
            accepted,
            deferred.is_empty(),
            now >= soft_deadline,
        );
        if step == AdmissionStep::Admit {
            break;
        }
        let deadline = if step == AdmissionStep::WaitForSibling {
            hard_deadline
        } else {
            soft_deadline
        };
        let sleep_for = deadline
            .saturating_duration_since(now)
            .min(MICROBATCH_POLL_WAIT);
        if sleep_for.is_zero() {
            thread::yield_now();
        } else {
            thread::sleep(sleep_for);
        }
    }

    if stopping.load(std::sync::atomic::Ordering::Acquire) {
        for pending in initial {
            crate::metrics::generation_queue_cancelled();
            let failure = DriverFailure {
                message: crate::shutdown::ServerStopping.to_string(),
                kind: DriverFailureKind::WorkerUnavailable,
            };
            let _ = pending.admission.send(Err(failure.clone()));
            let _ = pending.events.try_send(DriverEvent::Error(failure));
        }
        return;
    }
    if initial.len() == 1 && !saw_pending_sibling {
        let pending = initial
            .pop()
            .expect("the first generation request was queued");
        run_generation(engine, &mut None, None, None, pending);
        return;
    }

    let formed_batch = if saw_pending_sibling || initial.len() > 1 {
        max_batch
    } else {
        initial.len().max(1).min(max_batch)
    };
    let mut manager = match engine.continuous_batch_manager(formed_batch) {
        Ok(manager) => manager,
        Err(err) => {
            crate::metrics::generation_queue_cancelled();
            for pending in initial {
                let failure =
                    DriverFailure::internal(format!("continuous batch setup failed: {err}"));
                let _ = pending.admission.send(Err(failure.clone()));
                let _ = pending.events.try_send(DriverEvent::Error(failure));
            }
            return;
        }
    };
    let mut routes: HashMap<usize, DriverRoute> = HashMap::new();
    let mut abandoned = HashMap::new();
    let mut reported_occupancy = nxrt_engine::BatchOccupancy::default();
    for pending in initial {
        submit_to_continuous_manager(&mut manager, &mut routes, &mut abandoned, pending);
    }

    loop {
        if stopping.load(std::sync::atomic::Ordering::Acquire) {
            for &id in routes.keys().chain(abandoned.keys()) {
                if let Err(error) = manager.cancel(ContinuousBatchHandle { id }) {
                    tracing::error!(%error, "cancel active batch row during server shutdown");
                }
            }
            for (_, mut route) in routes.drain().chain(abandoned.drain()) {
                let failure = DriverFailure {
                    message: crate::shutdown::ServerStopping.to_string(),
                    kind: DriverFailureKind::WorkerUnavailable,
                };
                if let Some(admission) = route.admission.take() {
                    let _ = admission.send(Err(failure.clone()));
                }
                let _ = route.events.try_send(DriverEvent::Error(failure));
            }
            return;
        }
        while routes.len() + abandoned.len() < manager.max_batch() {
            match deferred.pop_front() {
                Some(DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                }) if !tool_call_policy.observes_output() => {
                    submit_to_continuous_manager(
                        &mut manager,
                        &mut routes,
                        &mut abandoned,
                        PendingGeneration {
                            delivery_mode,
                            request: *request,
                            tool_call_policy,
                            lease,
                            admission,
                            events,
                            permit,
                        },
                    );
                }
                Some(command) => {
                    deferred.push_front(command);
                    break;
                }
                None => break,
            }
        }
        while let Ok(command) = rx.try_recv() {
            match command {
                DriverCommand::Generate {
                    delivery_mode,
                    session_id: None,
                    lease,
                    request,
                    tool_call_policy,
                    input: None,
                    admission,
                    events,
                    permit,
                } => {
                    if tool_call_policy.observes_output() {
                        deferred.push_back(DriverCommand::Generate {
                            delivery_mode,
                            session_id: None,
                            lease,
                            request,
                            tool_call_policy,
                            input: None,
                            admission,
                            events,
                            permit,
                        });
                    } else if routes.len() + abandoned.len() < manager.max_batch() {
                        submit_to_continuous_manager(
                            &mut manager,
                            &mut routes,
                            &mut abandoned,
                            PendingGeneration {
                                delivery_mode,
                                request: *request,
                                tool_call_policy,
                                lease,
                                admission,
                                events,
                                permit,
                            },
                        );
                    } else {
                        deferred.push_back(DriverCommand::Generate {
                            delivery_mode,
                            session_id: None,
                            lease,
                            request,
                            tool_call_policy,
                            input: None,
                            admission,
                            events,
                            permit,
                        });
                    }
                }
                // MUST stay above the catch-all: anything this returns `None`
                // for has been answered, and anything it hands back is parked
                // until the batch drains.
                command => {
                    if let Some(deferred_command) =
                        handle_or_defer_during_batch(resource_snapshot, command)
                    {
                        deferred.push_back(deferred_command);
                    }
                }
            }
        }

        cancel_abandoned_pending_admissions(&mut manager, &mut routes);
        manager.admit_pending();
        route_continuous_admissions(manager.poll_admissions(), &mut routes);
        if let Err(err) = manager.step() {
            let mut failure = DriverFailure::from_engine_error(&err);
            failure.message = format!("continuous batch generation failed: {err:#}");
            for (_, mut route) in routes.drain() {
                if let Some(sender) = route.admission.take() {
                    let _ = sender.send(Err(failure.clone()));
                }
                let _ = route.events.try_send(DriverEvent::Error(DriverFailure {
                    message: failure.message.clone(),
                    kind: failure.kind.clone(),
                }));
            }
            reported_occupancy = publish_batch_occupancy(manager.occupancy(), reported_occupancy);
            break;
        }
        route_continuous_admissions(manager.poll_admissions(), &mut routes);
        route_continuous_events(manager.poll(), &mut routes, &mut abandoned);
        reported_occupancy = publish_batch_occupancy(manager.occupancy(), reported_occupancy);
        if manager.is_idle() {
            // Ending the batch's declared pass is what reconciles its emit with
            // the tokens its executor committed, row by row. Doing it here
            // rather than dropping the manager is what keeps that check on the
            // path this server actually takes.
            //
            // The failure is *logged*, not routed: by the time the batch is
            // idle every route has been removed by the terminal event that
            // retired it, so there is nobody left to tell. What the log says is
            // that the tokens this batch already delivered are not the tokens
            // its declared workflow published — which is an operator-facing
            // fact about the build, not a per-request error.
            if let Err(err) = manager.drain() {
                tracing::error!(
                    error = %format!("{err:#}"),
                    steps = reported_occupancy.steps,
                    "the continuous batch's declared emit disagrees with the tokens its                      executor committed"
                );
            }
            break;
        }
    }
    tracing::info!(
        steps = reported_occupancy.steps,
        rows_advanced = reported_occupancy.rows_advanced,
        peak_rows = reported_occupancy.max_rows_in_step,
        max_batch = reported_occupancy.max_batch,
        mean_rows_per_step = reported_occupancy.mean_rows_per_step(),
        "continuous batch group drained"
    );
}

/// Publish the forwards issued since the last report to the process metrics.
///
/// The manager reports cumulative occupancy for its own lifetime, but the
/// registry accumulates across batch groups, so only the delta is added.
pub(super) fn publish_batch_occupancy(
    current: nxrt_engine::BatchOccupancy,
    reported: nxrt_engine::BatchOccupancy,
) -> nxrt_engine::BatchOccupancy {
    crate::metrics::batch_forwards_observed(
        current.steps.saturating_sub(reported.steps),
        current.rows_advanced.saturating_sub(reported.rows_advanced),
        current.max_rows_in_step,
        current.max_batch,
    );
    current
}

/// What the admission loop should do this iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AdmissionStep {
    /// Stop collecting and run what has been gathered.
    Admit,
    /// A sibling is outstanding; keep waiting until the hard deadline.
    WaitForSibling,
    /// Nothing is outstanding but the settle window has not closed.
    WaitToSettle,
}

/// Decide whether to keep collecting arrivals or admit what we have.
///
/// Extracted from the loop so the decision is testable without a live engine:
/// the loop needs a real driver thread, but this is a pure function of the
/// counts, and it is where both scheduling regressions lived.
pub(super) fn admission_step(
    collected: usize,
    expected_this_batch: usize,
    accepted_this_iteration: usize,
    deferred_is_empty: bool,
    settled: bool,
) -> AdmissionStep {
    // Re-derived every iteration rather than latched. A sibling that was
    // expected and then drained (or was never batchable) must stop holding this
    // request, otherwise one transient over-count pins a lone request to the
    // slow path for the rest of the window.
    if expected_this_batch > collected {
        return AdmissionStep::WaitForSibling;
    }
    // Nothing arriving, nothing outstanding: genuinely solo, so admit now
    // rather than sleeping out the settle window. Waiting here added that delay
    // to the first token of every solo generation on a batching-capable engine,
    // which is the opposite of what a solo fast path is for.
    if accepted_this_iteration == 0 && deferred_is_empty {
        return AdmissionStep::Admit;
    }
    if settled {
        AdmissionStep::Admit
    } else {
        AdmissionStep::WaitToSettle
    }
}

/// How many deferred commands are holding a `generation_capacity` permit.
///
/// This is subtracted from the in-flight count to estimate how many *other*
/// requests are still arriving, so it must match the set of commands that
/// actually take a permit — every one of `generate`, `generate_pipeline`,
/// `generate_fim`, `render_images`, `synthesize_speech`, and `embed` does.
///
/// Counting only the text-generation commands understated the deferred total,
/// which inflated `expected_this_batch` and latched `saw_pending_sibling` for a
/// sibling that did not exist. A lone request then waited out the hard deadline
/// and ran through the continuous-batch path by itself — the slow path this
/// admission logic exists to avoid.
pub(super) fn deferred_permit_holder_count(deferred: &VecDeque<DriverCommand>) -> usize {
    deferred
        .iter()
        .filter(|command| {
            #[cfg(feature = "native-backend")]
            if matches!(command, DriverCommand::StreamSpeech { .. }) {
                return true;
            }
            matches!(
                command,
                DriverCommand::Generate { .. }
                    | DriverCommand::GenerateImage { .. }
                    | DriverCommand::RunWorldWorkflow { .. }
                    | DriverCommand::GenerateFim { .. }
                    | DriverCommand::SynthesizeSpeech { .. }
                    | DriverCommand::Embed { .. }
                    | DriverCommand::ScorePair { .. }
                    | DriverCommand::Decide { .. }
                    | DriverCommand::Transcribe { .. }
                    | DriverCommand::Prefill { .. }
            )
        })
        .count()
}

/// Decides what the static-batch loop does with a command that is not a new
/// generation: `None` means it was answered here and now, `Some` means it is
/// parked until the batch drains.
///
/// Read-only observability must be answered here. `/v1/resources` exists to
/// report on a running batch, so deferring its snapshot makes it readable only
/// when there is no batch left to report on -- the request appears to hang for
/// the entire duration of every in-flight generation.
///
/// Commands that *reconfigure* engine state are deferred until the batch drains by design.
/// Only read-only observability is answered immediately here.
pub(crate) fn handle_or_defer_during_batch(
    _resource_snapshot: &Mutex<Option<GovernorSnapshot>>,
    command: DriverCommand,
) -> Option<DriverCommand> {
    match command {
        // The variant itself is `#[cfg(test)]`: in production `/v1/resources`
        // reads the same mirror directly rather than routing through the driver.
        #[cfg(test)]
        DriverCommand::ResourceSnapshot(reply) => {
            // Served from the mirror, not from `&Engine`: during a batch the
            // engine is mutably borrowed by the ContinuousBatchManager, and the
            // point of answering here rather than deferring is that
            // `/v1/resources` must not appear to hang until every in-flight
            // generation completes. The mirror is the same value that endpoint
            // serves elsewhere, refreshed by `refresh_resource_snapshot`.
            let snapshot = _resource_snapshot
                .lock()
                .ok()
                .and_then(|guard| guard.clone());
            if let Some(snapshot) = snapshot {
                let _ = reply.send(Ok(snapshot));
                return None;
            }
            // No mirror yet: defer rather than fabricate one.
            Some(DriverCommand::ResourceSnapshot(reply))
        }
        other => Some(other),
    }
}

pub(super) fn submit_to_continuous_manager(
    manager: &mut ContinuousBatchManager<'_>,
    routes: &mut HashMap<usize, DriverRoute>,
    abandoned: &mut HashMap<usize, DriverRoute>,
    pending: PendingGeneration,
) {
    let PendingGeneration {
        delivery_mode: _delivery_mode,
        mut request,
        tool_call_policy,
        lease,
        admission,
        events,
        permit,
    } = pending;
    request.options.execution_ticket = Some(permit.execution_request.ticket());
    // The continuous manager retains its declared per-row publication and
    // cancellation semantics. Carrying the wire mode to this boundary does not
    // make it a Native per-quantum streaming executor.
    debug_assert!(!tool_call_policy.observes_output());
    match manager.submit(request) {
        Ok(handle) => {
            routes.insert(
                handle.id,
                DriverRoute {
                    admission: Some(admission),
                    events,
                    _permit: permit,
                    // The row now owns the lease: whichever way it is retired —
                    // finished, rejected, or abandoned by a disconnected client —
                    // the route is dropped and the session becomes leasable again.
                    _lease: lease,
                    metrics: GenerationMetrics::start(),
                },
            );
            route_continuous_admissions(manager.poll_admissions(), routes);
            route_continuous_events(manager.poll(), routes, abandoned);
        }
        Err(err) => {
            crate::metrics::generation_queue_cancelled();
            let failure = DriverFailure::from_engine_error(&err);
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(DriverEvent::Error(failure));
        }
    }
}

pub(super) fn route_continuous_admissions(
    admissions: Vec<ContinuousBatchAdmission>,
    routes: &mut HashMap<usize, DriverRoute>,
) {
    for admission in admissions {
        match admission {
            ContinuousBatchAdmission::Assigned { handle } => {
                if let Some(route) = routes.get_mut(&handle.id)
                    && let Some(sender) = route.admission.take()
                {
                    let _ = sender.send(Ok(()));
                }
            }
            ContinuousBatchAdmission::Rejected { handle, error } => {
                let Some(mut route) = routes.remove(&handle.id) else {
                    continue;
                };
                let failure = DriverFailure::from_engine_error(&error);
                if let Some(sender) = route.admission.take() {
                    let _ = sender.send(Err(failure.clone()));
                }
                let _ = route.events.try_send(DriverEvent::Error(failure));
            }
        }
    }
}

pub(super) fn cancel_abandoned_pending_admissions(
    manager: &mut ContinuousBatchManager<'_>,
    routes: &mut HashMap<usize, DriverRoute>,
) {
    let cancelled = routes
        .iter()
        .filter_map(|(&id, route)| {
            route
                .admission
                .as_ref()
                .is_some_and(oneshot::Sender::is_closed)
                .then_some(id)
                .filter(|_| route.events.is_closed())
        })
        .collect::<Vec<_>>();
    for id in cancelled {
        if manager.cancel_pending(ContinuousBatchHandle { id }) {
            routes.remove(&id);
            crate::metrics::generation_queue_cancelled();
        }
    }
}

pub(super) fn route_continuous_events(
    events: Vec<ContinuousBatchEvent>,
    routes: &mut HashMap<usize, DriverRoute>,
    abandoned: &mut HashMap<usize, DriverRoute>,
) {
    for event in events {
        match event {
            ContinuousBatchEvent::Token { handle, token } => {
                // A *disconnected* consumer loses its route immediately: the driver
                // keeps stepping every other row while the manager retires the
                // abandoned one. A consumer that is merely behind gets backpressure
                // instead — dropping its route would discard the tokens it has not
                // read yet along with the terminal event, turning a live request
                // into a truncated stream once the bounded channel filled up.
                let delivery_failed = if let Some(route) = routes.get_mut(&handle.id) {
                    route.metrics.token();
                    deliver_driver_event(&route.events, DriverEvent::Token(token), DELIVERY_GRACE)
                        .is_err()
                } else {
                    false
                };
                if delivery_failed && let Some(route) = routes.remove(&handle.id) {
                    abandoned.insert(handle.id, route);
                }
            }
            ContinuousBatchEvent::Finished { handle, result } => {
                if let Some(mut route) = routes.remove(&handle.id) {
                    route
                        .metrics
                        .result(result.token_ids.len(), result.prefix_cache_hit_len);
                    // The terminal event must reach the consumer even when the
                    // channel is momentarily full; losing it closes the stream and
                    // the caller reports "generation stream ended before result".
                    let events = route.events.clone();
                    drop(route);
                    let _ = deliver_driver_event(
                        &events,
                        DriverEvent::Finished(result),
                        DELIVERY_GRACE,
                    );
                } else if let Some(mut route) = abandoned.remove(&handle.id) {
                    route
                        .metrics
                        .result(result.token_ids.len(), result.prefix_cache_hit_len);
                }
            }
            ContinuousBatchEvent::Aborted {
                handle,
                outcome,
                error,
            } => {
                let failure = DriverFailure::internal(format!(
                    "generation turn aborted to its committed baseline ({outcome:?}): {error}"
                ));
                if let Some(mut route) = routes.remove(&handle.id) {
                    if let Some(sender) = route.admission.take() {
                        let _ = sender.send(Err(failure.clone()));
                    }
                    let _ = deliver_driver_event(
                        &route.events,
                        DriverEvent::Error(failure),
                        DELIVERY_GRACE,
                    );
                }
                abandoned.remove(&handle.id);
            }
        }
    }
}

pub(super) fn publish_slot_completion(
    engine: &Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
) {
    if let Some(completion) = completion {
        completion.finish(engine);
    }
}
pub(super) fn complete_driver_reply<T, P>(
    engine: &Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
    reply: oneshot::Sender<T>,
    result: T,
    permit: P,
) {
    publish_slot_completion(engine, completion);
    drop(permit);
    let _ = reply.send(result);
}
pub(super) fn handle_driver_command(
    engine: &mut Engine,
    mut command: DriverCommand,
    completion: &mut Option<crate::slots::SlotExecution>,
) {
    #[cfg(feature = "native-backend")]
    if let DriverCommand::StreamSpeech {
        authority, events, ..
    } = &command
        && (authority.is_cancelled() || events.is_closed())
    {
        crate::metrics::generation_queue_cancelled();
        publish_slot_completion(engine, completion);
        return;
    }
    #[cfg(feature = "native-backend")]
    if let DriverCommand::StreamSpeech {
        request, permit, ..
    } = &mut command
    {
        permit.start();
        request.options.execution_ticket = Some(permit.execution_request.ticket());
    }
    match &mut command {
        DriverCommand::Generate { permit, .. }
        | DriverCommand::GenerateFim { permit, .. }
        | DriverCommand::Prefill { permit, .. }
        | DriverCommand::Transcribe { permit, .. }
        | DriverCommand::Decide { permit, .. }
        | DriverCommand::ScorePair { permit, .. }
        | DriverCommand::Embed { permit, .. }
        | DriverCommand::GenerateImage { permit, .. }
        | DriverCommand::RunWorldWorkflow { permit, .. }
        | DriverCommand::SynthesizeSpeech { permit, .. } => permit.start(),
        _ => {}
    }
    match &mut command {
        DriverCommand::Generate {
            request, permit, ..
        } => request.options.execution_ticket = Some(permit.execution_request.ticket()),
        DriverCommand::GenerateFim {
            options, permit, ..
        } => options.execution_ticket = Some(permit.execution_request.ticket()),
        _ => {}
    }
    let _phase = nxrt_engine::execution_metrics::phase_for_worker_command(match &command {
        #[cfg(feature = "native-backend")]
        DriverCommand::StreamSpeech { .. } => {
            nxrt_engine::execution_metrics::ExecutionClass::Multimodal
        }
        DriverCommand::Prefill { .. }
        | DriverCommand::Embed { .. }
        | DriverCommand::Decide { .. }
        | DriverCommand::ScorePair { .. } => nxrt_engine::execution_metrics::ExecutionClass::Prompt,
        DriverCommand::Transcribe { .. }
        | DriverCommand::GenerateImage { .. }
        | DriverCommand::RunWorldWorkflow { .. }
        | DriverCommand::SynthesizeSpeech { .. } => {
            nxrt_engine::execution_metrics::ExecutionClass::Multimodal
        }
        _ => nxrt_engine::execution_metrics::ExecutionClass::Unclassified,
    });
    match command {
        DriverCommand::Shutdown => {}
        DriverCommand::Realtime(command) => command.run(engine),
        DriverCommand::Slot {
            operation,
            response,
            _permit,
        } => {
            if !response.is_closed() {
                let result = operation.run(engine);
                complete_driver_reply(engine, completion, response, result, _permit);
            }
        }
        DriverCommand::CreateSession {
            reservation,
            acknowledgement,
            response,
        } => {
            let session_id = match engine.create_session() {
                Ok(session_id) => session_id,
                Err(error) => {
                    let _ = response.send(Err(error));
                    return;
                }
            };
            let committed = match reservation.commit() {
                Ok(committed) => committed,
                Err(error) => {
                    let _ = engine.close_session(session_id);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            if response.send(Ok(session_id)).is_err() || acknowledgement.recv().is_err() {
                let _ = engine.close_session(session_id);
                return;
            }
            committed.persist();
        }
        DriverCommand::ForkSession {
            source,
            position,
            reservation,
            acknowledgement,
            publication_done,
            response,
        } => {
            let held_source = source;
            let plan = match engine
                .prepare_session_fork(held_source.placement().engine_session_id, position)
            {
                Ok(plan) => plan,
                Err(error) => {
                    drop(held_source);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            let child = match engine.fork_session(plan) {
                Ok(child) => child,
                Err(error) => {
                    drop(held_source);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            let committed = match reservation.commit() {
                Ok(committed) => committed,
                Err(error) => {
                    let _ = engine.close_session(child);
                    drop(held_source);
                    let _ = response.send(Err(anyhow::Error::new(error)));
                    return;
                }
            };
            if response.send(Ok(child)).is_err() || acknowledgement.recv().is_err() {
                let closed = engine.close_session(child).with_context(|| format!("could not close unpublished fork child {child}; reload this model to discard the unreachable child before retrying"));
                if closed.is_ok() {
                    drop(committed);
                } else {
                    committed.persist();
                }
                drop(held_source);
                let _ = publication_done.send(closed.map(|()| ForkPublicationOutcome::Cancelled));
                return;
            }
            committed.persist();
            drop(held_source);
            let _ = publication_done.send(Ok(ForkPublicationOutcome::Published));
        }
        DriverCommand::SpeculativeControl {
            operation,
            response,
        } => {
            let outcome = match operation {
                SpeculativeControlOp::Status => Ok(engine.speculative_pool_status()),
                SpeculativeControlOp::Switch(mode) => engine.set_active_speculative_mode(mode),
                SpeculativeControlOp::Attach {
                    kind,
                    path,
                    activate,
                } => engine.attach_speculative_sidecar_and_activate(kind, &path, activate),
                SpeculativeControlOp::Detach { kind } => engine.detach_speculative_sidecar(kind),
            };
            let _ = response.send(outcome);
        }
        DriverCommand::CloseSession {
            lease,
            accounting,
            response,
        } => {
            let held_lease = lease;
            let result = engine.close_session(held_lease.placement().engine_session_id);
            if result.is_ok() {
                accounting.session_closed();
            }
            drop(held_lease);
            complete_driver_reply(engine, completion, response, result, ());
        }
        #[cfg(feature = "native-backend")]
        DriverCommand::ExportWorkflowSession {
            source,
            limits,
            response,
        } => {
            let result = (|| {
                use std::io::Seek;
                let mut file =
                    tempfile::tempfile().context("open private workflow migration scratch file")?;
                engine.write_workflow_session_state(
                    source.placement().engine_session_id,
                    &mut file,
                    limits,
                )?;
                file.rewind()
                    .context("rewind workflow migration capsule before transfer")?;
                Ok((source, file))
            })();
            complete_driver_reply(engine, completion, response, result, ());
        }
        #[cfg(feature = "native-backend")]
        DriverCommand::ImportWorkflowSession {
            source,
            registry,
            client_id,
            reservation,
            model_instance,
            mut file,
            limits,
            response,
        } => {
            let result = (|| {
                let worker = reservation.worker();
                let committed = reservation.commit()?;
                let session = engine
                    .create_session()
                    .context("create destination workflow session")?;
                let placement = SessionPlacement::new(worker, session, model_instance);
                let binding = ModelSessionPlacement::new(source.model().clone(), placement);
                let publication = (|| {
                    engine.restore_workflow_session_state(session, &mut file, limits)?;
                    registry.publish_migration(&client_id, &source, binding)
                })();
                if let Err(error) = publication {
                    if let Err(close) = engine.close_session(session) {
                        committed.persist();
                        return Err(close.context(format!("migration publication refused ({error:#}); could not discard unpublished destination session {session}; reload the destination worker")));
                    }
                    return Err(error);
                }
                committed.persist();
                Ok((source, placement))
            })();
            complete_driver_reply(engine, completion, response, result, ());
        }
        DriverCommand::SessionTokenCount {
            session_id,
            response,
        } => {
            let result = engine.session_token_count(session_id);
            complete_driver_reply(engine, completion, response, result, ());
        }
        DriverCommand::SessionPrefillCarry {
            session_id,
            response,
        } => {
            let result = engine.session_prefill_carry(session_id);
            complete_driver_reply(engine, completion, response, result, ());
        }
        DriverCommand::Generate {
            delivery_mode,
            session_id,
            lease,
            request,
            tool_call_policy,
            input,
            admission,
            events,
            permit,
        } => run_generation(
            engine,
            completion,
            session_id,
            input,
            PendingGeneration {
                delivery_mode,
                request: *request,
                tool_call_policy,
                lease,
                admission,
                events,
                permit,
            },
        ),
        DriverCommand::GenerateFim {
            delivery_mode,
            tokens,
            fim_config,
            options,
            admission,
            events,
            permit,
        } => run_fim_generation(
            engine,
            completion,
            tokens,
            fim_config,
            *options,
            delivery_mode,
            (admission, events, permit),
        ),
        // Speech and image are workflow outputs: the package either declares
        // one with the right role or it does not, and the runtime says which.
        // Refusing them up front by package kind would have been a guess about
        // the same question the workflow already answers.
        #[cfg(feature = "native-backend")]
        DriverCommand::StreamSpeech {
            request,
            audio_output,
            format,
            authority,
            admission,
            events,
            permit,
        } => {
            let metrics = GenerationMetrics::start();
            let mut admission = Some(admission);
            let mut on_admission = |info: &nxrt_engine::pipeline::AudioStreamFormat| {
                if let Some(sender) = admission.take() {
                    let _ = sender.send(Ok(info.clone()));
                }
            };
            let mut sink = NativePcmSink {
                events: events.clone(),
            };
            let cancellation = authority.clone();
            let result = engine.generate_committed_pcm_stream(
                *request,
                &audio_output,
                format,
                authority,
                Some(&mut on_admission),
                &mut sink,
            );
            // Release the worker before publishing a terminal result, so retry
            // observes the same owner as available after the body completes.
            publish_slot_completion(engine, completion);
            drop(permit);
            drop(metrics);
            match result {
                Ok(_) => deliver_speech_event(&events, SpeechEvent::Finished),
                Err(error) => {
                    if cancellation.is_cancelled()
                        || error.chain().any(|cause| cause.is::<DriverDeliveryError>())
                    {
                        tracing::debug!(output = %audio_output, error = %format!("{error:#}"), "PCM speech delivery stopped");
                    } else {
                        tracing::warn!(output = %audio_output, error = %format!("{error:#}"), "PCM speech generation failed");
                    }
                    let failure = DriverFailure::from_engine_error(&error);
                    if let Some(sender) = admission.take() {
                        let _ = sender.send(Err(failure.clone()));
                    }
                    deliver_speech_event(&events, SpeechEvent::Error(failure));
                }
            }
        }
        DriverCommand::SynthesizeSpeech {
            request,
            audio_output,
            format,
            reply,
            permit,
        } => {
            let _permit = permit;
            let result = engine
                .run_generation_outputs(PipelineGenerateRequest::new(*request))
                .and_then(|outputs| engine.encode_audio_output(&outputs, &audio_output, format));
            complete_driver_reply(engine, completion, reply, result, _permit);
        }
        DriverCommand::GenerateImage {
            request,
            reply,
            permit: _permit,
            track_metrics,
        } => {
            let _metrics = track_metrics.then(GenerationMetrics::start);
            let result = (|| {
                let outputs = engine.run_pipeline_outputs(request.into_pipeline()?)?;
                let image = engine
                    .structured_output_for_role(
                        &outputs,
                        nxrt_engine::pipeline::WorkflowOutputRole::Image,
                    )
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "workflow completed without emitting its declared image output"
                        )
                    })?;
                Ok(ProducedImage {
                    values: image.to_vec_f32_lossy()?,
                    shape: image.shape().to_vec(),
                })
            })();
            complete_driver_reply(engine, completion, reply, result, (_permit, _metrics));
        }
        DriverCommand::RunWorldWorkflow {
            request,
            reply,
            permit: _permit,
        } => {
            let _metrics = GenerationMetrics::start();
            let result = (|| {
                let workflow_name = request.workflow_name.clone();
                let image_name = request.image_output_name.clone();
                let video_name = request.video_output_name.clone();
                let audio_name = request.audio_output_name.clone();
                let action_name = request.action_output_name.clone();
                let outputs = engine.run_named_pipeline_outputs(
                    workflow_name.as_deref(),
                    request.into_pipeline()?,
                )?;
                let extract = |name: Option<String>| -> anyhow::Result<Option<ProducedTensor>> {
                    let Some(name) = name else {
                        return Ok(None);
                    };
                    let Some(value) = engine.structured_output_for_name(&outputs, &name) else {
                        return Ok(None);
                    };
                    Ok(Some(ProducedTensor {
                        values: value.to_vec_f32_lossy()?,
                        shape: value.shape().to_vec(),
                    }))
                };
                Ok(ProducedWorldOutput {
                    image: extract(image_name)?,
                    video: extract(video_name)?,
                    audio: extract(audio_name)?,
                    action: extract(action_name)?,
                })
            })();
            complete_driver_reply(engine, completion, reply, result, (_permit, _metrics));
        }
        DriverCommand::Prefill {
            request,
            admission,
            control,
            reply,
            permit: _permit,
        } => {
            let mut admission = Some(admission);
            let result = engine
                .prefill_with_callbacks(
                    request,
                    Some(control),
                    Some(&mut || {
                        if let Some(sender) = admission.take() {
                            let _ = sender.send(Ok(()));
                        }
                    }),
                )
                .map_err(|error| DriverFailure::from_engine_error(&error));
            let rejected = admission.zip(result.as_ref().err().cloned());
            if let Ok(result) = &result {
                crate::metrics::add_prompt_tokens(result.prompt_tokens);
            }
            complete_driver_reply(engine, completion, reply, result, _permit);
            if let Some((sender, failure)) = rejected {
                let _ = sender.send(Err(failure));
            }
        }
        DriverCommand::Transcribe {
            request,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.transcribe(*request);
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::Decide {
            request,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.decide(*request);
                if let Ok(result) = &result {
                    crate::metrics::add_prompt_tokens(result.prompt_tokens());
                }
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::DecideBatch {
            request,
            control,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.decide_batch_with_control(*request, control);
                if let Ok(result) = &result {
                    crate::metrics::add_prompt_tokens(result.prompt_tokens());
                }
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::ScorePair {
            pair,
            reply,
            permit: _permit,
        } => {
            if !reply.is_closed() {
                let result = engine.score_reranking_pair(*pair);
                if let Ok(score) = &result {
                    crate::metrics::add_prompt_tokens(score.prompt_tokens);
                }
                complete_driver_reply(engine, completion, reply, result, _permit);
            }
        }
        DriverCommand::Embed {
            input_ids,
            options,
            reply,
            permit: _permit,
        } => {
            let result = engine.embed_with_options(&input_ids, options);
            complete_driver_reply(engine, completion, reply, result, _permit);
        }
        #[cfg(test)]
        DriverCommand::ResourceSnapshot(reply) => {
            let result = Ok(engine.resource_snapshot());
            complete_driver_reply(engine, completion, reply, result, ());
        }
        #[cfg(test)]
        DriverCommand::MemoryPlanHoldings(reply) => {
            let _ = reply.send(engine.governor().leased_breakdown());
        }
        DriverCommand::SetVramLimit { limit, reply } => {
            let result = engine
                .set_vram_limit(limit)
                .map(|_| engine.resource_snapshot());
            complete_driver_reply(engine, completion, reply, Ok(result), ());
        }
        #[cfg(test)]
        DriverCommand::BarrierGenerate {
            session_id,
            barrier,
            request,
            response,
        } => {
            barrier.wait();
            let result = engine.generate_in_session(session_id, *request);
            publish_slot_completion(engine, completion);
            let _ = response.send(result);
        }
        #[cfg(test)]
        DriverCommand::Block { entered, release } => {
            let _ = entered.send(());
            let _ = release.recv();
        }
        #[cfg(test)]
        DriverCommand::Panic => panic!("injected worker failure"),
    }
}

/// How long a consumer may hold up the driver before it counts as stalled.
///
/// The driver serves every generation — batched rows and solo requests alike —
/// from one thread, so a consumer that stops reading holds up everyone behind
/// it. Two bounds pin this value. It must be far longer than the microseconds
/// an awake receiver needs to drain a `DRIVER_OUTPUT_BUFFER`-sized burst, so a
/// consumer that is merely *behind* is never mistaken for a dead one. And it
/// must stay well inside the time a caller is willing to wait for an unrelated
/// request, because abandoning a consumer that has genuinely stopped reading is
/// what preserves the guarantee that no single route can wedge the driver.
pub(super) const DELIVERY_GRACE: Duration = Duration::from_secs(1);

/// How often to retry a full channel while waiting out the grace period.
pub(super) const DELIVERY_RETRY_INTERVAL: Duration = Duration::from_millis(1);

/// Deliver a driver event, waiting briefly for capacity instead of dropping the
/// route the moment its channel is full.
///
/// `try_send` alone cannot tell "the consumer went away" from "the consumer is
/// briefly behind", and the bounded channel holds only `DRIVER_OUTPUT_BUFFER`
/// events. Treating a full buffer as a disconnect aborted every generation
/// longer than the buffer — "stream receiver closed: no available capacity" —
/// while the client was still connected and reading, and then dropped the
/// terminal event into that same full buffer, so the caller was told
/// "generation stream ended before result" instead of what actually went wrong.
///
/// Driver generation runs on a dedicated OS thread, never on the async runtime,
/// so waiting here parks that one thread rather than stalling the reactor. The
/// wait is bounded by `grace` so a consumer that has genuinely stopped reading
/// still loses its route and cannot wedge other rows.
pub(super) fn deliver_driver_event(
    events: &DriverEventSender,
    event: DriverEvent,
    grace: Duration,
) -> Result<(), DriverDeliveryError> {
    let mut pending = match events.try_send(event) {
        Ok(()) => return Ok(()),
        Err(mpsc::error::TrySendError::Full(event)) => event,
        Err(mpsc::error::TrySendError::Closed(_)) => {
            return Err(DriverDeliveryError::Disconnected);
        }
    };
    let deadline = Instant::now() + grace;
    loop {
        if Instant::now() >= deadline {
            return Err(DriverDeliveryError::Stalled);
        }
        thread::sleep(DELIVERY_RETRY_INTERVAL);
        pending = match events.try_send(*pending) {
            Ok(()) => return Ok(()),
            Err(mpsc::error::TrySendError::Full(event)) => event,
            Err(mpsc::error::TrySendError::Closed(_)) => {
                return Err(DriverDeliveryError::Disconnected);
            }
        };
    }
}

/// Deliver one event to a single request's own output channel.
///
/// The solo paths own their channel outright and have nothing to report a
/// typed stall to, so they take the default grace and surface either failure as
/// an ordinary error that ends the generation.
pub(super) fn deliver_event(events: &DriverEventSender, event: DriverEvent) -> anyhow::Result<()> {
    deliver_driver_event(events, event, DELIVERY_GRACE).map_err(anyhow::Error::new)
}

/// Why a driver event could not be handed to its consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DriverDeliveryError {
    /// The receiver was dropped.
    Disconnected,
    /// The receiver is still alive but stopped draining within the grace period.
    Stalled,
}

impl std::fmt::Display for DriverDeliveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disconnected => formatter.write_str("stream receiver closed"),
            Self::Stalled => {
                formatter.write_str("stream consumer stalled: output buffer stayed full")
            }
        }
    }
}

impl std::error::Error for DriverDeliveryError {}

/// Run one generation, from whatever the request carried.
///
/// One function, because there is one runtime beneath it. A session id names
/// the conversation to continue and the engine resolves what continues it; the
/// bound tensors are what the request arrived with, and a request carrying them
/// is bound as a workflow request because that is the only way to deliver them.
/// Neither branch asks what kind of package is loaded.
pub(super) fn generation_control_for_events(events: &DriverEventSender) -> GenerationControl {
    let cancellation_events = events.clone();
    let progress_events = events.clone();
    // Shutdown withdraws admission and rejects queued commands. An already
    // admitted turn drains; its real receiver still governs cancellation.
    GenerationControl::from_cancellation_probe(move || cancellation_events.is_closed())
        .with_prompt_progress(move |progress| {
            deliver_event(&progress_events, DriverEvent::PromptProgress(progress))
        })
}

pub(super) fn run_generation(
    engine: &mut Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
    session_id: Option<SessionId>,
    input: Option<GenerationMedia>,
    pending: PendingGeneration,
) {
    let PendingGeneration {
        delivery_mode,
        request,
        tool_call_policy,
        lease,
        admission,
        events,
        permit,
    } = pending;
    let metrics = GenerationMetrics::start();
    #[cfg(feature = "native-backend")]
    let (tensors, windowed) = match input {
        Some(GenerationMedia::Tensors(input)) => (Some(input), None),
        Some(GenerationMedia::WindowedCpu(input)) => (None, Some(input)),
        None => (None, None),
    };
    #[cfg(not(feature = "native-backend"))]
    let tensors = input.map(|GenerationMedia::Tensors(input)| input);
    let bound = match tensors
        .map(|input| {
            input.bind(
                PipelineGenerateRequest::new(request.clone())
                    .with_tool_call_policy(tool_call_policy.clone()),
            )
        })
        .transpose()
    {
        Ok(bound) => bound,
        Err(error) => {
            let failure = DriverFailure::internal(format!("{error:#}"));
            publish_slot_completion(engine, completion);
            drop(permit);
            let _ = admission.send(Err(failure.clone()));
            let _ = events.try_send(DriverEvent::Error(failure));
            return;
        }
    };
    // Tensor-bound requests keep their declared workflow transaction. Plain
    // Native streams select a committed decoder cursor explicitly below.
    let _ = delivery_mode; // Also consumed by reference-only feature builds.
    let generation_control = generation_control_for_events(&events);
    let bound = bound.map(|request| request.with_generation_control(generation_control.clone()));
    let mut admission = Some(admission);
    let metrics = std::sync::Arc::new(std::sync::Mutex::new(metrics));
    let mut callback = |token: GenerateToken| -> anyhow::Result<()> {
        metrics
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .token();
        deliver_event(&events, DriverEvent::Token(token))
    };
    let result = 'execute: {
        let mut admitted = || {
            if let Some(sender) = admission.take() {
                let _ = sender.send(Ok(()));
            }
        };
        #[cfg(feature = "native-backend")]
        if let Some(image) = windowed {
            break 'execute if session_id.is_some() || tool_call_policy.observes_output() {
                Err(anyhow::anyhow!(
                    "windowed CPU image generation is stateless and has no tool-call execution contract; remove the session and tool options"
                ))
            } else {
                engine.generate_prepared_windowed_cpu(
                    *image,
                    request.options,
                    Some(generation_control),
                    Some(&mut admitted),
                    Some(&mut callback),
                )
            };
        }
        break 'execute match (bound, session_id) {
            // A request carrying tensors is still a request in a conversation.
            // Dropping the session here would lose every `scope: session` cell
            // the package declares — silently, since the generation still
            // succeeds — which is exactly the multimodal multi-turn case
            // sessions were opened up for.
            (Some(bound), session) => {
                let bound = match session {
                    Some(session) => bound.with_session_id(session.to_string()),
                    None => bound,
                };
                #[cfg(feature = "native-backend")]
                {
                    if matches!(delivery_mode, GenerationDelivery::Streaming) {
                        // The bound request retains the cancellation control.
                        // Drop its other owner before the runtime converts it
                        // into the exclusive committed-stream authority.
                        drop(generation_control);
                        engine.generate_with_pipeline_stream_callbacks(
                            bound,
                            Some(&mut admitted),
                            Some(&mut callback),
                            &mut NativeBatchSink {
                                events: events.clone(),
                                metrics: metrics.clone(),
                            },
                        )
                    } else {
                        engine.generate_with_pipeline_callbacks(
                            bound,
                            Some(&mut admitted),
                            Some(&mut callback),
                        )
                    }
                }
                #[cfg(not(feature = "native-backend"))]
                {
                    engine.generate_with_pipeline_callbacks(
                        bound,
                        Some(&mut admitted),
                        Some(&mut callback),
                    )
                }
            }
            #[cfg(feature = "native-backend")]
            (None, session)
                if matches!(delivery_mode, GenerationDelivery::Streaming)
                    && engine.has_native_decode_session() =>
            {
                generation_control
                    .into_streaming()
                    .map_err(anyhow::Error::from)
                    .and_then(|authority| {
                        engine.generate_committed_batches_with_tool_policy_sink(
                            session,
                            request,
                            tool_call_policy,
                            authority,
                            Some(&mut admitted),
                            &mut NativeBatchSink {
                                events: events.clone(),
                                metrics: metrics.clone(),
                            },
                        )
                    })
            }
            (None, Some(session_id)) => engine.generate_in_session_with_tool_policy_callbacks(
                session_id,
                request,
                tool_call_policy,
                Some(generation_control),
                Some(&mut admitted),
                Some(&mut callback),
            ),
            (None, None) => engine.generate_with_tool_policy_callbacks(
                request,
                tool_call_policy,
                Some(generation_control),
                Some(&mut admitted),
                Some(&mut callback),
            ),
        };
    };
    // Commit the readable owner state before any terminal channel can wake a client.
    publish_slot_completion(engine, completion);
    // The engine has committed whatever this turn wrote to the session, so the
    // conversation is consistent and the next turn may take the lease. Released
    // *before* the terminal event rather than after this function returns: a
    // client that reads "finished" and immediately sends the next turn would
    // otherwise race the guard's drop and be told its own completed turn is
    // still in flight. A turn admitted at this instant still runs after this
    // one — the worker that would run it is this thread, and it is here.
    drop(lease);
    // Completion also makes admission capacity available before the client can
    // observe its terminal event and immediately submit another request.
    drop(permit);
    match result {
        Ok(result) => {
            metrics
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .result(result.token_ids.len(), result.prefix_cache_hit_len);
            let encoded = engine.consume_committed_workflow_publications(|publications| {
                publications
                    .iter()
                    .map(crate::sse::buffered_workflow_publication)
                    .collect::<anyhow::Result<Vec<_>>>()
            });
            match encoded {
                Ok(encoded) if encoded.is_empty() => {}
                Ok(encoded) => {
                    let _ = deliver_event(&events, DriverEvent::WorkflowPublications(encoded));
                }
                Err(error) => {
                    let _ = deliver_event(
                        &events,
                        DriverEvent::Error(DriverFailure::internal(format!(
                            "committed workflow output serialization failed after semantic \
                             commit: {error:#}; the committed turn remains durable and will \
                             not be replayed"
                        ))),
                    );
                    return;
                }
            }
            let _ = deliver_event(&events, DriverEvent::Finished(result));
        }
        Err(err) => {
            let failure = DriverFailure::from_engine_error(&err);
            if let Some(sender) = admission.take() {
                let _ = sender.send(Err(failure.clone()));
            }
            let _ = deliver_event(&events, DriverEvent::Error(failure));
        }
    }
}

pub(super) fn run_fim_generation(
    engine: &mut Engine,
    completion: &mut Option<crate::slots::SlotExecution>,
    tokens: Vec<u32>,
    fim_config: FimConfig,
    options: GenerateOptions,
    delivery_mode: GenerationDelivery,
    delivery: (
        oneshot::Sender<Result<(), DriverFailure>>,
        DriverEventSender,
        WorkerPermit,
    ),
) {
    let _ = delivery_mode; // Reference-only builds retain their existing strategy.
    let (admission, events, permit) = delivery;
    let mut metrics = GenerationMetrics::start();
    let mut admission = Some(admission);
    let control = generation_control_for_events(&events);
    let mut callback = |token| {
        metrics.token();
        deliver_event(&events, DriverEvent::Token(token))
    };
    let result = {
        let mut admitted = || {
            if let Some(sender) = admission.take() {
                let _ = sender.send(Ok(()));
            }
        };
        let request = GenerateRequest {
            prompt: nxrt_engine::GeneratePrompt::TokenIds(tokens),
            options,
        };
        #[cfg(feature = "native-backend")]
        {
            if matches!(delivery_mode, GenerationDelivery::Streaming)
                && engine.has_native_decode_session()
            {
                control
                    .into_streaming()
                    .map_err(anyhow::Error::from)
                    .and_then(|authority| {
                        engine.generate_fim_committed_stream_with_callbacks(
                            request,
                            &fim_config,
                            authority,
                            Some(&mut admitted),
                            Some(&mut callback),
                        )
                    })
            } else {
                engine.generate_fim_request_with_config_and_callbacks(
                    request,
                    &fim_config,
                    Some(control),
                    Some(&mut admitted),
                    Some(&mut callback),
                )
            }
        }
        #[cfg(not(feature = "native-backend"))]
        {
            engine.generate_fim_request_with_config_and_callbacks(
                request,
                &fim_config,
                Some(control),
                Some(&mut admitted),
                Some(&mut callback),
            )
        }
    };
    publish_slot_completion(engine, completion);
    drop(permit);
    match result {
        Ok(result) => {
            metrics.result(result.token_ids.len(), result.prefix_cache_hit_len);
            let _ = deliver_event(&events, DriverEvent::Finished(result));
        }
        Err(err) => {
            let failure = DriverFailure::from_engine_error(&err);
            if let Some(sender) = admission.take() {
                let _ = sender.send(Err(failure.clone()));
            }
            let _ = deliver_event(&events, DriverEvent::Error(failure));
        }
    }
}
