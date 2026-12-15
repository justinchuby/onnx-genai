use std::time::Duration;

use super::config::WEIGHT_PIN_REFILL_EVERY_ENV;
use super::*;
use crate::test_support::EnvVarGuard;

#[derive(Debug)]
struct CountingRetirementCleanup {
    runs: Arc<AtomicU64>,
    health: std::sync::Weak<RouteReservationHealth>,
}

impl RouteReservationRetirementCleanup for CountingRetirementCleanup {
    fn schedule(self: Box<Self>) {
        self.runs.fetch_add(1, Ordering::SeqCst);
        if let Some(health) = self.health.upgrade() {
            health.complete_retirement();
        }
    }
}

fn scoped_health(
    executor: ExecutorInstanceId,
    device: u32,
) -> (
    Arc<RouteReservationHealth>,
    Arc<RouteReservationRetirementCounters>,
) {
    let counters = Arc::new(RouteReservationRetirementCounters::default());
    (
        RouteReservationHealth::new_scoped(
            ExecutorArtifactProviderId::from_raw(1),
            executor,
            ExecutorArtifactGeneration::from_raw(1),
            device,
            Arc::clone(&counters),
        )
        .expect("test route generation"),
        counters,
    )
}

fn fresh_executor() -> ExecutorInstanceId {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    ExecutorInstanceId::from_raw(NEXT.fetch_add(1, Ordering::Relaxed))
}

#[test]
fn route_reservation_generation_exhaustion_never_wraps_or_reuses_identity() {
    let counter = AtomicU64::new(u64::MAX - 1);
    assert_eq!(
        next_route_reservation_generation(&counter),
        Some(u64::MAX - 1)
    );
    assert_eq!(counter.load(Ordering::Acquire), u64::MAX);
    assert_eq!(next_route_reservation_generation(&counter), None);
    assert_eq!(next_route_reservation_generation(&counter), None);
    assert_eq!(counter.load(Ordering::Acquire), u64::MAX);
}

#[test]
fn route_reservation_lifecycle_linearizes_use_transition_and_poison() {
    let executor = fresh_executor();
    let (health, _) = scoped_health(executor, 3);
    let generation = health.generation().expect("scoped generation");

    let use_guard = health
        .acquire_use(executor, 3, generation)
        .expect("exact owner acquires use");
    let blocked = health
        .begin_transition()
        .err()
        .expect("active use must block transition");
    assert!(blocked.contains("dispatch/replay lease"));
    drop(use_guard);

    let transition = health
        .begin_transition()
        .expect("transition starts after use completes");
    let blocked = health
        .acquire_use(executor, 3, generation)
        .err()
        .expect("transition must block a new use");
    assert!(blocked.contains("atomic group transition"));
    transition.poison("incomplete logical expert group".to_string());

    let poisoned = health
        .acquire_use(executor, 3, generation)
        .err()
        .expect("poison is irreversible");
    assert!(poisoned.contains(&format!("generation {generation}")));
    assert!(poisoned.contains("incomplete logical expert group"));
}

#[test]
fn route_reservation_lifecycle_rejects_sibling_and_device_aliases() {
    let owner = fresh_executor();
    let sibling = fresh_executor();
    let (health, _) = scoped_health(owner, 1);
    let generation = health.generation().expect("scoped generation");

    let sibling_error = health
        .acquire_use(sibling, 1, generation)
        .err()
        .expect("sibling executor must not borrow owner's generation");
    assert!(sibling_error.contains(&format!("executor {}", owner.get())));
    assert!(sibling_error.contains(&format!("not executor {}", sibling.get())));

    let device_error = health
        .acquire_use(owner, 2, generation)
        .err()
        .expect("wrong device must not borrow owner's generation");
    assert!(device_error.contains("CUDA:1"));
    assert!(device_error.contains("CUDA:2"));

    let generation_error = health
        .acquire_use(owner, 1, generation + 1)
        .err()
        .expect("stale generation must not borrow a replacement reservation");
    assert!(generation_error.contains(&format!("generation {generation}")));
    assert!(generation_error.contains(&format!("generation {}", generation + 1)));
}

#[test]
fn route_reservation_requirement_rejects_foreign_provider_and_artifact_generation() {
    let executor = fresh_executor();
    let (health, _) = scoped_health(executor, 2);
    let provider = ExecutorArtifactProviderId::from_raw(1);
    let generation = ExecutorArtifactGeneration::from_raw(1);
    health
        .validate_artifact_scope(provider, executor, generation, 2)
        .expect("exact private session scope");

    let foreign_provider = health
        .validate_artifact_scope(
            ExecutorArtifactProviderId::from_raw(2),
            executor,
            generation,
            2,
        )
        .expect_err("foreign provider cannot retain another owner's requirement");
    assert!(foreign_provider.contains("provider 1"));
    assert!(foreign_provider.contains("not provider 2"));

    let stale_generation = health
        .validate_artifact_scope(
            provider,
            executor,
            ExecutorArtifactGeneration::from_raw(2),
            2,
        )
        .expect_err("stale artifact generation cannot retain a replacement reservation");
    assert!(stale_generation.contains("artifact generation 1"));
    assert!(stale_generation.contains("artifact generation 2"));
}

#[test]
fn route_reservation_retirement_returns_with_public_holder_and_cleans_on_last_release() {
    let executor = fresh_executor();
    let (health, counters) = scoped_health(executor, 0);
    let requirement = health
        .requirement_state()
        .expect("retained requirement state");
    let holder = requirement.acquire_use().expect("pre-retirement holder");
    let cleanups = Arc::new(AtomicU64::new(0));
    let teardown_health = Arc::clone(&health);
    let teardown_cleanups = Arc::clone(&cleanups);
    let (returned_tx, returned_rx) = std::sync::mpsc::channel();
    let teardown = std::thread::spawn(move || {
        assert_eq!(
            teardown_health.begin_retirement(),
            RouteReservationRetirementStart::Started
        );
        teardown_health.install_retirement_cleanup(Box::new(CountingRetirementCleanup {
            runs: teardown_cleanups,
            health: Arc::downgrade(&teardown_health),
        }));
        returned_tx.send(()).unwrap();
    });
    returned_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("retirement must not wait for a public use guard");

    let rejection = requirement
        .acquire_use()
        .err()
        .expect("retirement rejects later public acquisition");
    assert!(rejection.to_string().contains("retiring"));
    assert_eq!(
        cleanups.load(Ordering::SeqCst),
        0,
        "cleanup must remain quarantined while the original lease is active"
    );

    let replay_launches = AtomicU64::new(0);
    if requirement.acquire_use().is_ok() {
        replay_launches.fetch_add(1, Ordering::SeqCst);
    }
    assert_eq!(
        replay_launches.load(Ordering::SeqCst),
        0,
        "a replay racing retirement must not reach its launch"
    );

    drop(holder);
    teardown.join().unwrap();
    assert_eq!(cleanups.load(Ordering::SeqCst), 1);
    let retired = requirement
        .acquire_use()
        .err()
        .expect("completed teardown remains a requirement, but is retired");
    assert!(retired.to_string().contains("retired"));
    assert_eq!(
        counters.snapshot(),
        RouteReservationRetirementStats {
            retirements_started: 1,
            deferred_cleanups: 1,
            cleanups_scheduled: 1,
            cleanups_executed: 1,
        }
    );
}

#[test]
fn route_reservation_stalled_transition_defers_and_releases_cleanup_once() {
    let executor = fresh_executor();
    let (health, counters) = scoped_health(executor, 0);
    let transition = health.begin_transition().expect("transition authority");
    let cleanups = Arc::new(AtomicU64::new(0));
    assert_eq!(
        health.begin_retirement(),
        RouteReservationRetirementStart::Started
    );
    health.install_retirement_cleanup(Box::new(CountingRetirementCleanup {
        runs: Arc::clone(&cleanups),
        health: Arc::downgrade(&health),
    }));
    assert_eq!(cleanups.load(Ordering::SeqCst), 0);
    transition.complete();
    assert_eq!(cleanups.load(Ordering::SeqCst), 1);
    assert_eq!(counters.snapshot().deferred_cleanups, 1);
    assert_eq!(counters.snapshot().cleanups_scheduled, 1);
}

#[test]
fn route_reservation_acquire_racing_retirement_never_launches_after_unmap() {
    for _ in 0..64 {
        let executor = fresh_executor();
        let (health, _) = scoped_health(executor, 0);
        let generation = health.generation().expect("scoped generation");
        let gate = Arc::new(std::sync::Barrier::new(3));
        let launches = Arc::new(AtomicU64::new(0));
        let unmaps = Arc::new(AtomicU64::new(0));

        let use_health = Arc::clone(&health);
        let use_gate = Arc::clone(&gate);
        let use_launches = Arc::clone(&launches);
        let use_unmaps = Arc::clone(&unmaps);
        let acquire = std::thread::spawn(move || {
            use_gate.wait();
            match use_health.acquire_use(executor, 0, generation) {
                Ok(guard) => {
                    assert_eq!(
                        use_unmaps.load(Ordering::SeqCst),
                        0,
                        "a valid pre-retirement lease must launch before unmap"
                    );
                    use_launches.fetch_add(1, Ordering::SeqCst);
                    drop(guard);
                    true
                }
                Err(error) => {
                    assert!(error.contains("retiring") || error.contains("retired"));
                    false
                }
            }
        });

        let retire_health = Arc::clone(&health);
        let retire_gate = Arc::clone(&gate);
        let retire_unmaps = Arc::clone(&unmaps);
        let retire = std::thread::spawn(move || {
            retire_gate.wait();
            assert_eq!(
                retire_health.begin_retirement(),
                RouteReservationRetirementStart::Started
            );
            retire_health.install_retirement_cleanup(Box::new(CountingRetirementCleanup {
                runs: retire_unmaps,
                health: Arc::downgrade(&retire_health),
            }));
        });

        gate.wait();
        let acquired = acquire.join().unwrap();
        retire.join().unwrap();
        assert_eq!(unmaps.load(Ordering::SeqCst), 1);
        assert_eq!(launches.load(Ordering::SeqCst), u64::from(acquired));
        assert!(
            health
                .acquire_use(executor, 0, generation)
                .err()
                .expect("completed retirement rejects acquisition")
                .contains("retired")
        );
    }
}

#[test]
fn slot_operation_state_never_reopens_after_poison() {
    let state = SlotOperationState::default();
    assert!(state.begin_refill());
    assert_eq!(state.status(), SlotStatus::Pending);
    assert!(!state.begin_release());
    state.poison();
    state.finish_refill();
    assert_eq!(state.status(), SlotStatus::Poisoned);

    let completed = SlotOperationState::default();
    assert!(completed.begin_refill());
    completed.finish_refill();
    assert_eq!(completed.status(), SlotStatus::Idle);
}

/// `reset_global_offload_stats` clears the window counters and leaves every
/// live gauge alone -- including the process-lifetime peak, which it must
/// not write at all.
///
/// This contract had been asserted only inside a GPU-gated residency test,
/// where it was collateral damage when that test's exact before/after
/// deltas were relaxed for being racy against other residency tests sharing
/// these process-global atomics. The relaxation was right; losing the reset
/// semantics with it was not, because they are orthogonal to residency and
/// need no device. Asserted here instead, so the contract is covered on
/// every machine rather than only on one with a GPU.
///
/// Written against sentinels rather than exact equality so it stays true
/// while other tests in this binary move the same atomics. Each assertion
/// is still falsified by the defect it guards: a counter the reset failed
/// to clear cannot drop below a sentinel no other writer approaches, and a
/// reset that wrote *anything* to the peak -- zero, or a sampled live value
/// -- cannot leave it at or above a planted high-water that exceeds current
/// residency.
#[test]
fn reset_clears_window_counters_and_preserves_live_gauges() {
    // Far above anything the rest of this binary accumulates, so a
    // concurrent increment can never be mistaken for a failure to reset.
    const SENTINEL: u64 = 1 << 40;

    GLOBAL_PAGE_INS.fetch_add(SENTINEL, Ordering::Relaxed);
    GLOBAL_HITS.fetch_add(SENTINEL, Ordering::Relaxed);
    GLOBAL_EVICTIONS.fetch_add(SENTINEL, Ordering::Relaxed);

    GLOBAL_BUDGET_BYTES.fetch_add(SENTINEL, Ordering::Relaxed);
    GLOBAL_CONTENT_RESIDENT_BYTES.fetch_add(SENTINEL, Ordering::Relaxed);
    GLOBAL_WEIGHT_MAPPED_BYTES.fetch_add(SENTINEL, Ordering::Relaxed);

    // Model an earlier lifetime high-water strictly above current
    // residency. `fetch_max` is the only way production raises this, so a
    // peak still at or above it cannot have been rewritten by the reset.
    let planted_peak = GLOBAL_CONTENT_RESIDENT_BYTES
        .load(Ordering::Relaxed)
        .saturating_add(SENTINEL);
    GLOBAL_PEAK_RESIDENT_BYTES.fetch_max(planted_peak, Ordering::Relaxed);

    reset_global_offload_stats();
    let after = global_offload_stats();

    assert!(
        after.page_ins < SENTINEL,
        "reset left page_ins at {}, above the planted sentinel",
        after.page_ins
    );
    assert!(
        after.hits < SENTINEL,
        "reset left hits at {}, above the planted sentinel",
        after.hits
    );
    assert!(
        after.evictions < SENTINEL,
        "reset left evictions at {}, above the planted sentinel",
        after.evictions
    );

    assert!(
        after.budget_bytes >= SENTINEL,
        "reset dropped budget_bytes to {}, but it is a live gauge",
        after.budget_bytes
    );
    assert!(
        after.content_resident_bytes >= SENTINEL,
        "reset dropped content_resident_bytes to {}, but it is a live gauge",
        after.content_resident_bytes
    );
    assert!(
        after.mapped_physical_bytes >= SENTINEL,
        "reset dropped mapped_physical_bytes to {}, but it is a live gauge",
        after.mapped_physical_bytes
    );

    assert!(
        after.peak_resident_bytes >= planted_peak,
        "reset wrote {} over a lifetime peak of {}; it must not write the \
             peak at all",
        after.peak_resident_bytes,
        planted_peak
    );

    // Hand the live gauges back, so this test leaves the process as it
    // found it for anything running alongside it.
    GLOBAL_BUDGET_BYTES.fetch_sub(SENTINEL, Ordering::Relaxed);
    GLOBAL_CONTENT_RESIDENT_BYTES.fetch_sub(SENTINEL, Ordering::Relaxed);
    GLOBAL_WEIGHT_MAPPED_BYTES.fetch_sub(SENTINEL, Ordering::Relaxed);
}

#[test]
fn device_policy_defaults_to_disabled() {
    let policy = DeviceOffloadPolicy::default();
    assert!(!policy.enabled);
    assert_eq!(policy.device_budget_bytes, None);
    // The struct default is inert; from-env supplies the offload runtime default.
    assert!(!policy.async_pagein);
    assert!(policy.scan_resistant_dense);
}

#[test]
fn async_pagein_env_is_default_on_with_explicit_opt_out() {
    // Unset => async (default on), so weight prefetch can overlap decode.
    assert!(async_pagein_from_env_value(None));
    // Truthy spellings keep async enabled, case/whitespace-insensitive.
    assert!(async_pagein_from_env_value(Some("1")));
    assert!(async_pagein_from_env_value(Some("true")));
    assert!(async_pagein_from_env_value(Some("YES")));
    assert!(async_pagein_from_env_value(Some("  On ")));
    // Explicit falsey / anything else forces the old synchronous path.
    assert!(!async_pagein_from_env_value(Some("0")));
    assert!(!async_pagein_from_env_value(Some("false")));
    assert!(!async_pagein_from_env_value(Some("")));
    assert!(!async_pagein_from_env_value(Some("maybe")));
}

#[test]
fn byte_hit_rate_diverges_from_the_count_based_rate() {
    // The failure mode this metric exists to catch, from the #857
    // measurement: raising the weight budget moved the count-based hit rate
    // 57.09% -> 81.31% while the bytes actually streamed stayed dominant,
    // because hits skew small (norms, biases) and misses skew large
    // (projections, ~11.9 MB average page-in on qwen14b).
    let stats = GlobalOffloadStats {
        hits: 9,
        page_ins: 1,
        hit_bytes: 9 * 10 * 1024,     // nine 10 KiB tensors
        htod_bytes: 12 * 1024 * 1024, // one 12 MiB tensor
        ..GlobalOffloadStats::default()
    };
    let count_rate = stats.hits as f64 / (stats.hits + stats.page_ins) as f64;
    let byte_rate = stats.byte_hit_rate().expect("bytes were requested");
    assert!(
        (count_rate - 0.90).abs() < 1e-9,
        "count-based rate looks excellent: {count_rate}"
    );
    assert!(
        byte_rate < 0.01,
        "byte-weighted rate tells the truth about streaming cost: {byte_rate}"
    );
}

#[test]
fn byte_hit_rate_is_none_when_no_bytes_were_requested() {
    assert_eq!(GlobalOffloadStats::default().byte_hit_rate(), None);
}

#[test]
fn bypassed_byte_share_attributes_streamed_bytes() {
    // No bytes streamed -> no attribution, never a divide-by-zero.
    assert_eq!(GlobalOffloadStats::default().bypassed_byte_share(), None);
    // Bypass bytes are a subset of htod_bytes: 3 MiB of a 12 MiB stream.
    let stats = GlobalOffloadStats {
        htod_bytes: 12 * 1024 * 1024,
        bypassed_page_in_bytes: 3 * 1024 * 1024,
        ..GlobalOffloadStats::default()
    };
    let share = stats.bypassed_byte_share().expect("bytes were streamed");
    assert!(
        (share - 0.25).abs() < 1e-9,
        "one quarter of stream: {share}"
    );
}

#[test]
fn scan_resistant_env_defaults_on_with_lru_opt_out() {
    assert!(scan_resistant_from_env_value(None));
    assert!(scan_resistant_from_env_value(Some("1")));
    assert!(scan_resistant_from_env_value(Some("true")));
    assert!(scan_resistant_from_env_value(Some("YES")));
    assert!(scan_resistant_from_env_value(Some("  On ")));
    assert!(!scan_resistant_from_env_value(Some("0")));
    assert!(!scan_resistant_from_env_value(Some("false")));
    assert!(!scan_resistant_from_env_value(Some("NO")));
    assert!(!scan_resistant_from_env_value(Some("  off ")));
    assert!(scan_resistant_from_env_value(Some("")));
    assert!(scan_resistant_from_env_value(Some("maybe")));
}

#[test]
fn byte_aware_env_defaults_off_and_opts_in() {
    // Opt-in: unset and every non-truthy value stay OFF, so the shipped path
    // is byte-identical unless the operator explicitly enables the A/B knob.
    assert!(!byte_aware_from_env_value(None));
    assert!(!byte_aware_from_env_value(Some("0")));
    assert!(!byte_aware_from_env_value(Some("false")));
    assert!(!byte_aware_from_env_value(Some("")));
    assert!(!byte_aware_from_env_value(Some("maybe")));
    // Only the canonical truthy spellings enable it.
    assert!(byte_aware_from_env_value(Some("1")));
    assert!(byte_aware_from_env_value(Some("true")));
    assert!(byte_aware_from_env_value(Some("YES")));
    assert!(byte_aware_from_env_value(Some("  On ")));
}

#[test]
fn budget_parsing_rejects_zero_and_garbage() {
    assert_eq!(parse_budget_bytes("1048576"), Some(1_048_576));
    assert_eq!(parse_budget_bytes("  4096 "), Some(4096));
    assert_eq!(parse_budget_bytes("0"), None);
    assert_eq!(parse_budget_bytes(""), None);
    assert_eq!(parse_budget_bytes("lots"), None);
    assert_eq!(parse_budget_bytes("-5"), None);
}

#[test]
fn vmm_admission_requires_both_zone_and_global_headroom() {
    assert!(committed_admission_fits(0, 0, 0, 0));
    assert!(
        !committed_admission_fits(2 << 20, 0, 0, 8 << 30),
        "pooled ownership cannot bypass a full weight zone"
    );
    assert!(
        !committed_admission_fits(0, 8 << 30, 2 << 20, 742 << 10),
        "zone room cannot bypass missing global creation headroom"
    );
}

#[test]
fn zero_committed_byte_eviction_is_observable_no_progress() {
    assert!(!eviction_made_committed_progress(8, 8, 4, 4, 4, 4));
    assert!(
        eviction_made_committed_progress(8, 8, 4, 0, 4, 4),
        "returning an owned handle to the pool is useful even though owned bytes stay flat"
    );
    assert!(eviction_made_committed_progress(8, 4, 4, 4, 4, 4));
    assert!(eviction_made_committed_progress(8, 8, 4, 4, 4, 0));
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn failed_vmm_weight_fills_refund_fresh_and_reused_slot_charges() {
    use onnx_runtime_memory_api::{DeviceKey, MemoryRole};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let mut env = EnvVarGuard::acquire();
    env.unset(crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV);
    let Ok(runtime) = CudaRuntime::new(0).map(Arc::new) else {
        eprintln!("SKIPPED (CUDA runtime dependencies unavailable): VMM fill rollback test");
        return;
    };
    let granule = 2usize << 20;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(
        (granule * 2) as u64,
        0,
        0,
    )));
    let allocator = Arc::new(
        crate::vmm_allocator::CudaVmmAllocator::new(
            runtime.cuda_context(),
            DeviceKey::device(0),
            0,
            64 << 20,
            governor.as_ref(),
            HolderId::new(738),
            MemoryRole::Weights,
        )
        .expect("no-pool VMM allocator"),
    );
    let authority: Arc<dyn MemoryGovernor + Send + Sync> = governor.clone();
    let release_queue = CudaDeferredReleaseQueue::new(
        Box::new(runtime.deferred_release_fences()),
        onnx_runtime_cuda_memory::deferred_release::DEFAULT_DEFERRED_RELEASE_CAPACITY,
    );
    let residency = CudaWeightResidency::new(Arc::clone(&runtime), granule as u64)
        .with_deferred_release_queue(Arc::clone(&release_queue))
        .with_vmm_admission(Arc::clone(&allocator), authority)
        .expect("install VMM admission");
    residency
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(738))
        .expect("reserve mapped allowance");

    let global_before = GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed);
    let fresh_error = residency
        .resident_vmm_with(
            1,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |_, _| {
                Err(WeightHandleError::DeviceBinding(
                    "injected H2D fill failure".into(),
                ))
            },
        )
        .expect_err("fresh fill failure");
    assert!(fresh_error.to_string().contains("released the fresh span"));
    assert_eq!(residency.stats().mapped_physical_bytes, 0);
    assert_eq!(governor.used(Tier::Device), 0);
    assert_eq!(
        GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed),
        global_before
    );

    // A fresh-fill rollback owns the reservation cleanup. If the caller
    // releases it a second time, the arena free list can contain the same
    // address twice and hand two concurrent allocations one VA.
    let allocations: Vec<usize> = (0..2)
        .map(|_| {
            let allocator = Arc::clone(&allocator);
            std::thread::spawn(move || {
                allocator
                    .allocate_committed(granule, WEIGHT_SLOT_ALIGN, &[])
                    .expect("post-rollback allocation")
                    .as_ptr() as usize
            })
        })
        .map(|thread| thread.join().expect("allocation thread panicked"))
        .collect();
    assert_ne!(
        allocations[0], allocations[1],
        "fresh rollback double-released one VA into the arena free list"
    );
    for address in allocations {
        let ptr = NonNull::new(address as *mut u8).expect("non-null allocation");
        let outcome = allocator.deallocate_span_outcome(ptr);
        assert!(
            matches!(
                outcome,
                onnx_runtime_memory_api::AllocationReleaseOutcome::Complete { .. }
            ),
            "post-rollback probe span must release exactly once: {outcome:?}"
        );
    }

    let first_bytes = vec![0x31u8; granule];
    let first = residency
        .resident_vmm_with(
            1,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |runtime, ptr| {
                unsafe { runtime.htod(&first_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("first stable slot");
    drop(first);
    let second_bytes = vec![0x42u8; granule];
    let second = residency
        .resident_vmm_with(
            2,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |runtime, ptr| {
                unsafe { runtime.htod(&second_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("evict first slot");
    assert!(
        release_queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT),
        "first stable-slot decommit"
    );
    drop(second);
    residency.lock().remove_page_after_stream_sync(2);
    assert!(
        release_queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT),
        "second stable-slot decommit"
    );
    let mapped_baseline = residency.stats().mapped_physical_bytes;
    let charged_baseline = governor.used(Tier::Device);
    let global_baseline = GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed);

    let reused_error = residency
        .resident_vmm_with(
            1,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |_, _| {
                Err(WeightHandleError::DeviceBinding(
                    "injected synchronization failure".into(),
                ))
            },
        )
        .expect_err("reused-slot fill failure");
    assert!(reused_error.to_string().contains("rolled back"));
    assert_eq!(residency.stats().mapped_physical_bytes, mapped_baseline);
    assert_eq!(governor.used(Tier::Device), charged_baseline);
    assert_eq!(
        GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed),
        global_baseline
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn possible_in_flight_vmm_fills_quarantine_fresh_and_reused_destinations() {
    use onnx_runtime_memory_api::{DeviceKey, MemoryRole};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    #[derive(Debug)]
    struct DropProbe(Arc<AtomicBool>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let mut env = EnvVarGuard::acquire();
    env.unset(crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV);
    let Ok(runtime) = CudaRuntime::new(0).map(Arc::new) else {
        eprintln!("SKIPPED (CUDA runtime dependencies unavailable): in-flight fill test");
        return;
    };
    let granule = 2usize << 20;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(
        (granule * 2) as u64,
        0,
        0,
    )));
    let allocator = Arc::new(
        crate::vmm_allocator::CudaVmmAllocator::new(
            runtime.cuda_context(),
            DeviceKey::device(0),
            0,
            64 << 20,
            governor.as_ref(),
            HolderId::new(740),
            MemoryRole::Weights,
        )
        .expect("no-pool VMM allocator"),
    );
    let authority: Arc<dyn MemoryGovernor + Send + Sync> = governor.clone();
    let release_queue = CudaDeferredReleaseQueue::new(
        Box::new(runtime.deferred_release_fences()),
        onnx_runtime_cuda_memory::deferred_release::DEFAULT_DEFERRED_RELEASE_CAPACITY,
    );
    let residency = CudaWeightResidency::new(Arc::clone(&runtime), (granule * 2) as u64)
        .with_deferred_release_queue(Arc::clone(&release_queue))
        .with_vmm_admission(Arc::clone(&allocator), authority)
        .expect("install VMM admission");
    residency
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(740))
        .expect("reserve mapped allowance");

    let quarantine_before = in_flight_fill_quarantine_count();
    let global_before = GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed);
    let fresh_dropped = Arc::new(AtomicBool::new(false));
    let fresh_probe = Arc::clone(&fresh_dropped);
    let fresh_error = residency
        .resident_vmm_with(
            90,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |_, _| -> Result<(), VmmFillFailure> {
                Err(VmmFillFailure::may_be_in_flight(
                    WeightHandleError::DeviceBinding(
                        "injected end-event record and copy-stream sync failure".into(),
                    ),
                    Box::new(DropProbe(fresh_probe)),
                ))
            },
        )
        .expect_err("fresh destination must be quarantined");
    assert!(
        fresh_error
            .to_string()
            .contains("remain charged and quarantined")
    );
    assert!(!fresh_dropped.load(Ordering::Acquire));
    assert_eq!(governor.used(Tier::Device), granule as u64);
    assert_eq!(residency.stats().mapped_physical_bytes, granule as u64);

    let bytes = vec![0x51u8; granule];
    let page = residency
        .resident_vmm_with(
            91,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |runtime, ptr| {
                unsafe { runtime.htod(&bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("create stable slot for reuse");
    drop(page);
    residency.lock().remove_page_after_stream_sync(91);
    assert!(
        release_queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT),
        "stable slot must become reusable"
    );

    let reused_dropped = Arc::new(AtomicBool::new(false));
    let reused_probe = Arc::clone(&reused_dropped);
    let reused_error = residency
        .resident_vmm_with(
            91,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |_, _| -> Result<(), VmmFillFailure> {
                Err(VmmFillFailure::may_be_in_flight(
                    WeightHandleError::DeviceBinding(
                        "injected reused-slot event and synchronization failure".into(),
                    ),
                    Box::new(DropProbe(reused_probe)),
                ))
            },
        )
        .expect_err("reused destination must be quarantined");
    assert!(
        reused_error
            .to_string()
            .contains("remain charged and quarantined")
    );
    assert!(!reused_dropped.load(Ordering::Acquire));
    assert_eq!(governor.used(Tier::Device), (granule * 2) as u64);
    assert_eq!(
        residency.stats().mapped_physical_bytes,
        (granule * 2) as u64
    );
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&91)
            .expect("reused slot")
            .state
            .status(),
        SlotStatus::Poisoned
    );
    assert_eq!(in_flight_fill_quarantine_count(), quarantine_before + 2);
    assert_eq!(
        GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed),
        global_before + (granule * 2) as u64
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn concurrent_pinned_refill_state_machine_quarantines_only_unresolved_copies() {
    use onnx_runtime_memory_api::{DeviceKey, MemoryRole};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    #[derive(Debug)]
    struct DropProbe(Arc<AtomicBool>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    let mut env = EnvVarGuard::acquire();
    env.unset(crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV)
        .set(WEIGHT_PIN_REFILL_EVERY_ENV, "1");
    let Ok(runtime) = CudaRuntime::new(0).map(Arc::new) else {
        eprintln!("SKIPPED (CUDA runtime dependencies unavailable): pinned refill fault test");
        return;
    };
    let granule = 2usize << 20;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(
        (granule * 2) as u64,
        0,
        0,
    )));
    let allocator = Arc::new(
        crate::vmm_allocator::CudaVmmAllocator::new(
            runtime.cuda_context(),
            DeviceKey::device(0),
            0,
            64 << 20,
            governor.as_ref(),
            HolderId::new(741),
            MemoryRole::Weights,
        )
        .expect("no-pool VMM allocator"),
    );
    let authority: Arc<dyn MemoryGovernor + Send + Sync> = governor.clone();
    let release_queue = CudaDeferredReleaseQueue::new(
        Box::new(runtime.deferred_release_fences()),
        onnx_runtime_cuda_memory::deferred_release::DEFAULT_DEFERRED_RELEASE_CAPACITY,
    );
    let residency = CudaWeightResidency::new(Arc::clone(&runtime), (granule * 2) as u64)
        .with_deferred_release_queue(Arc::clone(&release_queue))
        .with_vmm_admission(Arc::clone(&allocator), authority)
        .expect("install VMM admission");
    residency
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(741))
        .expect("reserve mapped allowance");

    let completed_bytes = vec![0x31u8; granule];
    let completed_page = residency
        .resident_vmm_with(
            100,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |runtime, ptr| {
                unsafe { runtime.htod(&completed_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("admit completed-control page");
    residency.lock().mark_pinned(100, granule as u64);
    let completed_ptr = completed_page.ptr;

    // A returned handle is a third strong reference (cache + refill-local
    // + consumer). A concurrent diagnostic hit must return the existing
    // page without claiming Pending, copying, or poisoning its slot.
    let held_fill_called = Arc::new(AtomicBool::new(false));
    let held_fill_probe = Arc::clone(&held_fill_called);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let hit = residency
                    .resident_vmm_with(
                        100,
                        DataType::Uint8,
                        vec![granule],
                        granule,
                        WeightEvictionPolicy::Lru,
                        false,
                        move |_, _| -> Result<(), WeightHandleError> {
                            held_fill_probe.store(true, Ordering::Release);
                            Ok(())
                        },
                    )
                    .map(VmmAdmit::expect_page)
                    .expect("consumer-owned page must remain a valid hit");
                assert_eq!(hit.ptr, completed_ptr);
            })
            .join()
            .expect("consumer-owned refill thread");
    });
    assert!(!held_fill_called.load(Ordering::Acquire));
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&100)
            .expect("consumer-owned slot")
            .state
            .status(),
        SlotStatus::Idle
    );
    let mut held_bytes = vec![0u8; granule];
    // SAFETY: `completed_page` is still a live handle for exactly `granule`
    // bytes, and dtoh synchronizes before returning.
    unsafe { runtime.dtoh(&mut held_bytes, completed_page.ptr) }.expect("read consumer-owned page");
    assert_eq!(held_bytes, completed_bytes);

    // Once the consumer drops its handle, only the cache and this lookup's
    // local clone own the page, so the same diagnostic hit may refill it.
    drop(completed_page);
    let refill_bytes = vec![0x32u8; granule];
    let exclusive_fill_called = Arc::new(AtomicBool::new(false));
    let exclusive_fill_probe = Arc::clone(&exclusive_fill_called);
    let refilled_page = residency
        .resident_vmm_with(
            100,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |runtime, ptr| {
                exclusive_fill_probe.store(true, Ordering::Release);
                unsafe { runtime.htod(&refill_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("exclusive refill must execute");
    assert!(exclusive_fill_called.load(Ordering::Acquire));
    assert_eq!(refilled_page.ptr, completed_ptr);
    let mut actual_refill_bytes = vec![0u8; granule];
    // SAFETY: `refilled_page` owns exactly `granule` live device bytes.
    unsafe { runtime.dtoh(&mut actual_refill_bytes, refilled_page.ptr) }
        .expect("read exclusively refilled page");
    assert_eq!(actual_refill_bytes, refill_bytes);
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&100)
            .expect("successfully refilled slot")
            .state
            .status(),
        SlotStatus::Idle
    );
    drop(refilled_page);

    let completed_error = residency
        .resident_vmm_with(
            100,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |_, _| {
                Err(VmmFillFailure::completed(WeightHandleError::DeviceBinding(
                    "injected completed refill measurement failure".into(),
                )))
            },
        )
        .expect_err("completed refill fault must be reported");
    assert!(completed_error.to_string().contains("injected completed"));
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&100)
            .expect("completed-control slot")
            .state
            .status(),
        SlotStatus::Idle
    );

    let unresolved_bytes = vec![0x41u8; granule];
    let unresolved_page = residency
        .resident_vmm_with(
            101,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |runtime, ptr| {
                unsafe { runtime.htod(&unresolved_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("admit unresolved-control page");
    residency.lock().mark_pinned(101, granule as u64);
    drop(unresolved_page);
    let source_dropped = Arc::new(AtomicBool::new(false));
    let source_probe = Arc::clone(&source_dropped);
    let charged_before = governor.used(Tier::Device);
    let mapped_before = residency.stats().mapped_physical_bytes;
    let active_refills = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let max_active_refills = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let second_fill_called = Arc::new(AtomicBool::new(false));
    let (first_entered_tx, first_entered_rx) = std::sync::mpsc::channel();
    let (release_first_tx, release_first_rx) = std::sync::mpsc::channel();
    let (unresolved_error, concurrent_error) = std::thread::scope(|scope| {
        let active_refills = Arc::clone(&active_refills);
        let max_active_refills = Arc::clone(&max_active_refills);
        let first = scope.spawn(|| {
            residency
                .resident_vmm_with(
                    101,
                    DataType::Uint8,
                    vec![granule],
                    granule,
                    WeightEvictionPolicy::Lru,
                    false,
                    move |runtime, ptr| -> Result<(), VmmFillFailure> {
                        let active = active_refills.fetch_add(1, Ordering::AcqRel) + 1;
                        max_active_refills.fetch_max(active, Ordering::AcqRel);
                        first_entered_tx.send(()).expect("signal first refill");
                        release_first_rx.recv().expect("release first refill");
                        unsafe { runtime.htod(&unresolved_bytes, ptr) }.map_err(|error| {
                            VmmFillFailure::completed(WeightHandleError::DeviceBinding(
                                error.to_string(),
                            ))
                        })?;
                        active_refills.fetch_sub(1, Ordering::AcqRel);
                        Err(VmmFillFailure::may_be_in_flight(
                            WeightHandleError::DeviceBinding(
                                "injected pinned refill synchronization failure".into(),
                            ),
                            Box::new(DropProbe(source_probe)),
                        ))
                    },
                )
                .expect_err("unresolved refill must quarantine the resident page")
        });

        first_entered_rx.recv().expect("first refill entered");
        assert_eq!(
            residency
                .lock()
                .slots
                .get(&101)
                .expect("pending refill slot")
                .state
                .status(),
            SlotStatus::Pending
        );
        let second_fill_probe = Arc::clone(&second_fill_called);
        let concurrent_error = residency
            .resident_vmm_with(
                101,
                DataType::Uint8,
                vec![granule],
                granule,
                WeightEvictionPolicy::Lru,
                false,
                move |_, _| -> Result<(), WeightHandleError> {
                    second_fill_probe.store(true, Ordering::Release);
                    Ok(())
                },
            )
            .expect_err("concurrent lookup must not return or rewrite a pending slot");
        release_first_tx.send(()).expect("release first refill");
        (first.join().expect("first refill thread"), concurrent_error)
    });
    assert!(concurrent_error.to_string().contains("pending"));
    assert!(!second_fill_called.load(Ordering::Acquire));
    assert_eq!(max_active_refills.load(Ordering::Acquire), 1);
    assert!(
        unresolved_error
            .to_string()
            .contains("destination mapping and staging source remain charged and quarantined")
    );
    assert!(!source_dropped.load(Ordering::Acquire));
    assert!(!residency.lock().pages.contains_key(&101));
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&101)
            .expect("unresolved slot")
            .state
            .status(),
        SlotStatus::Poisoned
    );
    assert_eq!(governor.used(Tier::Device), charged_before);
    assert_eq!(residency.stats().mapped_physical_bytes, mapped_before);

    assert!(!source_dropped.load(Ordering::Acquire));
    let fill_called = Arc::new(AtomicBool::new(false));
    let fill_probe = Arc::clone(&fill_called);
    let poisoned_error = residency
        .resident_vmm_with(
            101,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |_, _| -> Result<(), WeightHandleError> {
                fill_probe.store(true, Ordering::Release);
                Ok(())
            },
        )
        .expect_err("quarantined destination must never be refilled");
    assert!(poisoned_error.to_string().contains("poisoned"));
    assert!(!fill_called.load(Ordering::Acquire));

    let (teardown_entered_tx, teardown_entered_rx) = std::sync::mpsc::channel();
    let (finish_teardown_tx, finish_teardown_rx) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let refill = scope.spawn(|| {
            residency
                .resident_vmm_with(
                    100,
                    DataType::Uint8,
                    vec![granule],
                    granule,
                    WeightEvictionPolicy::Lru,
                    false,
                    move |_, _| -> Result<(), WeightHandleError> {
                        teardown_entered_tx
                            .send(())
                            .expect("signal teardown refill");
                        finish_teardown_rx.recv().expect("finish teardown refill");
                        Ok(())
                    },
                )
                .expect_err("teardown poison must prevent the pending refill pointer return")
        });
        teardown_entered_rx.recv().expect("teardown refill entered");
        assert_eq!(
            residency
                .lock()
                .slots
                .get(&100)
                .expect("teardown pending slot")
                .state
                .status(),
            SlotStatus::Pending
        );
        residency.confirm_context_terminated();
        finish_teardown_tx.send(()).expect("finish teardown refill");
        let error = refill.join().expect("teardown refill thread");
        assert!(error.to_string().contains("poisoned"));
    });
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&100)
            .expect("teardown poisoned slot")
            .state
            .status(),
        SlotStatus::Poisoned
    );
    assert_eq!(
        residency
            .lock()
            .slots
            .get(&101)
            .expect("unresolved poisoned slot")
            .state
            .status(),
        SlotStatus::Poisoned
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn failed_vmm_fill_keeps_cleanup_residuals_charged_and_quarantined() {
    use onnx_runtime_cuda_memory::release::{DriverFaultPlan, DriverOperation};
    use onnx_runtime_memory_api::{DeviceKey, MemoryRole};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let mut env = EnvVarGuard::acquire();
    env.unset(crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV);
    let Ok(runtime) = CudaRuntime::new(0).map(Arc::new) else {
        eprintln!("SKIPPED (CUDA runtime dependencies unavailable): VMM cleanup fault test");
        return;
    };
    let granule = 2usize << 20;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(granule as u64, 0, 0)));
    let mut allocator = crate::vmm_allocator::CudaVmmAllocator::new(
        runtime.cuda_context(),
        DeviceKey::device(0),
        0,
        64 << 20,
        governor.as_ref(),
        HolderId::new(739),
        MemoryRole::Weights,
    )
    .expect("no-pool VMM allocator");
    allocator.install_driver_faults(Arc::new(
        DriverFaultPlan::new().fail_nth(DriverOperation::Unmap, 1),
    ));
    let allocator = Arc::new(allocator);
    let authority: Arc<dyn MemoryGovernor + Send + Sync> = governor.clone();
    let residency = CudaWeightResidency::new(Arc::clone(&runtime), granule as u64)
        .with_vmm_admission(Arc::clone(&allocator), authority)
        .expect("install VMM admission");
    residency
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(739))
        .expect("reserve mapped allowance");

    let global_before = GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed);
    let error = residency
        .resident_vmm_with(
            1,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |_, _| {
                Err(WeightHandleError::DeviceBinding(
                    "injected fill failure before cleanup fault".into(),
                ))
            },
        )
        .expect_err("fill and cleanup failure");
    assert!(error.to_string().contains("quarantined"));
    assert_eq!(residency.stats().mapped_physical_bytes, granule as u64);
    assert_eq!(governor.used(Tier::Device), granule as u64);
    assert_eq!(allocator.quarantined_owned_bytes(), granule as u64);
    assert_eq!(
        GLOBAL_WEIGHT_MAPPED_BYTES.load(Ordering::Relaxed),
        global_before + granule as u64,
        "a still-mapped quarantined residual must remain in the global mapped gauge"
    );
}

#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn vmm_weight_admission_reuses_owned_granules_without_runtime_alloc_free() {
    use onnx_runtime_memory_api::{DeviceKey, MemoryRole};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let mut env = EnvVarGuard::acquire();
    env.set(
        crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
        &(64usize << 20).to_string(),
    );
    let Ok(runtime) = CudaRuntime::new(0).map(Arc::new) else {
        eprintln!("SKIPPED (CUDA runtime dependencies unavailable): VMM weight admission GPU test");
        return;
    };
    let granule = 2usize << 20;
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(
        (granule * 2) as u64,
        0,
        0,
    )));
    let allocator = Arc::new(
        crate::vmm_allocator::CudaVmmAllocator::new(
            runtime.cuda_context(),
            DeviceKey::device(0),
            0,
            64 << 20,
            governor.as_ref(),
            HolderId::new(736),
            MemoryRole::Weights,
        )
        .expect("VMM allocator"),
    );
    let authority: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync> =
        governor.clone();
    // Both of these tests evict, and eviction is refused outright unless a
    // deferred-release queue is installed (see the guard in
    // `admit_with_eviction`). Production always installs one --
    // `CudaExecutionProvider::new_*` builds the queue before the residency
    // and passes it in -- so a residency built without one is a fixture
    // that does not model the production object.
    let release_queue = CudaDeferredReleaseQueue::new(
        Box::new(runtime.deferred_release_fences()),
        onnx_runtime_cuda_memory::deferred_release::DEFAULT_DEFERRED_RELEASE_CAPACITY,
    );
    let residency = CudaWeightResidency::new(Arc::clone(&runtime), granule as u64)
        .with_deferred_release_queue(Arc::clone(&release_queue))
        .with_vmm_admission(Arc::clone(&allocator), authority)
        .expect("install VMM admission");
    residency
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(736))
        .expect("reserve mapped weight allowance");
    let before = runtime.allocation_counts();

    let first_bytes = vec![0x31u8; granule];
    let first = residency
        .resident_vmm_with(
            1,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |runtime, ptr| {
                unsafe { runtime.htod(&first_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("first physical page");

    let zone_error = residency
        .resident_vmm_with(
            2,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::StableResident,
            false,
            |_, _| -> Result<(), WeightHandleError> {
                panic!("zone refusal must happen before copy")
            },
        )
        .expect_err("global room cannot bypass a full mapped weight allowance");
    assert!(zone_error.to_string().contains("weight-zone headroom"));
    drop(first);

    let second_bytes = vec![0x42u8; granule];
    let second = residency
        .resident_vmm_with(
            2,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |runtime, ptr| {
                unsafe { runtime.htod(&second_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("second page reuses the owned handle");
    drop(second);

    let stats = residency.stats();
    assert_eq!(stats.resident_bytes, granule as u64);
    assert_eq!(stats.mapped_physical_bytes, granule as u64);
    assert_eq!(stats.physical_owned_bytes, granule as u64);
    assert_eq!(stats.page_ins, 2);
    assert_eq!(stats.evictions, 1);
    assert_eq!(runtime.allocation_counts(), before);
    assert_eq!(governor.used(Tier::Device), granule as u64);

    // Process-global gauges include every concurrently running residency
    // test. Assert this residency's contribution, not a racy global delta.
    let live_global = global_offload_stats();
    assert!(live_global.content_resident_bytes >= granule as u64);
    assert!(live_global.mapped_physical_bytes >= granule as u64);
    assert!(live_global.budget_bytes >= granule as u64);

    let second_authority: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync> =
        governor.clone();
    let other = CudaWeightResidency::new(Arc::clone(&runtime), granule as u64)
        .with_vmm_admission(Arc::clone(&allocator), second_authority)
        .expect("install second VMM admission");
    other
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(737))
        .expect("reserve second mapped allowance");
    let _kv = governor
        .reserve(
            Tier::Device,
            granule as u64,
            MemoryRole::KvCache,
            HolderId::new(9),
        )
        .expect("KV consumes remaining physical headroom");
    let global_error = other
        .resident_vmm_with(
            3,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            |_, _| -> Result<(), WeightHandleError> {
                panic!("global refusal must happen before copy")
            },
        )
        .expect_err("zone room cannot bypass missing global physical headroom");
    assert!(global_error.to_string().contains("physical headroom"));
    drop(_kv);
    drop(other);
    drop(residency);
    assert!(
        release_queue.wait_until_idle(DEFERRED_RELEASE_WAIT_TIMEOUT),
        "the final resident page must be released before checking the unloaded gauges"
    );
    let retained = allocator
        .physical_pool_stats()
        .expect("pool stats after unload")
        .snapshot();
    assert_eq!(retained.mapped_bytes, 0);
    assert_eq!(retained.pooled_unmapped_bytes, granule as u64);
    assert_eq!(retained.total_owned_bytes, granule as u64);
}

/// Issue #716: a retained weight `key` keeps a **stable device virtual
/// address** across an evict→repage cycle. The first page-in reserves the
/// key's VA slot; evicting it (paging another key under a one-page budget)
/// unmaps only the physical granule and keeps the VA; paging the key back in
/// reuses that identical VA. This is the residency-level guarantee that lets
/// a captured CUDA graph — which baked the weight's device pointer — replay
/// correctly after the weight was evicted and paged back in.
#[cfg_attr(
    not(feature = "gpu-tests"),
    ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
)]
#[test]
fn vmm_retained_weight_key_keeps_a_stable_virtual_address_across_repage() {
    use onnx_runtime_memory_api::{DeviceKey, MemoryRole};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

    let mut env = EnvVarGuard::acquire();
    env.set(
        crate::vmm_allocator::CUDA_PHYSICAL_HANDLE_POOL_BYTES_ENV,
        &(64usize << 20).to_string(),
    );
    let Ok(runtime) = CudaRuntime::new(0).map(Arc::new) else {
        eprintln!("SKIPPED (CUDA runtime dependencies unavailable): stable-VA repage GPU test");
        return;
    };
    let granule = 2usize << 20;
    // Two granules of global headroom, but a one-granule weight budget: the
    // second key must evict the first, exercising the evict→repage path.
    let governor = Arc::new(LedgerGovernor::new(LeaseLedger::new(
        (granule * 2) as u64,
        0,
        0,
    )));
    let allocator = Arc::new(
        crate::vmm_allocator::CudaVmmAllocator::new(
            runtime.cuda_context(),
            DeviceKey::device(0),
            0,
            64 << 20,
            governor.as_ref(),
            HolderId::new(716),
            MemoryRole::Weights,
        )
        .expect("VMM allocator"),
    );
    let authority: Arc<dyn onnx_runtime_memory_governor::MemoryGovernor + Send + Sync> =
        governor.clone();
    // See the note in the admission test above: the evict→repage cycle this
    // test exists to exercise is refused without a deferred-release queue,
    // which production always installs.
    let residency = CudaWeightResidency::new(Arc::clone(&runtime), granule as u64)
        .with_deferred_release_queue(CudaDeferredReleaseQueue::new(
            Box::new(runtime.deferred_release_fences()),
            onnx_runtime_cuda_memory::deferred_release::DEFAULT_DEFERRED_RELEASE_CAPACITY,
        ))
        .with_vmm_admission(Arc::clone(&allocator), authority)
        .expect("install VMM admission");
    residency
        .adopt_governed_budget(governor.as_ref(), Tier::Device, HolderId::new(716))
        .expect("reserve mapped weight allowance");

    assert!(
        residency.stable_va_paging_active(),
        "installing VMM admission must activate the stable-VA paging path"
    );

    let page_key_1 = |fill_byte: u8| {
        let bytes = vec![fill_byte; granule];
        residency
            .resident_vmm_with(
                1,
                DataType::Uint8,
                vec![granule],
                granule,
                WeightEvictionPolicy::Lru,
                false,
                move |runtime, ptr| {
                    unsafe { runtime.htod(&bytes, ptr) }
                        .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
                },
            )
            .map(VmmAdmit::expect_page)
            .expect("page key 1")
    };

    // First page-in of key 1 reserves its stable slot and records its VA.
    let first = page_key_1(0x11);
    let stable_va = first.device_ptr();
    drop(first);

    // Page key 2 under the one-page budget: key 1 is evicted, which unmaps
    // its physical granule but keeps its VA slot reserved.
    let second_bytes = vec![0x22u8; granule];
    let second = residency
        .resident_vmm_with(
            2,
            DataType::Uint8,
            vec![granule],
            granule,
            WeightEvictionPolicy::Lru,
            false,
            move |runtime, ptr| {
                unsafe { runtime.htod(&second_bytes, ptr) }
                    .map_err(|error| WeightHandleError::DeviceBinding(error.to_string()))
            },
        )
        .map(VmmAdmit::expect_page)
        .expect("page key 2 evicts key 1");
    assert_ne!(
        second.device_ptr(),
        stable_va,
        "a different key must get a different VA slot"
    );
    drop(second);

    // Page key 1 back in: it must reuse the identical device VA it had
    // before, even though the physical granule underneath was returned to
    // the pool and re-mapped.
    let repaged = page_key_1(0x33);
    assert_eq!(
        repaged.device_ptr(),
        stable_va,
        "issue #716: a retained key must keep its stable VA across evict→repage"
    );

    let stats = residency.stats();
    assert_eq!(stats.page_ins, 3);
    // key 2 evicted key 1; re-paging key 1 evicted key 2 — two evictions.
    assert_eq!(stats.evictions, 2);
    // No churn allocator: physical ownership stayed at one reused granule.
    assert_eq!(stats.physical_owned_bytes, granule as u64);
    drop(repaged);
    drop(residency);
}

/// A locally chosen budget becomes a claim the rest of the system can see.
///
/// This cache used to carry its own budget -- 4 GiB by default, or whatever
/// `ONNX_GENAI_WEIGHT_OFFLOAD_DEVICE_BYTES` said -- reconciled with nothing.
/// Grant the KV pool most of an 8 GiB card and let this default to 4 GiB and
/// both are individually satisfied while the card is oversubscribed. Nobody
/// finds out until an allocation fails somewhere unrelated.
#[test]
fn adopting_a_governed_budget_makes_the_claim_visible_to_other_holders() {
    use onnx_runtime_memory_api::{MemoryRole, Tier};
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the governed weight-budget check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 700);
    assert_eq!(
        residency.budget(),
        (700, false),
        "before adoption the budget answers to nobody"
    );

    let governor = LedgerGovernor::new(LeaseLedger::new(1000, 0, 0));
    let granted = residency
        .adopt_governed_budget(&governor, Tier::Device, HolderId::new(4))
        .expect("700 of 1000 is affordable");
    assert_eq!(granted, 700);
    assert_eq!(residency.budget(), (700, true));

    // The point: another holder now sees those bytes are spoken for.
    assert_eq!(governor.available(Tier::Device), 300);
    let refused = governor
        .reserve(Tier::Device, 700, MemoryRole::KvCache, HolderId::new(1))
        .expect_err("the weights already hold 700 of the 1000");
    assert!(matches!(
        refused,
        onnx_runtime_memory_api::MemoryError::TierExhausted { .. }
    ));
}

/// Adopting twice does not charge twice.
#[test]
fn a_budget_already_governed_is_not_reserved_again() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the double-adoption check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let governor = LedgerGovernor::new(LeaseLedger::new(1000, 0, 0));

    residency
        .adopt_governed_budget(&governor, Tier::Device, HolderId::new(4))
        .expect("first adoption");
    residency
        .adopt_governed_budget(&governor, Tier::Device, HolderId::new(4))
        .expect("second adoption is a no-op, not a second charge");

    assert_eq!(
        governor.available(Tier::Device),
        600,
        "the same budget was charged twice"
    );
}

fn drive_repeated_scan(
    policy: &mut WeightResidencyPolicy,
    eviction: WeightEvictionPolicy,
    working_set: u64,
    cycles: u64,
) -> u64 {
    let hits_before = policy.hits;
    for _ in 0..cycles {
        for key in 0..working_set {
            let _ = policy.access(key, 1, eviction);
        }
    }
    policy.hits - hits_before
}

fn measured_scan_hits(capacity: u64, eviction: WeightEvictionPolicy) -> u64 {
    const WORKING_SET: u64 = 10;
    const MEASURED_CYCLES: u64 = 5;
    let mut policy = WeightResidencyPolicy::new(capacity);

    let _ = drive_repeated_scan(&mut policy, eviction, WORKING_SET, 1);
    drive_repeated_scan(&mut policy, eviction, WORKING_SET, MEASURED_CYCLES)
}

#[test]
fn lru_has_zero_steady_state_hits_across_cyclic_scan_capacity_sweep() {
    const WORKING_SET: u64 = 10;
    const MEASURED_CYCLES: u64 = 5;
    let accesses = WORKING_SET * MEASURED_CYCLES;

    for capacity in [2, 4, 6, 8] {
        let hits = measured_scan_hits(capacity, WeightEvictionPolicy::Lru);
        assert_eq!(
            hits,
            0,
            "LRU should be pessimal for a clean cycle larger than capacity; \
                 B={capacity}/{WORKING_SET}, hit_rate={:.1}%",
            (hits as f64 / accesses as f64) * 100.0
        );
    }
}

#[test]
fn stable_subset_recovers_capacity_fraction_across_cyclic_scan_sweep() {
    const WORKING_SET: u64 = 10;
    const MEASURED_CYCLES: u64 = 5;
    let accesses = WORKING_SET * MEASURED_CYCLES;

    for capacity in [2, 4, 6, 8] {
        let hits = measured_scan_hits(capacity, WeightEvictionPolicy::StableResident);
        assert_eq!(hits, capacity * MEASURED_CYCLES);
        assert_eq!(
            (hits as f64) / (accesses as f64),
            (capacity as f64) / (WORKING_SET as f64),
            "stable-subset residency should recover B/W for B={capacity}/{WORKING_SET}"
        );
    }
}

/// The core #837 item-3 claim, modelled on CPU: when small tensors are
/// touched *before* the large ones each cycle, size-blind `StableResident`
/// lets the smalls win the first-fit race and crowds the large projections
/// out of the budget, streaming them every step. Byte-aware admission
/// evicts those smalls to seat the large tensors, so its **byte-weighted**
/// hit rate is materially higher and it streams strictly fewer bytes.
///
/// This exercises the admission *decision function* in isolation — an
/// abstract residency model with no CUDA-graph capture, no physical granule
/// churn, and no in-flight-read lifecycle. It confirms the size-greedy rule
/// does what it claims *on paper*. It does **not** validate the real GPU
/// path: the on-device A/B (see `WEIGHT_OFFLOAD_BYTE_AWARE_ENV`) shows the
/// same rule corrupts decode output when it actually engages, which is why
/// the knob is default-OFF and unshipped. Keep both facts together.
#[test]
fn byte_aware_beats_stable_subset_when_smalls_crowd_out_larges() {
    // Six 1-byte "norms/biases" touched first, then two 10-byte
    // "projections". W = 26 bytes; budget seats both projections (20) plus
    // two norms with room to spare, but only if the norms do not squat it.
    let order: [(u64, u64); 8] = [
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
        (4, 1),
        (5, 1),
        (6, 10),
        (7, 10),
    ];
    const BUDGET: u64 = 22;
    const WARMUP: u64 = 4;
    const MEASURED: u64 = 6;

    let byte_hits = |byte_aware: bool| -> (u64, u64) {
        let mut policy = WeightResidencyPolicy::new(BUDGET);
        let mut hit_bytes = 0u64;
        let mut streamed_bytes = 0u64;
        for cycle in 0..(WARMUP + MEASURED) {
            let measuring = cycle >= WARMUP;
            for (key, bytes) in order {
                let access = if byte_aware {
                    policy.access_byte_aware(key, bytes)
                } else {
                    policy.access(key, bytes, WeightEvictionPolicy::StableResident)
                };
                if measuring {
                    if access.hit {
                        hit_bytes += bytes;
                    } else {
                        streamed_bytes += bytes;
                    }
                }
            }
        }
        (hit_bytes, streamed_bytes)
    };

    let (blind_hit, blind_stream) = byte_hits(false);
    let (aware_hit, aware_stream) = byte_hits(true);
    let blind_rate = blind_hit as f64 / (blind_hit + blind_stream) as f64;
    let aware_rate = aware_hit as f64 / (aware_hit + aware_stream) as f64;

    assert!(
        aware_rate > blind_rate + 0.15,
        "byte-aware residency must materially raise the byte-weighted hit rate when \
             smalls crowd out larges: blind={blind_rate:.3} aware={aware_rate:.3}"
    );
    // The point is a smaller `htod_bytes`, not just a nicer count-based report.
    assert!(
        aware_stream < blind_stream,
        "byte-aware residency must stream fewer bytes: \
             blind={blind_stream} aware={aware_stream}"
    );
}

/// The honest limit of the policy, also locked in: when the *large* tensors
/// alone exceed the budget, no admission order can hold them all, so
/// byte-aware must not thrash the large set against itself (strictly-smaller
/// eviction) and must not regress below size-blind `StableResident`. This is
/// the case that a naive "evict the smallest to admit any larger page" rule
/// gets wrong, and the reason the policy refuses to displace equal/larger
/// peers (#837 item 3).
#[test]
fn byte_aware_does_not_thrash_when_larges_exceed_budget() {
    // Five 10-byte projections (50 bytes) against a 22-byte budget: at most
    // two can ever be resident, and a clean cyclic scan of five is pessimal
    // for any evict-to-admit rule.
    let order: [(u64, u64); 5] = [(0, 10), (1, 10), (2, 10), (3, 10), (4, 10)];
    const BUDGET: u64 = 22;
    const WARMUP: u64 = 4;
    const MEASURED: u64 = 6;

    let steady_stream = |byte_aware: bool| -> u64 {
        let mut policy = WeightResidencyPolicy::new(BUDGET);
        let mut streamed = 0u64;
        for cycle in 0..(WARMUP + MEASURED) {
            for (key, bytes) in order {
                let access = if byte_aware {
                    policy.access_byte_aware(key, bytes)
                } else {
                    policy.access(key, bytes, WeightEvictionPolicy::StableResident)
                };
                if cycle >= WARMUP && !access.hit {
                    streamed += bytes;
                }
            }
        }
        streamed
    };

    assert!(
        steady_stream(true) <= steady_stream(false),
        "byte-aware must not stream more than size-blind when larges exceed budget: \
             aware={} blind={}",
        steady_stream(true),
        steady_stream(false)
    );
}

#[test]
fn stable_subset_matches_lru_when_whole_scan_fits() {
    const WORKING_SET: u64 = 10;
    const MEASURED_CYCLES: u64 = 5;

    for capacity in [10, 12] {
        let lru_hits = measured_scan_hits(capacity, WeightEvictionPolicy::Lru);
        let stable_hits = measured_scan_hits(capacity, WeightEvictionPolicy::StableResident);

        assert_eq!(lru_hits, WORKING_SET * MEASURED_CYCLES);
        assert_eq!(stable_hits, lru_hits);
    }
}

#[test]
fn scan_resistant_mode_leaves_moe_skew_on_lru() {
    let selected = eviction_for_boundary(true, LazyWeightBoundary::QMoe);
    assert_eq!(selected, WeightEvictionPolicy::Lru);

    const CYCLES: u64 = 20;
    let skewed = [0, 0, 0, 0, 1, 0, 1, 2, 0, 3, 0, 1];
    let mut baseline = WeightResidencyPolicy::new(3);
    let mut moe = WeightResidencyPolicy::new(3);
    for _ in 0..CYCLES {
        for &key in &skewed {
            let _ = baseline.access(key, 1, WeightEvictionPolicy::Lru);
            let _ = moe.access(key, 1, selected);
        }
    }

    assert_eq!(moe.hits, baseline.hits);
    assert_eq!(moe.page_ins, baseline.page_ins);
    assert_eq!(moe.evictions, baseline.evictions);
    assert_eq!(moe.hits, 178);
    assert_eq!(moe.page_ins, 62);
    assert_eq!(moe.evictions, 59);
}

// -- #82 migration: CudaHotSetResidencyPolicy agreement + unit coverage --

#[test]
fn hot_set_policy_eviction_class_agrees_with_old_eviction_for_boundary() {
    use onnx_runtime_ep_api::{EvictionClass, ResidencyPolicy as _};

    // Every (scan_resistant_dense, boundary) combination this crate
    // exercises must select the same eviction population the
    // pre-migration free function did (still present as a thin delegate
    // for this exact regression).
    let boundaries = [
        LazyWeightBoundary::MatMul,
        LazyWeightBoundary::MatMulNBits,
        LazyWeightBoundary::QMoe,
    ];
    for scan_resistant_dense in [false, true] {
        for boundary in boundaries {
            let old = eviction_for_boundary(scan_resistant_dense, boundary);
            let new =
                CudaHotSetResidencyPolicy::from_env(scan_resistant_dense).eviction_class(boundary);
            let new_as_old: WeightEvictionPolicy = new.into();
            assert_eq!(
                old, new_as_old,
                "policy disagrees with legacy eviction_for_boundary for \
                     scan_resistant_dense={scan_resistant_dense} boundary={boundary:?}"
            );
            match boundary {
                LazyWeightBoundary::MatMul | LazyWeightBoundary::MatMulNBits
                    if scan_resistant_dense =>
                {
                    assert_eq!(new, EvictionClass::StableResident);
                }
                _ => assert_eq!(new, EvictionClass::Lru),
            }
        }
    }
}

#[test]
fn hot_set_policy_defaults_never_pin_matching_shipped_env() {
    use onnx_runtime_ep_api::{AdmissionPolicyInput, ResidencyPolicy as _};

    // No pin env vars set in this test process: both activation paths are
    // `None`, so the policy must never recommend a pin, matching the
    // shipped size-blind default exactly.
    let policy = CudaHotSetResidencyPolicy {
        scan_resistant_dense: true,
        static_pin_keys: None,
        static_pin_config: None,
    };
    assert!(!policy.should_pin(&AdmissionPolicyInput {
        key: 7,
        len_bytes: u64::MAX,
        already_pinned: false,
        pinned_bytes_used: 0,
    }));
}

#[test]
fn hot_set_policy_pin_keys_take_priority_over_threshold() {
    use onnx_runtime_ep_api::{AdmissionPolicyInput, ResidencyPolicy as _};

    let mut keys = HashSet::new();
    keys.insert(42u64);
    let keys: &'static HashSet<u64> = Box::leak(Box::new(keys));
    let policy = CudaHotSetResidencyPolicy {
        scan_resistant_dense: false,
        static_pin_keys: Some(keys),
        // Threshold path would reject this tiny span; the explicit
        // key allow-list must still win and admit it.
        static_pin_config: Some((u64::MAX, u64::MAX)),
    };
    assert!(policy.should_pin(&AdmissionPolicyInput {
        key: 42,
        len_bytes: 1,
        already_pinned: false,
        pinned_bytes_used: 0,
    }));
    // A key outside the allow-list is never pinned even though the
    // threshold path (if consulted) would have nothing to say either way.
    assert!(!policy.should_pin(&AdmissionPolicyInput {
        key: 43,
        len_bytes: 1,
        already_pinned: false,
        pinned_bytes_used: 0,
    }));
    // Already pinned: never re-pin (idempotent, matches legacy `pin_this`).
    assert!(!policy.should_pin(&AdmissionPolicyInput {
        key: 42,
        len_bytes: 1,
        already_pinned: true,
        pinned_bytes_used: 0,
    }));
}

#[test]
fn hot_set_policy_threshold_path_respects_budget() {
    use onnx_runtime_ep_api::{AdmissionPolicyInput, ResidencyPolicy as _};

    let policy = CudaHotSetResidencyPolicy {
        scan_resistant_dense: false,
        static_pin_keys: None,
        static_pin_config: Some((100, 250)),
    };
    // Below threshold: never pins regardless of budget headroom.
    assert!(!policy.should_pin(&AdmissionPolicyInput {
        key: 1,
        len_bytes: 99,
        already_pinned: false,
        pinned_bytes_used: 0,
    }));
    // At/above threshold and within budget: pins.
    assert!(policy.should_pin(&AdmissionPolicyInput {
        key: 1,
        len_bytes: 200,
        already_pinned: false,
        pinned_bytes_used: 0,
    }));
    // At/above threshold but would exceed budget: does not pin.
    assert!(!policy.should_pin(&AdmissionPolicyInput {
        key: 1,
        len_bytes: 200,
        already_pinned: false,
        pinned_bytes_used: 100,
    }));
}

#[test]
fn hot_set_policy_decide_delegates_to_whole_bank_default() {
    use onnx_runtime_ep_api::{ResidencyDecision, ResidencyPolicy as _};

    // This slice migrates eviction-class/pin admission only; per-expert
    // placement is unchanged, so `decide()` must still produce the
    // byte-identical whole-bank plan the default policy would.
    let policy = CudaHotSetResidencyPolicy {
        scan_resistant_dense: true,
        static_pin_keys: None,
        static_pin_config: None,
    };
    let layout = onnx_runtime_ir::weight_layout::ExpertTensorLayout {
        version: 1,
        source_shape: vec![3, 2, 4],
        experts: 3,
        rows_per_expert: 2,
        storage_elements_per_row: 4,
        order: onnx_runtime_ir::weight_layout::ExpertStorageOrder::ExpertMajor,
        quantization: Some(onnx_runtime_ir::weight_layout::ExpertQuantization {
            bits: 4,
            block_size: 16,
            blocks_per_row: 1,
        }),
    };
    let weight = onnx_runtime_ir::WeightRef::External {
        path: std::path::PathBuf::from("/nonexistent/weights.bin"),
        offset: 16,
        length: layout.experts * layout.rows_per_expert * layout.storage_elements_per_row,
        dtype: DataType::Uint8,
        dims: vec![
            layout.experts,
            layout.rows_per_expert,
            layout.storage_elements_per_row,
        ],
    };
    let catalog = onnx_runtime_ir::weight_layout::WeightRegionCatalog::classify(&weight, layout);
    let input = onnx_runtime_ep_api::ResidencyPolicyInput {
        value_id: onnx_runtime_ir::ValueId(0),
        boundary: LazyWeightBoundary::QMoe,
        catalog: &catalog,
        budget_bytes: None,
    };
    assert_eq!(
        policy.decide(&input),
        ResidencyDecision::WholeBankResident { reason: None }
    );
}

// -- ResidencyResizeRequest / ResizeSafePoint / execute_resize --

fn grow_request(bytes: u64) -> onnx_runtime_ep_api::ResidencyResizeRequest {
    onnx_runtime_ep_api::ResidencyResizeRequest {
        direction: onnx_runtime_ep_api::ResizeDirection::Grow,
        target_bytes: bytes,
        priority: 0,
    }
}

fn shrink_request(bytes: u64) -> onnx_runtime_ep_api::ResidencyResizeRequest {
    onnx_runtime_ep_api::ResidencyResizeRequest {
        direction: onnx_runtime_ep_api::ResizeDirection::Shrink,
        target_bytes: bytes,
        priority: 0,
    }
}

/// Default behavior stays unchanged: an ungoverned cache's budget is
/// untouched by a resize request, and the request is refused explicitly
/// rather than silently doing nothing.
#[test]
fn ungoverned_cache_refuses_grow_and_shrink_leaving_budget_untouched() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the ungoverned resize refusal check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 500);
    assert_eq!(residency.budget(), (500, false));

    let plan = onnx_runtime_ep_api::plan_resize(grow_request(100), residency.resize_safe_point(1));
    let outcome = residency.execute_resize(plan, 1);
    assert!(!outcome.is_success());
    assert_eq!(residency.budget(), (500, false));

    let plan =
        onnx_runtime_ep_api::plan_resize(shrink_request(100), residency.resize_safe_point(1));
    let outcome = residency.execute_resize(plan, 1);
    assert!(!outcome.is_success());
    assert_eq!(residency.budget(), (500, false));
}

/// Growing a governed budget moves exactly the requested bytes through
/// the existing `MemoryLease::grow` primitive and updates the visible
/// budget/ledger accounting to match.
#[test]
fn governed_grow_moves_exactly_the_requested_bytes() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the governed grow check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let governor = LedgerGovernor::new(LeaseLedger::new(1000, 0, 0));
    residency
        .adopt_governed_budget(&governor, Tier::Device, HolderId::new(9))
        .expect("400 of 1000 is affordable");
    assert_eq!(residency.budget(), (400, true));

    let plan = onnx_runtime_ep_api::plan_resize(grow_request(200), residency.resize_safe_point(1));
    let outcome = residency.execute_resize(plan, 1);
    assert!(outcome.is_success(), "{outcome:?}");
    assert_eq!(outcome.before_bytes, 400);
    assert_eq!(outcome.after_bytes, 600);
    assert_eq!(outcome.accepted_bytes, 200);
    assert_eq!(residency.budget(), (600, true));
    assert_eq!(governor.available(Tier::Device), 400);
}

/// Growing beyond what the governor can afford fails the request and
/// leaves the budget exactly as it was -- a rejected grow leaves no
/// partial-success-shaped state.
#[test]
fn governed_grow_beyond_capacity_fails_and_leaves_budget_unchanged() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor};

    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the over-capacity grow check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let governor = LedgerGovernor::new(LeaseLedger::new(1000, 0, 0));
    residency
        .adopt_governed_budget(&governor, Tier::Device, HolderId::new(9))
        .expect("400 of 1000 is affordable");

    let plan =
        onnx_runtime_ep_api::plan_resize(grow_request(1_000_000), residency.resize_safe_point(1));
    let outcome = residency.execute_resize(plan, 1);
    assert!(!outcome.is_success());
    assert_eq!(outcome.before_bytes, 400);
    assert_eq!(outcome.after_bytes, 400);
    assert_eq!(outcome.accepted_bytes, 0);
    assert_eq!(residency.budget(), (400, true));
}

/// A no-op (zero-byte) resize request is rejected before it reaches the
/// executor, and never mutates the budget.
#[test]
fn zero_byte_resize_is_a_rejected_noop() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the no-op resize check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let plan = onnx_runtime_ep_api::plan_resize(grow_request(0), residency.resize_safe_point(1));
    assert!(matches!(
        plan,
        onnx_runtime_ep_api::ResidencyResizePlan::Rejected {
            reason: onnx_runtime_ep_api::ResizeRejection::NoOp,
            ..
        }
    ));
    let outcome = residency.execute_resize(plan, 1);
    assert!(!outcome.is_success());
    assert_eq!(residency.budget(), (400, false));
}

/// A plan-time rejection preserves the original request's direction and
/// byte count in the outcome, so telemetry inspecting a rejected shrink
/// never reports it as a grow (or vice versa).
#[test]
fn rejected_plan_outcome_preserves_the_original_shrink_direction() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the rejected-shrink-direction check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let unsafe_point = onnx_runtime_ep_api::ResizeSafePoint {
        multi_device: true,
        ..Default::default()
    };
    let plan = onnx_runtime_ep_api::plan_resize(shrink_request(64), unsafe_point);
    let outcome = residency.execute_resize(plan, 2);
    assert!(!outcome.is_success());
    assert_eq!(
        outcome.direction,
        onnx_runtime_ep_api::ResizeDirection::Shrink
    );
    assert_eq!(outcome.requested_bytes, 64);
    assert_eq!(outcome.accepted_bytes, 0);
}

/// `resize_safe_point` reports `multi_device: true` whenever more than
/// one device is in play, and any resize built from that snapshot fails
/// closed rather than attempting cross-device coordination that does not
/// exist yet.
#[test]
fn resize_safe_point_fails_closed_for_multi_device() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the multi-device fail-closed check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let point = residency.resize_safe_point(2);
    assert!(point.multi_device);
    assert!(!point.is_safe());
    let plan = onnx_runtime_ep_api::plan_resize(grow_request(1), point);
    assert!(matches!(
        plan,
        onnx_runtime_ep_api::ResidencyResizePlan::Rejected {
            reason: onnx_runtime_ep_api::ResizeRejection::NotSafePoint(_),
            ..
        }
    ));
}

/// Repeated grow-then-shrink oscillation returns the budget to exactly
/// where it started, proving the accounting has no drift across cycles.
#[test]
fn repeated_grow_shrink_oscillation_returns_to_the_starting_budget() {
    use onnx_runtime_memory_api::Tier;
    use onnx_runtime_memory_governor::{HolderId, LeaseLedger, LedgerGovernor, MemoryGovernor};

    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the oscillation check did NOT run.");
        return;
    };
    let residency = CudaWeightResidency::new(runtime, 400);
    let governor = LedgerGovernor::new(LeaseLedger::new(1000, 0, 0));
    residency
        .adopt_governed_budget(&governor, Tier::Device, HolderId::new(9))
        .expect("400 of 1000 is affordable");

    for _ in 0..5 {
        let grow_plan =
            onnx_runtime_ep_api::plan_resize(grow_request(100), residency.resize_safe_point(1));
        let grow_outcome = residency.execute_resize(grow_plan, 1);
        assert!(grow_outcome.is_success(), "{grow_outcome:?}");

        // Nothing is resident (no pages paged in), so a shrink has no
        // evictable population and its own lease-side `.shrink()` still
        // returns exactly what the eviction loop reclaimed (0 here) --
        // asserting the loop always terminates rather than looping
        // forever with nothing left to evict.
        let shrink_plan =
            onnx_runtime_ep_api::plan_resize(shrink_request(100), residency.resize_safe_point(1));
        let shrink_outcome = residency.execute_resize(shrink_plan, 1);
        assert!(shrink_outcome.is_success(), "{shrink_outcome:?}");
    }
    assert_eq!(
        residency.budget(),
        (900, true),
        "5 grows of 100 with nothing evictable to shrink net +500 over the 400 byte start"
    );
    assert_eq!(governor.available(Tier::Device), 100);
}

// -- RoutedResidencyGuard / acquire_routed_residency --

fn expert_catalog(pageable: bool) -> onnx_runtime_ir::weight_layout::WeightRegionCatalog {
    let mut layout = onnx_runtime_ir::weight_layout::ExpertTensorLayout {
        version: 1,
        source_shape: vec![3, 2, 4],
        experts: 3,
        rows_per_expert: 2,
        storage_elements_per_row: 4,
        order: onnx_runtime_ir::weight_layout::ExpertStorageOrder::ExpertMajor,
        quantization: Some(onnx_runtime_ir::weight_layout::ExpertQuantization {
            bits: 4,
            block_size: 16,
            blocks_per_row: 1,
        }),
    };
    if !pageable {
        layout.order = onnx_runtime_ir::weight_layout::ExpertStorageOrder::Interleaved;
    }
    let weight = onnx_runtime_ir::WeightRef::External {
        path: std::path::PathBuf::from("/nonexistent/weights.bin"),
        offset: 16,
        length: layout.experts * layout.rows_per_expert * layout.storage_elements_per_row,
        dtype: DataType::Uint8,
        dims: vec![
            layout.experts,
            layout.rows_per_expert,
            layout.storage_elements_per_row,
        ],
    };
    onnx_runtime_ir::weight_layout::WeightRegionCatalog::classify(&weight, layout)
}

/// A held guard always proves whole-bank today (no kernel surfaces
/// routed ids host-side) and increments the live-guard counter that
/// `resize_safe_point` folds into `routed_guards_active`; dropping it
/// releases the count.
#[test]
fn acquired_guard_reports_whole_bank_and_blocks_resize_until_dropped() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the routed-guard lifecycle check did NOT run.");
        return;
    };
    let residency = std::sync::Arc::new(CudaWeightResidency::new(runtime, 400));
    let catalog = expert_catalog(true);

    assert!(residency.resize_safe_point(1).is_safe());

    let guard = residency.acquire_routed_residency(
        onnx_runtime_ep_api::RoutedResidencyRequirement::FusedRoutingUnknown,
        &catalog,
    );
    assert_eq!(
        guard.proof().coverage(),
        &onnx_runtime_ep_api::RoutedResidencyCoverage::WholeBank {
            reason: onnx_runtime_ep_api::WholeBankReason::FusedRoutingHasNoHostVisibility
        }
    );

    let point = residency.resize_safe_point(1);
    assert_eq!(point.routed_guards_active, 1);
    assert!(!point.is_safe());
    let plan = onnx_runtime_ep_api::plan_resize(grow_request(1), residency.resize_safe_point(1));
    assert!(matches!(
        plan,
        onnx_runtime_ep_api::ResidencyResizePlan::Rejected {
            reason: onnx_runtime_ep_api::ResizeRejection::NotSafePoint(_),
            ..
        }
    ));

    drop(guard);
    assert!(residency.resize_safe_point(1).is_safe());
}

/// Two concurrently-held guards each count independently; a resize
/// stays blocked until *both* are dropped, and the counter is exact
/// (never negative, never double-released) across overlapping lifetimes.
#[test]
fn concurrent_guards_are_counted_independently_and_released_in_either_order() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!("SKIPPED (no CUDA runtime): the concurrent-guard count check did NOT run.");
        return;
    };
    let residency = std::sync::Arc::new(CudaWeightResidency::new(runtime, 400));
    let catalog = expert_catalog(true);

    let guard_a = residency.acquire_routed_residency(
        onnx_runtime_ep_api::RoutedResidencyRequirement::FusedRoutingUnknown,
        &catalog,
    );
    let guard_b = residency.acquire_routed_residency(
        onnx_runtime_ep_api::RoutedResidencyRequirement::FusedRoutingUnknown,
        &catalog,
    );
    assert_eq!(residency.resize_safe_point(1).routed_guards_active, 2);

    drop(guard_a);
    let mid_point = residency.resize_safe_point(1);
    assert_eq!(mid_point.routed_guards_active, 1);
    assert!(!mid_point.is_safe());

    drop(guard_b);
    assert!(residency.resize_safe_point(1).is_safe());
}

/// A `HostKnownExperts` requirement over a non-pageable catalog still
/// mints a guard (never fails/panics): it degrades to whole-bank with an
/// explicit reason, exactly as the pure `prove_routed_residency` function
/// does, and still counts toward `routed_guards_active`.
#[test]
fn guard_over_non_pageable_catalog_degrades_to_whole_bank_and_still_blocks_resize() {
    let Ok(runtime) = crate::runtime::CudaRuntime::new(0).map(std::sync::Arc::new) else {
        eprintln!(
            "SKIPPED (no CUDA runtime): the non-pageable guard degradation check did NOT run."
        );
        return;
    };
    let residency = std::sync::Arc::new(CudaWeightResidency::new(runtime, 400));
    let catalog = expert_catalog(false);

    let guard = residency.acquire_routed_residency(
        onnx_runtime_ep_api::RoutedResidencyRequirement::HostKnownExperts { experts: &[0] },
        &catalog,
    );
    assert!(matches!(
        guard.proof().coverage(),
        onnx_runtime_ep_api::RoutedResidencyCoverage::WholeBank {
            reason: onnx_runtime_ep_api::WholeBankReason::InvalidExactSet(_)
        }
    ));
    assert_eq!(residency.resize_safe_point(1).routed_guards_active, 1);
}
