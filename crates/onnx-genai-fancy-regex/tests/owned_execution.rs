//! Real owner lifetime/authority tests, separate from allocator-peak evidence.
use fancy_regex::{
    budget::{AllocationAuthority, AllocationLease, BudgetError, ExecutionBudget},
    Error, Regex,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};
#[derive(Default)]
struct Authority {
    live: Arc<AtomicU64>,
    peak: Arc<AtomicU64>,
    count: Arc<AtomicU64>,
    peak_count: Arc<AtomicU64>,
    refuse: AtomicBool,
}
struct Lease {
    live: Arc<AtomicU64>,
    count: Arc<AtomicU64>,
    bytes: u64,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::SeqCst);
        self.count.fetch_sub(1, Ordering::SeqCst);
    }
}
impl AllocationLease for Lease {
    fn shrink_to(&mut self, retained: u64) {
        let retained = retained.min(self.bytes);
        self.live.fetch_sub(self.bytes - retained, Ordering::SeqCst);
        self.bytes = retained;
    }
}
impl AllocationAuthority for Authority {
    fn reserve(&self, bytes: u64) -> fancy_regex::Result<Box<dyn AllocationLease>> {
        if self.refuse.load(Ordering::SeqCst) {
            return Err(Error::Budget(BudgetError::AdmissionRejected(Arc::new(
                std::io::Error::other("test owner capacity explicitly exhausted"),
            ))));
        }
        let live = self.live.fetch_add(bytes, Ordering::SeqCst) + bytes;
        self.peak.fetch_max(live, Ordering::SeqCst);
        let count = self.count.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_count.fetch_max(count, Ordering::SeqCst);
        Ok(Box::new(Lease {
            live: self.live.clone(),
            count: self.count.clone(),
            bytes,
        }))
    }
}
fn budget(authority: Arc<Authority>) -> Arc<ExecutionBudget> {
    ExecutionBudget::owned(
        1_000_000_000_000,
        1 << 30,
        1 << 20,
        Arc::new(|| false),
        authority,
    )
}
fn compile(pattern: &str) -> Regex {
    // Compilation physical peak is a separately open boundary; these tests
    // prove mutable execution/capture backing, not an inferred compiler peak.
    let owner = budget(Arc::new(Authority::default()));
    let _guard = owner.enter();
    Regex::new(pattern).unwrap()
}
#[test]
fn returned_captures_keep_their_original_request_capacity_on_both_engines() {
    for pattern in [r"(é+)", r"(é+)\1"] {
        let re = compile(pattern);
        let authority = Arc::new(Authority::default());
        let owner = budget(authority.clone());
        let captures = {
            let _guard = owner.enter();
            re.captures("éé").unwrap().unwrap()
        };
        assert!(
            authority.live.load(Ordering::SeqCst) > 0,
            "capture backing escaped without its owner: {}",
            pattern
        );
        assert!(owner.snapshot().live_owners > 0);
        assert_eq!(
            captures.get(1).unwrap().as_str(),
            if pattern.ends_with(r"\1") {
                "é"
            } else {
                "éé"
            }
        );
        drop(captures);
        assert_eq!(
            authority.live.load(Ordering::SeqCst),
            0,
            "captured owner did not refund: {pattern}"
        );
        assert_eq!(owner.snapshot().live_owners, 0);
    }
}
#[test]
fn repeated_and_parallel_operations_have_no_hidden_cache_pool_lifetime() {
    let re = Arc::new(compile(r"(a+)\1"));
    let mut workers = Vec::new();
    for _ in 0..4 {
        let re = re.clone();
        workers.push(std::thread::spawn(move || {
            let authority = Arc::new(Authority::default());
            let owner = budget(authority.clone());
            let _guard = owner.enter();
            for _ in 0..32 {
                assert!(re.is_match("aaaa").unwrap());
                assert_eq!(authority.live.load(Ordering::SeqCst), 0);
                assert_eq!(owner.snapshot().live_owners, 0);
            }
            assert!(authority.peak.load(Ordering::SeqCst) > 0);
        }));
    }
    for worker in workers {
        worker.join().unwrap();
    }
}
#[test]
fn iterator_uses_construction_authority_instead_of_late_thread_context() {
    let re = compile(r"(a+)\1");
    let authority_a = Arc::new(Authority::default());
    let a = budget(authority_a.clone());
    let authority_b = Arc::new(Authority::default());
    let b = budget(authority_b.clone());
    let mut iterator = {
        let _guard = a.enter();
        re.find_iter("aaaa aaaa")
    };
    let before_b = b.snapshot();
    {
        let _guard = b.enter();
        assert_eq!(iterator.next().unwrap().unwrap().as_str(), "aaaa");
    }
    assert!(a.snapshot().vm_steps > 0);
    assert_eq!(b.snapshot().charged_work, before_b.charged_work);
    assert_eq!(
        b.snapshot().admitted_allocation_bytes,
        before_b.admitted_allocation_bytes
    );
    assert_eq!(authority_a.live.load(Ordering::SeqCst), 0);
    assert_eq!(authority_b.live.load(Ordering::SeqCst), 0);
}
#[test]
fn host_refusal_precedes_mutable_backing_and_retry_keeps_program_usable() {
    for pattern in [r"a+", r"(a+)\1"] {
        let re = compile(pattern);
        let authority = Arc::new(Authority::default());
        let owner = budget(authority.clone());
        let _guard = owner.enter();
        authority.refuse.store(true, Ordering::SeqCst);
        assert!(matches!(
            re.find("aaaa"),
            Err(Error::Budget(BudgetError::AdmissionRejected(_)))
        ));
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(
            owner.snapshot().admitted_allocation_bytes,
            0,
            "refused reservation consumed traffic"
        );
        authority.refuse.store(false, Ordering::SeqCst);
        assert!(re.find("aaaa").unwrap().is_some());
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn precompiled_authority_reuses_loaded_program_and_rejects_new_compilers_before_work_or_allocation()
{
    for (pattern, text) in [
        (r"(a+)", "aaaa"),
        (r"\b(a+)\b", "aaaa"),
        (r"(?i:(é+)\1)", "ééÉÉ"),
    ] {
        let loaded = Regex::new_reusable(pattern).unwrap();
        let builder = fancy_regex::RegexBuilder::new("a");
        let authority = Arc::new(Authority::default());
        let owner = ExecutionBudget::owned_precompiled(
            1_000_000_000,
            64 * 1024 * 1024,
            None,
            Arc::new(|| false),
            authority.clone(),
        );
        {
            let _guard = owner.enter();
            let before = owner.snapshot();
            assert!(matches!(
                Regex::new("a"),
                Err(Error::Budget(BudgetError::CompileDuringExecution))
            ));
            assert!(matches!(
                fancy_regex::RegexBuilder::new_bounded("a"),
                Err(Error::Budget(BudgetError::CompileDuringExecution))
            ));
            assert!(matches!(
                builder.build(),
                Err(Error::Budget(BudgetError::CompileDuringExecution))
            ));
            assert_eq!(owner.snapshot().charged_work, before.charged_work);
            assert_eq!(
                owner.snapshot().admitted_allocation_bytes,
                before.admitted_allocation_bytes
            );
            let captures = loaded.captures(text).unwrap().unwrap();
            assert_eq!(captures.get(0).unwrap().as_str(), text);
            assert!(
                authority.live.load(Ordering::SeqCst) > 0,
                "existing capture backing still requires this actual request authority"
            );
            drop(captures);
        }
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(owner.snapshot().live_owners, 0);
    }
}

#[test]
fn prefix_frontiers_refund_actual_owners_on_refusal_cancel_and_larger_retry() {
    for (pattern, partial, complete, expected) in [
        (r"(ab)\1(?=終)", "abab", "abab終", 0..4),
        (r"(?=(a+))\1!", "aaaa", "aaaa!", 0..5),
        (r"(?i)(éa)\1", "éaÉ", "éaÉa", 0..6),
    ] {
        let program = Regex::new_reusable(pattern).unwrap();
        let authority = Arc::new(Authority::default());
        {
            let tiny = ExecutionBudget::owned_precompiled(
                complete.len() as u64,
                64 * 1024 * 1024,
                None,
                Arc::new(|| false),
                authority.clone(),
            );
            let _binding = tiny.enter();
            assert!(matches!(
                program.find_prefix(complete.as_bytes(), 0, false),
                Err(Error::Budget(BudgetError::WorkExceeded { .. }))
            ));
            assert!(
                authority.peak.load(Ordering::SeqCst) > 0,
                "refusal must follow real admitted scratch backing"
            );
            assert_eq!(authority.live.load(Ordering::SeqCst), 0);
            assert_eq!(authority.count.load(Ordering::SeqCst), 0);
            assert_eq!(tiny.snapshot().live_owners, 0);
        }
        let operation = ExecutionBudget::owned_precompiled(
            100_000_000,
            64 * 1024 * 1024,
            None,
            Arc::new(|| false),
            authority.clone(),
        );
        {
            let _binding = operation.enter();
            authority.refuse.store(true, Ordering::SeqCst);
            assert!(matches!(
                program.find_prefix(complete.as_bytes(), 0, false),
                Err(Error::Budget(BudgetError::AdmissionRejected(_)))
            ));
            assert_eq!(authority.live.load(Ordering::SeqCst), 0);
            assert_eq!(operation.snapshot().live_owners, 0);
            authority.refuse.store(false, Ordering::SeqCst);
            let pending = program.find_prefix(partial.as_bytes(), 0, false).unwrap();
            assert_eq!(pending.matched, None);
            assert_eq!(pending.pending_start, Some(0));
            assert_eq!(authority.live.load(Ordering::SeqCst), 0);
            assert_eq!(operation.snapshot().live_owners, 0);
            assert_eq!(
                program
                    .find_prefix(complete.as_bytes(), 0, false)
                    .unwrap()
                    .matched,
                Some(expected.clone())
            );
            assert_eq!(authority.live.load(Ordering::SeqCst), 0);
            assert_eq!(authority.count.load(Ordering::SeqCst), 0);
            assert_eq!(operation.snapshot().live_owners, 0);
        }
        let probes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cancelled = ExecutionBudget::owned_precompiled(
            100_000_000,
            64 * 1024 * 1024,
            None,
            {
                let probes = probes.clone();
                Arc::new(move || probes.fetch_add(1, Ordering::SeqCst) > 8)
            },
            authority.clone(),
        );
        {
            let _binding = cancelled.enter();
            assert!(matches!(
                program.find_prefix(complete.as_bytes(), 0, false),
                Err(Error::Budget(BudgetError::Cancelled))
            ));
            assert_eq!(authority.live.load(Ordering::SeqCst), 0);
            assert_eq!(authority.count.load(Ordering::SeqCst), 0);
            assert_eq!(cancelled.snapshot().live_owners, 0);
        }
        let _binding = operation.enter();
        assert_eq!(
            program
                .find_prefix(complete.as_bytes(), 0, false)
                .unwrap()
                .matched,
            Some(expected)
        );
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(operation.snapshot().live_owners, 0);
    }
}

struct CallerArray {
    values: Box<[usize]>,
    _original_grant: Box<dyn AllocationLease>,
    _after_backing: Option<ArrayDropProbe>,
}
struct ArrayDropProbe {
    budget: std::sync::Weak<ExecutionBudget>,
    authority: Arc<Authority>,
    observed: Arc<AtomicBool>,
    bytes: u64,
}
impl Drop for ArrayDropProbe {
    fn drop(&mut self) {
        assert_eq!(self.authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(
            self.budget
                .upgrade()
                .unwrap()
                .snapshot()
                .reserved_live_bytes,
            self.bytes,
            "the live registration must outlive actual backing and its original provider grant"
        );
        self.observed.store(true, Ordering::SeqCst);
    }
}
impl fancy_regex::budget::ExternalArray for CallerArray {
    type Element = usize;
    fn as_slice(&self) -> &[usize] {
        &self.values
    }
    fn as_mut_slice(&mut self) -> &mut [usize] {
        &mut self.values
    }
}
#[test]
fn live_workspace_is_not_cumulative_traffic_and_shared_views_cannot_mint_capacity() {
    let loaded = Regex::new_reusable(r"(a+)\1!").unwrap();
    let authority = Arc::new(Authority::default());
    let shared = ExecutionBudget::owned_precompiled(
        100_000_000,
        100_000_000 * 32,
        Some(64 * 1024),
        Arc::new(|| false),
        authority.clone(),
    );
    let tool_view = shared.clone();
    let grammar_view = shared.clone();
    assert!(Arc::ptr_eq(&shared, &tool_view) && Arc::ptr_eq(&shared, &grammar_view));
    for index in 0..4096 {
        let budget = if index % 2 == 0 {
            &tool_view
        } else {
            &grammar_view
        };
        let _binding = budget.enter();
        assert_eq!(
            loaded.find_prefix(b"aaaa!", 0, false).unwrap().matched,
            Some(0..5)
        );
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(budget.snapshot().reserved_live_bytes, 0);
        assert_eq!(budget.snapshot().pending_backing_bytes, 0);
    }
    let snapshot = shared.snapshot();
    assert!(
        snapshot.admitted_allocation_bytes > 64 * 1024,
        "real cumulative allocation traffic may exceed a stable live workspace"
    );
    assert!(snapshot.peak_reserved_live_bytes <= 64 * 1024);
    assert!(snapshot.charged_work > 0 && snapshot.vm_steps > 0);
}
#[test]
fn tiny_live_workspace_refuses_before_provider_grant_and_same_language_larger_retry() {
    let loaded = Regex::new_reusable(r"(ab)\1(?=終)").unwrap();
    let authority = Arc::new(Authority::default());
    {
        let tiny = ExecutionBudget::owned_precompiled(
            100_000_000,
            100_000_000 * 32,
            Some(1),
            Arc::new(|| false),
            authority.clone(),
        );
        let _binding = tiny.enter();
        assert!(matches!(
            loaded.find_prefix("abab終".as_bytes(), 0, false),
            Err(Error::Budget(BudgetError::LiveCapacityExceeded { .. }))
        ));
        assert_eq!(authority.live.load(Ordering::SeqCst), 0);
        assert_eq!(authority.count.load(Ordering::SeqCst), 0);
        assert_eq!(tiny.snapshot().pending_backing_bytes, 0);
        assert_eq!(tiny.snapshot().reserved_live_bytes, 0);
        assert_eq!(
            tiny.snapshot().peak_reserved_live_bytes,
            0,
            "an unissued provider grant is not a physical peak"
        );
    }
    let larger = ExecutionBudget::owned_precompiled(
        100_000_000,
        100_000_000 * 32,
        Some(64 * 1024),
        Arc::new(|| false),
        authority.clone(),
    );
    let _binding = larger.enter();
    assert_eq!(
        loaded
            .find_prefix("abab終".as_bytes(), 0, false)
            .unwrap()
            .matched,
        Some(0..4)
    );
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    assert_eq!(larger.snapshot().pending_backing_bytes, 0);
}
#[test]
fn caller_array_registration_uses_original_grant_once_and_retires_counter_after_actual_backing() {
    let authority = Arc::new(Authority::default());
    let shared = ExecutionBudget::owned_precompiled(
        10_000_000,
        10_000_000 * 32,
        Some(16),
        Arc::new(|| false),
        authority.clone(),
    );
    let observed = Arc::new(AtomicBool::new(false));
    shared.admit_allocation(16).unwrap();
    let mut registered = shared
        .track_external_array(2, || {
            let grant = authority.reserve(16)?;
            Ok(CallerArray {
                values: vec![11, 13].into_boxed_slice(),
                _original_grant: grant,
                _after_backing: Some(ArrayDropProbe {
                    budget: Arc::downgrade(&shared),
                    authority: authority.clone(),
                    observed: observed.clone(),
                    bytes: 16,
                }),
            })
        })
        .unwrap();
    let pointer = registered.as_slice().as_ptr();
    assert_eq!(authority.live.load(Ordering::SeqCst), 16);
    assert_eq!(
        authority.count.load(Ordering::SeqCst),
        1,
        "live registration must not issue a second real provider grant"
    );
    assert_eq!(shared.snapshot().reserved_live_bytes, 16);
    assert_eq!(shared.snapshot().pending_backing_bytes, 0);
    registered.as_mut_slice()[1] = 17;
    assert!(matches!(
        shared.reserve_backing(1),
        Err(Error::Budget(BudgetError::LiveCapacityExceeded { .. }))
    ));
    assert_eq!(registered.as_slice(), &[11, 17]);
    assert_eq!(registered.as_slice().as_ptr(), pointer);
    assert_eq!(authority.count.load(Ordering::SeqCst), 1);
    drop(registered);
    assert!(observed.load(Ordering::SeqCst));
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    assert_eq!(shared.snapshot().reserved_live_bytes, 0);
    assert_eq!(shared.snapshot().live_owners, 0);
}
#[test]
fn inflight_external_factory_is_unlocked_counted_and_refusal_or_unwind_rolls_back() {
    let authority = Arc::new(Authority::default());
    let shared = ExecutionBudget::owned_precompiled(
        10_000_000,
        10_000_000 * 32,
        Some(16),
        Arc::new(|| false),
        authority.clone(),
    );
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    shared.admit_allocation(16).unwrap();
    let worker = {
        let shared = shared.clone();
        let authority = authority.clone();
        std::thread::spawn(move || {
            shared.track_external_array(2, || {
                ready_tx.send(()).unwrap();
                release_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
                let grant = authority.reserve(16)?;
                Ok(CallerArray {
                    values: vec![3, 5].into_boxed_slice(),
                    _original_grant: grant,
                    _after_backing: None,
                })
            })
        })
    };
    ready_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    assert_eq!(shared.snapshot().pending_backing_bytes, 16);
    assert_eq!(shared.snapshot().reserved_live_bytes, 0);
    assert_eq!(shared.snapshot().peak_reserved_live_bytes, 0);
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    let called = AtomicBool::new(false);
    let rejected = shared.track_external_array::<CallerArray>(1, || {
        called.store(true, Ordering::SeqCst);
        Err(Error::Budget(BudgetError::Cancelled))
    });
    assert!(matches!(
        rejected,
        Err(Error::Budget(BudgetError::LiveCapacityExceeded { .. }))
    ));
    assert!(
        !called.load(Ordering::SeqCst),
        "workspace denial precedes the actual factory"
    );
    release_tx.send(()).unwrap();
    let registered = worker.join().unwrap().unwrap();
    assert_eq!(shared.snapshot().pending_backing_bytes, 0);
    assert_eq!(shared.snapshot().reserved_live_bytes, 16);
    assert_eq!(authority.count.load(Ordering::SeqCst), 1);
    drop(registered);
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    assert_eq!(shared.snapshot().reserved_live_bytes, 0);
    let refused = shared.track_external_array::<CallerArray>(2, || {
        Err(Error::Budget(BudgetError::AdmissionRejected(Arc::new(
            std::io::Error::other("original caller grant denied"),
        ))))
    });
    assert!(refused.is_err());
    assert_eq!(shared.snapshot().pending_backing_bytes, 0);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = shared.track_external_array::<CallerArray>(2, || {
            panic!("factory unwound before publication")
        });
    }));
    assert!(unwound.is_err());
    assert_eq!(shared.snapshot().pending_backing_bytes, 0);
    assert_eq!(shared.snapshot().reserved_live_bytes, 0);
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
}

#[test]
fn cancellation_during_external_factory_refunds_original_grant_before_returning_unknown() {
    let authority = Arc::new(Authority::default());
    let cancelled = Arc::new(AtomicBool::new(false));
    let probe = cancelled.clone();
    let shared = ExecutionBudget::owned_precompiled(
        10_000,
        10_000,
        Some(16),
        Arc::new(move || probe.load(Ordering::SeqCst)),
        authority.clone(),
    );
    let result = shared.track_external_array(2, || {
        let grant = authority.reserve(16)?;
        let values = vec![7usize, 9].into_boxed_slice();
        cancelled.store(true, Ordering::SeqCst);
        Ok(CallerArray {
            values,
            _original_grant: grant,
            _after_backing: None,
        })
    });
    assert!(matches!(result, Err(Error::Budget(BudgetError::Cancelled))));
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    assert_eq!(shared.snapshot().reserved_live_bytes, 0);
    assert_eq!(shared.snapshot().pending_backing_bytes, 0);
    cancelled.store(false, Ordering::SeqCst);
    let retry = shared
        .track_external_array(2, || {
            let grant = authority.reserve(16)?;
            Ok(CallerArray {
                values: vec![7, 9].into_boxed_slice(),
                _original_grant: grant,
                _after_backing: None,
            })
        })
        .unwrap();
    assert_eq!(retry.as_slice(), &[7, 9]);
    drop(retry);
    assert_eq!(authority.live.load(Ordering::SeqCst), 0);
    assert_eq!(shared.snapshot().reserved_live_bytes, 0);
}
