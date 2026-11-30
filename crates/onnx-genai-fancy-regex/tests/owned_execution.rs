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
