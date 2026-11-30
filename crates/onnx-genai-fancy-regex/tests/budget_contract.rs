use fancy_regex::{
    budget::{BudgetError, ExecutionBudget},
    Error, Regex,
};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc,
};
fn compiled(pattern: &str) -> Regex {
    let authority = budget();
    let _guard = authority.enter();
    Regex::new(pattern).unwrap()
}
fn budget() -> Arc<ExecutionBudget> {
    ExecutionBudget::accounting(
        1_000_000_000_000,
        1024 * 1024 * 1024,
        Arc::new(AtomicBool::new(false)),
    )
}
#[test]
fn rich_matching_preserves_upstream_patterns_under_real_budget() {
    let authority = budget();
    let _guard = authority.enter();
    for (pattern, text, expected) in [
        (r"a(?=b)", "ab", Some("a")),
        (r"a(?!b)", "ac", Some("a")),
        (r"(?<=a)b", "ab", Some("b")),
        (r"(?<!a)b", "cb", Some("b")),
        (r"(é)\1", "éé", Some("éé")),
        (r"(?i)(é)\1", "éÉ", Some("éÉ")),
        (r"^(a)?(?(1)b|c)$", "ab", Some("ab")),
        (r"^(a)?(?(1)b|c)$", "c", Some("c")),
        (r"^a(?>bc|b)c$", "abc", None),
        (r"\b猫\b", "猫", Some("猫")),
        (r"(?<=a+)b", "aaab", Some("b")),
    ] {
        let re = Regex::new(pattern).unwrap();
        assert_eq!(
            re.find(text).unwrap().map(|m| m.as_str()),
            expected,
            "{pattern}"
        );
    }
    let observed = authority.snapshot();
    assert!(observed.vm_steps > 0);
    assert!(observed.delegated_calls > 0);
    assert!(observed.charged_work > observed.vm_steps);
    assert!(observed.admitted_allocation_bytes > 0);
}
#[test]
fn nonbacktracking_regular_search_is_not_a_fake_zero_vm_count() {
    let re = compiled("a+");
    let authority = budget();
    let _guard = authority.enter();
    assert_eq!(re.find("aaab").unwrap().unwrap().as_str(), "aaa");
    let observed = authority.snapshot();
    assert_eq!(
        observed.vm_steps, 0,
        "the ordinary regex-automata search did not dispatch fancy VM instructions"
    );
    assert!(observed.delegated_calls > 0);
    assert!(observed.charged_work > 0);
}
#[test]
fn low_work_refuses_before_external_search_and_retry_uses_same_regex() {
    let re = compiled("a+");
    let authority =
        ExecutionBudget::accounting(0, 64 * 1024 * 1024, Arc::new(AtomicBool::new(false)));
    {
        let _guard = authority.enter();
        assert!(matches!(
            re.find("aaab"),
            Err(Error::Budget(BudgetError::WorkExceeded { .. }))
        ));
    }
    assert_eq!(authority.snapshot().delegated_calls, 0);
    let funded = budget();
    let _guard = funded.enter();
    assert_eq!(re.find("aaab").unwrap().unwrap().as_str(), "aaa");
}
#[test]
fn allocation_refusal_precedes_compile_and_does_not_corrupt_retry() {
    let authority = ExecutionBudget::accounting(1_000_000_000, 0, Arc::new(AtomicBool::new(false)));
    {
        let _guard = authority.enter();
        assert!(matches!(
            Regex::new(r"(a)\1"),
            Err(Error::Budget(BudgetError::AllocationExceeded { .. }))
        ));
    }
    assert_eq!(authority.snapshot().admitted_allocation_bytes, 0);
    let funded = budget();
    let _guard = funded.enter();
    assert!(Regex::new(r"(a)\1").unwrap().is_match("aa").unwrap());
}
#[test]
fn actual_vm_dispatch_polls_owning_generation_probe_without_backtracking() {
    // Lookahead forces the fancy path even on successful input; its VM dispatch
    // cancellation must not depend on a backtrack counter increasing.
    let re = compiled(r"(?=a)a");
    // Target the actual dispatch seam, independently of how many legitimate
    // initial owner/cache admission probes precede the first instruction.
    let target = Arc::new(std::sync::Mutex::new(
        std::sync::Weak::<ExecutionBudget>::new(),
    ));
    let probe = target.clone();
    let authority = ExecutionBudget::accounting_with_probe(
        1_000_000_000,
        64 * 1024 * 1024,
        Arc::new(move || {
            probe
                .lock()
                .unwrap()
                .upgrade()
                .is_some_and(|budget| budget.snapshot().vm_steps >= 2)
        }),
    );
    *target.lock().unwrap() = Arc::downgrade(&authority);
    let _guard = authority.enter();
    assert!(matches!(
        re.find("a"),
        Err(Error::Budget(BudgetError::Cancelled))
    ));
    assert!(authority.snapshot().vm_steps > 0);
}
#[test]
fn delegate_quantum_checks_control_after_external_search() {
    let re = compiled("a+");
    let polls = Arc::new(AtomicUsize::new(0));
    let probe = polls.clone();
    let authority = ExecutionBudget::accounting_with_probe(
        1_000_000_000,
        64 * 1024 * 1024,
        Arc::new(move || probe.fetch_add(1, Ordering::SeqCst) > 0),
    );
    let _guard = authority.enter();
    assert!(matches!(
        re.find("aaa"),
        Err(Error::Budget(BudgetError::Cancelled))
    ));
    assert_eq!(authority.snapshot().delegated_calls, 1);
}
#[test]
fn shared_stage_charges_nested_bindings_and_thread_affinity() {
    let a = budget();
    let b = budget();
    let _outer = a.enter();
    a.charge_work(7).unwrap();
    a.admit_allocation(11).unwrap();
    {
        let _inner = b.enter();
        Regex::new("x").unwrap();
    }
    assert_eq!(a.snapshot().charged_work, 7);
    Regex::new("y").unwrap();
    assert!(a.snapshot().charged_work > 7);
    assert!(b.snapshot().charged_work > 0);
    trait AmbiguousIfSend<A> {
        fn check() {}
    }
    impl<T: ?Sized> AmbiguousIfSend<()> for T {}
    impl<T: ?Sized + Send> AmbiguousIfSend<u8> for T {}
    let _ = <fancy_regex::budget::BudgetGuard as AmbiguousIfSend<_>>::check;
}
#[test]
fn iterator_runtime_error_is_not_an_end_of_matches() {
    let re = compiled(r"(a)\1");
    let authority =
        ExecutionBudget::accounting(0, 64 * 1024 * 1024, Arc::new(AtomicBool::new(false)));
    let _guard = authority.enter();
    assert!(matches!(
        re.find_iter("aaaa").next(),
        Some(Err(Error::Budget(BudgetError::WorkExceeded { .. })))
    ));
}

#[test]
fn externally_compiled_program_cannot_claim_bounded_caches() {
    let re = Regex::new("a+").unwrap();
    let authority = budget();
    let _guard = authority.enter();
    assert!(matches!(
        re.find("aaa"),
        Err(Error::Budget(BudgetError::UnfundedProgram))
    ));
}

#[test]
fn builder_requires_pre_copy_source_admission_and_supports_bounded_retry() {
    let builder = fancy_regex::RegexBuilder::new("a+");
    let authority = budget();
    let _guard = authority.enter();
    assert!(matches!(
        builder.build(),
        Err(Error::Budget(BudgetError::UnfundedSource))
    ));
    let bounded = fancy_regex::RegexBuilder::new_bounded("a+")
        .unwrap()
        .build()
        .unwrap();
    assert_eq!(bounded.find("aa").unwrap().unwrap().as_str(), "aa");
}
#[test]
fn prepared_program_reuses_another_request_with_its_own_authority() {
    let re = compiled(r"(a)\1");
    let first = budget();
    {
        let _guard = first.enter();
        assert!(re.is_match("aa").unwrap());
    }
    let before = first.snapshot().charged_work;
    let second = budget();
    {
        let _guard = second.enter();
        assert!(re.is_match("aa").unwrap());
    }
    assert_eq!(first.snapshot().charged_work, before);
    assert!(second.snapshot().charged_work > 0);
}

#[test]
fn provider_program_cap_is_typed_unknown_with_original_cause_not_invalid_regex() {
    // A pure VM assertion has no delegated representation to cap. Keep that
    // valid control distinct from a regular expression compiled by the provider.
    let pattern = r"a+";
    assert!(upstream_fancy_regex::Regex::new(pattern).is_ok());
    let authority = ExecutionBudget::accounting_with_probe_and_delegate_limit(
        1_000_000_000,
        64 * 1024 * 1024,
        1,
        Arc::new(|| false),
    );
    let _guard = authority.enter();
    let pure_vm = Regex::new(r"(?=a)a").expect("pure VM does not allocate a provider NFA");
    assert!(pure_vm.is_match("a").unwrap());
    let error = Regex::new(pattern)
        .expect_err("one-byte provider representation limit cannot fund a real NFA");
    match error {
        Error::Budget(BudgetError::ProgramSizeExceeded { limit, source }) => {
            assert_eq!(limit, 1);
            assert_eq!(source.size_limit(), Some(1));
        }
        other => panic!(
            "valid original regex must retain a typed implementation capacity refusal, got {:?}",
            other
        ),
    }
}
