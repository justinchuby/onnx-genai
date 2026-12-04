//! Local operation lifetime, cancellation and retry semantics.
use fancy_regex::{
    budget::{BudgetError, ExecutionBudget},
    Error, Regex,
};
use std::sync::Arc;
fn budget() -> Arc<ExecutionBudget> {
    ExecutionBudget::precompiled(1_000_000_000, 64 * 1024 * 1024, Arc::new(|| false))
}
#[test]
fn returned_captures_remain_readable_after_operation_binding_drops() {
    for pattern in [r"(é+)", r"(é+)\1"] {
        let re = Regex::new_reusable(pattern).unwrap();
        let captures = {
            let b = budget();
            let _binding = b.enter();
            re.captures("éé").unwrap().unwrap()
        };
        assert_eq!(captures.get(0).unwrap().as_str(), "éé");
        assert_eq!(
            captures.get(1).unwrap().as_str(),
            if pattern.ends_with(r"\1") {
                "é"
            } else {
                "éé"
            }
        );
    }
}
#[test]
fn repeated_parallel_operations_preserve_shared_program_results() {
    let re = Arc::new(Regex::new_reusable(r"(a+)\1").unwrap());
    let workers = (0..4)
        .map(|_| {
            let re = re.clone();
            std::thread::spawn(move || {
                let b = budget();
                let _binding = b.enter();
                for _ in 0..32 {
                    assert!(re.is_match("aaaa").unwrap());
                }
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().unwrap();
    }
}
#[test]
fn iterator_keeps_construction_control_instead_of_late_cancelled_context() {
    let re = Regex::new_reusable(r"(a+)\1").unwrap();
    let a = budget();
    let mut iterator = {
        let _binding = a.enter();
        re.find_iter("aaaa aaaa")
    };
    let b = ExecutionBudget::precompiled(0, 0, Arc::new(|| true));
    let _binding = b.enter();
    assert_eq!(iterator.next().unwrap().unwrap().as_str(), "aaaa");
    assert_eq!(iterator.next().unwrap().unwrap().as_str(), "aaaa");
    assert!(iterator.next().is_none());
}
#[test]
fn local_refusal_and_cancellation_allow_same_program_healthy_retry() {
    let re = Regex::new_reusable(r"(a+)\1").unwrap();
    for (work, bytes, cancelled) in [
        (0, 1024 * 1024, false),
        (1_000_000, 0, false),
        (1_000_000, 1024 * 1024, true),
    ] {
        let limited = ExecutionBudget::precompiled(work, bytes, Arc::new(move || cancelled));
        let _binding = limited.enter();
        assert!(matches!(
            re.find("aaaa"),
            Err(Error::Budget(
                BudgetError::WorkExceeded { .. }
                    | BudgetError::LiveCapacityExceeded { .. }
                    | BudgetError::Cancelled
            ))
        ));
    }
    let healthy = budget();
    let _binding = healthy.enter();
    assert_eq!(re.find("aaaa").unwrap().unwrap().as_str(), "aaaa");
}
#[test]
fn prepared_only_execution_reuses_loaded_program_and_refuses_runtime_compilation() {
    let loaded = Regex::new_reusable(r"(?i:(é+)\1)").unwrap();
    let builder = fancy_regex::RegexBuilder::new("a");
    let owner = budget();
    let _binding = owner.enter();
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
    assert_eq!(
        loaded
            .captures("ééÉÉ")
            .unwrap()
            .unwrap()
            .get(0)
            .unwrap()
            .as_str(),
        "ééÉÉ"
    );
}
