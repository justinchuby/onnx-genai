//! Independent registry matcher verifies each published unmatched byte prefix.
use fancy_regex::{Regex, RuntimeError};

fn words(alphabet: &[&str], maximum: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut level = vec![String::new()];
    for _ in 0..maximum {
        let next = level
            .iter()
            .flat_map(|prefix| alphabet.iter().map(move |piece| format!("{prefix}{piece}")))
            .collect::<Vec<_>>();
        all.extend(next.iter().cloned());
        level = next;
    }
    all
}

#[test]
fn model_ast_first_consumption_proves_only_unmatched_prefixes_for_original_future_matches() {
    let alphabet = ["a", "b", "n", "é", "K", "\n"];
    let sources = words(&alphabet, 2);
    let continuations = words(&alphabet, 2);
    for pattern in [
        r"(a+)\1",
        r"(?i:(k+))\1",
        r"(é+)\1",
        r"(?<=n)(a+)\1",
        r"(?!b)(a+)\1",
        r"(a*)\1",
        r"a|(b+)\1",
        r"^(a+)\1",
        r"\b(a+)\1",
        r"(?m:^(a+)\1$)",
        r"(a+)\1\G",
        r"(a+)\1\K",
        r"(?=(a))\1",
    ] {
        let actual = Regex::new_reusable(pattern).unwrap();
        let oracle = upstream_fancy_regex::Regex::new(pattern).unwrap();
        for source in &sources {
            let end = actual.proved_unmatched_prefix(source, 0).unwrap();
            assert!(source.is_char_boundary(end));
            for continuation in &continuations {
                let full = format!("{source}{continuation}");
                if let Some(found) = oracle.find(&full).unwrap() {
                    assert!(
                        found.start() >= end,
                        "pattern={:?} source={:?} future={:?} claimed={} found={:?}",
                        pattern,
                        source,
                        continuation,
                        end,
                        found
                    );
                }
            }
        }
    }
    let actual = Regex::new_reusable(r"(a+)\1").unwrap();
    assert_eq!(actual.proved_unmatched_prefix("noiseaa", 0).unwrap(), 5);
    assert_eq!(actual.proved_unmatched_prefix("noise", 0).unwrap(), 5);
}

#[test]
fn origin_sensitive_and_nullable_trees_never_retarget_the_canonical_search_clock() {
    for pattern in [
        r"\G(a+)\1",
        r"(a+)\1\G",
        r"(a+)\1\K",
        r"(a*)\1",
        r"(?:(a+)\1)?",
    ] {
        let actual = Regex::new_reusable(pattern).unwrap();
        assert_eq!(
            actual.proved_unmatched_prefix("noiseaa", 0).unwrap(),
            0,
            "{pattern}"
        );
    }
    let actual = Regex::new_reusable(r"(a+)\1").unwrap();
    assert!(matches!(
        actual.proved_unmatched_prefix("éa", 1),
        Err(fancy_regex::Error::RuntimeError(
            RuntimeError::InvalidSearchOrigin {
                position: 1,
                text_bytes: 3
            }
        ))
    ));
}

#[test]
fn prefix_work_refusal_and_cancellation_keep_the_original_program_and_source_retryable() {
    use fancy_regex::budget::{BudgetError, ExecutionBudget};
    use std::sync::{atomic::AtomicBool, Arc};
    let actual = Regex::new_reusable(r"(a+)\1").unwrap();
    let source = "noiseénoise";
    let low = ExecutionBudget::accounting(1, 1024, Arc::new(AtomicBool::new(false)));
    {
        let _guard = low.enter();
        assert!(matches!(
            actual.proved_unmatched_prefix(source, 0),
            Err(fancy_regex::Error::Budget(BudgetError::WorkExceeded { .. }))
        ));
    }
    let cancelled = ExecutionBudget::accounting(100, 1024, Arc::new(AtomicBool::new(true)));
    {
        let _guard = cancelled.enter();
        assert!(matches!(
            actual.proved_unmatched_prefix(source, 0),
            Err(fancy_regex::Error::Budget(BudgetError::Cancelled))
        ));
    }
    let funded = ExecutionBudget::accounting(100, 1024, Arc::new(AtomicBool::new(false)));
    {
        let _guard = funded.enter();
        assert_eq!(
            actual.proved_unmatched_prefix(source, 0).unwrap(),
            source.len()
        );
    }
    assert_eq!(
        funded.snapshot().charged_work,
        source.chars().count() as u64
    );
    assert_eq!(funded.snapshot().admitted_allocation_bytes, 0);
}
