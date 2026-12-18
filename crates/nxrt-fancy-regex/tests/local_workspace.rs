//! Local scratch capacity is independent of provider/governor grants.
use fancy_regex::{
    budget::{BudgetError, ExecutionBudget},
    Error, Regex,
};
use std::sync::Arc;

#[test]
fn precompiled_prefix_workspace_refusal_is_typed_and_same_program_larger_retry_preserves_language()
{
    let program = Regex::new_reusable(r"(ab)\1(?=終)").unwrap();
    let tiny = ExecutionBudget::precompiled(100_000_000, 1, Arc::new(|| false));
    {
        let _binding = tiny.enter();
        assert!(matches!(
            program.find_prefix(b"abab", 0, false),
            Err(Error::Budget(BudgetError::LiveCapacityExceeded { .. }))
        ));
    }
    let larger = ExecutionBudget::precompiled(100_000_000, 16 * 1024 * 1024, Arc::new(|| false));
    let _binding = larger.enter();
    let pending = program.find_prefix(b"abab", 0, false).unwrap();
    assert_eq!(pending.matched, None);
    assert_eq!(pending.pending_start, Some(0));
    let complete = program.find_prefix("abab終".as_bytes(), 0, true).unwrap();
    assert_eq!(complete.matched, Some(0..4));
    let invalid = program.find_prefix(b"abac", 0, true).unwrap();
    assert_eq!(invalid.matched, None);
}
