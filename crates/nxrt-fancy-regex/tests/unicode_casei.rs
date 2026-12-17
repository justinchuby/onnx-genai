//! Independent upstream parity for the fixed byte-window Unicode backref seam.
//! Programs are constructed before runtime measurement; compiler peak is open.
use fancy_regex::{
    budget::{BudgetError, ExecutionBudget},
    Regex,
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, Weak,
};
fn compile(pattern: &str) -> Regex {
    let compiler = ExecutionBudget::accounting_with_probe_and_delegate_limit(
        1_000_000_000,
        64 * 1024 * 1024,
        1024 * 1024,
        Arc::new(|| false),
    );
    let _binding = compiler.enter();
    Regex::new(pattern).unwrap()
}
fn runtime(workspace: u64, probe: Arc<dyn Fn() -> bool + Send + Sync>) -> Arc<ExecutionBudget> {
    ExecutionBudget::precompiled(1_000_000_000, workspace, probe)
}
#[test]
fn every_capture_matches_original_unicode_windows_without_a_runtime_provider_compile() {
    let alphabet = [
        'é', 'É', 'K', 'K', 'k', 'ſ', 'S', 's', 'Σ', 'σ', 'ς', 'ß', 'ẞ', 'a', '\n',
    ];
    let mut texts = vec![String::new()];
    for len in 1..=3 {
        for mut value in 0..alphabet.len().pow(len) {
            let mut text = String::new();
            for _ in 0..len {
                text.push(alphabet[value % alphabet.len()]);
                value /= alphabet.len();
            }
            texts.push(text);
        }
    }
    texts.extend(["Kké".into(), "ééÉÉ".into(), "ΣσςΣ".into(), "ſsSſ".into()]);
    for pattern in [
        r"(?i:(é+)\1)",
        r"(?i:(K)\1)",
        r"(?i:(ſ)\1)",
        r"(?i:(ß)\1)",
        r"(?i:(Σ+)\1)",
        r"(?i:(.)\1)",
    ] {
        let actual = compile(pattern);
        let original = upstream_fancy_regex::Regex::new(pattern).unwrap();
        let owner = 8 * 1024 * 1024;
        let budget = runtime(owner, Arc::new(|| false));
        let _binding = budget.enter();
        for text in &texts {
            let expected = original.captures(text).unwrap().map(|captures| {
                captures
                    .iter()
                    .map(|span| span.map(|span| (span.start(), span.end())))
                    .collect::<Vec<_>>()
            });
            let found = actual.captures(text).unwrap().map(|captures| {
                captures
                    .iter()
                    .map(|span| span.map(|span| (span.start(), span.end())))
                    .collect::<Vec<_>>()
            });
            assert_eq!(found, expected, "pattern={pattern:?} text={text:?}");
        }
    }
    let original = upstream_fancy_regex::Regex::new(r"(?i:(K)\1)").unwrap();
    assert!(
        original.is_match("Kké").unwrap(),
        "preserve upstream's unanchored search inside a fixed byte-width nonASCII window"
    );
    assert!(
        !original.is_match("KK").unwrap(),
        "a folded scalar must not silently change the original byte-width clock"
    );
}
#[test]
fn unicode_backref_quota_and_mid_work_cancellation_refund_then_retry_same_program() {
    let pattern = r"(?i:(é+)\1)";
    let actual = compile(pattern);
    let refused = 0;
    let first = runtime(refused, Arc::new(|| false));
    {
        let _binding = first.enter();
        assert!(actual.is_match("ééÉÉ").is_err());
    }

    let enabled = Arc::new(AtomicBool::new(true));
    let active = Arc::new(Mutex::new(Weak::<ExecutionBudget>::new()));
    let hook = active.clone();
    let flag = enabled.clone();
    let owner = 8 * 1024 * 1024;
    let budget = runtime(
        owner,
        Arc::new(move || {
            if !flag.load(Ordering::SeqCst) {
                return false;
            }
            hook.lock()
                .unwrap()
                .upgrade()
                .is_some_and(|budget| budget.snapshot().unicode_casefold_comparisons > 20)
        }),
    );
    *active.lock().unwrap() = Arc::downgrade(&budget);

    let text = format!("{}{}", "é".repeat(1024), "É".repeat(1024));
    assert!(upstream_fancy_regex::Regex::new(pattern)
        .unwrap()
        .is_match(&text)
        .unwrap());
    {
        let _binding = budget.enter();
        let error = actual.is_match(&text).unwrap_err();
        assert!(
            matches!(error, fancy_regex::Error::Budget(BudgetError::Cancelled)),
            "{:?}",
            error
        );
    }
    let observed = budget.snapshot();
    assert!(
        observed.unicode_casefold_searches > 0 && observed.unicode_casefold_comparisons > 20,
        "cancellation must occur after real KMP work with its arrays allocated, not before the VM reached this seam"
    );

    enabled.store(false, Ordering::SeqCst);
    {
        let _binding = budget.enter();
        assert!(actual.is_match(&text).unwrap());
    }
}
