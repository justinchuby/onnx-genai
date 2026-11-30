//! Independent upstream parity for the fixed byte-window Unicode backref seam.
//! Programs are constructed before runtime measurement; compiler peak is open.
use fancy_regex::{
    budget::{AllocationAuthority, AllocationLease, BudgetError, ExecutionBudget},
    Regex,
};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex, Weak,
};
struct Authority {
    limit: u64,
    live: Arc<AtomicU64>,
    peak: AtomicU64,
}
struct Lease {
    bytes: u64,
    live: Arc<AtomicU64>,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.live.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}
impl AllocationLease for Lease {
    fn shrink_to(&mut self, bytes: u64) {
        let bytes = bytes.min(self.bytes);
        self.live.fetch_sub(self.bytes - bytes, Ordering::SeqCst);
        self.bytes = bytes;
    }
}
impl AllocationAuthority for Authority {
    fn reserve(&self, bytes: u64) -> fancy_regex::Result<Box<dyn AllocationLease>> {
        let mut observed = self.live.load(Ordering::SeqCst);
        let previous = loop {
            let next = observed
                .checked_add(bytes)
                .filter(|next| *next <= self.limit)
                .ok_or_else(|| {
                    fancy_regex::Error::Budget(BudgetError::AdmissionRejected(Arc::new(
                        std::io::Error::other(
                            "Unicode backref caller capacity exhausted before allocation",
                        ),
                    )))
                })?;
            match self
                .live
                .compare_exchange(observed, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(previous) => break previous,
                Err(current) => observed = current,
            }
        };
        self.peak.fetch_max(previous + bytes, Ordering::SeqCst);
        Ok(Box::new(Lease {
            bytes,
            live: self.live.clone(),
        }))
    }
}
fn authority(limit: u64) -> Arc<Authority> {
    Arc::new(Authority {
        limit,
        live: Arc::new(AtomicU64::new(0)),
        peak: AtomicU64::new(0),
    })
}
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
fn runtime(
    authority: Arc<Authority>,
    probe: Arc<dyn Fn() -> bool + Send + Sync>,
) -> Arc<ExecutionBudget> {
    // This one-byte ceiling applies to any attempted NEW provider compile,
    // never to the already existing immutable program or its actual caches.
    ExecutionBudget::owned(1_000_000_000, 64 * 1024 * 1024, 1, probe, authority)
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
        let owner = authority(8 * 1024 * 1024);
        let budget = runtime(owner.clone(), Arc::new(|| false));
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
            assert_eq!(
                owner.live.load(Ordering::SeqCst),
                0,
                "capture/search scratch escaped operation"
            );
        }
        assert!(owner.peak.load(Ordering::SeqCst) > 0);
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
    let refused = authority(0);
    let first = runtime(refused.clone(), Arc::new(|| false));
    {
        let _binding = first.enter();
        assert!(actual.is_match("ééÉÉ").is_err());
    }
    assert_eq!(refused.live.load(Ordering::SeqCst), 0);
    let enabled = Arc::new(AtomicBool::new(true));
    let active = Arc::new(Mutex::new(Weak::<ExecutionBudget>::new()));
    let hook = active.clone();
    let flag = enabled.clone();
    let owner = authority(8 * 1024 * 1024);
    let budget = runtime(
        owner.clone(),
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
    assert!(observed.unicode_casefold_searches>0 && observed.unicode_casefold_comparisons>20,"cancellation must occur after real KMP work with its arrays allocated, not before the VM reached this seam");
    assert_eq!(owner.live.load(Ordering::SeqCst), 0);
    enabled.store(false, Ordering::SeqCst);
    {
        let _binding = budget.enter();
        assert!(actual.is_match(&text).unwrap());
    }
    assert_eq!(owner.live.load(Ordering::SeqCst), 0);
    assert!(owner.peak.load(Ordering::SeqCst) > 0);
}
