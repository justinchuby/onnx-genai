//! Immutable model-load allocation authority. Static compilation/transient
//! collector peaks and RSS are not bounded by this retained-layout profile.
use crate::{budget, Error, Regex, Result};
use std::convert::TryFrom;
use std::{collections::BTreeMap, sync::Arc};
#[derive(Clone, Copy, Debug)]
struct Allocation {
    identity: usize,
    bytes: usize,
}
/// Requested allocations retained by this actual prepared Regex, including
/// its Arc control/layout and the profile table itself. Addresses are opaque
/// identities; callers must never dereference them or infer allocator RSS.
#[derive(Debug)]
pub struct ImmutableProgramProfile {
    allocations: Vec<Allocation>,
    requested_bytes: u64,
}
impl ImmutableProgramProfile {
    /// Sum actual requested layouts retained by this program, including this profile backing.
    pub fn requested_bytes(&self) -> u64 {
        self.requested_bytes
    }
    /// Number of distinct retained allocation identities in this prepared profile.
    pub fn allocation_count(&self) -> usize {
        self.allocations.len()
    }
    /// Iterate opaque allocation identities and their requested layout sizes without dereferencing them.
    pub fn allocations(&self) -> impl ExactSizeIterator<Item = (usize, usize)> + '_ {
        self.allocations
            .iter()
            .map(|entry| (entry.identity, entry.bytes))
    }
    pub(crate) fn prepare(program: &Arc<Regex>) -> Result<Self> {
        let mut unique = BTreeMap::<usize, usize>::new();
        let mut inconsistent = false;
        let mut visit = |address: *const u8, bytes: usize| {
            if bytes == 0 {
                return;
            }
            let address = address as usize;
            if address == 0 {
                inconsistent = true;
                return;
            }
            if let Some(previous) = unique.insert(address, bytes) {
                inconsistent |= previous != bytes;
            }
        };
        regex_automata::util::captures::visit_arc_allocation(program, &mut visit);
        program.visit_program_allocations(&mut visit)?;
        if inconsistent {
            return Err(failure("immutable Regex allocation identities disagree on their requested layout; retain the model unchanged and report this provider/profile invariant failure"));
        }
        let count = unique.len().checked_add(1).ok_or_else(budget::overflow)?;
        let mut allocations = Vec::new();
        allocations.try_reserve_exact(count).map_err(|cause| {
            Error::Budget(budget::BudgetError::AdmissionRejected(Arc::new(
                ProfileAllocationError { cause },
            )))
        })?;
        for (identity, bytes) in unique {
            allocations.push(Allocation { identity, bytes });
        }
        let bytes = allocations
            .capacity()
            .checked_mul(core::mem::size_of::<Allocation>())
            .ok_or_else(budget::overflow)?;
        let identity = allocations.as_ptr() as usize;
        // No later push/growth is permitted: this record counts the exact
        // descriptor backing which stores this record, without a self Arc.
        allocations.push(Allocation { identity, bytes });
        allocations.sort_unstable_by_key(|entry| entry.identity);
        if allocations
            .windows(2)
            .any(|pair| pair[0].identity == pair[1].identity)
        {
            return Err(failure("immutable Regex profile storage unexpectedly aliases a live program allocation; report the provider/profile invariant failure"));
        }
        let requested_bytes = allocations
            .iter()
            .try_fold(0u64, |sum, entry| {
                sum.checked_add(u64::try_from(entry.bytes).ok()?)
            })
            .ok_or_else(budget::overflow)?;
        Ok(Self {
            allocations,
            requested_bytes,
        })
    }
}
fn failure(message: &'static str) -> Error {
    Error::Budget(budget::BudgetError::AdmissionRejected(Arc::new(
        std::io::Error::other(message),
    )))
}
#[derive(Debug)]
struct ProfileAllocationError {
    cause: std::collections::TryReserveError,
}
impl std::fmt::Display for ProfileAllocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "prepare model Regex immutable allocation descriptors: {}; free host memory or reduce the authored program before loading again", self.cause)
    }
}
impl std::error::Error for ProfileAllocationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.cause)
    }
}

/// A conservative exact-semantics stability horizon, derived from the actual
/// compiler AST/flags during reusable model preparation, never by request reparse.
pub(crate) fn continuation_horizon(expr: &crate::Expr) -> Option<usize> {
    forward_bound(expr).and_then(|(consumed, future)| consumed.checked_add(future)?.checked_add(4))
}
fn forward_bound(expr: &crate::Expr) -> Option<(usize, usize)> {
    use crate::{Expr, LookAround};
    match expr {
        Expr::Empty | Expr::Assertion(_) => Some((0, 4)),
        Expr::Any { .. } => Some((4, 0)),
        Expr::Literal { val, casei: false } => Some((val.len(), 0)),
        Expr::Literal { val, .. } => Some((val.chars().count().checked_mul(4)?, 0)),
        Expr::Delegate { inner, casei, .. } => {
            // Fancy's `size` is a minimum, not a maximum: its accepted \Z
            // macro delegates `\n*$` with size=0. A guessed finite horizon
            // would publish a match that a later ordinary token can retract.
            let hir = regex_syntax::ParserBuilder::new()
                .case_insensitive(*casei)
                .build()
                .parse(inner)
                .ok()?;
            Some((hir.properties().maximum_len()?, 4))
        }
        Expr::Group(child) | Expr::AtomicGroup(child) => forward_bound(child),
        Expr::LookAround(child, direction) => {
            let (length, future) = forward_bound(child)?;
            Some((
                0,
                match direction {
                    LookAround::LookAhead | LookAround::LookAheadNeg => {
                        length.checked_add(future)?
                    }
                    _ => future,
                },
            ))
        }
        Expr::Concat(children) => {
            children
                .iter()
                .try_fold((0usize, 0usize), |(length, future), child| {
                    let (n, f) = forward_bound(child)?;
                    Some((length.checked_add(n)?, future.max(f)))
                })
        }
        Expr::Alt(children) => {
            children
                .iter()
                .try_fold((0usize, 0usize), |(length, future), child| {
                    let (n, f) = forward_bound(child)?;
                    Some((length.max(n), future.max(f)))
                })
        }
        Expr::Repeat { child, hi, .. } if *hi != usize::MAX => {
            let (n, f) = forward_bound(child)?;
            Some((n.checked_mul(*hi)?, f))
        }
        _ => None,
    }
}
