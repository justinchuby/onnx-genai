//! Explicitly owned retained search rows and primitive open-address index.
//! Queue traversal uses row indices, so each mutable payload has one owner.
use crate::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorArray, ProcessorExternalAdmission,
};
use anyhow::{Context, ensure};
use fancy_regex::budget::ExecutionBudget;

#[derive(Debug, thiserror::Error)]
#[error(
    "contextual decoder search needs {requested} retained payload/index/shared-operation bytes with a {limit}-byte search limit; reduce the actual token budget or decoder/grammar complexity and retry; no language rejection was established"
)]
pub(crate) struct SearchResourceExceeded {
    requested: usize,
    limit: usize,
}

struct Storage<T> {
    rows: Vec<T>,
    _rows_capacity: ProcessorExternalAdmission,
    hashes: ProcessorArray<u64>,
    buckets: ProcessorArray<usize>,
    capacity: usize,
}
pub(crate) struct OwnedIndexArena<T> {
    storage: Option<Storage<T>>,
    scope: ProcessorAllocationScope,
    retained_payload: usize,
    maximum_retained: usize,
}
pub(crate) trait RetainedRow {
    /// Capacity already owned by the row's unique payload grant.
    fn retained_payload_bytes(&self) -> u64;
}
impl<T: RetainedRow> OwnedIndexArena<T> {
    pub(crate) fn new(scope: &ProcessorAllocationScope, maximum_retained: usize) -> Self {
        Self {
            storage: None,
            scope: scope.clone(),
            retained_payload: 0,
            maximum_retained,
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.storage
            .as_ref()
            .map_or(0, |storage| storage.rows.len())
    }
    pub(crate) fn get(&self, index: usize) -> Option<&T> {
        self.storage.as_ref()?.rows.get(index)
    }
    pub(crate) fn find(
        &self,
        hash: u64,
        mut equal: impl FnMut(&T) -> anyhow::Result<bool>,
        budget: &ExecutionBudget,
    ) -> anyhow::Result<Option<usize>> {
        let Some(storage) = self.storage.as_ref() else {
            return Ok(None);
        };
        let mut slot = (hash as usize) & (storage.buckets.len() - 1);
        for _ in 0..storage.buckets.len() {
            budget.charge_work(1)?;
            let entry = storage.buckets[slot];
            if entry == 0 {
                return Ok(None);
            }
            let row = entry - 1;
            if storage.hashes[row] == hash && equal(&storage.rows[row])? {
                return Ok(Some(row));
            }
            slot = (slot + 1) & (storage.buckets.len() - 1);
        }
        anyhow::bail!(
            "owned search index has no vacant bucket below its half-full bound; report internal index/capacity mismatch"
        )
    }
    fn vacant(buckets: &[usize], hash: u64, budget: &ExecutionBudget) -> anyhow::Result<usize> {
        ensure!(
            buckets.len().is_power_of_two(),
            "owned search bucket count must be a nonzero power of two"
        );
        let mut slot = (hash as usize) & (buckets.len() - 1);
        for _ in 0..buckets.len() {
            budget.charge_work(1)?;
            if buckets[slot] == 0 {
                return Ok(slot);
            }
            slot = (slot + 1) & (buckets.len() - 1);
        }
        anyhow::bail!(
            "owned search index exhausted its explicit bucket capacity; report internal index/capacity mismatch"
        )
    }
    fn prospective_capacity(&self) -> anyhow::Result<usize> {
        let old = self.storage.as_ref().map_or(0, |storage| storage.capacity);
        if self.len() < old {
            return Ok(old);
        }
        old.checked_mul(2)
            .context("owned search row capacity overflows")
            .map(|n| n.max(8))
    }
    fn backing_bytes(capacity: usize) -> anyhow::Result<usize> {
        let row = std::mem::size_of::<T>()
            .checked_add(std::mem::size_of::<u64>())
            .and_then(|n| n.checked_add(2 * std::mem::size_of::<usize>()))
            .context("owned search typed row/index size overflows")?;
        capacity
            .checked_mul(row)
            .context("owned search backing size overflows")
    }
    fn reserve_one(&mut self, budget: &ExecutionBudget) -> anyhow::Result<()> {
        let old_capacity = self.storage.as_ref().map_or(0, |storage| storage.capacity);
        if self.len() < old_capacity {
            return Ok(());
        }
        let target = self.prospective_capacity()?;
        let bytes = target
            .checked_mul(std::mem::size_of::<T>())
            .context("owned search row backing overflows")?;
        let admission = self
            .scope
            .reserve_external(u64::try_from(bytes)?, ProcessorAllocationRole::Scratch)?;
        let mut next = Vec::new();
        next.try_reserve_exact(target).context("allocate pre-admitted owned search row backing; free Host/process headroom or reduce search work")?;
        ensure!(
            std::mem::size_of::<T>() == 0 || next.capacity() == target,
            "owned search Vec returned capacity{} instead of admitted{}; report allocator/source mismatch",
            next.capacity(),
            target
        );
        // Actual zero-initialization of both primitive index arrays is work,
        // independent of whether the arena has any retained rows to rehash.
        let index_init = target
            .checked_mul(std::mem::size_of::<u64>())
            .and_then(|n| {
                target
                    .checked_mul(2)?
                    .checked_mul(std::mem::size_of::<usize>())?
                    .checked_add(n)
            })
            .context("owned search initialization work overflows")?;
        budget.charge_work(u64::try_from(index_init)?)?;
        let mut hashes = self
            .scope
            .allocate::<u64>(target, ProcessorAllocationRole::Scratch)?;
        let mut buckets = self.scope.allocate::<usize>(
            target
                .checked_mul(2)
                .context("owned search bucket count overflows")?,
            ProcessorAllocationRole::Scratch,
        )?;
        if let Some(old) = self.storage.as_ref() {
            for row in 0..old.rows.len() {
                let hash = old.hashes[row];
                let vacant = Self::vacant(buckets.as_slice(), hash, budget)?;
                hashes.as_mut_slice()[row] = hash;
                buckets.as_mut_slice()[vacant] = row
                    .checked_add(1)
                    .context("owned search row id overflows")?;
            }
        }
        budget.charge_work(u64::try_from(
            self.len()
                .checked_mul(std::mem::size_of::<T>())
                .context("owned search move work overflows")?,
        )?)?;
        // Admission, allocation, cancellation and rehash checks all precede the
        // private commit. Every moved payload keeps its own backing owner.
        if let Some(mut old) = self.storage.take() {
            next.append(&mut old.rows);
            drop(old);
        }
        self.storage = Some(Storage {
            rows: next,
            _rows_capacity: admission,
            hashes,
            buckets,
            capacity: target,
        });
        Ok(())
    }
    pub(crate) fn push_unique(
        &mut self,
        hash: u64,
        value: T,
        budget: &ExecutionBudget,
    ) -> anyhow::Result<usize> {
        budget.check_cancelled()?;
        // Shared fallback/matcher backing owns its actual capacity inside the
        // same operation budget, once per allocation rather than per Arc alias.
        // Conservatively include all such live operation backing in this cap.
        let shared = usize::try_from(budget.snapshot().reserved_live_bytes)
            .context("shared operation backing exceeds this platform address space")?;
        let payload_bytes = usize::try_from(value.retained_payload_bytes())
            .context("owned search row capacity exceeds this platform address space")?;
        let payload = self
            .retained_payload
            .checked_add(payload_bytes)
            .context("owned search retained payload sum overflows")?;
        let requested = payload
            .checked_add(Self::backing_bytes(self.prospective_capacity()?)?)
            .and_then(|bytes| bytes.checked_add(shared))
            .context("owned search retained payload/index/shared-operation sum overflows")?;
        if requested > self.maximum_retained {
            return Err(SearchResourceExceeded {
                requested,
                limit: self.maximum_retained,
            }
            .into());
        }
        self.reserve_one(budget)?;
        let storage = self
            .storage
            .as_mut()
            .context("owned search storage missing after successful capacity admission")?;
        let vacant = Self::vacant(storage.buckets.as_slice(), hash, budget)?;
        let index = storage.rows.len();
        let stored = index
            .checked_add(1)
            .context("owned search row id overflows")?;
        // No fallible work after inserting the row: index and payload publish
        // together, preserving a reusable arena on every returned error.
        storage.rows.push(value);
        storage.hashes.as_mut_slice()[index] = hash;
        storage.buckets.as_mut_slice()[vacant] = stored;
        self.retained_payload = payload;
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_api::Tier;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct Row {
        bytes: Vec<u8>,
        value: u32,
        _payload: ProcessorExternalAdmission,
    }
    impl RetainedRow for Row {
        fn retained_payload_bytes(&self) -> u64 {
            self._payload.bytes()
        }
    }
    fn row(value: u32, scope: &ProcessorAllocationScope) -> Row {
        let admission = scope
            .reserve_external(64, ProcessorAllocationRole::Scratch)
            .unwrap();
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(64).unwrap();
        assert_eq!(bytes.capacity(), 64);
        bytes.resize(64, value as u8);
        Row {
            bytes,
            value,
            _payload: admission,
        }
    }
    fn work() -> Arc<ExecutionBudget> {
        ExecutionBudget::accounting_with_probe(1_000_000_000, 1_000_000_000, Arc::new(|| false))
    }

    #[test]
    fn real_host_growth_refusal_keeps_rows_and_indices_then_refunds_and_retries() {
        let limit = 1024 * 1024;
        let scope = ProcessorAllocationScope::standalone(limit);
        let budget = work();
        let mut arena = OwnedIndexArena::<Row>::new(&scope, usize::try_from(limit).unwrap());
        for value in 0..8 {
            arena.push_unique(0, row(value, &scope), &budget).unwrap();
        }
        let initial = scope.memory_governor().used(Tier::Host);
        let expected = OwnedIndexArena::<Row>::backing_bytes(8).unwrap() + 8 * 64;
        assert_eq!(initial, u64::try_from(expected).unwrap());
        let blocker = scope
            .reserve_external(limit - initial - 64, ProcessorAllocationRole::Scratch)
            .unwrap();
        let blocked = scope.memory_governor().used(Tier::Host);
        assert!(arena.push_unique(0, row(8, &scope), &budget).is_err());
        assert_eq!(arena.len(), 8);
        assert_eq!(scope.memory_governor().used(Tier::Host), blocked);
        for value in 0..8 {
            let index = arena
                .find(0, |row| Ok(row.value == value), &budget)
                .unwrap()
                .unwrap();
            assert_eq!(arena.get(index).unwrap().bytes, vec![value as u8; 64]);
        }
        drop(blocker);
        arena.push_unique(0, row(8, &scope), &budget).unwrap();
        assert_eq!(arena.len(), 9);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            u64::try_from(OwnedIndexArena::<Row>::backing_bytes(16).unwrap() + 9 * 64).unwrap()
        );
        drop(arena);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }

    #[test]
    fn retained_limit_and_collision_cancellation_are_typed_unknown_and_leave_retryable_index() {
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let budget = work();
        let cap = OwnedIndexArena::<Row>::backing_bytes(8).unwrap() + 3 * 64;
        let mut arena = OwnedIndexArena::<Row>::new(&scope, cap);
        for value in 0..3 {
            arena.push_unique(0, row(value, &scope), &budget).unwrap();
        }
        let before = scope.memory_governor().used(Tier::Host);
        let error = arena.push_unique(0, row(3, &scope), &budget).unwrap_err();
        assert!(
            error.downcast_ref::<SearchResourceExceeded>().is_some(),
            "{error:#}"
        );
        assert!(crate::decoded_text_resource_limit(&error));
        assert_eq!(scope.memory_governor().used(Tier::Host), before);
        assert_eq!(arena.len(), 3);
        let cancel = Arc::new(AtomicBool::new(true));
        let callback = cancel.clone();
        let cancelled = ExecutionBudget::accounting_with_probe_and_delegate_limit(
            1_000_000,
            1_000_000,
            1024,
            Arc::new(move || callback.load(Ordering::SeqCst)),
        );
        let error = arena
            .find(0, |row| Ok(row.value == 2), &cancelled)
            .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<fancy_regex::Error>(),
            Some(fancy_regex::Error::Budget(
                fancy_regex::budget::BudgetError::Cancelled
            ))
        ));
        cancel.store(false, Ordering::SeqCst);
        let index = arena
            .find(0, |row| Ok(row.value == 2), &cancelled)
            .unwrap()
            .unwrap();
        assert_eq!(arena.get(index).unwrap().value, 2);
        assert!(cancelled.snapshot().charged_work >= 3);
        assert_eq!(scope.memory_governor().used(Tier::Host), before);
        drop(arena);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }
    #[test]
    fn shared_operation_backing_counts_once_and_last_owner_release_enables_growth_retry() {
        struct Shared {
            bytes: Vec<u8>,
            _owner: fancy_regex::budget::BackingReservation,
        }
        struct SharedRow {
            value: u32,
            shared: Arc<Shared>,
            _payload: ProcessorExternalAdmission,
        }
        impl RetainedRow for SharedRow {
            fn retained_payload_bytes(&self) -> u64 {
                self._payload.bytes()
            }
        }
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let budget = ExecutionBudget::owned(
            1_000_000_000,
            1_000_000_000,
            1024,
            Arc::new(|| false),
            crate::regex_memory::authority(&scope),
        );
        let shared = |byte| {
            let owner = budget.reserve_backing(64).unwrap();
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(64).unwrap();
            assert_eq!(bytes.capacity(), 64);
            bytes.resize(64, byte);
            Arc::new(Shared {
                bytes,
                _owner: owner,
            })
        };
        let payload = shared(b'a');
        let blocker = shared(b'b');
        assert_eq!(budget.snapshot().reserved_live_bytes, 128);
        let cap = OwnedIndexArena::<SharedRow>::backing_bytes(16).unwrap() + 64;
        let mut arena = OwnedIndexArena::<SharedRow>::new(&scope, cap);
        let row = |value| SharedRow {
            value,
            shared: payload.clone(),
            _payload: scope
                .reserve_external(0, ProcessorAllocationRole::Scratch)
                .unwrap(),
        };
        for value in 0..8 {
            arena.push_unique(0, row(value), &budget).unwrap();
        }
        let before = scope.memory_governor().used(Tier::Host);
        let error = arena.push_unique(0, row(8), &budget).unwrap_err();
        assert!(
            error.downcast_ref::<SearchResourceExceeded>().is_some(),
            "{error:#}"
        );
        assert_eq!(arena.len(), 8);
        assert_eq!(scope.memory_governor().used(Tier::Host), before);
        assert_eq!(
            budget.snapshot().reserved_live_bytes,
            128,
            "nine references must not manufacture nine physical payload owners"
        );
        drop(blocker);
        assert_eq!(budget.snapshot().reserved_live_bytes, 64);
        arena.push_unique(0, row(8), &budget).unwrap();
        let index = arena
            .find(0, |row| Ok(row.value == 8), &budget)
            .unwrap()
            .unwrap();
        assert_eq!(arena.get(index).unwrap().shared.bytes, [b'a'; 64]);
        drop(payload);
        assert_eq!(
            budget.snapshot().reserved_live_bytes,
            64,
            "rows must keep the original shared payload alive"
        );
        drop(arena);
        assert_eq!(budget.snapshot().reserved_live_bytes, 0);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
    }
}
