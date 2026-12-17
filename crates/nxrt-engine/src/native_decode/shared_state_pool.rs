use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use onnx_runtime_ep_api::{ExternalDeviceAllocation, abi::shared_tensor::PluginSharedTensor};

use crate::ProcessorExternalAdmission;

pub(super) type Pool = Arc<Mutex<Recycler<Allocation>>>;
pub(super) type Buffer = PooledBuffer<Allocation>;
type Allocation = (PluginSharedTensor, ProcessorExternalAdmission);

pub(super) trait PooledBacking {
    fn byte_len(&self) -> usize;
}

impl PooledBacking for Allocation {
    fn byte_len(&self) -> usize {
        self.0.byte_len()
    }
}

/// Lifetime class of a pooled shared output buffer.
///
/// - [`SlotLifetime::PersistentState`]: carried in `self.past` across forwards
///   (e.g., recurrent or fixed-capacity KV state); legitimately remains live
///   while the next forward acquires its output slot.
/// - [`SlotLifetime::CallerOwned`]: returned zero-copy to the caller (e.g.,
///   FP32 `logits` moved into `LogitsBatch`, which chunked prefill may retain
///   across chunks); opportunistically recycled on drop without tripping the
///   pre-forward leak guard.
/// - [`SlotLifetime::StepTransient`]: session-internal per-step scratch outputs
///   (e.g., `verify_gdn_trajectory.*`) that MUST be dropped via
///   `release_step_transient_buffers()` before the next forward enters
///   `run_with_shared_state`, otherwise the 1-slot-per-port pool suffers a
///   silent multi-hundred-MiB UMA reallocation and page-fault stall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SlotLifetime {
    PersistentState,
    CallerOwned,
    StepTransient,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct PoolStats {
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) size_mismatches: u64,
    pub(super) stale_transient_leaks: u64,
}

pub(super) struct Recycler<A: PooledBacking> {
    spare: HashMap<usize, PooledBuffer<A>>,
    /// Active `StepTransient` leases keyed by output port slot: `(port_name, count)`.
    transient_leases: HashMap<usize, (String, usize)>,
    stats: PoolStats,
}

impl<A: PooledBacking> Default for Recycler<A> {
    fn default() -> Self {
        Self {
            spare: HashMap::new(),
            transient_leases: HashMap::new(),
            stats: PoolStats::default(),
        }
    }
}

/// Verify that no [`SlotLifetime::StepTransient`] buffer from an earlier forward
/// is still retained when a new forward enters `run_with_shared_state`.
///
/// In tests and debug builds this fails loudly with the exact retained port
/// names; in release builds it records telemetry and logs an actionable warning
/// without panicking.
pub(super) fn verify_transient_buffers_released<A: PooledBacking>(
    pool: Option<&Arc<Mutex<Recycler<A>>>>,
) -> anyhow::Result<()> {
    let Some(pool) = pool else {
        return Ok(());
    };
    let leaked: Vec<(usize, String, usize)> = {
        let Ok(mut state) = pool.lock() else {
            return Ok(());
        };
        let active: Vec<_> = state
            .transient_leases
            .iter()
            .filter(|(_, (_, count))| *count > 0)
            .map(|(&slot, (name, count))| (slot, name.clone(), *count))
            .collect();
        if !active.is_empty() {
            state.stats.stale_transient_leaks = state.stats.stale_transient_leaks.saturating_add(1);
        }
        active
    };
    if leaked.is_empty() {
        return Ok(());
    }
    let detail = leaked
        .iter()
        .map(|(slot, name, count)| format!("slot {slot} '{name}' (leases={count})"))
        .collect::<Vec<_>>()
        .join(", ");
    let message = format!(
        "shared_state_pool entered run_with_shared_state with retained StepTransient buffer(s): {detail}; release all per-step pooled tensors in NativeDecodeSession::release_step_transient_buffers() before acquiring output buffers to avoid UMA pool-miss reallocations and Metal page-fault stalls"
    );
    #[cfg(any(test, debug_assertions))]
    {
        anyhow::bail!("{message}");
    }
    #[cfg(not(any(test, debug_assertions)))]
    {
        tracing::warn!("{message}");
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn stats<A: PooledBacking>(pool: &Arc<Mutex<Recycler<A>>>) -> PoolStats {
    pool.lock().map(|guard| guard.stats).unwrap_or_default()
}

type RecycleHandle<A> = (Weak<Mutex<Recycler<A>>>, usize, SlotLifetime);

/// A tensor's guard returns its allocation only when the last view drops.
/// Neither reset nor a surviving state snapshot keeps the pool alive.
pub(super) struct PooledBuffer<A: PooledBacking> {
    allocation: Option<A>,
    recycle: Option<RecycleHandle<A>>,
}

impl<A: PooledBacking> PooledBuffer<A> {
    pub(super) fn acquire(
        pool: Option<&Arc<Mutex<Recycler<A>>>>,
        slot: usize,
        port_name: &str,
        lifetime: SlotLifetime,
        bytes: usize,
        allocate: impl FnOnce() -> anyhow::Result<A>,
    ) -> anyhow::Result<Self> {
        let reusable = pool.and_then(|pool| {
            let mut guard = pool.lock().ok()?;
            let candidate = guard.spare.remove(&slot);
            if let Some(mut buffer) = candidate {
                if buffer.backing().byte_len() == bytes {
                    guard.stats.hits = guard.stats.hits.saturating_add(1);
                    if lifetime == SlotLifetime::StepTransient {
                        let entry = guard
                            .transient_leases
                            .entry(slot)
                            .or_insert_with(|| (port_name.to_owned(), 0));
                        entry.1 = entry.1.saturating_add(1);
                    }
                    buffer.recycle = Some((Arc::downgrade(pool), slot, lifetime));
                    return Some(buffer);
                }
                guard.stats.size_mismatches = guard.stats.size_mismatches.saturating_add(1);
                buffer.recycle = None;
            }
            guard.stats.misses = guard.stats.misses.saturating_add(1);
            None
        });
        if let Some(buffer) = reusable {
            return Ok(buffer);
        }
        let allocation = allocate()?;
        if let Some(pool) = pool
            && lifetime == SlotLifetime::StepTransient
            && let Ok(mut guard) = pool.lock()
        {
            let entry = guard
                .transient_leases
                .entry(slot)
                .or_insert_with(|| (port_name.to_owned(), 0));
            entry.1 = entry.1.saturating_add(1);
        }
        Ok(Self {
            allocation: Some(allocation),
            recycle: pool.map(|pool| (Arc::downgrade(pool), slot, lifetime)),
        })
    }

    fn backing(&self) -> &A {
        self.allocation.as_ref().expect("buffer owns allocation")
    }
}

impl Buffer {
    fn tensor(&self) -> &PluginSharedTensor {
        &self.backing().0
    }
}

// SAFETY: Buffer exclusively owns the same live allocation while bound;
// its Drop is the only path that returns the allocation to the pool.
unsafe impl ExternalDeviceAllocation for Buffer {
    fn address(&self) -> std::ptr::NonNull<std::ffi::c_void> {
        self.tensor().address()
    }

    fn byte_len(&self) -> usize {
        self.tensor().byte_len()
    }
}

impl<A: PooledBacking> Drop for PooledBuffer<A> {
    fn drop(&mut self) {
        let Some((pool, slot, lifetime)) = self.recycle.take() else {
            return;
        };
        let Some(pool) = pool.upgrade() else {
            return;
        };
        let Ok(mut state) = pool.lock() else {
            return;
        };
        if lifetime == SlotLifetime::StepTransient
            && let Some((_, count)) = state.transient_leases.get_mut(&slot)
        {
            *count = count.saturating_sub(1);
            if *count == 0 {
                state.transient_leases.remove(&slot);
            }
        }
        if let std::collections::hash_map::Entry::Vacant(entry) = state.spare.entry(slot) {
            // Parked buffers store `recycle: None` so clearing or dropping
            // `spare` while holding the mutex can never re-enter `Drop`.
            entry.insert(Self {
                allocation: self.allocation.take(),
                recycle: None,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestBacking {
        id: usize,
        bytes: usize,
    }

    impl PooledBacking for TestBacking {
        fn byte_len(&self) -> usize {
            self.bytes
        }
    }

    #[test]
    fn transient_acquire_drop_and_reuse_enforces_pre_forward_release() {
        let pool: Arc<Mutex<Recycler<TestBacking>>> = Arc::new(Mutex::new(Recycler::default()));
        let next_id = AtomicUsize::new(1);
        let alloc = |bytes| {
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            Ok(TestBacking { id, bytes })
        };

        let first = PooledBuffer::acquire(
            Some(&pool),
            7,
            "verify_gdn_trajectory.0",
            SlotLifetime::StepTransient,
            1024,
            || alloc(1024),
        )
        .unwrap();
        let first_id = first.backing().id;
        assert_eq!(stats(&pool).misses, 1);
        assert_eq!(stats(&pool).hits, 0);

        // Holding the StepTransient buffer across the next forward must fail loudly.
        let err = verify_transient_buffers_released(Some(&pool))
            .expect_err("retained StepTransient buffer must fail pre-forward guard");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("verify_gdn_trajectory.0")
                && msg.contains("release_step_transient_buffers"),
            "diagnostic should name leaked port and fix: {msg}"
        );
        assert_eq!(stats(&pool).stale_transient_leaks, 1);

        // Dropping the buffer releases its lease and parks it in `spare`.
        drop(first);
        verify_transient_buffers_released(Some(&pool))
            .expect("dropping StepTransient buffer must clear its lease");

        // Re-acquiring the same slot & size hits the pool and reuses the exact allocation.
        let second = PooledBuffer::acquire(
            Some(&pool),
            7,
            "verify_gdn_trajectory.0",
            SlotLifetime::StepTransient,
            1024,
            || alloc(1024),
        )
        .unwrap();
        assert_eq!(second.backing().id, first_id, "must reuse pooled backing");
        assert_eq!(stats(&pool).hits, 1);
        assert_eq!(stats(&pool).misses, 1);
        assert_eq!(next_id.load(Ordering::Relaxed), 2);
        drop(second);
        verify_transient_buffers_released(Some(&pool)).unwrap();
    }

    #[test]
    fn persistent_and_caller_owned_buffers_may_outlive_forward_and_still_recycle() {
        let pool: Arc<Mutex<Recycler<TestBacking>>> = Arc::new(Mutex::new(Recycler::default()));
        let next_id = AtomicUsize::new(1);
        let alloc = |bytes| {
            let id = next_id.fetch_add(1, Ordering::Relaxed);
            Ok(TestBacking { id, bytes })
        };

        let past = PooledBuffer::acquire(
            Some(&pool),
            1,
            "present.0.gdn_recurrent",
            SlotLifetime::PersistentState,
            4096,
            || alloc(4096),
        )
        .unwrap();
        let logits_chunk_0 = PooledBuffer::acquire(
            Some(&pool),
            2,
            "logits",
            SlotLifetime::CallerOwned,
            512,
            || alloc(512),
        )
        .unwrap();
        let logits_id_0 = logits_chunk_0.backing().id;

        // Holding PersistentState (in self.past) and CallerOwned (chunked prefill
        // LogitsBatch) across a second forward must NOT trigger the transient guard.
        verify_transient_buffers_released(Some(&pool))
            .expect("PersistentState and CallerOwned leases must not trip transient guard");
        assert_eq!(stats(&pool).stale_transient_leaks, 0);

        // While chunk 0's logits are still held, chunk 1 allocates a fresh buffer cleanly.
        let logits_chunk_1 = PooledBuffer::acquire(
            Some(&pool),
            2,
            "logits",
            SlotLifetime::CallerOwned,
            512,
            || alloc(512),
        )
        .unwrap();
        assert_ne!(logits_chunk_1.backing().id, logits_id_0);

        // Dropping chunk 0 returns it to `spare`; chunk 2 then reuses it as a hit.
        drop(logits_chunk_0);
        drop(logits_chunk_1);
        let logits_chunk_2 = PooledBuffer::acquire(
            Some(&pool),
            2,
            "logits",
            SlotLifetime::CallerOwned,
            512,
            || alloc(512),
        )
        .unwrap();
        assert_eq!(logits_chunk_2.backing().id, logits_id_0);
        assert_eq!(stats(&pool).hits, 1);
        drop(logits_chunk_2);
        drop(past);
    }
}
