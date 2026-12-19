//! Zero-copy multi-slot state containers and `O(1)` swap primitives for
//! host/plugin/Metal interleaved continuous batching on [`NativeDecodeSession`].

use super::NativeDecodeSession;
use super::past_state::NativePastMap;

/// Owned physical state for one concurrent slot in a
/// `NativeSlotBatchedDecodeSession` (KV cache + GDN recurrent + Conv + PLE +
/// QSA compressed records/carries).
///
/// Switching the active slot on [`NativeDecodeSession`] is an `O(1)` pointer
/// swap (`std::mem::swap`), preserving Metal UMA shared buffers with zero
/// tensor copies or buffer re-imports.
pub(crate) struct NativeSlotState {
    past: NativePastMap,
    // Acquired on first execution, after the empty admission snapshot.
    cpu_kv: Option<super::DecodeCpuKvState>,
    current_len: usize,
    kv_dirty_rows: usize,
    active: bool,
}

impl NativeSlotState {
    pub(crate) fn empty() -> Self {
        Self {
            past: NativePastMap::empty(),
            cpu_kv: None,
            current_len: 0,
            kv_dirty_rows: usize::MAX,
            active: false,
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    pub(crate) fn current_len(&self) -> usize {
        self.current_len
    }

    pub(crate) fn assign(&mut self) {
        self.cpu_kv = None;
        self.past = NativePastMap::empty();
        self.current_len = 0;
        self.kv_dirty_rows = usize::MAX;
        self.active = true;
    }

    pub(crate) fn deactivate(&mut self) {
        self.cpu_kv = None;
        self.past = NativePastMap::empty();
        self.current_len = 0;
        self.kv_dirty_rows = usize::MAX;
        self.active = false;
    }
}

impl NativeDecodeSession {
    /// Maximum concurrent sequences supported via multi-slot interleaved
    /// continuous batching on non-CUDA (CPU / Drift Metal / hybrid GDN+QSA)
    /// decoders. Returns `1` unless the caller explicitly requested
    /// `native_decode_batch >= 2` (e.g., via `--max-batch N`) and the executor
    /// holds no mutable graph-kernel node state that slots would alias.
    pub(crate) fn slot_continuous_batch_limit(&self) -> usize {
        if self.requested_slot_batch >= 2
            && self.cuda.is_none()
            && self.supports_past_snapshots()
            && self.conditioning_identity.is_none()
        {
            self.requested_slot_batch
        } else {
            1
        }
    }

    /// Maximum context length enforced for multi-slot continuous batching.
    pub(crate) fn slot_batch_max_len(&self) -> usize {
        self.fixed_attention_context.unwrap_or(1_048_576)
    }

    /// Execute `f` with `slot`'s `NativePastMap` and cursor swapped into `self`
    /// in `O(1)`, unconditionally swapping the updated state back into `slot`
    /// via an unwind-safe guard even if `f` returns an error or panics.
    pub(crate) fn with_slot_state<T>(
        &mut self,
        slot: &mut NativeSlotState,
        f: impl FnOnce(&mut Self) -> anyhow::Result<T>,
    ) -> anyhow::Result<T> {
        struct SlotSwapGuard<'a> {
            session: &'a mut NativeDecodeSession,
            slot: &'a mut NativeSlotState,
        }
        impl Drop for SlotSwapGuard<'_> {
            fn drop(&mut self) {
                self.session.release_step_transient_buffers();
                std::mem::swap(&mut self.session.cpu_kv, &mut self.slot.cpu_kv);
                std::mem::swap(&mut self.session.past, &mut self.slot.past);
                std::mem::swap(&mut self.session.current_len, &mut self.slot.current_len);
                std::mem::swap(
                    &mut self.session.kv_dirty_rows,
                    &mut self.slot.kv_dirty_rows,
                );
                self.session.last_conditioning = None;
                if std::thread::panicking() {
                    // An unwinding forward may have left the swapped-in past
                    // map partially moved or torn; invalidate the affected slot
                    // and reset the shared decoder so neither holds a broken
                    // boundary if the caller catches the unwind.
                    self.slot.deactivate();
                    let _ = self.session.reset();
                }
            }
        }

        self.release_step_transient_buffers();
        if let Some(template) = &self.cpu_kv
            && slot.cpu_kv.is_none()
        {
            anyhow::ensure!(
                slot.current_len == 0,
                "missing CPU KV for a nonempty row; discard this batch and restart the affected request"
            );
            slot.cpu_kv = Some(template.empty_slot(&self.session)?);
        }
        std::mem::swap(&mut self.cpu_kv, &mut slot.cpu_kv);
        std::mem::swap(&mut self.past, &mut slot.past);
        std::mem::swap(&mut self.current_len, &mut slot.current_len);
        std::mem::swap(&mut self.kv_dirty_rows, &mut slot.kv_dirty_rows);
        self.last_conditioning = None;
        let guard = SlotSwapGuard {
            session: self,
            slot,
        };
        f(guard.session)
    }

    /// Clone a slot's state for atomic row-turn rollback (`snapshot_row`).
    pub(crate) fn clone_slot_state(
        &self,
        slot: &NativeSlotState,
    ) -> anyhow::Result<NativeSlotState> {
        // BatchedDecodeSession snapshots at admission, before any forward.
        // Never silently lose a live in-place cache if that contract changes.
        anyhow::ensure!(
            slot.cpu_kv.is_none(),
            "CPU KV row already materialized; capture its admission baseline before the first forward"
        );
        slot.past.require_host_completion()?;
        let past = slot
            .past
            .clone_admitted(self.semantic_payload_scope.as_ref())?;
        Ok(NativeSlotState {
            past,
            cpu_kv: None,
            current_len: slot.current_len,
            kv_dirty_rows: slot.kv_dirty_rows,
            active: slot.active,
        })
    }
}
