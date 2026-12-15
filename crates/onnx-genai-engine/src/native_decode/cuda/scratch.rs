//! CUDA fixed-state scratch journal, checkpoint metadata, and CSA layout helpers.

use super::*;

#[cfg(all(test, feature = "native-cuda"))]
thread_local! {
    static CUDA_FIXED_RESTORE_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static CUDA_FIXED_UNDO_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub(super) static CUDA_FIXED_COMPLETION_FAILURE: std::cell::Cell<(bool, bool)> =
        const { std::cell::Cell::new((false, false)) };
    static CUDA_SCRATCH_ALLOCATION_FAILURE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static CUDA_SCRATCH_ALLOCATION_ATTEMPT: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) struct CudaFixedRestoreFailureGuard;

#[cfg(all(test, feature = "native-cuda"))]
impl Drop for CudaFixedRestoreFailureGuard {
    fn drop(&mut self) {
        CUDA_FIXED_RESTORE_FAILURE.set(None);
        CUDA_FIXED_UNDO_FAILURE.set(None);
        CUDA_FIXED_COMPLETION_FAILURE.set((false, false));
        CUDA_SCRATCH_ALLOCATION_FAILURE.set(None);
        CUDA_SCRATCH_ALLOCATION_ATTEMPT.set(0);
    }
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn fail_cuda_fixed_completion(undo: bool) -> CudaFixedRestoreFailureGuard {
    CUDA_FIXED_COMPLETION_FAILURE.set((true, undo));
    CudaFixedRestoreFailureGuard
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn fail_cuda_fixed_restore_at(slot: usize) -> CudaFixedRestoreFailureGuard {
    CUDA_FIXED_RESTORE_FAILURE.set(Some(slot));
    CudaFixedRestoreFailureGuard
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn fail_cuda_fixed_restore_and_undo_at(
    restore_slot: usize,
    undo_slot: usize,
) -> CudaFixedRestoreFailureGuard {
    CUDA_FIXED_RESTORE_FAILURE.set(Some(restore_slot));
    CUDA_FIXED_UNDO_FAILURE.set(Some(undo_slot));
    CudaFixedRestoreFailureGuard
}

#[cfg(all(test, feature = "native-cuda"))]
pub(crate) fn fail_cuda_scratch_allocation_at(attempt: usize) -> CudaFixedRestoreFailureGuard {
    CUDA_SCRATCH_ALLOCATION_ATTEMPT.set(0);
    CUDA_SCRATCH_ALLOCATION_FAILURE.set(Some(attempt));
    CudaFixedRestoreFailureGuard
}

pub(super) fn check_cuda_fixed_restore_stage(slot: usize, binding: usize) -> anyhow::Result<()> {
    #[cfg(all(test, feature = "native-cuda"))]
    if CUDA_FIXED_RESTORE_FAILURE.get() == Some(slot) {
        bail!("injected CUDA fixed-state restore failure at slot {slot} (binding {binding})");
    }
    let _ = (slot, binding);
    Ok(())
}

pub(super) fn check_cuda_fixed_undo_stage(slot: usize, binding: usize) -> anyhow::Result<()> {
    #[cfg(all(test, feature = "native-cuda"))]
    if CUDA_FIXED_UNDO_FAILURE.get() == Some(slot) {
        bail!("injected CUDA fixed-state undo failure at slot {slot} (binding {binding})");
    }
    let _ = (slot, binding);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(super) enum CudaScratchRole {
    Snapshot,
    RestoreUndo,
    MaskUndo,
}

#[derive(Default)]
pub(super) struct CudaScratchJournalTelemetry {
    pub(super) snapshot_allocations: std::sync::atomic::AtomicU64,
    pub(super) restore_undo_allocations: std::sync::atomic::AtomicU64,
    pub(super) mask_undo_allocations: std::sync::atomic::AtomicU64,
    pub(super) allocated_bytes: std::sync::atomic::AtomicU64,
    pub(super) live_allocations: std::sync::atomic::AtomicU64,
    pub(super) live_bytes: std::sync::atomic::AtomicU64,
    pub(super) retirement_submissions: std::sync::atomic::AtomicU64,
    pub(super) retirement_bytes: std::sync::atomic::AtomicU64,
    pub(super) pending_allocations: std::sync::atomic::AtomicU64,
    pub(super) pending_bytes: std::sync::atomic::AtomicU64,
    #[cfg(all(test, feature = "native-cuda"))]
    pub(super) settled_allocations: std::sync::atomic::AtomicU64,
    #[cfg(all(test, feature = "native-cuda"))]
    pub(super) settled_bytes: std::sync::atomic::AtomicU64,
    pub(super) quarantined_allocations: std::sync::atomic::AtomicU64,
    pub(super) quarantined_bytes: std::sync::atomic::AtomicU64,
    pub(super) allocators: std::sync::Mutex<Vec<Arc<dyn onnx_runtime_ep_api::ExecutionProvider>>>,
}

#[cfg(all(test, feature = "native-cuda"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CudaScratchJournalStats {
    pub(crate) snapshot_allocations: u64,
    pub(crate) restore_undo_allocations: u64,
    pub(crate) mask_undo_allocations: u64,
    pub(crate) allocated_bytes: u64,
    pub(crate) live_allocations: u64,
    pub(crate) live_bytes: u64,
    pub(crate) retirement_submissions: u64,
    pub(crate) retirement_bytes: u64,
    pub(crate) pending_allocations: u64,
    pub(crate) pending_bytes: u64,
    pub(crate) settled_allocations: u64,
    pub(crate) settled_bytes: u64,
    pub(crate) quarantined_allocations: u64,
    pub(crate) quarantined_bytes: u64,
}

impl CudaScratchJournalTelemetry {
    pub(super) fn allocated(
        self: &Arc<Self>,
        role: CudaScratchRole,
        bytes: usize,
        allocator: &Arc<dyn onnx_runtime_ep_api::ExecutionProvider>,
    ) {
        match role {
            CudaScratchRole::Snapshot => {
                self.snapshot_allocations
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
            CudaScratchRole::RestoreUndo => {
                self.restore_undo_allocations
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
            CudaScratchRole::MaskUndo => {
                self.mask_undo_allocations
                    .fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.allocated_bytes
            .fetch_add(bytes, AtomicOrdering::Relaxed);
        self.live_allocations.fetch_add(1, AtomicOrdering::Relaxed);
        self.live_bytes.fetch_add(bytes, AtomicOrdering::Relaxed);
        let mut allocators = self
            .allocators
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let runtime = allocator.runtime_identity();
        if !allocators.iter().any(|current| {
            (runtime.is_some() && current.runtime_identity() == runtime)
                || Arc::ptr_eq(current, allocator)
        }) {
            allocators.push(Arc::clone(allocator));
        }
    }

    pub(super) fn retirement_submitted(&self, bytes: usize) {
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.live_allocations.fetch_sub(1, AtomicOrdering::Relaxed);
        self.live_bytes.fetch_sub(bytes, AtomicOrdering::Relaxed);
        self.retirement_submissions
            .fetch_add(1, AtomicOrdering::Relaxed);
        self.retirement_bytes
            .fetch_add(bytes, AtomicOrdering::Relaxed);
        self.pending_allocations
            .fetch_add(1, AtomicOrdering::Relaxed);
        self.pending_bytes.fetch_add(bytes, AtomicOrdering::Relaxed);
    }

    pub(super) fn retirement_quarantined(&self, bytes: usize) {
        let bytes = u64::try_from(bytes).unwrap_or(u64::MAX);
        self.pending_allocations
            .fetch_sub(1, AtomicOrdering::Relaxed);
        self.pending_bytes.fetch_sub(bytes, AtomicOrdering::Relaxed);
        self.quarantined_allocations
            .fetch_add(1, AtomicOrdering::Relaxed);
        self.quarantined_bytes
            .fetch_add(bytes, AtomicOrdering::Relaxed);
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(super) fn settle(&self) -> anyhow::Result<()> {
        let allocators = self
            .allocators
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        for allocator in allocators {
            allocator
                .wait_for_deferred_releases()
                .with_context(|| format!("settle {} CUDA scratch retirements", allocator.name()))?;
        }
        let allocations = self.pending_allocations.swap(0, AtomicOrdering::Relaxed);
        let bytes = self.pending_bytes.swap(0, AtomicOrdering::Relaxed);
        self.settled_allocations
            .fetch_add(allocations, AtomicOrdering::Relaxed);
        self.settled_bytes.fetch_add(bytes, AtomicOrdering::Relaxed);
        Ok(())
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(super) fn stats(&self) -> CudaScratchJournalStats {
        CudaScratchJournalStats {
            snapshot_allocations: self.snapshot_allocations.load(AtomicOrdering::Relaxed),
            restore_undo_allocations: self.restore_undo_allocations.load(AtomicOrdering::Relaxed),
            mask_undo_allocations: self.mask_undo_allocations.load(AtomicOrdering::Relaxed),
            allocated_bytes: self.allocated_bytes.load(AtomicOrdering::Relaxed),
            live_allocations: self.live_allocations.load(AtomicOrdering::Relaxed),
            live_bytes: self.live_bytes.load(AtomicOrdering::Relaxed),
            retirement_submissions: self.retirement_submissions.load(AtomicOrdering::Relaxed),
            retirement_bytes: self.retirement_bytes.load(AtomicOrdering::Relaxed),
            pending_allocations: self.pending_allocations.load(AtomicOrdering::Relaxed),
            pending_bytes: self.pending_bytes.load(AtomicOrdering::Relaxed),
            settled_allocations: self.settled_allocations.load(AtomicOrdering::Relaxed),
            settled_bytes: self.settled_bytes.load(AtomicOrdering::Relaxed),
            quarantined_allocations: self.quarantined_allocations.load(AtomicOrdering::Relaxed),
            quarantined_bytes: self.quarantined_bytes.load(AtomicOrdering::Relaxed),
        }
    }
}

#[cfg(all(test, feature = "native-cuda"))]
#[derive(Clone)]
pub(crate) struct CudaScratchJournalProbe(pub(super) Arc<CudaScratchJournalTelemetry>);

#[cfg(all(test, feature = "native-cuda"))]
impl CudaScratchJournalProbe {
    pub(crate) fn settle(&self) -> anyhow::Result<()> {
        self.0.settle()
    }

    pub(crate) fn stats(&self) -> CudaScratchJournalStats {
        self.0.stats()
    }
}

/// One CUDA scratch allocation paired with the exact provider that issued it.
///
/// CUDA provider deallocation is already stream-fenced and non-blocking: it
/// records both stream tails and transfers ownership to the provider's deferred
/// release queue. Keeping the provider beside the buffer therefore gives every
/// rollback journal an exact-once teardown path without synchronizing in Drop.
pub(crate) struct OwnedCudaScratch {
    pub(super) allocator: Arc<dyn onnx_runtime_ep_api::ExecutionProvider>,
    pub(super) buffer: Option<DeviceBuffer>,
    pub(super) bytes: usize,
    pub(super) telemetry: Arc<CudaScratchJournalTelemetry>,
}

impl OwnedCudaScratch {
    pub(super) fn allocate(
        binding: &DeviceIoBinding,
        bytes: usize,
        role: CudaScratchRole,
        telemetry: &Arc<CudaScratchJournalTelemetry>,
        context: impl FnOnce() -> String,
    ) -> anyhow::Result<Self> {
        const SCRATCH_ALIGN: usize = 256;
        #[cfg(all(test, feature = "native-cuda"))]
        {
            let attempt = CUDA_SCRATCH_ALLOCATION_ATTEMPT.get();
            CUDA_SCRATCH_ALLOCATION_ATTEMPT.set(attempt.saturating_add(1));
            if CUDA_SCRATCH_ALLOCATION_FAILURE.get() == Some(attempt) {
                bail!("injected CUDA scratch allocation failure at attempt {attempt}");
            }
        }
        let allocator = Arc::clone(binding.allocator());
        let buffer = allocator
            .allocate(bytes.max(1), SCRATCH_ALIGN)
            .with_context(context)?;
        telemetry.allocated(role, bytes.max(1), &allocator);
        Ok(Self {
            allocator,
            buffer: Some(buffer),
            bytes: bytes.max(1),
            telemetry: Arc::clone(telemetry),
        })
    }

    pub(super) fn buffer(&self) -> &DeviceBuffer {
        self.buffer
            .as_ref()
            .expect("CUDA scratch buffer is taken only in Drop")
    }

    pub(super) fn buffer_mut(&mut self) -> &mut DeviceBuffer {
        self.buffer
            .as_mut()
            .expect("CUDA scratch buffer is taken only in Drop")
    }
}

impl Drop for OwnedCudaScratch {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            self.telemetry.retirement_submitted(self.bytes);
            if let Err(error) = self.allocator.deallocate(buffer) {
                self.telemetry.retirement_quarantined(self.bytes);
                eprintln!(
                    "[onnx-genai-engine] CUDA rollback scratch could not enter deferred release: \
                     {error}"
                );
            }
        }
    }
}

/// Device-resident state owned by the snapshot handle. Turn snapshots own only
/// destructive bindings; independent checkpoints also own mask and KV bytes.
///
/// The old implementation stored these buffers on `DecodeCudaState`, so
/// dropping the logical snapshot did nothing and provider teardown quarantined
/// the raw handles. Ownership now follows the snapshot and may safely outlive
/// the decoder because every entry pins its exact provider.
pub(crate) struct CudaFixedStateSnapshot {
    pub(super) identity: CudaStateIdentity,
    pub(super) complete: Option<CudaCheckpointGeometry>,
    pub(crate) buffers: Vec<(usize, OwnedCudaScratch)>,
}

pub(super) struct CudaCheckpointGeometry {
    pub(super) capacity: usize,
    pub(super) mask_len: usize,
    pub(super) row_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CudaStateIdentity {
    pub(super) instance: u64,
    pub(super) physical_generation: u64,
    pub(super) logical: Option<NativeLogicalStateIdentity>,
}

#[derive(Clone, Debug)]
pub(super) struct CudaStateRestorePoison {
    pub(super) identity: CudaStateIdentity,
    pub(super) reason: String,
}

#[derive(Clone, Debug)]
pub(crate) struct CsaRecordBindingSpec {
    pub(crate) group: String,
    pub(crate) past: String,
    pub(crate) present: String,
    pub(crate) role: onnx_genai_metadata::StatePortRole,
    pub(crate) ratio: onnx_genai_metadata::CompressionRatio,
    pub(crate) batch_axis: usize,
    pub(crate) sequence_axis: usize,
    pub(crate) dtype: DataType,
    pub(crate) record_width_bytes: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct CsaCarryBindingSpec {
    pub(crate) group: String,
    pub(crate) past: String,
    pub(crate) present: String,
    pub(crate) role: onnx_genai_metadata::StatePortRole,
    pub(crate) batch_axis: usize,
    pub(crate) dtype: DataType,
}

#[derive(Clone, Debug)]
pub(super) struct CsaRecordLayout {
    pub(super) binding_index: usize,
    pub(super) role: onnx_genai_metadata::StatePortRole,
    pub(super) ratio: usize,
    pub(super) batch: usize,
    pub(super) capacity_records: usize,
    pub(super) row_width: usize,
    pub(super) element_bytes: usize,
}

#[derive(Clone, Debug)]
pub(super) struct CsaSelectedIndicesLayout {
    pub(super) binding_index: usize,
    pub(super) ratio: usize,
    pub(super) batch: usize,
    pub(super) index_heads: usize,
    pub(super) topk: usize,
}

impl CsaSelectedIndicesLayout {
    pub(super) fn physical_shape(&self) -> Vec<usize> {
        vec![self.batch, self.index_heads, 1, self.topk]
    }

    pub(super) fn logical_shape(&self, tokens: usize) -> Vec<usize> {
        vec![
            self.batch,
            self.index_heads,
            1,
            (tokens / self.ratio).min(self.topk),
        ]
    }
}

impl CsaRecordLayout {
    pub(super) fn records_for_tokens(&self, tokens: usize) -> usize {
        tokens / self.ratio
    }

    pub(super) fn csa_selected_indices_persistent_shape(
        graph: &onnx_runtime_ir::Graph,
        output_name: &str,
        batch: usize,
    ) -> Option<CsaSelectedIndicesLayout> {
        let value_id = graph
            .outputs()
            .iter()
            .copied()
            .find(|&value_id| graph.value(value_id).name.as_deref() == Some(output_name))?;
        let producer = graph.value(value_id).producer()?;
        let node = graph.node(producer);
        if node.domain() != onnx_runtime_ir::RUNTIME_DOMAIN
            || node.op_type != "CompressedSparseAttention"
            || node.outputs().get(5).copied().flatten() != Some(value_id)
        {
            return None;
        }
        let ratio = usize::try_from(node.attr("compression_ratio")?.as_int()?).ok()?;
        let index_heads = usize::try_from(node.attr("index_num_heads")?.as_int()?).ok()?;
        let topk = usize::try_from(node.attr("index_topk")?.as_int()?).ok()?;
        (ratio > 0 && index_heads > 0 && topk > 0).then_some(CsaSelectedIndicesLayout {
            binding_index: 0,
            ratio,
            batch,
            index_heads,
            topk,
        })
    }

    pub(super) fn logical_shape(&self, tokens: usize) -> Vec<usize> {
        vec![self.batch, self.records_for_tokens(tokens), self.row_width]
    }

    pub(super) fn row_stride_bytes(&self) -> anyhow::Result<usize> {
        self.capacity_records
            .checked_mul(self.row_width)
            .and_then(|value| value.checked_mul(self.element_bytes))
            .context("CSA record row stride overflow")
    }

    pub(super) fn record_offset_bytes(&self, batch: usize, record: usize) -> anyhow::Result<usize> {
        if batch >= self.batch || record >= self.capacity_records {
            bail!(
                "CSA {:?} record coordinate ({batch}, {record}) exceeds [{}, {}]",
                self.role,
                self.batch,
                self.capacity_records
            );
        }
        batch
            .checked_mul(self.row_stride_bytes()?)
            .and_then(|offset| {
                record
                    .checked_mul(self.row_width)?
                    .checked_mul(self.element_bytes)?
                    .checked_add(offset)
            })
            .context("CSA record byte offset overflow")
    }
}

#[cfg(test)]
mod csa_record_layout_tests {
    use super::CsaRecordLayout;
    use onnx_genai_metadata::StatePortRole;

    fn layout(batch: usize, ratio: usize, capacity: usize, width: usize) -> CsaRecordLayout {
        CsaRecordLayout {
            binding_index: 0,
            role: StatePortRole::CompressedKv,
            ratio,
            batch,
            capacity_records: capacity,
            row_width: width,
            element_bytes: 1,
        }
    }

    #[test]
    fn batch_rows_are_disjoint_for_one_two_and_three_requests() {
        for batch in 1..=3 {
            let layout = layout(batch, 4, 65, 583);
            let stride = layout.row_stride_bytes().unwrap();
            for row in 0..batch {
                assert_eq!(layout.record_offset_bytes(row, 0).unwrap(), row * stride);
                assert_eq!(
                    layout.record_offset_bytes(row, 64).unwrap(),
                    row * stride + 64 * 583
                );
            }
        }
    }

    #[test]
    fn mixed_ratio_cursors_cross_the_exact_boundaries() {
        let ratio4 = layout(2, 4, 128, 583);
        let ratio128 = layout(3, 128, 4, 1024);
        for (tokens, r4, r128) in [
            (127, 31, 0),
            (128, 32, 1),
            (129, 32, 1),
            (255, 63, 1),
            (256, 64, 2),
            (257, 64, 2),
        ] {
            assert_eq!(ratio4.records_for_tokens(tokens), r4);
            assert_eq!(ratio128.records_for_tokens(tokens), r128);
        }
    }

    #[test]
    fn record_offsets_reject_bounds_and_overflow() {
        let bounded = layout(2, 4, 8, 16);
        assert!(bounded.record_offset_bytes(2, 0).is_err());
        assert!(bounded.record_offset_bytes(0, 8).is_err());
        let overflowing = layout(2, 4, usize::MAX, 2);
        assert!(overflowing.row_stride_bytes().is_err());
    }
}
