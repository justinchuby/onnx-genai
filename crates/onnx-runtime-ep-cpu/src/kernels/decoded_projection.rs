//! Row-decoded f32 projections shared by compressed weight representations.

use onnx_runtime_ep_api::{EpError, Result, WorkspaceLayout, WorkspaceView};
use rayon::prelude::*;
use std::mem::MaybeUninit;

/// One dispatch's exclusive f32 scratch lane. Binding does not initialize or
/// touch backing: dense-cache hits pay no streamed-scratch clearing cost.
/// Streamed projections initialize only their required prefix. Later projections
/// extend that initialized prefix as needed, without re-clearing prior values.
pub(super) struct ProjectionScratch<'a> {
    storage: &'a mut [MaybeUninit<f32>],
    initialized_prefix: usize,
}

impl<'a> ProjectionScratch<'a> {
    #[cfg(test)]
    pub(super) fn test_binding(storage: &'a mut [f32]) -> Self {
        let view = WorkspaceView::new(
            onnx_runtime_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
            std::mem::size_of_val(storage),
        );
        // SAFETY: this test adapter exclusively borrows live aligned Host
        // backing. The returned owner's lifetime cannot outlive that borrow.
        unsafe {
            Self::bind(
                "test projection scratch",
                std::mem::size_of_val(storage),
                Some(view),
            )
        }
        .unwrap()
    }

    /// # Safety
    /// Nonempty workspace must be valid, Host-accessible, writable storage,
    /// exclusively lent for `'a`. It must outlive this dispatch and every
    /// short-lived initialized slice. No references may escape the dispatch.
    #[cfg(test)]
    pub(super) unsafe fn bind(
        operation: &'static str,
        bytes: usize,
        workspace: Option<WorkspaceView>,
    ) -> Result<Self> {
        if !bytes.is_multiple_of(std::mem::size_of::<f32>()) {
            return Err(EpError::KernelFailed(format!(
                "{operation}: {bytes} scratch bytes do not form complete f32 values; use the projection's prepared layout"
            )));
        }
        let elements = bytes / std::mem::size_of::<f32>();
        let region = std::alloc::Layout::array::<f32>(elements).map_err(|_| {
            EpError::KernelFailed(format!("{operation}: {bytes} scratch bytes exceed addressable capacity; reduce batch or projection dimensions"))
        })?;
        // SAFETY: the caller lends the complete Host workspace exclusively.
        let [scratch] =
            unsafe { Self::bind_layout(operation, WorkspaceLayout::new([region])?, workspace)? };
        Ok(scratch)
    }

    /// Read-only capacity of this already-bound exclusive operation region.
    /// Availability selects optional kernels without initializing payloads or
    /// invoking the allocator/issuer again.
    pub(super) fn capacity_bytes(&self) -> usize {
        std::mem::size_of_val(self.storage)
    }

    /// Capacity alone cannot authorize an aligned native operation layout.
    pub(super) fn fits(&self, layout: std::alloc::Layout) -> bool {
        layout.size() <= self.capacity_bytes()
            && (layout.size() == 0
                || (self.storage.as_ptr() as usize).is_multiple_of(layout.align()))
    }

    /// Lend an exact bounded byte prefix without reading or clearing backing.
    /// Arbitrary byte writes can invalidate every previous f32 initialization
    /// proof, so the next float borrow must initialize its prefix anew. The
    /// caller must fill all bytes before publishing an initialized byte slice.
    pub(super) fn byte_storage(&mut self, bytes: usize) -> Result<&mut [MaybeUninit<u8>]> {
        let capacity = self.capacity_bytes();
        if bytes > capacity {
            return Err(EpError::KernelFailed(format!(
                "projection byte storage needs {bytes} bytes, but its admitted region has {capacity}; prepare and admit the complete operation workspace before accessing payloads"
            )));
        }
        self.initialized_prefix = 0;
        // SAFETY: MaybeUninit permits arbitrary initialized/uninitialized bytes.
        // This exclusive short borrow covers exactly the checked live prefix.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.storage.as_mut_ptr().cast(), bytes) })
    }

    /// Bind one checked composite layout, validating f32 regions before any
    /// typed references are formed. No region is initialized by binding.
    ///
    /// # Safety
    /// Nonempty backing must be live, Host-accessible and exclusively lent for
    /// `'a`, including every region and all short borrows made from its owners.
    pub(super) unsafe fn bind_layout<const N: usize>(
        operation: &'static str,
        layout: WorkspaceLayout<N>,
        workspace: Option<WorkspaceView>,
    ) -> Result<[Self; N]> {
        if layout.bytes() == 0 {
            // A zero-byte complete layout contains only empty regions. No
            // caller pointer or typed backing is referenced by these owners.
            return Ok(std::array::from_fn(|_| Self {
                storage: &mut [],
                initialized_prefix: 0,
            }));
        }
        let regions = layout.bind(workspace).map_err(|source| EpError::Backend {
            operation,
            source: Box::new(source),
        })?;
        for (index, region) in regions.iter().enumerate() {
            if !region.bytes().is_multiple_of(std::mem::size_of::<f32>())
                || (region.bytes() != 0
                    && !(region.ptr().0 as usize).is_multiple_of(std::mem::align_of::<f32>()))
            {
                return Err(EpError::KernelFailed(format!(
                    "{operation}: region {index} has {} bytes at {:#x}, which is not aligned complete f32 storage; declare f32 workspace layouts",
                    region.bytes(),
                    region.ptr().0 as usize,
                )));
            }
        }
        Ok(regions.map(|region| {
            let storage = if region.bytes() == 0 {
                &mut []
            } else {
                // SAFETY: complete layout validation proves capacity, address
                // range and disjointness; the checks above prove f32 geometry.
                // The caller guarantees Host accessibility and exclusive lifetime.
                unsafe {
                    std::slice::from_raw_parts_mut(
                        region.ptr().0.cast(),
                        region.bytes() / std::mem::size_of::<f32>(),
                    )
                }
            };
            Self {
                storage,
                initialized_prefix: 0,
            }
        }))
    }

    /// Gather only the requested rows, initializing every returned value by
    /// copying it. Unused capacity is untouched; no whole-lane clear is needed.
    pub(super) fn gather_rows(
        &mut self,
        input: &[f32],
        width: usize,
        rows: impl Iterator<Item = usize>,
    ) -> Result<&mut [f32]> {
        if width == 0 {
            return Ok(&mut []);
        }
        let mut written = 0usize;
        for row in rows {
            let start = row.checked_mul(width).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "projection input row {row} times width {width} overflows addressable storage"
                ))
            })?;
            let source = input.get(start..).and_then(|rest| rest.get(..width)).ok_or_else(|| EpError::KernelFailed(
                format!("projection input row {row} of width {width} exceeds {} input values; validate routed row indices", input.len())
            ))?;
            let end = written.checked_add(width).ok_or_else(|| {
                EpError::KernelFailed(
                    "projection input gather size overflow; reduce routed batch dimensions".into(),
                )
            })?;
            let capacity = self.storage.len();
            let target = self.storage.get_mut(written..end).ok_or_else(|| EpError::KernelFailed(
                format!("projection input gather needs {end} values, workspace has {capacity}; prepare the complete grouped-input bound")
            ))?;
            for (target, &value) in target.iter_mut().zip(source) {
                target.write(value);
            }
            written = end;
        }
        // SAFETY: each complete target row was initialized above, and written
        // counts actual copied values, without trusting an iterator size hint.
        // The returned prefix is exclusive and cannot outlive this short borrow.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.storage.as_mut_ptr().cast(), written) })
    }

    /// Gather in caller-selected whole-row tasks, preserving its threading
    /// policy. Each returned element is written once; unused capacity is untouched.
    pub(super) fn gather_rows_parallel(
        &mut self,
        input: &[f32],
        width: usize,
        rows: &[u32],
        rows_per_task: std::num::NonZeroUsize,
    ) -> Result<&mut [f32]> {
        if width == 0 || rows.is_empty() {
            return Ok(&mut []);
        }
        let count = rows.len().checked_mul(width).ok_or_else(|| {
            EpError::KernelFailed(
                "projection parallel gather size overflow; reduce routed batch dimensions".into(),
            )
        })?;
        let capacity = self.storage.len();
        let target = self.storage.get_mut(..count).ok_or_else(|| EpError::KernelFailed(
            format!("projection parallel gather needs {count} values, workspace has {capacity}; prepare the complete grouped-input bound")
        ))?;
        // count above proves this clamped chunk multiplication addressable.
        let chunk_rows = rows_per_task.get().min(rows.len());
        target.par_chunks_mut(chunk_rows * width).zip(rows.par_chunks(chunk_rows)).try_for_each(|(target, rows)| -> Result<()> {
            for (target, &row) in target.chunks_mut(width).zip(rows) {
                let start = (row as usize).checked_mul(width).ok_or_else(|| EpError::KernelFailed(
                    format!("projection input row {row} times width {width} overflows addressable storage")
                ))?;
                let source = input.get(start..).and_then(|rest| rest.get(..width)).ok_or_else(|| EpError::KernelFailed(
                    format!("projection input row {row} of width {width} exceeds {} input values; validate routed row indices", input.len())
                ))?;
                for (target, &value) in target.iter_mut().zip(source) { target.write(value); }
            }
            Ok(())
        })?;
        // SAFETY: disjoint complete rows were initialized above. A failed
        // gather never creates an f32 slice over partially initialized backing.
        Ok(unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast(), count) })
    }

    /// Initialize only the requested prefix for a fresh projection destination.
    /// A partial prefix does not establish initialization of the whole bank.
    pub(super) fn zeroed_prefix(&mut self, elements: usize) -> Result<&mut [f32]> {
        let capacity = self.storage.len();
        let target = self.storage.get_mut(..elements).ok_or_else(|| EpError::KernelFailed(
            format!("projection destination needs {elements} values, workspace has {capacity}; prepare the complete projection bound")
        ))?;
        // SAFETY: the short borrow is exclusive; zero bytes initialize f32.
        unsafe {
            target.as_mut_ptr().write_bytes(0, elements);
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast(), elements) })
    }

    /// Split this lane into initialized float columns and an exact byte prefix.
    /// The covering tail f32 is initialized too; byte writes preserve valid f32
    /// bit patterns. Short exclusive borrows prevent mixed typed access.
    pub(super) fn split_initialized_bytes(
        &mut self,
        columns: usize,
        bytes: usize,
    ) -> Result<(&mut [f32], &mut [u8])> {
        let elements = columns
            .checked_add(bytes.div_ceil(std::mem::size_of::<f32>()))
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "packed projection scratch count overflows; reduce projection dimensions"
                        .into(),
                )
            })?;
        let (columns, values) = self.initialized_prefix(elements)?.split_at_mut(columns);
        // SAFETY: every covering byte is initialized in disjoint exclusive Host
        // storage, including the final partial f32. All u8 writes remain valid
        // f32 bit patterns, and neither returned borrow outlives this owner loan.
        let bytes = unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), bytes) };
        Ok((columns, bytes))
    }

    /// Borrow an initialized prefix, clearing only a previously uninitialized
    /// suffix. The proof describes valid f32 values, not their current contents.
    /// A fresh binding never inherits this dispatch-local proof from the pool.
    pub(super) fn initialized_prefix(&mut self, elements: usize) -> Result<&mut [f32]> {
        let capacity = self.storage.len();
        let target = self.storage.get_mut(..elements).ok_or_else(|| EpError::KernelFailed(
            format!("projection scratch needs {elements} initialized f32 values, workspace has {capacity}; prepare the complete projection bound")
        ))?;
        if elements > self.initialized_prefix {
            // SAFETY: binding exclusively lends every element. The old prefix
            // already contains valid f32 values; zero bytes initialize exactly
            // the new suffix before any f32 reference to it is formed.
            unsafe {
                target
                    .as_mut_ptr()
                    .add(self.initialized_prefix)
                    .write_bytes(0, elements - self.initialized_prefix);
            }
            self.initialized_prefix = elements;
        }
        // SAFETY: every value in this prefix is initialized. The short mutable
        // borrow prevents access through the owner until the slice is retired.
        Ok(unsafe { std::slice::from_raw_parts_mut(target.as_mut_ptr().cast(), elements) })
    }
}

/// Decode a bounded tile of weight rows once and reuse it across routed tokens.
/// FEATURE_TILE is a compute tile, not a model dimension. Each worker owns at
/// most FEATURE_TILE decoded rows and one decoder state, reused across tiles.
/// The serial projection callback overwrites a complete column-major tile.
/// The initialized destination is caller-owned staging: geometry failures leave
/// it untouched, while a later decoder/dispatch failure may modify it. Callers
/// publish actual tensor outputs only after successful computation.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_decoded_grouped_into<const FEATURE_TILE: usize, D>(
    context: &str,
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    output: &mut [f32],
    make_decoder: impl Fn() -> D + Sync,
    project: impl Fn(&[f32], &[f32], &mut [f32], usize, usize, usize) -> Result<()> + Sync,
    dispatch: impl FnOnce(&mut [f32], usize, &DecodedShard<'_>) -> Result<()>,
) -> Result<()>
where
    D: FnMut(usize, &mut [f32]) -> Result<()>,
{
    const {
        assert!(
            FEATURE_TILE > 0,
            "decoded projection tile must contain an output"
        );
    }
    let invalid = |reason: &str| {
        EpError::KernelFailed(format!(
            "{context} row-decoded projection [{rows},{in_features}] -> [{rows},{out_features}]: {reason}; supply addressable dimensions and matching input/output/bias storage"
        ))
    };
    if rows.checked_mul(in_features) != Some(input.len())
        || bias.is_some_and(|bias| bias.len() != out_features)
    {
        return Err(invalid(
            "input or bias element count does not match geometry",
        ));
    }
    let elements = rows
        .checked_mul(out_features)
        .ok_or_else(|| invalid("output element count overflow"))?;
    if output.len() != elements {
        return Err(invalid(&format!(
            "destination has {} elements, expected {elements}",
            output.len()
        )));
    }
    if elements == 0 {
        return Ok(());
    }
    let compute = |column_start: usize, columns: &mut [f32]| -> Result<()> {
        if !columns.len().is_multiple_of(rows) {
            return Err(invalid(
                "decoder shard must contain complete output columns",
            ));
        }
        let tile_features = FEATURE_TILE.min(columns.len() / rows);
        if tile_features == 0 {
            return Ok(());
        }
        let decoded_elements = tile_features
            .checked_mul(in_features)
            .ok_or_else(|| invalid("decoded weight tile element count overflow"))?;
        let mut weight_rows = zeroed_f32(context, "decoded weight tile", decoded_elements)?;
        project_shard::<FEATURE_TILE, _>(
            input,
            rows,
            in_features,
            bias,
            column_start,
            columns,
            &mut weight_rows,
            &make_decoder,
            &project,
        )?;
        Ok(())
    };
    // A unit axis makes column-major and row-major storage identical.
    // The caller's staging is already initialized and receives complete writes.
    if rows == 1 || out_features == 1 {
        return dispatch(output, rows, &compute);
    }
    let mut column_major = zeroed_f32(context, "column-major output", elements)?;
    dispatch(&mut column_major, rows, &compute)?;
    for (row, target) in output.chunks_exact_mut(out_features).enumerate() {
        for (column, value) in target.iter_mut().enumerate() {
            *value = column_major[column * rows + row];
        }
    }
    Ok(())
}

/// A contiguous set of complete decoded output columns. `start` counts
/// features, not f32 elements. Callbacks must not enter a nested scheduler.
#[cfg(test)]
pub(super) type DecodedShard<'a> = dyn Fn(usize, &mut [f32]) -> Result<()> + Sync + 'a;

/// Reuse native workers unless the caller explicitly selected a Rayon pool.
#[cfg(test)]
pub(super) fn dispatch_decoded_columns(
    columns: &mut [f32],
    rows: usize,
    compute: &DecodedShard<'_>,
) -> Result<()> {
    if columns.is_empty() {
        return Ok(());
    }
    if rows == 0 || !columns.len().is_multiple_of(rows) {
        return Err(EpError::KernelFailed("decoded projection dispatch requires complete nonempty columns; supply a positive token count dividing the output buffer".into()));
    }
    let features = columns.len() / rows;
    let width = active_projection_pool_width();
    let per_shard = features.div_ceil(width);
    if width == 1 {
        return compute(0, columns);
    }
    if in_explicit_rayon_pool() {
        return columns
            .par_chunks_mut(per_shard * rows)
            .enumerate()
            .try_for_each(|(shard, output)| compute(shard * per_shard, output));
    }
    let failure = std::sync::Mutex::new(None);
    let backend = crate::task_runtime::chunks_mut(columns, per_shard * rows, 1, |shard, output| {
        if let Err(error) = compute(shard * per_shard, output) {
            failure.lock().unwrap().get_or_insert(error);
        }
    });
    onnx_runtime_ep_api::record_kernel_variant_stage!(
        "dispatch",
        "decoded_projection.dispatch",
        "backend={backend:?}, rows={rows}, features={features}, planned_width={width}"
    );
    match failure.into_inner().unwrap() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

pub(super) fn zeroed_f32(context: &str, buffer: &str, elements: usize) -> Result<Vec<f32>> {
    let bytes = elements.checked_mul(std::mem::size_of::<f32>()).ok_or_else(|| EpError::KernelFailed(format!(
        "{context} {buffer} f32 byte count overflows for {elements} elements; lower the projection or batch dimensions"
    )))?;
    let mut values = Vec::new();
    values.try_reserve_exact(elements).map_err(|source| EpError::Memory(onnx_runtime_memory_api::MemoryError::AllocationFailed {
        tier: "host", requested: bytes as u64,
        reason: format!("{context} could not allocate {buffer}: {source}; lower concurrent projection demand or free Host memory"),
    }))?;
    values.resize(elements, 0.0);
    Ok(values)
}

#[allow(clippy::too_many_arguments)]
fn project_shard<const FEATURE_TILE: usize, D>(
    input: &[f32],
    rows: usize,
    in_features: usize,
    bias: Option<&[f32]>,
    column_start: usize,
    columns: &mut [f32],
    weight_rows: &mut [f32],
    make_decoder: &(impl Fn() -> D + Sync),
    project: &(impl Fn(&[f32], &[f32], &mut [f32], usize, usize, usize) -> Result<()> + Sync),
) -> Result<()>
where
    D: FnMut(usize, &mut [f32]) -> Result<()>,
{
    let tile_features = FEATURE_TILE.min(columns.len() / rows);
    let mut decode = make_decoder();
    for (tile, outputs) in columns.chunks_mut(rows * tile_features).enumerate() {
        let count = outputs.len() / rows;
        let first_feature = column_start + tile * tile_features;
        for column in 0..count {
            decode(
                first_feature + column,
                &mut weight_rows[column * in_features..(column + 1) * in_features],
            )?;
        }
        project(
            input,
            &weight_rows[..count * in_features],
            outputs,
            rows,
            in_features,
            count,
        )?;
        if let Some(bias) = bias {
            for (column, output) in outputs.chunks_exact_mut(rows).enumerate() {
                for value in output {
                    *value += bias[first_feature + column];
                }
            }
        }
    }
    Ok(())
}

/// Returns `true` only when the calling thread is currently inside an explicit
/// Rayon worker context (such as a unit test's `rayon::ThreadPool::install`),
/// and NOT inside a [`crate::task_runtime`] worker.
///
/// Production `InferenceSession` and ORT plugin calls execute outside Rayon, so
/// routing them through [`crate::task_runtime`] keeps one persistent adaptive-spin
/// worker team across all operators instead of waking a competing Rayon pool.
#[inline]
pub(crate) fn in_explicit_rayon_pool() -> bool {
    rayon::current_thread_index().is_some() && !crate::task_runtime::in_task()
}

/// Effective worker width for projection planning without prematurely spawning
/// [`crate::task_runtime`]'s native worker pool during kernel construction.
#[inline]
pub(crate) fn active_projection_pool_width() -> usize {
    if in_explicit_rayon_pool() {
        rayon::current_num_threads().max(1)
    } else if crate::task_runtime::in_task() {
        1
    } else {
        crate::task_runtime::planning_width().max(1)
    }
}

/// A fixed logical concurrency bound. Tasks carry their exclusive scratch slice;
/// the worker thread that happens to execute a task is irrelevant to ownership.
#[derive(Clone, Copy, Debug)]
pub(super) struct DecodedProjectionPlan {
    shards: std::num::NonZeroUsize,
    tile: std::num::NonZeroUsize,
}

impl DecodedProjectionPlan {
    pub(super) fn new(shards: std::num::NonZeroUsize, tile: std::num::NonZeroUsize) -> Self {
        Self { shards, tile }
    }

    pub(super) fn for_current_pool(tile: std::num::NonZeroUsize) -> Self {
        Self::new(
            std::num::NonZeroUsize::new(active_projection_pool_width()).unwrap(),
            tile,
        )
    }

    #[inline]
    pub(super) fn shard_limit(self) -> usize {
        self.shards.get()
    }

    fn geometry(self, rows: usize, k: usize, n: usize) -> Result<(usize, usize, usize)> {
        if rows == 0 || n == 0 {
            return Ok((0, 0, 0));
        }
        let per_shard = n.div_ceil(self.shards.get());
        let shards = n.div_ceil(per_shard);
        let tile_elements = self.tile.get().min(per_shard).checked_mul(k)
            .ok_or_else(|| EpError::KernelFailed(format!("decoded projection tile overflows for K={k}, N={n}; reduce projection dimensions")))?;
        Ok((per_shard, shards, tile_elements))
    }

    pub(super) fn workspace_elements(self, rows: usize, k: usize, n: usize) -> Result<[usize; 2]> {
        let (_, shards, tile_elements) = self.geometry(rows, k, n)?;
        let invalid = || {
            EpError::KernelFailed(format!(
                "decoded projection workspace overflows for rows={rows}, K={k}, N={n}; reduce batch or projection dimensions"
            ))
        };
        let columns = if rows > 1 && n > 1 {
            rows.checked_mul(n).ok_or_else(invalid)?
        } else {
            0
        };
        // Last shard may be shorter; uniform slots permit allocation-free zip
        // scheduling and remain bounded by the stored logical shard plan.
        let decoded = shards.checked_mul(tile_elements).ok_or_else(invalid)?;
        Ok([columns, decoded])
    }

    pub(super) fn layout(self, rows: usize, k: usize, n: usize) -> Result<WorkspaceLayout<2>> {
        let [columns, decoded] = self.workspace_elements(rows, k, n)?;
        let invalid = || {
            EpError::KernelFailed(format!(
                "decoded projection workspace overflows for rows={rows}, K={k}, N={n}; reduce batch or projection dimensions"
            ))
        };
        WorkspaceLayout::new([
            std::alloc::Layout::array::<f32>(columns).map_err(|_| invalid())?,
            std::alloc::Layout::array::<f32>(decoded).map_err(|_| invalid())?,
        ])
    }

    /// Serial projections reuse one complete layout. Keep each projection's
    /// internal offsets intact rather than taking separate region maxima.
    pub(super) fn maximum_layout(
        self,
        rows: usize,
        projections: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<std::alloc::Layout> {
        let mut bytes = 0;
        let mut alignment = 1;
        for (k, n) in projections {
            let layout = self.layout(rows, k, n)?;
            bytes = bytes.max(layout.bytes());
            alignment = alignment.max(layout.alignment());
        }
        std::alloc::Layout::from_size_align(bytes, alignment).map_err(|_| {
            EpError::KernelFailed("serial decoded projection workspace exceeds addressable capacity; reduce batch or projection dimensions".into())
        })
    }

    /// Validate scratch capacity for `(rows, k, n)` without touching or zero-filling
    /// backing memory, enabling register-fused kernels to keep workspace contracts intact.
    pub(super) fn validate_scratch_capacity(
        self,
        rows: usize,
        k: usize,
        n: usize,
        scratch: &ProjectionScratch<'_>,
    ) -> Result<usize> {
        let [columns, decoded] = self.workspace_elements(rows, k, n)?;
        let elements = columns.checked_add(decoded).ok_or_else(|| EpError::KernelFailed(format!(
            "decoded projection workspace element count overflows for rows={rows}, K={k}, N={n}; reduce projection dimensions"
        )))?;
        let available = scratch.storage.len();
        if elements > available {
            return Err(EpError::KernelFailed(format!(
                "decoded projection needs {elements} initialized scratch f32 values for rows={rows}, K={k}, N={n}, received {available}; prepare and pass the matching projection workspace"
            )));
        }
        Ok(elements)
    }

    /// Partition only this projection's prefix, leaving the rest of a larger
    /// shared lane untouched. Safe slice borrowing enforces non-overlap.
    pub(super) fn split_scratch<'s>(
        self,
        rows: usize,
        k: usize,
        n: usize,
        scratch: &'s mut ProjectionScratch<'_>,
    ) -> Result<(&'s mut [f32], &'s mut [f32])> {
        let [columns, _] = self.workspace_elements(rows, k, n)?;
        let elements = self.validate_scratch_capacity(rows, k, n, scratch)?;
        Ok(scratch.initialized_prefix(elements)?.split_at_mut(columns))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn project<const FEATURE_TILE: usize, D>(
        self,
        input: &[f32],
        rows: usize,
        k: usize,
        n: usize,
        bias: Option<&[f32]>,
        output: &mut [f32],
        column_major: &mut [f32],
        decoded: &mut [f32],
        make_decoder: impl Fn() -> D + Sync,
        project: impl Fn(&[f32], &[f32], &mut [f32], usize, usize, usize) -> Result<()> + Sync,
    ) -> Result<()>
    where
        D: FnMut(usize, &mut [f32]) -> Result<()>,
    {
        const {
            assert!(FEATURE_TILE > 0);
        }
        let (per_shard, shards, tile_elements) = self.geometry(rows, k, n)?;
        let layout = self.layout(rows, k, n)?;
        if self.tile.get() != FEATURE_TILE
            || rows.checked_mul(k) != Some(input.len())
            || rows.checked_mul(n) != Some(output.len())
            || bias.is_some_and(|bias| bias.len() != n)
            || column_major.len() != if rows > 1 && n > 1 { output.len() } else { 0 }
            || decoded.len() != shards * tile_elements
        {
            return Err(EpError::KernelFailed(format!(
                "decoded projection buffers or tile disagree with plan for rows={rows}, K={k}, N={n} (workspace {} bytes); bind the matching plan and complete input/output storage",
                layout.bytes()
            )));
        }
        if output.is_empty() {
            return Ok(());
        }
        let transpose = rows > 1 && n > 1;
        let columns = if transpose {
            &mut *column_major
        } else {
            &mut *output
        };
        if in_explicit_rayon_pool() {
            if tile_elements == 0 {
                // K=0 needs no decoded storage, but still writes output and bias.
                columns
                    .par_chunks_mut(per_shard * rows)
                    .enumerate()
                    .try_for_each(|(shard, values)| {
                        project_shard::<FEATURE_TILE, _>(
                            input,
                            rows,
                            k,
                            bias,
                            shard * per_shard,
                            values,
                            &mut [],
                            &make_decoder,
                            &project,
                        )
                    })?;
            } else {
                columns
                    .par_chunks_mut(per_shard * rows)
                    .zip(decoded.par_chunks_mut(tile_elements))
                    .enumerate()
                    .try_for_each(|(shard, (values, weights))| {
                        project_shard::<FEATURE_TILE, _>(
                            input,
                            rows,
                            k,
                            bias,
                            shard * per_shard,
                            values,
                            weights,
                            &make_decoder,
                            &project,
                        )
                    })?;
            }
        } else {
            #[derive(Clone, Copy)]
            struct SendF32Ptr(*mut f32);
            impl SendF32Ptr {
                #[inline]
                fn ptr(self) -> *mut f32 {
                    self.0
                }
            }
            // SAFETY: Each `shard` index in `0..shards` accesses disjoint slices of
            // `columns` (`per_shard * rows` stride) and `decoded` (`tile_elements` stride),
            // and `for_each_range` blocks synchronously before returning.
            unsafe impl Send for SendF32Ptr {}
            unsafe impl Sync for SendF32Ptr {}

            let col_len = columns.len();
            let col_ptr = SendF32Ptr(columns.as_mut_ptr());
            let dec_ptr = SendF32Ptr(decoded.as_mut_ptr());
            let shard_elems = per_shard * rows;
            let err_slot = std::sync::Mutex::new(None::<EpError>);

            crate::task_runtime::for_each_range(shards, 1, |start, end| {
                for shard in start..end {
                    let col_off = shard * shard_elems;
                    let this_col_len = shard_elems.min(col_len.saturating_sub(col_off));
                    // SAFETY: `shard` is visited by at most one task and slices are disjoint.
                    let values = unsafe {
                        std::slice::from_raw_parts_mut(col_ptr.ptr().add(col_off), this_col_len)
                    };
                    let weights: &mut [f32] = if tile_elements == 0 {
                        &mut []
                    } else {
                        // SAFETY: `decoded.len() == shards * tile_elements`.
                        unsafe {
                            std::slice::from_raw_parts_mut(
                                dec_ptr.ptr().add(shard * tile_elements),
                                tile_elements,
                            )
                        }
                    };
                    if let Err(e) = project_shard::<FEATURE_TILE, _>(
                        input,
                        rows,
                        k,
                        bias,
                        shard * per_shard,
                        values,
                        weights,
                        &make_decoder,
                        &project,
                    ) {
                        let mut guard = err_slot.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        break;
                    }
                }
            });
            if let Some(e) = err_slot.into_inner().unwrap() {
                return Err(e);
            }
        }
        if transpose {
            for (row, target) in output.chunks_exact_mut(n).enumerate() {
                for (column, value) in target.iter_mut().enumerate() {
                    *value = column_major[column * rows + row];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::DevicePtrMut;
    use std::num::NonZeroUsize;

    #[test]
    fn column_dispatch_reuses_native_workers_and_preserves_explicit_and_nested_routes() {
        fn check(context: impl Fn() + Sync, calls: Option<usize>) {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let count = AtomicUsize::new(0);
            let visits: Vec<_> = (0..257).map(|_| AtomicUsize::new(0)).collect();
            let mut output = vec![f32::NAN; 257 * 3];
            dispatch_decoded_columns(&mut output, 3, &|first, values| {
                context();
                assert!(values.len().is_multiple_of(3));
                count.fetch_add(1, Ordering::Relaxed);
                for visit in &visits[first..first + values.len() / 3] {
                    assert_eq!(visit.fetch_add(1, Ordering::Relaxed), 0);
                }
                for (offset, value) in values.iter_mut().enumerate() {
                    *value = (first * 3 + offset) as f32;
                }
                Ok(())
            })
            .unwrap();
            assert!(output.iter().enumerate().all(|(i, v)| *v == i as f32));
            assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
            if let Some(calls) = calls {
                assert_eq!(count.load(Ordering::Relaxed), calls);
            } else {
                assert!(count.load(Ordering::Relaxed) > 1);
            }
        }
        let parallel = active_projection_pool_width() > 1;
        check(
            || {
                assert_eq!(crate::task_runtime::in_task(), parallel);
                assert!(!in_explicit_rayon_pool());
            },
            (!parallel).then_some(1),
        );
        for width in [1, 3] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(width)
                .build()
                .unwrap()
                .install(|| {
                    check(
                        || {
                            assert!(in_explicit_rayon_pool());
                            assert_eq!(rayon::current_num_threads(), width);
                        },
                        (width == 1).then_some(1),
                    );
                });
        }
        crate::task_runtime::for_each_range(2, 1, |_, _| {
            let caller = std::thread::current().id();
            check(|| assert_eq!(std::thread::current().id(), caller), Some(1));
        });
        let mut output = vec![0.; 257 * 3];
        let error = dispatch_decoded_columns(&mut output, 3, &|first, _| {
            if first == 0 {
                Err(EpError::KernelFailed(
                    "injected column failure; supply valid projection weights".into(),
                ))
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert!(error.to_string().contains("injected column failure"));
        for rows in [0, 2] {
            assert!(
                dispatch_decoded_columns(&mut output[..3], rows, &|_, _| panic!(
                    "invalid columns must fail before callbacks"
                ))
                .is_err()
            );
        }
        dispatch_decoded_columns(&mut [], 0, &|_, _| panic!("empty dispatch")).unwrap();
    }

    #[test]
    fn operation_layout_checks_actual_pointer_alignment_and_complete_capacity() {
        #[repr(align(64))]
        struct Aligned([f32; 48]);
        let mut backing = Aligned([0.; 48]);
        let scratch = ProjectionScratch::test_binding(&mut backing.0[4..36]);
        assert!(scratch.fits(std::alloc::Layout::from_size_align(128, 16).unwrap()));
        assert!(!scratch.fits(std::alloc::Layout::from_size_align(64, 64).unwrap()));
        assert!(!scratch.fits(std::alloc::Layout::from_size_align(132, 4).unwrap()));
        assert!(scratch.fits(std::alloc::Layout::from_size_align(0, 64).unwrap()));
    }

    #[test]
    fn serial_projection_layout_uses_maximum_complete_phase() {
        let plan = DecodedProjectionPlan::new(
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(1).unwrap(),
        );
        let fc1 = plan.layout(3, 16, 32).unwrap();
        let fc2 = plan.layout(3, 32, 16).unwrap();
        assert_eq!(fc1.bytes(), (96 + 32) * 4);
        assert_eq!(fc2.bytes(), (48 + 64) * 4);
        let maximum = plan.maximum_layout(3, [(16, 32), (32, 16)]).unwrap();
        assert_eq!(maximum.size(), 128 * 4);
        assert_eq!(maximum.align(), 4);
        assert_eq!(plan.maximum_layout(3, []).unwrap().size(), 0);
        assert_eq!(
            plan.maximum_layout(0, [(16, 32), (32, 16)]).unwrap().size(),
            0
        );
    }

    #[test]
    fn composite_scratch_binds_disjoint_f32_regions_and_rejects_untyped_geometry() {
        let mut backing = [MaybeUninit::new(29.0f32); 16];
        let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 16 * 4);
        let layout = WorkspaceLayout::new([
            std::alloc::Layout::array::<f32>(4).unwrap(),
            std::alloc::Layout::array::<f32>(3).unwrap(),
        ])
        .unwrap();
        {
            // SAFETY: live aligned Host backing is exclusively lent to both regions.
            let [mut projection, mut gathered] =
                unsafe { ProjectionScratch::bind_layout("composite test", layout, Some(view)) }
                    .unwrap();
            assert_eq!(
                gathered
                    .gather_rows(&[1., 2., 3.], 3, [0].into_iter())
                    .unwrap(),
                &[1., 2., 3.]
            );
            projection.initialized_prefix(4).unwrap().fill(7.);
            assert_eq!(
                gathered.initialized_prefix(3).unwrap(),
                &[0.; 3],
                "a prefix copy does not initialize the entire owner"
            );
            assert_eq!(projection.initialized_prefix(4).unwrap(), &[7.; 4]);
        }
        // SAFETY: this fixture initialized the entire backing before binding.
        assert!(
            backing[7..]
                .iter()
                .all(|x| unsafe { x.assume_init() } == 29.)
        );
        let odd = WorkspaceLayout::new([std::alloc::Layout::array::<u8>(3).unwrap()]).unwrap();
        // SAFETY: backing accessibility/lifetime are valid; f32 geometry is checked by bind_layout.
        let error = unsafe { ProjectionScratch::bind_layout("odd region", odd, Some(view)) }
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("region 0") && error.contains("complete f32"),
            "{error}"
        );
        let byte_layout =
            WorkspaceLayout::new([std::alloc::Layout::array::<u8>(4).unwrap()]).unwrap();
        let misaligned = WorkspaceView::new(
            DevicePtrMut(view.ptr().0.cast::<u8>().wrapping_add(1).cast()),
            4,
        );
        // SAFETY: the live byte region is addressable; bind_layout must reject its f32 alignment.
        let error = unsafe {
            ProjectionScratch::bind_layout("misaligned region", byte_layout, Some(misaligned))
        }
        .err()
        .unwrap()
        .to_string();
        assert!(
            error.contains("region 0") && error.contains("aligned"),
            "{error}"
        );
    }

    #[test]
    fn gathered_projection_input_initializes_only_actual_rows_and_reuses_capacity() {
        let mut backing = [MaybeUninit::new(29.0f32); 16];
        let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 16 * 4);
        // SAFETY: the test exclusively lends live aligned Host storage.
        let mut scratch =
            unsafe { ProjectionScratch::bind("gather test", 16 * 4, Some(view)) }.unwrap();
        let input = [1., 2., 3., 4., 5., 6.];
        assert_eq!(
            scratch
                .gather_rows(&input, 2, [2, 0, 2].into_iter())
                .unwrap(),
            &[5., 6., 1., 2., 5., 6.]
        );
        assert_eq!(
            scratch.initialized_prefix, 0,
            "gather does not grant the lazy-clear proof"
        );
        assert_eq!(
            scratch.gather_rows(&input, 2, [1].into_iter()).unwrap(),
            &[3., 4.]
        );
        // SAFETY: the test initially filled every value; gathering only copies f32.
        let values: Vec<_> = scratch
            .storage
            .iter()
            .map(|x| unsafe { x.assume_init() })
            .collect();
        assert_eq!(&values[2..6], &[1., 2., 5., 6.]);
        assert!(values[6..].iter().all(|&x| x == 29.));
        assert!(
            scratch
                .gather_rows(&input, 2, [].into_iter())
                .unwrap()
                .is_empty()
        );
        assert!(
            scratch
                .gather_rows(&input, 0, [0].into_iter())
                .unwrap()
                .is_empty()
        );
        assert!(
            scratch
                .gather_rows(&input, 2, [3].into_iter())
                .unwrap_err()
                .to_string()
                .contains("row 3")
        );
        assert!(
            scratch
                .gather_rows(&input, 2, [usize::MAX].into_iter())
                .unwrap_err()
                .to_string()
                .contains("overflows")
        );
        assert!(
            scratch
                .gather_rows(&input, 2, [0; 9].into_iter())
                .unwrap_err()
                .to_string()
                .contains("workspace has 16")
        );
        // A partially written failure never grants a whole-lane proof. The
        // ordinary initialized path must still establish every remaining value.
        assert_eq!(scratch.initialized_prefix, 0);
        assert!(
            scratch
                .initialized_prefix(scratch.storage.len())
                .unwrap()
                .iter()
                .all(|&x| x == 0.)
        );
    }

    #[test]
    fn packed_byte_loan_invalidates_float_proof_and_short_loan_is_transactional() {
        let mut backing = [37.0f32; 8];
        let mut scratch = ProjectionScratch::test_binding(&mut backing);
        scratch.initialized_prefix(4).unwrap().fill(7.0);
        let message = scratch.byte_storage(33).unwrap_err().to_string();
        assert!(
            message.contains("33 bytes") && message.contains("32"),
            "{message}"
        );
        assert_eq!(scratch.initialized_prefix(4).unwrap(), &[7.0; 4]);
        // A partial float's bytes may become arbitrary or uninitialized. No
        // prior float proof may survive even a byte loan left partly unwritten.
        let bytes = scratch.byte_storage(5).unwrap();
        bytes[0].write(0xff);
        bytes[4] = MaybeUninit::uninit();
        assert_eq!(scratch.initialized_prefix, 0);
        assert_eq!(scratch.initialized_prefix(4).unwrap(), &[0.0; 4]);
        assert_eq!(
            scratch.storage[4..]
                .iter()
                .map(|n| unsafe { n.assume_init() })
                .collect::<Vec<_>>(),
            vec![37.0; 4]
        );
        scratch.initialized_prefix(4).unwrap().fill(9.0);
        assert!(scratch.byte_storage(0).unwrap().is_empty());
        assert_eq!(scratch.initialized_prefix, 0);
        assert_eq!(scratch.initialized_prefix(4).unwrap(), &[0.0; 4]);
    }

    #[test]
    fn scratch_initialization_extends_only_the_live_prefix_and_refusal_is_transactional() {
        let mut backing = [MaybeUninit::new(37.0f32); 32];
        let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 32 * 4);
        {
            // SAFETY: the exclusively borrowed backing is live aligned Host storage.
            let mut scratch =
                unsafe { ProjectionScratch::bind("prefix test", 32 * 4, Some(view)) }.unwrap();
            assert!(scratch.initialized_prefix(0).unwrap().is_empty());
            assert_eq!(scratch.initialized_prefix, 0);
            assert!(
                scratch
                    .storage
                    .iter()
                    .all(|x| unsafe { x.assume_init() } == 37.)
            );
            assert_eq!(scratch.initialized_prefix(4).unwrap(), &[0.; 4]);
            scratch.initialized_prefix(4).unwrap().fill(7.);
            assert_eq!(scratch.initialized_prefix(2).unwrap(), &[7.; 2]);
            assert_eq!(scratch.initialized_prefix, 4);
            assert_eq!(
                scratch.initialized_prefix(9).unwrap(),
                &[7., 7., 7., 7., 0., 0., 0., 0., 0.]
            );
            let before: Vec<_> = scratch
                .storage
                .iter()
                .map(|x| unsafe { x.assume_init() }.to_bits())
                .collect();
            let message = scratch.initialized_prefix(33).unwrap_err().to_string();
            assert!(
                message.contains("33 initialized f32 values")
                    && message.contains("workspace has 32"),
                "{message}"
            );
            assert_eq!(scratch.initialized_prefix, 9);
            assert_eq!(
                scratch
                    .storage
                    .iter()
                    .map(|x| unsafe { x.assume_init() }.to_bits())
                    .collect::<Vec<_>>(),
                before
            );
            assert_eq!(scratch.initialized_prefix(1).unwrap(), &[7.]);
            assert!(
                scratch.storage[9..]
                    .iter()
                    .all(|x| unsafe { x.assume_init() } == 37.)
            );
        }
        {
            // SAFETY: the previous owner and all its views have retired.
            let mut fresh =
                unsafe { ProjectionScratch::bind("new dispatch", 32 * 4, Some(view)) }.unwrap();
            assert_eq!(fresh.initialized_prefix, 0);
            assert_eq!(fresh.initialized_prefix(2).unwrap(), &[0.; 2]);
            assert!(
                fresh.storage[2..4]
                    .iter()
                    .all(|x| unsafe { x.assume_init() } == 7.)
            );
            assert!(
                fresh.storage[9..]
                    .iter()
                    .all(|x| unsafe { x.assume_init() } == 37.)
            );
        }
    }

    #[test]
    fn projection_prefix_tracks_actual_group_rows_and_survives_decoder_error() {
        let plan = DecodedProjectionPlan::new(
            NonZeroUsize::new(4).unwrap(),
            NonZeroUsize::new(4).unwrap(),
        );
        let elements = plan.layout(64, 32, 17).unwrap().bytes() / 4;
        let mut backing = vec![37.0f32; elements + 7];
        let mut scratch = ProjectionScratch::test_binding(&mut backing[..elements]);
        let mut peak = 0;
        for (rows, k, n) in [
            (1, 32, 17),
            (3, 32, 13),
            (2, 16, 17),
            (7, 32, 17),
            (0, 32, 17),
            (1, 32, 1),
            (2, 0, 17),
        ] {
            let count = plan.layout(rows, k, n).unwrap().bytes() / 4;
            peak = peak.max(count);
            let input = vec![0.25; rows * k];
            let bias = vec![0.5; n];
            let mut output = vec![f32::NAN; rows * n];
            if rows == 3 {
                let (columns, decoded) = plan.split_scratch(rows, k, n, &mut scratch).unwrap();
                let failure = plan
                    .project::<4, _>(
                        &input,
                        rows,
                        k,
                        n,
                        Some(&bias),
                        &mut output,
                        columns,
                        decoded,
                        || {
                            |_, _: &mut [f32]| {
                                Err(EpError::KernelFailed("injected decoder failure".into()))
                            }
                        },
                        |_, _, _, _, _, _| unreachable!("decoder must fail before projection"),
                    )
                    .unwrap_err();
                assert!(failure.to_string().contains("injected decoder failure"));
            }
            let (columns, decoded) = plan.split_scratch(rows, k, n, &mut scratch).unwrap();
            plan.project::<4, _>(
                &input,
                rows,
                k,
                n,
                Some(&bias),
                &mut output,
                columns,
                decoded,
                || {
                    |feature, row: &mut [f32]| {
                        row.fill((feature + 1) as f32);
                        Ok(())
                    }
                },
                |input, weights, target, rows, k, features| {
                    for f in 0..features {
                        for row in 0..rows {
                            let mut sum = 0.;
                            for p in 0..k {
                                sum += input[row * k + p] * weights[f * k + p];
                            }
                            target[f * rows + row] = sum;
                        }
                    }
                    Ok(())
                },
            )
            .unwrap();
            for row in output.chunks(n) {
                for (feature, &value) in row.iter().enumerate() {
                    assert_eq!(value, k as f32 * 0.25 * (feature + 1) as f32 + 0.5);
                }
            }
            assert_eq!(scratch.initialized_prefix, peak);
            assert!(
                peak < elements,
                "actual groups must use less than the declared whole-batch lane"
            );
            assert!(
                scratch.storage[peak..]
                    .iter()
                    .all(|x| unsafe { x.assume_init() } == 37.)
            );
        }
        assert!(backing[elements..].iter().all(|&x| x == 37.));
    }

    #[test]
    fn projection_scratch_is_lazy_once_per_dispatch_and_only_borrows_the_needed_prefix() {
        let mut backing = [MaybeUninit::new(37.0f32); 32];
        let view = WorkspaceView::new(
            DevicePtrMut(backing.as_mut_ptr().cast()),
            std::mem::size_of_val(&backing),
        );
        {
            // SAFETY: backing is exclusive Host storage, aligned and live until
            // the owner and all short projection borrows below are dropped.
            let mut scratch =
                unsafe { ProjectionScratch::bind("test projection binding", 16 * 4, Some(view)) }
                    .unwrap();
            assert_eq!(scratch.initialized_prefix, 0);
            assert_eq!(scratch.storage.len(), 16);
            // SAFETY: the test populated every MaybeUninit with 37.0.
            assert!(
                scratch
                    .storage
                    .iter()
                    .all(|value| unsafe { value.assume_init() } == 37.0),
                "binding must not clear dense-hit scratch"
            );
            assert!(
                scratch
                    .initialized_prefix(16)
                    .unwrap()
                    .iter()
                    .all(|&value| value.to_bits() == 0)
            );
            scratch
                .initialized_prefix(scratch.storage.len())
                .unwrap()
                .fill(19.0);
            assert!(
                scratch
                    .initialized_prefix(scratch.storage.len())
                    .unwrap()
                    .iter()
                    .all(|&value| value == 19.0),
                "a later FC must reuse initialized storage without resetting it"
            );
        }
        // SAFETY: all backing values were initialized by the test or owner.
        assert!(
            backing[16..]
                .iter()
                .all(|value| unsafe { value.assume_init() } == 37.0),
            "a larger pool slot's unused suffix must remain untouched"
        );
        {
            // A new dispatch must not inherit an initialization proof from an
            // unrelated kernel that may have used the pooled bytes in between.
            let mut scratch =
                unsafe { ProjectionScratch::bind("test projection binding", 16 * 4, Some(view)) }
                    .unwrap();
            assert!(
                scratch
                    .initialized_prefix(16)
                    .unwrap()
                    .iter()
                    .all(|&value| value.to_bits() == 0)
            );
        }
    }

    #[test]
    fn projection_scratch_rejects_invalid_layouts_and_accepts_empty_without_backing() {
        let mut backing = [0u64; 4];
        let ptr = backing.as_mut_ptr().cast();
        for (bytes, workspace) in [
            (3, None),
            (16, None),
            (16, Some(WorkspaceView::new(DevicePtrMut(ptr), 8))),
            (
                16,
                Some(WorkspaceView::new(
                    DevicePtrMut(ptr.cast::<u8>().wrapping_add(1).cast()),
                    16,
                )),
            ),
            (
                16,
                Some(WorkspaceView::new(
                    DevicePtrMut((usize::MAX - 7) as *mut _),
                    16,
                )),
            ),
        ] {
            // SAFETY: invalid views are rejected before dereferencing them.
            let error =
                unsafe { ProjectionScratch::bind("test projection binding", bytes, workspace) }
                    .err()
                    .expect("invalid workspace must be rejected");
            assert!(
                error.to_string().contains("test projection binding"),
                "{error}"
            );
        }
        // SAFETY: an empty owner dereferences no backing.
        let mut scratch = unsafe { ProjectionScratch::bind("empty", 0, None) }.unwrap();
        assert!(scratch.initialized_prefix(0).unwrap().is_empty());
    }

    #[test]
    fn projection_scratch_partitions_each_projection_prefix_without_aliasing() {
        for shards in [1, 4] {
            for tile in [1, 4] {
                let plan = DecodedProjectionPlan::new(
                    NonZeroUsize::new(shards).unwrap(),
                    NonZeroUsize::new(tile).unwrap(),
                );
                for rows in [0, 1, 3] {
                    for k in [0, 32] {
                        for n in [0, 1, 17] {
                            let layout = plan.layout(rows, k, n).unwrap();
                            let elements = layout.bytes() / 4;
                            let mut storage = vec![13.0f32; elements + 7];
                            let mut scratch = ProjectionScratch::test_binding(&mut storage);
                            let (columns, decoded) =
                                plan.split_scratch(rows, k, n, &mut scratch).unwrap();
                            assert_eq!(columns.len(), if rows > 1 && n > 1 { rows * n } else { 0 });
                            assert_eq!(columns.len() + decoded.len(), elements);
                            columns.fill(2.0);
                            decoded.fill(3.0);
                            assert!(columns.iter().all(|&value| value == 2.0));
                            assert!(storage[elements..].iter().all(|&value| value == 13.0));
                            if elements > 0 {
                                let error = plan
                                    .split_scratch(
                                        rows,
                                        k,
                                        n,
                                        &mut ProjectionScratch::test_binding(
                                            &mut storage[..elements - 1],
                                        ),
                                    )
                                    .unwrap_err();
                                assert!(
                                    error.to_string().contains("initialized scratch f32 values"),
                                    "{error}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod packed_byte_scratch_tests {
    use super::*;
    use onnx_runtime_ep_api::DevicePtrMut;
    #[test]
    fn odd_block_tail_is_initialized_and_float_byte_float_reuse_preserves_proof() {
        let mut backing = [MaybeUninit::new(91f32); 12];
        let view = WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), 48);
        {
            // SAFETY: live aligned Host backing is lent exclusively for this scope.
            let mut scratch =
                unsafe { ProjectionScratch::bind("packed-byte test", 48, Some(view)).unwrap() };
            let (columns, bytes) = scratch.split_initialized_bytes(2, 34).unwrap();
            assert_eq!(columns, [0.; 2]);
            assert_eq!(bytes, [0; 34]);
            bytes.fill(255);
            let floats = scratch.initialized_prefix(11).unwrap();
            assert!(floats[2..10].iter().all(|v| v.to_bits() == u32::MAX));
            assert_eq!(floats[10].to_bits(), u32::from_ne_bytes([255, 255, 0, 0]));
            assert!(scratch.zeroed_prefix(11).unwrap().iter().all(|&v| v == 0.));
        }
        // SAFETY: every value was initialized by the original fixture.
        assert_eq!(unsafe { backing[11].assume_init() }, 91.);
    }
    #[test]
    fn fresh_uninitialized_backing_and_failed_capacity_do_not_publish_invalid_views() {
        let mut fresh = [MaybeUninit::<f32>::uninit(); 9];
        let view = WorkspaceView::new(DevicePtrMut(fresh.as_mut_ptr().cast()), 36);
        {
            // SAFETY: valid exclusive aligned Host allocation, intentionally uninitialized.
            let mut scratch = unsafe {
                ProjectionScratch::bind("fresh packed-byte test", 36, Some(view)).unwrap()
            };
            let (_, bytes) = scratch.split_initialized_bytes(0, 34).unwrap();
            assert_eq!(bytes, [0; 34]);
            bytes.fill(7);
            assert_eq!(
                scratch.initialized_prefix(9).unwrap()[8].to_bits(),
                u32::from_ne_bytes([7, 7, 0, 0])
            );
        }
        let mut short = [31f32; 8];
        let mut scratch = ProjectionScratch::test_binding(&mut short);
        assert!(scratch.split_initialized_bytes(0, 34).is_err());

        assert_eq!(short, [31.; 8]);
    }
}
