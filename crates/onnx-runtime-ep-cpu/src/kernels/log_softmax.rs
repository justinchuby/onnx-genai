//! Numerically stable `LogSoftmax` with ONNX-versioned axis semantics.

use crate::dtype::{
    can_borrow_dense, output_direct_write_eligible, slice_byte_range, to_dense_f32_widen,
    to_dense_f32_widen_into, validate_f32_widen_input, write_dense_f32_narrow,
};
use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation, WorkspaceView,
};
use onnx_runtime_ir::Node;
use std::mem::MaybeUninit;

use super::check_arity;
use super::softmax_geometry::SoftmaxGeometry;

/// Element threshold above which multi-row `LogSoftmax` (`inner == 1`) fans out
/// across `task_runtime`, matching `SoftmaxKernel`.
const MIN_PARALLEL_LOG_SOFTMAX_ELEMENTS: usize = 16 * 1024;

/// Target per-task tile size in bytes for parallel `LogSoftmax`, matching
/// `SoftmaxKernel`'s `ROW_TILE_BYTES` so a threshold-sized tensor (`>= 16K`
/// elements) splits across multiple tasks instead of collapsing to 1 task.
const LOG_SOFTMAX_ROW_TILE_BYTES: usize = 32 * 1024;

#[cfg(any(test, not(miri)))]
fn log_softmax_parallel_min_rows(outer: usize, axis_dim: usize) -> Option<usize> {
    if outer < 2 || outer.saturating_mul(axis_dim) < MIN_PARALLEL_LOG_SOFTMAX_ELEMENTS {
        return None;
    }
    let min_rows =
        (LOG_SOFTMAX_ROW_TILE_BYTES / (axis_dim.max(1) * size_of::<f32>())).clamp(1, outer);
    (outer / min_rows >= 2).then_some(min_rows)
}

/// `LogSoftmax` kernel carrying its axis and whether it uses the pre-opset-13
/// coerce-to-2D definition.
pub struct LogSoftmaxKernel {
    axis: i64,
    coerce_2d: bool,
}

/// Factory for opset ≥13, where the default axis is -1 and normalization is
/// performed across the one selected axis.
pub struct LogSoftmaxFactory;

/// Factory for opset ≤12, where the default axis is 1 and the trailing axes are
/// flattened into a single row dimension.
pub struct LogSoftmaxLegacyFactory;

impl KernelFactory for LogSoftmaxFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(LogSoftmaxKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1),
            coerce_2d: false,
        }))
    }
}

impl KernelFactory for LogSoftmaxLegacyFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(LogSoftmaxKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(1),
            coerce_2d: true,
        }))
    }
}

fn log_softmax_row_uninit(src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: `src` and `dst` are disjoint slices of identical length `src.len()`.
    // `log_softmax_row_core` writes every destination lane without reading `dst`.
    unsafe {
        super::softmax::log_softmax_row_core(
            src.as_ptr(),
            dst.as_mut_ptr().cast::<f32>(),
            src.len(),
        );
    }
}

fn log_softmax_rows_in_place(
    data: &mut [f32],
    #[cfg_attr(miri, allow(unused_variables))] outer: usize,
    axis_dim: usize,
) {
    #[cfg(not(miri))]
    if let Some(min_rows) = log_softmax_parallel_min_rows(outer, axis_dim)
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        crate::task_runtime::chunk_runs_mut(data, axis_dim, min_rows, |_, run| {
            let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
            for row in run.chunks_exact_mut(axis_dim) {
                let ptr = row.as_mut_ptr();
                // SAFETY: exact in-place row slice of length `axis_dim`.
                unsafe {
                    super::softmax::log_softmax_row_core(ptr.cast_const(), ptr, axis_dim);
                }
            }
        });
        return;
    }
    for row in data.chunks_exact_mut(axis_dim) {
        let ptr = row.as_mut_ptr();
        // SAFETY: exact in-place row slice of length `axis_dim`.
        unsafe {
            super::softmax::log_softmax_row_core(ptr.cast_const(), ptr, axis_dim);
        }
    }
}

const STRIDED_COL_TILE: usize = 128;

fn log_softmax_strided_tile_uninit(
    x: &[f32],
    out: &mut [MaybeUninit<f32>],
    slab_base: usize,
    col: usize,
    w: usize,
    axis_dim: usize,
    inner: usize,
) {
    debug_assert!(w <= STRIDED_COL_TILE);
    let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
    let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
    let max_s = &mut max_tile[..w];
    let sum_s = &mut sum_tile[..w];

    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &x[off..off + w];
        for (m, &v) in max_s.iter_mut().zip(row) {
            *m = m.max(v);
        }
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &x[off..off + w];
        for ((s, &v), &m) in sum_s.iter_mut().zip(row).zip(max_s.iter()) {
            *s += (v - m).exp();
        }
    }
    let mut log_sum_tile = [0.0f32; STRIDED_COL_TILE];
    let log_sum_s = &mut log_sum_tile[..w];
    for (ls, &s) in log_sum_s.iter_mut().zip(sum_s.iter()) {
        *ls = s.ln();
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &x[off..off + w];
        let out_row = &mut out[off..off + w];
        for ((slot, &v), (&m, &ls)) in out_row
            .iter_mut()
            .zip(row)
            .zip(max_s.iter().zip(log_sum_s.iter()))
        {
            slot.write((v - m) - ls);
        }
    }
}

fn log_softmax_strided_tile_in_place(
    out: &mut [f32],
    slab_base: usize,
    col: usize,
    w: usize,
    axis_dim: usize,
    inner: usize,
) {
    debug_assert!(w <= STRIDED_COL_TILE);
    let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
    let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
    let max_s = &mut max_tile[..w];
    let sum_s = &mut sum_tile[..w];

    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &out[off..off + w];
        for (m, &v) in max_s.iter_mut().zip(row) {
            *m = m.max(v);
        }
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &out[off..off + w];
        for ((s, &v), &m) in sum_s.iter_mut().zip(row).zip(max_s.iter()) {
            *s += (v - m).exp();
        }
    }
    let mut log_sum_tile = [0.0f32; STRIDED_COL_TILE];
    let log_sum_s = &mut log_sum_tile[..w];
    for (ls, &s) in log_sum_s.iter_mut().zip(sum_s.iter()) {
        *ls = s.ln();
    }
    for a in 0..axis_dim {
        let off = slab_base + a * inner + col;
        let row = &mut out[off..off + w];
        for (slot, (&m, &ls)) in row.iter_mut().zip(max_s.iter().zip(log_sum_s.iter())) {
            *slot = (*slot - m) - ls;
        }
    }
}

fn log_softmax_slices_uninit(
    x: &[f32],
    out: &mut [MaybeUninit<f32>],
    outer: usize,
    axis_dim: usize,
    inner: usize,
) {
    if inner == 1 {
        #[cfg(not(miri))]
        if let Some(min_rows) = log_softmax_parallel_min_rows(outer, axis_dim)
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            crate::task_runtime::chunk_runs_mut(out, axis_dim, min_rows, |first, run| {
                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                for (offset, out_row) in run.chunks_exact_mut(axis_dim).enumerate() {
                    let base = (first + offset) * axis_dim;
                    log_softmax_row_uninit(&x[base..base + axis_dim], out_row);
                }
            });
            return;
        }
        for (src_row, out_row) in x.chunks_exact(axis_dim).zip(out.chunks_exact_mut(axis_dim)) {
            log_softmax_row_uninit(src_row, out_row);
        }
        return;
    }

    let slab_len = axis_dim * inner;
    let tiles_per_outer = inner.div_ceil(STRIDED_COL_TILE);
    #[cfg(not(miri))]
    {
        let total_elems = outer.saturating_mul(slab_len);
        let total_tiles = outer.saturating_mul(tiles_per_outer);
        if total_tiles >= 2
            && total_elems >= MIN_PARALLEL_LOG_SOFTMAX_ELEMENTS
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let tile_bytes = axis_dim
                .saturating_mul(inner.min(STRIDED_COL_TILE))
                .saturating_mul(size_of::<f32>())
                .max(1);
            let min_tiles = (LOG_SOFTMAX_ROW_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let x_sync = crate::strided::SyncConstPtr(x.as_ptr());
                let out_sync = crate::strided::SyncMutPtr(out.as_mut_ptr());
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let xp = x_sync.as_ptr();
                    let op = out_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * STRIDED_COL_TILE;
                        let w = (inner - col).min(STRIDED_COL_TILE);
                        let slab_base = o * slab_len;
                        // SAFETY: `(o, col..col+w)` tiles partition `out` disjointly across
                        // workers within `0..outer * slab_len`.
                        unsafe {
                            let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
                            let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
                            let max_s = &mut max_tile[..w];
                            let sum_s = &mut sum_tile[..w];
                            for a in 0..axis_dim {
                                let row = std::slice::from_raw_parts(
                                    xp.add(slab_base + a * inner + col),
                                    w,
                                );
                                for (m, &v) in max_s.iter_mut().zip(row) {
                                    *m = m.max(v);
                                }
                            }
                            for a in 0..axis_dim {
                                let row = std::slice::from_raw_parts(
                                    xp.add(slab_base + a * inner + col),
                                    w,
                                );
                                for ((s, &v), &m) in sum_s.iter_mut().zip(row).zip(max_s.iter()) {
                                    *s += (v - m).exp();
                                }
                            }
                            let mut log_sum_tile = [0.0f32; STRIDED_COL_TILE];
                            let log_sum_s = &mut log_sum_tile[..w];
                            for (ls, &s) in log_sum_s.iter_mut().zip(sum_s.iter()) {
                                *ls = s.ln();
                            }
                            for a in 0..axis_dim {
                                let off = slab_base + a * inner + col;
                                let row = std::slice::from_raw_parts(xp.add(off), w);
                                let out_row = std::slice::from_raw_parts_mut(op.add(off), w);
                                for ((slot, &v), (&m, &ls)) in out_row
                                    .iter_mut()
                                    .zip(row)
                                    .zip(max_s.iter().zip(log_sum_s.iter()))
                                {
                                    slot.write((v - m) - ls);
                                }
                            }
                        }
                    }
                });
                return;
            }
        }
    }
    for o in 0..outer {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * STRIDED_COL_TILE;
            let w = (inner - col).min(STRIDED_COL_TILE);
            log_softmax_strided_tile_uninit(x, out, slab_base, col, w, axis_dim, inner);
        }
    }
}

/// Write `x - logsumexp(x)` over strided reduction slices in place.
/// When `inner == 1` (contiguous last-axis rows), dispatches to the vectorized
/// and optionally parallelized row kernel shared with `log_softmax_slices_uninit`.
fn log_softmax_slices_in_place(out: &mut [f32], outer: usize, axis_dim: usize, inner: usize) {
    if inner == 1 {
        log_softmax_rows_in_place(out, outer, axis_dim);
        return;
    }

    let slab_len = axis_dim * inner;
    let tiles_per_outer = inner.div_ceil(STRIDED_COL_TILE);
    #[cfg(not(miri))]
    {
        let total_elems = outer.saturating_mul(slab_len);
        let total_tiles = outer.saturating_mul(tiles_per_outer);
        if total_tiles >= 2
            && total_elems >= MIN_PARALLEL_LOG_SOFTMAX_ELEMENTS
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let tile_bytes = axis_dim
                .saturating_mul(inner.min(STRIDED_COL_TILE))
                .saturating_mul(size_of::<f32>())
                .max(1);
            let min_tiles = (LOG_SOFTMAX_ROW_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let out_sync = crate::strided::SyncMutPtr(out.as_mut_ptr());
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let op = out_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * STRIDED_COL_TILE;
                        let w = (inner - col).min(STRIDED_COL_TILE);
                        let slab_base = o * slab_len;
                        // SAFETY: `(o, col..col+w)` tiles partition `out` disjointly across
                        // workers within `0..outer * slab_len`.
                        unsafe {
                            let mut max_tile = [f32::NEG_INFINITY; STRIDED_COL_TILE];
                            let mut sum_tile = [0.0f32; STRIDED_COL_TILE];
                            let max_s = &mut max_tile[..w];
                            let sum_s = &mut sum_tile[..w];
                            for a in 0..axis_dim {
                                let row = std::slice::from_raw_parts(
                                    op.add(slab_base + a * inner + col),
                                    w,
                                );
                                for (m, &v) in max_s.iter_mut().zip(row) {
                                    *m = m.max(v);
                                }
                            }
                            for a in 0..axis_dim {
                                let row = std::slice::from_raw_parts(
                                    op.add(slab_base + a * inner + col),
                                    w,
                                );
                                for ((s, &v), &m) in sum_s.iter_mut().zip(row).zip(max_s.iter()) {
                                    *s += (v - m).exp();
                                }
                            }
                            let mut log_sum_tile = [0.0f32; STRIDED_COL_TILE];
                            let log_sum_s = &mut log_sum_tile[..w];
                            for (ls, &s) in log_sum_s.iter_mut().zip(sum_s.iter()) {
                                *ls = s.ln();
                            }
                            for a in 0..axis_dim {
                                let off = slab_base + a * inner + col;
                                let row = std::slice::from_raw_parts_mut(op.add(off), w);
                                for (slot, (&m, &ls)) in
                                    row.iter_mut().zip(max_s.iter().zip(log_sum_s.iter()))
                                {
                                    *slot = (*slot - m) - ls;
                                }
                            }
                        }
                    }
                });
                return;
            }
        }
    }
    for o in 0..outer {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * STRIDED_COL_TILE;
            let w = (inner - col).min(STRIDED_COL_TILE);
            log_softmax_strided_tile_in_place(out, slab_base, col, w, axis_dim, inner);
        }
    }
}

impl LogSoftmaxKernel {
    fn geometry(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<SoftmaxGeometry> {
        SoftmaxGeometry::new("LogSoftmax", self.axis, self.coerce_2d, inputs, outputs)
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        check_arity("LogSoftmax", inputs, outputs, 1, 1, 1)?;
        if outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "LogSoftmax: provide exactly one Y output, got {} slots",
                outputs.len()
            )));
        }
        let input = TensorMetadata::new(inputs[0].dtype, inputs[0].shape, !inputs[0].is_absent());
        let geometry = self.geometry(&[input], &[OutputMetadata::from_view(&outputs[0])])?;
        validate_f32_widen_input("LogSoftmax", &inputs[0]).map_err(|error| EpError::KernelFailed(format!("LogSoftmax: X view is invalid: {error}; bind a valid floating Host-accessible input view")))?;
        outputs[0].validate().map_err(|error| {
            EpError::KernelFailed(format!(
                "LogSoftmax: Y view is invalid: {error}; bind valid Host-accessible output storage"
            ))
        })?;
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "LogSoftmax: Y on {:?} is not Host-accessible; explicitly transfer it before CPU execution",
                outputs[0].device
            )));
        }
        // Validate workspace geometry up front before reading inputs or touching outputs.
        geometry.workspace.validate_binding(workspace)?;
        if geometry.count == 0 {
            return Ok(());
        }
        if can_borrow_dense::<f32>(&inputs[0]) {
            let x = to_dense_f32_widen("LogSoftmax", &inputs[0])?;
            let x_range = slice_byte_range(&x);
            if output_direct_write_eligible(
                &outputs[0],
                geometry.count,
                std::slice::from_ref(&x_range),
            ) {
                // SAFETY: `output_direct_write_eligible` proved `outputs[0]` is a
                // contiguous, aligned, Host-accessible Float32 buffer of
                // `geometry.count` elements disjoint from `x`. Writing through
                // `&mut [MaybeUninit<f32>]` stays sound on uninitialized outputs.
                let out = unsafe {
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<MaybeUninit<f32>>(),
                        geometry.count,
                    )
                };
                log_softmax_slices_uninit(&x, out, geometry.outer, geometry.width, geometry.inner);
                return Ok(());
            }
        }
        // SAFETY: synchronous CPU execution owns exclusive live Host scratch,
        // disjoint from tensors. The shared helper validates and initializes it.
        unsafe {
            geometry.workspace.with_buffers(workspace, |[y]| {
                if can_borrow_dense::<f32>(&inputs[0]) {
                    // Keep the existing zero-copy source path. Y is exclusive
                    // workspace, disjoint from X even when the real output aliases X.
                    let x = to_dense_f32_widen("LogSoftmax", &inputs[0])?;
                    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`,
                    // and `log_softmax_slices_uninit` writes every slot.
                    let y_uninit = std::slice::from_raw_parts_mut(
                        y.as_mut_ptr().cast::<MaybeUninit<f32>>(),
                        y.len(),
                    );
                    log_softmax_slices_uninit(
                        &x,
                        y_uninit,
                        geometry.outer,
                        geometry.width,
                        geometry.inner,
                    );
                } else {
                    // Snapshot every source value before reducing or publishing.
                    // Conversion retains its existing ISA paths and f64->f32 semantics.
                    to_dense_f32_widen_into("LogSoftmax", &inputs[0], y)?;
                    if output_direct_write_eligible(&outputs[0], geometry.count, &[]) {
                        // SAFETY: `outputs[0]` is disjoint from exclusive workspace `y`,
                        // aligned, contiguous Host f32, and `&mut [MaybeUninit<f32>]`
                        // stays sound on uninitialized outputs.
                        let out = std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<MaybeUninit<f32>>(),
                            geometry.count,
                        );
                        log_softmax_slices_uninit(
                            y,
                            out,
                            geometry.outer,
                            geometry.width,
                            geometry.inner,
                        );
                        return Ok(());
                    }
                    log_softmax_slices_in_place(y, geometry.outer, geometry.width, geometry.inner);
                }
                // Finish all reads before publishing, preserving overlapping X/Y.
                write_dense_f32_narrow("LogSoftmax", &mut outputs[0], y)
            })
        }
    }
}

impl Kernel for LogSoftmaxKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(
            self.geometry(inputs, outputs)?.workspace.requirement(),
        ))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};

    fn run(axis: i64, coerce_2d: bool, x: &Owned, out: &mut Owned) {
        LogSoftmaxKernel { axis, coerce_2d }
            .execute_prepared(&[x.view()], &mut [out.view_mut()])
            .unwrap();
    }

    fn approx(got: &[f32], expected: &[f32]) {
        assert_eq!(got.len(), expected.len());
        for (&actual, &want) in got.iter().zip(expected) {
            assert!((actual - want).abs() < 1e-6, "{got:?} vs {expected:?}");
        }
    }

    #[test]
    fn log_softmax_opset13_last_axis_has_expected_values_and_normalizes() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        run(-1, false, &x, &mut out);
        let expected = [-2.407_606, -1.407_606, -0.407_605_95];
        let result = out.to_f32();
        approx(&result[..3], &expected);
        approx(&result[3..], &expected);
        for row in result.as_chunks::<3>().0 {
            assert!((row.iter().map(|v| v.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn log_softmax_opset11_axis_one_coerces_trailing_dimensions() {
        let x = Owned::f32(&[2, 2, 2], &[1., 2., 3., 4., 1., 2., 3., 4.]);
        let mut legacy = Owned::zeros_f32(&[2, 2, 2]);
        let mut modern = Owned::zeros_f32(&[2, 2, 2]);
        run(1, true, &x, &mut legacy);
        run(1, false, &x, &mut modern);
        // Legacy treats each [2,2] block as one 4-element row.
        approx(
            &legacy.to_f32()[..4],
            &[-3.440_189_6, -2.440_189_6, -1.440_189_7, -0.440_189_7],
        );
        // Opset 13 reduces only axis 1, leaving the final dimension independent.
        approx(
            &modern.to_f32()[..4],
            &[-2.126_928, -2.126_928, -0.126_928_05, -0.126_928_05],
        );
    }

    #[test]
    fn log_softmax_is_translation_invariant_for_large_logits() {
        let small = Owned::f32(&[2], &[0., 1.]);
        let shifted = Owned::f32(&[2], &[1_000_000., 1_000_001.]);
        let equal_large = Owned::f32(&[2], &[1e10, 1e10]);
        let mut small_out = Owned::zeros_f32(&[2]);
        let mut shifted_out = Owned::zeros_f32(&[2]);
        let mut equal_large_out = Owned::zeros_f32(&[2]);

        run(-1, false, &small, &mut small_out);
        run(-1, false, &shifted, &mut shifted_out);
        run(-1, false, &equal_large, &mut equal_large_out);

        approx(&shifted_out.to_f32(), &small_out.to_f32());
        approx(&equal_large_out.to_f32(), &[-core::f32::consts::LN_2; 2]);
        for output in [&shifted_out, &equal_large_out] {
            assert!((output.to_f32().iter().map(|v| v.exp()).sum::<f32>() - 1.0).abs() < 1e-6);
        }
    }
    #[test]
    fn log_softmax_bf16_matches_widened_f32_reference() {
        let values = [-10.0, 0.0, 1.0, 80.0, -80.0, 2.0];
        let x = Owned::bf16(&[2, 3], &values);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 3]);
        run(-1, false, &x, &mut out);
        let rounded = x.to_bf16_as_f32();
        let mut reference = rounded.clone();
        log_softmax_slices_in_place(&mut reference, 2, 3, 1);
        let expected: Vec<_> = reference
            .into_iter()
            .map(half::bf16::from_f32)
            .map(half::bf16::to_f32)
            .collect();
        assert_eq!(out.to_bf16_as_f32(), expected);
    }
    #[test]
    fn workspace_checks_geometry_capacity_and_empty_shapes() {
        use onnx_runtime_ir::DataType;
        for coerce_2d in [false, true] {
            let k = LogSoftmaxKernel { axis: 1, coerce_2d };
            let input = [TensorMetadata::new(DataType::Float32, &[2, 3, 4], true)];
            let out = OutputMetadata::tensor(DataType::Float32, &[2, 3, 4]);
            let request = k
                .workspace_requirement(&input, std::slice::from_ref(&out))
                .unwrap()
                .require_ready()
                .unwrap();
            assert_eq!(request.capacity.minimum(), 96);
            assert_eq!(
                request.lifetime,
                onnx_runtime_ep_api::WorkspaceLifetime::StepScoped
            );
            assert_eq!(
                k.workspace_requirement(
                    &input,
                    &[OutputMetadata::Unresolved {
                        dtype: DataType::Float32
                    }]
                )
                .unwrap()
                .require_ready()
                .unwrap()
                .capacity
                .minimum(),
                96
            );
            for bad in [
                vec![],
                vec![OutputMetadata::Absent],
                vec![OutputMetadata::tensor(DataType::Float32, &[24])],
                vec![OutputMetadata::tensor(DataType::Int32, &[2, 3, 4])],
                vec![out.clone(), out.clone()],
            ] {
                assert!(
                    k.workspace_requirement(&input, &bad)
                        .unwrap_err()
                        .to_string()
                        .contains("LogSoftmax")
                );
            }
            for shape in [&[0, 3, 4][..], &[2, 0, 4], &[2, 3, 0]] {
                let x = Owned::f32(shape, &[]);
                let mut y = Owned::zeros_f32(shape);
                assert_eq!(
                    k.workspace_requirement(
                        &[TensorMetadata::new(DataType::Float32, shape, true)],
                        &[OutputMetadata::tensor(DataType::Float32, shape)]
                    )
                    .unwrap()
                    .require_ready()
                    .unwrap()
                    .capacity
                    .minimum(),
                    0
                );
                k.execute(&[x.view()], &mut [y.view_mut()]).unwrap();
            }
            let shape = [0, usize::MAX, 2];
            assert!(
                k.workspace_requirement(
                    &[TensorMetadata::new(DataType::Float32, &shape, true)],
                    &[OutputMetadata::tensor(DataType::Float32, &shape)]
                )
                .unwrap_err()
                .to_string()
                .contains("overflow")
            );
            let shape = [isize::MAX as usize / 4 + 1];
            let k = LogSoftmaxKernel { axis: 0, coerce_2d };
            assert!(
                k.workspace_requirement(
                    &[TensorMetadata::new(DataType::Float32, &shape, true)],
                    &[OutputMetadata::tensor(DataType::Float32, &shape)]
                )
                .is_err()
            );
            for axis in [i64::MIN, -4, 3, i64::MAX] {
                assert!(
                    LogSoftmaxKernel { axis, coerce_2d }
                        .workspace_requirement(&input, std::slice::from_ref(&out))
                        .unwrap_err()
                        .to_string()
                        .contains("axis")
                );
            }
        }
    }

    #[test]
    fn workspace_refusal_precedes_writes_and_fresh_storage_is_initialized() {
        use onnx_runtime_ep_api::DevicePtrMut;
        let k = LogSoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        };
        let x = Owned::f32(&[2, 3], &[1., 2., 3., -2., -1., 4.]);
        let mut y = Owned::f32(&[2, 3], &[-123.; 6]);
        let mut storage = [0x7fc01234u32; 8];
        let pointer = unsafe { storage.as_mut_ptr().add(1).cast::<u8>() };
        for ws in [
            None,
            Some(WorkspaceView::new(DevicePtrMut(pointer.cast()), 23)),
            Some(WorkspaceView::new(
                DevicePtrMut(unsafe { pointer.add(1).cast() }),
                24,
            )),
        ] {
            let error = k
                .execute_in_context(
                    &[x.view()],
                    &mut [y.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(ws, None),
                )
                .unwrap_err();
            assert!(error.to_string().contains("workspace"), "{error}");
            assert_eq!(y.to_f32(), [-123.; 6]);
            assert_eq!(storage, [0x7fc01234; 8]);
        }
        k.execute_in_context(
            &[x.view()],
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                Some(WorkspaceView::new(DevicePtrMut(pointer.cast()), 24)),
                None,
            ),
        )
        .unwrap();
        assert_eq!(storage[0], 0x7fc01234);
        assert_eq!(storage[7], 0x7fc01234);
        let expected = y.to_f32();
        let mut fresh = [std::mem::MaybeUninit::<f32>::uninit(); 6];
        k.execute_in_context(
            &[x.view()],
            &mut [y.view_mut()],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                Some(WorkspaceView::new(
                    DevicePtrMut(fresh.as_mut_ptr().cast()),
                    24,
                )),
                None,
            ),
        )
        .unwrap();
        assert_eq!(y.to_f32(), expected);
    }

    #[test]
    fn both_opset_semantics_and_axis_spellings_match_independent_f64_coordinates() {
        let values = (0..24)
            .map(|i| (i as f32 * 0.2).sin() * 4.)
            .collect::<Vec<_>>();
        let x = Owned::f32(&[2, 3, 4], &values);
        for legacy in [false, true] {
            for axis in 0..3 {
                for negative in [false, true] {
                    let mut y = Owned::zeros_f32(&[2, 3, 4]);
                    run(
                        if negative {
                            axis as i64 - 3
                        } else {
                            axis as i64
                        },
                        legacy,
                        &x,
                        &mut y,
                    );
                    let actual = y.to_f32();
                    for flat in 0..24 {
                        let coords = [flat / 12, (flat / 4) % 3, flat % 4];
                        let same_group = |other: usize| {
                            let c = [other / 12, (other / 4) % 3, other % 4];
                            (0..3).all(|d| d == axis || (legacy && d > axis) || coords[d] == c[d])
                        };
                        let max = (0..24)
                            .filter(|&j| same_group(j))
                            .map(|j| f64::from(values[j]))
                            .fold(f64::NEG_INFINITY, f64::max);
                        let sum = (0..24)
                            .filter(|&j| same_group(j))
                            .map(|j| (f64::from(values[j]) - max).exp())
                            .sum::<f64>();
                        let expected = f64::from(values[flat]) - max - sum.ln();
                        assert!(
                            (f64::from(actual[flat]) - expected).abs() < 2e-6,
                            "legacy={legacy} axis={axis} flat={flat}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn overlapping_input_output_and_strided_half_storage_preserve_values() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId};
        let values = [1., 2., 3., 4., 5., 6.];
        let x = Owned::f32(&[2, 3], &values);
        let mut y = Owned::zeros_f32(&[2, 3]);
        run(1, false, &x, &mut y);
        let mut shared = values;
        let pointer = shared.as_mut_ptr();
        let input = TensorView::new(
            DevicePtr(pointer.cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let output = TensorMut::new(
            DevicePtrMut(pointer.cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        LogSoftmaxKernel {
            axis: 1,
            coerce_2d: false,
        }
        .execute_prepared(&[input], &mut [output])
        .unwrap();
        assert_eq!(shared.as_slice(), y.to_f32());
        let padded = values
            .into_iter()
            .flat_map(|x| [x, 123.])
            .collect::<Vec<_>>();
        let x = Owned::f16(&[12], &padded).with_view(&[2, 3], &[6, 2]);
        let mut out = Owned::f16(&[12], &[-123.; 12]).with_view(&[2, 3], &[6, 2]);
        run(1, false, &x, &mut out);
        let physical = out.to_f16_as_f32();
        for (i, expected) in y.to_f32().iter().enumerate() {
            assert_eq!(physical[2 * i], half::f16::from_f32(*expected).to_f32());
            assert_eq!(physical[2 * i + 1], -123.);
        }
        let x = Owned::f64(&[2, 3], &values.map(f64::from));
        let mut out = Owned::zeros(DataType::Float64, &[2, 3]);
        run(1, false, &x, &mut out);
        assert_eq!(
            out.to_f64(),
            y.to_f32()
                .iter()
                .copied()
                .map(f64::from)
                .collect::<Vec<_>>()
        );
    }
    #[test]
    fn widened_snapshot_finishes_before_shifted_overlapping_output_is_published() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId};
        for values in [
            [1., -2., 3., -4., 5., -6.],
            [f32::NEG_INFINITY, 0., 1., -0., f32::NAN, f32::INFINITY],
        ] {
            for legacy in [false, true] {
                for axis in [0, 1] {
                    let source = Owned::f32(&[2, 3], &values);
                    let mut expected = Owned::zeros_f32(&[2, 3]);
                    run(axis, legacy, &source, &mut expected);
                    for destination in [0, 6] {
                        let mut storage = [123f32; 16];
                        for (i, &value) in values.iter().enumerate() {
                            storage[1 + 2 * i] = value;
                        }
                        let before = storage.map(f32::to_bits);
                        let pointer = storage.as_mut_ptr();
                        let mut x = TensorView::new(
                            DevicePtr(pointer.cast()),
                            DataType::Float32,
                            &[2, 3],
                            &[6, 2],
                            DeviceId::cpu(),
                        );
                        x.byte_offset = size_of::<f32>();
                        let mut y = TensorMut::new(
                            DevicePtrMut(pointer.cast()),
                            DataType::Float32,
                            &[2, 3],
                            &[3, 1],
                            DeviceId::cpu(),
                        );
                        y.byte_offset = destination * size_of::<f32>();
                        LogSoftmaxKernel {
                            axis,
                            coerce_2d: legacy,
                        }
                        .execute_prepared(&[x], &mut [y])
                        .unwrap();
                        for (actual, want) in storage[destination..destination + 6]
                            .iter()
                            .zip(expected.to_f32())
                        {
                            assert_eq!(actual.to_bits(), want.to_bits());
                        }
                        for i in 0..16 {
                            if !(destination..destination + 6).contains(&i) {
                                assert_eq!(storage[i].to_bits(), before[i]);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn governed_logsoftmax_staging_reuses_one_lane_without_warm_issuer_callbacks() {
        use crate::kernels::testutil::RecordingGovernor;
        use onnx_runtime_ep_api::ExecutionProvider;
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{
            HolderId, HostWorkspacePool, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        let books = Arc::new(RecordingGovernor::new_host(32));
        let manager = ProcessMemoryManager::new().unwrap();
        let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
        let resources = crate::CpuMemoryResources::new(
            books.weight_memory(HolderId::new(13)),
            Default::default(),
        )
        .unwrap()
        .with_workspace_pool(pool.clone())
        .unwrap();
        let provider = crate::CpuExecutionProvider::initialized_with_resources(resources).unwrap();
        let kernel = LogSoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        };
        let x = Owned::f32(&[2, 4], &[1., 2., 3., 4., 2., 4., 6., 8.]);
        let inputs = [x.view()];
        let meta = [TensorMetadata::new(inputs[0].dtype, inputs[0].shape, true)];
        let mut y = Owned::zeros_f32(&[2, 4]);
        let outputs = [OutputMetadata::tensor(
            onnx_runtime_ir::DataType::Float32,
            &[2, 4],
        )];
        let request = kernel
            .workspace_requirement(&meta, &outputs)
            .unwrap()
            .require_ready()
            .unwrap();
        assert_eq!(request.capacity.minimum(), 32);
        let first = provider
            .allocate_workspace(
                onnx_runtime_ep_api::CapacityRange::exact(32),
                request.alignment,
                request.role(),
            )
            .unwrap();
        let identity = first.managed_owner().unwrap().identity();
        assert!(
            provider
                .allocate_workspace(
                    onnx_runtime_ep_api::CapacityRange::exact(32),
                    request.alignment,
                    request.role()
                )
                .is_err(),
            "active capacity cannot fund a concurrent execution"
        );
        provider.deallocate_workspace(first).unwrap();
        let before = (books.claims(), books.releases());
        drop(
            books
                .reserve(Tier::Host, 0, request.role(), HolderId::new(99))
                .unwrap(),
        );
        books.probe_zero_release();
        assert_eq!(
            (books.claims(), books.releases()),
            (before.0 + 1, before.1 + 1)
        );
        let calls = (books.claims(), books.releases());
        for _ in 0..4096 {
            let request = kernel
                .workspace_requirement_for_execution(&inputs, &[], &meta, &outputs, None)
                .unwrap()
                .require_ready()
                .unwrap();
            let mut allocation = provider
                .allocate_workspace(
                    onnx_runtime_ep_api::CapacityRange::exact(
                        (request.capacity.minimum() as usize) as u64,
                    ),
                    request.alignment,
                    request.role(),
                )
                .unwrap();
            assert_eq!(allocation.managed_owner().unwrap().identity(), identity);
            let workspace = WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(allocation.as_mut_ptr()),
                allocation.len(),
            );
            kernel
                .execute_in_context(
                    &inputs,
                    &mut [y.view_mut()],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(workspace),
                        None,
                    ),
                )
                .unwrap();
            provider.deallocate_workspace(allocation).unwrap();
        }
        assert_eq!(
            (books.claims(), books.releases()),
            calls,
            "including zero-byte callbacks"
        );
        assert_eq!(books.used(Tier::Host), 32);
        for row in y.to_f32().chunks_exact(4) {
            assert!((row.iter().map(|v| v.exp()).sum::<f32>() - 1.).abs() < 1e-6);
        }
        pool.trim_idle(32).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn invalid_views_are_rejected_before_staging_or_output_writes() {
        use onnx_runtime_ep_api::DevicePtrMut;
        use onnx_runtime_ir::DeviceId;
        let kernel = LogSoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        };
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut y = Owned::f32(&[2, 3], &[-123.; 6]);
        let mut backing = [0x7fc01234u32; 6];
        for case in 0..6 {
            let mut input = x.view();
            let mut output = y.view_mut();
            match case {
                0 => input.strides = &[],
                1 => input.byte_offset = usize::MAX,
                2 => input.device = DeviceId::cuda(0),
                3 => output.strides = &[],
                4 => output.byte_offset = usize::MAX,
                _ => output.device = DeviceId::cuda(0),
            }
            let error = kernel
                .execute_in_context(
                    &[input],
                    &mut [output],
                    onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                        Some(WorkspaceView::new(
                            DevicePtrMut(backing.as_mut_ptr().cast()),
                            24,
                        )),
                        None,
                    ),
                )
                .unwrap_err();
            assert!(
                error.to_string().contains("LogSoftmax"),
                "case {case}: {error}"
            );
            assert_eq!(y.to_f32(), [-123.; 6]);
            assert_eq!(backing, [0x7fc01234; 6]);
        }
    }

    #[test]
    fn log_softmax_direct_write_accepts_uninitialized_output_and_leaves_workspace_untouched() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId};

        let x_data: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.25).collect();
        let shape = [4, 6];
        let strides = [6i64, 1];
        let x_view = TensorView::new(
            DevicePtr(x_data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); 24];
        let out_view = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let poison = 0x7fc0_beef_u32;
        let mut ws_backing = vec![poison; 24];
        let ws = WorkspaceView::new(
            DevicePtrMut(ws_backing.as_mut_ptr().cast()),
            24 * size_of::<f32>(),
        );
        LogSoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_in_context(
            &[x_view],
            &mut [out_view],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(Some(ws), None),
        )
        .unwrap();
        assert!(
            ws_backing.iter().all(|&w| w == poison),
            "direct-write f32 LogSoftmax must leave workspace untouched"
        );
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        let mut expected = x_data.clone();
        log_softmax_slices_in_place(&mut expected, 4, 6, 1);
        for (&g, &w) in got.iter().zip(&expected) {
            if cfg!(miri) {
                assert!((g - w).abs() <= 1e-5, "f32 direct: {g} vs {w}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "f32 direct: {g} vs {w}");
            }
        }

        // Also cover widened bf16 -> workspace -> direct uninit f32 output.
        let x_bf16 = Owned::bf16(&[4, 6], &x_data);
        let mut uninit_bf16 = vec![MaybeUninit::<f32>::uninit(); 24];
        let out_bf16 = TensorMut::new(
            DevicePtrMut(uninit_bf16.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        LogSoftmaxKernel {
            axis: -1,
            coerce_2d: false,
        }
        .execute_prepared(&[x_bf16.view()], &mut [out_bf16])
        .unwrap();
        let got_bf16: Vec<f32> = uninit_bf16
            .into_iter()
            .map(|slot| unsafe { slot.assume_init() })
            .collect();
        let mut want_bf16 = x_bf16.to_bf16_as_f32();
        log_softmax_slices_in_place(&mut want_bf16, 4, 6, 1);
        for (&g, &w) in got_bf16.iter().zip(&want_bf16) {
            if cfg!(miri) {
                assert!((g - w).abs() <= 1e-5, "bf16->f32 direct: {g} vs {w}");
            } else {
                assert_eq!(g.to_bits(), w.to_bits(), "bf16->f32 direct: {g} vs {w}");
            }
        }
    }

    #[test]
    fn log_softmax_parallel_prefill_matches_serial_reference() {
        // Threshold-sized `[32, 512]` (16,384 elements) must yield >= 2 tasks.
        let min_rows =
            log_softmax_parallel_min_rows(32, 512).expect("32x512 clears 16K parallel threshold");
        assert!(
            32 / min_rows >= 2,
            "expected fan-out, got min_rows={min_rows}"
        );
        assert_eq!(log_softmax_parallel_min_rows(1, 32_768), None);
        assert_eq!(log_softmax_parallel_min_rows(31, 512), None);

        #[cfg(not(miri))]
        {
            let rows = 32usize;
            let cols = 512usize;
            let count = rows * cols;
            let x_data: Vec<f32> = (0..count)
                .map(|i| ((i * 23 % 197) as f32 - 98.0) * 0.0625)
                .collect();
            let x = Owned::f32(&[rows, cols], &x_data);
            let mut out = Owned::zeros_f32(&[rows, cols]);
            run(-1, false, &x, &mut out);
            let mut expected = vec![MaybeUninit::uninit(); count];
            for (src_row, dst_row) in x_data
                .chunks_exact(cols)
                .zip(expected.chunks_exact_mut(cols))
            {
                log_softmax_row_uninit(src_row, dst_row);
            }
            let expected: Vec<f32> = expected
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            let got = out.to_f32();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
            let mut in_place = x_data.clone();
            log_softmax_slices_in_place(&mut in_place, rows, cols, 1);
            assert_eq!(
                in_place.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            );
        }
    }

    #[test]
    fn log_softmax_simd_rows_match_f64_reference_across_widths_and_specials() {
        for width in [1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 1024] {
            let input: Vec<f32> = (0..width)
                .map(|i| -12.0 + 24.0 * ((i * 37) % width.max(1)) as f32 / width as f32)
                .collect();
            let mut out_disjoint = vec![MaybeUninit::uninit(); width];
            log_softmax_row_uninit(&input, &mut out_disjoint);
            let disjoint: Vec<f32> = out_disjoint
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();

            let mut in_place = input.clone();
            log_softmax_rows_in_place(&mut in_place, 1, width);
            for (idx, (&a, &b)) in disjoint.iter().zip(&in_place).enumerate() {
                if cfg!(miri) {
                    assert!(
                        (a - b).abs() <= 1e-5,
                        "width={width} idx={idx}: disjoint {a} != in_place {b}"
                    );
                } else {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "width={width} idx={idx}: disjoint {a} != in_place {b}"
                    );
                }
            }

            let max = input
                .iter()
                .copied()
                .map(f64::from)
                .fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = input.iter().map(|&v| (f64::from(v) - max).exp()).sum();
            let log_sum = sum.ln();
            for (idx, (&x, &got)) in input.iter().zip(&disjoint).enumerate() {
                let want = (f64::from(x) - max) - log_sum;
                assert!(
                    (f64::from(got) - want).abs() < 2e-5,
                    "width={width} idx={idx} x={x}: got={got} want={want}"
                );
            }
        }

        // Wide row (499,712 elements) must not suffer f32 summation drift.
        #[cfg(not(miri))]
        {
            let width = 499_712usize;
            let mut wide = vec![-0.5f32; width];
            wide[0] = 0.0;
            let mut out = vec![MaybeUninit::uninit(); width];
            log_softmax_row_uninit(&wide, &mut out);
            let got0 = unsafe { out[0].assume_init() };
            let want0 = -(1.0f64 + (width - 1) as f64 * (-0.5f64).exp()).ln();
            assert!(
                (f64::from(got0) - want0).abs() < 1e-5,
                "wide row got={got0} want={want0}"
            );
        }

        let special_rows: [&[f32]; 4] = [
            &[
                f32::NEG_INFINITY,
                -100.0,
                -95.0,
                -50.0,
                0.0,
                1.0,
                2.0,
                f32::NEG_INFINITY,
                -10.0,
                3.0,
                -88.0,
                -0.0,
                0.5,
                -1e30,
                2.5,
                -3.0,
                4.0,
            ],
            &[f32::NEG_INFINITY; 17],
            &[
                1.0,
                2.0,
                f32::NAN,
                4.0,
                -1.0,
                0.0,
                3.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
            ],
            &[
                1.0,
                2.0,
                f32::INFINITY,
                4.0,
                -1.0,
                0.0,
                3.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
            ],
        ];
        for (case, &row) in special_rows.iter().enumerate() {
            let mut disjoint = vec![MaybeUninit::uninit(); row.len()];
            log_softmax_row_uninit(row, &mut disjoint);
            let disjoint: Vec<f32> = disjoint
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            let mut in_place = row.to_vec();
            log_softmax_rows_in_place(&mut in_place, 1, row.len());
            for (idx, (&a, &b)) in disjoint.iter().zip(&in_place).enumerate() {
                assert_eq!(a.is_nan(), b.is_nan(), "case={case} idx={idx}");
                if !a.is_nan() {
                    if cfg!(miri) && a.is_finite() && b.is_finite() {
                        assert!((a - b).abs() <= 1e-5, "case={case} idx={idx}");
                    } else {
                        assert_eq!(a.to_bits(), b.to_bits(), "case={case} idx={idx}");
                    }
                }
            }
            if case == 0 {
                assert_eq!(disjoint[0], f32::NEG_INFINITY);
                assert_eq!(disjoint[7], f32::NEG_INFINITY);
                let prob_sum: f32 = disjoint.iter().map(|v| v.exp()).sum();
                assert!((prob_sum - 1.0).abs() < 1e-5, "prob_sum={prob_sum}");
            } else {
                assert!(
                    disjoint.iter().all(|v| v.is_nan()),
                    "case={case} must produce all NaN, got {disjoint:?}"
                );
            }
        }
    }

    #[test]
    fn log_softmax_strided_tiled_and_parallel_paths_are_bit_exact() {
        let shapes = if cfg!(miri) {
            [(1usize, 4usize, 140usize), (2, 3, 135)]
        } else {
            [(1usize, 8usize, 2560usize), (4, 6, 700)]
        };
        for (outer, axis_dim, inner) in shapes {
            let total = outer * axis_dim * inner;
            let mut src: Vec<f32> = (0..total)
                .map(|i| ((i % 109) as f32 - 54.5) * 0.15)
                .collect();
            // Inject NaN, -Inf, +Inf, and all--Inf edge columns to verify exact propagation.
            src[3] = f32::NAN;
            src[axis_dim * inner - inner + 5] = f32::NEG_INFINITY;
            src[7] = f32::INFINITY;
            for a in 0..axis_dim {
                src[a * inner + 9] = f32::NEG_INFINITY;
            }

            let mut expected = vec![0.0f32; total];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * axis_dim * inner + i;
                    let mut max = f32::NEG_INFINITY;
                    for a in 0..axis_dim {
                        max = max.max(src[base + a * inner]);
                    }
                    let mut sum = 0.0f32;
                    for a in 0..axis_dim {
                        sum += (src[base + a * inner] - max).exp();
                    }
                    let log_sum = sum.ln();
                    for a in 0..axis_dim {
                        expected[base + a * inner] = (src[base + a * inner] - max) - log_sum;
                    }
                }
            }

            let mut uninit = vec![MaybeUninit::<f32>::uninit(); total];
            log_softmax_slices_uninit(&src, &mut uninit, outer, axis_dim, inner);
            let got_uninit: Vec<f32> = uninit
                .into_iter()
                .map(|slot| unsafe { slot.assume_init() })
                .collect();

            let mut inplace = src.clone();
            log_softmax_slices_in_place(&mut inplace, outer, axis_dim, inner);

            for idx in 0..total {
                let want = expected[idx];
                if want.is_nan() {
                    assert!(got_uninit[idx].is_nan(), "uninit NaN mismatch at {idx}");
                    assert!(inplace[idx].is_nan(), "inplace NaN mismatch at {idx}");
                } else if cfg!(miri) && want.is_finite() {
                    assert!(
                        (got_uninit[idx] - want).abs() <= 1e-5,
                        "uninit miri mismatch at {idx}: {} vs {want}",
                        got_uninit[idx]
                    );
                    assert!(
                        (inplace[idx] - want).abs() <= 1e-5,
                        "inplace miri mismatch at {idx}: {} vs {want}",
                        inplace[idx]
                    );
                } else {
                    assert_eq!(
                        got_uninit[idx].to_bits(),
                        want.to_bits(),
                        "uninit bit mismatch at {idx} ({outer}x{axis_dim}x{inner})"
                    );
                    assert_eq!(
                        inplace[idx].to_bits(),
                        want.to_bits(),
                        "inplace bit mismatch at {idx} ({outer}x{axis_dim}x{inner})"
                    );
                }
            }
        }
    }
}
