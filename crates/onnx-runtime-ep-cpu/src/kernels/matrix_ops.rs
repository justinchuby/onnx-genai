//! Explicit host implementations for the double-precision matrix contrib ops.

use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, matrix_ops::MatrixOp};

use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_CDIST_WORK: usize = 32 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_CDIST_WORK: usize = 16;

#[cfg(not(miri))]
const CDIST_TASK_WORK: usize = 16 * 1024;
#[cfg(miri)]
const CDIST_TASK_WORK: usize = 8;

#[cfg(not(miri))]
const MIN_PARALLEL_INV_WORK: usize = 8 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_INV_WORK: usize = 16;

#[cfg(not(miri))]
const INV_TASK_WORK: usize = 4 * 1024;
#[cfg(miri)]
const INV_TASK_WORK: usize = 8;

/// Upper bound on total fallibly pre-allocated parallel scratch bytes across chunks (16 MiB).
const MAX_PARALLEL_INV_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

#[cfg(test)]
static PARALLEL_MATRIX_OPS_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_matrix_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_MATRIX_OPS_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub(super) struct Factory;

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CPU {op}: {reason}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(F64MatrixOp(
            MatrixOp::from_node(node).map_err(|reason| failure(&node.op_type, reason))?,
        )))
    }

    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        if opset != 1 {
            return Some(format!(
                "CPU {} supports com.microsoft opset 1",
                node.op_type
            ));
        }
        let op = match MatrixOp::from_node(node) {
            Ok(op) => op,
            Err(reason) => return Some(failure(&node.op_type, reason).to_string()),
        };
        if dtypes
            .iter()
            .any(|&dtype| !matches!(dtype, DataType::Float64 | DataType::Undefined))
        {
            return Some(format!("CPU {} requires FLOAT64 inputs", op.name()));
        }
        let matches_extent = |a: &onnx_runtime_ir::Dim, b: &onnx_runtime_ir::Dim| !matches!((a.as_static(), b.as_static()), (Some(a), Some(b)) if a != b);
        match (op, shapes) {
            (MatrixOp::CDist { .. }, [a, b])
                if !a.is_empty()
                    && !b.is_empty()
                    && !matches!((a.as_slice(), b.as_slice()), ([_, x], [_, y]) if matches_extent(x, y)) =>
            {
                Some("CPU CDist requires A[M,D] and B[K,D] with matching feature width".into())
            }
            (MatrixOp::Inverse, [x])
                if !x.is_empty() && !matches!(x.as_slice(), [.., m, n] if matches_extent(m, n)) =>
            {
                Some("CPU Inverse requires X[...,N,N] with square trailing dimensions".into())
            }
            _ => None,
        }
    }
}

struct F64MatrixOp(MatrixOp);

impl Kernel for F64MatrixOp {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.0.name();
        let [output] = outputs else {
            return Err(failure(op, "bind one output"));
        };
        if output.dtype != DataType::Float64
            || !output.device.is_host_accessible()
            || inputs
                .iter()
                .any(|input| input.dtype != DataType::Float64 || !input.device.is_host_accessible())
        {
            return Err(failure(op, "bind FLOAT64 tensors accessible from the host"));
        }
        match (self.0, inputs) {
            (MatrixOp::CDist { euclidean }, [a, b]) => cdist(a, b, output, euclidean),
            (MatrixOp::Inverse, [x]) => inverse(x, output),
            _ => Err(failure(op, "bind all required inputs")),
        }
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

fn zeros<T: Default + Clone>(op: &str, elements: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(elements).map_err(|error| {
        failure(
            op,
            format_args!("cannot allocate {elements} elements: {error}"),
        )
    })?;
    data.resize(elements, T::default());
    Ok(data)
}

fn cdist(a: &TensorView, b: &TensorView, output: &mut TensorMut, euclidean: bool) -> Result<()> {
    const OP: &str = "CDist";
    let ([m, d], [k, features]) = (a.shape, b.shape) else {
        return Err(failure(OP, "bind rank-2 A[M,D] and B[K,D]"));
    };
    let (m, d, k) = (*m, *d, *k);
    if d != *features || output.shape != [m, k] {
        return Err(failure(
            OP,
            format_args!(
                "feature dimensions must match and output must have shape [{m},{k}]; got A{:?}, B{:?}, output {:?}",
                a.shape, b.shape, output.shape
            ),
        ));
    }
    a.validate()?;
    b.validate()?;
    let out_count = output.validate()?;
    if out_count == 0 {
        return Ok(());
    }
    if d == 0 {
        if output_direct_write_eligible_typed::<f64>(output, out_count, &[]) {
            // SAFETY: disjoint aligned contiguous host f64 storage; 0.0 is all-zero bits.
            unsafe {
                std::ptr::write_bytes(
                    output.data_ptr_mut::<u8>(),
                    0,
                    out_count * std::mem::size_of::<f64>(),
                );
            }
            return Ok(());
        }
        let result = zeros::<f64>(OP, out_count)?;
        return write_dense(output, &result);
    }

    let mut staged: Vec<f64> = Vec::new();
    let direct;
    {
        let a_cow = to_dense_borrowed::<f64>(OP, a)?;
        let b_cow = to_dense_borrowed::<f64>(OP, b)?;
        let a_slice: &[f64] = &a_cow;
        let b_slice: &[f64] = &b_cow;
        let mut read_ranges = Vec::with_capacity(2);
        if let Cow::Borrowed(s) = &a_cow {
            read_ranges.push(slice_byte_range(s));
        }
        if let Cow::Borrowed(s) = &b_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<f64>(output, out_count, &read_ranges);

        let compute_row = |row_idx: usize, row_out: &mut [MaybeUninit<f64>]| {
            let a_row = &a_slice[row_idx * d..(row_idx + 1) * d];
            for (b_row, slot) in b_slice.chunks_exact(d).zip(row_out.iter_mut()) {
                let mut sum = 0.0_f64;
                for (&x, &y) in a_row.iter().zip(b_row) {
                    let delta = x - y;
                    sum += delta * delta;
                }
                slot.write(if euclidean { sum.sqrt() } else { sum });
            }
        };

        let row_work = k.saturating_mul(d).max(1);
        let total_work = m.saturating_mul(row_work);
        let fill = |dst: &mut [MaybeUninit<f64>]| {
            if m >= 2
                && total_work >= MIN_PARALLEL_CDIST_WORK
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let min_rows = (CDIST_TASK_WORK / row_work).clamp(1, m);
                if m / min_rows >= 2 {
                    let backend =
                        crate::task_runtime::chunk_runs_mut(dst, k, min_rows, |start_row, run| {
                            let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                            for (offset, row_out) in run.chunks_exact_mut(k).enumerate() {
                                compute_row(start_row + offset, row_out);
                            }
                        });
                    record_parallel_matrix_dispatch(backend);
                    return;
                }
            }
            for (row_idx, row_out) in dst.chunks_exact_mut(k).enumerate() {
                compute_row(row_idx, row_out);
            }
        };

        if direct {
            // SAFETY: disjoint aligned contiguous host storage of `out_count` f64s.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f64>>(), out_count)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(out_count).map_err(|error| {
                failure(
                    OP,
                    format_args!("cannot allocate {out_count} elements: {error}"),
                )
            })?;
            fill(&mut staged.spare_capacity_mut()[..out_count]);
            // SAFETY: `fill` initialized all `out_count` slots.
            unsafe { staged.set_len(out_count) };
        }
    }
    if direct {
        Ok(())
    } else {
        write_dense(output, &staged)
    }
}

fn inverse(input: &TensorView, output: &mut TensorMut) -> Result<()> {
    const OP: &str = "Inverse";
    let [.., m, n] = input.shape else {
        return Err(failure(OP, "bind input with rank at least two"));
    };
    if m != n || output.shape != input.shape {
        return Err(failure(
            OP,
            format_args!(
                "input trailing dimensions must be square and output must match the input shape; got input {:?}, output {:?}",
                input.shape, output.shape
            ),
        ));
    }
    let count = input.validate()?;
    output.validate()?;
    if count == 0 {
        return Ok(());
    }
    let n = *n;
    let matrix_len = n
        .checked_mul(n)
        .ok_or_else(|| failure(OP, format_args!("matrix order {n} overflows element count")))?;
    let batch_count = count / matrix_len;

    let mut staged: Vec<f64> = Vec::new();
    let mut wrote_direct = false;
    {
        let src_cow = to_dense_borrowed::<f64>(OP, input)?;
        let src: &[f64] = &src_cow;

        // Single-matrix fast path: validate finiteness and factor in a local LU
        // buffer first so invalid/singular matrices never touch output, then write
        // the solved inverse straight into `output` when disjoint and contiguous.
        if batch_count == 1 {
            if let Some(index) = src.iter().position(|x| !x.is_finite()) {
                return Err(failure(
                    OP,
                    format_args!(
                        "matrix 0 has non-finite input at row {}, column {}; provide finite entries",
                        index / n,
                        index % n
                    ),
                ));
            }
            let mut lu = zeros::<f64>(OP, matrix_len)?;
            lu.copy_from_slice(src);
            let mut pivots = zeros::<usize>(OP, n)?;
            let mut column = zeros::<f64>(OP, n)?;
            lu_factor(&mut lu, &mut pivots, n).map_err(|pivot| {
                failure(
                    OP,
                    format_args!(
                        "matrix 0 is singular at pivot {pivot}; provide an invertible matrix"
                    ),
                )
            })?;
            let mut read_ranges = Vec::with_capacity(1);
            if let Cow::Borrowed(s) = &src_cow {
                read_ranges.push(slice_byte_range(s));
            }
            wrote_direct = output_direct_write_eligible_typed::<f64>(output, count, &read_ranges);
            if wrote_direct {
                // SAFETY: disjoint aligned contiguous host storage of `count` f64s.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f64>>(), count)
                };
                solve_lu_uninit(&lu, &pivots, &mut column, dst, n);
            } else {
                staged.try_reserve_exact(count).map_err(|error| {
                    failure(
                        OP,
                        format_args!("cannot allocate {count} elements: {error}"),
                    )
                })?;
                solve_lu_uninit(
                    &lu,
                    &pivots,
                    &mut column,
                    &mut staged.spare_capacity_mut()[..count],
                    n,
                );
                // SAFETY: `solve_lu_uninit` initialized all `count` slots.
                unsafe { staged.set_len(count) };
            }
        } else {
            #[derive(Clone, Copy)]
            enum InvFailure {
                NonFinite { batch: usize, index: usize },
                Singular { batch: usize, pivot: usize },
            }
            impl InvFailure {
                fn batch(self) -> usize {
                    match self {
                        Self::NonFinite { batch, .. } | Self::Singular { batch, .. } => batch,
                    }
                }
                fn into_error(self, order: usize) -> EpError {
                    match self {
                        Self::NonFinite { batch, index } => failure(
                            OP,
                            format_args!(
                                "matrix {batch} has non-finite input at row {}, column {}; provide finite entries",
                                index / order,
                                index % order
                            ),
                        ),
                        Self::Singular { batch, pivot } => failure(
                            OP,
                            format_args!(
                                "matrix {batch} is singular at pivot {pivot}; provide an invertible matrix"
                            ),
                        ),
                    }
                }
            }

            // Batched path: always stage into `staged` so any non-finite or singular
            // batch leaves caller output completely untouched and reports the lowest
            // failing batch index (preserving exact serial diagnostic order).
            staged = zeros::<f64>(OP, count)?;
            let per_mat_work = matrix_len.saturating_mul(n).max(1);
            let total_work = batch_count.saturating_mul(per_mat_work);
            let mut ran_parallel = false;

            if batch_count >= 2
                && total_work >= MIN_PARALLEL_INV_WORK
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let chunk_batches = (INV_TASK_WORK / per_mat_work).clamp(1, batch_count);
                let num_chunks = batch_count.div_ceil(chunk_batches);
                if num_chunks >= 2
                    && let Some(lu_total) = num_chunks.checked_mul(matrix_len)
                    && let Some(col_total) = num_chunks.checked_mul(n)
                    && let Some(lu_bytes) = lu_total.checked_mul(std::mem::size_of::<f64>())
                    && let Some(col_bytes) = col_total.checked_mul(std::mem::size_of::<f64>())
                    && let Some(piv_bytes) = col_total.checked_mul(std::mem::size_of::<usize>())
                    && let Some(total_bytes) = lu_bytes
                        .checked_add(col_bytes)
                        .and_then(|b| b.checked_add(piv_bytes))
                    && total_bytes <= MAX_PARALLEL_INV_SCRATCH_BYTES
                {
                    let mut lu_pool = Vec::new();
                    let mut col_pool = Vec::new();
                    let mut piv_pool = Vec::new();
                    if lu_pool.try_reserve_exact(lu_total).is_ok()
                        && col_pool.try_reserve_exact(col_total).is_ok()
                        && piv_pool.try_reserve_exact(col_total).is_ok()
                    {
                        lu_pool.resize(lu_total, 0.0_f64);
                        col_pool.resize(col_total, 0.0_f64);
                        piv_pool.resize(col_total, 0usize);

                        struct InvChunk<'a> {
                            start_batch: usize,
                            dst: &'a mut [f64],
                            lu: &'a mut [f64],
                            pivots: &'a mut [usize],
                            column: &'a mut [f64],
                            first_failure: Option<InvFailure>,
                        }

                        let mut jobs: Vec<InvChunk<'_>> = Vec::new();
                        if jobs.try_reserve_exact(num_chunks).is_ok() {
                            for (chunk_idx, (((dst_c, lu_c), piv_c), col_c)) in staged
                                .chunks_mut(chunk_batches * matrix_len)
                                .zip(lu_pool.chunks_exact_mut(matrix_len))
                                .zip(piv_pool.chunks_exact_mut(n))
                                .zip(col_pool.chunks_exact_mut(n))
                                .enumerate()
                            {
                                jobs.push(InvChunk {
                                    start_batch: chunk_idx * chunk_batches,
                                    dst: dst_c,
                                    lu: lu_c,
                                    pivots: piv_c,
                                    column: col_c,
                                    first_failure: None,
                                });
                            }
                            let backend =
                                crate::task_runtime::chunk_runs_mut(&mut jobs, 1, 1, |_, run| {
                                    let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                                    for job in run.iter_mut() {
                                        for (offset, inverted) in
                                            job.dst.chunks_exact_mut(matrix_len).enumerate()
                                        {
                                            let batch = job.start_batch + offset;
                                            let src_mat =
                                                &src[batch * matrix_len..(batch + 1) * matrix_len];
                                            if let Some(index) =
                                                src_mat.iter().position(|x| !x.is_finite())
                                            {
                                                job.first_failure =
                                                    Some(InvFailure::NonFinite { batch, index });
                                                break;
                                            }
                                            job.lu.copy_from_slice(src_mat);
                                            if let Err(pivot) = invert_matrix(
                                                job.lu, inverted, job.pivots, job.column, n,
                                            ) {
                                                job.first_failure =
                                                    Some(InvFailure::Singular { batch, pivot });
                                                break;
                                            }
                                        }
                                    }
                                });
                            record_parallel_matrix_dispatch(backend);
                            ran_parallel = true;
                            if let Some(err) = jobs
                                .into_iter()
                                .filter_map(|j| j.first_failure)
                                .min_by_key(|f| f.batch())
                            {
                                return Err(err.into_error(n));
                            }
                        }
                    }
                }
            }

            if !ran_parallel {
                let mut lu = zeros::<f64>(OP, matrix_len)?;
                let mut pivots = zeros::<usize>(OP, n)?;
                let mut column = zeros::<f64>(OP, n)?;
                for (batch, (src_mat, inverted)) in src
                    .chunks_exact(matrix_len)
                    .zip(staged.chunks_exact_mut(matrix_len))
                    .enumerate()
                {
                    if let Some(index) = src_mat.iter().position(|x| !x.is_finite()) {
                        return Err(InvFailure::NonFinite { batch, index }.into_error(n));
                    }
                    lu.copy_from_slice(src_mat);
                    invert_matrix(&mut lu, inverted, &mut pivots, &mut column, n)
                        .map_err(|pivot| InvFailure::Singular { batch, pivot }.into_error(n))?;
                }
            }
        }
    }
    if wrote_direct {
        Ok(())
    } else {
        write_dense(output, &staged)
    }
}

/// Factor the matrix in place with row-pivoted LU.
fn lu_factor(lu: &mut [f64], pivots: &mut [usize], order: usize) -> std::result::Result<(), usize> {
    for k in 0..order {
        let mut pivot = k;
        for row in k + 1..order {
            if lu[row * order + k].abs() > lu[pivot * order + k].abs() {
                pivot = row;
            }
        }
        let diagonal = lu[pivot * order + k];
        if diagonal == 0.0 {
            return Err(k);
        }
        pivots[k] = pivot;
        if pivot != k {
            for col in 0..order {
                lu.swap(k * order + col, pivot * order + col);
            }
        }
        for row in k + 1..order {
            let factor = lu[row * order + k] / diagonal;
            lu[row * order + k] = factor;
            for col in k + 1..order {
                lu[row * order + col] -= factor * lu[k * order + col];
            }
        }
    }
    Ok(())
}

/// Solve an already-factored LU matrix against each basis column into uninitialized storage.
fn solve_lu_uninit(
    lu: &[f64],
    pivots: &[usize],
    column: &mut [f64],
    result: &mut [MaybeUninit<f64>],
    order: usize,
) {
    for col in 0..order {
        column.fill(0.0);
        column[col] = 1.0;
        for (k, &row) in pivots.iter().enumerate() {
            column.swap(k, row);
        }
        for row in 0..order {
            for k in 0..row {
                column[row] -= lu[row * order + k] * column[k];
            }
        }
        for row in (0..order).rev() {
            for k in row + 1..order {
                column[row] -= lu[row * order + k] * column[k];
            }
            column[row] /= lu[row * order + row];
            result[row * order + col].write(column[row]);
        }
    }
}

/// Factor the matrix with row-pivoted LU, then solve against each basis column.
fn invert_matrix(
    lu: &mut [f64],
    result: &mut [f64],
    pivots: &mut [usize],
    column: &mut [f64],
    order: usize,
) -> std::result::Result<(), usize> {
    lu_factor(lu, pivots, order)?;
    for col in 0..order {
        column.fill(0.0);
        column[col] = 1.0;
        for (k, &row) in pivots.iter().enumerate() {
            column.swap(k, row);
        }
        for row in 0..order {
            for k in 0..row {
                column[row] -= lu[row * order + k] * column[k];
            }
        }
        for row in (0..order).rev() {
            for k in row + 1..order {
                column[row] -= lu[row * order + k] * column[k];
            }
            column[row] /= lu[row * order + row];
            result[row * order + col] = column[row];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

    #[test]
    fn matrix_ops_cdist_inverse_parallel_uninit_transactional_and_host_miri() {
        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel matrix_ops Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Parallel CDist into MaybeUninit<f64>.
        let (m, d, k) = if cfg!(miri) {
            (4usize, 3usize, 4usize)
        } else {
            (64usize, 32usize, 64usize)
        };
        let a_vals: Vec<f64> = (0..m * d).map(|i| (i % 7) as f64).collect();
        let b_vals: Vec<f64> = (0..k * d).map(|i| ((i * 3) % 7) as f64).collect();
        let a = Owned::f64(&[m, d], &a_vals);
        let b = Owned::f64(&[k, d], &b_vals);
        let out_shape = [m, k];
        let out_strides = [k as i64, 1];
        let mut uninit = vec![MaybeUninit::<f64>::uninit(); m * k];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_MATRIX_OPS_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        F64MatrixOp(MatrixOp::CDist { euclidean: false })
            .execute(&[a.view(), b.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        let after = PARALLEL_MATRIX_OPS_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "CDist expected Backend::Native dispatch");
        }
        // Check entry (0, 0) against direct sum of squared diffs.
        let want00: f64 = (0..d)
            .map(|j| {
                let diff = a_vals[j] - b_vals[j];
                diff * diff
            })
            .sum();
        assert_eq!(unsafe { uninit[0].assume_init() }, want00);

        // 2. Single-matrix Inverse direct write into MaybeUninit<f64> + real aliased input/output.
        let mat = Owned::f64(&[2, 2], &[4.0, 7.0, 2.0, 6.0]);
        let mut inv_uninit = [MaybeUninit::<f64>::uninit(); 4];
        let mut inv_ov = TensorMut::new(
            DevicePtrMut(inv_uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        F64MatrixOp(MatrixOp::Inverse)
            .execute(&[mat.view()], std::slice::from_mut(&mut inv_ov))
            .unwrap();
        let got_inv: Vec<f64> = inv_uninit
            .iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for (g, w) in got_inv.iter().zip([0.6, -0.7, -0.2, 0.4]) {
            assert!((g - w).abs() < 1e-12, "{g} != {w}");
        }

        // Shared-backing aliased single-matrix Inverse (Stacked Borrows staging check).
        let mut inv_alias = [4.0f64, 7.0, 2.0, 6.0];
        let iptr = inv_alias.as_mut_ptr();
        F64MatrixOp(MatrixOp::Inverse)
            .execute(
                &[TensorView::new(
                    DevicePtr(iptr.cast()),
                    DataType::Float64,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                )],
                &mut [TensorMut::new(
                    DevicePtrMut(iptr.cast()),
                    DataType::Float64,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
        for (g, w) in inv_alias.iter().zip([0.6, -0.7, -0.2, 0.4]) {
            assert!((g - w).abs() < 1e-12, "{g} != {w}");
        }

        // Shared-backing aliased CDist (output aliases A).
        let mut cdist_alias = [0.0f64, 3.0, 4.0, 0.0];
        let cptr = cdist_alias.as_mut_ptr();
        let b2 = Owned::f64(&[2, 2], &[0.0, 0.0, 4.0, 3.0]);
        F64MatrixOp(MatrixOp::CDist { euclidean: true })
            .execute(
                &[
                    TensorView::new(
                        DevicePtr(cptr.cast()),
                        DataType::Float64,
                        &[2, 2],
                        &[2, 1],
                        DeviceId::cpu(),
                    ),
                    b2.view(),
                ],
                &mut [TensorMut::new(
                    DevicePtrMut(cptr.cast()),
                    DataType::Float64,
                    &[2, 2],
                    &[2, 1],
                    DeviceId::cpu(),
                )],
            )
            .unwrap();
        for (g, w) in cdist_alias.iter().zip([3.0, 4.0, 4.0, 3.0]) {
            assert!((g - w).abs() < 1e-12, "{g} != {w}");
        }

        // 3. Batched parallel Inverse + transactional singular matrix rejection (must not mutate output).
        let batch = if cfg!(miri) { 8usize } else { 2048usize };
        let mut batch_vals = Vec::with_capacity(batch * 4);
        for i in 0..batch {
            let s = (i % 4 + 1) as f64;
            batch_vals.extend_from_slice(&[s, 0.0, 0.0, 2.0 * s]);
        }
        let batch_in = Owned::f64(&[batch, 2, 2], &batch_vals);
        let mut batch_out = Owned::zeros(DataType::Float64, &[batch, 2, 2]);
        let before = PARALLEL_MATRIX_OPS_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        F64MatrixOp(MatrixOp::Inverse)
            .execute(&[batch_in.view()], &mut [batch_out.view_mut()])
            .unwrap();
        let after = PARALLEL_MATRIX_OPS_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(after > before, "Inverse expected Backend::Native dispatch");
        }
        let got_batch = batch_out.to_f64();
        assert!((got_batch[0] - 1.0).abs() < 1e-12);
        assert!((got_batch[3] - 0.5).abs() < 1e-12);

        // Singular batch 0 before non-finite batch 1 must report matrix 0 and leave buffer intact.
        let sing_first = Owned::f64(&[2, 2, 2], &[1.0, 2.0, 2.0, 4.0, f64::NAN, 0.0, 0.0, 1.0]);
        let mut sentinel = Owned::f64(&[2, 2, 2], &[99.0; 8]);
        let err = F64MatrixOp(MatrixOp::Inverse)
            .execute(&[sing_first.view()], &mut [sentinel.view_mut()])
            .unwrap_err();
        assert!(err.to_string().contains("matrix 0"), "{err}");
        assert_eq!(sentinel.to_f64(), [99.0; 8]);

        // Reject non-host input.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f64>::dangling().as_ptr().cast()),
            DataType::Float64,
            &[2, 2],
            &[2, 1],
            DeviceId::cuda(0),
        );
        assert!(
            F64MatrixOp(MatrixOp::Inverse)
                .execute(&[gpu_in], std::slice::from_mut(&mut inv_ov))
                .is_err()
        );
    }
}
