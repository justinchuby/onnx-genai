//! CPU execution-provider kernel dispatch for packed complex (`complex = 1`,
//! trailing `[real, imag]` lane dimension `2`) `pkg.torch.aten` opset-1
//! linear-algebra operators (`Float32` = complex64, `Float64` = complex128).

use onnx_runtime_ep_api::{Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, broadcast_shapes,
    linalg_ops::{QrMode, Triangle, is_supported_complex_float},
};
use rayon::prelude::*;

use super::blas::LinalgFloat;
use super::complex::{
    Complex, ComplexGemmScratch, MatOp, ccholesky_blocked, ceigh_single, cinvert_matrix_blocked,
    clu_factor_blocked, clu_solve_single, cqr_blocked, csvd_single, ctrsm_blocked,
    from_interleaved, to_interleaved,
};
use super::decompositions::DecompError;
use super::{
    InvertBatchError, batch_flat_to_src, broadcast_batch_strides, checked_product, failure,
    format_decomp_error, try_zeros, write_empty_float,
};
use crate::dtype::{to_dense, write_dense};

fn check_complex_dtype(op: &str, dtype: DataType) -> Result<()> {
    if !is_supported_complex_float(dtype) {
        return Err(failure(
            op,
            format_args!(
                "complex=1 requires FLOAT32 (complex64) or FLOAT64 (complex128), got {dtype:?}"
            ),
        ));
    }
    Ok(())
}

fn split_complex_matrix_shape<'a>(
    op: &str,
    name: &str,
    shape: &'a [usize],
) -> Result<(&'a [usize], usize, usize)> {
    let [batch @ .., m, n, lane] = shape else {
        return Err(failure(
            op,
            format_args!(
                "complex input {name} must have rank >= 3 with shape [..., M, N, 2], got {shape:?}"
            ),
        ));
    };
    if *lane != 2 {
        return Err(failure(
            op,
            format_args!(
                "complex input {name} must have trailing real/imag lane dimension 2, got {shape:?}"
            ),
        ));
    }
    Ok((batch, *m, *n))
}

fn write_batched_identity_complex_typed<T: LinalgFloat>(
    out: &mut TensorMut,
    batch_count: usize,
    order: usize,
) -> Result<()> {
    let elem_count = out.validate()?;
    if elem_count == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<T>();
    if out.is_contiguous() {
        let byte_len = elem_count * std::mem::size_of::<T>();
        let mat_floats = order * order * 2;
        // SAFETY: `out.validate()` established a writable contiguous host span of
        // `elem_count` elements (`byte_len` bytes). All-zero bytes represent (+0.0, +0.0).
        unsafe {
            std::ptr::write_bytes(origin.cast::<u8>(), 0, byte_len);
            for b in 0..batch_count {
                let base = b * mat_floats;
                for i in 0..order {
                    origin
                        .add(base + (i * order + i) * 2)
                        .write_unaligned(T::ONE);
                }
            }
        }
    } else {
        let shape = out.shape;
        let strides = out.strides;
        let rank = shape.len();
        let mut idx = vec![0usize; rank];
        loop {
            let off = crate::strided::elem_offset(strides, &idx);
            let val = if idx[rank - 3] == idx[rank - 2] && idx[rank - 1] == 0 {
                T::ONE
            } else {
                T::ZERO
            };
            // SAFETY: `origin` is the element origin of a validated output view;
            // `off` is an in-shape offset visited once by the row-major walk.
            unsafe {
                origin.offset(off).write_unaligned(val);
            }
            if !crate::strided::next_index(shape, &mut idx) {
                break;
            }
        }
    }
    Ok(())
}

fn write_batched_identity_complex(
    op: &str,
    out: &mut TensorMut,
    batch_count: usize,
    order: usize,
) -> Result<()> {
    match out.dtype {
        DataType::Float64 => write_batched_identity_complex_typed::<f64>(out, batch_count, order),
        DataType::Float32 => write_batched_identity_complex_typed::<f32>(out, batch_count, order),
        other => Err(failure(
            op,
            format_args!("expected FLOAT32 or FLOAT64 complex output tensor, got {other:?}"),
        )),
    }
}

// ─── linalg_inv (complex) ────────────────────────────────────────────────────

pub(super) fn exec_inv_complex(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
    const OP: &str = "linalg_inv";
    let [input] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., N, N, 2]"));
    };
    let [output] = outputs else {
        return Err(failure(OP, "expected 1 output X[..., N, N, 2]"));
    };
    check_complex_dtype(OP, input.dtype)?;
    if output.dtype != input.dtype {
        return Err(failure(
            OP,
            format_args!(
                "output dtype {:?} must match input dtype {:?}",
                output.dtype, input.dtype
            ),
        ));
    }
    let (_, m, n) = split_complex_matrix_shape(OP, "A", input.shape)?;
    if m != n || output.shape != input.shape {
        return Err(failure(
            OP,
            format_args!(
                "complex input trailing matrix dimensions must be square [..., N, N, 2] and output must match; got input {:?}, output {:?}",
                input.shape, output.shape
            ),
        ));
    }
    let count = input.validate()?;
    output.validate()?;
    if count == 0 {
        return write_empty_float(OP, output);
    }
    let complex_count = count / 2;
    match input.dtype {
        DataType::Float64 => {
            let mut src = from_interleaved(&to_dense::<f64>(input)?);
            let mut dst = try_zeros::<Complex<f64>>(OP, complex_count)?;
            invert_complex_batches(OP, &mut src, &mut dst, n)?;
            write_dense(output, &to_interleaved(&dst))
        }
        DataType::Float32 => {
            let mut src = from_interleaved(&to_dense::<f32>(input)?);
            let mut dst = try_zeros::<Complex<f32>>(OP, complex_count)?;
            invert_complex_batches(OP, &mut src, &mut dst, n)?;
            write_dense(output, &to_interleaved(&dst))
        }
        _ => unreachable!(),
    }
}

fn invert_complex_batches<T: LinalgFloat>(
    op: &str,
    source: &mut [Complex<T>],
    result: &mut [Complex<T>],
    n: usize,
) -> Result<()> {
    let mat_len = n * n;
    let batch_count = source.len() / mat_len;

    let run_one = |batch: usize,
                   matrix: &mut [Complex<T>],
                   inverted: &mut [Complex<T>],
                   allow_parallel: bool,
                   scratch: &mut ComplexGemmScratch<T>|
     -> std::result::Result<(), InvertBatchError> {
        if let Some(index) = matrix.iter().position(|x| !x.is_finite()) {
            return Err(InvertBatchError::NonFinite {
                batch,
                row: index / n,
                col: index % n,
            });
        }
        cinvert_matrix_blocked(matrix, inverted, n, allow_parallel, scratch)
            .map_err(|pivot| InvertBatchError::Singular { batch, pivot })
    };

    let outcome: std::result::Result<(), InvertBatchError> = if batch_count > 1 {
        let batch_results: Vec<std::result::Result<(), InvertBatchError>> = source
            .par_chunks_exact_mut(mat_len)
            .zip(result.par_chunks_exact_mut(mat_len))
            .enumerate()
            .map_init(
                ComplexGemmScratch::default,
                |scratch, (batch, (m_in, m_out))| run_one(batch, m_in, m_out, false, scratch),
            )
            .collect();
        batch_results.into_iter().collect()
    } else {
        let mut scratch = ComplexGemmScratch::default();
        run_one(0, source, result, true, &mut scratch)
    };

    outcome.map_err(|err| match err {
        InvertBatchError::NonFinite { batch, row, col } => failure(
            op,
            format_args!(
                "matrix {batch} has non-finite input at row {row}, column {col}; provide finite entries"
            ),
        ),
        InvertBatchError::Singular { batch, pivot } => failure(
            op,
            format_args!(
                "matrix {batch} is singular at pivot {pivot}; provide an invertible matrix"
            ),
        ),
    })
}

// ─── linalg_cholesky_ex (complex) ────────────────────────────────────────────

pub(super) fn exec_cholesky_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    upper: bool,
) -> Result<()> {
    const OP: &str = "linalg_cholesky_ex";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., N, N, 2]"));
    };
    if outputs.is_empty() || outputs.len() > 2 || outputs[0].is_absent() {
        return Err(failure(
            OP,
            "expected output L[..., N, N, 2] and optional output info[...]",
        ));
    }
    check_complex_dtype(OP, a.dtype)?;
    let (l_slice, info_slice) = outputs.split_at_mut(1);
    let l_out = &mut l_slice[0];
    let info_out = info_slice.first_mut().filter(|o| !o.is_absent());

    if l_out.dtype != a.dtype {
        return Err(failure(
            OP,
            format_args!(
                "output L dtype {:?} must match input A dtype {:?}",
                l_out.dtype, a.dtype
            ),
        ));
    }
    let (batch_dims, m, n) = split_complex_matrix_shape(OP, "A", a.shape)?;
    if m != n || l_out.shape != a.shape {
        return Err(failure(
            OP,
            format_args!(
                "complex input A must be square [..., N, N, 2] and output L must match; got A {:?}, L {:?}",
                a.shape, l_out.shape
            ),
        ));
    }
    if let Some(info) = info_out.as_deref() {
        if info.dtype != DataType::Int32 {
            return Err(failure(
                OP,
                format_args!("output info must have INT32 dtype, got {:?}", info.dtype),
            ));
        }
        if info.shape != batch_dims {
            return Err(failure(
                OP,
                format_args!(
                    "output info shape {:?} must match batch shape {batch_dims:?}",
                    info.shape
                ),
            ));
        }
    }

    a.validate()?;
    l_out.validate()?;
    if let Some(info) = info_out.as_deref() {
        info.validate()?;
    }

    let batch_count = checked_product(OP, batch_dims)?;
    if batch_count == 0 {
        write_empty_float(OP, l_out)?;
        if let Some(info) = info_out {
            write_dense::<i32>(info, &[])?;
        }
        return Ok(());
    }
    if n == 0 {
        write_empty_float(OP, l_out)?;
        if let Some(info) = info_out {
            let zeros = try_zeros::<i32>(OP, batch_count)?;
            write_dense(info, &zeros)?;
        }
        return Ok(());
    }

    let return_info = info_out.is_some();
    let infos = match a.dtype {
        DataType::Float64 => {
            let mut work = from_interleaved(&to_dense::<f64>(a)?);
            let infos = run_ccholesky_batches(OP, &mut work, n, batch_count, upper, return_info)?;
            write_dense(l_out, &to_interleaved(&work))?;
            infos
        }
        DataType::Float32 => {
            let mut work = from_interleaved(&to_dense::<f32>(a)?);
            let infos = run_ccholesky_batches(OP, &mut work, n, batch_count, upper, return_info)?;
            write_dense(l_out, &to_interleaved(&work))?;
            infos
        }
        _ => unreachable!(),
    };

    if let Some(info) = info_out {
        write_dense(info, &infos)?;
    }
    Ok(())
}

fn run_ccholesky_batches<T: LinalgFloat>(
    op: &str,
    work: &mut [Complex<T>],
    n: usize,
    batch_count: usize,
    upper: bool,
    return_info: bool,
) -> Result<Vec<i32>> {
    let mat_len = n * n;
    let infos: Vec<i32> = if batch_count > 1 {
        work.par_chunks_exact_mut(mat_len)
            .map_init(ComplexGemmScratch::default, |scratch, mat| {
                ccholesky_blocked(mat, n, upper, false, scratch)
            })
            .collect()
    } else {
        let mut scratch = ComplexGemmScratch::default();
        vec![ccholesky_blocked(work, n, upper, true, &mut scratch)]
    };

    if !return_info
        && let Some((batch, &minor)) = infos.iter().enumerate().find(|&(_, &info)| info != 0)
    {
        return Err(failure(
            op,
            format_args!(
                "matrix {batch} is not Hermitian positive definite (leading minor {minor} failed); \
                 provide a Hermitian positive-definite matrix or bind the optional `info` output"
            ),
        ));
    }
    Ok(infos)
}

// ─── linalg_solve_triangular (complex) ───────────────────────────────────────

pub(super) fn exec_triangular_solve_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> Result<()> {
    const OP: &str = "linalg_solve_triangular";
    let [a, b] = inputs else {
        return Err(failure(OP, "expected 2 inputs A and B"));
    };
    let [x_out] = outputs else {
        return Err(failure(OP, "expected 1 output X"));
    };
    check_complex_dtype(OP, a.dtype)?;
    if b.dtype != a.dtype || x_out.dtype != a.dtype {
        return Err(failure(
            OP,
            format_args!(
                "A, B, and X must share the same floating dtype; got A {:?}, B {:?}, X {:?}",
                a.dtype, b.dtype, x_out.dtype
            ),
        ));
    }
    let (a_batch, am, an) = split_complex_matrix_shape(OP, "A", a.shape)?;
    let (b_batch, bm, bn) = split_complex_matrix_shape(OP, "B", b.shape)?;
    if am != an {
        return Err(failure(
            OP,
            format_args!(
                "complex A trailing dimensions must be square [..., N, N, 2], got {:?}",
                a.shape
            ),
        ));
    }
    let n = an;
    let (b_match, rhs) = if left { (bm, bn) } else { (bn, bm) };
    if b_match != n {
        return Err(failure(
            OP,
            format_args!(
                "B shape {:?} is incompatible with A order {n} for left={left}",
                b.shape
            ),
        ));
    }
    let out_batch = broadcast_shapes(a_batch, b_batch).map_err(|_| {
        failure(
            OP,
            format_args!("cannot broadcast batch shapes A {a_batch:?} and B {b_batch:?}"),
        )
    })?;
    let mut expected_out = out_batch.clone();
    expected_out.push(bm);
    expected_out.push(bn);
    expected_out.push(2);
    if x_out.shape != expected_out.as_slice() {
        return Err(failure(
            OP,
            format_args!(
                "output X shape {:?} must match {expected_out:?}",
                x_out.shape
            ),
        ));
    }

    a.validate()?;
    b.validate()?;
    let out_count = x_out.validate()?;
    if out_count == 0 {
        return write_empty_float(OP, x_out);
    }

    let batch_count = checked_product(OP, &out_batch)?;
    let a_strides = broadcast_batch_strides(a_batch, &out_batch);
    let b_strides = broadcast_batch_strides(b_batch, &out_batch);
    let complex_out_count = out_count / 2;

    match a.dtype {
        DataType::Float64 => {
            let a_dense = from_interleaved(&to_dense::<f64>(a)?);
            let b_dense = from_interleaved(&to_dense::<f64>(b)?);
            let mut x = try_zeros::<Complex<f64>>(OP, complex_out_count)?;
            run_ctrsm_batches(
                &a_dense,
                &b_dense,
                &mut x,
                n,
                rhs,
                left,
                upper,
                unitriangular,
                batch_count,
                &out_batch,
                &a_strides,
                &b_strides,
            );
            write_dense(x_out, &to_interleaved(&x))
        }
        DataType::Float32 => {
            let a_dense = from_interleaved(&to_dense::<f32>(a)?);
            let b_dense = from_interleaved(&to_dense::<f32>(b)?);
            let mut x = try_zeros::<Complex<f32>>(OP, complex_out_count)?;
            run_ctrsm_batches(
                &a_dense,
                &b_dense,
                &mut x,
                n,
                rhs,
                left,
                upper,
                unitriangular,
                batch_count,
                &out_batch,
                &a_strides,
                &b_strides,
            );
            write_dense(x_out, &to_interleaved(&x))
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_ctrsm_batches<T: LinalgFloat>(
    a_dense: &[Complex<T>],
    b_dense: &[Complex<T>],
    x: &mut [Complex<T>],
    n: usize,
    rhs: usize,
    left: bool,
    upper: bool,
    unitriangular: bool,
    batch_count: usize,
    out_batch: &[usize],
    a_strides: &[usize],
    b_strides: &[usize],
) {
    let a_mat_len = n * n;
    let b_mat_len = n * rhs;
    let ldx = if left { rhs } else { n };

    if batch_count > 1 {
        x.par_chunks_exact_mut(b_mat_len).enumerate().for_each_init(
            ComplexGemmScratch::default,
            |scratch, (batch, x_mat)| {
                let a_idx = batch_flat_to_src(batch, out_batch, a_strides);
                let b_idx = batch_flat_to_src(batch, out_batch, b_strides);
                x_mat.copy_from_slice(&b_dense[b_idx * b_mat_len..(b_idx + 1) * b_mat_len]);
                let a_mat = &a_dense[a_idx * a_mat_len..(a_idx + 1) * a_mat_len];
                ctrsm_blocked(
                    left,
                    upper,
                    MatOp::NoTrans,
                    unitriangular,
                    n,
                    rhs,
                    a_mat,
                    n,
                    x_mat,
                    ldx,
                    false,
                    scratch,
                );
            },
        );
    } else {
        x.copy_from_slice(&b_dense[..b_mat_len]);
        let mut scratch = ComplexGemmScratch::default();
        ctrsm_blocked(
            left,
            upper,
            MatOp::NoTrans,
            unitriangular,
            n,
            rhs,
            &a_dense[..a_mat_len],
            n,
            x,
            ldx,
            true,
            &mut scratch,
        );
    }
}

// ─── linalg_lu_factor_ex (complex) ───────────────────────────────────────────

pub(super) fn exec_lu_factor_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    pivot: bool,
) -> Result<()> {
    const OP: &str = "linalg_lu_factor_ex";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., M, N, 2]"));
    };
    if outputs.len() < 2 || outputs.len() > 3 || outputs[0].is_absent() || outputs[1].is_absent() {
        return Err(failure(
            OP,
            "expected outputs (LU, pivots) and optional third output info",
        ));
    }
    check_complex_dtype(OP, a.dtype)?;
    let (lu_slice, rest) = outputs.split_at_mut(1);
    let (piv_slice, info_slice) = rest.split_at_mut(1);
    let lu_out = &mut lu_slice[0];
    let piv_out = &mut piv_slice[0];
    let info_out = info_slice.first_mut().filter(|o| !o.is_absent());

    let (batch_dims, m, n) = split_complex_matrix_shape(OP, "A", a.shape)?;
    let k = m.min(n);

    if lu_out.dtype != a.dtype || lu_out.shape != a.shape {
        return Err(failure(
            OP,
            format_args!(
                "output LU ({:?}, {:?}) must match input A ({:?}, {:?})",
                lu_out.dtype, lu_out.shape, a.dtype, a.shape
            ),
        ));
    }
    let mut expected_piv = batch_dims.to_vec();
    expected_piv.push(k);
    if piv_out.dtype != DataType::Int32 || piv_out.shape != expected_piv.as_slice() {
        return Err(failure(
            OP,
            format_args!(
                "output pivots must be INT32 with shape {expected_piv:?}; got {:?}, {:?}",
                piv_out.dtype, piv_out.shape
            ),
        ));
    }
    if let Some(info) = info_out.as_deref()
        && (info.dtype != DataType::Int32 || info.shape != batch_dims)
    {
        return Err(failure(
            OP,
            format_args!(
                "output info must be INT32 with shape {batch_dims:?}; got {:?}, {:?}",
                info.dtype, info.shape
            ),
        ));
    }

    a.validate()?;
    lu_out.validate()?;
    piv_out.validate()?;
    if let Some(info) = info_out.as_deref() {
        info.validate()?;
    }

    let batch_count = checked_product(OP, batch_dims)?;
    if batch_count == 0 {
        write_empty_float(OP, lu_out)?;
        write_dense::<i32>(piv_out, &[])?;
        if let Some(info) = info_out {
            write_dense::<i32>(info, &[])?;
        }
        return Ok(());
    }
    if k == 0 {
        write_empty_float(OP, lu_out)?;
        write_dense::<i32>(piv_out, &[])?;
        if let Some(info) = info_out {
            let zeros = try_zeros::<i32>(OP, batch_count)?;
            write_dense(info, &zeros)?;
        }
        return Ok(());
    }

    let mut pivots = try_zeros::<i32>(OP, batch_count * k)?;
    let check_info = info_out.is_none();
    let infos = match a.dtype {
        DataType::Float64 => {
            let mut lu = from_interleaved(&to_dense::<f64>(a)?);
            let infos = run_clu_batches(&mut lu, &mut pivots, m, n, batch_count, pivot);
            if check_info
                && let Some((batch, &bad)) = infos.iter().enumerate().find(|&(_, &info)| info != 0)
            {
                return Err(failure(
                    OP,
                    format_args!(
                        "matrix {batch} is singular at 1-based diagonal U[{bad}, {bad}] == 0; \
                         provide a nonsingular matrix or bind the optional third `info` output"
                    ),
                ));
            }
            write_dense(lu_out, &to_interleaved(&lu))?;
            infos
        }
        DataType::Float32 => {
            let mut lu = from_interleaved(&to_dense::<f32>(a)?);
            let infos = run_clu_batches(&mut lu, &mut pivots, m, n, batch_count, pivot);
            if check_info
                && let Some((batch, &bad)) = infos.iter().enumerate().find(|&(_, &info)| info != 0)
            {
                return Err(failure(
                    OP,
                    format_args!(
                        "matrix {batch} is singular at 1-based diagonal U[{bad}, {bad}] == 0; \
                         provide a nonsingular matrix or bind the optional third `info` output"
                    ),
                ));
            }
            write_dense(lu_out, &to_interleaved(&lu))?;
            infos
        }
        _ => unreachable!(),
    };

    write_dense(piv_out, &pivots)?;
    if let Some(info) = info_out {
        write_dense(info, &infos)?;
    }
    Ok(())
}

fn run_clu_batches<T: LinalgFloat>(
    lu: &mut [Complex<T>],
    pivots: &mut [i32],
    m: usize,
    n: usize,
    batch_count: usize,
    do_pivot: bool,
) -> Vec<i32> {
    let mat_len = m * n;
    let k = m.min(n);
    if batch_count > 1 {
        lu.par_chunks_exact_mut(mat_len)
            .zip(pivots.par_chunks_exact_mut(k))
            .map_init(ComplexGemmScratch::default, |scratch, (mat, piv)| {
                clu_factor_blocked(mat, piv, m, n, do_pivot, false, false, scratch)
            })
            .collect()
    } else {
        let mut scratch = ComplexGemmScratch::default();
        vec![clu_factor_blocked(
            lu,
            pivots,
            m,
            n,
            do_pivot,
            false,
            true,
            &mut scratch,
        )]
    }
}

// ─── linalg_lu_solve (complex) ───────────────────────────────────────────────

pub(super) fn exec_lu_solve_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    left: bool,
    adjoint: bool,
) -> Result<()> {
    const OP: &str = "linalg_lu_solve";
    let [lu, pivots, b] = inputs else {
        return Err(failure(OP, "expected 3 inputs (LU, pivots, B)"));
    };
    let [x_out] = outputs else {
        return Err(failure(OP, "expected 1 output X"));
    };
    check_complex_dtype(OP, lu.dtype)?;
    if b.dtype != lu.dtype || x_out.dtype != lu.dtype {
        return Err(failure(
            OP,
            format_args!(
                "LU, B, and X must share the same floating dtype; got LU {:?}, B {:?}, X {:?}",
                lu.dtype, b.dtype, x_out.dtype
            ),
        ));
    }
    if pivots.dtype != DataType::Int32 {
        return Err(failure(
            OP,
            format_args!("pivots must have INT32 dtype, got {:?}", pivots.dtype),
        ));
    }

    let (lu_batch, lu_m, lu_n) = split_complex_matrix_shape(OP, "LU", lu.shape)?;
    let [piv_batch @ .., piv_n] = pivots.shape else {
        return Err(failure(
            OP,
            format_args!("pivots must have rank >= 1, got {:?}", pivots.shape),
        ));
    };
    let (b_batch, bm, bn) = split_complex_matrix_shape(OP, "B", b.shape)?;
    if lu_m != lu_n {
        return Err(failure(
            OP,
            format_args!(
                "complex LU trailing dimensions must be square, got {:?}",
                lu.shape
            ),
        ));
    }
    let n = lu_n;
    if *piv_n != n {
        return Err(failure(
            OP,
            format_args!("pivots trailing dimension {piv_n} must match LU order {n}"),
        ));
    }
    let (b_match, rhs) = if left { (bm, bn) } else { (bn, bm) };
    if b_match != n {
        return Err(failure(
            OP,
            format_args!(
                "B shape {:?} is incompatible with LU order {n} for left={left}",
                b.shape
            ),
        ));
    }

    let ab_batch = broadcast_shapes(lu_batch, piv_batch).map_err(|_| {
        failure(
            OP,
            format_args!("cannot broadcast LU batch {lu_batch:?} and pivots batch {piv_batch:?}"),
        )
    })?;
    let out_batch = broadcast_shapes(&ab_batch, b_batch).map_err(|_| {
        failure(
            OP,
            format_args!("cannot broadcast batch {ab_batch:?} and B batch {b_batch:?}"),
        )
    })?;
    let mut expected_out = out_batch.clone();
    expected_out.push(bm);
    expected_out.push(bn);
    expected_out.push(2);
    if x_out.shape != expected_out.as_slice() {
        return Err(failure(
            OP,
            format_args!(
                "output X shape {:?} must match {expected_out:?}",
                x_out.shape
            ),
        ));
    }

    lu.validate()?;
    pivots.validate()?;
    b.validate()?;
    let out_count = x_out.validate()?;
    if out_count == 0 {
        return write_empty_float(OP, x_out);
    }

    let batch_count = checked_product(OP, &out_batch)?;
    let piv_dense = to_dense::<i32>(pivots)?;
    let lu_strides = broadcast_batch_strides(lu_batch, &out_batch);
    let piv_strides = broadcast_batch_strides(piv_batch, &out_batch);
    let b_strides = broadcast_batch_strides(b_batch, &out_batch);
    let complex_out_count = out_count / 2;

    match lu.dtype {
        DataType::Float64 => {
            let lu_dense = from_interleaved(&to_dense::<f64>(lu)?);
            let b_dense = from_interleaved(&to_dense::<f64>(b)?);
            let mut x = try_zeros::<Complex<f64>>(OP, complex_out_count)?;
            run_clu_solve_batches(
                OP,
                &lu_dense,
                &piv_dense,
                &b_dense,
                &mut x,
                n,
                rhs,
                left,
                adjoint,
                batch_count,
                &out_batch,
                &lu_strides,
                &piv_strides,
                &b_strides,
            )?;
            write_dense(x_out, &to_interleaved(&x))
        }
        DataType::Float32 => {
            let lu_dense = from_interleaved(&to_dense::<f32>(lu)?);
            let b_dense = from_interleaved(&to_dense::<f32>(b)?);
            let mut x = try_zeros::<Complex<f32>>(OP, complex_out_count)?;
            run_clu_solve_batches(
                OP,
                &lu_dense,
                &piv_dense,
                &b_dense,
                &mut x,
                n,
                rhs,
                left,
                adjoint,
                batch_count,
                &out_batch,
                &lu_strides,
                &piv_strides,
                &b_strides,
            )?;
            write_dense(x_out, &to_interleaved(&x))
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_clu_solve_batches<T: LinalgFloat>(
    op: &str,
    lu_dense: &[Complex<T>],
    piv_dense: &[i32],
    b_dense: &[Complex<T>],
    x: &mut [Complex<T>],
    n: usize,
    rhs: usize,
    left: bool,
    adjoint: bool,
    batch_count: usize,
    out_batch: &[usize],
    lu_strides: &[usize],
    piv_strides: &[usize],
    b_strides: &[usize],
) -> Result<()> {
    let lu_len = n * n;
    let b_len = n * rhs;

    let outcome: std::result::Result<(), (usize, usize, i32)> = if batch_count > 1 {
        let results: Vec<std::result::Result<(), (usize, usize, i32)>> = x
            .par_chunks_exact_mut(b_len)
            .enumerate()
            .map_init(ComplexGemmScratch::default, |scratch, (batch, x_mat)| {
                let lu_idx = batch_flat_to_src(batch, out_batch, lu_strides);
                let piv_idx = batch_flat_to_src(batch, out_batch, piv_strides);
                let b_idx = batch_flat_to_src(batch, out_batch, b_strides);
                x_mat.copy_from_slice(&b_dense[b_idx * b_len..(b_idx + 1) * b_len]);
                clu_solve_single(
                    &lu_dense[lu_idx * lu_len..(lu_idx + 1) * lu_len],
                    &piv_dense[piv_idx * n..(piv_idx + 1) * n],
                    x_mat,
                    n,
                    rhs,
                    left,
                    adjoint,
                    false,
                    scratch,
                )
                .map_err(|(idx, bad)| (batch, idx, bad))
            })
            .collect();
        results.into_iter().collect()
    } else {
        x.copy_from_slice(&b_dense[..b_len]);
        let mut scratch = ComplexGemmScratch::default();
        clu_solve_single(
            &lu_dense[..lu_len],
            &piv_dense[..n],
            x,
            n,
            rhs,
            left,
            adjoint,
            true,
            &mut scratch,
        )
        .map_err(|(idx, bad)| (0, idx, bad))
    };

    outcome.map_err(|(batch, idx, bad)| {
        failure(
            op,
            format_args!(
                "matrix {batch} has out-of-range 1-based pivot pivots[{idx}]={bad} for order {n}; \
                 expected 1..={n} from linalg_lu_factor_ex"
            ),
        )
    })
}

// ─── linalg_qr (complex) ─────────────────────────────────────────────────────

pub(super) fn exec_qr_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    mode: QrMode,
) -> Result<()> {
    const OP: &str = "linalg_qr";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., M, N, 2]"));
    };
    if outputs.len() != 2 {
        return Err(failure(OP, "expected 2 output slots (Q, R)"));
    }
    check_complex_dtype(OP, a.dtype)?;
    let (batch_dims, m, n) = split_complex_matrix_shape(OP, "A", a.shape)?;
    let k = m.min(n);

    let (q_slice, r_slice) = outputs.split_at_mut(1);
    let mut q_out = (!q_slice[0].is_absent()).then_some(&mut q_slice[0]);
    let r_out = (!r_slice[0].is_absent()).then_some(&mut r_slice[0]);

    let (q_cols, r_rows) = match mode {
        QrMode::Reduced => (k, k),
        QrMode::Complete => (m, m),
        QrMode::R => (0, k),
    };

    if let Some(q) = q_out.as_deref() {
        if q.dtype != a.dtype {
            return Err(failure(
                OP,
                format_args!(
                    "output Q dtype {:?} must match A dtype {:?}",
                    q.dtype, a.dtype
                ),
            ));
        }
        if mode == QrMode::R {
            if !q.shape.contains(&0) {
                return Err(failure(
                    OP,
                    format_args!(
                        "for mode=\"r\", output Q must be empty, got shape {:?}",
                        q.shape
                    ),
                ));
            }
        } else {
            let mut expected_q = batch_dims.to_vec();
            expected_q.push(m);
            expected_q.push(q_cols);
            expected_q.push(2);
            if q.shape != expected_q.as_slice() {
                return Err(failure(
                    OP,
                    format_args!("output Q shape {:?} must match {expected_q:?}", q.shape),
                ));
            }
        }
    }
    if let Some(r) = r_out.as_deref() {
        if r.dtype != a.dtype {
            return Err(failure(
                OP,
                format_args!(
                    "output R dtype {:?} must match A dtype {:?}",
                    r.dtype, a.dtype
                ),
            ));
        }
        let mut expected_r = batch_dims.to_vec();
        expected_r.push(r_rows);
        expected_r.push(n);
        expected_r.push(2);
        if r.shape != expected_r.as_slice() {
            return Err(failure(
                OP,
                format_args!("output R shape {:?} must match {expected_r:?}", r.shape),
            ));
        }
    }

    a.validate()?;
    if let Some(q) = q_out.as_deref() {
        q.validate()?;
    }
    if let Some(r) = r_out.as_deref() {
        r.validate()?;
    }

    let batch_count = checked_product(OP, batch_dims)?;
    if batch_count == 0 {
        if let Some(q) = q_out {
            write_empty_float(OP, q)?;
        }
        if let Some(r) = r_out {
            write_empty_float(OP, r)?;
        }
        return Ok(());
    }

    if mode == QrMode::R
        && let Some(q) = q_out.take()
    {
        write_empty_float(OP, q)?;
    }

    if k == 0 {
        if let Some(r) = r_out {
            write_empty_float(OP, r)?;
        }
        if let Some(q) = q_out {
            if mode == QrMode::Complete && m > 0 {
                write_batched_identity_complex(OP, q, batch_count, m)?;
            } else {
                write_empty_float(OP, q)?;
            }
        }
        return Ok(());
    }

    let want_q = q_out.is_some();
    let want_r = r_out.is_some();

    match a.dtype {
        DataType::Float64 => {
            let mut a_work = from_interleaved(&to_dense::<f64>(a)?);
            let mut q_buf = if want_q {
                Some(try_zeros::<Complex<f64>>(
                    OP,
                    checked_product(OP, &[batch_count, m, q_cols])?,
                )?)
            } else {
                None
            };
            let mut r_buf = if want_r {
                Some(try_zeros::<Complex<f64>>(
                    OP,
                    checked_product(OP, &[batch_count, r_rows, n])?,
                )?)
            } else {
                None
            };
            run_cqr_batches(
                &mut a_work,
                q_buf.as_deref_mut(),
                r_buf.as_deref_mut(),
                m,
                n,
                q_cols,
                r_rows,
                batch_count,
            );
            if let (Some(q), Some(buf)) = (q_out, q_buf) {
                write_dense(q, &to_interleaved(&buf))?;
            }
            if let (Some(r), Some(buf)) = (r_out, r_buf) {
                write_dense(r, &to_interleaved(&buf))?;
            }
        }
        DataType::Float32 => {
            let mut a_work = from_interleaved(&to_dense::<f32>(a)?);
            let mut q_buf = if want_q {
                Some(try_zeros::<Complex<f32>>(
                    OP,
                    checked_product(OP, &[batch_count, m, q_cols])?,
                )?)
            } else {
                None
            };
            let mut r_buf = if want_r {
                Some(try_zeros::<Complex<f32>>(
                    OP,
                    checked_product(OP, &[batch_count, r_rows, n])?,
                )?)
            } else {
                None
            };
            run_cqr_batches(
                &mut a_work,
                q_buf.as_deref_mut(),
                r_buf.as_deref_mut(),
                m,
                n,
                q_cols,
                r_rows,
                batch_count,
            );
            if let (Some(q), Some(buf)) = (q_out, q_buf) {
                write_dense(q, &to_interleaved(&buf))?;
            }
            if let (Some(r), Some(buf)) = (r_out, r_buf) {
                write_dense(r, &to_interleaved(&buf))?;
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_cqr_batches<T: LinalgFloat>(
    a_work: &mut [Complex<T>],
    mut q_buf: Option<&mut [Complex<T>]>,
    mut r_buf: Option<&mut [Complex<T>]>,
    m: usize,
    n: usize,
    q_cols: usize,
    r_rows: usize,
    batch_count: usize,
) {
    debug_assert!(m > 0 && n > 0);
    let a_len = m * n;

    if batch_count > 1 {
        let mut a_slices: Vec<&mut [Complex<T>]> = a_work.chunks_exact_mut(a_len).collect();
        let mut q_slices: Vec<Option<&mut [Complex<T>]>> = match q_buf.take() {
            Some(buf) => buf.chunks_exact_mut(m * q_cols).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let mut r_slices: Vec<Option<&mut [Complex<T>]>> = match r_buf.take() {
            Some(buf) => buf.chunks_exact_mut(r_rows * n).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        a_slices
            .par_iter_mut()
            .zip(q_slices.par_iter_mut())
            .zip(r_slices.par_iter_mut())
            .for_each_init(
                ComplexGemmScratch::default,
                |scratch, ((a_mat, q_mat), r_mat)| {
                    cqr_blocked(
                        a_mat,
                        q_mat.as_deref_mut(),
                        r_mat.as_deref_mut(),
                        m,
                        n,
                        q_cols,
                        r_rows,
                        false,
                        scratch,
                    );
                },
            );
    } else {
        let mut scratch = ComplexGemmScratch::default();
        cqr_blocked(
            a_work,
            q_buf,
            r_buf,
            m,
            n,
            q_cols,
            r_rows,
            true,
            &mut scratch,
        );
    }
}

// ─── linalg_svd (complex) ────────────────────────────────────────────────────

pub(super) fn exec_svd_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    full_matrices: bool,
    compute_uv: bool,
) -> Result<()> {
    const OP: &str = "linalg_svd";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., M, N, 2]"));
    };
    check_complex_dtype(OP, a.dtype)?;
    let (batch_dims, m, n) = split_complex_matrix_shape(OP, "A", a.shape)?;
    let k = m.min(n);

    let (mut u_out, mut s_out, mut vh_out): (
        Option<&mut TensorMut>,
        Option<&mut TensorMut>,
        Option<&mut TensorMut>,
    ) = if !compute_uv && outputs.len() == 1 {
        let s = (!outputs[0].is_absent()).then_some(&mut outputs[0]);
        (None, s, None)
    } else if outputs.len() == 3 {
        let (u_s, rest) = outputs.split_at_mut(1);
        let (s_s, vh_s) = rest.split_at_mut(1);
        (
            (!u_s[0].is_absent()).then_some(&mut u_s[0]),
            (!s_s[0].is_absent()).then_some(&mut s_s[0]),
            (!vh_s[0].is_absent()).then_some(&mut vh_s[0]),
        )
    } else {
        return Err(failure(
            OP,
            format_args!(
                "invalid output slot count {} for compute_uv={compute_uv}",
                outputs.len()
            ),
        ));
    };

    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };

    if let Some(u) = u_out.as_deref() {
        if u.dtype != a.dtype {
            return Err(failure(
                OP,
                format_args!(
                    "output U dtype {:?} must match A dtype {:?}",
                    u.dtype, a.dtype
                ),
            ));
        }
        if !compute_uv {
            if !u.shape.contains(&0) {
                return Err(failure(
                    OP,
                    format_args!(
                        "for compute_uv=0, output U must be empty, got {:?}",
                        u.shape
                    ),
                ));
            }
        } else {
            let mut expected = batch_dims.to_vec();
            expected.push(m);
            expected.push(u_cols);
            expected.push(2);
            if u.shape != expected.as_slice() {
                return Err(failure(
                    OP,
                    format_args!("output U shape {:?} must match {expected:?}", u.shape),
                ));
            }
        }
    }
    if let Some(s) = s_out.as_deref() {
        if s.dtype != a.dtype {
            return Err(failure(
                OP,
                format_args!(
                    "output S dtype {:?} must match A storage dtype {:?}",
                    s.dtype, a.dtype
                ),
            ));
        }
        let mut expected = batch_dims.to_vec();
        expected.push(k);
        if s.shape != expected.as_slice() {
            return Err(failure(
                OP,
                format_args!(
                    "output S shape {:?} must match real singular-value shape {expected:?} (no trailing 2)",
                    s.shape
                ),
            ));
        }
    }
    if let Some(vh) = vh_out.as_deref() {
        if vh.dtype != a.dtype {
            return Err(failure(
                OP,
                format_args!(
                    "output Vh dtype {:?} must match A dtype {:?}",
                    vh.dtype, a.dtype
                ),
            ));
        }
        if !compute_uv {
            if !vh.shape.contains(&0) {
                return Err(failure(
                    OP,
                    format_args!(
                        "for compute_uv=0, output Vh must be empty, got {:?}",
                        vh.shape
                    ),
                ));
            }
        } else {
            let mut expected = batch_dims.to_vec();
            expected.push(vh_rows);
            expected.push(n);
            expected.push(2);
            if vh.shape != expected.as_slice() {
                return Err(failure(
                    OP,
                    format_args!("output Vh shape {:?} must match {expected:?}", vh.shape),
                ));
            }
        }
    }

    a.validate()?;
    if let Some(u) = u_out.as_deref() {
        u.validate()?;
    }
    if let Some(s) = s_out.as_deref() {
        s.validate()?;
    }
    if let Some(vh) = vh_out.as_deref() {
        vh.validate()?;
    }

    if !compute_uv {
        if let Some(u) = u_out.take() {
            write_empty_float(OP, u)?;
        }
        if let Some(vh) = vh_out.take() {
            write_empty_float(OP, vh)?;
        }
    }

    let batch_count = checked_product(OP, batch_dims)?;
    if batch_count == 0 {
        if let Some(u) = u_out {
            write_empty_float(OP, u)?;
        }
        if let Some(s) = s_out {
            write_empty_float(OP, s)?;
        }
        if let Some(vh) = vh_out {
            write_empty_float(OP, vh)?;
        }
        return Ok(());
    }

    if k == 0 {
        if let Some(s) = s_out {
            write_empty_float(OP, s)?;
        }
        if let Some(u) = u_out {
            if full_matrices && m > 0 {
                write_batched_identity_complex(OP, u, batch_count, m)?;
            } else {
                write_empty_float(OP, u)?;
            }
        }
        if let Some(vh) = vh_out {
            if full_matrices && n > 0 {
                write_batched_identity_complex(OP, vh, batch_count, n)?;
            } else {
                write_empty_float(OP, vh)?;
            }
        }
        return Ok(());
    }

    let want_u = u_out.is_some();
    let want_s = s_out.is_some();
    let want_vh = vh_out.is_some();

    match a.dtype {
        DataType::Float64 => {
            let a_dense = from_interleaved(&to_dense::<f64>(a)?);
            let mut u_buf = if want_u {
                Some(try_zeros::<Complex<f64>>(
                    OP,
                    checked_product(OP, &[batch_count, m, u_cols])?,
                )?)
            } else {
                None
            };
            let mut s_buf = if want_s {
                Some(try_zeros::<f64>(
                    OP,
                    checked_product(OP, &[batch_count, k])?,
                )?)
            } else {
                None
            };
            let mut vh_buf = if want_vh {
                Some(try_zeros::<Complex<f64>>(
                    OP,
                    checked_product(OP, &[batch_count, vh_rows, n])?,
                )?)
            } else {
                None
            };
            run_csvd_batches(
                OP,
                &a_dense,
                m,
                n,
                full_matrices,
                u_buf.as_deref_mut(),
                s_buf.as_deref_mut(),
                vh_buf.as_deref_mut(),
                batch_count,
            )?;
            if let (Some(u), Some(buf)) = (u_out, u_buf) {
                write_dense(u, &to_interleaved(&buf))?;
            }
            if let (Some(s), Some(buf)) = (s_out.take(), s_buf) {
                write_dense(s, &buf)?;
            }
            if let (Some(vh), Some(buf)) = (vh_out, vh_buf) {
                write_dense(vh, &to_interleaved(&buf))?;
            }
        }
        DataType::Float32 => {
            let a_dense = from_interleaved(&to_dense::<f32>(a)?);
            let mut u_buf = if want_u {
                Some(try_zeros::<Complex<f32>>(
                    OP,
                    checked_product(OP, &[batch_count, m, u_cols])?,
                )?)
            } else {
                None
            };
            let mut s_buf = if want_s {
                Some(try_zeros::<f32>(
                    OP,
                    checked_product(OP, &[batch_count, k])?,
                )?)
            } else {
                None
            };
            let mut vh_buf = if want_vh {
                Some(try_zeros::<Complex<f32>>(
                    OP,
                    checked_product(OP, &[batch_count, vh_rows, n])?,
                )?)
            } else {
                None
            };
            run_csvd_batches(
                OP,
                &a_dense,
                m,
                n,
                full_matrices,
                u_buf.as_deref_mut(),
                s_buf.as_deref_mut(),
                vh_buf.as_deref_mut(),
                batch_count,
            )?;
            if let (Some(u), Some(buf)) = (u_out, u_buf) {
                write_dense(u, &to_interleaved(&buf))?;
            }
            if let (Some(s), Some(buf)) = (s_out.take(), s_buf) {
                write_dense(s, &buf)?;
            }
            if let (Some(vh), Some(buf)) = (vh_out, vh_buf) {
                write_dense(vh, &to_interleaved(&buf))?;
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_csvd_batches<T: LinalgFloat>(
    op: &str,
    a_dense: &[Complex<T>],
    m: usize,
    n: usize,
    full_matrices: bool,
    mut u_buf: Option<&mut [Complex<T>]>,
    mut s_buf: Option<&mut [T]>,
    mut vh_buf: Option<&mut [Complex<T>]>,
    batch_count: usize,
) -> Result<()> {
    debug_assert!(m > 0 && n > 0);
    let k = m.min(n);
    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };
    let a_len = m * n;

    let outcome: std::result::Result<(), (usize, DecompError)> = if batch_count > 1 {
        let a_slices: Vec<&[Complex<T>]> = a_dense.chunks_exact(a_len).collect();
        let mut u_slices: Vec<Option<&mut [Complex<T>]>> = match u_buf.take() {
            Some(buf) => buf.chunks_exact_mut(m * u_cols).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let mut s_slices: Vec<Option<&mut [T]>> = match s_buf.take() {
            Some(buf) => buf.chunks_exact_mut(k).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let mut vh_slices: Vec<Option<&mut [Complex<T>]>> = match vh_buf.take() {
            Some(buf) => buf.chunks_exact_mut(vh_rows * n).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let results: Vec<std::result::Result<(), (usize, DecompError)>> = a_slices
            .par_iter()
            .zip(u_slices.par_iter_mut())
            .zip(s_slices.par_iter_mut())
            .zip(vh_slices.par_iter_mut())
            .enumerate()
            .map_init(
                ComplexGemmScratch::default,
                |scratch, (batch, (((a_mat, u_mat), s_mat), vh_mat))| {
                    csvd_single(
                        a_mat,
                        m,
                        n,
                        full_matrices,
                        u_mat.as_deref_mut(),
                        s_mat.as_deref_mut(),
                        vh_mat.as_deref_mut(),
                        false,
                        scratch,
                    )
                    .map_err(|err| (batch, err))
                },
            )
            .collect();
        results.into_iter().collect()
    } else {
        let mut scratch = ComplexGemmScratch::default();
        csvd_single(
            a_dense,
            m,
            n,
            full_matrices,
            u_buf,
            s_buf,
            vh_buf,
            true,
            &mut scratch,
        )
        .map_err(|err| (0, err))
    };

    outcome.map_err(|(batch, err)| format_decomp_error(op, batch, err))
}

// ─── linalg_eigh (complex) ───────────────────────────────────────────────────

pub(super) fn exec_eigh_complex(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    uplo: Triangle,
) -> Result<()> {
    const OP: &str = "linalg_eigh";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., N, N, 2]"));
    };
    if outputs.is_empty() || outputs.len() > 2 || outputs[0].is_absent() {
        return Err(failure(
            OP,
            "expected output eigenvalues[..., N] and optional eigenvectors[..., N, N, 2]",
        ));
    }
    check_complex_dtype(OP, a.dtype)?;
    let (batch_dims, m, n) = split_complex_matrix_shape(OP, "A", a.shape)?;
    if m != n {
        return Err(failure(
            OP,
            format_args!(
                "complex input A must be square [..., N, N, 2], got {:?}",
                a.shape
            ),
        ));
    }

    let (w_slice, v_slice) = outputs.split_at_mut(1);
    let w_out = &mut w_slice[0];
    let v_out = v_slice.first_mut().filter(|o| !o.is_absent());

    let mut expected_w = batch_dims.to_vec();
    expected_w.push(n);
    if w_out.dtype != a.dtype || w_out.shape != expected_w.as_slice() {
        return Err(failure(
            OP,
            format_args!(
                "output eigenvalues ({:?}, {:?}) must be real {:?} with shape {expected_w:?} (no trailing 2)",
                w_out.dtype, w_out.shape, a.dtype
            ),
        ));
    }
    if let Some(v) = v_out.as_deref()
        && (v.dtype != a.dtype || v.shape != a.shape)
    {
        return Err(failure(
            OP,
            format_args!(
                "output eigenvectors ({:?}, {:?}) must match input A ({:?}, {:?})",
                v.dtype, v.shape, a.dtype, a.shape
            ),
        ));
    }

    a.validate()?;
    w_out.validate()?;
    if let Some(v) = v_out.as_deref() {
        v.validate()?;
    }

    let batch_count = checked_product(OP, batch_dims)?;
    if batch_count == 0 || n == 0 {
        write_empty_float(OP, w_out)?;
        if let Some(v) = v_out {
            write_empty_float(OP, v)?;
        }
        return Ok(());
    }

    let upper = uplo == Triangle::Upper;
    let want_v = v_out.is_some();

    match a.dtype {
        DataType::Float64 => {
            let a_dense = from_interleaved(&to_dense::<f64>(a)?);
            let mut w_buf = try_zeros::<f64>(OP, batch_count * n)?;
            let mut v_buf = if want_v {
                Some(try_zeros::<Complex<f64>>(OP, batch_count * n * n)?)
            } else {
                None
            };
            run_ceigh_batches(
                OP,
                &a_dense,
                &mut w_buf,
                v_buf.as_deref_mut(),
                n,
                upper,
                batch_count,
            )?;
            write_dense(w_out, &w_buf)?;
            if let (Some(v), Some(buf)) = (v_out, v_buf) {
                write_dense(v, &to_interleaved(&buf))?;
            }
        }
        DataType::Float32 => {
            let a_dense = from_interleaved(&to_dense::<f32>(a)?);
            let mut w_buf = try_zeros::<f32>(OP, batch_count * n)?;
            let mut v_buf = if want_v {
                Some(try_zeros::<Complex<f32>>(OP, batch_count * n * n)?)
            } else {
                None
            };
            run_ceigh_batches(
                OP,
                &a_dense,
                &mut w_buf,
                v_buf.as_deref_mut(),
                n,
                upper,
                batch_count,
            )?;
            write_dense(w_out, &w_buf)?;
            if let (Some(v), Some(buf)) = (v_out, v_buf) {
                write_dense(v, &to_interleaved(&buf))?;
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

fn run_ceigh_batches<T: LinalgFloat>(
    op: &str,
    a_dense: &[Complex<T>],
    w_buf: &mut [T],
    mut v_buf: Option<&mut [Complex<T>]>,
    n: usize,
    upper: bool,
    batch_count: usize,
) -> Result<()> {
    let mat_len = n * n;
    let outcome: std::result::Result<(), (usize, DecompError)> = if batch_count > 1 {
        let mut v_slices: Vec<Option<&mut [Complex<T>]>> = match v_buf.take() {
            Some(buf) => buf.chunks_exact_mut(mat_len).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let results: Vec<std::result::Result<(), (usize, DecompError)>> = a_dense
            .par_chunks_exact(mat_len)
            .zip(w_buf.par_chunks_exact_mut(n))
            .zip(v_slices.par_iter_mut())
            .enumerate()
            .map_init(
                ComplexGemmScratch::default,
                |scratch, (batch, ((a_mat, w_mat), v_mat))| {
                    ceigh_single(a_mat, w_mat, v_mat.as_deref_mut(), n, upper, false, scratch)
                        .map_err(|err| (batch, err))
                },
            )
            .collect();
        results.into_iter().collect()
    } else {
        let mut scratch = ComplexGemmScratch::default();
        ceigh_single(a_dense, w_buf, v_buf, n, upper, true, &mut scratch).map_err(|err| (0, err))
    };
    outcome.map_err(|(batch, err)| format_decomp_error(op, batch, err))
}
