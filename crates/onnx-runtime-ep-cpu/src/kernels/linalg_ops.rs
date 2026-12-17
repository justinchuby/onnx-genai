//! Fast CPU execution-provider kernels for `pkg.torch.aten` opset-1
//! linear-algebra inverse, decomposition, and triangular/LU solve operators:
//! - `linalg_inv`
//! - `linalg_cholesky_ex`
//! - `linalg_solve_triangular`
//! - `linalg_lu_factor_ex`
//! - `linalg_lu_solve`
//! - `linalg_qr`
//! - `linalg_svd`
//! - `linalg_eigh`

pub(crate) mod blas;
pub(crate) mod complex;
mod complex_exec;
pub(crate) mod decompositions;
#[cfg(test)]
mod tests;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, broadcast_shapes,
    linalg_ops::{
        LinalgOp, OPSET, QrMode, TORCH_ATEN_DOMAIN, Triangle, is_supported_dtype,
        is_supported_float,
    },
};
use rayon::prelude::*;

use self::blas::{GemmScratch, LinalgFloat, trsm_blocked};
use self::decompositions::{
    DecompError, cholesky_blocked, eigh_single, invert_matrix_blocked, lu_factor_blocked,
    lu_solve_single, qr_blocked, svd_single,
};
use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};

pub(super) struct Factory;

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CPU {op}: {reason}"))
}

fn check_host_accessible(op: &str, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<()> {
    for (idx, input) in inputs.iter().enumerate() {
        if !input.is_absent() && !input.device.is_host_accessible() {
            return Err(failure(
                op,
                format_args!(
                    "input {idx} is on {:?}; explicitly transfer tensors to CPU before execution",
                    input.device
                ),
            ));
        }
    }
    for (idx, output) in outputs.iter().enumerate() {
        if !output.is_absent() && !output.device.is_host_accessible() {
            return Err(failure(
                op,
                format_args!(
                    "output {idx} is on {:?}; bind host-accessible CPU output tensors",
                    output.device
                ),
            ));
        }
    }
    Ok(())
}

fn try_zeros<T: Default + Clone>(op: &str, len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|err| {
        failure(
            op,
            format_args!("cannot allocate {len} buffer elements: {err}"),
        )
    })?;
    v.resize(len, T::default());
    Ok(v)
}

fn checked_product(op: &str, dims: &[usize]) -> Result<usize> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            failure(
                op,
                format_args!("batch shape {dims:?} element count overflows"),
            )
        })
    })
}

/// Compute broadcast batch index mapping for an operand with batch shape `src_batch`
/// into an output batch shape `out_batch` (`out_batch.len() >= src_batch.len()`).
fn broadcast_batch_strides(src_batch: &[usize], out_batch: &[usize]) -> Vec<usize> {
    let pad = out_batch.len() - src_batch.len();
    let mut src_strides = vec![0usize; out_batch.len()];
    let mut stride = 1usize;
    for i in (0..src_batch.len()).rev() {
        let dim = src_batch[i];
        if dim > 1 {
            src_strides[pad + i] = stride;
        }
        stride *= dim;
    }
    src_strides
}

#[inline]
fn batch_flat_to_src(mut flat: usize, out_batch: &[usize], src_strides: &[usize]) -> usize {
    let mut src = 0usize;
    for i in (0..out_batch.len()).rev() {
        let dim = out_batch[i];
        let coord = flat % dim;
        flat /= dim;
        src += coord * src_strides[i];
    }
    src
}

fn check_float_dtype(op: &str, dtype: DataType) -> Result<()> {
    if !is_supported_float(dtype) {
        return Err(failure(
            op,
            format_args!(
                "unsupported dtype {dtype:?}; expected FLOAT16, BFLOAT16, FLOAT32, or FLOAT64"
            ),
        ));
    }
    Ok(())
}

fn read_f32(op: &str, view: &TensorView) -> Result<Vec<f32>> {
    match view.dtype {
        DataType::Float32 => to_dense::<f32>(view),
        DataType::Float16 | DataType::BFloat16 => Ok(to_dense_f32_widen(op, view)?.into_owned()),
        other => Err(failure(
            op,
            format_args!("expected f16/bf16/f32 tensor, got {other:?}"),
        )),
    }
}

fn write_f32(op: &str, out: &mut TensorMut, data: &[f32]) -> Result<()> {
    match out.dtype {
        DataType::Float32 => write_dense(out, data),
        DataType::Float16 | DataType::BFloat16 => write_dense_f32_narrow(op, out, data),
        other => Err(failure(
            op,
            format_args!("expected f16/bf16/f32 output tensor, got {other:?}"),
        )),
    }
}

fn write_empty_float(op: &str, out: &mut TensorMut) -> Result<()> {
    match out.dtype {
        DataType::Float64 => write_dense::<f64>(out, &[]),
        DataType::Float32 => write_dense::<f32>(out, &[]),
        DataType::Float16 | DataType::BFloat16 => write_dense_f32_narrow(op, out, &[]),
        other => Err(failure(
            op,
            format_args!("expected floating-point output tensor, got {other:?}"),
        )),
    }
}

fn write_batched_identity_typed<T: Copy>(
    out: &mut TensorMut,
    batch_count: usize,
    order: usize,
    zero: T,
    one: T,
) -> Result<()> {
    let elem_count = out.validate()?;
    let mat_len = order * order;
    if elem_count == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<T>();
    if out.is_contiguous() {
        let byte_len = elem_count * std::mem::size_of::<T>();
        // SAFETY: `out.validate()` established a writable contiguous host span of
        // `elem_count` elements (`byte_len` bytes). Zero-filling works for IEEE
        // f16/bf16/f32/f64 (+0.0 is all zero bits).
        unsafe {
            std::ptr::write_bytes(origin.cast::<u8>(), 0, byte_len);
            for b in 0..batch_count {
                let base = b * mat_len;
                for i in 0..order {
                    origin.add(base + i * order + i).write_unaligned(one);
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
            let val = if idx[rank - 2] == idx[rank - 1] {
                one
            } else {
                zero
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

fn write_batched_identity_float(
    op: &str,
    out: &mut TensorMut,
    batch_count: usize,
    order: usize,
) -> Result<()> {
    match out.dtype {
        DataType::Float64 => write_batched_identity_typed(out, batch_count, order, 0.0f64, 1.0f64),
        DataType::Float32 => write_batched_identity_typed(out, batch_count, order, 0.0f32, 1.0f32),
        DataType::Float16 => write_batched_identity_typed(
            out,
            batch_count,
            order,
            half::f16::ZERO.to_bits(),
            half::f16::ONE.to_bits(),
        ),
        DataType::BFloat16 => write_batched_identity_typed(
            out,
            batch_count,
            order,
            half::bf16::ZERO.to_bits(),
            half::bf16::ONE.to_bits(),
        ),
        other => Err(failure(
            op,
            format_args!("expected floating-point output tensor, got {other:?}"),
        )),
    }
}

fn format_decomp_error(op: &str, batch: usize, err: DecompError) -> EpError {
    match err {
        DecompError::NonFinite { row, col } => failure(
            op,
            format_args!(
                "matrix {batch} has non-finite input at row {row}, column {col}; provide finite entries"
            ),
        ),
        DecompError::DidNotConverge {
            block_start,
            block_end,
            max_iters,
        } => failure(
            op,
            format_args!(
                "matrix {batch} failed to converge on block [{block_start}..={block_end}] within {max_iters} iterations; check input conditioning or scale"
            ),
        ),
    }
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let op = LinalgOp::from_node(node).map_err(|reason| failure(&node.op_type, reason))?;
        Ok(Box::new(LinalgKernel(op)))
    }

    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
    ) -> Option<String> {
        if opset != OPSET {
            return Some(format!(
                "CPU {} supports {TORCH_ATEN_DOMAIN} opset {OPSET}, got opset {opset}",
                node.op_type
            ));
        }
        let op = match LinalgOp::from_node(node) {
            Ok(op) => op,
            Err(reason) => return Some(failure(&node.op_type, reason).to_string()),
        };

        let complex = op.is_complex();
        let float_ok = |dt: DataType| dt == DataType::Undefined || is_supported_dtype(dt, complex);
        let float_desc = if complex {
            "FLOAT32 or FLOAT64 (packed complex64/complex128)"
        } else {
            "FLOAT16, BFLOAT16, FLOAT32, or FLOAT64"
        };
        let matches_extent = |a: onnx_runtime_ir::Dim, b: onnx_runtime_ir::Dim| !matches!((a.as_static(), b.as_static()), (Some(x), Some(y)) if x != y);
        let split_mat = |s: &Shape| -> Option<(onnx_runtime_ir::Dim, onnx_runtime_ir::Dim)> {
            if complex {
                match s.as_slice() {
                    [.., m, n, lane] if !matches!(lane.as_static(), Some(d) if d != 2) => {
                        Some((*m, *n))
                    }
                    _ => None,
                }
            } else {
                match s.as_slice() {
                    [.., m, n] => Some((*m, *n)),
                    _ => None,
                }
            }
        };

        match op {
            LinalgOp::Inv { .. } | LinalgOp::Cholesky { .. } | LinalgOp::Eigh { .. } => {
                if let Some(&dt) = dtypes.first()
                    && !float_ok(dt)
                {
                    return Some(format!(
                        "CPU {} requires {float_desc} input, got {dt:?}",
                        op.name()
                    ));
                }
                if let [x] = shapes
                    && !x.is_empty()
                    && !matches!(split_mat(x), Some((m, n)) if matches_extent(m, n))
                {
                    return Some(format!(
                        "CPU {} requires square input {}",
                        op.name(),
                        if complex {
                            "[..., N, N, 2]"
                        } else {
                            "[..., N, N]"
                        }
                    ));
                }
            }
            LinalgOp::LuFactor { .. } | LinalgOp::Qr { .. } | LinalgOp::Svd { .. } => {
                if let Some(&dt) = dtypes.first()
                    && !float_ok(dt)
                {
                    return Some(format!(
                        "CPU {} requires {float_desc} input, got {dt:?}",
                        op.name()
                    ));
                }
                if let [x] = shapes
                    && !x.is_empty()
                    && split_mat(x).is_none()
                {
                    return Some(format!(
                        "CPU {} requires input {}",
                        op.name(),
                        if complex {
                            "[..., M, N, 2] with rank >= 3"
                        } else {
                            "with rank >= 2"
                        }
                    ));
                }
            }
            LinalgOp::TriangularSolve { left, .. } => {
                if dtypes.iter().any(|&dt| !float_ok(dt)) {
                    return Some(format!(
                        "CPU linalg_solve_triangular requires {float_desc} inputs"
                    ));
                }
                if let [a, b] = dtypes
                    && *a != DataType::Undefined
                    && *b != DataType::Undefined
                    && a != b
                {
                    return Some(format!(
                        "CPU linalg_solve_triangular requires matching A and B dtypes, got {a:?} and {b:?}"
                    ));
                }
                if let [a, b] = shapes {
                    if !a.is_empty()
                        && !matches!(split_mat(a), Some((m, n)) if matches_extent(m, n))
                    {
                        return Some(format!(
                            "CPU linalg_solve_triangular requires square A{}",
                            if complex {
                                "[..., N, N, 2]"
                            } else {
                                "[..., N, N]"
                            }
                        ));
                    }
                    if !b.is_empty() && split_mat(b).is_none() {
                        return Some(format!(
                            "CPU linalg_solve_triangular requires B {}",
                            if complex {
                                "[..., M, K, 2] with rank >= 3"
                            } else {
                                "with rank >= 2"
                            }
                        ));
                    }
                    if let (Some((am, an)), Some((bm, bn))) = (split_mat(a), split_mat(b)) {
                        let b_dim = if left { bm } else { bn };
                        if !matches_extent(am, b_dim) || !matches_extent(an, b_dim) {
                            return Some(
                                "CPU linalg_solve_triangular matrix order N must match corresponding B dimension"
                                    .into(),
                            );
                        }
                    }
                }
            }
            LinalgOp::LuSolve { left, .. } => {
                if let [lu_dt, piv_dt, b_dt] = dtypes {
                    if !float_ok(*lu_dt) || !float_ok(*b_dt) {
                        return Some(format!(
                            "CPU linalg_lu_solve requires {float_desc} for LU and B"
                        ));
                    }
                    if *piv_dt != DataType::Undefined && *piv_dt != DataType::Int32 {
                        return Some(format!(
                            "CPU linalg_lu_solve requires INT32 pivots, got {piv_dt:?}"
                        ));
                    }
                    if *lu_dt != DataType::Undefined
                        && *b_dt != DataType::Undefined
                        && lu_dt != b_dt
                    {
                        return Some(format!(
                            "CPU linalg_lu_solve requires matching LU and B dtypes, got {lu_dt:?} and {b_dt:?}"
                        ));
                    }
                }
                if let [lu, piv, b] = shapes {
                    if !lu.is_empty()
                        && !matches!(split_mat(lu), Some((m, n)) if matches_extent(m, n))
                    {
                        return Some(format!(
                            "CPU linalg_lu_solve requires square LU{}",
                            if complex {
                                "[..., N, N, 2]"
                            } else {
                                "[..., N, N]"
                            }
                        ));
                    }
                    if !b.is_empty() && split_mat(b).is_none() {
                        return Some(format!(
                            "CPU linalg_lu_solve requires B {}",
                            if complex {
                                "[..., M, K, 2] with rank >= 3"
                            } else {
                                "with rank >= 2"
                            }
                        ));
                    }
                    if let (Some((lm, ln)), [.., pn], Some((bm, bn))) =
                        (split_mat(lu), piv.as_slice(), split_mat(b))
                    {
                        let b_dim = if left { bm } else { bn };
                        if !matches_extent(lm, *pn)
                            || !matches_extent(ln, *pn)
                            || !matches_extent(lm, b_dim)
                            || !matches_extent(ln, b_dim)
                        {
                            return Some(
                                "CPU linalg_lu_solve requires LU, pivots, and B to agree on matrix order N"
                                    .into(),
                            );
                        }
                    }
                }
            }
        }
        None
    }
}

struct LinalgKernel(LinalgOp);

impl Kernel for LinalgKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op_name = self.0.name();
        check_host_accessible(op_name, inputs, outputs)?;
        match self.0 {
            LinalgOp::Inv { complex: false } => exec_inv(inputs, outputs),
            LinalgOp::Inv { complex: true } => complex_exec::exec_inv_complex(inputs, outputs),
            LinalgOp::Cholesky {
                upper,
                complex: false,
            } => exec_cholesky(inputs, outputs, upper),
            LinalgOp::Cholesky {
                upper,
                complex: true,
            } => complex_exec::exec_cholesky_complex(inputs, outputs, upper),
            LinalgOp::TriangularSolve {
                upper,
                left,
                unitriangular,
                complex: false,
            } => exec_triangular_solve(inputs, outputs, upper, left, unitriangular),
            LinalgOp::TriangularSolve {
                upper,
                left,
                unitriangular,
                complex: true,
            } => complex_exec::exec_triangular_solve_complex(
                inputs,
                outputs,
                upper,
                left,
                unitriangular,
            ),
            LinalgOp::LuFactor {
                pivot,
                complex: false,
            } => exec_lu_factor(inputs, outputs, pivot),
            LinalgOp::LuFactor {
                pivot,
                complex: true,
            } => complex_exec::exec_lu_factor_complex(inputs, outputs, pivot),
            LinalgOp::LuSolve {
                left,
                adjoint,
                complex: false,
            } => exec_lu_solve(inputs, outputs, left, adjoint),
            LinalgOp::LuSolve {
                left,
                adjoint,
                complex: true,
            } => complex_exec::exec_lu_solve_complex(inputs, outputs, left, adjoint),
            LinalgOp::Qr {
                mode,
                complex: false,
            } => exec_qr(inputs, outputs, mode),
            LinalgOp::Qr {
                mode,
                complex: true,
            } => complex_exec::exec_qr_complex(inputs, outputs, mode),
            LinalgOp::Svd {
                full_matrices,
                compute_uv,
                complex: false,
            } => exec_svd(inputs, outputs, full_matrices, compute_uv),
            LinalgOp::Svd {
                full_matrices,
                compute_uv,
                complex: true,
            } => complex_exec::exec_svd_complex(inputs, outputs, full_matrices, compute_uv),
            LinalgOp::Eigh {
                uplo,
                complex: false,
            } => exec_eigh(inputs, outputs, uplo),
            LinalgOp::Eigh {
                uplo,
                complex: true,
            } => complex_exec::exec_eigh_complex(inputs, outputs, uplo),
        }
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

// ─── linalg_inv ──────────────────────────────────────────────────────────────

enum InvertBatchError {
    NonFinite {
        batch: usize,
        row: usize,
        col: usize,
    },
    Singular {
        batch: usize,
        pivot: usize,
    },
}

fn exec_inv(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
    const OP: &str = "linalg_inv";
    let [input] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., N, N]"));
    };
    let [output] = outputs else {
        return Err(failure(OP, "expected 1 output X[..., N, N]"));
    };
    check_float_dtype(OP, input.dtype)?;
    if output.dtype != input.dtype {
        return Err(failure(
            OP,
            format_args!(
                "output dtype {:?} must match input dtype {:?}",
                output.dtype, input.dtype
            ),
        ));
    }
    let [.., m, n] = input.shape else {
        return Err(failure(
            OP,
            format_args!("input A must have rank >= 2, got shape {:?}", input.shape),
        ));
    };
    if m != n || output.shape != input.shape {
        return Err(failure(
            OP,
            format_args!(
                "input trailing dimensions must be square and output must match input shape; got input {:?}, output {:?}",
                input.shape, output.shape
            ),
        ));
    }
    let count = input.validate()?;
    output.validate()?;
    if count == 0 {
        return write_empty_float(OP, output);
    }
    let n = *n;
    match input.dtype {
        DataType::Float64 => {
            let mut source = to_dense::<f64>(input)?;
            let mut result = try_zeros::<f64>(OP, count)?;
            invert_batches(OP, &mut source, &mut result, n)?;
            write_dense(output, &result)
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let mut source = read_f32(OP, input)?;
            let mut result = try_zeros::<f32>(OP, count)?;
            invert_batches(OP, &mut source, &mut result, n)?;
            write_f32(OP, output, &result)
        }
        _ => unreachable!(),
    }
}

fn invert_batches<T: LinalgFloat>(
    op: &str,
    source: &mut [T],
    result: &mut [T],
    n: usize,
) -> Result<()> {
    let matrix_len = n * n;
    let batch_count = source.len() / matrix_len;

    let run_one = |batch: usize,
                   matrix: &mut [T],
                   inverted: &mut [T],
                   allow_parallel: bool,
                   scratch: &mut GemmScratch<T>|
     -> std::result::Result<(), InvertBatchError> {
        if let Some(index) = matrix.iter().position(|x| !x.is_finite()) {
            return Err(InvertBatchError::NonFinite {
                batch,
                row: index / n,
                col: index % n,
            });
        }
        invert_matrix_blocked(matrix, inverted, n, allow_parallel, scratch)
            .map_err(|pivot| InvertBatchError::Singular { batch, pivot })
    };

    let outcome: std::result::Result<(), InvertBatchError> = if batch_count > 1 {
        let batch_results: Vec<std::result::Result<(), InvertBatchError>> = source
            .par_chunks_exact_mut(matrix_len)
            .zip(result.par_chunks_exact_mut(matrix_len))
            .enumerate()
            .map_init(GemmScratch::default, |scratch, (batch, (m_in, m_out))| {
                run_one(batch, m_in, m_out, false, scratch)
            })
            .collect();
        batch_results.into_iter().collect()
    } else {
        let mut scratch = GemmScratch::default();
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

// ─── linalg_cholesky_ex ──────────────────────────────────────────────────────

fn exec_cholesky(inputs: &[TensorView], outputs: &mut [TensorMut], upper: bool) -> Result<()> {
    const OP: &str = "linalg_cholesky_ex";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., N, N]"));
    };
    if outputs.is_empty() || outputs.len() > 2 || outputs[0].is_absent() {
        return Err(failure(
            OP,
            "expected output L[..., N, N] and optional output info[...]",
        ));
    }
    check_float_dtype(OP, a.dtype)?;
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
    let [batch_dims @ .., m, n] = a.shape else {
        return Err(failure(
            OP,
            format_args!("input A must have rank >= 2, got shape {:?}", a.shape),
        ));
    };
    if m != n || l_out.shape != a.shape {
        return Err(failure(
            OP,
            format_args!(
                "input A must be square [..., N, N] and output L must match; got A {:?}, L {:?}",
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

    let n = *n;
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
            let mut work = to_dense::<f64>(a)?;
            let infos = run_cholesky_batches(OP, &mut work, n, batch_count, upper, return_info)?;
            write_dense(l_out, &work)?;
            infos
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let mut work = read_f32(OP, a)?;
            let infos = run_cholesky_batches(OP, &mut work, n, batch_count, upper, return_info)?;
            write_f32(OP, l_out, &work)?;
            infos
        }
        _ => unreachable!(),
    };

    if let Some(info) = info_out {
        write_dense(info, &infos)?;
    }
    Ok(())
}

fn run_cholesky_batches<T: LinalgFloat>(
    op: &str,
    work: &mut [T],
    n: usize,
    batch_count: usize,
    upper: bool,
    return_info: bool,
) -> Result<Vec<i32>> {
    let mat_len = n * n;
    let infos: Vec<i32> = if batch_count > 1 {
        work.par_chunks_exact_mut(mat_len)
            .map_init(GemmScratch::default, |scratch, mat| {
                cholesky_blocked(mat, n, upper, false, scratch)
            })
            .collect()
    } else {
        let mut scratch = GemmScratch::default();
        vec![cholesky_blocked(work, n, upper, true, &mut scratch)]
    };

    if !return_info
        && let Some((batch, &minor)) = infos.iter().enumerate().find(|&(_, &info)| info != 0)
    {
        return Err(failure(
            op,
            format_args!(
                "matrix {batch} is not positive definite (leading minor {minor} failed); \
                 provide a symmetric positive-definite matrix or bind the optional `info` output"
            ),
        ));
    }
    Ok(infos)
}

// ─── TriangularSolve ─────────────────────────────────────────────────────────

fn exec_triangular_solve(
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
    check_float_dtype(OP, a.dtype)?;
    if b.dtype != a.dtype || x_out.dtype != a.dtype {
        return Err(failure(
            OP,
            format_args!(
                "A, B, and X must share the same floating dtype; got A {:?}, B {:?}, X {:?}",
                a.dtype, b.dtype, x_out.dtype
            ),
        ));
    }
    let [a_batch @ .., am, an] = a.shape else {
        return Err(failure(
            OP,
            format_args!("A must have rank >= 2, got {:?}", a.shape),
        ));
    };
    let [b_batch @ .., bm, bn] = b.shape else {
        return Err(failure(
            OP,
            format_args!("B must have rank >= 2, got {:?}", b.shape),
        ));
    };
    if am != an {
        return Err(failure(
            OP,
            format_args!(
                "A trailing dimensions must be square [..., N, N], got {:?}",
                a.shape
            ),
        ));
    }
    let n = *an;
    let (b_match, rhs) = if left { (*bm, *bn) } else { (*bn, *bm) };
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
    expected_out.push(*bm);
    expected_out.push(*bn);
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

    match a.dtype {
        DataType::Float64 => {
            let a_dense = to_dense::<f64>(a)?;
            let b_dense = to_dense::<f64>(b)?;
            let mut x = try_zeros::<f64>(OP, out_count)?;
            run_trsm_batches(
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
            write_dense(x_out, &x)
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let a_dense = read_f32(OP, a)?;
            let b_dense = read_f32(OP, b)?;
            let mut x = try_zeros::<f32>(OP, out_count)?;
            run_trsm_batches(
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
            write_f32(OP, x_out, &x)
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_trsm_batches<T: LinalgFloat>(
    a_dense: &[T],
    b_dense: &[T],
    x: &mut [T],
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
            GemmScratch::default,
            |scratch, (batch, x_mat)| {
                let a_idx = batch_flat_to_src(batch, out_batch, a_strides);
                let b_idx = batch_flat_to_src(batch, out_batch, b_strides);
                x_mat.copy_from_slice(&b_dense[b_idx * b_mat_len..(b_idx + 1) * b_mat_len]);
                let a_mat = &a_dense[a_idx * a_mat_len..(a_idx + 1) * a_mat_len];
                trsm_blocked(
                    left,
                    upper,
                    false,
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
        let mut scratch = GemmScratch::default();
        trsm_blocked(
            left,
            upper,
            false,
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

// ─── LuFactor ────────────────────────────────────────────────────────────────

fn exec_lu_factor(inputs: &[TensorView], outputs: &mut [TensorMut], pivot: bool) -> Result<()> {
    const OP: &str = "linalg_lu_factor_ex";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., M, N]"));
    };
    if outputs.len() < 2 || outputs.len() > 3 || outputs[0].is_absent() || outputs[1].is_absent() {
        return Err(failure(
            OP,
            "expected outputs (LU, pivots) and optional third output info",
        ));
    }
    check_float_dtype(OP, a.dtype)?;
    let (lu_slice, rest) = outputs.split_at_mut(1);
    let (piv_slice, info_slice) = rest.split_at_mut(1);
    let lu_out = &mut lu_slice[0];
    let piv_out = &mut piv_slice[0];
    let info_out = info_slice.first_mut().filter(|o| !o.is_absent());

    let [batch_dims @ .., m, n] = a.shape else {
        return Err(failure(
            OP,
            format_args!("input A must have rank >= 2, got {:?}", a.shape),
        ));
    };
    let (m, n) = (*m, *n);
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
            let mut lu = to_dense::<f64>(a)?;
            let infos = run_lu_batches(&mut lu, &mut pivots, m, n, batch_count, pivot);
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
            write_dense(lu_out, &lu)?;
            infos
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let mut lu = read_f32(OP, a)?;
            let infos = run_lu_batches(&mut lu, &mut pivots, m, n, batch_count, pivot);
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
            write_f32(OP, lu_out, &lu)?;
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

fn run_lu_batches<T: LinalgFloat>(
    lu: &mut [T],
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
            .map_init(GemmScratch::default, |scratch, (mat, piv)| {
                lu_factor_blocked(mat, piv, m, n, do_pivot, false, false, scratch)
            })
            .collect()
    } else {
        let mut scratch = GemmScratch::default();
        vec![lu_factor_blocked(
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

// ─── LuSolve ─────────────────────────────────────────────────────────────────

fn exec_lu_solve(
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
    check_float_dtype(OP, lu.dtype)?;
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

    let [lu_batch @ .., lu_m, lu_n] = lu.shape else {
        return Err(failure(
            OP,
            format_args!("LU must have rank >= 2, got {:?}", lu.shape),
        ));
    };
    let [piv_batch @ .., piv_n] = pivots.shape else {
        return Err(failure(
            OP,
            format_args!("pivots must have rank >= 1, got {:?}", pivots.shape),
        ));
    };
    let [b_batch @ .., bm, bn] = b.shape else {
        return Err(failure(
            OP,
            format_args!("B must have rank >= 2, got {:?}", b.shape),
        ));
    };
    if lu_m != lu_n {
        return Err(failure(
            OP,
            format_args!("LU trailing dimensions must be square, got {:?}", lu.shape),
        ));
    }
    let n = *lu_n;
    if *piv_n != n {
        return Err(failure(
            OP,
            format_args!("pivots trailing dimension {piv_n} must match LU order {n}"),
        ));
    }
    let (b_match, rhs) = if left { (*bm, *bn) } else { (*bn, *bm) };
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
    expected_out.push(*bm);
    expected_out.push(*bn);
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

    match lu.dtype {
        DataType::Float64 => {
            let lu_dense = to_dense::<f64>(lu)?;
            let b_dense = to_dense::<f64>(b)?;
            let mut x = try_zeros::<f64>(OP, out_count)?;
            run_lu_solve_batches(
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
            write_dense(x_out, &x)
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let lu_dense = read_f32(OP, lu)?;
            let b_dense = read_f32(OP, b)?;
            let mut x = try_zeros::<f32>(OP, out_count)?;
            run_lu_solve_batches(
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
            write_f32(OP, x_out, &x)
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_lu_solve_batches<T: LinalgFloat>(
    op: &str,
    lu_dense: &[T],
    piv_dense: &[i32],
    b_dense: &[T],
    x: &mut [T],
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
            .map_init(GemmScratch::default, |scratch, (batch, x_mat)| {
                let lu_idx = batch_flat_to_src(batch, out_batch, lu_strides);
                let piv_idx = batch_flat_to_src(batch, out_batch, piv_strides);
                let b_idx = batch_flat_to_src(batch, out_batch, b_strides);
                x_mat.copy_from_slice(&b_dense[b_idx * b_len..(b_idx + 1) * b_len]);
                lu_solve_single(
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
        let mut scratch = GemmScratch::default();
        lu_solve_single(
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
                 expected 1..={n} from LuFactor"
            ),
        )
    })
}

// ─── Qr ──────────────────────────────────────────────────────────────────────

fn exec_qr(inputs: &[TensorView], outputs: &mut [TensorMut], mode: QrMode) -> Result<()> {
    const OP: &str = "linalg_qr";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., M, N]"));
    };
    if outputs.len() != 2 {
        return Err(failure(OP, "expected 2 output slots (Q, R)"));
    }
    check_float_dtype(OP, a.dtype)?;
    let [batch_dims @ .., m, n] = a.shape else {
        return Err(failure(
            OP,
            format_args!("input A must have rank >= 2, got {:?}", a.shape),
        ));
    };
    let (m, n) = (*m, *n);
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
            // Accept either rank-preserving [..., 0, 0] or PyTorch-style [0] empty Q.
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

    // Handle zero-area matrices (min(M, N) == 0) before allocating slice tables or
    // multiplying dimensions of unbound factors.
    if k == 0 {
        if let Some(r) = r_out {
            write_empty_float(OP, r)?;
        }
        if let Some(q) = q_out {
            if mode == QrMode::Complete && m > 0 {
                write_batched_identity_float(OP, q, batch_count, m)?;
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
            let mut a_work = to_dense::<f64>(a)?;
            let mut q_buf = if want_q {
                Some(try_zeros::<f64>(
                    OP,
                    checked_product(OP, &[batch_count, m, q_cols])?,
                )?)
            } else {
                None
            };
            let mut r_buf = if want_r {
                Some(try_zeros::<f64>(
                    OP,
                    checked_product(OP, &[batch_count, r_rows, n])?,
                )?)
            } else {
                None
            };
            run_qr_batches(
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
                write_dense(q, &buf)?;
            }
            if let (Some(r), Some(buf)) = (r_out, r_buf) {
                write_dense(r, &buf)?;
            }
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let mut a_work = read_f32(OP, a)?;
            let mut q_buf = if want_q {
                Some(try_zeros::<f32>(
                    OP,
                    checked_product(OP, &[batch_count, m, q_cols])?,
                )?)
            } else {
                None
            };
            let mut r_buf = if want_r {
                Some(try_zeros::<f32>(
                    OP,
                    checked_product(OP, &[batch_count, r_rows, n])?,
                )?)
            } else {
                None
            };
            run_qr_batches(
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
                write_f32(OP, q, &buf)?;
            }
            if let (Some(r), Some(buf)) = (r_out, r_buf) {
                write_f32(OP, r, &buf)?;
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_qr_batches<T: LinalgFloat>(
    a_work: &mut [T],
    mut q_buf: Option<&mut [T]>,
    mut r_buf: Option<&mut [T]>,
    m: usize,
    n: usize,
    q_cols: usize,
    r_rows: usize,
    batch_count: usize,
) {
    debug_assert!(m > 0 && n > 0);
    let a_len = m * n;

    if batch_count > 1 {
        let mut a_slices: Vec<&mut [T]> = a_work.chunks_exact_mut(a_len).collect();
        let mut q_slices: Vec<Option<&mut [T]>> = match q_buf.take() {
            Some(buf) => buf.chunks_exact_mut(m * q_cols).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let mut r_slices: Vec<Option<&mut [T]>> = match r_buf.take() {
            Some(buf) => buf.chunks_exact_mut(r_rows * n).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        a_slices
            .par_iter_mut()
            .zip(q_slices.par_iter_mut())
            .zip(r_slices.par_iter_mut())
            .for_each_init(GemmScratch::default, |scratch, ((a_mat, q_mat), r_mat)| {
                qr_blocked(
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
            });
    } else {
        let mut scratch = GemmScratch::default();
        qr_blocked(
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

// ─── Svd ─────────────────────────────────────────────────────────────────────

fn exec_svd(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    full_matrices: bool,
    compute_uv: bool,
) -> Result<()> {
    const OP: &str = "linalg_svd";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., M, N]"));
    };
    check_float_dtype(OP, a.dtype)?;
    let [batch_dims @ .., m, n] = a.shape else {
        return Err(failure(
            OP,
            format_args!("input A must have rank >= 2, got {:?}", a.shape),
        ));
    };
    let (m, n) = (*m, *n);
    let k = m.min(n);

    // Resolve output slots: either 1-output (S) when compute_uv=0, or 3-output (U, S, Vh).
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
                    "output S dtype {:?} must match A dtype {:?}",
                    s.dtype, a.dtype
                ),
            ));
        }
        let mut expected = batch_dims.to_vec();
        expected.push(k);
        if s.shape != expected.as_slice() {
            return Err(failure(
                OP,
                format_args!("output S shape {:?} must match {expected:?}", s.shape),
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

    // Handle zero-area matrices (min(M, N) == 0) directly so unbound full_matrices
    // factors never compute m * m / n * n and no per-batch slice tables are built.
    if k == 0 {
        if let Some(s) = s_out {
            write_empty_float(OP, s)?;
        }
        if let Some(u) = u_out {
            if full_matrices && m > 0 {
                write_batched_identity_float(OP, u, batch_count, m)?;
            } else {
                write_empty_float(OP, u)?;
            }
        }
        if let Some(vh) = vh_out {
            if full_matrices && n > 0 {
                write_batched_identity_float(OP, vh, batch_count, n)?;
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
            let a_dense = to_dense::<f64>(a)?;
            let mut u_buf = if want_u {
                Some(try_zeros::<f64>(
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
                Some(try_zeros::<f64>(
                    OP,
                    checked_product(OP, &[batch_count, vh_rows, n])?,
                )?)
            } else {
                None
            };
            run_svd_batches(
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
                write_dense(u, &buf)?;
            }
            if let (Some(s), Some(buf)) = (s_out.take(), s_buf) {
                write_dense(s, &buf)?;
            }
            if let (Some(vh), Some(buf)) = (vh_out, vh_buf) {
                write_dense(vh, &buf)?;
            }
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let a_dense = read_f32(OP, a)?;
            let mut u_buf = if want_u {
                Some(try_zeros::<f32>(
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
                Some(try_zeros::<f32>(
                    OP,
                    checked_product(OP, &[batch_count, vh_rows, n])?,
                )?)
            } else {
                None
            };
            run_svd_batches(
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
                write_f32(OP, u, &buf)?;
            }
            if let (Some(s), Some(buf)) = (s_out.take(), s_buf) {
                write_f32(OP, s, &buf)?;
            }
            if let (Some(vh), Some(buf)) = (vh_out, vh_buf) {
                write_f32(OP, vh, &buf)?;
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_svd_batches<T: LinalgFloat>(
    op: &str,
    a_dense: &[T],
    m: usize,
    n: usize,
    full_matrices: bool,
    mut u_buf: Option<&mut [T]>,
    mut s_buf: Option<&mut [T]>,
    mut vh_buf: Option<&mut [T]>,
    batch_count: usize,
) -> Result<()> {
    debug_assert!(m > 0 && n > 0);
    let k = m.min(n);
    let u_cols = if full_matrices { m } else { k };
    let vh_rows = if full_matrices { n } else { k };
    let a_len = m * n;

    let outcome: std::result::Result<(), (usize, DecompError)> = if batch_count > 1 {
        let a_slices: Vec<&[T]> = a_dense.chunks_exact(a_len).collect();
        let mut u_slices: Vec<Option<&mut [T]>> = match u_buf.take() {
            Some(buf) => buf.chunks_exact_mut(m * u_cols).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let mut s_slices: Vec<Option<&mut [T]>> = match s_buf.take() {
            Some(buf) => buf.chunks_exact_mut(k).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let mut vh_slices: Vec<Option<&mut [T]>> = match vh_buf.take() {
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
                GemmScratch::default,
                |scratch, (batch, (((a_mat, u_mat), s_mat), vh_mat))| {
                    svd_single(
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
        let mut scratch = GemmScratch::default();
        svd_single(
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

// ─── linalg_eigh ─────────────────────────────────────────────────────────────

fn exec_eigh(inputs: &[TensorView], outputs: &mut [TensorMut], uplo: Triangle) -> Result<()> {
    const OP: &str = "linalg_eigh";
    let [a] = inputs else {
        return Err(failure(OP, "expected 1 input A[..., N, N]"));
    };
    if outputs.is_empty() || outputs.len() > 2 || outputs[0].is_absent() {
        return Err(failure(
            OP,
            "expected output eigenvalues[..., N] and optional eigenvectors[..., N, N]",
        ));
    }
    check_float_dtype(OP, a.dtype)?;
    let [batch_dims @ .., m, n] = a.shape else {
        return Err(failure(
            OP,
            format_args!("input A must have rank >= 2, got {:?}", a.shape),
        ));
    };
    if m != n {
        return Err(failure(
            OP,
            format_args!("input A must be square [..., N, N], got {:?}", a.shape),
        ));
    }
    let n = *n;

    let (w_slice, v_slice) = outputs.split_at_mut(1);
    let w_out = &mut w_slice[0];
    let v_out = v_slice.first_mut().filter(|o| !o.is_absent());

    let mut expected_w = batch_dims.to_vec();
    expected_w.push(n);
    if w_out.dtype != a.dtype || w_out.shape != expected_w.as_slice() {
        return Err(failure(
            OP,
            format_args!(
                "output eigenvalues ({:?}, {:?}) must be {:?} with shape {expected_w:?}",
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
            let a_dense = to_dense::<f64>(a)?;
            let mut w_buf = try_zeros::<f64>(OP, batch_count * n)?;
            let mut v_buf = if want_v {
                Some(try_zeros::<f64>(OP, batch_count * n * n)?)
            } else {
                None
            };
            run_eigh_batches(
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
                write_dense(v, &buf)?;
            }
        }
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
            let a_dense = read_f32(OP, a)?;
            let mut w_buf = try_zeros::<f32>(OP, batch_count * n)?;
            let mut v_buf = if want_v {
                Some(try_zeros::<f32>(OP, batch_count * n * n)?)
            } else {
                None
            };
            run_eigh_batches(
                OP,
                &a_dense,
                &mut w_buf,
                v_buf.as_deref_mut(),
                n,
                upper,
                batch_count,
            )?;
            write_f32(OP, w_out, &w_buf)?;
            if let (Some(v), Some(buf)) = (v_out, v_buf) {
                write_f32(OP, v, &buf)?;
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}

fn run_eigh_batches<T: LinalgFloat>(
    op: &str,
    a_dense: &[T],
    w_buf: &mut [T],
    mut v_buf: Option<&mut [T]>,
    n: usize,
    upper: bool,
    batch_count: usize,
) -> Result<()> {
    let mat_len = n * n;
    let outcome: std::result::Result<(), (usize, DecompError)> = if batch_count > 1 {
        let mut v_slices: Vec<Option<&mut [T]>> = match v_buf.take() {
            Some(buf) => buf.chunks_exact_mut(mat_len).map(Some).collect(),
            None => (0..batch_count).map(|_| None).collect(),
        };
        let results: Vec<std::result::Result<(), (usize, DecompError)>> = a_dense
            .par_chunks_exact(mat_len)
            .zip(w_buf.par_chunks_exact_mut(n))
            .zip(v_slices.par_iter_mut())
            .enumerate()
            .map_init(
                GemmScratch::default,
                |scratch, (batch, ((a_mat, w_mat), v_mat))| {
                    eigh_single(a_mat, w_mat, v_mat.as_deref_mut(), n, upper, false, scratch)
                        .map_err(|err| (batch, err))
                },
            )
            .collect();
        results.into_iter().collect()
    } else {
        let mut scratch = GemmScratch::default();
        eigh_single(a_dense, w_buf, v_buf, n, upper, true, &mut scratch).map_err(|err| (0, err))
    };
    outcome.map_err(|(batch, err)| format_decomp_error(op, batch, err))
}
