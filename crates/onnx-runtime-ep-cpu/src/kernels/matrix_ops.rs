//! Explicit host implementations for the double-precision matrix contrib ops.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape, matrix_ops::MatrixOp};

use crate::dtype::{to_dense_into, write_dense};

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

fn dense(op: &str, input: &TensorView, count: usize) -> Result<Vec<f64>> {
    let mut values = zeros(op, count)?;
    to_dense_into(op, input, &mut values)?;
    Ok(values)
}

fn cdist(a: &TensorView, b: &TensorView, output: &mut TensorMut, euclidean: bool) -> Result<()> {
    const OP: &str = "CDist";
    let ([m, d], [k, features]) = (a.shape, b.shape) else {
        return Err(failure(OP, "bind rank-2 A[M,D] and B[K,D]"));
    };
    if d != features || output.shape != [*m, *k] {
        return Err(failure(
            OP,
            format_args!(
                "feature dimensions must match and output must have shape [{m},{k}]; got A{:?}, B{:?}, output {:?}",
                a.shape, b.shape, output.shape
            ),
        ));
    }
    let a_count = a.validate()?;
    let b_count = b.validate()?;
    let out_count = output.validate()?;
    if out_count == 0 {
        return write_dense::<f64>(output, &[]);
    }
    let mut result = zeros::<f64>(OP, out_count)?;
    if *d != 0 {
        let a = dense(OP, a, a_count)?;
        let b = dense(OP, b, b_count)?;
        for (a, row) in a.chunks_exact(*d).zip(result.chunks_exact_mut(*k)) {
            for (b, out) in b.chunks_exact(*d).zip(row) {
                let mut sum = 0.0;
                for (&x, &y) in a.iter().zip(b) {
                    let delta = x - y;
                    sum += delta * delta;
                }
                *out = if euclidean { sum.sqrt() } else { sum };
            }
        }
    }
    write_dense(output, &result)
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
        return write_dense::<f64>(output, &[]);
    }
    let n = *n;
    let matrix_len = n * n;
    let mut source = dense(OP, input, count)?;
    let mut result = zeros::<f64>(OP, count)?;
    let mut pivots = zeros::<usize>(OP, n)?;
    let mut column = zeros::<f64>(OP, n)?;
    for (batch, (matrix, inverted)) in source
        .chunks_exact_mut(matrix_len)
        .zip(result.chunks_exact_mut(matrix_len))
        .enumerate()
    {
        if let Some(index) = matrix.iter().position(|x| !x.is_finite()) {
            return Err(failure(
                OP,
                format_args!(
                    "matrix {batch} has non-finite input at row {}, column {}; provide finite entries",
                    index / n,
                    index % n
                ),
            ));
        }
        invert_matrix(matrix, inverted, &mut pivots, &mut column, n).map_err(|pivot| {
            failure(
                OP,
                format_args!(
                    "matrix {batch} is singular at pivot {pivot}; provide an invertible matrix"
                ),
            )
        })?;
    }
    write_dense(output, &result)
}

/// Factor the matrix with row-pivoted LU, then solve against each basis column.
fn invert_matrix(
    lu: &mut [f64],
    result: &mut [f64],
    pivots: &mut [usize],
    column: &mut [f64],
    order: usize,
) -> std::result::Result<(), usize> {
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
