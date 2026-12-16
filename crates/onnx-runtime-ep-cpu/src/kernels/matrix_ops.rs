//! Host implementations for the Microsoft matrix contrib ops (`CDist` and `Inverse`).

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, Shape, linalg_ops::is_supported_float, matrix_ops::MatrixOp,
};
use rayon::prelude::*;

use crate::dtype::{
    to_dense, to_dense_f32_widen, to_dense_into, write_dense, write_dense_f32_narrow,
};
use crate::kernels::linalg_ops::{
    blas::{GemmScratch, LinalgFloat},
    decompositions::invert_matrix_blocked,
};

pub(super) struct Factory;

fn failure(op: &str, reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("CPU {op}: {reason}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(MatrixKernel(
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
        match op {
            MatrixOp::CDist { .. } => {
                if dtypes
                    .iter()
                    .any(|&dtype| !matches!(dtype, DataType::Float64 | DataType::Undefined))
                {
                    return Some("CPU CDist requires FLOAT64 inputs".into());
                }
            }
            MatrixOp::Inverse => {
                if dtypes
                    .iter()
                    .any(|&dtype| dtype != DataType::Undefined && !is_supported_float(dtype))
                {
                    return Some(
                        "CPU Inverse requires FLOAT16, BFLOAT16, FLOAT32, or FLOAT64 inputs".into(),
                    );
                }
            }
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

struct MatrixKernel(MatrixOp);

impl Kernel for MatrixKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.0.name();
        let [output] = outputs else {
            return Err(failure(op, "bind one output"));
        };
        if !output.device.is_host_accessible()
            || inputs
                .iter()
                .any(|input| !input.device.is_host_accessible())
        {
            return Err(failure(op, "bind host-accessible tensors"));
        }
        match (self.0, inputs) {
            (MatrixOp::CDist { euclidean }, [a, b]) => {
                if a.dtype != DataType::Float64
                    || b.dtype != DataType::Float64
                    || output.dtype != DataType::Float64
                {
                    return Err(failure(op, "bind FLOAT64 tensors accessible from the host"));
                }
                cdist(a, b, output, euclidean)
            }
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
    if !is_supported_float(input.dtype) || output.dtype != input.dtype {
        return Err(failure(
            OP,
            format_args!(
                "expected matching FLOAT16, BFLOAT16, FLOAT32, or FLOAT64 input and output; got {:?} and {:?}",
                input.dtype, output.dtype
            ),
        ));
    }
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
        return match input.dtype {
            DataType::Float64 => write_dense::<f64>(output, &[]),
            DataType::Float32 => write_dense::<f32>(output, &[]),
            DataType::Float16 | DataType::BFloat16 => write_dense_f32_narrow(OP, output, &[]),
            _ => unreachable!(),
        };
    }
    let n = *n;
    match input.dtype {
        DataType::Float64 => {
            let mut source = dense(OP, input, count)?;
            let mut result = zeros::<f64>(OP, count)?;
            invert_batches(OP, &mut source, &mut result, n)?;
            write_dense(output, &result)
        }
        DataType::Float32 => {
            let mut source = to_dense::<f32>(input)?;
            let mut result = zeros::<f32>(OP, count)?;
            invert_batches(OP, &mut source, &mut result, n)?;
            write_dense(output, &result)
        }
        DataType::Float16 | DataType::BFloat16 => {
            let mut source = to_dense_f32_widen(OP, input)?.into_owned();
            let mut result = zeros::<f32>(OP, count)?;
            invert_batches(OP, &mut source, &mut result, n)?;
            write_dense_f32_narrow(OP, output, &result)
        }
        _ => unreachable!(),
    }
}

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
        // Report the lowest batch index deterministically when multiple fail.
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
