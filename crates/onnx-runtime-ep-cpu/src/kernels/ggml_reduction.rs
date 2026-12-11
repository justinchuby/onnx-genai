use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, ai_ggml::reduction::Reduction};

use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};

pub(super) struct Factory;
struct Reduce(Reduction);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let op = Reduction::parse(&node.op_type).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "unknown ggml reduction {}; use a registered reduction",
                node.op_type
            ))
        })?;
        Ok(Box::new(Reduce(op)))
    }
}

impl Kernel for Reduce {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.0;
        let invalid = |detail: String| EpError::KernelFailed(format!("{}: {detail}", op.name()));
        let ([x, rest @ ..], [out]) = (inputs, outputs) else {
            return Err(invalid("bind the reduction inputs and one output".into()));
        };
        let (dtype, shape) = op.signature(x.dtype, x.shape).map_err(invalid)?;
        if out.dtype != dtype || out.shape != shape {
            return Err(invalid(format!(
                "bind output as {dtype:?} with shape {shape:?}"
            )));
        }
        if op == Reduction::CountEqual {
            let [y] = rest else {
                return Err(invalid("bind both INT32 inputs A and B".into()));
            };
            if y.dtype != x.dtype || y.shape != x.shape {
                return Err(invalid("bind B with the same INT32 shape as A".into()));
            }
            crate::strided::validate_host_storage::<i32>(op.name(), "A", x)?;
            crate::strided::validate_host_storage::<i32>(op.name(), "B", y)?;
            let a = to_dense::<i32>(x)?;
            let b = to_dense::<i32>(y)?;
            let count = a.iter().zip(&b).filter(|(a, b)| a == b).count();
            return write_dense(out, &[count as i64]);
        }
        if !rest.is_empty() {
            return Err(invalid("bind one input X".into()));
        }
        let width = x.shape[x.shape.len() - 1];
        let values = to_dense_f32_widen(op.name(), x)?;
        let rows = values.chunks_exact(width);
        let sum_row = |row: &[f32]| row.iter().fold(0.0_f64, |sum, &x| sum + f64::from(x));

        match op {
            Reduction::Sum => {
                let sum = if x.dtype == DataType::Float32 {
                    rows.fold(0.0_f64, |sum, row| sum + sum_row(row)) as f32
                } else {
                    rows.fold(0.0_f32, |sum, row| {
                        sum + row.iter().fold(0.0_f32, |sum, &x| sum + x)
                    })
                };
                write_dense_f32_narrow(op.name(), out, &[sum])
            }
            Reduction::SumRows | Reduction::Mean => {
                let mut result = Vec::new();
                result.try_reserve_exact(rows.len()).map_err(|_| {
                    invalid("cannot allocate row results; reduce the input shape".into())
                })?;
                for row in rows {
                    let sum = sum_row(row) as f32;
                    result.push(if op == Reduction::Mean {
                        sum / width as f32
                    } else {
                        sum
                    });
                }
                write_dense(out, &result)
            }
            Reduction::CumSum => {
                let mut result = Vec::new();
                result.try_reserve_exact(values.len()).map_err(|_| {
                    invalid("cannot allocate cumulative results; reduce the input shape".into())
                })?;
                for row in rows {
                    let mut sum = row[0];
                    result.push(sum);
                    for &value in &row[1..] {
                        sum += value;
                        result.push(sum);
                    }
                }
                write_dense(out, &result)
            }
            Reduction::ArgMax => {
                let mut result = Vec::new();
                result.try_reserve_exact(rows.len()).map_err(|_| {
                    invalid("cannot allocate row indices; reduce the input shape".into())
                })?;
                for row in rows {
                    // ggml's ordered MAX picks the right operand on equality
                    // or NaN. An index is written only when it equals MAX.
                    let mut max = f32::NEG_INFINITY;
                    let mut idx = 0;
                    for (i, &value) in row.iter().enumerate() {
                        max = if max > value { max } else { value };
                        if max == value {
                            idx = i as i32;
                        }
                    }
                    result.push(idx);
                }
                write_dense(out, &result)
            }
            Reduction::CountEqual => unreachable!("validated binary path above"),
        }
    }
}
