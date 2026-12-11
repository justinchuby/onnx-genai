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

pub(super) struct RepeatBackFactory;
struct RepeatBack {
    source: Vec<usize>,
    target: Vec<usize>,
}

impl KernelFactory for RepeatBackFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let [source] = input_shapes else {
            return Err(repeat_back_error("bind one input X"));
        };
        let target =
            onnx_runtime_ir::ai_ggml::reduction::repeat_back_shape(node, DataType::Float32, source)
                .map_err(repeat_back_error)?;
        Ok(Box::new(RepeatBack {
            source: source.clone(),
            target,
        }))
    }
}

fn repeat_back_error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("RepeatBack: {detail}"))
}

impl Kernel for RepeatBack {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x], [out]) = (inputs, outputs) else {
            return Err(repeat_back_error(
                "bind one FLOAT input X and one FLOAT output",
            ));
        };
        if x.dtype != DataType::Float32
            || out.dtype != DataType::Float32
            || x.shape != self.source
            || out.shape != self.target
        {
            return Err(repeat_back_error(format!(
                "bind FLOAT X with shape {:?} and FLOAT output with shape {:?}",
                self.source, self.target,
            )));
        }
        let values = to_dense_f32_widen("RepeatBack", x)?;
        let source_width = self.source[self.source.len() - 1];
        let target_width = self.target[self.target.len() - 1];
        let mut result = Vec::new();
        let elements = self.target.iter().product();
        result
            .try_reserve_exact(elements)
            .map_err(|_| repeat_back_error("cannot allocate output; reduce the target shape"))?;
        result.resize(elements, 0_f32);

        // For each output lane, source row-major order visits its repeat
        // factors in the same order as ggml's outer-to-inner repeat loops.
        for (row, values) in values.chunks_exact(source_width).enumerate() {
            let mut index = row;
            let mut offset = 0;
            let mut stride = target_width;
            for (&source, &target) in self
                .source
                .iter()
                .rev()
                .skip(1)
                .zip(self.target.iter().rev().skip(1))
            {
                offset += (index % source % target) * stride;
                stride *= target;
                index /= source;
            }
            let output = &mut result[offset..offset + target_width];
            for tile in values.chunks_exact(target_width) {
                for (acc, &x) in output.iter_mut().zip(tile) {
                    *acc += x;
                }
            }
        }
        write_dense(out, &result)
    }
}

pub(super) struct GetRowsBackFactory;
struct GetRowsBack {
    count: usize,
    shape: [usize; 2],
}

impl KernelFactory for GetRowsBackFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let [updates, ids] = input_shapes else {
            return Err(get_rows_back_error("bind updates DY and IDs"));
        };
        let shape = onnx_runtime_ir::ai_ggml::reduction::get_rows_back_shape(node, updates, ids)
            .map_err(get_rows_back_error)?;
        Ok(Box::new(GetRowsBack {
            count: ids[0],
            shape,
        }))
    }
}

fn get_rows_back_error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("GetRowsBack: {detail}"))
}

impl Kernel for GetRowsBack {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([dy, ids], [out]) = (inputs, outputs) else {
            return Err(get_rows_back_error("bind DY, IDs and DX"));
        };
        let [rows, width] = self.shape;
        if !matches!(dy.dtype, DataType::Float32 | DataType::Float16)
            || dy.shape != [self.count, width]
            || ids.dtype != DataType::Int32
            || ids.shape != [self.count]
            || out.dtype != DataType::Float32
            || out.shape != self.shape
        {
            return Err(get_rows_back_error(format!(
                "bind FLOAT or FLOAT16 DY [{}, {width}], INT32 IDs [{}], and FLOAT DX [{rows}, {width}]",
                self.count, self.count,
            )));
        }
        crate::strided::validate_host_storage::<i32>("GetRowsBack", "IDs", ids)?;
        let ids = to_dense::<i32>(ids)?;
        if let Some((i, &id)) = ids
            .iter()
            .enumerate()
            .find(|(_, id)| !(0..rows as i32).contains(id))
        {
            return Err(get_rows_back_error(format!(
                "IDs[{i}] is {id}, expected a row in [0, {rows})"
            )));
        }
        let dy = to_dense_f32_widen("GetRowsBack", dy)?;
        let mut dx = Vec::new();
        dx.try_reserve_exact(rows * width)
            .map_err(|_| get_rows_back_error("cannot allocate DX; reduce rows or update width"))?;
        dx.resize(rows * width, 0.0_f32);
        for (&id, update) in ids.iter().zip(dy.chunks_exact(width)) {
            let start = id as usize * width;
            for (acc, &value) in dx[start..start + width].iter_mut().zip(update) {
                *acc += value;
            }
        }
        write_dense(out, &dx)
    }
}
