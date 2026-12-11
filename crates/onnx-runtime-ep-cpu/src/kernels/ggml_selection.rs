use std::cmp::Ordering;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, ai_ggml::selection::Selection};

use crate::dtype::{to_dense_f32_widen, write_dense};

pub(super) struct Factory;

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ggml row selection: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SelectionKernel(
            Selection::from_node(node).map_err(invalid)?,
        )))
    }
}

struct SelectionKernel(Selection);

impl Kernel for SelectionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x], [out]) = (inputs, outputs) else {
            return Err(invalid("bind one FLOAT input and one INT32 index output"));
        };
        let shape = self.0.output_shape(x.dtype, x.shape).map_err(invalid)?;
        if out.dtype != DataType::Int32 || out.shape != shape {
            return Err(invalid(format!("bind INT32 indices with shape {shape:?}")));
        }
        let width = x.shape[shape.len() - 1];
        let k = shape[shape.len() - 1];
        if k == 0 {
            return write_dense::<i32>(out, &[]);
        }
        let values = to_dense_f32_widen("ggml row selection", x)?;
        let rows = values.chunks_exact(width);
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(width)
            .map_err(|_| invalid("cannot allocate row indices; reduce the row width"))?;
        let mut indices = Vec::new();
        indices
            .try_reserve_exact(rows.len() * k)
            .map_err(|_| invalid("cannot allocate selected indices; reduce the output shape"))?;
        for row in rows {
            candidates.clear();
            candidates.extend(0..width);
            let compare = |&a: &usize, &b: &usize| {
                let (x, y) = (row[a], row[b]);
                let order = match (x.is_nan(), y.is_nan()) {
                    (true, true) => Ordering::Equal,
                    (true, false) => Ordering::Greater,
                    (false, true) => Ordering::Less,
                    (false, false) if self.0.descending => {
                        y.partial_cmp(&x).unwrap_or(Ordering::Equal)
                    }
                    (false, false) => x.partial_cmp(&y).unwrap_or(Ordering::Equal),
                };
                order.then_with(|| a.cmp(&b))
            };
            if k < width {
                candidates.select_nth_unstable_by(k, compare);
            }
            candidates[..k].sort_unstable_by(compare);
            indices.extend(candidates[..k].iter().map(|&i| i as i32));
        }
        write_dense(out, &indices)
    }
}
