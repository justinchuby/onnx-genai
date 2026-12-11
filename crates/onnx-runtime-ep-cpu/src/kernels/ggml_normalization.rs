use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    Node,
    ai_ggml::normalization::{Kind, Normalization},
};

use crate::dtype::{to_dense_f32_widen, write_dense_f32_narrow};

pub(super) struct Factory;
struct Normalize(Normalization);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let spec = Normalization::from_node(node)
            .map_err(|e| EpError::KernelFailed(format!("{}: {e}", node.op_type)))?;
        Ok(Box::new(Normalize(spec)))
    }
}

fn sum(row: &[f32]) -> f64 {
    row.iter().fold(0.0, |sum, &x| sum + f64::from(x))
}

fn squares(row: &[f32]) -> f64 {
    row.iter().fold(0.0, |sum, &x| sum + f64::from(x * x))
}

fn scale_rows(kind: Kind, input: &[f32], output: &mut [f32], width: usize, epsilon: f32) {
    for (row, y) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
    {
        let inverse = match kind {
            Kind::Norm => {
                let mean = sum(row) as f32 / width as f32;
                for (out, &x) in y.iter_mut().zip(row) {
                    *out = x - mean;
                }
                let variance = (squares(y) / width as f64) as f32;
                (variance + epsilon).sqrt().recip()
            }
            Kind::L2Norm => {
                y.copy_from_slice(row);
                (squares(row) as f32).sqrt().max(epsilon).recip()
            }
            _ => {
                y.copy_from_slice(row);
                let mean = (squares(row) / width as f64) as f32;
                (mean + epsilon).sqrt().recip()
            }
        };
        for value in y {
            *value *= inverse;
        }
    }
}

fn group_norm(input: &[f32], output: &mut [f32], dims: &[usize], groups: usize, epsilon: f32) {
    let mut shape = [1; 4];
    shape[4 - dims.len()..].copy_from_slice(dims);
    let [_, channels, height, width] = shape;
    let plane = height * width;
    let per_group = channels.div_ceil(groups) * plane;
    let batch = channels * plane;
    for (src, dst) in input
        .chunks_exact(batch)
        .zip(output.chunks_exact_mut(batch))
    {
        for (group, y) in src.chunks(per_group).zip(dst.chunks_mut(per_group)) {
            let sum_x = group
                .chunks_exact(width)
                .fold(0.0, |acc, row| acc + sum(row));
            let mean = (sum_x / group.len() as f64) as f32;
            for (out, &x) in y.iter_mut().zip(group) {
                *out = x - mean;
            }
            let sum2 = y
                .chunks_exact(width)
                .fold(0.0, |acc, row| acc + squares(row));
            let variance = (sum2 / y.len() as f64) as f32;
            let scale = (variance + epsilon).sqrt().recip();
            for out in y {
                *out *= scale;
            }
        }
    }
}

fn fused_rms(
    input: &[f32],
    output: &mut [f32],
    input_shape: &[usize],
    weights: &[f32],
    weight_shape: &[usize],
    width: usize,
    epsilon: f32,
) {
    let mut x = [1; 4];
    let mut w = [1; 4];
    x[4 - input_shape.len()..].copy_from_slice(input_shape);
    w[4 - weight_shape.len()..].copy_from_slice(weight_shape);
    for (index, (row, output)) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
        .enumerate()
    {
        let s0 = index / (x[1] * x[2]) % w[0];
        let s1 = index / x[2] % x[1] % w[1];
        let s2 = index % x[2] % w[2];
        let start = ((s0 * w[1] + s1) * w[2] + s2) * width;
        let mean = (squares(row) / width as f64) as f32;
        let inverse = (mean + epsilon).sqrt().recip();
        for ((out, &value), &weight) in output
            .iter_mut()
            .zip(row)
            .zip(&weights[start..start + width])
        {
            *out = value * inverse * weight;
        }
    }
}

fn rms_back(dy: &[f32], x: &[f32], dx: &mut [f32], width: usize, epsilon: f32) {
    for ((dy, x), dx) in dy
        .chunks_exact(width)
        .zip(x.chunks_exact(width))
        .zip(dx.chunks_exact_mut(width))
    {
        let sum_xx = squares(x) as f32;
        let sum_xdy = x
            .iter()
            .zip(dy)
            .fold(0.0_f64, |sum, (&x, &dy)| sum + f64::from(x * dy));
        let mean_eps = sum_xx / width as f32 + epsilon;
        let sum_eps = sum_xx + epsilon * width as f32;
        let inverse_rms = mean_eps.sqrt().recip();
        let scale_x = (-sum_xdy) as f32 / sum_eps;
        for ((dx, &dy), &x) in dx.iter_mut().zip(dy).zip(x) {
            *dx = (dy + x * scale_x) * inverse_rms;
        }
    }
}

impl Kernel for Normalize {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let spec = &self.0;
        let name = spec.kind.name();
        let invalid = |detail: String| EpError::KernelFailed(format!("{name}: {detail}"));
        let ([x, rest @ ..], [out]) = (inputs, outputs) else {
            return Err(invalid(
                "bind X, optional W for the fused form, and one output".into(),
            ));
        };
        spec.validate_input(x.dtype, x.shape).map_err(invalid)?;
        if out.dtype != x.dtype || out.shape != x.shape {
            return Err(invalid(format!(
                "bind output with X shape {:?} and dtype {:?}",
                x.shape, x.dtype
            )));
        }
        let second = match rest {
            [input] if spec.kind == Kind::RmsNormBack => {
                spec.validate_backward_input(input.dtype, input.shape, x.shape).map_err(invalid)?;
                Some((to_dense_f32_widen(name, input)?, input.shape))
            }
            [w] if spec.kind == Kind::RmsNormMul => {
                spec.validate_weight(x.shape, w.dtype, w.shape)
                    .map_err(invalid)?;
                Some((to_dense_f32_widen(name, w)?, w.shape))
            }
            [] if !matches!(spec.kind, Kind::RmsNormMul | Kind::RmsNormBack) => None,
            _ => return Err(invalid("bind DY and X for RmsNormBack, X and W for RmsNormMul, or one X for other normalization operations".into())),
        };
        let width = x.shape[x.shape.len() - 1];
        let input = to_dense_f32_widen(name, x)?;
        let mut result = Vec::new();
        result.try_reserve_exact(input.len()).map_err(|_| {
            invalid("cannot allocate normalization output; reduce the input shape".into())
        })?;
        result.resize(input.len(), 0.0);
        if let Some((second, second_shape)) = second {
            if spec.kind == Kind::RmsNormBack {
                rms_back(&input, &second, &mut result, width, spec.epsilon);
                return write_dense_f32_narrow(name, out, &result);
            }
            fused_rms(
                &input,
                &mut result,
                x.shape,
                &second,
                second_shape,
                width,
                spec.epsilon,
            );
        } else if spec.kind == Kind::GroupNorm {
            group_norm(&input, &mut result, x.shape, spec.groups, spec.epsilon);
        } else {
            scale_rows(spec.kind, &input, &mut result, width, spec.epsilon);
        }
        write_dense_f32_narrow(name, out, &result)
    }
}
