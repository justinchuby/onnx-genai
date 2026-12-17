use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::normalization::{Kind, Normalization},
};

use crate::dtype::{
    output_direct_write_eligible_typed, slice_byte_range, to_dense_f32_widen, validate_host_output,
    write_dense_f32_narrow,
};

const MIN_PARALLEL_GGML_NORM_ELEMS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const GGML_NORM_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

pub(super) struct Factory;
struct Normalize(Normalization);

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let spec = Normalization::from_node(node)
            .map_err(|e| EpError::KernelFailed(format!("{}: {e}", node.op_type)))?;
        Ok(Box::new(Normalize(spec)))
    }
}

#[inline]
fn sum(row: &[f32]) -> f64 {
    row.iter().fold(0.0, |sum, &x| sum + f64::from(x))
}

#[inline]
fn squares(row: &[f32]) -> f64 {
    row.iter().fold(0.0, |sum, &x| sum + f64::from(x * x))
}

#[inline]
fn scale_one_row(kind: Kind, row: &[f32], y: &mut [MaybeUninit<f32>], epsilon: f32) {
    let width = row.len();
    match kind {
        Kind::Norm => {
            let mean = sum(row) as f32 / width as f32;
            let sum_sq = row.iter().fold(0.0_f64, |acc, &x| {
                let d = x - mean;
                acc + f64::from(d * d)
            });
            let variance = (sum_sq / width as f64) as f32;
            let inverse = (variance + epsilon).sqrt().recip();
            for (slot, &x) in y.iter_mut().zip(row) {
                slot.write((x - mean) * inverse);
            }
        }
        Kind::L2Norm => {
            let inverse = (squares(row) as f32).sqrt().max(epsilon).recip();
            for (slot, &x) in y.iter_mut().zip(row) {
                slot.write(x * inverse);
            }
        }
        _ => {
            let mean = (squares(row) / width as f64) as f32;
            let inverse = (mean + epsilon).sqrt().recip();
            for (slot, &x) in y.iter_mut().zip(row) {
                slot.write(x * inverse);
            }
        }
    }
}

fn scale_rows_uninit(
    kind: Kind,
    input: &[f32],
    output: &mut [MaybeUninit<f32>],
    width: usize,
    epsilon: f32,
) {
    let rows = input.len() / width;
    if rows >= 2
        && input.len() >= MIN_PARALLEL_GGML_NORM_ELEMS
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        let min_rows = (GGML_NORM_TASK_WORK_ELEMS / width.max(1)).clamp(1, rows);
        if rows / min_rows >= 2 {
            crate::task_runtime::chunk_runs_mut(output, width, min_rows, |start_row, run| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                for (rel, y) in run.chunks_exact_mut(width).enumerate() {
                    let r = start_row + rel;
                    scale_one_row(kind, &input[r * width..(r + 1) * width], y, epsilon);
                }
            });
            return;
        }
    }
    for (row, y) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
    {
        scale_one_row(kind, row, y, epsilon);
    }
}

#[inline]
fn group_norm_batch(
    src: &[f32],
    dst: &mut [MaybeUninit<f32>],
    per_group: usize,
    width: usize,
    epsilon: f32,
) {
    for (group, y) in src.chunks(per_group).zip(dst.chunks_mut(per_group)) {
        let sum_x = group
            .chunks_exact(width)
            .fold(0.0, |acc, row| acc + sum(row));
        let mean = (sum_x / group.len() as f64) as f32;
        let sum2 = group.chunks_exact(width).fold(0.0_f64, |acc, row| {
            acc + row.iter().fold(0.0_f64, |row_acc, &x| {
                let d = x - mean;
                row_acc + f64::from(d * d)
            })
        });
        let variance = (sum2 / y.len() as f64) as f32;
        let scale = (variance + epsilon).sqrt().recip();
        for (slot, &x) in y.iter_mut().zip(group) {
            slot.write((x - mean) * scale);
        }
    }
}

fn group_norm_uninit(
    input: &[f32],
    output: &mut [MaybeUninit<f32>],
    dims: &[usize],
    groups: usize,
    epsilon: f32,
) {
    let mut shape = [1; 4];
    shape[4 - dims.len()..].copy_from_slice(dims);
    let [batches, channels, height, width] = shape;
    let plane = height * width;
    let per_group = channels.div_ceil(groups) * plane;
    let batch = channels * plane;
    if batches >= 2
        && input.len() >= MIN_PARALLEL_GGML_NORM_ELEMS
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        let min_batches = (GGML_NORM_TASK_WORK_ELEMS / batch.max(1)).clamp(1, batches);
        if batches / min_batches >= 2 {
            crate::task_runtime::chunk_runs_mut(output, batch, min_batches, |start_b, run| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                for (rel, dst) in run.chunks_exact_mut(batch).enumerate() {
                    let b = start_b + rel;
                    group_norm_batch(
                        &input[b * batch..(b + 1) * batch],
                        dst,
                        per_group,
                        width,
                        epsilon,
                    );
                }
            });
            return;
        }
    }
    for (src, dst) in input
        .chunks_exact(batch)
        .zip(output.chunks_exact_mut(batch))
    {
        group_norm_batch(src, dst, per_group, width, epsilon);
    }
}

#[inline]
fn fused_rms_one_row(
    index: usize,
    row: &[f32],
    output: &mut [MaybeUninit<f32>],
    x: [usize; 4],
    w: [usize; 4],
    weights: &[f32],
    width: usize,
    epsilon: f32,
) {
    let s0 = index / (x[1] * x[2]) % w[0];
    let s1 = index / x[2] % x[1] % w[1];
    let s2 = index % x[2] % w[2];
    let start = ((s0 * w[1] + s1) * w[2] + s2) * width;
    let mean = (squares(row) / width as f64) as f32;
    let inverse = (mean + epsilon).sqrt().recip();
    for ((slot, &value), &weight) in output
        .iter_mut()
        .zip(row)
        .zip(&weights[start..start + width])
    {
        slot.write(value * inverse * weight);
    }
}

fn fused_rms_uninit(
    input: &[f32],
    output: &mut [MaybeUninit<f32>],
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
    let rows = input.len() / width;
    if rows >= 2
        && input.len() >= MIN_PARALLEL_GGML_NORM_ELEMS
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        let min_rows = (GGML_NORM_TASK_WORK_ELEMS / width.max(1)).clamp(1, rows);
        if rows / min_rows >= 2 {
            crate::task_runtime::chunk_runs_mut(output, width, min_rows, |start_row, run| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                for (rel, dst) in run.chunks_exact_mut(width).enumerate() {
                    let index = start_row + rel;
                    fused_rms_one_row(
                        index,
                        &input[index * width..(index + 1) * width],
                        dst,
                        x,
                        w,
                        weights,
                        width,
                        epsilon,
                    );
                }
            });
            return;
        }
    }
    for (index, (row, dst)) in input
        .chunks_exact(width)
        .zip(output.chunks_exact_mut(width))
        .enumerate()
    {
        fused_rms_one_row(index, row, dst, x, w, weights, width, epsilon);
    }
}

#[inline]
fn rms_back_one_row(dy: &[f32], x: &[f32], dx: &mut [MaybeUninit<f32>], epsilon: f32) {
    let width = x.len();
    let sum_xx = squares(x) as f32;
    let sum_xdy = x
        .iter()
        .zip(dy)
        .fold(0.0_f64, |sum, (&x, &dy)| sum + f64::from(x * dy));
    let mean_eps = sum_xx / width as f32 + epsilon;
    let sum_eps = sum_xx + epsilon * width as f32;
    let inverse_rms = mean_eps.sqrt().recip();
    let scale_x = (-sum_xdy) as f32 / sum_eps;
    for ((slot, &dy), &x) in dx.iter_mut().zip(dy).zip(x) {
        slot.write((dy + x * scale_x) * inverse_rms);
    }
}

fn rms_back_uninit(dy: &[f32], x: &[f32], dx: &mut [MaybeUninit<f32>], width: usize, epsilon: f32) {
    let rows = x.len() / width;
    if rows >= 2
        && x.len() >= MIN_PARALLEL_GGML_NORM_ELEMS
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        let min_rows = (GGML_NORM_TASK_WORK_ELEMS / width.max(1)).clamp(1, rows);
        if rows / min_rows >= 2 {
            crate::task_runtime::chunk_runs_mut(dx, width, min_rows, |start_row, run| {
                let _fp = crate::task_runtime::StandardFpModeGuard::enter();
                for (rel, dst) in run.chunks_exact_mut(width).enumerate() {
                    let r = start_row + rel;
                    rms_back_one_row(
                        &dy[r * width..(r + 1) * width],
                        &x[r * width..(r + 1) * width],
                        dst,
                        epsilon,
                    );
                }
            });
            return;
        }
    }
    for ((dy, x), dst) in dy
        .chunks_exact(width)
        .zip(x.chunks_exact(width))
        .zip(dx.chunks_exact_mut(width))
    {
        rms_back_one_row(dy, x, dst, epsilon);
    }
}

impl Kernel for Normalize {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let spec = &self.0;
        let name = spec.kind.name();
        let invalid = |detail: String| EpError::KernelFailed(format!("{name}: {detail}"));
        let ([x, rest @ ..], [out]) = (inputs, outputs) else {
            return Err(invalid(
                "bind X, optional W for the fused form, and one output".into(),
            ));
        };
        validate_host_output(name, out)?;
        spec.validate_input(x.dtype, x.shape).map_err(invalid)?;
        if out.dtype != x.dtype || out.shape != x.shape {
            return Err(invalid(format!(
                "bind output with X shape {:?} and dtype {:?}",
                x.shape, x.dtype
            )));
        }
        let width = x.shape[x.shape.len() - 1];
        if width == 0 {
            return Err(invalid("cannot normalize zero-width rows".into()));
        }

        let mut staged: Vec<f32> = Vec::new();
        let direct_out;
        {
            let second = match rest {
                [input] if spec.kind == Kind::RmsNormBack => {
                    spec.validate_backward_input(input.dtype, input.shape, x.shape)
                        .map_err(invalid)?;
                    Some((to_dense_f32_widen(name, input)?, input.shape))
                }
                [w] if spec.kind == Kind::RmsNormMul => {
                    spec.validate_weight(x.shape, w.dtype, w.shape)
                        .map_err(invalid)?;
                    Some((to_dense_f32_widen(name, w)?, w.shape))
                }
                [] if !matches!(spec.kind, Kind::RmsNormMul | Kind::RmsNormBack) => None,
                _ => {
                    return Err(invalid(
                        "bind DY and X for RmsNormBack, X and W for RmsNormMul, or one X for other normalization operations".into(),
                    ));
                }
            };
            let input = to_dense_f32_widen(name, x)?;
            let total = input.len();
            if total == 0 {
                return Ok(());
            }
            let mut read_ranges = Vec::with_capacity(2);
            if let Cow::Borrowed(s) = &input {
                read_ranges.push(slice_byte_range(s));
            }
            if let Some((Cow::Borrowed(s), _)) = &second {
                read_ranges.push(slice_byte_range(s));
            }
            #[cfg(target_endian = "little")]
            {
                direct_out = out.dtype == DataType::Float32
                    && output_direct_write_eligible_typed::<f32>(out, total, &read_ranges);
            }
            #[cfg(not(target_endian = "little"))]
            {
                let _ = &read_ranges;
                direct_out = false;
            }
            let fill = |dst: &mut [MaybeUninit<f32>]| {
                if let Some((second_vals, second_shape)) = &second {
                    if spec.kind == Kind::RmsNormBack {
                        rms_back_uninit(&input, second_vals, dst, width, spec.epsilon);
                    } else {
                        fused_rms_uninit(
                            &input,
                            dst,
                            x.shape,
                            second_vals,
                            second_shape,
                            width,
                            spec.epsilon,
                        );
                    }
                } else if spec.kind == Kind::GroupNorm {
                    group_norm_uninit(&input, dst, x.shape, spec.groups, spec.epsilon);
                } else {
                    scale_rows_uninit(spec.kind, &input, dst, width, spec.epsilon);
                }
            };
            if direct_out {
                // SAFETY: disjoint aligned contiguous host FLOAT output of `total` slots.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out.data_ptr_mut::<MaybeUninit<f32>>(), total)
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(total).map_err(|_| {
                    invalid("cannot allocate normalization output; reduce the input shape".into())
                })?;
                fill(&mut staged.spare_capacity_mut()[..total]);
                // SAFETY: `fill` initialized all `total` slots.
                unsafe { staged.set_len(total) };
            }
        }
        if direct_out {
            Ok(())
        } else {
            write_dense_f32_narrow(name, out, &staged)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
    use onnx_runtime_ir::DeviceId;

    #[test]
    fn ggml_normalization_direct_uninit_parallel_and_host_miri() {
        let rows = if cfg!(miri) { 8usize } else { 512usize };
        let width = if cfg!(miri) { 10usize } else { 64usize };
        let data: Vec<f32> = (0..rows * width)
            .map(|i| ((i * 7) % 17) as f32 - 8.0)
            .collect();
        let shape = [rows, width];
        let strides = [width as i64, 1];
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );

        // 1. Norm, L2Norm, RmsNorm direct MaybeUninit<f32> + parallel.
        for kind in [Kind::Norm, Kind::L2Norm, Kind::RmsNorm] {
            let kernel = Normalize(Normalization {
                kind,
                epsilon: 1e-5,
                groups: 0,
            });
            assert!(!kernel.uses_workspace());
            let mut uninit = vec![MaybeUninit::<f32>::uninit(); rows * width];
            let ov = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute(&[iv], &mut [ov]).unwrap();
            let got: Vec<f32> = uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect();
            assert!(got.iter().all(|v| v.is_finite()));
        }

        // 2. RmsNormMul direct MaybeUninit<f32> + parallel.
        let w: Vec<f32> = (0..width).map(|i| 1.0 + i as f32 * 0.05).collect();
        let w_shape = [width];
        let wv = TensorView::new(
            DevicePtr(w.as_ptr().cast()),
            DataType::Float32,
            &w_shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut mul_uninit = vec![MaybeUninit::<f32>::uninit(); rows * width];
        let mul_ov = TensorMut::new(
            DevicePtrMut(mul_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        Normalize(Normalization {
            kind: Kind::RmsNormMul,
            epsilon: 1e-5,
            groups: 0,
        })
        .execute(&[iv, wv], &mut [mul_ov])
        .unwrap();
        let mul_got: Vec<f32> = mul_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        let r0_inv = ((squares(&data[..width]) / width as f64) as f32 + 1e-5)
            .sqrt()
            .recip();
        for c in 0..width {
            let want = data[c] * r0_inv * w[c];
            assert!((mul_got[c] - want).abs() <= 1e-5 * want.abs().max(1.0));
        }

        // 3. GroupNorm parallel across batches + non-host output rejection.
        let gn_shape = [4usize, 4, 2, 4];
        let gn_strides = [32i64, 8, 4, 1];
        let gn_in: Vec<f32> = (0..128).map(|i| (i as f32) * 0.1 - 6.0).collect();
        let gn_iv = TensorView::new(
            DevicePtr(gn_in.as_ptr().cast()),
            DataType::Float32,
            &gn_shape,
            &gn_strides,
            DeviceId::cpu(),
        );
        let mut gn_uninit = vec![MaybeUninit::<f32>::uninit(); 128];
        let gn_ov = TensorMut::new(
            DevicePtrMut(gn_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &gn_shape,
            &gn_strides,
            DeviceId::cpu(),
        );
        Normalize(Normalization {
            kind: Kind::GroupNorm,
            epsilon: 1e-5,
            groups: 2,
        })
        .execute(&[gn_iv], &mut [gn_ov])
        .unwrap();
        let gn_got: Vec<f32> = gn_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert!(gn_got.iter().all(|v| v.is_finite()));

        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cuda(0),
        );
        assert!(
            Normalize(Normalization {
                kind: Kind::RmsNorm,
                epsilon: 1e-5,
                groups: 0,
            })
            .execute(&[iv], std::slice::from_mut(&mut gpu_out))
            .is_err()
        );
    }
}
