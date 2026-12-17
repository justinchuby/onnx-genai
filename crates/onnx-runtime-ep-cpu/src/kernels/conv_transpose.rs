//! N-dimensional `ConvTranspose` for the CPU execution provider.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};
use rayon::prelude::*;

use crate::dispatch_float;
use crate::dtype::{
    ComputeDomain, NumericElem, to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow,
};
use crate::kernels::matmul::operation::OperationPlan;
use crate::strided::numel;

use super::check_arity;

#[derive(Clone, Copy)]
enum AutoPad {
    NotSet,
    SameUpper,
    SameLower,
    Valid,
}

pub struct ConvTransposeFactory;

pub struct ConvTransposeKernel {
    auto_pad: AutoPad,
    dilations: Vec<usize>,
    group: usize,
    kernel_shape: Vec<usize>,
    output_padding: Vec<usize>,
    output_shape: Option<Vec<usize>>,
    pads: Vec<i64>,
    strides: Vec<usize>,
}

fn positive_values(node: &Node, name: &str, rank: usize, default: usize) -> Result<Vec<usize>> {
    let values = node
        .attr(name)
        .and_then(Attribute::as_ints)
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![default as i64; rank]);
    if values.len() != rank || values.iter().any(|&value| value <= 0) {
        return Err(EpError::KernelFailed(format!(
            "ConvTranspose: {name} must contain {rank} positive values"
        )));
    }
    Ok(values.into_iter().map(|value| value as usize).collect())
}

fn nonnegative_values(node: &Node, name: &str, rank: usize, count: usize) -> Result<Vec<usize>> {
    let values = node
        .attr(name)
        .and_then(Attribute::as_ints)
        .map(<[i64]>::to_vec)
        .unwrap_or_else(|| vec![0; count]);
    if values.len() != count || values.iter().any(|&value| value < 0) {
        return Err(EpError::KernelFailed(format!(
            "ConvTranspose: {name} must contain {count} non-negative values for spatial rank {rank}"
        )));
    }
    Ok(values.into_iter().map(|value| value as usize).collect())
}

fn auto_pad(node: &Node) -> Result<AutoPad> {
    match node.attr("auto_pad").and_then(Attribute::as_str) {
        None | Some("NOTSET") => Ok(AutoPad::NotSet),
        Some("SAME_UPPER") => Ok(AutoPad::SameUpper),
        Some("SAME_LOWER") => Ok(AutoPad::SameLower),
        Some("VALID") => Ok(AutoPad::Valid),
        Some(value) => Err(EpError::KernelFailed(format!(
            "ConvTranspose: unsupported auto_pad {value:?}"
        ))),
    }
}

impl KernelFactory for ConvTransposeFactory {
    fn create(&self, node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let x_shape = shapes
            .first()
            .ok_or_else(|| EpError::KernelFailed("ConvTranspose: missing X shape".into()))?;
        let w_shape = shapes
            .get(1)
            .ok_or_else(|| EpError::KernelFailed("ConvTranspose: missing W shape".into()))?;
        if !(3..=5).contains(&x_shape.len()) || w_shape.len() != x_shape.len() {
            return Err(EpError::KernelFailed(
                "ConvTranspose: X and W must have equal rank between 3 and 5".into(),
            ));
        }
        let rank = x_shape.len() - 2;
        let inferred_kernel = w_shape[2..].to_vec();
        let kernel_shape = node
            .attr("kernel_shape")
            .and_then(Attribute::as_ints)
            .map(<[i64]>::to_vec)
            .unwrap_or_else(|| inferred_kernel.iter().map(|&value| value as i64).collect());
        if kernel_shape.len() != rank
            || kernel_shape.iter().any(|&value| value <= 0)
            || kernel_shape
                .iter()
                .zip(&inferred_kernel)
                .any(|(&attribute, &weight)| attribute as usize != weight)
        {
            return Err(EpError::KernelFailed(
                "ConvTranspose: kernel_shape must match the spatial dimensions of W".into(),
            ));
        }

        let group = node.attr("group").and_then(Attribute::as_int).unwrap_or(1);
        if group <= 0 {
            return Err(EpError::KernelFailed(
                "ConvTranspose: group must be positive".into(),
            ));
        }
        let output_shape = node
            .attr("output_shape")
            .and_then(Attribute::as_ints)
            .map(|values| {
                if values.len() != rank || values.iter().any(|&value| value < 0) {
                    return Err(EpError::KernelFailed(format!(
                        "ConvTranspose: output_shape must contain {rank} non-negative values"
                    )));
                }
                Ok(values.iter().map(|&value| value as usize).collect())
            })
            .transpose()?;
        let pads = nonnegative_values(node, "pads", rank, rank * 2)?
            .into_iter()
            .map(|value| value as i64)
            .collect();

        let dilations = positive_values(node, "dilations", rank, 1)?;
        let strides = positive_values(node, "strides", rank, 1)?;
        let output_padding = nonnegative_values(node, "output_padding", rank, rank)?;
        if output_padding
            .iter()
            .enumerate()
            .any(|(axis, &value)| value >= strides[axis] && value >= dilations[axis])
        {
            return Err(EpError::KernelFailed(
                "ConvTranspose: each output_padding value must be smaller than the corresponding stride or dilation"
                    .into(),
            ));
        }

        Ok(Box::new(ConvTransposeKernel {
            auto_pad: auto_pad(node)?,
            dilations,
            group: group as usize,
            kernel_shape: kernel_shape
                .into_iter()
                .map(|value| value as usize)
                .collect(),
            output_padding,
            output_shape,
            pads,
            strides,
        }))
    }
}

fn coordinates(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut coordinates = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        coordinates[axis] = flat % shape[axis];
        flat /= shape[axis];
    }
    coordinates
}

fn offset(coordinates: &[usize], shape: &[usize]) -> usize {
    coordinates
        .iter()
        .zip(shape)
        .fold(0, |offset, (&coordinate, &extent)| {
            offset * extent + coordinate
        })
}

impl ConvTransposeKernel {
    fn output_geometry(&self, input: &[usize]) -> Result<(Vec<usize>, Vec<i64>)> {
        let rank = input.len();
        let mut output = Vec::with_capacity(rank);
        let mut pads = self.pads.clone();
        for axis in 0..rank {
            let effective_kernel = self.dilations[axis]
                .checked_mul(self.kernel_shape[axis] - 1)
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| {
                    EpError::KernelFailed("ConvTranspose: effective kernel overflow".into())
                })?;
            let base = self.strides[axis]
                .checked_mul(input[axis].saturating_sub(1))
                .and_then(|value| value.checked_add(self.output_padding[axis]))
                .and_then(|value| value.checked_add(effective_kernel))
                .ok_or_else(|| {
                    EpError::KernelFailed("ConvTranspose: output size overflow".into())
                })?;

            let desired = self.output_shape.as_ref().map(|shape| shape[axis]);
            match (desired, self.auto_pad) {
                (Some(desired), _) => {
                    let total = base as i64 - desired as i64;
                    let lower_half = total.div_euclid(2);
                    let begin = if matches!(self.auto_pad, AutoPad::SameUpper) {
                        lower_half
                    } else {
                        total - lower_half
                    };
                    pads[axis] = begin;
                    pads[axis + rank] = total - begin;
                    output.push(desired);
                }
                (None, AutoPad::SameUpper | AutoPad::SameLower) => {
                    let desired = input[axis].checked_mul(self.strides[axis]).ok_or_else(|| {
                        EpError::KernelFailed("ConvTranspose: output size overflow".into())
                    })?;
                    let total = base as i64 - desired as i64;
                    let lower_half = total.div_euclid(2);
                    let begin = if matches!(self.auto_pad, AutoPad::SameUpper) {
                        lower_half
                    } else {
                        total - lower_half
                    };
                    pads[axis] = begin;
                    pads[axis + rank] = total - begin;
                    output.push(desired);
                }
                (None, AutoPad::Valid) => {
                    pads[axis] = 0;
                    pads[axis + rank] = 0;
                    output.push(base);
                }
                (None, AutoPad::NotSet) => {
                    let size = base as i64 - pads[axis] - pads[axis + rank];
                    if size < 0 {
                        return Err(EpError::KernelFailed(
                            "ConvTranspose: pads produce a negative output dimension".into(),
                        ));
                    }
                    output.push(size as usize);
                }
            }
        }
        Ok((output, pads))
    }

    fn execute_1d_gemm(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let x_shape = inputs[0].shape;
        let w_shape = inputs[1].shape;
        let input_len = x_shape[2];
        let (output_spatial, pads) = self.output_geometry(&[input_len])?;
        let output_len = output_spatial[0];
        let output_channels = w_shape[1]
            .checked_mul(self.group)
            .ok_or_else(|| EpError::KernelFailed("ConvTranspose: channel count overflow".into()))?;
        let expected = [x_shape[0], output_channels, output_len];
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ConvTranspose: output shape {:?}, expected {expected:?}",
                outputs[0].shape
            )));
        }
        if inputs[0].dtype != inputs[1].dtype || outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(
                "ConvTranspose: X, W, and Y must have the same dtype".into(),
            ));
        }
        let bias = inputs
            .get(2)
            .filter(|view| view.dtype != DataType::Undefined);
        if bias.is_some_and(|bias| bias.dtype != inputs[0].dtype || bias.shape != [output_channels])
        {
            return Err(EpError::KernelFailed(format!(
                "ConvTranspose: B must have shape [{output_channels}] and match X dtype"
            )));
        }

        let x = to_dense_f32_widen("ConvTranspose", &inputs[0])?;
        let w = to_dense_f32_widen("ConvTranspose", &inputs[1])?;
        let bias = bias
            .map(|view| to_dense_f32_widen("ConvTranspose", view))
            .transpose()?;

        let batch = x_shape[0];
        let total_output = numel(&expected);
        if total_output == 0 {
            return write_dense_f32_narrow("ConvTranspose", &mut outputs[0], &[]);
        }

        let ic = x_shape[1];
        let ic_g = ic / self.group;
        let oc_g = w_shape[1];
        let kw = self.kernel_shape[0];
        let stride = self.strides[0];
        let dilation = self.dilations[0];
        let pad_left = pads[0];
        let m = oc_g * kw;
        let k = ic_g;
        let n = input_len;

        let mut output = vec![0.0f32; total_output];
        if let Some(bias) = &bias {
            for b in 0..batch {
                for (oc_idx, &bv) in bias.iter().enumerate() {
                    let start = (b * output_channels + oc_idx) * output_len;
                    output[start..start + output_len].fill(bv);
                }
            }
        }

        if n > 0 && k > 0 && m > 0 {
            // Keep the col scratch matrix strictly bounded (<= 4 MiB) by tiling along the
            // input spatial axis `n`. If even a single column exceeds the bound, fall back
            // to the direct zero-scratch path instead of allocating unbounded memory.
            const MAX_COL_BYTES: usize = 4 * 1024 * 1024;
            let bytes_per_col = m.saturating_mul(std::mem::size_of::<f32>());
            if bytes_per_col == 0 || bytes_per_col > MAX_COL_BYTES {
                return dispatch_float!(inputs[0].dtype, "ConvTranspose", T => {
                    self.execute_typed::<T>(inputs, outputs)
                });
            }
            let tile_n = (MAX_COL_BYTES / bytes_per_col).clamp(1, n);
            let backend = crate::backend::CpuBackend::detect();
            let mut w_t = vec![0.0f32; m * k];
            let mut col = vec![0.0f32; m * tile_n];
            let mut x_tile = if tile_n < n {
                vec![0.0f32; k * tile_n]
            } else {
                Vec::new()
            };
            let out_len_i64 = output_len as i64;
            let full_plan = OperationPlan::f32_shapes(&[m, k], &[k, tile_n], backend)?;
            let mut full_bound = unsafe { full_plan.bind(None) }?;
            let rem_n = n % tile_n;
            let mut tail_plan_holder = if rem_n > 0 {
                Some(OperationPlan::f32_shapes(&[m, k], &[k, rem_n], backend)?)
            } else {
                None
            };

            for g in 0..self.group {
                // Transpose group weight [ic_g, oc_g * kw] -> [oc_g * kw, ic_g] once across batches.
                let w_base = g * ic_g * m;
                for c in 0..k {
                    let src_row = &w[w_base + c * m..w_base + (c + 1) * m];
                    for row in 0..m {
                        w_t[row * k + c] = src_row[row];
                    }
                }
                for b in 0..batch {
                    let x_base = (b * ic + g * ic_g) * n;
                    let x_group = &x[x_base..x_base + k * n];
                    let mut n0 = 0usize;
                    while n0 < n {
                        let cur_n = (n - n0).min(tile_n);
                        let col_slice = &mut col[..m * cur_n];
                        let x_src: &[f32] = if cur_n == n {
                            x_group
                        } else {
                            for c in 0..k {
                                x_tile[c * cur_n..(c + 1) * cur_n]
                                    .copy_from_slice(&x_group[c * n + n0..c * n + n0 + cur_n]);
                            }
                            &x_tile[..k * cur_n]
                        };
                        if cur_n == tile_n {
                            full_bound.run_f32(&w_t, x_src, col_slice)?;
                        } else {
                            let plan = tail_plan_holder
                                .as_mut()
                                .expect("tail plan prepared for remainder tile");
                            let mut tail_bound = unsafe { plan.bind(None) }?;
                            tail_bound.run_f32(&w_t, x_src, col_slice)?;
                        }

                        // Zero-allocation 1D col2im scatter-add for tile [n0..n0 + cur_n).
                        for o in 0..oc_g {
                            let out_ch = g * oc_g + o;
                            let out_slice = &mut output
                                [(b * output_channels + out_ch) * output_len..][..output_len];
                            for ki in 0..kw {
                                let col_row = &col_slice[(o * kw + ki) * cur_n..][..cur_n];
                                let k_off = (ki * dilation) as i64 - pad_left;
                                let global_start = if k_off < 0 {
                                    ((-k_off) as usize).div_ceil(stride)
                                } else {
                                    0
                                };
                                let global_end = if k_off >= out_len_i64 {
                                    0
                                } else {
                                    (((out_len_i64 - 1 - k_off) as usize) / stride + 1).min(n)
                                };
                                let local_start = global_start.saturating_sub(n0).min(cur_n);
                                let local_end = global_end.saturating_sub(n0).min(cur_n);
                                if local_start < local_end {
                                    for (idx, &val) in
                                        col_row[local_start..local_end].iter().enumerate()
                                    {
                                        let global_i = n0 + local_start + idx;
                                        let out_pos = (global_i * stride) as i64 + k_off;
                                        out_slice[out_pos as usize] += val;
                                    }
                                }
                            }
                        }
                        n0 += cur_n;
                    }
                }
            }
        }

        write_dense_f32_narrow("ConvTranspose", &mut outputs[0], &output)
    }

    /// 2D GEMM + col2im fast path: reshapes the input spatial grid `(in_h, in_w)` into
    /// `n = in_h * in_w` columns, multiplies `W^T [oc_g * kh * kw, ic_g] @ X [ic_g, tile_n]`
    /// through the multi-threaded AVX2/NEON GEMM backend, and scatters back with 2D col2im.
    fn execute_2d_gemm(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let x_shape = inputs[0].shape;
        let w_shape = inputs[1].shape;
        let (in_h, in_w) = (x_shape[2], x_shape[3]);
        let (output_spatial, pads) = self.output_geometry(&[in_h, in_w])?;
        let (out_h, out_w) = (output_spatial[0], output_spatial[1]);
        let output_channels = w_shape[1]
            .checked_mul(self.group)
            .ok_or_else(|| EpError::KernelFailed("ConvTranspose: channel count overflow".into()))?;
        let expected = [x_shape[0], output_channels, out_h, out_w];
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ConvTranspose: output shape {:?}, expected {expected:?}",
                outputs[0].shape
            )));
        }
        if inputs[0].dtype != inputs[1].dtype || outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(
                "ConvTranspose: X, W, and Y must have the same dtype".into(),
            ));
        }
        let bias = inputs
            .get(2)
            .filter(|view| view.dtype != DataType::Undefined);
        if bias.is_some_and(|bias| bias.dtype != inputs[0].dtype || bias.shape != [output_channels])
        {
            return Err(EpError::KernelFailed(format!(
                "ConvTranspose: B must have shape [{output_channels}] and match X dtype"
            )));
        }

        let x = to_dense_f32_widen("ConvTranspose", &inputs[0])?;
        let w = to_dense_f32_widen("ConvTranspose", &inputs[1])?;
        let bias = bias
            .map(|view| to_dense_f32_widen("ConvTranspose", view))
            .transpose()?;

        let batch = x_shape[0];
        let total_output = numel(&expected);
        if total_output == 0 {
            return write_dense_f32_narrow("ConvTranspose", &mut outputs[0], &[]);
        }

        let ic = x_shape[1];
        let ic_g = ic / self.group;
        let oc_g = w_shape[1];
        let (kh, kw) = (self.kernel_shape[0], self.kernel_shape[1]);
        let (sh, sw) = (self.strides[0], self.strides[1]);
        let (dh, dw) = (self.dilations[0], self.dilations[1]);
        let (pad_h, pad_w) = (pads[0], pads[1]);
        let m = oc_g * kh * kw;
        let k = ic_g;
        let n = in_h * in_w;
        let out_hw = out_h * out_w;

        let mut output = vec![0.0f32; total_output];
        if let Some(bias) = &bias {
            for b in 0..batch {
                for (oc_idx, &bv) in bias.iter().enumerate() {
                    let start = (b * output_channels + oc_idx) * out_hw;
                    output[start..start + out_hw].fill(bv);
                }
            }
        }

        if n > 0 && k > 0 && m > 0 {
            const MAX_COL_BYTES: usize = 64 * 1024 * 1024;
            let bytes_per_col = m.saturating_mul(std::mem::size_of::<f32>());
            if bytes_per_col == 0 || bytes_per_col > MAX_COL_BYTES {
                return dispatch_float!(inputs[0].dtype, "ConvTranspose", T => {
                    self.execute_typed::<T>(inputs, outputs)
                });
            }
            let tile_n = (MAX_COL_BYTES / bytes_per_col).clamp(1, n);
            let backend = crate::backend::CpuBackend::detect();
            let mut w_t = vec![0.0f32; m * k];
            let mut col = vec![0.0f32; m * tile_n];
            let mut x_tile = if tile_n < n {
                vec![0.0f32; k * tile_n]
            } else {
                Vec::new()
            };
            let out_h_i64 = out_h as i64;
            let out_w_i64 = out_w as i64;
            let full_plan = OperationPlan::f32_shapes(&[m, k], &[k, tile_n], backend)?;
            let mut full_bound = unsafe { full_plan.bind(None) }?;
            let rem_n = n % tile_n;
            let mut tail_plan_holder = if rem_n > 0 {
                Some(OperationPlan::f32_shapes(&[m, k], &[k, rem_n], backend)?)
            } else {
                None
            };

            for g in 0..self.group {
                let w_base = g * ic_g * m;
                let w_group = &w[w_base..w_base + k * m];
                // Transpose [ic_g, oc_g * kh * kw] -> [oc_g * kh * kw, ic_g] in parallel across rows.
                w_t.par_chunks_mut(k)
                    .enumerate()
                    .for_each(|(row, dst_row)| {
                        for c in 0..k {
                            dst_row[c] = w_group[c * m + row];
                        }
                    });
                for b in 0..batch {
                    let x_base = (b * ic + g * ic_g) * n;
                    let x_group = &x[x_base..x_base + k * n];
                    let out_group_start = (b * output_channels + g * oc_g) * out_hw;
                    let out_group = &mut output[out_group_start..out_group_start + oc_g * out_hw];
                    let mut n0 = 0usize;
                    while n0 < n {
                        let cur_n = (n - n0).min(tile_n);
                        let col_slice = &mut col[..m * cur_n];
                        let x_src: &[f32] = if cur_n == n {
                            x_group
                        } else {
                            x_tile[..k * cur_n]
                                .par_chunks_mut(cur_n)
                                .enumerate()
                                .for_each(|(c, dst)| {
                                    dst.copy_from_slice(&x_group[c * n + n0..c * n + n0 + cur_n]);
                                });
                            &x_tile[..k * cur_n]
                        };
                        if cur_n == tile_n {
                            full_bound.run_f32(&w_t, x_src, col_slice)?;
                        } else {
                            let plan = tail_plan_holder
                                .as_mut()
                                .expect("tail plan prepared for remainder tile");
                            let mut tail_bound = unsafe { plan.bind(None) }?;
                            tail_bound.run_f32(&w_t, x_src, col_slice)?;
                        }

                        // Parallel 2D col2im scatter-add across output channels without per-pixel division.
                        let col_ref: &[f32] = col_slice;
                        let start_ih = n0 / in_w;
                        let start_iw = n0 % in_w;
                        let scatter_channel = |(o, out_slice): (usize, &mut [f32])| {
                            for khi in 0..kh {
                                let kh_off = (khi * dh) as i64 - pad_h;
                                for kwi in 0..kw {
                                    let kw_off = (kwi * dw) as i64 - pad_w;
                                    let col_row =
                                        &col_ref[((o * kh + khi) * kw + kwi) * cur_n..][..cur_n];
                                    let mut idx = 0usize;
                                    let mut ih = start_ih;
                                    let mut iw_begin = start_iw;
                                    while idx < cur_n {
                                        let row_rem = (in_w - iw_begin).min(cur_n - idx);
                                        let oh = (ih * sh) as i64 + kh_off;
                                        if oh >= 0 && oh < out_h_i64 {
                                            let out_row =
                                                &mut out_slice[oh as usize * out_w..][..out_w];
                                            let src = &col_row[idx..idx + row_rem];
                                            if sw == 1 {
                                                let ow0 = iw_begin as i64 + kw_off;
                                                let skip_l = (-ow0).max(0) as usize;
                                                if skip_l < row_rem {
                                                    let dst_l = (ow0 + skip_l as i64) as usize;
                                                    if dst_l < out_w {
                                                        let count =
                                                            (row_rem - skip_l).min(out_w - dst_l);
                                                        let d = &mut out_row[dst_l..dst_l + count];
                                                        let s = &src[skip_l..skip_l + count];
                                                        for (dv, &sv) in d.iter_mut().zip(s) {
                                                            *dv += sv;
                                                        }
                                                    }
                                                }
                                            } else {
                                                for (k_i, &val) in src.iter().enumerate() {
                                                    let ow =
                                                        ((iw_begin + k_i) * sw) as i64 + kw_off;
                                                    if ow >= 0 && ow < out_w_i64 {
                                                        out_row[ow as usize] += val;
                                                    }
                                                }
                                            }
                                        }
                                        idx += row_rem;
                                        ih += 1;
                                        iw_begin = 0;
                                    }
                                }
                            }
                        };
                        if oc_g >= 4 && cur_n * kh * kw >= 2048 {
                            out_group
                                .par_chunks_mut(out_hw)
                                .enumerate()
                                .for_each(scatter_channel);
                        } else {
                            out_group
                                .chunks_mut(out_hw)
                                .enumerate()
                                .for_each(scatter_channel);
                        }
                        n0 += cur_n;
                    }
                }
            }
        }

        write_dense_f32_narrow("ConvTranspose", &mut outputs[0], &output)
    }

    fn execute_typed<T: NumericElem>(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<()> {
        let x_shape = inputs[0].shape;
        let w_shape = inputs[1].shape;
        let rank = x_shape.len() - 2;
        let input_spatial = &x_shape[2..];
        let (output_spatial, pads) = self.output_geometry(input_spatial)?;
        let output_channels = w_shape[1]
            .checked_mul(self.group)
            .ok_or_else(|| EpError::KernelFailed("ConvTranspose: channel count overflow".into()))?;
        let expected = [x_shape[0], output_channels]
            .into_iter()
            .chain(output_spatial.iter().copied())
            .collect::<Vec<_>>();
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ConvTranspose: output shape {:?}, expected {expected:?}",
                outputs[0].shape
            )));
        }
        if inputs[0].dtype != inputs[1].dtype || outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(
                "ConvTranspose: X, W, and Y must have the same dtype".into(),
            ));
        }
        let bias = inputs
            .get(2)
            .filter(|view| view.dtype != DataType::Undefined);
        if bias.is_some_and(|bias| bias.dtype != inputs[0].dtype || bias.shape != [output_channels])
        {
            return Err(EpError::KernelFailed(format!(
                "ConvTranspose: B must have shape [{output_channels}] and match X dtype"
            )));
        }

        let x = to_dense::<T>(&inputs[0])?;
        let w = to_dense::<T>(&inputs[1])?;
        let bias = bias.map(|view| to_dense::<T>(view)).transpose()?;
        let output_spatial_size = numel(&output_spatial);
        let input_spatial_size = numel(input_spatial);
        let kernel_size = numel(&self.kernel_shape);
        let input_channels_per_group = x_shape[1] / self.group;
        let output_channels_per_group = w_shape[1];
        let mut output = vec![T::Acc::default(); numel(&expected)];

        if let Some(bias) = bias {
            for n in 0..x_shape[0] {
                for (output_channel, bias_value) in bias.iter().enumerate() {
                    let value = bias_value.to_acc();
                    let start = (n * output_channels + output_channel) * output_spatial_size;
                    output[start..start + output_spatial_size].fill(value);
                }
            }
        }

        for n in 0..x_shape[0] {
            for input_channel in 0..x_shape[1] {
                let group = input_channel / input_channels_per_group;
                for input_flat in 0..input_spatial_size {
                    let input_coordinates = coordinates(input_flat, input_spatial);
                    let x_value = x
                        [(n * x_shape[1] + input_channel) * input_spatial_size + input_flat]
                        .to_acc();
                    for kernel_flat in 0..kernel_size {
                        let kernel_coordinates = coordinates(kernel_flat, &self.kernel_shape);
                        let mut output_coordinates = [0usize; 3];
                        let mut in_bounds = true;
                        for axis in 0..rank {
                            let coordinate = input_coordinates[axis] as i64
                                * self.strides[axis] as i64
                                + kernel_coordinates[axis] as i64 * self.dilations[axis] as i64
                                - pads[axis];
                            if coordinate < 0 || coordinate >= output_spatial[axis] as i64 {
                                in_bounds = false;
                                break;
                            }
                            output_coordinates[axis] = coordinate as usize;
                        }
                        if !in_bounds {
                            continue;
                        }
                        let output_spatial_offset =
                            offset(&output_coordinates[..rank], &output_spatial);
                        for output_in_group in 0..output_channels_per_group {
                            let output_channel =
                                group * output_channels_per_group + output_in_group;
                            let weight = w[(input_channel * output_channels_per_group
                                + output_in_group)
                                * kernel_size
                                + kernel_flat]
                                .to_acc();
                            let output_offset = (n * output_channels + output_channel)
                                * output_spatial_size
                                + output_spatial_offset;
                            output[output_offset] =
                                output[output_offset].c_add(x_value.c_mul(weight));
                        }
                    }
                }
            }
        }

        let output = output.into_iter().map(T::from_acc).collect::<Vec<_>>();
        write_dense::<T>(&mut outputs[0], &output)
    }
}

impl Kernel for ConvTransposeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("ConvTranspose", inputs, outputs, 2, 3, 1)?;
        let x_shape = inputs[0].shape;
        let w_shape = inputs[1].shape;
        if !(3..=5).contains(&x_shape.len()) || w_shape.len() != x_shape.len() {
            return Err(EpError::KernelFailed(
                "ConvTranspose: X and W must have equal rank between 3 and 5".into(),
            ));
        }
        if w_shape[0] != x_shape[1] || !x_shape[1].is_multiple_of(self.group) || w_shape[1] == 0 {
            return Err(EpError::KernelFailed(
                "ConvTranspose: W must be [C_in, C_out/group, kernel...] and C_in must be divisible by group"
                    .into(),
            ));
        }
        if x_shape.len() == 3
            && matches!(
                inputs[0].dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        {
            return self.execute_1d_gemm(inputs, outputs);
        }
        if x_shape.len() == 4
            && matches!(
                inputs[0].dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        {
            return self.execute_2d_gemm(inputs, outputs);
        }
        dispatch_float!(inputs[0].dtype, "ConvTranspose", T => {
            self.execute_typed::<T>(inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn kernel(rank: usize, kernel_shape: Vec<usize>, group: usize) -> ConvTransposeKernel {
        ConvTransposeKernel {
            auto_pad: AutoPad::NotSet,
            dilations: vec![1; rank],
            group,
            kernel_shape,
            output_padding: vec![0; rank],
            output_shape: None,
            pads: vec![0; rank * 2],
            strides: vec![1; rank],
        }
    }

    #[test]
    fn explicit_missing_bias_is_absent_and_real_bad_bias_still_refuses_even_empty() {
        for batch in [1, 0] {
            let x = Owned::f32(&[batch, 1, 2], if batch == 1 { &[1., 2.] } else { &[] });
            let w = Owned::f32(&[1, 1, 2], &[2., -1.]);
            let absent = Owned::f32(&[0], &[]);
            let mut missing = absent.view();
            missing.dtype = DataType::Undefined;
            let mut y = Owned::zeros_f32(&[batch, 1, 3]);
            let kernel = kernel(1, vec![2], 1);
            kernel
                .execute(&[x.view(), w.view(), missing], &mut [y.view_mut()])
                .unwrap();
            assert_eq!(
                y.to_f32(),
                if batch == 1 {
                    vec![2., 3., -2.]
                } else {
                    vec![]
                }
            );
            let bias = Owned::f32(&[1], &[3.]);
            kernel
                .execute(&[x.view(), w.view(), bias.view()], &mut [y.view_mut()])
                .unwrap();
            assert_eq!(
                y.to_f32(),
                if batch == 1 { vec![5., 6., 1.] } else { vec![] }
            );
            let bad = Owned::f32(&[2], &[0., 0.]);
            let error = kernel
                .execute(&[x.view(), w.view(), bad.view()], &mut [y.view_mut()])
                .unwrap_err();
            assert!(error.to_string().contains("B must"), "{error}");
            let mut wrong_dtype = bias.view();
            wrong_dtype.dtype = DataType::Int32;
            assert!(
                kernel
                    .execute(&[x.view(), w.view(), wrong_dtype], &mut [y.view_mut()])
                    .is_err()
            );
            kernel
                .execute(&[x.view(), w.view()], &mut [y.view_mut()])
                .unwrap();
        }
    }

    #[test]
    fn conv_transpose_bf16_matches_widened_f32_reference() {
        let x_vals = [1.0f32, 2.0, 3.0];
        let w_vals = [1.0f32, 0.5, -1.0];
        let x = Owned::f32(&[1, 1, 3], &x_vals);
        let w = Owned::f32(&[1, 1, 3], &w_vals);
        let mut ref_out = Owned::zeros_f32(&[1, 1, 5]);
        kernel(1, vec![3], 1)
            .execute(&[x.view(), w.view()], &mut [ref_out.view_mut()])
            .unwrap();

        let x = Owned::bf16(&[1, 1, 3], &x_vals);
        let w = Owned::bf16(&[1, 1, 3], &w_vals);
        let mut bf16_out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 1, 5]);
        kernel(1, vec![3], 1)
            .execute(&[x.view(), w.view()], &mut [bf16_out.view_mut()])
            .unwrap();
        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "conv_transpose bf16 {g} vs f32 {r}"
            );
        }
    }

    #[test]
    fn conv_transpose_1d_spreads_each_input_over_the_kernel() {
        let x = Owned::f32(&[1, 1, 3], &[1., 2., 3.]);
        let w = Owned::f32(&[1, 1, 3], &[1., 1., 1.]);
        let mut y = Owned::zeros_f32(&[1, 1, 5]);
        kernel(1, vec![3], 1)
            .execute(&[x.view(), w.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), vec![1., 3., 6., 5., 3.]);
    }

    #[test]
    fn conv_transpose_1d_gemm_col2im_matches_typed_reference_for_oobleck_strides_and_groups() {
        // Exercises audio decoder ConvTranspose1d geometry: stride=5 with output_padding=1,
        // padding=ceil(stride/2)=3, kernel=2*stride=10, plus grouped dilated case.
        for (batch, ic, oc_g, group, in_len, stride, dilation, pad, out_pad, kernel_w) in [
            (
                2usize, 8usize, 4usize, 1usize, 7usize, 5usize, 1usize, 3i64, 1usize, 10usize,
            ),
            (1, 6, 3, 2, 9, 4, 2, 2, 0, 8),
            (1, 4, 6, 1, 5, 8, 1, 4, 0, 16),
        ] {
            let k = ConvTransposeKernel {
                auto_pad: AutoPad::NotSet,
                dilations: vec![dilation],
                group,
                kernel_shape: vec![kernel_w],
                output_padding: vec![out_pad],
                output_shape: None,
                pads: vec![pad, pad],
                strides: vec![stride],
            };
            let (out_spatial, _) = k.output_geometry(&[in_len]).unwrap();
            let oc = oc_g * group;
            let x_vals: Vec<f32> = (0..batch * ic * in_len)
                .map(|i| ((i * 19 + 7) % 29) as f32 * 0.09 - 1.1)
                .collect();
            let w_vals: Vec<f32> = (0..ic * oc_g * kernel_w)
                .map(|i| ((i * 11 + 3) % 23) as f32 * 0.07 - 0.8)
                .collect();
            let b_vals: Vec<f32> = (0..oc).map(|i| i as f32 * 0.12 - 0.3).collect();
            let x = Owned::f32(&[batch, ic, in_len], &x_vals);
            let w = Owned::f32(&[ic, oc_g, kernel_w], &w_vals);
            let b = Owned::f32(&[oc], &b_vals);
            let mut fast = Owned::zeros_f32(&[batch, oc, out_spatial[0]]);
            let mut reference = Owned::zeros_f32(&[batch, oc, out_spatial[0]]);
            k.execute_1d_gemm(&[x.view(), w.view(), b.view()], &mut [fast.view_mut()])
                .unwrap();
            k.execute_typed::<f32>(&[x.view(), w.view(), b.view()], &mut [reference.view_mut()])
                .unwrap();
            for (idx, (&a, &e)) in fast
                .to_f32()
                .iter()
                .zip(reference.to_f32().iter())
                .enumerate()
            {
                assert!(
                    (a - e).abs() < 1e-4,
                    "stride={stride} group={group} idx={idx}: fast={a}, ref={e}"
                );
            }
        }
    }

    #[test]
    fn conv_transpose_2d_gemm_col2im_matches_typed_reference_for_spectral_decoder_geometries() {
        // Exercises EAR-VAE2 2D ConvTranspose geometries (stride=(2,2), (1,4), grouped dilated)
        // with NaN-poisoned outputs so any unwritten element fails deterministically.
        for (batch, ic, oc_g, group, in_h, in_w, sh, sw, kh, kw, ph, pw, dh, dw) in [
            (
                2usize, 8usize, 6usize, 1usize, 4usize, 5usize, 2usize, 2usize, 4usize, 4usize,
                1i64, 1i64, 1usize, 1usize,
            ),
            (1, 6, 4, 1, 3, 4, 1, 4, 3, 8, 1, 2, 1, 1),
            (1, 6, 3, 2, 4, 3, 2, 1, 3, 3, 1, 1, 2, 1),
        ] {
            let k = ConvTransposeKernel {
                auto_pad: AutoPad::NotSet,
                dilations: vec![dh, dw],
                group,
                kernel_shape: vec![kh, kw],
                output_padding: vec![0, 0],
                output_shape: None,
                pads: vec![ph, pw, ph, pw],
                strides: vec![sh, sw],
            };
            let (out_spatial, _) = k.output_geometry(&[in_h, in_w]).unwrap();
            let oc = oc_g * group;
            let x_vals: Vec<f32> = (0..batch * ic * in_h * in_w)
                .map(|i| ((i * 17 + 5) % 31) as f32 * 0.08 - 1.2)
                .collect();
            let w_vals: Vec<f32> = (0..ic * oc_g * kh * kw)
                .map(|i| ((i * 13 + 7) % 23) as f32 * 0.06 - 0.7)
                .collect();
            let b_vals: Vec<f32> = (0..oc).map(|i| i as f32 * 0.11 - 0.25).collect();
            let out_shape = [batch, oc, out_spatial[0], out_spatial[1]];
            let out_len: usize = out_shape.iter().product();
            let x = Owned::f32(&[batch, ic, in_h, in_w], &x_vals);
            let w = Owned::f32(&[ic, oc_g, kh, kw], &w_vals);
            let b = Owned::f32(&[oc], &b_vals);
            let mut fast = Owned::f32(&out_shape, &vec![f32::NAN; out_len]);
            let mut reference = Owned::f32(&out_shape, &vec![f32::NAN; out_len]);
            k.execute_2d_gemm(&[x.view(), w.view(), b.view()], &mut [fast.view_mut()])
                .unwrap();
            k.execute_typed::<f32>(&[x.view(), w.view(), b.view()], &mut [reference.view_mut()])
                .unwrap();
            for (idx, (&a, &e)) in fast
                .to_f32()
                .iter()
                .zip(reference.to_f32().iter())
                .enumerate()
            {
                assert!(a.is_finite(), "fast 2D output left NaN at idx={idx}");
                assert!(
                    (a - e).abs() < 1e-4,
                    "2D stride=({sh},{sw}) group={group} idx={idx}: fast={a}, ref={e}"
                );
            }
        }

        // Exercise the parallel Rayon col2im branch (`oc_g >= 4 && cur_n * kh * kw >= 2048`)
        // under an explicit 2-thread pool so it runs even when `RAYON_NUM_THREADS=1`.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            let k = ConvTransposeKernel {
                auto_pad: AutoPad::NotSet,
                dilations: vec![1, 1],
                group: 1,
                kernel_shape: vec![4, 4],
                output_padding: vec![0, 0],
                output_shape: None,
                pads: vec![1, 1, 1, 1],
                strides: vec![2, 2],
            };
            let (batch, ic, oc, in_h, in_w) = (1usize, 4usize, 8usize, 16usize, 16usize);
            let (out_spatial, _) = k.output_geometry(&[in_h, in_w]).unwrap();
            let x_vals: Vec<f32> = (0..batch * ic * in_h * in_w)
                .map(|i| ((i * 23 + 11) % 37) as f32 * 0.05 - 0.9)
                .collect();
            let w_vals: Vec<f32> = (0..ic * oc * 16)
                .map(|i| ((i * 19 + 3) % 29) as f32 * 0.04 - 0.5)
                .collect();
            let b_vals: Vec<f32> = (0..oc).map(|i| i as f32 * 0.1 - 0.3).collect();
            let out_shape = [batch, oc, out_spatial[0], out_spatial[1]];
            let out_len: usize = out_shape.iter().product();
            let x = Owned::f32(&[batch, ic, in_h, in_w], &x_vals);
            let w = Owned::f32(&[ic, oc, 4, 4], &w_vals);
            let b = Owned::f32(&[oc], &b_vals);
            let mut fast = Owned::f32(&out_shape, &vec![f32::NAN; out_len]);
            let mut reference = Owned::f32(&out_shape, &vec![f32::NAN; out_len]);
            k.execute_2d_gemm(&[x.view(), w.view(), b.view()], &mut [fast.view_mut()])
                .unwrap();
            k.execute_typed::<f32>(&[x.view(), w.view(), b.view()], &mut [reference.view_mut()])
                .unwrap();
            for (idx, (&a, &e)) in fast
                .to_f32()
                .iter()
                .zip(reference.to_f32().iter())
                .enumerate()
            {
                assert!(a.is_finite(), "parallel 2D output left NaN at idx={idx}");
                assert!(
                    (a - e).abs() < 1e-4,
                    "parallel 2D idx={idx}: fast={a}, ref={e}"
                );
            }
        });
    }

    #[test]
    fn conv_transpose_keeps_groups_separate_and_adds_bias() {
        let x = Owned::f32(&[1, 2, 1], &[2., 3.]);
        let w = Owned::f32(&[2, 1, 1], &[4., 5.]);
        let b = Owned::f32(&[2], &[1., 2.]);
        let mut y = Owned::zeros_f32(&[1, 2, 1]);
        kernel(1, vec![1], 2)
            .execute(&[x.view(), w.view(), b.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), vec![9., 17.]);
    }

    #[test]
    fn explicit_output_shape_generates_asymmetric_negative_end_padding() {
        let x = Owned::f32(&[1, 1, 1], &[2.]);
        let w = Owned::f32(&[1, 1, 1], &[3.]);
        let mut y = Owned::zeros_f32(&[1, 1, 2]);
        let mut op = kernel(1, vec![1], 1);
        op.output_shape = Some(vec![2]);
        op.execute(&[x.view(), w.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f32(), vec![6., 0.]);
    }

    #[test]
    fn conv_transpose_computes_f64_without_narrowing() {
        let x = Owned::f64(&[1, 1, 2], &[0.1, 0.2]);
        let w = Owned::f64(&[1, 1, 2], &[0.3, 0.4]);
        let b = Owned::f64(&[1], &[0.5]);
        let mut y = Owned::zeros(onnx_runtime_ir::DataType::Float64, &[1, 1, 3]);
        kernel(1, vec![2], 1)
            .execute(&[x.view(), w.view(), b.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(
            y.to_f64(),
            vec![
                0.5 + 0.1 * 0.3,
                0.5 + 0.1 * 0.4 + 0.2 * 0.3,
                0.5 + 0.2 * 0.4
            ]
        );
    }
}
