//! `Col2Im`: fold batched columns into an N-dimensional image.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, to_dense_i64};
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};
use crate::strided::next_index;

const MIN_PARALLEL_COL2IM_WORK: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const COL2IM_TASK_WORK_ITEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_COL2IM_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_col2im_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_COL2IM_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

trait Col2ImAcc: Copy + Send + Sync + std::ops::AddAssign {
    const ZERO: Self;
}

impl Col2ImAcc for f32 {
    const ZERO: Self = 0.0;
}

impl Col2ImAcc for f64 {
    const ZERO: Self = 0.0;
}

pub struct Col2ImKernel {
    dilations: Vec<i64>,
    pads: Vec<i64>,
    strides: Vec<i64>,
}

pub struct Col2ImFactory;

impl KernelFactory for Col2ImFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(Col2ImKernel {
            dilations: node
                .attr("dilations")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec)
                .unwrap_or_default(),
            pads: node
                .attr("pads")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec)
                .unwrap_or_default(),
            strides: node
                .attr("strides")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec)
                .unwrap_or_default(),
        }))
    }
}

struct Col2ImGeometry<'a> {
    image: &'a [usize],
    block: &'a [usize],
    blocks: &'a [usize],
    dilations: &'a [i64],
    strides: &'a [i64],
    pads: &'a [i64],
    block_elements: usize,
    locations: usize,
    image_elements: usize,
}

fn fold_channel_2d<T: Col2ImAcc>(
    input: &[T],
    nc: usize,
    geom: &Col2ImGeometry<'_>,
    out_ch: &mut [T],
) {
    out_ch.fill(T::ZERO);
    let (ih, iw) = (geom.image[0] as i128, geom.image[1] as i128);
    let (kh, kw) = (geom.block[0], geom.block[1]);
    let (bh, bw) = (geom.blocks[0], geom.blocks[1]);
    let (sh, sw) = (i128::from(geom.strides[0]), i128::from(geom.strides[1]));
    let (dh, dw) = (i128::from(geom.dilations[0]), i128::from(geom.dilations[1]));
    let (ph, pw) = (i128::from(geom.pads[0]), i128::from(geom.pads[1]));
    let iw_u = geom.image[1];
    let locations = geom.locations;
    let ch_base = nc * geom.block_elements * locations;

    for by in 0..bh {
        let base_y = (by as i128) * sh - ph;
        for bx in 0..bw {
            let base_x = (bx as i128) * sw - pw;
            let location = by * bw + bx;
            for ky in 0..kh {
                let py = base_y + (ky as i128) * dh;
                if py < 0 || py >= ih {
                    continue;
                }
                let row_off = (py as usize) * iw_u;
                let k_row = ky * kw;
                for kx in 0..kw {
                    let px = base_x + (kx as i128) * dw;
                    if px < 0 || px >= iw {
                        continue;
                    }
                    let kernel = k_row + kx;
                    let source = ch_base + kernel * locations + location;
                    out_ch[row_off + px as usize] += input[source];
                }
            }
        }
    }
}

fn fold_channel_nd<T: Col2ImAcc>(
    input: &[T],
    nc: usize,
    geom: &Col2ImGeometry<'_>,
    out_ch: &mut [T],
    block_pos: &mut [usize],
    kernel_pos: &mut [usize],
) {
    out_ch.fill(T::ZERO);
    let rank = geom.image.len();
    let locations = geom.locations;
    let ch_base = nc * geom.block_elements * locations;
    block_pos.fill(0);
    for location in 0..locations {
        kernel_pos.fill(0);
        for kernel in 0..geom.block_elements {
            let mut image_offset = 0usize;
            let mut valid = true;
            for axis in 0..rank {
                let p = (block_pos[axis] as i128) * i128::from(geom.strides[axis])
                    + (kernel_pos[axis] as i128) * i128::from(geom.dilations[axis])
                    - i128::from(geom.pads[axis]);
                if p < 0 || p >= geom.image[axis] as i128 {
                    valid = false;
                    break;
                }
                image_offset = image_offset * geom.image[axis] + p as usize;
            }
            if valid {
                let source = ch_base + kernel * locations + location;
                out_ch[image_offset] += input[source];
            }
            if kernel + 1 < geom.block_elements {
                next_index(geom.block, kernel_pos);
            }
        }
        if location + 1 < locations {
            next_index(geom.blocks, block_pos);
        }
    }
}

fn zero_fill_output<OutT: NumericElem + Copy>(
    output: &mut TensorMut,
    out_len: usize,
    zero: OutT,
) -> Result<()> {
    if output_direct_write_eligible_typed::<OutT>(output, out_len, &[]) {
        // SAFETY: `output_direct_write_eligible_typed` proved aligned,
        // contiguous host storage of `out_len` `OutT`s.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<OutT>>(), out_len)
        };
        for slot in dst {
            slot.write(zero);
        }
        return Ok(());
    }
    let mut staged = Vec::<OutT>::new();
    staged.try_reserve_exact(out_len).map_err(|_| {
        EpError::KernelFailed(format!(
            "Col2Im: failed to allocate {out_len} zero output elements; reduce tensor dimensions"
        ))
    })?;
    staged.resize(out_len, zero);
    write_dense(output, &staged)
}

/// Direct-accumulate path for `f32`/`f64` where `T == OutT`: initializes and
/// accumulates directly inside each channel's output slice with zero per-worker
/// image-sized scratch allocation.
fn execute_col2im_native<T>(
    input_view: &TensorView,
    output: &mut TensorMut,
    nc_total: usize,
    out_len: usize,
    geom: &Col2ImGeometry<'_>,
) -> Result<()>
where
    T: Col2ImAcc + NumericElem + Copy,
{
    if geom.locations == 0 {
        return zero_fill_output::<T>(output, out_len, T::ZERO);
    }
    let img_elems = geom.image_elements;
    let mut staged: Vec<T> = Vec::new();
    let direct;
    {
        let x_cow = to_dense_borrowed::<T>("Col2Im", input_view)?;
        let src_range = match &x_cow {
            Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
            Cow::Owned(_) => None,
        };
        direct = output_direct_write_eligible_typed::<T>(output, out_len, src_range.as_slice());

        let fill = |dst_all: &mut [MaybeUninit<T>]| {
            let x: &[T] = &x_cow;
            let work_per_nc = geom
                .locations
                .saturating_mul(geom.block_elements)
                .max(img_elems)
                .max(1);
            let total_work = nc_total.saturating_mul(work_per_nc);
            let run_channels = |start_nc: usize, run: &mut [MaybeUninit<T>]| {
                let rank = geom.image.len();
                let mut block_pos = if rank == 2 { Vec::new() } else { vec![0; rank] };
                let mut kernel_pos = if rank == 2 { Vec::new() } else { vec![0; rank] };
                for (local_nc, ch_uninit) in run.chunks_exact_mut(img_elems).enumerate() {
                    for slot in ch_uninit.iter_mut() {
                        slot.write(T::ZERO);
                    }
                    // SAFETY: every element in `ch_uninit` was just initialized to `T::ZERO`.
                    let ch_dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            ch_uninit.as_mut_ptr().cast::<T>(),
                            img_elems,
                        )
                    };
                    let nc = start_nc + local_nc;
                    if rank == 2 {
                        fold_channel_2d(x, nc, geom, ch_dst);
                    } else {
                        fold_channel_nd(x, nc, geom, ch_dst, &mut block_pos, &mut kernel_pos);
                    }
                }
            };

            if nc_total >= 2
                && total_work >= MIN_PARALLEL_COL2IM_WORK
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let min_nc = (COL2IM_TASK_WORK_ITEMS / work_per_nc).clamp(1, nc_total);
                if nc_total / min_nc >= 2 {
                    let backend = crate::task_runtime::chunk_runs_mut(
                        dst_all,
                        img_elems,
                        min_nc,
                        |start_nc, run| {
                            let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                            run_channels(start_nc, run);
                        },
                    );
                    record_parallel_col2im_dispatch(backend);
                    return;
                }
            }
            run_channels(0, dst_all);
        };

        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned,
            // contiguous host storage of `out_len` `T`s disjoint from `x_cow`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), out_len)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(out_len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Col2Im: failed to allocate {out_len} output elements; reduce tensor dimensions"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..out_len]);
            // SAFETY: `fill` initializes every slot in `0..out_len`.
            unsafe { staged.set_len(out_len) };
        }
    }
    if direct {
        return Ok(());
    }
    write_dense(output, &staged)
}

/// Widened f32-accumulation path for `f16`/`bf16`: fallibly reserves a single
/// bounded channel scratch buffer up front so large images never abort inside
/// worker threads.
fn execute_col2im_narrow<OutT>(
    input_view: &TensorView,
    output: &mut TensorMut,
    out_len: usize,
    geom: &Col2ImGeometry<'_>,
    narrow: impl Copy + Fn(f32) -> OutT + Sync,
) -> Result<()>
where
    OutT: NumericElem + Copy + Send + Sync,
{
    if geom.locations == 0 {
        return zero_fill_output::<OutT>(output, out_len, narrow(0.0));
    }
    let img_elems = geom.image_elements;
    let mut acc = Vec::<f32>::new();
    acc.try_reserve_exact(img_elems).map_err(|_| {
        EpError::KernelFailed(format!(
            "Col2Im: failed to allocate {img_elems} f32 accumulator elements; reduce image_shape"
        ))
    })?;
    acc.resize(img_elems, 0.0);

    let mut staged: Vec<OutT> = Vec::new();
    let direct;
    {
        let x_cow = to_dense_f32_widen("Col2Im", input_view)?;
        let src_range = match &x_cow {
            Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
            Cow::Owned(_) => None,
        };
        direct = output_direct_write_eligible_typed::<OutT>(output, out_len, src_range.as_slice());

        let mut fill = |dst_all: &mut [MaybeUninit<OutT>]| {
            let x: &[f32] = &x_cow;
            let rank = geom.image.len();
            let mut block_pos = if rank == 2 { Vec::new() } else { vec![0; rank] };
            let mut kernel_pos = if rank == 2 { Vec::new() } else { vec![0; rank] };
            for (nc, ch_dst) in dst_all.chunks_exact_mut(img_elems).enumerate() {
                if rank == 2 {
                    fold_channel_2d(x, nc, geom, &mut acc);
                } else {
                    fold_channel_nd(x, nc, geom, &mut acc, &mut block_pos, &mut kernel_pos);
                }
                for (slot, &val) in ch_dst.iter_mut().zip(&acc) {
                    slot.write(narrow(val));
                }
            }
        };

        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned,
            // contiguous host storage of `out_len` `OutT`s disjoint from `x_cow`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<OutT>>(), out_len)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(out_len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "Col2Im: failed to allocate {out_len} output elements; reduce tensor dimensions"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..out_len]);
            // SAFETY: `fill` initializes every slot in `0..out_len`.
            unsafe { staged.set_len(out_len) };
        }
    }
    if direct {
        return Ok(());
    }
    write_dense(output, &staged)
}

impl Kernel for Col2ImKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Col2Im", inputs, outputs, 3, 3, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "Col2Im: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("Col2Im", &outputs[0])?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "Col2Im: output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "Col2Im: unsupported dtype {:?}; expected Float16, BFloat16, Float32, or Float64",
                inputs[0].dtype
            )));
        }
        if inputs[0].shape.len() != 3 {
            return Err(EpError::KernelFailed(
                "Col2Im: input must have rank 3 [N,C*K,L]".into(),
            ));
        }
        let image: Vec<usize> = to_dense_i64(&inputs[1])?
            .into_iter()
            .map(|d| {
                usize::try_from(d).map_err(|_| {
                    EpError::KernelFailed("Col2Im: image_shape must be non-negative".into())
                })
            })
            .collect::<Result<_>>()?;
        let block: Vec<usize> = to_dense_i64(&inputs[2])?
            .into_iter()
            .map(|d| {
                usize::try_from(d).ok().filter(|&d| d > 0).ok_or_else(|| {
                    EpError::KernelFailed("Col2Im: block_shape must be positive".into())
                })
            })
            .collect::<Result<_>>()?;
        let rank = image.len();
        if rank < 2 || block.len() != rank {
            return Err(EpError::KernelFailed(
                "Col2Im: image_shape and block_shape must have the same rank of at least 2".into(),
            ));
        }
        let dilations = if self.dilations.is_empty() {
            vec![1; rank]
        } else {
            self.dilations.clone()
        };
        let strides = if self.strides.is_empty() {
            vec![1; rank]
        } else {
            self.strides.clone()
        };
        let pads = if self.pads.is_empty() {
            vec![0; rank * 2]
        } else {
            self.pads.clone()
        };
        if dilations.len() != rank
            || strides.len() != rank
            || pads.len() != rank * 2
            || dilations.iter().any(|&v| v <= 0)
            || strides.iter().any(|&v| v <= 0)
            || pads.iter().any(|&v| v < 0)
        {
            return Err(EpError::KernelFailed("Col2Im: dilations/strides must be positive and pads must contain 2 values per spatial axis".into()));
        }
        let block_elements = onnx_runtime_ir::checked_numel(&block).ok_or_else(|| {
            EpError::KernelFailed(format!("Col2Im: block_shape {block:?} overflows element count"))
        })?;
        if !inputs[0].shape[1].is_multiple_of(block_elements) {
            return Err(EpError::KernelFailed(
                "Col2Im: input channel-block dimension is not divisible by block_shape product"
                    .into(),
            ));
        }
        let channels = inputs[0].shape[1] / block_elements;
        let mut blocks_wide = Vec::with_capacity(rank);
        for axis in 0..rank {
            let receptive = i128::from(dilations[axis])
                .checked_mul(block[axis] as i128 - 1)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "Col2Im: receptive field overflows on spatial axis {axis}"
                    ))
                })?;
            let available = (image[axis] as i128)
                + i128::from(pads[axis])
                + i128::from(pads[axis + rank])
                - receptive;
            blocks_wide.push(if available < 0 {
                0i128
            } else {
                available / i128::from(strides[axis]) + 1
            });
        }
        let (blocks, locations) = if blocks_wide.contains(&0) {
            (vec![0usize; rank], 0usize)
        } else {
            let blocks: Vec<usize> = blocks_wide
                .into_iter()
                .enumerate()
                .map(|(axis, count)| {
                    usize::try_from(count).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Col2Im: block count overflows usize on spatial axis {axis}"
                        ))
                    })
                })
                .collect::<Result<_>>()?;
            let locations = onnx_runtime_ir::checked_numel(&blocks).ok_or_else(|| {
                EpError::KernelFailed("Col2Im: column location count overflows usize".into())
            })?;
            (blocks, locations)
        };
        if inputs[0].shape[2] != locations {
            return Err(EpError::KernelFailed(format!(
                "Col2Im: input has {} columns, expected {locations} for image_shape/block_shape",
                inputs[0].shape[2]
            )));
        }
        let mut expected = vec![inputs[0].shape[0], channels];
        expected.extend_from_slice(&image);
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "Col2Im: output shape {:?}, expected {expected:?}",
                outputs[0].shape
            )));
        }
        if expected.contains(&0) {
            return Ok(());
        }

        let nc_total = inputs[0].shape[0].checked_mul(channels).ok_or_else(|| {
            EpError::KernelFailed("Col2Im: batch*channel count overflows usize".into())
        })?;
        let image_elements = onnx_runtime_ir::checked_numel(&image).ok_or_else(|| {
            EpError::KernelFailed(format!("Col2Im: image_shape {image:?} overflows element count"))
        })?;
        let out_len = nc_total.checked_mul(image_elements).ok_or_else(|| {
            EpError::KernelFailed("Col2Im: output element count overflows usize".into())
        })?;
        let geom = Col2ImGeometry {
            image: &image,
            block: &block,
            blocks: &blocks,
            dilations: &dilations,
            strides: &strides,
            pads: &pads,
            block_elements,
            locations,
            image_elements,
        };

        match inputs[0].dtype {
            DataType::Float64 => {
                execute_col2im_native::<f64>(&inputs[0], &mut outputs[0], nc_total, out_len, &geom)
            }
            DataType::Float32 => {
                execute_col2im_native::<f32>(&inputs[0], &mut outputs[0], nc_total, out_len, &geom)
            }
            DataType::Float16 => execute_col2im_narrow::<half::f16>(
                &inputs[0],
                &mut outputs[0],
                out_len,
                &geom,
                half::f16::from_f32,
            ),
            DataType::BFloat16 => execute_col2im_narrow::<half::bf16>(
                &inputs[0],
                &mut outputs[0],
                out_len,
                &geom,
                half::bf16::from_f32,
            ),
            _ => unreachable!("dtype validated above"),
        }
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn col2im_bf16_matches_widened_f32_reference() {
        let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let image = Owned::i64(&[2], &[3, 3]);
        let block = Owned::i64(&[2], &[2, 2]);

        let input_f32 = Owned::f32(&[1, 4, 4], &vals);
        let mut ref_out = Owned::zeros_f32(&[1, 1, 3, 3]);
        Col2ImKernel {
            dilations: vec![],
            pads: vec![],
            strides: vec![],
        }
        .execute(
            &[input_f32.view(), image.view(), block.view()],
            &mut [ref_out.view_mut()],
        )
        .unwrap();

        let input_bf16 = Owned::bf16(&[1, 4, 4], &vals);
        let mut bf16_out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 1, 3, 3]);
        Col2ImKernel {
            dilations: vec![],
            pads: vec![],
            strides: vec![],
        }
        .execute(
            &[input_bf16.view(), image.view(), block.view()],
            &mut [bf16_out.view_mut()],
        )
        .unwrap();

        for (&r, &g) in ref_out
            .to_f32()
            .iter()
            .zip(bf16_out.to_bf16_as_f32().iter())
        {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "col2im bf16 {g} vs f32 {r}"
            );
        }
    }

    fn kernel(dilations: Vec<i64>, pads: Vec<i64>, strides: Vec<i64>) -> Col2ImKernel {
        Col2ImKernel {
            dilations,
            pads,
            strides,
        }
    }

    #[test]
    fn col2im_sums_overlapping_2d_windows() {
        let input = Owned::f32(
            &[1, 4, 4],
            &[
                1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
            ],
        );
        let image = Owned::i64(&[2], &[3, 3]);
        let block = Owned::i64(&[2], &[2, 2]);
        let mut out = Owned::zeros_f32(&[1, 1, 3, 3]);
        kernel(vec![], vec![], vec![])
            .execute(
                &[input.view(), image.view(), block.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 7., 6., 12., 34., 22., 11., 27., 16.]);
    }

    #[test]
    fn col2im_honors_dilation_padding_and_stride() {
        let input = Owned::f32(
            &[1, 4, 4],
            &[
                1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
            ],
        );
        let image = Owned::i64(&[2], &[3, 3]);
        let block = Owned::i64(&[2], &[2, 2]);
        let mut out = Owned::zeros_f32(&[1, 1, 3, 3]);
        kernel(vec![1, 1], vec![1, 1, 1, 1], vec![2, 2])
            .execute(
                &[input.view(), image.view(), block.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![13., 10., 14., 7., 4., 8., 15., 12., 16.]);
    }

    #[test]
    fn col2im_folds_3d_blocks() {
        let input = Owned::f32(&[1, 8, 1], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let image = Owned::i64(&[3], &[2, 2, 2]);
        let block = Owned::i64(&[3], &[2, 2, 2]);
        let mut out = Owned::zeros_f32(&[1, 1, 2, 2, 2]);
        kernel(vec![], vec![], vec![])
            .execute(
                &[input.view(), image.view(), block.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 4., 5., 6., 7., 8.]);
    }

    #[test]
    fn col2im_f64_precision_aliased_staging_and_parallel_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Col2Im Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Float64 preserves 53-bit precision & > f32::MAX range.
        let big = 1.0e100_f64;
        let vals_f64: Vec<f64> = (1..=16).map(|k| big + k as f64 * 1.0e85).collect();
        let x64 = Owned::f64(&[1, 4, 4], &vals_f64);
        let image = Owned::i64(&[2], &[3, 3]);
        let block = Owned::i64(&[2], &[2, 2]);
        let mut out64 = Owned::zeros(DataType::Float64, &[1, 1, 3, 3]);
        kernel(vec![], vec![], vec![])
            .execute(
                &[x64.view(), image.view(), block.view()],
                &mut [out64.view_mut()],
            )
            .unwrap();
        let got64 = crate::dtype::to_dense::<f64>(&out64.view()).unwrap();
        assert!(got64.iter().all(|v| v.is_finite()));
        assert_eq!(
            got64[4].to_bits(),
            (vals_f64[12] + vals_f64[9] + vals_f64[6] + vals_f64[3]).to_bits()
        );

        // 2. Parallel 2D Col2Im into uninitialized MaybeUninit<f32> + aliased staging.
        let c = if cfg!(miri) { 4usize } else { 32usize };
        let (ih, iw) = if cfg!(miri) { (4, 4) } else { (16, 16) };
        let (bh, bw) = (ih - 1, iw - 1);
        let locations = bh * bw;
        let x_data: Vec<f32> = (0..c * 4 * locations)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.25)
            .collect();
        let x = Owned::f32(&[1, c * 4, locations], &x_data);
        let img_t = Owned::i64(&[2], &[ih as i64, iw as i64]);
        let blk_t = Owned::i64(&[2], &[2, 2]);
        let out_shape = [1, c, ih, iw];
        let out_strides = [(c * ih * iw) as i64, (ih * iw) as i64, iw as i64, 1];
        let mut uninit_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); c * ih * iw];
        let mut out_view = TensorMut::new(
            DevicePtrMut(uninit_out.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let before = PARALLEL_COL2IM_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        kernel(vec![], vec![], vec![])
            .execute(
                &[x.view(), img_t.view(), blk_t.view()],
                std::slice::from_mut(&mut out_view),
            )
            .unwrap();
        let after = PARALLEL_COL2IM_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "Col2Im expected Backend::Native parallel dispatch"
            );
        }
        // Check channel 0 against single-channel serial reference.
        let x0 = Owned::f32(&[1, 4, locations], &x_data[..4 * locations]);
        let mut y0 = Owned::zeros_f32(&[1, 1, ih, iw]);
        kernel(vec![], vec![], vec![])
            .execute(&[x0.view(), img_t.view(), blk_t.view()], &mut [y0.view_mut()])
            .unwrap();
        for (i, &want) in y0.to_f32().iter().enumerate() {
            let got = unsafe { uninit_out[i].assume_init() };
            assert_eq!(got.to_bits(), want.to_bits());
        }

        // Same-buffer input/output alias must stage cleanly under Miri Stacked Borrows.
        let mut alias = vec![1.0f32; 16];
        let base = alias.as_mut_ptr();
        let in_v = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Float32,
            &[1, 4, 4],
            &[16, 4, 1],
            DeviceId::cpu(),
        );
        let mut out_v = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[1, 1, 3, 3],
            &[9, 9, 3, 1],
            DeviceId::cpu(),
        );
        kernel(vec![], vec![], vec![])
            .execute(
                &[in_v, image.view(), block.view()],
                std::slice::from_mut(&mut out_v),
            )
            .unwrap();
        assert_eq!(&alias[..9], &[1., 2., 1., 2., 4., 2., 1., 2., 1.]);

        // Zero-column Col2Im (`locations == 0`) with huge block extent must
        // zero-fill outputs cleanly without multiplying `nc * block_elements`.
        let zero_cols = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[4, i64::MAX as usize, 0],
            &[0, 0, 1],
            DeviceId::cpu(),
        );
        let img1x1 = Owned::i64(&[2], &[1, 1]);
        let huge_blk = Owned::i64(&[2], &[i64::MAX, 1]);
        let mut z_out = Owned::f32(&[4, 1, 1, 1], &[9.0; 4]);
        kernel(vec![], vec![], vec![])
            .execute(
                &[zero_cols, img1x1.view(), huge_blk.view()],
                &mut [z_out.view_mut()],
            )
            .unwrap();
        assert_eq!(z_out.to_f32(), vec![0.0; 4]);
    }
}
