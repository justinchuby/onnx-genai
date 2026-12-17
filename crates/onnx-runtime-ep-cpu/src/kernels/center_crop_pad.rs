//! `CenterCropPad`: centered crop or zero-pad selected tensor axes.

use std::borrow::Cow;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, Node};

use super::{check_arity, elem_size, to_dense_bytes, to_dense_i64, view_may_overlap_output, write_dense_bytes};

pub struct CenterCropPadKernel {
    axes: Option<Vec<i64>>,
}

pub struct CenterCropPadFactory;

impl KernelFactory for CenterCropPadFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(CenterCropPadKernel {
            axes: node
                .attr("axes")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec),
        }))
    }
}

/// Bulk-copy the centered interior hyper-rectangle of `src` into `dst` (which
/// has already been zeroed if any axis expands), copying full contiguous
/// innermost runs via `copy_nonoverlapping` instead of one element at a time.
///
/// # Safety
/// `src` must cover the dense `src_shape` byte buffer, `dst` must point to a
/// disjoint writable `dst_shape` byte buffer of `out_bytes`, and every axis's
/// `copy_len[d]` must be non-zero and fit within both shapes.
#[allow(clippy::too_many_arguments)]
unsafe fn copy_centered_interior_raw(
    src: *const u8,
    dst: *mut u8,
    src_shape: &[usize],
    dst_shape: &[usize],
    src_start: &[usize],
    dst_start: &[usize],
    copy_len: &[usize],
    esize: usize,
) {
    let rank = dst_shape.len();
    if rank == 0 {
        // SAFETY: scalar 1-element copy between validated disjoint buffers.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, esize) };
        return;
    }

    let mut src_stride_bytes = vec![esize; rank];
    let mut dst_stride_bytes = vec![esize; rank];
    for d in (0..rank - 1).rev() {
        src_stride_bytes[d] = src_stride_bytes[d + 1] * src_shape[d + 1];
        dst_stride_bytes[d] = dst_stride_bytes[d + 1] * dst_shape[d + 1];
    }

    // Collapse any trailing suffix of full-extent axes (where `src_shape[d] ==
    // dst_shape[d] == copy_len[d]`) into one contiguous memcpy run, plus the
    // immediately preceding partial axis if it exists.
    let mut full_suffix = rank;
    while full_suffix > 0
        && copy_len[full_suffix - 1] == src_shape[full_suffix - 1]
        && copy_len[full_suffix - 1] == dst_shape[full_suffix - 1]
    {
        full_suffix -= 1;
    }
    let (outer_rank, run_bytes) = if full_suffix == 0 {
        let total = copy_len[0] * dst_stride_bytes[0];
        // SAFETY: entire tensor is identical shape and copied in one bulk memcpy.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, total) };
        return;
    } else {
        let lead = full_suffix - 1;
        let run_bytes = copy_len[lead] * dst_stride_bytes[lead];
        (lead, run_bytes)
    };

    let src_lead_off = src_start[outer_rank] * src_stride_bytes[outer_rank];
    let dst_lead_off = dst_start[outer_rank] * dst_stride_bytes[outer_rank];
    if outer_rank == 0 {
        // SAFETY: single contiguous slice along axis 0.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(src_lead_off), dst.add(dst_lead_off), run_bytes);
        }
        return;
    }

    let mut coords = vec![0usize; outer_rank];
    loop {
        let mut s_off = src_lead_off;
        let mut d_off = dst_lead_off;
        for d in 0..outer_rank {
            s_off += (src_start[d] + coords[d]) * src_stride_bytes[d];
            d_off += (dst_start[d] + coords[d]) * dst_stride_bytes[d];
        }
        // SAFETY: every `(coords, lead)` run lies inside validated disjoint buffers.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(s_off), dst.add(d_off), run_bytes);
        }
        let mut d = outer_rank;
        while d > 0 {
            d -= 1;
            coords[d] += 1;
            if coords[d] < copy_len[d] {
                break;
            }
            coords[d] = 0;
            if d == 0 {
                return;
            }
        }
    }
}

impl Kernel for CenterCropPadKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("CenterCropPad", inputs, outputs, 2, 2, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "CenterCropPad: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        outputs[0].validate()?;
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "CenterCropPad: output 0 is on non-host device {:?}; allocate the output on CPU",
                    outputs[0].device
                ),
            });
        }
        if outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "CenterCropPad: output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }

        let rank = inputs[0].shape.len();
        let shape = to_dense_i64(&inputs[1])?;
        let raw_axes: Vec<i64> = self
            .axes
            .clone()
            .unwrap_or_else(|| (0..rank as i64).collect());
        if shape.len() != raw_axes.len() {
            return Err(EpError::KernelFailed(format!(
                "CenterCropPad: shape has {} dimensions for {} axes",
                shape.len(),
                raw_axes.len()
            )));
        }

        let mut target = inputs[0].shape.to_vec();
        let mut seen = vec![false; rank];
        for (&raw_axis, &dimension) in raw_axes.iter().zip(&shape) {
            let Some(axis) = super::try_resolve_axis(raw_axis, rank) else {
                return Err(EpError::KernelFailed(
                    "CenterCropPad: axes must be in range and shape dimensions non-negative".into(),
                ));
            };
            if seen[axis] {
                return Err(EpError::KernelFailed(format!(
                    "CenterCropPad: duplicate axis {axis} in `axes` attribute"
                )));
            }
            seen[axis] = true;
            let dim = usize::try_from(dimension).map_err(|_| {
                EpError::KernelFailed(
                    "CenterCropPad: axes must be in range and shape dimensions non-negative".into(),
                )
            })?;
            target[axis] = dim;
        }
        if outputs[0].shape != target {
            return Err(EpError::KernelFailed(format!(
                "CenterCropPad: output shape {:?}, expected {target:?}",
                outputs[0].shape
            )));
        }
        let esize = elem_size(inputs[0].dtype)?;
        if target.contains(&0) {
            return Ok(());
        }

        let out_elems = onnx_runtime_ir::checked_numel(&target).ok_or_else(|| {
            EpError::KernelFailed("CenterCropPad: output element count overflows usize".into())
        })?;
        let out_bytes = out_elems.checked_mul(esize).ok_or_else(|| {
            EpError::KernelFailed("CenterCropPad: output byte count overflows usize".into())
        })?;

        let mut src_start = Vec::with_capacity(rank);
        let mut dst_start = Vec::with_capacity(rank);
        let mut copy_len = Vec::with_capacity(rank);
        let mut needs_zero = false;
        let mut has_interior = true;
        for axis in 0..rank {
            let s_dim = inputs[0].shape[axis];
            let t_dim = target[axis];
            let c_len = s_dim.min(t_dim);
            if c_len == 0 {
                has_interior = false;
            }
            if t_dim > s_dim {
                needs_zero = true;
            }
            if seen[axis] {
                src_start.push(s_dim.saturating_sub(t_dim) / 2);
                dst_start.push(t_dim.saturating_sub(s_dim) / 2);
            } else {
                src_start.push(0);
                dst_start.push(0);
            }
            copy_len.push(c_len);
        }

        let output = &mut outputs[0];
        let mut staged: Vec<u8> = Vec::new();
        let direct_out;
        {
            let disjoint = !view_may_overlap_output(&inputs[0], output);
            let src_cow: Cow<'_, [u8]> = if !has_interior {
                Cow::Borrowed(&[])
            } else {
                let in_elems = onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
                    EpError::KernelFailed(
                        "CenterCropPad: input element count overflows usize".into(),
                    )
                })?;
                let in_bytes = in_elems.checked_mul(esize).ok_or_else(|| {
                    EpError::KernelFailed("CenterCropPad: input byte count overflows usize".into())
                })?;
                if inputs[0].is_contiguous()
                    && in_bytes <= isize::MAX as usize
                    && (inputs[0].data.0 as usize)
                        .checked_add(inputs[0].byte_offset)
                        .and_then(|s| s.checked_add(in_bytes))
                        .is_some()
                    && disjoint
                {
                    // SAFETY: validated contiguous host buffer disjoint from `output`.
                    Cow::Borrowed(unsafe {
                        std::slice::from_raw_parts(inputs[0].data_ptr::<u8>(), in_bytes)
                    })
                } else {
                    Cow::Owned(to_dense_bytes(&inputs[0])?)
                }
            };

            direct_out = output.is_contiguous()
                && out_bytes <= isize::MAX as usize
                && (output.data.0 as usize)
                    .checked_add(output.byte_offset)
                    .and_then(|s| s.checked_add(out_bytes))
                    .is_some()
                && (disjoint || matches!(src_cow, Cow::Owned(_)) || !has_interior);

            let dst_ptr = if direct_out {
                output.data_ptr_mut::<u8>()
            } else {
                staged.try_reserve_exact(out_bytes).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "CenterCropPad: failed to allocate {out_bytes} output bytes; reduce target shape"
                    ))
                })?;
                staged.as_mut_ptr()
            };

            // SAFETY: `dst_ptr` points to `out_bytes` writable bytes disjoint from `src_cow`.
            unsafe {
                if needs_zero || !has_interior {
                    std::ptr::write_bytes(dst_ptr, 0, out_bytes);
                }
                if has_interior {
                    copy_centered_interior_raw(
                        src_cow.as_ptr(),
                        dst_ptr,
                        inputs[0].shape,
                        &target,
                        &src_start,
                        &dst_start,
                        &copy_len,
                        esize,
                    );
                }
                if !direct_out {
                    staged.set_len(out_bytes);
                }
            }
        }
        if direct_out {
            return Ok(());
        }
        write_dense_bytes(output, &staged)
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn kernel(axes: Option<Vec<i64>>) -> CenterCropPadKernel {
        CenterCropPadKernel { axes }
    }

    #[test]
    fn center_crop_picks_lower_start_for_odd_difference() {
        let input = Owned::f32(&[5], &[0., 1., 2., 3., 4.]);
        let shape = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros_f32(&[2]);
        kernel(None)
            .execute(&[input.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2.]);
    }

    #[test]
    fn center_pad_adds_extra_cell_at_end() {
        let input = Owned::f32(&[2], &[4., 5.]);
        let shape = Owned::i64(&[1], &[5]);
        let mut out = Owned::zeros_f32(&[5]);
        kernel(None)
            .execute(&[input.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 4., 5., 0., 0.]);
    }

    #[test]
    fn center_crop_and_pad_across_axes() {
        let input = Owned::f32(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
        let shape = Owned::i64(&[2], &[2, 4]);
        let mut out = Owned::zeros_f32(&[2, 4]);
        kernel(None)
            .execute(&[input.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0., 1., 2., 0., 0., 3., 4., 0.]);
    }

    #[test]
    fn center_crop_negative_axes_preserves_other_dimensions() {
        let input = Owned::f32(&[2, 3, 4], &(0..24).map(|v| v as f32).collect::<Vec<_>>());
        let shape = Owned::i64(&[2], &[2, 2]);
        let mut out = Owned::zeros_f32(&[2, 2, 2]);
        kernel(Some(vec![-2, -1]))
            .execute(&[input.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 5., 6., 13., 14., 17., 18.]);
    }
    #[test]
    fn center_crop_pad_bf16_is_bit_exact() {
        let bits = [0x7fc1u16, 0x3f80, 0x8000];
        let input = Owned {
            bytes: bits.iter().flat_map(|v| v.to_le_bytes()).collect(),
            shape: vec![3],
            strides: vec![1],
            dtype: onnx_runtime_ir::DataType::BFloat16,
        };
        let shape = Owned::i64(&[1], &[5]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[5]);
        kernel(None)
            .execute(&[input.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_u16_bits(), vec![0, bits[0], bits[1], bits[2], 0]);
    }

    #[test]
    fn center_crop_pad_validation_duplicate_axes_empty_and_aliased_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DataType;

        // 1. Reject duplicate axes, dtype mismatch, and non-host devices.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let s = Owned::i64(&[2], &[2, 2]);
        let mut y = Owned::zeros_f32(&[2, 2]);
        assert!(
            kernel(Some(vec![1, -1]))
                .execute(&[x.view(), s.view()], &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("duplicate axis")
        );
        let mut bad_y = Owned::zeros(DataType::Int32, &[2, 2]);
        assert!(
            kernel(None)
                .execute(&[x.view(), s.view()], &mut [bad_y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("dtype")
        );
        let gpu_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cuda(0),
        );
        assert!(
            kernel(None)
                .execute(&[gpu_x, s.view()], &mut [y.view_mut()])
                .unwrap_err()
                .to_string()
                .contains("non-host")
        );

        // 2. Empty-axis input padded to non-empty output must zero-fill cleanly.
        let empty_x = Owned::zeros_f32(&[2, 0]);
        let pad_s = Owned::i64(&[2], &[2, 3]);
        let mut padded_y = Owned::f32(&[2, 3], &[-5.0; 6]);
        kernel(None)
            .execute(&[empty_x.view(), pad_s.view()], &mut [padded_y.view_mut()])
            .unwrap();
        assert_eq!(padded_y.to_f32(), vec![0.0; 6]);

        // 3. Same-buffer aliased crop/pad stages safely under Miri Stacked Borrows.
        let mut alias = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, -9.0, -9.0];
        let base = alias.as_mut_ptr();
        let in_v = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Float32,
            &[3, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let mut out_v = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cpu(),
        );
        let target = Owned::i64(&[2], &[2, 4]);
        kernel(None)
            .execute(&[in_v, target.view()], std::slice::from_mut(&mut out_v))
            .unwrap();
        assert_eq!(alias, [0., 1., 2., 0., 0., 3., 4., 0.]);
    }
}
