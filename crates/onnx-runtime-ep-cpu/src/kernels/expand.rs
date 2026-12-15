//! `Expand`: broadcast the input to a target shape (`docs/architecture/ORT2.md` §4.4).
//!
//! ONNX `Expand` uses **bidirectional** (numpy) broadcasting between the input
//! shape and the `shape` input; the resulting shape is the broadcast of the
//! two. The session materializes that broadcast shape as the pre-allocated
//! output view, so this kernel only has to replicate the input's elements into
//! it. It moves raw element bytes and is therefore dtype-agnostic.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Node, compute_contiguous_strides};

use super::{check_arity, elem_size, to_dense_bytes, write_dense_bytes};
use crate::strided::next_index;

/// Stateless Expand kernel.
pub struct ExpandKernel;

/// Factory for [`ExpandKernel`] (no attributes).
pub struct ExpandFactory;

impl KernelFactory for ExpandFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ExpandKernel))
    }
}

impl Kernel for ExpandKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // data + shape tensor; the shape tensor is consumed to build the output
        // view upstream, so only the data input is read here.
        check_arity("Expand", inputs, outputs, 2, 2, 1)?;
        let data_view = &inputs[0];
        if !data_view.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Expand: input 0 is on non-host-accessible device {:?}; transfer to host before running CPU Expand",
                data_view.device
            )));
        }
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Expand: output 0 is on non-host-accessible device {:?}; transfer to host before running CPU Expand",
                outputs[0].device
            )));
        }
        data_view.validate()?;
        outputs[0].validate()?;
        if outputs[0].dtype != data_view.dtype {
            return Err(EpError::KernelFailed(format!(
                "Expand: output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, data_view.dtype
            )));
        }
        let esize = elem_size(data_view.dtype)?;
        let in_shape = data_view.shape;
        let out_shape = outputs[0].shape.to_vec();
        let out_rank = out_shape.len();

        // Effective element stride of each output axis into the source (0 where
        // the source axis is broadcast / absent). Right-aligned numpy rule.
        if in_shape.len() > out_rank {
            return Err(EpError::KernelFailed(format!(
                "Expand: input shape {in_shape:?} has higher rank than output shape {out_shape:?}"
            )));
        }
        let src_strides = compute_contiguous_strides(in_shape)?;
        let mut eff = vec![0i64; out_rank];
        for axis in 0..out_rank {
            let src_axis = axis as isize - (out_rank as isize - in_shape.len() as isize);
            if src_axis < 0 {
                continue;
            }
            let src_axis = src_axis as usize;
            let src_dim = in_shape[src_axis];
            if src_dim == out_shape[axis] {
                eff[axis] = src_strides[src_axis];
            } else if src_dim == 1 {
                eff[axis] = 0;
            } else {
                return Err(EpError::KernelFailed(format!(
                    "Expand: input shape {in_shape:?} not broadcastable to {out_shape:?}"
                )));
            }
        }

        // Zero-aware empty exit before byte-stride multiplication.
        if out_shape.contains(&0) {
            return Ok(());
        }

        let n = out_shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Expand: output element count overflowed".into())
            })
        })?;
        let out_bytes = n
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Expand: output byte count overflowed".into()))?;
        let in_elems = in_shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Expand: input element count overflowed".into())
            })
        })?;
        let in_bytes = in_elems
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Expand: input byte count overflowed".into()))?;

        // Borrow contiguous host input directly when disjoint from a contiguous
        // output; snapshot once if strided or overlapping.
        let can_borrow_src = data_view.is_contiguous() && outputs[0].is_contiguous() && {
            let src_start = data_view.data_ptr::<u8>() as usize;
            let dst_start = outputs[0].data_ptr_mut::<u8>() as usize;
            src_start
                .checked_add(in_bytes)
                .zip(dst_start.checked_add(out_bytes))
                .is_some_and(|(s_end, d_end)| s_end <= dst_start || d_end <= src_start)
        };
        let owned_src;
        let src: &[u8] = if can_borrow_src {
            // SAFETY: `data_view` is validated host-accessible contiguous memory
            // covering `in_bytes` and proved disjoint from `outputs[0]`.
            unsafe { std::slice::from_raw_parts(data_view.data_ptr::<u8>(), in_bytes) }
        } else {
            owned_src = to_dense_bytes(data_view)?;
            &owned_src
        };

        // Coalesce any trailing non-broadcast contiguous suffix (`eff[d] == expected_stride`)
        // into one bulk memcpy per outer coordinate (e.g. `[1, 1, S, D] -> [B, H, S, D]`).
        let mut outer_dims = out_rank;
        let mut run_elems = 1usize;
        while outer_dims > 0 {
            let d = outer_dims - 1;
            if eff[d] != run_elems as i64 {
                break;
            }
            run_elems *= out_shape[d];
            outer_dims -= 1;
        }
        let run_bytes = run_elems * esize;
        let outer_shape = &out_shape[..outer_dims];

        // Write via raw pointer so uninitialized `HostAllocator` outputs never
        // require constructing `&mut [u8]`.
        let fill_raw = |dst_ptr: *mut u8| {
            let src_ptr = src.as_ptr();
            if outer_dims == 0 {
                // SAFETY: `src` is either an owned snapshot or proved disjoint
                // from `outputs[0]`; `run_bytes == out_bytes == in_bytes`.
                unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, run_bytes) };
                return;
            }
            let mut idx = vec![0usize; outer_dims];
            let mut w = 0usize;
            loop {
                let mut src_off = 0i64;
                for d in 0..outer_dims {
                    src_off += eff[d] * idx[d] as i64;
                }
                let s = src_off as usize * esize;
                // SAFETY: as above; `s + run_bytes <= src.len()` and `w + run_bytes <= out_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr.add(w), run_bytes);
                }
                w += run_bytes;
                if !next_index(outer_shape, &mut idx) {
                    break;
                }
            }
        };

        if outputs[0].is_contiguous() {
            fill_raw(outputs[0].data_ptr_mut::<u8>());
            Ok(())
        } else {
            let mut out = vec![0u8; out_bytes];
            fill_raw(out.as_mut_ptr());
            write_dense_bytes(&mut outputs[0], &out)
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn expand_bf16_preserves_element_bits() {
        // [1,3] -> [2,3]; pure byte movement must preserve bf16 patterns exactly.
        let x = Owned::bf16(&[1, 3], &[1.5, -2.25, 3.75]);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_bf16_as_f32(),
            vec![1.5, -2.25, 3.75, 1.5, -2.25, 3.75]
        );
    }

    #[test]
    fn expand_row_vector_to_matrix() {
        // [1,3] -> [2,3]
        let x = Owned::f32(&[1, 3], &[1., 2., 3.]);
        let shape = Owned::i64(&[2], &[2, 3]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 1., 2., 3.]);
    }

    #[test]
    fn expand_column_vector_to_matrix() {
        // [3,1] -> [3,4]
        let x = Owned::f32(&[3, 1], &[1., 2., 3.]);
        let shape = Owned::i64(&[2], &[3, 4]);
        let mut out = Owned::zeros_f32(&[3, 4]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![1., 1., 1., 1., 2., 2., 2., 2., 3., 3., 3., 3.]
        );
    }

    #[test]
    fn expand_bidirectional_new_leading_axis_int64() {
        // input [3] with target [2,1] broadcasts bidirectionally to [2,3].
        let x = Owned::i64(&[3], &[7, 8, 9]);
        let shape = Owned::i64(&[2], &[2, 1]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::Int64, &[2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![7, 8, 9, 7, 8, 9]);
    }

    #[test]
    fn expand_4d_contiguous_suffix_and_non_host_device_rejection() {
        // [1, 1, 2, 3] -> [2, 2, 2, 3]: trailing [2, 3] is one contiguous 6-element run.
        let x = Owned::f32(&[1, 1, 2, 3], &[1., 2., 3., 4., 5., 6.]);
        let shape = Owned::i64(&[4], &[2, 2, 2, 3]);
        let mut out = Owned::zeros_f32(&[2, 2, 2, 3]);
        ExpandKernel
            .execute(&[x.view(), shape.view()], &mut [out.view_mut()])
            .unwrap();
        let expected: Vec<f32> = (0..4).flat_map(|_| [1., 2., 3., 4., 5., 6.]).collect();
        assert_eq!(out.to_f32(), expected);

        // Non-host-accessible device view must fail closed before reading.
        let dev_in = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            onnx_runtime_ir::DataType::Float32,
            &[1, 3],
            &[3, 1],
            onnx_runtime_ir::DeviceId::cuda(0),
        );
        let mut dst = Owned::zeros_f32(&[2, 3]);
        assert!(
            ExpandKernel
                .execute(&[dev_in, shape.view()], &mut [dst.view_mut()])
                .is_err()
        );

        // Higher-rank input than output (e.g. `[0, 2] -> [2]`) must be rejected
        // rather than discarding the leading zero axis and reading OOB.
        let empty_2d = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            onnx_runtime_ir::DataType::Float32,
            &[0, 2],
            &[2, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let mut dst_1d = Owned::zeros_f32(&[2]);
        assert!(
            ExpandKernel
                .execute(&[empty_2d, shape.view()], &mut [dst_1d.view_mut()])
                .is_err()
        );
    }
}
