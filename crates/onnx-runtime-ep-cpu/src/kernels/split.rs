//! `Split`: divide one tensor along `axis` into several outputs
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! The split sizes come from one of three sources, checked in ONNX precedence
//! order: the opset-13+ `split` **input** (an `int64` tensor), the legacy
//! `split` **attribute** (opset 1/2/11), or — when neither is present — an even
//! division across the outputs. Opset 18 adds the `num_outputs` attribute for
//! the even case; when the axis is not evenly divisible the final chunk takes
//! the remainder. Negative `axis` is resolved against the input rank. The op
//! moves raw element bytes, so every fixed-width dtype is supported.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, Node};

use super::{elem_size, to_dense_i64, write_dense_bytes};

/// `Split` kernel carrying the resolved `axis` and the optional compile-time
/// split configuration (legacy `split` attribute / opset-18 `num_outputs`).
pub struct SplitKernel {
    axis: i64,
    split_attr: Option<Vec<i64>>,
    num_outputs: Option<i64>,
}

/// Factory reading `axis`, the legacy `split` attribute, and `num_outputs`.
pub struct SplitFactory;

impl KernelFactory for SplitFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
        let split_attr = node
            .attr("split")
            .and_then(Attribute::as_ints)
            .map(<[i64]>::to_vec);
        let num_outputs = node.attr("num_outputs").and_then(Attribute::as_int);
        Ok(Box::new(SplitKernel {
            axis,
            split_attr,
            num_outputs,
        }))
    }
}

/// Even division of `dim` into `n` parts (ONNX opset-18 `num_outputs`): equal
/// chunks when divisible, otherwise `ceil(dim/n)` for every chunk but the last,
/// which takes the (smaller) remainder.
fn even_split(dim: usize, n: usize) -> Result<Vec<usize>> {
    if n == 0 {
        return Err(EpError::KernelFailed(
            "Split: WHAT: zero outputs requested. WHY: Split needs at least one output. \
             HOW: give the Split node one or more outputs (or a positive `num_outputs`)."
                .into(),
        ));
    }
    if dim.is_multiple_of(n) {
        return Ok(vec![dim / n; n]);
    }
    let chunk = dim / n + 1;
    let leading_total = chunk
        .checked_mul(n - 1)
        .ok_or_else(|| EpError::KernelFailed("Split: split-size arithmetic overflowed".into()))?;
    if leading_total > dim {
        return Err(EpError::KernelFailed(format!(
            "Split: WHAT: cannot split axis extent {dim} into {n} parts. \
             WHY: the even chunk size {chunk} leaves a negative final remainder. \
             HOW: reduce `num_outputs` to at most the axis extent {dim}."
        )));
    }
    let mut sizes = vec![chunk; n - 1];
    sizes.push(dim - leading_total);
    Ok(sizes)
}

impl Kernel for SplitKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.is_empty() || inputs.len() > 2 {
            return Err(EpError::KernelFailed(format!(
                "Split: WHAT: expected 1..=2 inputs, got {}. \
                 WHY: Split takes `data` and an optional `split` tensor. \
                 HOW: connect `data` (and optionally a `split` int64 tensor).",
                inputs.len()
            )));
        }
        if outputs.is_empty() {
            return Err(EpError::KernelFailed(
                "Split: WHAT: no output views. WHY: Split writes each chunk into a distinct \
                 executor-provided output. HOW: give the Split node one or more outputs."
                    .into(),
            ));
        }

        let esize = elem_size(inputs[0].dtype)?;
        let in_shape = inputs[0].shape.to_vec();
        let rank = in_shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(
                "Split: WHAT: input 0 is scalar (shape []). WHY: a scalar has no axis to split. \
                 HOW: provide a rank-1-or-higher input."
                    .into(),
            ));
        }
        let resolved = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if resolved < 0 || resolved as usize >= rank {
            return Err(EpError::KernelFailed(format!(
                "Split: WHAT: axis {} is out of range for input shape {in_shape:?} (rank {rank}). \
                 WHY: the axis must identify an existing dimension. \
                 HOW: use an axis in [-{rank}, {rank}).",
                self.axis
            )));
        }
        let axis = resolved as usize;
        let axis_dim = in_shape[axis];
        let n_out = outputs.len();
        if let Some(raw) = self.num_outputs {
            let configured = usize::try_from(raw).map_err(|_| {
                EpError::KernelFailed(format!("Split: `num_outputs` must be positive, got {raw}"))
            })?;
            if configured == 0 || configured != n_out {
                return Err(EpError::KernelFailed(format!(
                    "Split: `num_outputs` must equal the positive output count {n_out}, got {raw}"
                )));
            }
        }

        // Resolve split sizes in ONNX precedence: `split` input, then legacy
        // `split` attribute, then an even division (opset-18 `num_outputs`).
        let sizes: Vec<usize> = if inputs.len() == 2 && !inputs[1].is_absent() {
            if !inputs[1].device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "Split: split sizes input is on non-host-accessible device {:?}; transfer to host before running CPU Split",
                    inputs[1].device
                )));
            }
            to_dense_i64(&inputs[1])?
                .into_iter()
                .map(|v| {
                    usize::try_from(v).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Split: WHAT: `split` entry {v} is negative. \
                             WHY: split sizes must be non-negative. \
                             HOW: provide non-negative split sizes."
                        ))
                    })
                })
                .collect::<Result<_>>()?
        } else if let Some(attr) = &self.split_attr {
            attr.iter()
                .map(|&v| {
                    usize::try_from(v).map_err(|_| {
                        EpError::KernelFailed(format!(
                            "Split: WHAT: `split` attribute entry {v} is negative. \
                             WHY: split sizes must be non-negative. \
                             HOW: provide non-negative split sizes."
                        ))
                    })
                })
                .collect::<Result<_>>()?
        } else {
            let n = self
                .num_outputs
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(n_out);
            even_split(axis_dim, n)?
        };

        if sizes.len() != n_out {
            return Err(EpError::KernelFailed(format!(
                "Split: WHAT: resolved {} split sizes but the node has {n_out} outputs. \
                 WHY: exactly one size is needed per output. \
                 HOW: align the split sizes / `num_outputs` with the output count.",
                sizes.len()
            )));
        }
        let total: usize = sizes.iter().sum();
        if total != axis_dim {
            return Err(EpError::KernelFailed(format!(
                "Split: WHAT: split sizes {sizes:?} sum to {total}, but axis {axis} has extent \
                 {axis_dim}. WHY: the chunks must cover the axis exactly once. \
                 HOW: make the split sizes sum to {axis_dim}."
            )));
        }

        // Validate every input/output view, host accessibility, dtype, and shape
        // before the first write so an invalid later output cannot leave earlier
        // outputs partially populated.
        let src_view = &inputs[0];
        src_view.validate()?;
        if !src_view.device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Split: input 0 is on non-host-accessible device {:?}; transfer to host before running CPU Split",
                src_view.device
            )));
        }
        for (k, &sz) in sizes.iter().enumerate() {
            outputs[k].validate()?;
            if !outputs[k].device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "Split: output {k} is on non-host-accessible device {:?}; transfer to host before running CPU Split",
                    outputs[k].device
                )));
            }
            let mut expected_shape = in_shape.clone();
            expected_shape[axis] = sz;
            if outputs[k].dtype != src_view.dtype || outputs[k].shape != expected_shape {
                return Err(EpError::KernelFailed(format!(
                    "Split: output {k} must have dtype {:?} and shape {expected_shape:?}, got \
                     {:?}{:?}",
                    src_view.dtype, outputs[k].dtype, outputs[k].shape
                )));
            }
        }

        // Zero-aware empty check before multiplying non-zero dimensions so valid
        // empty shapes like `[0, 2, 2^61]` do not hit spurious stride overflow.
        if in_shape.contains(&0) {
            return Ok(());
        }

        let outer = in_shape[..axis].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Split: outer element count overflowed".into())
            })
        })?;
        let inner = in_shape[axis + 1..].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Split: inner element count overflowed".into())
            })
        })?;
        let inner_bytes = inner.checked_mul(esize).ok_or_else(|| {
            EpError::KernelFailed("Split: inner slice byte count overflowed".into())
        })?;
        let axis_stride_bytes = axis_dim.checked_mul(inner_bytes).ok_or_else(|| {
            EpError::KernelFailed("Split: axis stride byte count overflowed".into())
        })?;
        let src_total_bytes = outer
            .checked_mul(axis_stride_bytes)
            .ok_or_else(|| EpError::KernelFailed("Split: input byte count overflowed".into()))?;

        // Borrow contiguous host input directly only when we can prove it is
        // disjoint from EVERY non-empty output; if any output is strided or may
        // overlap `src`, snapshot the input once before writing any output.
        let can_borrow_src = src_view.is_contiguous() && {
            let src_start = src_view.data_ptr::<u8>() as usize;
            src_start
                .checked_add(src_total_bytes)
                .is_some_and(|src_end| {
                    outputs.iter_mut().zip(&sizes).all(|(out, &sz)| {
                        let Some(out_bytes) = sz
                            .checked_mul(inner_bytes)
                            .and_then(|c| outer.checked_mul(c))
                        else {
                            return false;
                        };
                        if out_bytes == 0 {
                            return true;
                        }
                        if !out.is_contiguous() {
                            return false;
                        }
                        let dst_start = out.data_ptr_mut::<u8>() as usize;
                        dst_start
                            .checked_add(out_bytes)
                            .is_some_and(|dst_end| src_end <= dst_start || dst_end <= src_start)
                    })
                })
        };
        let owned_src;
        let src: &[u8] = if can_borrow_src {
            // SAFETY: `src_view` is validated host-accessible contiguous memory
            // covering `src_total_bytes` and proved disjoint from every output.
            unsafe { std::slice::from_raw_parts(src_view.data_ptr::<u8>(), src_total_bytes) }
        } else {
            owned_src = super::to_dense_bytes(src_view)?;
            &owned_src
        };

        let mut prefix = 0usize;
        for (k, &sz) in sizes.iter().enumerate() {
            let chunk_bytes = sz.checked_mul(inner_bytes).ok_or_else(|| {
                EpError::KernelFailed("Split: output chunk byte count overflowed".into())
            })?;
            let out_bytes = outer.checked_mul(chunk_bytes).ok_or_else(|| {
                EpError::KernelFailed("Split: output byte count overflowed".into())
            })?;
            if out_bytes == 0 {
                prefix += sz;
                continue;
            }
            let prefix_bytes = prefix * inner_bytes;
            if outputs[k].is_contiguous() {
                // Write through raw pointers rather than `&mut [u8]` so
                // uninitialized `HostAllocator` outputs never violate slice validity.
                let dst = outputs[k].data_ptr_mut::<u8>();
                let src_ptr = src.as_ptr();
                if outer == 1 {
                    // SAFETY: `src` is either an owned snapshot or proved disjoint
                    // from every output; both ranges have exact length `chunk_bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_ptr.add(prefix_bytes), dst, chunk_bytes);
                    }
                } else {
                    for o in 0..outer {
                        let src_off = o * axis_stride_bytes + prefix_bytes;
                        let dst_off = o * chunk_bytes;
                        // SAFETY: as above; `src_off + chunk_bytes <= src.len()` and
                        // `dst_off + chunk_bytes <= out_bytes`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src_ptr.add(src_off),
                                dst.add(dst_off),
                                chunk_bytes,
                            );
                        }
                    }
                }
            } else {
                let mut buf = vec![0u8; out_bytes];
                for o in 0..outer {
                    let src_off = o * axis_stride_bytes + prefix_bytes;
                    let dst_off = o * chunk_bytes;
                    buf[dst_off..dst_off + chunk_bytes]
                        .copy_from_slice(&src[src_off..src_off + chunk_bytes]);
                }
                write_dense_bytes(&mut outputs[k], &buf)?;
            }
            prefix += sz;
        }
        Ok(())
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::DataType;

    fn kernel(axis: i64, split: Option<Vec<i64>>, num_outputs: Option<i64>) -> SplitKernel {
        SplitKernel {
            axis,
            split_attr: split,
            num_outputs,
        }
    }

    #[test]
    fn split_even_axis0() {
        // [4,2] split along axis 0 into two [2,2] chunks.
        let x = Owned::f32(&[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let mut o0 = Owned::zeros_f32(&[2, 2]);
        let mut o1 = Owned::zeros_f32(&[2, 2]);
        kernel(0, None, None)
            .execute(&[x.view()], &mut [o0.view_mut(), o1.view_mut()])
            .unwrap();
        assert_eq!(o0.to_f32(), vec![1., 2., 3., 4.]);
        assert_eq!(o1.to_f32(), vec![5., 6., 7., 8.]);
    }

    #[test]
    fn split_uneven_via_attribute_middle_axis() {
        // [2,3,2] split along axis 1 into sizes [1,2].
        let x = Owned::f32(&[2, 3, 2], &(1..=12).map(|v| v as f32).collect::<Vec<_>>());
        let mut o0 = Owned::zeros_f32(&[2, 1, 2]);
        let mut o1 = Owned::zeros_f32(&[2, 2, 2]);
        kernel(1, Some(vec![1, 2]), None)
            .execute(&[x.view()], &mut [o0.view_mut(), o1.view_mut()])
            .unwrap();
        assert_eq!(o0.to_f32(), vec![1., 2., 7., 8.]);
        assert_eq!(o1.to_f32(), vec![3., 4., 5., 6., 9., 10., 11., 12.]);
    }

    #[test]
    fn split_negative_axis() {
        // axis -1 on [2,4] → equivalent to axis 1; two [2,2] chunks.
        let x = Owned::f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let mut o0 = Owned::zeros_f32(&[2, 2]);
        let mut o1 = Owned::zeros_f32(&[2, 2]);
        kernel(-1, None, None)
            .execute(&[x.view()], &mut [o0.view_mut(), o1.view_mut()])
            .unwrap();
        assert_eq!(o0.to_f32(), vec![1., 2., 5., 6.]);
        assert_eq!(o1.to_f32(), vec![3., 4., 7., 8.]);
    }

    #[test]
    fn split_num_outputs_remainder() {
        // opset-18 num_outputs=4 on extent 7 → sizes [2,2,2,1].
        assert_eq!(even_split(7, 3).unwrap(), vec![3, 3, 1]);
        assert_eq!(even_split(5, 2).unwrap(), vec![3, 2]);
        let x = Owned::f32(&[7], &[1., 2., 3., 4., 5., 6., 7.]);
        let mut o0 = Owned::zeros_f32(&[2]);
        let mut o1 = Owned::zeros_f32(&[2]);
        let mut o2 = Owned::zeros_f32(&[2]);
        let mut o3 = Owned::zeros_f32(&[1]);
        kernel(0, None, Some(4))
            .execute(
                &[x.view()],
                &mut [o0.view_mut(), o1.view_mut(), o2.view_mut(), o3.view_mut()],
            )
            .unwrap();
        assert_eq!(o0.to_f32(), vec![1., 2.]);
        assert_eq!(o1.to_f32(), vec![3., 4.]);
        assert_eq!(o2.to_f32(), vec![5., 6.]);
        assert_eq!(o3.to_f32(), vec![7.]);
    }

    #[test]
    fn split_explicit_zero_size_parts() {
        let x = Owned::f32(&[0], &[]);
        let split = Owned::i64(&[3], &[0, 0, 0]);
        let mut o0 = Owned::zeros_f32(&[0]);
        let mut o1 = Owned::zeros_f32(&[0]);
        let mut o2 = Owned::zeros_f32(&[0]);

        kernel(0, None, None)
            .execute(
                &[x.view(), split.view()],
                &mut [o0.view_mut(), o1.view_mut(), o2.view_mut()],
            )
            .unwrap();

        assert!(o0.bytes.is_empty());
        assert!(o1.bytes.is_empty());
        assert!(o2.bytes.is_empty());
    }

    #[test]
    fn split_num_outputs_allows_zero_final_part() {
        let x = Owned::f32(&[2], &[10., 20.]);
        let mut o0 = Owned::zeros_f32(&[1]);
        let mut o1 = Owned::zeros_f32(&[1]);
        let mut o2 = Owned::zeros_f32(&[0]);

        kernel(0, None, Some(3))
            .execute(
                &[x.view()],
                &mut [o0.view_mut(), o1.view_mut(), o2.view_mut()],
            )
            .unwrap();

        assert_eq!(o0.to_f32(), vec![10.]);
        assert_eq!(o1.to_f32(), vec![20.]);
        assert!(o2.bytes.is_empty());
    }

    #[test]
    fn split_via_input_tensor_int64_dtype() {
        // opset-13+ `split` as an int64 input tensor; dtype-agnostic (i64 data).
        let x = Owned::i64(&[5], &[10, 20, 30, 40, 50]);
        let split = Owned::i64(&[2], &[3, 2]);
        let mut o0 = Owned::zeros(DataType::Int64, &[3]);
        let mut o1 = Owned::zeros(DataType::Int64, &[2]);
        kernel(0, None, None)
            .execute(
                &[x.view(), split.view()],
                &mut [o0.view_mut(), o1.view_mut()],
            )
            .unwrap();
        assert_eq!(o0.to_i64(), vec![10, 20, 30]);
        assert_eq!(o1.to_i64(), vec![40, 50]);
    }

    #[test]
    fn split_rejects_sizes_not_summing_to_axis() {
        let x = Owned::f32(&[4], &[1., 2., 3., 4.]);
        let mut o0 = Owned::zeros_f32(&[1]);
        let mut o1 = Owned::zeros_f32(&[2]);
        let err = kernel(0, Some(vec![1, 2]), None)
            .execute(&[x.view()], &mut [o0.view_mut(), o1.view_mut()])
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("WHY:"));
        assert!(msg.contains("extent 4"));
    }
    #[test]
    fn split_bf16_preserves_element_bits() {
        let x = Owned::bf16(&[4], &[1., -2., 3., 4.]);
        let mut a = Owned::zeros(DataType::BFloat16, &[2]);
        let mut b = Owned::zeros(DataType::BFloat16, &[2]);
        kernel(0, None, None)
            .execute(&[x.view()], &mut [a.view_mut(), b.view_mut()])
            .unwrap();
        assert_eq!(a.to_u16_bits(), x.to_u16_bits()[..2]);
        assert_eq!(b.to_u16_bits(), x.to_u16_bits()[2..]);
    }

    #[test]
    fn split_3d_middle_axis_contiguous_and_rejects_bad_later_output_before_writing() {
        // [2, 3, 2] split along axis 1 into [2, 1, 2] and [2, 2, 2]
        let x = Owned::f32(
            &[2, 3, 2],
            &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
        );
        let mut a = Owned::zeros_f32(&[2, 1, 2]);
        let mut b = Owned::zeros_f32(&[2, 2, 2]);
        kernel(1, Some(vec![1, 2]), None)
            .execute(&[x.view()], &mut [a.view_mut(), b.view_mut()])
            .unwrap();
        assert_eq!(a.to_f32(), vec![1., 2., 7., 8.]);
        assert_eq!(b.to_f32(), vec![3., 4., 5., 6., 9., 10., 11., 12.]);

        // Mismatched second output must fail before touching output 0.
        let mut untouched = Owned::f32(&[2, 1, 2], &[9.; 4]);
        let mut wrong = Owned::zeros_f32(&[2, 1, 2]);
        assert!(
            kernel(1, Some(vec![1, 2]), None)
                .execute(&[x.view()], &mut [untouched.view_mut(), wrong.view_mut()])
                .is_err()
        );
        assert_eq!(untouched.to_f32(), vec![9.; 4]);

        // Overlapping input and output 0 must snapshot input before writing so
        // output 1 still reads the original input bytes.
        let mut shared = vec![1.0f32, 2., 3., 4., 5., 6.];
        let mut out1 = Owned::zeros_f32(&[2, 2]);
        let ptr = shared.as_mut_ptr();
        let in_view = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(ptr.cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let out0_view = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(ptr.cast()),
            DataType::Float32,
            &[2, 1],
            &[1, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        kernel(1, Some(vec![1, 2]), None)
            .execute(&[in_view], &mut [out0_view, out1.view_mut()])
            .unwrap();
        assert_eq!(&shared[..2], &[1., 4.]);
        assert_eq!(out1.to_f32(), vec![2., 3., 5., 6.]);
    }
}
