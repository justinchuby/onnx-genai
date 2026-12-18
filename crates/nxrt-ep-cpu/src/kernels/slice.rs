//! `Slice`: extract a strided sub-tensor (`docs/architecture/ORT2.md` §4.4).
//!
//! Opset-10+ form: `starts`, `ends`, and the optional `axes` / `steps` are
//! **inputs** (int32/int64 tensors), not attributes. Clamping follows the ONNX
//! reference exactly, including negative indices, negative steps (reverse), and
//! the different clamp bounds for positive vs. negative steps. The op moves raw
//! element bytes and is dtype-agnostic.

use nxrt_ep_api::slice::{slice_axes_steps, slice_plan};
use nxrt_ep_api::{Kernel, KernelFactory, Result, TensorMut, TensorView, ViewOutput};
use nxrt_ir::Node;

use super::to_dense_i64;

/// Stateless Slice kernel.
pub struct SliceKernel;

/// Factory for [`SliceKernel`] (opset-10+ takes all parameters as inputs).
pub struct SliceFactory;

impl KernelFactory for SliceFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SliceKernel))
    }
}

impl Kernel for SliceKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn may_produce_views(&self, _input_dtypes: &[nxrt_ir::DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // SAFETY: the CPU kernel caller owns the live input and output backing.
        unsafe { nxrt_ep_api::tensor::host_slice::copy_slice(inputs, outputs) }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    /// Zero-copy fast path: express the Slice result as a strided [`ViewOutput`]
    /// over `data` (input 0) instead of gathering bytes. A pure sub-view — any
    /// axis range with any step (positive, or negative → negative stride) — is a
    /// linear reindexing of the input, so it needs no copy: the output shares
    /// the input's buffer with adjusted shape/strides/offset. The executor keeps
    /// that buffer alive until the view's consumers run and materializes to
    /// contiguous only at a kernel that cannot take a strided input or at the
    /// graph-output boundary.
    ///
    /// Falls back to the copy path (returns `None`) when the geometry cannot be
    /// expressed as a view: sub-byte element types (no fixed-width element
    /// stride), an empty (zero-count) axis, or any parameter read failure. This
    /// is decided purely from `elem_size` and integer inputs — no dtype, vendor,
    /// or model special-casing (RULES §2/§4).
    fn view_outputs(
        &self,
        inputs: &[TensorView],
        _output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || inputs.len() < 3 {
            return None;
        }
        let data = &inputs[0];
        // Sub-byte / variable-width types have no fixed-width element stride, so
        // a byte-offset/element-stride view cannot address them: copy instead.
        let esize = data.dtype.byte_size();
        if esize == 0 {
            return None;
        }
        let in_shape = data.shape;
        let rank = in_shape.len();
        // `data`'s own (possibly already strided) geometry — the view we emit is
        // composed on top of it so a Slice-of-a-Slice stays a single view.
        let in_strides = data.strides;
        if in_strides.len() != rank {
            return None;
        }

        // Fast zero-alloc stack path for contiguous aligned Int64 slice params
        // (rank <= 8, which covers every standard decode Slice without heap churn).
        #[inline]
        fn try_i64_slice<'a>(t: &'a TensorView<'a>) -> Option<&'a [i64]> {
            if t.dtype == nxrt_ir::DataType::Int64
                && t.is_contiguous()
                && t.data_ptr::<i64>().is_aligned()
                && crate::strided::validate_host_storage::<i64>("Slice", "param", t).is_ok()
            {
                let n = t.numel();
                // SAFETY: validated host-accessible contiguous aligned Int64 slice.
                Some(if n == 0 {
                    &[]
                } else {
                    unsafe { std::slice::from_raw_parts(t.data_ptr::<i64>(), n) }
                })
            } else {
                None
            }
        }
        let starts_vec;
        let starts: &[i64] = if let Some(s) = try_i64_slice(&inputs[1]) {
            s
        } else {
            starts_vec = to_dense_i64(&inputs[1]).ok()?;
            &starts_vec
        };
        let ends_vec;
        let ends: &[i64] = if let Some(s) = try_i64_slice(&inputs[2]) {
            s
        } else {
            ends_vec = to_dense_i64(&inputs[2]).ok()?;
            &ends_vec
        };
        let axes_vec;
        let axes_in: Option<&[i64]> = if inputs.len() >= 4 && !inputs[3].is_absent() {
            if let Some(s) = try_i64_slice(&inputs[3]) {
                Some(s)
            } else {
                axes_vec = to_dense_i64(&inputs[3]).ok()?;
                Some(&axes_vec)
            }
        } else {
            None
        };
        let steps_vec;
        let steps_in: Option<&[i64]> = if inputs.len() >= 5 && !inputs[4].is_absent() {
            if let Some(s) = try_i64_slice(&inputs[4]) {
                Some(s)
            } else {
                steps_vec = to_dense_i64(&inputs[4]).ok()?;
                Some(&steps_vec)
            }
        } else {
            None
        };

        let n_params = starts.len();
        if ends.len() != n_params
            || axes_in.is_some_and(|a| a.len() != n_params)
            || steps_in.is_some_and(|s| s.len() != n_params)
        {
            return None;
        }
        if rank <= 8 {
            let mut out_shape_arr = [0usize; 8];
            let mut out_strides_arr = [0i64; 8];
            let mut seen = [false; 8];
            for d in 0..rank {
                if in_shape[d] == 0 {
                    return None;
                }
                out_shape_arr[d] = in_shape[d];
                out_strides_arr[d] = in_strides[d];
            }
            let mut origin_elems: i64 = 0;
            for i in 0..n_params {
                let raw_axis = axes_in.map_or(i as i64, |a| a[i]);
                let d = super::try_resolve_axis(raw_axis, rank)?;
                if seen[d] {
                    return None;
                }
                seen[d] = true;
                let step = steps_in.map_or(1i64, |s| s[i]);
                if step == 0 {
                    return None;
                }
                let dim = in_shape[d] as i64;
                let mut s = starts[i];
                let mut e = ends[i];
                if s < 0 {
                    s += dim;
                }
                if e < 0 {
                    e += dim;
                }
                let (start, count) = if step > 0 {
                    let s = s.clamp(0, dim);
                    let e = e.clamp(0, dim);
                    if e <= s {
                        return None;
                    }
                    (s, ((e - s - 1) / step + 1) as usize)
                } else {
                    let s = s.clamp(-1, dim - 1);
                    let e = e.clamp(-1, dim - 1);
                    if s <= e {
                        return None;
                    }
                    (s, ((s - e - 1) / (-step) + 1) as usize)
                };
                out_shape_arr[d] = count;
                out_strides_arr[d] = in_strides[d].checked_mul(step)?;
                origin_elems = origin_elems.checked_add(in_strides[d].checked_mul(start)?)?;
            }
            let byte_offset = (data.byte_offset as i64 + origin_elems * esize as i64) as usize;
            return Some(vec![ViewOutput {
                input_index: 0,
                shape: out_shape_arr[..rank].to_vec(),
                strides: out_strides_arr[..rank].to_vec(),
                byte_offset,
            }]);
        }

        let (axes, steps) = slice_axes_steps(starts.len(), axes_in, steps_in);
        let plan = slice_plan(in_shape, starts, ends, &axes, &steps).ok()?;

        let mut out_shape = Vec::with_capacity(rank);
        let mut out_strides = Vec::with_capacity(rank);
        // Element offset of the sub-view origin from `data`'s element origin.
        let mut origin_elems: i64 = 0;
        for (d, p) in plan.iter().enumerate() {
            // An empty axis makes offset math ambiguous (start clamps to the
            // boundary); the copy path already handles empties — fall back.
            if p.count == 0 {
                return None;
            }
            out_shape.push(p.count);
            out_strides.push(in_strides[d].checked_mul(p.step)?);
            origin_elems += in_strides[d] * p.start;
        }
        // Compose onto `data`'s existing byte offset so we alias its base buffer.
        let byte_offset = (data.byte_offset as i64 + origin_elems * esize as i64) as usize;
        Some(vec![ViewOutput {
            input_index: 0,
            shape: out_shape,
            strides: out_strides,
            byte_offset,
        }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use nxrt_ep_api::slice::SliceAxisPlan;

    #[test]
    fn slice_plan_matches_reference_geometry() {
        // Rank-2 input, slice axis 0 [1:3] step 1 → axis 0 count 2, axis 1 full.
        let plan = slice_plan(&[4, 2], &[1], &[3], &[0], &[1]).unwrap();
        assert_eq!(
            plan,
            vec![
                SliceAxisPlan {
                    start: 1,
                    step: 1,
                    count: 2
                },
                SliceAxisPlan {
                    start: 0,
                    step: 1,
                    count: 2
                },
            ]
        );
        // Negative step reverses: [4:-6:-1] over dim 5 → all 5 elements reversed.
        let rev = slice_plan(&[5], &[4], &[-6], &[0], &[-1]).unwrap();
        assert_eq!(
            rev,
            vec![SliceAxisPlan {
                start: 4,
                step: -1,
                count: 5
            }]
        );
        // Zero step and length mismatch are rejected.
        assert!(slice_plan(&[5], &[0], &[5], &[0], &[0]).is_err());
        assert!(slice_plan(&[5], &[0, 1], &[5], &[0], &[1]).is_err());
    }

    #[test]
    fn slice_basic_axis0() {
        // data [4,2], slice rows [1:3] -> [2,2]
        let data = Owned::f32(&[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let starts = Owned::i64(&[1], &[1]);
        let ends = Owned::i64(&[1], &[3]);
        let axes = Owned::i64(&[1], &[0]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        SliceKernel
            .execute(
                &[data.view(), starts.view(), ends.view(), axes.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![3., 4., 5., 6.]);
    }

    #[test]
    fn slice_negative_indices() {
        // data [5], slice [-3:-1] -> indices 2,3 -> [3,4]
        let data = Owned::f32(&[5], &[1., 2., 3., 4., 5.]);
        let starts = Owned::i64(&[1], &[-3]);
        let ends = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros_f32(&[2]);
        SliceKernel
            .execute(
                &[data.view(), starts.view(), ends.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![3., 4.]);
    }

    #[test]
    fn slice_step_two() {
        // data [6], slice [0:6:2] -> [1,3,5]
        let data = Owned::f32(&[6], &[1., 2., 3., 4., 5., 6.]);
        let starts = Owned::i64(&[1], &[0]);
        let ends = Owned::i64(&[1], &[6]);
        let axes = Owned::i64(&[1], &[0]);
        let steps = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros_f32(&[3]);
        SliceKernel
            .execute(
                &[
                    data.view(),
                    starts.view(),
                    ends.view(),
                    axes.view(),
                    steps.view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 3., 5.]);
    }

    #[test]
    fn slice_negative_step_reverse() {
        // data [5], slice [4:-6:-1] (whole reversed) -> [5,4,3,2,1]
        let data = Owned::f32(&[5], &[1., 2., 3., 4., 5.]);
        let starts = Owned::i64(&[1], &[4]);
        let ends = Owned::i64(&[1], &[-6]);
        let axes = Owned::i64(&[1], &[0]);
        let steps = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros_f32(&[5]);
        SliceKernel
            .execute(
                &[
                    data.view(),
                    starts.view(),
                    ends.view(),
                    axes.view(),
                    steps.view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![5., 4., 3., 2., 1.]);
    }

    #[test]
    fn slice_int64_data_multi_axis() {
        // data [3,3] int64, slice rows [0:2], cols [1:3] -> [2,2]
        let data = Owned::i64(&[3, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        let starts = Owned::i64(&[2], &[0, 1]);
        let ends = Owned::i64(&[2], &[2, 3]);
        let axes = Owned::i64(&[2], &[0, 1]);
        let mut out = Owned::zeros(nxrt_ir::DataType::Int64, &[2, 2]);
        SliceKernel
            .execute(
                &[data.view(), starts.view(), ends.view(), axes.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_i64(), vec![2, 3, 5, 6]);
    }

    #[test]
    fn slice_omitted_axes_with_present_steps() {
        // Slice(data, starts, ends, "", steps): axes omitted (absent placeholder)
        // but steps supplied. The absent slot must NOT cause `steps` to be read
        // as `axes`. data [6], [0:6:2] over default axis 0 -> [1,3,5].
        let data = Owned::f32(&[6], &[1., 2., 3., 4., 5., 6.]);
        let starts = Owned::i64(&[1], &[0]);
        let ends = Owned::i64(&[1], &[6]);
        let steps = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros_f32(&[3]);
        SliceKernel
            .execute(
                &[
                    data.view(),
                    starts.view(),
                    ends.view(),
                    TensorView::absent(nxrt_ir::DataType::Int64),
                    steps.view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 3., 5.]);
    }

    #[test]
    fn slice_large_contiguous_tail() {
        // Slice leading rows only, retaining a 256x64 trailing region. The
        // kernel copies each retained row as one contiguous byte run.
        let values: Vec<f32> = (0..3 * 256 * 64).map(|i| i as f32).collect();
        let data = Owned::f32(&[3, 256, 64], &values);
        let starts = Owned::i64(&[1], &[1]);
        let ends = Owned::i64(&[1], &[3]);
        let axes = Owned::i64(&[1], &[0]);
        let mut out = Owned::zeros_f32(&[2, 256, 64]);
        SliceKernel
            .execute(
                &[data.view(), starts.view(), ends.view(), axes.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), values[256 * 64..]);
    }

    #[test]
    fn slice_negative_axis_with_steps() {
        // Negative axis (-1) addressing the last dim, with a negative step.
        // data [2,4], axis -1, [3:-5:-1] reverses each row -> [2,4] reversed cols.
        let data = Owned::f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let starts = Owned::i64(&[1], &[3]);
        let ends = Owned::i64(&[1], &[-5]);
        let axes = Owned::i64(&[1], &[-1]);
        let steps = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros_f32(&[2, 4]);
        SliceKernel
            .execute(
                &[
                    data.view(),
                    starts.view(),
                    ends.view(),
                    axes.view(),
                    steps.view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), vec![4., 3., 2., 1., 8., 7., 6., 5.]);
    }

    #[test]
    fn slice_empty_output() {
        // A start == end slice yields a zero-length axis (empty output). The
        // kernel must produce an empty buffer without indexing errors.
        let data = Owned::f32(&[5], &[1., 2., 3., 4., 5.]);
        let starts = Owned::i64(&[1], &[2]);
        let ends = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros_f32(&[0]);
        SliceKernel
            .execute(
                &[data.view(), starts.view(), ends.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_f32(), Vec::<f32>::new());
    }

    #[test]
    fn view_output_axis0_positive_step_is_subview() {
        // data [4,2] contiguous, slice rows [1:3] step 1 → view [2,2] over rows
        // 1..3 (byte offset = 2 elems * 4 bytes = 8; strides unchanged [2,1]).
        let data = Owned::f32(&[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let starts = Owned::i64(&[1], &[1]);
        let ends = Owned::i64(&[1], &[3]);
        let axes = Owned::i64(&[1], &[0]);
        let vo = SliceKernel
            .view_outputs(
                &[data.view(), starts.view(), ends.view(), axes.view()],
                &[],
                1,
            )
            .expect("pure sub-view should be a view output");
        assert_eq!(vo.len(), 1);
        assert_eq!(vo[0].input_index, 0);
        assert_eq!(vo[0].shape, vec![2, 2]);
        assert_eq!(vo[0].strides, vec![2, 1]);
        assert_eq!(vo[0].byte_offset, 8);
    }

    #[test]
    fn view_output_step_two_scales_stride() {
        // data [6] step 2 → view [3] stride 2 (elements), offset 0.
        let data = Owned::f32(&[6], &[1., 2., 3., 4., 5., 6.]);
        let starts = Owned::i64(&[1], &[0]);
        let ends = Owned::i64(&[1], &[6]);
        let axes = Owned::i64(&[1], &[0]);
        let steps = Owned::i64(&[1], &[2]);
        let vo = SliceKernel
            .view_outputs(
                &[
                    data.view(),
                    starts.view(),
                    ends.view(),
                    axes.view(),
                    steps.view(),
                ],
                &[],
                1,
            )
            .unwrap();
        assert_eq!(vo[0].shape, vec![3]);
        assert_eq!(vo[0].strides, vec![2]);
        assert_eq!(vo[0].byte_offset, 0);
    }

    #[test]
    fn view_output_negative_step_is_negative_stride() {
        // data [5] reversed [4:-6:-1] → view [5] stride -1, origin at last elem
        // (byte offset 4 elems * 4 bytes = 16).
        let data = Owned::f32(&[5], &[1., 2., 3., 4., 5.]);
        let starts = Owned::i64(&[1], &[4]);
        let ends = Owned::i64(&[1], &[-6]);
        let axes = Owned::i64(&[1], &[0]);
        let steps = Owned::i64(&[1], &[-1]);
        let vo = SliceKernel
            .view_outputs(
                &[
                    data.view(),
                    starts.view(),
                    ends.view(),
                    axes.view(),
                    steps.view(),
                ],
                &[],
                1,
            )
            .unwrap();
        assert_eq!(vo[0].shape, vec![5]);
        assert_eq!(vo[0].strides, vec![-1]);
        assert_eq!(vo[0].byte_offset, 16);
    }

    #[test]
    fn view_output_empty_slice_falls_back_to_copy() {
        // A zero-count axis cannot be expressed as a view (ambiguous offset);
        // the kernel must fall back to the copy path (returns None).
        let data = Owned::f32(&[5], &[1., 2., 3., 4., 5.]);
        let starts = Owned::i64(&[1], &[2]);
        let ends = Owned::i64(&[1], &[2]);
        assert!(
            SliceKernel
                .view_outputs(&[data.view(), starts.view(), ends.view()], &[], 1)
                .is_none()
        );
    }

    #[test]
    fn view_output_composes_over_strided_input() {
        // A Slice-of-a-Slice: input is already a strided view (a [3] stride-2
        // view over a [6] buffer, offset 0 → elements 0,2,4). Slicing [1:3]
        // step 1 must compose: origin advances by 1*stride=2 elems (offset 8),
        // stride stays 2, shape [2] (picks original elements 2,4).
        let strided = Owned::f32(&[6], &[1., 2., 3., 4., 5., 6.]).with_view(&[3], &[2]);
        let starts = Owned::i64(&[1], &[1]);
        let ends = Owned::i64(&[1], &[3]);
        let axes = Owned::i64(&[1], &[0]);
        let vo = SliceKernel
            .view_outputs(
                &[strided.view(), starts.view(), ends.view(), axes.view()],
                &[],
                1,
            )
            .unwrap();
        assert_eq!(vo[0].shape, vec![2]);
        assert_eq!(vo[0].strides, vec![2]);
        assert_eq!(vo[0].byte_offset, 8);
    }
    #[test]
    fn slice_bf16_preserves_element_bits() {
        let x = Owned::bf16(&[4], &[1., -2., 3., 4.]);
        let starts = Owned::i64(&[1], &[1]);
        let ends = Owned::i64(&[1], &[3]);
        let mut out = Owned::zeros(nxrt_ir::DataType::BFloat16, &[2]);
        SliceKernel
            .execute(
                &[x.view(), starts.view(), ends.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert_eq!(out.to_u16_bits(), x.to_u16_bits()[1..3]);
    }

    #[test]
    fn slice_4d_unit_stride_contiguous_run_and_reverse_step() {
        // [2, 2, 4, 2] = 32 elements, values 0..32
        let vals: Vec<f32> = (0..32).map(|v| v as f32).collect();
        let x = Owned::f32(&[2, 2, 4, 2], &vals);
        let starts = Owned::i64(&[1], &[1]);
        let ends = Owned::i64(&[1], &[3]);
        let axes = Owned::i64(&[1], &[2]);
        let mut out = Owned::zeros_f32(&[2, 2, 2, 2]);
        SliceKernel
            .execute(
                &[x.view(), starts.view(), ends.view(), axes.view()],
                &mut [out.view_mut()],
            )
            .unwrap();
        // Each (b, h) plane has 8 elements; rows 1..3 are offsets 2..6 within each 8-elem plane.
        assert_eq!(
            out.to_f32(),
            vec![
                2., 3., 4., 5., 10., 11., 12., 13., 18., 19., 20., 21., 26., 27., 28., 29.
            ]
        );

        // Reverse slice on axis 2: starts=[3], ends=[0], steps=[-1] -> rows 3, 2, 1.
        let r_starts = Owned::i64(&[1], &[3]);
        let r_ends = Owned::i64(&[1], &[0]);
        let r_steps = Owned::i64(&[1], &[-1]);
        let mut rev = Owned::zeros_f32(&[2, 2, 3, 2]);
        SliceKernel
            .execute(
                &[
                    x.view(),
                    r_starts.view(),
                    r_ends.view(),
                    axes.view(),
                    r_steps.view(),
                ],
                &mut [rev.view_mut()],
            )
            .unwrap();
        assert_eq!(&rev.to_f32()[0..6], &[6., 7., 4., 5., 2., 3.]);

        // Valid empty tensor with large non-zero leading dimensions must succeed
        // without spurious byte-stride overflow.
        let large_dim = 1usize << (usize::BITS / 2);
        let empty_shape = [large_dim, large_dim, 0];
        let empty_in = TensorView::new(
            nxrt_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            nxrt_ir::DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            nxrt_ir::DeviceId::cpu(),
        );
        let empty_out = TensorMut::new(
            nxrt_ep_api::DevicePtrMut(std::ptr::dangling_mut::<f32>().cast()),
            nxrt_ir::DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            nxrt_ir::DeviceId::cpu(),
        );
        let z0 = Owned::i64(&[1], &[0]);
        let z1 = Owned::i64(&[1], &[0]);
        let ax2 = Owned::i64(&[1], &[2]);
        SliceKernel
            .execute(
                &[empty_in, z0.view(), z1.view(), ax2.view()],
                &mut [empty_out],
            )
            .unwrap();
    }
}
