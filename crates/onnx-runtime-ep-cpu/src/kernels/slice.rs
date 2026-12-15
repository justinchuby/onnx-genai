//! `Slice`: extract a strided sub-tensor (`docs/architecture/ORT2.md` §4.4).
//!
//! Opset-10+ form: `starts`, `ends`, and the optional `axes` / `steps` are
//! **inputs** (int32/int64 tensors), not attributes. Clamping follows the ONNX
//! reference exactly, including negative indices, negative steps (reverse), and
//! the different clamp bounds for positive vs. negative steps. The op moves raw
//! element bytes and is dtype-agnostic.

use onnx_runtime_ep_api::slice::{slice_axes_steps, slice_plan};
use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMut, TensorView, ViewOutput,
};
use onnx_runtime_ir::{Node, compute_contiguous_strides};

use super::{check_arity, elem_size, to_dense_bytes, to_dense_i64};
use crate::strided::{next_index, numel};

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

    fn may_produce_views(&self, _input_dtypes: &[onnx_runtime_ir::DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Slice", inputs, outputs, 3, 5, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            if !input.is_absent() && !input.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "Slice: input {slot} is on non-host-accessible device {:?}; transfer to host before running CPU Slice",
                    input.device
                )));
            }
        }
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Slice: output 0 is on non-host-accessible device {:?}; transfer to host before running CPU Slice",
                outputs[0].device
            )));
        }
        let data_view = &inputs[0];
        let esize = elem_size(data_view.dtype)?;
        let in_shape = data_view.shape;
        let rank = in_shape.len();

        let starts = to_dense_i64(&inputs[1])?;
        let ends = to_dense_i64(&inputs[2])?;
        // `axes` and `steps` are optional. An omitted optional input arrives as
        // an absent placeholder (ONNX empty-string input name), which preserves
        // positional arity — so `Slice(data, starts, ends, "", steps)` correctly
        // reads `steps` from slot 4 rather than misreading it as `axes`.
        let axes_in = if inputs.len() >= 4 && !inputs[3].is_absent() {
            Some(to_dense_i64(&inputs[3])?)
        } else {
            None
        };
        let steps_in = if inputs.len() >= 5 && !inputs[4].is_absent() {
            Some(to_dense_i64(&inputs[4])?)
        } else {
            None
        };
        let (axes, steps) = slice_axes_steps(starts.len(), axes_in.as_deref(), steps_in.as_deref());

        // Per-axis (start, step, count) — the single shared geometry helper.
        let plan = slice_plan(in_shape, &starts, &ends, &axes, &steps)?;
        let out_shape: Vec<_> = plan.iter().map(|p| p.count).collect();
        data_view.validate()?;
        outputs[0].validate()?;
        if outputs[0].dtype != data_view.dtype {
            return Err(EpError::KernelFailed(format!(
                "Slice: output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, data_view.dtype
            )));
        }
        if outputs[0].shape != out_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "Slice: output shape {:?} does not match planned slice shape {out_shape:?}",
                outputs[0].shape
            )));
        }
        // Zero-aware empty check before multiplying non-zero dimensions so valid
        // empty shapes like `[2^32, 2^32, 0]` do not trigger spurious overflow.
        if out_shape.contains(&0) {
            return Ok(());
        }

        let n = out_shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Slice: output element count overflowed".into())
            })
        })?;
        let out_bytes = n
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Slice: output byte count overflowed".into()))?;
        let in_elems = in_shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Slice: input element count overflowed".into())
            })
        })?;
        let in_bytes = in_elems
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Slice: input byte count overflowed".into()))?;

        // Borrow contiguous host input directly when non-overlapping with the
        // destination (e.g. slicing a short window out of a large KV cache).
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

        // A full, unit-stride suffix remains contiguous in the dense source,
        // AND if the immediately preceding sliced axis also has `step == 1`,
        // all `plan[d].count` consecutive slices along that axis form one single
        // contiguous byte run (e.g. slicing `[:, :, 0:1024, :]` in KV attention).
        let mut contiguous_suffix = rank;
        while contiguous_suffix > 0 {
            let p = plan[contiguous_suffix - 1];
            if p.start != 0 || p.step != 1 || p.count != in_shape[contiguous_suffix - 1] {
                break;
            }
            contiguous_suffix -= 1;
        }
        let in_strides = compute_contiguous_strides(in_shape)?;
        let (outer_dims, run_elems, run_base_elem) =
            if contiguous_suffix > 0 && plan[contiguous_suffix - 1].step == 1 {
                let d = contiguous_suffix - 1;
                let suffix_elems = numel(&in_shape[contiguous_suffix..]);
                let run_elems = plan[d].count * suffix_elems;
                let run_base_elem = in_strides[d] * plan[d].start;
                (d, run_elems, run_base_elem)
            } else {
                let suffix_elems = numel(&in_shape[contiguous_suffix..]);
                (contiguous_suffix, suffix_elems, 0i64)
            };
        let run_bytes = run_elems * esize;
        let outer_shape = &out_shape[..outer_dims];

        // Copy directly via raw pointer into contiguous outputs so uninitialized
        // `HostAllocator` outputs never require constructing `&mut [u8]`.
        let fill_raw = |dst_ptr: *mut u8| {
            let src_ptr = src.as_ptr();
            if outer_dims == 0 {
                let s = run_base_elem as usize * esize;
                // SAFETY: `src` is either an owned snapshot or proved disjoint
                // from `outputs[0]`, and `s + run_bytes <= src.len()`, `run_bytes == out_bytes`.
                unsafe { std::ptr::copy_nonoverlapping(src_ptr.add(s), dst_ptr, run_bytes) };
                return;
            }
            let mut idx = vec![0usize; outer_dims];
            let mut w = 0usize;
            loop {
                let mut in_off = run_base_elem;
                for d in 0..outer_dims {
                    in_off += in_strides[d] * (plan[d].start + plan[d].step * idx[d] as i64);
                }
                let s = in_off as usize * esize;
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
            super::write_dense_bytes(&mut outputs[0], &out)
        }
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
            if t.dtype == onnx_runtime_ir::DataType::Int64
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
                let axis = if raw_axis < 0 {
                    raw_axis + rank as i64
                } else {
                    raw_axis
                };
                if axis < 0 || axis >= rank as i64 {
                    return None;
                }
                let d = axis as usize;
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
    use onnx_runtime_ep_api::slice::SliceAxisPlan;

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
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::Int64, &[2, 2]);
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
                    TensorView::absent(onnx_runtime_ir::DataType::Int64),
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
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2]);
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
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            onnx_runtime_ir::DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let empty_out = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(std::ptr::dangling_mut::<f32>().cast()),
            onnx_runtime_ir::DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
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
