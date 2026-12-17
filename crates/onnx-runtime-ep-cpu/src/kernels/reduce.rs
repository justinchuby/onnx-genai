//! `ReduceMean`: mean over a set of axes for f32 (`docs/architecture/ORT2.md` §4.4).
//!
//! Two axis-signature forms are supported:
//! * **Legacy (opset ≤ 17):** the reduced axes are the `axes` **attribute**.
//! * **Modern (opset ≥ 18):** `axes` moved to an optional **second input**
//!   (`int64` tensor). When both are absent the axes default to *all* dims.
//!
//! `keepdims` (default 1) chooses whether the reduced axes are retained as
//! size-1 dims or squeezed out. `noop_with_empty_axes` (opset ≥ 18, default 0)
//! selects the behaviour when the axis set is empty: `0` reduces over every
//! axis, `1` is an identity (the input is copied through). Negative axes index
//! from the end.

use crate::dtype::{to_dense_borrowed, to_dense_f32_widen, write_dense, write_dense_f32_narrow};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, compute_contiguous_strides};

use super::{check_arity, to_dense_i64};
use crate::strided::next_index;

/// f32 ReduceMean kernel carrying the legacy `axes` attribute (may be negative;
/// `None` when unset or when axes arrive as the opset-18 input), `keepdims`, and
/// `noop_with_empty_axes`.
pub struct ReduceMeanKernel {
    axes: Option<Vec<i64>>,
    keepdims: bool,
    noop_with_empty_axes: bool,
}

/// Factory reading `axes` (optional attribute), `keepdims` (default 1), and
/// `noop_with_empty_axes` (default 0).
pub struct ReduceMeanFactory;

impl KernelFactory for ReduceMeanFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axes = node
            .attr("axes")
            .and_then(|a| a.as_ints())
            .map(|v| v.to_vec());
        let keepdims = node.attr("keepdims").and_then(|a| a.as_int()).unwrap_or(1) != 0;
        let noop_with_empty_axes = node
            .attr("noop_with_empty_axes")
            .and_then(|a| a.as_int())
            .unwrap_or(0)
            != 0;
        Ok(Box::new(ReduceMeanKernel {
            axes,
            keepdims,
            noop_with_empty_axes,
        }))
    }
}

impl Kernel for ReduceMeanKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // Opset ≥ 18 adds the optional `axes` input; opset ≤ 17 has data only.
        check_arity("ReduceMean", inputs, outputs, 1, 2, 1)?;
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();

        // Resolve the axis set: the opset-18 `axes` input takes precedence over
        // the legacy attribute. An absent input falls back to the attribute.
        let axes: Option<Vec<i64>> = if inputs.len() >= 2 && !inputs[1].is_absent() {
            Some(to_dense_i64(&inputs[1])?)
        } else {
            self.axes.clone()
        };

        // An empty axis set means "no axes named". `noop_with_empty_axes`
        // decides: identity (leave every axis un-reduced) vs. reduce-all.
        let empty_axes = axes.as_ref().map(|a| a.is_empty()).unwrap_or(true);

        let mut reduce = vec![false; rank];
        if empty_axes {
            if !self.noop_with_empty_axes {
                reduce.iter_mut().for_each(|r| *r = true);
            }
            // else: all-false ⇒ identity (each element maps to a distinct
            // output slot below, with a divisor of 1).
        } else {
            for &a in axes.as_ref().unwrap() {
                let ax = if a < 0 {
                    a.checked_add(rank as i64)
                } else {
                    Some(a)
                };
                let Some(ax) = ax
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&v| v < rank)
                else {
                    return Err(EpError::KernelFailed(format!(
                        "ReduceMean: axis {a} out of range for rank {rank}"
                    )));
                };
                reduce[ax] = true;
            }
        }

        // Kept (output) axes and the count of elements folded into each output.
        let kept_shape: Vec<usize> = (0..rank)
            .filter(|&d| !reduce[d])
            .map(|d| in_shape[d])
            .collect();
        let reduced_dims: Vec<usize> = (0..rank)
            .filter(|&d| reduce[d])
            .map(|d| in_shape[d])
            .collect();
        let in_len = onnx_runtime_ir::checked_numel(in_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ReduceMean: input shape {in_shape:?} overflows element count; reduce tensor dimensions"
            ))
        })?;
        let kept_count = onnx_runtime_ir::checked_numel(&kept_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ReduceMean: output shape {kept_shape:?} overflows element count; reduce tensor dimensions"
            ))
        })?;
        let reduced_count = onnx_runtime_ir::checked_numel(&reduced_dims).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ReduceMean: reduced dimensions {reduced_dims:?} overflow element count; reduce tensor dimensions"
            ))
        })?;

        if inputs[0].dtype == DataType::Float64 {
            if kept_count == 0 {
                let _ = self.keepdims;
                crate::strided::validate_host_storage::<f64>("ReduceMean", "X", &inputs[0])?;
                return write_dense::<f64>(&mut outputs[0], &[]);
            }
            if in_len > 0
                && let Some((outer, red, inner)) =
                    super::reduce_ops::contiguous_reduce_geometry(in_shape, &reduce, in_len)
            {
                let _ = self.keepdims;
                return super::reduce_ops::execute_contiguous_f64(
                    "ReduceMean",
                    super::reduce_ops::ContiguousReduceOp::Mean,
                    &inputs[0],
                    &mut outputs[0],
                    outer,
                    red,
                    inner,
                    kept_count,
                );
            }
            let x = to_dense_borrowed::<f64>("ReduceMean", &inputs[0])?;
            let in_strides = compute_contiguous_strides(in_shape)?;
            let kept_out_strides = compute_contiguous_strides(&kept_shape)?;
            let mut sums = vec![0.0f64; kept_count];
            if in_len > 0 {
                let mut idx = vec![0usize; rank];
                loop {
                    let mut in_off = 0usize;
                    let mut out_off = 0usize;
                    let mut kept_axis = 0usize;
                    for d in 0..rank {
                        in_off += in_strides[d] as usize * idx[d];
                        if !reduce[d] {
                            out_off += kept_out_strides[kept_axis] as usize * idx[d];
                            kept_axis += 1;
                        }
                    }
                    sums[out_off] += x[in_off];
                    if !next_index(in_shape, &mut idx) {
                        break;
                    }
                }
            }
            let denom = reduced_count.max(1) as f64;
            let mut has_non_finite = false;
            for sum in &mut sums {
                *sum /= denom;
                if !sum.is_finite() {
                    has_non_finite = true;
                }
            }
            if has_non_finite && in_len > 0 {
                let recompute: Vec<bool> = sums.iter().map(|s| !s.is_finite()).collect();
                let mut max_abs = vec![0.0f64; kept_count];
                let mut has_nan = vec![false; kept_count];
                let mut has_pos_inf = vec![false; kept_count];
                let mut has_neg_inf = vec![false; kept_count];
                let mut idx = vec![0usize; rank];
                loop {
                    let mut in_off = 0usize;
                    let mut out_off = 0usize;
                    let mut kept_axis = 0usize;
                    for d in 0..rank {
                        in_off += in_strides[d] as usize * idx[d];
                        if !reduce[d] {
                            out_off += kept_out_strides[kept_axis] as usize * idx[d];
                            kept_axis += 1;
                        }
                    }
                    if recompute[out_off] {
                        let v = x[in_off];
                        if v.is_nan() {
                            has_nan[out_off] = true;
                        } else if v.is_infinite() {
                            if v.is_sign_positive() {
                                has_pos_inf[out_off] = true;
                            } else {
                                has_neg_inf[out_off] = true;
                            }
                        } else {
                            max_abs[out_off] = max_abs[out_off].max(v.abs());
                        }
                    }
                    if !next_index(in_shape, &mut idx) {
                        break;
                    }
                }
                let mut scaled_sums = vec![0.0f64; kept_count];
                let mut needs_scaled_pass = false;
                for i in 0..kept_count {
                    if !recompute[i] {
                        continue;
                    }
                    if has_nan[i] || (has_pos_inf[i] && has_neg_inf[i]) {
                        sums[i] = f64::NAN;
                    } else if has_pos_inf[i] {
                        sums[i] = f64::INFINITY;
                    } else if has_neg_inf[i] {
                        sums[i] = f64::NEG_INFINITY;
                    } else if max_abs[i] == 0.0 {
                        sums[i] = 0.0;
                    } else {
                        needs_scaled_pass = true;
                    }
                }
                if needs_scaled_pass {
                    idx.fill(0);
                    loop {
                        let mut in_off = 0usize;
                        let mut out_off = 0usize;
                        let mut kept_axis = 0usize;
                        for d in 0..rank {
                            in_off += in_strides[d] as usize * idx[d];
                            if !reduce[d] {
                                out_off += kept_out_strides[kept_axis] as usize * idx[d];
                                kept_axis += 1;
                            }
                        }
                        if recompute[out_off]
                            && !has_nan[out_off]
                            && !has_pos_inf[out_off]
                            && !has_neg_inf[out_off]
                            && max_abs[out_off] > 0.0
                        {
                            scaled_sums[out_off] += x[in_off] / max_abs[out_off];
                        }
                        if !next_index(in_shape, &mut idx) {
                            break;
                        }
                    }
                    for i in 0..kept_count {
                        if recompute[i]
                            && !has_nan[i]
                            && !has_pos_inf[i]
                            && !has_neg_inf[i]
                            && max_abs[i] > 0.0
                        {
                            sums[i] = (scaled_sums[i] / denom).clamp(-1.0, 1.0) * max_abs[i];
                        }
                    }
                }
            }
            let _ = self.keepdims;
            return write_dense::<f64>(&mut outputs[0], &sums);
        }

        if kept_count == 0 {
            let _ = self.keepdims;
            crate::dtype::validate_f32_widen_input("ReduceMean", &inputs[0])?;
            return write_dense_f32_narrow("ReduceMean", &mut outputs[0], &[]);
        }

        if in_len > 0
            && let Some((outer, red, inner)) =
                super::reduce_ops::contiguous_reduce_geometry(in_shape, &reduce, in_len)
        {
            let _ = self.keepdims;
            return super::reduce_ops::execute_contiguous_f32(
                "ReduceMean",
                super::reduce_ops::ContiguousReduceOp::Mean,
                &inputs[0],
                &mut outputs[0],
                outer,
                red,
                inner,
                kept_count,
            );
        }

        let x = to_dense_f32_widen("ReduceMean", &inputs[0])?;

        let in_strides = compute_contiguous_strides(in_shape)?;
        // Row-major stride of each *kept* axis into the flat output buffer.
        let kept_out_strides = compute_contiguous_strides(&kept_shape)?;

        let mut sums = vec![0.0f32; kept_count];
        if in_len > 0 {
            let mut idx = vec![0usize; rank];
            loop {
                // Flat input offset for this multi-index.
                let mut in_off = 0usize;
                // Flat output offset, skipping reduced axes.
                let mut out_off = 0usize;
                let mut kept_axis = 0usize;
                for d in 0..rank {
                    in_off += in_strides[d] as usize * idx[d];
                    if !reduce[d] {
                        out_off += kept_out_strides[kept_axis] as usize * idx[d];
                        kept_axis += 1;
                    }
                }
                sums[out_off] += x[in_off];
                if !next_index(in_shape, &mut idx) {
                    break;
                }
            }
        }

        let denom = reduced_count.max(1) as f32;
        let out: Vec<f32> = sums.iter().map(|&s| s / denom).collect();

        // The output view's own shape (keepdims-aware) governs the write; the
        // dense buffer already matches it element-for-element regardless of
        // whether reduced axes are retained as size-1 or squeezed.
        let _ = self.keepdims;
        write_dense_f32_narrow("ReduceMean", &mut outputs[0], &out)
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        // Only the data input (0) is materialized strided; the axes input (1)
        // goes through `to_dense_i64`, which handles strides itself.
        input_idx == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn run(axes: Option<Vec<i64>>, keepdims: bool, x: &Owned, out: &mut Owned) {
        ReduceMeanKernel {
            axes,
            keepdims,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
    }

    #[test]
    fn mean_axis1_keepdims() {
        // [2,3], mean over axis 1 -> [2,1]
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run(Some(vec![1]), true, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2.0, 5.0]);
    }

    #[test]
    fn mean_axis0_no_keepdims() {
        // [2,3], mean over axis 0 -> [3]
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[3]);
        run(Some(vec![0]), false, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2.5, 3.5, 4.5]);
    }

    #[test]
    fn mean_multiple_axes() {
        // [2,2,2], reduce axes {0,2} -> keep axis 1, shape [1,2,1] keepdims.
        // data indexed [i,j,k]:
        //  (0,0,0)=1 (0,0,1)=2 (0,1,0)=3 (0,1,1)=4
        //  (1,0,0)=5 (1,0,1)=6 (1,1,0)=7 (1,1,1)=8
        // j=0: mean(1,2,5,6)=3.5 ; j=1: mean(3,4,7,8)=5.5
        let x = Owned::f32(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let mut out = Owned::zeros_f32(&[1, 2, 1]);
        run(Some(vec![0, 2]), true, &x, &mut out);
        assert_eq!(out.to_f32(), vec![3.5, 5.5]);
    }

    #[test]
    fn mean_negative_axis() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run(Some(vec![-1]), true, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2.0, 5.0]);
    }

    #[test]
    fn mean_4d_stream_and_channel_single_axis_fast_path() {
        let data: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.25).collect();
        let x = Owned::f32(&[1, 1, 4, 16], &data);
        let mut out_stream = Owned::zeros_f32(&[1, 1, 1, 16]);
        run(Some(vec![-2]), true, &x, &mut out_stream);
        let expected_stream: Vec<f32> = (0..16)
            .map(|c| (0..4).map(|s| data[s * 16 + c]).sum::<f32>() / 4.0)
            .collect();
        assert_eq!(out_stream.to_f32(), expected_stream);

        let mut out_chan = Owned::zeros_f32(&[1, 1, 4, 1]);
        run(Some(vec![-1]), true, &x, &mut out_chan);
        let expected_chan: Vec<f32> = (0..4)
            .map(|s| data[s * 16..(s + 1) * 16].iter().sum::<f32>() / 16.0)
            .collect();
        assert_eq!(out_chan.to_f32(), expected_chan);
    }

    #[test]
    fn mean_all_axes_default() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        run(None, true, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2.5]);
    }

    #[test]
    fn mean_axes_as_input_opset18() {
        // Opset-18 form: axes arrive as a second int64 input, not an attribute.
        // [2,3], mean over axis 1 -> [2,1].
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axes = Owned::i64(&[1], &[1]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        ReduceMeanKernel {
            axes: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![2.0, 5.0]);
    }

    #[test]
    fn mean_axes_input_negative() {
        // Negative axis via the opset-18 input path.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axes = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        ReduceMeanKernel {
            axes: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![2.0, 5.0]);
    }

    #[test]
    fn mean_empty_axes_input_reduces_all() {
        // Empty axes input + noop_with_empty_axes=0 (default) -> reduce all.
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let axes = Owned::i64(&[0], &[]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        ReduceMeanKernel {
            axes: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![2.5]);
    }

    #[test]
    fn mean_empty_axes_noop_is_identity() {
        // Empty axes + noop_with_empty_axes=1 -> identity (input copied through).
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let axes = Owned::i64(&[0], &[]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        ReduceMeanKernel {
            axes: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3., 4.]);
    }

    #[test]
    fn mean_axes_input_absent_falls_back_to_attribute() {
        // An absent optional axes input falls back to the legacy attribute.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        ReduceMeanKernel {
            axes: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(
            &[
                x.view(),
                TensorView::absent(onnx_runtime_ir::DataType::Int64),
            ],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![2.0, 5.0]);
    }
    #[test]
    fn reduce_mean_bf16_matches_widened_f32_reference() {
        let x = Owned::bf16(&[2, 3], &[-80., 0., 1., 80., -1., 2.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 1]);
        run(Some(vec![1]), true, &x, &mut out);
        assert_eq!(
            out.to_bf16_as_f32(),
            vec![
                half::bf16::from_f32(-79. / 3.).to_f32(),
                half::bf16::from_f32(81. / 3.).to_f32()
            ]
        );
    }

    #[test]
    fn reduce_mean_fast_path_accepts_uninit_outputs_and_preserves_exact_division() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::{DataType, DeviceId};
        use std::mem::MaybeUninit;

        // 1. inner == 1: constant prime-width row `[1, 7]` of 0.1f32 must divide by 7.0 exactly.
        let c = [0.1f32; 7];
        let mut uninit_last = [MaybeUninit::<f32>::uninit(); 1];
        let iv = TensorView::new(
            DevicePtr(c.as_ptr().cast()),
            DataType::Float32,
            &[1, 7],
            &[7, 1],
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit_last.as_mut_ptr().cast()),
            DataType::Float32,
            &[1, 1],
            &[1, 1],
            DeviceId::cpu(),
        );
        ReduceMeanKernel {
            axes: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[iv], &mut [ov])
        .unwrap();
        let got = unsafe { uninit_last[0].assume_init() };
        let expected = c.iter().sum::<f32>() / 7.0f32;
        assert_eq!(got.to_bits(), expected.to_bits());

        // 2. inner > 1: `[2, 3, 4]` reducing axis 1 -> `[2, 1, 4]` into uninit storage.
        let data: Vec<f32> = (0..24).map(|i| (i as f32) * 0.25 + 0.1).collect();
        let mut uninit_mid = vec![MaybeUninit::<f32>::uninit(); 8];
        let iv2 = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &[2, 3, 4],
            &[12, 4, 1],
            DeviceId::cpu(),
        );
        let ov2 = TensorMut::new(
            DevicePtrMut(uninit_mid.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 1, 4],
            &[4, 4, 1],
            DeviceId::cpu(),
        );
        ReduceMeanKernel {
            axes: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[iv2], &mut [ov2])
        .unwrap();
        let got2: Vec<f32> = uninit_mid
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for o in 0..2 {
            for i in 0..4 {
                let want = (data[o * 12 + i] + data[o * 12 + 4 + i] + data[o * 12 + 8 + i]) / 3.0;
                assert_eq!(got2[o * 4 + i].to_bits(), want.to_bits());
            }
        }

        // 3. Valid empty outputs (kept zero axis) and huge-prefix empty shapes must succeed.
        let empty = Owned::f32(&[2, 0], &[]);
        let mut empty_out = Owned::zeros_f32(&[1, 0]);
        run(Some(vec![0]), true, &empty, &mut empty_out);
        assert!(empty_out.to_f32().is_empty());

        let big = i64::MAX as usize;
        let big_shape = [big, 3, 0];
        let big_strides = [0i64, 0, 1];
        let big_out_shape = [big, 1, 0];
        let big_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &big_shape,
            &big_strides,
            DeviceId::cpu(),
        );
        let mut big_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &big_out_shape,
            &big_strides,
            DeviceId::cpu(),
        );
        ReduceMeanKernel {
            axes: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[big_in], std::slice::from_mut(&mut big_out))
        .unwrap();

        // 4. i64::MIN axis returns clean KernelFailed instead of overflowing.
        let x_small = Owned::f32(&[2, 3], &[1.0; 6]);
        let mut out_small = Owned::zeros_f32(&[2, 1]);
        let err = ReduceMeanKernel {
            axes: Some(vec![i64::MIN]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x_small.view()], &mut [out_small.view_mut()])
        .unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");
    }

    #[test]
    fn reduce_mean_float64_preserves_precision_sub_f32_range_and_uninit_outputs() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // 1. Sub-f32 values (~2e-60) must not underflow to 0.0 on the contiguous fast path.
        let x = Owned::f64(&[2, 2], &[2e-60, 4e-60, -1e-60, 5e-60]);
        let mut out = Owned::zeros(DataType::Float64, &[2, 1]);
        run(Some(vec![1]), true, &x, &mut out);
        assert_eq!(
            out.to_f64(),
            vec![
                (2e-60_f64 + 4e-60_f64) / 2.0,
                (-1e-60_f64 + 5e-60_f64) / 2.0
            ]
        );

        // 2. Non-contiguous reduced axes ({0, 2} on [2, 2, 2]) preserve full f64 significand.
        let hi = [
            1.0e16_f64,
            1.0e16 + 2.0,
            1.0e16 + 4.0,
            1.0e16 + 6.0,
            1.0e16 + 8.0,
            1.0e16 + 10.0,
            1.0e16 + 12.0,
            1.0e16 + 14.0,
        ];
        let x_hi = Owned::f64(&[2, 2, 2], &hi);
        let mut out_hi = Owned::zeros(DataType::Float64, &[1, 2, 1]);
        run(Some(vec![0, 2]), true, &x_hi, &mut out_hi);
        assert_eq!(out_hi.to_f64(), vec![1.0e16 + 5.0, 1.0e16 + 9.0]);

        // 3. Direct write into uninitialized Float64 output on inner > 1.
        let data = [1e-60_f64, -0.0, 3e-60, -0.0];
        let mut uninit = [MaybeUninit::<f64>::uninit(); 2];
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float64,
            &[2, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &[1, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        ReduceMeanKernel {
            axes: Some(vec![0]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[iv], &mut [ov])
        .unwrap();
        let got: Vec<f64> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got[0], 2e-60);
        assert_eq!(got[1].to_bits(), 0.0f64.to_bits());

        // 4. Overflow-safe f64 mean across inner==1, inner>1, and non-contiguous axes,
        //    including 3-element `[f64::MAX; 3]` where naive `v / 3.0` summation overflows.
        let max_last = Owned::f64(
            &[2, 3],
            &[
                f64::MAX,
                f64::MAX,
                f64::MAX,
                f64::INFINITY,
                0.0,
                f64::NEG_INFINITY,
            ],
        );
        let mut out_max_last = Owned::zeros(DataType::Float64, &[2, 1]);
        run(Some(vec![1]), true, &max_last, &mut out_max_last);
        let res_last = out_max_last.to_f64();
        assert_eq!(res_last[0], f64::MAX);
        assert!(res_last[1].is_nan());

        let max_inner = Owned::f64(
            &[3, 2],
            &[
                f64::MAX,
                -f64::MAX,
                f64::MAX,
                -f64::MAX,
                f64::MAX,
                -f64::MAX,
            ],
        );
        let mut out_max_inner = Owned::zeros(DataType::Float64, &[1, 2]);
        run(Some(vec![0]), true, &max_inner, &mut out_max_inner);
        assert_eq!(out_max_inner.to_f64(), vec![f64::MAX, -f64::MAX]);

        let max_nc = Owned::f64(
            &[3, 2, 3],
            &[
                f64::MAX,
                f64::MAX,
                f64::MAX,
                -f64::MAX,
                -f64::MAX,
                -f64::MAX,
                f64::MAX,
                f64::MAX,
                f64::MAX,
                -f64::MAX,
                -f64::MAX,
                -f64::MAX,
                f64::MAX,
                f64::MAX,
                f64::MAX,
                -f64::MAX,
                -f64::MAX,
                -f64::MAX,
            ],
        );
        let mut out_max_nc = Owned::zeros(DataType::Float64, &[1, 2, 1]);
        run(Some(vec![0, 2]), true, &max_nc, &mut out_max_nc);
        assert_eq!(out_max_nc.to_f64(), vec![f64::MAX, -f64::MAX]);
    }
}
