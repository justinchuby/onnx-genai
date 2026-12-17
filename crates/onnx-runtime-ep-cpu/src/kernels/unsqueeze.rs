//! `Unsqueeze`: insert size-1 dimensions at the positions named by `axes`
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! Two axis-signature forms are supported:
//! * **Legacy (opset ≤ 12):** `axes` is an **attribute**.
//! * **Modern (opset ≥ 13):** `axes` moved to a required **second input**
//!   (`int64` tensor).
//!
//! Unsqueeze never reorders elements — it only reshapes — so the kernel is a
//! dtype-agnostic row-major byte copy; the pre-allocated output view already
//! carries the unsqueezed shape. `axes` is read only to validate the rank
//! change.

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, Result, TensorMut, TensorView, ViewOutput,
};
use onnx_runtime_ir::{Node, compute_contiguous_strides, is_contiguous};

use super::{check_arity, movement_ops::copy_shape_only, to_dense_i64, try_resolve_axis};

fn resolve_unsqueeze_shape(in_shape: &[usize], raw_axes: &[i64]) -> Result<Vec<usize>> {
    let out_rank = in_shape
        .len()
        .checked_add(raw_axes.len())
        .ok_or_else(|| EpError::KernelFailed("Unsqueeze: output rank overflows usize".into()))?;
    let mut inserted = vec![false; out_rank];
    for &raw in raw_axes {
        let axis = try_resolve_axis(raw, out_rank).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "Unsqueeze: axis {raw} is out of range for output rank {out_rank}"
            ))
        })?;
        if inserted[axis] {
            return Err(EpError::KernelFailed(format!(
                "Unsqueeze: duplicate axis {axis} (from raw axis {raw})"
            )));
        }
        inserted[axis] = true;
    }
    let mut out_shape = Vec::with_capacity(out_rank);
    let mut in_iter = in_shape.iter().copied();
    for is_new in inserted {
        out_shape.push(if is_new {
            1
        } else {
            in_iter.next().expect("remaining input dim")
        });
    }
    Ok(out_shape)
}

fn read_axes_input(view: &TensorView) -> Result<Vec<i64>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "Unsqueeze: axes input is on non-host device {:?}; transfer it to CPU first",
                view.device
            ),
        });
    }
    if view.dtype != onnx_runtime_ir::DataType::Int64 {
        return Err(EpError::KernelFailed(format!(
            "Unsqueeze: axes input must have Int64 dtype, got {:?}",
            view.dtype
        )));
    }
    if view.shape.len() != 1 {
        return Err(EpError::KernelFailed(format!(
            "Unsqueeze: axes input must be a 1-D tensor, got shape {:?}",
            view.shape
        )));
    }
    let mut axes = to_dense_i64(view)?;
    for axis in &mut axes {
        *axis = i64::from_le(*axis);
    }
    Ok(axes)
}

/// Unsqueeze kernel carrying the legacy `axes` attribute (`None` when axes
/// arrive as the opset-13 input).
pub struct UnsqueezeKernel {
    axes: Option<Vec<i64>>,
}

/// Factory reading the legacy `axes` attribute (absent in the opset-13 form).
pub struct UnsqueezeFactory;

impl KernelFactory for UnsqueezeFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axes = node
            .attr("axes")
            .and_then(|a| a.as_ints())
            .map(|v| v.to_vec());
        Ok(Box::new(UnsqueezeKernel { axes }))
    }
}

impl Kernel for UnsqueezeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn may_produce_views(&self, _input_dtypes: &[onnx_runtime_ir::DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // Opset ≥ 13 adds the required `axes` input; opset ≤ 12 has data only.
        check_arity("Unsqueeze", inputs, outputs, 1, 2, 1)?;

        // The opset-13 `axes` input takes precedence over the legacy attribute.
        let axes_owned;
        let raw_axes: &[i64] = if inputs.len() >= 2 && !inputs[1].is_absent() {
            axes_owned = read_axes_input(&inputs[1])?;
            &axes_owned
        } else {
            self.axes.as_deref().ok_or_else(|| {
                EpError::KernelFailed(
                    "Unsqueeze: `axes` not supplied — provide it as the opset-13 second \
                     input or as the opset-12 `axes` attribute"
                        .into(),
                )
            })?
        };

        let expected_shape = resolve_unsqueeze_shape(inputs[0].shape, raw_axes)?;
        if outputs[0].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "Unsqueeze: output shape {:?} does not match expected {expected_shape:?} for input {:?} and axes {raw_axes:?}",
                outputs[0].shape, inputs[0].shape
            )));
        }
        copy_shape_only("Unsqueeze", &inputs[0], &mut outputs[0])
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        // Only the data input (0) is materialized strided; the axes input (1)
        // goes through `to_dense_i64`, which handles strides itself.
        input_idx == 0
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }

    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || inputs.is_empty() || inputs.len() > 2 || output_shapes.len() != 1 {
            return None;
        }
        let data = &inputs[0];
        if data.dtype.byte_size() == 0
            || data.dtype.is_sub_byte()
            || !is_contiguous(data.shape, data.strides)
        {
            return None;
        }
        let axes_owned;
        let raw_axes: &[i64] = if inputs.len() >= 2 && !inputs[1].is_absent() {
            let axes = &inputs[1];
            if cfg!(target_endian = "little")
                && axes.dtype == onnx_runtime_ir::DataType::Int64
                && axes.shape.len() == 1
                && axes.is_contiguous()
                && axes.data_ptr::<i64>().is_aligned()
                && axes.numel() <= 8
                && crate::strided::validate_host_storage::<i64>("Unsqueeze", "axes", axes).is_ok()
            {
                let n = axes.numel();
                // SAFETY: validated host-accessible contiguous aligned Int64 slice.
                if n == 0 {
                    &[][..]
                } else {
                    unsafe { std::slice::from_raw_parts(axes.data_ptr::<i64>(), n) }
                }
            } else {
                axes_owned = read_axes_input(axes).ok()?;
                &axes_owned
            }
        } else {
            self.axes.as_deref()?
        };
        let expected_shape = resolve_unsqueeze_shape(data.shape, raw_axes).ok()?;
        let out_shape = &output_shapes[0];
        if out_shape.as_slice() != expected_shape.as_slice() {
            return None;
        }
        Some(vec![ViewOutput {
            input_index: 0,
            strides: compute_contiguous_strides(out_shape).ok()?,
            shape: out_shape.clone(),
            byte_offset: data.byte_offset,
        }])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn unsqueeze_inserts_axis() {
        // [3] -> [1,3] (axes=[0]); data order preserved.
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        UnsqueezeKernel {
            axes: Some(vec![0]),
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3.]);
    }

    #[test]
    fn unsqueeze_multiple_axes_int64() {
        // [2] -> [1,2,1] (axes=[0,2]) on an int64 tensor (dtype-agnostic).
        let x = Owned::i64(&[2], &[5, 9]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::Int64, &[1, 2, 1]);
        UnsqueezeKernel {
            axes: Some(vec![0, 2]),
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i64(), vec![5, 9]);
    }

    #[test]
    fn unsqueeze_view_outputs_zero_copy_contiguous_and_declines_strided() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axes = Owned::i64(&[2], &[0, 2]);
        let kernel = UnsqueezeKernel { axes: None };
        let specs = kernel
            .view_outputs(&[x.view(), axes.view()], &[vec![1, 2, 1, 3]], 1)
            .expect("contiguous Unsqueeze produces zero-copy view");
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].shape, vec![1, 2, 1, 3]);
        assert_eq!(specs[0].strides, vec![6, 3, 3, 1]);
        assert_eq!(specs[0].byte_offset, 0);

        // Wrong output rank declines cleanly.
        assert!(
            kernel
                .view_outputs(&[x.view(), axes.view()], &[vec![2, 3]], 1)
                .is_none()
        );
    }

    #[test]
    fn unsqueeze_missing_axes_errors() {
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        assert!(
            UnsqueezeKernel { axes: None }
                .execute(&[x.view()], &mut [out.view_mut()])
                .is_err()
        );
    }

    #[test]
    fn unsqueeze_axes_as_input_opset13() {
        // Opset-13 form: axes arrive as a second int64 input. [3] -> [1,3].
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let axes = Owned::i64(&[1], &[0]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        UnsqueezeKernel { axes: None }
            .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3.]);
    }

    #[test]
    fn unsqueeze_axes_input_multiple() {
        // [2] -> [1,2,1] via axes input [0,2] on an int64 tensor.
        let x = Owned::i64(&[2], &[5, 9]);
        let axes = Owned::i64(&[2], &[0, 2]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::Int64, &[1, 2, 1]);
        UnsqueezeKernel { axes: None }
            .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_i64(), vec![5, 9]);
    }

    #[test]
    fn unsqueeze_axes_input_rank_mismatch_errors() {
        // Output rank must equal input rank + number of axes.
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let axes = Owned::i64(&[2], &[0, 1]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        assert!(
            UnsqueezeKernel { axes: None }
                .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
                .is_err()
        );
    }
    #[test]
    fn unsqueeze_bf16_preserves_element_bits() {
        let x = Owned::bf16(&[2], &[1., -2.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[1, 2]);
        UnsqueezeKernel {
            axes: Some(vec![0]),
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_u16_bits(), x.to_u16_bits());
    }

    #[test]
    fn unsqueeze_validates_axes_duplicates_oob_host_and_uninit_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::mem::MaybeUninit;

        let k = UnsqueezeKernel { axes: None };
        assert!(k.can_run_in_place(0));
        let x = Owned::f32(&[0, 3], &[]);

        // Duplicate axes must fail even on an empty tensor.
        let dup_axes = Owned::i64(&[2], &[0, 0]);
        let mut out_empty = Owned::zeros_f32(&[1, 1, 0, 3]);
        assert!(
            k.execute(&[x.view(), dup_axes.view()], &mut [out_empty.view_mut()])
                .is_err()
        );
        assert!(
            k.view_outputs(&[x.view(), dup_axes.view()], &[vec![1, 1, 0, 3]], 1)
                .is_none()
        );

        // Wrong axis placement on empty tensor ([1, 0, 1, 3] vs expected [1, 1, 0, 3]) must fail.
        let axes01 = Owned::i64(&[2], &[0, 1]);
        let mut wrong_empty = Owned::zeros_f32(&[1, 0, 1, 3]);
        assert!(
            k.execute(&[x.view(), axes01.view()], &mut [wrong_empty.view_mut()])
                .is_err()
        );

        // Non-host axes input rejected cleanly.
        let gpu_axes = TensorView::new(
            DevicePtr(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            onnx_runtime_ir::DataType::Int64,
            &[1],
            &[1],
            DeviceId::cuda(0),
        );
        let x2 = Owned::f32(&[2], &[1.0, 2.0]);
        let mut uninit = [MaybeUninit::<f32>::uninit(); 2];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            onnx_runtime_ir::DataType::Float32,
            &[1, 2],
            &[2, 1],
            DeviceId::cpu(),
        );
        assert!(
            k.execute(&[x2.view(), gpu_axes], std::slice::from_mut(&mut ov))
                .is_err()
        );

        // Valid write into MaybeUninit<f32>.
        let ok_axes = Owned::i64(&[1], &[0]);
        k.execute(&[x2.view(), ok_axes.view()], std::slice::from_mut(&mut ov))
            .unwrap();
        assert_eq!(
            [unsafe { uninit[0].assume_init() }, unsafe {
                uninit[1].assume_init()
            }],
            [1.0, 2.0]
        );
    }
}
