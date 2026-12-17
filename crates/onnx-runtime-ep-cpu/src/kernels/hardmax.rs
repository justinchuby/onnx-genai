//! `Hardmax`: one-hot selection of the first maximum along an axis.

use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::check_arity;
use crate::dtype::{
    FloatElem, NumericElem, output_direct_write_eligible_typed, slice_byte_range,
    to_dense_borrowed, unsupported_dtype, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_HARDMAX_ELEMENTS: usize = 16 * 1024;
#[cfg(not(miri))]
const HARDMAX_TILE_BYTES: usize = 32 * 1024;
const COL_TILE: usize = 128;

pub struct HardmaxKernel {
    axis: i64,
}

pub struct HardmaxFactory;

impl KernelFactory for HardmaxFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(HardmaxKernel {
            axis: node
                .attr("axis")
                .and_then(|attr| attr.as_int())
                .unwrap_or(-1),
        }))
    }
}

impl Kernel for HardmaxKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Hardmax", inputs, outputs, 1, 1, 1)?;
        match inputs[0].dtype {
            DataType::Float16 => hardmax_typed::<half::f16>(self.axis, inputs, outputs),
            DataType::Float32 => hardmax_typed::<f32>(self.axis, inputs, outputs),
            DataType::Float64 => hardmax_typed::<f64>(self.axis, inputs, outputs),
            DataType::BFloat16 => hardmax_typed::<half::bf16>(self.axis, inputs, outputs),
            other => Err(unsupported_dtype("Hardmax", other)),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn fill_hardmax_slab<T: FloatElem + PartialOrd>(
    src: &[T],
    dst: &mut [MaybeUninit<T>],
    width: usize,
    inner: usize,
) {
    debug_assert_eq!(src.len(), width * inner);
    debug_assert_eq!(dst.len(), width * inner);
    let zero = T::from_f32(0.0);
    let one = T::from_f32(1.0);
    if inner == 1 {
        let mut best = 0usize;
        let mut best_val = src[0];
        for (idx, &val) in src.iter().enumerate().skip(1) {
            if val > best_val {
                best_val = val;
                best = idx;
            }
        }
        for slot in dst.iter_mut() {
            slot.write(zero);
        }
        dst[best].write(one);
        return;
    }

    let mut best_vals = [zero; COL_TILE];
    let mut best_idxs = [0usize; COL_TILE];
    let mut col = 0;
    while col < inner {
        let w = (inner - col).min(COL_TILE);
        let vals = &mut best_vals[..w];
        let idxs = &mut best_idxs[..w];
        vals.copy_from_slice(&src[col..col + w]);
        idxs.fill(0);
        for axis_idx in 1..width {
            let row = &src[axis_idx * inner + col..axis_idx * inner + col + w];
            for j in 0..w {
                if row[j] > vals[j] {
                    vals[j] = row[j];
                    idxs[j] = axis_idx;
                }
            }
        }
        for axis_idx in 0..width {
            let out_row = &mut dst[axis_idx * inner + col..axis_idx * inner + col + w];
            for slot in out_row.iter_mut() {
                slot.write(zero);
            }
        }
        for (j, &best) in idxs.iter().enumerate() {
            dst[best * inner + col + j].write(one);
        }
        col += w;
    }
}

fn fill_hardmax_uninit<T: FloatElem + PartialOrd + Send + Sync>(
    src: &[T],
    dst: &mut [MaybeUninit<T>],
    outer: usize,
    width: usize,
    inner: usize,
) {
    let slab_len = width * inner;
    debug_assert_eq!(src.len(), outer * slab_len);
    debug_assert_eq!(dst.len(), outer * slab_len);
    #[cfg(not(miri))]
    if outer >= 2
        && src.len() >= MIN_PARALLEL_HARDMAX_ELEMENTS
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        let slab_bytes = slab_len.saturating_mul(size_of::<T>()).max(1);
        let min_slabs = (HARDMAX_TILE_BYTES / slab_bytes).clamp(1, outer);
        if outer / min_slabs >= 2 {
            crate::task_runtime::chunk_runs_mut(dst, slab_len, min_slabs, |first, run| {
                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                for (offset, out_slab) in run.chunks_exact_mut(slab_len).enumerate() {
                    let base = (first + offset) * slab_len;
                    fill_hardmax_slab(&src[base..base + slab_len], out_slab, width, inner);
                }
            });
            return;
        }
    }
    for (o, out_slab) in dst.chunks_exact_mut(slab_len).enumerate() {
        let base = o * slab_len;
        fill_hardmax_slab(&src[base..base + slab_len], out_slab, width, inner);
    }
}

fn hardmax_typed<T: FloatElem + NumericElem + PartialOrd + Send + Sync>(
    raw_axis: i64,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let dtype = <T as NumericElem>::DTYPE;
    if outputs[0].dtype != dtype {
        return Err(EpError::KernelFailed(format!(
            "Hardmax: output dtype {:?} must match input dtype {dtype:?}",
            outputs[0].dtype
        )));
    }
    let shape = inputs[0].shape;
    if outputs[0].shape != shape {
        return Err(EpError::KernelFailed(format!(
            "Hardmax: output shape {:?} must match input shape {shape:?}",
            outputs[0].shape
        )));
    }
    let rank = shape.len();
    if rank == 0 {
        return Err(EpError::KernelFailed(
            "Hardmax: input must have rank >= 1".into(),
        ));
    }
    let axis = if raw_axis < 0 {
        raw_axis.checked_add(rank as i64)
    } else {
        Some(raw_axis)
    }
    .and_then(|v| usize::try_from(v).ok())
    .filter(|&v| v < rank)
    .ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Hardmax: axis {raw_axis} out of range for rank {rank}"
        ))
    })?;
    let width = shape[axis];
    if width == 0 {
        return Err(EpError::KernelFailed(
            "Hardmax: selected axis must be non-empty".into(),
        ));
    }
    let total = onnx_runtime_ir::checked_numel(shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Hardmax: input shape {shape:?} overflows element count; reduce tensor dimensions"
        ))
    })?;
    let outer = onnx_runtime_ir::checked_numel(&shape[..axis]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Hardmax: outer shape {:?} overflows element count; reduce tensor dimensions",
            &shape[..axis]
        ))
    })?;
    let inner = onnx_runtime_ir::checked_numel(&shape[axis + 1..]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "Hardmax: inner shape {:?} overflows element count; reduce tensor dimensions",
            &shape[axis + 1..]
        ))
    })?;

    validate_host_output("Hardmax", &outputs[0])?;
    let values = to_dense_borrowed::<T>("Hardmax", &inputs[0])?;
    if total == 0 {
        return Ok(());
    }
    if output_direct_write_eligible_typed::<T>(&outputs[0], total, &[slice_byte_range(&values)]) {
        // SAFETY: `output_direct_write_eligible_typed::<T>` verified a contiguous,
        // aligned, host-accessible `T` buffer of `total` elements disjoint from
        // `values`, and `fill_hardmax_uninit` writes every slot.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<MaybeUninit<T>>(), total)
        };
        fill_hardmax_uninit(&values, dst, outer, width, inner);
        return Ok(());
    }
    let mut staged = Vec::<T>::with_capacity(total);
    fill_hardmax_uninit(
        &values,
        &mut staged.spare_capacity_mut()[..total],
        outer,
        width,
        inner,
    );
    // SAFETY: `fill_hardmax_uninit` initialized every slot in `0..total`.
    unsafe { staged.set_len(total) };
    drop(values);
    write_dense::<T>(&mut outputs[0], &staged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn hardmax_default_axis_selects_first_tied_maximum() {
        let input = Owned::f32(&[2, 4], &[1., 5., 5., 2., 7., 7., 6., 7.]);
        let mut output = Owned::zeros_f32(&[2, 4]);
        HardmaxKernel { axis: -1 }
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f32(), vec![0., 1., 0., 0., 1., 0., 0., 0.]);
    }

    #[test]
    fn hardmax_supports_negative_interior_axis() {
        let input = Owned::f32(
            &[2, 3, 2],
            &[1., 4., 3., 2., 3., 5., 6., 1., 6., 2., 1., 3.],
        );
        let mut output = Owned::zeros_f32(&[2, 3, 2]);
        HardmaxKernel { axis: -2 }
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(
            output.to_f32(),
            vec![0., 0., 1., 0., 0., 1., 1., 0., 0., 0., 0., 1.]
        );
    }

    #[test]
    fn hardmax_supports_float64() {
        let input = Owned::f64(&[2, 3], &[1., 3., 2., 4., 2., 4.]);
        let mut output = Owned::zeros(DataType::Float64, &[2, 3]);
        HardmaxKernel { axis: 1 }
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f64(), vec![0., 1., 0., 1., 0., 0.]);
    }

    #[test]
    fn hardmax_supports_float16() {
        let input = Owned::f16(&[2, 3], &[1., 3., 3., 4., 2., 4.]);
        let mut output = Owned::zeros(DataType::Float16, &[2, 3]);
        HardmaxKernel { axis: 1 }
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_f16_as_f32(), vec![0., 1., 0., 1., 0., 0.]);
    }

    #[test]
    fn hardmax_supports_bfloat16() {
        let input = Owned::bf16(&[2, 3], &[1., 3., 3., 4., 2., 4.]);
        let mut output = Owned::zeros(DataType::BFloat16, &[2, 3]);
        HardmaxKernel { axis: 1 }
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_bf16_as_f32(), vec![0., 1., 0., 1., 0., 0.]);
    }

    #[test]
    fn hardmax_rejects_out_of_range_axis() {
        let input = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut output = Owned::zeros_f32(&[2, 3]);
        for bad_axis in [2, -3, i64::MIN, i64::MAX] {
            let err = HardmaxKernel { axis: bad_axis }
                .execute(&[input.view()], &mut [output.view_mut()])
                .unwrap_err();
            assert!(err.to_string().contains("out of range"), "{err}");
        }
        let mut bad_out = Owned::zeros_f32(&[3, 2]);
        let shape_err = HardmaxKernel { axis: 1 }
            .execute(&[input.view()], &mut [bad_out.view_mut()])
            .unwrap_err();
        assert!(
            shape_err.to_string().contains("output shape"),
            "{shape_err}"
        );
    }

    #[test]
    fn hardmax_handles_empty_uninit_inplace_tiled_and_parallel_paths() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        // 1. Valid empty non-reduced axes succeed cleanly.
        let empty = Owned::f32(&[0, 3], &[]);
        let mut empty_out = Owned::zeros_f32(&[0, 3]);
        HardmaxKernel { axis: 1 }
            .execute(&[empty.view()], &mut [empty_out.view_mut()])
            .unwrap();
        assert!(empty_out.to_f32().is_empty());

        // 2. Direct write into uninitialized Float32/Float64 output (Miri-sound).
        let src = [1.0f32, 4.0, 4.0, -2.0, -1.0, -1.0];
        let mut uninit = [MaybeUninit::<f32>::uninit(); 6];
        let iv = TensorView::new(
            DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        HardmaxKernel { axis: -1 }
            .execute(&[iv], &mut [ov])
            .unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got, vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);

        // 3. Exact in-place aliased buffer must not corrupt source reads.
        // Derive both pointers from one mutable raw pointer (matching DeviceIoBinding)
        // so Stacked Borrows keeps the shared read tag live alongside the write pointer.
        let mut buf = [2.0f32, 5.0, 3.0, 7.0, 7.0, 1.0];
        let base_ptr = buf.as_mut_ptr();
        let aliased_in = TensorView::new(
            DevicePtr(base_ptr.cast_const().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let aliased_out = TensorMut::new(
            DevicePtrMut(base_ptr.cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        HardmaxKernel { axis: 1 }
            .execute(&[aliased_in], &mut [aliased_out])
            .unwrap();
        assert_eq!(buf, [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]);

        // 4. Tiled inner > COL_TILE and parallel outer path (> 16K elements).
        let (outer, width, inner) = (32usize, 4, 140);
        let data: Vec<f32> = (0..outer * width * inner)
            .map(|idx| {
                let o = idx / (width * inner);
                let rem = idx % (width * inner);
                let a = rem / inner;
                let i = rem % inner;
                let peak = (o + i) % width;
                if a == peak { 10.0 } else { (a as f32) * 0.5 }
            })
            .collect();
        let x = Owned::f32(&[outer, width, inner], &data);
        let mut y = Owned::zeros_f32(&[outer, width, inner]);
        HardmaxKernel { axis: 1 }
            .execute(&[x.view()], &mut [y.view_mut()])
            .unwrap();
        let out = y.to_f32();
        for o in 0..outer {
            for i in 0..inner {
                let peak = (o + i) % width;
                for a in 0..width {
                    let expected = if a == peak { 1.0 } else { 0.0 };
                    assert_eq!(out[(o * width + a) * inner + i], expected);
                }
            }
        }
    }
}
