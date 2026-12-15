//! `Where(cond, x, y)`: elementwise select with numpy-style broadcasting
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! `cond` is a `Bool` tensor; `x` and `y` share the output dtype. The three
//! operands broadcast together to the output shape. Selection copies raw
//! element bytes (`x` where `cond` is true, else `y`), so the kernel is
//! **dtype-agnostic** across every fixed-width `x`/`y` dtype.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, compute_contiguous_strides};

use super::{check_arity, elem_size, to_dense_bytes, write_dense_bytes};
use crate::strided::next_index;

/// Stateless `Where` kernel (broadcasting select, dtype-agnostic on x/y).
pub struct WhereKernel;

/// Factory for [`WhereKernel`] (no attributes).
pub struct WhereFactory;

impl KernelFactory for WhereFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(WhereKernel))
    }
}

/// Effective per-output-axis element strides of `src_shape` right-aligned to
/// `out_shape` (0 where the axis is broadcast). Errors on an incompatible axis.
fn effective_strides(src_shape: &[usize], out_shape: &[usize]) -> Result<Vec<i64>> {
    let out_rank = out_shape.len();
    if src_shape.len() > out_rank {
        return Err(EpError::KernelFailed(format!(
            "Where: operand shape {src_shape:?} has higher rank than output shape {out_shape:?}. \
             WHY: broadcasting cannot drop leading operand axes. HOW: provide an output shape with \
             rank at least {}.",
            src_shape.len()
        )));
    }
    let src_strides = compute_contiguous_strides(src_shape)?;
    let mut eff = vec![0i64; out_rank];
    for (axis, e) in eff.iter_mut().enumerate() {
        let src_axis = axis as isize - (out_rank as isize - src_shape.len() as isize);
        if src_axis < 0 {
            continue;
        }
        let src_axis = src_axis as usize;
        let src_dim = src_shape[src_axis];
        if src_dim == out_shape[axis] {
            *e = src_strides[src_axis];
        } else if src_dim == 1 {
            *e = 0;
        } else {
            return Err(EpError::KernelFailed(format!(
                "Where: operand shape {src_shape:?} is not broadcast-compatible with output \
                 shape {out_shape:?}. WHY: axis {axis} has extent {src_dim}, expected 1 or {}. \
                 HOW: reshape the operand to broadcast against the output.",
                out_shape[axis]
            )));
        }
    }
    Ok(eff)
}

impl Kernel for WhereKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Where", inputs, outputs, 3, 3, 1)?;
        let (cond, x, y) = (&inputs[0], &inputs[1], &inputs[2]);
        for (slot, view) in [cond, x, y].into_iter().enumerate() {
            if !view.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "Where: input {slot} is on non-host-accessible device {:?}; transfer to host before running CPU Where",
                    view.device
                )));
            }
            view.validate()?;
        }
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Where: output 0 is on non-host-accessible device {:?}; transfer to host before running CPU Where",
                outputs[0].device
            )));
        }
        outputs[0].validate()?;
        if cond.dtype != DataType::Bool {
            return Err(EpError::KernelFailed(format!(
                "Where: condition must be Bool, got {:?}. WHY: `Where` selects on a boolean \
                 mask. HOW: pass a Bool condition tensor.",
                cond.dtype
            )));
        }
        let dtype = outputs[0].dtype;
        if x.dtype != dtype || y.dtype != dtype {
            return Err(EpError::KernelFailed(format!(
                "Where: branch dtypes {:?}/{:?} must match output dtype {:?}. WHY: both branches \
                 feed one typed output. HOW: cast x and y to the output dtype.",
                x.dtype, y.dtype, dtype
            )));
        }
        let esize = elem_size(dtype)?;

        let out_shape = outputs[0].shape.to_vec();
        let out_rank = out_shape.len();
        let cond_eff = effective_strides(cond.shape, &out_shape)?;
        let x_eff = effective_strides(x.shape, &out_shape)?;
        let y_eff = effective_strides(y.shape, &out_shape)?;

        // Zero-aware empty exit before byte-stride multiplication.
        if out_shape.contains(&0) {
            return Ok(());
        }

        let n = out_shape.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d).ok_or_else(|| {
                EpError::KernelFailed("Where: output element count overflowed".into())
            })
        })?;
        let out_bytes = n
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Where: output byte count overflowed".into()))?;

        let dst_is_contiguous = outputs[0].is_contiguous();
        let dst_range = dst_is_contiguous
            .then(|| {
                let start = outputs[0].data_ptr_mut::<u8>() as usize;
                start.checked_add(out_bytes).map(|end| (start, end))
            })
            .flatten();

        // Borrow each contiguous input directly when proved disjoint from a
        // contiguous destination; snapshot only if strided or overlapping.
        let borrow_or_copy =
            |view: &TensorView<'_>, elem_bytes: usize| -> Result<std::borrow::Cow<'_, [u8]>> {
                let elems = view.shape.iter().try_fold(1usize, |acc, &d| {
                    acc.checked_mul(d).ok_or_else(|| {
                        EpError::KernelFailed("Where: input element count overflowed".into())
                    })
                })?;
                let bytes = elems.checked_mul(elem_bytes).ok_or_else(|| {
                    EpError::KernelFailed("Where: input byte count overflowed".into())
                })?;
                let disjoint = view.is_contiguous()
                    && dst_range.is_some_and(|(dst_start, dst_end)| {
                        let src_start = view.data_ptr::<u8>() as usize;
                        src_start
                            .checked_add(bytes)
                            .is_some_and(|src_end| src_end <= dst_start || dst_end <= src_start)
                    });
                if disjoint {
                    // SAFETY: validated host-accessible contiguous memory covering
                    // `bytes` and proved disjoint from `outputs[0]`.
                    Ok(std::borrow::Cow::Borrowed(unsafe {
                        std::slice::from_raw_parts(view.data_ptr::<u8>(), bytes)
                    }))
                } else {
                    Ok(std::borrow::Cow::Owned(to_dense_bytes(view)?))
                }
            };

        let cond_bytes = borrow_or_copy(cond, 1)?;
        let x_bytes = borrow_or_copy(x, esize)?;
        let y_bytes = borrow_or_copy(y, esize)?;

        // Write via raw pointer so uninitialized `HostAllocator` outputs never
        // require constructing `&mut [u8]`.
        let fill_raw = |dst_ptr: *mut u8| {
            let c_ptr = cond_bytes.as_ptr();
            let x_ptr = x_bytes.as_ptr();
            let y_ptr = y_bytes.as_ptr();

            // Fast flat path when all three operands match `out_shape` (zero
            // odometer arithmetic).
            if cond.shape == out_shape.as_slice()
                && x.shape == out_shape.as_slice()
                && y.shape == out_shape.as_slice()
            {
                for i in 0..n {
                    let off = i * esize;
                    // SAFETY: `i < n`, `off + esize <= out_bytes`, and all
                    // borrowed inputs are proved disjoint from `dst_ptr`.
                    unsafe {
                        let src = if *c_ptr.add(i) != 0 {
                            x_ptr.add(off)
                        } else {
                            y_ptr.add(off)
                        };
                        std::ptr::copy_nonoverlapping(src, dst_ptr.add(off), esize);
                    }
                }
                return;
            }

            if out_rank == 0 {
                // SAFETY: scalar (1-element) validated non-empty tensors.
                unsafe {
                    let src = if *c_ptr != 0 { x_ptr } else { y_ptr };
                    std::ptr::copy_nonoverlapping(src, dst_ptr, esize);
                }
                return;
            }

            // Inner-row loop over the last axis avoids per-element odometer
            // multiplies (covers LLM causal-mask `Where(mask, scores, -inf)`).
            let outer_dims = out_rank - 1;
            let outer_shape = &out_shape[..outer_dims];
            let inner_len = out_shape[outer_dims];
            let c_step = cond_eff[outer_dims] as usize;
            let x_step = x_eff[outer_dims] as usize * esize;
            let y_step = y_eff[outer_dims] as usize * esize;
            let mut idx = vec![0usize; outer_dims];
            let mut w = 0usize;
            loop {
                let (mut c_base, mut x_base, mut y_base) = (0usize, 0usize, 0usize);
                for d in 0..outer_dims {
                    let i = idx[d];
                    c_base += cond_eff[d] as usize * i;
                    x_base += x_eff[d] as usize * i;
                    y_base += y_eff[d] as usize * i;
                }
                let mut c_off = c_base;
                let mut x_off = x_base * esize;
                let mut y_off = y_base * esize;
                for _ in 0..inner_len {
                    // SAFETY: checked broadcast strides and non-empty shapes
                    // keep every offset in bounds; inputs are disjoint from `dst_ptr`.
                    unsafe {
                        let src = if *c_ptr.add(c_off) != 0 {
                            x_ptr.add(x_off)
                        } else {
                            y_ptr.add(y_off)
                        };
                        std::ptr::copy_nonoverlapping(src, dst_ptr.add(w), esize);
                    }
                    c_off += c_step;
                    x_off += x_step;
                    y_off += y_step;
                    w += esize;
                }
                if outer_dims == 0 || !next_index(outer_shape, &mut idx) {
                    break;
                }
            }
        };

        if dst_is_contiguous {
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

    fn run(cond: &Owned, x: &Owned, y: &Owned, out: &mut Owned) {
        WhereKernel
            .execute(&[cond.view(), x.view(), y.view()], &mut [out.view_mut()])
            .unwrap();
    }

    #[test]
    fn where_same_shape() {
        let c = Owned::bool_(&[4], &[true, false, true, false]);
        let x = Owned::f32(&[4], &[1., 2., 3., 4.]);
        let y = Owned::f32(&[4], &[10., 20., 30., 40.]);
        let mut out = Owned::zeros_f32(&[4]);
        run(&c, &x, &y, &mut out);
        assert_eq!(out.to_f32(), vec![1., 20., 3., 40.]);
    }

    #[test]
    fn where_broadcasts_condition() {
        // cond [2,1], x [2,2], y scalar -> [2,2]
        let c = Owned::bool_(&[2, 1], &[true, false]);
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let y = Owned::f32(&[], &[0.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(&c, &x, &y, &mut out);
        // row0 cond true -> x, row1 cond false -> y(0)
        assert_eq!(out.to_f32(), vec![1., 2., 0., 0.]);
    }

    #[test]
    fn where_int64_dtype_agnostic() {
        let c = Owned::bool_(&[3], &[false, true, false]);
        let x = Owned::i64(&[3], &[1, 2, 3]);
        let y = Owned::i64(&[3], &[7, 8, 9]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        run(&c, &x, &y, &mut out);
        assert_eq!(out.to_i64(), vec![7, 2, 9]);
    }

    #[test]
    fn where_broadcasts_branches() {
        // cond [2,2], x [1,2], y [2,1] -> [2,2]
        let c = Owned::bool_(&[2, 2], &[true, false, false, true]);
        let x = Owned::f32(&[1, 2], &[1., 2.]);
        let y = Owned::f32(&[2, 1], &[10., 20.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(&c, &x, &y, &mut out);
        // (0,0) cond T -> x[0,0]=1; (0,1) F -> y[0,0]=10;
        // (1,0) F -> y[1,0]=20; (1,1) T -> x[0,1]=2
        assert_eq!(out.to_f32(), vec![1., 10., 20., 2.]);
    }
    #[test]
    fn where_bf16_preserves_selected_bits() {
        let c = Owned::bool_(&[3], &[true, false, true]);
        let x = Owned::bf16(&[3], &[1., -2., 3.]);
        let y = Owned::bf16(&[3], &[4., 5., -6.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[3]);
        run(&c, &x, &y, &mut out);
        assert_eq!(
            out.to_u16_bits(),
            vec![x.to_u16_bits()[0], y.to_u16_bits()[1], x.to_u16_bits()[2]]
        );
    }

    #[test]
    fn where_causal_mask_broadcast_and_empty_large_leading_shape() {
        // LLM causal-mask pattern: cond [1, 1, 2, 2], x [2, 1, 2, 2], y [1] (-inf)
        let cond = Owned::bool_(&[1, 1, 2, 2], &[true, false, true, true]);
        let x = Owned::f32(&[2, 1, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let y = Owned::f32(&[1], &[-999.0]);
        let mut out = Owned::zeros_f32(&[2, 1, 2, 2]);
        run(&cond, &x, &y, &mut out);
        assert_eq!(out.to_f32(), vec![1., -999.0, 3., 4., 5., -999.0, 7., 8.]);

        // Valid empty tensor with large non-zero leading dims must succeed.
        let large = 1usize << (usize::BITS / 2);
        let empty_shape = [large, large, 0];
        let c_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<u8>().cast()),
            DataType::Bool,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let x_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let y_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let out_empty = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(std::ptr::dangling_mut::<f32>().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        WhereKernel
            .execute(&[c_empty, x_empty, y_empty], &mut [out_empty])
            .unwrap();

        // Higher-rank operand than output (`[0, 2] -> [2]`) must fail closed.
        let c_hi = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<u8>().cast()),
            DataType::Bool,
            &[0, 2],
            &[2, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let x2 = Owned::f32(&[2], &[1., 2.]);
        let y2 = Owned::f32(&[2], &[3., 4.]);
        let mut o2 = Owned::zeros_f32(&[2]);
        assert!(
            WhereKernel
                .execute(&[c_hi, x2.view(), y2.view()], &mut [o2.view_mut()])
                .is_err()
        );
    }
}
