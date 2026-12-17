//! Integer bitwise kernels with NumPy-style broadcasting.

use core::ops::{BitAnd, BitOr, BitXor, Not};
use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use super::add::{broadcast_apply, require_same_dtype};
use super::check_arity;
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    unsupported_dtype, validate_host_output, write_dense,
};

const MIN_PARALLEL_BITWISE_ELEMS: usize = if cfg!(miri) { 64 } else { 32 * 1024 };
const BITWISE_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_BITWISE_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_bitwise_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_BITWISE_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct BitwiseNotKernel;
pub struct BitwiseNotFactory;

impl KernelFactory for BitwiseNotFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(BitwiseNotKernel))
    }
}

#[derive(Clone, Copy)]
enum BitwiseOp {
    And,
    Or,
    Xor,
}

impl BitwiseOp {
    fn name(self) -> &'static str {
        match self {
            Self::And => "BitwiseAnd",
            Self::Or => "BitwiseOr",
            Self::Xor => "BitwiseXor",
        }
    }

    fn apply<T: BitAnd<Output = T> + BitOr<Output = T> + BitXor<Output = T>>(
        self,
        lhs: T,
        rhs: T,
    ) -> T {
        match self {
            Self::And => lhs & rhs,
            Self::Or => lhs | rhs,
            Self::Xor => lhs ^ rhs,
        }
    }
}

pub struct BitwiseKernel {
    op: BitwiseOp,
}

macro_rules! bitwise_factory {
    ($factory:ident, $op:ident) => {
        pub struct $factory;

        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(BitwiseKernel { op: BitwiseOp::$op }))
            }
        }
    };
}

bitwise_factory!(BitwiseAndFactory, And);
bitwise_factory!(BitwiseOrFactory, Or);
bitwise_factory!(BitwiseXorFactory, Xor);

macro_rules! dispatch_integer {
    ($dtype:expr, $op:expr, $T:ident => $body:expr) => {{
        match $dtype {
            DataType::Int8 => {
                type $T = i8;
                $body
            }
            DataType::Int16 => {
                type $T = i16;
                $body
            }
            DataType::Int32 => {
                type $T = i32;
                $body
            }
            DataType::Int64 => {
                type $T = i64;
                $body
            }
            DataType::Uint8 => {
                type $T = u8;
                $body
            }
            DataType::Uint16 => {
                type $T = u16;
                $body
            }
            DataType::Uint32 => {
                type $T = u32;
                $body
            }
            DataType::Uint64 => {
                type $T = u64;
                $body
            }
            other => Err(unsupported_dtype($op, other)),
        }
    }};
}

impl Kernel for BitwiseKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = self.op.name();
        check_arity(name, inputs, outputs, 2, 2, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "{name}: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output(name, &outputs[0])?;
        dispatch_integer!(inputs[0].dtype, name, T => {
            bitwise_typed::<T>(self.op, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn bitwise_typed<
    T: NumericElem
        + Copy
        + Send
        + Sync
        + Default
        + BitAnd<Output = T>
        + BitOr<Output = T>
        + BitXor<Output = T>,
>(
    op: BitwiseOp,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let name = op.name();
    require_same_dtype(name, &inputs[1], T::DTYPE)?;
    if outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(format!(
            "{name}: output dtype {:?} must match input dtype {:?}",
            outputs[0].dtype,
            T::DTYPE
        )));
    }
    let expected_shape = onnx_runtime_ir::broadcast_shapes(inputs[0].shape, inputs[1].shape)
        .map_err(|err| {
            EpError::KernelFailed(format!(
                "{name}: incompatible broadcast shapes {:?} and {:?}: {err}",
                inputs[0].shape, inputs[1].shape
            ))
        })?;
    if outputs[0].shape != expected_shape.as_slice() {
        return Err(EpError::KernelFailed(format!(
            "{name}: output shape {:?} does not match expected broadcast shape {expected_shape:?}",
            outputs[0].shape
        )));
    }
    let out_shape = outputs[0].shape.to_vec();
    if out_shape.contains(&0) {
        return Ok(());
    }
    let out_len = onnx_runtime_ir::checked_numel(&out_shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: output shape {out_shape:?} overflows element count"
        ))
    })?;

    let lhs_shape = inputs[0].shape;
    let rhs_shape = inputs[1].shape;
    let mut staged: Vec<T> = Vec::new();
    let direct;
    {
        let lhs_cow = to_dense_borrowed::<T>(name, &inputs[0])?;
        let rhs_cow = to_dense_borrowed::<T>(name, &inputs[1])?;
        let mut read_ranges = Vec::with_capacity(2);
        if let Cow::Borrowed(s) = &lhs_cow {
            read_ranges.push(slice_byte_range(s));
        }
        if let Cow::Borrowed(s) = &rhs_cow {
            read_ranges.push(slice_byte_range(s));
        }
        direct = output_direct_write_eligible_typed::<T>(&outputs[0], out_len, &read_ranges);

        let lhs: &[T] = &lhs_cow;
        let rhs: &[T] = &rhs_cow;

        let fill = |dst: &mut [MaybeUninit<T>]| -> Result<()> {
            if lhs_shape == out_shape.as_slice() && rhs_shape == out_shape.as_slice() {
                if out_len >= MIN_PARALLEL_BITWISE_ELEMS {
                    let min_elems = BITWISE_TASK_WORK_ELEMS.clamp(1, out_len);
                    if out_len / min_elems >= 2 {
                        let backend =
                            crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                                for (i, slot) in run.iter_mut().enumerate() {
                                    slot.write(op.apply(lhs[start + i], rhs[start + i]));
                                }
                            });
                        record_parallel_bitwise_dispatch(backend);
                        return Ok(());
                    }
                }
                for (i, slot) in dst.iter_mut().enumerate() {
                    slot.write(op.apply(lhs[i], rhs[i]));
                }
                return Ok(());
            }
            if lhs_shape == out_shape.as_slice() && rhs.len() == 1 {
                let s = rhs[0];
                for (i, slot) in dst.iter_mut().enumerate() {
                    slot.write(op.apply(lhs[i], s));
                }
                return Ok(());
            }
            if rhs_shape == out_shape.as_slice() && lhs.len() == 1 {
                let s = lhs[0];
                for (i, slot) in dst.iter_mut().enumerate() {
                    slot.write(op.apply(s, rhs[i]));
                }
                return Ok(());
            }

            for slot in dst.iter_mut() {
                slot.write(T::default());
            }
            // SAFETY: every slot in `dst` was just initialized.
            let dst_init =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<T>(), out_len) };
            broadcast_apply(lhs, lhs_shape, &out_shape, |i, value| dst_init[i] = value)?;
            broadcast_apply(rhs, rhs_shape, &out_shape, |i, value| {
                dst_init[i] = op.apply(dst_init[i], value)
            })?;
            Ok(())
        };

        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned,
            // contiguous host storage of `out_len` `T`s disjoint from reads.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<MaybeUninit<T>>(), out_len)
            };
            fill(dst)?;
        } else {
            staged.try_reserve_exact(out_len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "{name}: failed to allocate {out_len} output elements; reduce tensor shape"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..out_len])?;
            // SAFETY: `fill` initialized all `out_len` slots.
            unsafe { staged.set_len(out_len) };
        }
    }
    if direct {
        return Ok(());
    }
    write_dense::<T>(&mut outputs[0], &staged)
}

impl Kernel for BitwiseNotKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("BitwiseNot", inputs, outputs, 1, 1, 1)?;
        inputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "BitwiseNot: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        validate_host_output("BitwiseNot", &outputs[0])?;
        dispatch_integer!(inputs[0].dtype, "BitwiseNot", T => {
            bitwise_not_typed::<T>(inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }
}

fn bitwise_not_typed<T: NumericElem + Copy + Send + Sync + Not<Output = T>>(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    if outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(format!(
            "BitwiseNot: output dtype {:?} must match input dtype {:?}",
            outputs[0].dtype,
            T::DTYPE
        )));
    }
    if outputs[0].shape != inputs[0].shape {
        return Err(EpError::KernelFailed(format!(
            "BitwiseNot: output shape {:?} must match input shape {:?}",
            outputs[0].shape, inputs[0].shape
        )));
    }
    if inputs[0].shape.contains(&0) {
        return Ok(());
    }
    let len = onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "BitwiseNot: shape {:?} overflows element count",
            inputs[0].shape
        ))
    })?;

    // Exact same-origin in-place path: flip bits directly in place with zero copies.
    let in_start = (inputs[0].data.0 as usize).checked_add(inputs[0].byte_offset);
    let out_start = (outputs[0].data.0 as usize).checked_add(outputs[0].byte_offset);
    if inputs[0].is_contiguous()
        && outputs[0].is_contiguous()
        && in_start.is_some()
        && in_start == out_start
        && let Ok(layout) = std::alloc::Layout::array::<T>(len)
        && in_start.unwrap().is_multiple_of(align_of::<T>())
        && in_start.unwrap().checked_add(layout.size()).is_some()
    {
        // SAFETY: exact same-origin aligned contiguous host buffer of `len` initialized `T`s.
        let slice = unsafe { std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<T>(), len) };
        if len >= MIN_PARALLEL_BITWISE_ELEMS {
            let min_elems = BITWISE_TASK_WORK_ELEMS.clamp(1, len);
            if len / min_elems >= 2 {
                let backend = crate::task_runtime::chunk_runs_mut(slice, 1, min_elems, |_, run| {
                    for slot in run.iter_mut() {
                        *slot = !*slot;
                    }
                });
                record_parallel_bitwise_dispatch(backend);
                return Ok(());
            }
        }
        for slot in slice.iter_mut() {
            *slot = !*slot;
        }
        return Ok(());
    }

    let mut staged: Vec<T> = Vec::new();
    let direct;
    {
        let x_cow = to_dense_borrowed::<T>("BitwiseNot", &inputs[0])?;
        let src_range = match &x_cow {
            Cow::Borrowed(s) => Some(slice_byte_range(s)),
            Cow::Owned(_) => None,
        };
        direct = output_direct_write_eligible_typed::<T>(&outputs[0], len, src_range.as_slice());
        let x: &[T] = &x_cow;

        let fill = |dst: &mut [MaybeUninit<T>]| {
            if len >= MIN_PARALLEL_BITWISE_ELEMS {
                let min_elems = BITWISE_TASK_WORK_ELEMS.clamp(1, len);
                if len / min_elems >= 2 {
                    let backend =
                        crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                            for (i, slot) in run.iter_mut().enumerate() {
                                slot.write(!x[start + i]);
                            }
                        });
                    record_parallel_bitwise_dispatch(backend);
                    return;
                }
            }
            for (i, slot) in dst.iter_mut().enumerate() {
                slot.write(!x[i]);
            }
        };

        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned,
            // contiguous host storage of `len` `T`s disjoint from `x_cow`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<MaybeUninit<T>>(), len)
            };
            fill(dst);
        } else {
            staged.try_reserve_exact(len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "BitwiseNot: failed to allocate {len} output elements; reduce tensor shape"
                ))
            })?;
            fill(&mut staged.spare_capacity_mut()[..len]);
            // SAFETY: `fill` initialized all `len` slots.
            unsafe { staged.set_len(len) };
        }
    }
    if direct {
        return Ok(());
    }
    write_dense::<T>(&mut outputs[0], &staged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::compute_contiguous_strides;

    const INTEGER_DTYPES: [DataType; 8] = [
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::Int64,
        DataType::Uint8,
        DataType::Uint16,
        DataType::Uint32,
        DataType::Uint64,
    ];

    fn bytes(dtype: DataType, shape: &[usize], byte: u8) -> Owned {
        Owned {
            bytes: vec![byte; shape.iter().product::<usize>() * dtype.byte_size()],
            shape: shape.to_vec(),
            strides: compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides"),
            dtype,
        }
    }

    fn patterned_bytes(dtype: DataType, shape: &[usize], patterns: &[u8]) -> Owned {
        assert_eq!(patterns.len(), shape.iter().product::<usize>());
        let mut values = Vec::with_capacity(patterns.len() * dtype.byte_size());
        for &pattern in patterns {
            values.extend(std::iter::repeat_n(pattern, dtype.byte_size()));
        }
        Owned {
            bytes: values,
            shape: shape.to_vec(),
            strides: compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides"),
            dtype,
        }
    }

    #[test]
    fn binary_ops_broadcast_non_uniform_values_for_every_integer_dtype() {
        let cases = [
            (
                BitwiseOp::And,
                &[
                    0x00, 0x30, 0xa0, 0x80, 0x0c, 0x30, 0x28, 0x00, 0x05, 0x11, 0x00, 0x01,
                ][..],
            ),
            (
                BitwiseOp::Or,
                &[
                    0xff, 0xf3, 0xfa, 0xf1, 0x3f, 0x3f, 0xbe, 0xbd, 0x5f, 0x77, 0xff, 0xd5,
                ][..],
            ),
            (
                BitwiseOp::Xor,
                &[
                    0xff, 0xc3, 0x5a, 0x71, 0x33, 0x0f, 0x96, 0xbd, 0x5a, 0x66, 0xff, 0xd4,
                ][..],
            ),
        ];
        for dtype in INTEGER_DTYPES {
            for (op, expected) in cases {
                let lhs = patterned_bytes(dtype, &[3, 1], &[0xf0, 0x3c, 0x55]);
                let rhs = patterned_bytes(dtype, &[1, 4], &[0x0f, 0x33, 0xaa, 0x81]);
                let mut out = bytes(dtype, &[3, 4], 0);
                BitwiseKernel { op }
                    .execute(&[lhs.view(), rhs.view()], &mut [out.view_mut()])
                    .unwrap();
                assert_eq!(
                    out.bytes,
                    patterned_bytes(dtype, &[3, 4], expected).bytes,
                    "{dtype:?}"
                );
            }
        }
    }

    #[test]
    fn bitwise_ops_broadcast_rank_four_and_rank_three() {
        let lhs = bytes(DataType::Uint64, &[2, 1, 1, 3], 0xf0);
        let rhs = bytes(DataType::Uint64, &[1, 4, 3], 0x0f);
        let mut out = bytes(DataType::Uint64, &[2, 1, 4, 3], 0);
        BitwiseKernel { op: BitwiseOp::Xor }
            .execute(&[lhs.view(), rhs.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.bytes, vec![0xff; out.bytes.len()]);
    }

    #[test]
    fn bitwise_not_supports_every_integer_dtype() {
        for dtype in INTEGER_DTYPES {
            let input = bytes(dtype, &[3], 0);
            let mut out = bytes(dtype, &[3], 0);
            BitwiseNotKernel
                .execute(&[input.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(out.bytes, vec![0xff; out.bytes.len()], "{dtype:?}");
        }
    }

    #[test]
    fn bitwise_rejects_float_inputs() {
        let lhs = Owned::f32(&[2], &[1., 2.]);
        let rhs = Owned::f32(&[2], &[3., 4.]);
        let mut out = Owned::zeros_f32(&[2]);
        assert!(
            BitwiseKernel { op: BitwiseOp::And }
                .execute(&[lhs.view(), rhs.view()], &mut [out.view_mut()])
                .is_err()
        );
        assert!(
            BitwiseNotKernel
                .execute(&[lhs.view()], &mut [out.view_mut()])
                .is_err()
        );
    }

    #[test]
    fn bitwise_rejects_mixed_and_mismatched_output_dtypes() {
        let lhs = bytes(DataType::Uint8, &[2], 0xf0);
        let rhs = bytes(DataType::Int8, &[2], 0x0f);
        let mut uint_out = bytes(DataType::Uint8, &[2], 0);
        assert!(
            BitwiseKernel { op: BitwiseOp::Or }
                .execute(&[lhs.view(), rhs.view()], &mut [uint_out.view_mut()])
                .is_err()
        );

        let rhs = bytes(DataType::Uint8, &[2], 0x0f);
        let mut int_out = bytes(DataType::Int8, &[2], 0);
        assert!(
            BitwiseKernel { op: BitwiseOp::Or }
                .execute(&[lhs.view(), rhs.view()], &mut [int_out.view_mut()])
                .is_err()
        );
    }

    #[test]
    fn bitwise_parallel_inplace_uninit_and_aliased_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Bitwise Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        let n = if cfg!(miri) { 96usize } else { 65_536usize };
        let a_vals: Vec<u32> = (0..n)
            .map(|i| (i as u32).wrapping_mul(0x9e37_79b9))
            .collect();
        let b_vals: Vec<u32> = (0..n)
            .map(|i| (i as u32).wrapping_mul(0x85eb_ca6b))
            .collect();
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let a = Owned {
            bytes: a_bytes,
            shape: vec![n],
            strides: vec![1],
            dtype: DataType::Uint32,
        };
        let b = Owned {
            bytes: b_bytes,
            shape: vec![n],
            strides: vec![1],
            dtype: DataType::Uint32,
        };

        // 1. Parallel binary BitwiseXor into uninitialized MaybeUninit<u32>.
        let shape = [n];
        let mut uninit: Vec<MaybeUninit<u32>> = vec![MaybeUninit::uninit(); n];
        let mut out_mut = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Uint32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_BITWISE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        BitwiseKernel { op: BitwiseOp::Xor }
            .execute(&[a.view(), b.view()], std::slice::from_mut(&mut out_mut))
            .unwrap();
        let after = PARALLEL_BITWISE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "BitwiseXor expected Backend::Native parallel dispatch"
            );
        }
        for i in 0..n {
            assert_eq!(unsafe { uninit[i].assume_init() }, a_vals[i] ^ b_vals[i]);
        }

        // 2. Parallel exact-in-place BitwiseNot.
        let mut inplace = a_vals.clone();
        let base = inplace.as_mut_ptr();
        let iv = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Uint32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Uint32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_BITWISE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        BitwiseNotKernel
            .execute(&[iv], std::slice::from_mut(&mut ov))
            .unwrap();
        let after = PARALLEL_BITWISE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "BitwiseNot in-place expected Backend::Native parallel dispatch"
            );
        }
        for i in 0..n {
            assert_eq!(inplace[i], !a_vals[i]);
        }
    }

    #[test]
    fn bitwise_validates_broadcast_shape_before_empty_return_or_write() {
        let k = BitwiseKernel { op: BitwiseOp::Xor };
        // Incompatible inputs with empty output must still error.
        let a = Owned {
            bytes: [1u32, 2].into_iter().flat_map(u32::to_le_bytes).collect(),
            shape: vec![2],
            strides: vec![1],
            dtype: DataType::Uint32,
        };
        let b = Owned {
            bytes: [1u32, 2, 3]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            shape: vec![3],
            strides: vec![1],
            dtype: DataType::Uint32,
        };
        let mut empty_out = Owned {
            bytes: Vec::new(),
            shape: vec![0],
            strides: vec![1],
            dtype: DataType::Uint32,
        };
        assert!(
            k.execute(&[a.view(), b.view()], &mut [empty_out.view_mut()])
                .is_err()
        );

        // Scalar shortcut must not accept wrong output rank ([4] vs expected [1, 4]).
        let x = Owned {
            bytes: [1u32, 2, 3, 4]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            shape: vec![4],
            strides: vec![1],
            dtype: DataType::Uint32,
        };
        let s = Owned {
            bytes: 1u32.to_le_bytes().to_vec(),
            shape: vec![1, 1],
            strides: vec![1, 1],
            dtype: DataType::Uint32,
        };
        let sentinel: Vec<u8> = [99u32; 4].into_iter().flat_map(u32::to_le_bytes).collect();
        let mut wrong_rank_out = Owned {
            bytes: sentinel.clone(),
            shape: vec![4],
            strides: vec![1],
            dtype: DataType::Uint32,
        };
        assert!(
            k.execute(&[x.view(), s.view()], &mut [wrong_rank_out.view_mut()])
                .is_err()
        );
        assert_eq!(wrong_rank_out.bytes, sentinel);

        // Broadcast shape mismatch must not mutate caller output buffer.
        let lhs = Owned {
            bytes: [10u32, 20].into_iter().flat_map(u32::to_le_bytes).collect(),
            shape: vec![2, 1],
            strides: vec![1, 1],
            dtype: DataType::Uint32,
        };
        let rhs = Owned {
            bytes: [1u32, 2, 3]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            shape: vec![1, 3],
            strides: vec![3, 1],
            dtype: DataType::Uint32,
        };
        let mut bad_out = Owned {
            bytes: sentinel.clone(),
            shape: vec![2, 2],
            strides: vec![2, 1],
            dtype: DataType::Uint32,
        };
        assert!(
            k.execute(&[lhs.view(), rhs.view()], &mut [bad_out.view_mut()])
                .is_err()
        );
        assert_eq!(bad_out.bytes, sentinel);
    }
}
