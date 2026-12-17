//! Native integer `BitShift` with NumPy-style broadcasting.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::bitshift::{native_supports_dtype, unsupported_dtype_reason};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node, Shape};

use super::add::{broadcast_apply, require_same_dtype};
use super::check_arity;
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    unsupported_dtype, validate_host_output, write_dense,
};

const MIN_PARALLEL_BITSHIFT_ELEMS: usize = if cfg!(miri) { 64 } else { 32 * 1024 };
const BITSHIFT_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_BITSHIFT_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_bitshift_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_BITSHIFT_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

#[derive(Clone, Copy)]
enum Direction {
    Left,
    Right,
}

pub struct BitShiftKernel {
    direction: Direction,
}

pub struct BitShiftFactory;

impl KernelFactory for BitShiftFactory {
    fn unsupported_reason(
        &self,
        _node: &Node,
        _opset: u64,
        _shapes: &[Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        let &dtype = input_dtypes.first()?;
        if !native_supports_dtype(dtype) {
            return Some(unsupported_dtype_reason(dtype));
        }
        if let Some(&rhs) = input_dtypes.get(1)
            && dtype != rhs
        {
            return Some(format!(
                "BitShift: operands must have the same dtype (got {dtype:?} and {rhs:?})"
            ));
        }
        None
    }

    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let direction = match node.attr("direction").and_then(Attribute::as_str) {
            Some("LEFT") => Direction::Left,
            Some("RIGHT") => Direction::Right,
            Some(_) => {
                return Err(EpError::KernelFailed(
                    "BitShift: direction attribute must be LEFT or RIGHT".into(),
                ));
            }
            None => {
                return Err(EpError::KernelFailed(
                    "BitShift: direction attribute is required".into(),
                ));
            }
        };
        Ok(Box::new(BitShiftKernel { direction }))
    }
}

trait Shiftable: NumericElem + Copy + Send + Sync {
    fn shift_left(self, amount: Self) -> Self;
    fn shift_right(self, amount: Self) -> Self;
}

macro_rules! impl_shiftable {
    ($($t:ty),+ $(,)?) => {
        $(
            impl Shiftable for $t {
                #[inline]
                fn shift_left(self, amount: Self) -> Self {
                    u32::try_from(amount)
                        .ok()
                        .and_then(|amount| self.checked_shl(amount))
                        .unwrap_or(0)
                }

                #[inline]
                fn shift_right(self, amount: Self) -> Self {
                    u32::try_from(amount)
                        .ok()
                        .and_then(|amount| self.checked_shr(amount))
                        .unwrap_or(0)
                }
            }
        )+
    };
}

impl_shiftable!(u8, u16, u32, u64);

macro_rules! impl_signed_shiftable {
    ($($t:ty),+ $(,)?) => {
        $(
            impl Shiftable for $t {
                #[inline]
                fn shift_left(self, amount: Self) -> Self {
                    u32::try_from(amount)
                        .ok()
                        .and_then(|amount| self.checked_shl(amount))
                        .unwrap_or(0)
                }

                #[inline]
                fn shift_right(self, amount: Self) -> Self {
                    u32::try_from(amount)
                        .ok()
                        .and_then(|amount| self.checked_shr(amount))
                        .unwrap_or(self >> (<$t>::BITS - 1))
                }
            }
        )+
    };
}

impl_signed_shiftable!(i8, i16, i32, i64);

impl Kernel for BitShiftKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("BitShift", inputs, outputs, 2, 2, 1)?;
        for (slot, input) in inputs.iter().enumerate() {
            input.validate()?;
            if !input.device.is_host_accessible() {
                return Err(EpError::InvalidTensorView {
                    reason: format!(
                        "BitShift: input {slot} is on non-host device {:?}; transfer it to CPU first",
                        input.device
                    ),
                });
            }
        }
        validate_host_output("BitShift", &outputs[0])?;
        macro_rules! dispatch {
            ($t:ty) => {
                bitshift_typed::<$t>(self.direction, inputs, outputs)
            };
        }
        match inputs[0].dtype {
            DataType::Uint8 => dispatch!(u8),
            DataType::Uint16 => dispatch!(u16),
            DataType::Uint32 => dispatch!(u32),
            DataType::Uint64 => dispatch!(u64),
            DataType::Int8 => dispatch!(i8),
            DataType::Int16 => dispatch!(i16),
            DataType::Int32 => dispatch!(i32),
            DataType::Int64 => dispatch!(i64),
            other => Err(unsupported_dtype("BitShift", other)),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[inline]
fn apply_shift<T: Shiftable>(direction: Direction, lhs: T, rhs: T) -> T {
    match direction {
        Direction::Left => lhs.shift_left(rhs),
        Direction::Right => lhs.shift_right(rhs),
    }
}

fn bitshift_typed<T: Shiftable + Default>(
    direction: Direction,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    require_same_dtype("BitShift", &inputs[1], T::DTYPE)?;
    if outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(
            "BitShift: output dtype must match input dtype".into(),
        ));
    }

    let expected_shape = onnx_runtime_ir::broadcast_shapes(inputs[0].shape, inputs[1].shape)
        .map_err(|err| {
            EpError::KernelFailed(format!(
                "BitShift: incompatible broadcast shapes {:?} and {:?}: {err}",
                inputs[0].shape, inputs[1].shape
            ))
        })?;
    if outputs[0].shape != expected_shape.as_slice() {
        return Err(EpError::KernelFailed(format!(
            "BitShift: output shape {:?} does not match expected broadcast shape {expected_shape:?}",
            outputs[0].shape
        )));
    }

    let out_shape = outputs[0].shape.to_vec();
    if out_shape.contains(&0) {
        return Ok(());
    }
    let out_len = onnx_runtime_ir::checked_numel(&out_shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "BitShift: output shape {out_shape:?} overflows element count"
        ))
    })?;

    let lhs_shape = inputs[0].shape;
    let rhs_shape = inputs[1].shape;
    let mut staged: Vec<T> = Vec::new();
    let direct;
    {
        // Keep borrowed input slices strictly scoped so Stacked Borrows does
        // not retain borrows during staged writeback on aliased buffers.
        let lhs_cow = to_dense_borrowed::<T>("BitShift", &inputs[0])?;
        let rhs_cow = to_dense_borrowed::<T>("BitShift", &inputs[1])?;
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
                if out_len >= MIN_PARALLEL_BITSHIFT_ELEMS {
                    let min_elems = BITSHIFT_TASK_WORK_ELEMS.clamp(1, out_len);
                    if out_len / min_elems >= 2 {
                        let backend =
                            crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                                for (i, slot) in run.iter_mut().enumerate() {
                                    slot.write(apply_shift(
                                        direction,
                                        lhs[start + i],
                                        rhs[start + i],
                                    ));
                                }
                            });
                        record_parallel_bitshift_dispatch(backend);
                        return Ok(());
                    }
                }
                for (i, slot) in dst.iter_mut().enumerate() {
                    slot.write(apply_shift(direction, lhs[i], rhs[i]));
                }
                return Ok(());
            }
            if lhs_shape == out_shape.as_slice() && rhs.len() == 1 {
                let s = rhs[0];
                if out_len >= MIN_PARALLEL_BITSHIFT_ELEMS {
                    let min_elems = BITSHIFT_TASK_WORK_ELEMS.clamp(1, out_len);
                    if out_len / min_elems >= 2 {
                        let backend =
                            crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                                for (i, slot) in run.iter_mut().enumerate() {
                                    slot.write(apply_shift(direction, lhs[start + i], s));
                                }
                            });
                        record_parallel_bitshift_dispatch(backend);
                        return Ok(());
                    }
                }
                for (i, slot) in dst.iter_mut().enumerate() {
                    slot.write(apply_shift(direction, lhs[i], s));
                }
                return Ok(());
            }
            if rhs_shape == out_shape.as_slice() && lhs.len() == 1 {
                let s = lhs[0];
                for (i, slot) in dst.iter_mut().enumerate() {
                    slot.write(apply_shift(direction, s, rhs[i]));
                }
                return Ok(());
            }

            // General NumPy broadcast fallback (initialize every slot before reading).
            for slot in dst.iter_mut() {
                slot.write(T::default());
            }
            // SAFETY: every slot in `dst` was just initialized to `T::default()`.
            let dst_init =
                unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<T>(), out_len) };
            broadcast_apply(lhs, lhs_shape, &out_shape, |i, value| {
                dst_init[i] = value;
            })?;
            broadcast_apply(rhs, rhs_shape, &out_shape, |i, value| {
                dst_init[i] = apply_shift(direction, dst_init[i], value);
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
                    "BitShift: failed to allocate {out_len} output elements; reduce tensor shape"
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{NodeId, compute_contiguous_strides};

    fn from_bits(shape: &[usize], dtype: DataType, values: &[u64]) -> Owned {
        let mut bytes = Vec::with_capacity(values.len() * dtype.byte_size());
        for &value in values {
            bytes.extend_from_slice(&value.to_le_bytes()[..dtype.byte_size()]);
        }
        Owned {
            bytes,
            shape: shape.to_vec(),
            strides: compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides"),
            dtype,
        }
    }

    fn values(owned: &Owned) -> Vec<u64> {
        owned
            .bytes
            .chunks_exact(owned.dtype.byte_size())
            .map(|bytes| {
                let mut padded = [0; 8];
                padded[..bytes.len()].copy_from_slice(bytes);
                u64::from_le_bytes(padded)
            })
            .collect()
    }

    #[test]
    fn shifts_with_broadcasting_for_all_unsigned_widths() {
        for dtype in [
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
        ] {
            let input = from_bits(&[2, 1], dtype, &[3, 8]);
            let shifts = from_bits(&[1, 3], dtype, &[0, 1, 2]);
            let mut left = Owned::zeros(dtype, &[2, 3]);
            BitShiftKernel {
                direction: Direction::Left,
            }
            .execute(&[input.view(), shifts.view()], &mut [left.view_mut()])
            .unwrap();
            assert_eq!(values(&left), vec![3, 6, 12, 8, 16, 32], "{dtype:?}");

            let mut right = Owned::zeros(dtype, &[2, 3]);
            BitShiftKernel {
                direction: Direction::Right,
            }
            .execute(&[left.view(), shifts.view()], &mut [right.view_mut()])
            .unwrap();
            assert_eq!(values(&right), vec![3, 3, 3, 8, 8, 8], "{dtype:?}");
        }
    }

    #[test]
    fn shifts_larger_than_the_element_width_yield_zero() {
        let input = Owned::u8(&[1], &[0x80]);
        let shifts = Owned::u8(&[1], &[8]);
        let mut out = Owned::zeros(DataType::Uint8, &[1]);
        BitShiftKernel {
            direction: Direction::Right,
        }
        .execute(&[input.view(), shifts.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.bytes, vec![0]);
    }

    #[test]
    fn missing_direction_attribute_errors() {
        let node = Node::new(NodeId(0), "BitShift", vec![], vec![]);
        assert!(BitShiftFactory.create(&node, &[]).is_err());
    }

    #[test]
    fn bitshift_claim_accepts_signed_from_introduction_in_both_default_domains() {
        let cpu = crate::CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(onnx_runtime_ir::NodeId(0), "BitShift", vec![], vec![]);
        for domain in ["", "ai.onnx"] {
            node.set_domain(domain);
            let claim =
                |opset, dtypes: &[DataType]| cpu.supports_op(&node, opset, &[], dtypes, &[]);
            let signed = &[DataType::Int32; 2];
            assert!(!claim(10, signed).is_supported());
            assert!(claim(11, signed).is_supported());
            assert!(claim(28, signed).is_supported());
            assert!(claim(28, &[DataType::Uint32; 2]).is_supported());
            assert!(
                claim(28, &[DataType::Int32, DataType::Uint32])
                    .reason()
                    .unwrap()
                    .contains("same dtype")
            );
        }
    }

    #[test]
    fn signed_bitshift_opset_28_directions_broadcast_and_counts() {
        let cpu = crate::CpuExecutionProvider::new().unwrap();
        for dtype in [
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ] {
            let width = (dtype.byte_size() * 8) as u64;
            let sign_bit = 1u64 << (width - 1);
            let mut counts = vec![0, 1, width - 1, width, width + 1, u64::MAX];
            if dtype == DataType::Int64 {
                // These counts alias 0 and 1 if truncated to a u32 before checking.
                counts.extend([1 << 32, -0xffff_ffffi64 as u64]);
            }
            let shapes = [vec![2, 1], vec![1, counts.len()]];
            let out_shape = [2, counts.len()];
            let x = from_bits(&shapes[0], dtype, &[1, -8i64 as u64]);
            let y = from_bits(&shapes[1], dtype, &counts);
            for (direction, positive, negative, fill) in [
                (
                    "LEFT",
                    [1, 2, sign_bit],
                    [-8i64 as u64, -16i64 as u64, 0],
                    0,
                ),
                (
                    "RIGHT",
                    [1, 0, 0],
                    [-8i64 as u64, -4i64 as u64, u64::MAX],
                    u64::MAX,
                ),
            ] {
                let expected: Vec<_> = positive
                    .into_iter()
                    .chain(std::iter::repeat_n(0, counts.len() - 3))
                    .chain(negative)
                    .chain(std::iter::repeat_n(fill, counts.len() - 3))
                    .collect();
                let mut node = Node::new(NodeId(0), "BitShift", vec![], vec![]);
                node.attributes.insert(
                    "direction".into(),
                    Attribute::String(direction.as_bytes().to_vec()),
                );
                let dtypes = [dtype; 2];
                assert!(
                    cpu.supports_op(&node, 28, &[], &dtypes, &[]).is_supported(),
                    "{dtype:?}"
                );

                let mut out = Owned::zeros(dtype, &out_shape);
                let current = cpu.get_kernel(&node, &shapes, 28).unwrap();
                current
                    .execute(&[x.view(), y.view()], &mut [out.view_mut()])
                    .unwrap();
                assert_eq!(
                    out.bytes,
                    from_bits(&out_shape, dtype, &expected).bytes,
                    "{dtype:?} {direction}"
                );
            }
        }
    }

    #[test]
    fn u64_bitshift_counts_above_u32_max_do_not_truncate_and_parallel_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel BitShift Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Regression: u64 shift amounts >= 2^32 must yield 0 instead of
        //    wrapping modulo 2^32 via `amount as u32`.
        let x = from_bits(
            &[1, 4],
            DataType::Uint64,
            &[1, 0xFFFF_FFFF_FFFF_FFFF, 7, 42],
        );
        let shifts = from_bits(
            &[1, 4],
            DataType::Uint64,
            &[1u64 << 32, (1u64 << 32) + 1, (1u64 << 33) + 2, u64::MAX],
        );
        for direction in [Direction::Left, Direction::Right] {
            let mut out = Owned::zeros(DataType::Uint64, &[1, 4]);
            BitShiftKernel { direction }
                .execute(&[x.view(), shifts.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(values(&out), vec![0, 0, 0, 0]);
        }

        // 2. Parallel direct uninit write + aliased staging under Miri.
        let n = if cfg!(miri) { 96usize } else { 65_536usize };
        let lhs_vals: Vec<u32> = (0..n).map(|i| (i as u32).wrapping_mul(17) + 3).collect();
        let rhs_vals: Vec<u32> = (0..n).map(|i| (i % 7) as u32).collect();
        let lhs = from_bits(
            &[n],
            DataType::Uint32,
            &lhs_vals.iter().map(|&v| u64::from(v)).collect::<Vec<_>>(),
        );
        let rhs = from_bits(
            &[n],
            DataType::Uint32,
            &rhs_vals.iter().map(|&v| u64::from(v)).collect::<Vec<_>>(),
        );
        let shape = [n];
        let mut uninit: Vec<MaybeUninit<u32>> = vec![MaybeUninit::uninit(); n];
        let mut out_mut = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Uint32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_BITSHIFT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        BitShiftKernel {
            direction: Direction::Left,
        }
        .execute(
            &[lhs.view(), rhs.view()],
            std::slice::from_mut(&mut out_mut),
        )
        .unwrap();
        let after = PARALLEL_BITSHIFT_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "BitShift expected Backend::Native parallel dispatch"
            );
        }
        for i in 0..n {
            let got = unsafe { uninit[i].assume_init() };
            assert_eq!(got, lhs_vals[i].checked_shl(rhs_vals[i]).unwrap_or(0));
        }

        // Aliased lhs/out staging under Miri Stacked Borrows.
        let mut alias = [1u32, 2, 3, 4];
        let base = alias.as_mut_ptr();
        let lv = TensorView::new(
            DevicePtr(base.cast_const().cast()),
            DataType::Uint32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(base.cast()),
            DataType::Uint32,
            &[4],
            &[1],
            DeviceId::cpu(),
        );
        let rv = from_bits(&[1], DataType::Uint32, &[2]);
        BitShiftKernel {
            direction: Direction::Left,
        }
        .execute(&[lv, rv.view()], std::slice::from_mut(&mut ov))
        .unwrap();
        assert_eq!(alias, [4, 8, 12, 16]);
    }

    #[test]
    fn signed_bitshift_opset_11_executes_arithmetic_right_shift() {
        let cpu = crate::CpuExecutionProvider::new().unwrap();
        let dtype = DataType::Int32;
        let x = from_bits(&[1], dtype, &[(-8i64) as u64]);
        let y = from_bits(&[4], dtype, &[1, 31, 32, u64::MAX]);
        let mut out = Owned::zeros(dtype, &[4]);
        let mut node = Node::new(NodeId(0), "BitShift", vec![], vec![]);
        node.attributes
            .insert("direction".into(), Attribute::String(b"RIGHT".to_vec()));
        cpu.get_kernel(&node, &[vec![1], vec![4]], 11)
            .unwrap()
            .execute(&[x.view(), y.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(
            values(&out),
            [0xffff_fffc, 0xffff_ffff, 0xffff_ffff, 0xffff_ffff]
        );
    }

    #[test]
    fn bitshift_validates_broadcast_shape_before_empty_return_or_write() {
        let k = BitShiftKernel {
            direction: Direction::Left,
        };
        // Incompatible inputs with empty output must still error.
        let a = from_bits(&[2], DataType::Uint32, &[1, 2]);
        let b = from_bits(&[3], DataType::Uint32, &[1, 2, 3]);
        let mut empty_out = Owned::zeros(DataType::Uint32, &[0]);
        assert!(
            k.execute(&[a.view(), b.view()], &mut [empty_out.view_mut()])
                .is_err()
        );

        // Scalar shortcut must not accept wrong output rank ([4] vs expected [1, 4]).
        let x = from_bits(&[4], DataType::Uint32, &[1, 2, 3, 4]);
        let s = from_bits(&[1, 1], DataType::Uint32, &[1]);
        let mut wrong_rank_out = from_bits(&[4], DataType::Uint32, &[99, 99, 99, 99]);
        assert!(
            k.execute(&[x.view(), s.view()], &mut [wrong_rank_out.view_mut()])
                .is_err()
        );
        assert_eq!(values(&wrong_rank_out), vec![99, 99, 99, 99]);

        // Broadcast shape mismatch must not mutate caller output buffer.
        let lhs = from_bits(&[2, 1], DataType::Uint32, &[10, 20]);
        let rhs = from_bits(&[1, 3], DataType::Uint32, &[1, 2, 3]);
        let mut bad_out = from_bits(&[2, 2], DataType::Uint32, &[77, 77, 77, 77]);
        assert!(
            k.execute(&[lhs.view(), rhs.view()], &mut [bad_out.view_mut()])
                .is_err()
        );
        assert_eq!(values(&bad_out), vec![77, 77, 77, 77]);
    }
}
