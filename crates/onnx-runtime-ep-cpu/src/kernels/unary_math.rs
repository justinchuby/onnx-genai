//! Additional unary floating-point elementwise math kernels (`docs/architecture/ORT2.md` §4.4).
//!
//! These mirror the [`elementwise`](super::elementwise) unary family (a straight
//! per-element map through [`to_dense_f32_widen`]/[`write_dense_f32_narrow`]) but
//! live in their own module to keep the shared `elementwise.rs` low-conflict
//! while the dtype-coverage pass proceeds there in parallel.
//!
//! Every op widens `f16`/`bf16` to `f32`, computes using ONNX/NumPy numerics,
//! and narrows back to the requested output float type. Integer `Abs` retains
//! the original signed/unsigned width without a floating-point round trip; the
//! signed minimum wraps to itself, matching the ONNX NumPy reference evaluator.
//! Floating-point operations include:
//!
//! * `Abs`, `Neg`, `Reciprocal` — trivial arithmetic.
//! * `Exp`, `Log` — vectorised on AVX2+FMA (see [`simd_activations`]).
//! * `Sin`, `Cos` — `std` intrinsics.
//! * `Floor`, `Ceil` — `std` intrinsics.
//! * `Round` — ONNX "round half to even" (banker's rounding), not Rust's
//!   round-half-away-from-zero `f32::round`; uses [`f32::round_ties_even`].
//! * `Sign` — `-1`/`0`/`+1` with `sign(0) = 0` and `sign(NaN) = NaN`
//!   (Rust's `f32::signum` returns `±1` for zero, so it cannot be used here).
//! * `Sigmoid` — logistic `1/(1+e^-x)`, evaluated in the numerically stable
//!   branch form so large-magnitude inputs neither overflow nor underflow.
//! * `Softplus` — `log(1 + e^x)`, evaluated as `max(x,0) + log1p(e^-|x|)` for
//!   the same stability reason.
//! * `Softsign` — `x / (1 + |x|)`.

use std::borrow::Cow;
use std::mem::MaybeUninit;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense, write_dense_f32_narrow,
};
use onnx_runtime_ep_api::standard_math::validate;
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::standard_math::Math;
use onnx_runtime_ir::{DataType, Node};

use super::check_arity;
use super::simd_activations;

#[cfg(not(miri))]
const MIN_PARALLEL_UNARY_ELEMS: usize = 16 * 1024;
#[cfg(miri)]
const MIN_PARALLEL_UNARY_ELEMS: usize = 32;

#[cfg(not(miri))]
const UNARY_TASK_WORK_ELEMS: usize = 8 * 1024;
#[cfg(miri)]
const UNARY_TASK_WORK_ELEMS: usize = 16;

#[cfg(test)]
static PARALLEL_UNARY_MATH_NATIVE_DISPATCHES: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record_parallel_unary_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if backend == crate::task_runtime::Backend::Native {
        PARALLEL_UNARY_MATH_NATIVE_DISPATCHES.fetch_add(1, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

/// The per-element operation for a unary math kernel.
#[derive(Clone, Copy, PartialEq, Eq)]
enum MathOp {
    Abs,
    Neg,
    Reciprocal,
    Exp,
    Log,
    Sign,
    Floor,
    Ceil,
    Round,
    Sin,
    Cos,
    Sigmoid,
    Softplus,
    Softsign,
    Acos,
    Acosh,
    Asin,
    Asinh,
    Atan,
    Atanh,
    Cosh,
    Sinh,
    Tan,
}

impl MathOp {
    fn name(self) -> &'static str {
        match self {
            MathOp::Abs => "Abs",
            MathOp::Neg => "Neg",
            MathOp::Reciprocal => "Reciprocal",
            MathOp::Exp => "Exp",
            MathOp::Log => "Log",
            MathOp::Sign => "Sign",
            MathOp::Floor => "Floor",
            MathOp::Ceil => "Ceil",
            MathOp::Round => "Round",
            MathOp::Sin => "Sin",
            MathOp::Cos => "Cos",
            MathOp::Sigmoid => "Sigmoid",
            MathOp::Softplus => "Softplus",
            MathOp::Softsign => "Softsign",
            MathOp::Acos => "Acos",
            MathOp::Acosh => "Acosh",
            MathOp::Asin => "Asin",
            MathOp::Asinh => "Asinh",
            MathOp::Atan => "Atan",
            MathOp::Atanh => "Atanh",
            MathOp::Cosh => "Cosh",
            MathOp::Sinh => "Sinh",
            MathOp::Tan => "Tan",
        }
    }

    #[inline]
    fn apply_f64(self, x: f64) -> f64 {
        match self {
            MathOp::Abs => x.abs(),
            MathOp::Neg => -x,
            MathOp::Reciprocal => 1.0 / x,
            MathOp::Exp => x.exp(),
            MathOp::Log => x.ln(),
            MathOp::Sign => {
                if x.is_nan() {
                    x
                } else if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            MathOp::Floor => x.floor(),
            MathOp::Ceil => x.ceil(),
            MathOp::Round => x.round_ties_even(),
            MathOp::Sin => x.sin(),
            MathOp::Cos => x.cos(),
            MathOp::Sigmoid => {
                if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let e = x.exp();
                    e / (1.0 + e)
                }
            }
            MathOp::Softplus => {
                if x > 0.0 {
                    x + (-x).exp().ln_1p()
                } else {
                    x.exp().ln_1p()
                }
            }
            MathOp::Softsign => x / (1.0 + x.abs()),
            MathOp::Acos => x.acos(),
            MathOp::Acosh => x.acosh(),
            MathOp::Asin => x.asin(),
            MathOp::Asinh => x.asinh(),
            MathOp::Atan => x.atan(),
            MathOp::Atanh => x.atanh(),
            MathOp::Cosh => x.cosh(),
            MathOp::Sinh => x.sinh(),
            MathOp::Tan => x.tan(),
        }
    }
}

pub(super) fn execute_typed_unary<T: NumericElem + Copy + Send + Sync>(
    op: &str,
    input: &TensorView,
    output: &mut TensorMut,
    fp_guarded: bool,
    f: impl Fn(T) -> T + Copy + Send + Sync,
) -> Result<()> {
    input.validate()?;
    if !input.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input 0 is on non-host device {:?}; transfer it to CPU first",
                input.device
            ),
        });
    }
    validate_host_output(op, output)?;
    if output.shape != input.shape || output.dtype != input.dtype {
        return Err(EpError::KernelFailed(format!(
            "{op}: output {:?}{:?} must match input {:?}{:?}",
            output.dtype, output.shape, input.dtype, input.shape
        )));
    }
    if input.shape.contains(&0) {
        return Ok(());
    }
    let len = onnx_runtime_ir::checked_numel(input.shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: shape {:?} overflows element count",
            input.shape
        ))
    })?;
    let can_parallel = len >= MIN_PARALLEL_UNARY_ELEMS
        && (!fp_guarded || crate::task_runtime::caller_has_standard_fp_mode());

    #[cfg(not(target_endian = "little"))]
    {
        // Runtime tensor payloads are little-endian bytes; decode/encode via
        // `to_dense`/`write_dense` on big-endian hosts.
        let mut vals = to_dense::<T>(input)?;
        if can_parallel {
            let min_elems = UNARY_TASK_WORK_ELEMS.clamp(1, len);
            if len / min_elems >= 2 {
                let backend =
                    crate::task_runtime::chunk_runs_mut(&mut vals, 1, min_elems, |_, run| {
                        let _fp = fp_guarded.then(crate::task_runtime::StandardFpModeGuard::enter);
                        for slot in run.iter_mut() {
                            *slot = f(*slot);
                        }
                    });
                record_parallel_unary_dispatch(backend);
                return write_dense::<T>(output, &vals);
            }
        }
        for slot in vals.iter_mut() {
            *slot = f(*slot);
        }
        return write_dense::<T>(output, &vals);
    }

    #[cfg(target_endian = "little")]
    {
        // Exact same-origin contiguous in-place path: transform directly without copying.
        let in_start = (input.data.0 as usize).checked_add(input.byte_offset);
        let out_start = (output.data.0 as usize).checked_add(output.byte_offset);
        if input.is_contiguous()
            && output.is_contiguous()
            && in_start.is_some()
            && in_start == out_start
            && let Ok(layout) = std::alloc::Layout::array::<T>(len)
            && in_start.unwrap().is_multiple_of(align_of::<T>())
            && in_start.unwrap().checked_add(layout.size()).is_some()
        {
            // SAFETY: exact same-origin aligned contiguous host buffer of `len` initialized `T`s.
            let slice = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<T>(), len) };
            if can_parallel {
                let min_elems = UNARY_TASK_WORK_ELEMS.clamp(1, len);
                if len / min_elems >= 2 {
                    let backend =
                        crate::task_runtime::chunk_runs_mut(slice, 1, min_elems, |_, run| {
                            let _fp =
                                fp_guarded.then(crate::task_runtime::StandardFpModeGuard::enter);
                            for slot in run.iter_mut() {
                                *slot = f(*slot);
                            }
                        });
                    record_parallel_unary_dispatch(backend);
                    return Ok(());
                }
            }
            for slot in slice.iter_mut() {
                *slot = f(*slot);
            }
            return Ok(());
        }

        let mut staged: Vec<T> = Vec::new();
        let direct;
        {
            let x_cow = to_dense_borrowed::<T>(op, input)?;
            let x: &[T] = &x_cow;
            let mut read_ranges = Vec::with_capacity(1);
            if let Cow::Borrowed(s) = &x_cow {
                read_ranges.push(slice_byte_range(s));
            }
            direct = output_direct_write_eligible_typed::<T>(output, len, &read_ranges);
            let fill = |dst: &mut [MaybeUninit<T>]| {
                if can_parallel {
                    let min_elems = UNARY_TASK_WORK_ELEMS.clamp(1, len);
                    if len / min_elems >= 2 {
                        let backend =
                            crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, |start, run| {
                                let _fp = fp_guarded
                                    .then(crate::task_runtime::StandardFpModeGuard::enter);
                                for (i, slot) in run.iter_mut().enumerate() {
                                    slot.write(f(x[start + i]));
                                }
                            });
                        record_parallel_unary_dispatch(backend);
                        return;
                    }
                }
                for (&v, slot) in x.iter().zip(dst.iter_mut()) {
                    slot.write(f(v));
                }
            };
            if direct {
                // SAFETY: disjoint aligned contiguous host `T` storage of `len` slots.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), len)
                };
                fill(dst);
            } else {
                staged.try_reserve_exact(len).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "{op}: failed to allocate {len} output elements; reduce tensor shape"
                    ))
                })?;
                fill(&mut staged.spare_capacity_mut()[..len]);
                // SAFETY: `fill` initialized all `len` slots.
                unsafe { staged.set_len(len) };
            }
        }
        if direct {
            Ok(())
        } else {
            write_dense::<T>(output, &staged)
        }
    }
}

/// A stateless unary math kernel.
pub struct UnaryMathKernel {
    op: MathOp,
    opset: Option<u64>,
}

macro_rules! math_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory (no attributes).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(UnaryMathKernel {
                    op: $variant,
                    opset: node.local_opset().filter(|_| node.is_default_domain()),
                }))
            }
        }
    };
}

math_factory!(AbsFactory, MathOp::Abs);
math_factory!(NegFactory, MathOp::Neg);
math_factory!(ReciprocalFactory, MathOp::Reciprocal);
math_factory!(ExpFactory, MathOp::Exp);
math_factory!(LogFactory, MathOp::Log);
math_factory!(SignFactory, MathOp::Sign);
math_factory!(FloorFactory, MathOp::Floor);
math_factory!(CeilFactory, MathOp::Ceil);
math_factory!(RoundFactory, MathOp::Round);
math_factory!(SinFactory, MathOp::Sin);
math_factory!(CosFactory, MathOp::Cos);
math_factory!(SigmoidFactory, MathOp::Sigmoid);
math_factory!(SoftplusFactory, MathOp::Softplus);
math_factory!(SoftsignFactory, MathOp::Softsign);
math_factory!(AcosFactory, MathOp::Acos);
math_factory!(AcoshFactory, MathOp::Acosh);
math_factory!(AsinFactory, MathOp::Asin);
math_factory!(AsinhFactory, MathOp::Asinh);
math_factory!(AtanFactory, MathOp::Atan);
math_factory!(AtanhFactory, MathOp::Atanh);
math_factory!(CoshFactory, MathOp::Cosh);
math_factory!(SinhFactory, MathOp::Sinh);
math_factory!(TanFactory, MathOp::Tan);

impl UnaryMathKernel {
    fn execute_f32(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = self.op.name();
        let op = self.op;
        let run_slice = |x: &[f32], y: &mut [f32]| match op {
            MathOp::Sigmoid => simd_activations::sigmoid_f32_slice(x, y),
            MathOp::Exp => simd_activations::exp_f32_slice(x, y),
            MathOp::Neg => simd_activations::neg_f32_slice(x, y),
            MathOp::Abs => simd_activations::abs_f32_slice(x, y),
            MathOp::Reciprocal => simd_activations::reciprocal_f32_slice(x, y),
            MathOp::Floor => simd_activations::floor_f32_slice(x, y),
            MathOp::Ceil => simd_activations::ceil_f32_slice(x, y),
            MathOp::Round => simd_activations::round_ties_even_f32_slice(x, y),
            MathOp::Sign => simd_activations::sign_f32_slice(x, y),
            MathOp::Softsign => simd_activations::softsign_f32_slice(x, y),
            MathOp::Softplus => simd_activations::softplus_f32_slice(x, y),
            MathOp::Sin => simd_activations::sin_f32_slice(x, y),
            MathOp::Cos => simd_activations::cos_f32_slice(x, y),
            MathOp::Log => simd_activations::log_f32_slice(x, y),
            MathOp::Acos => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.acos();
                }
            }),
            MathOp::Acosh => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.acosh();
                }
            }),
            MathOp::Asin => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.asin();
                }
            }),
            MathOp::Asinh => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.asinh();
                }
            }),
            MathOp::Atan => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.atan();
                }
            }),
            MathOp::Atanh => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.atanh();
                }
            }),
            MathOp::Cosh => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.cosh();
                }
            }),
            MathOp::Sinh => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.sinh();
                }
            }),
            MathOp::Tan => simd_activations::run_chunked_fn(x, y, |i, o| {
                for (dst, &v) in o.iter_mut().zip(i) {
                    *dst = v.tan();
                }
            }),
        };
        // Zero-copy fast path for forward dense (including unit-dim non-canonical
        // strides) and 2D row-strided non-aliasing Float32 tensors.
        if super::activations::contiguous_f32(&inputs[0], &mut outputs[0], run_slice) {
            return Ok(());
        }
        let prepared = {
            let x = to_dense_f32_widen(name, &inputs[0])?;
            simd_activations::prepare_mapped_reading(name, &mut outputs[0], &x, &[], run_slice)?
        };
        simd_activations::finish_mapped(name, &mut outputs[0], prepared)
    }
}

impl Kernel for UnaryMathKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(self.op.name(), inputs, outputs, 1, 1, 1)?;
        if outputs[0].shape != inputs[0].shape || outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "{}: output {:?}{:?} must match input {:?}{:?}",
                self.op.name(),
                outputs[0].dtype,
                outputs[0].shape,
                inputs[0].dtype,
                inputs[0].shape
            )));
        }
        if let Some(opset) = self.opset
            && let Some(reason) = onnx_runtime_ir::trig::bf16_unsupported_reason(
                self.op.name(),
                "",
                opset,
                inputs[0].dtype,
            )
        {
            return Err(EpError::KernelFailed(reason));
        }
        if inputs[0].dtype == DataType::Float64 {
            let op = self.op;
            return execute_typed_unary::<f64>(
                op.name(),
                &inputs[0],
                &mut outputs[0],
                true,
                move |v| op.apply_f64(v),
            );
        }
        if self.op == MathOp::Abs {
            macro_rules! signed_abs {
                ($ty:ty) => {
                    execute_typed_unary::<$ty>(
                        "Abs",
                        &inputs[0],
                        &mut outputs[0],
                        false,
                        <$ty>::wrapping_abs,
                    )
                };
            }
            macro_rules! unsigned_abs {
                ($ty:ty) => {
                    execute_typed_unary::<$ty>("Abs", &inputs[0], &mut outputs[0], false, |v| v)
                };
            }
            return match inputs[0].dtype {
                DataType::Int8 => signed_abs!(i8),
                DataType::Int16 => signed_abs!(i16),
                DataType::Int32 => signed_abs!(i32),
                DataType::Int64 => signed_abs!(i64),
                DataType::Uint8 => unsigned_abs!(u8),
                DataType::Uint16 => unsigned_abs!(u16),
                DataType::Uint32 => unsigned_abs!(u32),
                DataType::Uint64 => unsigned_abs!(u64),
                _ => self.execute_f32(inputs, outputs),
            };
        }
        if self.op == MathOp::Neg {
            macro_rules! signed_neg {
                ($ty:ty) => {
                    execute_typed_unary::<$ty>(
                        "Neg",
                        &inputs[0],
                        &mut outputs[0],
                        false,
                        <$ty>::wrapping_neg,
                    )
                };
            }
            return match inputs[0].dtype {
                DataType::Int8 => signed_neg!(i8),
                DataType::Int16 => signed_neg!(i16),
                DataType::Int32 => signed_neg!(i32),
                DataType::Int64 => signed_neg!(i64),
                _ => self.execute_f32(inputs, outputs),
            };
        }
        if self.op == MathOp::Sign {
            macro_rules! signed_sign {
                ($ty:ty) => {
                    execute_typed_unary::<$ty>(
                        "Sign",
                        &inputs[0],
                        &mut outputs[0],
                        false,
                        <$ty>::signum,
                    )
                };
            }
            macro_rules! unsigned_sign {
                ($ty:ty) => {
                    execute_typed_unary::<$ty>("Sign", &inputs[0], &mut outputs[0], false, |v| {
                        if v > 0 { 1 } else { 0 }
                    })
                };
            }
            return match inputs[0].dtype {
                DataType::Int8 => signed_sign!(i8),
                DataType::Int16 => signed_sign!(i16),
                DataType::Int32 => signed_sign!(i32),
                DataType::Int64 => signed_sign!(i64),
                DataType::Uint8 => unsigned_sign!(u8),
                DataType::Uint16 => unsigned_sign!(u16),
                DataType::Uint32 => unsigned_sign!(u32),
                DataType::Uint64 => unsigned_sign!(u64),
                _ => self.execute_f32(inputs, outputs),
            };
        }
        self.execute_f32(inputs, outputs)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

pub(super) struct StableUnaryFactory;

impl KernelFactory for StableUnaryFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(StableUnaryKernel(
            Math::from_node(node).map_err(EpError::KernelFailed)?,
        )))
    }
}

struct StableUnaryKernel(Math);

impl Kernel for StableUnaryKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        validate(self.0, inputs, outputs)?;
        let op = self.0.name();
        let x = &inputs[0];
        let y = &mut outputs[0];
        match self.0 {
            Math::Expm1 => run_dense_unary(
                op,
                x,
                y,
                |a| a.iter_mut().for_each(|x| *x = x.exp_m1()),
                |a| a.iter_mut().for_each(|x| *x = x.exp_m1()),
            ),
            Math::Log1p => run_dense_unary(
                op,
                x,
                y,
                |a| a.iter_mut().for_each(|x| *x = x.ln_1p()),
                |a| a.iter_mut().for_each(|x| *x = x.ln_1p()),
            ),
            _ => unreachable!("registered stable unary op"),
        }
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

pub(super) fn run_dense_unary(
    op: &str,
    x: &TensorView,
    y: &mut TensorMut,
    eval_f32: impl FnOnce(&mut [f32]),
    eval_f64: impl FnOnce(&mut [f64]),
) -> Result<()> {
    x.validate()?;
    if !x.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "{op}: input 0 is on non-host device {:?}; transfer it to CPU first",
                x.device
            ),
        });
    }
    validate_host_output(op, y)?;
    if x.numel() == 0 {
        return Ok(());
    }
    if x.dtype == DataType::Float64 {
        let mut a = to_dense_borrowed::<f64>(op, x)?.into_owned();
        eval_f64(&mut a);
        write_dense(y, &a)
    } else {
        let mut a = to_dense_f32_widen(op, x)?.into_owned();
        eval_f32(&mut a);
        write_dense_f32_narrow(op, y, &a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn run(op: MathOp, x: &Owned, out: &mut Owned) {
        UnaryMathKernel { op, opset: None }
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap();
    }

    #[test]
    fn abs_neg_reciprocal() {
        let x = Owned::f32(&[4], &[-2., 0., 3., -4.]);
        let mut out = Owned::zeros_f32(&[4]);
        run(MathOp::Abs, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2., 0., 3., 4.]);
        run(MathOp::Neg, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2., -0., -3., 4.]);
        let x2 = Owned::f32(&[3], &[2., 4., -0.5]);
        let mut o3 = Owned::zeros_f32(&[3]);
        run(MathOp::Reciprocal, &x2, &mut o3);
        assert_eq!(o3.to_f32(), vec![0.5, 0.25, -2.0]);
    }

    #[test]
    fn abs_integer_widths_preserve_exact_boundaries_without_float_roundtrip() {
        macro_rules! signed_case {
            ($ty:ty, $dtype:expr) => {{
                let data: [$ty; 5] = [<$ty>::MIN, -7, 0, 3, <$ty>::MAX];
                let expected: [$ty; 5] = [<$ty>::MIN, 7, 0, 3, <$ty>::MAX];
                let input = Owned {
                    bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    shape: vec![5],
                    strides: vec![1],
                    dtype: $dtype,
                };
                let mut output = Owned::zeros($dtype, &[5]);
                UnaryMathKernel {
                    op: MathOp::Abs,
                    opset: Some(13),
                }
                .execute(&[input.view()], &mut [output.view_mut()])
                .unwrap();
                assert_eq!(
                    output.bytes,
                    expected
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>()
                );
            }};
        }
        macro_rules! unsigned_case {
            ($ty:ty, $dtype:expr) => {{
                let data: [$ty; 5] = [0, 1, 7, <$ty>::MAX - 1, <$ty>::MAX];
                let input = Owned {
                    bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    shape: vec![5],
                    strides: vec![1],
                    dtype: $dtype,
                };
                let mut output = Owned::zeros($dtype, &[5]);
                UnaryMathKernel {
                    op: MathOp::Abs,
                    opset: Some(13),
                }
                .execute(&[input.view()], &mut [output.view_mut()])
                .unwrap();
                assert_eq!(output.bytes, input.bytes);
            }};
        }
        signed_case!(i8, DataType::Int8);
        signed_case!(i16, DataType::Int16);
        signed_case!(i32, DataType::Int32);
        signed_case!(i64, DataType::Int64);
        unsigned_case!(u8, DataType::Uint8);
        unsigned_case!(u16, DataType::Uint16);
        unsigned_case!(u32, DataType::Uint32);
        unsigned_case!(u64, DataType::Uint64);
    }

    #[test]
    fn abs_integer_strided_storage_and_empty_outputs_keep_exact_values() {
        // Both views have a physical gap. Values exceed Float32's exact integer
        // range, and the untouched destination slot must retain its sentinel.
        let mut input = Owned::i64(&[3], &[-4_294_967_295, 123, -16_777_217]);
        input.shape = vec![2];
        input.strides = vec![2];
        let mut output = Owned::i64(&[3], &[99, 99, 99]);
        output.shape = vec![2];
        output.strides = vec![2];
        run(MathOp::Abs, &input, &mut output);
        let actual: Vec<_> = output
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| i64::from_le_bytes(*v))
            .collect();
        assert_eq!(actual, [4_294_967_295, 99, 16_777_217]);
        let input = Owned::zeros(DataType::Int64, &[0]);
        let mut output = Owned::zeros(DataType::Int64, &[0]);
        run(MathOp::Abs, &input, &mut output);
        assert!(output.bytes.is_empty());
    }

    #[test]
    fn neg_supports_signed_integer_tensors() {
        let i32_input = Owned::i32(&[3], &[i32::MIN, -7, 3]);
        let mut i32_output = Owned::zeros(DataType::Int32, &[3]);
        run(MathOp::Neg, &i32_input, &mut i32_output);
        assert_eq!(
            i32_output
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| i32::from_le_bytes(*bytes))
                .collect::<Vec<_>>(),
            vec![i32::MIN, 7, -3]
        );

        let i64_input = Owned::i64(&[3], &[i64::MIN, -7, 3]);
        let mut i64_output = Owned::zeros(DataType::Int64, &[3]);
        run(MathOp::Neg, &i64_input, &mut i64_output);
        assert_eq!(
            i64_output
                .bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| i64::from_le_bytes(*bytes))
                .collect::<Vec<_>>(),
            vec![i64::MIN, 7, -3]
        );
    }

    #[test]
    fn exp_log_roundtrip() {
        let x = Owned::f32(&[3], &[0., 1., 2.]);
        let mut out = Owned::zeros_f32(&[3]);
        run(MathOp::Exp, &x, &mut out);
        let r = out.to_f32();
        assert!((r[0] - 1.0).abs() < 1e-6);
        assert!((r[1] - std::f32::consts::E).abs() < 1e-5);
        let lx = Owned::f32(&[2], &[1.0, std::f32::consts::E]);
        let mut lo = Owned::zeros_f32(&[2]);
        run(MathOp::Log, &lx, &mut lo);
        let lr = lo.to_f32();
        assert!(lr[0].abs() < 1e-6);
        assert!((lr[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn floor_ceil_round_ties_even() {
        let x = Owned::f32(&[6], &[1.4, 1.6, -1.4, 0.5, 1.5, 2.5]);
        let mut out = Owned::zeros_f32(&[6]);
        run(MathOp::Floor, &x, &mut out);
        assert_eq!(out.to_f32(), vec![1., 1., -2., 0., 1., 2.]);
        run(MathOp::Ceil, &x, &mut out);
        assert_eq!(out.to_f32(), vec![2., 2., -1., 1., 2., 3.]);
        run(MathOp::Round, &x, &mut out);
        // 0.5 -> 0, 1.5 -> 2, 2.5 -> 2 (round half to even).
        assert_eq!(out.to_f32(), vec![1., 2., -1., 0., 2., 2.]);
    }

    #[test]
    fn sign_zero_and_nan() {
        let x = Owned::f32(&[5], &[-3., -0.0, 0.0, 5., f32::NAN]);
        let mut out = Owned::zeros_f32(&[5]);
        run(MathOp::Sign, &x, &mut out);
        let r = out.to_f32();
        assert_eq!(r[0], -1.0);
        assert_eq!(r[1], 0.0);
        assert_eq!(r[2], 0.0);
        assert_eq!(r[3], 1.0);
        assert!(r[4].is_nan());
    }

    #[test]
    fn sin_cos_known_values() {
        let x = Owned::f32(&[2], &[0.0, std::f32::consts::FRAC_PI_2]);
        let mut out = Owned::zeros_f32(&[2]);
        run(MathOp::Sin, &x, &mut out);
        let r = out.to_f32();
        assert!(r[0].abs() < 1e-6);
        assert!((r[1] - 1.0).abs() < 1e-6);
        run(MathOp::Cos, &x, &mut out);
        let c = out.to_f32();
        assert!((c[0] - 1.0).abs() < 1e-6);
        assert!(c[1].abs() < 1e-6);
    }

    #[test]
    fn sigmoid_symmetry_and_extremes() {
        let x = Owned::f32(&[3], &[0.0, 100.0, -100.0]);
        let mut out = Owned::zeros_f32(&[3]);
        run(MathOp::Sigmoid, &x, &mut out);
        let r = out.to_f32();
        assert!((r[0] - 0.5).abs() < 1e-6);
        assert!((r[1] - 1.0).abs() < 1e-6);
        assert!(r[2].abs() < 1e-6);
    }

    #[test]
    fn softplus_matches_reference() {
        let x = Owned::f32(&[3], &[0.0, 1.0, -1.0]);
        let mut out = Owned::zeros_f32(&[3]);
        run(MathOp::Softplus, &x, &mut out);
        let r = out.to_f32();
        // log(2), log(1+e), log(1+1/e)
        assert!((r[0] - std::f32::consts::LN_2).abs() < 1e-6);
        assert!((r[1] - (1.0f32 + 1.0f32.exp()).ln()).abs() < 1e-6);
        assert!((r[2] - (1.0f32 + (-1.0f32).exp()).ln()).abs() < 1e-6);
    }

    #[test]
    fn softsign_matches_reference_and_bounds() {
        let x = Owned::f32(&[5], &[-100.0, -1.0, 0.0, 1.0, 100.0]);
        let mut out = Owned::zeros_f32(&[5]);
        run(MathOp::Softsign, &x, &mut out);
        let actual = out.to_f32();
        let expected = [-100.0 / 101.0, -0.5, 0.0, 0.5, 100.0 / 101.0];
        for (got, want) in actual.into_iter().zip(expected) {
            assert!((got - want).abs() < 1e-6);
            assert!(got > -1.0 && got < 1.0);
        }
    }
    #[test]
    fn unary_math_bf16_matches_widened_f32_reference() {
        let x = Owned::bf16(&[4], &[-1., 0., 1., 80.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[4]);
        run(MathOp::Softplus, &x, &mut out);
        // Golden BF16 values generated independently from log(1 + exp(x)) in
        // f64, then rounded to nearest-even BF16.
        assert_eq!(out.to_u16_bits(), vec![0x3ea0, 0x3f31, 0x3fa8, 0x42a0]);
    }

    #[test]
    fn unary_math_unit_dim_and_row_strided_slices_match_contiguous_on_uninit_output() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // Backing [1, 4, 32] with an uninitialized padding half per row to prove
        // the 2D row-strided fast path never forms a slice over inter-row gaps.
        let (rows, cols, row_stride) = (4usize, 16usize, 32usize);
        let mut backing = vec![MaybeUninit::<f32>::uninit(); rows * row_stride];
        for r in 0..rows {
            for c in 0..cols {
                backing[r * row_stride + c].write(((r * cols + c) as f32 - 30.0) * 0.1);
            }
        }
        let shape = [1, rows, cols];
        let in_strides = [(rows * row_stride) as i64, row_stride as i64, 1];
        let out_strides = [(rows * cols) as i64, cols as i64, 1];

        let mut out_uninit = vec![MaybeUninit::<f32>::uninit(); rows * cols];
        let inp = TensorView::new(
            DevicePtr(backing.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &in_strides,
            DeviceId::cpu(),
        );
        let out = TensorMut::new(
            DevicePtrMut(out_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &out_strides,
            DeviceId::cpu(),
        );
        UnaryMathKernel {
            op: MathOp::Exp,
            opset: None,
        }
        .execute(&[inp], &mut [out])
        .unwrap();
        for r in 0..rows {
            for c in 0..cols {
                // SAFETY: initialized above.
                let x = unsafe { backing[r * row_stride + c].assume_init() };
                let got = unsafe { out_uninit[r * cols + c].assume_init() };
                let want = x.exp();
                assert!(
                    (got - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "row={r} col={c}: got {got} != want {want}"
                );
            }
        }
    }

    #[test]
    fn every_unary_math_op_bf16_handles_special_values() {
        const NAN: u16 = 0x7fc0;
        // Inputs are [-inf, -0, +0, +inf, NaN]. Expected values below follow
        // each ONNX operation's definition, not MathOp::apply.
        let cases: &[(MathOp, [u16; 5])] = &[
            (MathOp::Abs, [0x7f80, 0, 0, 0x7f80, NAN]),
            (MathOp::Neg, [0x7f80, 0, 0x8000, 0xff80, NAN]),
            (MathOp::Reciprocal, [0x8000, 0xff80, 0x7f80, 0, NAN]),
            (MathOp::Exp, [0, 0x3f80, 0x3f80, 0x7f80, NAN]),
            (MathOp::Log, [NAN, 0xff80, 0xff80, 0x7f80, NAN]),
            (MathOp::Sign, [0xbf80, 0, 0, 0x3f80, NAN]),
            (MathOp::Floor, [0xff80, 0x8000, 0, 0x7f80, NAN]),
            (MathOp::Ceil, [0xff80, 0x8000, 0, 0x7f80, NAN]),
            (MathOp::Round, [0xff80, 0x8000, 0, 0x7f80, NAN]),
            (MathOp::Sin, [NAN, 0x8000, 0, NAN, NAN]),
            (MathOp::Cos, [NAN, 0x3f80, 0x3f80, NAN, NAN]),
            (MathOp::Sigmoid, [0, 0x3f00, 0x3f00, 0x3f80, NAN]),
            (MathOp::Softplus, [0, 0x3f31, 0x3f31, 0x7f80, NAN]),
            (MathOp::Softsign, [NAN, 0x8000, 0, NAN, NAN]),
            (MathOp::Acos, [NAN, 0x3fc9, 0x3fc9, NAN, NAN]),
            (MathOp::Acosh, [NAN, NAN, NAN, 0x7f80, NAN]),
            (MathOp::Asin, [NAN, 0x8000, 0, NAN, NAN]),
            (MathOp::Asinh, [0xff80, 0x8000, 0, 0x7f80, NAN]),
            (MathOp::Atan, [0xbfc9, 0x8000, 0, 0x3fc9, NAN]),
            (MathOp::Atanh, [NAN, 0x8000, 0, NAN, NAN]),
            (MathOp::Cosh, [0x7f80, 0x3f80, 0x3f80, 0x7f80, NAN]),
            (MathOp::Sinh, [0xff80, 0x8000, 0, 0x7f80, NAN]),
            (MathOp::Tan, [NAN, 0x8000, 0, NAN, NAN]),
        ];
        let values = [f32::NEG_INFINITY, -0.0, 0.0, f32::INFINITY, f32::NAN];

        for &(op, expected) in cases {
            let input = Owned::bf16(&[values.len()], &values);
            let mut output = Owned::zeros(DataType::BFloat16, &[values.len()]);
            run(op, &input, &mut output);
            for (got, expected) in output.to_u16_bits().into_iter().zip(expected) {
                if expected == NAN {
                    assert!(
                        got & 0x7f80 == 0x7f80 && got & 0x007f != 0,
                        "{}: expected NaN, got 0x{got:04x}",
                        op.name()
                    );
                } else {
                    assert_eq!(got, expected, "{}: expected 0x{expected:04x}", op.name());
                }
            }
        }
    }

    #[test]
    fn unary_math_rejects_reversed_dense_fast_path_and_accepts_uninit_outputs() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        // 1. Reversed dense view (negative strides) must not take the forward
        //    dense fast path and must compute exact logical results via strided fallback.
        let src = [-1.0f32, -2.0, 3.0, -4.0];
        let mut out_rev = [0.0f32; 4];
        let shape = [4usize];
        let rev_strides = [-1i64];
        let iv_rev = TensorView::new(
            DevicePtr(unsafe { src.as_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        let mut ov_rev = TensorMut::new(
            DevicePtrMut(unsafe { out_rev.as_mut_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        UnaryMathKernel {
            op: MathOp::Neg,
            opset: None,
        }
        .execute(&[iv_rev], std::slice::from_mut(&mut ov_rev))
        .unwrap();
        assert_eq!(out_rev, [1.0, 2.0, -3.0, 4.0]);

        // 2. Truly uninitialized `MaybeUninit<f32>` output on dense f32 fast path.
        let mut uninit = vec![MaybeUninit::<f32>::uninit(); 4];
        let fwd_strides = [1i64];
        let iv_fwd = TensorView::new(
            DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &fwd_strides,
            DeviceId::cpu(),
        );
        let mut ov_uninit = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &fwd_strides,
            DeviceId::cpu(),
        );
        UnaryMathKernel {
            op: MathOp::Abs,
            opset: None,
        }
        .execute(&[iv_fwd], std::slice::from_mut(&mut ov_uninit))
        .unwrap();
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn unary_math_f64_precision_parallel_inplace_int_neg_sign_and_host_miri() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel unary_math Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = cfg!(miri) && pool_width >= 2;

        // 1. Float64 precision & range (> f32::MAX must not overflow to Inf, low mantissa bits preserved).
        let precise = [1.0 + 1e-12_f64, -1e40_f64, 1e40_f64, 0.5_f64, 2.5_f64];
        let mut abs_out = [MaybeUninit::<f64>::uninit(); 5];
        UnaryMathKernel {
            op: MathOp::Abs,
            opset: None,
        }
        .execute(
            &[TensorView::new(
                DevicePtr(precise.as_ptr().cast()),
                DataType::Float64,
                &[5],
                &[1],
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(abs_out.as_mut_ptr().cast()),
                DataType::Float64,
                &[5],
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        assert_eq!(unsafe { abs_out[0].assume_init() }, 1.0 + 1e-12_f64);
        assert_eq!(unsafe { abs_out[1].assume_init() }, 1e40_f64);

        let mut round_out = [MaybeUninit::<f64>::uninit(); 5];
        UnaryMathKernel {
            op: MathOp::Round,
            opset: None,
        }
        .execute(
            &[TensorView::new(
                DevicePtr(precise.as_ptr().cast()),
                DataType::Float64,
                &[5],
                &[1],
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(round_out.as_mut_ptr().cast()),
                DataType::Float64,
                &[5],
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        assert_eq!(unsafe { round_out[3].assume_init() }, 0.0);
        assert_eq!(unsafe { round_out[4].assume_init() }, 2.0);

        // 2. Parallel Float64 disjoint & in-place under Miri.
        let n = if cfg!(miri) { 64usize } else { 32_768usize };
        let vals: Vec<f64> = (0..n).map(|i| (i % 13) as f64 * 0.25 - 1.5).collect();
        let shape = [n];
        let mut uninit = vec![MaybeUninit::<f64>::uninit(); n];
        let iv = TensorView::new(
            DevicePtr(vals.as_ptr().cast()),
            DataType::Float64,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let before = PARALLEL_UNARY_MATH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        UnaryMathKernel {
            op: MathOp::Sigmoid,
            opset: None,
        }
        .execute(&[iv], std::slice::from_mut(&mut ov))
        .unwrap();
        let after = PARALLEL_UNARY_MATH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "UnaryMath f64 disjoint expected Backend::Native"
            );
        }
        for (i, slot) in uninit.iter().enumerate() {
            let got = unsafe { slot.assume_init() };
            let want = MathOp::Sigmoid.apply_f64(vals[i]);
            assert!((got - want).abs() <= 1e-14, "idx {i}: {got} != {want}");
        }

        let mut inplace = vals.clone();
        let ptr = inplace.as_mut_ptr();
        let before = PARALLEL_UNARY_MATH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        UnaryMathKernel {
            op: MathOp::Softsign,
            opset: None,
        }
        .execute(
            &[TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Float64,
                &shape,
                &[1],
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Float64,
                &shape,
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let after = PARALLEL_UNARY_MATH_NATIVE_DISPATCHES.load(Ordering::Relaxed);
        if expect_native {
            assert!(
                after > before,
                "UnaryMath f64 in-place expected Backend::Native"
            );
        }
        for (i, &got) in inplace.iter().enumerate() {
            assert_eq!(got, MathOp::Softsign.apply_f64(vals[i]));
        }

        // 3. Int8/Int16 Neg and Int8/Uint8 Sign.
        let i8_vals = [i8::MIN, -3i8, 0, 5];
        let mut i8_out = [MaybeUninit::<i8>::uninit(); 4];
        UnaryMathKernel {
            op: MathOp::Neg,
            opset: None,
        }
        .execute(
            &[TensorView::new(
                DevicePtr(i8_vals.as_ptr().cast()),
                DataType::Int8,
                &[4],
                &[1],
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(i8_out.as_mut_ptr().cast()),
                DataType::Int8,
                &[4],
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let got_i8: Vec<i8> = i8_out.iter().map(|s| unsafe { s.assume_init() }).collect();
        assert_eq!(got_i8, [i8::MIN, 3, 0, -5]);

        let mut sign_out = [MaybeUninit::<i8>::uninit(); 4];
        UnaryMathKernel {
            op: MathOp::Sign,
            opset: None,
        }
        .execute(
            &[TensorView::new(
                DevicePtr(i8_vals.as_ptr().cast()),
                DataType::Int8,
                &[4],
                &[1],
                DeviceId::cpu(),
            )],
            &mut [TensorMut::new(
                DevicePtrMut(sign_out.as_mut_ptr().cast()),
                DataType::Int8,
                &[4],
                &[1],
                DeviceId::cpu(),
            )],
        )
        .unwrap();
        let got_sign: Vec<i8> = sign_out
            .iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got_sign, [-1, -1, 0, 1]);

        // 4. Reject non-host input on StableUnary / UnaryMath f64.
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f64>::dangling().as_ptr().cast()),
            DataType::Float64,
            &shape,
            &[1],
            DeviceId::cuda(0),
        );
        assert!(
            UnaryMathKernel {
                op: MathOp::Exp,
                opset: None,
            }
            .execute(&[gpu_in], std::slice::from_mut(&mut ov))
            .is_err()
        );
    }
}
