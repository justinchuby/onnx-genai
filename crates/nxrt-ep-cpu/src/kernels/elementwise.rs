//! Elementwise f32 kernels (`docs/architecture/ORT2.md` §4.4).
//!
//! Two tight families share this module because they share the same dense-f32
//! read/write plumbing:
//!
//! * **Binary broadcasting** — `Sub`, `Mul`, `Div`, `Mod`, `Pow`, and the variadic
//!   `Min`. Each reuses [`broadcast_apply`](super::add::broadcast_apply) (the
//!   numpy right-alignment / size-1 broadcast machinery Add already defines) so
//!   broadcasting semantics stay identical across every binary op.
//! * **Unary** — `Sqrt`, `Erf`, `Tanh`: a straight per-element map.
//!
//! Numerics target ONNX/NumPy exactly. `Erf` has no `std` intrinsic: on
//! AVX2+FMA it runs the ported MLAS polynomial in `kernels::simd_activations`
//! (what ORT's own CPU kernel evaluates), and everywhere else the pure-Rust
//! `libm::erf` (the correctly-rounded Sun/FreeBSD algorithm), keeping the crate
//! FFI-free (libm is pure Rust, no `cc`).

use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::modulo::ModMode;
use nxrt_ir::{DataType, Node};
use std::mem::MaybeUninit;

use super::add::{broadcast_apply, require_same_dtype};
use super::check_arity;
use super::simd_activations;
use crate::dtype::{NumericElem, to_dense, to_dense_f32_widen, unsupported_dtype, write_dense};
use crate::strided::numel;
use crate::{dispatch_arith, dispatch_float};
use nxrt_ep_ops::arithmetic::{ComputeDomain, ModDomain};

/// The combining operation for a binary elementwise kernel.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BinOp {
    Sub,
    Mul,
    Div,
    Pow,
    /// Variadic minimum (ONNX `Min` accepts 1..N inputs).
    Min,
    /// Variadic maximum (ONNX `Max` accepts 1..N inputs).
    Max,
    /// Variadic sum (ONNX `Sum` accepts 1..N inputs).
    Sum,
    /// Variadic arithmetic mean (ONNX `Mean` accepts 1..N inputs).
    Mean,
}

impl BinOp {
    fn name(self) -> &'static str {
        match self {
            BinOp::Sub => "Sub",
            BinOp::Mul => "Mul",
            BinOp::Div => "Div",
            BinOp::Pow => "Pow",
            BinOp::Min => "Min",
            BinOp::Max => "Max",
            BinOp::Sum => "Sum",
            BinOp::Mean => "Mean",
        }
    }

    /// Fold `acc` (accumulated left value) with a new operand `v`, in the
    /// element's compute domain. NaN-propagation for `Min`/`Max` and integer
    /// wrapping/divide semantics live in [`ComputeDomain`], so this stays a thin
    /// dtype-generic dispatch.
    fn apply<C: ComputeDomain>(self, acc: C, v: C) -> C {
        match self {
            BinOp::Sub => acc.c_sub(v),
            BinOp::Mul => acc.c_mul(v),
            BinOp::Div => acc.c_div(v),
            BinOp::Pow => acc.c_pow(v),
            BinOp::Min => acc.c_min(v),
            BinOp::Max => acc.c_max(v),
            BinOp::Sum | BinOp::Mean => acc.c_add(v),
        }
    }
}

/// Resolve a [`BinOp`] to a monomorphised combiner **once**, outside the hot
/// loop. Every arm binds `$fold` to a closure over `C: ComputeDomain` and
/// evaluates `$body`.
macro_rules! dispatch_binop {
    ($op:expr, $fold:ident => $body:expr) => {
        match $op {
            BinOp::Sub => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_sub(b);
                $body
            }
            BinOp::Mul => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_mul(b);
                $body
            }
            BinOp::Div => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_div(b);
                $body
            }
            BinOp::Pow => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_pow(b);
                $body
            }
            BinOp::Min => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_min(b);
                $body
            }
            BinOp::Max => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_max(b);
                $body
            }
            BinOp::Sum | BinOp::Mean => {
                let $fold = |a: <T as NumericElem>::Acc, b| a.c_add(b);
                $body
            }
        }
    };
}

/// A stateless binary/variadic elementwise kernel.
pub struct BinaryKernel {
    op: BinOp,
    /// Structural FLOPs (one op per broadcast output element) when the input
    /// shapes were static at build time; `None` otherwise (issue #995 — never
    /// fabricated).
    flops: Option<u64>,
}

macro_rules! binary_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory (no attributes).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(BinaryKernel {
                    op: $variant,
                    flops: super::flops::elementwise_flops(shapes),
                }))
            }
        }
    };
}

binary_factory!(SubFactory, BinOp::Sub);
binary_factory!(MulFactory, BinOp::Mul);
binary_factory!(DivFactory, BinOp::Div);
binary_factory!(PowFactory, BinOp::Pow);
binary_factory!(MinFactory, BinOp::Min);
binary_factory!(MaxFactory, BinOp::Max);
binary_factory!(SumFactory, BinOp::Sum);
binary_factory!(MeanFactory, BinOp::Mean);

/// Factory for ONNX `Mod`, carrying its `fmod` semantic selector.
pub struct ModFactory {
    pub since_version: u64,
}

impl KernelFactory for ModFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mode = ModMode::parse(node)
            .map_err(|reason| EpError::KernelFailed(format!("Mod: {reason}")))?;
        Ok(Box::new(ModKernel {
            mode,
            since_version: self.since_version,
        }))
    }
}

/// ONNX `Mod`: floor or truncating remainder, with float floor added in opset 28.
pub struct ModKernel {
    mode: ModMode,
    since_version: u64,
}

impl Kernel for ModKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Mod", inputs, outputs, 2, 2, 1)?;
        self.mode
            .validate_dtype(self.since_version, inputs[0].dtype)
            .map_err(|reason| EpError::KernelFailed(format!("Mod: {reason}")))?;
        dispatch_arith!(inputs[0].dtype, "Mod", T => {
            match self.mode {
                ModMode::Floor => mod_typed::<T, true>(inputs, outputs),
                ModMode::Trunc => mod_typed::<T, false>(inputs, outputs),
            }
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn mod_typed<T: NumericElem, const FLOOR: bool>(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()>
where
    T::Acc: ModDomain,
{
    require_same_dtype("Mod", &inputs[1], T::DTYPE)?;
    let lhs = to_dense::<T>(&inputs[0])?;
    let rhs = to_dense::<T>(&inputs[1])?;
    let out_shape = outputs[0].shape.to_vec();
    let mut acc = vec![T::Acc::default(); numel(&out_shape)];
    broadcast_apply(&lhs, inputs[0].shape, &out_shape, |i, value| {
        acc[i] = value.to_acc()
    })?;
    broadcast_apply(&rhs, inputs[1].shape, &out_shape, |i, divisor| {
        acc[i] = acc[i].remainder::<FLOOR>(divisor.to_acc())
    })?;
    let out = acc.into_iter().map(T::from_acc).collect::<Vec<_>>();
    write_dense::<T>(&mut outputs[0], &out)
}

impl Kernel for BinaryKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        // Min/Max/Sum/Mean are variadic (1..N); the rest are strictly binary.
        let (min_in, max_in) = match self.op {
            BinOp::Min | BinOp::Max | BinOp::Sum | BinOp::Mean => (1, usize::MAX),
            _ => (2, 2),
        };
        check_arity(self.op.name(), inputs, outputs, min_in, max_in, 1)?;
        let op = self.op;
        if op == BinOp::Mul {
            crate::trace::record_kernel_metrics(inputs, outputs, || {
                (outputs[0].numel() as u64).saturating_mul(inputs.len().saturating_sub(1) as u64)
            });
        }
        if matches!(op, BinOp::Sub | BinOp::Mul | BinOp::Div)
            && (binary_contiguous(op, inputs, &mut outputs[0])
                || binary_broadcast_contiguous(op, inputs, &mut outputs[0]))
        {
            return Ok(());
        }
        match op {
            BinOp::Pow => {
                dispatch_arith!(inputs[0].dtype, op.name(), T => pow_typed::<T>(inputs, outputs))
            }
            BinOp::Sum | BinOp::Mean => {
                dispatch_float!(inputs[0].dtype, op.name(), T => binary_typed::<T>(op, inputs, outputs))
            }
            _ => {
                dispatch_arith!(inputs[0].dtype, op.name(), T => binary_typed::<T>(op, inputs, outputs))
            }
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

#[inline]
fn has_negative_stride(shape: &[usize], strides: &[i64]) -> bool {
    shape
        .iter()
        .zip(strides)
        .any(|(&dim, &stride)| dim > 1 && stride < 0)
}

#[inline]
fn checked_host_byte_range(
    ptr: *const u8,
    elements: usize,
    elem_size: usize,
) -> Option<core::ops::Range<usize>> {
    let bytes = elements.checked_mul(elem_size)?;
    let start = ptr as usize;
    let end = start.checked_add(bytes)?;
    Some(start..end)
}

#[inline]
fn float_dtype_layout(dtype: DataType) -> Option<(usize, usize)> {
    match dtype {
        DataType::Float32 => Some((size_of::<f32>(), align_of::<f32>())),
        DataType::Float64 => Some((size_of::<f64>(), align_of::<f64>())),
        DataType::Float16 => Some((size_of::<half::f16>(), align_of::<half::f16>())),
        DataType::BFloat16 => Some((size_of::<half::bf16>(), align_of::<half::bf16>())),
        _ => None,
    }
}

#[inline]
fn ptr_valid_for_nonempty(ptr: *const u8, align: usize) -> bool {
    !ptr.is_null() && (ptr as usize).is_multiple_of(align)
}

/// Evaluate equal-shape Float32 operands directly into dense output.
/// Accept padded rows and at most one dense matrix transpose, avoiding
/// the input copies and accumulator of the general broadcast path.
fn binary_row_strided_f32(op: BinOp, inputs: &[TensorView], output: &mut TensorMut) -> bool {
    if output.dtype != DataType::Float32
        || inputs.len() != 2
        || inputs[0].dtype != DataType::Float32
        || inputs[1].dtype != DataType::Float32
        || inputs[0].shape != output.shape
        || inputs[1].shape != output.shape
        || !output.device.is_host_accessible()
        || !inputs[0].device.is_host_accessible()
        || !inputs[1].device.is_host_accessible()
        || output.validate().is_err()
        || inputs[0].validate().is_err()
        || inputs[1].validate().is_err()
        || !output.is_contiguous()
        || !matches!(op, BinOp::Sum | BinOp::Sub | BinOp::Mul | BinOp::Div)
    {
        return false;
    }
    let n = output.numel();
    if n == 0 {
        return true;
    }
    let layout = |v: &TensorView<'_>| {
        if let Some(row) = crate::strided::row_strided_layout(v.shape, v.strides) {
            return Some((row, false));
        }
        // A dense matrix transpose occupies the same span as a compact
        // row-major matrix. Only the read order differs. Never flatten
        // across a batch of independent transposes.
        let [prefix @ .., rows, cols] = v.shape else {
            return None;
        };
        let [.., 1, pitch] = v.strides else {
            return None;
        };
        (prefix.iter().all(|&d| d == 1) && usize::try_from(*pitch).ok()? == *rows)
            .then_some(((*rows, *cols, *cols), true))
    };
    let (Some(((r0, c0, s0), left_t)), Some(((r1, c1, s1), right_t))) =
        (layout(&inputs[0]), layout(&inputs[1]))
    else {
        return false;
    };
    if left_t && right_t {
        return false;
    }
    // Align row/col splits: if one operand is fully contiguous (r==1) and the
    // other has r>1 rows of width c, reinterpret the contiguous one as (r, c, c).
    let (rows, cols, lhs_stride, rhs_stride) = if r0 == r1 && c0 == c1 {
        (r0, c0, s0, s1)
    } else if r0 == 1 && r1 * c1 == c0 {
        (r1, c1, c1, s1)
    } else if r1 == 1 && r0 * c0 == c1 {
        (r0, c0, s0, c0)
    } else {
        return false;
    };
    let lhs_ptr = inputs[0].data_ptr::<f32>();
    let rhs_ptr = inputs[1].data_ptr::<f32>();
    let out_ptr = output.data_ptr_mut::<f32>();
    let elem_align = std::mem::align_of::<f32>();
    if !ptr_valid_for_nonempty(lhs_ptr.cast(), elem_align)
        || !ptr_valid_for_nonempty(rhs_ptr.cast(), elem_align)
        || !ptr_valid_for_nonempty(out_ptr.cast_const().cast(), elem_align)
    {
        return false;
    }
    let span_elems = |stride: usize| {
        rows.checked_sub(1)
            .and_then(|r| r.checked_mul(stride))
            .and_then(|off| off.checked_add(cols))
    };
    let Some(lhs_span) = span_elems(lhs_stride) else {
        return false;
    };
    let Some(rhs_span) = span_elems(rhs_stride) else {
        return false;
    };
    let elem_size = std::mem::size_of::<f32>();
    let Some(out_range) = checked_host_byte_range(out_ptr.cast_const().cast(), n, elem_size) else {
        return false;
    };
    let Some(lhs_range) = checked_host_byte_range(lhs_ptr.cast(), lhs_span, elem_size) else {
        return false;
    };
    let Some(rhs_range) = checked_host_byte_range(rhs_ptr.cast(), rhs_span, elem_size) else {
        return false;
    };
    if (out_range.start < lhs_range.end && lhs_range.start < out_range.end)
        || (out_range.start < rhs_range.end && rhs_range.start < out_range.end)
    {
        return false;
    }
    let lhs_sync = crate::strided::SyncConstPtr(lhs_ptr);
    let rhs_sync = crate::strided::SyncConstPtr(rhs_ptr);
    // SAFETY: `output` is a validated contiguous aligned Host Float32 buffer of
    // `n = rows * cols` elements disjoint from both input spans.
    let out_uninit =
        unsafe { std::slice::from_raw_parts_mut(out_ptr.cast::<MaybeUninit<f32>>(), n) };
    let run_chunk = |first_row: usize, dst_run: &mut [MaybeUninit<f32>]| {
        let lhs_base = lhs_sync;
        let rhs_base = rhs_sync;
        for (rel_r, out) in dst_run.chunks_exact_mut(cols).enumerate() {
            let r = first_row + rel_r;
            if left_t || right_t {
                let (matrix, other, stride) = if left_t {
                    (lhs_base, rhs_base, rhs_stride)
                } else {
                    (rhs_base, lhs_base, lhs_stride)
                };
                // SAFETY: the transpose is dense with exactly n elements.
                // Read just one logical row of the other input, excluding
                // any padding. Both spans are disjoint from the output.
                let transposed = unsafe { std::slice::from_raw_parts(matrix.0, n) };
                let row = unsafe { std::slice::from_raw_parts(other.0.add(r * stride), cols) };
                for ((dst, &x), column) in
                    out.iter_mut().zip(row).zip(transposed.chunks_exact(rows))
                {
                    let y = column[r];
                    dst.write(if left_t {
                        op.apply(y, x)
                    } else {
                        op.apply(x, y)
                    });
                }
                continue;
            }
            // SAFETY: disjoint non-overlapping host f32 rows verified above; never
            // forms a slice over inter-row padding gaps.
            let lhs = unsafe { std::slice::from_raw_parts(lhs_base.0.add(r * lhs_stride), cols) };
            let rhs = unsafe { std::slice::from_raw_parts(rhs_base.0.add(r * rhs_stride), cols) };
            match op {
                BinOp::Sum => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a + b);
                    }
                }
                BinOp::Sub => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a - b);
                    }
                }
                BinOp::Mul => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a * b);
                    }
                }
                BinOp::Div => {
                    for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                        o.write(a / b);
                    }
                }
                _ => unreachable!("binary_row_strided_f32 only runs on Sum/Sub/Mul/Div"),
            }
        }
    };
    #[cfg(not(miri))]
    if rows > 1
        && n >= 65_536
        && !crate::task_runtime::in_task()
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        let grain = (16_384 / cols.max(1)).max(1);
        crate::task_runtime::chunk_runs_mut(out_uninit, cols, grain, run_chunk);
        return true;
    }
    run_chunk(0, out_uninit);
    true
}

/// Byte-identical to the general path: each element uses the same
/// `to_acc`/`from_acc` rounding and the same [`BinOp::apply`] combiner. Covers
/// every numeric dtype (f16/bf16 previously fell to the slow path since the old
/// fast path was f32-only).
fn binary_contiguous(op: BinOp, inputs: &[TensorView], output: &mut TensorMut) -> bool {
    let Some((elem_size, elem_align)) = float_dtype_layout(output.dtype) else {
        return false;
    };
    if inputs.len() != 2
        || inputs[0].dtype != output.dtype
        || inputs[1].dtype != output.dtype
        || inputs[0].shape != output.shape
        || inputs[1].shape != output.shape
        || !output.device.is_host_accessible()
        || !inputs[0].device.is_host_accessible()
        || !inputs[1].device.is_host_accessible()
        || output.validate().is_err()
        || inputs[0].validate().is_err()
        || inputs[1].validate().is_err()
    {
        return false;
    }
    let same_dense =
        crate::strided::strides_match_nonunit(output.shape, inputs[0].strides, output.strides)
            && crate::strided::strides_match_nonunit(
                output.shape,
                inputs[1].strides,
                output.strides,
            )
            && nxrt_ir::is_dense(output.shape, output.strides)
            && !has_negative_stride(output.shape, output.strides);
    if !same_dense {
        return binary_row_strided_f32(op, inputs, output);
    }

    let n = output.numel();
    if n == 0 {
        return true;
    }
    let output_ptr = output.data_ptr_mut::<u8>();
    if !ptr_valid_for_nonempty(output_ptr.cast_const(), elem_align) {
        return false;
    }
    let Some(output_range) = checked_host_byte_range(output_ptr.cast_const(), n, elem_size) else {
        return false;
    };
    // Exact-start overlap (`input_start == output_start`) is safe for
    // elementwise loops because element `i` is read before `out[i]` is written;
    // reject only partial overlaps.
    let mut exact_alias = false;
    for input in inputs {
        let input_ptr = input.data_ptr::<u8>();
        if !ptr_valid_for_nonempty(input_ptr, elem_align) {
            return false;
        }
        let Some(input_range) = checked_host_byte_range(input_ptr, n, elem_size) else {
            return false;
        };
        if output_range.start < input_range.end && input_range.start < output_range.end {
            if input_range.start == output_range.start {
                exact_alias = true;
            } else {
                return false;
            }
        }
    }

    match output.dtype {
        DataType::Float32 => binary_contiguous_typed::<f32>(op, inputs, output, n, exact_alias),
        DataType::Float64 => binary_contiguous_typed::<f64>(op, inputs, output, n, exact_alias),
        DataType::Float16 => {
            binary_contiguous_typed::<half::f16>(op, inputs, output, n, exact_alias)
        }
        DataType::BFloat16 => {
            binary_contiguous_typed::<half::bf16>(op, inputs, output, n, exact_alias)
        }
        _ => return false,
    }
    true
}

fn binary_contiguous_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    exact_alias: bool,
) {
    // Parallelize large contiguous elementwise ops (e.g. prefill residual Add /
    // SwiGLU Mul over `[512, 2048]` = 1M f32s) across `task_runtime` workers so
    // DRAM-bound binary ops saturate multi-channel memory bandwidth instead of
    // stalling on one core. Each `[start..end)` sub-range reads `lhs[i], rhs[i]`
    // and writes `out[i]` strictly disjointly (safe even under exact-start alias).
    {
        const PARALLEL_THRESHOLD: usize = 65_536;
        const MIN_GRAIN: usize = 16_384;
        if n >= PARALLEL_THRESHOLD
            && std::mem::size_of::<T>() == std::mem::size_of::<f32>()
            && output.dtype == DataType::Float32
            && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
            && crate::task_runtime::can_parallelize()
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let lhs_base = crate::strided::SyncConstPtr(inputs[0].data_ptr::<f32>());
            let rhs_base = crate::strided::SyncConstPtr(inputs[1].data_ptr::<f32>());
            let out_base = crate::strided::SyncMutPtr(output.data_ptr_mut::<f32>());
            crate::task_runtime::for_each_range(n, MIN_GRAIN, |start, end| {
                let len = end - start;
                // SAFETY: caller verified forward dense aligned Host Float32
                // buffers of `n` elements and any aliasing is exact-start
                // (`ptr == out_ptr`), so disjoint `[start..end)` ranges never race.
                let lhs_p = unsafe { lhs_base.as_ptr().add(start) };
                let rhs_p = unsafe { rhs_base.as_ptr().add(start) };
                let out_p = unsafe { out_base.as_ptr().add(start) };
                if exact_alias {
                    match op {
                        BinOp::Sum => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) + *rhs_p.add(i)) };
                            }
                        }
                        BinOp::Sub => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) - *rhs_p.add(i)) };
                            }
                        }
                        BinOp::Mul => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) * *rhs_p.add(i)) };
                            }
                        }
                        BinOp::Div => {
                            for i in 0..len {
                                unsafe { out_p.add(i).write(*lhs_p.add(i) / *rhs_p.add(i)) };
                            }
                        }
                        _ => unreachable!("binary_contiguous only runs on Sum/Sub/Mul/Div"),
                    }
                } else {
                    let lhs = unsafe { std::slice::from_raw_parts(lhs_p, len) };
                    let rhs = unsafe { std::slice::from_raw_parts(rhs_p, len) };
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(out_p.cast::<MaybeUninit<f32>>(), len)
                    };
                    match op {
                        BinOp::Sum => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a + b);
                            }
                        }
                        BinOp::Sub => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a - b);
                            }
                        }
                        BinOp::Mul => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a * b);
                            }
                        }
                        BinOp::Div => {
                            for ((o, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
                                o.write(a / b);
                            }
                        }
                        _ => unreachable!("binary_contiguous only runs on Sum/Sub/Mul/Div"),
                    }
                }
            });
            return;
        }
    }

    if exact_alias {
        let lhs_ptr = inputs[0].data_ptr::<T>();
        let rhs_ptr = inputs[1].data_ptr::<T>();
        let out_ptr = output.data_ptr_mut::<T>();
        // SAFETY: caller proved forward dense aligned shapes spanning `n` `T`s and
        // any overlap is exact-start (`ptr == out_ptr`), so reading element `i`
        // before writing `out_ptr.add(i)` is race- and alias-free without
        // forming overlapping Rust references.
        dispatch_binop!(op, fold => {
            for i in 0..n {
                unsafe {
                    let a = (*lhs_ptr.add(i)).to_acc();
                    let b = (*rhs_ptr.add(i)).to_acc();
                    out_ptr.add(i).write(T::from_acc(fold(a, b)));
                }
            }
        });
        return;
    }
    // SAFETY: the caller proved forward dense aligned shapes (each pointer spans
    // `n` `T`s), matching dtypes, and no output/input aliasing. Writing through
    // `&mut [MaybeUninit<T>]` stays sound on uninitialized `HostAllocator` outputs.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), n) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), n) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    if try_half_binary_uninit::<T>(op, lhs, rhs, out) {
        return;
    }
    // Same reason as `binary_broadcast_typed`: resolve the combiner once so the
    // element loop is a single arithmetic op and can vectorise.
    dispatch_binop!(op, fold => {
        for ((out, &lhs), &rhs) in out.iter_mut().zip(lhs).zip(rhs) {
            out.write(T::from_acc(fold(lhs.to_acc(), rhs.to_acc())));
        }
    });
}

/// Elements converted per staged pass when a 16-bit float binary op runs
/// through the `f32` compute domain. The two `f32` staging buffers of this
/// length are 8 KiB total, so a pass stays resident in L1 next to the 16-bit
/// chunks. Matches `HALF_STAGE_CHUNK` in `dense_elementwise`, which stages the
/// unary paths the same way.
///
/// Only the x86 and aarch64 staging paths consume this; on other targets
/// `try_half_binary` declines unconditionally and the constant would be dead code.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
const HALF_STAGE_CHUNK: usize = 1024;

/// The two 16-bit float storages whose `NumericElem::Acc` is `f32`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum HalfKind {
    F16,
    Bf16,
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
impl HalfKind {
    fn available(self) -> bool {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            match self {
                HalfKind::F16 => crate::dtype::f16c::available(),
                HalfKind::Bf16 => crate::dtype::bf16x::available(),
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match self {
                // `neon_f16_*` uses inline `asm!("fcvtl"/"fcvtn")`, which Miri
                // cannot execute; base NEON BF16 uses pure intrinsics and runs
                // everywhere including Miri.
                HalfKind::F16 => cfg!(not(miri)),
                HalfKind::Bf16 => true,
            }
        }
    }

    /// Bulk equivalent of `NumericElem::to_acc` (`<half>::to_f32`).
    ///
    /// # Safety
    /// [`HalfKind::available`] must hold for `self`; `src.len() == dst.len()`.
    #[inline]
    unsafe fn widen(self, src: &[u16], dst: &mut [f32]) {
        debug_assert_eq!(src.len(), dst.len());
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            match self {
                HalfKind::F16 => crate::dtype::f16c::widen(src, dst),
                // `widen_quieting`, not `widen`: `to_acc` is `bf16::to_f32`,
                // which quiets a signalling NaN, and the fallback this replaces
                // would too.
                HalfKind::Bf16 => crate::dtype::bf16x::widen_quieting(src, dst),
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            match self {
                HalfKind::F16 => {
                    #[cfg(not(miri))]
                    {
                        crate::dtype::widen_f16_slice_into(src, dst);
                    }
                    #[cfg(miri)]
                    {
                        let _ = (src, dst);
                        unreachable!("HalfKind::F16::available() is false under Miri");
                    }
                }
                HalfKind::Bf16 => crate::dtype::widen_bf16_slice_quieting_into(src, dst),
            }
        }
    }

    /// Bulk equivalent of `NumericElem::from_acc` (`<half>::from_f32`), writing
    /// through a raw `*mut u16` so uninitialized `HostAllocator` buffers stay sound.
    ///
    /// # Safety
    /// [`HalfKind::available`] must hold for `self`; `dst` must point to at
    /// least `src.len()` aligned, writable `u16` slots disjoint from `src`.
    #[inline]
    unsafe fn narrow_ptr(self, src: &[f32], dst: *mut u16) {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        unsafe {
            match self {
                HalfKind::F16 => crate::dtype::f16c::narrow_ptr(src, dst),
                HalfKind::Bf16 => crate::dtype::bf16x::narrow_ptr(src, dst),
            }
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            match self {
                HalfKind::F16 => {
                    #[cfg(not(miri))]
                    {
                        crate::dtype::narrow_f16_slice_into_ptr(src, dst);
                    }
                    #[cfg(miri)]
                    {
                        let _ = (src, dst);
                        unreachable!("HalfKind::F16::available() is false under Miri");
                    }
                }
                HalfKind::Bf16 => crate::dtype::narrow_bf16_slice_into_ptr(src, dst),
            }
        }
    }
}

/// How one operand of a staged 16-bit binary op maps onto the output.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
enum HalfSide<'a> {
    /// One element per output element, in output order; widened per chunk.
    Full(&'a [u16]),
    /// A single value, widened once and splatted.
    Splat(f32),
    /// A block repeated over the output, widened once up front so the repeat
    /// costs an `f32` copy per pass instead of a re-conversion.
    Block(Vec<f32>),
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
impl HalfSide<'_> {
    /// # Safety
    /// [`HalfKind::available`] must hold for `kind`.
    unsafe fn new(kind: HalfKind, src: &[u16], n: usize) -> HalfSide<'_> {
        if src.len() == n {
            HalfSide::Full(src)
        } else if src.len() == 1 {
            let mut v = [0.0f32];
            unsafe { kind.widen(src, &mut v) };
            HalfSide::Splat(v[0])
        } else {
            let mut block = vec![0.0f32; src.len()];
            unsafe { kind.widen(src, &mut block) };
            HalfSide::Block(block)
        }
    }

    /// Materialize `dst.len()` `f32` operand values starting at output element
    /// `offset`. Mirrors the `i % len` indexing of [`broadcast_loops`].
    ///
    /// # Safety
    /// [`HalfKind::available`] must hold for `kind`.
    #[inline]
    unsafe fn stage(&self, kind: HalfKind, offset: usize, dst: &mut [f32]) {
        match self {
            HalfSide::Full(src) => unsafe { kind.widen(&src[offset..offset + dst.len()], dst) },
            HalfSide::Splat(v) => dst.fill(*v),
            HalfSide::Block(block) => {
                let mut pos = offset % block.len();
                let mut written = 0;
                while written < dst.len() {
                    let take = (block.len() - pos).min(dst.len() - written);
                    dst[written..written + take].copy_from_slice(&block[pos..pos + take]);
                    written += take;
                    pos = 0;
                }
            }
        }
    }
}

/// Run a 16-bit float binary op by widening both operands to `f32` in bulk,
/// folding in the `f32` domain, and narrowing back.
///
/// This is not an approximation: `NumericElem::Acc` for `f16`/`bf16` is already
/// `f32`, so the scalar path this replaces computes exactly the same
/// `from_acc(fold(to_acc(a), to_acc(b)))`. The only change is that the two
/// conversions become vector instructions instead of the `half` crate's
/// software conversion, which is what made every 16-bit binary op ~12x slower
/// than ORT even after the dense walk was in place.
///
/// # Safety
/// [`HalfKind::available`] must hold for `kind`, and each of `lhs`/`rhs` must
/// have length `out.len()`, `1`, or a length that divides the output the same
/// way [`broadcast_loops`] assumes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn binary_half<T: NumericElem<Acc = f32>>(
    op: BinOp,
    kind: HalfKind,
    lhs: &[u16],
    rhs: &[u16],
    out: &mut [MaybeUninit<u16>],
) {
    let n = out.len();
    let (lhs, rhs) = unsafe { (HalfSide::new(kind, lhs, n), HalfSide::new(kind, rhs, n)) };
    // Two buffers, not three: the fold writes back over the left staging
    // buffer, so a pass touches 8 KiB instead of 12 KiB.
    let mut lbuf = [0.0f32; HALF_STAGE_CHUNK];
    let mut rbuf = [0.0f32; HALF_STAGE_CHUNK];
    dispatch_binop!(op, fold => {
        let mut offset = 0;
        while offset < n {
            let len = HALF_STAGE_CHUNK.min(n - offset);
            let lbuf = &mut lbuf[..len];
            match (&lhs, &rhs) {
                // `x op scalar` and `scalar op x`: the operand is a register
                // constant, so the pass is one widen, one arithmetic op and one
                // narrow with no second staging buffer touched at all. This is
                // the shape an inlined ONNX activation function emits.
                (HalfSide::Full(src), HalfSide::Splat(v)) => {
                    unsafe { kind.widen(&src[offset..offset + len], lbuf) };
                    let v = *v;
                    for a in lbuf.iter_mut() {
                        *a = fold(*a, v);
                    }
                }
                (HalfSide::Splat(v), HalfSide::Full(src)) => {
                    unsafe { kind.widen(&src[offset..offset + len], lbuf) };
                    let v = *v;
                    for b in lbuf.iter_mut() {
                        *b = fold(v, *b);
                    }
                }
                _ => {
                    let rbuf = &mut rbuf[..len];
                    unsafe {
                        lhs.stage(kind, offset, lbuf);
                        rhs.stage(kind, offset, rbuf);
                    }
                    for (a, &b) in lbuf.iter_mut().zip(rbuf.iter()) {
                        *a = fold(*a, b);
                    }
                }
            }
            unsafe {
                kind.narrow_ptr(lbuf, out[offset..offset + len].as_mut_ptr().cast::<u16>());
            }
            offset += len;
        }
    });
}

/// If `T` is a 16-bit float and the host has the bulk converters, run the op
/// through [`binary_half`] and report that it was handled.
///
/// Declines (returning `false`, leaving `out` untouched) for every other dtype
/// and on hosts without hardware bulk converters, so the scalar loops below
/// stay the portable fallback.
#[inline]
fn try_half_binary_uninit<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    {
        try_half_binary_simd::<T>(op, lhs, rhs, out)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (op, lhs, rhs, out);
        false
    }
}

#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn try_half_binary<T: NumericElem>(op: BinOp, lhs: &[T], rhs: &[T], out: &mut [T]) -> bool {
    // SAFETY: `MaybeUninit<T>` is `repr(transparent)` over `T`, and
    // `try_half_binary_uninit` writes only initialized `T` values when returning `true`.
    let out_uninit = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<T>>(), out.len())
    };
    try_half_binary_uninit::<T>(op, lhs, rhs, out_uninit)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn try_half_binary_simd<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
) -> bool {
    let kind = match T::DTYPE {
        DataType::Float16 => HalfKind::F16,
        DataType::BFloat16 => HalfKind::Bf16,
        _ => return false,
    };
    if !kind.available() {
        return false;
    }
    // A zero-length operand against a non-empty output would make the
    // repeat modulo in `HalfSide::stage` divide by zero. `dense_operand`
    // cannot produce that (a zero extent in an operand is a zero extent in
    // the output), but decline rather than rely on it.
    if (lhs.is_empty() || rhs.is_empty()) && !out.is_empty() {
        return false;
    }
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<u16>());
    debug_assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<u16>());
    // SAFETY: `T::DTYPE` pinned `T` to `half::f16`/`half::bf16`, each a
    // `#[repr(transparent)]` newtype over `u16`, so the reinterpretation is
    // layout-preserving and length-preserving. The three slices came from
    // the caller and keep their provenance and exclusivity here.
    let (lhs, rhs, out) = unsafe {
        (
            std::slice::from_raw_parts(lhs.as_ptr().cast::<u16>(), lhs.len()),
            std::slice::from_raw_parts(rhs.as_ptr().cast::<u16>(), rhs.len()),
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u16>>(), out.len()),
        )
    };
    // SAFETY: `available()` was just checked, and the operand lengths are
    // whatever the caller already proved valid for the scalar loops.
    unsafe {
        match kind {
            HalfKind::F16 => binary_half::<half::f16>(op, kind, lhs, rhs, out),
            HalfKind::Bf16 => binary_half::<half::bf16>(op, kind, lhs, rhs, out),
        }
    }
    true
}

/// Run a 16-bit float row-broadcast binary op (`[rows, inner] op [rows, 1]` or
/// `[rows, 1] op [rows, inner]`) in the `f32` compute domain using one
/// L1-resident staging buffer and zero heap allocation.
///
/// # Safety
/// [`HalfKind::available`] must hold for `kind`, and `full_u16.len() == out_u16.len() == row_u16.len() * inner`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
unsafe fn row_broadcast_half<T: NumericElem<Acc = f32>>(
    op: BinOp,
    kind: HalfKind,
    row_u16: &[u16],
    full_u16: &[u16],
    out_u16: &mut [MaybeUninit<u16>],
    inner: usize,
    lhs_is_row: bool,
) {
    let mut buf = [0.0f32; HALF_STAGE_CHUNK];
    let mut scalar = [0.0f32; 1];
    dispatch_binop!(op, fold => {
        for (r, (out_row, full_row)) in out_u16
            .chunks_exact_mut(inner)
            .zip(full_u16.chunks_exact(inner))
            .enumerate()
        {
            // SAFETY: caller guarantees `kind.available()`; lengths match (1 == 1).
            unsafe { kind.widen(&row_u16[r..r + 1], &mut scalar) };
            let s = scalar[0];
            for (out_chunk, full_chunk) in out_row
                .chunks_mut(HALF_STAGE_CHUNK)
                .zip(full_row.chunks(HALF_STAGE_CHUNK))
            {
                let len = full_chunk.len();
                let stage = &mut buf[..len];
                // SAFETY: caller guarantees `kind.available()`; lengths match (`len`).
                unsafe { kind.widen(full_chunk, stage) };
                if lhs_is_row {
                    for v in stage.iter_mut() {
                        *v = fold(s, *v);
                    }
                } else {
                    for v in stage.iter_mut() {
                        *v = fold(*v, s);
                    }
                }
                // SAFETY: caller guarantees `kind.available()`; lengths match (`len`).
                unsafe { kind.narrow_ptr(stage, out_chunk.as_mut_ptr().cast::<u16>()) };
            }
        }
    });
}

/// Staged 16-bit row-broadcast binary op (`[rows, inner] op [rows, 1]` or
/// `[rows, 1] op [rows, inner]`) using one L1-resident `f32` staging buffer
/// and zero heap allocation.
#[inline]
fn try_half_row_broadcast_uninit<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let kind = match T::DTYPE {
            DataType::Float16 => HalfKind::F16,
            DataType::BFloat16 => HalfKind::Bf16,
            _ => return false,
        };
        if !kind.available() {
            return false;
        }
        let Some(expected_n) = rows.checked_mul(inner) else {
            return false;
        };
        let (row_slice, full_slice) = if lhs_is_row { (lhs, rhs) } else { (rhs, lhs) };
        if row_slice.len() != rows || full_slice.len() != expected_n || out.len() != expected_n {
            return false;
        }
        debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<u16>());
        debug_assert_eq!(std::mem::align_of::<T>(), std::mem::align_of::<u16>());
        // SAFETY: `T::DTYPE` pinned `T` to `half::f16`/`half::bf16` (`#[repr(transparent)]` over `u16`).
        let (row_u16, full_u16, out_u16) = unsafe {
            (
                std::slice::from_raw_parts(row_slice.as_ptr().cast::<u16>(), row_slice.len()),
                std::slice::from_raw_parts(full_slice.as_ptr().cast::<u16>(), full_slice.len()),
                std::slice::from_raw_parts_mut(
                    out.as_mut_ptr().cast::<MaybeUninit<u16>>(),
                    out.len(),
                ),
            )
        };
        // SAFETY: `kind.available()` and exact lengths were verified above.
        unsafe {
            match kind {
                HalfKind::F16 => {
                    row_broadcast_half::<half::f16>(
                        op, kind, row_u16, full_u16, out_u16, inner, lhs_is_row,
                    );
                }
                HalfKind::Bf16 => {
                    row_broadcast_half::<half::bf16>(
                        op, kind, row_u16, full_u16, out_u16, inner, lhs_is_row,
                    );
                }
            }
        }
        true
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (op, lhs, rhs, out, rows, inner, lhs_is_row);
        false
    }
}

#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
#[inline]
fn try_half_row_broadcast<T: NumericElem>(
    op: BinOp,
    lhs: &[T],
    rhs: &[T],
    out: &mut [T],
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) -> bool {
    // SAFETY: `MaybeUninit<T>` is `repr(transparent)` over `T`, and
    // `try_half_row_broadcast_uninit` writes only initialized `T` values when returning `true`.
    let out_uninit = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<T>>(), out.len())
    };
    try_half_row_broadcast_uninit::<T>(op, lhs, rhs, out_uninit, rows, inner, lhs_is_row)
}

/// How a dense operand maps onto the output in [`binary_broadcast_contiguous`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DenseOperand {
    /// One element per output element, in the same order.
    Full,
    /// A contiguous block of `n` elements repeated over the output, i.e. the
    /// operand's shape is a right-aligned suffix of the output shape. Covers a
    /// scalar (`n == 1`) and the row-bias case `[B, S, C] op [C]`.
    Repeat(usize),
    /// Each element repeats across a contiguous inner block of `inner` output
    /// elements, i.e. `[..., R, 1, ..., 1]` against `[..., R, C1, ..., Ck]`
    /// with `rows * inner == output.numel()`. Covers per-stream and per-head
    /// scalar gates such as `[1, 1, 4, 2048] * [1, 1, 4, 1]`.
    RowBroadcast { rows: usize, inner: usize },
    /// One interior broadcast axis of size 1 (`[B..., 1, K...]` against
    /// `[B..., repeat, K...]`) with `batch * repeat * block == output.numel()`.
    /// Covers multi-token hyper-connection mixing such as `[1, S, 1, 4, 2048]`
    /// against `[1, S, 4, 4, 2048]`.
    BatchRepeat {
        batch: usize,
        repeat: usize,
        block: usize,
    },
}

fn shape_broadcasts_to(src_shape: &[usize], out_shape: &[usize]) -> bool {
    if src_shape.len() > out_shape.len() {
        return false;
    }
    let pad = out_shape.len() - src_shape.len();
    src_shape
        .iter()
        .enumerate()
        .all(|(i, &dim)| dim == out_shape[pad + i] || dim == 1)
}

/// Classify `view` against a **row-major contiguous** output shape, or `None`
/// when the broadcast is not a simple suffix repeat, trailing-unit row
/// broadcast, or single interior-axis repeat.
fn dense_operand(view: &TensorView, out_shape: &[usize]) -> Option<DenseOperand> {
    if !view.is_contiguous() {
        return None;
    }
    if view.shape == out_shape {
        return Some(DenseOperand::Full);
    }
    // Leading unit axes carry no elements, so strip them before matching.
    let first = view
        .shape
        .iter()
        .position(|&d| d != 1)
        .unwrap_or(view.shape.len());
    let tail = &view.shape[first..];
    if tail.len() <= out_shape.len() && tail == &out_shape[out_shape.len() - tail.len()..] {
        return Some(DenseOperand::Repeat(nxrt_ir::checked_numel(tail)?));
    }
    if view.shape.len() > out_shape.len() {
        return None;
    }
    let pad = out_shape.len() - view.shape.len();
    // Trailing unit axes with an exact outer prefix: right-align `view.shape`
    // against `out_shape`, locate the last non-unit axis, and check that every
    // axis up to and including it matches `out_shape`.
    if let Some(last_non_one) = view.shape.iter().rposition(|&d| d != 1) {
        let split = pad + last_non_one + 1;
        if split < out_shape.len()
            && (0..split).all(|axis| {
                let view_dim = if axis < pad {
                    1
                } else {
                    view.shape[axis - pad]
                };
                view_dim == out_shape[axis]
            })
        {
            let rows = nxrt_ir::checked_numel(&out_shape[..split])?;
            let inner = nxrt_ir::checked_numel(&out_shape[split..])?;
            return Some(DenseOperand::RowBroadcast { rows, inner });
        }
    }
    // Single contiguous run of interior broadcast axes (`[B..., 1.., K...]`
    // against `[B..., R.., K...]`).
    let mut bcast_start = None;
    let mut bcast_end = 0usize;
    for (axis, &out_dim) in out_shape.iter().enumerate() {
        let view_dim = if axis < pad {
            1
        } else {
            view.shape[axis - pad]
        };
        if view_dim == out_dim {
            continue;
        }
        if view_dim != 1 {
            return None;
        }
        match bcast_start {
            None => {
                bcast_start = Some(axis);
                bcast_end = axis + 1;
            }
            Some(_) if axis == bcast_end => {
                bcast_end = axis + 1;
            }
            Some(_) => return None,
        }
    }
    let start = bcast_start?;
    let batch = nxrt_ir::checked_numel(&out_shape[..start])?;
    let repeat = nxrt_ir::checked_numel(&out_shape[start..bcast_end])?;
    let block = nxrt_ir::checked_numel(&out_shape[bcast_end..])?;
    if batch > 1 && repeat > 1 && block > 0 {
        return Some(DenseOperand::BatchRepeat {
            batch,
            repeat,
            block,
        });
    }
    None
}

/// Fast path for strictly-binary `Sub`/`Mul`/`Div` where the operands broadcast
/// onto the output as a **suffix repeat** or **trailing-unit row broadcast** —
/// covering scalar ops (`x * 0.5`), row-bias ops (`[..., C] op [C]`), and
/// per-stream/per-head gates (`[..., R, C] op [..., R, 1]`).
///
/// [`binary_contiguous`] only fires when all three shapes are identical, so
/// `x * 0.5` fell all the way to [`broadcast_apply`], which per element does a
/// dot product over the rank, a `next_index` carry chain and a closure call,
/// and additionally allocates a whole-tensor accumulator that it walks three
/// times. That measured ~7.7 ns/element, about **60x slower than ORT**.
///
/// Byte-identical to the general path: same `to_acc`/`from_acc` rounding and the
/// same [`BinOp::apply`] combiner, just with the index arithmetic hoisted.
fn binary_broadcast_contiguous(op: BinOp, inputs: &[TensorView], output: &mut TensorMut) -> bool {
    let Some((elem_size, elem_align)) = float_dtype_layout(output.dtype) else {
        return false;
    };
    if inputs.len() != 2
        || inputs[0].dtype != output.dtype
        || inputs[1].dtype != output.dtype
        || !output.device.is_host_accessible()
        || !inputs[0].device.is_host_accessible()
        || !inputs[1].device.is_host_accessible()
        || output.validate().is_err()
        || inputs[0].validate().is_err()
        || inputs[1].validate().is_err()
        || !output.is_contiguous()
    {
        return false;
    }
    let out_shape = output.shape;
    let Some(n) = output.checked_numel() else {
        return false;
    };
    if n == 0 {
        return shape_broadcasts_to(inputs[0].shape, out_shape)
            && shape_broadcasts_to(inputs[1].shape, out_shape);
    }
    let (Some(lhs_kind), Some(rhs_kind)) = (
        dense_operand(&inputs[0], out_shape),
        dense_operand(&inputs[1], out_shape),
    ) else {
        return false;
    };
    // Nothing to gain over `binary_contiguous`, which already handles this and
    // also accepts dense-but-permuted layouts.
    if lhs_kind == DenseOperand::Full && rhs_kind == DenseOperand::Full {
        return false;
    }

    let output_ptr = output.data_ptr_mut::<u8>();
    if !ptr_valid_for_nonempty(output_ptr.cast_const(), elem_align) {
        return false;
    }
    let Some(output_range) = checked_host_byte_range(output_ptr.cast_const(), n, elem_size) else {
        return false;
    };
    for input in inputs {
        let input_len = input.numel();
        if input_len == 0 {
            continue;
        }
        let input_ptr = input.data_ptr::<u8>();
        if !ptr_valid_for_nonempty(input_ptr, elem_align) {
            return false;
        }
        let Some(input_range) = checked_host_byte_range(input_ptr, input_len, elem_size) else {
            return false;
        };
        if output_range.start < input_range.end && input_range.start < output_range.end {
            return false;
        }
    }

    match (lhs_kind, rhs_kind) {
        (DenseOperand::Full, DenseOperand::RowBroadcast { rows, inner })
        | (DenseOperand::RowBroadcast { rows, inner }, DenseOperand::Full) => {
            let lhs_is_row = matches!(lhs_kind, DenseOperand::RowBroadcast { .. });
            match output.dtype {
                DataType::Float32 => binary_row_broadcast_typed::<f32>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float64 => binary_row_broadcast_typed::<f64>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float16 => binary_row_broadcast_typed::<half::f16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::BFloat16 => binary_row_broadcast_typed::<half::bf16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                _ => return false,
            }
            return true;
        }
        (DenseOperand::Repeat(rep), DenseOperand::RowBroadcast { rows, inner })
        | (DenseOperand::RowBroadcast { rows, inner }, DenseOperand::Repeat(rep))
            if rep == inner && rows.checked_mul(inner) == Some(n) =>
        {
            let lhs_is_row = matches!(lhs_kind, DenseOperand::RowBroadcast { .. });
            match output.dtype {
                DataType::Float32 => binary_outer_broadcast_typed::<f32>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float64 => binary_outer_broadcast_typed::<f64>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::Float16 => binary_outer_broadcast_typed::<half::f16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                DataType::BFloat16 => binary_outer_broadcast_typed::<half::bf16>(
                    op, inputs, output, n, rows, inner, lhs_is_row,
                ),
                _ => return false,
            }
            return true;
        }
        (
            DenseOperand::RowBroadcast { rows, inner },
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
        )
        | (
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
            DenseOperand::RowBroadcast { rows, inner },
        ) if inner != 0
            && block.is_multiple_of(inner)
            && batch
                .checked_mul(repeat)
                .and_then(|br| br.checked_mul(block / inner))
                == Some(rows)
            && rows.checked_mul(inner) == Some(n) =>
        {
            let lhs_is_row = matches!(lhs_kind, DenseOperand::RowBroadcast { .. });
            match output.dtype {
                DataType::Float32 => binary_batched_outer_broadcast_typed::<f32>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                DataType::Float64 => binary_batched_outer_broadcast_typed::<f64>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                DataType::Float16 => binary_batched_outer_broadcast_typed::<half::f16>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                DataType::BFloat16 => binary_batched_outer_broadcast_typed::<half::bf16>(
                    op, inputs, output, batch, repeat, block, inner, lhs_is_row,
                ),
                _ => return false,
            }
            return true;
        }
        (
            DenseOperand::Full,
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
        )
        | (
            DenseOperand::BatchRepeat {
                batch,
                repeat,
                block,
            },
            DenseOperand::Full,
        ) => {
            let lhs_is_full = matches!(lhs_kind, DenseOperand::Full);
            match output.dtype {
                DataType::Float32 => binary_full_batch_repeat_typed::<f32>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                DataType::Float64 => binary_full_batch_repeat_typed::<f64>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                DataType::Float16 => binary_full_batch_repeat_typed::<half::f16>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                DataType::BFloat16 => binary_full_batch_repeat_typed::<half::bf16>(
                    op,
                    inputs,
                    output,
                    batch,
                    repeat,
                    block,
                    lhs_is_full,
                ),
                _ => return false,
            }
            return true;
        }
        (DenseOperand::RowBroadcast { .. }, _)
        | (_, DenseOperand::RowBroadcast { .. })
        | (DenseOperand::BatchRepeat { .. }, _)
        | (_, DenseOperand::BatchRepeat { .. }) => {
            return false;
        }
        _ => {}
    }

    let lens = (kind_len(lhs_kind, n), kind_len(rhs_kind, n));
    match output.dtype {
        DataType::Float32 => binary_broadcast_typed::<f32>(op, inputs, output, n, lens),
        DataType::Float64 => binary_broadcast_typed::<f64>(op, inputs, output, n, lens),
        DataType::Float16 => binary_broadcast_typed::<half::f16>(op, inputs, output, n, lens),
        DataType::BFloat16 => binary_broadcast_typed::<half::bf16>(op, inputs, output, n, lens),
        _ => return false,
    }
    true
}

fn kind_len(kind: DenseOperand, n: usize) -> usize {
    match kind {
        DenseOperand::Full => n,
        DenseOperand::Repeat(m) => m,
        DenseOperand::RowBroadcast { rows, .. } => rows,
        DenseOperand::BatchRepeat { batch, block, .. } => batch * block,
    }
}

#[allow(clippy::too_many_arguments)]
fn binary_batched_outer_broadcast_typed<T: NumericElem + Send + Sync>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    batch: usize,
    repeat: usize,
    block: usize,
    inner: usize,
    lhs_is_row: bool,
) {
    let sub_rows = block / inner;
    let rows = batch * repeat * sub_rows;
    let n = rows * inner;
    if n == 0 {
        return;
    }
    let (row_view, rep_view) = if lhs_is_row {
        (&inputs[0], &inputs[1])
    } else {
        (&inputs[1], &inputs[0])
    };
    // SAFETY: caller proved contiguous aligned shapes matching `rows` and
    // `batch * block`, contiguous aligned output of `n` `T`s, matching dtypes,
    // and no aliasing. `&mut [MaybeUninit<T>]` stays sound on uninit outputs.
    let row_slice = unsafe { std::slice::from_raw_parts(row_view.data_ptr::<T>(), rows) };
    let rep_slice = unsafe { std::slice::from_raw_parts(rep_view.data_ptr::<T>(), batch * block) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    let batch_stride = repeat * block;
    let run_batch = |b: usize, out_b: &mut [MaybeUninit<T>]| {
        let rep_b = &rep_slice[b * block..(b + 1) * block];
        let row_b = &row_slice[b * repeat * sub_rows..(b + 1) * repeat * sub_rows];
        dispatch_binop!(op, fold => {
            for r in 0..repeat {
                for sr in 0..sub_rows {
                    let s = row_b[r * sub_rows + sr].to_acc();
                    let src = &rep_b[sr * inner..(sr + 1) * inner];
                    let dst = &mut out_b[(r * sub_rows + sr) * inner..(r * sub_rows + sr + 1) * inner];
                    if lhs_is_row {
                        for (o, &v) in dst.iter_mut().zip(src) {
                            o.write(T::from_acc(fold(s, v.to_acc())));
                        }
                    } else {
                        for (o, &v) in dst.iter_mut().zip(src) {
                            o.write(T::from_acc(fold(v.to_acc(), s)));
                        }
                    }
                }
            }
        });
    };
    dispatch_batch_chunks(out, batch, batch_stride, n, run_batch);
}

fn dispatch_batch_chunks<T: Send + Sync, F: Fn(usize, &mut [T]) + Sync>(
    out: &mut [T],
    batch: usize,
    batch_stride: usize,
    n: usize,
    run_batch: F,
) {
    #[cfg(not(miri))]
    if n >= 262_144
        && batch >= 4
        && batch_stride > 0
        && crate::task_runtime::caller_has_standard_fp_mode()
        && !crate::task_runtime::in_task()
    {
        if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            use rayon::prelude::*;
            out.par_chunks_exact_mut(batch_stride)
                .enumerate()
                .for_each(|(b, out_b)| run_batch(b, out_b));
        } else {
            crate::task_runtime::chunk_runs_mut(out, batch_stride, 1, |first_batch, chunk| {
                for (offset, out_b) in chunk.chunks_exact_mut(batch_stride).enumerate() {
                    run_batch(first_batch + offset, out_b);
                }
            });
        }
        return;
    }
    #[cfg(miri)]
    let _ = (batch, n);
    for (b, out_b) in out.chunks_exact_mut(batch_stride).enumerate() {
        run_batch(b, out_b);
    }
}

fn binary_full_batch_repeat_typed<T: NumericElem + Send + Sync>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    batch: usize,
    repeat: usize,
    block: usize,
    lhs_is_full: bool,
) {
    let batch_stride = repeat * block;
    let n = batch * batch_stride;
    if n == 0 {
        return;
    }
    let (full_view, rep_view) = if lhs_is_full {
        (&inputs[0], &inputs[1])
    } else {
        (&inputs[1], &inputs[0])
    };
    // SAFETY: caller proved contiguous aligned shapes, matching dtypes, and no
    // aliasing. `&mut [MaybeUninit<T>]` stays sound on uninit outputs.
    let full_slice = unsafe { std::slice::from_raw_parts(full_view.data_ptr::<T>(), n) };
    let rep_slice = unsafe { std::slice::from_raw_parts(rep_view.data_ptr::<T>(), batch * block) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    let run_batch = |b: usize, out_b: &mut [MaybeUninit<T>]| {
        let rep_b = &rep_slice[b * block..(b + 1) * block];
        let full_b = &full_slice[b * batch_stride..(b + 1) * batch_stride];
        dispatch_binop!(op, fold => {
            for r in 0..repeat {
                let src = &full_b[r * block..(r + 1) * block];
                let dst = &mut out_b[r * block..(r + 1) * block];
                if lhs_is_full {
                    for ((o, &a), &v) in dst.iter_mut().zip(src).zip(rep_b) {
                        o.write(T::from_acc(fold(a.to_acc(), v.to_acc())));
                    }
                } else {
                    for ((o, &a), &v) in dst.iter_mut().zip(src).zip(rep_b) {
                        o.write(T::from_acc(fold(v.to_acc(), a.to_acc())));
                    }
                }
            }
        });
    };
    dispatch_batch_chunks(out, batch, batch_stride, n, run_batch);
}

fn binary_outer_broadcast_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) {
    if n == 0 || inner == 0 {
        return;
    }
    let (lhs_len, rhs_len) = if lhs_is_row {
        (rows, inner)
    } else {
        (inner, rows)
    };
    // SAFETY: caller proved contiguous aligned shapes matching `lhs_len`/`rhs_len`,
    // contiguous aligned output of `n = rows * inner` `T`s, matching dtypes, and
    // no aliasing. `&mut [MaybeUninit<T>]` stays sound on uninit outputs.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), lhs_len) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), rhs_len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    dispatch_binop!(op, fold => {
        if lhs_is_row {
            for (r, out_chunk) in out.chunks_exact_mut(inner).enumerate() {
                let a = lhs[r].to_acc();
                for (dst, &b) in out_chunk.iter_mut().zip(rhs) {
                    dst.write(T::from_acc(fold(a, b.to_acc())));
                }
            }
        } else {
            for (r, out_chunk) in out.chunks_exact_mut(inner).enumerate() {
                let b = rhs[r].to_acc();
                for (dst, &a) in out_chunk.iter_mut().zip(lhs) {
                    dst.write(T::from_acc(fold(a.to_acc(), b)));
                }
            }
        }
    });
}

fn binary_row_broadcast_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    rows: usize,
    inner: usize,
    lhs_is_row: bool,
) {
    if n == 0 || inner == 0 {
        return;
    }
    let (row_len, full_len) = (rows, n);
    let (lhs_len, rhs_len) = if lhs_is_row {
        (row_len, full_len)
    } else {
        (full_len, row_len)
    };
    // SAFETY: the caller proved both inputs are contiguous and aligned with shapes
    // matching `lhs_len`/`rhs_len`, the output is contiguous and aligned over `n`
    // `T`s, dtypes match, and no input aliases the output. `&mut [MaybeUninit<T>]`
    // stays sound on uninitialized `HostAllocator` outputs.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), lhs_len) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), rhs_len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    if try_half_row_broadcast_uninit::<T>(op, lhs, rhs, out, rows, inner, lhs_is_row) {
        return;
    }
    dispatch_binop!(op, fold => {
        if lhs_is_row {
            for (r, (out_chunk, rhs_chunk)) in out
                .chunks_exact_mut(inner)
                .zip(rhs.chunks_exact(inner))
                .enumerate()
            {
                let a = lhs[r].to_acc();
                for (dst, &b) in out_chunk.iter_mut().zip(rhs_chunk) {
                    dst.write(T::from_acc(fold(a, b.to_acc())));
                }
            }
        } else {
            for (r, (out_chunk, lhs_chunk)) in out
                .chunks_exact_mut(inner)
                .zip(lhs.chunks_exact(inner))
                .enumerate()
            {
                let b = rhs[r].to_acc();
                for (dst, &a) in out_chunk.iter_mut().zip(lhs_chunk) {
                    dst.write(T::from_acc(fold(a.to_acc(), b)));
                }
            }
        }
    });
}

fn binary_broadcast_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    output: &mut TensorMut,
    n: usize,
    (lhs_len, rhs_len): (usize, usize),
) {
    if n == 0 || lhs_len == 0 || rhs_len == 0 {
        return;
    }
    // SAFETY: the caller proved both inputs are contiguous and aligned with shapes
    // that are right-aligned suffixes of the output shape, so each pointer spans
    // exactly `lhs_len`/`rhs_len` `T`s; the output is contiguous and aligned over
    // `n` `T`s; dtypes match; and no input overlaps the output.
    let lhs = unsafe { std::slice::from_raw_parts(inputs[0].data_ptr::<T>(), lhs_len) };
    let rhs = unsafe { std::slice::from_raw_parts(inputs[1].data_ptr::<T>(), rhs_len) };
    let out = unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<T>>(), n) };
    if try_half_binary_uninit::<T>(op, lhs, rhs, out) {
        return;
    }

    // `BinOp::apply` matches on a runtime value. Left inside the element loop
    // that match is re-evaluated per element and blocks auto-vectorisation
    // entirely (measured: 1.1 ns/element for an f32 multiply, ~8x off ORT).
    // Resolving it once here lets each arm monomorphise to a straight-line
    // loop over a single arithmetic op.
    dispatch_binop!(op, fold => broadcast_loops::<T, _>(fold, lhs, rhs, out));
}

/// The four broadcast shapes, generic over an already-resolved combiner.
#[inline(always)]
fn broadcast_loops<T: NumericElem, F: Fn(T::Acc, T::Acc) -> T::Acc>(
    fold: F,
    lhs: &[T],
    rhs: &[T],
    out: &mut [MaybeUninit<T>],
) {
    let n = out.len();
    match (lhs.len(), rhs.len()) {
        // `x op scalar` -- the dominant case; hoisting the operand out of the
        // loop is what lets this vectorise.
        (l, 1) if l == n => {
            let r = rhs[0].to_acc();
            for (out, &lhs) in out.iter_mut().zip(lhs) {
                out.write(T::from_acc(fold(lhs.to_acc(), r)));
            }
        }
        (1, r) if r == n => {
            let l = lhs[0].to_acc();
            for (out, &rhs) in out.iter_mut().zip(rhs) {
                out.write(T::from_acc(fold(l, rhs.to_acc())));
            }
        }
        // `[.., C] op [C]` -- walk whole rows so the repeated operand stays in
        // L1 and neither index needs a division.
        (l, r) if l == n && r != 0 => {
            for (row, out) in out.chunks_mut(r).enumerate() {
                let lhs = &lhs[row * r..row * r + out.len()];
                for ((out, &lhs), &rhs) in out.iter_mut().zip(lhs).zip(rhs) {
                    out.write(T::from_acc(fold(lhs.to_acc(), rhs.to_acc())));
                }
            }
        }
        (l, r) if r == n && l != 0 => {
            for (row, out) in out.chunks_mut(l).enumerate() {
                let rhs = &rhs[row * l..row * l + out.len()];
                for ((out, &lhs), &rhs) in out.iter_mut().zip(lhs).zip(rhs) {
                    out.write(T::from_acc(fold(lhs.to_acc(), rhs.to_acc())));
                }
            }
        }
        // Both operands repeat (e.g. `[4, 3] <- [3] op [3]`). Rare; still far
        // cheaper than the strided walk.
        (l, r) => {
            for (i, out) in out.iter_mut().enumerate() {
                out.write(T::from_acc(fold(lhs[i % l].to_acc(), rhs[i % r].to_acc())));
            }
        }
    }
}

/// `Add` shares this primitive: `BinOp::Sum` folds with `c_add`, which is
/// exactly what `add_typed` computes, with the same `to_acc`/`from_acc`
/// rounding. Exposed so `add.rs` does not grow a second copy of the walk.
pub(super) fn add_dense_fast_path(inputs: &[TensorView], output: &mut TensorMut) -> bool {
    binary_contiguous(BinOp::Sum, inputs, output)
        || binary_broadcast_contiguous(BinOp::Sum, inputs, output)
}

/// Base-storage behavior for ONNX Pow.  The exponent is allowed to have a
/// different numeric storage type, while the result always uses this base type.
trait PowBase: NumericElem {
    fn pow_exponent(self, exponent: f64) -> Self;
}

// Implement explicitly so f16/bf16 retain their normal f32 compute-and-round path.
impl PowBase for f32 {
    fn pow_exponent(self, exponent: f64) -> Self {
        self.powf(exponent as f32)
    }
}
impl PowBase for f64 {
    fn pow_exponent(self, exponent: f64) -> Self {
        self.powf(exponent)
    }
}
impl PowBase for half::f16 {
    fn pow_exponent(self, exponent: f64) -> Self {
        half::f16::from_f32(self.to_f32().powf(exponent as f32))
    }
}
impl PowBase for half::bf16 {
    fn pow_exponent(self, exponent: f64) -> Self {
        half::bf16::from_f32(self.to_f32().powf(exponent as f32))
    }
}
macro_rules! impl_pow_int {
    ($($t:ty),* $(,)?) => {$(
        impl PowBase for $t {
            fn pow_exponent(self, exponent: f64) -> Self { (self as f64).powf(exponent) as Self }
        }
    )*};
}
impl_pow_int!(i8, i16, i32, i64, u8, u16, u32, u64);

fn exponents_as_f64(input: &TensorView) -> Result<Vec<f64>> {
    macro_rules! dense {
        ($t:ty) => {
            to_dense::<$t>(input)?
                .into_iter()
                .map(|v| v as f64)
                .collect()
        };
    }
    match input.dtype {
        DataType::Float32 => Ok(dense!(f32)),
        DataType::Float64 => Ok(dense!(f64)),
        DataType::Float16 => Ok(to_dense::<half::f16>(input)?
            .into_iter()
            .map(|v| v.to_f32() as f64)
            .collect()),
        DataType::BFloat16 => Ok(to_dense::<half::bf16>(input)?
            .into_iter()
            .map(|v| v.to_f32() as f64)
            .collect()),
        DataType::Int8 => Ok(dense!(i8)),
        DataType::Int16 => Ok(dense!(i16)),
        DataType::Int32 => Ok(dense!(i32)),
        DataType::Int64 => Ok(dense!(i64)),
        DataType::Uint8 => Ok(dense!(u8)),
        DataType::Uint16 => Ok(dense!(u16)),
        DataType::Uint32 => Ok(dense!(u32)),
        DataType::Uint64 => Ok(dense!(u64)),
        dtype => Err(EpError::KernelFailed(format!(
            "Pow: unsupported exponent dtype {dtype:?}"
        ))),
    }
}

fn pow_typed<T: PowBase>(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
    if outputs[0].dtype != T::DTYPE {
        return Err(EpError::KernelFailed(
            "Pow: output dtype must match base dtype".into(),
        ));
    }
    let base = to_dense::<T>(&inputs[0])?;
    let exponent = exponents_as_f64(&inputs[1])?;
    let out_shape = outputs[0].shape.to_vec();
    let mut values = vec![T::from_f32_scalar(0.0); numel(&out_shape)];
    broadcast_apply(&base, inputs[0].shape, &out_shape, |i, value| {
        values[i] = value
    })?;
    broadcast_apply(&exponent, inputs[1].shape, &out_shape, |i, value| {
        values[i] = values[i].pow_exponent(value)
    })?;
    write_dense::<T>(&mut outputs[0], &values)
}

/// Dtype-generic binary/variadic fold: seed from the first operand, then fold
/// each remaining operand with the op's combiner, all in `T`'s compute domain.
fn binary_typed<T: NumericElem>(
    op: BinOp,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    let out_shape = outputs[0].shape.to_vec();
    let n = nxrt_ir::checked_numel(&out_shape).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{}: output shape {out_shape:?} overflows element count; reduce tensor dimensions",
            op.name()
        ))
    })?;
    let mut acc = vec![T::Acc::default(); n];

    // Seed the accumulator from the first operand (broadcast to the output).
    let first = to_dense::<T>(&inputs[0])?;
    broadcast_apply(&first, inputs[0].shape, &out_shape, |i, v| {
        acc[i] = v.to_acc()
    })?;

    // Fold each remaining operand with the op's combiner.
    for input in &inputs[1..] {
        require_same_dtype(op.name(), input, T::DTYPE)?;
        let rhs = to_dense::<T>(input)?;
        broadcast_apply(&rhs, input.shape, &out_shape, |i, v| {
            acc[i] = op.apply(acc[i], v.to_acc())
        })?;
    }

    let out: Vec<T> = acc
        .into_iter()
        .map(|v| {
            T::from_acc(if matches!(op, BinOp::Mean) {
                v.c_div_usize(inputs.len())
            } else {
                v
            })
        })
        .collect();
    write_dense::<T>(&mut outputs[0], &out)
}

/// The per-element operation for a unary elementwise kernel.
#[derive(Clone, Copy)]
enum UnOp {
    Sqrt,
    Erf,
    Tanh,
}

impl UnOp {
    fn name(self) -> &'static str {
        match self {
            UnOp::Sqrt => "Sqrt",
            UnOp::Erf => "Erf",
            UnOp::Tanh => "Tanh",
        }
    }
}

/// A stateless unary elementwise kernel.
pub struct UnaryKernel {
    op: UnOp,
    /// Structural FLOPs (one op per element) when the input shape was static at
    /// build time; `None` otherwise (issue #995 — never fabricated).
    flops: Option<u64>,
}

macro_rules! unary_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory (no attributes).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(UnaryKernel {
                    op: $variant,
                    flops: super::flops::elementwise_flops(shapes),
                }))
            }
        }
    };
}

unary_factory!(SqrtFactory, UnOp::Sqrt);
unary_factory!(ErfFactory, UnOp::Erf);
unary_factory!(TanhFactory, UnOp::Tanh);

impl Kernel for UnaryKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(self.op.name(), inputs, outputs, 1, 1, 1)?;
        let op = self.op;
        // Vectorised f32-domain fast path. `Float64` is excluded because it
        // would round-trip through f32 and lose precision.
        //
        // `Sqrt` joins `Tanh` here for a different reason than the usual
        // speed-vs-accuracy trade: `vsqrtps` is the same correctly-rounded IEEE
        // square root as the `sqrtss` it replaces, so this is pure throughput.
        // `Erf` follows ORT: its CPU kernel calls `MlasComputeErf`, whose
        // faithfully-rounded polynomial this path ports (see
        // `kernels::simd_activations::erf_f32_slice`). The scalar
        // correctly-rounded `libm::erf` remains the fallback off AVX2.
        //
        // The old `dispatch_float!`/`unary_typed` arm was the cost — it widened
        // element by element through the `FloatElem` trait, `collect()`ed a
        // whole `Vec<T>`, then copied that into the output, and the per-element
        // `match` on the runtime `UnOp` blocked vectorisation of even the plain
        // f32 case.
        if inputs[0].dtype == DataType::Float64 {
            return super::unary_math::execute_typed_unary::<f64>(
                op.name(),
                &inputs[0],
                &mut outputs[0],
                true,
                move |v| match op {
                    UnOp::Sqrt => v.sqrt(),
                    UnOp::Erf => erf(v),
                    UnOp::Tanh => v.tanh(),
                },
            );
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float16 | DataType::BFloat16 | DataType::Float32
        ) {
            return Err(unsupported_dtype(op.name(), inputs[0].dtype));
        }
        let x = to_dense_f32_widen(op.name(), &inputs[0])?;
        simd_activations::write_mapped!(op.name(), &mut outputs[0], &x, |x, y| match op {
            UnOp::Tanh => simd_activations::tanh_f32_slice(x, y),
            UnOp::Sqrt => simd_activations::sqrt_f32_slice(x, y),
            UnOp::Erf => simd_activations::erf_f32_slice(x, y),
        },)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }

    fn can_run_in_place(&self, input_index: usize) -> bool {
        input_index == 0
    }

    fn estimated_flops(&self) -> Option<u64> {
        self.flops
    }
}

/// Gauss error function. Delegates to the pure-Rust `libm::erf`, which is the
/// correctly-rounded (< 1 ulp) Sun/FreeBSD algorithm — the same one the C
/// standard library and ONNX reference runtimes use. An earlier polynomial
/// (Abramowitz & Stegun 7.1.26) was ~1e-9 off near zero and failed the upstream
/// conformance suite's tight (`atol=0`) tolerance. NaN propagates.
///
/// Shared with the fused `Gelu` kernel (`kernels::gelu`) so both the standalone
/// `Erf` op and the fused GELU compute bit-identical error-function values.
pub(crate) fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    libm::erf(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn ort_mod_keeps_legacy_claim_and_factory_past_opset_27() {
        use nxrt_ep_api::ExecutionProvider;
        use nxrt_ir::{Attribute, NodeId, ValueId, static_shape};

        let mut node = Node::new(
            NodeId(0),
            "Mod",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        let ort = crate::CpuExecutionProvider::for_ort_plugin().unwrap();
        let native = crate::CpuExecutionProvider::new().unwrap();
        let shapes = [static_shape([1]), static_shape([1])];
        let dtypes = [DataType::Float32; 2];
        let a = Owned::f32(&[1], &[-5.5]);
        let b = Owned::f32(&[1], &[3.0]);
        let mut out = Owned::zeros_f32(&[1]);
        let inputs = [a.view(), b.view()];
        let concrete = [vec![1], vec![1]];
        for opset in [13, 28, 29] {
            assert!(
                ort.supports_op(&node, opset, &shapes, &dtypes, &[])
                    .is_supported()
            );
            assert!(
                ort.get_kernel(&node, &concrete, opset)
                    .unwrap()
                    .execute(&inputs, &mut [out.view_mut()])
                    .unwrap_err()
                    .to_string()
                    .contains("fmod=0 requires an integer dtype")
            );
        }
        native
            .get_kernel(&node, &concrete, 28)
            .unwrap()
            .execute(&inputs, &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![0.5]);

        node.attributes.insert("fmod".into(), Attribute::Int(1));
        ort.get_kernel(&node, &concrete, 29)
            .unwrap()
            .execute(&inputs, &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![-2.5]);
    }

    fn run_bin(f: BinOp, a: &Owned, b: &Owned, out: &mut Owned) {
        BinaryKernel { op: f, flops: None }
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
    }

    #[test]
    fn sub_same_shape() {
        let a = Owned::f32(&[2, 2], &[10., 20., 30., 40.]);
        let b = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run_bin(BinOp::Sub, &a, &b, &mut out);
        assert_eq!(out.to_f32(), vec![9., 18., 27., 36.]);
    }

    #[test]
    fn sqrt_erf_tanh_preserve_float64_precision() {
        let x_sqrt = Owned::f64(&[2], &[1.0e100, 1.0e-100]);
        let mut y_sqrt = Owned::zeros(DataType::Float64, &[2]);
        UnaryKernel {
            op: UnOp::Sqrt,
            flops: None,
        }
        .execute(&[x_sqrt.view()], &mut [y_sqrt.view_mut()])
        .unwrap();
        let ys = y_sqrt.to_f64();
        assert!((ys[0] - 1.0e50).abs() <= 1.0e35);
        assert!((ys[1] - 1.0e-50).abs() <= 1.0e-65);

        let x_erf = Owned::f64(&[1], &[1.0e-100]);
        let mut y_erf = Owned::zeros(DataType::Float64, &[1]);
        UnaryKernel {
            op: UnOp::Erf,
            flops: None,
        }
        .execute(&[x_erf.view()], &mut [y_erf.view_mut()])
        .unwrap();
        let expected_erf = 2.0 / std::f64::consts::PI.sqrt() * 1.0e-100;
        assert!((y_erf.to_f64()[0] - expected_erf).abs() <= 1.0e-114);

        let x_tanh = Owned::f64(&[1], &[1.0e-20]);
        let mut y_tanh = Owned::zeros(DataType::Float64, &[1]);
        UnaryKernel {
            op: UnOp::Tanh,
            flops: None,
        }
        .execute(&[x_tanh.view()], &mut [y_tanh.view_mut()])
        .unwrap();
        assert!((y_tanh.to_f64()[0] - 1.0e-20).abs() <= 1.0e-34);
    }

    #[test]
    fn mul_broadcasts_2d_with_2d() {
        // [3,1] * [1,4] -> [3,4] full outer product.
        let a = Owned::f32(&[3, 1], &[1., 2., 3.]);
        let b = Owned::f32(&[1, 4], &[10., 20., 30., 40.]);
        let mut out = Owned::zeros_f32(&[3, 4]);
        run_bin(BinOp::Mul, &a, &b, &mut out);
        assert_eq!(
            out.to_f32(),
            vec![
                10., 20., 30., 40., // 1 * row
                20., 40., 60., 80., // 2 * row
                30., 60., 90., 120., // 3 * row
            ]
        );
    }

    #[test]
    fn mul_same_shape_contiguous() {
        let a = Owned::f32(&[2, 3], &[1., -2., 3., 4., 0., f32::NAN]);
        let b = Owned::f32(&[2, 3], &[5., 6., -7., 0.5, 8., 9.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        run_bin(BinOp::Mul, &a, &b, &mut out);
        let values = out.to_f32();
        assert_eq!(&values[..5], &[5., -12., -21., 2., 0.]);
        assert!(values[5].is_nan());
    }

    #[test]
    fn mul_unit_dim_and_row_strided_slices_hit_fast_path() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;
        for (rows, cols) in [(1usize, 64usize), (64, 1088)] {
            let row_stride = cols * 2;
            let lhs: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 13) % 37) as f32 - 18.0) * 0.25)
                .collect();
            let rhs_backing: Vec<f32> = (0..rows * row_stride)
                .map(|i| (((i * 29) % 43) as f32 - 21.0) * 0.25)
                .collect();
            let shape = [1usize, rows, cols];
            let contig_strides = [(rows * cols) as i64, cols as i64, 1];
            let strided_strides = [(rows * row_stride) as i64, row_stride as i64, 1];
            let lhs_view = TensorView::new(
                DevicePtr(lhs.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &contig_strides,
                DeviceId::cpu(),
            );
            let rhs_view = TensorView::new(
                DevicePtr(rhs_backing.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strided_strides,
                DeviceId::cpu(),
            );
            let mut out_data = vec![f32::NAN; rows * cols];
            let mut out_view = TensorMut::new(
                DevicePtrMut(out_data.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &contig_strides,
                DeviceId::cpu(),
            );
            assert!(binary_contiguous(
                BinOp::Mul,
                &[lhs_view, rhs_view],
                &mut out_view
            ));
            for r in 0..rows {
                for c in 0..cols {
                    let want = lhs[r * cols + c] * rhs_backing[r * row_stride + c];
                    assert_eq!(
                        out_data[r * cols + c].to_bits(),
                        want.to_bits(),
                        "rows={rows} r={r} c={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn binary_dense_transpose_with_offset_and_padded_rows_preserves_order() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;
        for (rows, cols) in [(3usize, 5usize), (65, 1025)] {
            if cfg!(miri) && rows > 3 {
                continue;
            }
            let n = rows * cols;
            let shape = [1, rows, cols];
            let dense = [n as i64, cols as i64, 1];
            let transposed = [n as i64, 1, rows as i64];
            let matrix: Vec<_> = (0..=n).map(|i| i as f32).collect();
            let a = TensorView::new(
                DevicePtr(matrix.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &transposed,
                DeviceId::cpu(),
            )
            .with_byte_offset(4);
            for pitch in [cols, cols + 3] {
                let strides = [(rows * pitch) as i64, pitch as i64, 1];
                let data: Vec<_> = (0..rows * pitch).map(|i| 1.5 + i as f32).collect();
                let b = TensorView::new(
                    DevicePtr(data.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &strides,
                    DeviceId::cpu(),
                );
                for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
                    for flip in [false, true] {
                        let mut values = vec![f32::NAN; n + 2];
                        let mut out = TensorMut::new(
                            DevicePtrMut(values.as_mut_ptr().cast()),
                            DataType::Float32,
                            &shape,
                            &dense,
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(4);
                        let inputs = if flip { [b, a] } else { [a, b] };
                        assert!(binary_contiguous(op, &inputs, &mut out));
                        for (i, got) in values[1..=n].iter().enumerate() {
                            let (r, c) = (i / cols, i % cols);
                            let x = matrix[1 + c * rows + r];
                            let y = data[r * pitch + c];
                            let expected = if flip { op.apply(y, x) } else { op.apply(x, y) };
                            assert_eq!(got.to_bits(), expected.to_bits());
                        }
                        assert!(values[0].is_nan() && values[n + 1].is_nan());
                    }
                }
            }
        }
    }

    #[test]
    fn binary_transpose_declines_aliases_and_independent_batches() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;
        let mut storage = [2f32; 25];
        let ptr = storage.as_mut_ptr();
        let other = [3f32; 24];
        for (shape, aliases) in [([1, 3, 4], true), ([2, 3, 4], false)] {
            let mut dst = [0f32; 24];
            let a = TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Float32,
                &shape,
                &[12, 1, 3],
                DeviceId::cpu(),
            );
            let b = TensorView::new(
                DevicePtr(other.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &[12, 4, 1],
                DeviceId::cpu(),
            );
            let out_ptr = if aliases {
                ptr.wrapping_add(1)
            } else {
                dst.as_mut_ptr()
            };
            let mut out = TensorMut::new(
                DevicePtrMut(out_ptr.cast()),
                DataType::Float32,
                &shape,
                &[12, 4, 1],
                DeviceId::cpu(),
            );
            assert!(!binary_contiguous(BinOp::Mul, &[a, b], &mut out));
            assert_eq!(dst, [0.; 24]);
        }
        assert_eq!(storage, [2.; 25]);
    }

    #[test]
    fn div_broadcasts_scalar() {
        let a = Owned::f32(&[2, 2], &[2., 4., 6., 8.]);
        let b = Owned::f32(&[], &[2.]); // scalar
        let mut out = Owned::zeros_f32(&[2, 2]);
        run_bin(BinOp::Div, &a, &b, &mut out);
        assert_eq!(out.to_f32(), vec![1., 2., 3., 4.]);
    }

    #[test]
    fn div_by_zero_is_inf_and_nan() {
        let a = Owned::f32(&[2], &[1., 0.]);
        let b = Owned::f32(&[2], &[0., 0.]);
        let mut out = Owned::zeros_f32(&[2]);
        run_bin(BinOp::Div, &a, &b, &mut out);
        let r = out.to_f32();
        assert!(r[0].is_infinite() && r[0] > 0.0);
        assert!(r[1].is_nan());
    }

    #[test]
    fn mod_integer_floor_semantics_follow_divisor_sign_i32() {
        let a = Owned::i32(&[4], &[-5, 5, -5, 5]);
        let b = Owned::i32(&[4], &[3, 3, -3, -3]);
        let mut out = Owned::zeros(DataType::Int32, &[4]);
        ModKernel {
            mode: ModMode::Floor,
            since_version: 10,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i32(), vec![1, 2, -2, -1]);
    }

    #[test]
    fn mod_integer_floor_semantics_broadcast_i64() {
        let a = Owned::i64(&[3, 1], &[5, -5, 8]);
        let b = Owned::i64(&[1, 4], &[3, -3, 4, -4]);
        let mut out = Owned::zeros(DataType::Int64, &[3, 4]);
        ModKernel {
            mode: ModMode::Floor,
            since_version: 10,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i64(), vec![2, -1, 1, -3, 1, -2, 3, -1, 2, -1, 0, 0]);
    }

    #[test]
    fn mod_fmod_float_follows_dividend_sign() {
        let a = Owned::f32(&[4], &[-5.5, 5.5, -5.5, 5.5]);
        let b = Owned::f32(&[4], &[3.0, 3.0, -3.0, -3.0]);
        let mut out = Owned::zeros_f32(&[4]);
        let mut node = Node::new(nxrt_ir::NodeId(0), "Mod", vec![], vec![]);
        node.attributes
            .insert("fmod".into(), nxrt_ir::Attribute::Int(1));
        ModFactory { since_version: 10 }
            .create(&node, &[])
            .unwrap()
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_f32(), vec![-2.5, 2.5, -2.5, 2.5]);
    }

    #[test]
    fn mod_fmod_bf16_computes_in_f32_and_preserves_dividend_sign() {
        let dividends = [-5.5, 7.3];
        let divisors = [3.0, 2.2];
        let a = Owned::bf16(&[2], &dividends);
        let b = Owned::bf16(&[2], &divisors);
        let mut out = Owned::zeros(DataType::BFloat16, &[2]);

        ModKernel {
            mode: ModMode::Trunc,
            since_version: 10,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();

        let expected = dividends
            .into_iter()
            .zip(divisors)
            .map(|(dividend, divisor)| {
                let dividend = half::bf16::from_f32(dividend).to_f32();
                let divisor = half::bf16::from_f32(divisor).to_f32();
                half::bf16::from_f32(dividend % divisor).to_f32()
            })
            .collect::<Vec<_>>();
        assert_eq!(out.to_bf16_as_f32(), expected);
        assert!(out.to_bf16_as_f32()[0].is_sign_negative());
    }

    #[test]
    fn mod_integer_zero_divisor_matches_div_convention() {
        let a = Owned::i32(&[2], &[5, -5]);
        let b = Owned::i32(&[2], &[0, 0]);
        let mut out = Owned::zeros(DataType::Int32, &[2]);
        ModKernel {
            mode: ModMode::Floor,
            since_version: 10,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i32(), vec![0, 0]);
    }

    #[test]
    fn mod_default_mode_rejects_float() {
        let a = Owned::f32(&[1], &[5.5]);
        let b = Owned::f32(&[1], &[3.0]);
        let mut out = Owned::zeros_f32(&[1]);
        let error = ModKernel {
            mode: ModMode::Floor,
            since_version: 10,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("fmod=0 requires an integer dtype")
        );
    }

    #[test]
    fn mod_28_floor_float_edges() {
        let a = Owned::f32(
            &[11],
            &[
                -5.5,
                5.5,
                0.0,
                -0.0,
                6.0,
                -3.0,
                3.0,
                f32::INFINITY,
                1.0,
                f32::NAN,
                1.0,
            ],
        );
        let b = Owned::f32(
            &[11],
            &[
                3.0,
                -3.0,
                -2.0,
                2.0,
                -3.0,
                f32::INFINITY,
                f32::INFINITY,
                2.0,
                -0.0,
                2.0,
                f32::NAN,
            ],
        );
        let mut out = Owned::zeros_f32(&[11]);
        let node = Node::new(nxrt_ir::NodeId(0), "Mod", vec![], vec![]);
        ModFactory { since_version: 28 }
            .create(&node, &[])
            .unwrap()
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        let result = out.to_f32();
        for (&got, want) in result
            .iter()
            .zip([0.5_f32, -0.5, -0.0, 0.0, -0.0, f32::INFINITY, 3.0])
        {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        assert!(result[7..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn pow_square() {
        let a = Owned::f32(&[3], &[2., 3., 4.]);
        let b = Owned::f32(&[], &[2.]);
        let mut out = Owned::zeros_f32(&[3]);
        run_bin(BinOp::Pow, &a, &b, &mut out);
        assert_eq!(out.to_f32(), vec![4., 9., 16.]);
    }

    #[test]
    fn pow_accepts_mixed_base_and_exponent_types() {
        let base = Owned::f32(&[2], &[2., 3.]);
        let exponent = Owned::i64(&[2], &[3, 2]);
        let mut out = Owned::zeros_f32(&[2]);
        BinaryKernel {
            op: BinOp::Pow,
            flops: None,
        }
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![8., 9.]);

        let base = Owned::i32(&[2], &[2, 3]);
        let exponent = Owned::f32(&[2], &[3., 2.]);
        let mut out = Owned::zeros(DataType::Int32, &[2]);
        BinaryKernel {
            op: BinOp::Pow,
            flops: None,
        }
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i32(), vec![8, 9]);
    }

    #[test]
    fn pow_covers_integer_base_and_exponent_combinations() {
        let base = Owned::i32(&[2], &[2, 3]);
        let exponent = Owned::i32(&[2], &[3, 2]);
        let mut out = Owned::zeros(DataType::Int32, &[2]);
        BinaryKernel {
            op: BinOp::Pow,
            flops: None,
        }
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i32(), vec![8, 9]);

        let base = Owned::i64(&[3], &[2, -3, 4]);
        let exponent = Owned::i64(&[3], &[3, 2, 0]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        BinaryKernel {
            op: BinOp::Pow,
            flops: None,
        }
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i64(), vec![8, 9, 1]);
    }

    #[test]
    fn pow_accepts_float_exponents_for_i64_base() {
        let base = Owned::i64(&[2], &[2, 3]);
        let exponent = Owned::f32(&[2], &[3., 2.]);
        let mut out = Owned::zeros(DataType::Int64, &[2]);
        BinaryKernel {
            op: BinOp::Pow,
            flops: None,
        }
        .execute(&[base.view(), exponent.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i64(), vec![8, 9]);
    }

    #[test]
    fn min_variadic_three_inputs_with_broadcast() {
        let a = Owned::f32(&[2, 2], &[5., 1., 8., 2.]);
        let b = Owned::f32(&[2, 2], &[3., 3., 3., 3.]);
        let c = Owned::f32(&[1], &[4.]); // broadcast scalar-ish
        let mut out = Owned::zeros_f32(&[2, 2]);
        BinaryKernel {
            op: BinOp::Min,
            flops: None,
        }
        .execute(&[a.view(), b.view(), c.view()], &mut [out.view_mut()])
        .unwrap();
        // min(a,3,4) elementwise: min(5,3,4)=3, min(1,3,4)=1, min(8,3,4)=3, min(2,3,4)=2
        assert_eq!(out.to_f32(), vec![3., 1., 3., 2.]);
    }

    #[test]
    fn min_propagates_nan() {
        // ONNX Min propagates NaN (numpy semantics) — unlike Rust's f32::min
        // which would return the non-NaN operand. NaN in ANY position wins.
        let a = Owned::f32(&[3], &[f32::NAN, 2.0, 5.0]);
        let b = Owned::f32(&[3], &[1.0, f32::NAN, 3.0]);
        let mut out = Owned::zeros_f32(&[3]);
        run_bin(BinOp::Min, &a, &b, &mut out);
        let r = out.to_f32();
        assert!(r[0].is_nan(), "NaN in lhs must propagate");
        assert!(r[1].is_nan(), "NaN in rhs must propagate");
        assert_eq!(r[2], 3.0);
    }

    #[test]
    fn max_propagates_nan_and_reduces() {
        // Max mirrors Min: elementwise maximum, NaN-propagating, variadic.
        let a = Owned::f32(&[3], &[f32::NAN, 2.0, 5.0]);
        let b = Owned::f32(&[3], &[1.0, f32::NAN, 3.0]);
        let mut out = Owned::zeros_f32(&[3]);
        run_bin(BinOp::Max, &a, &b, &mut out);
        let r = out.to_f32();
        assert!(r[0].is_nan(), "NaN in lhs must propagate");
        assert!(r[1].is_nan(), "NaN in rhs must propagate");
        assert_eq!(r[2], 5.0);
    }

    #[test]
    fn max_variadic_three_inputs() {
        let a = Owned::f32(&[2, 2], &[5., 1., 8., 2.]);
        let b = Owned::f32(&[2, 2], &[3., 3., 3., 3.]);
        let c = Owned::f32(&[1], &[4.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        BinaryKernel {
            op: BinOp::Max,
            flops: None,
        }
        .execute(&[a.view(), b.view(), c.view()], &mut [out.view_mut()])
        .unwrap();
        // max(a,3,4): max(5,3,4)=5, max(1,3,4)=4, max(8,3,4)=8, max(2,3,4)=4
        assert_eq!(out.to_f32(), vec![5., 4., 8., 4.]);
    }

    #[test]
    fn sum_variadic_broadcasts_matrix_vector_and_scalar() {
        let matrix = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let vector = Owned::f32(&[3], &[10., 20., 30.]);
        let scalar = Owned::f32(&[], &[100.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        BinaryKernel {
            op: BinOp::Sum,
            flops: None,
        }
        .execute(
            &[matrix.view(), vector.view(), scalar.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![111., 122., 133., 114., 125., 136.]);
    }

    #[test]
    fn mean_variadic_broadcasts_matrix_vector_and_scalar() {
        let matrix = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let vector = Owned::f32(&[3], &[10., 20., 30.]);
        let scalar = Owned::f32(&[], &[100.]);
        let mut out = Owned::zeros_f32(&[2, 3]);
        BinaryKernel {
            op: BinOp::Mean,
            flops: None,
        }
        .execute(
            &[matrix.view(), vector.view(), scalar.view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(
            out.to_f32(),
            vec![37., 40.666_668, 44.333_332, 38., 41.666_668, 45.333_332]
        );
    }

    #[test]
    fn binary_contiguous_f32_parallel_matches_scalar_including_in_place_alias() {
        let n = 70_013usize; // > 65_536 parallel threshold, non-multiple of chunk/SIMD width
        let a_vals: Vec<f32> = (0..n).map(|i| (i as f32 * 0.125) - 4000.0).collect();
        let b_vals: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) + 1.5).collect();
        for (op, name) in [
            (BinOp::Sum, "Add"),
            (BinOp::Sub, "Sub"),
            (BinOp::Mul, "Mul"),
            (BinOp::Div, "Div"),
        ] {
            let a = Owned::f32(&[n], &a_vals);
            let b = Owned::f32(&[n], &b_vals);
            let mut out = Owned::zeros_f32(&[n]);
            run_bin(op, &a, &b, &mut out);
            let got = out.to_f32();
            for i in 0..n {
                let want = match op {
                    BinOp::Sum => a_vals[i] + b_vals[i],
                    BinOp::Sub => a_vals[i] - b_vals[i],
                    BinOp::Mul => a_vals[i] * b_vals[i],
                    BinOp::Div => a_vals[i] / b_vals[i],
                    _ => unreachable!(),
                };
                assert_eq!(got[i].to_bits(), want.to_bits(), "{name} mismatch at {i}");
            }
            // In-place exact alias (`output` shares backing with `a`).
            let mut aliased = a_vals.clone();
            let shape = [n];
            let strides = [1i64];
            let a_view = TensorView::new(
                nxrt_ep_api::DevicePtr(aliased.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                a.view().device,
            );
            let out_view = TensorMut::new(
                nxrt_ep_api::DevicePtrMut(aliased.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                a.view().device,
            );
            BinaryKernel { op, flops: None }
                .execute(&[a_view, b.view()], &mut [out_view])
                .unwrap();
            assert_eq!(aliased, got, "{name} in-place exact alias mismatch");
        }
    }

    #[test]
    fn sum_rejects_integer_input() {
        let input = Owned::i32(&[2], &[1, 2]);
        let mut out = Owned::zeros(DataType::Int32, &[2]);
        let error = BinaryKernel {
            op: BinOp::Sum,
            flops: None,
        }
        .execute(&[input.view()], &mut [out.view_mut()])
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Sum: unsupported element type Int32")
        );
    }

    #[test]
    fn sqrt_unary() {
        let a = Owned::f32(&[3], &[4., 9., 16.]);
        let mut out = Owned::zeros_f32(&[3]);
        UnaryKernel {
            op: UnOp::Sqrt,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_f32(), vec![2., 3., 4.]);
    }

    #[test]
    fn unary_advertises_safe_in_place_input() {
        let kernel = UnaryKernel {
            op: UnOp::Tanh,
            flops: None,
        };
        assert!(kernel.can_run_in_place(0));
        assert!(!kernel.can_run_in_place(1));
    }

    #[test]
    fn tanh_known_values() {
        let a = Owned::f32(&[3], &[0., 1., -1.]);
        let mut out = Owned::zeros_f32(&[3]);
        UnaryKernel {
            op: UnOp::Tanh,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        let r = out.to_f32();
        assert!((r[0] - 0.0).abs() < 1e-6);
        assert!((r[1] - 0.761_594_2).abs() < 1e-6);
        assert!((r[2] + 0.761_594_2).abs() < 1e-6);
    }

    #[test]
    fn erf_known_values() {
        // erf(0)=0, erf(1)=0.8427007929, erf(-1)=-0.8427007929, erf(2)=0.9953222650
        let a = Owned::f32(&[4], &[0., 1., -1., 2.]);
        let mut out = Owned::zeros_f32(&[4]);
        UnaryKernel {
            op: UnOp::Erf,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        let r = out.to_f32();
        assert!((r[0] - 0.0).abs() < 1e-6);
        assert!((r[1] - 0.842_700_8).abs() < 1e-6);
        assert!((r[2] + 0.842_700_8).abs() < 1e-6);
        assert!((r[3] - 0.995_322_3).abs() < 1e-6);
    }

    #[test]
    fn erf_odd_symmetry_and_limits() {
        assert!((erf(0.0)).abs() < 1e-6);
        assert!((erf(6.0) - 1.0).abs() < 1e-6);
        assert!((erf(-6.0) + 1.0).abs() < 1e-6);
        assert!(erf(f64::NAN).is_nan());
    }

    #[test]
    fn erf_near_zero_high_accuracy() {
        // The A&S 7.1.26 approximation was ~1e-9 off near zero; libm::erf is
        // correctly rounded. Check tight agreement against reference values
        // (erf(x) ≈ 2/√π · x for tiny x).
        let two_over_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI;
        for &x in &[1e-3_f64, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9] {
            let expected = two_over_sqrt_pi * x - two_over_sqrt_pi * x * x * x / 3.0;
            assert!(
                (erf(x) - expected).abs() < 1e-15,
                "erf({x}) = {}, expected ≈ {expected}",
                erf(x)
            );
        }
        // A few tabulated exact values to full f64 precision.
        assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-12);
        assert!((erf(1.0) - 0.842_700_792_949_714_9).abs() < 1e-12);
        assert!((erf(2.0) - 0.995_322_265_018_952_7).abs() < 1e-12);
    }

    // --- dtype coverage ----------------------------------------------------

    use nxrt_ir::DataType;

    #[test]
    fn mul_f16_computes_in_f32() {
        let a = Owned::f16(&[3, 1], &[1., 2., 3.]);
        let b = Owned::f16(&[1, 4], &[10., 20., 30., 40.]);
        let mut out = Owned::zeros(DataType::Float16, &[3, 4]);
        BinaryKernel {
            op: BinOp::Mul,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_f16_as_f32(),
            vec![10., 20., 30., 40., 20., 40., 60., 80., 30., 60., 90., 120.]
        );
    }

    #[test]
    fn sub_bf16() {
        let a = Owned::bf16(&[2, 2], &[10., 20., 30., 40.]);
        let b = Owned::bf16(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros(DataType::BFloat16, &[2, 2]);
        BinaryKernel {
            op: BinOp::Sub,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_bf16_as_f32(), vec![9., 18., 27., 36.]);
    }

    #[test]
    fn mul_f16_contiguous_matches_broadcast_path() {
        // Same-shape contiguous inputs take the `binary_contiguous` fast path,
        // which must be byte-identical to the general broadcast_apply path (same
        // to_acc/from_acc f16->f32->f16 rounding). Values with non-trivial f16
        // rounding exercise the round-trip.
        // 61 deliberately leaves a remainder for any common SIMD lane width.
        let lhs: Vec<f32> = (0..61).map(|i| (i as f32) * 0.3 - 5.0).collect();
        let rhs: Vec<f32> = (0..61).map(|i| 1.0 / (i as f32 + 1.7)).collect();
        let a = Owned::f16(&[61], &lhs);
        let b = Owned::f16(&[61], &rhs);
        let mut fast = Owned::zeros(DataType::Float16, &[61]);
        BinaryKernel {
            op: BinOp::Mul,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [fast.view_mut()])
        .unwrap();
        // Reference: reproduce the general per-element f16 compute directly.
        let want: Vec<f32> = lhs
            .iter()
            .zip(&rhs)
            .map(|(&x, &y)| {
                half::f16::from_f32(
                    half::f16::from_f32(x).to_f32() * half::f16::from_f32(y).to_f32(),
                )
                .to_f32()
            })
            .collect();
        assert_eq!(fast.to_f16_as_f32(), want);

        // Force the general broadcast fallback by reshaping one operand so the
        // contiguous fast path is bypassed (shape [61,1] x [1,1] broadcasts a
        // scalar over the column). The fast path and broadcast path must agree
        // bit-for-bit on the equal-shape region, so compare RAW f16 bits.
        let a_col = Owned::f16(&[61, 1], &lhs);
        let b_scalar = Owned::f16(&[1, 1], &[rhs[0]]);
        let mut broadcast = Owned::zeros(DataType::Float16, &[61, 1]);
        BinaryKernel {
            op: BinOp::Mul,
            flops: None,
        }
        .execute(
            &[a_col.view(), b_scalar.view()],
            &mut [broadcast.view_mut()],
        )
        .unwrap();
        // Recompute the fast path with the same scalar multiplier as a full
        // [61] contiguous op, then compare raw bits against the broadcast result.
        let rhs_scalar = vec![rhs[0]; 61];
        let a_flat = Owned::f16(&[61], &lhs);
        let b_flat = Owned::f16(&[61], &rhs_scalar);
        let mut fast_scalar = Owned::zeros(DataType::Float16, &[61]);
        BinaryKernel {
            op: BinOp::Mul,
            flops: None,
        }
        .execute(
            &[a_flat.view(), b_flat.view()],
            &mut [fast_scalar.view_mut()],
        )
        .unwrap();
        assert_eq!(
            fast_scalar.to_u16_bits(),
            broadcast.to_u16_bits(),
            "contiguous fast path and broadcast fallback must be bit-identical"
        );
    }

    #[test]
    fn sub_div_f16_contiguous_matches_broadcast_path() {
        // Cover the generalized contiguous fast path for Sub and Div in f16,
        // asserting bit-identity with the broadcast fallback (Gaff nit).
        // 53 exercises the contiguous loop's remainder path.
        let lhs: Vec<f32> = (0..53).map(|i| (i as f32) * 0.25 - 6.0).collect();
        let rhs: Vec<f32> = (0..53).map(|i| (i as f32) * 0.1 + 1.3).collect();
        for op in [BinOp::Sub, BinOp::Div] {
            let a = Owned::f16(&[53], &lhs);
            let b = Owned::f16(&[53], &rhs);
            let mut fast = Owned::zeros(DataType::Float16, &[53]);
            BinaryKernel { op, flops: None }
                .execute(&[a.view(), b.view()], &mut [fast.view_mut()])
                .unwrap();

            // Broadcast fallback over [53,1] x [1,1] with the first rhs value.
            let a_col = Owned::f16(&[53, 1], &lhs);
            let b_scalar = Owned::f16(&[1, 1], &[rhs[0]]);
            let mut broadcast = Owned::zeros(DataType::Float16, &[53, 1]);
            BinaryKernel { op, flops: None }
                .execute(
                    &[a_col.view(), b_scalar.view()],
                    &mut [broadcast.view_mut()],
                )
                .unwrap();
            let rhs_scalar = vec![rhs[0]; 53];
            let b_flat = Owned::f16(&[53], &rhs_scalar);
            let a_flat = Owned::f16(&[53], &lhs);
            let mut fast_scalar = Owned::zeros(DataType::Float16, &[53]);
            BinaryKernel { op, flops: None }
                .execute(
                    &[a_flat.view(), b_flat.view()],
                    &mut [fast_scalar.view_mut()],
                )
                .unwrap();
            assert_eq!(
                fast_scalar.to_u16_bits(),
                broadcast.to_u16_bits(),
                "contiguous and broadcast f16 paths must be bit-identical"
            );
        }
    }

    #[test]
    fn div_int32_truncates_and_guards_zero() {
        // Integer Div is truncating; divide-by-zero yields 0 (not a panic).
        let a = Owned::i32(&[3], &[7, -7, 5]);
        let b = Owned::i32(&[3], &[2, 2, 0]);
        let mut out = Owned::zeros(DataType::Int32, &[3]);
        BinaryKernel {
            op: BinOp::Div,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_i32(), vec![3, -3, 0]);
    }

    #[test]
    fn min_max_f16_propagate_nan() {
        // NaN pattern 0x7E00 in f16; Min/Max must propagate it.
        let a = Owned::f16_bits(&[2], &[0x7E00, 0x4000 /* 2.0 */]);
        let b = Owned::f16(&[2], &[1.0, 5.0]);
        let mut mn = Owned::zeros(DataType::Float16, &[2]);
        let mut mx = Owned::zeros(DataType::Float16, &[2]);
        BinaryKernel {
            op: BinOp::Min,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [mn.view_mut()])
        .unwrap();
        BinaryKernel {
            op: BinOp::Max,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [mx.view_mut()])
        .unwrap();
        // Position 0 is NaN in both.
        assert_eq!(mn.to_u16_bits()[0] & 0x7C00, 0x7C00);
        assert_ne!(mn.to_u16_bits()[0] & 0x03FF, 0);
        assert_eq!(mn.to_f16_as_f32()[1], 2.0);
        assert_eq!(mx.to_f16_as_f32()[1], 5.0);
    }

    #[test]
    fn sqrt_f16_and_bf16() {
        let a16 = Owned::f16(&[3], &[4., 9., 16.]);
        let mut o16 = Owned::zeros(DataType::Float16, &[3]);
        UnaryKernel {
            op: UnOp::Sqrt,
            flops: None,
        }
        .execute(&[a16.view()], &mut [o16.view_mut()])
        .unwrap();
        assert_eq!(o16.to_f16_as_f32(), vec![2., 3., 4.]);

        let ab = Owned::bf16(&[3], &[4., 9., 16.]);
        let mut ob = Owned::zeros(DataType::BFloat16, &[3]);
        UnaryKernel {
            op: UnOp::Sqrt,
            flops: None,
        }
        .execute(&[ab.view()], &mut [ob.view_mut()])
        .unwrap();
        assert_eq!(ob.to_bf16_as_f32(), vec![2., 3., 4.]);
    }

    #[test]
    fn tanh_f16_matches_f32_within_tolerance() {
        let a = Owned::f16(&[3], &[0., 1., -1.]);
        let mut out = Owned::zeros(DataType::Float16, &[3]);
        UnaryKernel {
            op: UnOp::Tanh,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        let r = out.to_f16_as_f32();
        assert!(r[0].abs() < 1e-2);
        assert!((r[1] - 0.7616).abs() < 1e-2);
        assert!((r[2] + 0.7616).abs() < 1e-2);
    }

    #[test]
    fn erf_bf16_reaches_dtype_without_touching_formula() {
        // Erf's numeric formula is unchanged; the dtype dispatch simply widens.
        let a = Owned::bf16(&[2], &[0., 1.]);
        let mut out = Owned::zeros(DataType::BFloat16, &[2]);
        UnaryKernel {
            op: UnOp::Erf,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap();
        let r = out.to_bf16_as_f32();
        assert!(r[0].abs() < 1e-2);
        assert!((r[1] - 0.8427).abs() < 5e-2); // bf16 has ~3 significant digits
    }

    #[test]
    fn sqrt_rejects_integer_dtype_with_rule1() {
        let a = Owned::i32(&[2], &[4, 9]);
        let mut out = Owned::zeros(DataType::Int32, &[2]);
        let err = UnaryKernel {
            op: UnOp::Sqrt,
            flops: None,
        }
        .execute(&[a.view()], &mut [out.view_mut()])
        .unwrap_err();
        let msg = format!("{err}");
        assert!(msg.contains("WHAT") && msg.contains("HOW"));
    }
}

/// The dense broadcast fast path must be a *pure* optimisation of the general
/// [`broadcast_apply`] walk.
///
/// Each case is run twice over the **same logical values**: once with a
/// contiguous broadcast operand (which takes the fast path) and once with a
/// strided view of padded storage holding the same elements (which
/// `dense_operand` rejects, so it falls through to the general path). The two
/// results are compared **bitwise**, so a difference in `to_acc`/`from_acc`
/// rounding, in NaN payload, or in signed zero cannot be hidden by `==` on
/// floats.
#[cfg(test)]
mod dense_broadcast_equivalence_tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    /// Interleave `data` with padding and expose it through stride 2, so the
    /// view holds exactly `data` but is not contiguous.
    fn strided_f32(shape: &[usize], data: &[f32]) -> Owned {
        let mut padded = Vec::with_capacity(data.len() * 2);
        for &v in data {
            padded.push(v);
            padded.push(f32::NAN);
        }
        let strides: Vec<i64> = {
            let mut s = nxrt_ir::compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            for v in &mut s {
                *v *= 2;
            }
            s
        };
        Owned::f32(&[data.len() * 2], &padded).with_view(shape, &strides)
    }

    fn strided_f16(shape: &[usize], data: &[f32]) -> Owned {
        let mut padded = Vec::with_capacity(data.len() * 2);
        for &v in data {
            padded.push(v);
            padded.push(f32::NAN);
        }
        let strides: Vec<i64> = {
            let mut s = nxrt_ir::compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            for v in &mut s {
                *v *= 2;
            }
            s
        };
        Owned::f16(&[data.len() * 2], &padded).with_view(shape, &strides)
    }

    fn run(op: BinOp, l: &Owned, r: &Owned, out_shape: &[usize], dtype: DataType) -> Vec<u8> {
        let mut out = Owned::zeros(dtype, out_shape);
        BinaryKernel { op, flops: None }
            .execute(&[l.view(), r.view()], &mut [out.view_mut()])
            .unwrap();
        out.bytes
    }

    /// Adversarial values: signed zeros, infinities, a NaN, subnormals and
    /// magnitudes that make `Div` overflow and underflow.
    fn payload(n: usize) -> Vec<f32> {
        let special = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            1e-30,
            -1e-30,
        ];
        (0..n)
            .map(|i| {
                if i < special.len() {
                    special[i]
                } else {
                    (i as f32 - (n as f32) / 2.0) * 0.75
                }
            })
            .collect()
    }

    #[test]
    fn f32_suffix_and_scalar_broadcast_match_the_strided_path_bitwise() {
        for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
            for (out_shape, rhs_shape) in [
                (vec![64usize], vec![] as Vec<usize>),
                (vec![64], vec![1]),
                (vec![8, 8], vec![8]),
                (vec![4, 2, 8], vec![8]),
                (vec![4, 2, 8], vec![2, 8]),
                (vec![4, 2, 8], vec![1, 1, 8]),
                (vec![3, 5], vec![3, 5]),
            ] {
                let n: usize = out_shape.iter().product();
                let m: usize = rhs_shape.iter().product();
                let lhs = payload(n);
                let rhs = payload(m.max(1));
                let l = Owned::f32(&out_shape, &lhs);
                let fast = run(
                    op,
                    &l,
                    &Owned::f32(&rhs_shape, &rhs),
                    &out_shape,
                    DataType::Float32,
                );
                let slow = run(
                    op,
                    &l,
                    &strided_f32(&rhs_shape, &rhs),
                    &out_shape,
                    DataType::Float32,
                );
                assert_eq!(
                    fast,
                    slow,
                    "{:?} out={out_shape:?} rhs={rhs_shape:?}",
                    op.name()
                );

                // ... and with the broadcast operand on the left, which matters
                // because Sub and Div are not commutative.
                let fast = run(
                    op,
                    &Owned::f32(&rhs_shape, &rhs),
                    &l,
                    &out_shape,
                    DataType::Float32,
                );
                let slow = run(
                    op,
                    &strided_f32(&rhs_shape, &rhs),
                    &l,
                    &out_shape,
                    DataType::Float32,
                );
                assert_eq!(
                    fast,
                    slow,
                    "{:?} (lhs broadcast) out={out_shape:?} lhs={rhs_shape:?}",
                    op.name()
                );
            }
        }
    }

    /// f16 goes through `to_acc`/`from_acc`, so this pins that the fast path
    /// rounds through f32 exactly like the general walk, comparing raw bits.
    #[test]
    fn f16_broadcast_matches_the_strided_path_bitwise() {
        for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
            for (out_shape, rhs_shape) in [
                (vec![64usize], vec![] as Vec<usize>),
                (vec![8, 8], vec![8]),
                (vec![4, 2, 8], vec![2, 8]),
            ] {
                let n: usize = out_shape.iter().product();
                let m: usize = rhs_shape.iter().product();
                let lhs = payload(n);
                let rhs = payload(m.max(1));
                let l = Owned::f16(&out_shape, &lhs);
                let fast = run(
                    op,
                    &l,
                    &Owned::f16(&rhs_shape, &rhs),
                    &out_shape,
                    DataType::Float16,
                );
                let slow = run(
                    op,
                    &l,
                    &strided_f16(&rhs_shape, &rhs),
                    &out_shape,
                    DataType::Float16,
                );
                assert_eq!(fast, slow, "f16 {:?} out={out_shape:?}", op.name());
            }
        }
    }

    /// A single interior size-1 axis (`[2, 1, 3]` against `[2, 4, 3]`, or
    /// `[1, S, 1, 4, C]` against `[1, S, 4, 4, C]`) maps to `BatchRepeat` and
    /// matches the general strided walk bit-for-bit; non-contiguous multi-gap
    /// broadcasts (`[2, 1, 3, 1]` against `[2, 4, 3, 5]`) decline to the
    /// general walk. Trailing-unit row broadcasts (`[2, 1]` against `[2, 3]`)
    /// take `RowBroadcast` and match bit-for-bit.
    #[test]
    fn interior_unit_axis_is_declined_and_still_broadcasts_correctly() {
        let multi_gap = Owned::f32(&[2, 1, 3, 1], &[1., 2., 3., 4., 5., 6.]);
        assert!(dense_operand(&multi_gap.view(), &[2, 4, 3, 5]).is_none());

        let interior = Owned::f32(&[2, 1, 3], &[1., 2., 3., 4., 5., 6.]);
        assert_eq!(
            dense_operand(&interior.view(), &[2, 4, 3]),
            Some(DenseOperand::BatchRepeat {
                batch: 2,
                repeat: 4,
                block: 3,
            })
        );
        // Hyper-connection prefill Mul shape: [1, 8, 4, 4, 1] * [1, 8, 1, 4, 16].
        let hc_row = Owned::f32(
            &[1, 8, 4, 4, 1],
            &(0..128)
                .map(|i| (i as f32 - 64.0) * 0.05)
                .collect::<Vec<_>>(),
        );
        let hc_rep = Owned::f32(
            &[1, 8, 1, 4, 16],
            &(0..512)
                .map(|i| (i as f32) * 0.01 - 2.0)
                .collect::<Vec<_>>(),
        );
        for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
            let fast = run(op, &hc_row, &hc_rep, &[1, 8, 4, 4, 16], DataType::Float32);
            let slow = run(
                op,
                &hc_row,
                &strided_f32(&[1, 8, 1, 4, 16], &hc_rep.to_f32()),
                &[1, 8, 4, 4, 16],
                DataType::Float32,
            );
            assert_eq!(fast, slow, "BatchedOuterBroadcast {:?}", op.name());
        }

        let l = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let r = Owned::f32(&[2, 1], &[10., 20.]);
        assert_eq!(
            dense_operand(&r.view(), &[2, 3]),
            Some(DenseOperand::RowBroadcast { rows: 2, inner: 3 })
        );
        for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
            let fast = run(op, &l, &r, &[2, 3], DataType::Float32);
            let slow = run(
                op,
                &l,
                &strided_f32(&[2, 1], &[10., 20.]),
                &[2, 3],
                DataType::Float32,
            );
            assert_eq!(fast, slow, "rhs RowBroadcast {:?}", op.name());

            let fast_rev = run(op, &r, &l, &[2, 3], DataType::Float32);
            let slow_rev = run(
                op,
                &strided_f32(&[2, 1], &[10., 20.]),
                &l,
                &[2, 3],
                DataType::Float32,
            );
            assert_eq!(fast_rev, slow_rev, "lhs RowBroadcast {:?}", op.name());
        }
    }

    #[test]
    fn outer_product_repeat_and_row_broadcast_match_strided_bitwise() {
        let vec_vals: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
        let row_vals = [0.5f32, -1.25, 2.0, 0.125];
        let v = Owned::f32(&[1, 1, 1, 16], &vec_vals);
        let r = Owned::f32(&[1, 1, 4, 1], &row_vals);
        let out_shape = [1, 1, 4, 16];
        for op in [BinOp::Sub, BinOp::Mul, BinOp::Div] {
            let fast = run(op, &v, &r, &out_shape, DataType::Float32);
            let slow = run(
                op,
                &strided_f32(&[1, 1, 1, 16], &vec_vals),
                &r,
                &out_shape,
                DataType::Float32,
            );
            assert_eq!(fast, slow, "Repeat x RowBroadcast {:?}", op.name());

            let fast_rev = run(op, &r, &v, &out_shape, DataType::Float32);
            let slow_rev = run(
                op,
                &r,
                &strided_f32(&[1, 1, 1, 16], &vec_vals),
                &out_shape,
                DataType::Float32,
            );
            assert_eq!(fast_rev, slow_rev, "RowBroadcast x Repeat {:?}", op.name());
        }
    }

    /// A mismatched trailing extent must not be mistaken for a repeat.
    #[test]
    fn non_suffix_shapes_are_declined() {
        let r = Owned::f32(&[4], &[1., 2., 3., 4.]);
        assert!(dense_operand(&r.view(), &[2, 3]).is_none());
        let r = Owned::f32(&[2, 3, 4], &[0.; 24]);
        assert!(dense_operand(&r.view(), &[3, 4]).is_none());
    }

    #[test]
    fn dense_binary_fast_paths_reject_reversed_unaligned_device_and_handle_uninit_outputs() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;

        // 1. Reversed dense views (negative strides) must decline `binary_contiguous`
        //    and still compute exact logical results via the general strided path.
        let mut lhs_buf = [10.0f32, 20.0, 30.0, 40.0];
        let mut rhs_buf = [1.0f32, 2.0, 3.0, 4.0];
        let mut out_buf = [0.0f32; 4];
        let shape = [4usize];
        let rev_strides = [-1i64];
        let lhs_rev = TensorView::new(
            DevicePtr(unsafe { lhs_buf.as_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        let rhs_rev = TensorView::new(
            DevicePtr(unsafe { rhs_buf.as_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        let mut out_rev = TensorMut::new(
            DevicePtrMut(unsafe { out_buf.as_mut_ptr().add(3).cast() }),
            DataType::Float32,
            &shape,
            &rev_strides,
            DeviceId::cpu(),
        );
        assert!(
            !binary_contiguous(BinOp::Mul, &[lhs_rev, rhs_rev], &mut out_rev),
            "negative strides must decline binary_contiguous"
        );
        BinaryKernel {
            op: BinOp::Mul,
            flops: None,
        }
        .execute(&[lhs_rev, rhs_rev], std::slice::from_mut(&mut out_rev))
        .unwrap();
        assert_eq!(out_buf, [10.0, 40.0, 90.0, 160.0]);

        // 2. Non-host device and unaligned pointers must decline fast paths cleanly.
        let cuda_in = TensorView::new(
            DevicePtr(lhs_buf.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cuda(0),
        );
        let cpu_in = TensorView::new(
            DevicePtr(rhs_buf.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        let mut cpu_out = TensorMut::new(
            DevicePtrMut(out_buf.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        assert!(!binary_contiguous(
            BinOp::Mul,
            &[cuda_in, cpu_in],
            &mut cpu_out
        ));
        let mut unaligned_storage = [0u32; 8];
        let unaligned_ptr = unsafe { unaligned_storage.as_mut_ptr().cast::<u8>().add(1) };
        let mut unaligned_out = TensorMut::new(
            DevicePtrMut(unaligned_ptr.cast()),
            DataType::Float32,
            &shape,
            &[1],
            DeviceId::cpu(),
        );
        assert!(!binary_contiguous(
            BinOp::Mul,
            &[
                TensorView::new(
                    DevicePtr(lhs_buf.as_ptr().cast()),
                    DataType::Float32,
                    &shape,
                    &[1],
                    DeviceId::cpu()
                ),
                cpu_in
            ],
            &mut unaligned_out
        ));

        // 3. Empty tensor: null pointers must decline (so general validation
        //    reports InvalidTensorView), while valid dangling empty views and
        //    huge-prefix empty broadcasts no-op without multiplying overflowing dims.
        let empty_shape = [0usize, 4];
        let empty_strides = [4i64, 1];
        let null_in = TensorView::new(
            DevicePtr(std::ptr::null()),
            DataType::Float32,
            &empty_shape,
            &empty_strides,
            DeviceId::cpu(),
        );
        let mut null_out = TensorMut::new(
            DevicePtrMut(std::ptr::null_mut()),
            DataType::Float32,
            &empty_shape,
            &empty_strides,
            DeviceId::cpu(),
        );
        assert!(!binary_contiguous(
            BinOp::Mul,
            &[null_in, null_in],
            &mut null_out
        ));
        let dangling_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &empty_strides,
            DeviceId::cpu(),
        );
        let mut dangling_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &empty_strides,
            DeviceId::cpu(),
        );
        assert!(binary_contiguous(
            BinOp::Mul,
            &[dangling_in, dangling_in],
            &mut dangling_out
        ));
        let big = 1usize << 32;
        let big_empty_a = [big, big, 0];
        let big_empty_a_st = [0i64, 0, 1];
        let big_b = [2usize, 1, 1, 1];
        let big_b_st = [1i64, 1, 1, 1];
        let big_out = [2usize, big, big, 0];
        let big_out_st = [0i64, 0, 0, 1];
        let b_vals = [1.0f32, 2.0];
        let av_big = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &big_empty_a,
            &big_empty_a_st,
            DeviceId::cpu(),
        );
        let bv_big = TensorView::new(
            DevicePtr(b_vals.as_ptr().cast()),
            DataType::Float32,
            &big_b,
            &big_b_st,
            DeviceId::cpu(),
        );
        let mut ov_big = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &big_out,
            &big_out_st,
            DeviceId::cpu(),
        );
        assert!(binary_broadcast_contiguous(
            BinOp::Mul,
            &[av_big, bv_big],
            &mut ov_big
        ));

        // 4. Uninitialized `MaybeUninit<f32>` outputs across every dense binary route
        //    (same-shape, scalar broadcast, row broadcast, outer broadcast, full-batch-repeat,
        //    and batched-outer-broadcast).
        let run_uninit_f32 = |op: BinOp,
                              a: &[f32],
                              a_shape: &[usize],
                              b: &[f32],
                              b_shape: &[usize],
                              out_shape: &[usize]|
         -> Vec<f32> {
            let n: usize = out_shape.iter().product();
            let a_st = nxrt_ir::compute_contiguous_strides(a_shape).unwrap();
            let b_st = nxrt_ir::compute_contiguous_strides(b_shape).unwrap();
            let o_st = nxrt_ir::compute_contiguous_strides(out_shape).unwrap();
            let av = TensorView::new(
                DevicePtr(a.as_ptr().cast()),
                DataType::Float32,
                a_shape,
                &a_st,
                DeviceId::cpu(),
            );
            let bv = TensorView::new(
                DevicePtr(b.as_ptr().cast()),
                DataType::Float32,
                b_shape,
                &b_st,
                DeviceId::cpu(),
            );
            let mut uninit = vec![MaybeUninit::<f32>::uninit(); n];
            let mut ov = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                out_shape,
                &o_st,
                DeviceId::cpu(),
            );
            assert!(
                binary_contiguous(op, &[av, bv], &mut ov)
                    || binary_broadcast_contiguous(op, &[av, bv], &mut ov),
                "expected dense fast path for {a_shape:?} op {b_shape:?} -> {out_shape:?}"
            );
            uninit
                .into_iter()
                .map(|s| unsafe { s.assume_init() })
                .collect()
        };

        // Same-shape
        assert_eq!(
            run_uninit_f32(
                BinOp::Mul,
                &[1., 2., 3., 4.],
                &[4],
                &[2., 3., 4., 5.],
                &[4],
                &[4]
            ),
            vec![2., 6., 12., 20.]
        );
        // Scalar broadcast
        assert_eq!(
            run_uninit_f32(BinOp::Sub, &[1., 2., 3., 4.], &[4], &[0.5], &[], &[4]),
            vec![0.5, 1.5, 2.5, 3.5]
        );
        // Row broadcast
        assert_eq!(
            run_uninit_f32(
                BinOp::Mul,
                &[1., 2., 3., 4., 5., 6.],
                &[2, 3],
                &[10., 20.],
                &[2, 1],
                &[2, 3]
            ),
            vec![10., 20., 30., 80., 100., 120.]
        );
        // Outer broadcast (`[2, 1] * [3]`)
        assert_eq!(
            run_uninit_f32(
                BinOp::Mul,
                &[2., 3.],
                &[2, 1],
                &[10., 20., 30.],
                &[3],
                &[2, 3]
            ),
            vec![20., 40., 60., 30., 60., 90.]
        );
        // Full x BatchRepeat (`[2, 2, 2] * [2, 1, 2]`)
        assert_eq!(
            run_uninit_f32(
                BinOp::Mul,
                &[1., 2., 3., 4., 5., 6., 7., 8.],
                &[2, 2, 2],
                &[10., 20., 30., 40.],
                &[2, 1, 2],
                &[2, 2, 2]
            ),
            vec![10., 40., 30., 80., 150., 240., 210., 320.]
        );
        // RowBroadcast x BatchRepeat (`[2, 2, 1] * [2, 1, 2]`)
        assert_eq!(
            run_uninit_f32(
                BinOp::Mul,
                &[1., 2., 3., 4.],
                &[2, 2, 1],
                &[10., 20., 30., 40.],
                &[2, 1, 2],
                &[2, 2, 2]
            ),
            vec![10., 20., 20., 40., 90., 120., 120., 160.]
        );

        // 5. Uninitialized `MaybeUninit<u16>` (BF16) output through staged half paths
        //    (both same-shape and row-broadcast, width 19 >= 17 to exercise NEON 8-wide,
        //    AVX2 16-wide vector stores, and scalar tails).
        let cols = 19usize;
        let bf_a: Vec<u16> = (0..2 * cols)
            .map(|i| half::bf16::from_f32((i as f32 - 19.0) * 0.5).to_bits())
            .collect();
        let bf_b: Vec<u16> = (0..2 * cols)
            .map(|i| half::bf16::from_f32(1.0 + (i % 5) as f32 * 0.5).to_bits())
            .collect();
        let bf_row: Vec<u16> = [2.0f32, -0.5]
            .into_iter()
            .map(|v| half::bf16::from_f32(v).to_bits())
            .collect();
        let mat_shape = [2usize, cols];
        let mat_strides = [cols as i64, 1];
        let av = TensorView::new(
            DevicePtr(bf_a.as_ptr().cast()),
            DataType::BFloat16,
            &mat_shape,
            &mat_strides,
            DeviceId::cpu(),
        );
        let bv = TensorView::new(
            DevicePtr(bf_b.as_ptr().cast()),
            DataType::BFloat16,
            &mat_shape,
            &mat_strides,
            DeviceId::cpu(),
        );
        let mut bf_same_uninit = vec![MaybeUninit::<u16>::uninit(); 2 * cols];
        let mut ov_same = TensorMut::new(
            DevicePtrMut(bf_same_uninit.as_mut_ptr().cast()),
            DataType::BFloat16,
            &mat_shape,
            &mat_strides,
            DeviceId::cpu(),
        );
        assert!(binary_contiguous(BinOp::Mul, &[av, bv], &mut ov_same));
        for (i, slot) in bf_same_uninit.into_iter().enumerate() {
            let got = unsafe { slot.assume_init() };
            let want = half::bf16::from_f32(
                half::bf16::from_bits(bf_a[i]).to_f32() * half::bf16::from_bits(bf_b[i]).to_f32(),
            )
            .to_bits();
            assert_eq!(got, want, "same-shape bf16 uninit mismatch at {i}");
        }

        let rv = TensorView::new(
            DevicePtr(bf_row.as_ptr().cast()),
            DataType::BFloat16,
            &[2, 1],
            &[1, 1],
            DeviceId::cpu(),
        );
        let mut bf_row_uninit = vec![MaybeUninit::<u16>::uninit(); 2 * cols];
        let mut ov_row = TensorMut::new(
            DevicePtrMut(bf_row_uninit.as_mut_ptr().cast()),
            DataType::BFloat16,
            &mat_shape,
            &mat_strides,
            DeviceId::cpu(),
        );
        assert!(binary_broadcast_contiguous(
            BinOp::Mul,
            &[av, rv],
            &mut ov_row
        ));
        for (i, slot) in bf_row_uninit.into_iter().enumerate() {
            let got = unsafe { slot.assume_init() };
            let row_scale = half::bf16::from_bits(bf_row[i / cols]).to_f32();
            let want =
                half::bf16::from_f32(half::bf16::from_bits(bf_a[i]).to_f32() * row_scale).to_bits();
            assert_eq!(got, want, "row-broadcast bf16 uninit mismatch at {i}");
        }

        let _ = (&mut lhs_buf, &mut rhs_buf);
    }
}

/// The staged f16/bf16 binary path must be a pure speed-up of the scalar loop
/// it replaces: same `to_acc`, same combiner, same `from_acc`, therefore the
/// same *bits*. These compare against that scalar formula directly rather than
/// against approximate expectations, and use adversarial inputs (signed zero,
/// ±inf, quiet and signalling NaN, both subnormal edges, f16 overflow, and
/// values engineered to land on an f16 rounding tie) so a rounding or
/// NaN-handling difference cannot hide behind float equality.
#[cfg(all(
    test,
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
mod half_binary_staging_tests {
    use super::*;

    const OPS: [BinOp; 6] = [
        BinOp::Sub,
        BinOp::Mul,
        BinOp::Div,
        BinOp::Min,
        BinOp::Max,
        BinOp::Sum,
    ];

    /// Deterministic xorshift so the sweep is reproducible in CI.
    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0
        }
    }

    /// f32 values chosen to stress every part of the 16-bit round trip.
    fn adversarial_f32(count: usize) -> Vec<f32> {
        let mut v = vec![
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7f80_0001), // signalling NaN
            f32::from_bits(0xff80_0001), // negative signalling NaN
            65504.0,                     // f16::MAX
            -65504.0,
            65520.0,                     // rounds to f16 infinity
            6.097e-5,                    // f16 smallest normal
            f32::from_bits(0x3380_0000), // 2^-24: f16 smallest subnormal
            f32::from_bits(0x3300_0000), // 2^-25: an exact tie to zero
            f32::from_bits(0x33c0_0000), // 1.5 * 2^-24: an exact tie away from zero
            3.4028235e38,
            -3.4028235e38,
            1.1754944e-38, // f32 smallest normal
            1e-45,         // f32 subnormal
        ];
        let mut rng = Rng(0x9e37_79b9);
        while v.len() < count {
            // Mostly in-range magnitudes so the arithmetic itself is meaningful,
            // with a slice of raw bit patterns for the pathological tail.
            let r = rng.next();
            v.push(if r.is_multiple_of(8) {
                f32::from_bits(rng.next())
            } else {
                ((r as f64 / u32::MAX as f64) as f32 - 0.5) * 128.0
            });
        }
        v.truncate(count);
        v
    }

    /// Bit-exact reference: exactly what `binary_contiguous_typed` /
    /// `broadcast_loops` compute element by element.
    fn reference<T: NumericElem<Acc = f32>>(op: BinOp, lhs: &[T], rhs: &[T], n: usize) -> Vec<u16> {
        (0..n)
            .map(|i| {
                let a = lhs[i % lhs.len()].to_acc();
                let b = rhs[i % rhs.len()].to_acc();
                T::from_acc(op.apply(a, b))
            })
            .map(|t| {
                // `T` is a `repr(transparent)` newtype over `u16`.
                let mut bits = 0u16;
                // SAFETY: `size_of::<T>() == size_of::<u16>()`, asserted below.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::from_ref(&t).cast::<u16>(),
                        &mut bits,
                        1,
                    )
                };
                bits
            })
            .collect()
    }

    fn bits_of<T>(v: &[T]) -> &[u16] {
        assert_eq!(std::mem::size_of::<T>(), 2);
        // SAFETY: caller only passes `half::f16`/`half::bf16`.
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u16>(), v.len()) }
    }

    fn check<T: NumericElem<Acc = f32> + Copy>(label: &str, lhs: &[T], rhs: &[T], n: usize) {
        for op in OPS {
            let want = reference::<T>(op, lhs, rhs, n);
            let mut got = vec![T::from_acc(0.0); n];
            assert!(
                try_half_binary::<T>(op, lhs, rhs, &mut got),
                "{label}: staged 16-bit path declined {}",
                op.name()
            );
            let got_bits = bits_of(&got);
            for i in 0..n {
                let (a, b) = (lhs[i % lhs.len()].to_acc(), rhs[i % rhs.len()].to_acc());
                if (a.is_nan() && b.is_nan()) || (cfg!(miri) && (a.is_nan() || b.is_nan())) {
                    // Which NaN payload survives is not fixed: see
                    // `nan_payload_choice_only_differs_when_both_operands_are_nan`
                    // (and Miri intentionally varies NaN sign/payload on FP arithmetic).
                    assert!(
                        got[i].to_acc().is_nan(),
                        "{label}: {} lost NaN at i={i}",
                        op.name()
                    );
                    continue;
                }
                assert_eq!(
                    got_bits[i],
                    want[i],
                    "{label}: {} diverged at i={i} (n={n}, |lhs|={}, |rhs|={}): \
                     lhs={:#06x} rhs={:#06x} got={:#06x} want={:#06x}",
                    op.name(),
                    lhs.len(),
                    rhs.len(),
                    bits_of(lhs)[i % lhs.len()],
                    bits_of(rhs)[i % rhs.len()],
                    got_bits[i],
                    want[i]
                );
            }
        }
    }

    /// Lengths that straddle `HALF_STAGE_CHUNK` in both directions, plus repeat
    /// blocks that do not divide the chunk so `HalfSide::stage`'s wrap-around
    /// is exercised on a boundary rather than only at offset 0.
    const LENS: [usize; 9] = [1, 2, 7, 1023, 1024, 1025, 2048, 3000, 4097];
    const REPEATS: [usize; 6] = [1, 3, 7, 512, 1000, 1024];

    #[test]
    fn f16_staged_binary_matches_the_scalar_path_bitwise() {
        if !HalfKind::F16.available() {
            return;
        }
        for n in LENS {
            let src = adversarial_f32(n * 2);
            let a: Vec<half::f16> = src[..n].iter().map(|&f| half::f16::from_f32(f)).collect();
            let b: Vec<half::f16> = src[n..].iter().map(|&f| half::f16::from_f32(f)).collect();
            check("f16 same-shape", &a, &b, n);
            check("f16 scalar rhs", &a, &b[..1], n);
            check("f16 scalar lhs", &a[..1], &b, n);
            for r in REPEATS {
                if r > n {
                    continue;
                }
                check("f16 suffix rhs", &a, &b[..r], n);
                check("f16 suffix lhs", &a[..r], &b, n);
            }
            // Both operands repeat: the modulo arm of `broadcast_loops`.
            if n >= 7 {
                check("f16 both repeat", &a[..7], &b[..3], n);
            }
        }
    }

    #[test]
    fn bf16_staged_binary_matches_the_scalar_path_bitwise() {
        if !HalfKind::Bf16.available() {
            return;
        }
        for n in LENS {
            let src = adversarial_f32(n * 2);
            let a: Vec<half::bf16> = src[..n].iter().map(|&f| half::bf16::from_f32(f)).collect();
            let b: Vec<half::bf16> = src[n..].iter().map(|&f| half::bf16::from_f32(f)).collect();
            check("bf16 same-shape", &a, &b, n);
            check("bf16 scalar rhs", &a, &b[..1], n);
            check("bf16 scalar lhs", &a[..1], &b, n);
            for r in REPEATS {
                if r > n {
                    continue;
                }
                check("bf16 suffix rhs", &a, &b[..r], n);
            }
            if n >= 7 {
                check("bf16 both repeat", &a[..7], &b[..3], n);
            }
        }
    }

    /// Every bf16 bit pattern on the left against a fixed adversarial right
    /// operand — including signalling NaNs, which is what pins
    /// `widen_quieting` rather than the raw shift widen.
    #[test]
    fn bf16_exhaustive_left_operand_matches_the_scalar_path() {
        if !HalfKind::Bf16.available() {
            return;
        }
        let a: Vec<half::bf16> = (0..=u16::MAX).map(half::bf16::from_bits).collect();
        let n = a.len();
        let src = adversarial_f32(n);
        let b: Vec<half::bf16> = src.iter().map(|&f| half::bf16::from_f32(f)).collect();
        check("bf16 exhaustive", &a, &b, n);
        check("bf16 exhaustive scalar rhs", &a, &b[..1], n);
    }

    /// Same sweep for f16.
    #[test]
    fn f16_exhaustive_left_operand_matches_the_scalar_path() {
        if !HalfKind::F16.available() {
            return;
        }
        let a: Vec<half::f16> = (0..=u16::MAX).map(half::f16::from_bits).collect();
        let n = a.len();
        let src = adversarial_f32(n);
        let b: Vec<half::f16> = src.iter().map(|&f| half::f16::from_f32(f)).collect();
        check("f16 exhaustive", &a, &b, n);
        check("f16 exhaustive scalar rhs", &a, &b[..1], n);
    }

    /// Non-16-bit dtypes must not be diverted, and the output must be left
    /// untouched when the path declines.
    #[test]
    fn wider_dtypes_are_declined_untouched() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        let mut out = [f32::NAN; 3];
        assert!(!try_half_binary::<f32>(BinOp::Mul, &a, &b, &mut out));
        assert!(out.iter().all(|v| v.is_nan()));

        let a = [1.0f64, 2.0];
        let b = [4.0f64, 5.0];
        let mut out = [f64::NAN; 2];
        assert!(!try_half_binary::<f64>(BinOp::Mul, &a, &b, &mut out));
        assert!(out.iter().all(|v| v.is_nan()));
    }

    /// A zero-length operand against a non-empty output is declined rather than
    /// dividing by zero in the repeat modulo.
    #[test]
    fn empty_operand_against_non_empty_output_is_declined() {
        let a: [half::f16; 0] = [];
        let b = [half::f16::ONE];
        let mut out = [half::f16::ZERO; 4];
        assert!(!try_half_binary::<half::f16>(BinOp::Mul, &a, &b, &mut out));
        // Empty output is fine either way; it must not panic.
        let mut empty: [half::f16; 0] = [];
        let _ = try_half_binary::<half::f16>(BinOp::Mul, &a, &a, &mut empty);
    }

    /// End-to-end through the kernel, so the staged path is proven reachable
    /// from `BinaryKernel`/`AddKernel` and not just callable in isolation.
    #[test]
    fn kernel_level_f16_broadcast_matches_the_reference() {
        if !HalfKind::F16.available() {
            return;
        }
        use crate::kernels::testutil::Owned;
        let n = 4096usize;
        let src = adversarial_f32(n);
        let a = Owned::f16(&[n], &src);
        let k = Owned::f16(&[], &[0.75]);
        let a_h: Vec<half::f16> = src.iter().map(|&f| half::f16::from_f32(f)).collect();
        let k_h = [half::f16::from_f32(0.75)];

        for op in [BinOp::Mul, BinOp::Sub, BinOp::Div] {
            let kernel = BinaryKernel { op, flops: None };
            let mut out = Owned::zeros(DataType::Float16, &[n]);
            kernel
                .execute(&[a.view(), k.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(
                out.to_u16_bits(),
                reference::<half::f16>(op, &a_h, &k_h, n),
                "{} f16 scalar broadcast diverged end to end",
                op.name()
            );
        }
    }

    /// The one place the staged path is *not* bit-identical to a naive scalar
    /// loop, pinned rather than papered over.
    ///
    /// Vectorising a commutative fold lets the compiler pick either operand
    /// order, and x86 multiply/add returns the **first** NaN operand quieted, so
    /// when *both* operands are NaN the surviving payload can be the right one
    /// instead of the left one. IEEE-754 and ONNX both leave NaN payload
    /// propagation unspecified, and the already-merged `f32` dense loop has
    /// exactly the same property, so this is shared behaviour of the dense
    /// paths, not something the 16-bit staging introduces.
    ///
    /// The test asserts the two halves of that claim: (1) for `f16` the
    /// divergence happens **only** when both operands are NaN, for the two
    /// commutative ops, and the result is always still NaN; (2) the `f32` dense
    /// path already commutes NaN operands the same way.
    #[test]
    fn nan_payload_choice_only_differs_when_both_operands_are_nan() {
        if !HalfKind::F16.available() {
            return;
        }
        let lhs: Vec<half::f16> = (0..=u16::MAX).map(half::f16::from_bits).collect();
        let mut rng = Rng(0x1234_5678);
        let rhs: Vec<half::f16> = (0..=u16::MAX)
            .map(|_| half::f16::from_bits((rng.next() >> 8) as u16))
            .collect();
        let n = lhs.len();
        for op in OPS {
            let mut got = vec![half::f16::ZERO; n];
            assert!(try_half_binary::<half::f16>(op, &lhs, &rhs, &mut got));
            let want = reference::<half::f16>(op, &lhs, &rhs, n);
            let mut both_nan_diffs = 0;
            for i in 0..n {
                if got[i].to_bits() == want[i] {
                    continue;
                }
                assert!(
                    lhs[i].is_nan() && rhs[i].is_nan(),
                    "{} diverged at i={i} without two NaN operands: lhs={:#06x} rhs={:#06x}",
                    op.name(),
                    lhs[i].to_bits(),
                    rhs[i].to_bits()
                );
                assert!(
                    got[i].is_nan(),
                    "{} turned NaN op NaN into a number",
                    op.name()
                );
                both_nan_diffs += 1;
            }
            // Only the commutative folds can be reassociated this way.
            if !matches!(op, BinOp::Mul | BinOp::Sum) {
                assert_eq!(
                    both_nan_diffs,
                    0,
                    "{} is not commutative and must be bit-exact everywhere",
                    op.name()
                );
            }
        }
    }

    /// Half of the claim above: the `f32` dense path, which is already on
    /// `main`, is subject to exactly the same NaN-payload freedom. Which
    /// payload survives depends on whether the loop was vectorised (it is in
    /// release, is not in debug), so the assertion is the *contract* — the
    /// result is a NaN carrying one of the two operand payloads, quieted —
    /// rather than a specific bit pattern.
    #[test]
    fn f32_dense_path_propagates_one_of_the_two_nan_payloads() {
        use crate::kernels::testutil::Owned;
        let x = f32::from_bits(0xffc0_0003);
        let y = f32::from_bits(0xff80_0007);
        let a = Owned::f32(&[8], &[x; 8]);
        let b = Owned::f32(&[8], &[y; 8]);
        let mut out = Owned::zeros_f32(&[8]);
        BinaryKernel {
            op: BinOp::Mul,
            flops: None,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        for got in out.to_f32() {
            assert!(got.is_nan(), "f32 dense Mul turned NaN * NaN into a number");
            let bits = got.to_bits();
            // Quieted x, or quieted y.
            assert!(
                bits == x.to_bits() | 0x0040_0000 || bits == y.to_bits() | 0x0040_0000,
                "f32 dense Mul invented a NaN payload: {bits:#010x}"
            );
        }
    }

    /// Row-broadcast staging (`[R, C] op [R, 1]` and `[R, 1] op [R, C]`)
    /// must match the scalar `NumericElem` reference bit-for-bit across
    /// chunk boundaries for both `f16` and `bf16`.
    #[test]
    fn half_row_broadcast_matches_reference_across_chunk_boundaries() {
        let rows = 5usize;
        for inner in [1usize, 7, 16, HALF_STAGE_CHUNK - 1, HALF_STAGE_CHUNK + 19] {
            let n = rows * inner;
            let full_src = adversarial_f32(n);
            let row_src = adversarial_f32(rows + 3)[3..].to_vec();

            if HalfKind::F16.available() {
                let full_h: Vec<half::f16> =
                    full_src.iter().map(|&f| half::f16::from_f32(f)).collect();
                let row_h: Vec<half::f16> =
                    row_src.iter().map(|&f| half::f16::from_f32(f)).collect();
                for lhs_is_row in [false, true] {
                    for op in OPS {
                        let mut got = vec![half::f16::ZERO; n];
                        let (lhs, rhs) = if lhs_is_row {
                            (row_h.as_slice(), full_h.as_slice())
                        } else {
                            (full_h.as_slice(), row_h.as_slice())
                        };
                        assert!(try_half_row_broadcast(
                            op, lhs, rhs, &mut got, rows, inner, lhs_is_row
                        ));
                        for (r, &row_val) in row_h.iter().enumerate() {
                            let s = row_val.to_acc();
                            for c in 0..inner {
                                let i = r * inner + c;
                                let v = full_h[i].to_acc();
                                let (a, b) = if lhs_is_row { (s, v) } else { (v, s) };
                                if (a.is_nan() && b.is_nan())
                                    || (cfg!(miri) && (a.is_nan() || b.is_nan()))
                                {
                                    assert!(got[i].is_nan());
                                } else {
                                    let want = half::f16::from_f32(op.apply(a, b)).to_bits();
                                    assert_eq!(
                                        got[i].to_bits(),
                                        want,
                                        "f16 row broadcast {} (lhs_is_row={lhs_is_row}, inner={inner}) mismatch at ({r},{c})",
                                        op.name()
                                    );
                                }
                            }
                        }
                    }
                }
            }

            if HalfKind::Bf16.available() {
                let full_b: Vec<half::bf16> =
                    full_src.iter().map(|&f| half::bf16::from_f32(f)).collect();
                let row_b: Vec<half::bf16> =
                    row_src.iter().map(|&f| half::bf16::from_f32(f)).collect();
                for lhs_is_row in [false, true] {
                    for op in OPS {
                        let mut got = vec![half::bf16::ZERO; n];
                        let (lhs, rhs) = if lhs_is_row {
                            (row_b.as_slice(), full_b.as_slice())
                        } else {
                            (full_b.as_slice(), row_b.as_slice())
                        };
                        assert!(try_half_row_broadcast(
                            op, lhs, rhs, &mut got, rows, inner, lhs_is_row
                        ));
                        for (r, &row_val) in row_b.iter().enumerate() {
                            let s = row_val.to_acc();
                            for c in 0..inner {
                                let i = r * inner + c;
                                let v = full_b[i].to_acc();
                                let (a, b) = if lhs_is_row { (s, v) } else { (v, s) };
                                if (a.is_nan() && b.is_nan())
                                    || (cfg!(miri) && (a.is_nan() || b.is_nan()))
                                {
                                    assert!(got[i].is_nan());
                                } else {
                                    let want = half::bf16::from_f32(op.apply(a, b)).to_bits();
                                    assert_eq!(
                                        got[i].to_bits(),
                                        want,
                                        "bf16 row broadcast {} (lhs_is_row={lhs_is_row}, inner={inner}) mismatch at ({r},{c})",
                                        op.name()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
