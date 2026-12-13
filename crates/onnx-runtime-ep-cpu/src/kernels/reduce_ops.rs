//! Additional CPU reduction kernels: `ReduceSum`, `ReduceMax`, `ReduceMin`,
//! `ReduceProd`, `ReduceSumSquare`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, and
//! `ReduceLogSumExp` (`docs/architecture/ORT2.md` §4.4).
//!
//! These complement [`reduce::ReduceMeanKernel`](super::reduce) and share its
//! reduce-walk structure, but add support for the **modern input signature**:
//! at opset 13 (`ReduceSum`) / opset 18 (the others) the reduced axes moved
//! from the `axes` *attribute* to an optional second *input* tensor. This kernel
//! resolves axes from input 1 when present, falling back to the attribute, then
//! to "reduce all axes".
//!
//! `noop_with_empty_axes` (opset 18, default 0) selects identity vs reduce-all
//! only when the optional axes *input* is explicitly present and empty.
//!
//! The output view's own shape (keepdims-aware) governs the write; the produced
//! dense buffer matches it element-for-element because reduced axes contribute
//! either a retained size-1 dim (keepdims) or nothing (squeezed).

use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, compute_contiguous_strides};

use super::{check_arity, to_dense_bytes, to_dense_i64, write_dense_bytes};
use crate::strided::{next_index, numel};

/// The reduction to apply over the selected axes.
#[derive(Clone, Copy)]
enum ReduceOp {
    Sum,
    Max,
    Min,
    Prod,
    SumSquare,
    L1,
    L2,
    LogSum,
    LogSumExp,
}

impl ReduceOp {
    fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "ReduceSum",
            ReduceOp::Max => "ReduceMax",
            ReduceOp::Min => "ReduceMin",
            ReduceOp::Prod => "ReduceProd",
            ReduceOp::SumSquare => "ReduceSumSquare",
            ReduceOp::L1 => "ReduceL1",
            ReduceOp::L2 => "ReduceL2",
            ReduceOp::LogSum => "ReduceLogSum",
            ReduceOp::LogSumExp => "ReduceLogSumExp",
        }
    }

    /// The identity/accumulator seed for an empty reduction group.
    fn init(self) -> f32 {
        match self {
            ReduceOp::Sum
            | ReduceOp::SumSquare
            | ReduceOp::L1
            | ReduceOp::L2
            | ReduceOp::LogSum
            | ReduceOp::LogSumExp => 0.0,
            ReduceOp::Prod => 1.0,
            ReduceOp::Max => f32::NEG_INFINITY,
            ReduceOp::Min => f32::INFINITY,
        }
    }

    /// Fold accumulator `acc` with a new element `x`.
    fn fold(self, acc: f32, x: f32) -> f32 {
        match self {
            ReduceOp::Sum | ReduceOp::LogSum => acc + x,
            ReduceOp::Prod => acc * x,
            ReduceOp::SumSquare | ReduceOp::L2 => acc + x * x,
            ReduceOp::L1 => acc + x.abs(),
            // This is replaced by the stable two-accumulator path in `execute`.
            ReduceOp::LogSumExp => acc + x.exp(),
            // Max/Min propagate NaN (numpy semantics) — Rust's f32::max/min
            // suppress it, so guard explicitly.
            ReduceOp::Max => {
                if acc.is_nan() || x.is_nan() {
                    f32::NAN
                } else {
                    acc.max(x)
                }
            }
            ReduceOp::Min => {
                if acc.is_nan() || x.is_nan() {
                    f32::NAN
                } else {
                    acc.min(x)
                }
            }
        }
    }

    /// Final map applied to each accumulated group.
    fn finish(self, acc: f32) -> f32 {
        match self {
            ReduceOp::L2 => acc.sqrt(),
            ReduceOp::LogSum | ReduceOp::LogSumExp => acc.ln(),
            _ => acc,
        }
    }
}

/// Reduction kernel carrying the op, the attribute `axes` (opset < 13/18),
/// `keepdims` and `noop_with_empty_axes`.
pub struct ReduceKernel {
    op: ReduceOp,
    axes_attr: Option<Vec<i64>>,
    keepdims: bool,
    noop_with_empty_axes: bool,
}

macro_rules! reduce_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory reading `axes` (optional attribute), `keepdims` (default 1)
        /// and `noop_with_empty_axes` (default 0).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                let axes_attr = node
                    .attr("axes")
                    .and_then(|a| a.as_ints())
                    .map(<[i64]>::to_vec);
                let keepdims = node.attr("keepdims").and_then(|a| a.as_int()).unwrap_or(1) != 0;
                let noop_with_empty_axes = node
                    .attr("noop_with_empty_axes")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0)
                    != 0;
                Ok(Box::new(ReduceKernel {
                    op: $variant,
                    axes_attr,
                    keepdims,
                    noop_with_empty_axes,
                }))
            }
        }
    };
}

reduce_factory!(ReduceSumFactory, ReduceOp::Sum);
reduce_factory!(ReduceMaxFactory, ReduceOp::Max);
reduce_factory!(ReduceMinFactory, ReduceOp::Min);
reduce_factory!(ReduceProdFactory, ReduceOp::Prod);
reduce_factory!(ReduceSumSquareFactory, ReduceOp::SumSquare);
reduce_factory!(ReduceL1Factory, ReduceOp::L1);
reduce_factory!(ReduceL2Factory, ReduceOp::L2);
reduce_factory!(ReduceLogSumFactory, ReduceOp::LogSum);
reduce_factory!(ReduceLogSumExpFactory, ReduceOp::LogSumExp);

impl Kernel for ReduceKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(self.op.name(), inputs, outputs, 1, 2, 1)?;
        if matches!(self.op, ReduceOp::Max | ReduceOp::Min) && inputs[0].dtype == DataType::Bool {
            return self.execute_bool(inputs, &mut outputs[0]);
        }
        if matches!(inputs[0].dtype, DataType::Int64 | DataType::Int32)
            && matches!(
                self.op,
                ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min | ReduceOp::Prod
            )
        {
            return self.execute_integer(inputs, &mut outputs[0]);
        }
        if inputs[0].dtype == DataType::Float64
            && matches!(
                self.op,
                ReduceOp::Sum | ReduceOp::LogSum | ReduceOp::LogSumExp
            )
        {
            return self.execute_f64(inputs, &mut outputs[0]);
        }
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;

        let kept_shape: Vec<usize> = (0..rank)
            .filter(|&d| !reduce[d])
            .map(|d| in_shape[d])
            .collect();
        let kept_count = numel(&kept_shape);

        // Zero-allocation contiguous Float32 single-axis fast path for ReduceSum.
        if matches!(self.op, ReduceOp::Sum)
            && inputs[0].dtype == DataType::Float32
            && outputs[0].dtype == DataType::Float32
            && inputs[0].is_contiguous()
            && outputs[0].is_contiguous()
            && inputs[0].data_ptr::<f32>().is_aligned()
            && outputs[0].data_ptr_mut::<f32>().is_aligned()
            && reduce.iter().filter(|&&r| r).count() == 1
            && numel(in_shape) > 0
        {
            let in_start = inputs[0].data_ptr::<u8>() as usize;
            let in_end = in_start.saturating_add(inputs[0].byte_size());
            let out_start = outputs[0].data_ptr_mut::<u8>() as usize;
            let out_end = out_start.saturating_add(outputs[0].byte_size());
            if !(out_start < in_end && in_start < out_end) {
                let axis = reduce.iter().position(|&r| r).unwrap();
                let outer: usize = in_shape[..axis].iter().product();
                let red = in_shape[axis];
                let inner: usize = in_shape[axis + 1..].iter().product();
                if outer * inner == outputs[0].numel() {
                    crate::strided::validate_host_storage::<f32>("ReduceSum", "X", &inputs[0])?;
                    crate::dtype::validate_host_output("ReduceSum", &outputs[0])?;
                    // SAFETY: validated disjoint contiguous aligned Float32 buffers.
                    let src = unsafe {
                        std::slice::from_raw_parts(inputs[0].data_ptr::<f32>(), numel(in_shape))
                    };
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<f32>(), kept_count)
                    };
                    if inner == 1 {
                        for (o, chunk) in dst.iter_mut().zip(src.chunks_exact(red)) {
                            let mut sum = 0.0f32;
                            for &v in chunk {
                                sum += v;
                            }
                            *o = sum;
                        }
                    } else {
                        let outer_stride = red * inner;
                        for o in 0..outer {
                            let out_row = &mut dst[o * inner..(o + 1) * inner];
                            let base = o * outer_stride;
                            out_row.copy_from_slice(&src[base..base + inner]);
                            for r in 1..red {
                                let row = &src[base + r * inner..base + (r + 1) * inner];
                                for (acc, &v) in out_row.iter_mut().zip(row) {
                                    *acc += v;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
        }

        let x = to_dense_f32_widen(self.op.name(), &inputs[0])?;

        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_out_strides = compute_contiguous_strides(&kept_shape)?;

        let mut acc = vec![self.op.init(); kept_count.max(1)];
        // `log(sum(exp(x)))` must avoid overflowing for large finite inputs.
        // Track a running maximum and the sum in that maximum's exponent frame.
        let mut logsumexp_max = vec![f32::NEG_INFINITY; kept_count.max(1)];
        if numel(in_shape) > 0 {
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
                if matches!(self.op, ReduceOp::LogSumExp) {
                    let value = x[in_off];
                    let max = logsumexp_max[out_off];
                    if value.is_nan() || max.is_nan() {
                        logsumexp_max[out_off] = f32::NAN;
                        acc[out_off] = f32::NAN;
                    } else if max == f32::NEG_INFINITY {
                        acc[out_off] = 1.0;
                        logsumexp_max[out_off] = value;
                    } else if max == f32::INFINITY {
                        // Avoid computing `inf - inf` for another infinite
                        // value. Any group containing +inf reduces to +inf.
                    } else if value > max {
                        acc[out_off] = acc[out_off] * (max - value).exp() + 1.0;
                        logsumexp_max[out_off] = value;
                    } else {
                        acc[out_off] += (value - max).exp();
                    }
                } else {
                    acc[out_off] = self.op.fold(acc[out_off], x[in_off]);
                }
                if !next_index(in_shape, &mut idx) {
                    break;
                }
            }
        }

        let out: Vec<f32> = if matches!(self.op, ReduceOp::LogSumExp) {
            acc.iter()
                .zip(&logsumexp_max)
                .take(kept_count)
                .map(|(&sum, &max)| max + sum.ln())
                .collect()
        } else {
            acc.iter()
                .take(kept_count)
                .map(|&a| self.op.finish(a))
                .collect()
        };
        let _ = self.keepdims;
        write_dense_f32_narrow(self.op.name(), &mut outputs[0], &out)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl ReduceKernel {
    fn execute_f64(&self, inputs: &[TensorView], output: &mut TensorMut) -> Result<()> {
        let x = to_dense::<f64>(&inputs[0])?;
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;
        let kept_shape = (0..rank)
            .filter(|&axis| !reduce[axis])
            .map(|axis| in_shape[axis])
            .collect::<Vec<_>>();
        let kept_count = numel(&kept_shape);
        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_strides = compute_contiguous_strides(&kept_shape)?;
        let mut acc = vec![0.0f64; kept_count.max(1)];
        let mut logsumexp_max = vec![f64::NEG_INFINITY; kept_count.max(1)];

        if numel(in_shape) > 0 {
            let mut index = vec![0; rank];
            loop {
                let mut input_offset = 0;
                let mut output_offset = 0;
                let mut kept_axis = 0;
                for axis in 0..rank {
                    input_offset += in_strides[axis] as usize * index[axis];
                    if !reduce[axis] {
                        output_offset += kept_strides[kept_axis] as usize * index[axis];
                        kept_axis += 1;
                    }
                }
                let value = x[input_offset];
                if matches!(self.op, ReduceOp::LogSumExp) {
                    let max = logsumexp_max[output_offset];
                    if value.is_nan() || max.is_nan() {
                        logsumexp_max[output_offset] = f64::NAN;
                        acc[output_offset] = f64::NAN;
                    } else if max == f64::NEG_INFINITY {
                        acc[output_offset] = 1.0;
                        logsumexp_max[output_offset] = value;
                    } else if max == f64::INFINITY {
                        // Any group containing +inf reduces to +inf without
                        // evaluating the indeterminate expression inf - inf.
                    } else if value > max {
                        acc[output_offset] = acc[output_offset] * (max - value).exp() + 1.0;
                        logsumexp_max[output_offset] = value;
                    } else {
                        acc[output_offset] += (value - max).exp();
                    }
                } else {
                    acc[output_offset] += value;
                }
                if !next_index(in_shape, &mut index) {
                    break;
                }
            }
        }

        let values = match self.op {
            ReduceOp::LogSumExp => acc
                .iter()
                .zip(&logsumexp_max)
                .take(kept_count)
                .map(|(&sum, &max)| max + sum.ln())
                .collect(),
            ReduceOp::LogSum => acc.iter().take(kept_count).map(|&sum| sum.ln()).collect(),
            _ => {
                acc.truncate(kept_count);
                acc
            }
        };
        let _ = self.keepdims;
        write_dense::<f64>(output, &values)
    }

    fn resolve_axes(&self, inputs: &[TensorView], rank: usize) -> Result<Vec<bool>> {
        let axes_input_present = inputs.len() == 2 && !inputs[1].is_absent();
        let axes_raw = if axes_input_present {
            Some(to_dense_i64(&inputs[1])?)
        } else {
            self.axes_attr.clone()
        };
        let mut reduce = vec![false; rank];
        match &axes_raw {
            Some(axes) if axes.is_empty() => {
                if !axes_input_present || !self.noop_with_empty_axes {
                    reduce.fill(true);
                }
            }
            Some(axes) => {
                for &axis in axes {
                    let normalized = if axis < 0 { axis + rank as i64 } else { axis };
                    if normalized < 0 || normalized as usize >= rank {
                        return Err(EpError::KernelFailed(format!(
                            "{}: axis {axis} out of range for rank {rank}",
                            self.op.name()
                        )));
                    }
                    reduce[normalized as usize] = true;
                }
            }
            None => {
                // An omitted axes input (and no legacy attribute) always means
                // reduce all axes. `noop_with_empty_axes` only applies to a
                // present, empty axes input.
                reduce.fill(true);
            }
        }
        Ok(reduce)
    }

    /// Reduce an integer tensor without leaving the integer domain.
    ///
    /// The general path widens to `f32`, which silently rounds any magnitude
    /// past 2^24 and rejects integer dtypes outright. ONNX defines
    /// `ReduceSum`/`ReduceMax`/`ReduceMin`/`ReduceProd` over the integer types,
    /// and callers use them on things like token counts and patch grid extents
    /// where an off-by-rounding answer is worse than no answer.
    ///
    /// Accumulation happens in `i64` regardless of the input width; the result
    /// is narrowed to whatever the output view declares.
    fn execute_integer(&self, inputs: &[TensorView], output: &mut TensorMut) -> Result<()> {
        let x = to_dense_i64(&inputs[0])?;
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;
        let kept_shape = (0..rank)
            .filter(|&axis| !reduce[axis])
            .map(|axis| in_shape[axis])
            .collect::<Vec<_>>();
        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_strides = compute_contiguous_strides(&kept_shape)?;
        let seed = match self.op {
            ReduceOp::Sum => 0,
            ReduceOp::Prod => 1,
            ReduceOp::Max => i64::MIN,
            ReduceOp::Min => i64::MAX,
            _ => unreachable!("integer reduction is only valid for Sum/Max/Min/Prod"),
        };
        let mut acc = vec![seed; numel(&kept_shape).max(1)];
        if numel(in_shape) > 0 {
            let mut index = vec![0; rank];
            loop {
                let mut input_offset = 0;
                let mut output_offset = 0;
                let mut kept_axis = 0;
                for axis in 0..rank {
                    input_offset += in_strides[axis] as usize * index[axis];
                    if !reduce[axis] {
                        output_offset += kept_strides[kept_axis] as usize * index[axis];
                        kept_axis += 1;
                    }
                }
                let value = x[input_offset];
                let slot = &mut acc[output_offset];
                *slot = match self.op {
                    ReduceOp::Sum => slot.wrapping_add(value),
                    ReduceOp::Prod => slot.wrapping_mul(value),
                    ReduceOp::Max => (*slot).max(value),
                    ReduceOp::Min => (*slot).min(value),
                    _ => unreachable!("integer reduction is only valid for Sum/Max/Min/Prod"),
                };
                if !next_index(in_shape, &mut index) {
                    break;
                }
            }
        }
        let _ = self.keepdims;
        let kept = numel(&kept_shape);
        let bytes = match output.dtype {
            DataType::Int64 => acc
                .iter()
                .take(kept)
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            DataType::Int32 => acc
                .iter()
                .take(kept)
                .flat_map(|value| (*value as i32).to_le_bytes())
                .collect::<Vec<_>>(),
            other => {
                return Err(EpError::KernelFailed(format!(
                    "{}: integer reduction output must be Int64 or Int32, got {other:?}",
                    self.op.name()
                )));
            }
        };
        write_dense_bytes(output, &bytes)
    }

    fn execute_bool(&self, inputs: &[TensorView], output: &mut TensorMut) -> Result<()> {
        let x = to_dense_bytes(&inputs[0])?;
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;
        let kept_shape = (0..rank)
            .filter(|&axis| !reduce[axis])
            .map(|axis| in_shape[axis])
            .collect::<Vec<_>>();
        let kept_count = numel(&kept_shape);
        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_strides = compute_contiguous_strides(&kept_shape)?;
        let identity = matches!(self.op, ReduceOp::Min);
        let mut values = vec![identity; kept_count];

        if numel(in_shape) > 0 {
            let mut index = vec![0; rank];
            loop {
                let mut input_offset = 0;
                let mut output_offset = 0;
                let mut kept_axis = 0;
                for axis in 0..rank {
                    input_offset += in_strides[axis] as usize * index[axis];
                    if !reduce[axis] {
                        output_offset += kept_strides[kept_axis] as usize * index[axis];
                        kept_axis += 1;
                    }
                }
                let value = x[input_offset] != 0;
                values[output_offset] = match self.op {
                    ReduceOp::Max => values[output_offset] || value,
                    ReduceOp::Min => values[output_offset] && value,
                    _ => unreachable!("boolean reduction is only valid for ReduceMax/ReduceMin"),
                };
                if !next_index(in_shape, &mut index) {
                    break;
                }
            }
        }

        let bytes = values.into_iter().map(u8::from).collect::<Vec<_>>();
        write_dense_bytes(output, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::DataType;

    fn run_attr(op: ReduceOp, axes: Option<Vec<i64>>, x: &Owned, out: &mut Owned) {
        ReduceKernel {
            op,
            axes_attr: axes,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
    }

    fn run_axes_input(op: ReduceOp, x: &Owned, axes: &Owned, out: &mut Owned) {
        ReduceKernel {
            op,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
    }

    fn run_omitted_axes(op: ReduceOp, x: &Owned, out: &mut Owned) {
        ReduceKernel {
            op,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(
            &[x.view(), TensorView::absent(DataType::Int64)],
            &mut [out.view_mut()],
        )
        .unwrap();
    }

    #[test]
    fn sum_axis1() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::Sum, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![6., 15.]);
    }

    #[test]
    fn sum_int64_axis1() {
        let x = Owned::i64(&[2, 3], &[1, 2, 3, 4, 5, 6]);
        let mut out = Owned::zeros(DataType::Int64, &[2, 1]);
        run_attr(ReduceOp::Sum, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_i64(), vec![6, 15]);
    }

    #[test]
    fn max_min_prod_int64_axis1() {
        let x = Owned::i64(&[2, 3], &[1, 9, 3, 4, 5, 0]);
        for (op, expected) in [
            (ReduceOp::Max, vec![9, 5]),
            (ReduceOp::Min, vec![1, 0]),
            (ReduceOp::Prod, vec![27, 0]),
        ] {
            let mut out = Owned::zeros(DataType::Int64, &[2, 1]);
            run_attr(op, Some(vec![1]), &x, &mut out);
            assert_eq!(out.to_i64(), expected);
        }
    }

    #[test]
    fn max_int64_reduce_all_to_scalar() {
        // The shape the Muse Glimmer vision tower produces: reduce a 1-D int64
        // patch-extent vector down to a scalar with no axes input.
        let x = Owned::i64(&[3], &[7, 42, 13]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run_omitted_axes(ReduceOp::Max, &x, &mut out);
        assert_eq!(out.to_i64(), vec![42]);
    }

    #[test]
    fn max_int64_preserves_values_beyond_f32_precision() {
        // Widening through f32 rounds anything past 2^24, so these two distinct
        // values would collapse onto the same float and pick the wrong maximum.
        let low = (1_i64 << 40) + 1;
        let high = (1_i64 << 40) + 2;
        let x = Owned::i64(&[2], &[high, low]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run_omitted_axes(ReduceOp::Max, &x, &mut out);
        assert_eq!(out.to_i64(), vec![high]);

        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run_omitted_axes(ReduceOp::Min, &x, &mut out);
        assert_eq!(out.to_i64(), vec![low]);
    }

    #[test]
    fn min_int64_negative_values() {
        let x = Owned::i64(&[2, 2], &[-5, 3, -9, -1]);
        let mut out = Owned::zeros(DataType::Int64, &[2, 1]);
        run_attr(ReduceOp::Min, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_i64(), vec![-5, -9]);
    }

    #[test]
    fn max_int32_reduces_to_int32_output() {
        // The shape the Muse Glimmer vision tower attention produces: an int32
        // window-extent vector reduced to a single int32.
        let x = Owned::i32(&[6], &[3, 11, 7, 11, 2, 9]);
        let mut out = Owned::zeros(DataType::Int32, &[1]);
        run_omitted_axes(ReduceOp::Max, &x, &mut out);
        assert_eq!(out.to_i32(), vec![11]);
    }

    #[test]
    fn int32_sum_min_prod_reduce_to_int32_output() {
        let x = Owned::i32(&[2, 3], &[1, 9, 3, 4, 5, 0]);
        for (op, expected) in [
            (ReduceOp::Sum, vec![13, 9]),
            (ReduceOp::Min, vec![1, 0]),
            (ReduceOp::Prod, vec![27, 0]),
        ] {
            let mut out = Owned::zeros(DataType::Int32, &[2, 1]);
            run_attr(op, Some(vec![1]), &x, &mut out);
            assert_eq!(out.to_i32(), expected);
        }
    }

    #[test]
    fn sum_axes_from_input() {
        // Modern opset-13 signature: axes come as input 1.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axes = Owned::i64(&[1], &[0]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        run_axes_input(ReduceOp::Sum, &x, &axes, &mut out);
        assert_eq!(out.to_f32(), vec![5., 7., 9.]);
    }

    #[test]
    fn max_min_negative_axis() {
        let x = Owned::f32(&[2, 3], &[1., 9., 3., 4., 5., 0.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::Max, Some(vec![-1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![9., 5.]);
        run_attr(ReduceOp::Min, Some(vec![-1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![1., 0.]);
    }

    #[test]
    fn prod_and_sumsquare() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 2]);
        run_attr(ReduceOp::Prod, Some(vec![0]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![3., 8.]);
        run_attr(ReduceOp::SumSquare, Some(vec![0]), &x, &mut out);
        // col0: 1+9=10, col1: 4+16=20
        assert_eq!(out.to_f32(), vec![10., 20.]);
    }

    #[test]
    fn l2_norm() {
        let x = Owned::f32(&[1, 2], &[3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        run_attr(ReduceOp::L2, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![5.0]);
    }

    #[test]
    fn l1_and_log_sum() {
        let x = Owned::f32(&[2, 2], &[-1., 2., -3., 4.]);
        let mut l1 = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::L1, Some(vec![1]), &x, &mut l1);
        assert_eq!(l1.to_f32(), vec![3., 7.]);

        let positive = Owned::f32(&[2], &[1., 3.]);
        let mut log_sum = Owned::zeros_f32(&[1]);
        run_attr(ReduceOp::LogSum, Some(vec![0]), &positive, &mut log_sum);
        assert!((log_sum.to_f32()[0] - 4_f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn log_sum_exp_is_stable_for_large_values() {
        let x = Owned::f32(&[2], &[1_000., 1_001.]);
        let mut out = Owned::zeros_f32(&[1]);
        run_attr(ReduceOp::LogSumExp, Some(vec![0]), &x, &mut out);
        assert!((out.to_f32()[0] - (1_001.0 + (-1_f32).exp().ln_1p())).abs() < 1e-5);
    }

    #[test]
    fn log_sum_f64_keeps_finite_extreme_values() {
        let x = Owned::f64(&[2, 2], &[1.0e300, 1.0e300, 16_777_216.0, 1.0]);
        let mut out = Owned::zeros(DataType::Float64, &[2, 1]);
        run_attr(ReduceOp::LogSum, Some(vec![1]), &x, &mut out);
        let actual = out.to_f64();
        let expected = [(2.0e300_f64).ln(), 16_777_217.0_f64.ln()];
        assert!(actual[0].is_finite());
        assert!((actual[0] - expected[0]).abs() < 1e-12);
        assert!((actual[1] - expected[1]).abs() < 1e-12);
    }

    #[test]
    fn log_sum_exp_f64_preserves_sub_f32_axis_delta() {
        let x = Owned::f64(&[2, 2], &[1_000.0, 1_000.0 + 1.0e-10, -1_000.0, -999.0]);
        let axes = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros(DataType::Float64, &[2]);
        ReduceKernel {
            op: ReduceOp::LogSumExp,
            axes_attr: None,
            keepdims: false,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        let expected = [
            1_000.0 + (1.0 + 1.0e-10_f64.exp()).ln(),
            -999.0 + (-1.0_f64).exp().ln_1p(),
        ];
        assert!(
            out.to_f64()
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| (actual - expected).abs() < 1e-12)
        );
    }

    #[test]
    fn logarithmic_f64_empty_reduced_axis_is_negative_infinity() {
        let x = Owned::f64(&[2, 0], &[]);
        for op in [ReduceOp::LogSum, ReduceOp::LogSumExp] {
            let mut out = Owned::zeros(DataType::Float64, &[2, 1]);
            run_attr(op, Some(vec![1]), &x, &mut out);
            assert_eq!(out.to_f64(), vec![f64::NEG_INFINITY; 2]);
        }
    }

    #[test]
    fn logarithmic_integer_kernel_behavior_is_unchanged() {
        let x = Owned::i64(&[2], &[1, 3]);
        for op in [ReduceOp::LogSum, ReduceOp::LogSumExp] {
            let mut out = Owned::zeros(DataType::Int64, &[1]);
            let error = ReduceKernel {
                op,
                axes_attr: Some(vec![0]),
                keepdims: true,
                noop_with_empty_axes: false,
            }
            .execute(&[x.view()], &mut [out.view_mut()])
            .expect_err("the baseline kernel rejects integer logarithmic inputs");
            let message = error.to_string();
            assert!(
                message.contains("unsupported element type Int64"),
                "{message}"
            );
            assert!(message.contains("insert a `Cast`"), "{message}");
        }
    }

    #[test]
    fn log_sum_exp_axes_attribute_keepdims() {
        let x = Owned::f32(&[2, 2], &[0., 1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::LogSumExp, Some(vec![1]), &x, &mut out);
        let expected = [1.0 + (-1_f32).exp().ln_1p(), 3.0 + (-1_f32).exp().ln_1p()];
        assert!(
            out.to_f32()
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| (actual - expected).abs() < 1e-6)
        );
    }

    #[test]
    fn log_sum_exp_axes_input_negative_axis_without_keepdims() {
        let x = Owned::f32(&[2, 2], &[0., 1., 2., 3.]);
        let axes = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros_f32(&[2]);
        ReduceKernel {
            op: ReduceOp::LogSumExp,
            axes_attr: None,
            keepdims: false,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        let expected = [1.0 + (-1_f32).exp().ln_1p(), 3.0 + (-1_f32).exp().ln_1p()];
        assert!(
            out.to_f32()
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| (actual - expected).abs() < 1e-6)
        );
    }

    #[test]
    fn omitted_axes_reduce_all_for_opset18_reductions() {
        let x = Owned::f32(&[2, 2], &[-1., 2., -3., 4.]);
        let mut l1 = Owned::zeros_f32(&[1, 1]);
        run_omitted_axes(ReduceOp::L1, &x, &mut l1);
        assert_eq!(l1.to_f32(), vec![10.]);

        let positive = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut log_sum = Owned::zeros_f32(&[1, 1]);
        run_omitted_axes(ReduceOp::LogSum, &positive, &mut log_sum);
        assert!((log_sum.to_f32()[0] - 10_f32.ln()).abs() < 1e-6);

        let mut log_sum_exp = Owned::zeros_f32(&[1, 1]);
        run_omitted_axes(ReduceOp::LogSumExp, &positive, &mut log_sum_exp);
        assert!(
            (log_sum_exp.to_f32()[0]
                - (4.0 + (1.0 + (-1_f32).exp() + (-2_f32).exp() + (-3_f32).exp()).ln()))
            .abs()
                < 1e-6
        );
    }

    #[test]
    fn log_sum_exp_with_positive_infinities_is_infinite() {
        let x = Owned::f32(&[2], &[f32::INFINITY, f32::INFINITY]);
        let mut out = Owned::zeros_f32(&[1]);
        run_attr(ReduceOp::LogSumExp, Some(vec![0]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![f32::INFINITY]);
    }

    #[test]
    fn reduce_all_default() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        run_attr(ReduceOp::Sum, None, &x, &mut out);
        assert_eq!(out.to_f32(), vec![10.]);
    }

    #[test]
    fn empty_axes_noop_applies_per_element_map() {
        // noop_with_empty_axes reduces NO axis, but the per-element pre-map still
        // applies: ReduceSumSquare on [1,2,3] with empty axes + noop -> [1,4,9].
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[3]);
        ReduceKernel {
            op: ReduceOp::SumSquare,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(
            &[x.view(), Owned::i64(&[0], &[]).view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 4., 9.]);
    }

    #[test]
    fn empty_axes_noop_sum_is_identity() {
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[3]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(
            &[x.view(), Owned::i64(&[0], &[]).view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3.]);
    }

    #[test]
    fn empty_axes_input_without_noop_reduces_all() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(
            &[x.view(), Owned::i64(&[0], &[]).view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![10.]);
    }

    #[test]
    fn omitted_axes_reduce_all_despite_noop_with_empty_axes() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(
            &[x.view(), TensorView::absent(DataType::Int64)],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![10.]);
    }

    #[test]
    fn max_min_bool_inputs() {
        let x = Owned::bool_(&[2, 3], &[false, true, false, true, true, false]);
        let mut max = Owned::zeros(DataType::Bool, &[2, 1]);
        run_attr(ReduceOp::Max, Some(vec![1]), &x, &mut max);
        assert_eq!(max.to_bool(), vec![true, true]);

        let mut min = Owned::zeros(DataType::Bool, &[2, 1]);
        run_attr(ReduceOp::Min, Some(vec![1]), &x, &mut min);
        assert_eq!(min.to_bool(), vec![false, false]);
    }

    #[test]
    fn sum_empty_non_reduced_axis_is_empty() {
        // Reducing axis 0 leaves the zero-sized axis 1 in the result.
        let x = Owned::f32(&[2, 0], &[]);
        let mut out = Owned::zeros_f32(&[0]);
        run_attr(ReduceOp::Sum, Some(vec![0]), &x, &mut out);
        assert!(out.to_f32().is_empty());
    }

    #[test]
    fn sum_empty_reduced_axis_uses_additive_identity() {
        let x = Owned::f32(&[2, 0], &[]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::Sum, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![0., 0.]);
    }
    #[test]
    fn reduce_sum_bf16_matches_widened_f32_reference() {
        let x = Owned::bf16(&[2, 3], &[-80., 0., 1., 80., -1., 2.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 1]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_bf16_as_f32(),
            vec![
                half::bf16::from_f32(-79.).to_f32(),
                half::bf16::from_f32(81.).to_f32()
            ]
        );
    }
}
