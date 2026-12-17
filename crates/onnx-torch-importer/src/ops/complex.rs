//! Streamlined complex-tensor lowering layer (packed `[..., 2]` real/imaginary representation).
//!
//! Centralizes complex operand promotion, part splitting/packing, and logical-to-physical axis
//! translation so complex arithmetic, linear algebra, views, movement, selection, and reductions
//! keep the trailing `[real, imag]` lane intact without ad-hoc per-op special cases.

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::builder::{IrBuilder, ShapeElement};
use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx, ScalarOrTensor};
use crate::schema::Argument;

/// Operators that either construct complex tensors from real inputs or inspect/view complex tensors
/// regardless of whether an input is already marked complex.
pub fn is_always_complex_target(target: &str) -> bool {
    matches!(
        target,
        "aten.complex.default"
            | "aten.polar.default"
            | "aten.view_as_real.default"
            | "aten.view_as_real_copy.default"
            | "aten.view_as_complex.default"
            | "aten.view_as_complex_copy.default"
            | "aten.real.default"
            | "aten.imag.default"
            | "aten.conj_physical.default"
            | "aten._conj.default"
            | "aten._conj_physical.default"
            | "aten.resolve_conj.default"
            | "aten.resolve_neg.default"
            | "aten.angle.default"
            | "aten.sgn.default"
    )
}

/// Operators handled by this module when at least one input is a packed complex `[..., 2]` tensor.
pub fn supports_complex_input(target: &str) -> bool {
    is_always_complex_target(target)
        || matches!(
            target,
            // Arithmetic & math
            "aten.add.Tensor"
                | "aten.add.Scalar"
                | "aten.sub.Tensor"
                | "aten.sub.Scalar"
                | "aten.subtract.Tensor"
                | "aten.subtract.Scalar"
                | "aten.mul.default"
                | "aten.mul.Tensor"
                | "aten.mul.Scalar"
                | "aten.multiply.Tensor"
                | "aten.multiply.Scalar"
                | "aten.div.Tensor"
                | "aten.div.Scalar"
                | "aten.divide.Tensor"
                | "aten.divide.Scalar"
                | "aten.true_divide.Tensor"
                | "aten.true_divide.Scalar"
                | "aten.neg.default"
                | "aten.abs.default"
                | "aten.exp.default"
                | "aten.log.default"
                | "aten.sqrt.default"
                | "aten.sin.default"
                | "aten.cos.default"
                | "aten.matmul.default"
                | "aten.mm.default"
                | "aten.bmm.default"
                | "aten.eq.Tensor"
                | "aten.eq.Scalar"
                | "aten.ne.Tensor"
                | "aten.ne.Scalar"
                // Copy / cast / no-op views
                | "aten.clone.default"
                | "aten.alias.default"
                | "aten.detach.default"
                | "aten.detach_.default"
                | "aten.contiguous.default"
                | "aten.copy.default"
                | "aten.to.dtype"
                | "aten._to_copy.default"
                // Shape / movement / selection
                | "aten.reshape.default"
                | "aten.view.default"
                | "aten._unsafe_view.default"
                | "aten.t.default"
                | "aten.transpose.int"
                | "aten.permute.default"
                | "aten.movedim.int"
                | "aten.moveaxis.int"
                | "aten.swapaxes.default"
                | "aten.swapdims.default"
                | "aten.slice.Tensor"
                | "aten.select.int"
                | "aten.narrow.default"
                | "aten.expand.default"
                | "aten.expand_as.default"
                | "aten.broadcast_to.default"
                | "aten.unsqueeze.default"
                | "aten.squeeze.default"
                | "aten.squeeze.dim"
                | "aten.squeeze.dims"
                | "aten.cat.default"
                | "aten.concat.default"
                | "aten.concatenate.default"
                | "aten.stack.default"
                | "aten.split.Tensor"
                | "aten.split.default"
                | "aten.split_with_sizes.default"
                | "aten.chunk.default"
                | "aten.unbind.int"
                | "aten.where.self"
                | "aten.index_select.default"
                | "aten.gather.default"
                // Reductions preserving trailing lane
                | "aten.sum.default"
                | "aten.sum.dim_IntList"
                | "aten.sum.IntList_out"
                | "aten.mean.default"
                | "aten.mean.dim"
        )
}

pub fn supports(target: &str) -> bool {
    is_always_complex_target(target)
}

pub fn try_lower(
    ctx: &mut LoweringCtx<'_, '_>,
    target: &str,
    has_complex_input: bool,
) -> Option<DispatchOutcome> {
    if is_always_complex_target(target) {
        return Some(lower(ctx, target, has_complex_input).into());
    }
    if has_complex_input && supports_complex_input(target) {
        return Some(lower(ctx, target, true).into());
    }
    None
}

// ── Reusable packed `[..., 2]` complex helpers ──────────────────────────────

/// Split a packed complex `[..., 2]` tensor into `(real, imag)` tensors of logical shape `[...]`.
pub(crate) fn split_parts(builder: &mut IrBuilder<'_>, z: ValueId) -> (ValueId, ValueId) {
    let idx0 = builder.const_i64(0);
    let idx1 = builder.const_i64(1);
    let re = builder.gather(z, idx0, -1);
    let im = builder.gather(z, idx1, -1);
    (re, im)
}

/// Pack `(real, imag)` tensors of equal shape `[...]` into a complex `[..., 2]` tensor.
pub(crate) fn pack_parts(builder: &mut IrBuilder<'_>, re: ValueId, im: ValueId) -> ValueId {
    let re_u = builder.unsqueeze(re, &[-1]);
    let im_u = builder.unsqueeze(im, &[-1]);
    let out = builder.concat(&[re_u, im_u], -1);
    builder.mark_complex(out);
    out
}

/// Promote a real tensor `r` into packed complex `[r, 0]` with float component dtype `comp_dt`,
/// preserving known shape metadata (`original_shape + [2]`) so downstream shape-dependent ops
/// (such as `linalg_solve` vector-vs-matrix RHS detection) observe exact shapes immediately.
pub(crate) fn lift_real(
    builder: &mut IrBuilder<'_>,
    r: ValueId,
    comp_dt: DataType,
) -> Result<ValueId> {
    let lifted_shape = builder.known_shape(r).map(|sh| {
        let mut s = sh.to_vec();
        s.push(onnx_runtime_ir::Dim::Static(2));
        s
    });
    let r_c = builder.cast(r, comp_dt);
    let zeros = if let Some(sh) = builder.known_shape(r)
        && let Some(dims) = sh
            .iter()
            .map(|d| d.as_static().map(|v| v as i64))
            .collect::<Option<Vec<_>>>()
    {
        let sh_t = builder.const_i64_vec(&dims);
        builder.constant_of_shape(sh_t, 0.0, comp_dt)?
    } else {
        let sh_t = builder.shape(r_c, None, None);
        builder.constant_of_shape(sh_t, 0.0, comp_dt)?
    };
    let out = pack_parts(builder, r_c, zeros);
    if let Some(sh) = lifted_shape {
        builder.set_value_meta(out, comp_dt, sh);
    }
    Ok(out)
}

/// Inspect exported FX output `TensorMeta` (slot 0) for a complex storage component dtype
/// (`ComplexDouble -> Float64`, `ComplexFloat -> Float32`, `ComplexHalf -> Float16`), used when
/// an op has complex scalar literals and no floating tensor operand fixes the width.
pub(crate) fn inferred_output_component_dtype(ctx: &LoweringCtx<'_, '_>) -> Option<DataType> {
    let out_name = match ctx.node.outputs.first()? {
        Argument::AsTensor(t) => &t.name,
        Argument::AsOptionalTensor(crate::schema::OptionalTensorArgument::AsTensor(t)) => &t.name,
        _ => return None,
    };
    let meta = ctx.fx_tensor_values.get(out_name)?;
    if !meta.dtype.is_complex() {
        return None;
    }
    meta.dtype.to_onnx_storage_dtype("complex output").ok()
}

/// Determine the common floating-point component dtype (`Float16`, `Float32`, or `Float64`) for a
/// complex operation combining `operands`, applying PyTorch's rank-aware promotion rule:
/// dimensioned float/complex tensors determine width ahead of 0-D float/complex tensors
/// (for example, 1-D `complex64` * 0-D `float64` -> `complex64`, not `complex128`).
pub(crate) fn common_component_dtype(
    ctx: &LoweringCtx<'_, '_>,
    operands: &[&ScalarOrTensor],
) -> DataType {
    let promote_float_slice = |dts: &[DataType]| -> Option<DataType> {
        if dts.is_empty() {
            return None;
        }
        let mut has_f64 = false;
        let mut has_f32 = false;
        let mut has_f16 = false;
        let mut has_bf16 = false;
        for &dt in dts {
            match dt {
                DataType::Float64 => has_f64 = true,
                DataType::Float32 => has_f32 = true,
                DataType::Float16 => has_f16 = true,
                DataType::BFloat16 => has_bf16 = true,
                _ => {}
            }
        }
        if has_f64 {
            Some(DataType::Float64)
        } else if has_f32 || (has_f16 && has_bf16) {
            Some(DataType::Float32)
        } else if has_f16 {
            Some(DataType::Float16)
        } else if has_bf16 {
            Some(DataType::Float32)
        } else {
            None
        }
    };

    let mut dim_complex = Vec::new();
    let mut dim_float = Vec::new();
    let mut zero_d_complex = Vec::new();
    let mut zero_d_float = Vec::new();

    for op in operands {
        if let ScalarOrTensor::Tensor(v) = op {
            let dt = ctx.builder.dtype(*v);
            if !dt.is_float() {
                continue;
            }
            let is_dim = ctx.builder.logical_rank(*v).is_none_or(|r| r > 0);
            let is_cplx = ctx.builder.is_complex(*v);
            match (is_dim, is_cplx) {
                (true, true) => dim_complex.push(dt),
                (true, false) => dim_float.push(dt),
                (false, true) => zero_d_complex.push(dt),
                (false, false) => zero_d_float.push(dt),
            }
        }
    }

    // PyTorch category hierarchy: Complex > Float > Int > Bool.
    // Within Float+Complex, both share the floating/complex precision family for dimensioned tensors:
    // any dimensioned float or complex tensor beats 0-D tensors of either category.
    let mut dim_all = dim_complex;
    dim_all.extend(dim_float);
    if let Some(dt) = promote_float_slice(&dim_all) {
        return dt;
    }
    let mut zero_all = zero_d_complex;
    zero_all.extend(zero_d_float);
    if let Some(dt) = promote_float_slice(&zero_all) {
        return dt;
    }
    inferred_output_component_dtype(ctx).unwrap_or(DataType::Float32)
}

/// Convert any [`ScalarOrTensor`] operand into a packed complex `[..., 2]` tensor of `comp_dt`.
pub(crate) fn ensure_complex(
    ctx: &mut LoweringCtx<'_, '_>,
    op: &ScalarOrTensor,
    comp_dt: DataType,
) -> Result<ValueId> {
    match op {
        ScalarOrTensor::Tensor(v) if ctx.builder.is_complex(*v) => {
            let casted = ctx.builder.cast(*v, comp_dt);
            ctx.builder.mark_complex(casted);
            Ok(casted)
        }
        ScalarOrTensor::Tensor(v) => lift_real(ctx.builder, *v, comp_dt),
        ScalarOrTensor::Float(f) => {
            let r = ctx.builder.const_scalar(*f, comp_dt)?;
            let z = ctx.builder.const_scalar(0.0, comp_dt)?;
            Ok(pack_parts(ctx.builder, r, z))
        }
        ScalarOrTensor::Int(i) => {
            let r = ctx.builder.const_scalar(*i as f64, comp_dt)?;
            let z = ctx.builder.const_scalar(0.0, comp_dt)?;
            Ok(pack_parts(ctx.builder, r, z))
        }
        ScalarOrTensor::Bool(b) => {
            let r = ctx.builder.const_scalar(f64::from(u8::from(*b)), comp_dt)?;
            let z = ctx.builder.const_scalar(0.0, comp_dt)?;
            Ok(pack_parts(ctx.builder, r, z))
        }
        ScalarOrTensor::Complex(re, im) => {
            let r = ctx.builder.const_scalar(*re, comp_dt)?;
            let i = ctx.builder.const_scalar(*im, comp_dt)?;
            Ok(pack_parts(ctx.builder, r, i))
        }
    }
}

/// Split any [`ScalarOrTensor`] operand into `(re, im)` parts of `comp_dt` without packing
/// unnecessary zeros when an operand is a real scalar or real tensor.
fn operand_parts(
    ctx: &mut LoweringCtx<'_, '_>,
    op: &ScalarOrTensor,
    comp_dt: DataType,
) -> Result<(ValueId, Option<ValueId>)> {
    match op {
        ScalarOrTensor::Tensor(v) if ctx.builder.is_complex(*v) => {
            let casted = ctx.builder.cast(*v, comp_dt);
            let (re, im) = split_parts(ctx.builder, casted);
            Ok((re, Some(im)))
        }
        ScalarOrTensor::Tensor(v) => Ok((ctx.builder.cast(*v, comp_dt), None)),
        ScalarOrTensor::Float(f) => Ok((ctx.builder.const_scalar(*f, comp_dt)?, None)),
        ScalarOrTensor::Int(i) => Ok((ctx.builder.const_scalar(*i as f64, comp_dt)?, None)),
        ScalarOrTensor::Bool(b) => Ok((
            ctx.builder.const_scalar(f64::from(u8::from(*b)), comp_dt)?,
            None,
        )),
        ScalarOrTensor::Complex(re, im) => {
            let r = ctx.builder.const_scalar(*re, comp_dt)?;
            let i = ctx.builder.const_scalar(*im, comp_dt)?;
            Ok((r, Some(i)))
        }
    }
}

/// Translate a logical complex axis (in `[-logical_rank, logical_rank)`) into its physical ONNX
/// axis skipping the trailing `[real, imag]` lane.
fn logical_axis_to_physical(ctx: &LoweringCtx<'_, '_>, val: ValueId, axis: i64) -> Result<i64> {
    if let Some(logical_rank) = ctx.builder.logical_rank(val) {
        ctx.normalize_axis(axis, logical_rank)
    } else if axis < 0 {
        // Without known rank, negative axes shift left by 1 to skip the trailing lane `-1`.
        Ok(axis - 1)
    } else {
        Ok(axis)
    }
}

/// Translate a logical unsqueeze axis (in `[-(logical_rank+1), logical_rank]`) into a physical axis.
fn logical_unsqueeze_axis(ctx: &LoweringCtx<'_, '_>, val: ValueId, axis: i64) -> Result<i64> {
    if let Some(logical_rank) = ctx.builder.logical_rank(val) {
        ctx.normalize_axis(axis, logical_rank + 1)
    } else if axis < 0 {
        Ok(axis - 1)
    } else {
        Ok(axis)
    }
}

/// Exact IEEE-754 sign-bit check (`true` for `-0.0`, negative numbers, `-inf`, negative NaNs)
/// using opset 26 `BitCast` to a same-width signed integer.
pub(crate) fn emit_is_negative_sign(builder: &mut IrBuilder<'_>, x: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(x);
    let int_dt = match dt {
        DataType::Float16 | DataType::BFloat16 => DataType::Int16,
        DataType::Float32 => DataType::Int32,
        DataType::Float64 => DataType::Int64,
        _ => {
            let zero = builder.const_scalar(0.0, dt)?;
            return Ok(builder.less(x, zero));
        }
    };
    let bits = builder.emit1(
        "BitCast",
        vec![Some(x)],
        int_dt,
        vec![("to", Attribute::Int(i64::from(int_dt.to_onnx())))],
    );
    let zero_i = builder.const_int_scalar(0, int_dt)?;
    Ok(builder.less(bits, zero_i))
}

/// IEEE-754 sign-bit-aware `atan2(y, x)` for floating tensors `y, x` of the same dtype,
/// distinguishing `+0.0` vs `-0.0` branch cuts and handling zero/inf/NaN explicitly.
pub(crate) fn emit_atan2(builder: &mut IrBuilder<'_>, yv: ValueId, xv: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(yv);
    let zero = builder.const_scalar(0.0, dt)?;
    let neg_zero = builder.const_scalar(-0.0, dt)?;
    let pi = builder.const_scalar(std::f64::consts::PI, dt)?;
    let neg_pi = builder.const_scalar(-std::f64::consts::PI, dt)?;
    let half_pi = builder.const_scalar(std::f64::consts::FRAC_PI_2, dt)?;
    let neg_half_pi = builder.const_scalar(-std::f64::consts::FRAC_PI_2, dt)?;
    let qtr_pi = builder.const_scalar(std::f64::consts::FRAC_PI_4, dt)?;
    let neg_qtr_pi = builder.const_scalar(-std::f64::consts::FRAC_PI_4, dt)?;
    let three_qtr_pi = builder.const_scalar(3.0 * std::f64::consts::FRAC_PI_4, dt)?;
    let neg_three_qtr_pi = builder.const_scalar(-3.0 * std::f64::consts::FRAC_PI_4, dt)?;
    let nan_v = builder.const_scalar(f64::NAN, dt)?;

    let y_neg = emit_is_negative_sign(builder, yv)?;
    let x_neg = emit_is_negative_sign(builder, xv)?;

    let x_gt_0 = builder.greater(xv, zero);
    let x_lt_0 = builder.less(xv, zero);
    let y_eq_0 = builder.equal(yv, zero);

    let ratio = builder.div(yv, xv);
    let base = builder.emit1("Atan", vec![Some(ratio)], dt, Vec::new());
    let base_plus = builder.add(base, pi);
    let base_minus = builder.sub(base, pi);
    // When x < 0, y_neg distinguishes -0.0 (giving -pi) from +0.0 (giving +pi).
    let q2_or_q3 = builder.where_op(y_neg, base_minus, base_plus);

    // x == 0:
    //   y != 0 -> +-pi/2
    //   y == 0 -> x_neg ? (y_neg ? -pi : +pi) : (y_neg ? -0.0 : +0.0)
    let signed_zero = builder.where_op(y_neg, neg_zero, zero);
    let signed_pi = builder.where_op(y_neg, neg_pi, pi);
    let signed_half_pi = builder.where_op(y_neg, neg_half_pi, half_pi);
    let both_zero = builder.where_op(x_neg, signed_pi, signed_zero);
    let x_eq_0 = builder.where_op(y_eq_0, both_zero, signed_half_pi);

    let non_pos = builder.where_op(x_lt_0, q2_or_q3, x_eq_0);
    let mut res = builder.where_op(x_gt_0, base, non_pos);

    // Infinity special cases per IEEE-754 / C99 atan2.
    let x_inf = builder.emit1("IsInf", vec![Some(xv)], DataType::Bool, Vec::new());
    let y_inf = builder.emit1("IsInf", vec![Some(yv)], DataType::Bool, Vec::new());
    let both_inf = builder.and(x_inf, y_inf);
    let not_y_inf = builder.not(y_inf);
    let not_x_inf = builder.not(x_inf);
    let only_x_inf = builder.and(x_inf, not_y_inf);
    let only_y_inf = builder.and(y_inf, not_x_inf);

    let pos_x_inf_y = builder.where_op(y_neg, neg_qtr_pi, qtr_pi);
    let neg_x_inf_y = builder.where_op(y_neg, neg_three_qtr_pi, three_qtr_pi);
    let both_inf_val = builder.where_op(x_neg, neg_x_inf_y, pos_x_inf_y);
    let only_x_inf_val = builder.where_op(x_neg, signed_pi, signed_zero);

    res = builder.where_op(only_y_inf, signed_half_pi, res);
    res = builder.where_op(only_x_inf, only_x_inf_val, res);
    res = builder.where_op(both_inf, both_inf_val, res);

    let x_nan = builder.emit1("IsNaN", vec![Some(xv)], DataType::Bool, Vec::new());
    let y_nan = builder.emit1("IsNaN", vec![Some(yv)], DataType::Bool, Vec::new());
    let either_nan = builder.or(x_nan, y_nan);
    Ok(builder.where_op(either_nan, nan_v, res))
}

/// Overflow-safe `hypot(a, b) = sqrt(a^2 + b^2)`.
pub(crate) fn emit_hypot(builder: &mut IrBuilder<'_>, a: ValueId, b: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(a);
    let abs_a = builder.abs(a);
    let abs_b = builder.abs(b);
    let big = builder.max2(abs_a, abs_b);
    let small = builder.min2(abs_a, abs_b);
    let zero = builder.const_scalar(0.0, dt)?;
    let one = builder.const_scalar(1.0, dt)?;
    let is_zero = builder.equal(big, zero);
    let safe_big = builder.where_op(is_zero, one, big);
    let ratio = builder.div(small, safe_big);
    let r2 = builder.mul(ratio, ratio);
    let one_plus = builder.add(one, r2);
    let root = builder.sqrt(one_plus);
    let prod = builder.mul(big, root);
    let finite = builder.where_op(is_zero, zero, prod);
    let inf = builder.const_scalar(f64::INFINITY, dt)?;
    let a_inf = builder.emit1("IsInf", vec![Some(abs_a)], DataType::Bool, Vec::new());
    let b_inf = builder.emit1("IsInf", vec![Some(abs_b)], DataType::Bool, Vec::new());
    let either_inf = builder.or(a_inf, b_inf);
    Ok(builder.where_op(either_inf, inf, finite))
}

/// Conjugate a packed complex `[..., 2]` tensor via elementwise `[1, -1]` scale (2 ops total!).
pub(crate) fn emit_conj(builder: &mut IrBuilder<'_>, z: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(z);
    let one = builder.const_scalar(1.0, dt)?;
    let neg_one = builder.const_scalar(-1.0, dt)?;
    let one_1d = builder.unsqueeze(one, &[0]);
    let neg_1d = builder.unsqueeze(neg_one, &[0]);
    let flip = builder.concat(&[one_1d, neg_1d], 0);
    let out = builder.mul(z, flip);
    builder.mark_complex(out);
    Ok(out)
}

fn lower(
    ctx: &mut LoweringCtx<'_, '_>,
    target: &str,
    _has_complex_input: bool,
) -> Result<Vec<ValueId>> {
    match target {
        // ── Constructors & views ────────────────────────────────────────────
        "aten.complex.default" => {
            let real = ctx.tensor_arg("real", 0)?;
            let imag = ctx.tensor_arg("imag", 1)?;
            let dt = ctx.builder.dtype(real);
            let imag_c = ctx.builder.cast(imag, dt);
            let same_shape = match (
                ctx.builder.known_shape(real),
                ctx.builder.known_shape(imag_c),
            ) {
                (Some(sr), Some(si)) => sr == si,
                _ => false,
            };
            let (r_ready, i_ready) = if same_shape {
                (real, imag_c)
            } else {
                let zero = ctx.builder.const_scalar(0.0, dt)?;
                let iz = ctx.builder.mul(imag_c, zero);
                let bref = ctx.builder.add(real, iz);
                let bsh = ctx.builder.shape(bref, None, None);
                (
                    ctx.builder.expand(real, bsh),
                    ctx.builder.expand(imag_c, bsh),
                )
            };
            Ok(vec![pack_parts(ctx.builder, r_ready, i_ready)])
        }
        "aten.polar.default" => {
            let abs_v = ctx.tensor_arg("abs", 0)?;
            let angle = ctx.tensor_arg("angle", 1)?;
            let dt = ctx.builder.dtype(abs_v);
            let ang_c = ctx.builder.cast(angle, dt);
            let cos_a = ctx.builder.emit1("Cos", vec![Some(ang_c)], dt, Vec::new());
            let sin_a = ctx.builder.emit1("Sin", vec![Some(ang_c)], dt, Vec::new());
            let re = ctx.builder.mul(abs_v, cos_a);
            let im = ctx.builder.mul(abs_v, sin_a);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.view_as_real.default" | "aten.view_as_real_copy.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1("Identity", vec![Some(x)], dt, Vec::new());
            if let Some(sh) = ctx.builder.known_shape(x).map(|s| s.to_vec()) {
                ctx.builder.set_value_meta(out, dt, sh);
            }
            // Output is explicitly a real `[..., 2]` tensor (NOT marked complex).
            Ok(vec![out])
        }
        "aten.view_as_complex.default" | "aten.view_as_complex_copy.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out = ctx.builder.identity(x);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.real.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if ctx.builder.is_complex(x) {
                let idx0 = ctx.builder.const_i64(0);
                Ok(vec![ctx.builder.gather(x, idx0, -1)])
            } else {
                Ok(vec![x])
            }
        }
        "aten.imag.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if ctx.builder.is_complex(x) {
                let idx1 = ctx.builder.const_i64(1);
                Ok(vec![ctx.builder.gather(x, idx1, -1)])
            } else {
                let dt = ctx.builder.dtype(x);
                let sh = ctx.builder.shape(x, None, None);
                Ok(vec![ctx.builder.constant_of_shape(sh, 0.0, dt)?])
            }
        }
        "aten.conj_physical.default" | "aten._conj.default" | "aten._conj_physical.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if ctx.builder.is_complex(x) {
                Ok(vec![emit_conj(ctx.builder, x)?])
            } else {
                Ok(vec![x])
            }
        }
        "aten.resolve_conj.default" | "aten.resolve_neg.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![x])
        }
        "aten.angle.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if ctx.builder.is_complex(x) {
                let (re, im) = split_parts(ctx.builder, x);
                Ok(vec![emit_atan2(ctx.builder, im, re)?])
            } else {
                let dt = if ctx.builder.dtype(x).is_float() {
                    ctx.builder.dtype(x)
                } else {
                    DataType::Float32
                };
                let xf = ctx.builder.cast(x, dt);
                let zero = ctx.builder.const_scalar(0.0, dt)?;
                let pi = ctx.builder.const_scalar(std::f64::consts::PI, dt)?;
                let neg = ctx.builder.less(xf, zero);
                let nan = ctx
                    .builder
                    .emit1("IsNaN", vec![Some(xf)], DataType::Bool, Vec::new());
                let ang = ctx.builder.where_op(neg, pi, zero);
                let nan_v = ctx.builder.const_scalar(f64::NAN, dt)?;
                Ok(vec![ctx.builder.where_op(nan, nan_v, ang)])
            }
        }
        "aten.abs.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let (re, im) = split_parts(ctx.builder, x);
            Ok(vec![emit_hypot(ctx.builder, re, im)?])
        }
        "aten.sgn.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if ctx.builder.is_complex(x) {
                let dt = ctx.builder.dtype(x);
                let (re, im) = split_parts(ctx.builder, x);
                let mag = emit_hypot(ctx.builder, re, im)?;
                let mag_u = ctx.builder.unsqueeze(mag, &[-1]);
                let zero = ctx.builder.const_scalar(0.0, dt)?;
                let one = ctx.builder.const_scalar(1.0, dt)?;
                let is_zero = ctx.builder.equal(mag_u, zero);
                let safe_mag = ctx.builder.where_op(is_zero, one, mag_u);
                let unit = ctx.builder.div(x, safe_mag);
                let out = ctx.builder.where_op(is_zero, zero, unit);
                ctx.builder.mark_complex(out);
                Ok(vec![out])
            } else {
                let dt = ctx.builder.dtype(x);
                Ok(vec![ctx.builder.emit1(
                    "Sign",
                    vec![Some(x)],
                    dt,
                    Vec::new(),
                )])
            }
        }

        // ── Complex arithmetic & elementary math ────────────────────────────
        "aten.add.Tensor" | "aten.add.Scalar" => lower_add_sub(ctx, false),
        "aten.sub.Tensor" | "aten.sub.Scalar" | "aten.subtract.Tensor" | "aten.subtract.Scalar" => {
            lower_add_sub(ctx, true)
        }
        "aten.mul.default"
        | "aten.mul.Tensor"
        | "aten.mul.Scalar"
        | "aten.multiply.Tensor"
        | "aten.multiply.Scalar" => lower_mul(ctx),
        "aten.div.Tensor"
        | "aten.div.Scalar"
        | "aten.divide.Tensor"
        | "aten.divide.Scalar"
        | "aten.true_divide.Tensor"
        | "aten.true_divide.Scalar" => lower_div(ctx),
        "aten.neg.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out = ctx.builder.neg(x);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.exp.default" => {
            // exp(a + bi) = e^a * (cos b + i sin b)
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let (a, b) = split_parts(ctx.builder, x);
            let ea = ctx.builder.exp(a);
            let cos_b = ctx.builder.emit1("Cos", vec![Some(b)], dt, Vec::new());
            let sin_b = ctx.builder.emit1("Sin", vec![Some(b)], dt, Vec::new());
            let re = ctx.builder.mul(ea, cos_b);
            let im = ctx.builder.mul(ea, sin_b);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.log.default" => {
            // Overflow-safe log(a + bi):
            //   Re = log(max(|a|, |b|)) + 0.5 * log1p((min(|a|, |b|) / max(|a|, |b|))^2)
            //   Im = atan2(b, a)
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let (a, b) = split_parts(ctx.builder, x);
            let abs_a = ctx.builder.abs(a);
            let abs_b = ctx.builder.abs(b);
            let big = ctx.builder.max2(abs_a, abs_b);
            let small = ctx.builder.min2(abs_a, abs_b);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let big_is_zero = ctx.builder.equal(big, zero);
            let big_is_inf =
                ctx.builder
                    .emit1("IsInf", vec![Some(big)], DataType::Bool, Vec::new());
            let bad_denom = ctx.builder.or(big_is_zero, big_is_inf);
            let safe_big = ctx.builder.where_op(bad_denom, one, big);
            let raw_ratio = ctx.builder.div(small, safe_big);
            let ratio = ctx.builder.where_op(bad_denom, zero, raw_ratio);
            let r2 = ctx.builder.mul(ratio, ratio);
            let log1p_r2 = ctx.builder.emit1("Log1p", vec![Some(r2)], dt, Vec::new());
            let half_log1p = ctx.builder.mul(half, log1p_r2);
            let log_big = ctx.builder.log(big);
            let re = ctx.builder.add(log_big, half_log1p);
            let im = emit_atan2(ctx.builder, b, a)?;
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.sqrt.default" => {
            // Cancellation-free complex sqrt(a + bi) preserving the -0.0 branch cut:
            //   r = hypot(a, b)
            //   t = sqrt(0.5 * r + 0.5 * |a|)
            //   q = |b| / (2 * t)
            //   a >= 0 => re = t, im_mag = q
            //   a <  0 => re = q, im_mag = t
            //   im = copysign(im_mag, b) via BitCast sign bit
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let (a, b) = split_parts(ctx.builder, x);
            let r = emit_hypot(ctx.builder, a, b)?;
            let abs_a = ctx.builder.abs(a);
            let abs_b = ctx.builder.abs(b);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let two = ctx.builder.const_scalar(2.0, dt)?;
            let half_r = ctx.builder.mul(half, r);
            let half_abs_a = ctx.builder.mul(half, abs_a);
            let t_sq = ctx.builder.add(half_r, half_abs_a);
            let t = ctx.builder.sqrt(t_sq);
            let t_is_zero = ctx.builder.equal(t, zero);
            let safe_t = ctx.builder.where_op(t_is_zero, one, t);
            let two_t = ctx.builder.mul(two, safe_t);
            let q_raw = ctx.builder.div(abs_b, two_t);
            let q = ctx.builder.where_op(t_is_zero, zero, q_raw);
            let a_ge_0 = ctx.builder.greater_or_equal(a, zero);
            let re = ctx.builder.where_op(a_ge_0, t, q);
            let im_mag = ctx.builder.where_op(a_ge_0, q, t);
            let b_neg = emit_is_negative_sign(ctx.builder, b)?;
            let neg_im = ctx.builder.neg(im_mag);
            let im = ctx.builder.where_op(b_neg, neg_im, im_mag);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.sin.default" => {
            // sin(a + bi) = sin(a)*cosh(b) + i cos(a)*sinh(b)
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let (a, b) = split_parts(ctx.builder, x);
            let sin_a = ctx.builder.emit1("Sin", vec![Some(a)], dt, Vec::new());
            let cos_a = ctx.builder.emit1("Cos", vec![Some(a)], dt, Vec::new());
            let sinh_b = ctx.builder.emit1("Sinh", vec![Some(b)], dt, Vec::new());
            let cosh_b = ctx.builder.emit1("Cosh", vec![Some(b)], dt, Vec::new());
            let re = ctx.builder.mul(sin_a, cosh_b);
            let im = ctx.builder.mul(cos_a, sinh_b);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.cos.default" => {
            // cos(a + bi) = cos(a)*cosh(b) - i sin(a)*sinh(b)
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let (a, b) = split_parts(ctx.builder, x);
            let sin_a = ctx.builder.emit1("Sin", vec![Some(a)], dt, Vec::new());
            let cos_a = ctx.builder.emit1("Cos", vec![Some(a)], dt, Vec::new());
            let sinh_b = ctx.builder.emit1("Sinh", vec![Some(b)], dt, Vec::new());
            let cosh_b = ctx.builder.emit1("Cosh", vec![Some(b)], dt, Vec::new());
            let re = ctx.builder.mul(cos_a, cosh_b);
            let sin_sinh = ctx.builder.mul(sin_a, sinh_b);
            let im = ctx.builder.neg(sin_sinh);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.matmul.default" | "aten.mm.default" | "aten.bmm.default" => lower_matmul(ctx),
        "aten.eq.Tensor" | "aten.eq.Scalar" | "aten.ne.Tensor" | "aten.ne.Scalar" => {
            lower_eq_ne(ctx, target.starts_with("aten.ne"))
        }

        // ── Copy / cast / no-op views ───────────────────────────────────────
        "aten.clone.default"
        | "aten.alias.default"
        | "aten.detach.default"
        | "aten.detach_.default"
        | "aten.contiguous.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out = ctx.builder.identity(x);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.copy.default" => {
            let dst = ctx.tensor_arg("self", 0)?;
            let src = ctx.tensor_arg("src", 1)?;
            let dst_complex = ctx.builder.is_complex(dst);
            let src_complex = ctx.builder.is_complex(src);
            if !dst_complex && src_complex {
                return Err(ctx.err(
                    "aten.copy from complex tensor to real tensor discards the imaginary part; \
                     extract `.real` explicitly before copying",
                ));
            }
            let comp_dt = ctx.builder.dtype(dst);
            let src_ready = if dst_complex && !src_complex {
                lift_real(ctx.builder, src, comp_dt)?
            } else {
                let c = ctx.builder.cast(src, comp_dt);
                ctx.builder.mark_complex(c);
                c
            };
            let dst_sh = ctx.builder.shape(dst, None, None);
            let out = ctx.builder.expand(src_ready, dst_sh);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.to.dtype" | "aten._to_copy.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let target_dt = ctx
                .opt_dtype_arg("dtype", 1)?
                .unwrap_or_else(|| ctx.builder.dtype(x));
            let is_target_complex = ctx
                .find_arg("dtype", 1)
                .is_some_and(|a| matches!(a, Argument::AsScalarType(st) if st.is_complex()));
            if is_target_complex || ctx.find_arg("dtype", 1).is_none() {
                let out = ctx.builder.cast(x, target_dt);
                ctx.builder.mark_complex(out);
                Ok(vec![out])
            } else {
                // Casting complex -> real takes the real part (matching PyTorch).
                let idx0 = ctx.builder.const_i64(0);
                let re = ctx.builder.gather(x, idx0, -1);
                Ok(vec![ctx.builder.cast(re, target_dt)])
            }
        }

        // ── Shape / movement / selection (preserving trailing `[..., 2]` lane) ──
        "aten.reshape.default" | "aten.view.default" | "aten._unsafe_view.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let mut dims = ctx.symints_arg("shape", 1)?;
            dims.push(ShapeElement::Static(2));
            let sh = ctx.builder.build_shape_tensor(&dims);
            let out = ctx.builder.reshape(x, sh, true);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.t.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let logical_rank = ctx.builder.logical_rank(x).unwrap_or(2);
            let out = if logical_rank < 2 {
                ctx.builder.identity(x)
            } else {
                ctx.builder.transpose(x, vec![1, 0, 2])
            };
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.transpose.int" | "aten.swapaxes.default" | "aten.swapdims.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let d0 = ctx.int_arg("dim0", 1, None)?;
            let d1 = ctx.int_arg("dim1", 2, None)?;
            let lrank = ctx
                .builder
                .logical_rank(x)
                .ok_or_else(|| ctx.err("complex transpose requires known input rank"))?;
            let a = ctx.normalize_axis(d0, lrank)? as usize;
            let b = ctx.normalize_axis(d1, lrank)? as usize;
            let mut perm: Vec<i64> = (0..=(lrank as i64)).collect();
            perm.swap(a, b);
            let out = ctx.builder.transpose(x, perm);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.permute.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx
                .opt_ints_arg("dims", 1)?
                .ok_or_else(|| ctx.err("complex permute requires 'dims'"))?;
            let lrank = dims.len();
            let mut perm: Vec<i64> = dims
                .iter()
                .map(|&d| ctx.normalize_axis(d, lrank))
                .collect::<Result<_>>()?;
            perm.push(lrank as i64);
            let out = ctx.builder.transpose(x, perm);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.movedim.int" | "aten.moveaxis.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let src = ctx.int_arg("source", 1, None)?;
            let dst = ctx.int_arg("destination", 2, None)?;
            let lrank = ctx
                .builder
                .logical_rank(x)
                .ok_or_else(|| ctx.err("complex movedim requires known input rank"))?;
            let s = ctx.normalize_axis(src, lrank)? as usize;
            let d = ctx.normalize_axis(dst, lrank)? as usize;
            let mut perm: Vec<i64> = (0..lrank as i64).collect();
            let moved = perm.remove(s);
            perm.insert(d, moved);
            perm.push(lrank as i64);
            let out = ctx.builder.transpose(x, perm);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.slice.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let start = ctx.opt_int_arg("start", 2)?.unwrap_or(0);
            let end = ctx.opt_int_arg("end", 3)?.unwrap_or(i64::MAX);
            let step = ctx.int_arg("step", 4, Some(1))?;
            let s_t = ctx.builder.const_i64_vec(&[start]);
            let e_t = ctx.builder.const_i64_vec(&[end]);
            let a_t = ctx.builder.const_i64_vec(&[phys_dim]);
            let st_t = ctx.builder.const_i64_vec(&[step]);
            let out = ctx.builder.slice(x, s_t, e_t, Some(a_t), Some(st_t));
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.select.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let idx = ctx.int_arg("index", 2, None)?;
            let idx_t = ctx.builder.const_i64(idx);
            let out = ctx.builder.gather(x, idx_t, phys_dim);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.narrow.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let start = ctx.int_arg("start", 2, None)?;
            let length = ctx.int_arg("length", 3, None)?;
            let a_t = ctx.builder.const_i64_vec(&[phys_dim]);
            let (s_t, e_t) = if start >= 0 {
                (
                    ctx.builder.const_i64_vec(&[start]),
                    ctx.builder.const_i64_vec(&[start + length]),
                )
            } else if let Some(axis_len) = ctx
                .builder
                .known_shape(x)
                .and_then(|sh| sh.get(phys_dim as usize))
                .and_then(|d| d.as_static())
            {
                let norm_start = axis_len as i64 + start;
                (
                    ctx.builder.const_i64_vec(&[norm_start]),
                    ctx.builder.const_i64_vec(&[norm_start + length]),
                )
            } else {
                let axis_len = ctx.builder.shape(x, Some(phys_dim), Some(phys_dim + 1));
                let start_v = ctx.builder.const_i64_vec(&[start]);
                let len_v = ctx.builder.const_i64_vec(&[length]);
                let norm_start = ctx.builder.add(axis_len, start_v);
                let end = ctx.builder.add(norm_start, len_v);
                (norm_start, end)
            };
            let out = ctx.builder.slice(x, s_t, e_t, Some(a_t), None);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.expand.default" | "aten.broadcast_to.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let mut dims = ctx.symints_arg("size", 1)?;
            // Replace `-1` with `1` for ONNX Expand semantics, and append trailing lane `2`.
            for d in &mut dims {
                if let ShapeElement::Static(-1) = *d {
                    *d = ShapeElement::Static(1);
                }
            }
            dims.push(ShapeElement::Static(2));
            let sh = ctx.builder.build_shape_tensor(&dims);
            let out = ctx.builder.expand(x, sh);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.expand_as.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let other = ctx.tensor_arg("other", 1)?;
            let sh = if ctx.builder.is_complex(other) {
                ctx.builder.shape(other, None, None)
            } else {
                let osh = ctx.builder.shape(other, None, None);
                let two = ctx.builder.const_i64_vec(&[2]);
                ctx.builder.concat(&[osh, two], 0)
            };
            let out = ctx.builder.expand(x, sh);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.unsqueeze.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let phys_dim = logical_unsqueeze_axis(ctx, x, dim)?;
            let out = ctx.builder.unsqueeze(x, &[phys_dim]);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.squeeze.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let lrank = ctx
                .builder
                .logical_rank(x)
                .ok_or_else(|| ctx.err("complex squeeze requires known rank"))?;
            let sh = ctx.builder.known_shape(x).unwrap();
            let unit_axes: Vec<i64> = (0..lrank)
                .filter(|&i| sh[i].as_static() == Some(1))
                .map(|i| i as i64)
                .collect();
            let out = if unit_axes.is_empty() {
                ctx.builder.identity(x)
            } else {
                let ax = ctx.builder.const_i64_vec(&unit_axes);
                ctx.builder.squeeze(x, Some(ax))
            };
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.squeeze.dim" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let phys = logical_axis_to_physical(ctx, x, dim)?;
            // PyTorch leaves non-singleton axes unchanged; only emit Squeeze when singleton or unknown.
            let is_non_unit = ctx
                .builder
                .known_shape(x)
                .and_then(|sh| sh.get(phys as usize))
                .and_then(|d| d.as_static())
                .is_some_and(|extent| extent != 1);
            let out = if is_non_unit {
                ctx.builder.identity(x)
            } else {
                let ax = ctx.builder.const_i64_vec(&[phys]);
                ctx.builder.squeeze(x, Some(ax))
            };
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.squeeze.dims" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.unwrap_or_default();
            let sh = ctx.builder.known_shape(x).map(|s| s.to_vec());
            let mut phys = Vec::new();
            for d in dims {
                let p = logical_axis_to_physical(ctx, x, d)?;
                let is_non_unit = sh
                    .as_ref()
                    .and_then(|s| s.get(p as usize))
                    .and_then(|dim_v| dim_v.as_static())
                    .is_some_and(|extent| extent != 1);
                if !is_non_unit && !phys.contains(&p) {
                    phys.push(p);
                }
            }
            let out = if phys.is_empty() {
                ctx.builder.identity(x)
            } else {
                let ax = ctx.builder.const_i64_vec(&phys);
                ctx.builder.squeeze(x, Some(ax))
            };
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.cat.default" | "aten.concat.default" | "aten.concatenate.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let ops_vec: Vec<ScalarOrTensor> = tensors
                .iter()
                .copied()
                .map(ScalarOrTensor::Tensor)
                .collect();
            let op_refs: Vec<&ScalarOrTensor> = ops_vec.iter().collect();
            let comp_dt = common_component_dtype(ctx, &op_refs);
            let lifted: Vec<ValueId> = ops_vec
                .iter()
                .map(|o| ensure_complex(ctx, o, comp_dt))
                .collect::<Result<_>>()?;
            let phys_dim = logical_axis_to_physical(ctx, lifted[0], dim)?;
            let out = ctx.builder.concat(&lifted, phys_dim);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.stack.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let ops_vec: Vec<ScalarOrTensor> = tensors
                .iter()
                .copied()
                .map(ScalarOrTensor::Tensor)
                .collect();
            let op_refs: Vec<&ScalarOrTensor> = ops_vec.iter().collect();
            let comp_dt = common_component_dtype(ctx, &op_refs);
            let lifted: Vec<ValueId> = ops_vec
                .iter()
                .map(|o| ensure_complex(ctx, o, comp_dt))
                .collect::<Result<_>>()?;
            let phys_dim = logical_unsqueeze_axis(ctx, lifted[0], dim)?;
            let unsq: Vec<ValueId> = lifted
                .into_iter()
                .map(|v| ctx.builder.unsqueeze(v, &[phys_dim]))
                .collect();
            let out = ctx.builder.concat(&unsq, phys_dim);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.split.Tensor"
        | "aten.split.default"
        | "aten.split_with_sizes.default"
        | "aten.chunk.default"
        | "aten.unbind.int" => lower_complex_split(ctx, target),
        "aten.where.self" => {
            let cond = ctx.tensor_arg("condition", 0)?;
            let a = ctx.scalar_or_tensor_arg("self", 1)?;
            let b = ctx.scalar_or_tensor_arg("other", 2)?;
            let comp_dt = common_component_dtype(ctx, &[&a, &b]);
            let ac = ensure_complex(ctx, &a, comp_dt)?;
            let bc = ensure_complex(ctx, &b, comp_dt)?;
            let cond_b = ctx.builder.cast(cond, DataType::Bool);
            let cond_u = ctx.builder.unsqueeze(cond_b, &[-1]);
            let out = ctx.builder.where_op(cond_u, ac, bc);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.index_select.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx = ctx.tensor_arg("index", 2)?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let idx_i64 = ctx.builder.cast(idx, DataType::Int64);
            let out = ctx.builder.gather(x, idx_i64, phys_dim);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.gather.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx = ctx.tensor_arg("index", 2)?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let idx_i64 = ctx.builder.cast(idx, DataType::Int64);
            // Expand index `[...]` -> `[..., 2]` to gather both real & imag lanes together.
            let idx_u = ctx.builder.unsqueeze(idx_i64, &[-1]);
            let idx_sh = ctx.builder.shape(idx_i64, None, None);
            let two = ctx.builder.const_i64_vec(&[2]);
            let idx_full_sh = ctx.builder.concat(&[idx_sh, two], 0);
            let idx_exp = ctx.builder.expand(idx_u, idx_full_sh);
            let out = ctx.builder.gather_elements(x, idx_exp, phys_dim);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }

        // ── Complex reductions (always preserve trailing `[..., 2]` lane!) ──
        "aten.sum.default" | "aten.sum.dim_IntList" | "aten.sum.IntList_out" => {
            lower_complex_reduce(ctx, "ReduceSum")
        }
        "aten.mean.default" | "aten.mean.dim" => lower_complex_reduce(ctx, "ReduceMean"),

        _ => unreachable!(),
    }
}

fn lower_add_sub(ctx: &mut LoweringCtx<'_, '_>, is_sub: bool) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let comp_dt = common_component_dtype(ctx, &[&a, &b]);
    let ac = ensure_complex(ctx, &a, comp_dt)?;
    let mut bc = ensure_complex(ctx, &b, comp_dt)?;
    if let Some(alpha_arg) = ctx.find_arg("alpha", 2)
        && !matches!(alpha_arg, Argument::AsNone(_))
    {
        let alpha_sot = ctx.arg_to_scalar_or_tensor(alpha_arg, "alpha")?;
        match alpha_sot {
            ScalarOrTensor::Float(alpha) if (alpha - 1.0).abs() > 0.0 => {
                let alpha_v = ctx.builder.const_scalar(alpha, comp_dt)?;
                bc = ctx.builder.mul(bc, alpha_v);
                ctx.builder.mark_complex(bc);
            }
            ScalarOrTensor::Int(i) if i != 1 => {
                let alpha_v = ctx.builder.const_scalar(i as f64, comp_dt)?;
                bc = ctx.builder.mul(bc, alpha_v);
                ctx.builder.mark_complex(bc);
            }
            ScalarOrTensor::Bool(false) => {
                let alpha_v = ctx.builder.const_scalar(0.0, comp_dt)?;
                bc = ctx.builder.mul(bc, alpha_v);
                ctx.builder.mark_complex(bc);
            }
            ScalarOrTensor::Complex(ar, ai) => {
                // Full complex multiplication: (br + i*bi) * (ar + i*ai)
                let (br, bi) = split_parts(ctx.builder, bc);
                let ar_v = ctx.builder.const_scalar(ar, comp_dt)?;
                let ai_v = ctx.builder.const_scalar(ai, comp_dt)?;
                let br_ar = ctx.builder.mul(br, ar_v);
                let bi_ai = ctx.builder.mul(bi, ai_v);
                let re = ctx.builder.sub(br_ar, bi_ai);
                let br_ai = ctx.builder.mul(br, ai_v);
                let bi_ar = ctx.builder.mul(bi, ar_v);
                let im = ctx.builder.add(br_ai, bi_ar);
                bc = pack_parts(ctx.builder, re, im);
            }
            ScalarOrTensor::Tensor(t) => {
                if ctx.builder.is_complex(t) {
                    let tc = ctx.builder.cast(t, comp_dt);
                    let (ar, ai) = split_parts(ctx.builder, tc);
                    let (br, bi) = split_parts(ctx.builder, bc);
                    let br_ar = ctx.builder.mul(br, ar);
                    let bi_ai = ctx.builder.mul(bi, ai);
                    let re = ctx.builder.sub(br_ar, bi_ai);
                    let br_ai = ctx.builder.mul(br, ai);
                    let bi_ar = ctx.builder.mul(bi, ar);
                    let im = ctx.builder.add(br_ai, bi_ar);
                    bc = pack_parts(ctx.builder, re, im);
                } else {
                    let tc = ctx.builder.cast(t, comp_dt);
                    let tc_u = ctx.builder.unsqueeze(tc, &[-1]);
                    bc = ctx.builder.mul(bc, tc_u);
                    ctx.builder.mark_complex(bc);
                }
            }
            _ => {}
        }
    }
    let out = if is_sub {
        ctx.builder.sub(ac, bc)
    } else {
        ctx.builder.add(ac, bc)
    };
    ctx.builder.mark_complex(out);
    Ok(vec![out])
}

fn lower_mul(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let comp_dt = common_component_dtype(ctx, &[&a, &b]);
    let (ar, ai_opt) = operand_parts(ctx, &a, comp_dt)?;
    let (br, bi_opt) = operand_parts(ctx, &b, comp_dt)?;
    match (ai_opt, bi_opt) {
        // Fast path: complex * real or real * complex = scale both lanes directly!
        (Some(_), None) => {
            let ac = ensure_complex(ctx, &a, comp_dt)?;
            let br_u = ctx.builder.unsqueeze(br, &[-1]);
            let out = ctx.builder.mul(ac, br_u);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        (None, Some(_)) => {
            let bc = ensure_complex(ctx, &b, comp_dt)?;
            let ar_u = ctx.builder.unsqueeze(ar, &[-1]);
            let out = ctx.builder.mul(ar_u, bc);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        (Some(ai), Some(bi)) => {
            // (ar + ai*i) * (br + bi*i) = (ar*br - ai*bi) + (ar*bi + ai*br)*i
            let ar_br = ctx.builder.mul(ar, br);
            let ai_bi = ctx.builder.mul(ai, bi);
            let ar_bi = ctx.builder.mul(ar, bi);
            let ai_br = ctx.builder.mul(ai, br);
            let re = ctx.builder.sub(ar_br, ai_bi);
            let im = ctx.builder.add(ar_bi, ai_br);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        (None, None) => Ok(vec![ctx.builder.mul(ar, br)]),
    }
}

fn lower_div(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let comp_dt = common_component_dtype(ctx, &[&a, &b]);
    let (ar, ai_opt) = operand_parts(ctx, &a, comp_dt)?;
    let (br, bi_opt) = operand_parts(ctx, &b, comp_dt)?;
    match (ai_opt, bi_opt) {
        // Fast path: complex / real divides both lanes directly.
        (Some(_), None) => {
            let ac = ensure_complex(ctx, &a, comp_dt)?;
            let br_u = ctx.builder.unsqueeze(br, &[-1]);
            let out = ctx.builder.div(ac, br_u);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        // Smith's overflow/underflow-safe complex division shared by complex/complex and real/complex:
        //   if |br| >= |bi|: r = bi / br, denom = br + bi * r,
        //       re = (ar + ai * r) / denom, im = (ai - ar * r) / denom
        //   else:            r = br / bi, denom = bi + br * r,
        //       re = (ar * r + ai) / denom, im = (ai * r - ar) / denom
        (ai_opt, Some(bi)) => {
            let abs_br = ctx.builder.abs(br);
            let abs_bi = ctx.builder.abs(bi);
            let use_br = ctx.builder.greater_or_equal(abs_br, abs_bi);
            let one = ctx.builder.const_scalar(1.0, comp_dt)?;
            let safe_br = ctx.builder.where_op(use_br, br, one);
            let safe_bi = ctx.builder.where_op(use_br, one, bi);

            let r1 = ctx.builder.div(bi, safe_br);
            let bi_r1 = ctx.builder.mul(bi, r1);
            let d1 = ctx.builder.add(br, bi_r1);

            let r2 = ctx.builder.div(br, safe_bi);
            let br_r2 = ctx.builder.mul(br, r2);
            let d2 = ctx.builder.add(bi, br_r2);

            let (re1, im1, re2, im2) = if let Some(ai) = ai_opt {
                let ai_r1 = ctx.builder.mul(ai, r1);
                let num_re1 = ctx.builder.add(ar, ai_r1);
                let ar_r1 = ctx.builder.mul(ar, r1);
                let num_im1 = ctx.builder.sub(ai, ar_r1);

                let ar_r2 = ctx.builder.mul(ar, r2);
                let num_re2 = ctx.builder.add(ar_r2, ai);
                let ai_r2 = ctx.builder.mul(ai, r2);
                let num_im2 = ctx.builder.sub(ai_r2, ar);
                (
                    ctx.builder.div(num_re1, d1),
                    ctx.builder.div(num_im1, d1),
                    ctx.builder.div(num_re2, d2),
                    ctx.builder.div(num_im2, d2),
                )
            } else {
                let ar_r1 = ctx.builder.mul(ar, r1);
                let neg_ar_r1 = ctx.builder.neg(ar_r1);
                let ar_r2 = ctx.builder.mul(ar, r2);
                let neg_ar = ctx.builder.neg(ar);
                (
                    ctx.builder.div(ar, d1),
                    ctx.builder.div(neg_ar_r1, d1),
                    ctx.builder.div(ar_r2, d2),
                    ctx.builder.div(neg_ar, d2),
                )
            };

            let re = ctx.builder.where_op(use_br, re1, re2);
            let im = ctx.builder.where_op(use_br, im1, im2);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        (None, None) => Ok(vec![ctx.builder.div(ar, br)]),
    }
}

/// Overflow-safe complex magnitude `sqrt(re^2 + im^2)` of packed `[..., 2]` tensor `z`.
pub(crate) fn emit_complex_abs(builder: &mut IrBuilder<'_>, z: ValueId) -> Result<ValueId> {
    let (re, im) = split_parts(builder, z);
    emit_hypot(builder, re, im)
}

/// Complex matrix multiplication `A @ B` for packed `[..., M, K, 2]` and `[..., K, N, 2]`
/// matrices using the 2-MatMul block-concat formulation:
/// `[ar, ai] @ [br; -bi] = ar@br - ai@bi`, `[ar, ai] @ [bi; br] = ar@bi + ai@br`.
pub(crate) fn complex_matmul_matrices(
    builder: &mut IrBuilder<'_>,
    ac: ValueId,
    bc: ValueId,
) -> ValueId {
    let (ar, ai) = split_parts(builder, ac);
    let (br, bi) = split_parts(builder, bc);
    let lhs = builder.concat(&[ar, ai], -1);
    let neg_bi = builder.neg(bi);
    let rhs_re = builder.concat(&[br, neg_bi], -2);
    let rhs_im = builder.concat(&[bi, br], -2);
    let re = builder.matmul(lhs, rhs_re);
    let im = builder.matmul(lhs, rhs_im);
    pack_parts(builder, re, im)
}

fn lower_matmul(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let comp_dt = common_component_dtype(ctx, &[&a, &b]);
    let ac = ensure_complex(ctx, &a, comp_dt)?;
    let bc = ensure_complex(ctx, &b, comp_dt)?;
    let (ar, ai) = split_parts(ctx.builder, ac);
    let (br, bi) = split_parts(ctx.builder, bc);

    // Block-concat 2-MatMul formulation:
    // [ar, ai] @ [br; -bi] = ar@br - ai@bi
    // [ar, ai] @ [bi;  br] = ar@bi + ai@br
    let lhs = ctx.builder.concat(&[ar, ai], -1);
    let b_logical_rank = ctx.builder.logical_rank(bc).unwrap_or(2);
    let cat_axis = if b_logical_rank == 1 { -1 } else { -2 };
    let neg_bi = ctx.builder.neg(bi);
    let rhs_re = ctx.builder.concat(&[br, neg_bi], cat_axis);
    let rhs_im = ctx.builder.concat(&[bi, br], cat_axis);
    let re = ctx.builder.matmul(lhs, rhs_re);
    let im = ctx.builder.matmul(lhs, rhs_im);
    Ok(vec![pack_parts(ctx.builder, re, im)])
}

fn lower_eq_ne(ctx: &mut LoweringCtx<'_, '_>, is_ne: bool) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let comp_dt = common_component_dtype(ctx, &[&a, &b]);
    let ac = ensure_complex(ctx, &a, comp_dt)?;
    let bc = ensure_complex(ctx, &b, comp_dt)?;
    let (ar, ai) = split_parts(ctx.builder, ac);
    let (br, bi) = split_parts(ctx.builder, bc);
    let re_eq = ctx.builder.equal(ar, br);
    let im_eq = ctx.builder.equal(ai, bi);
    let both_eq = ctx.builder.and(re_eq, im_eq);
    let out = if is_ne {
        ctx.builder.not(both_eq)
    } else {
        both_eq
    };
    Ok(vec![out])
}

fn lower_complex_split(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dt = ctx.builder.dtype(x);
    let num_outs = if ctx.node.outputs.len() == 1
        && let Argument::AsTensors(list) = &ctx.node.outputs[0]
    {
        list.len()
    } else {
        ctx.node.outputs.len().max(1)
    };
    let parts = match target {
        "aten.split.Tensor" | "aten.split.default" => {
            let split_size = ctx.int_arg("split_size", 1, None)?;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            if let Some(sh) = ctx.builder.known_shape(x)
                && let Some(total) = sh.get(phys_dim as usize).and_then(|d| d.as_static())
            {
                let mut sizes = Vec::new();
                let mut rem = total as i64;
                if rem == 0 {
                    sizes.push(0);
                } else {
                    while rem > 0 {
                        let take = rem.min(split_size);
                        sizes.push(take);
                        rem -= take;
                    }
                }
                let st = ctx.builder.const_i64_vec(&sizes);
                ctx.builder.emit(
                    "Split",
                    vec![Some(x), Some(st)],
                    &vec![dt; sizes.len()],
                    vec![("axis", Attribute::Int(phys_dim))],
                )
            } else if num_outs == 1 {
                let total_1d = ctx.builder.shape(x, Some(phys_dim), Some(phys_dim + 1));
                ctx.builder.emit(
                    "Split",
                    vec![Some(x), Some(total_1d)],
                    &[dt],
                    vec![("axis", Attribute::Int(phys_dim))],
                )
            } else {
                // Symbolic extent: preserve `split_size` for the first `num_outs - 1` chunks
                // and compute the trailing remainder from runtime `Shape`.
                let full_count = num_outs - 1;
                let total_1d = ctx.builder.shape(x, Some(phys_dim), Some(phys_dim + 1));
                let prefix_sum = ctx.builder.const_i64_vec(&[full_count as i64 * split_size]);
                let rem = ctx.builder.sub(total_1d, prefix_sum);
                let head = ctx.builder.const_i64_vec(&vec![split_size; full_count]);
                let split_sizes = ctx.builder.concat(&[head, rem], 0);
                ctx.builder.emit(
                    "Split",
                    vec![Some(x), Some(split_sizes)],
                    &vec![dt; num_outs],
                    vec![("axis", Attribute::Int(phys_dim))],
                )
            }
        }
        "aten.split_with_sizes.default" => {
            let sizes = ctx.symints_arg("split_sizes", 1)?;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let st = ctx.builder.build_shape_tensor(&sizes);
            ctx.builder.emit(
                "Split",
                vec![Some(x), Some(st)],
                &vec![dt; sizes.len()],
                vec![("axis", Attribute::Int(phys_dim))],
            )
        }
        "aten.chunk.default" => {
            let chunks = ctx.int_arg("chunks", 1, None)? as usize;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let n = if num_outs > 0 { num_outs } else { chunks };
            ctx.builder.emit(
                "Split",
                vec![Some(x)],
                &vec![dt; n],
                vec![
                    ("axis", Attribute::Int(phys_dim)),
                    ("num_outputs", Attribute::Int(n as i64)),
                ],
            )
        }
        "aten.unbind.int" => {
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let phys_dim = logical_axis_to_physical(ctx, x, dim)?;
            let raw = ctx.builder.emit(
                "Split",
                vec![Some(x)],
                &vec![dt; num_outs],
                vec![
                    ("axis", Attribute::Int(phys_dim)),
                    ("num_outputs", Attribute::Int(num_outs as i64)),
                ],
            );
            let ax = ctx.builder.const_i64_vec(&[phys_dim]);
            raw.into_iter()
                .map(|p| ctx.builder.squeeze(p, Some(ax)))
                .collect()
        }
        _ => unreachable!(),
    };
    for &p in &parts {
        ctx.builder.mark_complex(p);
    }
    Ok(parts)
}

fn lower_complex_reduce(ctx: &mut LoweringCtx<'_, '_>, op_type: &str) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let lrank = ctx
        .builder
        .logical_rank(x)
        .ok_or_else(|| ctx.err(format!("complex {op_type} requires known input rank")))?;
    let dims_opt = ctx.opt_ints_arg("dim", 1)?;
    let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;

    // Cast packed lanes to the requested accumulation dtype *before* reducing
    // (e.g. complex64.sum(dtype=complex128) must accumulate in Float64).
    let req_dtype = ctx.opt_dtype_arg("dtype", 3)?;
    if let Some(target_dt) = req_dtype {
        x = ctx.builder.cast(x, target_dt);
        ctx.builder.mark_complex(x);
    }

    // Reduce ONLY logical axes `[0..lrank)` so the trailing `[real, imag]` lane is preserved!
    let phys_axes: Vec<i64> = match dims_opt {
        Some(dims) if !dims.is_empty() => dims
            .into_iter()
            .map(|d| ctx.normalize_axis(d, lrank))
            .collect::<Result<_>>()?,
        _ => (0..lrank as i64).collect(),
    };
    let out = if phys_axes.is_empty() {
        ctx.builder.identity(x)
    } else {
        let ax_t = ctx.builder.const_i64_vec(&phys_axes);
        ctx.builder.reduce(op_type, x, Some(ax_t), keepdim, false)
    };
    ctx.builder.mark_complex(out);
    Ok(vec![out])
}
