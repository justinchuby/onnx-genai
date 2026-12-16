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

/// Promote a real tensor `r` into packed complex `[r, 0]` with float component dtype `comp_dt`.
pub(crate) fn lift_real(
    builder: &mut IrBuilder<'_>,
    r: ValueId,
    comp_dt: DataType,
) -> Result<ValueId> {
    let r_c = builder.cast(r, comp_dt);
    let zeros = if let Some(sh) = builder.known_shape(r_c)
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
    Ok(pack_parts(builder, r_c, zeros))
}

/// Determine the common floating-point component dtype (`Float16`, `Float32`, or `Float64`) for a
/// complex operation combining `operands`.
pub(crate) fn common_component_dtype(
    ctx: &LoweringCtx<'_, '_>,
    operands: &[&ScalarOrTensor],
) -> DataType {
    let mut has_f64 = false;
    let mut has_f32 = false;
    let mut has_f16 = false;
    let mut has_bf16 = false;
    for op in operands {
        if let ScalarOrTensor::Tensor(v) = op {
            match ctx.builder.dtype(*v) {
                DataType::Float64 => has_f64 = true,
                DataType::Float32 => has_f32 = true,
                DataType::Float16 => has_f16 = true,
                DataType::BFloat16 => has_bf16 = true,
                _ => {}
            }
        }
    }
    if has_f64 {
        DataType::Float64
    } else if has_f32 || (has_f16 && has_bf16) {
        DataType::Float32
    } else if has_f16 {
        DataType::Float16
    } else {
        DataType::Float32
    }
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

/// Compute `atan2(y, x)` for floating tensors `y, x` of the same dtype.
pub(crate) fn emit_atan2(builder: &mut IrBuilder<'_>, yv: ValueId, xv: ValueId) -> Result<ValueId> {
    let dt = builder.dtype(yv);
    let zero = builder.const_scalar(0.0, dt)?;
    let pi = builder.const_scalar(std::f64::consts::PI, dt)?;
    let half_pi = builder.const_scalar(std::f64::consts::FRAC_PI_2, dt)?;
    let neg_half_pi = builder.const_scalar(-std::f64::consts::FRAC_PI_2, dt)?;
    let ratio = builder.div(yv, xv);
    let base = builder.emit1("Atan", vec![Some(ratio)], dt, Vec::new());
    let x_gt_0 = builder.greater(xv, zero);
    let x_lt_0 = builder.less(xv, zero);
    let y_ge_0 = builder.greater_or_equal(yv, zero);
    let y_gt_0 = builder.greater(yv, zero);
    let y_lt_0 = builder.less(yv, zero);
    let base_plus = builder.add(base, pi);
    let base_minus = builder.sub(base, pi);
    let q2_or_q3 = builder.where_op(y_ge_0, base_plus, base_minus);
    let y_neg_sel = builder.where_op(y_lt_0, neg_half_pi, zero);
    let x_eq_0 = builder.where_op(y_gt_0, half_pi, y_neg_sel);
    let non_pos = builder.where_op(x_lt_0, q2_or_q3, x_eq_0);
    Ok(builder.where_op(x_gt_0, base, non_pos))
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
            // log(a + bi) = ln|z| + i atan2(b, a)
            let x = ctx.tensor_arg("self", 0)?;
            let (a, b) = split_parts(ctx.builder, x);
            let mag = emit_hypot(ctx.builder, a, b)?;
            let re = ctx.builder.log(mag);
            let im = emit_atan2(ctx.builder, b, a)?;
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        "aten.sqrt.default" => {
            // sqrt(a + bi): r = |z|, re = sqrt(max((r+a)/2, 0)), im = copysign(sqrt(max((r-a)/2, 0)), b)
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let (a, b) = split_parts(ctx.builder, x);
            let r = emit_hypot(ctx.builder, a, b)?;
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let half = ctx.builder.const_scalar(0.5, dt)?;
            let sum = ctx.builder.add(r, a);
            let diff = ctx.builder.sub(r, a);
            let sum_half = ctx.builder.mul(sum, half);
            let diff_half = ctx.builder.mul(diff, half);
            let re_sq = ctx.builder.max2(sum_half, zero);
            let im_sq = ctx.builder.max2(diff_half, zero);
            let re = ctx.builder.sqrt(re_sq);
            let im_mag = ctx.builder.sqrt(im_sq);
            let b_lt_0 = ctx.builder.less(b, zero);
            let neg_im = ctx.builder.neg(im_mag);
            let im = ctx.builder.where_op(b_lt_0, neg_im, im_mag);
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
            let s_t = ctx.builder.const_i64_vec(&[start]);
            let e_t = ctx.builder.const_i64_vec(&[start + length]);
            let a_t = ctx.builder.const_i64_vec(&[phys_dim]);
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
            let ax = ctx.builder.const_i64_vec(&[phys]);
            let out = ctx.builder.squeeze(x, Some(ax));
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }
        "aten.squeeze.dims" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.unwrap_or_default();
            let phys: Vec<i64> = dims
                .into_iter()
                .map(|d| logical_axis_to_physical(ctx, x, d))
                .collect::<Result<_>>()?;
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
    if let Some(alpha) = ctx.opt_float_arg("alpha", 2)?
        && (alpha - 1.0).abs() > 0.0
    {
        let alpha_v = ctx.builder.const_scalar(alpha, comp_dt)?;
        bc = ctx.builder.mul(bc, alpha_v);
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
        // (ar + ai*i) / (br + bi*i) = ((ar*br + ai*bi) + (ai*br - ar*bi)*i) / (br^2 + bi^2)
        (Some(ai), Some(bi)) => {
            let br2 = ctx.builder.mul(br, br);
            let bi2 = ctx.builder.mul(bi, bi);
            let denom = ctx.builder.add(br2, bi2);
            let ar_br = ctx.builder.mul(ar, br);
            let ai_bi = ctx.builder.mul(ai, bi);
            let ai_br = ctx.builder.mul(ai, br);
            let ar_bi = ctx.builder.mul(ar, bi);
            let num_re = ctx.builder.add(ar_br, ai_bi);
            let num_im = ctx.builder.sub(ai_br, ar_bi);
            let re = ctx.builder.div(num_re, denom);
            let im = ctx.builder.div(num_im, denom);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        // real / complex: (ar*br - i*ar*bi) / (br^2 + bi^2)
        (None, Some(bi)) => {
            let br2 = ctx.builder.mul(br, br);
            let bi2 = ctx.builder.mul(bi, bi);
            let denom = ctx.builder.add(br2, bi2);
            let num_re = ctx.builder.mul(ar, br);
            let ar_bi = ctx.builder.mul(ar, bi);
            let num_im = ctx.builder.neg(ar_bi);
            let re = ctx.builder.div(num_re, denom);
            let im = ctx.builder.div(num_im, denom);
            Ok(vec![pack_parts(ctx.builder, re, im)])
        }
        (None, None) => Ok(vec![ctx.builder.div(ar, br)]),
    }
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
            } else {
                ctx.builder.emit(
                    "Split",
                    vec![Some(x)],
                    &vec![dt; num_outs],
                    vec![
                        ("axis", Attribute::Int(phys_dim)),
                        ("num_outputs", Attribute::Int(num_outs as i64)),
                    ],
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
    let x = ctx.tensor_arg("self", 0)?;
    let lrank = ctx
        .builder
        .logical_rank(x)
        .ok_or_else(|| ctx.err(format!("complex {op_type} requires known input rank")))?;
    let dims_opt = ctx.opt_ints_arg("dim", 1)?;
    let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;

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
