//! Lowering for core ATen arithmetic, math, comparison, casting, shape/view/indexing/scatter,
//! matmul/linear-algebra, and reduction operators (ported from `torch-onnx/_torchlib/ops/core.py`,
//! `sequences.py`, and `residual.py`, plus common pre-decomposition ATen ops).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use super::{DispatchOutcome, LoweringCtx, ScalarOrTensor};
use crate::builder::ShapeElement;
use crate::error::Result;
use crate::promotion::{PromotionKind, promote_operands, reduction_dtypes};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Arithmetic & math
        "aten.add.Tensor"
            | "aten.add.Scalar"
            | "aten.sub.Tensor"
            | "aten.sub.Scalar"
            | "aten.subtract.Tensor"
            | "aten.subtract.Scalar"
            | "aten.rsub.Tensor"
            | "aten.rsub.Scalar"
            | "aten.mul.default"
            | "aten.mul.Tensor"
            | "aten.mul.Scalar"
            | "aten.multiply.Tensor"
            | "aten.multiply.Scalar"
            | "aten.div.Tensor"
            | "aten.div.Scalar"
            | "aten.div.Tensor_mode"
            | "aten.div.Scalar_mode"
            | "aten.true_divide.Tensor"
            | "aten.true_divide.Scalar"
            | "aten.floor_divide.default"
            | "aten.remainder.Tensor"
            | "aten.remainder.Scalar"
            | "aten.remainder.Scalar_Tensor"
            | "aten.fmod.Tensor"
            | "aten.fmod.Scalar"
            | "aten.pow.Tensor_Tensor"
            | "aten.pow.Tensor_Scalar"
            | "aten.pow.Scalar"
            | "aten.neg.default"
            | "aten.abs.default"
            | "aten.sqrt.default"
            | "aten.rsqrt.default"
            | "aten.exp.default"
            | "aten.exp2.default"
            | "aten.expm1.default"
            | "aten.log.default"
            | "aten.log2.default"
            | "aten.log10.default"
            | "aten.log1p.default"
            | "aten.logaddexp.default"
            | "aten.logaddexp2.default"
            | "aten.reciprocal.default"
            | "aten.sin.default"
            | "aten.cos.default"
            | "aten.tan.default"
            | "aten.sinh.default"
            | "aten.cosh.default"
            | "aten.tanh.default"
            | "aten.asin.default"
            | "aten.acos.default"
            | "aten.atan.default"
            | "aten.atan2.default"
            | "aten.asinh.default"
            | "aten.acosh.default"
            | "aten.atanh.default"
            | "aten.erf.default"
            | "aten.ceil.default"
            | "aten.floor.default"
            | "aten.round.default"
            | "aten.trunc.default"
            | "aten.frac.default"
            | "aten.sign.default"
            | "aten.signbit.default"
            | "aten.clamp.default"
            | "aten.clamp.Tensor"
            | "aten.clamp_min.default"
            | "aten.clamp_min.Tensor"
            | "aten.clamp_max.default"
            | "aten.clamp_max.Tensor"
            | "aten.maximum.default"
            | "aten.minimum.default"
            | "aten.addcmul.default"
            | "aten.addcdiv.default"
            | "aten.lerp.Tensor"
            | "aten.lerp.Scalar"
            | "aten.rad2deg.default"
            | "aten.deg2rad.default"
            | "aten.logit.default"
            | "aten.isnan.default"
            | "aten.isinf.default"
            | "aten.isposinf.default"
            | "aten.isneginf.default"
            | "aten.isfinite.default"
            // Comparisons & logic & bitwise
            | "aten.eq.default"
            | "aten.eq.Tensor"
            | "aten.eq.Scalar"
            | "aten.ne.default"
            | "aten.ne.Tensor"
            | "aten.ne.Scalar"
            | "aten.lt.Tensor"
            | "aten.lt.Scalar"
            | "aten.less.Tensor"
            | "aten.le.Tensor"
            | "aten.le.Scalar"
            | "aten.less_equal.Tensor"
            | "aten.gt.Tensor"
            | "aten.gt.Scalar"
            | "aten.greater.Tensor"
            | "aten.ge.Tensor"
            | "aten.ge.Scalar"
            | "aten.greater_equal.Tensor"
            | "aten.logical_and.default"
            | "aten.logical_or.default"
            | "aten.logical_xor.default"
            | "aten.logical_not.default"
            | "aten.bitwise_and.Tensor"
            | "aten.bitwise_and.Scalar"
            | "aten.bitwise_and.Scalar_Tensor"
            | "aten.bitwise_or.Tensor"
            | "aten.bitwise_or.Scalar"
            | "aten.bitwise_or.Scalar_Tensor"
            | "aten.bitwise_xor.Tensor"
            | "aten.bitwise_xor.Scalar"
            | "aten.bitwise_xor.Scalar_Tensor"
            | "aten.bitwise_not.default"
            | "aten.bitwise_left_shift.Tensor"
            | "aten.bitwise_left_shift.Tensor_Scalar"
            | "aten.bitwise_right_shift.Tensor"
            | "aten.bitwise_right_shift.Tensor_Scalar"
            | "aten.where.self"
            | "aten.where.ScalarOther"
            | "aten.where.ScalarSelf"
            | "aten.where.Scalar"
            | "aten.masked_fill.Scalar"
            | "aten.masked_fill.Tensor"
            | "aten.masked_select.default"
            // Casting / alias / copy
            | "aten._to_copy.default"
            | "aten.to.dtype"
            | "aten.to.dtype_layout"
            | "aten.to.device"
            | "aten.to.other"
            | "aten.type_as.default"
            | "aten.clone.default"
            | "aten.alias.default"
            | "aten.detach.default"
            | "aten.detach_.default"
            | "aten.contiguous.default"
            | "aten.copy.default"
            | "aten.view_as_real.default"
            | "aten.view_as_real_copy.default"
            | "aten.view_as_complex.default"
            | "aten.view_as_complex_copy.default"
            // Linear algebra / matmul
            | "aten.mm.default"
            | "aten.bmm.default"
            | "aten.matmul.default"
            | "aten.mv.default"
            | "aten.dot.default"
            | "aten.addmm.default"
            | "aten.baddbmm.default"
            | "aten.t.default"
            | "aten.mT.default"
            | "aten.einsum.default"
            // Shape / view / slice / concat / split / indexing / scatter
            | "aten.view.default"
            | "aten._unsafe_view.default"
            | "aten.view_copy.default"
            | "aten.view_as.default"
            | "aten.reshape.default"
            | "aten.permute.default"
            | "aten.transpose.int"
            | "aten.squeeze.default"
            | "aten.squeeze.dim"
            | "aten.squeeze.dims"
            | "aten.unsqueeze.default"
            | "aten.expand.default"
            | "aten.expand_as.default"
            | "aten.broadcast_to.default"
            | "aten.flatten.using_ints"
            | "aten.unflatten.int"
            | "aten.repeat.default"
            | "aten.tile.default"
            | "aten.repeat_interleave.self_int"
            | "aten.cat.default"
            | "aten.concat.default"
            | "aten.concatenate.default"
            | "aten.stack.default"
            | "aten.hstack.default"
            | "aten.vstack.default"
            | "aten.split.Tensor"
            | "aten.split.default"
            | "aten.split_with_sizes.default"
            | "aten.unsafe_split.Tensor"
            | "aten.chunk.default"
            | "aten.unbind.int"
            | "aten.slice.Tensor"
            | "aten.select.int"
            | "aten.narrow.default"
            | "aten.flip.default"
            | "aten.roll.default"
            | "aten.tril.default"
            | "aten.triu.default"
            | "aten.nonzero.default"
            | "aten.index_select.default"
            | "aten.gather.default"
            | "aten.index.Tensor"
            | "aten._unsafe_index.Tensor"
            | "aten.slice_scatter.default"
            | "aten.select_scatter.default"
            | "aten.scatter.src"
            | "aten.scatter.value"
            | "aten.scatter_add.default"
            | "aten.scatter_reduce.two"
            | "aten.index_put.default"
            | "aten._unsafe_index_put.default"
            | "aten.index_copy.default"
            | "aten.atleast_1d.default"
            | "aten.atleast_2d.default"
            | "aten.atleast_3d.default"
            | "aten._local_scalar_dense.default"
            | "aten.item.default"
            // Reductions
            | "aten.sum.default"
            | "aten.sum.dim_IntList"
            | "aten.mean.default"
            | "aten.mean.dim"
            | "aten.prod.default"
            | "aten.prod.dim_int"
            | "aten.amax.default"
            | "aten.amin.default"
            | "aten.max.default"
            | "aten.max.dim"
            | "aten.min.default"
            | "aten.min.dim"
            | "aten.argmax.default"
            | "aten.argmin.default"
            | "aten.all.default"
            | "aten.all.dim"
            | "aten.all.dims"
            | "aten.any.default"
            | "aten.any.dim"
            | "aten.any.dims"
            | "aten._is_all_true.default"
            | "aten.logsumexp.default"
            | "aten.cumsum.default"
            | "aten.cumprod.default"
            | "aten.topk.default"
            | "aten.sort.default"
            | "aten.sort.stable"
            | "aten.var.default"
            | "aten.var.dim"
            | "aten.var.correction"
            | "aten.std.default"
            | "aten.std.dim"
            | "aten.std.correction"
            | "aten.var_mean.default"
            | "aten.var_mean.dim"
            | "aten.var_mean.correction"
            | "aten.std_mean.default"
            | "aten.std_mean.dim"
            | "aten.std_mean.correction"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    match target {
        // ── Arithmetic ──────────────────────────────────────────────────────
        "aten.add.Tensor" | "aten.add.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let alpha = opt_alpha_arg(ctx, 2)?;
            if is_complex_operand(ctx, &a) || is_complex_operand(ctx, &b) {
                let comp_dt = complex_component_dtype(ctx, &a, &b)?;
                let a_c = lift_to_complex(ctx, &a, comp_dt)?;
                let mut b_c = lift_to_complex(ctx, &b, comp_dt)?;
                if let Some(ref al) = alpha
                    && !alpha_is_one(al)
                {
                    let alpha_v = ctx.materialize_as(al, comp_dt)?;
                    b_c = ctx.builder.mul(b_c, alpha_v);
                }
                let out = ctx.builder.add(a_c, b_c);
                ctx.builder.mark_complex(out);
                return Ok(vec![out]);
            }
            let (a_v, mut b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            if dt == DataType::Bool {
                if let Some(ref al) = alpha {
                    if alpha_is_zero(al) {
                        return Ok(vec![ctx.builder.identity(a_v)]);
                    }
                    if let ScalarOrTensor::Tensor(al_t) = al {
                        let al_b = ctx.builder.cast(*al_t, DataType::Bool);
                        b_v = ctx.builder.and(b_v, al_b);
                    }
                }
                return Ok(vec![ctx.builder.or(a_v, b_v)]);
            }
            if let Some(ref al) = alpha
                && !alpha_is_one(al)
            {
                let alpha_v = ctx.materialize_as(al, dt)?;
                b_v = ctx.builder.mul(b_v, alpha_v);
            }
            Ok(vec![ctx.builder.add(a_v, b_v)])
        }
        "aten.sub.Tensor" | "aten.sub.Scalar" | "aten.subtract.Tensor" | "aten.subtract.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let alpha = opt_alpha_arg(ctx, 2)?;
            if is_complex_operand(ctx, &a) || is_complex_operand(ctx, &b) {
                let comp_dt = complex_component_dtype(ctx, &a, &b)?;
                let a_c = lift_to_complex(ctx, &a, comp_dt)?;
                let mut b_c = lift_to_complex(ctx, &b, comp_dt)?;
                if let Some(ref al) = alpha
                    && !alpha_is_one(al)
                {
                    let alpha_v = ctx.materialize_as(al, comp_dt)?;
                    b_c = ctx.builder.mul(b_c, alpha_v);
                }
                let out = ctx.builder.sub(a_c, b_c);
                ctx.builder.mark_complex(out);
                return Ok(vec![out]);
            }
            let (a_v, mut b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            if let Some(ref al) = alpha
                && !alpha_is_one(al)
            {
                let alpha_v = ctx.materialize_as(al, dt)?;
                b_v = ctx.builder.mul(b_v, alpha_v);
            }
            Ok(vec![ctx.builder.sub(a_v, b_v)])
        }
        "aten.rsub.Tensor" | "aten.rsub.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let alpha = opt_alpha_arg(ctx, 2)?;
            let (mut a_v, b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            if let Some(ref al) = alpha
                && !alpha_is_one(al)
            {
                let alpha_v = ctx.materialize_as(al, dt)?;
                a_v = ctx.builder.mul(a_v, alpha_v);
            }
            Ok(vec![ctx.builder.sub(b_v, a_v)])
        }
        "aten.mul.default"
        | "aten.mul.Tensor"
        | "aten.mul.Scalar"
        | "aten.multiply.Tensor"
        | "aten.multiply.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            if is_complex_operand(ctx, &a) || is_complex_operand(ctx, &b) {
                let comp_dt = complex_component_dtype(ctx, &a, &b)?;
                let a_c = lift_to_complex(ctx, &a, comp_dt)?;
                let b_c = lift_to_complex(ctx, &b, comp_dt)?;
                let zero_i = ctx.builder.const_i64_vec(&[0]);
                let one_i = ctx.builder.const_i64_vec(&[1]);
                let two_i = ctx.builder.const_i64_vec(&[2]);
                let last_ax = ctx.builder.const_i64_vec(&[-1]);
                let ar = ctx.builder.slice(a_c, zero_i, one_i, Some(last_ax), None);
                let ai = ctx.builder.slice(a_c, one_i, two_i, Some(last_ax), None);
                let br = ctx.builder.slice(b_c, zero_i, one_i, Some(last_ax), None);
                let bi = ctx.builder.slice(b_c, one_i, two_i, Some(last_ax), None);
                let ac = ctx.builder.mul(ar, br);
                let bd = ctx.builder.mul(ai, bi);
                let re = ctx.builder.sub(ac, bd);
                let ad = ctx.builder.mul(ar, bi);
                let bc = ctx.builder.mul(ai, br);
                let im = ctx.builder.add(ad, bc);
                let out = ctx.builder.concat(&[re, im], -1);
                ctx.builder.mark_complex(out);
                return Ok(vec![out]);
            }
            let (a_v, b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            if dt == DataType::Bool {
                return Ok(vec![ctx.builder.and(a_v, b_v)]);
            }
            Ok(vec![ctx.builder.mul(a_v, b_v)])
        }
        "aten.div.Tensor"
        | "aten.div.Scalar"
        | "aten.true_divide.Tensor"
        | "aten.true_divide.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (a_v, b_v, _) = ctx.promote_pair_values(&a, &b, PromotionKind::TrueDiv)?;
            Ok(vec![ctx.builder.div(a_v, b_v)])
        }
        "aten.div.Tensor_mode" | "aten.div.Scalar_mode" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let mode = ctx.opt_str_arg("rounding_mode", 2)?;
            match mode {
                None => {
                    let (a_v, b_v, _) = ctx.promote_pair_values(&a, &b, PromotionKind::TrueDiv)?;
                    Ok(vec![ctx.builder.div(a_v, b_v)])
                }
                Some("trunc") => {
                    let (a_v, b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
                    if dt.is_float() {
                        let q = ctx.builder.div(a_v, b_v);
                        let zero = ctx.builder.const_scalar(0.0, dt)?;
                        let neg = ctx.builder.less(q, zero);
                        let fl = ctx.builder.floor(q);
                        let cl = ctx.builder.ceil(q);
                        Ok(vec![ctx.builder.where_op(neg, cl, fl)])
                    } else {
                        Ok(vec![ctx.builder.div(a_v, b_v)])
                    }
                }
                Some("floor") => emit_floor_div(ctx, &a, &b),
                Some(other) => Err(ctx.err(format!("unsupported div rounding_mode '{other}'"))),
            }
        }
        "aten.floor_divide.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            emit_floor_div(ctx, &a, &b)
        }
        "aten.remainder.Tensor" | "aten.remainder.Scalar" | "aten.remainder.Scalar_Tensor" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (a_v, b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            if dt.is_float() {
                // PyTorch float remainder via native Mod(fmod=1) + divisor adjustment when
                // remainder is nonzero and has opposite sign from divisor.
                let r = ctx.builder.emit1(
                    "Mod",
                    vec![Some(a_v), Some(b_v)],
                    dt,
                    vec![("fmod", Attribute::Int(1))],
                );
                let zero = ctx.builder.const_scalar(0.0, dt)?;
                let r_eq_0 = ctx.builder.equal(r, zero);
                let r_nz = ctx.builder.not(r_eq_0);
                let r_lt_0 = ctx.builder.less(r, zero);
                let b_lt_0 = ctx.builder.less(b_v, zero);
                let diff_sign = ctx.builder.xor(r_lt_0, b_lt_0);
                let adjust = ctx.builder.and(r_nz, diff_sign);
                let r_plus_b = ctx.builder.add(r, b_v);
                Ok(vec![ctx.builder.where_op(adjust, r_plus_b, r)])
            } else {
                Ok(vec![ctx.builder.emit1(
                    "Mod",
                    vec![Some(a_v), Some(b_v)],
                    dt,
                    vec![("fmod", Attribute::Int(0))],
                )])
            }
        }
        "aten.fmod.Tensor" | "aten.fmod.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (a_v, b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(vec![ctx.builder.emit1(
                "Mod",
                vec![Some(a_v), Some(b_v)],
                dt,
                vec![("fmod", Attribute::Int(1))],
            )])
        }
        "aten.pow.Tensor_Tensor" | "aten.pow.Tensor_Scalar" | "aten.pow.Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("exponent", 1)?;
            let (a_v, b_v, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(vec![ctx.builder.pow(a_v, b_v)])
        }
        "aten.neg.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let is_c = ctx.builder.is_complex(x);
            let out = ctx.builder.neg(x);
            if is_c {
                ctx.builder.mark_complex(out);
            }
            Ok(vec![out])
        }
        "aten.abs.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![ctx.builder.abs(x)])
        }
        "aten.sqrt.default" => unary_float(ctx, "Sqrt"),
        "aten.rsqrt.default" => {
            let x = unary_float(ctx, "Sqrt")?[0];
            Ok(vec![ctx.builder.reciprocal(x)])
        }
        "aten.exp.default" => unary_float(ctx, "Exp"),
        "aten.exp2.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let xf = ensure_float(ctx, x);
            let dt = ctx.builder.dtype(xf);
            let two = ctx.builder.const_scalar(2.0, dt)?;
            Ok(vec![ctx.builder.pow(two, xf)])
        }
        "aten.expm1.default" => unary_float(ctx, "Expm1"),
        "aten.log.default" => unary_float(ctx, "Log"),
        "aten.log2.default" => {
            let l = unary_float(ctx, "Log")?[0];
            let dt = ctx.builder.dtype(l);
            let ln2 = ctx.builder.const_scalar(std::f64::consts::LN_2, dt)?;
            Ok(vec![ctx.builder.div(l, ln2)])
        }
        "aten.log10.default" => {
            let l = unary_float(ctx, "Log")?[0];
            let dt = ctx.builder.dtype(l);
            let ln10 = ctx.builder.const_scalar(std::f64::consts::LN_10, dt)?;
            Ok(vec![ctx.builder.div(l, ln10)])
        }
        "aten.log1p.default" => unary_float(ctx, "Log1p"),
        "aten.logaddexp.default" | "aten.logaddexp2.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (a_v, b_v, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
            let m = ctx.builder.max2(a_v, b_v);
            let ab_diff = ctx.builder.sub(a_v, b_v);
            let abs_diff = ctx.builder.abs(ab_diff);
            let diff = ctx.builder.neg(abs_diff);
            let one = ctx.builder.const_scalar(1.0, dt)?;
            if target == "aten.logaddexp.default" {
                let e = ctx.builder.exp(diff);
                let one_e = ctx.builder.add(one, e);
                let l = ctx.builder.log(one_e);
                Ok(vec![ctx.builder.add(m, l)])
            } else {
                let two = ctx.builder.const_scalar(2.0, dt)?;
                let ln2 = ctx.builder.const_scalar(std::f64::consts::LN_2, dt)?;
                let p = ctx.builder.pow(two, diff);
                let one_p = ctx.builder.add(one, p);
                let log_p = ctx.builder.log(one_p);
                let l = ctx.builder.div(log_p, ln2);
                Ok(vec![ctx.builder.add(m, l)])
            }
        }
        "aten.reciprocal.default" => unary_float(ctx, "Reciprocal"),
        "aten.sin.default" => unary_float(ctx, "Sin"),
        "aten.cos.default" => unary_float(ctx, "Cos"),
        "aten.tan.default" => unary_float(ctx, "Tan"),
        "aten.sinh.default" => unary_float(ctx, "Sinh"),
        "aten.cosh.default" => unary_float(ctx, "Cosh"),
        "aten.tanh.default" => unary_float(ctx, "Tanh"),
        "aten.asin.default" => unary_float(ctx, "Asin"),
        "aten.acos.default" => unary_float(ctx, "Acos"),
        "aten.atan.default" => unary_float(ctx, "Atan"),
        "aten.atan2.default" => {
            let y = ctx.scalar_or_tensor_arg("self", 0)?;
            let x = ctx.scalar_or_tensor_arg("other", 1)?;
            let (yv, xv, dt) = ctx.promote_pair_values(&y, &x, PromotionKind::IntToFloat)?;
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let pi = ctx.builder.const_scalar(std::f64::consts::PI, dt)?;
            let half_pi = ctx.builder.const_scalar(std::f64::consts::FRAC_PI_2, dt)?;
            let neg_half_pi = ctx.builder.const_scalar(-std::f64::consts::FRAC_PI_2, dt)?;
            let ratio = ctx.builder.div(yv, xv);
            let base = ctx.builder.emit1("Atan", vec![Some(ratio)], dt, Vec::new());
            let x_gt_0 = ctx.builder.greater(xv, zero);
            let x_lt_0 = ctx.builder.less(xv, zero);
            let y_ge_0 = ctx.builder.greater_or_equal(yv, zero);
            let y_gt_0 = ctx.builder.greater(yv, zero);
            let y_lt_0 = ctx.builder.less(yv, zero);
            let base_plus = ctx.builder.add(base, pi);
            let base_minus = ctx.builder.sub(base, pi);
            let q2_or_q3 = ctx.builder.where_op(y_ge_0, base_plus, base_minus);
            let y_neg_sel = ctx.builder.where_op(y_lt_0, neg_half_pi, zero);
            let x_eq_0 = ctx.builder.where_op(y_gt_0, half_pi, y_neg_sel);
            let non_pos = ctx.builder.where_op(x_lt_0, q2_or_q3, x_eq_0);
            let out = ctx.builder.where_op(x_gt_0, base, non_pos);
            Ok(vec![out])
        }
        "aten.asinh.default" => unary_float(ctx, "Asinh"),
        "aten.acosh.default" => unary_float(ctx, "Acosh"),
        "aten.atanh.default" => unary_float(ctx, "Atanh"),
        "aten.erf.default" => unary_float(ctx, "Erf"),
        "aten.ceil.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![if ctx.builder.dtype(x).is_float() {
                ctx.builder.ceil(x)
            } else {
                ctx.builder.identity(x)
            }])
        }
        "aten.floor.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![if ctx.builder.dtype(x).is_float() {
                ctx.builder.floor(x)
            } else {
                ctx.builder.identity(x)
            }])
        }
        "aten.round.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![if ctx.builder.dtype(x).is_float() {
                ctx.builder.round(x)
            } else {
                ctx.builder.identity(x)
            }])
        }
        "aten.trunc.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            if !dt.is_float() {
                return Ok(vec![ctx.builder.identity(x)]);
            }
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let neg = ctx.builder.less(x, zero);
            let cl = ctx.builder.ceil(x);
            let fl = ctx.builder.floor(x);
            Ok(vec![ctx.builder.where_op(neg, cl, fl)])
        }
        "aten.frac.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let neg = ctx.builder.less(x, zero);
            let cl = ctx.builder.ceil(x);
            let fl = ctx.builder.floor(x);
            let tr = ctx.builder.where_op(neg, cl, fl);
            Ok(vec![ctx.builder.sub(x, tr)])
        }
        "aten.sign.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "Sign",
                vec![Some(x)],
                dt,
                Vec::new(),
            )])
        }
        "aten.signbit.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            Ok(vec![ctx.builder.less(x, zero)])
        }
        "aten.clamp.default" | "aten.clamp.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let min_v = match ctx.find_arg("min", 1) {
                None | Some(crate::schema::Argument::AsNone(_)) => None,
                Some(a) => {
                    let st = ctx.arg_to_scalar_or_tensor(a, "min")?;
                    Some(ctx.materialize_as(&st, dt)?)
                }
            };
            let max_v = match ctx.find_arg("max", 2) {
                None | Some(crate::schema::Argument::AsNone(_)) => None,
                Some(a) => {
                    let st = ctx.arg_to_scalar_or_tensor(a, "max")?;
                    Some(ctx.materialize_as(&st, dt)?)
                }
            };
            let mut out = x;
            if let Some(lo) = min_v {
                out = ctx.builder.max2(out, lo);
            }
            if let Some(hi) = max_v {
                out = ctx.builder.min2(out, hi);
            }
            Ok(vec![out])
        }
        "aten.clamp_min.default" | "aten.clamp_min.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let min_st = ctx.scalar_or_tensor_arg("min", 1)?;
            let lo = ctx.materialize_as(&min_st, dt)?;
            Ok(vec![ctx.builder.max2(x, lo)])
        }
        "aten.clamp_max.default" | "aten.clamp_max.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let max_st = ctx.scalar_or_tensor_arg("max", 1)?;
            let hi = ctx.materialize_as(&max_st, dt)?;
            Ok(vec![ctx.builder.min2(x, hi)])
        }
        "aten.maximum.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(vec![ctx.builder.max2(av, bv)])
        }
        "aten.minimum.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(vec![ctx.builder.min2(av, bv)])
        }
        "aten.addcmul.default" => {
            let self_t = ctx.tensor_arg("self", 0)?;
            let t1 = ctx.tensor_arg("tensor1", 1)?;
            let t2 = ctx.tensor_arg("tensor2", 2)?;
            let val = ctx.float_arg("value", 3, Some(1.0))?;
            let dt = ctx.builder.dtype(self_t);
            let t1 = ctx.builder.cast(t1, dt);
            let t2 = ctx.builder.cast(t2, dt);
            let prod = ctx.builder.mul(t1, t2);
            let scaled = if (val - 1.0).abs() > f64::EPSILON {
                let c = ctx.builder.const_scalar(val, dt)?;
                ctx.builder.mul(prod, c)
            } else {
                prod
            };
            Ok(vec![ctx.builder.add(self_t, scaled)])
        }
        "aten.addcdiv.default" => {
            let self_t = ctx.tensor_arg("self", 0)?;
            let t1 = ctx.tensor_arg("tensor1", 1)?;
            let t2 = ctx.tensor_arg("tensor2", 2)?;
            let val = ctx.float_arg("value", 3, Some(1.0))?;
            let dt = ctx.builder.dtype(self_t);
            let t1 = ctx.builder.cast(t1, dt);
            let t2 = ctx.builder.cast(t2, dt);
            let quot = ctx.builder.div(t1, t2);
            let scaled = if (val - 1.0).abs() > f64::EPSILON {
                let c = ctx.builder.const_scalar(val, dt)?;
                ctx.builder.mul(quot, c)
            } else {
                quot
            };
            Ok(vec![ctx.builder.add(self_t, scaled)])
        }
        "aten.lerp.Tensor" | "aten.lerp.Scalar" => {
            let start = ctx.tensor_arg("self", 0)?;
            let end = ctx.tensor_arg("end", 1)?;
            let weight = ctx.scalar_or_tensor_arg("weight", 2)?;
            let dt = ctx.builder.dtype(start);
            let end = ctx.builder.cast(end, dt);
            let w = ctx.materialize_as(&weight, dt)?;
            let diff = ctx.builder.sub(end, start);
            let delta = ctx.builder.mul(w, diff);
            Ok(vec![ctx.builder.add(start, delta)])
        }
        "aten.rad2deg.default" => {
            let raw = ctx.tensor_arg("self", 0)?;
            let x = ensure_float(ctx, raw);
            let dt = ctx.builder.dtype(x);
            let f = ctx.builder.const_scalar(180.0 / std::f64::consts::PI, dt)?;
            Ok(vec![ctx.builder.mul(x, f)])
        }
        "aten.deg2rad.default" => {
            let raw = ctx.tensor_arg("self", 0)?;
            let x = ensure_float(ctx, raw);
            let dt = ctx.builder.dtype(x);
            let f = ctx.builder.const_scalar(std::f64::consts::PI / 180.0, dt)?;
            Ok(vec![ctx.builder.mul(x, f)])
        }
        "aten.logit.default" => {
            let raw = ctx.tensor_arg("self", 0)?;
            let mut x = ensure_float(ctx, raw);
            let dt = ctx.builder.dtype(x);
            if let Some(eps) = ctx.opt_float_arg("eps", 1)? {
                let lo = ctx.builder.const_scalar(eps, dt)?;
                let hi = ctx.builder.const_scalar(1.0 - eps, dt)?;
                x = ctx.builder.clip(x, Some(lo), Some(hi));
            }
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let denom = ctx.builder.sub(one, x);
            let ratio = ctx.builder.div(x, denom);
            Ok(vec![ctx.builder.log(ratio)])
        }
        "aten.isnan.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if !ctx.builder.dtype(x).is_float() {
                let shape = ctx.builder.shape(x, None, None);
                return Ok(vec![ctx.builder.constant_of_shape(
                    shape,
                    0.0,
                    DataType::Bool,
                )?]);
            }
            Ok(vec![ctx.builder.emit1(
                "IsNaN",
                vec![Some(x)],
                DataType::Bool,
                Vec::new(),
            )])
        }
        "aten.isinf.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if !ctx.builder.dtype(x).is_float() {
                let shape = ctx.builder.shape(x, None, None);
                return Ok(vec![ctx.builder.constant_of_shape(
                    shape,
                    0.0,
                    DataType::Bool,
                )?]);
            }
            Ok(vec![ctx.builder.emit1(
                "IsInf",
                vec![Some(x)],
                DataType::Bool,
                Vec::new(),
            )])
        }
        "aten.isposinf.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if !ctx.builder.dtype(x).is_float() {
                let shape = ctx.builder.shape(x, None, None);
                return Ok(vec![ctx.builder.constant_of_shape(
                    shape,
                    0.0,
                    DataType::Bool,
                )?]);
            }
            Ok(vec![ctx.builder.emit1(
                "IsInf",
                vec![Some(x)],
                DataType::Bool,
                vec![
                    ("detect_negative", Attribute::Int(0)),
                    ("detect_positive", Attribute::Int(1)),
                ],
            )])
        }
        "aten.isneginf.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if !ctx.builder.dtype(x).is_float() {
                let shape = ctx.builder.shape(x, None, None);
                return Ok(vec![ctx.builder.constant_of_shape(
                    shape,
                    0.0,
                    DataType::Bool,
                )?]);
            }
            Ok(vec![ctx.builder.emit1(
                "IsInf",
                vec![Some(x)],
                DataType::Bool,
                vec![
                    ("detect_negative", Attribute::Int(1)),
                    ("detect_positive", Attribute::Int(0)),
                ],
            )])
        }
        "aten.isfinite.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            if !ctx.builder.dtype(x).is_float() {
                let shape = ctx.builder.shape(x, None, None);
                return Ok(vec![ctx.builder.constant_of_shape(
                    shape,
                    1.0,
                    DataType::Bool,
                )?]);
            }
            let nan = ctx
                .builder
                .emit1("IsNaN", vec![Some(x)], DataType::Bool, Vec::new());
            let inf = ctx
                .builder
                .emit1("IsInf", vec![Some(x)], DataType::Bool, Vec::new());
            let bad = ctx.builder.or(nan, inf);
            Ok(vec![ctx.builder.not(bad)])
        }

        // ── Comparisons, logic, bitwise ─────────────────────────────────────
        "aten.eq.default" | "aten.eq.Tensor" | "aten.eq.Scalar" => cmp_op(ctx, "Equal", false),
        "aten.ne.default" | "aten.ne.Tensor" | "aten.ne.Scalar" => cmp_op(ctx, "Equal", true),
        "aten.lt.Tensor" | "aten.lt.Scalar" | "aten.less.Tensor" => cmp_op(ctx, "Less", false),
        "aten.le.Tensor" | "aten.le.Scalar" | "aten.less_equal.Tensor" => {
            cmp_op(ctx, "LessOrEqual", false)
        }
        "aten.gt.Tensor" | "aten.gt.Scalar" | "aten.greater.Tensor" => {
            cmp_op(ctx, "Greater", false)
        }
        "aten.ge.Tensor" | "aten.ge.Scalar" | "aten.greater_equal.Tensor" => {
            cmp_op(ctx, "GreaterOrEqual", false)
        }
        "aten.logical_and.default" => {
            let a_raw = ctx.tensor_arg("self", 0)?;
            let b_raw = ctx.tensor_arg("other", 1)?;
            let a = ctx.builder.cast(a_raw, DataType::Bool);
            let b = ctx.builder.cast(b_raw, DataType::Bool);
            Ok(vec![ctx.builder.and(a, b)])
        }
        "aten.logical_or.default" => {
            let a_raw = ctx.tensor_arg("self", 0)?;
            let b_raw = ctx.tensor_arg("other", 1)?;
            let a = ctx.builder.cast(a_raw, DataType::Bool);
            let b = ctx.builder.cast(b_raw, DataType::Bool);
            Ok(vec![ctx.builder.or(a, b)])
        }
        "aten.logical_xor.default" => {
            let a_raw = ctx.tensor_arg("self", 0)?;
            let b_raw = ctx.tensor_arg("other", 1)?;
            let a = ctx.builder.cast(a_raw, DataType::Bool);
            let b = ctx.builder.cast(b_raw, DataType::Bool);
            Ok(vec![ctx.builder.xor(a, b)])
        }
        "aten.logical_not.default" => {
            let a_raw = ctx.tensor_arg("self", 0)?;
            let a = ctx.builder.cast(a_raw, DataType::Bool);
            Ok(vec![ctx.builder.not(a)])
        }
        "aten.bitwise_and.Tensor"
        | "aten.bitwise_and.Scalar"
        | "aten.bitwise_and.Scalar_Tensor" => bitwise_bin(ctx, "And", "BitwiseAnd"),
        "aten.bitwise_or.Tensor" | "aten.bitwise_or.Scalar" | "aten.bitwise_or.Scalar_Tensor" => {
            bitwise_bin(ctx, "Or", "BitwiseOr")
        }
        "aten.bitwise_xor.Tensor"
        | "aten.bitwise_xor.Scalar"
        | "aten.bitwise_xor.Scalar_Tensor" => bitwise_bin(ctx, "Xor", "BitwiseXor"),
        "aten.bitwise_not.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            if dt == DataType::Bool {
                Ok(vec![ctx.builder.not(x)])
            } else {
                Ok(vec![ctx.builder.emit1(
                    "BitwiseNot",
                    vec![Some(x)],
                    dt,
                    Vec::new(),
                )])
            }
        }
        "aten.bitwise_left_shift.Tensor" | "aten.bitwise_left_shift.Tensor_Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            Ok(vec![ctx.builder.emit1(
                "BitShift",
                vec![Some(av), Some(bv)],
                dt,
                vec![("direction", Attribute::String(b"LEFT".to_vec()))],
            )])
        }
        "aten.bitwise_right_shift.Tensor" | "aten.bitwise_right_shift.Tensor_Scalar" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("other", 1)?;
            let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            Ok(vec![ctx.builder.emit1(
                "BitShift",
                vec![Some(av), Some(bv)],
                dt,
                vec![("direction", Attribute::String(b"RIGHT".to_vec()))],
            )])
        }
        "aten.where.self"
        | "aten.where.ScalarOther"
        | "aten.where.ScalarSelf"
        | "aten.where.Scalar" => {
            let cond_raw = ctx.tensor_arg("condition", 0)?;
            let cond = ctx.builder.cast(cond_raw, DataType::Bool);
            let x = ctx.scalar_or_tensor_arg("self", 1)?;
            let y = ctx.scalar_or_tensor_arg("other", 2)?;
            let (xv, yv, _) = ctx.promote_pair_values(&x, &y, PromotionKind::CommonDtype)?;
            Ok(vec![ctx.builder.where_op(cond, xv, yv)])
        }
        "aten.masked_fill.Scalar" | "aten.masked_fill.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let mask_raw = ctx.tensor_arg("mask", 1)?;
            let mask = ctx.builder.cast(mask_raw, DataType::Bool);
            let val = ctx.scalar_or_tensor_arg("value", 2)?;
            let dt = ctx.builder.dtype(x);
            let val_t = ctx.materialize_as(&val, dt)?;
            Ok(vec![ctx.builder.where_op(mask, val_t, x)])
        }
        "aten.masked_select.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let mask_raw = ctx.tensor_arg("mask", 1)?;
            let mask = ctx.builder.cast(mask_raw, DataType::Bool);
            // Broadcast x and mask to a common shape, flatten both, then Compress.
            let m_shape = ctx.builder.shape(mask, None, None);
            let x_shape = ctx.builder.shape(x, None, None);
            let ones_x = ctx
                .builder
                .constant_of_shape(x_shape, 1.0, DataType::Bool)?;
            let ones_m = ctx
                .builder
                .constant_of_shape(m_shape, 1.0, DataType::Bool)?;
            let b_and = ctx.builder.and(ones_x, ones_m);
            let b_shape = ctx.builder.shape(b_and, None, None);
            let x_b = ctx.builder.expand(x, b_shape);
            let m_b = ctx.builder.expand(mask, b_shape);
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            let x_flat = ctx.builder.reshape(x_b, neg1, false);
            let m_flat = ctx.builder.reshape(m_b, neg1, false);
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "Compress",
                vec![Some(x_flat), Some(m_flat)],
                dt,
                vec![("axis", Attribute::Int(0))],
            )])
        }

        // ── Casting / alias / copy ──────────────────────────────────────────
        "aten._to_copy.default" | "aten.to.dtype" | "aten.to.dtype_layout" | "aten.to.device" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dtype = ctx
                .find_named("dtype")
                .and_then(|_| ctx.opt_dtype_arg("dtype", 1).ok().flatten())
                .or_else(|| {
                    if target == "aten.to.dtype" {
                        ctx.opt_dtype_arg("dtype", 1).ok().flatten()
                    } else {
                        None
                    }
                });
            Ok(vec![match dtype {
                Some(dt) => ctx.builder.cast(x, dt),
                None => ctx.builder.identity(x),
            }])
        }
        "aten.to.other" | "aten.type_as.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let other = ctx.tensor_arg("other", 1)?;
            Ok(vec![ctx.builder.cast_like(x, other)])
        }
        "aten.clone.default"
        | "aten.alias.default"
        | "aten.detach.default"
        | "aten.detach_.default"
        | "aten.contiguous.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![ctx.builder.identity(x)])
        }
        "aten.copy.default" => {
            let dst = ctx.tensor_arg("self", 0)?;
            let src = ctx.tensor_arg("src", 1)?;
            let dst_complex = ctx.builder.is_complex(dst);
            let src_complex = ctx.builder.is_complex(src);
            if !dst_complex && src_complex {
                return Err(ctx.err(
                    "aten.copy from complex tensor to real tensor discards the imaginary part; \
                     extract the real component explicitly via `torch.real()` before copying",
                ));
            }
            let src_ready = if dst_complex && !src_complex {
                let comp_dt = ctx.builder.dtype(dst);
                lift_to_complex(ctx, &ScalarOrTensor::Tensor(src), comp_dt)?
            } else {
                ctx.builder.cast_like(src, dst)
            };
            let dst_shape = ctx.builder.shape(dst, None, None);
            let out = ctx.builder.expand(src_ready, dst_shape);
            if dst_complex {
                ctx.builder.mark_complex(out);
            }
            Ok(vec![out])
        }
        "aten.view_as_real.default" | "aten.view_as_real_copy.default" => {
            // Already represented as `[..., 2]` real tensor in ONNX IR!
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![ctx.builder.identity(x)])
        }
        "aten.view_as_complex.default" | "aten.view_as_complex_copy.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out = ctx.builder.identity(x);
            ctx.builder.mark_complex(out);
            Ok(vec![out])
        }

        // ── Matmul & linear algebra ─────────────────────────────────────────
        "aten.mm.default" | "aten.bmm.default" | "aten.matmul.default" => {
            let a = ctx.tensor_arg("self", 0)?;
            let b = ctx
                .tensor_arg("mat2", 1)
                .or_else(|_| ctx.tensor_arg("other", 1))?;
            let (av, bv, _) = ctx.promote_pair_values(
                &ScalarOrTensor::Tensor(a),
                &ScalarOrTensor::Tensor(b),
                PromotionKind::Default,
            )?;
            Ok(vec![ctx.builder.matmul(av, bv)])
        }
        "aten.mv.default" | "aten.dot.default" => {
            let a = ctx.tensor_arg("self", 0)?;
            let b = ctx
                .tensor_arg("vec", 1)
                .or_else(|_| ctx.tensor_arg("tensor", 1))?;
            Ok(vec![ctx.builder.matmul(a, b)])
        }
        "aten.addmm.default" => {
            let input = ctx.tensor_arg("self", 0)?;
            let mat1 = ctx.tensor_arg("mat1", 1)?;
            let mat2 = ctx.tensor_arg("mat2", 2)?;
            let beta = ctx.float_arg("beta", 3, Some(1.0))?;
            let alpha = ctx.float_arg("alpha", 4, Some(1.0))?;
            let dt = ctx.builder.dtype(mat1);
            let input = ctx.builder.cast(input, dt);
            let mat2 = ctx.builder.cast(mat2, dt);
            Ok(vec![ctx.builder.gemm(
                mat1,
                mat2,
                Some(input),
                alpha as f32,
                beta as f32,
                false,
                false,
            )])
        }
        "aten.baddbmm.default" => {
            let input = ctx.tensor_arg("self", 0)?;
            let b1 = ctx.tensor_arg("batch1", 1)?;
            let b2 = ctx.tensor_arg("batch2", 2)?;
            let beta = ctx.float_arg("beta", 3, Some(1.0))?;
            let alpha = ctx.float_arg("alpha", 4, Some(1.0))?;
            let dt = ctx.builder.dtype(b1);
            let b2_cast = ctx.builder.cast(b2, dt);
            let mut mm = ctx.builder.matmul(b1, b2_cast);
            if (alpha - 1.0).abs() > f64::EPSILON {
                let a = ctx.builder.const_scalar(alpha, dt)?;
                mm = ctx.builder.mul(mm, a);
            }
            if beta == 0.0 {
                Ok(vec![mm])
            } else {
                let mut inp = ctx.builder.cast(input, dt);
                if (beta - 1.0).abs() > f64::EPSILON {
                    let b = ctx.builder.const_scalar(beta, dt)?;
                    inp = ctx.builder.mul(inp, b);
                }
                Ok(vec![ctx.builder.add(inp, mm)])
            }
        }
        "aten.t.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            match ctx.builder.rank(x) {
                Some(0) | Some(1) => Ok(vec![ctx.builder.identity(x)]),
                _ => Ok(vec![ctx.builder.transpose(x, vec![1, 0])]),
            }
        }
        "aten.mT.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("aten.mT requires known input rank"))?;
            if rank < 2 {
                return Err(ctx.err(format!("aten.mT requires rank >= 2, got {rank}")));
            }
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            perm.swap(rank - 2, rank - 1);
            Ok(vec![ctx.builder.transpose(x, perm)])
        }
        "aten.einsum.default" => {
            let eq = ctx
                .opt_str_arg("equation", 0)?
                .ok_or_else(|| ctx.err("aten.einsum requires equation string"))?;
            let tensors = ctx.tensor_list_arg("tensors", 1)?;
            let dt = tensors
                .first()
                .map(|&v| ctx.builder.dtype(v))
                .unwrap_or(DataType::Float32);
            Ok(vec![ctx.builder.emit1(
                "Einsum",
                tensors.into_iter().map(Some).collect(),
                dt,
                vec![("equation", Attribute::String(eq.as_bytes().to_vec()))],
            )])
        }

        // ── Shape / view / slice / concat / split / indexing / scatter ─────
        "aten.view.default"
        | "aten._unsafe_view.default"
        | "aten.view_copy.default"
        | "aten.reshape.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let shape_elems = ctx
                .symints_arg("size", 1)
                .or_else(|_| ctx.symints_arg("shape", 1))?;
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            Ok(vec![ctx.builder.reshape(x, shape, true)])
        }
        "aten.view_as.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let other = ctx.tensor_arg("other", 1)?;
            let shape = ctx.builder.shape(other, None, None);
            Ok(vec![ctx.builder.reshape(x, shape, true)])
        }
        "aten.permute.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx
                .opt_ints_arg("dims", 1)?
                .ok_or_else(|| ctx.err("aten.permute requires dims list"))?;
            let rank = dims.len();
            let norm: Vec<i64> = dims
                .into_iter()
                .map(|d| if d < 0 { d + rank as i64 } else { d })
                .collect();
            Ok(vec![ctx.builder.transpose(x, norm)])
        }
        "aten.transpose.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let d0 = ctx.int_arg("dim0", 1, None)?;
            let d1 = ctx.int_arg("dim1", 2, None)?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("aten.transpose.int requires known input rank"))?;
            let a0 = ctx.normalize_axis(d0, rank)? as usize;
            let a1 = ctx.normalize_axis(d1, rank)? as usize;
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            perm.swap(a0, a1);
            Ok(vec![ctx.builder.transpose(x, perm)])
        }
        "aten.squeeze.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![ctx.builder.squeeze(x, None)])
        }
        "aten.squeeze.dim" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            // PyTorch squeeze(dim) is a no-op if dim size != 1; check static shape if known.
            if let Some(shape) = ctx.builder.known_shape(x)
                && let Ok(norm) = ctx.normalize_axis(dim, shape.len())
                && let Some(size) = shape[norm as usize].as_static()
                && size != 1
            {
                return Ok(vec![ctx.builder.identity(x)]);
            }
            let axes = ctx.builder.const_i64_vec(&[dim]);
            Ok(vec![ctx.builder.squeeze(x, Some(axes))])
        }
        "aten.squeeze.dims" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.unwrap_or_default();
            if dims.is_empty() {
                return Ok(vec![ctx.builder.identity(x)]);
            }
            let filtered: Vec<i64> = if let Some(shape) = ctx.builder.known_shape(x) {
                dims.into_iter()
                    .filter(|&d| {
                        ctx.normalize_axis(d, shape.len())
                            .ok()
                            .and_then(|n| shape[n as usize].as_static())
                            != Some(0)
                            && ctx
                                .normalize_axis(d, shape.len())
                                .ok()
                                .and_then(|n| shape[n as usize].as_static())
                                .is_none_or(|s| s == 1)
                    })
                    .collect()
            } else {
                dims
            };
            if filtered.is_empty() {
                Ok(vec![ctx.builder.identity(x)])
            } else {
                let axes = ctx.builder.const_i64_vec(&filtered);
                Ok(vec![ctx.builder.squeeze(x, Some(axes))])
            }
        }
        "aten.unsqueeze.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            Ok(vec![ctx.builder.unsqueeze(x, &[dim])])
        }
        "aten.expand.default" | "aten.broadcast_to.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let size = ctx.symints_arg("size", 1)?;
            // PyTorch expand allows -1 to keep the original dimension extent!
            let in_rank = ctx.builder.rank(x);
            let out_rank = size.len();
            let resolved: Vec<ShapeElement> = size
                .into_iter()
                .enumerate()
                .map(|(i, elem)| match elem {
                    ShapeElement::Static(-1) => {
                        if let Some(r) = in_rank {
                            let src_axis = i as i64 - (out_rank as i64 - r as i64);
                            let d = ctx.builder.shape(x, Some(src_axis), Some(src_axis + 1));
                            ShapeElement::Dynamic(d)
                        } else {
                            ShapeElement::Static(1)
                        }
                    }
                    other => other,
                })
                .collect();
            let shape = ctx.builder.build_shape_tensor(&resolved);
            Ok(vec![ctx.builder.expand(x, shape)])
        }
        "aten.expand_as.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let other = ctx.tensor_arg("other", 1)?;
            let shape = ctx.builder.shape(other, None, None);
            Ok(vec![ctx.builder.expand(x, shape)])
        }
        "aten.flatten.using_ints" => {
            let x = ctx.tensor_arg("self", 0)?;
            let start_dim = ctx.int_arg("start_dim", 1, Some(0))?;
            let end_dim = ctx.int_arg("end_dim", 2, Some(-1))?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("aten.flatten requires known input rank"))?;
            if rank == 0 {
                let one = ctx.builder.const_i64_vec(&[1]);
                return Ok(vec![ctx.builder.reshape(x, one, true)]);
            }
            let s = ctx.normalize_axis(start_dim, rank)?;
            let e = ctx.normalize_axis(end_dim, rank)?;
            if s > e {
                return Err(ctx.err(format!(
                    "aten.flatten start_dim ({start_dim} -> {s}) cannot exceed end_dim ({end_dim} -> {e})"
                )));
            }
            if s == e {
                return Ok(vec![ctx.builder.identity(x)]);
            }
            // Explicitly multiply collapsed extents instead of `-1` so zero-sized outer
            // dimensions (e.g. [0, 2, 3] flattened over dims 1..=2 -> [0, 6]) work with allowzero=1.
            let mut parts = Vec::new();
            if s > 0 {
                parts.push(ctx.builder.shape(x, Some(0), Some(s)));
            }
            let collapsed_dims = ctx.builder.shape(x, Some(s), Some(e + 1));
            let zero_ax = ctx.builder.const_i64_vec(&[0]);
            let collapsed_prod =
                ctx.builder
                    .reduce("ReduceProd", collapsed_dims, Some(zero_ax), true, false);
            parts.push(collapsed_prod);
            if (e as usize) + 1 < rank {
                parts.push(ctx.builder.shape(x, Some(e + 1), None));
            }
            let target_shape = if parts.len() == 1 {
                parts[0]
            } else {
                ctx.builder.concat(&parts, 0)
            };
            Ok(vec![ctx.builder.reshape(x, target_shape, true)])
        }
        "aten.unflatten.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let sizes = ctx.symints_arg("sizes", 2)?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("aten.unflatten requires known input rank"))?;
            let d = ctx.normalize_axis(dim, rank)?;
            let mut parts = Vec::new();
            if d > 0 {
                parts.push(ctx.builder.shape(x, Some(0), Some(d)));
            }
            parts.push(ctx.builder.build_shape_tensor(&sizes));
            if (d as usize) + 1 < rank {
                parts.push(ctx.builder.shape(x, Some(d + 1), None));
            }
            let target_shape = if parts.len() == 1 {
                parts[0]
            } else {
                ctx.builder.concat(&parts, 0)
            };
            Ok(vec![ctx.builder.reshape(x, target_shape, true)])
        }
        "aten.repeat.default" | "aten.tile.default" => {
            let mut x = ctx.tensor_arg("self", 0)?;
            let reps = ctx
                .symints_arg("repeats", 1)
                .or_else(|_| ctx.symints_arg("dims", 1))?;
            if let Some(rank) = ctx.builder.rank(x)
                && reps.len() > rank
            {
                let extra: Vec<i64> = (0..(reps.len() - rank) as i64).collect();
                x = ctx.builder.unsqueeze(x, &extra);
            }
            let rep_t = ctx.builder.build_shape_tensor(&reps);
            Ok(vec![ctx.builder.tile(x, rep_t)])
        }
        "aten.repeat_interleave.self_int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let repeats = ctx.int_arg("repeats", 1, None)?;
            let dim = ctx.opt_int_arg("dim", 2)?;
            let (work, axis) = match dim {
                Some(d) => (x, d),
                None => {
                    let neg1 = ctx.builder.const_i64_vec(&[-1]);
                    (ctx.builder.reshape(x, neg1, false), 0)
                }
            };
            let rank = ctx
                .builder
                .rank(work)
                .ok_or_else(|| ctx.err("repeat_interleave requires known input rank"))?;
            let ax = ctx.normalize_axis(axis, rank)?;
            let unsqueezed = ctx.builder.unsqueeze(work, &[ax + 1]);
            let mut tile_reps = vec![1i64; rank + 1];
            tile_reps[(ax + 1) as usize] = repeats;
            let reps_t = ctx.builder.const_i64_vec(&tile_reps);
            let tiled = ctx.builder.tile(unsqueezed, reps_t);
            let mut out_parts = Vec::new();
            if ax > 0 {
                out_parts.push(ctx.builder.shape(work, Some(0), Some(ax)));
            }
            let dim_sz = ctx.builder.shape(work, Some(ax), Some(ax + 1));
            let rep_c = ctx.builder.const_i64_vec(&[repeats]);
            out_parts.push(ctx.builder.mul(dim_sz, rep_c));
            if (ax as usize) + 1 < rank {
                out_parts.push(ctx.builder.shape(work, Some(ax + 1), None));
            }
            let out_shape = if out_parts.len() == 1 {
                out_parts[0]
            } else {
                ctx.builder.concat(&out_parts, 0)
            };
            Ok(vec![ctx.builder.reshape(tiled, out_shape, true)])
        }
        "aten.cat.default" | "aten.concat.default" | "aten.concatenate.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            Ok(vec![ctx.builder.concat(&promoted, dim)])
        }
        "aten.stack.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let unsqueezed: Vec<ValueId> = promoted
                .into_iter()
                .map(|v| ctx.builder.unsqueeze(v, &[dim]))
                .collect();
            Ok(vec![ctx.builder.concat(&unsqueezed, dim)])
        }
        "aten.hstack.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let axis = if promoted
                .first()
                .and_then(|&v| ctx.builder.rank(v))
                .unwrap_or(1)
                <= 1
            {
                0
            } else {
                1
            };
            Ok(vec![ctx.builder.concat(&promoted, axis)])
        }
        "aten.vstack.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let prepped: Vec<ValueId> = promoted
                .into_iter()
                .map(|v| match ctx.builder.rank(v) {
                    Some(0) => ctx.builder.unsqueeze(v, &[0, 1]),
                    Some(1) => ctx.builder.unsqueeze(v, &[0]),
                    _ => v,
                })
                .collect();
            Ok(vec![ctx.builder.concat(&prepped, 0)])
        }
        "aten.split.Tensor" | "aten.split.default" | "aten.unsafe_split.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let split_size = ctx.int_arg("split_size", 1, None)?;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let num_outs = expected_list_output_count(ctx);
            let dt = ctx.builder.dtype(x);
            let rank = ctx.builder.rank(x);
            // If static dim size is known, emit exact split vector; otherwise derive remainder.
            if let Some(shape) = ctx.builder.known_shape(x)
                && let Ok(norm) = ctx.normalize_axis(dim, shape.len())
                && let Some(total) = shape[norm as usize].as_static()
            {
                let mut sizes = Vec::new();
                let mut rem = total as i64;
                while rem > 0 {
                    let take = rem.min(split_size);
                    sizes.push(take);
                    rem -= take;
                }
                let split_t = ctx.builder.const_i64_vec(&sizes);
                return Ok(ctx.builder.emit(
                    "Split",
                    vec![Some(x), Some(split_t)],
                    &vec![dt; sizes.len()],
                    vec![("axis", Attribute::Int(dim))],
                ));
            }
            let n = num_outs.max(1);
            let _ = rank;
            Ok(ctx.builder.emit(
                "Split",
                vec![Some(x)],
                &vec![dt; n],
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("num_outputs", Attribute::Int(n as i64)),
                ],
            ))
        }
        "aten.split_with_sizes.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let sizes = ctx.symints_arg("split_sizes", 1)?;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let dt = ctx.builder.dtype(x);
            let split_t = ctx.builder.build_shape_tensor(&sizes);
            Ok(ctx.builder.emit(
                "Split",
                vec![Some(x), Some(split_t)],
                &vec![dt; sizes.len()],
                vec![("axis", Attribute::Int(dim))],
            ))
        }
        "aten.chunk.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let chunks = ctx.int_arg("chunks", 1, None)? as usize;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let num_outs = expected_list_output_count(ctx);
            let n = if num_outs > 0 { num_outs } else { chunks };
            let dt = ctx.builder.dtype(x);
            Ok(ctx.builder.emit(
                "Split",
                vec![Some(x)],
                &vec![dt; n],
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("num_outputs", Attribute::Int(n as i64)),
                ],
            ))
        }
        "aten.unbind.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let n = expected_list_output_count(ctx).max(1);
            let dt = ctx.builder.dtype(x);
            let parts = ctx.builder.emit(
                "Split",
                vec![Some(x)],
                &vec![dt; n],
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("num_outputs", Attribute::Int(n as i64)),
                ],
            );
            let ax = ctx.builder.const_i64_vec(&[dim]);
            Ok(parts
                .into_iter()
                .map(|p| ctx.builder.squeeze(p, Some(ax)))
                .collect())
        }
        "aten.slice.Tensor" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let start_elem = opt_symint_elem(ctx, "start", 2)?.unwrap_or(ShapeElement::Static(0));
            let end_elem =
                opt_symint_elem(ctx, "end", 3)?.unwrap_or(ShapeElement::Static(i64::MAX));
            let step = ctx.int_arg("step", 4, Some(1))?;
            let starts = ctx.builder.build_shape_tensor(&[start_elem]);
            let ends = ctx.builder.build_shape_tensor(&[end_elem]);
            let axes = ctx.builder.const_i64_vec(&[dim]);
            let steps = ctx.builder.const_i64_vec(&[step]);
            Ok(vec![ctx.builder.slice(
                x,
                starts,
                ends,
                Some(axes),
                Some(steps),
            )])
        }
        "aten.narrow.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let start_elem = opt_symint_elem(ctx, "start", 2)?
                .ok_or_else(|| ctx.err("narrow requires start"))?;
            let len_elem = opt_symint_elem(ctx, "length", 3)?
                .ok_or_else(|| ctx.err("narrow requires length"))?;
            let (norm_dim, dim_size) = axis_dim_size(ctx, x, dim)?;
            let zero = ctx.builder.const_i64_vec(&[0]);
            let starts_raw = ctx.builder.build_shape_tensor(&[start_elem]);
            // Normalize negative start before adding length so narrow(x, dim, -1, 1) yields [N-1..N].
            let is_neg = ctx.builder.less(starts_raw, zero);
            let shifted = ctx.builder.add(starts_raw, dim_size);
            let starts = ctx.builder.where_op(is_neg, shifted, starts_raw);
            let lens = ctx.builder.build_shape_tensor(&[len_elem]);
            let ends = ctx.builder.add(starts, lens);
            let axes = ctx.builder.const_i64_vec(&[norm_dim]);
            Ok(vec![ctx.builder.slice(x, starts, ends, Some(axes), None)])
        }
        "aten.select.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_elem = opt_symint_elem(ctx, "index", 2)?
                .ok_or_else(|| ctx.err("select requires index"))?;
            let idx = match idx_elem {
                ShapeElement::Static(i) => ctx.builder.const_i64(i),
                ShapeElement::Dynamic(v) => ctx.builder.cast(v, DataType::Int64),
            };
            Ok(vec![ctx.builder.gather(x, idx, dim)])
        }
        "aten.flip.default" => {
            let mut x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dims", 1)?.unwrap_or_default();
            for d in dims {
                let starts = ctx.builder.const_i64_vec(&[-1]);
                let ends = ctx.builder.const_i64_vec(&[i64::MIN]);
                let axes = ctx.builder.const_i64_vec(&[d]);
                let steps = ctx.builder.const_i64_vec(&[-1]);
                x = ctx.builder.slice(x, starts, ends, Some(axes), Some(steps));
            }
            Ok(vec![x])
        }
        "aten.roll.default" => {
            let mut x = ctx.tensor_arg("self", 0)?;
            let shifts = ctx
                .opt_ints_arg("shifts", 1)?
                .ok_or_else(|| ctx.err("aten.roll requires shifts"))?;
            let dims = ctx.opt_ints_arg("dims", 2)?;
            match dims {
                None => {
                    let orig_shape = ctx.builder.shape(x, None, None);
                    let neg1 = ctx.builder.const_i64_vec(&[-1]);
                    let flat = ctx.builder.reshape(x, neg1, false);
                    let rolled = roll_axis(ctx, flat, shifts[0], 0)?;
                    Ok(vec![ctx.builder.reshape(rolled, orig_shape, true)])
                }
                Some(ds) => {
                    for (&sh, &d) in shifts.iter().zip(ds.iter()) {
                        x = roll_axis(ctx, x, sh, d)?;
                    }
                    Ok(vec![x])
                }
            }
        }
        "aten.tril.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let diag = ctx.int_arg("diagonal", 1, Some(0))?;
            let k = ctx.builder.const_i64(diag);
            Ok(vec![ctx.builder.trilu(x, Some(k), false)])
        }
        "aten.triu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let diag = ctx.int_arg("diagonal", 1, Some(0))?;
            let k = ctx.builder.const_i64(diag);
            Ok(vec![ctx.builder.trilu(x, Some(k), true)])
        }
        "aten.nonzero.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let nz = ctx
                .builder
                .emit1("NonZero", vec![Some(x)], DataType::Int64, Vec::new());
            // ONNX NonZero outputs [rank, N]; PyTorch nonzero outputs [N, rank].
            Ok(vec![ctx.builder.transpose(nz, vec![1, 0])])
        }
        "aten.index_select.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_raw = ctx.tensor_arg("index", 2)?;
            let index = ctx.builder.cast(idx_raw, DataType::Int64);
            Ok(vec![ctx.builder.gather(x, index, dim)])
        }
        "aten.gather.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_raw = ctx.tensor_arg("index", 2)?;
            let index = ctx.builder.cast(idx_raw, DataType::Int64);
            Ok(vec![ctx.builder.gather_elements(x, index, dim)])
        }
        "aten.index.Tensor" | "aten._unsafe_index.Tensor" => emit_index_tensor(ctx),
        "aten.slice_scatter.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let src = ctx.tensor_arg("src", 1)?;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            let start = opt_symint_elem(ctx, "start", 3)?.unwrap_or(ShapeElement::Static(0));
            let end = opt_symint_elem(ctx, "end", 4)?;
            let step = ctx.int_arg("step", 5, Some(1))?;
            let src = ctx.builder.cast_like(src, x);
            Ok(vec![emit_slice_scatter(
                ctx, x, src, dim, start, end, step,
            )?])
        }
        "aten.select_scatter.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let src = ctx.tensor_arg("src", 1)?;
            let dim = ctx.int_arg("dim", 2, None)?;
            let idx = opt_symint_elem(ctx, "index", 3)?
                .ok_or_else(|| ctx.err("select_scatter requires index"))?;
            let (norm_dim, dim_size) = axis_dim_size(ctx, x, dim)?;
            let src = ctx.builder.cast_like(src, x);
            let src_unsq = ctx.builder.unsqueeze(src, &[norm_dim]);
            // Normalize negative index BEFORE adding 1 so index=-1 selects [N-1..N].
            let zero = ctx.builder.const_i64_vec(&[0]);
            let one = ctx.builder.const_i64_vec(&[1]);
            let idx_raw = ctx.builder.build_shape_tensor(&[idx]);
            let is_neg = ctx.builder.less(idx_raw, zero);
            let shifted = ctx.builder.add(idx_raw, dim_size);
            let idx_norm = ctx.builder.where_op(is_neg, shifted, idx_raw);
            let end = ctx.builder.add(idx_norm, one);
            let axes = ctx.builder.const_i64_vec(&[norm_dim]);
            let prefix = ctx.builder.slice(x, zero, idx_norm, Some(axes), None);
            let suffix = ctx.builder.slice(x, end, dim_size, Some(axes), None);
            Ok(vec![
                ctx.builder.concat(&[prefix, src_unsq, suffix], norm_dim),
            ])
        }
        "aten.scatter.src" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_raw = ctx.tensor_arg("index", 2)?;
            let idx = ctx.builder.cast(idx_raw, DataType::Int64);
            let src_raw = ctx.tensor_arg("src", 3)?;
            let src_cast = ctx.builder.cast_like(src_raw, x);
            let src = slice_src_to_index_shape(ctx, src_cast, idx);
            let red = ctx.opt_str_arg("reduce", 4)?;
            let onnx_red = match red {
                None => None,
                Some("add") => Some("add"),
                Some("multiply") => Some("mul"),
                Some(other) => return Err(ctx.err(format!("unsupported scatter reduce '{other}'"))),
            };
            Ok(vec![
                ctx.builder.scatter_elements(x, idx, src, dim, onnx_red),
            ])
        }
        "aten.scatter.value" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_raw = ctx.tensor_arg("index", 2)?;
            let idx = ctx.builder.cast(idx_raw, DataType::Int64);
            let val = ctx.scalar_or_tensor_arg("value", 3)?;
            let dt = ctx.builder.dtype(x);
            let idx_shape = ctx.builder.shape(idx, None, None);
            let scalar = ctx.materialize_as(&val, dt)?;
            let updates = ctx.builder.expand(scalar, idx_shape);
            Ok(vec![
                ctx.builder.scatter_elements(x, idx, updates, dim, None),
            ])
        }
        "aten.scatter_add.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_raw = ctx.tensor_arg("index", 2)?;
            let idx = ctx.builder.cast(idx_raw, DataType::Int64);
            let src_raw = ctx.tensor_arg("src", 3)?;
            let src_cast = ctx.builder.cast_like(src_raw, x);
            let src = slice_src_to_index_shape(ctx, src_cast, idx);
            Ok(vec![ctx.builder.scatter_elements(
                x,
                idx,
                src,
                dim,
                Some("add"),
            )])
        }
        "aten.scatter_reduce.two" => emit_scatter_reduce(ctx),
        "aten.index_put.default" | "aten._unsafe_index_put.default" => emit_index_put(ctx),
        "aten.index_copy.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx_raw = ctx.tensor_arg("index", 2)?;
            let idx = ctx.builder.cast(idx_raw, DataType::Int64);
            let src_raw = ctx.tensor_arg("source", 3)?;
            let src = ctx.builder.cast_like(src_raw, x);
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("index_copy requires known rank"))?;
            let ax = ctx.normalize_axis(dim, rank)? as usize;
            // Reshape 1D index to match x's rank along `ax` and broadcast to src shape.
            let mut reshape_dims = vec![1i64; rank];
            reshape_dims[ax] = -1;
            let reshape_t = ctx.builder.const_i64_vec(&reshape_dims);
            let idx_r = ctx.builder.reshape(idx, reshape_t, false);
            let src_shape = ctx.builder.shape(src, None, None);
            let idx_b = ctx.builder.expand(idx_r, src_shape);
            Ok(vec![ctx.builder.scatter_elements(x, idx_b, src, dim, None)])
        }
        "aten.atleast_1d.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![if ctx.builder.rank(x) == Some(0) {
                ctx.builder.unsqueeze(x, &[0])
            } else {
                ctx.builder.identity(x)
            }])
        }
        "aten.atleast_2d.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![match ctx.builder.rank(x) {
                Some(0) => ctx.builder.unsqueeze(x, &[0, 1]),
                Some(1) => ctx.builder.unsqueeze(x, &[0]),
                _ => ctx.builder.identity(x),
            }])
        }
        "aten.atleast_3d.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![match ctx.builder.rank(x) {
                Some(0) => ctx.builder.unsqueeze(x, &[0, 1, 2]),
                Some(1) => ctx.builder.unsqueeze(x, &[0, 2]),
                Some(2) => ctx.builder.unsqueeze(x, &[2]),
                _ => ctx.builder.identity(x),
            }])
        }
        "aten._local_scalar_dense.default" | "aten.item.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let empty = ctx.builder.const_i64_vec(&[]);
            Ok(vec![ctx.builder.reshape(x, empty, false)])
        }

        // ── Reductions ──────────────────────────────────────────────────────
        "aten.sum.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out_dt = ctx.opt_dtype_arg("dtype", 1)?;
            emit_reduction(ctx, "ReduceSum", x, None, false, out_dt, true)
        }
        "aten.sum.dim_IntList" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let out_dt = ctx.opt_dtype_arg("dtype", 3)?;
            emit_reduction(ctx, "ReduceSum", x, dims.as_deref(), keepdim, out_dt, true)
        }
        "aten.mean.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out_dt = ctx.opt_dtype_arg("dtype", 1)?;
            emit_reduction(ctx, "ReduceMean", x, None, false, out_dt, false)
        }
        "aten.mean.dim" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let out_dt = ctx.opt_dtype_arg("dtype", 3)?;
            emit_reduction(
                ctx,
                "ReduceMean",
                x,
                dims.as_deref(),
                keepdim,
                out_dt,
                false,
            )
        }
        "aten.prod.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out_dt = ctx.opt_dtype_arg("dtype", 1)?;
            emit_reduction(ctx, "ReduceProd", x, None, false, out_dt, true)
        }
        "aten.prod.dim_int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let out_dt = ctx.opt_dtype_arg("dtype", 3)?;
            emit_reduction(ctx, "ReduceProd", x, Some(&[dim]), keepdim, out_dt, true)
        }
        "aten.amax.default" | "aten.max.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let axes = dims.map(|d| ctx.builder.const_i64_vec(&d));
            Ok(vec![ctx.builder.reduce(
                "ReduceMax",
                x,
                axes,
                keepdim,
                false,
            )])
        }
        "aten.amin.default" | "aten.min.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let axes = dims.map(|d| ctx.builder.const_i64_vec(&d));
            Ok(vec![ctx.builder.reduce(
                "ReduceMin",
                x,
                axes,
                keepdim,
                false,
            )])
        }
        "aten.max.dim" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let axes = ctx.builder.const_i64_vec(&[dim]);
            let vals = ctx
                .builder
                .reduce("ReduceMax", x, Some(axes), keepdim, false);
            let idx = ctx.builder.emit1(
                "ArgMax",
                vec![Some(x)],
                DataType::Int64,
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("keepdims", Attribute::Int(i64::from(keepdim))),
                ],
            );
            Ok(vec![vals, idx])
        }
        "aten.min.dim" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let axes = ctx.builder.const_i64_vec(&[dim]);
            let vals = ctx
                .builder
                .reduce("ReduceMin", x, Some(axes), keepdim, false);
            let idx = ctx.builder.emit1(
                "ArgMin",
                vec![Some(x)],
                DataType::Int64,
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("keepdims", Attribute::Int(i64::from(keepdim))),
                ],
            );
            Ok(vec![vals, idx])
        }
        "aten.argmax.default" | "aten.argmin.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.opt_int_arg("dim", 1)?;
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let op_type = if target == "aten.argmax.default" {
                "ArgMax"
            } else {
                "ArgMin"
            };
            let (work, axis, kd) = match dim {
                Some(d) => (x, d, keepdim),
                None => {
                    let neg1 = ctx.builder.const_i64_vec(&[-1]);
                    (ctx.builder.reshape(x, neg1, false), 0, false)
                }
            };
            Ok(vec![ctx.builder.emit1(
                op_type,
                vec![Some(work)],
                DataType::Int64,
                vec![
                    ("axis", Attribute::Int(axis)),
                    ("keepdims", Attribute::Int(i64::from(kd))),
                ],
            )])
        }
        "aten.all.default" | "aten._is_all_true.default" => {
            let raw = ctx.tensor_arg("self", 0)?;
            Ok(vec![emit_truth_reduction(ctx, raw, None, false, true)])
        }
        "aten.all.dim" | "aten.all.dims" => {
            let raw = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?;
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            if matches!(dims.as_deref(), Some([])) {
                return Ok(vec![emit_elementwise_truth(ctx, raw)]);
            }
            Ok(vec![emit_truth_reduction(
                ctx,
                raw,
                dims.as_deref(),
                keepdim,
                true,
            )])
        }
        "aten.any.default" => {
            let raw = ctx.tensor_arg("self", 0)?;
            Ok(vec![emit_truth_reduction(ctx, raw, None, false, false)])
        }
        "aten.any.dim" | "aten.any.dims" => {
            let raw = ctx.tensor_arg("self", 0)?;
            let dims = ctx.opt_ints_arg("dim", 1)?;
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            if matches!(dims.as_deref(), Some([])) {
                return Ok(vec![emit_elementwise_truth(ctx, raw)]);
            }
            Ok(vec![emit_truth_reduction(
                ctx,
                raw,
                dims.as_deref(),
                keepdim,
                false,
            )])
        }
        "aten.logsumexp.default" => {
            let raw = ctx.tensor_arg("self", 0)?;
            let x = ensure_float(ctx, raw);
            let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
            let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
            let axes = dims.map(|d| ctx.builder.const_i64_vec(&d));
            Ok(vec![ctx.builder.reduce(
                "ReduceLogSumExp",
                x,
                axes,
                keepdim,
                false,
            )])
        }
        "aten.cumsum.default" => emit_cum_op(ctx, "CumSum"),
        "aten.cumprod.default" => emit_cum_op(ctx, "CumProd"),
        "aten.topk.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let k_elem = opt_symint_elem(ctx, "k", 1)?.ok_or_else(|| ctx.err("topk requires k"))?;
            let dim = ctx.int_arg("dim", 2, Some(-1))?;
            let largest = ctx.bool_arg("largest", 3, Some(true))?;
            let sorted = ctx.bool_arg("sorted", 4, Some(true))?;
            let k = ctx.builder.build_shape_tensor(&[k_elem]);
            let dt = ctx.builder.dtype(x);
            Ok(ctx.builder.emit(
                "TopK",
                vec![Some(x), Some(k)],
                &[dt, DataType::Int64],
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("largest", Attribute::Int(i64::from(largest))),
                    ("sorted", Attribute::Int(i64::from(sorted))),
                ],
            ))
        }
        "aten.sort.default" | "aten.sort.stable" => {
            let x = ctx.tensor_arg("self", 0)?;
            let (dim, descending) = if target == "aten.sort.stable" {
                (
                    ctx.int_arg("dim", 2, Some(-1))?,
                    ctx.bool_arg("descending", 3, Some(false))?,
                )
            } else {
                (
                    ctx.int_arg("dim", 1, Some(-1))?,
                    ctx.bool_arg("descending", 2, Some(false))?,
                )
            };
            let x_shape = ctx.builder.shape(x, None, None);
            let ax_idx = ctx.builder.const_i64_vec(&[dim]);
            let k = ctx.builder.gather(x_shape, ax_idx, 0);
            let dt = ctx.builder.dtype(x);
            Ok(ctx.builder.emit(
                "TopK",
                vec![Some(x), Some(k)],
                &[dt, DataType::Int64],
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("largest", Attribute::Int(i64::from(descending))),
                    ("sorted", Attribute::Int(1)),
                ],
            ))
        }
        "aten.var.default"
        | "aten.var.dim"
        | "aten.var.correction"
        | "aten.std.default"
        | "aten.std.dim"
        | "aten.std.correction"
        | "aten.var_mean.default"
        | "aten.var_mean.dim"
        | "aten.var_mean.correction"
        | "aten.std_mean.default"
        | "aten.std_mean.dim"
        | "aten.std_mean.correction" => emit_var_std(ctx, target),
        _ => unreachable!(),
    }
}

fn ensure_float(ctx: &mut LoweringCtx<'_, '_>, x: ValueId) -> ValueId {
    if ctx.builder.dtype(x).is_float() {
        x
    } else {
        ctx.builder.cast(x, DataType::Float32)
    }
}

fn unary_float(ctx: &mut LoweringCtx<'_, '_>, op_type: &str) -> Result<Vec<ValueId>> {
    let raw = ctx.tensor_arg("self", 0)?;
    let x = ensure_float(ctx, raw);
    let dt = ctx.builder.dtype(x);
    Ok(vec![ctx.builder.emit1(
        op_type,
        vec![Some(x)],
        dt,
        Vec::new(),
    )])
}

fn opt_alpha_arg(ctx: &LoweringCtx<'_, '_>, pos: usize) -> Result<Option<ScalarOrTensor>> {
    let Some(arg) = ctx.find_arg("alpha", pos) else {
        return Ok(None);
    };
    if matches!(arg, crate::schema::Argument::AsNone(_)) {
        return Ok(None);
    }
    ctx.arg_to_scalar_or_tensor(arg, "alpha").map(Some)
}

fn alpha_is_one(alpha: &ScalarOrTensor) -> bool {
    match alpha {
        ScalarOrTensor::Bool(true) | ScalarOrTensor::Int(1) => true,
        ScalarOrTensor::Float(f) => (*f - 1.0).abs() <= f64::EPSILON,
        _ => false,
    }
}

fn alpha_is_zero(alpha: &ScalarOrTensor) -> bool {
    match alpha {
        ScalarOrTensor::Bool(false) | ScalarOrTensor::Int(0) => true,
        ScalarOrTensor::Float(f) => *f == 0.0,
        _ => false,
    }
}

fn emit_elementwise_truth(ctx: &mut LoweringCtx<'_, '_>, raw: ValueId) -> ValueId {
    let truth = if ctx.builder.dtype(raw) == DataType::Bool {
        ctx.builder.identity(raw)
    } else {
        ctx.builder.cast(raw, DataType::Bool)
    };
    let expected_dt = ctx
        .node
        .outputs
        .first()
        .and_then(|a| a.as_tensor_name())
        .and_then(|name| ctx.fx_tensor_values.get(name))
        .and_then(|meta| meta.dtype.to_onnx_storage_dtype("truth reduction").ok())
        .unwrap_or(DataType::Bool);
    ctx.builder.cast(truth, expected_dt)
}

fn is_complex_operand(ctx: &LoweringCtx<'_, '_>, op: &ScalarOrTensor) -> bool {
    matches!(op, ScalarOrTensor::Tensor(v) if ctx.builder.is_complex(*v))
}

fn complex_component_dtype(
    ctx: &LoweringCtx<'_, '_>,
    a: &ScalarOrTensor,
    b: &ScalarOrTensor,
) -> Result<DataType> {
    let ops = [ctx.to_promotion_operand(a), ctx.to_promotion_operand(b)];
    let promoted = promote_operands(&ops, PromotionKind::Default)?;
    Ok(if promoted.result.is_float() {
        promoted.result
    } else {
        DataType::Float32
    })
}

fn lift_to_complex(
    ctx: &mut LoweringCtx<'_, '_>,
    op: &ScalarOrTensor,
    comp_dt: DataType,
) -> Result<ValueId> {
    match op {
        ScalarOrTensor::Tensor(v) if ctx.builder.is_complex(*v) => {
            Ok(ctx.builder.cast(*v, comp_dt))
        }
        _ => {
            let real = ctx.materialize_as(op, comp_dt)?;
            let real_unsq = ctx.builder.unsqueeze(real, &[-1]);
            let shape = ctx.builder.shape(real_unsq, None, None);
            let zeros = ctx.builder.constant_of_shape(shape, 0.0, comp_dt)?;
            let packed = ctx.builder.concat(&[real_unsq, zeros], -1);
            ctx.builder.mark_complex(packed);
            Ok(packed)
        }
    }
}

fn emit_truth_reduction(
    ctx: &mut LoweringCtx<'_, '_>,
    raw: ValueId,
    dims: Option<&[i64]>,
    keepdim: bool,
    is_all: bool,
) -> ValueId {
    // Convert any numeric/bool input to strict boolean truth values first so nonzero floats like
    // 0.5 stay true (avoiding truncation to 0), then reduce 0/1 sums so empty tensors preserve
    // mathematical identities (`all([]) == True`, `any([]) == False`).
    let truth = if ctx.builder.dtype(raw) == DataType::Bool {
        raw
    } else {
        ctx.builder.cast(raw, DataType::Bool)
    };
    let count_src = if is_all {
        let inverted = ctx.builder.not(truth);
        ctx.builder.cast(inverted, DataType::Int64)
    } else {
        ctx.builder.cast(truth, DataType::Int64)
    };
    let axes = dims.map(|d| ctx.builder.const_i64_vec(d));
    let sum = ctx
        .builder
        .reduce("ReduceSum", count_src, axes, keepdim, false);
    let zero = ctx.builder.const_i64(0);
    let eq_zero = ctx.builder.equal(sum, zero);
    let bool_res = if is_all {
        eq_zero
    } else {
        ctx.builder.not(eq_zero)
    };
    // Preserve output dtype declared by FX metadata (e.g. legacy Uint8 ByteTensor all/any).
    let expected_dt = ctx
        .node
        .outputs
        .first()
        .and_then(|a| a.as_tensor_name())
        .and_then(|name| ctx.fx_tensor_values.get(name))
        .and_then(|meta| meta.dtype.to_onnx_storage_dtype("truth reduction").ok())
        .unwrap_or(DataType::Bool);
    ctx.builder.cast(bool_res, expected_dt)
}

fn emit_cum_op(ctx: &mut LoweringCtx<'_, '_>, op_type: &str) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 1, None)?;
    let explicit_dt = ctx.opt_dtype_arg("dtype", 2)?;
    let in_dt = ctx.builder.dtype(x);
    let (mut compute_dt, result_dt) = reduction_dtypes(in_dt, explicit_dt, true);
    // ONNX CumProd-26 supports {u32, u64, i32, i64, f16, f32, f64, bf16}; promote narrower ints
    // during computation and narrow back to `result_dt` when an explicit narrow dtype was requested.
    if op_type == "CumProd"
        && matches!(
            compute_dt,
            DataType::Int8 | DataType::Int16 | DataType::Uint8 | DataType::Uint16
        )
    {
        compute_dt = DataType::Int64;
    }
    let x_work = ctx.builder.cast(x, compute_dt);
    // Rank-0 scalar bypass: ONNX CumSum/CumProd require rank >= 1, while PyTorch allows dim in {0, -1}.
    if ctx.builder.rank(x) == Some(0) {
        if dim != 0 && dim != -1 {
            return Err(ctx.err(format!(
                "{op_type}: dim {dim} out of range for 0-D scalar tensor (expected 0 or -1)"
            )));
        }
        return Ok(vec![ctx.builder.cast(x_work, result_dt)]);
    }
    let axis_t = ctx.builder.const_i64(dim);
    let out = ctx.builder.emit1(
        op_type,
        vec![Some(x_work), Some(axis_t)],
        compute_dt,
        Vec::new(),
    );
    Ok(vec![ctx.builder.cast(out, result_dt)])
}

pub(super) fn emit_floor_div(
    ctx: &mut LoweringCtx<'_, '_>,
    a: &ScalarOrTensor,
    b: &ScalarOrTensor,
) -> Result<Vec<ValueId>> {
    let (av, bv, dt) = ctx.promote_pair_values(a, b, PromotionKind::Default)?;
    if dt.is_float() {
        // PyTorch `c10::div_floor_floating` exact fmod-based quotient correction & special-value handling.
        // Only zero divisors short-circuit to `a / b` (so `floor_divide(+inf, 2)` yields `NaN` via fmod).
        // When `div == 0`, `0.0 * (a / b)` preserves IEEE-754 signed zero (`floor_divide(-0.0, 2) == -0.0`).
        let raw_div = ctx.builder.div(av, bv);
        let zero = ctx.builder.const_scalar(0.0, dt)?;
        let one = ctx.builder.const_scalar(1.0, dt)?;
        let half = ctx.builder.const_scalar(0.5, dt)?;

        let b_zero = ctx.builder.equal(bv, zero);

        let mod_val = ctx.builder.emit1(
            "Mod",
            vec![Some(av), Some(bv)],
            dt,
            vec![("fmod", Attribute::Int(1))],
        );
        let a_minus_mod = ctx.builder.sub(av, mod_val);
        let mut div = ctx.builder.div(a_minus_mod, bv);

        let mod_eq_0 = ctx.builder.equal(mod_val, zero);
        let mod_nz = ctx.builder.not(mod_eq_0);
        let b_lt_0 = ctx.builder.less(bv, zero);
        let mod_lt_0 = ctx.builder.less(mod_val, zero);
        let diff_sign = ctx.builder.xor(b_lt_0, mod_lt_0);
        let sub_one_cond = ctx.builder.and(mod_nz, diff_sign);
        let div_minus_1 = ctx.builder.sub(div, one);
        div = ctx.builder.where_op(sub_one_cond, div_minus_1, div);

        let fl = ctx.builder.floor(div);
        let frac = ctx.builder.sub(div, fl);
        let round_up = ctx.builder.greater(frac, half);
        let fl_plus_1 = ctx.builder.add(fl, one);
        let rounded = ctx.builder.where_op(round_up, fl_plus_1, fl);

        let div_eq_0 = ctx.builder.equal(div, zero);
        let signed_zero = ctx.builder.mul(zero, raw_div);
        let floordiv = ctx.builder.where_op(div_eq_0, signed_zero, rounded);
        return Ok(vec![ctx.builder.where_op(b_zero, raw_div, floordiv)]);
    }

    // Unsigned integers: ONNX integer Div is already exact floor division.
    if matches!(
        dt,
        DataType::Uint8 | DataType::Uint16 | DataType::Uint32 | DataType::Uint64
    ) {
        return Ok(vec![ctx.builder.div(av, bv)]);
    }

    // Signed integers: exact floor division without float round-trip.
    // Subtract 1 from truncating quotient whenever remainder != 0 and operand signs differ.
    let q = ctx.builder.div(av, bv);
    let r = ctx.builder.emit1(
        "Mod",
        vec![Some(av), Some(bv)],
        dt,
        vec![("fmod", Attribute::Int(1))],
    );
    let zero = ctx.builder.const_int_scalar(0, dt)?;
    let one = ctx.builder.const_int_scalar(1, dt)?;
    let r_eq_0 = ctx.builder.equal(r, zero);
    let r_nz = ctx.builder.not(r_eq_0);
    let a_lt_0 = ctx.builder.less(av, zero);
    let b_lt_0 = ctx.builder.less(bv, zero);
    let diff_sign = ctx.builder.xor(a_lt_0, b_lt_0);
    let adjust = ctx.builder.and(r_nz, diff_sign);
    let q_minus_1 = ctx.builder.sub(q, one);
    Ok(vec![ctx.builder.where_op(adjust, q_minus_1, q)])
}

fn cmp_op(ctx: &mut LoweringCtx<'_, '_>, op_type: &str, negate: bool) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
    let res = ctx.builder.emit1(
        op_type,
        vec![Some(av), Some(bv)],
        DataType::Bool,
        Vec::new(),
    );
    Ok(vec![if negate { ctx.builder.not(res) } else { res }])
}

fn bitwise_bin(ctx: &mut LoweringCtx<'_, '_>, bool_op: &str, int_op: &str) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
    let op = if dt == DataType::Bool {
        bool_op
    } else {
        int_op
    };
    Ok(vec![ctx.builder.emit1(
        op,
        vec![Some(av), Some(bv)],
        dt,
        Vec::new(),
    )])
}

fn promote_tensor_list(ctx: &mut LoweringCtx<'_, '_>, tensors: &[ValueId]) -> Result<Vec<ValueId>> {
    let ops: Vec<_> = tensors
        .iter()
        .map(|&v| ctx.to_promotion_operand(&ScalarOrTensor::Tensor(v)))
        .collect();
    let target_dt = promote_operands(&ops, PromotionKind::NoOpmath)?.result;
    Ok(tensors
        .iter()
        .map(|&v| ctx.builder.cast(v, target_dt))
        .collect())
}

fn expected_list_output_count(ctx: &LoweringCtx<'_, '_>) -> usize {
    if ctx.node.outputs.len() == 1
        && let crate::schema::Argument::AsTensors(list) = &ctx.node.outputs[0]
    {
        return list.len();
    }
    ctx.node.outputs.len()
}

fn opt_symint_elem(
    ctx: &LoweringCtx<'_, '_>,
    name: &str,
    pos: usize,
) -> Result<Option<ShapeElement>> {
    let Some(arg) = ctx.find_arg(name, pos) else {
        return Ok(None);
    };
    match arg {
        crate::schema::Argument::AsNone(_) => Ok(None),
        crate::schema::Argument::AsInt(v)
        | crate::schema::Argument::AsSymInt(crate::schema::SymIntArgument::AsInt(v)) => {
            Ok(Some(ShapeElement::Static(*v)))
        }
        crate::schema::Argument::AsSymInt(crate::schema::SymIntArgument::AsName(sym)) => {
            if let Some(&v) = ctx.env.get(sym) {
                Ok(Some(ShapeElement::Dynamic(v)))
            } else if let Some(&c) = ctx.static_symints.get(sym) {
                Ok(Some(ShapeElement::Static(c)))
            } else {
                Err(ctx.err(format!("unknown SymInt '{sym}' in '{name}'")))
            }
        }
        crate::schema::Argument::AsTensor(t) => Ok(Some(ShapeElement::Dynamic(
            ctx.resolve_tensor_name(&t.name)?,
        ))),
        other => Err(ctx.err(format!(
            "expected optional SymInt for '{name}', got {other:?}"
        ))),
    }
}

/// Normalize `dim` when rank is known and return `(normalized_dim, 1-element 1-D dim_size tensor)`.
/// Avoids invalid `Shape(start=-1, end=0)` queries on negative axes.
fn axis_dim_size(ctx: &mut LoweringCtx<'_, '_>, x: ValueId, dim: i64) -> Result<(i64, ValueId)> {
    if let Some(rank) = ctx.builder.rank(x) {
        let norm = ctx.normalize_axis(dim, rank)?;
        let sz = ctx.builder.shape(x, Some(norm), Some(norm + 1));
        Ok((norm, sz))
    } else {
        let full = ctx.builder.shape(x, None, None);
        let idx = ctx.builder.const_i64_vec(&[dim]);
        let sz = ctx.builder.gather(full, idx, 0);
        Ok((dim, sz))
    }
}

fn roll_axis(ctx: &mut LoweringCtx<'_, '_>, x: ValueId, shift: i64, dim: i64) -> Result<ValueId> {
    let (norm_dim, dim_size) = axis_dim_size(ctx, x, dim)?;
    let zero = ctx.builder.const_i64_vec(&[0]);
    let one = ctx.builder.const_i64_vec(&[1]);
    // Guard against Mod-by-zero when the rolled axis has extent 0.
    let safe_dim = ctx.builder.max2(dim_size, one);
    let shift_t = ctx.builder.const_i64_vec(&[shift]);
    // split_pt = (safe_dim - (shift % safe_dim)) % safe_dim, clamped to 0 when dim_size == 0.
    let rem = ctx.builder.emit1(
        "Mod",
        vec![Some(shift_t), Some(safe_dim)],
        DataType::Int64,
        vec![("fmod", Attribute::Int(0))],
    );
    let raw_split = ctx.builder.sub(safe_dim, rem);
    let raw_pt = ctx.builder.emit1(
        "Mod",
        vec![Some(raw_split), Some(safe_dim)],
        DataType::Int64,
        vec![("fmod", Attribute::Int(0))],
    );
    let is_empty = ctx.builder.equal(dim_size, zero);
    let split_pt = ctx.builder.where_op(is_empty, zero, raw_pt);
    let axes = ctx.builder.const_i64_vec(&[norm_dim]);
    let tail = ctx.builder.slice(x, split_pt, dim_size, Some(axes), None);
    let head = ctx.builder.slice(x, zero, split_pt, Some(axes), None);
    Ok(ctx.builder.concat(&[tail, head], norm_dim))
}

fn emit_slice_scatter(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    src: ValueId,
    dim: i64,
    start: ShapeElement,
    end: Option<ShapeElement>,
    step: i64,
) -> Result<ValueId> {
    if step != 1 {
        return Err(ctx.err(format!(
            "slice_scatter with step={step} != 1 is not yet supported in Phase 1"
        )));
    }
    let (norm_dim, dim_size) = axis_dim_size(ctx, x, dim)?;
    let zero = ctx.builder.const_i64_vec(&[0]);
    let start_raw = ctx.builder.build_shape_tensor(&[start]);
    // Clamp/normalize negative start: if start < 0 -> start + dim_size, clamped to [0, dim_size]
    let start_lt0 = ctx.builder.less(start_raw, zero);
    let start_plus = ctx.builder.add(start_raw, dim_size);
    let start_norm = ctx.builder.where_op(start_lt0, start_plus, start_raw);
    let start_ge0 = ctx.builder.max2(start_norm, zero);
    let start_clamped = ctx.builder.min2(start_ge0, dim_size);

    let end_clamped = match end {
        None => dim_size,
        Some(e_elem) => {
            let e_raw = ctx.builder.build_shape_tensor(&[e_elem]);
            let e_lt0 = ctx.builder.less(e_raw, zero);
            let e_plus = ctx.builder.add(e_raw, dim_size);
            let e_norm = ctx.builder.where_op(e_lt0, e_plus, e_raw);
            let e_ge_start = ctx.builder.max2(e_norm, start_clamped);
            ctx.builder.min2(e_ge_start, dim_size)
        }
    };

    let axes = ctx.builder.const_i64_vec(&[norm_dim]);
    let prefix = ctx.builder.slice(x, zero, start_clamped, Some(axes), None);
    let suffix = ctx
        .builder
        .slice(x, end_clamped, dim_size, Some(axes), None);
    Ok(ctx.builder.concat(&[prefix, src, suffix], norm_dim))
}

fn slice_src_to_index_shape(ctx: &mut LoweringCtx<'_, '_>, src: ValueId, idx: ValueId) -> ValueId {
    let idx_shape = ctx.builder.shape(idx, None, None);
    let starts = if let Some(rank) = ctx.builder.rank(idx).or_else(|| ctx.builder.rank(src)) {
        ctx.builder.const_i64_vec(&vec![0i64; rank])
    } else {
        let rank_shape = ctx.builder.shape(idx_shape, None, None);
        ctx.builder
            .constant_of_shape_int(rank_shape, 0, DataType::Int64)
            .expect("int64 zeros")
    };
    ctx.builder.slice(src, starts, idx_shape, None, None)
}

fn scatter_identity_scalar(
    ctx: &mut LoweringCtx<'_, '_>,
    onnx_red: &str,
    dt: DataType,
) -> Result<ValueId> {
    match onnx_red {
        "add" => {
            if dt.is_float() {
                ctx.builder.const_scalar(0.0, dt)
            } else {
                ctx.builder.const_int_scalar(0, dt)
            }
        }
        "mul" => {
            if dt.is_float() {
                ctx.builder.const_scalar(1.0, dt)
            } else {
                ctx.builder.const_int_scalar(1, dt)
            }
        }
        "max" => match dt {
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64 => {
                ctx.builder.const_scalar(f64::NEG_INFINITY, dt)
            }
            DataType::Int64 => ctx.builder.const_int_scalar(i64::MIN, dt),
            DataType::Int32 => ctx.builder.const_int_scalar(i64::from(i32::MIN), dt),
            DataType::Int16 => ctx.builder.const_int_scalar(i64::from(i16::MIN), dt),
            DataType::Int8 => ctx.builder.const_int_scalar(i64::from(i8::MIN), dt),
            DataType::Uint8 | DataType::Uint16 | DataType::Uint32 | DataType::Uint64 => {
                ctx.builder.const_int_scalar(0, dt)
            }
            other => Err(ctx.err(format!(
                "scatter_reduce(amax) does not support dtype {other:?}"
            ))),
        },
        "min" => match dt {
            DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64 => {
                ctx.builder.const_scalar(f64::INFINITY, dt)
            }
            DataType::Int64 => ctx.builder.const_int_scalar(i64::MAX, dt),
            DataType::Int32 => ctx.builder.const_int_scalar(i64::from(i32::MAX), dt),
            DataType::Int16 => ctx.builder.const_int_scalar(i64::from(i16::MAX), dt),
            DataType::Int8 => ctx.builder.const_int_scalar(i64::from(i8::MAX), dt),
            DataType::Uint32 => ctx.builder.const_int_scalar(i64::from(u32::MAX), dt),
            DataType::Uint16 => ctx.builder.const_int_scalar(i64::from(u16::MAX), dt),
            DataType::Uint8 => ctx.builder.const_int_scalar(i64::from(u8::MAX), dt),
            DataType::Uint64 => {
                let bytes = u64::MAX.to_le_bytes().to_vec();
                Ok(ctx
                    .builder
                    .constant_tensor(onnx_runtime_ir::TensorData::from_raw(
                        DataType::Uint64,
                        Vec::new(),
                        bytes,
                    )))
            }
            other => Err(ctx.err(format!(
                "scatter_reduce(amin) does not support dtype {other:?}"
            ))),
        },
        other => Err(ctx.err(format!("unexpected scatter reduction '{other}'"))),
    }
}

fn emit_scatter_reduce(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 1, None)?;
    let idx_raw = ctx.tensor_arg("index", 2)?;
    let idx = ctx.builder.cast(idx_raw, DataType::Int64);
    let src_raw = ctx.tensor_arg("src", 3)?;
    let src_cast = ctx.builder.cast_like(src_raw, x);
    let src = slice_src_to_index_shape(ctx, src_cast, idx);
    let red = ctx.opt_str_arg("reduce", 4)?.unwrap_or("sum");
    let include_self = ctx.bool_arg("include_self", 5, Some(true))?;
    let dt = ctx.builder.dtype(x);

    if red == "mean" {
        // Opset 29 native ScatterElements(reduction="mean") for float inputs with include_self=true.
        if dt.is_float() && include_self {
            return Ok(vec![ctx.builder.scatter_elements(
                x,
                idx,
                src,
                dim,
                Some("mean"),
            )]);
        }

        // Sum + count formulation for include_self=false or integer means (PyTorch floors negative int means).
        let idx_shape = ctx.builder.shape(idx, None, None);
        let x_shape = ctx.builder.shape(x, None, None);
        let ones_idx = ctx
            .builder
            .constant_of_shape_int(idx_shape, 1, DataType::Int64)?;
        let init_cnt =
            ctx.builder
                .constant_of_shape_int(x_shape, i64::from(include_self), DataType::Int64)?;
        let counts = ctx
            .builder
            .scatter_elements(init_cnt, idx, ones_idx, dim, Some("add"));
        let zero_i = ctx.builder.const_i64(0);
        let one_i = ctx.builder.const_i64(1);
        let touched = ctx.builder.greater(counts, zero_i);

        let base = if include_self {
            x
        } else {
            let zero_x = if dt.is_float() {
                ctx.builder.const_scalar(0.0, dt)?
            } else {
                ctx.builder.const_int_scalar(0, dt)?
            };
            ctx.builder.where_op(touched, zero_x, x)
        };
        let sums = ctx
            .builder
            .scatter_elements(base, idx, src, dim, Some("add"));
        let mean_val = if dt.is_float() {
            let safe_counts = ctx.builder.max2(counts, one_i);
            let cnt_f = ctx.builder.cast(safe_counts, dt);
            ctx.builder.div(sums, cnt_f)
        } else {
            // Apply zero-to-one guard AFTER narrowing count to `dt` to match PyTorch's narrow
            // integer scatter_reduce("mean") wrapping without dividing by zero (e.g. 256 int8
            // updates wrap count to 0 -> guarded to 1).
            let cnt_dt = ctx.builder.cast(counts, dt);
            let zero_dt = ctx.builder.const_int_scalar(0, dt)?;
            let one_dt = ctx.builder.const_int_scalar(1, dt)?;
            let cnt_is_zero = ctx.builder.equal(cnt_dt, zero_dt);
            let safe_cnt_dt = ctx.builder.where_op(cnt_is_zero, one_dt, cnt_dt);
            emit_floor_div(
                ctx,
                &ScalarOrTensor::Tensor(sums),
                &ScalarOrTensor::Tensor(safe_cnt_dt),
            )?[0]
        };
        return Ok(vec![if include_self {
            mean_val
        } else {
            ctx.builder.where_op(touched, mean_val, x)
        }]);
    }

    let onnx_red = match red {
        "sum" | "add" => "add",
        "prod" => "mul",
        "amax" => "max",
        "amin" => "min",
        other => {
            return Err(ctx.err(format!(
                "unsupported scatter_reduce mode '{other}' in Phase 1"
            )));
        }
    };

    let base = if include_self {
        x
    } else {
        let idx_shape = ctx.builder.shape(idx, None, None);
        let x_shape = ctx.builder.shape(x, None, None);
        let ones_idx = ctx
            .builder
            .constant_of_shape_int(idx_shape, 1, DataType::Int64)?;
        let zeros_x = ctx
            .builder
            .constant_of_shape_int(x_shape, 0, DataType::Int64)?;
        let hits = ctx
            .builder
            .scatter_elements(zeros_x, idx, ones_idx, dim, Some("add"));
        let zero_i = ctx.builder.const_i64(0);
        let touched = ctx.builder.greater(hits, zero_i);
        let identity = scatter_identity_scalar(ctx, onnx_red, dt)?;
        ctx.builder.where_op(touched, identity, x)
    };
    Ok(vec![ctx.builder.scatter_elements(
        base,
        idx,
        src,
        dim,
        Some(onnx_red),
    )])
}

fn is_mask_dtype(dt: DataType) -> bool {
    matches!(dt, DataType::Bool | DataType::Uint8)
}

fn emit_index_tensor(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let indices = ctx.opt_tensor_list_arg("indices", 1)?;
    let non_none: Vec<(usize, ValueId)> = indices
        .iter()
        .enumerate()
        .filter_map(|(i, opt)| opt.map(|v| (i, v)))
        .collect();
    if non_none.is_empty() {
        return Ok(vec![ctx.builder.identity(x)]);
    }
    // Single integer index tensor on one axis (excluding Bool/Uint8 masks): direct Gather!
    if non_none.len() == 1 && !is_mask_dtype(ctx.builder.dtype(non_none[0].1)) {
        let (axis, idx) = non_none[0];
        let idx = ctx.builder.cast(idx, DataType::Int64);
        return Ok(vec![ctx.builder.gather(x, idx, axis as i64)]);
    }
    // Single Bool or Uint8 mask on any single axis:
    // - 1-D mask uses native ONNX `Compress(x, Cast(mask, Bool), axis=axis)` directly!
    // - Higher-rank mask on axis 0 uses `NonZero -> Transpose -> GatherND`.
    if non_none.len() == 1 && is_mask_dtype(ctx.builder.dtype(non_none[0].1)) {
        let (axis, mask_raw) = non_none[0];
        let mask = ctx.builder.cast(mask_raw, DataType::Bool);
        let mask_rank = ctx.builder.rank(mask_raw);
        if mask_rank == Some(1) {
            let dt = ctx.builder.dtype(x);
            return Ok(vec![ctx.builder.emit1(
                "Compress",
                vec![Some(x), Some(mask)],
                dt,
                vec![("axis", Attribute::Int(axis as i64))],
            )]);
        }
        if axis == 0 {
            let nz = ctx
                .builder
                .emit1("NonZero", vec![Some(mask)], DataType::Int64, Vec::new());
            let coords = ctx.builder.transpose(nz, vec![1, 0]);
            return Ok(vec![ctx.builder.gather_nd(x, coords, 0)]);
        }
    }
    // Multiple leading contiguous integer indices [i0, i1, ...]: broadcast + Stack -> GatherND!
    let contiguous_leading = non_none
        .iter()
        .enumerate()
        .all(|(k, &(ax, v))| ax == k && !is_mask_dtype(ctx.builder.dtype(v)));
    if contiguous_leading {
        let casted: Vec<ValueId> = non_none
            .iter()
            .map(|&(_, v)| ctx.builder.cast(v, DataType::Int64))
            .collect();
        // Broadcast all index tensors to a common shape by summing zero-multiplied copies.
        let mut b_shape_acc = casted[0];
        let zero = ctx.builder.const_i64(0);
        for &c in &casted[1..] {
            let z = ctx.builder.mul(c, zero);
            b_shape_acc = ctx.builder.add(b_shape_acc, z);
        }
        let b_shape = ctx.builder.shape(b_shape_acc, None, None);
        let stacked: Vec<ValueId> = casted
            .into_iter()
            .map(|c| {
                let exp = ctx.builder.expand(c, b_shape);
                ctx.builder.unsqueeze(exp, &[-1])
            })
            .collect();
        let coords = ctx.builder.concat(&stacked, -1);
        return Ok(vec![ctx.builder.gather_nd(x, coords, 0)]);
    }

    Err(ctx.err(
        "complex non-contiguous multi-tensor indexing is not supported in Phase 1; \
         simplify indexing to contiguous leading integer indices or single-axis gather",
    ))
}

fn emit_index_put(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let indices = ctx.opt_tensor_list_arg("indices", 1)?;
    let vals_raw = ctx.tensor_arg("values", 2)?;
    let values = ctx.builder.cast_like(vals_raw, x);
    let accumulate = ctx.bool_arg("accumulate", 3, Some(false))?;
    let reduction = if accumulate { Some("add") } else { None };

    let non_none: Vec<(usize, ValueId)> = indices
        .iter()
        .enumerate()
        .filter_map(|(i, opt)| opt.map(|v| (i, v)))
        .collect();
    if non_none.is_empty() {
        let shape = ctx.builder.shape(x, None, None);
        let expanded = ctx.builder.expand(values, shape);
        return Ok(vec![if accumulate {
            ctx.builder.add(x, expanded)
        } else {
            expanded
        }]);
    }

    let leading_contiguous = non_none
        .iter()
        .enumerate()
        .all(|(k, &(ax, v))| ax == k && !is_mask_dtype(ctx.builder.dtype(v)));
    if leading_contiguous {
        let casted: Vec<ValueId> = non_none
            .iter()
            .map(|&(_, v)| ctx.builder.cast(v, DataType::Int64))
            .collect();
        let zero = ctx.builder.const_i64(0);
        let mut b_acc = casted[0];
        for &c in &casted[1..] {
            let cz = ctx.builder.mul(c, zero);
            b_acc = ctx.builder.add(b_acc, cz);
        }
        let b_shape = ctx.builder.shape(b_acc, None, None);
        let stacked: Vec<ValueId> = casted
            .into_iter()
            .map(|c| {
                let exp = ctx.builder.expand(c, b_shape);
                ctx.builder.unsqueeze(exp, &[-1])
            })
            .collect();
        let coords = ctx.builder.concat(&stacked, -1);
        let trailing = ctx.builder.shape(x, Some(non_none.len() as i64), None);
        let upd_shape = ctx.builder.concat(&[b_shape, trailing], 0);
        let updates = ctx.builder.expand(values, upd_shape);
        return Ok(vec![ctx.builder.scatter_nd(x, coords, updates, reduction)]);
    }

    // Handle single non-leading axis index:
    // 1. Broadcast `values` to the PyTorch indexed-result shape `prefix + index_shape + suffix`.
    // 2. Permute the `index_shape` block to the front to match `ScatterND` on `x_p`.
    // 3. Inverse-permute the scattered result back to `x`'s original layout.
    if non_none.len() == 1
        && !is_mask_dtype(ctx.builder.dtype(non_none[0].1))
        && let Some(rank) = ctx.builder.rank(x)
        && let Some(idx_rank) = ctx.builder.rank(non_none[0].1)
    {
        let (axis, idx) = non_none[0];
        let mut to_front: Vec<i64> = vec![axis as i64];
        for a in 0..rank {
            if a != axis {
                to_front.push(a as i64);
            }
        }
        let mut inv_perm = vec![0i64; rank];
        for (new_pos, &old_pos) in to_front.iter().enumerate() {
            inv_perm[old_pos as usize] = new_pos as i64;
        }
        let x_p = ctx.builder.transpose(x, to_front);
        let idx_i64 = ctx.builder.cast(idx, DataType::Int64);
        let coords = ctx.builder.unsqueeze(idx_i64, &[-1]);
        let idx_shape = ctx.builder.shape(idx_i64, None, None);

        let mut indexed_parts = Vec::new();
        if axis > 0 {
            indexed_parts.push(ctx.builder.shape(x, Some(0), Some(axis as i64)));
        }
        indexed_parts.push(idx_shape);
        if axis + 1 < rank {
            indexed_parts.push(ctx.builder.shape(x, Some((axis + 1) as i64), None));
        }
        let indexed_shape = if indexed_parts.len() == 1 {
            indexed_parts[0]
        } else {
            ctx.builder.concat(&indexed_parts, 0)
        };
        let vals_bcast = ctx.builder.expand(values, indexed_shape);

        let suffix_rank = rank - 1 - axis;
        let mut move_idx_front = Vec::with_capacity(axis + idx_rank + suffix_rank);
        for k in 0..idx_rank {
            move_idx_front.push((axis + k) as i64);
        }
        for p in 0..axis {
            move_idx_front.push(p as i64);
        }
        for s in 0..suffix_rank {
            move_idx_front.push((axis + idx_rank + s) as i64);
        }
        let updates = if move_idx_front
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as i64)
        {
            vals_bcast
        } else {
            ctx.builder.transpose(vals_bcast, move_idx_front)
        };

        let scattered = ctx.builder.scatter_nd(x_p, coords, updates, reduction);
        return Ok(vec![ctx.builder.transpose(scattered, inv_perm)]);
    }

    Err(ctx.err(
        "index_put with non-contiguous multi-axis indices is not supported in Phase 1; \
         use slice_scatter, scatter, or leading contiguous index tensors",
    ))
}

fn emit_reduction(
    ctx: &mut LoweringCtx<'_, '_>,
    op_type: &str,
    x: ValueId,
    dims: Option<&[i64]>,
    keepdim: bool,
    explicit_dtype: Option<DataType>,
    integral_to_long: bool,
) -> Result<Vec<ValueId>> {
    let in_dt = ctx.builder.dtype(x);
    let (accum_dt, out_dt) = reduction_dtypes(in_dt, explicit_dtype, integral_to_long);
    let x_work = ctx.builder.cast(x, accum_dt);
    let axes = dims.map(|d| ctx.builder.const_i64_vec(d));
    let res = ctx.builder.reduce(op_type, x_work, axes, keepdim, false);
    Ok(vec![ctx.builder.cast(res, out_dt)])
}

fn emit_var_std(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let raw = ctx.tensor_arg("self", 0)?;
    let x = ensure_float(ctx, raw);
    let dt = ctx.builder.dtype(x);
    let is_std = target.starts_with("aten.std");
    let with_mean = target.contains("_mean");

    let (dims, correction, keepdim) = if target.ends_with(".default") {
        let unbiased = ctx.bool_arg("unbiased", 1, Some(true))?;
        (None, if unbiased { 1.0 } else { 0.0 }, false)
    } else if target.ends_with(".dim") {
        let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
        let unbiased = ctx.bool_arg("unbiased", 2, Some(true))?;
        let kd = ctx.bool_arg("keepdim", 3, Some(false))?;
        (dims, if unbiased { 1.0 } else { 0.0 }, kd)
    } else {
        // .correction
        let dims = ctx.opt_ints_arg("dim", 1)?.filter(|d| !d.is_empty());
        let corr = ctx.float_arg("correction", 2, Some(1.0))?;
        let kd = ctx.bool_arg("keepdim", 3, Some(false))?;
        (dims, corr, kd)
    };

    let axes = dims.as_ref().map(|d| ctx.builder.const_i64_vec(d));
    let mean_keep = ctx.builder.reduce("ReduceMean", x, axes, true, false);
    let diff = ctx.builder.sub(x, mean_keep);
    let sq = ctx.builder.mul(diff, diff);
    let mut var = ctx.builder.reduce("ReduceMean", sq, axes, keepdim, false);
    if correction != 0.0 {
        let shape = ctx.builder.shape(x, None, None);
        let dim_sizes = match axes {
            Some(ax) => ctx.builder.gather(shape, ax, 0),
            None => shape,
        };
        let prod = ctx
            .builder
            .reduce("ReduceProd", dim_sizes, None, false, false);
        let n = ctx.builder.cast(prod, dt);
        let corr = ctx.builder.const_scalar(correction, dt)?;
        let zero = ctx.builder.const_scalar(0.0, dt)?;
        let n_minus_c = ctx.builder.sub(n, corr);
        let denom = ctx.builder.max2(n_minus_c, zero);
        let numer = ctx.builder.mul(var, n);
        var = ctx.builder.div(numer, denom);
    }
    let stat = if is_std { ctx.builder.sqrt(var) } else { var };
    if with_mean {
        let mean_out = if keepdim {
            mean_keep
        } else {
            ctx.builder.reduce("ReduceMean", x, axes, false, false)
        };
        Ok(vec![stat, mean_out])
    } else {
        Ok(vec![stat])
    }
}
