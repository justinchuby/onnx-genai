//! Lowering for `torch.ops.prims.*` operators (ported from `torch-onnx/_torchlib/ops/prims.py`).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use super::{DispatchOutcome, LoweringCtx};
use crate::builder::ShapeElement;
use crate::error::Result;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "prims.abs.default"
            | "prims.acos.default"
            | "prims.acosh.default"
            | "prims.add.default"
            | "prims.asin.default"
            | "prims.asinh.default"
            | "prims.atan.default"
            | "prims.atanh.default"
            | "prims.broadcast_in_dim.default"
            | "prims.ceil.default"
            | "prims.clone.default"
            | "prims.convert_element_type.default"
            | "prims.copy_to.default"
            | "prims.cos.default"
            | "prims.cosh.default"
            | "prims.device_put.default"
            | "prims.div.default"
            | "prims.eq.default"
            | "prims.erf.default"
            | "prims.exp.default"
            | "prims.floor.default"
            | "prims.ge.default"
            | "prims.gt.default"
            | "prims.iota.default"
            | "prims.le.default"
            | "prims.log.default"
            | "prims.lt.default"
            | "prims.mul.default"
            | "prims.ne.default"
            | "prims.neg.default"
            | "prims.pow.default"
            | "prims.remainder.default"
            | "prims.reshape.default"
            | "prims.resize.default"
            | "prims.round.default"
            | "prims.sin.default"
            | "prims.sinh.default"
            | "prims.sqrt.default"
            | "prims.squeeze.default"
            | "prims.sub.default"
            | "prims.sum.default"
            | "prims.tan.default"
            | "prims.tanh.default"
            | "prims.transpose.default"
            | "prims.var.default"
            | "prims.where.default"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<ValueId> {
    match target {
        "prims.abs.default" => unary_same(ctx, "Abs"),
        "prims.acos.default" => unary_same(ctx, "Acos"),
        "prims.acosh.default" => unary_same(ctx, "Acosh"),
        "prims.asin.default" => unary_same(ctx, "Asin"),
        "prims.asinh.default" => unary_same(ctx, "Asinh"),
        "prims.atan.default" => unary_same(ctx, "Atan"),
        "prims.atanh.default" => unary_same(ctx, "Atanh"),
        "prims.ceil.default" => unary_same(ctx, "Ceil"),
        "prims.cos.default" => unary_same(ctx, "Cos"),
        "prims.cosh.default" => unary_same(ctx, "Cosh"),
        "prims.erf.default" => unary_same(ctx, "Erf"),
        "prims.exp.default" => unary_same(ctx, "Exp"),
        "prims.floor.default" => unary_same(ctx, "Floor"),
        "prims.log.default" => unary_same(ctx, "Log"),
        "prims.neg.default" => unary_same(ctx, "Neg"),
        "prims.round.default" => unary_same(ctx, "Round"),
        "prims.sin.default" => unary_same(ctx, "Sin"),
        "prims.sinh.default" => unary_same(ctx, "Sinh"),
        "prims.sqrt.default" => unary_same(ctx, "Sqrt"),
        "prims.tan.default" => unary_same(ctx, "Tan"),
        "prims.tanh.default" => unary_same(ctx, "Tanh"),
        "prims.device_put.default" | "prims.clone.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            Ok(ctx.builder.identity(a))
        }
        "prims.copy_to.default" => {
            let src = ctx.tensor_arg("src", 1)?;
            let dst = ctx.tensor_arg("dst", 0)?;
            Ok(ctx.builder.cast_like(src, dst))
        }
        "prims.convert_element_type.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let to = ctx
                .opt_dtype_arg("dtype", 1)?
                .ok_or_else(|| ctx.err("prims.convert_element_type requires a valid dtype"))?;
            Ok(ctx.builder.cast(a, to))
        }
        "prims.add.default" => binary_same(ctx, "Add"),
        "prims.sub.default" => binary_same(ctx, "Sub"),
        "prims.mul.default" => binary_same(ctx, "Mul"),
        "prims.div.default" => binary_same(ctx, "Div"),
        "prims.pow.default" => binary_same(ctx, "Pow"),
        "prims.eq.default" => binary_bool(ctx, "Equal"),
        "prims.ge.default" => binary_bool(ctx, "GreaterOrEqual"),
        "prims.gt.default" => binary_bool(ctx, "Greater"),
        "prims.le.default" => binary_bool(ctx, "LessOrEqual"),
        "prims.lt.default" => binary_bool(ctx, "Less"),
        "prims.ne.default" => {
            let eq = binary_bool(ctx, "Equal")?;
            Ok(ctx.builder.not(eq))
        }
        "prims.remainder.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let b = ctx.tensor_arg("b", 1)?;
            let dt = ctx.builder.dtype(a);
            let fmod = i64::from(dt.is_float());
            Ok(ctx.builder.emit1(
                "Mod",
                vec![Some(a), Some(b)],
                dt,
                vec![("fmod", Attribute::Int(fmod))],
            ))
        }
        "prims.where.default" => {
            let pred = ctx.tensor_arg("pred", 0)?;
            let a = ctx.tensor_arg("a", 1)?;
            let b = ctx.tensor_arg("b", 2)?;
            Ok(ctx.builder.where_op(pred, a, b))
        }
        "prims.reshape.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let shape_elems = ctx.symints_arg("shape", 1)?;
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            Ok(ctx.builder.reshape(a, shape, true))
        }
        "prims.resize.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let shape_elems = ctx.symints_arg("shape", 1)?;
            let shape = ctx.builder.build_shape_tensor(&shape_elems);
            Ok(ctx.builder.expand(a, shape))
        }
        "prims.broadcast_in_dim.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let shape_elems = ctx.symints_arg("shape", 1)?;
            let bcast_dims = ctx
                .opt_ints_arg("broadcast_dimensions", 2)?
                .unwrap_or_default();
            let target_shape = ctx.builder.build_shape_tensor(&shape_elems);
            if bcast_dims.is_empty() {
                return Ok(ctx.builder.expand(a, target_shape));
            }
            let target_rank = shape_elems.len();
            let mut inter = vec![ShapeElement::Static(1); target_rank];
            for (i, &bdim) in bcast_dims.iter().enumerate() {
                let d = ctx.builder.shape(a, Some(i as i64), Some((i + 1) as i64));
                inter[bdim as usize] = ShapeElement::Dynamic(d);
            }
            let inter_shape = ctx.builder.build_shape_tensor(&inter);
            let reshaped = ctx.builder.reshape(a, inter_shape, true);
            Ok(ctx.builder.expand(reshaped, target_shape))
        }
        "prims.squeeze.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let dims = ctx.opt_ints_arg("dimensions", 1)?.unwrap_or_default();
            if dims.is_empty() {
                Ok(ctx.builder.identity(a))
            } else {
                let axes = ctx.builder.const_i64_vec(&dims);
                Ok(ctx.builder.squeeze(a, Some(axes)))
            }
        }
        "prims.transpose.default" => {
            let a = ctx.tensor_arg("a", 0)?;
            let perm = ctx
                .opt_ints_arg("permutation", 1)?
                .ok_or_else(|| ctx.err("prims.transpose requires permutation"))?;
            Ok(ctx.builder.transpose(a, perm))
        }
        "prims.sum.default" => {
            let inp = ctx.tensor_arg("inp", 0)?;
            let dims = ctx.opt_ints_arg("dims", 1)?;
            let out_dtype = ctx.opt_dtype_arg("output_dtype", 2)?;
            let axes = dims
                .filter(|d| !d.is_empty())
                .map(|d| ctx.builder.const_i64_vec(&d));
            let res = ctx.builder.reduce("ReduceSum", inp, axes, false, false);
            Ok(match out_dtype {
                Some(dt) => ctx.builder.cast(res, dt),
                None => res,
            })
        }
        "prims.var.default" => {
            let inp = ctx.tensor_arg("inp", 0)?;
            let dims = ctx.opt_ints_arg("dims", 1)?.filter(|d| !d.is_empty());
            let correction = ctx.float_arg("correction", 2, Some(1.0))?;
            let out_dtype = ctx.opt_dtype_arg("output_dtype", 3)?;
            let axes = dims.as_ref().map(|d| ctx.builder.const_i64_vec(d));
            let mean = ctx.builder.reduce("ReduceMean", inp, axes, true, false);
            let diff = ctx.builder.sub(inp, mean);
            let sq = ctx.builder.mul(diff, diff);
            let mut var = ctx.builder.reduce("ReduceMean", sq, axes, false, false);
            if correction != 0.0 {
                let inp_shape = ctx.builder.shape(inp, None, None);
                let dim_sizes = match axes {
                    Some(ax) => ctx.builder.gather(inp_shape, ax, 0),
                    None => inp_shape,
                };
                let numel = ctx
                    .builder
                    .reduce("ReduceProd", dim_sizes, None, false, false);
                let numel_f = ctx.builder.cast_like(numel, inp);
                let corr = ctx
                    .builder
                    .const_scalar(correction, ctx.builder.dtype(inp))?;
                let denom = ctx.builder.sub(numel_f, corr);
                let numer = ctx.builder.mul(var, numel_f);
                var = ctx.builder.div(numer, denom);
            }
            Ok(match out_dtype {
                Some(dt) => ctx.builder.cast(var, dt),
                None => var,
            })
        }
        "prims.iota.default" => {
            let length = ctx.int_arg("length", 0, None)?;
            let start = ctx.int_arg("start", 1, Some(0))?;
            let step = ctx.int_arg("step", 2, Some(1))?;
            let dtype = ctx.opt_dtype_arg("dtype", 3)?.unwrap_or(DataType::Int64);
            let limit = start + length * step;
            let s = ctx.builder.const_i64(start);
            let l = ctx.builder.const_i64(limit);
            let d = ctx.builder.const_i64(step);
            let r = ctx.builder.range(s, l, d);
            Ok(ctx.builder.cast(r, dtype))
        }
        _ => unreachable!(),
    }
}

fn unary_same(ctx: &mut LoweringCtx<'_, '_>, op_type: &str) -> Result<ValueId> {
    let a = ctx.tensor_arg("a", 0)?;
    let dt = ctx.builder.dtype(a);
    Ok(ctx.builder.emit1(op_type, vec![Some(a)], dt, Vec::new()))
}

fn binary_same(ctx: &mut LoweringCtx<'_, '_>, op_type: &str) -> Result<ValueId> {
    let a = ctx.tensor_arg("a", 0)?;
    let b = ctx.tensor_arg("b", 1)?;
    let dt = ctx.builder.dtype(a);
    Ok(ctx
        .builder
        .emit1(op_type, vec![Some(a), Some(b)], dt, Vec::new()))
}

fn binary_bool(ctx: &mut LoweringCtx<'_, '_>, op_type: &str) -> Result<ValueId> {
    let a = ctx.tensor_arg("a", 0)?;
    let b = ctx.tensor_arg("b", 1)?;
    Ok(ctx
        .builder
        .emit1(op_type, vec![Some(a), Some(b)], DataType::Bool, Vec::new()))
}
