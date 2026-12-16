//! Lowering for `torch.sym_*`, `aten.sym_size`, Python `operator.*`, and `math.*` symbolic ops.

use onnx_runtime_ir::DataType;

use super::{DispatchOutcome, LoweringCtx};
use crate::error::Result;
use crate::promotion::PromotionKind;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "torch.sym_float"
            | "sym_float"
            | "torch.sym_int"
            | "sym_int"
            | "torch.sym_max"
            | "sym_max"
            | "torch.sym_min"
            | "sym_min"
            | "torch.sym_not"
            | "sym_not"
            | "torch.sym_sum"
            | "sym_sum"
            | "torch.sym_ite"
            | "sym_ite"
            | "aten.sym_size.int"
            | "aten.sym_numel.default"
            | "aten.sym_storage_offset.default"
            | "operator.add"
            | "_operator.add"
            | "operator.sub"
            | "_operator.sub"
            | "operator.mul"
            | "_operator.mul"
            | "operator.truediv"
            | "_operator.truediv"
            | "operator.floordiv"
            | "_operator.floordiv"
            | "operator.mod"
            | "_operator.mod"
            | "operator.pow"
            | "_operator.pow"
            | "operator.neg"
            | "_operator.neg"
            | "operator.abs"
            | "_operator.abs"
            | "operator.eq"
            | "_operator.eq"
            | "operator.ne"
            | "_operator.ne"
            | "operator.lt"
            | "_operator.lt"
            | "operator.le"
            | "_operator.le"
            | "operator.gt"
            | "_operator.gt"
            | "operator.ge"
            | "_operator.ge"
            | "operator.and_"
            | "_operator.and_"
            | "operator.or_"
            | "_operator.or_"
            | "operator.xor"
            | "_operator.xor"
            | "operator.lshift"
            | "_operator.lshift"
            | "operator.rshift"
            | "_operator.rshift"
            | "math.ceil"
            | "math.floor"
            | "math.trunc"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<onnx_runtime_ir::ValueId> {
    match target {
        "torch.sym_float" | "sym_float" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(ctx.builder.cast(x, DataType::Float32))
        }
        "torch.sym_int" | "sym_int" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(ctx.builder.cast(x, DataType::Int64))
        }
        "torch.sym_max" | "sym_max" => {
            let a = ctx.scalar_or_tensor_arg("x", 0)?;
            let b = ctx.scalar_or_tensor_arg("y", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(ctx.builder.max2(a, b))
        }
        "torch.sym_min" | "sym_min" => {
            let a = ctx.scalar_or_tensor_arg("x", 0)?;
            let b = ctx.scalar_or_tensor_arg("y", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(ctx.builder.min2(a, b))
        }
        "torch.sym_not" | "sym_not" => {
            let x = ctx.tensor_arg("self", 0)?;
            let b = ctx.builder.cast(x, DataType::Bool);
            Ok(ctx.builder.not(b))
        }
        "torch.sym_sum" | "sym_sum" => {
            let args = ctx.symints_arg("args", 0)?;
            if args.is_empty() {
                return Ok(ctx.builder.const_i64(0));
            }
            let shape_vec = ctx.builder.build_shape_tensor(&args);
            Ok(ctx
                .builder
                .reduce("ReduceSum", shape_vec, None, false, false))
        }
        "torch.sym_ite" | "sym_ite" => {
            let cond = ctx.tensor_arg("b", 0)?;
            let cond = ctx.builder.cast(cond, DataType::Bool);
            let t = ctx.scalar_or_tensor_arg("t", 1)?;
            let f = ctx.scalar_or_tensor_arg("f", 2)?;
            let (t, f, _) = ctx.promote_pair_values(&t, &f, PromotionKind::CommonDtype)?;
            Ok(ctx.builder.where_op(cond, t, f))
        }
        "aten.sym_size.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            let shape = ctx.builder.shape(x, None, None);
            let idx = ctx.builder.const_i64(dim);
            Ok(ctx.builder.gather(shape, idx, 0))
        }
        "aten.sym_numel.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(ctx.builder.size(x))
        }
        "aten.sym_storage_offset.default" => Ok(ctx.builder.const_i64(0)),
        "operator.add" | "_operator.add" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(ctx.builder.add(a, b))
        }
        "operator.sub" | "_operator.sub" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(ctx.builder.sub(a, b))
        }
        "operator.mul" | "_operator.mul" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(ctx.builder.mul(a, b))
        }
        "operator.truediv" | "_operator.truediv" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::TrueDiv)?;
            Ok(ctx.builder.div(a, b))
        }
        "operator.floordiv" | "_operator.floordiv" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, out_dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            if out_dt.is_float() {
                let q = ctx.builder.div(a, b);
                Ok(ctx.builder.floor(q))
            } else {
                let af = ctx.builder.cast(a, DataType::Float64);
                let bf = ctx.builder.cast(b, DataType::Float64);
                let q = ctx.builder.div(af, bf);
                let fl = ctx.builder.floor(q);
                Ok(ctx.builder.cast(fl, out_dt))
            }
        }
        "operator.mod" | "_operator.mod" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, out_dt) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            let fmod = i64::from(out_dt.is_float());
            Ok(ctx.builder.emit1(
                "Mod",
                vec![Some(a), Some(b)],
                out_dt,
                vec![("fmod", onnx_runtime_ir::Attribute::Int(fmod))],
            ))
        }
        "operator.pow" | "_operator.pow" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::Default)?;
            Ok(ctx.builder.pow(a, b))
        }
        "operator.neg" | "_operator.neg" => {
            let x = ctx.tensor_arg("a", 0)?;
            Ok(ctx.builder.neg(x))
        }
        "operator.abs" | "_operator.abs" => {
            let x = ctx.tensor_arg("a", 0)?;
            Ok(ctx.builder.abs(x))
        }
        "operator.eq" | "_operator.eq" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
            Ok(ctx.builder.equal(a, b))
        }
        "operator.ne" | "_operator.ne" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
            let eq = ctx.builder.equal(a, b);
            Ok(ctx.builder.not(eq))
        }
        "operator.lt" | "_operator.lt" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
            Ok(ctx.builder.less(a, b))
        }
        "operator.le" | "_operator.le" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
            Ok(ctx.builder.less_or_equal(a, b))
        }
        "operator.gt" | "_operator.gt" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
            Ok(ctx.builder.greater(a, b))
        }
        "operator.ge" | "_operator.ge" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, _) = ctx.promote_pair_values(&a, &b, PromotionKind::AlwaysBool)?;
            Ok(ctx.builder.greater_or_equal(a, b))
        }
        "operator.and_" | "_operator.and_" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            if dt == DataType::Bool {
                Ok(ctx.builder.and(a, b))
            } else {
                Ok(ctx
                    .builder
                    .emit1("BitwiseAnd", vec![Some(a), Some(b)], dt, Vec::new()))
            }
        }
        "operator.or_" | "_operator.or_" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            if dt == DataType::Bool {
                Ok(ctx.builder.or(a, b))
            } else {
                Ok(ctx
                    .builder
                    .emit1("BitwiseOr", vec![Some(a), Some(b)], dt, Vec::new()))
            }
        }
        "operator.xor" | "_operator.xor" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            if dt == DataType::Bool {
                Ok(ctx.builder.xor(a, b))
            } else {
                Ok(ctx
                    .builder
                    .emit1("BitwiseXor", vec![Some(a), Some(b)], dt, Vec::new()))
            }
        }
        "operator.lshift" | "_operator.lshift" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            Ok(ctx.builder.emit1(
                "BitShift",
                vec![Some(a), Some(b)],
                dt,
                vec![(
                    "direction",
                    onnx_runtime_ir::Attribute::String(b"LEFT".to_vec()),
                )],
            ))
        }
        "operator.rshift" | "_operator.rshift" => {
            let a = ctx.scalar_or_tensor_arg("a", 0)?;
            let b = ctx.scalar_or_tensor_arg("b", 1)?;
            let (a, b, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            Ok(ctx.builder.emit1(
                "BitShift",
                vec![Some(a), Some(b)],
                dt,
                vec![(
                    "direction",
                    onnx_runtime_ir::Attribute::String(b"RIGHT".to_vec()),
                )],
            ))
        }
        "math.ceil" => {
            let x = ctx.tensor_arg("x", 0)?;
            let c = ctx.builder.ceil(x);
            Ok(ctx.builder.cast(c, DataType::Int64))
        }
        "math.floor" => {
            let x = ctx.tensor_arg("x", 0)?;
            let c = ctx.builder.floor(x);
            Ok(ctx.builder.cast(c, DataType::Int64))
        }
        "math.trunc" => {
            let x = ctx.tensor_arg("x", 0)?;
            Ok(ctx.builder.cast(x, DataType::Int64))
        }
        _ => unreachable!(),
    }
}
