//! Lowering for ATen embedding ops (ported from `torch-onnx/_torchlib/ops/embedding.py`).

use onnx_runtime_ir::{DataType, ValueId};

use super::{DispatchOutcome, LoweringCtx};
use crate::error::Result;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "aten.embedding.default" | "aten.embedding_renorm.default"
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
        "aten.embedding.default" => {
            let weight = ctx.tensor_arg("weight", 0)?;
            let indices = ctx.tensor_arg("indices", 1)?;
            let indices = if ctx.builder.dtype(indices) == DataType::Int64
                || ctx.builder.dtype(indices) == DataType::Int32
            {
                indices
            } else {
                ctx.builder.cast(indices, DataType::Int64)
            };
            Ok(ctx.builder.gather(weight, indices, 0))
        }
        "aten.embedding_renorm.default" => {
            let weight = ctx.tensor_arg("self", 0)?;
            let indices = ctx.tensor_arg("indices", 1)?;
            let max_norm = ctx.float_arg("max_norm", 2, None)?;
            let norm_type = ctx.float_arg("norm_type", 3, Some(2.0))?;
            let indices_i64 = ctx.builder.cast(indices, DataType::Int64);
            let flat = ctx.builder.const_i64_vec(&[-1]);
            let flat_idx = ctx.builder.reshape(indices_i64, flat, false);
            let gathered = ctx.builder.gather(weight, flat_idx, 0);
            let axes = ctx.builder.const_i64_vec(&[1]);
            let norm = if (norm_type - 1.0).abs() < 1e-6 {
                ctx.builder
                    .reduce("ReduceL1", gathered, Some(axes), true, false)
            } else if (norm_type - 2.0).abs() < 1e-6 {
                ctx.builder
                    .reduce("ReduceL2", gathered, Some(axes), true, false)
            } else {
                let abs_w = ctx.builder.abs(gathered);
                let p = ctx
                    .builder
                    .const_scalar(norm_type, ctx.builder.dtype(weight))?;
                let inv_p = ctx
                    .builder
                    .const_scalar(1.0 / norm_type, ctx.builder.dtype(weight))?;
                let pw = ctx.builder.pow(abs_w, p);
                let sum = ctx.builder.reduce("ReduceSum", pw, Some(axes), true, false);
                ctx.builder.pow(sum, inv_p)
            };
            let dt = ctx.builder.dtype(weight);
            let max_n = ctx.builder.const_scalar(max_norm, dt)?;
            let eps = ctx.builder.const_scalar(1e-7, dt)?;
            let denom = ctx.builder.add(norm, eps);
            let scale = ctx.builder.div(max_n, denom);
            let scaled = ctx.builder.mul(gathered, scale);
            let gt = ctx.builder.greater(norm, max_n);
            let renormed = ctx.builder.where_op(gt, scaled, gathered);
            let unsqueezed_idx = ctx.builder.unsqueeze(flat_idx, &[1]);
            Ok(ctx
                .builder
                .scatter_nd(weight, unsqueezed_idx, renormed, None))
        }
        _ => unreachable!(),
    }
}
