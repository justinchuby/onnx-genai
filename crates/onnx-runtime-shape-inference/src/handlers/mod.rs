//! Built-in operator inference rules.
//!
//! Each rule is a small pure function over an [`InferenceContext`]. Rules are
//! grouped by family and wired into the [`InferenceRegistry`] by
//! [`register_all`]. The Phase-1 coverage targets the transformer + CNN op set
//! needed to fully infer BERT-class graphs without executing them; see the
//! crate docs for the full list.

use crate::registry::InferenceRegistry;

mod container;
pub(crate) mod custom_ops;
mod data_ops;
mod dequantize_packed;
mod einsum;
mod elementwise;
mod generator;
mod linalg;
mod loss;
mod ml;
mod movement;
mod norm;
mod packed_routed;
mod pooling;
mod recurrent;
mod roi_align;
mod selection;
mod sequence;
mod signal;
mod storage_attention;
mod text;

/// Normalise an ONNX axis (which may be negative) into `0..rank`.
///
/// Negative axes count from the end. The result is clamped into `0..=rank-1`
/// for indexing an existing dimension (`rank` must be ≥ 1).
pub(crate) fn norm_axis(axis: i64, rank: usize) -> usize {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    a.clamp(0, r.saturating_sub(1)) as usize
}

/// Normalize an axis without clamping invalid values or overflowing.
pub(crate) fn checked_axis(axis: i64, rank: usize) -> Option<usize> {
    let rank = i64::try_from(rank).ok()?;
    let normalized = if axis < 0 {
        axis.checked_add(rank)?
    } else {
        axis
    };
    (0..rank)
        .contains(&normalized)
        .then(|| usize::try_from(normalized).ok())
        .flatten()
}

/// Populate `registry` with every built-in rule.
pub fn register_all(registry: &mut InferenceRegistry) {
    custom_ops::register(registry);
    elementwise::register(registry);
    linalg::register(registry);
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::storage_attention::OP,
        1,
        storage_attention::infer,
    );
    norm::register(registry);
    packed_routed::register(registry);
    movement::register(registry);
    data_ops::register(registry);
    registry.register("", "DequantizePacked", 29, dequantize_packed::infer);
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::PACKED_ADD,
        1,
        dequantize_packed::infer_packed_output,
    );
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::GET_ROWS_BACK,
        1,
        infer_ggml_get_rows_back,
    );
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::REPEAT_BACK,
        1,
        infer_ggml_repeat_back,
    );
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::IM2COL_BACK,
        1,
        |ctx| {
            let spec = onnx_runtime_ir::ai_ggml::im2col::Backward::from_node(ctx.node).map_err(
                |detail| crate::error::ShapeInferError::Invalid {
                    op: ctx.node.op_type.clone(),
                    detail,
                },
            )?;
            ctx.set_output(
                0,
                onnx_runtime_ir::DataType::Float32,
                spec.output
                    .into_iter()
                    .map(|dim| crate::dim_expr::DimExpr::constant(dim as i64))
                    .collect(),
            );
            Ok(())
        },
    );
    for op in onnx_runtime_ir::ai_ggml::reduction::Reduction::ALL {
        registry.register(
            onnx_runtime_ir::RUNTIME_DOMAIN,
            op.name(),
            1,
            infer_ggml_reduction,
        );
    }
    for op in [
        onnx_runtime_ir::ai_ggml::selection::TOP_K,
        onnx_runtime_ir::ai_ggml::selection::ARG_SORT,
    ] {
        registry.register(onnx_runtime_ir::RUNTIME_DOMAIN, op, 1, infer_ggml_selection);
    }
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::geometry::UPSCALE,
        1,
        infer_ggml_upscale,
    );
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::POOL_2D_BACK,
        1,
        |ctx| {
            if let Some(shape) = ctx.input_shape(1) {
                ctx.set_output(0, onnx_runtime_ir::DataType::Float32, shape.to_vec());
            }
            Ok(())
        },
    );
    for kind in onnx_runtime_ir::ai_ggml::normalization::Kind::ALL {
        registry.register(
            onnx_runtime_ir::RUNTIME_DOMAIN,
            kind.name(),
            1,
            infer_ggml_same_shape,
        );
    }
    registry.register(
        onnx_runtime_ir::RUNTIME_DOMAIN,
        onnx_runtime_ir::ai_ggml::movement::PACKED_CPY,
        1,
        dequantize_packed::infer_packed_output,
    );
    for &kind in onnx_runtime_ir::ai_ggml::unary::Kind::ALL {
        if !kind.direct() {
            registry.register(
                onnx_runtime_ir::RUNTIME_DOMAIN,
                kind.name(),
                1,
                infer_ggml_same_shape,
            );
        }
    }
    for op in [
        onnx_runtime_ir::ai_ggml::RWKV_WKV6,
        onnx_runtime_ir::ai_ggml::RWKV_WKV7,
        onnx_runtime_ir::ai_ggml::GATED_LINEAR_ATTN,
    ] {
        registry.register(
            onnx_runtime_ir::ai_ggml::DOMAIN,
            op,
            onnx_runtime_ir::ai_ggml::VERSION,
            infer_ai_ggml_recurrent,
        );
    }
    for op in [
        onnx_runtime_ir::ai_ggml::DSV4_HC_COMB,
        onnx_runtime_ir::ai_ggml::DSV4_HC_PRE,
        onnx_runtime_ir::ai_ggml::DSV4_HC_PRE_GATED,
        onnx_runtime_ir::ai_ggml::DSV4_HC_POST,
        onnx_runtime_ir::ai_ggml::LIGHTNING_INDEXER,
        onnx_runtime_ir::ai_ggml::TOP_K_MASK,
    ] {
        registry.register(
            onnx_runtime_ir::ai_ggml::DOMAIN,
            op,
            onnx_runtime_ir::ai_ggml::VERSION,
            infer_ai_ggml_dsa_hc,
        );
    }
    pooling::register(registry);
    for version in onnx_runtime_ir::roi_align::VERSIONS {
        registry.register("", "RoiAlign", version, roi_align::infer);
    }

    recurrent::register(registry);
    selection::register(registry);
    sequence::register(registry);
    generator::register(registry);
    einsum::register(registry);
    signal::register(registry);
    loss::register(registry);
    ml::register(registry);
    text::register(registry);
    container::register(registry);
}

pub(crate) fn register_native_einsum(registry: &mut InferenceRegistry) {
    einsum::register_native(registry);
}

fn infer_ggml_get_rows_back(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    let concrete = |index| {
        ctx.input_shape(index)?
            .iter()
            .map(|d| usize::try_from(d.as_const()?).ok())
            .collect::<Option<Vec<_>>>()
    };
    let (Some(updates), Some(ids)) = (concrete(0), concrete(1)) else {
        return Ok(());
    };
    let output = onnx_runtime_ir::ai_ggml::reduction::get_rows_back_shape(ctx.node, &updates, &ids)
        .map_err(|detail| crate::error::ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail,
        })?;
    ctx.set_output(
        0,
        onnx_runtime_ir::DataType::Float32,
        output
            .into_iter()
            .map(|n| crate::dim_expr::DimExpr::constant(n as i64))
            .collect(),
    );
    Ok(())
}

fn infer_ggml_repeat_back(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    let (Some(dtype), Some(shape)) = (ctx.input_dtype(0), ctx.input_shape(0)) else {
        return Ok(());
    };
    let Some(source) = shape
        .iter()
        .map(|d| usize::try_from(d.as_const()?).ok())
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(());
    };
    let target = onnx_runtime_ir::ai_ggml::reduction::repeat_back_shape(ctx.node, dtype, &source)
        .map_err(|detail| crate::error::ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    })?;
    ctx.set_output(
        0,
        dtype,
        target
            .into_iter()
            .map(|n| crate::dim_expr::DimExpr::constant(n as i64))
            .collect(),
    );
    Ok(())
}

fn infer_ggml_reduction(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    use onnx_runtime_ir::ai_ggml::reduction::Reduction;
    let invalid = |detail| crate::error::ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    };
    let op = Reduction::parse(&ctx.node.op_type)
        .ok_or_else(|| invalid("use a registered ggml reduction".into()))?;
    let (Some(dtype), Some(shape)) = (ctx.input_dtype(0), ctx.input_shape(0)) else {
        return Ok(());
    };
    let Some(dims) = shape
        .iter()
        .map(|d| usize::try_from(d.as_const()?).ok())
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(());
    };
    let (dtype, output) = op.signature(dtype, &dims).map_err(invalid)?;
    ctx.set_output(
        0,
        dtype,
        output
            .into_iter()
            .map(|n| crate::dim_expr::DimExpr::constant(n as i64))
            .collect(),
    );
    Ok(())
}

fn infer_ggml_selection(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    use onnx_runtime_ir::{DataType, ai_ggml::selection::Selection};
    let invalid = |detail| crate::error::ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    };
    let spec = Selection::from_node(ctx.node).map_err(&invalid)?;
    let (Some(dtype), Some(shape)) = (ctx.input_dtype(0), ctx.input_shape(0)) else {
        return Ok(());
    };
    let Some(dims) = shape
        .iter()
        .map(|d| usize::try_from(d.as_const()?).ok())
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(());
    };
    let output = spec.output_shape(dtype, &dims).map_err(invalid)?;
    ctx.set_output(
        0,
        DataType::Int32,
        output
            .into_iter()
            .map(|n| crate::dim_expr::DimExpr::constant(n as i64))
            .collect(),
    );
    Ok(())
}

fn infer_ggml_upscale(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    let spec =
        onnx_runtime_ir::ai_ggml::geometry::Upscale::from_node(ctx.node).map_err(|detail| {
            crate::error::ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail,
            }
        })?;
    ctx.set_output(
        0,
        onnx_runtime_ir::DataType::Float32,
        spec.dims
            .into_iter()
            .map(|n| crate::dim_expr::DimExpr::constant(n as i64))
            .collect(),
    );
    Ok(())
}

fn infer_ggml_same_shape(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    let (Some(dtype), Some(shape)) = (ctx.input_dtype(0), ctx.input_shape(0)) else {
        return Ok(());
    };
    ctx.set_output(0, dtype, shape.to_vec());
    Ok(())
}

fn infer_ai_ggml_recurrent(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    use onnx_runtime_ir::{DataType, ai_ggml};
    let state_idx = match ctx.node.op_type.as_str() {
        ai_ggml::RWKV_WKV6 => 5,
        ai_ggml::RWKV_WKV7 => 6,
        ai_ggml::GATED_LINEAR_ATTN => 4,
        _ => return Ok(()),
    };
    if let Some(seq_shape) = ctx.input_shape(0) {
        ctx.set_output(0, DataType::Float32, seq_shape.to_vec());
    }
    if let Some(state_shape) = ctx.input_shape(state_idx) {
        ctx.set_output(1, DataType::Float32, state_shape.to_vec());
    }
    Ok(())
}

fn infer_ai_ggml_dsa_hc(
    ctx: &mut crate::context::InferenceContext,
) -> Result<(), crate::error::ShapeInferError> {
    use crate::dim_expr::DimExpr;
    use onnx_runtime_ir::{DataType, ai_ggml};
    match ctx.node.op_type.as_str() {
        ai_ggml::DSV4_HC_COMB => {
            if let Some(mix_shape) = ctx.input_shape(0)
                && mix_shape.len() == 2
                && let Some(width) = mix_shape[1]
                    .as_const()
                    .and_then(|v| usize::try_from(v).ok())
                && let Some(lanes) = width
                    .checked_add(1)
                    .map(usize::isqrt)
                    .and_then(|r| r.checked_sub(1))
                    .filter(|&n| n > 0 && n.checked_mul(n + 2) == Some(width))
            {
                ctx.set_output(
                    0,
                    DataType::Float32,
                    vec![
                        mix_shape[0].clone(),
                        DimExpr::constant(lanes as i64),
                        DimExpr::constant(lanes as i64),
                    ],
                );
            }
        }
        ai_ggml::DSV4_HC_PRE | ai_ggml::DSV4_HC_PRE_GATED => {
            if let (Some(dtype), Some(x_shape)) = (ctx.input_dtype(0), ctx.input_shape(0))
                && x_shape.len() == 3
            {
                ctx.set_output(0, dtype, vec![x_shape[0].clone(), x_shape[2].clone()]);
            }
        }
        ai_ggml::DSV4_HC_POST => {
            if let (Some(dtype), Some(res_shape)) = (ctx.input_dtype(1), ctx.input_shape(1)) {
                ctx.set_output(0, dtype, res_shape.to_vec());
            }
        }
        ai_ggml::LIGHTNING_INDEXER => {
            if let (Some(q_shape), Some(mask_shape)) = (ctx.input_shape(0), ctx.input_shape(3))
                && q_shape.len() == 4
                && mask_shape.len() == 3
            {
                ctx.set_output(
                    0,
                    DataType::Float32,
                    vec![
                        q_shape[0].clone(),
                        q_shape[1].clone(),
                        mask_shape[2].clone(),
                    ],
                );
            }
        }
        ai_ggml::TOP_K_MASK => {
            if let (Some(mask_dtype), Some(picks_shape), Some(mask_shape)) =
                (ctx.input_dtype(1), ctx.input_shape(0), ctx.input_shape(1))
                && picks_shape.len() == 4
                && mask_shape.len() == 4
            {
                ctx.set_output(
                    0,
                    mask_dtype,
                    vec![
                        picks_shape[0].clone(),
                        picks_shape[1].clone(),
                        picks_shape[2].clone(),
                        mask_shape[3].clone(),
                    ],
                );
            }
        }
        _ => {}
    }
    Ok(())
}
