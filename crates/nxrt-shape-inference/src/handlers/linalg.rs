//! Linear-algebra rules: `MatMul` (NumPy semantics) and `Gemm`.

use nxrt_ir::{Attribute, DataType};

use crate::context::InferenceContext;
use crate::dim_expr::DimExpr;
use crate::error::ShapeInferError;
use crate::registry::InferenceRegistry;

/// `MatMul` with full NumPy broadcasting semantics.
pub fn matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    if let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) {
        let shape = matmul_shape(ctx, &a, &b, "MatMul")?;
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// MatMulInteger has MatMul's shape and an INT32 output.
fn matmul_integer(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    if let (Some(a), Some(b)) = (a, b) {
        let shape = matmul_shape(ctx, &a, &b, "MatMulInteger")?;
        ctx.set_output(0, DataType::Int32, shape);
    }
    Ok(())
}

/// `QLinearMatMul` has MatMul's NumPy shape semantics; its output type is the
/// type of `y_zero_point` (input 7).
pub fn qlinear_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(3).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(7);
    if let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) {
        let shape = matmul_shape(ctx, &a, &b, "QLinearMatMul")?;
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// Quantized matmul with packed weights and output width supplied by `N`.
pub fn quantized_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(mut shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
        return Ok(());
    };
    let Some(dtype) = ctx.input_dtype(0) else {
        return Ok(());
    };
    let n = ctx
        .node
        .attr("N")
        .and_then(Attribute::as_int)
        .ok_or_else(|| ShapeInferError::MissingAttribute {
            op: ctx.node.op_type.clone(),
            attr: "N".into(),
        })?;
    let Some(last) = shape.last_mut() else {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 0,
            rank: 0,
            detail: "activation input must have rank ≥ 1".into(),
        });
    };
    if ctx.node.op_type == "RmsNormalizedBlockQuantizedMatMul" {
        let k = packed_positive_i64_attr(ctx, "K")?;
        if let Some(actual_k) = last.as_const()
            && actual_k != k
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: format!("activation K={actual_k} must equal attribute K={k}"),
            });
        }
        validate_projection_scale(ctx, dtype, k, 2)?;
    }
    *last = DimExpr::constant(n);
    if ctx.node.op_type == "BlockQuantizedMatMulResidual" {
        validate_projection_residual(ctx, dtype, &shape, 2)?;
    }
    ctx.set_output(0, dtype, shape);
    Ok(())
}

/// Block FP8 weights store output channels on axis zero and K on axis one.
fn block_fp8_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let (Some(activation), Some(weight), Some(dtype)) =
        (ctx.input_shape(0), ctx.input_shape(1), ctx.input_dtype(0))
    else {
        return Ok(());
    };
    let [prefix @ .., k] = activation else {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 0,
            rank: 0,
            detail: "activation must have a final K dimension".into(),
        });
    };
    let [n, weight_k] = weight else {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 1,
            rank: weight.len(),
            detail: "FP8 weight must have shape [N, K]".into(),
        });
    };
    if let (Some(k), Some(weight_k)) = (k.as_const(), weight_k.as_const())
        && k != weight_k
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("activation K {k} must equal weight K {weight_k}"),
        });
    }
    let mut output = prefix.to_vec();
    output.push(n.clone());
    ctx.set_output(0, dtype, output);
    Ok(())
}

// A residual projection may normalize its private result before addition.
// The extra scale follows the skip tensor or the input normalization scale.
fn projection_arity(ctx: &InferenceContext, base: usize) -> Result<usize, ShapeInferError> {
    let Some(epsilon) = ctx.node.attr("post_rms_epsilon") else {
        return Ok(base);
    };
    let n = packed_positive_i64_attr(ctx, "N")?;
    if epsilon.as_float().is_none()
        || ctx.node.inputs().get(base).copied().flatten().is_none()
        || ctx
            .input_dtype(base)
            .is_some_and(|d| d != DataType::Float32)
        || ctx
            .input_shape(base)
            .is_some_and(|s| s.len() != 1 || s[0].as_const().is_some_and(|v| v != n))
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!(
                "expected float post_rms_epsilon and a rank-one F32 output scale of width {n} at input {base}"
            ),
        });
    }
    Ok(base + 1)
}

fn validate_projection_residual(
    ctx: &InferenceContext,
    dtype: DataType,
    shape: &[DimExpr],
    slot: usize,
) -> Result<(), ShapeInferError> {
    let linear = ctx.node.op_type == "BlockQuantizedMatMulResidual";
    let base = if linear && let Some(gate) = ctx.node.attr("input_head_gate") {
        let heads = packed_positive_i64_attr(ctx, "input_heads")?;
        if gate.as_int() != Some(1)
            || ctx.node.attr("input_attention_opset").is_some()
            || shape.len() != 3
            || ctx.node.inputs().get(3).copied().flatten().is_none()
            || ctx.input_dtype(3).is_some_and(|t| t != DataType::Float32)
            || ctx
                .input_shape(0)
                .and_then(|s| s.last())
                .and_then(|d| d.as_const())
                .is_some_and(|k| k % heads != 0)
            || ctx.input_shape(3).is_some_and(|s| {
                s.len() != 4
                || s[2].as_const().is_some_and(|n| n != heads)
                || s[3].as_const().is_some_and(|d| d != 1)
                || s[..2].iter().zip(shape).any(
                    |(a, b)| matches!((a.as_const(), b.as_const()), (Some(x), Some(y)) if x != y),
                )
            })
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "expected a Float32 head gate [batch, sequence, input_heads, 1] with input_heads dividing the activation width".into(),
            });
        }
        4
    } else if linear && let Some(opset) = ctx.node.attr("input_attention_opset") {
        if !matches!(opset.as_int(), Some(23..))
            || shape.len() != 3
            || ctx.node.inputs().len() != 6
            || ctx.node.inputs()[3..].iter().any(Option::is_none)
            || ctx
                .node
                .attr("input_heads")
                .and_then(Attribute::as_int)
                .is_none_or(|h| h <= 0)
            || [3, 4].into_iter().any(|i| {
                ctx.input_dtype(i).is_some_and(|d| d != DataType::Float32)
                    || ctx.input_shape(i).is_some_and(|s| s.len() != 4)
            })
            || ctx.input_dtype(5).is_some_and(|d| d != DataType::Bool)
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "expected a rank-three activation with input_heads, rank-four Float32 key and value and a boolean attention mask".into(),
            });
        }
        6
    } else {
        slot + 1
    };
    if ctx.node.inputs().len() != projection_arity(ctx, base)?
        || ctx.node.inputs()[slot].is_none()
        || dtype != DataType::Float32
        || ctx.input_dtype(slot).is_some_and(|d| d != dtype)
        || ctx.input_shape(slot).is_some_and(|skip| {
            skip.len() != shape.len()
                || skip.iter().zip(shape).any(
                    |(a, b)| matches!((a.as_const(), b.as_const()), (Some(x), Some(y)) if x != y),
                )
        })
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!(
                "expected matching Float32 residual in input {slot}, without broadcasting"
            ),
        });
    }
    Ok(())
}

/// Native packed arithmetic is validated independently of output shape.
fn packed_quantized_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(ctx.node).map_err(|detail| {
        ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail,
        }
    })?;
    quantized_matmul(ctx)
}

fn packed_positive_i64_attr(ctx: &InferenceContext, name: &str) -> Result<i64, ShapeInferError> {
    let raw = ctx
        .node
        .attr(name)
        .and_then(Attribute::as_int)
        .ok_or_else(|| ShapeInferError::MissingAttribute {
            op: ctx.node.op_type.clone(),
            attr: name.into(),
        })?;
    if raw <= 0 {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("attribute '{name}' must be positive, got {raw}"),
        });
    }
    Ok(raw)
}

fn validate_fused_packed_metadata(
    ctx: &InferenceContext,
    expected_banks: usize,
) -> Result<(), ShapeInferError> {
    nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(ctx.node).map_err(|detail| {
        ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail,
        }
    })?;
    let formats = ctx
        .node
        .attr("formats")
        .ok_or_else(|| ShapeInferError::MissingAttribute {
            op: ctx.node.op_type.clone(),
            attr: "formats".into(),
        })?;
    let Attribute::Strings(fmt_list) = formats else {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: "attribute 'formats' must be a list of strings".into(),
        });
    };
    if fmt_list.len() != expected_banks {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!(
                "attribute 'formats' length {} must equal bank count {expected_banks}",
                fmt_list.len()
            ),
        });
    }
    if let Some(attr) = ctx.node.attr("bank_arithmetics") {
        let Attribute::Strings(entries) = attr else {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "attribute 'bank_arithmetics' must be a list of strings".into(),
            });
        };
        if entries.len() != expected_banks {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: format!(
                    "attribute 'bank_arithmetics' length {} must equal bank count {expected_banks}",
                    entries.len()
                ),
            });
        }
        for (idx, entry) in entries.iter().enumerate() {
            if !matches!(std::str::from_utf8(entry), Ok("float32" | "q8_0" | "q8_k")) {
                return Err(ShapeInferError::Invalid {
                    op: ctx.node.op_type.clone(),
                    detail: format!("bank_arithmetics[{idx}] must be 'float32', 'q8_0', or 'q8_k'"),
                });
            }
        }
    }
    Ok(())
}

fn require_u8_weight_slot(ctx: &InferenceContext, slot: usize) -> Result<(), ShapeInferError> {
    if let Some(dtype) = ctx.input_dtype(slot)
        && dtype != DataType::Uint8
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("packed weight slot {slot} must have dtype Uint8, got {dtype:?}"),
        });
    }
    Ok(())
}

fn validate_projection_scale(
    ctx: &InferenceContext,
    dtype: DataType,
    k: i64,
    slot: usize,
) -> Result<(), ShapeInferError> {
    let arity = if ctx.node.op_type == "RmsNormalizedBlockQuantizedSwiGLUResidual" {
        projection_arity(ctx, slot + 1)?
    } else {
        slot + 1
    };
    if ctx.node.inputs().len() != arity
        || ctx.node.inputs()[slot].is_none()
        || ctx
            .node
            .attr("rms_epsilon")
            .and_then(Attribute::as_float)
            .is_none()
        || dtype != DataType::Float32
        || ctx.input_dtype(slot).is_some_and(|d| d != dtype)
        || ctx
            .input_shape(slot)
            .is_some_and(|scale| scale.len() != 1 || scale[0].as_const().is_some_and(|v| v != k))
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!(
                "expected F32 input, rms_epsilon and a rank-one F32 scale of width {k} at input {slot}"
            ),
        });
    }
    Ok(())
}

fn packed_quantized_multi_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let k = packed_positive_i64_attr(ctx, "K")?;
    let ns = ctx
        .node
        .attr("ns")
        .and_then(Attribute::as_ints)
        .ok_or_else(|| ShapeInferError::MissingAttribute {
            op: ctx.node.op_type.clone(),
            attr: "ns".into(),
        })?;
    if !(2..=8).contains(&ns.len()) || ns.iter().any(|&w| w <= 0) {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("attribute 'ns' must contain 2..=8 positive widths, got {ns:?}"),
        });
    }
    validate_fused_packed_metadata(ctx, ns.len())?;
    for bank_idx in 0..ns.len() {
        require_u8_weight_slot(ctx, 1 + 2 * bank_idx)?;
    }

    let (Some(x_shape), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    let Some((last, prefix)) = x_shape.split_last() else {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 0,
            rank: 0,
            detail: "activation input must have rank >= 1".into(),
        });
    };
    if let Some(actual_k) = last.as_const()
        && actual_k != k
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("activation K={actual_k} must equal attribute K={k}"),
        });
    }
    if ctx.node.op_type == "RmsNormalizedBlockQuantizedMultiMatMul" {
        let count = ctx.node.inputs().len();
        if !(2 * ns.len() + 1..=2 * ns.len() + 2).contains(&count) || ctx.num_outputs() != ns.len()
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "expected a projection output for each bank and a trailing RMS scale input"
                    .into(),
            });
        }
        validate_projection_scale(ctx, dtype, k, count - 1)?;
    }
    let out_count = ns.len().min(ctx.num_outputs());
    for (idx, &width) in ns.iter().take(out_count).enumerate() {
        let mut out_shape = prefix.to_vec();
        out_shape.push(DimExpr::constant(width));
        ctx.set_output(idx, dtype, out_shape);
    }
    Ok(())
}

fn packed_quantized_swiglu(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let k = packed_positive_i64_attr(ctx, "K")?;
    let n_ff = packed_positive_i64_attr(ctx, "N_ff")?;
    let n = packed_positive_i64_attr(ctx, "N")?;
    let has_down = match ctx.node.attr("has_down").and_then(Attribute::as_int) {
        Some(0) => false,
        Some(1) | None => true,
        Some(other) => {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: format!("attribute 'has_down' must be 0 or 1, got {other}"),
            });
        }
    };
    if !has_down && n != n_ff {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("when has_down=0, N ({n}) must equal N_ff ({n_ff})"),
        });
    }
    let expected_banks = if has_down { 3 } else { 2 };
    validate_fused_packed_metadata(ctx, expected_banks)?;
    require_u8_weight_slot(ctx, 1)?;
    require_u8_weight_slot(ctx, 2)?;
    if has_down {
        require_u8_weight_slot(ctx, 3)?;
    }

    let (Some(mut shape), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    let Some(last) = shape.last_mut() else {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 0,
            rank: 0,
            detail: "activation input must have rank >= 1".into(),
        });
    };
    if let Some(actual_k) = last.as_const()
        && actual_k != k
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("activation K={actual_k} must equal attribute K={k}"),
        });
    }
    *last = DimExpr::constant(n);
    if matches!(
        ctx.node.op_type.as_str(),
        "RmsNormalizedBlockQuantizedSwiGLU" | "RmsNormalizedBlockQuantizedSwiGLUResidual"
    ) {
        if !has_down || (ctx.node.op_type == "RmsNormalizedBlockQuantizedSwiGLUResidual" && k != n)
        {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "expected a down projection and matching widths for residual addition"
                    .into(),
            });
        }
        validate_projection_scale(ctx, dtype, k, 4)?;
    }
    if ctx.node.op_type == "BlockQuantizedSwiGLUResidual" {
        if !has_down {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "expected a down projection before residual addition".into(),
            });
        }
        validate_projection_residual(ctx, dtype, &shape, 4)?;
    }
    ctx.set_output(0, dtype, shape);
    Ok(())
}

fn packed_quantized_shortconv(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let k = packed_positive_i64_attr(ctx, "K")?;
    let h = packed_positive_i64_attr(ctx, "H")?;
    let n_out = packed_positive_i64_attr(ctx, "N_out")?;
    let conv_kernel = packed_positive_i64_attr(ctx, "conv_kernel")?;
    let has_out_proj = match ctx.node.attr("has_out_proj").and_then(Attribute::as_int) {
        Some(0) => false,
        Some(1) | None => true,
        Some(other) => {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: format!("attribute 'has_out_proj' must be 0 or 1, got {other}"),
            });
        }
    };
    if !has_out_proj && n_out != h {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("when has_out_proj=0, N_out ({n_out}) must equal H ({h})"),
        });
    }
    let expected_banks = if has_out_proj { 2 } else { 1 };
    validate_fused_packed_metadata(ctx, expected_banks)?;
    require_u8_weight_slot(ctx, 1)?;
    if has_out_proj {
        require_u8_weight_slot(ctx, 4)?;
    }

    shortconv_outputs(ctx, k, h, n_out, conv_kernel)
}

fn gated_causal_conv(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let h = packed_positive_i64_attr(ctx, "H")?;
    let kernel = packed_positive_i64_attr(ctx, "conv_kernel")?;
    let k = h.checked_mul(3).ok_or_else(|| ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail: "three gate widths overflow i64".into(),
    })?;
    shortconv_outputs(ctx, k, h, h, kernel)
}

fn shortconv_outputs(
    ctx: &mut InferenceContext,
    k: i64,
    h: i64,
    n_out: i64,
    conv_kernel: i64,
) -> Result<(), ShapeInferError> {
    let raw_dil = match ctx.node.attr("dilation") {
        None => 1,
        Some(Attribute::Int(v)) => *v,
        Some(_) => {
            return Err(ShapeInferError::Invalid {
                op: ctx.node.op_type.clone(),
                detail: "attribute 'dilation' must be an integer".into(),
            });
        }
    };
    let dil = nxrt_ir::causal_conv_with_state::Dilation::from_value(raw_dil).map_err(|detail| {
        ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail,
        }
    })?;
    let history = dil
        .history(conv_kernel)
        .map_err(|detail| ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail,
        })?;
    let (Some(x_shape), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    if x_shape.len() != 3 {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 0,
            rank: x_shape.len(),
            detail: "short convolution activation must have rank 3 [B, S, K]".into(),
        });
    }
    if let Some(actual_k) = x_shape[2].as_const()
        && actual_k != k
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("activation K={actual_k} must equal attribute K={k}"),
        });
    }
    ctx.set_output(
        0,
        dtype,
        vec![
            x_shape[0].clone(),
            x_shape[1].clone(),
            DimExpr::constant(n_out),
        ],
    );
    if ctx.num_outputs() >= 2 {
        ctx.set_output(
            1,
            dtype,
            vec![
                x_shape[0].clone(),
                DimExpr::constant(h),
                DimExpr::constant(history),
            ],
        );
    }
    Ok(())
}

fn parallel_packed_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let invalid = |detail: &str| ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail: detail.into(),
    };
    let geometry = nxrt_ir::packed_matmul::parallel_metadata(ctx.node).map_err(invalid)?;
    let Some(mut shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
        return Ok(());
    };
    let Some(last) = shape.last() else {
        return Err(invalid("activation requires a final K axis"));
    };
    if last.as_const().is_some_and(|k| k != geometry.depth as i64)
        || ctx
            .input_dtype(0)
            .is_some_and(|dtype| dtype != DataType::Float32)
    {
        return Err(invalid("activation must be FP32 with the declared depth"));
    }
    let axis = shape.len() - 1;
    let successor =
        nxrt_ir::packed_matmul::parallel_successor(ctx.node, &geometry).map_err(invalid)?;
    let stages = std::iter::once(&geometry).chain(successor.as_ref());
    let mut input = 1;
    let mut output = 0;
    for stage in stages {
        for dtype in stage
            .banks
            .iter()
            .map(|&(_, dtype)| dtype)
            .chain(stage.stage.iter().map(|stage| stage.down_dtype()))
        {
            if ctx.input_dtype(input).is_some_and(|actual| actual != dtype) {
                return Err(invalid(
                    "packed weight dtype differs from the declared bank",
                ));
            }
            input += 1;
        }
        for width in stage.output_widths() {
            shape[axis] = DimExpr::constant(width as i64);
            ctx.set_output(output, DataType::Float32, shape.clone());
            output += 1;
        }
    }
    Ok(())
}

fn packed_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let invalid = |detail: String| ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    };
    let ([n, k], output_dtype) = if ctx.node.op_type == nxrt_ir::packed_matmul::HALF_OP {
        let (shape, weights) =
            nxrt_ir::packed_matmul::half_metadata(ctx.node).map_err(|err| invalid(err.into()))?;
        if ctx.input_dtype(1).is_some_and(|actual| actual != weights) {
            return Err(invalid(
                "half weight dtype disagrees with projection metadata".into(),
            ));
        }
        let out_dtype = match ctx.node.attr("output_dtype").and_then(Attribute::as_int) {
            Some(code) => i32::try_from(code)
                .ok()
                .and_then(DataType::from_onnx)
                .filter(|&dt| nxrt_ir::gguf_functions::is_float_compute_dtype(dt))
                .ok_or_else(|| invalid("output_dtype must be FLOAT, FLOAT16 or BFLOAT16".into()))?,
            None => DataType::Float32,
        };
        (shape, out_dtype)
    } else {
        let metadata =
            nxrt_ir::dequantize_packed::Metadata::from_node(ctx.node).map_err(invalid)?;
        let [n, k] = *metadata.shape() else {
            return Err(invalid("packed weight must have shape [N,K]".into()));
        };
        ([n, k], metadata.dtype())
    };
    let Some(mut shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
        return Ok(());
    };
    let Some(last) = shape.last_mut() else {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.node.op_type.clone(),
            index: 0,
            rank: 0,
            detail: "activation input must have a final K dimension".into(),
        });
    };
    if last.as_const().is_some_and(|depth| depth != k as i64) {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: format!("activation K must equal packed weight K ({k})"),
        });
    }
    if ctx
        .input_dtype(0)
        .is_some_and(|dtype| !nxrt_ir::gguf_functions::is_float_compute_dtype(dtype))
    {
        return Err(ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail: "activation dtype must be FLOAT, FLOAT16 or BFLOAT16".into(),
        });
    }
    *last = DimExpr::constant(n as i64);
    ctx.set_output(0, output_dtype, shape);
    Ok(())
}

/// `com.microsoft.FusedMatMul`: MatMul with optional pre-transposition of the
/// last two dims (`transA`/`transB`) and batch-axis relocation
/// (`transBatchA`/`transBatchB`), plus a shape-neutral `alpha` scale.
///
/// ORT emits this op throughout optimized transformer graphs (MatMul+Transpose
/// fusion in attention QKᵀ and post-transpose FC layers). We reorder each
/// operand's dims into the plain `[batch…, row, col]` layout per the contrib
/// spec, then reuse [`matmul_shape`] so all the 1-D promotion, batch broadcast,
/// and contraction-mismatch checking that plain MatMul does still applies.
/// `alpha` only scales values, so it has no shape effect and is ignored.
pub fn fused_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) else {
        return Ok(());
    };
    let flag = |name: &str| ctx.node.attr(name).and_then(Attribute::as_int).unwrap_or(0) != 0;
    let a_eff = apply_fused_trans(&a, flag("transA"), flag("transBatchA"));
    let b_eff = apply_fused_trans(&b, flag("transB"), flag("transBatchB"));
    let shape = matmul_shape(ctx, &a_eff, &b_eff, "FusedMatMul")?;
    ctx.set_output(0, dtype, shape);
    Ok(())
}

fn apply_fused_trans(raw: &[DimExpr], trans: bool, trans_batch: bool) -> Vec<DimExpr> {
    nxrt_ir::matmul::fused_operand_axes(raw.len(), trans, trans_batch)
        .into_iter()
        .map(|axis| raw[axis].clone())
        .collect()
}

/// Compute the output shape of `A @ B` following `numpy.matmul`.
fn matmul_shape(
    ctx: &mut InferenceContext,
    a: &[DimExpr],
    b: &[DimExpr],
    op: &str,
) -> Result<Vec<DimExpr>, ShapeInferError> {
    if a.is_empty() || b.is_empty() {
        return Err(ShapeInferError::Invalid {
            op: op.into(),
            detail: "operands must have rank ≥ 1".into(),
        });
    }
    let a_is_1d = a.len() == 1;
    let b_is_1d = b.len() == 1;

    // Promote 1-D operands: A -> [1, K], B -> [K, 1].
    let a2: Vec<DimExpr> = if a_is_1d {
        vec![DimExpr::constant(1), a[0].clone()]
    } else {
        a.to_vec()
    };
    let b2: Vec<DimExpr> = if b_is_1d {
        vec![b[0].clone(), DimExpr::constant(1)]
    } else {
        b.to_vec()
    };

    let (a_batch, a_mk) = a2.split_at(a2.len() - 2);
    let (b_batch, b_kn) = b2.split_at(b2.len() - 2);
    let m = a_mk[0].clone();
    let ka = a_mk[1].clone();
    let kb = b_kn[0].clone();
    let n = b_kn[1].clone();

    // A concrete contraction-dim mismatch is a malformed graph, not just an
    // under-specified shape — report it regardless of policy.
    if let (Some(ka), Some(kb)) = (ka.as_const(), kb.as_const())
        && ka != kb
    {
        return Err(ShapeInferError::Invalid {
            op: op.into(),
            detail: format!("contraction mismatch: {ka} vs {kb}"),
        });
    }

    let mut shape = ctx.broadcast(a_batch, b_batch)?;
    if !a_is_1d {
        shape.push(m);
    }
    if !b_is_1d {
        shape.push(n);
    }
    Ok(shape)
}

/// `com.microsoft::FusedMatMulBias`: the optimizer's `MatMul(A, B) + bias`
/// fusion. The bias is numpy-broadcast onto the matmul result, so the output
/// shape is exactly `MatMul(A, B)`'s shape — the plain-MatMul rule applies.
pub fn fused_matmul_bias(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    if let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) {
        let shape = matmul_shape(ctx, &a, &b, "FusedMatMulBias")?;
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// `com.microsoft::FusedGemm`: the optimizer's `Relu(MatMul(A, B) + bias)`
/// fusion. The bias is numpy-broadcast onto the matmul result and `Relu` is
/// elementwise, so the output shape is exactly `MatMul(A, B)`'s shape — the
/// plain-MatMul rule applies.
pub fn fused_gemm(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    if let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) {
        let shape = matmul_shape(ctx, &a, &b, "FusedGemm")?;
        ctx.set_output(0, dtype, shape);
    }
    Ok(())
}

/// `com.microsoft::FusedAttention`: the optimizer's SDPA-core fusion
/// (`MatMul(Q, Kᵀ) → scale → [+mask] → Softmax → MatMul(·, V)`). The output
/// shape is exactly that of the final `MatMul(probs, V)`: `Q`'s leading/batch
/// dims and `[seq_q, head_dim_v]`.
///
/// We reproduce the two-matmul shape flow symbolically so symbolic batch/seq
/// dims propagate and the contraction dims are checked. The `k_transposed`
/// attribute mirrors the kernel: when unset (`0`) the `K` input is
/// `[…, seq_k, head_dim]` and is transposed to form `Kᵀ`; when set (`1`) `K` is
/// already `[…, head_dim, seq_k]` and used as-is. `scale` only rescales values
/// (no shape effect) and the optional additive `mask` broadcasts into the
/// scores, so neither changes the output shape.
pub fn fused_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let q = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let k = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let v = ctx.input_shape(2).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    let (Some(q), Some(k), Some(v), Some(dtype)) = (q, k, v, dtype) else {
        return Ok(());
    };
    let k_transposed = ctx
        .node
        .attr("k_transposed")
        .and_then(Attribute::as_int)
        .unwrap_or(0)
        != 0;
    // K^T: when K is not pre-transposed, swap its trailing two dims.
    let k_eff = if k_transposed {
        k
    } else if k.len() >= 2 {
        let mut kt = k.clone();
        let r = kt.len();
        kt.swap(r - 2, r - 1);
        kt
    } else {
        k
    };
    let scores = matmul_shape(ctx, &q, &k_eff, "FusedAttention")?;
    let shape = matmul_shape(ctx, &scores, &v, "FusedAttention")?;
    ctx.set_output(0, dtype, shape);
    Ok(())
}

/// Standard `ai.onnx::Attention` (opset 23–26): scaled dot-product attention
/// with 3D/4D inputs, GQA/MQA head sharing, a KV cache, and up to four outputs.
///
/// The executor sizes each value's buffer from resolved shapes, so every
/// produced output must be inferable:
/// * `Y` — matches Q's rank: 4D `(batch, q_heads, q_seq, v_head_size)`, or 3D
///   `(batch, q_seq, q_heads·v_head_size)`.
/// * `present_key` — `(batch, kv_heads, total_seq, head_size)`.
/// * `present_value` — `(batch, kv_heads, total_seq, v_head_size)`.
/// * `qk_matmul_output` — `(batch, q_heads, q_seq, total_seq)`.
///
/// `total_seq = past_seq + kv_seq` (past comes from the optional `past_key`
/// input 4). For 3D inputs the per-head sizes come from the `q_num_heads` /
/// `kv_num_heads` attributes (`head_size = hidden / num_heads`).
pub fn attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let key_dtype = ctx.input_dtype(0);
    attention_with_key_dtype(ctx, key_dtype)
}

pub(super) fn attention_with_key_dtype(
    ctx: &mut InferenceContext,
    key_dtype: Option<DataType>,
) -> Result<(), ShapeInferError> {
    let q = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let k = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let v = ctx.input_shape(2).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    let (Some(q), Some(k), Some(v), Some(dtype)) = (q, k, v, dtype) else {
        return Ok(());
    };
    let q_rank = q.len();
    if !(q_rank == 3 || q_rank == 4) || k.len() != q_rank || v.len() != q_rank {
        return Err(ShapeInferError::Invalid {
            op: "Attention".into(),
            detail: format!(
                "Q, K, V must all be rank 3 or 4 (got Q={q_rank}, K={}, V={})",
                k.len(),
                v.len()
            ),
        });
    }

    let attr_dim = |name: &str| -> Option<DimExpr> {
        ctx.node
            .attr(name)
            .and_then(Attribute::as_int)
            .map(DimExpr::constant)
    };

    // Resolve batch, per-head dims, and head counts for both ranks.
    let batch = q[0].clone();
    let (q_heads, q_seq, head_size, kv_heads, kv_seq, v_head_size) = if q_rank == 4 {
        (
            q[1].clone(),
            q[2].clone(),
            q[3].clone(),
            k[1].clone(),
            k[2].clone(),
            v[3].clone(),
        )
    } else {
        // 3D: (batch, seq, hidden). Split hidden by the num_heads attributes.
        let q_heads = attr_dim("q_num_heads").ok_or_else(|| ShapeInferError::Invalid {
            op: "Attention".into(),
            detail: "3D inputs require the `q_num_heads` attribute".into(),
        })?;
        let kv_heads = attr_dim("kv_num_heads").ok_or_else(|| ShapeInferError::Invalid {
            op: "Attention".into(),
            detail: "3D inputs require the `kv_num_heads` attribute".into(),
        })?;
        let head_size = q[2]
            .checked_div(&q_heads)
            .unwrap_or_else(|| ctx.fresh_dim());
        let v_head_size = v[2]
            .checked_div(&kv_heads)
            .unwrap_or_else(|| ctx.fresh_dim());
        (
            q_heads,
            q[1].clone(),
            head_size,
            kv_heads,
            k[1].clone(),
            v_head_size,
        )
    };

    // total_seq = past_seq + kv_seq (past_key is input 4, when present).
    let total_seq = match ctx.input_shape(4) {
        Some(pk) if pk.len() == 4 => pk[2].add(&kv_seq),
        _ => kv_seq.clone(),
    };

    // Y: 4D (batch, q_heads, q_seq, v_head_size) or 3D (batch, q_seq, hidden).
    let y_shape = if q_rank == 4 {
        vec![
            batch.clone(),
            q_heads.clone(),
            q_seq.clone(),
            v_head_size.clone(),
        ]
    } else {
        vec![batch.clone(), q_seq.clone(), q_heads.mul(&v_head_size)]
    };
    ctx.set_output(0, dtype, y_shape);

    // present_key / present_value (4D), when those outputs exist.
    if ctx.num_outputs() > 1
        && let Some(key_dtype) = key_dtype
    {
        ctx.set_output(
            1,
            key_dtype,
            vec![
                batch.clone(),
                kv_heads.clone(),
                total_seq.clone(),
                head_size.clone(),
            ],
        );
    }
    if ctx.num_outputs() > 2 {
        let v_dtype = ctx.input_dtype(2).unwrap_or(dtype);
        ctx.set_output(
            2,
            v_dtype,
            vec![
                batch.clone(),
                kv_heads.clone(),
                total_seq.clone(),
                v_head_size.clone(),
            ],
        );
    }
    // qk_matmul_output: (batch, q_heads, q_seq, total_seq).
    if ctx.num_outputs() > 3 {
        ctx.set_output(3, dtype, vec![batch, q_heads, q_seq, total_seq]);
    }
    Ok(())
}

/// `com.microsoft::Attention`: packed Q/K/V projection followed by attention.
///
/// Input 0 is `(batch, sequence, input_hidden)` and input 1 is the packed
/// projection weight `(input_hidden, q_hidden + k_hidden + v_hidden)`. Unless
/// `qkv_hidden_sizes` overrides the split, the packed width is divided equally.
/// Output 0 is `(batch, sequence, v_hidden)`. The optional packed present cache
/// is a rank-5 tensor `(2, batch, num_heads, total_sequence, q_head_size)`. When
/// a past cache is present, `total_sequence = past_sequence + sequence`, except
/// when `past_present_share_buffer=1`, where present and past share a buffer so
/// the present cache keeps the past input's shape (dim 3 preserved). When `past`
/// is absent, `total_sequence = sequence` (the present cache holds exactly the
/// current sequence's keys and values). The present cache's dtype is propagated
/// in every case, matching ORT's `AttentionTypeAndShapeInference`.
pub fn msft_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let input = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let weights = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    let (Some(input), Some(weights), Some(dtype)) = (input, weights, dtype) else {
        return Ok(());
    };
    if input.len() != 3 || weights.len() != 2 {
        return Err(ShapeInferError::Invalid {
            op: "Attention".into(),
            detail: format!(
                "input must be rank 3 and weights rank 2 (got input={}, weights={})",
                input.len(),
                weights.len()
            ),
        });
    }

    let num_heads = ctx
        .node
        .attr("num_heads")
        .and_then(Attribute::as_int)
        .map(DimExpr::constant)
        .ok_or_else(|| ShapeInferError::Invalid {
            op: "Attention".into(),
            detail: "missing required `num_heads` attribute".into(),
        })?;

    let (q_hidden, v_hidden) = match ctx
        .node
        .attr("qkv_hidden_sizes")
        .and_then(Attribute::as_ints)
    {
        Some(sizes) if sizes.len() == 3 => {
            (DimExpr::constant(sizes[0]), DimExpr::constant(sizes[2]))
        }
        Some(sizes) => {
            return Err(ShapeInferError::Invalid {
                op: "Attention".into(),
                detail: format!(
                    "qkv_hidden_sizes must contain 3 elements, got {}",
                    sizes.len()
                ),
            });
        }
        None => {
            let hidden = weights[1]
                .checked_div(&DimExpr::constant(3))
                .unwrap_or_else(|| ctx.fresh_dim());
            (hidden.clone(), hidden)
        }
    };

    let batch = input[0].clone();
    let sequence = input[1].clone();
    ctx.set_output(0, dtype, vec![batch.clone(), sequence.clone(), v_hidden]);

    if ctx.num_outputs() > 1 {
        // ORT's `AttentionTypeAndShapeInference` propagates the present cache's
        // ELEMENT TYPE (`propagateElemTypeFromInputToOutput`) unconditionally
        // and *before* any shape reasoning; the dtype is therefore set here in
        // every case. The present *shape* is a rank-5 packed KV cache
        // `(2, batch, num_heads, total_sequence, head_size)`.
        let head_size = q_hidden
            .checked_div(&num_heads)
            .unwrap_or_else(|| ctx.fresh_dim());
        let present_shape = match ctx.input_shape(4).map(<[DimExpr]>::to_vec) {
            Some(past) if past.len() == 5 => {
                // When `past_present_share_buffer=1`, present and past alias the
                // same buffer, so ORT keeps the present cache the SAME shape as
                // the past input (dim 3 = the shared buffer's
                // `max_sequence_length`). Only with the default `0` does dim 3
                // grow to `past_sequence_length + sequence_length`, and only
                // when both lengths are statically known.
                let share_buffer = ctx
                    .node
                    .attr("past_present_share_buffer")
                    .and_then(Attribute::as_int)
                    .unwrap_or(0)
                    != 0;
                let total_sequence = if share_buffer {
                    past[3].clone()
                } else if past[3].as_const().is_some() && sequence.as_const().is_some() {
                    past[3].add(&sequence)
                } else {
                    ctx.fresh_dim()
                };
                vec![
                    DimExpr::constant(2),
                    batch,
                    num_heads,
                    total_sequence,
                    head_size,
                ]
            }
            // When `past` is ABSENT the present cache holds exactly the current
            // sequence's keys and values, so `total_sequence == sequence`. Unlike
            // ORT -- which leaves output 1 unranked and lets its executor allocate
            // the buffer dynamically at runtime -- this framework's executor
            // allocates the present-cache buffer FROM the inferred shape, so it
            // needs a valid, correctly-ranked shape. An empty `TypedShape` is
            // interpreted downstream as a rank-0 scalar (numel == 1), which
            // under-allocates the buffer and makes the kernel's full-cache write
            // fail. We therefore emit the full, precise rank-5 shape here,
            // mirroring the sibling `MultiHeadAttention` handler, which likewise
            // sets its present cache to `total_sequence = kv_sequence` when past
            // is absent instead of leaving it unresolved.
            _ => vec![DimExpr::constant(2), batch, num_heads, sequence, head_size],
        };
        ctx.set_output(1, dtype, present_shape);
    }
    Ok(())
}

/// `com.microsoft::MultiHeadAttention`: scaled dot-product attention taking
/// *separate* query/key/value inputs (unlike the packed-QKV
/// `com.microsoft::Attention`).
///
/// The defining property of this operator is that the value tensor's per-head
/// width (`value_head_size`) is **independent** of the query/key head size
/// (`query_key_head_size`). The attention output and `present_value` are
/// therefore sized from the value tensor, while `present_key` is sized from the
/// query/key tensors; conflating the two produces wrong buffers whenever the
/// widths differ (as they do for asymmetric value projections).
///
/// Supported input layouts, mirroring ONNX Runtime's contrib-op contract:
/// * query (input 0): rank 3 `(batch, query_sequence, query_hidden)` (unpacked).
/// * key (input 1): rank 3 `(batch, kv_sequence, key_hidden)` or rank 4
///   `(batch, num_heads, kv_sequence, query_key_head_size)` (already
///   transposed, as in cross-attention / past-KV decoding).
/// * value (input 2): rank 3 `(batch, kv_sequence, value_hidden)` or rank 4
///   `(batch, num_heads, kv_sequence, value_head_size)`.
/// * past_key (input 6, optional): rank 4 `(batch, num_heads, past_sequence,
///   query_key_head_size)`; when present `total_sequence = past_sequence +
///   kv_sequence`, otherwise `total_sequence = kv_sequence`.
///
/// Outputs:
/// * output 0 — `(batch, query_sequence, num_heads * value_head_size)`.
/// * present_key (output 1) — `(batch, num_heads, total_sequence,
///   query_key_head_size)`.
/// * present_value (output 2) — `(batch, num_heads, total_sequence,
///   value_head_size)`.
/// * qk attention scores (output 3, only when emitted) — `(batch, num_heads,
///   query_sequence, total_sequence)`.
///
/// Packed-QKV (rank-5 query) and packed-KV (rank-5 key) layouts are rejected
/// with [`ShapeInferError::Invalid`] rather than guessing a shape.
pub fn multi_head_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let query = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let key = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let value = ctx.input_shape(2).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    let (Some(query), Some(key), Some(value), Some(dtype)) = (query, key, value, dtype) else {
        return Ok(());
    };

    if query.len() != 3 {
        return Err(ShapeInferError::Invalid {
            op: "MultiHeadAttention".into(),
            detail: format!(
                "query must be rank 3 `(batch, sequence, hidden)`; packed-QKV \
                 layouts are unsupported (got rank {})",
                query.len()
            ),
        });
    }
    if !(key.len() == 3 || key.len() == 4) || key.len() != value.len() {
        return Err(ShapeInferError::Invalid {
            op: "MultiHeadAttention".into(),
            detail: format!(
                "key and value must both be rank 3 `(batch, kv_sequence, hidden)` or \
                 rank 4 `(batch, num_heads, kv_sequence, head_size)` (got key={}, value={})",
                key.len(),
                value.len()
            ),
        });
    }

    let num_heads = ctx
        .node
        .attr("num_heads")
        .and_then(Attribute::as_int)
        .map(DimExpr::constant)
        .ok_or_else(|| ShapeInferError::Invalid {
            op: "MultiHeadAttention".into(),
            detail: "missing required `num_heads` attribute".into(),
        })?;

    let batch = query[0].clone();
    let query_sequence = query[1].clone();

    // query_key_head_size sizes present_key. A rank-4 (already transposed) key
    // carries it in its last dim; a rank-3 key packs `num_heads` head slices
    // into its hidden width (equivalently `query_hidden / num_heads`).
    let query_key_head_size = if key.len() == 4 {
        key[3].clone()
    } else {
        key[2]
            .checked_div(&num_heads)
            .unwrap_or_else(|| ctx.fresh_dim())
    };

    // value_head_size sizes both the attention output hidden dim and
    // present_value. It is derived solely from the value tensor and may differ
    // from query_key_head_size — the exact case a naive rule gets wrong.
    let (value_hidden, value_head_size) = if value.len() == 4 {
        (num_heads.mul(&value[3]), value[3].clone())
    } else {
        let value_head_size = value[2]
            .checked_div(&num_heads)
            .unwrap_or_else(|| ctx.fresh_dim());
        (value[2].clone(), value_head_size)
    };

    let kv_sequence = if key.len() == 3 {
        key[1].clone()
    } else {
        key[2].clone()
    };

    // total_sequence concatenates any past-KV cache (past_key is input 6, a
    // rank-4 `(batch, num_heads, past_sequence, head_size)` tensor).
    let total_sequence = match ctx.input_shape(6) {
        Some(past_key) if past_key.len() == 4 => past_key[2].add(&kv_sequence),
        _ => kv_sequence,
    };

    ctx.set_output(
        0,
        dtype,
        vec![batch.clone(), query_sequence.clone(), value_hidden],
    );

    if ctx.num_outputs() > 1 {
        ctx.set_output(
            1,
            dtype,
            vec![
                batch.clone(),
                num_heads.clone(),
                total_sequence.clone(),
                query_key_head_size,
            ],
        );
    }
    if ctx.num_outputs() > 2 {
        let value_dtype = ctx.input_dtype(2).unwrap_or(dtype);
        ctx.set_output(
            2,
            value_dtype,
            vec![
                batch.clone(),
                num_heads.clone(),
                total_sequence.clone(),
                value_head_size,
            ],
        );
    }
    if ctx.num_outputs() > 3 {
        ctx.set_output(
            3,
            dtype,
            vec![batch, num_heads, query_sequence, total_sequence],
        );
    }
    Ok(())
}

/// `Gemm(A, B, C?)`: output `[M, N]` before opset 29, and `[..., N]` thereafter.
pub fn gemm(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let a = ctx.input_shape(0).map(<[DimExpr]>::to_vec);
    let b = ctx.input_shape(1).map(<[DimExpr]>::to_vec);
    let dtype = ctx.input_dtype(0);
    let (Some(a), Some(b), Some(dtype)) = (a, b, dtype) else {
        return Ok(());
    };
    let trans_a = ctx
        .node
        .attr("transA")
        .and_then(|x| x.as_int())
        .unwrap_or(0)
        != 0;
    let trans_b = ctx
        .node
        .attr("transB")
        .and_then(|x| x.as_int())
        .unwrap_or(0)
        != 0;
    use nxrt_ir::gemm::{GemmAxes, ND_GEMM_OPSET, bias_broadcasts};
    let nd = ctx.opset("") >= ND_GEMM_OPSET;
    let invalid = |detail| ShapeInferError::Invalid {
        op: "Gemm".into(),
        detail,
    };
    let axes = GemmAxes::new(a.len(), b.len(), trans_a, trans_b, nd).map_err(invalid)?;
    let shape: Vec<_> = axes.output_dims(&a, &b).cloned().collect();
    if nd {
        if let (Some(ka), Some(kb)) = (a[axes.a_k].as_const(), b[axes.b_k].as_const())
            && ka != kb
        {
            return Err(invalid(format!(
                "A and B contraction dimensions differ ({ka} vs {kb}); make them equal after transposition"
            )));
        }
        if let Some(c) = ctx.input_shape(2)
            && !bias_broadcasts(c, &shape, DimExpr::as_const)
        {
            return Err(invalid(format!(
                "bias C shape {c:?} does not broadcast to output {shape:?}; use right-aligned equal or singleton dimensions"
            )));
        }
    }
    ctx.set_output(0, dtype, shape);
    Ok(())
}

/// Register the linear-algebra family.
/// `Det` (opset 11): the determinant of the innermost 2-D square matrices.
///
/// An input of shape `[*, M, M]` produces `[*]` — the trailing two axes (the
/// square matrix) collapse to a single scalar determinant per batch element.
/// A scalar matrix input `[M, M]` yields a rank-0 output. The dtype is
/// preserved (floating point per the ONNX schema).
pub fn det(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(x) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
        return Ok(());
    };
    let dtype = ctx.input_dtype(0).unwrap_or(DataType::Float32);
    if x.len() < 2 {
        return Err(ShapeInferError::InvalidRank {
            op: "Det".into(),
            index: 0,
            rank: x.len(),
            detail: "expected [*, M, M]".into(),
        });
    }
    let out = x[..x.len() - 2].to_vec();
    ctx.set_output(0, dtype, out);
    Ok(())
}

/// Register the linear-algebra family.
/// NVFP4 is arranged as [N,K/2] raw bytes, two E2M1 weights per byte.
pub fn block_fp4_matmul(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let (Some(activation), Some(weight), Some(dtype)) =
        (ctx.input_shape(0), ctx.input_shape(1), ctx.input_dtype(0))
    else {
        return Ok(());
    };
    let invalid = |detail: String| ShapeInferError::Invalid {
        op: "MatMulBlockQuantizedFp4Weight".into(),
        detail,
    };
    let Some((k, prefix)) = activation.split_last() else {
        return Err(invalid("activation must have rank at least one".into()));
    };
    let [n, pairs] = weight else {
        return Err(invalid("packed weight must have shape [N,K/2]".into()));
    };
    if let (Some(k), Some(pairs)) = (k.as_const(), pairs.as_const())
        && pairs.checked_mul(2) != Some(k)
    {
        return Err(invalid(format!(
            "activation K={k} must equal twice the packed weight width {pairs}"
        )));
    }
    let mut output = prefix.to_vec();
    output.push(n.clone());
    ctx.set_output(0, dtype, output);
    Ok(())
}

fn cdist(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    nxrt_ir::matrix_ops::MatrixOp::from_node(ctx.node).map_err(|detail| {
        ShapeInferError::Invalid {
            op: "CDist".into(),
            detail: detail.into(),
        }
    })?;
    let (Some(a), Some(b), Some(dtype)) =
        (ctx.input_shape(0), ctx.input_shape(1), ctx.input_dtype(0))
    else {
        return Ok(());
    };
    let invalid = |detail: &str| ShapeInferError::Invalid {
        op: "CDist".into(),
        detail: detail.into(),
    };
    let ([m, n], [k, features]) = (a, b) else {
        return Err(invalid("A and B must be matrices [M,N] and [K,N]"));
    };
    if matches!((n.as_const(), features.as_const()), (Some(a), Some(b)) if a != b) {
        return Err(invalid("A and B feature dimensions must match"));
    }
    if !matches!(dtype, DataType::Float32 | DataType::Float64) || Some(dtype) != ctx.input_dtype(1)
    {
        return Err(invalid("A and B must share float32 or float64 dtype"));
    }
    ctx.set_output(0, dtype, vec![m.clone(), k.clone()]);
    Ok(())
}

fn inverse(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    nxrt_ir::matrix_ops::MatrixOp::from_node(ctx.node).map_err(|detail| {
        ShapeInferError::Invalid {
            op: "Inverse".into(),
            detail: detail.into(),
        }
    })?;
    let (Some(x), Some(dtype)) = (ctx.input_shape(0), ctx.input_dtype(0)) else {
        return Ok(());
    };
    let invalid = |detail: &str| ShapeInferError::Invalid {
        op: "Inverse".into(),
        detail: detail.into(),
    };
    let [.., m, n] = x else {
        return Err(invalid(
            "input must have rank >= 2 and square trailing dimensions",
        ));
    };
    if matches!((m.as_const(), n.as_const()), (Some(a), Some(b)) if a != b) {
        return Err(invalid("input trailing dimensions must be square"));
    }
    if !matches!(dtype, DataType::Float32 | DataType::Float64) {
        return Err(invalid("input must have float32 or float64 dtype"));
    }
    let shape = x.to_vec();
    ctx.set_output(0, dtype, shape);
    Ok(())
}

fn linalg_inv(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_inv";
    let LinalgOp::Inv { complex } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(x), Some(dtype)) = (ctx.input_shape(0), ctx.input_dtype(0)) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype, complex)?;
    let (batch, m, n) = linalg_split_matrix(OP, "A", x, complex)?;
    linalg_check_square(OP, m, n)?;
    let mut shape = batch.to_vec();
    shape.push(m.clone());
    shape.push(n.clone());
    if complex {
        shape.push(DimExpr::constant(2));
    }
    ctx.set_output(0, dtype, shape);
    Ok(())
}

fn min_dim(ctx: &mut InferenceContext, m: &DimExpr, n: &DimExpr) -> DimExpr {
    if m == n {
        m.clone()
    } else if let (Some(a), Some(b)) = (m.as_const(), n.as_const()) {
        DimExpr::constant(a.min(b))
    } else {
        ctx.fresh_dim()
    }
}

fn linalg_split_matrix<'a>(
    op: &str,
    name: &str,
    shape: &'a [DimExpr],
    complex: bool,
) -> Result<(&'a [DimExpr], &'a DimExpr, &'a DimExpr), ShapeInferError> {
    if complex {
        let [batch @ .., m, n, lane] = shape else {
            return Err(ShapeInferError::Invalid {
                op: op.into(),
                detail: format!(
                    "complex input {name} must have rank >= 3 with shape [..., M, N, 2]"
                ),
            });
        };
        if matches!(lane.as_const(), Some(d) if d != 2) {
            return Err(ShapeInferError::Invalid {
                op: op.into(),
                detail: format!(
                    "complex input {name} must have trailing real/imag lane dimension 2, got {lane:?}"
                ),
            });
        }
        Ok((batch, m, n))
    } else {
        let [batch @ .., m, n] = shape else {
            return Err(ShapeInferError::Invalid {
                op: op.into(),
                detail: format!("input {name} must have rank >= 2 with shape [..., M, N]"),
            });
        };
        Ok((batch, m, n))
    }
}

fn linalg_check_square(op: &str, m: &DimExpr, n: &DimExpr) -> Result<(), ShapeInferError> {
    if matches!((m.as_const(), n.as_const()), (Some(a), Some(b)) if a != b) {
        return Err(ShapeInferError::Invalid {
            op: op.into(),
            detail: "input trailing matrix dimensions must be square [..., N, N]".into(),
        });
    }
    Ok(())
}

fn linalg_check_float(op: &str, dtype: DataType, complex: bool) -> Result<(), ShapeInferError> {
    if !nxrt_ir::linalg_ops::is_supported_dtype(dtype, complex) {
        let expected = if complex {
            "float32 or float64 (packed complex64/complex128)"
        } else {
            "float16, bfloat16, float32, or float64"
        };
        return Err(ShapeInferError::Invalid {
            op: op.into(),
            detail: format!("expected {expected} input, got {dtype:?}"),
        });
    }
    Ok(())
}

fn cholesky(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_cholesky_ex";
    let LinalgOp::Cholesky { complex, .. } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(a), Some(dtype)) = (ctx.input_shape(0), ctx.input_dtype(0)) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype, complex)?;
    let (batch, m, n) = linalg_split_matrix(OP, "A", a, complex)?;
    linalg_check_square(OP, m, n)?;
    let mut out_shape = batch.to_vec();
    out_shape.push(m.clone());
    out_shape.push(n.clone());
    if complex {
        out_shape.push(DimExpr::constant(2));
    }
    let batch_shape = batch.to_vec();
    ctx.set_output(0, dtype, out_shape);
    if ctx.node.outputs().len() >= 2 {
        ctx.set_output(1, DataType::Int32, batch_shape);
    }
    Ok(())
}

fn triangular_solve(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_solve_triangular";
    let LinalgOp::TriangularSolve { left, complex, .. } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(a), Some(b), Some(dtype_a), Some(dtype_b)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_shape(1).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
        ctx.input_dtype(1),
    ) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype_a, complex)?;
    if dtype_a != dtype_b {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: format!(
                "A and B must share the same floating dtype, got {dtype_a:?} and {dtype_b:?}"
            ),
        });
    }
    let (a_batch, am, an) = linalg_split_matrix(OP, "A", &a, complex)?;
    let (b_batch, bm, bn) = linalg_split_matrix(OP, "B", &b, complex)?;
    linalg_check_square(OP, am, an)?;
    let n_ref = am.as_const().or_else(|| an.as_const());
    let b_match = if left { bm } else { bn };
    if matches!((n_ref, b_match.as_const()), (Some(n), Some(bm_dim)) if n != bm_dim) {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: if left {
                "B rows must match A matrix order N when left=1".into()
            } else {
                "B columns must match A matrix order N when left=0".into()
            },
        });
    }
    let mut out = ctx.broadcast(a_batch, b_batch)?;
    out.push(bm.clone());
    out.push(bn.clone());
    if complex {
        out.push(DimExpr::constant(2));
    }
    ctx.set_output(0, dtype_a, out);
    Ok(())
}

fn lu_factor(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_lu_factor_ex";
    let LinalgOp::LuFactor { complex, .. } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(a), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype, complex)?;
    let (batch, m, n) = linalg_split_matrix(OP, "A", &a, complex)?;
    let k = min_dim(ctx, m, n);
    let mut lu_shape = batch.to_vec();
    lu_shape.push(m.clone());
    lu_shape.push(n.clone());
    if complex {
        lu_shape.push(DimExpr::constant(2));
    }
    let mut piv_shape = batch.to_vec();
    piv_shape.push(k);
    let info_shape = batch.to_vec();
    ctx.set_output(0, dtype, lu_shape);
    ctx.set_output(1, DataType::Int32, piv_shape);
    if ctx.node.outputs().len() >= 3 {
        ctx.set_output(2, DataType::Int32, info_shape);
    }
    Ok(())
}

fn lu_solve(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_lu_solve";
    let LinalgOp::LuSolve { left, complex, .. } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(lu), Some(piv), Some(b), Some(dtype_lu), Some(dtype_piv), Some(dtype_b)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_shape(1).map(<[DimExpr]>::to_vec),
        ctx.input_shape(2).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
        ctx.input_dtype(1),
        ctx.input_dtype(2),
    ) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype_lu, complex)?;
    if dtype_piv != DataType::Int32 {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: format!("pivots must have Int32 dtype, got {dtype_piv:?}"),
        });
    }
    if dtype_lu != dtype_b {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: format!(
                "LU and B must share the same floating dtype, got {dtype_lu:?} and {dtype_b:?}"
            ),
        });
    }
    let (lu_batch, lu_m, lu_n) = linalg_split_matrix(OP, "LU", &lu, complex)?;
    let [piv_batch @ .., piv_n] = piv.as_slice() else {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: "pivots must have rank >= 1 with shape [..., N]".into(),
        });
    };
    let (b_batch, bm, bn) = linalg_split_matrix(OP, "B", &b, complex)?;
    linalg_check_square(OP, lu_m, lu_n)?;
    let n_ref = lu_m.as_const().or_else(|| lu_n.as_const());
    if matches!((n_ref, piv_n.as_const()), (Some(n), Some(pn)) if n != pn) {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: "pivots trailing dimension must match LU order N".into(),
        });
    }
    let b_match = if left { bm } else { bn };
    if matches!((n_ref, b_match.as_const()), (Some(n), Some(bd)) if n != bd) {
        return Err(ShapeInferError::Invalid {
            op: OP.into(),
            detail: if left {
                "B rows must match LU order N when left=1".into()
            } else {
                "B columns must match LU order N when left=0".into()
            },
        });
    }
    let ab = ctx.broadcast(lu_batch, piv_batch)?;
    let mut out = ctx.broadcast(&ab, b_batch)?;
    out.push(bm.clone());
    out.push(bn.clone());
    if complex {
        out.push(DimExpr::constant(2));
    }
    ctx.set_output(0, dtype_lu, out);
    Ok(())
}

fn qr(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::{LinalgOp, QrMode};
    const OP: &str = "linalg_qr";
    let LinalgOp::Qr { mode, complex } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(a), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype, complex)?;
    let (batch, m, n) = linalg_split_matrix(OP, "A", &a, complex)?;
    let k = min_dim(ctx, m, n);
    let (q_tail, r_tail) = match mode {
        QrMode::Reduced => ([m.clone(), k.clone()], [k, n.clone()]),
        QrMode::Complete => ([m.clone(), m.clone()], [m.clone(), n.clone()]),
        QrMode::R => ([DimExpr::constant(0), DimExpr::constant(0)], [k, n.clone()]),
    };
    let mut q_shape = batch.to_vec();
    q_shape.extend(q_tail);
    if complex {
        q_shape.push(DimExpr::constant(2));
    }
    ctx.set_output(0, dtype, q_shape);
    let mut r_shape = batch.to_vec();
    r_shape.extend(r_tail);
    if complex {
        r_shape.push(DimExpr::constant(2));
    }
    ctx.set_output(1, dtype, r_shape);
    Ok(())
}

fn svd(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_svd";
    let LinalgOp::Svd {
        full_matrices,
        compute_uv,
        complex,
    } = LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
        op: OP.into(),
        detail,
    })?
    else {
        unreachable!()
    };
    let (Some(a), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype, complex)?;
    let (batch, m, n) = linalg_split_matrix(OP, "A", &a, complex)?;
    let k = min_dim(ctx, m, n);
    // Singular values S are always real (no trailing complex lane).
    let mut s_shape = batch.to_vec();
    s_shape.push(k.clone());
    if !compute_uv && ctx.node.outputs().len() == 1 {
        ctx.set_output(0, dtype, s_shape);
        return Ok(());
    }
    let mut u_shape = batch.to_vec();
    if compute_uv {
        u_shape.push(m.clone());
        u_shape.push(if full_matrices { m.clone() } else { k.clone() });
    } else {
        u_shape.push(DimExpr::constant(0));
        u_shape.push(DimExpr::constant(0));
    }
    if complex {
        u_shape.push(DimExpr::constant(2));
    }
    ctx.set_output(0, dtype, u_shape);
    ctx.set_output(1, dtype, s_shape);
    let mut vh_shape = batch.to_vec();
    if compute_uv {
        vh_shape.push(if full_matrices { n.clone() } else { k });
        vh_shape.push(n.clone());
    } else {
        vh_shape.push(DimExpr::constant(0));
        vh_shape.push(DimExpr::constant(0));
    }
    if complex {
        vh_shape.push(DimExpr::constant(2));
    }
    ctx.set_output(2, dtype, vh_shape);
    Ok(())
}

fn eigh(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linalg_ops::LinalgOp;
    const OP: &str = "linalg_eigh";
    let LinalgOp::Eigh { complex, .. } =
        LinalgOp::from_node(ctx.node).map_err(|detail| ShapeInferError::Invalid {
            op: OP.into(),
            detail,
        })?
    else {
        unreachable!()
    };
    let (Some(a), Some(dtype)) = (
        ctx.input_shape(0).map(<[DimExpr]>::to_vec),
        ctx.input_dtype(0),
    ) else {
        return Ok(());
    };
    linalg_check_float(OP, dtype, complex)?;
    let (batch, m, n) = linalg_split_matrix(OP, "A", &a, complex)?;
    linalg_check_square(OP, m, n)?;
    // Eigenvalues of a Hermitian matrix are always real (no trailing complex lane).
    let mut w_shape = batch.to_vec();
    w_shape.push(n.clone());
    ctx.set_output(0, dtype, w_shape);
    if ctx.node.outputs().len() >= 2 {
        let mut v_shape = batch.to_vec();
        v_shape.push(m.clone());
        v_shape.push(n.clone());
        if complex {
            v_shape.push(DimExpr::constant(2));
        }
        ctx.set_output(1, dtype, v_shape);
    }
    Ok(())
}

fn gguf_local_projection(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::gguf_functions::{self, VerifiedGgufOp};
    let Some(spec) = gguf_functions::parse_verified(ctx.node) else {
        // The host must verify the function body before inferring from its contract.
        return Ok(());
    };
    let output_dtype = spec.output_dtype();
    match spec {
        VerifiedGgufOp::PackedDequantize(cfg) => {
            let shape = cfg.shape.into_iter().map(DimExpr::constant).collect();
            ctx.set_output(0, output_dtype, shape);
            Ok(())
        }
        VerifiedGgufOp::PackedGetRows(cfg) => {
            let Some(ids_shape) = ctx.input_shape(1) else {
                return Ok(());
            };
            let Some(&width) = cfg.shape.last() else {
                return Err(ShapeInferError::Invalid {
                    op: ctx.node.op_type.clone(),
                    detail: "GetRows bank shape must have rank >= 2".into(),
                });
            };
            let mut shape = ids_shape.to_vec();
            shape.push(DimExpr::constant(width));
            ctx.set_output(0, output_dtype, shape);
            Ok(())
        }
        VerifiedGgufOp::PackedExpertMlp { config, .. } => {
            let Some(x_shape) = ctx.input_shape(0) else {
                return Ok(());
            };
            let [tokens, _] = x_shape else {
                return Err(ShapeInferError::Invalid {
                    op: ctx.node.op_type.clone(),
                    detail: "expert activation requires rank two".into(),
                });
            };
            ctx.set_output(
                0,
                output_dtype,
                vec![tokens.clone(), DimExpr::constant(config.width)],
            );
            Ok(())
        }
        VerifiedGgufOp::PackedRouted { config, .. } => {
            let Some([rows, selections]) = ctx.input_shape(2) else {
                return Ok(());
            };
            ctx.set_output(
                0,
                output_dtype,
                vec![
                    rows.clone(),
                    selections.clone(),
                    DimExpr::constant(config.shape[1]),
                ],
            );
            Ok(())
        }
        VerifiedGgufOp::HalfMulMat(cfg) => {
            let Some(mut shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
                return Ok(());
            };
            let Some(last) = shape.last_mut() else {
                return Err(ShapeInferError::Invalid {
                    op: ctx.node.op_type.clone(),
                    detail: "activation requires a final K dimension".into(),
                });
            };
            *last = DimExpr::constant(cfg.width);
            ctx.set_output(0, output_dtype, shape);
            Ok(())
        }
        VerifiedGgufOp::PackedMulMat(cfg) => {
            let Some(mut shape) = ctx.input_shape(0).map(<[DimExpr]>::to_vec) else {
                return Ok(());
            };
            let Some(last) = shape.last_mut() else {
                return Err(ShapeInferError::Invalid {
                    op: ctx.node.op_type.clone(),
                    detail: "activation requires a final K dimension".into(),
                });
            };
            *last = DimExpr::constant(cfg.width);
            ctx.set_output(0, output_dtype, shape);
            Ok(())
        }
    }
}

pub fn register(reg: &mut InferenceRegistry) {
    use nxrt_ir::gguf_functions;
    for operator in [
        gguf_functions::PACKED_MUL_MAT,
        gguf_functions::PACKED_EXPERT_MLP,
        gguf_functions::PACKED_GET_ROWS,
        gguf_functions::PACKED_DEQUANTIZE,
        nxrt_ir::ai_ggml::MUL_MAT_ID,
        nxrt_ir::ai_ggml::MUL_MAT_ID_SWIGLU,
    ] {
        reg.register(gguf_functions::DOMAIN, operator, 1, gguf_local_projection);
    }
    reg.register("", "MatMul", 1, matmul);
    reg.register("", "MatMulInteger", 10, matmul_integer);
    reg.register("", "QLinearMatMul", 10, qlinear_matmul);
    reg.register("", "Gemm", 1, gemm);
    reg.register("", "Det", 11, det);
    reg.register("com.microsoft", "CDist", 1, cdist);
    reg.register("com.microsoft", "Inverse", 1, inverse);
    let aten = nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN;
    reg.register_through(aten, "linalg_inv", 1, 1, linalg_inv);
    reg.register_through(aten, "linalg_cholesky_ex", 1, 1, cholesky);
    reg.register_through(aten, "linalg_solve_triangular", 1, 1, triangular_solve);
    reg.register_through(aten, "linalg_lu_factor_ex", 1, 1, lu_factor);
    reg.register_through(aten, "linalg_lu_solve", 1, 1, lu_solve);
    reg.register_through(aten, "linalg_qr", 1, 1, qr);
    reg.register_through(aten, "linalg_svd", 1, 1, svd);
    reg.register_through(aten, "linalg_eigh", 1, 1, eigh);
    reg.register(
        "pkg.nxrt._private",
        "BlockQuantizedMatMulResidual",
        1,
        packed_quantized_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        "BlockQuantizedMatMul",
        1,
        packed_quantized_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        "BlockQuantizedMultiMatMul",
        1,
        packed_quantized_multi_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        "RmsNormalizedBlockQuantizedMatMul",
        1,
        packed_quantized_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        "RmsNormalizedBlockQuantizedSwiGLU",
        1,
        packed_quantized_swiglu,
    );
    reg.register(
        "pkg.nxrt._private",
        "RmsNormalizedBlockQuantizedMultiMatMul",
        1,
        packed_quantized_multi_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        "RmsNormalizedBlockQuantizedSwiGLUResidual",
        1,
        packed_quantized_swiglu,
    );
    reg.register(
        "pkg.nxrt._private",
        "BlockQuantizedSwiGLUResidual",
        1,
        packed_quantized_swiglu,
    );
    reg.register(
        "pkg.nxrt._private",
        "BlockQuantizedSwiGLU",
        1,
        packed_quantized_swiglu,
    );
    reg.register(
        "pkg.nxrt._private",
        "BlockQuantizedShortConv",
        1,
        packed_quantized_shortconv,
    );
    reg.register(
        "pkg.nxrt._private",
        "GatedCausalConvWithState",
        1,
        gated_causal_conv,
    );
    reg.register(
        "pkg.nxrt._private",
        nxrt_ir::packed_matmul::OP,
        1,
        packed_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        nxrt_ir::packed_matmul::PARALLEL_OP,
        1,
        parallel_packed_matmul,
    );
    reg.register(
        "pkg.nxrt._private",
        nxrt_ir::packed_matmul::HALF_OP,
        1,
        packed_matmul,
    );
    reg.register(
        "com.microsoft",
        "MatMulBlockQuantizedFp8Weight",
        1,
        block_fp8_matmul,
    );
    reg.register(
        "com.microsoft",
        "MatMulBlockQuantizedFp4Weight",
        1,
        block_fp4_matmul,
    );
    reg.register("com.microsoft", "MatMulNBits", 1, quantized_matmul);
    // com.microsoft fused matmul honors transA/transB/transBatch attributes.
    reg.register("com.microsoft", "FusedMatMul", 1, fused_matmul);
    // The optimizer's MatMul+Add(bias) fusion: output shape == MatMul's.
    reg.register("com.microsoft", "FusedMatMulBias", 1, fused_matmul_bias);
    // The optimizer's MatMul+Add(bias)+Relu fusion: output shape == MatMul's
    // (bias broadcasts, Relu is elementwise).
    reg.register("com.microsoft", "FusedGemm", 1, fused_gemm);
    // The optimizer's SDPA-core fusion: output shape == MatMul(probs, V)'s.
    reg.register("com.microsoft", "FusedAttention", 1, fused_attention);
    // Standard ai.onnx::Attention. Added at opset 23; the shape contract is
    // unchanged through opset 26 (the opset-24 revision only adds the
    // `nonpad_kv_seqlen` external-cache input, which never concatenates a past
    // cache — total_seq stays kv_seq). The registry resolves the highest
    // `min_opset <= version`, so this single rule serves opsets 23–26.
    reg.register("", "Attention", 23, attention);
    // com.microsoft::Attention (opset 1): raw hidden states plus a packed Q/K/V
    // projection. This is used by optimized Whisper encoders.
    reg.register("com.microsoft", "Attention", 1, msft_attention);
    // com.microsoft::MultiHeadAttention (opset 1): separate Q/K/V inputs whose
    // value head size may differ from the query/key head size, so the output
    // and present_value are sized from V while present_key is sized from Q/K.
    reg.register(
        "com.microsoft",
        "MultiHeadAttention",
        1,
        multi_head_attention,
    );
}
