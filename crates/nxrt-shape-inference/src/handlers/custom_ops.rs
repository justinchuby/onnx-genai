//! Shape rules for runtime custom operators.

use nxrt_ir::{Attribute, DataType};

use crate::context::InferenceContext;
use crate::dim_expr::DimExpr;
use crate::error::ShapeInferError;
use crate::registry::InferenceRegistry;

/// `MoE`/`QMoE`: the single output preserves the activation tensor.
pub fn moe(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 1)?;
    if let Some(input) = ctx.input_type(0).cloned() {
        ctx.set_output_type(0, input);
    }
    Ok(())
}

/// The private routed target preserves X geometry without inspecting payloads.
/// Bank encoding affects storage, not the activation/output shape relation.
fn quantized_routed_moe(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 1)?;
    let invalid = |detail| ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    };
    if ctx.node.inputs().len() != 8
        || [0, 1, 2, 5]
            .iter()
            .any(|&slot| ctx.node.inputs()[slot].is_none())
    {
        return Err(invalid(
            "expected 8 X/router/expert-bank slots with X, router and both code banks present; preserve absent scale/zero slots for packed banks".into(),
        ));
    }
    for (slot, name) in [(0, "X"), (1, "router")] {
        if let Some(dtype) = ctx.input_dtype(slot)
            && dtype != DataType::Float32
        {
            return Err(invalid(format!(
                "{name} input {slot} has {dtype:?}; bind FLOAT activations and routing scores"
            )));
        }
        if let Some(rank) = ctx.input_rank(slot)
            && !(if slot == 0 {
                (2..=3).contains(&rank)
            } else {
                rank == 2
            })
        {
            return Err(invalid(format!(
                "{name} input {slot} has rank {rank}; X must have rank 2 or 3 and router must have rank 2"
            )));
        }
    }
    moe(ctx)
}

fn softmax_first_moe(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let invalid = |detail| ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    };
    let attributes =
        nxrt_ir::routed_moe::softmax_first::Attributes::from_node(ctx.node).map_err(invalid)?;
    if ctx.node.inputs().len() != 8
        || [0, 1, 2, 5]
            .iter()
            .any(|&slot| ctx.node.inputs()[slot].is_none())
    {
        return Err(invalid("expected eight activation/probability/bank slots; bind X, probabilities and both code banks".into()));
    }
    for (bank, scale, zero) in [(&attributes.first, 3, 4), (&attributes.down, 6, 7)] {
        match bank {
            nxrt_ir::routed_moe::BankEncoding::Affine { .. }
                if ctx.node.inputs()[scale].is_none() =>
            {
                return Err(invalid(format!(
                    "affine scales present are required in slot {scale}; bind the projection scales"
                )));
            }
            nxrt_ir::routed_moe::BankEncoding::Packed(_)
                if ctx.node.inputs()[scale].is_some() || ctx.node.inputs()[zero].is_some() =>
            {
                return Err(invalid(format!(
                    "packed bank requires absent scale/zero slots {scale}/{zero}"
                )));
            }
            _ => {}
        }
    }
    for slot in [0, 1] {
        if ctx
            .input_dtype(slot)
            .is_some_and(|dtype| dtype != DataType::Float32)
            || ctx.input_rank(slot).is_some_and(|rank| rank != 2)
        {
            return Err(invalid(format!(
                "input {slot} must be a rank-two FLOAT activation/probability tensor"
            )));
        }
    }
    moe(ctx)
}

fn packed_moe(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(ctx.node).map_err(|detail| {
        ShapeInferError::Invalid {
            op: ctx.node.op_type.clone(),
            detail,
        }
    })?;
    moe(ctx)
}

/// `SparseKvGather`: cache `[B,G,C,D]` and indices `[B,G,Q,K]` produce
/// selected KV `[B,G,Q,K,D]`.
pub fn sparse_kv_gather(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 1)?;
    let Some(cache) = rank_shape(ctx, 0, 4)? else {
        return Ok(());
    };
    let Some(indices) = rank_shape(ctx, 1, 4)? else {
        return Ok(());
    };
    let dtype = ctx.input_dtype(0).unwrap_or(DataType::Float32);
    ctx.set_output(
        0,
        dtype,
        vec![
            cache[0].clone(),
            cache[1].clone(),
            indices[2].clone(),
            indices[3].clone(),
            cache[3].clone(),
        ],
    );
    Ok(())
}

/// `pkg.nxrt._private::KvCacheCapacityAppend`: the CUDA-only in-place capacity-write
/// replacement for a KV-cache-growth `Concat` (inputs `[past, current,
/// position_ids]`, aliasing `present == past`). Its output shape is always
/// exactly `past`'s shape -- the whole point of the physical-capacity write is
/// that it never grows the tensor -- unlike the `Concat` it replaces, whose
/// shape genuinely widens every step.
pub fn kv_cache_capacity_append(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 1)?;
    if let Some(past) = ctx.input_type(0).cloned() {
        ctx.set_output_type(0, past);
    }
    Ok(())
}

/// `pkg.nxrt._private::IndexShare`: selected-token attention. Output 0 mirrors the query
/// `[B, num_heads, S_q, H]`. When the present KV cache is also returned (3
/// outputs), outputs 1/2 are `[B, kv_num_heads, S_past + S_cur, H]`.
pub fn index_share(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(query) = rank_shape(ctx, 0, 4)? else {
        return Ok(());
    };
    let dtype = ctx.input_dtype(0).unwrap_or(DataType::Float32);
    ctx.set_output(0, dtype, query.clone());
    if ctx.num_outputs() == 3 {
        let Some(key) = rank_shape(ctx, 1, 4)? else {
            return Ok(());
        };
        let total = match ctx.input_shape(3) {
            Some(past) if past.len() == 4 => past[2].add(&key[2]),
            _ => key[2].clone(),
        };
        let kv_dtype = ctx.input_dtype(1).unwrap_or(dtype);
        let present = vec![key[0].clone(), key[1].clone(), total, key[3].clone()];
        ctx.set_output(1, kv_dtype, present.clone());
        ctx.set_output(2, kv_dtype, present);
    }
    Ok(())
}

/// Packed QKV and separate inputs both return token-major rows.
pub fn packed_multi_head_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 1)?;
    let Some(query) = ctx.input_shape(0) else {
        return Ok(());
    };
    let (tokens, hidden) = match query {
        [tokens, heads, projections, depth] => {
            if projections.as_const().is_some_and(|count| count != 3) {
                return Err(ShapeInferError::Invalid {
                    op: ctx.op().into(),
                    detail: "packed query must have three projection planes".into(),
                });
            }
            (tokens.clone(), heads.mul(depth))
        }
        [tokens, _] => {
            let tokens = tokens.clone();
            let Some(value) = rank_shape(ctx, 2, 2)? else {
                return Ok(());
            };
            (tokens, value[1].clone())
        }
        _ => {
            return Err(ShapeInferError::Invalid {
                op: ctx.op().into(),
                detail: "query must be rank 2 or packed rank 4".into(),
            });
        }
    };
    if let Some(dtype) = ctx.input_dtype(0) {
        ctx.set_output(0, dtype, vec![tokens, hidden]);
    }
    Ok(())
}

/// Paged attention returns token-major context and the physical cache tensors.
pub fn paged_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(query) = rank_shape(ctx, 0, 2)? else {
        return Ok(());
    };
    let Some(key_cache) = rank_shape(ctx, 3, 4)? else {
        return Ok(());
    };
    let query_heads = positive_attr(ctx, "num_heads")?;
    let configured_value_size = nonnegative_attr(ctx, "v_head_size", 0)?;
    let value_depth = if configured_value_size == 0 {
        key_cache[3].clone()
    } else {
        DimExpr::constant(configured_value_size)
    };
    let dtype = ctx.input_dtype(0).unwrap_or(DataType::Float16);
    ctx.set_output(
        0,
        dtype,
        vec![
            query[0].clone(),
            value_depth.mul(&DimExpr::constant(query_heads)),
        ],
    );
    if ctx.num_outputs() >= 2
        && let Some(dtype) = ctx.input_dtype(3)
    {
        ctx.set_output(1, dtype, key_cache);
    }
    if ctx.num_outputs() >= 3
        && let Some(value_cache) = rank_shape(ctx, 4, 4)?
        && let Some(dtype) = ctx.input_dtype(4)
    {
        ctx.set_output(2, dtype, value_cache);
    }
    Ok(())
}

/// `pkg.nxrt._private::VarlenAttention`: packed token-major attention. The output keeps
/// query's total-token/head dimensions and uses value's head width.
pub fn varlen_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 1)?;
    let Some(query) = rank_shape(ctx, 0, 3)? else {
        return Ok(());
    };
    let Some(value) = rank_shape(ctx, 2, 3)? else {
        return Ok(());
    };
    let dtype = ctx.input_dtype(0).unwrap_or(DataType::Float32);
    ctx.set_output(
        0,
        dtype,
        vec![query[0].clone(), query[1].clone(), value[2].clone()],
    );
    Ok(())
}

/// Frozen stateful `CompressedSparseAttention` v1 output shapes.
pub fn compressed_sparse_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let Some(query) = rank_shape(ctx, 0, 4)? else {
        return Ok(());
    };
    let ratio = positive_attr(ctx, "compression_ratio")?;
    if !matches!(ratio, 4 | 128) {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("compression_ratio must be 4 or 128, got {ratio}"),
        });
    }
    let _num_heads = positive_attr(ctx, "num_heads")?;
    let head_dim = positive_attr(ctx, "head_dim")?;
    let rope_dim = nonnegative_attr(ctx, "qk_rope_head_dim", 0)?;
    let cache_format = ctx
        .node
        .attr("cache_format")
        .map(|attr| {
            attr.as_str().ok_or_else(|| ShapeInferError::Invalid {
                op: ctx.op().into(),
                detail: "cache_format must be a string".into(),
            })
        })
        .transpose()?
        .unwrap_or("f32");
    let (cache_dtype, stored_width) = stored_width(ctx, cache_format, head_dim, rope_dim)?;
    let records = ctx
        .input_shape_data(9)
        .filter(|data| data.is_scalar())
        .and_then(|data| data.elems.first())
        .and_then(DimExpr::as_const)
        .filter(|&total| total >= 0)
        .map(|total| DimExpr::constant(total / ratio))
        .unwrap_or_else(|| ctx.fresh_dim());

    ctx.set_output(0, DataType::Float32, query.clone());
    ctx.set_output(
        1,
        cache_dtype,
        vec![query[0].clone(), records.clone(), c(stored_width)],
    );

    if ratio == 128 {
        if ctx.num_outputs() != 3 {
            return Err(ShapeInferError::Arity {
                op: ctx.op().into(),
                expected: "exactly 3 outputs for compression_ratio=128".into(),
                found: ctx.num_outputs(),
            });
        }
        ctx.set_output(
            2,
            DataType::Float32,
            vec![query[0].clone(), c(ratio), c(2), c(head_dim)],
        );
        return Ok(());
    }

    if !(5..=6).contains(&ctx.num_outputs()) {
        return Err(ShapeInferError::Arity {
            op: ctx.op().into(),
            expected: "5 or 6 outputs for compression_ratio=4".into(),
            found: ctx.num_outputs(),
        });
    }
    if cache_format != "fp8_e4m3_block64" {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: "compression_ratio=4 requires cache_format='fp8_e4m3_block64'".into(),
        });
    }
    let index_heads = positive_attr(ctx, "index_num_heads")?;
    let index_dim = positive_attr(ctx, "index_head_dim")?;
    let index_topk = positive_attr(ctx, "index_topk")?;
    let index_width = fp4_width(ctx, index_dim)?;
    let compressor_width = doubled(ctx, "head_dim", head_dim)?;
    let index_compressor_width = doubled(ctx, "index_head_dim", index_dim)?;
    ctx.set_output(
        2,
        DataType::Float32,
        vec![query[0].clone(), c(8), c(2), c(compressor_width)],
    );
    ctx.set_output(
        3,
        DataType::Uint8,
        vec![query[0].clone(), records.clone(), c(index_width)],
    );
    ctx.set_output(
        4,
        DataType::Float32,
        vec![query[0].clone(), c(8), c(2), c(index_compressor_width)],
    );
    if ctx.num_outputs() == 6 {
        let selections = records
            .as_const()
            .map(|count| DimExpr::constant(count.min(index_topk)))
            .unwrap_or_else(|| ctx.fresh_dim());
        ctx.set_output(
            5,
            DataType::Int32,
            vec![
                query[0].clone(),
                c(index_heads),
                query[1].clone(),
                selections,
            ],
        );
    }
    Ok(())
}

fn rank_shape(
    ctx: &InferenceContext,
    index: usize,
    expected: usize,
) -> Result<Option<Vec<DimExpr>>, ShapeInferError> {
    let Some(shape) = ctx.input_shape(index) else {
        return Ok(None);
    };
    if shape.len() != expected {
        return Err(ShapeInferError::InvalidRank {
            op: ctx.op().into(),
            index,
            rank: shape.len(),
            detail: format!("expected rank {expected}"),
        });
    }
    Ok(Some(shape.to_vec()))
}

fn require_outputs(ctx: &InferenceContext, expected: usize) -> Result<(), ShapeInferError> {
    if ctx.num_outputs() != expected {
        return Err(ShapeInferError::Arity {
            op: ctx.op().into(),
            expected: format!("exactly {expected} output(s)"),
            found: ctx.num_outputs(),
        });
    }
    Ok(())
}

fn int_attr(ctx: &InferenceContext, name: &str, default: i64) -> Result<i64, ShapeInferError> {
    match ctx.node.attr(name) {
        Some(attr) => attr.as_int().ok_or_else(|| ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("{name} must be an integer"),
        }),
        None => Ok(default),
    }
}

fn positive_attr(ctx: &InferenceContext, name: &str) -> Result<i64, ShapeInferError> {
    let value = ctx
        .node
        .attr(name)
        .and_then(Attribute::as_int)
        .ok_or_else(|| ShapeInferError::MissingAttribute {
            op: ctx.op().into(),
            attr: name.into(),
        })?;
    if value <= 0 {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("{name} must be positive, got {value}"),
        });
    }
    Ok(value)
}

fn nonnegative_attr(
    ctx: &InferenceContext,
    name: &str,
    default: i64,
) -> Result<i64, ShapeInferError> {
    let value = int_attr(ctx, name, default)?;
    if value < 0 {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("{name} must be non-negative, got {value}"),
        });
    }
    Ok(value)
}

fn stored_width(
    ctx: &InferenceContext,
    format: &str,
    head_dim: i64,
    rope_dim: i64,
) -> Result<(DataType, i64), ShapeInferError> {
    match format {
        "f32" => Ok((DataType::Float32, head_dim)),
        "fp8_e4m3_block64" => {
            let non_rope = head_dim.checked_sub(rope_dim).filter(|dim| dim % 64 == 0);
            let Some(non_rope) = non_rope else {
                return Err(ShapeInferError::Invalid {
                    op: ctx.op().into(),
                    detail: "non-RoPE head width must be non-negative and divisible by 64".into(),
                });
            };
            let width = (non_rope / 64)
                .checked_mul(65)
                .and_then(|width| rope_dim.checked_mul(2)?.checked_add(width))
                .ok_or_else(|| ShapeInferError::Invalid {
                    op: ctx.op().into(),
                    detail: "FP8 cache width overflow".into(),
                })?;
            Ok((DataType::Uint8, width))
        }
        "fp4_e2m1_block32" => Ok((DataType::Uint8, fp4_width(ctx, head_dim)?)),
        other => Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("unsupported cache_format '{other}'"),
        }),
    }
}

fn fp4_width(ctx: &InferenceContext, logical_width: i64) -> Result<i64, ShapeInferError> {
    if logical_width % 32 != 0 {
        return Err(ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("FP4 logical width {logical_width} must be divisible by 32"),
        });
    }
    logical_width
        .checked_div(32)
        .and_then(|blocks| blocks.checked_mul(17))
        .ok_or_else(|| ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: "FP4 cache width overflow".into(),
        })
}

fn doubled(ctx: &InferenceContext, name: &str, value: i64) -> Result<i64, ShapeInferError> {
    value
        .checked_mul(2)
        .ok_or_else(|| ShapeInferError::Invalid {
            op: ctx.op().into(),
            detail: format!("{name} doubled width overflow"),
        })
}

fn c(value: i64) -> DimExpr {
    DimExpr::constant(value)
}

fn causal_conv_with_state(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let standard = ctx.node.is_default_domain();
    let present = ctx.node.outputs().get(1).is_some_and(Option::is_some);
    let state_input = if !standard && ctx.has_input(3) { 3 } else { 0 };
    let concrete_dtype = |slot| {
        ctx.input_dtype(slot)
            .filter(|&dtype| dtype != DataType::Undefined)
    };
    let state_dtype = concrete_dtype(state_input);
    if let Some(input) = ctx.input_type(0).cloned() {
        ctx.set_output_type(0, input);
    } else if let Some(dtype) = concrete_dtype(0) {
        ctx.set_output_dtype(0, dtype);
    }
    if !standard && !present {
        // An explicitly empty slot may still need typed scratch at the ORT ABI.
        // There is no graph state output whose geometry needs inference.
        if ctx.num_outputs() > 1
            && let Some(dtype) = state_dtype
        {
            ctx.set_output_dtype(1, dtype);
        }
        return Ok(());
    }

    let invalid = |detail: String| ShapeInferError::Invalid {
        op: ctx.op().into(),
        detail,
    };
    if standard {
        require_outputs(ctx, 2)?;
        if !present || ctx.node.outputs()[0].is_none() {
            return Err(invalid(
                "ai.onnx requires both outputs; bind output and present_state".into(),
            ));
        }
    }
    let dilation =
        nxrt_ir::causal_conv_with_state::Dilation::parse(ctx.node, ctx.opset(ctx.node.domain()))
            .map_err(invalid)?;
    if standard
        && let Some(activation) = ctx.node.attr("activation")
        && !matches!(activation.as_str(), Some("none" | "silu" | "swish"))
    {
        return Err(invalid(format!(
            "activation must be none, silu, or swish, got {activation:?}"
        )));
    }
    let input_shape = rank_shape(ctx, 0, 3)?;
    let weight_shape = rank_shape(ctx, 1, 3)?;
    let bias_shape = rank_shape(ctx, 2, 1)?;
    let past_shape = rank_shape(ctx, 3, 3)?;
    if let Some(w) = &weight_shape
        && (w[1].as_const().is_some_and(|d| d != 1) || w[2].as_const().is_some_and(|d| d < 1))
    {
        return Err(invalid(format!(
            "weight must be [C, 1, K] with K >= 1, got {w:?}"
        )));
    }
    let kernel = weight_shape.as_ref().map(|w| &w[2]);
    let past_history = past_shape.as_ref().map(|past| &past[2]);
    let history = if let Some(kernel) = kernel.and_then(DimExpr::as_const) {
        Some(c(dilation.history(kernel).map_err(invalid)?))
    } else if let Some(history) = past_history {
        if let Some(extent) = history.as_const() {
            if extent == i64::MAX {
                return Err(invalid(format!(
                    "past_state history {extent} plus one exceeds int64; reduce kernel width or dilation"
                )));
            }
            if extent < 0 || extent % dilation.value() != 0 {
                return Err(invalid(format!(
                    "past_state history must be a nonnegative multiple of dilation {}, got {extent}",
                    dilation.value()
                )));
            }
        }
        // The past axis can be bound at runtime; a symbolic kernel expression
        // would lower to a new unbound symbol.
        Some(history.clone())
    } else {
        kernel.map(|k| k.sub(&c(1)).mul(&c(dilation.value())))
    };
    let matches = |expected: &DimExpr, actual: &DimExpr, name: &str| {
        if let (Some(a), Some(b)) = (expected.as_const(), actual.as_const())
            && a != b
        {
            return Err(invalid(format!("{name} must be {a}, got {b}")));
        }
        Ok(())
    };
    if let Some(x) = &input_shape {
        if let Some(w) = weight_shape {
            matches(&x[1], &w[0], "weight channels")?;
        }
        if let Some(bias) = bias_shape {
            matches(&x[1], &bias[0], "bias channels")?;
        }
        if let Some(past) = &past_shape {
            matches(&x[0], &past[0], "past_state batch")?;
            matches(&x[1], &past[1], "past_state channels")?;
        }
    }
    if let (Some(history), Some(past)) = (&history, past_history) {
        matches(history, past, "past_state history")?;
    }
    if let Some(dtype) = state_dtype {
        let geometry = if state_input == 3 {
            past_shape.or(input_shape)
        } else {
            input_shape
        };
        if let Some(shape) = geometry {
            let history = history.unwrap_or_else(|| ctx.fresh_dim());
            ctx.set_output(1, dtype, vec![shape[0].clone(), shape[1].clone(), history]);
        } else {
            ctx.set_output_dtype(1, dtype);
        }
    }
    Ok(())
}

/// `com.microsoft::LinearAttention`: output 0 is `[B, T, max(H_q, H_kv)·d_v]`
/// where `d_v = value_hidden / H_kv`; output 1 (present recurrent state)
/// preserves the past-state `[B, H_kv, d_k, d_v]` cache supplied as input 3.
pub fn linear_attention(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let q_num_heads = int_attr(ctx, "q_num_heads", 0)?;
    let kv_num_heads = int_attr(ctx, "kv_num_heads", 0)?;
    let window = int_attr(ctx, "state_window", 0)?;
    if window < 0 {
        return Err(ShapeInferError::Invalid {
            op: "LinearAttention".into(),
            detail: "state_window must be nonnegative".into(),
        });
    }
    if let (Some(query), Some(query_shape), Some(value_shape)) = (
        ctx.input_type(0).map(|t| t.dtype),
        ctx.input_shape(0).map(<[_]>::to_vec),
        ctx.input_shape(2).map(<[_]>::to_vec),
    ) && query_shape.len() == 3
        && value_shape.len() == 3
        && kv_num_heads > 0
        && q_num_heads > 0
    {
        let out_heads = q_num_heads.max(kv_num_heads);
        let d_v = value_shape[2]
            .checked_div(&c(kv_num_heads))
            .unwrap_or_else(DimExpr::overflow);
        let out_hidden = d_v.mul(&c(out_heads));
        if ctx.num_outputs() >= 2 && !ctx.has_input(3) {
            let d_k = query_shape[2]
                .checked_div(&c(q_num_heads))
                .unwrap_or_else(DimExpr::overflow);
            let mut state = vec![query_shape[0].clone(), c(kv_num_heads), d_k, d_v];
            if window != 0 {
                state.insert(0, c(window));
            }
            ctx.set_output(1, query, state);
        }
        ctx.set_output(
            0,
            query,
            vec![query_shape[0].clone(), query_shape[1].clone(), out_hidden],
        );
    }
    if ctx.num_outputs() >= 2
        && ctx.has_input(3)
        && let Some(state) = ctx.input_type(3).cloned()
    {
        ctx.set_output_type(1, state);
    }
    Ok(())
}

fn linear_attention_v27(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    require_outputs(ctx, 2)?;
    let mode = ctx
        .node
        .attr("update_rule")
        .and_then(Attribute::as_str)
        .unwrap_or("gated_delta");
    if let Some(detail) =
        nxrt_ir::linear_attention::gate_error(mode, ctx.has_input(4), ctx.has_input(5))
    {
        return Err(ShapeInferError::Invalid {
            op: "LinearAttention".into(),
            detail,
        });
    }
    let q_heads = int_attr(ctx, "q_num_heads", 0)?;
    let kv_heads = int_attr(ctx, "kv_num_heads", 0)?;
    if q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 {
        return Err(ShapeInferError::Invalid {
            op: "LinearAttention".into(),
            detail: format!(
                "q_num_heads={q_heads} must be a positive multiple of kv_num_heads={kv_heads}"
            ),
        });
    }
    let Some(dtype) = ctx.input_type(0).map(|t| t.dtype) else {
        return Ok(());
    };
    let query = rank_shape(ctx, 0, 3)?;
    let value = rank_shape(ctx, 2, 3)?;
    if let (Some(q), Some(v)) = (query, value) {
        let d_k = q[2]
            .checked_div(&c(q_heads))
            .unwrap_or_else(DimExpr::overflow);
        let d_v = v[2]
            .checked_div(&c(kv_heads))
            .unwrap_or_else(DimExpr::overflow);
        ctx.set_output(
            0,
            dtype,
            vec![q[0].clone(), q[1].clone(), d_v.mul(&c(q_heads))],
        );
        if ctx.num_outputs() >= 2 {
            let state_dtype = ctx.input_type(3).map_or(dtype, |state| state.dtype);
            ctx.set_output(1, state_dtype, vec![q[0].clone(), c(kv_heads), d_k, d_v]);
        }
    }
    Ok(())
}

fn linear_attention_v29(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::linear_attention::{Heads, gate_error};

    let invalid = |detail| ShapeInferError::Invalid {
        op: "LinearAttention".into(),
        detail,
    };
    let convolution =
        ctx.node.domain() == nxrt_ir::RUNTIME_DOMAIN && ctx.node.attr("qkv_convolution").is_some();
    let stream = ctx
        .node
        .attr("stream_mix_projection")
        .and_then(Attribute::as_ints);
    let attention_outputs = ctx
        .num_outputs()
        .saturating_sub(usize::from(stream.is_some()));
    if !(2..=if convolution { 4 } else { 3 }).contains(&attention_outputs)
        || ctx.node.outputs()[..2].iter().any(Option::is_none)
    {
        return Err(invalid(
            "output and present_state are required; only states is optional".into(),
        ));
    }
    let mode = ctx
        .node
        .attr("update_rule")
        .and_then(Attribute::as_str)
        .unwrap_or("gated_delta");
    if let Some(detail) = gate_error(mode, ctx.has_input(4), ctx.has_input(5)) {
        return Err(invalid(detail));
    }
    let heads = Heads::from_node(ctx.node, Some(29)).map_err(invalid)?;
    let (hq, hk, hs, ho) = (
        heads.query as i64,
        heads.key as i64,
        heads.state as i64,
        heads.output as i64,
    );
    let mut shapes = [
        rank_shape(ctx, 0, 3)?,
        rank_shape(ctx, 1, 3)?,
        rank_shape(ctx, 2, 3)?,
        rank_shape(ctx, 3, 4)?,
        rank_shape(ctx, 4, 3)?,
        rank_shape(ctx, 5, 3)?,
    ];
    if ctx.node.domain() == nxrt_ir::RUNTIME_DOMAIN
        && let Some(packed) = ctx.node.attr("convolution_qkv_widths")
    {
        let Some([q, k, v]) = packed.as_ints() else {
            return Err(invalid("convolution QKV requires three widths".into()));
        };
        if [q, k, v].iter().any(|&&width| width <= 0) {
            return Err(invalid("convolution QKV widths must be positive".into()));
        }
        let token_major = matches!(
            ctx.node
                .attr("qkv_convolution")
                .and_then(Attribute::as_ints),
            Some([_, _, _, 1])
        );
        let (channels, tokens) = if token_major { (2, 1) } else { (1, 2) };
        if let Some(raw) = shapes[0].take() {
            let source_width = q.checked_add(*k).and_then(|sum| sum.checked_add(*v));
            if ctx.node.attr("attention_input_projections").is_none()
                && raw[channels]
                    .as_const()
                    .is_some_and(|width| Some(width) != source_width)
            {
                return Err(invalid(
                    "convolution channels must equal the sum of QKV widths".into(),
                ));
            }
            for (slot, width) in [q, k, v].into_iter().enumerate() {
                shapes[slot] = Some(vec![
                    raw[0].clone(),
                    raw[tokens].clone(),
                    DimExpr::constant(*width),
                ]);
            }
        }
    }
    if convolution && let Some(projected) = ctx.node.attr("attention_input_projections") {
        let Some([_, _, gate_columns, _]) = projected.as_ints() else {
            return Err(invalid(
                "attention input projections require four metadata extents".into(),
            ));
        };
        if *gate_columns <= 0 || gate_columns % 2 != 0 {
            return Err(invalid(
                "beta and decay projections must have matching positive widths".into(),
            ));
        }
        if let Some(query) = shapes[0].as_ref() {
            let gate = vec![query[0].clone(), query[1].clone(), c(gate_columns / 2)];
            shapes[4] = Some(gate.clone());
            shapes[5] = Some(gate);
        }
    }
    if convolution {
        let history = rank_shape(ctx, 12, 3)?
            .ok_or_else(|| invalid("fused convolution requires history shape".into()))?;
        ctx.set_output(attention_outputs - 1, DataType::Float32, history);
    }
    let dim = |i: usize, axis: usize| shapes[i].as_ref().map(|s| s[axis].clone());
    let merge = |name, dims: [Option<DimExpr>; 3]| {
        let mut selected: Option<DimExpr> = None;
        for dim in dims.into_iter().flatten() {
            if let Some(actual) = dim.as_const() {
                if let Some(expected) = selected.as_ref().and_then(DimExpr::as_const)
                    && actual != expected
                {
                    return Err(invalid(format!(
                        "{name} must agree across inputs, got {expected} and {actual}"
                    )));
                }
                selected = Some(dim);
            } else if selected.is_none() {
                selected = Some(dim);
            }
        }
        Ok(selected)
    };
    let unpack = |i, name, heads| -> Result<Option<DimExpr>, ShapeInferError> {
        let Some(packed) = dim(i, 2) else {
            return Ok(None);
        };
        if packed.as_const().is_some_and(|d| d <= 0 || d % heads != 0) {
            return Err(invalid(format!(
                "{name} packed width {packed:?} must be positive and divisible by {heads} heads"
            )));
        }
        Ok(packed.checked_div(&c(heads)))
    };
    let batch = merge("batch", [dim(0, 0), dim(1, 0), dim(2, 0)])?;
    let batch = merge("batch", [batch, dim(3, 0), dim(4, 0)])?;
    let batch = merge("batch", [batch, dim(5, 0), None])?.unwrap_or_else(|| ctx.fresh_dim());
    let seq = merge("sequence length", [dim(0, 1), dim(1, 1), dim(2, 1)])?;
    let seq =
        merge("sequence length", [seq, dim(4, 1), dim(5, 1)])?.unwrap_or_else(|| ctx.fresh_dim());
    let dk = merge(
        "key head dimension",
        [unpack(0, "query", hq)?, unpack(1, "key", hk)?, dim(3, 2)],
    )?
    .unwrap_or_else(|| ctx.fresh_dim());
    let dv = merge(
        "value head dimension",
        [unpack(2, "value", hs)?, dim(3, 3), None],
    )?
    .unwrap_or_else(|| ctx.fresh_dim());
    if dk.as_const().is_some_and(|v| v <= 0) || dv.as_const().is_some_and(|v| v <= 0) {
        return Err(invalid(format!(
            "key and value head dimensions must be positive, got {dk:?} and {dv:?}"
        )));
    }
    if let Some(actual) = dim(3, 1).and_then(|d| d.as_const())
        && actual != hs
    {
        return Err(invalid(format!(
            "past_state has {actual} heads; expected {hs}"
        )));
    }
    if let Some(width) = dim(4, 2).and_then(|d| d.as_const())
        && (width <= 0
            || (width != hs
                && match dk.as_const() {
                    Some(dk) => hs.checked_mul(dk) != Some(width),
                    None => width % hs != 0,
                }))
    {
        return Err(invalid(format!(
            "decay last dimension {width} must be {hs} or {hs} times the key head dimension {dk:?}"
        )));
    }
    if let Some(width) = dim(5, 2).and_then(|d| d.as_const())
        && width != hs
        && width != 1
    {
        return Err(invalid(format!(
            "beta last dimension {width} must be 1 or {hs}"
        )));
    }
    if let Some(dtype) = ctx.input_dtype(0) {
        let output_width = if ctx.node.domain() == nxrt_ir::RUNTIME_DOMAIN
            && let Some(projection) = ctx.node.attr("readout_projection")
        {
            let Some([columns, depth]) = projection.as_ints() else {
                return Err(invalid(
                    "readout_projection requires [columns, depth]".into(),
                ));
            };
            if *columns <= 0 || *depth <= 0 {
                return Err(invalid(
                    "readout projection dimensions must be positive".into(),
                ));
            }
            c(*columns)
        } else if hs == ho {
            dim(2, 2).unwrap_or_else(|| dv.mul(&c(ho)))
        } else {
            dv.mul(&c(ho))
        };
        ctx.set_output(0, dtype, vec![batch.clone(), seq.clone(), output_width]);
    }
    if let Some(stream) = stream {
        let [_, width, ..] = stream else {
            return Err(invalid(
                "stream projection is missing its injection width".into(),
            ));
        };
        ctx.set_output(
            attention_outputs,
            DataType::Float32,
            vec![batch.clone(), seq.clone(), c(*width)],
        );
    }
    if let Some(dtype) = ctx.input_dtype(if ctx.has_input(3) { 3 } else { 0 }) {
        ctx.set_output(1, dtype, vec![batch.clone(), c(hs), dk.clone(), dv.clone()]);
        if (!convolution || attention_outputs == 4)
            && ctx.node.outputs().get(2).is_some_and(Option::is_some)
        {
            ctx.set_output(2, dtype, vec![batch, seq, c(hs), dk, dv]);
        }
    }
    Ok(())
}

/// `com.microsoft::RotaryEmbedding`: the rotation is shape-preserving, so the
/// output mirrors the `X` activation (input 0).
pub fn rotary_embedding(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    if let Some(input) = ctx.input_type(0).cloned() {
        ctx.set_output_type(0, input);
    }
    Ok(())
}

/// `com.microsoft::GatherBlockQuantized`: output preserves the scales dtype and
/// has shape `indices.shape ++ data.shape[1:]` (for `gather_axis == 0`), with
/// the last axis scaled by `8 / bits` when several elements are packed per byte.
pub fn gather_block_quantized(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let gather_axis = int_attr(ctx, "gather_axis", 0)?;
    let bits = int_attr(ctx, "bits", 4)?;
    if (gather_axis != 0
        && ctx
            .input_shape(0)
            .is_none_or(|shape| gather_axis != -(shape.len() as i64)))
        || bits <= 0
    {
        return Ok(());
    }
    // Only uint8-packed data stores several sub-byte elements per byte and needs
    // the last axis scaled by 8/bits. Native ONNX sub-byte tensors (Int4/Uint4)
    // already carry the full logical element count in their shape, so their last
    // dim must NOT be expanded (matches ORT's `components == 1` for int4 data).
    let data_packed = ctx
        .input_type(0)
        .map(|t| !t.dtype.is_sub_byte())
        .unwrap_or(true);
    let components = if data_packed { 8 / bits } else { 1 };
    if let (Some(dtype), Some(data_shape), Some(indices_shape)) = (
        ctx.input_type(2).map(|t| t.dtype),
        ctx.input_shape(0).map(<[_]>::to_vec),
        ctx.input_shape(1).map(<[_]>::to_vec),
    ) && data_shape.len() >= 2
    {
        let last = data_shape.len() - 1;
        let mut dims = indices_shape;
        for (axis, dim) in data_shape.iter().enumerate().skip(1) {
            if axis == last && components > 1 {
                dims.push(dim.mul(&c(components)));
            } else {
                dims.push(dim.clone());
            }
        }
        ctx.set_output(0, dtype, dims);
    }
    Ok(())
}

fn packed_ssm(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    use nxrt_ir::packed_ssm::{GATED_DELTA, GatedDelta, VarlenConv};
    let invalid = |detail| ShapeInferError::Invalid {
        op: ctx.node.op_type.clone(),
        detail,
    };
    let Some(dtype) = ctx.input_dtype(0) else {
        return Ok(());
    };
    if ctx.node.op_type == GATED_DELTA {
        let spec = GatedDelta::parse(ctx.node).map_err(&invalid)?;
        if let (Some([tokens, packed]), Some([batch, heads, value, key])) =
            (ctx.input_shape(0), ctx.input_shape(6))
        {
            let (tokens, packed, batch, heads, value, key) = (
                tokens.clone(),
                packed.clone(),
                batch.clone(),
                heads.clone(),
                value.clone(),
                key.clone(),
            );
            if spec.capacity > 0 {
                let width = match packed
                    .as_const()
                    .zip(heads.as_const())
                    .zip(value.as_const())
                    .zip(key.as_const())
                {
                    Some((((p, h), v), k)) => spec
                        .head_geometry(p as usize, h as usize, v as usize, k as usize)
                        .map(|(_, width)| c(width as i64))
                        .ok_or_else(|| {
                            invalid("packed QKV/state head dimensions disagree".into())
                        })?,
                    None => ctx.fresh_dim(),
                };
                ctx.set_output(2, DataType::Float32, vec![batch.clone(), width]);
            }
            ctx.set_output(0, dtype, vec![tokens, heads.clone(), value.clone()]);
            if spec.state_output {
                ctx.set_output(1, DataType::Float32, vec![batch, heads, value, key]);
            }
        }
    } else {
        let spec = VarlenConv::parse(ctx.node).map_err(invalid)?;
        if let (Some([tokens, channels]), Some([batch, _, history])) =
            (ctx.input_shape(0), ctx.input_shape(4))
        {
            let (tokens, channels, batch, history) = (
                tokens.clone(),
                channels.clone(),
                batch.clone(),
                history.clone(),
            );
            if spec.capacity > 0 {
                ctx.set_output(
                    2,
                    dtype,
                    vec![batch.clone(), c(spec.capacity as i64), channels.clone()],
                );
            }
            ctx.set_output(0, dtype, vec![tokens, channels.clone()]);
            ctx.set_output(1, dtype, vec![batch, channels, history]);
        }
    }
    Ok(())
}

/// Register custom runtime and ORT contrib operators.
pub(crate) fn attention_vjp(ctx: &mut InferenceContext) -> Result<(), ShapeInferError> {
    let config = nxrt_ir::attention_vjp::AttentionVjp::from_node(ctx.node).ok_or_else(|| {
        ShapeInferError::Invalid {
            op: "AttentionVJP".into(),
            detail: "invalid encoded local-function contract".into(),
        }
    })?;
    for (out, input) in config.outputs.into_iter().enumerate() {
        if let Some(shape) = ctx.input_shape(input) {
            ctx.set_output(out, DataType::Float32, shape.to_vec());
        }
    }
    Ok(())
}

pub fn register(reg: &mut InferenceRegistry) {
    reg.register("com.microsoft", "MoE", 1, moe);
    reg.register("com.microsoft", "QMoE", 1, moe);
    for operation in [
        nxrt_ir::packed_ssm::VARLEN_CONV,
        nxrt_ir::packed_ssm::GATED_DELTA,
    ] {
        reg.register("com.microsoft", operation, 1, packed_ssm);
    }
    reg.register(
        "com.microsoft",
        "CausalConvWithState",
        1,
        causal_conv_with_state,
    );
    reg.register("com.microsoft", "LinearAttention", 1, linear_attention);
    reg.register_through("", "LinearAttention", 27, 28, linear_attention_v27);
    reg.register("", "LinearAttention", 29, linear_attention_v29);
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        nxrt_ir::linear_attention::READOUT_OP,
        1,
        linear_attention_v29,
    );
    reg.register_through("", "CausalConvWithState", 27, 28, causal_conv_with_state);
    reg.register("", "CausalConvWithState", 29, causal_conv_with_state);
    reg.register(
        "com.microsoft",
        "GatherBlockQuantized",
        1,
        gather_block_quantized,
    );
    reg.register("com.microsoft", "RotaryEmbedding", 1, rotary_embedding);
    reg.register(
        "com.microsoft",
        "PackedMultiHeadAttention",
        1,
        packed_multi_head_attention,
    );
    reg.register("com.microsoft", "PagedAttention", 1, paged_attention);
    reg.register("com.microsoft", "MRotaryEmbedding", 1, rotary_embedding);
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        nxrt_ir::routed_moe::softmax_first::OP,
        1,
        softmax_first_moe,
    );
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        nxrt_ir::routed_moe::OP,
        1,
        quantized_routed_moe,
    );
    reg.register(nxrt_ir::RUNTIME_DOMAIN, "BlockQuantizedMoE", 1, packed_moe);
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        "SparseKvGather",
        1,
        sparse_kv_gather,
    );
    reg.register(nxrt_ir::RUNTIME_DOMAIN, "IndexShare", 1, index_share);
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        "KvCacheCapacityAppend",
        1,
        kv_cache_capacity_append,
    );
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        "VarlenAttention",
        1,
        varlen_attention,
    );
    reg.register(
        nxrt_ir::RUNTIME_DOMAIN,
        "CompressedSparseAttention",
        1,
        compressed_sparse_attention,
    );
    reg.register(
        "com.microsoft",
        "CompressedSparseAttention",
        1,
        compressed_sparse_attention,
    );
}
