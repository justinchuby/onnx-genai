//! Lowering for PyTorch `quantized_decomposed.*`, `aten.fake_quantize_*`, and `torchao.*`
//! quantization operators onto native ONNX opset 29 `QuantizeLinear` / `DequantizeLinear`
//! (including native `axis`, `block_size`, and `output_dtype` attributes).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};
use crate::schema::Argument;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // quantized_decomposed
        "quantized_decomposed.quantize_per_tensor.default"
            | "quantized_decomposed.quantize_per_tensor.tensor"
            | "quantized_decomposed.quantize_per_tensor.tensor2"
            | "quantized_decomposed.dequantize_per_tensor.default"
            | "quantized_decomposed.dequantize_per_tensor.tensor"
            | "quantized_decomposed.dequantize_per_tensor.tensor2"
            | "quantized_decomposed.quantize_per_channel.default"
            | "quantized_decomposed.quantize_per_channel.tensor"
            | "quantized_decomposed.quantize_per_channel.tensor2"
            | "quantized_decomposed.dequantize_per_channel.default"
            | "quantized_decomposed.dequantize_per_channel.tensor"
            | "quantized_decomposed.dequantize_per_channel.tensor2"
            | "quantized_decomposed.choose_qparams.tensor"
            | "quantized_decomposed.choose_qparams.default"
            | "quantized_decomposed.choose_qparams_symmetric.tensor"
            | "quantized_decomposed.choose_qparams_per_token.default"
            | "quantized_decomposed.choose_qparams_per_token_asymmetric.default"
            // ATen fake quantization
            | "aten.fake_quantize_per_tensor_affine.default"
            | "aten.fake_quantize_per_tensor_affine.tensor_qparams"
            | "aten.fake_quantize_per_channel_affine.default"
            // torchao affine & FP8 & weight-only ops
            | "torchao.quantize_affine.default"
            | "torchao.quantize_affine"
            | "torchao.dequantize_affine.default"
            | "torchao.dequantize_affine"
            | "torchao.choose_qparams_affine.default"
            | "torchao.choose_qparams_affine"
            | "torchao.quantize_affine_float8_non_decomposed.default"
            | "torchao.quantize_affine_float8_non_decomposed"
            | "torchao.dequantize_affine_float8_non_decomposed.default"
            | "torchao.dequantize_affine_float8_non_decomposed"
            | "torchao.int4_weight_only.default"
            | "torchao.int4_weight_only"
            | "aten._weight_int8pack_mm.default"
            | "aten._weight_int4pack_mm.default"
            | "aten._weight_int4pack_mm_for_cpu.default"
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
        "quantized_decomposed.quantize_per_tensor.default"
        | "quantized_decomposed.quantize_per_tensor.tensor"
        | "quantized_decomposed.quantize_per_tensor.tensor2" => lower_qdq_quantize_per_tensor(ctx),
        "quantized_decomposed.dequantize_per_tensor.default"
        | "quantized_decomposed.dequantize_per_tensor.tensor"
        | "quantized_decomposed.dequantize_per_tensor.tensor2" => {
            lower_qdq_dequantize_per_tensor(ctx)
        }
        "quantized_decomposed.quantize_per_channel.default"
        | "quantized_decomposed.quantize_per_channel.tensor"
        | "quantized_decomposed.quantize_per_channel.tensor2" => {
            lower_qdq_quantize_per_channel(ctx)
        }
        "quantized_decomposed.dequantize_per_channel.default"
        | "quantized_decomposed.dequantize_per_channel.tensor"
        | "quantized_decomposed.dequantize_per_channel.tensor2" => {
            lower_qdq_dequantize_per_channel(ctx)
        }
        "quantized_decomposed.choose_qparams.tensor"
        | "quantized_decomposed.choose_qparams.default" => lower_choose_qparams_tensor(ctx, false),
        "quantized_decomposed.choose_qparams_symmetric.tensor" => {
            lower_choose_qparams_tensor(ctx, true)
        }
        "quantized_decomposed.choose_qparams_per_token.default" => {
            lower_choose_qparams_per_token(ctx, false)
        }
        "quantized_decomposed.choose_qparams_per_token_asymmetric.default" => {
            lower_choose_qparams_per_token(ctx, true)
        }
        "aten.fake_quantize_per_tensor_affine.default"
        | "aten.fake_quantize_per_tensor_affine.tensor_qparams" => {
            lower_fake_quantize_per_tensor(ctx)
        }
        "aten.fake_quantize_per_channel_affine.default" => lower_fake_quantize_per_channel(ctx),
        "torchao.quantize_affine.default" | "torchao.quantize_affine" => {
            lower_torchao_quantize_affine(ctx)
        }
        "torchao.dequantize_affine.default" | "torchao.dequantize_affine" => {
            lower_torchao_dequantize_affine(ctx)
        }
        "torchao.choose_qparams_affine.default" | "torchao.choose_qparams_affine" => {
            lower_torchao_choose_qparams_affine(ctx)
        }
        "torchao.quantize_affine_float8_non_decomposed.default"
        | "torchao.quantize_affine_float8_non_decomposed" => lower_torchao_quantize_fp8(ctx),
        "torchao.dequantize_affine_float8_non_decomposed.default"
        | "torchao.dequantize_affine_float8_non_decomposed" => lower_torchao_dequantize_fp8(ctx),
        "torchao.int4_weight_only.default" | "torchao.int4_weight_only" => {
            lower_int4_weight_only(ctx)
        }
        "aten._weight_int4pack_mm.default" | "aten._weight_int4pack_mm_for_cpu.default" => Err(ctx
            .err(format!(
                "{target} uses an opaque hardware-specific tiled int4 weight packing layout that \
                 cannot be portably decoded as row-major nibbles; export using portable \
                 `torchao.int4_weight_only` or `torchao.dequantize_affine` instead"
            ))),
        "aten._weight_int8pack_mm.default" => lower_int8pack_mm(ctx),
        _ => unreachable!(),
    }
}

fn is_float8(dt: DataType) -> bool {
    matches!(
        dt,
        DataType::Float8E4M3FN
            | DataType::Float8E4M3FNUZ
            | DataType::Float8E5M2
            | DataType::Float8E5M2FNUZ
    )
}

fn full_quant_range(dt: DataType) -> Option<(i64, i64)> {
    Some(match dt {
        DataType::Int8 => (-128, 127),
        DataType::Uint8 => (0, 255),
        DataType::Int16 => (-32768, 32767),
        DataType::Uint16 => (0, 65535),
        DataType::Int32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        _ => return None,
    })
}

fn to_scalar(ctx: &mut LoweringCtx<'_, '_>, v: ValueId) -> ValueId {
    if ctx.builder.rank(v) == Some(0) {
        v
    } else {
        let empty = ctx.builder.const_i64_vec(&[]);
        let dt = ctx.builder.dtype(v);
        let out = ctx.builder.reshape(v, empty, false);
        ctx.builder.set_value_meta(out, dt, Vec::new());
        out
    }
}

fn clip_quantized(
    ctx: &mut LoweringCtx<'_, '_>,
    q: ValueId,
    qmin: i64,
    qmax: i64,
) -> Result<ValueId> {
    let dt = ctx.builder.dtype(q);
    let min_v = ctx.builder.const_int_scalar(qmin, dt)?;
    let max_v = ctx.builder.const_int_scalar(qmax, dt)?;
    Ok(ctx.builder.clip(q, Some(min_v), Some(max_v)))
}

fn arg_as_float_or_tensor(
    ctx: &mut LoweringCtx<'_, '_>,
    name: &str,
    pos: usize,
    target_dtype: DataType,
) -> Result<ValueId> {
    let arg = ctx
        .find_arg(name, pos)
        .ok_or_else(|| ctx.err(format!("missing required argument '{name}'")))?;
    match arg {
        Argument::AsFloat(f) => ctx.builder.const_scalar(f.0, target_dtype),
        Argument::AsInt(i) => ctx.builder.const_scalar(*i as f64, target_dtype),
        _ => {
            let t = ctx.arg_to_tensor(arg, name)?;
            Ok(ctx.builder.cast(t, target_dtype))
        }
    }
}

fn arg_as_int_or_tensor(
    ctx: &mut LoweringCtx<'_, '_>,
    name: &str,
    pos: usize,
    target_dtype: DataType,
) -> Result<ValueId> {
    let arg = ctx
        .find_arg(name, pos)
        .ok_or_else(|| ctx.err(format!("missing required argument '{name}'")))?;
    match arg {
        Argument::AsInt(i) => ctx.builder.const_int_scalar(*i, target_dtype),
        Argument::AsFloat(f) => ctx.builder.const_int_scalar(f.0 as i64, target_dtype),
        _ => {
            let t = ctx.arg_to_tensor(arg, name)?;
            Ok(ctx.builder.cast(t, target_dtype))
        }
    }
}

enum QuantBound {
    Static(i64),
    Dynamic(ValueId),
}

fn quant_bound_arg(
    ctx: &mut LoweringCtx<'_, '_>,
    name: &str,
    pos: usize,
    default: i64,
) -> Result<QuantBound> {
    let Some(arg) = ctx.find_arg(name, pos) else {
        return Ok(QuantBound::Static(default));
    };
    match arg {
        Argument::AsNone(_) => Ok(QuantBound::Static(default)),
        Argument::AsInt(v) => Ok(QuantBound::Static(*v)),
        _ => {
            let t = ctx.arg_to_tensor(arg, name)?;
            Ok(QuantBound::Dynamic(to_scalar(ctx, t)))
        }
    }
}

fn materialize_bound(
    ctx: &mut LoweringCtx<'_, '_>,
    bound: &QuantBound,
    target_dtype: DataType,
) -> Result<ValueId> {
    match *bound {
        QuantBound::Static(v) => {
            if target_dtype.is_float() {
                ctx.builder.const_scalar(v as f64, target_dtype)
            } else {
                ctx.builder.const_int_scalar(v, target_dtype)
            }
        }
        QuantBound::Dynamic(v) => Ok(ctx.builder.cast(v, target_dtype)),
    }
}

fn lower_qdq_quantize_per_tensor(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("input", 0)?;
    let qmin = quant_bound_arg(ctx, "quant_min", 3, -128)?;
    let qmax = quant_bound_arg(ctx, "quant_max", 4, 127)?;
    let q_dtype = ctx
        .opt_dtype_arg("dtype", 5)?
        .ok_or_else(|| ctx.err("quantize_per_tensor missing target 'dtype'"))?;

    // Compute in Float32 for FP16/BF16 inputs to match PyTorch's rounding precision.
    let compute_dt = match ctx.builder.dtype(x) {
        DataType::Float16 | DataType::BFloat16 => DataType::Float32,
        other => other,
    };
    if ctx.builder.dtype(x) != compute_dt {
        x = ctx.builder.cast(x, compute_dt);
    }

    let scale_raw = arg_as_float_or_tensor(ctx, "scale", 1, compute_dt)?;
    let scale = to_scalar(ctx, scale_raw);
    let zp_raw = arg_as_int_or_tensor(ctx, "zero_point", 2, q_dtype)?;
    let zp = to_scalar(ctx, zp_raw);

    if q_dtype == DataType::Int32 {
        // ONNX QuantizeLinear does not emit Int32; lower via round(x / scale) + zp + clip.
        let scaled = ctx.builder.div(x, scale);
        let rounded = ctx.builder.round(scaled);
        let zp_f = ctx.builder.cast(zp, compute_dt);
        let shifted = ctx.builder.add(rounded, zp_f);
        let min_f = materialize_bound(ctx, &qmin, compute_dt)?;
        let max_f = materialize_bound(ctx, &qmax, compute_dt)?;
        let clamped = ctx.builder.clip(shifted, Some(min_f), Some(max_f));
        return Ok(vec![ctx.builder.cast(clamped, DataType::Int32)]);
    }

    let mut q = ctx
        .builder
        .quantize_linear(x, scale, Some(zp), q_dtype, None, None, None);
    let needs_clip = match (&qmin, &qmax) {
        (QuantBound::Static(lo), QuantBound::Static(hi)) => {
            !is_float8(q_dtype) && full_quant_range(q_dtype) != Some((*lo, *hi))
        }
        _ => !is_float8(q_dtype),
    };
    if needs_clip {
        let min_q = materialize_bound(ctx, &qmin, q_dtype)?;
        let max_q = materialize_bound(ctx, &qmax, q_dtype)?;
        q = ctx.builder.clip(q, Some(min_q), Some(max_q));
    }
    Ok(vec![q])
}

fn lower_qdq_dequantize_per_tensor(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("input", 0)?;
    let q_dtype = ctx
        .opt_dtype_arg("dtype", 5)?
        .unwrap_or_else(|| ctx.builder.dtype(x));
    let out_dtype = ctx
        .opt_dtype_arg("out_dtype", 6)?
        .unwrap_or(DataType::Float32);

    // Always reshape scalar-or-[1] tensor scale/zero_point to 0-D scalar `[]` so
    // ONNX DequantizeLinear uses per-tensor semantics regardless of input rank.
    let scale_dt = match out_dtype {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => out_dtype,
        _ => DataType::Float32,
    };
    let scale_raw = arg_as_float_or_tensor(ctx, "scale", 1, scale_dt)?;
    let scale = to_scalar(ctx, scale_raw);
    let zp_raw = arg_as_int_or_tensor(ctx, "zero_point", 2, q_dtype)?;
    let zp = to_scalar(ctx, zp_raw);

    let x_cast = ctx.builder.cast(x, q_dtype);
    let deq = ctx.builder.dequantize_linear(
        x_cast,
        scale,
        Some(zp),
        scale_dt,
        None,
        None,
        Some(scale_dt),
    );
    Ok(vec![ctx.builder.cast(deq, out_dtype)])
}

fn lower_qdq_quantize_per_channel(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("input", 0)?;
    let scales = ctx.tensor_arg("scales", 1)?;
    let zero_points = ctx.tensor_arg("zero_points", 2)?;
    let axis = ctx.int_arg("axis", 3, None)?;
    let qmin = ctx.int_arg("quant_min", 4, Some(-128))?;
    let qmax = ctx.int_arg("quant_max", 5, Some(127))?;
    let q_dtype = ctx
        .opt_dtype_arg("dtype", 6)?
        .ok_or_else(|| ctx.err("quantize_per_channel missing target 'dtype'"))?;

    if q_dtype == DataType::Int32 {
        let rank = ctx.builder.rank(x).ok_or_else(|| {
            ctx.err("int32 quantize_per_channel requires known input rank to broadcast scales")
        })?;
        let norm_axis = ctx.normalize_axis(axis, rank)? as usize;
        let compute_dt = if ctx.builder.dtype(scales) == DataType::Float64 {
            DataType::Float64
        } else {
            DataType::Float32
        };
        let x_f = ctx.builder.cast(x, compute_dt);
        let unsq_axes: Vec<i64> = (0..rank)
            .filter(|&i| i != norm_axis)
            .map(|i| i as i64)
            .collect();
        let sc_f = ctx.builder.cast(scales, compute_dt);
        let zp_f = ctx.builder.cast(zero_points, compute_dt);
        let sc_b = if unsq_axes.is_empty() {
            sc_f
        } else {
            ctx.builder.unsqueeze(sc_f, &unsq_axes)
        };
        let zp_b = if unsq_axes.is_empty() {
            zp_f
        } else {
            ctx.builder.unsqueeze(zp_f, &unsq_axes)
        };
        let scaled = ctx.builder.div(x_f, sc_b);
        let rounded = ctx.builder.round(scaled);
        let shifted = ctx.builder.add(rounded, zp_b);
        let min_f = ctx.builder.const_scalar(qmin as f64, compute_dt)?;
        let max_f = ctx.builder.const_scalar(qmax as f64, compute_dt)?;
        let clamped = ctx.builder.clip(shifted, Some(min_f), Some(max_f));
        return Ok(vec![ctx.builder.cast(clamped, DataType::Int32)]);
    }

    let x_dt = ctx.builder.dtype(x);
    let sc_dt = ctx.builder.dtype(scales);
    // Preserve FP32 scale precision when quantizing FP16/BF16 inputs with FP32/FP64 scales
    // instead of narrowing FP32 scales down to FP16/BF16.
    let compute_dt = match (x_dt, sc_dt) {
        (DataType::Float16 | DataType::BFloat16, DataType::Float32 | DataType::Float64) => {
            DataType::Float32
        }
        _ => x_dt,
    };
    let x_ready = ctx.builder.cast(x, compute_dt);
    let scales_cast = ctx.builder.cast(scales, compute_dt);
    let zp_cast = ctx.builder.cast(zero_points, q_dtype);
    let mut q = ctx.builder.quantize_linear(
        x_ready,
        scales_cast,
        Some(zp_cast),
        q_dtype,
        Some(axis),
        None,
        None,
    );
    if !is_float8(q_dtype) && full_quant_range(q_dtype) != Some((qmin, qmax)) {
        q = clip_quantized(ctx, q, qmin, qmax)?;
    }
    Ok(vec![q])
}

fn lower_qdq_dequantize_per_channel(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("input", 0)?;
    let scales = ctx.tensor_arg("scales", 1)?;
    let zero_points = ctx.opt_tensor_arg("zero_points", 2)?;
    let axis = ctx.int_arg("axis", 3, None)?;
    let q_dtype = ctx
        .opt_dtype_arg("dtype", 6)?
        .unwrap_or_else(|| ctx.builder.dtype(x));
    let out_dtype = ctx
        .opt_dtype_arg("out_dtype", 7)?
        .unwrap_or(DataType::Float32);

    let scale_dt = match out_dtype {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => out_dtype,
        _ => DataType::Float32,
    };
    let x_cast = ctx.builder.cast(x, q_dtype);
    let scales_cast = ctx.builder.cast(scales, scale_dt);
    let zp_cast = zero_points.map(|zp| ctx.builder.cast(zp, q_dtype));

    let deq = ctx.builder.dequantize_linear(
        x_cast,
        scales_cast,
        zp_cast,
        scale_dt,
        Some(axis),
        None,
        Some(scale_dt),
    );
    Ok(vec![ctx.builder.cast(deq, out_dtype)])
}

/// Lower `quantized_decomposed.choose_qparams(.tensor/.default)` and `choose_qparams_symmetric.tensor`.
/// Matches PyTorch 2.15 `determine_qparams`: computes intermediates in `Float32` with
/// `qmin - round(min_val / scale)` before returning `(scale: Float64[1], zero_point: Int64[1])`.
fn lower_choose_qparams_tensor(
    ctx: &mut LoweringCtx<'_, '_>,
    symmetric: bool,
) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("input", 0)?;
    let qmin = ctx.int_arg("quant_min", 1, Some(-128))?;
    let qmax = ctx.int_arg("quant_max", 2, Some(127))?;
    let eps = ctx.float_arg("eps", 3, Some(f64::from(f32::EPSILON)))?;
    let _dtype = ctx.opt_dtype_arg("dtype", 4)?;

    let compute_dt = match ctx.builder.dtype(x) {
        DataType::Float64 => DataType::Float64,
        _ => DataType::Float32,
    };
    let x_f = ctx.builder.cast(x, compute_dt);
    let zero = ctx.builder.const_scalar(0.0, compute_dt)?;
    let eps_v = ctx.builder.const_scalar(eps, compute_dt)?;
    let raw_min = ctx.builder.reduce("ReduceMin", x_f, None, false, false);
    let raw_max = ctx.builder.reduce("ReduceMax", x_f, None, false, false);
    let min_val = ctx.builder.min2(raw_min, zero);
    let max_val = ctx.builder.max2(raw_max, zero);

    let (scale_f, zp_s) = if symmetric {
        let abs_min = ctx.builder.abs(min_val);
        let abs_max = ctx.builder.abs(max_val);
        let max_abs = ctx.builder.max2(abs_min, abs_max);
        let half_range = ctx
            .builder
            .const_scalar(((qmax - qmin) as f64) / 2.0, compute_dt)?;
        let raw_scale = ctx.builder.div(max_abs, half_range);
        let scale = ctx.builder.max2(raw_scale, eps_v);
        let zp_const = if qmin < 0 { 0 } else { (qmin + qmax + 1) / 2 };
        let zp = ctx.builder.const_i64(zp_const);
        (scale, zp)
    } else {
        let qrange = ctx.builder.const_scalar((qmax - qmin) as f64, compute_dt)?;
        let diff = ctx.builder.sub(max_val, min_val);
        let raw_scale = ctx.builder.div(diff, qrange);
        let scale = ctx.builder.max2(raw_scale, eps_v);
        // Exact PyTorch `determine_qparams` rounding order: `clamp(qmin - round(min_val / scale), qmin, qmax)`.
        let min_scaled = ctx.builder.div(min_val, scale);
        let rounded_min = ctx.builder.round(min_scaled);
        let rounded_i64 = ctx.builder.cast(rounded_min, DataType::Int64);
        let qmin_i = ctx.builder.const_i64(qmin);
        let qmax_i = ctx.builder.const_i64(qmax);
        let zp_raw = ctx.builder.sub(qmin_i, rounded_i64);
        let zp = ctx.builder.clip(zp_raw, Some(qmin_i), Some(qmax_i));
        (scale, zp)
    };
    let scale_f64 = ctx.builder.cast(scale_f, DataType::Float64);
    let scale = ctx.builder.unsqueeze(scale_f64, &[0]);
    let zp = ctx.builder.unsqueeze(zp_s, &[0]);
    Ok(vec![scale, zp])
}

/// Lower `choose_qparams_per_token(.default)` / `choose_qparams_per_token_asymmetric.default`
/// matching PyTorch 2.15 `torch/ao/quantization/fx/_decomposed.py`.
fn lower_choose_qparams_per_token(
    ctx: &mut LoweringCtx<'_, '_>,
    asymmetric: bool,
) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("input", 0)?;
    let _dtype = ctx.opt_dtype_arg("dtype", 1)?;
    let last_axis = ctx.builder.const_i64_vec(&[-1]);

    if asymmetric {
        // Exact XNNPACK per-token asymmetric formula -> (Float64, Int64).
        let x_f = ctx.builder.cast(x, DataType::Float32);
        let zero = ctx.builder.const_f32(0.0);
        let eps = ctx.builder.const_f32(f32::EPSILON);
        let raw_min = ctx
            .builder
            .reduce("ReduceMin", x_f, Some(last_axis), true, false);
        let raw_max = ctx
            .builder
            .reduce("ReduceMax", x_f, Some(last_axis), true, false);
        let min_v = ctx.builder.min2(raw_min, zero);
        let max_v = ctx.builder.max2(raw_max, zero);
        let range = ctx.builder.const_f32(255.0);
        let diff = ctx.builder.sub(max_v, min_v);
        let raw_scale = ctx.builder.div(diff, range);
        let scale_f = ctx.builder.max2(raw_scale, eps);

        let qmin_f = ctx.builder.const_f32(-128.0);
        let qmax_f = ctx.builder.const_f32(127.0);
        let descaled_min = ctx.builder.div(min_v, scale_f);
        let descaled_max = ctx.builder.div(max_v, scale_f);
        let err_min = ctx.builder.add(qmin_f, descaled_min);
        let err_max = ctx.builder.add(qmax_f, descaled_max);
        let err_sum = ctx.builder.add(err_min, err_max);
        let pick_min = ctx.builder.greater(err_sum, zero);
        let zp_from_min = ctx.builder.sub(qmin_f, descaled_min);
        let zp_from_max = ctx.builder.sub(qmax_f, descaled_max);
        let zp_sel = ctx.builder.where_op(pick_min, zp_from_min, zp_from_max);
        let zp_c = ctx.builder.clip(zp_sel, Some(qmin_f), Some(qmax_f));
        let zp_r = ctx.builder.round(zp_c);
        let scale_out = ctx.builder.cast(scale_f, DataType::Float64);
        let zp_out = ctx.builder.cast(zp_r, DataType::Int64);
        Ok(vec![scale_out, zp_out])
    } else {
        // PyTorch `choose_qparams_per_token`:
        // `scales = input.abs().amax(dim=-1, keepdim=True)` (widened from fp16 to fp32)
        // `scales = scales.clamp(min=1e-5).div(127.0)`
        // `zero_points = torch.zeros_like(scales)` (floating zero_points, all-zero -> 1e-5/127.0).
        let scale_dt = match ctx.builder.dtype(x) {
            DataType::Float16 => DataType::Float32,
            other => other,
        };
        let x_ready = ctx.builder.cast(x, scale_dt);
        let abs_x = ctx.builder.abs(x_ready);
        let max_abs = ctx
            .builder
            .reduce("ReduceMax", abs_x, Some(last_axis), true, false);
        let min_clamp = ctx.builder.const_scalar(1e-5, scale_dt)?;
        let clamped = ctx.builder.max2(max_abs, min_clamp);
        let denom = ctx.builder.const_scalar(127.0, scale_dt)?;
        let scales = ctx.builder.div(clamped, denom);
        let sh = ctx.builder.shape(scales, None, None);
        let zp = ctx.builder.constant_of_shape(sh, 0.0, scale_dt)?;
        Ok(vec![scales, zp])
    }
}

fn lower_fake_quantize_per_tensor(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let qmin = ctx.int_arg("quant_min", 3, Some(0))?;
    let qmax = ctx.int_arg("quant_max", 4, Some(255))?;
    let q_dtype = if qmin >= 0 && qmax <= 255 {
        DataType::Uint8
    } else if qmin >= -128 && qmax <= 127 {
        DataType::Int8
    } else if qmin >= 0 && qmax <= 65535 {
        DataType::Uint16
    } else {
        DataType::Int16
    };
    let orig_dt = ctx.builder.dtype(x);
    let x_f = ctx.builder.cast(x, DataType::Float32);
    let scale_raw = arg_as_float_or_tensor(ctx, "scale", 1, DataType::Float32)?;
    let scale = to_scalar(ctx, scale_raw);
    let zp_raw = arg_as_int_or_tensor(ctx, "zero_point", 2, q_dtype)?;
    let zp = to_scalar(ctx, zp_raw);

    let mut q = ctx
        .builder
        .quantize_linear(x_f, scale, Some(zp), q_dtype, None, None, None);
    if full_quant_range(q_dtype) != Some((qmin, qmax)) {
        q = clip_quantized(ctx, q, qmin, qmax)?;
    }
    let deq_dt = match orig_dt {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => orig_dt,
        _ => DataType::Float32,
    };
    let deq = ctx
        .builder
        .dequantize_linear(q, scale, Some(zp), deq_dt, None, None, Some(deq_dt));
    Ok(vec![ctx.builder.cast(deq, orig_dt)])
}

fn lower_fake_quantize_per_channel(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let scale = ctx.tensor_arg("scale", 1)?;
    let zero_point = ctx.tensor_arg("zero_point", 2)?;
    let axis = ctx.int_arg("axis", 3, None)?;
    let qmin = ctx.int_arg("quant_min", 4, Some(0))?;
    let qmax = ctx.int_arg("quant_max", 5, Some(255))?;
    let q_dtype = if qmin >= 0 && qmax <= 255 {
        DataType::Uint8
    } else if qmin >= -128 && qmax <= 127 {
        DataType::Int8
    } else if qmin >= 0 && qmax <= 65535 {
        DataType::Uint16
    } else {
        DataType::Int16
    };
    let orig_dt = ctx.builder.dtype(x);
    let x_f = ctx.builder.cast(x, DataType::Float32);
    let scale_f = ctx.builder.cast(scale, DataType::Float32);
    let zp_q = ctx.builder.cast(zero_point, q_dtype);

    let mut q =
        ctx.builder
            .quantize_linear(x_f, scale_f, Some(zp_q), q_dtype, Some(axis), None, None);
    if full_quant_range(q_dtype) != Some((qmin, qmax)) {
        q = clip_quantized(ctx, q, qmin, qmax)?;
    }
    let deq_dt = match orig_dt {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => orig_dt,
        _ => DataType::Float32,
    };
    let deq = ctx.builder.dequantize_linear(
        q,
        scale_f,
        Some(zp_q),
        deq_dt,
        Some(axis),
        None,
        Some(deq_dt),
    );
    Ok(vec![ctx.builder.cast(deq, orig_dt)])
}

/// Classify a `torchao` `block_size` vector against static `input_shape` into the most native
/// opset 29 `QuantizeLinear` / `DequantizeLinear` form.
enum BlockLayout {
    PerTensor,
    PerChannel {
        axis: i64,
    },
    NativeBlockwise {
        axis: i64,
        block_size: i64,
        param_shape: Vec<i64>,
    },
    GeneralNd {
        dims: Vec<i64>,
        blocks: Vec<i64>,
    },
}

fn classify_block_layout(
    ctx: &LoweringCtx<'_, '_>,
    input: ValueId,
    block_size: &[i64],
) -> Result<BlockLayout> {
    let Some(shape) = ctx.builder.known_shape(input) else {
        // Without static shape, if exactly one entry > 1 and others == 1, use native blockwise directly.
        let non_one: Vec<(usize, i64)> = block_size
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, b)| b != 1)
            .collect();
        if non_one.len() == 1 {
            let (ax, bs) = non_one[0];
            return Ok(BlockLayout::NativeBlockwise {
                axis: ax as i64,
                block_size: bs,
                param_shape: Vec::new(),
            });
        }
        return Err(ctx.err(
            "torchao block quantization requires either static input shape or single-axis block_size",
        ));
    };
    if shape.len() != block_size.len() {
        return Err(ctx.err(format!(
            "torchao block_size {block_size:?} length {} does not match input rank {}",
            block_size.len(),
            shape.len()
        )));
    }
    let static_dims: Option<Vec<i64>> = shape
        .iter()
        .map(|d| d.as_static().map(|n| n as i64))
        .collect();
    let Some(dims) = static_dims else {
        let non_one: Vec<(usize, i64)> = block_size
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, b)| b != 1)
            .collect();
        if non_one.len() == 1 {
            let (ax, bs) = non_one[0];
            return Ok(BlockLayout::NativeBlockwise {
                axis: ax as i64,
                block_size: bs,
                param_shape: Vec::new(),
            });
        }
        return Err(
            ctx.err("torchao multi-axis block quantization requires static input dimensions")
        );
    };

    for (&d, &b) in dims.iter().zip(block_size.iter()) {
        if b <= 0 || (d > 0 && d % b != 0) {
            return Err(ctx.err(format!(
                "torchao block_size {block_size:?} must positively divide input shape {dims:?}"
            )));
        }
    }

    // 1. Per-tensor: every axis blocks the whole dimension (d == b).
    if dims.iter().zip(block_size.iter()).all(|(&d, &b)| d == b) {
        return Ok(BlockLayout::PerTensor);
    }

    // 2. Per-channel: exactly one axis has block_size == 1 and all other axes have block_size == dim.
    let mut unit_axes = Vec::new();
    let mut all_other_full = true;
    for (i, (&d, &b)) in dims.iter().zip(block_size.iter()).enumerate() {
        if b == 1 && d > 1 {
            unit_axes.push(i);
        } else if b != d {
            all_other_full = false;
        }
    }
    if unit_axes.len() == 1 && all_other_full {
        return Ok(BlockLayout::PerChannel {
            axis: unit_axes[0] as i64,
        });
    }

    // 3. Native opset 29 blockwise: exactly one axis has block_size > 1 and all others have block_size == 1.
    let non_one: Vec<(usize, i64)> = block_size
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, b)| b > 1)
        .collect();
    if non_one.len() == 1 {
        let (ax, bs) = non_one[0];
        let param_shape: Vec<i64> = dims
            .iter()
            .zip(block_size.iter())
            .map(|(&d, &b)| d / b)
            .collect();
        return Ok(BlockLayout::NativeBlockwise {
            axis: ax as i64,
            block_size: bs,
            param_shape,
        });
    }

    Ok(BlockLayout::GeneralNd {
        dims,
        blocks: block_size.to_vec(),
    })
}

fn expand_nd_param(
    ctx: &mut LoweringCtx<'_, '_>,
    param: ValueId,
    dims: &[i64],
    blocks: &[i64],
) -> ValueId {
    let mut param_shape = Vec::with_capacity(dims.len() * 2);
    let mut expanded_shape = Vec::with_capacity(dims.len() * 2);
    for (&d, &b) in dims.iter().zip(blocks.iter()) {
        param_shape.push(d / b);
        param_shape.push(1);
        expanded_shape.push(d / b);
        expanded_shape.push(b);
    }
    let p_sh = ctx.builder.const_i64_vec(&param_shape);
    let e_sh = ctx.builder.const_i64_vec(&expanded_shape);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let reshaped = ctx.builder.reshape(param, p_sh, false);
    let expanded = ctx.builder.expand(reshaped, e_sh);
    ctx.builder.reshape(expanded, neg1, false)
}

fn reshape_if_needed(ctx: &mut LoweringCtx<'_, '_>, val: ValueId, target_shape: &[i64]) -> ValueId {
    if target_shape.is_empty() {
        return val;
    }
    let already_matches = ctx.builder.known_shape(val).is_some_and(|sh| {
        sh.len() == target_shape.len()
            && sh
                .iter()
                .zip(target_shape.iter())
                .all(|(d, &t)| d.as_static().is_some_and(|n| n as i64 == t))
    });
    if already_matches {
        return val;
    }
    let ps = ctx.builder.const_i64_vec(target_shape);
    ctx.builder.reshape(val, ps, false)
}

/// Materialize a zero-valued `zero_point` tensor of `q_dtype` matching `scale_like`'s shape
/// when `zero_point` is `None` (required by ONNX `QuantizeLinear` & CPU EP so non-uint8 dtypes
/// like `Int8`/`Int16` do not default to `Uint8`).
fn zero_point_matching_scale(
    ctx: &mut LoweringCtx<'_, '_>,
    scale_like: ValueId,
    q_dtype: DataType,
) -> Result<ValueId> {
    if ctx.builder.rank(scale_like) == Some(0) {
        return ctx.builder.const_int_scalar(0, q_dtype);
    }
    if let Some(sh) = ctx.builder.known_shape(scale_like)
        && let Some(dims) = sh
            .iter()
            .map(|d| d.as_static().map(|n| n as i64))
            .collect::<Option<Vec<_>>>()
    {
        let sh_t = ctx.builder.const_i64_vec(&dims);
        return ctx.builder.constant_of_shape_int(sh_t, 0, q_dtype);
    }
    let sh_t = ctx.builder.shape(scale_like, None, None);
    ctx.builder.constant_of_shape_int(sh_t, 0, q_dtype)
}

fn lower_torchao_quantize_affine(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let block_size = ctx
        .opt_ints_arg("block_size", 1)?
        .ok_or_else(|| ctx.err("torchao.quantize_affine requires 'block_size'"))?;
    let scale = ctx.tensor_arg("scale", 2)?;
    let zero_point = ctx.opt_tensor_arg("zero_point", 3)?;
    let out_dtype = ctx
        .opt_dtype_arg("output_dtype", 4)?
        .ok_or_else(|| ctx.err("torchao.quantize_affine requires 'output_dtype'"))?;
    let full_range = full_quant_range(out_dtype).unwrap_or((-128, 127));
    let qmin = ctx.opt_int_arg("quant_min", 5)?.unwrap_or(full_range.0);
    let qmax = ctx.opt_int_arg("quant_max", 6)?.unwrap_or(full_range.1);

    let x_dt = ctx.builder.dtype(input);
    let compute_dt = match x_dt {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => x_dt,
        _ => DataType::Float32,
    };
    let x = ctx.builder.cast(input, compute_dt);
    let sc = ctx.builder.cast(scale, compute_dt);
    let zp = zero_point.map(|z| ctx.builder.cast(z, out_dtype));

    let layout = classify_block_layout(ctx, x, &block_size)?;
    let mut q = match layout {
        BlockLayout::PerTensor => {
            let sc_s = to_scalar(ctx, sc);
            let zp_s = match zp {
                Some(z) => to_scalar(ctx, z),
                None => ctx.builder.const_int_scalar(0, out_dtype)?,
            };
            ctx.builder
                .quantize_linear(x, sc_s, Some(zp_s), out_dtype, None, None, None)
        }
        BlockLayout::PerChannel { axis } => {
            let sc_1d = if ctx.builder.rank(sc) == Some(1) {
                sc
            } else {
                let neg1 = ctx.builder.const_i64_vec(&[-1]);
                ctx.builder.reshape(sc, neg1, false)
            };
            let zp_1d = match zp {
                Some(z) => {
                    if ctx.builder.rank(z) == Some(1) {
                        z
                    } else {
                        let neg1 = ctx.builder.const_i64_vec(&[-1]);
                        ctx.builder.reshape(z, neg1, false)
                    }
                }
                None => zero_point_matching_scale(ctx, sc_1d, out_dtype)?,
            };
            ctx.builder
                .quantize_linear(x, sc_1d, Some(zp_1d), out_dtype, Some(axis), None, None)
        }
        BlockLayout::NativeBlockwise {
            axis,
            block_size: bs,
            param_shape,
        } => {
            let sc_blk = reshape_if_needed(ctx, sc, &param_shape);
            let zp_blk = match zp {
                Some(z) => reshape_if_needed(ctx, z, &param_shape),
                None => zero_point_matching_scale(ctx, sc_blk, out_dtype)?,
            };
            ctx.builder.quantize_linear(
                x,
                sc_blk,
                Some(zp_blk),
                out_dtype,
                Some(axis),
                Some(bs),
                None,
            )
        }
        BlockLayout::GeneralNd { dims, blocks } => {
            let sc_flat = expand_nd_param(ctx, sc, &dims, &blocks);
            let zp_flat = match zp {
                Some(z) => expand_nd_param(ctx, z, &dims, &blocks),
                None => zero_point_matching_scale(ctx, sc_flat, out_dtype)?,
            };
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            let x_flat = ctx.builder.reshape(x, neg1, false);
            let q_flat = ctx.builder.quantize_linear(
                x_flat,
                sc_flat,
                Some(zp_flat),
                out_dtype,
                Some(0),
                None,
                None,
            );
            let orig_sh = ctx.builder.shape(x, None, None);
            ctx.builder.reshape(q_flat, orig_sh, true)
        }
    };

    if full_quant_range(out_dtype) != Some((qmin, qmax)) {
        q = clip_quantized(ctx, q, qmin, qmax)?;
    }
    Ok(vec![q])
}

fn lower_torchao_dequantize_affine(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let block_size = ctx
        .opt_ints_arg("block_size", 1)?
        .ok_or_else(|| ctx.err("torchao.dequantize_affine requires 'block_size'"))?;
    let scale = ctx.tensor_arg("scale", 2)?;
    let zero_point = ctx.opt_tensor_arg("zero_point", 3)?;
    let in_dtype = ctx
        .opt_dtype_arg("input_dtype", 4)?
        .unwrap_or_else(|| ctx.builder.dtype(input));
    let out_dtype = ctx
        .opt_dtype_arg("output_dtype", 7)?
        .unwrap_or(DataType::Float32);

    let scale_dt = match out_dtype {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => out_dtype,
        _ => DataType::Float32,
    };
    let x = ctx.builder.cast(input, in_dtype);
    let sc = ctx.builder.cast(scale, scale_dt);
    let zp = zero_point.map(|z| ctx.builder.cast(z, in_dtype));

    let layout = classify_block_layout(ctx, x, &block_size)?;
    let deq = match layout {
        BlockLayout::PerTensor => {
            let sc_s = to_scalar(ctx, sc);
            let zp_s = zp.map(|z| to_scalar(ctx, z));
            ctx.builder
                .dequantize_linear(x, sc_s, zp_s, scale_dt, None, None, Some(scale_dt))
        }
        BlockLayout::PerChannel { axis } => {
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            let sc_1d = ctx.builder.reshape(sc, neg1, false);
            let zp_1d = zp.map(|z| ctx.builder.reshape(z, neg1, false));
            ctx.builder.dequantize_linear(
                x,
                sc_1d,
                zp_1d,
                scale_dt,
                Some(axis),
                None,
                Some(scale_dt),
            )
        }
        BlockLayout::NativeBlockwise {
            axis,
            block_size: bs,
            param_shape,
        } => {
            let sc_blk = reshape_if_needed(ctx, sc, &param_shape);
            let zp_blk = zp.map(|z| reshape_if_needed(ctx, z, &param_shape));
            ctx.builder.dequantize_linear(
                x,
                sc_blk,
                zp_blk,
                scale_dt,
                Some(axis),
                Some(bs),
                Some(scale_dt),
            )
        }
        BlockLayout::GeneralNd { dims, blocks } => {
            let sc_flat = expand_nd_param(ctx, sc, &dims, &blocks);
            let zp_flat = zp.map(|z| expand_nd_param(ctx, z, &dims, &blocks));
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            let x_flat = ctx.builder.reshape(x, neg1, false);
            let d_flat = ctx.builder.dequantize_linear(
                x_flat,
                sc_flat,
                zp_flat,
                scale_dt,
                Some(0),
                None,
                Some(scale_dt),
            );
            let orig_sh = ctx.builder.shape(x, None, None);
            ctx.builder.reshape(d_flat, orig_sh, true)
        }
    };
    Ok(vec![ctx.builder.cast(deq, out_dtype)])
}

/// Lower `torchao.choose_qparams_affine(input, mapping_type, block_size, target_dtype, quant_min, quant_max, eps, scale_dtype, zero_point_dtype)`.
fn lower_torchao_choose_qparams_affine(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let mapping_type = ctx.opt_str_arg("mapping_type", 1)?.unwrap_or("ASYMMETRIC");
    let block_size = ctx
        .opt_ints_arg("block_size", 2)?
        .ok_or_else(|| ctx.err("torchao.choose_qparams_affine requires 'block_size'"))?;
    let target_dtype = ctx
        .opt_dtype_arg("target_dtype", 3)?
        .unwrap_or(DataType::Int8);
    let full = full_quant_range(target_dtype).unwrap_or((-128, 127));
    let qmin = ctx.opt_int_arg("quant_min", 4)?.unwrap_or(full.0);
    let qmax = ctx.opt_int_arg("quant_max", 5)?.unwrap_or(full.1);
    let eps = ctx
        .opt_float_arg("eps", 6)?
        .unwrap_or(f64::from(f32::EPSILON));
    let scale_dtype = ctx
        .opt_dtype_arg("scale_dtype", 7)?
        .unwrap_or_else(|| ctx.builder.dtype(input));
    let zp_dtype = ctx
        .opt_dtype_arg("zero_point_dtype", 8)?
        .unwrap_or(DataType::Int32);

    let shape = ctx
        .builder
        .known_shape(input)
        .ok_or_else(|| ctx.err("torchao.choose_qparams_affine requires known input shape"))?;
    let dims: Vec<i64> = shape
        .iter()
        .map(|d| {
            d.as_static().map(|n| n as i64).ok_or_else(|| {
                ctx.err("torchao.choose_qparams_affine requires static input dimensions")
            })
        })
        .collect::<Result<_>>()?;

    // Reshape input into `[d_0/b_0, b_0, d_1/b_1, b_1, ...]` and reduce over odd axes [1, 3, ...].
    let mut grouped_shape = Vec::with_capacity(dims.len() * 2);
    let mut reduce_axes = Vec::with_capacity(dims.len());
    for (i, (&d, &b)) in dims.iter().zip(block_size.iter()).enumerate() {
        if b <= 0 || d % b != 0 {
            return Err(ctx.err(format!(
                "torchao.choose_qparams_affine block_size {block_size:?} does not divide shape {dims:?}"
            )));
        }
        grouped_shape.push(d / b);
        grouped_shape.push(b);
        reduce_axes.push((i * 2 + 1) as i64);
    }
    let x_f = ctx.builder.cast(input, DataType::Float32);
    let g_sh = ctx.builder.const_i64_vec(&grouped_shape);
    let x_grp = ctx.builder.reshape(x_f, g_sh, false);
    let ax_v = ctx.builder.const_i64_vec(&reduce_axes);

    let raw_min = ctx
        .builder
        .reduce("ReduceMin", x_grp, Some(ax_v), false, false);
    let raw_max = ctx
        .builder
        .reduce("ReduceMax", x_grp, Some(ax_v), false, false);
    let zero_f = ctx.builder.const_f32(0.0);
    // Include 0.0 in [min, max] per PyTorch / TorchAO affine calibration semantics.
    let min_v = ctx.builder.min2(raw_min, zero_f);
    let max_v = ctx.builder.max2(raw_max, zero_f);
    let eps_v = ctx.builder.const_f32(eps as f32);

    let (scale_f, zp_i) = if mapping_type.eq_ignore_ascii_case("SYMMETRIC_NO_CLIPPING_ERR") {
        // Distinct from SYMMETRIC: computes max(min_val / qmin, max_val / qmax) so asymmetric
        // signed endpoints (e.g. -128 vs +127) incur zero clipping error.
        let smin = if qmin < 0 {
            let qmin_f = ctx.builder.const_f32(qmin as f32);
            Some(ctx.builder.div(min_v, qmin_f))
        } else {
            None
        };
        let smax = if qmax > 0 {
            let qmax_f = ctx.builder.const_f32(qmax as f32);
            Some(ctx.builder.div(max_v, qmax_f))
        } else {
            None
        };
        let raw_scale = match (smin, smax) {
            (Some(a), Some(b)) => ctx.builder.max2(a, b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => eps_v,
        };
        let scale = ctx.builder.max2(raw_scale, eps_v);
        let out_shape: Vec<i64> = dims
            .iter()
            .zip(block_size.iter())
            .map(|(&d, &b)| d / b)
            .collect();
        let sh = ctx.builder.const_i64_vec(&out_shape);
        let zp = ctx.builder.constant_of_shape_int(sh, 0, zp_dtype)?;
        (scale, zp)
    } else if mapping_type.eq_ignore_ascii_case("SYMMETRIC") {
        let abs_min = ctx.builder.abs(min_v);
        let abs_max = ctx.builder.abs(max_v);
        let max_abs = ctx.builder.max2(abs_min, abs_max);
        let half = ctx.builder.const_f32(((qmax - qmin) as f32) / 2.0);
        let raw_scale = ctx.builder.div(max_abs, half);
        let scale = ctx.builder.max2(raw_scale, eps_v);
        let zp_c = (qmin + qmax + 1) / 2;
        let out_shape: Vec<i64> = dims
            .iter()
            .zip(block_size.iter())
            .map(|(&d, &b)| d / b)
            .collect();
        let sh = ctx.builder.const_i64_vec(&out_shape);
        let zp = ctx.builder.constant_of_shape_int(sh, zp_c, zp_dtype)?;
        (scale, zp)
    } else {
        let qrange = ctx.builder.const_f32((qmax - qmin) as f32);
        let span = ctx.builder.sub(max_v, min_v);
        let raw_scale = ctx.builder.div(span, qrange);
        let scale = ctx.builder.max2(raw_scale, eps_v);
        let qmin_f = ctx.builder.const_f32(qmin as f32);
        let qmax_f = ctx.builder.const_f32(qmax as f32);
        let min_scaled = ctx.builder.div(min_v, scale);
        let zp_f = ctx.builder.sub(qmin_f, min_scaled);
        let zp_r = ctx.builder.round(zp_f);
        let zp_c = ctx.builder.clip(zp_r, Some(qmin_f), Some(qmax_f));
        let zp = ctx.builder.cast(zp_c, zp_dtype);
        (scale, zp)
    };
    let scale_out = ctx.builder.cast(scale_f, scale_dtype);
    Ok(vec![scale_out, zp_i])
}

/// Classify a TorchAO FP8 scale shape against `x`'s shape into per-tensor, per-channel (e.g.
/// rowwise `[M, 1]` -> axis 0), or single-axis blockwise (`axis`, `block_size`).
enum Fp8ScaleMode {
    PerTensor,
    PerChannel { axis: i64 },
    Blockwise { axis: i64, block_size: i64 },
}

fn classify_fp8_scale(
    ctx: &LoweringCtx<'_, '_>,
    x: ValueId,
    scale: ValueId,
) -> Result<Fp8ScaleMode> {
    let Some(s_sh) = ctx.builder.known_shape(scale) else {
        return Err(ctx.err(
            "torchao FP8 quantization requires a known scale shape (scalar, per-channel, or blockwise)",
        ));
    };
    // 0-D scalar or all-1s singleton tensor -> per-tensor.
    if s_sh.is_empty() || s_sh.iter().all(|d| d.as_static() == Some(1)) {
        return Ok(Fp8ScaleMode::PerTensor);
    }
    let Some(x_sh) = ctx.builder.known_shape(x) else {
        return Err(ctx.err("torchao non-scalar FP8 scale requires a known input tensor shape"));
    };
    if s_sh.len() == x_sh.len() {
        let non_one_axes: Vec<usize> = s_sh
            .iter()
            .enumerate()
            .filter_map(|(i, d)| (d.as_static() != Some(1)).then_some(i))
            .collect();
        // Single non-unit scale axis matching input dim (e.g. rowwise [M, 1] on [M, N]) -> PerChannel!
        if non_one_axes.len() == 1 {
            let ax = non_one_axes[0];
            if s_sh[ax] == x_sh[ax] {
                return Ok(Fp8ScaleMode::PerChannel { axis: ax as i64 });
            }
        }
        // Static blockwise check: exactly one axis has block_size > 1 and all other axes have block_size == 1.
        if let (Some(xd), Some(sd)) = (
            x_sh.iter()
                .map(|d| d.as_static().map(|n| n as i64))
                .collect::<Option<Vec<_>>>(),
            s_sh.iter()
                .map(|d| d.as_static().map(|n| n as i64))
                .collect::<Option<Vec<_>>>(),
        ) && sd.iter().all(|&s| s > 0)
            && xd.iter().zip(sd.iter()).all(|(&d, &s)| d % s == 0)
        {
            let blocks: Vec<i64> = xd.iter().zip(sd.iter()).map(|(&d, &s)| d / s).collect();
            if let Ok(BlockLayout::NativeBlockwise {
                axis, block_size, ..
            }) = classify_block_layout(ctx, x, &blocks)
            {
                return Ok(Fp8ScaleMode::Blockwise { axis, block_size });
            }
        }
    }
    Err(ctx.err(format!(
        "unsupported torchao FP8 scale shape {s_sh:?} for input shape {x_sh:?}; \
         expected scalar, singleton, per-channel (e.g. [M, 1]), or single-axis blockwise scale"
    )))
}

fn lower_torchao_quantize_fp8(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("tensor", 0)?;
    let scale = ctx.tensor_arg("scale", 1)?;
    let fp8_dt = ctx
        .opt_dtype_arg("float8_dtype", 2)?
        .unwrap_or(DataType::Float8E4M3FN);
    if !is_float8(fp8_dt) {
        return Err(ctx.err(format!(
            "torchao.quantize_affine_float8_non_decomposed expected a Float8 dtype, got {fp8_dt:?}"
        )));
    }
    let x_f = ctx.builder.cast(x, DataType::Float32);
    let sc_f = ctx.builder.cast(scale, DataType::Float32);

    match classify_fp8_scale(ctx, x_f, sc_f)? {
        Fp8ScaleMode::PerTensor => {
            let sc_s = to_scalar(ctx, sc_f);
            Ok(vec![ctx.builder.quantize_linear(
                x_f,
                sc_s,
                None,
                fp8_dt,
                None,
                None,
                Some(fp8_dt),
            )])
        }
        Fp8ScaleMode::PerChannel { axis } => {
            let sc_1d = if ctx.builder.rank(sc_f) == Some(1) {
                sc_f
            } else {
                let neg1 = ctx.builder.const_i64_vec(&[-1]);
                ctx.builder.reshape(sc_f, neg1, false)
            };
            Ok(vec![ctx.builder.quantize_linear(
                x_f,
                sc_1d,
                None,
                fp8_dt,
                Some(axis),
                None,
                Some(fp8_dt),
            )])
        }
        Fp8ScaleMode::Blockwise { axis, block_size } => Ok(vec![ctx.builder.quantize_linear(
            x_f,
            sc_f,
            None,
            fp8_dt,
            Some(axis),
            Some(block_size),
            Some(fp8_dt),
        )]),
    }
}

fn lower_torchao_dequantize_fp8(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("tensor", 0)?;
    let scale = ctx.tensor_arg("scale", 1)?;
    let out_dt = ctx
        .opt_dtype_arg("output_dtype", 2)?
        .unwrap_or(DataType::Float32);
    let scale_dt = match out_dt {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => out_dt,
        _ => DataType::Float32,
    };
    let sc = ctx.builder.cast(scale, scale_dt);

    let deq = match classify_fp8_scale(ctx, x, sc)? {
        Fp8ScaleMode::PerTensor => {
            let sc_s = to_scalar(ctx, sc);
            ctx.builder
                .dequantize_linear(x, sc_s, None, scale_dt, None, None, Some(scale_dt))
        }
        Fp8ScaleMode::PerChannel { axis } => {
            let sc_1d = if ctx.builder.rank(sc) == Some(1) {
                sc
            } else {
                let neg1 = ctx.builder.const_i64_vec(&[-1]);
                ctx.builder.reshape(sc, neg1, false)
            };
            ctx.builder.dequantize_linear(
                x,
                sc_1d,
                None,
                scale_dt,
                Some(axis),
                None,
                Some(scale_dt),
            )
        }
        Fp8ScaleMode::Blockwise { axis, block_size } => ctx.builder.dequantize_linear(
            x,
            sc,
            None,
            scale_dt,
            Some(axis),
            Some(block_size),
            Some(scale_dt),
        ),
    };
    Ok(vec![ctx.builder.cast(deq, out_dt)])
}

/// Lower `aten._weight_int8pack_mm(A, B_int8, scales)` -> `DequantizeLinear(B_int8, scales, axis=0) -> Transpose -> MatMul`.
fn lower_int8pack_mm(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.tensor_arg("self", 0)?;
    let b = ctx.tensor_arg("mat2", 1)?;
    let scales = ctx.tensor_arg("scales", 2)?;
    let dt = ctx.builder.dtype(a);
    let sc_dt = match dt {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => dt,
        _ => DataType::Float32,
    };
    let sc = ctx.builder.cast(scales, sc_dt);
    let b_deq = ctx
        .builder
        .dequantize_linear(b, sc, None, sc_dt, Some(0), None, Some(sc_dt));
    let b_t = ctx.builder.transpose(b_deq, vec![1, 0]);
    let b_ready = ctx.builder.cast(b_t, dt);
    Ok(vec![ctx.builder.matmul(a, b_ready)])
}

/// Unpack a `Uint8` tensor of packed low/high 4-bit nibbles into `[..., 2]` `Uint8` values.
fn unpack_u8_nibbles(ctx: &mut LoweringCtx<'_, '_>, packed: ValueId) -> Result<ValueId> {
    let p_u8 = ctx.builder.cast(packed, DataType::Uint8);
    let mask_0f = ctx.builder.const_int_scalar(0x0F, DataType::Uint8)?;
    let shift_4 = ctx.builder.const_int_scalar(4, DataType::Uint8)?;
    let lo = ctx.builder.emit1(
        "BitwiseAnd",
        vec![Some(p_u8), Some(mask_0f)],
        DataType::Uint8,
        Vec::new(),
    );
    let hi = ctx.builder.emit1(
        "BitShift",
        vec![Some(p_u8), Some(shift_4)],
        DataType::Uint8,
        vec![("direction", Attribute::String(b"RIGHT".to_vec()))],
    );
    let lo_u = ctx.builder.unsqueeze(lo, &[-1]);
    let hi_u = ctx.builder.unsqueeze(hi, &[-1]);
    Ok(ctx.builder.concat(&[lo_u, hi_u], -1))
}

/// Lower `torchao.int4_weight_only`.
///
/// Always emits portable standard opset-29 blockwise `DequantizeLinear` + `MatMul` (zero
/// `com.microsoft` ops): directly for unpacked `[N, K]` weights, or after nibble-unpacking
/// row-major packed `[N, K / group_size, group_size / 2]` `Uint8` weights.
fn lower_int4_weight_only(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.tensor_arg("self", 0)?;
    let b = ctx.tensor_arg("mat2", 1)?;
    let group_size = ctx.int_arg("qGroupSize", 2, Some(32))?;
    let scales_and_zeros = ctx.tensor_arg("qScaleAndZeros", 3)?;
    let a_dt = ctx.builder.dtype(a);
    let sc_dt = match a_dt {
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 => a_dt,
        _ => DataType::Float32,
    };

    // Case 1: Unpacked integer weights `[N, K]` with separate scale `[N, K/group_size]`
    // (and optional zero_point) -> portable opset 29 blockwise DequantizeLinear + Transpose + MatMul.
    if let (Some(a_sh), Some(b_sh)) = (ctx.builder.known_shape(a), ctx.builder.known_shape(b))
        && b_sh.len() == 2
        && let (Some(k_a), Some(k_b)) =
            (a_sh.last().and_then(|d| d.as_static()), b_sh[1].as_static())
        && k_a == k_b
    {
        let zp_opt = ctx.opt_tensor_arg("zero_points", 4)?;
        let sc = ctx.builder.cast(scales_and_zeros, sc_dt);
        let b_deq = ctx.builder.dequantize_linear(
            b,
            sc,
            zp_opt,
            sc_dt,
            Some(1),
            Some(group_size),
            Some(sc_dt),
        );
        let b_t = ctx.builder.transpose(b_deq, vec![1, 0]);
        let b_ready = ctx.builder.cast(b_t, a_dt);
        return Ok(vec![ctx.builder.matmul(a, b_ready)]);
    }

    // Case 2: Packed 4-bit `Uint8` weights (`[N, G, group_size/2]`) -> unpack low/high nibbles
    // to `Uint8` `[N, K]` and run portable opset-29 blockwise `DequantizeLinear` + `MatMul`.
    let a_sh = ctx
        .builder
        .known_shape(a)
        .ok_or_else(|| ctx.err("int4_weight_only requires known input shape"))?;
    let b_sh = ctx
        .builder
        .known_shape(b)
        .ok_or_else(|| ctx.err("int4_weight_only requires known packed weight shape"))?;
    let k = a_sh
        .last()
        .and_then(|d| d.as_static())
        .ok_or_else(|| ctx.err("int4_weight_only requires static K dimension"))? as i64;
    let n = b_sh
        .first()
        .and_then(|d| d.as_static())
        .ok_or_else(|| ctx.err("int4_weight_only requires static N dimension"))? as i64;
    if group_size <= 0 || group_size % 2 != 0 {
        return Err(ctx.err(format!(
            "int4_weight_only requires positive even group_size, got group_size={group_size}"
        )));
    }
    let n_groups = ((k as u64).div_ceil(group_size as u64)) as i64;
    let padded_k = n_groups.checked_mul(group_size).ok_or_else(|| {
        ctx.err(format!(
            "int4_weight_only padded K overflows i64 for K={k}, group_size={group_size}"
        ))
    })?;
    let expected_packed_bytes = (n as u128).checked_mul(padded_k as u128).map(|v| v / 2);
    if let (Some(expected), Some(actual)) = (
        expected_packed_bytes,
        b_sh.iter()
            .try_fold(1u128, |acc, d| acc.checked_mul(d.as_static()? as u128)),
    ) && actual != expected
    {
        return Err(ctx.err(format!(
            "int4_weight_only packed weight element count {actual} does not match N={n}, K={k}, group_size={group_size} (expected {expected} bytes)"
        )));
    }

    let pairs = unpack_u8_nibbles(ctx, b)?;
    let nk_padded_sh = ctx.builder.const_i64_vec(&[n, padded_k]);
    let unpacked_u8 = ctx.builder.reshape(pairs, nk_padded_sh, false);
    let ng_sh = ctx.builder.const_i64_vec(&[n, n_groups]);

    // Extract scales `[N, G]` and zero points `[N, G]` from `qScaleAndZeros`:
    // - `[G, N, 2]` (scale + float offset): `w = (q - 8) * scale + offset`
    // - `[N, G]` (separate scales, optional `zero_points` arg 4):
    //   defaults omitted `zero_points` to unsigned 4-bit midpoint `8`, and unpacks nibble-packed
    //   `Uint8` `zero_points` (`[N, ceil(G/2)]` or flat `[N * ceil(G/2)]`, including single-group
    //   weights where the high nibble is padding) into `[N, G]`.
    let b_deq_padded = if let Some(sz_sh) = ctx.builder.known_shape(scales_and_zeros)
        && sz_sh.len() == 3
        && sz_sh[2].as_static() == Some(2)
    {
        let zero_idx = ctx.builder.const_i64(0);
        let one_idx = ctx.builder.const_i64(1);
        let sc_gn = ctx.builder.gather(scales_and_zeros, zero_idx, 2);
        let off_gn = ctx.builder.gather(scales_and_zeros, one_idx, 2);
        let sc_t = ctx.builder.transpose(sc_gn, vec![1, 0]);
        let sc_ng = ctx.builder.cast(sc_t, sc_dt);
        let off_t = ctx.builder.transpose(off_gn, vec![1, 0]);
        let off_ng = ctx.builder.cast(off_t, sc_dt);
        let zp8 = ctx
            .builder
            .constant_of_shape_int(ng_sh, 8, DataType::Uint8)?;
        let centered = ctx.builder.dequantize_linear(
            unpacked_u8,
            sc_ng,
            Some(zp8),
            sc_dt,
            Some(1),
            Some(group_size),
            Some(sc_dt),
        );
        let ngg_sh = ctx.builder.const_i64_vec(&[n, n_groups, group_size]);
        let centered_3d = ctx.builder.reshape(centered, ngg_sh, false);
        let off_3d = ctx.builder.unsqueeze(off_ng, &[-1]);
        let shifted = ctx.builder.add(centered_3d, off_3d);
        ctx.builder.reshape(shifted, nk_padded_sh, false)
    } else {
        let sc_cast = ctx.builder.cast(scales_and_zeros, sc_dt);
        let sc_ng = ctx.builder.reshape(sc_cast, ng_sh, false);
        let zp_u8 = match ctx.opt_tensor_arg("zero_points", 4)? {
            None => ctx
                .builder
                .constant_of_shape_int(ng_sh, 8, DataType::Uint8)?,
            Some(z) => {
                let z_dt = ctx.builder.dtype(z);
                let packed_g = (n_groups + 1) / 2;
                let is_packed_nibbles = z_dt == DataType::Uint8
                    && ctx.builder.known_shape(z).is_some_and(|sh| {
                        let static_dims: Option<Vec<i64>> =
                            sh.iter().map(|d| d.as_static().map(|v| v as i64)).collect();
                        match static_dims.as_deref() {
                            Some([r, c]) => *r == n && *c == packed_g,
                            Some([flat]) => *flat == n * packed_g,
                            _ => false,
                        }
                    });
                if is_packed_nibbles {
                    let z_2d_sh = ctx.builder.const_i64_vec(&[n, packed_g]);
                    let z_2d = ctx.builder.reshape(z, z_2d_sh, false);
                    let z_pairs = unpack_u8_nibbles(ctx, z_2d)?;
                    let even_sh = ctx.builder.const_i64_vec(&[n, packed_g * 2]);
                    let full = ctx.builder.reshape(z_pairs, even_sh, false);
                    if packed_g * 2 == n_groups {
                        full
                    } else {
                        let s = ctx.builder.const_i64_vec(&[0]);
                        let e = ctx.builder.const_i64_vec(&[n_groups]);
                        let ax = ctx.builder.const_i64_vec(&[1]);
                        ctx.builder.slice(full, s, e, Some(ax), None)
                    }
                } else {
                    let z_cast = ctx.builder.cast(z, DataType::Uint8);
                    ctx.builder.reshape(z_cast, ng_sh, false)
                }
            }
        };
        ctx.builder.dequantize_linear(
            unpacked_u8,
            sc_ng,
            Some(zp_u8),
            sc_dt,
            Some(1),
            Some(group_size),
            Some(sc_dt),
        )
    };

    let b_deq = if padded_k == k {
        b_deq_padded
    } else {
        let s = ctx.builder.const_i64_vec(&[0]);
        let e = ctx.builder.const_i64_vec(&[k]);
        let ax = ctx.builder.const_i64_vec(&[1]);
        ctx.builder.slice(b_deq_padded, s, e, Some(ax), None)
    };
    let b_t = ctx.builder.transpose(b_deq, vec![1, 0]);
    let b_ready = ctx.builder.cast(b_t, a_dt);
    Ok(vec![ctx.builder.matmul(a, b_ready)])
}
