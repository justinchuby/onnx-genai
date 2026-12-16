//! Lowering for convolution and normalization ATen ops
//! (ported from `torch-onnx/_torchlib/ops/normalization.py` and `nn.py`).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use super::{DispatchOutcome, LoweringCtx};
use crate::builder::default_eps_for_dtype;
use crate::error::Result;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "aten.conv1d.default"
            | "aten.conv2d.default"
            | "aten.conv3d.default"
            | "aten.conv_transpose1d.default"
            | "aten.conv_transpose2d.default"
            | "aten.conv_transpose3d.default"
            | "aten.convolution.default"
            | "aten._convolution.default"
            | "aten._convolution.deprecated"
            | "aten.layer_norm.default"
            | "aten.native_layer_norm.default"
            | "aten.rms_norm.default"
            | "aten.group_norm.default"
            | "aten.native_group_norm.default"
            | "aten.instance_norm.default"
            | "aten.batch_norm.default"
            | "aten.native_batch_norm.default"
            | "aten._native_batch_norm_legit.default"
            | "aten._native_batch_norm_legit.no_stats"
            | "aten._native_batch_norm_legit_no_training.default"
            | "aten._native_batch_norm_legit_functional.default"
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
        "aten.conv1d.default" | "aten.conv2d.default" | "aten.conv3d.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let stride = ctx.opt_ints_arg("stride", 3)?.unwrap_or_else(|| vec![1]);
            let padding = ctx.opt_ints_arg("padding", 4)?.unwrap_or_else(|| vec![0]);
            let dilation = ctx.opt_ints_arg("dilation", 5)?.unwrap_or_else(|| vec![1]);
            let groups = ctx.int_arg("groups", 6, Some(1))?;
            let out = emit_conv(
                ctx,
                input,
                weight,
                bias,
                &stride,
                &padding,
                &dilation,
                false,
                &[],
                groups,
            )?;
            Ok(vec![out])
        }
        "aten.conv_transpose1d.default"
        | "aten.conv_transpose2d.default"
        | "aten.conv_transpose3d.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let stride = ctx.opt_ints_arg("stride", 3)?.unwrap_or_else(|| vec![1]);
            let padding = ctx.opt_ints_arg("padding", 4)?.unwrap_or_else(|| vec![0]);
            let output_padding = ctx
                .opt_ints_arg("output_padding", 5)?
                .unwrap_or_else(|| vec![0]);
            let groups = ctx.int_arg("groups", 6, Some(1))?;
            let dilation = ctx.opt_ints_arg("dilation", 7)?.unwrap_or_else(|| vec![1]);
            let out = emit_conv(
                ctx,
                input,
                weight,
                bias,
                &stride,
                &padding,
                &dilation,
                true,
                &output_padding,
                groups,
            )?;
            Ok(vec![out])
        }
        "aten.convolution.default"
        | "aten._convolution.default"
        | "aten._convolution.deprecated" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let stride = ctx.opt_ints_arg("stride", 3)?.unwrap_or_else(|| vec![1]);
            let padding = ctx.opt_ints_arg("padding", 4)?.unwrap_or_else(|| vec![0]);
            let dilation = ctx.opt_ints_arg("dilation", 5)?.unwrap_or_else(|| vec![1]);
            let transposed = ctx.bool_arg("transposed", 6, Some(false))?;
            let output_padding = ctx.opt_ints_arg("output_padding", 7)?.unwrap_or_default();
            let groups = ctx.int_arg("groups", 8, Some(1))?;
            let out = emit_conv(
                ctx,
                input,
                weight,
                bias,
                &stride,
                &padding,
                &dilation,
                transposed,
                &output_padding,
                groups,
            )?;
            Ok(vec![out])
        }
        "aten.layer_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let norm_shape = ctx.symints_arg("normalized_shape", 1)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let bias = ctx.opt_tensor_arg("bias", 3)?;
            let eps = ctx.float_arg("eps", 4, Some(1e-5))?;
            let outs = emit_layer_norm(ctx, input, norm_shape.len(), weight, bias, eps, false)?;
            Ok(vec![outs[0]])
        }
        "aten.native_layer_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let norm_shape = ctx.symints_arg("normalized_shape", 1)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let bias = ctx.opt_tensor_arg("bias", 3)?;
            let eps = ctx.float_arg("eps", 4, Some(1e-5))?;
            let need_stats = ctx.output_slot_is_live(1) || ctx.output_slot_is_live(2);
            emit_layer_norm(ctx, input, norm_shape.len(), weight, bias, eps, need_stats)
        }
        "aten.rms_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let norm_shape = ctx.symints_arg("normalized_shape", 1)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let dt = ctx.builder.dtype(input);
            let eps_f64 = ctx
                .opt_float_arg("eps", 3)?
                .unwrap_or_else(|| default_eps_for_dtype(dt));
            let axis = -(norm_shape.len() as i64);

            // For Float64 inputs, compute in native Float64 precision so f64::EPSILON (2.22e-16)
            // and FP64 variance accumulation are not truncated by ONNX's f32 attribute/stash_type.
            if dt == DataType::Float64 {
                let rank = ctx
                    .builder
                    .rank(input)
                    .ok_or_else(|| ctx.err("rms_norm requires known input rank for Float64"))?;
                let start = ctx.normalize_axis(axis, rank)?;
                let red_axes: Vec<i64> = (start..rank as i64).collect();
                let axes_t = ctx.builder.const_i64_vec(&red_axes);
                let sq = ctx.builder.mul(input, input);
                let mean_sq = ctx
                    .builder
                    .reduce("ReduceMean", sq, Some(axes_t), true, false);
                let eps_v = ctx.builder.const_f64(eps_f64);
                let mean_eps = ctx.builder.add(mean_sq, eps_v);
                let denom = ctx.builder.sqrt(mean_eps);
                let mut norm = ctx.builder.div(input, denom);
                if let Some(w) = weight {
                    let w64 = ctx.builder.cast(w, DataType::Float64);
                    norm = ctx.builder.mul(norm, w64);
                }
                return Ok(vec![norm]);
            }

            // Mixed-precision affine (e.g. FP16/BF16 input with FP32 weight): run fused
            // RMSNormalization in FP32 to preserve weight precision, then cast back to `dt`.
            let mixed_fp32 = matches!(dt, DataType::Float16 | DataType::BFloat16)
                && weight.is_some_and(|w| ctx.builder.dtype(w) == DataType::Float32);
            let run_dt = if mixed_fp32 { DataType::Float32 } else { dt };
            let x_run = ctx.builder.cast(input, run_dt);
            let scale = match weight {
                Some(w) => ctx.builder.cast(w, run_dt),
                None => {
                    let s = ctx.builder.shape(x_run, Some(axis), None);
                    ctx.builder.constant_of_shape(s, 1.0, run_dt)?
                }
            };
            let out = ctx.builder.emit1(
                "RMSNormalization",
                vec![Some(x_run), Some(scale)],
                run_dt,
                vec![
                    ("axis", Attribute::Int(axis)),
                    ("epsilon", Attribute::Float(eps_f64 as f32)),
                ],
            );
            Ok(vec![ctx.builder.cast(out, dt)])
        }
        "aten.group_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let num_groups = ctx.int_arg("num_groups", 1, None)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let bias = ctx.opt_tensor_arg("bias", 3)?;
            let eps = ctx.float_arg("eps", 4, Some(1e-5))?;
            let out = emit_group_norm(ctx, input, num_groups, weight, bias, eps)?;
            Ok(vec![out])
        }
        "aten.native_group_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.opt_tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let num_groups = ctx.int_arg("group", 6, None)?;
            let eps = ctx.float_arg("eps", 7, Some(1e-5))?;
            let need_stats = ctx.output_slot_is_live(1) || ctx.output_slot_is_live(2);
            let y = emit_group_norm(ctx, input, num_groups, weight, bias, eps)?;
            if !need_stats {
                return Ok(vec![y]);
            }
            // Compute real group mean & rstd of shape [N, num_groups] when consumed.
            // Compute group element count explicitly (no `-1`) and use allowzero=1 so empty
            // batches (e.g. [0, 4, 2] with groups=2 -> [0, 2, 4]) succeed cleanly.
            let dt = ctx.builder.dtype(input);
            let stat_dt = if dt == DataType::Float64 {
                DataType::Float64
            } else {
                DataType::Float32
            };
            let x_up = ctx.builder.cast(input, stat_dt);
            let n_dim = ctx.builder.shape(x_up, Some(0), Some(1));
            let c_dim = ctx.builder.shape(x_up, Some(1), Some(2));
            let g_dim = ctx.builder.const_i64_vec(&[num_groups]);
            let c_per_g = ctx.builder.div(c_dim, g_dim);
            let group_elems = if ctx.builder.rank(input).is_none_or(|r| r > 2) {
                let spatial = ctx.builder.shape(x_up, Some(2), None);
                let ax0 = ctx.builder.const_i64_vec(&[0]);
                let spatial_prod =
                    ctx.builder
                        .reduce("ReduceProd", spatial, Some(ax0), true, false);
                ctx.builder.mul(c_per_g, spatial_prod)
            } else {
                c_per_g
            };
            let g_shape = ctx.builder.concat(&[n_dim, g_dim, group_elems], 0);
            let x_g = ctx.builder.reshape(x_up, g_shape, true);
            let ax2 = ctx.builder.const_i64_vec(&[2]);
            let mean_keep = ctx
                .builder
                .reduce("ReduceMean", x_g, Some(ax2), true, false);
            let diff = ctx.builder.sub(x_g, mean_keep);
            let sq = ctx.builder.mul(diff, diff);
            let var_g = ctx
                .builder
                .reduce("ReduceMean", sq, Some(ax2), false, false);
            let eps_v = ctx.builder.const_scalar(eps, stat_dt)?;
            let var_eps = ctx.builder.add(var_g, eps_v);
            let std_g = ctx.builder.sqrt(var_eps);
            let one_v = ctx.builder.const_scalar(1.0, stat_dt)?;
            let rstd_g = ctx.builder.div(one_v, std_g);
            let mean_g = ctx.builder.squeeze(mean_keep, Some(ax2));
            let mean_out_dt = fx_output_dtype(ctx, 1).unwrap_or(stat_dt);
            let rstd_out_dt = fx_output_dtype(ctx, 2).unwrap_or(stat_dt);
            Ok(vec![
                y,
                ctx.builder.cast(mean_g, mean_out_dt),
                ctx.builder.cast(rstd_g, rstd_out_dt),
            ])
        }
        "aten.instance_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.opt_tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let running_mean = ctx.opt_tensor_arg("running_mean", 3)?;
            let running_var = ctx.opt_tensor_arg("running_var", 4)?;
            let use_input_stats = ctx.bool_arg("use_input_stats", 5, Some(true))?;
            let momentum = ctx.float_arg("momentum", 6, Some(0.1))?;
            let eps = ctx.float_arg("eps", 7, Some(1e-5))?;
            let dt = ctx.builder.dtype(input);
            let c_shape = ctx.builder.shape(input, Some(1), Some(2));
            let w = match weight {
                Some(w) => ctx.builder.cast(w, dt),
                None => ctx.builder.constant_of_shape(c_shape, 1.0, dt)?,
            };
            let b = match bias {
                Some(b) => ctx.builder.cast(b, dt),
                None => ctx.builder.constant_of_shape(c_shape, 0.0, dt)?,
            };
            if use_input_stats {
                let out = ctx.builder.emit1(
                    "InstanceNormalization",
                    vec![Some(input), Some(w), Some(b)],
                    dt,
                    vec![("epsilon", Attribute::Float(eps as f32))],
                );
                Ok(vec![out])
            } else {
                let rm = running_mean.ok_or_else(|| {
                    ctx.err("instance_norm with use_input_stats=false requires running_mean")
                })?;
                let rv = running_var.ok_or_else(|| {
                    ctx.err("instance_norm with use_input_stats=false requires running_var")
                })?;
                let batch = ctx.builder.shape(input, Some(0), Some(1));
                let tail = ctx.builder.shape(input, Some(2), None);
                let prefix = ctx.builder.const_i64_vec(&[1, -1]);
                let bn_shape = ctx.builder.concat(&[prefix, tail], 0);
                let bn_in = ctx.builder.reshape(input, bn_shape, false);
                let w_tiled = ctx.builder.tile(w, batch);
                let b_tiled = ctx.builder.tile(b, batch);
                let rm_tiled = ctx.builder.tile(rm, batch);
                let rv_tiled = ctx.builder.tile(rv, batch);
                let bn_out = ctx.builder.emit1(
                    "BatchNormalization",
                    vec![
                        Some(bn_in),
                        Some(w_tiled),
                        Some(b_tiled),
                        Some(rm_tiled),
                        Some(rv_tiled),
                    ],
                    dt,
                    vec![
                        ("epsilon", Attribute::Float(eps as f32)),
                        ("momentum", Attribute::Float((1.0 - momentum) as f32)),
                    ],
                );
                let orig_shape = ctx.builder.shape(input, None, None);
                Ok(vec![ctx.builder.reshape(bn_out, orig_shape, true)])
            }
        }
        "aten.batch_norm.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.opt_tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let running_mean = ctx.opt_tensor_arg("running_mean", 3)?;
            let running_var = ctx.opt_tensor_arg("running_var", 4)?;
            let training = ctx.bool_arg("training", 5, Some(false))?;
            let momentum = ctx.float_arg("momentum", 6, Some(0.1))?;
            let eps = ctx.float_arg("eps", 7, Some(1e-5))?;
            let outs = emit_batch_norm(
                ctx,
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
            )?;
            Ok(vec![outs[0]])
        }
        "aten._native_batch_norm_legit_no_training.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.opt_tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let running_mean = ctx.opt_tensor_arg("running_mean", 3)?;
            let running_var = ctx.opt_tensor_arg("running_var", 4)?;
            let momentum = ctx.float_arg("momentum", 5, Some(0.1))?;
            let eps = ctx.float_arg("eps", 6, Some(1e-5))?;
            let outs = emit_batch_norm(
                ctx,
                input,
                weight,
                bias,
                running_mean,
                running_var,
                false,
                momentum,
                eps,
            )?;
            Ok(outs[..3].to_vec())
        }
        "aten._native_batch_norm_legit.no_stats" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.opt_tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let training = ctx.bool_arg("training", 3, Some(false))?;
            let momentum = ctx.float_arg("momentum", 4, Some(0.1))?;
            let eps = ctx.float_arg("eps", 5, Some(1e-5))?;
            let outs = emit_batch_norm(
                ctx, input, weight, bias, None, None, training, momentum, eps,
            )?;
            Ok(outs[..3].to_vec())
        }
        "aten.native_batch_norm.default"
        | "aten._native_batch_norm_legit.default"
        | "aten._native_batch_norm_legit_functional.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.opt_tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let running_mean = ctx.opt_tensor_arg("running_mean", 3)?;
            let running_var = ctx.opt_tensor_arg("running_var", 4)?;
            let training = ctx.bool_arg("training", 5, Some(false))?;
            let momentum = ctx.float_arg("momentum", 6, Some(0.1))?;
            let eps = ctx.float_arg("eps", 7, Some(1e-5))?;
            let outs = emit_batch_norm(
                ctx,
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
            )?;
            if target == "aten._native_batch_norm_legit_functional.default" {
                Ok(outs)
            } else {
                Ok(outs[..3].to_vec())
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_conv(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    weight: ValueId,
    bias: Option<ValueId>,
    stride: &[i64],
    padding: &[i64],
    dilation: &[i64],
    transposed: bool,
    output_padding: &[i64],
    groups: i64,
) -> Result<ValueId> {
    let w_rank = ctx
        .builder
        .rank(weight)
        .ok_or_else(|| ctx.err("convolution requires known weight rank"))?;
    let spatial = w_rank.saturating_sub(2);
    let in_rank = ctx.builder.rank(input);
    let unbatched = in_rank == Some(spatial + 1);
    let x = if unbatched {
        ctx.builder.unsqueeze(input, &[0])
    } else {
        input
    };

    let strides = expand_spatial(stride, spatial, 1);
    let dilations = expand_spatial(dilation, spatial, 1);
    let pad_half = expand_spatial(padding, spatial, 0);
    let mut pads = Vec::with_capacity(spatial * 2);
    pads.extend_from_slice(&pad_half);
    pads.extend_from_slice(&pad_half);

    let mut attrs = vec![
        ("strides", Attribute::Ints(strides)),
        ("pads", Attribute::Ints(pads)),
        ("dilations", Attribute::Ints(dilations)),
        ("group", Attribute::Int(groups)),
    ];
    if transposed && !output_padding.is_empty() {
        attrs.push((
            "output_padding",
            Attribute::Ints(expand_spatial(output_padding, spatial, 0)),
        ));
    }

    let dt = ctx.builder.dtype(x);
    let mut inputs = vec![Some(x), Some(weight)];
    if let Some(b) = bias {
        inputs.push(Some(ctx.builder.cast(b, dt)));
    }
    let op_type = if transposed { "ConvTranspose" } else { "Conv" };
    let mut out = ctx.builder.emit1(op_type, inputs, dt, attrs);
    if unbatched {
        let zero = ctx.builder.const_i64_vec(&[0]);
        out = ctx.builder.squeeze(out, Some(zero));
    }
    Ok(out)
}

fn expand_spatial(vals: &[i64], spatial: usize, default: i64) -> Vec<i64> {
    if vals.is_empty() {
        vec![default; spatial]
    } else if vals.len() == 1 {
        vec![vals[0]; spatial]
    } else {
        vals.to_vec()
    }
}

fn fx_output_dtype(ctx: &LoweringCtx<'_, '_>, idx: usize) -> Option<DataType> {
    ctx.node
        .outputs
        .get(idx)
        .and_then(|a| a.as_tensor_name())
        .and_then(|name| ctx.fx_tensor_values.get(name))
        .and_then(|meta| meta.dtype.to_onnx_storage_dtype("norm output").ok())
}

fn emit_layer_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    norm_dims: usize,
    weight: Option<ValueId>,
    bias: Option<ValueId>,
    eps: f64,
    need_stats: bool,
) -> Result<Vec<ValueId>> {
    let dt = ctx.builder.dtype(input);
    let axis = -(norm_dims as i64);

    // Mixed-precision affine (e.g. FP16/BF16 input with FP32 weight or bias): keep weight/bias
    // in FP32 and run fused LayerNormalization in FP32 rather than downcasting affine parameters,
    // then cast Y and stats to their FX-declared output dtypes.
    let mixed_fp32 = matches!(dt, DataType::Float16 | DataType::BFloat16)
        && (weight.is_some_and(|w| ctx.builder.dtype(w) == DataType::Float32)
            || bias.is_some_and(|b| ctx.builder.dtype(b) == DataType::Float32));
    let run_dt = if mixed_fp32 { DataType::Float32 } else { dt };
    let x_run = ctx.builder.cast(input, run_dt);
    let scale = match weight {
        Some(w) => ctx.builder.cast(w, run_dt),
        None => {
            let s = ctx.builder.shape(x_run, Some(axis), None);
            ctx.builder.constant_of_shape(s, 1.0, run_dt)?
        }
    };
    let mut inputs = vec![Some(x_run), Some(scale)];
    if let Some(b) = bias {
        inputs.push(Some(ctx.builder.cast(b, run_dt)));
    }
    let out_dtypes = if need_stats {
        vec![run_dt, DataType::Float32, DataType::Float32]
    } else {
        vec![run_dt]
    };
    let outs = ctx.builder.emit(
        "LayerNormalization",
        inputs,
        &out_dtypes,
        vec![
            ("axis", Attribute::Int(axis)),
            ("epsilon", Attribute::Float(eps as f32)),
        ],
    );
    let y_dt = fx_output_dtype(ctx, 0).unwrap_or(dt);
    let y = ctx.builder.cast(outs[0], y_dt);
    if !need_stats {
        Ok(vec![y])
    } else {
        let mean_dt = fx_output_dtype(ctx, 1).unwrap_or(DataType::Float32);
        let rstd_dt = fx_output_dtype(ctx, 2).unwrap_or(DataType::Float32);
        Ok(vec![
            y,
            ctx.builder.cast(outs[1], mean_dt),
            ctx.builder.cast(outs[2], rstd_dt),
        ])
    }
}

fn emit_group_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    num_groups: i64,
    weight: Option<ValueId>,
    bias: Option<ValueId>,
    eps: f64,
) -> Result<ValueId> {
    let dt = ctx.builder.dtype(input);
    let c_shape = ctx.builder.shape(input, Some(1), Some(2));
    let w = match weight {
        Some(w) => ctx.builder.cast(w, dt),
        None => ctx.builder.constant_of_shape(c_shape, 1.0, dt)?,
    };
    let b = match bias {
        Some(b) => ctx.builder.cast(b, dt),
        None => ctx.builder.constant_of_shape(c_shape, 0.0, dt)?,
    };
    Ok(ctx.builder.emit1(
        "GroupNormalization",
        vec![Some(input), Some(w), Some(b)],
        dt,
        vec![
            ("epsilon", Attribute::Float(eps as f32)),
            ("num_groups", Attribute::Int(num_groups)),
        ],
    ))
}

#[allow(clippy::too_many_arguments)]
fn emit_batch_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    weight: Option<ValueId>,
    bias: Option<ValueId>,
    running_mean: Option<ValueId>,
    running_var: Option<ValueId>,
    training: bool,
    momentum: f64,
    eps: f64,
) -> Result<Vec<ValueId>> {
    let dt = ctx.builder.dtype(input);
    let c_shape = ctx.builder.shape(input, Some(1), Some(2));
    let w = match weight {
        Some(w) => ctx.builder.cast(w, dt),
        None => ctx.builder.constant_of_shape(c_shape, 1.0, dt)?,
    };
    let b = match bias {
        Some(b) => ctx.builder.cast(b, dt),
        None => ctx.builder.constant_of_shape(c_shape, 0.0, dt)?,
    };
    let rm = match running_mean {
        Some(v) => v,
        None => ctx.builder.constant_of_shape(c_shape, 0.0, dt)?,
    };
    let rv = match running_var {
        Some(v) => v,
        None => ctx.builder.constant_of_shape(c_shape, 1.0, dt)?,
    };

    if !training && running_mean.is_some() && running_var.is_some() {
        let rm_c = ctx.builder.cast(rm, dt);
        let rv_c = ctx.builder.cast(rv, dt);
        let y = ctx.builder.emit1(
            "BatchNormalization",
            vec![Some(input), Some(w), Some(b), Some(rm_c), Some(rv_c)],
            dt,
            vec![
                ("epsilon", Attribute::Float(eps as f32)),
                ("momentum", Attribute::Float((1.0 - momentum) as f32)),
            ],
        );
        let empty = ctx.builder.const_f32_vec(&[]);
        return Ok(vec![y, empty, empty, rm, rv]);
    }

    // Training mode (or no_stats): compute batch statistics along all axes except channel axis 1.
    let rank = ctx
        .builder
        .rank(input)
        .ok_or_else(|| ctx.err("training BatchNormalization requires known input rank"))?;
    let mut axes = vec![0i64];
    for a in 2..rank {
        axes.push(a as i64);
    }
    let axes_val = ctx.builder.const_i64_vec(&axes);
    let up_dt = if dt == DataType::Float64 {
        DataType::Float64
    } else {
        DataType::Float32
    };
    let x_up = ctx.builder.cast(input, up_dt);
    let mean_keep = ctx
        .builder
        .reduce("ReduceMean", x_up, Some(axes_val), true, false);
    let diff = ctx.builder.sub(x_up, mean_keep);
    let sq = ctx.builder.mul(diff, diff);
    let var = ctx
        .builder
        .reduce("ReduceMean", sq, Some(axes_val), false, false);
    let eps_v = ctx.builder.const_scalar(eps, up_dt)?;
    let one = ctx.builder.const_scalar(1.0, up_dt)?;
    let var_eps = ctx.builder.add(var, eps_v);
    let std = ctx.builder.sqrt(var_eps);
    let rstd = ctx.builder.div(one, std);
    let neg_one = ctx.builder.const_i64_vec(&[-1]);
    let mean = ctx.builder.reshape(mean_keep, neg_one, false);

    let w_up = ctx.builder.cast(w, up_dt);
    let b_up = ctx.builder.cast(b, up_dt);
    let y_up = ctx.builder.emit1(
        "BatchNormalization",
        vec![Some(x_up), Some(w_up), Some(b_up), Some(mean), Some(var)],
        up_dt,
        vec![
            ("epsilon", Attribute::Float(eps as f32)),
            ("momentum", Attribute::Float((1.0 - momentum) as f32)),
        ],
    );
    let y = ctx.builder.cast(y_up, dt);

    // Unbiased variance update matching PyTorch's running_var formula.
    let total_elems = ctx.builder.size(input);
    let c_idx = ctx.builder.const_i64(1);
    let in_shape = ctx.builder.shape(input, None, None);
    let c_dim = ctx.builder.gather(in_shape, c_idx, 0);
    let n_i64 = ctx.builder.div(total_elems, c_dim);
    let n = ctx.builder.cast(n_i64, up_dt);
    let n_minus_1 = ctx.builder.sub(n, one);
    let factor = ctx.builder.div(n, n_minus_1);
    let unbiased_var = ctx.builder.mul(var, factor);

    let mom = ctx.builder.const_scalar(momentum, up_dt)?;
    let one_m = ctx.builder.const_scalar(1.0 - momentum, up_dt)?;
    let rm_up = ctx.builder.cast(rm, up_dt);
    let rv_up = ctx.builder.cast(rv, up_dt);
    let new_rm_up = {
        let a = ctx.builder.mul(mom, mean);
        let b = ctx.builder.mul(one_m, rm_up);
        ctx.builder.add(a, b)
    };
    let new_rv_up = {
        let a = ctx.builder.mul(mom, unbiased_var);
        let b = ctx.builder.mul(one_m, rv_up);
        ctx.builder.add(a, b)
    };
    let new_rm = ctx.builder.cast_like(new_rm_up, rm);
    let new_rv = ctx.builder.cast_like(new_rv_up, rv);

    Ok(vec![y, mean, rstd, new_rm, new_rv])
}
