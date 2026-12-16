//! Lowering for neural network, activation, pooling, padding, upsampling, and attention ATen ops
//! (ported from `torch-onnx/_torchlib/ops/nn.py`, `neural.py`, and `residual.py`).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use super::{DispatchOutcome, LoweringCtx};
use crate::error::Result;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "aten.relu.default"
            | "aten.relu6.default"
            | "aten.gelu.default"
            | "aten.silu.default"
            | "aten.sigmoid.default"
            | "aten.elu.default"
            | "aten.celu.default"
            | "aten.selu.default"
            | "aten.leaky_relu.default"
            | "aten.hardtanh.default"
            | "aten.hardsigmoid.default"
            | "aten.hardswish.default"
            | "aten.mish.default"
            | "aten.softplus.default"
            | "aten.log_sigmoid.default"
            | "aten.glu.default"
            | "aten.prelu.default"
            | "aten._prelu_kernel.default"
            | "aten.softmax.int"
            | "aten._softmax.default"
            | "aten.log_softmax.int"
            | "aten._log_softmax.default"
            | "aten.dropout.default"
            | "aten.native_dropout.default"
            | "aten.linear.default"
            | "aten.avg_pool1d.default"
            | "aten.avg_pool2d.default"
            | "aten.avg_pool3d.default"
            | "aten.max_pool1d.default"
            | "aten.max_pool2d.default"
            | "aten.max_pool3d.default"
            | "aten.max_pool2d_with_indices.default"
            | "aten.max_pool3d_with_indices.default"
            | "aten.adaptive_avg_pool1d.default"
            | "aten.adaptive_avg_pool2d.default"
            | "aten.adaptive_avg_pool3d.default"
            | "aten.pad.default"
            | "aten.constant_pad_nd.default"
            | "aten.reflection_pad1d.default"
            | "aten.reflection_pad2d.default"
            | "aten.reflection_pad3d.default"
            | "aten.replication_pad1d.default"
            | "aten.replication_pad2d.default"
            | "aten.replication_pad3d.default"
            | "aten.upsample_nearest1d.default"
            | "aten.upsample_nearest2d.default"
            | "aten.upsample_nearest3d.default"
            | "aten.upsample_nearest1d.vec"
            | "aten.upsample_nearest2d.vec"
            | "aten.upsample_nearest3d.vec"
            | "aten.upsample_linear1d.default"
            | "aten.upsample_linear1d.vec"
            | "aten.upsample_bilinear2d.default"
            | "aten.upsample_bilinear2d.vec"
            | "aten.upsample_bicubic2d.default"
            | "aten.upsample_bicubic2d.vec"
            | "aten.upsample_trilinear3d.default"
            | "aten.upsample_trilinear3d.vec"
            | "aten.scaled_dot_product_attention.default"
            | "aten._scaled_dot_product_flash_attention.default"
            | "aten._scaled_dot_product_flash_attention_for_cpu.default"
            | "aten._scaled_dot_product_efficient_attention.default"
            | "aten.pixel_shuffle.default"
            | "aten.pixel_unshuffle.default"
            | "aten.mse_loss.default"
            | "aten.cross_entropy_loss.default"
            | "aten.nll_loss.default"
            | "aten.nll_loss_forward.default"
            | "aten.binary_cross_entropy_with_logits.default"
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
        "aten.relu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            Ok(vec![ctx.builder.relu(x)])
        }
        "aten.relu6.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let six = ctx.builder.const_scalar(6.0, dt)?;
            Ok(vec![ctx.builder.clip(x, Some(zero), Some(six))])
        }
        "aten.gelu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let approx = ctx.opt_str_arg("approximate", 1)?.unwrap_or("none");
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1(
                "Gelu",
                vec![Some(x)],
                dt,
                vec![("approximate", Attribute::String(approx.as_bytes().to_vec()))],
            );
            Ok(vec![out])
        }
        "aten.silu.default" => {
            // Native opset 24+ Swish(alpha=1.0) == SiLU.
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let xf = if dt.is_float() {
                x
            } else {
                ctx.builder.cast(x, DataType::Float32)
            };
            let out_dt = ctx.builder.dtype(xf);
            let out = ctx.builder.emit1(
                "Swish",
                vec![Some(xf)],
                out_dt,
                vec![("alpha", Attribute::Float(1.0))],
            );
            Ok(vec![out])
        }
        "aten.sigmoid.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let x_f = if dt.is_float() {
                x
            } else {
                ctx.builder.cast(x, DataType::Float32)
            };
            Ok(vec![ctx.builder.sigmoid(x_f)])
        }
        "aten.elu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let alpha = ctx.float_arg("alpha", 1, Some(1.0))?;
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1(
                "Elu",
                vec![Some(x)],
                dt,
                vec![("alpha", Attribute::Float(alpha as f32))],
            );
            Ok(vec![out])
        }
        "aten.celu.default" => {
            // Native opset 28+ Celu supports Float16/BFloat16/Float32/Float64 directly.
            let x = ctx.tensor_arg("self", 0)?;
            let alpha = ctx.float_arg("alpha", 1, Some(1.0))?;
            let dt = ctx.builder.dtype(x);
            let xf = if dt.is_float() {
                x
            } else {
                ctx.builder.cast(x, DataType::Float32)
            };
            let out_dt = ctx.builder.dtype(xf);
            let out = ctx.builder.emit1(
                "Celu",
                vec![Some(xf)],
                out_dt,
                vec![("alpha", Attribute::Float(alpha as f32))],
            );
            Ok(vec![out])
        }
        "aten.selu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "Selu",
                vec![Some(x)],
                dt,
                Vec::new(),
            )])
        }
        "aten.leaky_relu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let alpha = ctx.float_arg("negative_slope", 1, Some(0.01))?;
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1(
                "LeakyRelu",
                vec![Some(x)],
                dt,
                vec![("alpha", Attribute::Float(alpha as f32))],
            );
            Ok(vec![out])
        }
        "aten.hardtanh.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let min_val = ctx.float_arg("min_val", 1, Some(-1.0))?;
            let max_val = ctx.float_arg("max_val", 2, Some(1.0))?;
            let dt = ctx.builder.dtype(x);
            let lo = ctx.builder.const_scalar(min_val, dt)?;
            let hi = ctx.builder.const_scalar(max_val, dt)?;
            Ok(vec![ctx.builder.clip(x, Some(lo), Some(hi))])
        }
        "aten.hardsigmoid.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1(
                "HardSigmoid",
                vec![Some(x)],
                dt,
                vec![
                    ("alpha", Attribute::Float(1.0 / 6.0)),
                    ("beta", Attribute::Float(0.5)),
                ],
            );
            Ok(vec![out])
        }
        "aten.hardswish.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "HardSwish",
                vec![Some(x)],
                dt,
                Vec::new(),
            )])
        }
        "aten.mish.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "Mish",
                vec![Some(x)],
                dt,
                Vec::new(),
            )])
        }
        "aten.softplus.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let beta = ctx.float_arg("beta", 1, Some(1.0))?;
            let threshold = ctx.float_arg("threshold", 2, Some(20.0))?;
            let dt = ctx.builder.dtype(x);
            let b = ctx.builder.const_scalar(beta, dt)?;
            let thr = ctx.builder.const_scalar(threshold, dt)?;
            let bx = ctx.builder.mul(x, b);
            let sp = ctx
                .builder
                .emit1("Softplus", vec![Some(bx)], dt, Vec::new());
            let sp_scaled = ctx.builder.div(sp, b);
            let cond = ctx.builder.greater(bx, thr);
            Ok(vec![ctx.builder.where_op(cond, x, sp_scaled)])
        }
        "aten.log_sigmoid.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let neg_x = ctx.builder.neg(x);
            let dt = ctx.builder.dtype(x);
            let sp = ctx
                .builder
                .emit1("Softplus", vec![Some(neg_x)], dt, Vec::new());
            Ok(vec![ctx.builder.neg(sp)])
        }
        "aten.glu.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(-1))?;
            let dt = ctx.builder.dtype(x);
            let parts = ctx.builder.emit(
                "Split",
                vec![Some(x)],
                &[dt, dt],
                vec![
                    ("axis", Attribute::Int(dim)),
                    ("num_outputs", Attribute::Int(2)),
                ],
            );
            let sig = ctx.builder.sigmoid(parts[1]);
            Ok(vec![ctx.builder.mul(parts[0], sig)])
        }
        "aten.prelu.default" | "aten._prelu_kernel.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let weight = ctx.tensor_arg("weight", 1)?;
            let dt = ctx.builder.dtype(x);
            let w = ctx.builder.cast(weight, dt);
            Ok(vec![ctx.builder.emit1(
                "PRelu",
                vec![Some(x), Some(w)],
                dt,
                Vec::new(),
            )])
        }
        "aten.softmax.int" | "aten._softmax.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(-1))?;
            let out_dt = if target == "aten.softmax.int" {
                ctx.opt_dtype_arg("dtype", 2)?
            } else {
                None
            };
            let work = match out_dt {
                Some(dt) => ctx.builder.cast(x, dt),
                None => x,
            };
            Ok(vec![ctx.builder.softmax(work, dim)])
        }
        "aten.log_softmax.int" | "aten._log_softmax.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, Some(-1))?;
            let out_dt = if target == "aten.log_softmax.int" {
                ctx.opt_dtype_arg("dtype", 2)?
            } else {
                None
            };
            let work = match out_dt {
                Some(dt) => ctx.builder.cast(x, dt),
                None => x,
            };
            Ok(vec![ctx.builder.log_softmax(work, dim)])
        }
        "aten.dropout.default" => {
            let x = ctx.tensor_arg("input", 0)?;
            let p = ctx.float_arg("p", 1, Some(0.5))?;
            let train = ctx.bool_arg("train", 2, Some(false))?;
            if !train || p == 0.0 {
                Ok(vec![ctx.builder.identity(x)])
            } else {
                let ratio = ctx.builder.const_f32(p as f32);
                let mode = ctx.builder.const_bool(true);
                let dt = ctx.builder.dtype(x);
                let outs = ctx.builder.emit(
                    "Dropout",
                    vec![Some(x), Some(ratio), Some(mode)],
                    &[dt, DataType::Bool],
                    Vec::new(),
                );
                Ok(vec![outs[0]])
            }
        }
        "aten.native_dropout.default" => {
            let x = ctx.tensor_arg("input", 0)?;
            let p = ctx.float_arg("p", 1, Some(0.5))?;
            let train = ctx.bool_arg("train", 2, Some(false))?;
            if !train || p == 0.0 {
                let y = ctx.builder.identity(x);
                let shape = ctx.builder.shape(x, None, None);
                let mask = ctx.builder.constant_of_shape(shape, 1.0, DataType::Bool)?;
                Ok(vec![y, mask])
            } else {
                let ratio = ctx.builder.const_f32(p as f32);
                let mode = ctx.builder.const_bool(true);
                let dt = ctx.builder.dtype(x);
                Ok(ctx.builder.emit(
                    "Dropout",
                    vec![Some(x), Some(ratio), Some(mode)],
                    &[dt, DataType::Bool],
                    Vec::new(),
                ))
            }
        }
        "aten.linear.default" => {
            let input = ctx.tensor_arg("input", 0)?;
            let weight = ctx.tensor_arg("weight", 1)?;
            let bias = ctx.opt_tensor_arg("bias", 2)?;
            let dt = ctx.builder.dtype(input);
            let w = ctx.builder.cast(weight, dt);
            let w_t = ctx.builder.transpose(w, vec![1, 0]);
            let mm = ctx.builder.matmul(input, w_t);
            let out = match bias {
                Some(b) => {
                    let b = ctx.builder.cast(b, dt);
                    ctx.builder.add(mm, b)
                }
                None => mm,
            };
            Ok(vec![out])
        }
        "aten.avg_pool1d.default" | "aten.avg_pool2d.default" | "aten.avg_pool3d.default" => {
            let spatial = if target.contains("1d") {
                1
            } else if target.contains("2d") {
                2
            } else {
                3
            };
            let x = ctx.tensor_arg("self", 0)?;
            let kernel = ctx
                .opt_ints_arg("kernel_size", 1)?
                .ok_or_else(|| ctx.err("avg_pool requires kernel_size"))?;
            let stride = ctx.opt_ints_arg("stride", 2)?.unwrap_or_default();
            let padding = ctx.opt_ints_arg("padding", 3)?.unwrap_or_default();
            let ceil_mode = ctx.bool_arg("ceil_mode", 4, Some(false))?;
            let count_include_pad = ctx.bool_arg("count_include_pad", 5, Some(true))?;
            let kernel_shape = expand_n(&kernel, spatial, 1);
            let strides = if stride.is_empty() {
                kernel_shape.clone()
            } else {
                expand_n(&stride, spatial, 1)
            };
            let pad_half = expand_n(&padding, spatial, 0);
            let mut pads = pad_half.clone();
            pads.extend_from_slice(&pad_half);
            let unbatched = ctx.builder.rank(x) == Some(spatial + 1);
            let inp = if unbatched {
                ctx.builder.unsqueeze(x, &[0])
            } else {
                x
            };
            let dt = ctx.builder.dtype(inp);
            let mut out = ctx.builder.emit1(
                "AveragePool",
                vec![Some(inp)],
                dt,
                vec![
                    ("kernel_shape", Attribute::Ints(kernel_shape)),
                    ("strides", Attribute::Ints(strides)),
                    ("pads", Attribute::Ints(pads)),
                    ("ceil_mode", Attribute::Int(i64::from(ceil_mode))),
                    (
                        "count_include_pad",
                        Attribute::Int(i64::from(count_include_pad)),
                    ),
                ],
            );
            if unbatched {
                let z = ctx.builder.const_i64_vec(&[0]);
                out = ctx.builder.squeeze(out, Some(z));
            }
            Ok(vec![out])
        }
        "aten.max_pool1d.default"
        | "aten.max_pool2d.default"
        | "aten.max_pool3d.default"
        | "aten.max_pool2d_with_indices.default"
        | "aten.max_pool3d_with_indices.default" => {
            let spatial = if target.contains("1d") {
                1
            } else if target.contains("2d") {
                2
            } else {
                3
            };
            let with_indices = target.contains("with_indices");
            let x = ctx.tensor_arg("self", 0)?;
            let kernel = ctx
                .opt_ints_arg("kernel_size", 1)?
                .ok_or_else(|| ctx.err("max_pool requires kernel_size"))?;
            let stride = ctx.opt_ints_arg("stride", 2)?.unwrap_or_default();
            let padding = ctx.opt_ints_arg("padding", 3)?.unwrap_or_default();
            let dilation = ctx.opt_ints_arg("dilation", 4)?.unwrap_or_default();
            let ceil_mode = ctx.bool_arg("ceil_mode", 5, Some(false))?;
            let kernel_shape = expand_n(&kernel, spatial, 1);
            let strides = if stride.is_empty() {
                kernel_shape.clone()
            } else {
                expand_n(&stride, spatial, 1)
            };
            let pad_half = expand_n(&padding, spatial, 0);
            let mut pads = pad_half.clone();
            pads.extend_from_slice(&pad_half);
            let dilations = expand_n(&dilation, spatial, 1);
            let unbatched = ctx.builder.rank(x) == Some(spatial + 1);
            let inp = if unbatched {
                ctx.builder.unsqueeze(x, &[0])
            } else {
                x
            };
            let dt = ctx.builder.dtype(inp);
            let out_dtypes = if with_indices {
                vec![dt, DataType::Int64]
            } else {
                vec![dt]
            };
            let mut outs = ctx.builder.emit(
                "MaxPool",
                vec![Some(inp)],
                &out_dtypes,
                vec![
                    ("kernel_shape", Attribute::Ints(kernel_shape)),
                    ("strides", Attribute::Ints(strides)),
                    ("pads", Attribute::Ints(pads)),
                    ("dilations", Attribute::Ints(dilations)),
                    ("ceil_mode", Attribute::Int(i64::from(ceil_mode))),
                ],
            );
            if unbatched {
                let z = ctx.builder.const_i64_vec(&[0]);
                for v in &mut outs {
                    *v = ctx.builder.squeeze(*v, Some(z));
                }
            }
            Ok(outs)
        }
        "aten.adaptive_avg_pool1d.default"
        | "aten.adaptive_avg_pool2d.default"
        | "aten.adaptive_avg_pool3d.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let out_size = ctx
                .opt_ints_arg("output_size", 1)?
                .unwrap_or_else(|| vec![1]);
            if out_size.iter().all(|&s| s == 1) {
                let dt = ctx.builder.dtype(x);
                let out = ctx
                    .builder
                    .emit1("GlobalAveragePool", vec![Some(x)], dt, Vec::new());
                Ok(vec![out])
            } else {
                Err(ctx.err(format!(
                    "adaptive_avg_pool with non-unit output_size {out_size:?} is only supported for global (1x1) pooling in Phase 1"
                )))
            }
        }
        "aten.pad.default"
        | "aten.constant_pad_nd.default"
        | "aten.reflection_pad1d.default"
        | "aten.reflection_pad2d.default"
        | "aten.reflection_pad3d.default"
        | "aten.replication_pad1d.default"
        | "aten.replication_pad2d.default"
        | "aten.replication_pad3d.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let pad = ctx
                .opt_ints_arg("pad", 1)?
                .ok_or_else(|| ctx.err("pad requires integer pad list"))?;
            let mode = match target {
                "aten.pad.default" => match ctx.opt_str_arg("mode", 2)?.unwrap_or("constant") {
                    "constant" => "constant",
                    "reflect" => "reflect",
                    "replicate" => "edge",
                    "circular" => "wrap",
                    other => return Err(ctx.err(format!("unsupported pad mode '{other}'"))),
                },
                "aten.constant_pad_nd.default" => "constant",
                t if t.starts_with("aten.reflection_pad") => "reflect",
                _ => "edge",
            };
            let fill_val = if target == "aten.pad.default" {
                ctx.opt_float_arg("value", 3)?
            } else if target == "aten.constant_pad_nd.default" {
                ctx.opt_float_arg("value", 2)?
            } else {
                None
            };
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("pad requires known input tensor rank"))?;
            // PyTorch pad order: [left_last, right_last, left_second_last, right_second_last, ...]
            // ONNX pads order: [begin_0, ..., begin_{R-1}, end_0, ..., end_{R-1}]
            let mut begins = vec![0i64; rank];
            let mut ends = vec![0i64; rank];
            let num_padded_axes = pad.len() / 2;
            for i in 0..num_padded_axes {
                let axis = rank - 1 - i;
                begins[axis] = pad[2 * i];
                ends[axis] = pad[2 * i + 1];
            }
            let mut onnx_pads = begins;
            onnx_pads.extend(ends);
            let pads_val = ctx.builder.const_i64_vec(&onnx_pads);
            let dt = ctx.builder.dtype(x);
            let mut inputs = vec![Some(x), Some(pads_val)];
            if mode == "constant" {
                let c = ctx.builder.const_scalar(fill_val.unwrap_or(0.0), dt)?;
                inputs.push(Some(c));
            }
            let out = ctx.builder.emit1(
                "Pad",
                inputs,
                dt,
                vec![("mode", Attribute::String(mode.as_bytes().to_vec()))],
            );
            Ok(vec![out])
        }
        t if t.starts_with("aten.upsample_") => emit_upsample(ctx, target),
        "aten.scaled_dot_product_attention.default"
        | "aten._scaled_dot_product_flash_attention.default"
        | "aten._scaled_dot_product_flash_attention_for_cpu.default"
        | "aten._scaled_dot_product_efficient_attention.default" => emit_sdpa(ctx, target),
        "aten.pixel_shuffle.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let r = ctx.int_arg("upscale_factor", 1, None)?;
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1(
                "DepthToSpace",
                vec![Some(x)],
                dt,
                vec![
                    ("blocksize", Attribute::Int(r)),
                    ("mode", Attribute::String(b"CRD".to_vec())),
                ],
            );
            Ok(vec![out])
        }
        "aten.pixel_unshuffle.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let r = ctx.int_arg("downscale_factor", 1, None)?;
            let dt = ctx.builder.dtype(x);
            let out = ctx.builder.emit1(
                "SpaceToDepth",
                vec![Some(x)],
                dt,
                vec![("blocksize", Attribute::Int(r))],
            );
            Ok(vec![out])
        }
        "aten.mse_loss.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let y = ctx.tensor_arg("target", 1)?;
            let reduction = ctx.int_arg("reduction", 2, Some(1))?;
            let y = ctx.builder.cast_like(y, x);
            let diff = ctx.builder.sub(x, y);
            let sq = ctx.builder.mul(diff, diff);
            let out = match reduction {
                0 => sq,
                1 => ctx.builder.reduce("ReduceMean", sq, None, false, false),
                2 => ctx.builder.reduce("ReduceSum", sq, None, false, false),
                other => return Err(ctx.err(format!("unsupported mse_loss reduction {other}"))),
            };
            Ok(vec![out])
        }
        "aten.binary_cross_entropy_with_logits.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let y = ctx.tensor_arg("target", 1)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let pos_weight = ctx.opt_tensor_arg("pos_weight", 3)?;
            let reduction = ctx.int_arg("reduction", 4, Some(1))?;
            let dt = ctx.builder.dtype(x);
            let y = ctx.builder.cast(y, dt);
            let zero = ctx.builder.const_scalar(0.0, dt)?;
            let one = ctx.builder.const_scalar(1.0, dt)?;
            // Stable BCE: max(x, 0) - x*y + log(1 + exp(-|x|))
            let max_x = ctx.builder.max2(x, zero);
            let abs_x = ctx.builder.abs(x);
            let neg_abs = ctx.builder.neg(abs_x);
            let exp_neg = ctx.builder.exp(neg_abs);
            let one_plus_exp = ctx.builder.add(one, exp_neg);
            let log_term = ctx.builder.log(one_plus_exp);
            let mut loss = if let Some(pw) = pos_weight {
                let pw = ctx.builder.cast(pw, dt);
                let pw_minus_1 = ctx.builder.sub(pw, one);
                let pw_y = ctx.builder.mul(pw_minus_1, y);
                let log_w = ctx.builder.add(pw_y, one);
                let one_minus_y = ctx.builder.sub(one, y);
                let part1 = ctx.builder.mul(one_minus_y, x);
                let neg_x = ctx.builder.neg(x);
                let max_neg_x = ctx.builder.max2(neg_x, zero);
                let neg_m = ctx.builder.neg(max_neg_x);
                let exp1 = ctx.builder.exp(neg_m);
                let diff_m = ctx.builder.sub(neg_x, max_neg_x);
                let exp2 = ctx.builder.exp(diff_m);
                let sum_exp = ctx.builder.add(exp1, exp2);
                let log_sum = ctx.builder.log(sum_exp);
                let term = ctx.builder.add(log_sum, max_neg_x);
                let weighted = ctx.builder.mul(log_w, term);
                ctx.builder.add(part1, weighted)
            } else {
                let xy = ctx.builder.mul(x, y);
                let diff = ctx.builder.sub(max_x, xy);
                ctx.builder.add(diff, log_term)
            };
            if let Some(w) = weight {
                let w = ctx.builder.cast(w, dt);
                loss = ctx.builder.mul(loss, w);
            }
            let out = match reduction {
                0 => loss,
                1 => ctx.builder.reduce("ReduceMean", loss, None, false, false),
                2 => ctx.builder.reduce("ReduceSum", loss, None, false, false),
                other => {
                    return Err(ctx.err(format!("unsupported bce_with_logits reduction {other}")));
                }
            };
            Ok(vec![out])
        }
        "aten.cross_entropy_loss.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let target_t = ctx.tensor_arg("target", 1)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let reduction = ctx.int_arg("reduction", 3, Some(1))?;
            let ignore_index = ctx.int_arg("ignore_index", 4, Some(-100))?;
            let dt = ctx.builder.dtype(x);
            let red_str = match reduction {
                0 => "none",
                1 => "mean",
                2 => "sum",
                other => {
                    return Err(
                        ctx.err(format!("unsupported cross_entropy_loss reduction {other}"))
                    );
                }
            };
            let mut inputs = vec![Some(x), Some(target_t)];
            if let Some(w) = weight {
                inputs.push(Some(ctx.builder.cast(w, dt)));
            }
            let outs = ctx.builder.emit(
                "SoftmaxCrossEntropyLoss",
                inputs,
                &[dt],
                vec![
                    ("reduction", Attribute::String(red_str.as_bytes().to_vec())),
                    ("ignore_index", Attribute::Int(ignore_index)),
                ],
            );
            Ok(vec![outs[0]])
        }
        "aten.nll_loss.default" | "aten.nll_loss_forward.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let target_t = ctx.tensor_arg("target", 1)?;
            let weight = ctx.opt_tensor_arg("weight", 2)?;
            let reduction = ctx.int_arg("reduction", 3, Some(1))?;
            let ignore_index = ctx.int_arg("ignore_index", 4, Some(-100))?;
            let dt = ctx.builder.dtype(x);
            let red_str = match reduction {
                0 => "none",
                1 => "mean",
                2 => "sum",
                other => return Err(ctx.err(format!("unsupported nll_loss reduction {other}"))),
            };
            let mut inputs = vec![Some(x), Some(target_t)];
            if let Some(w) = weight {
                inputs.push(Some(ctx.builder.cast(w, dt)));
            }
            let loss = ctx.builder.emit1(
                "NegativeLogLikelihoodLoss",
                inputs,
                dt,
                vec![
                    ("reduction", Attribute::String(red_str.as_bytes().to_vec())),
                    ("ignore_index", Attribute::Int(ignore_index)),
                ],
            );
            if target == "aten.nll_loss_forward.default" {
                let total_w = ctx.builder.const_scalar(1.0, dt)?;
                Ok(vec![loss, total_w])
            } else {
                Ok(vec![loss])
            }
        }
        _ => unreachable!(),
    }
}

fn expand_n(vals: &[i64], n: usize, default: i64) -> Vec<i64> {
    if vals.is_empty() {
        vec![default; n]
    } else if vals.len() == 1 {
        vec![vals[0]; n]
    } else {
        vals.to_vec()
    }
}

fn emit_upsample(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dt = ctx.builder.dtype(x);
    let mode = if target.contains("nearest") {
        "nearest"
    } else if target.contains("bicubic") {
        "cubic"
    } else {
        "linear"
    };
    let align_corners = if target.contains("nearest") {
        false
    } else {
        ctx.bool_arg("align_corners", 2, Some(false))?
    };
    let coord_mode = if mode == "nearest" {
        "asymmetric"
    } else if align_corners {
        "align_corners"
    } else {
        "pytorch_half_pixel"
    };

    let output_size = ctx.opt_ints_arg("output_size", 1)?;
    let scale_factors = ctx.opt_floats_arg("scale_factors", 3).ok().flatten();

    let (scales_opt, sizes_opt) = if let Some(out_spatial) = output_size {
        let prefix = ctx.builder.shape(x, Some(0), Some(2));
        let sp = ctx.builder.const_i64_vec(&out_spatial);
        let full = ctx.builder.concat(&[prefix, sp], 0);
        (None, Some(full))
    } else if let Some(sf) = scale_factors {
        let mut full = vec![1.0f32, 1.0f32];
        for v in sf {
            full.push(v as f32);
        }
        (Some(ctx.builder.const_f32_vec(&full)), None)
    } else {
        return Err(ctx.err("upsample requires either output_size or scale_factors"));
    };

    let inputs = match (scales_opt, sizes_opt) {
        (Some(sc), None) => vec![Some(x), None, Some(sc)],
        (None, Some(sz)) => vec![Some(x), None, None, Some(sz)],
        _ => unreachable!(),
    };
    let out = ctx.builder.emit1(
        "Resize",
        inputs,
        dt,
        vec![
            ("mode", Attribute::String(mode.as_bytes().to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(coord_mode.as_bytes().to_vec()),
            ),
        ],
    );
    Ok(vec![out])
}

#[allow(clippy::too_many_arguments)]
fn can_use_native_attention_4d(
    ctx: &LoweringCtx<'_, '_>,
    q: ValueId,
    k: ValueId,
    v: ValueId,
    attn_mask: Option<ValueId>,
    dropout_p: f64,
    scale: Option<f64>,
    enable_gqa: bool,
    need_logsumexp: bool,
) -> bool {
    // Route zero, negative, and non-finite `scale` away from native `Attention` (the native CPU
    // kernel treats `scale == 0` as "use default scale" and uses `sqrt(scale)`).
    if need_logsumexp || dropout_p != 0.0 || scale.is_some_and(|s| !(s > 0.0 && s.is_finite())) {
        return false;
    }
    let (Some(qs), Some(ks), Some(vs)) = (
        ctx.builder.known_shape(q),
        ctx.builder.known_shape(k),
        ctx.builder.known_shape(v),
    ) else {
        return false;
    };
    if qs.len() != 4 || ks.len() != 4 || vs.len() != 4 {
        return false;
    }
    // ONNX Attention requires matching batch sizes (no batch broadcasting) and matching K/V sequence lengths.
    if qs[0] != ks[0] || ks[0] != vs[0] {
        return false;
    }
    if ks[2] != vs[2] {
        return false;
    }
    if qs[3] != ks[3] {
        return false;
    }
    // Head geometry: K and V must have identical head counts; Q heads must match (MHA) or be a
    // positive multiple of KV heads (GQA/MQA when enable_gqa=true).
    if ks[1] != vs[1] {
        return false;
    }
    match (qs[1].as_static(), ks[1].as_static()) {
        (Some(qh), Some(kvh)) => {
            if kvh == 0 || qh == 0 {
                return false;
            }
            if enable_gqa {
                if qh < kvh || qh % kvh != 0 {
                    return false;
                }
            } else if qh != kvh {
                return false;
            }
        }
        _ => {
            if !enable_gqa && qs[1] != ks[1] {
                return false;
            }
        }
    }
    if let Some(mask) = attn_mask
        && ctx.builder.rank(mask).is_some_and(|r| r > 4)
    {
        return false;
    }
    true
}

fn emit_sdpa(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let q = ctx.tensor_arg("query", 0)?;
    let k = ctx.tensor_arg("key", 1)?;
    let v = ctx.tensor_arg("value", 2)?;
    let is_flash_family = target != "aten.scaled_dot_product_attention.default";
    let is_cpu_flash = target == "aten._scaled_dot_product_flash_attention_for_cpu.default";
    let is_efficient_attn = target == "aten._scaled_dot_product_efficient_attention.default";

    let (attn_mask, dropout_p, is_causal, scale, enable_gqa) = match target {
        "aten.scaled_dot_product_attention.default" => (
            ctx.opt_tensor_arg("attn_mask", 3)?,
            ctx.float_arg("dropout_p", 4, Some(0.0))?,
            ctx.bool_arg("is_causal", 5, Some(false))?,
            ctx.opt_float_arg("scale", 6)?,
            ctx.bool_arg("enable_gqa", 7, Some(false))?,
        ),
        // Schema: (query, key, value, attn_bias, compute_log_sumexp, dropout_p=0., is_causal=False, *, scale=None)
        "aten._scaled_dot_product_efficient_attention.default" => (
            ctx.opt_tensor_arg("attn_bias", 3)?,
            ctx.float_arg("dropout_p", 5, Some(0.0))?,
            ctx.bool_arg("is_causal", 6, Some(false))?,
            ctx.opt_float_arg("scale", 7)?,
            false,
        ),
        // Schema: (query, key, value, dropout_p=0., is_causal=False, *, attn_mask=None, scale=None)
        "aten._scaled_dot_product_flash_attention_for_cpu.default" => (
            ctx.opt_tensor_arg("attn_mask", 5)?,
            ctx.float_arg("dropout_p", 3, Some(0.0))?,
            ctx.bool_arg("is_causal", 4, Some(false))?,
            ctx.opt_float_arg("scale", 6)?,
            false,
        ),
        // Schema: (query, key, value, dropout_p=0., is_causal=False, return_debug_mask=False, *, scale=None)
        "aten._scaled_dot_product_flash_attention.default" => (
            None,
            ctx.float_arg("dropout_p", 3, Some(0.0))?,
            ctx.bool_arg("is_causal", 4, Some(false))?,
            ctx.opt_float_arg("scale", 6)?,
            false,
        ),
        _ => unreachable!(),
    };

    if is_flash_family {
        // Output 0 = attention output, Output 1 = logsumexp; reject any LIVE aux output at index >= 2
        // (e.g. philox RNG state, cum_seq, debug_attn_mask) using true graph liveness so dead
        // named-tuple slots from normal `flash_attention(...)[0]` exports are cleanly skipped.
        for idx in 2..ctx.node.outputs.len() {
            if ctx.output_slot_is_live(idx) {
                return Err(ctx.err(format!(
                    "auxiliary output slot #{idx} of '{target}' is live/consumed, which is not supported \
                     in ONNX inference lowering; export in eval/inference mode or use `F.scaled_dot_product_attention`"
                )));
            }
        }
    }
    if is_efficient_attn && ctx.output_slot_is_live(1) {
        return Err(ctx.err(
            "live `logsumexp` output (slot #1) of 'aten._scaled_dot_product_efficient_attention.default' \
             is not supported in ONNX inference lowering because its CUDA layout depends on \
             `compute_log_sumexp` and 32-element sequence padding; export in eval/inference mode \
             or use `F.scaled_dot_product_attention`",
        ));
    }
    let need_logsumexp = is_flash_family && ctx.output_slot_is_live(1);
    let dt = ctx.builder.dtype(q);

    // Emit ONNX opset 23+ native `Attention` directly for eligible 4D zero-dropout MHA/GQA/MQA
    // (without repeating K/V for GQA).
    if can_use_native_attention_4d(
        ctx,
        q,
        k,
        v,
        attn_mask,
        dropout_p,
        scale,
        enable_gqa,
        need_logsumexp,
    ) {
        let mut attrs = vec![("is_causal", Attribute::Int(i64::from(is_causal)))];
        if let Some(sc) = scale {
            attrs.push(("scale", Attribute::Float(sc as f32)));
        }
        let mut inputs = vec![Some(q), Some(k), Some(v)];
        if let Some(mask) = attn_mask {
            inputs.push(Some(mask));
        }
        let y = ctx.builder.emit1("Attention", inputs, dt, attrs);
        return Ok(vec![y]);
    }

    // Rank-polymorphic / dropout / zero-or-negative-scale / batch-broadcast / live-logsumexp
    // fallback. Compute scores & softmax in opmath precision (`Float32` for `Float16`/`BFloat16`)
    // and split `sqrt(abs(scale))` across Q and K (applying any sign to Q) so large Q * tiny K
    // with large scale avoids intermediate overflow while preserving negative/zero scales.
    let compute_dt = if matches!(dt, DataType::Float16 | DataType::BFloat16) {
        DataType::Float32
    } else {
        dt
    };
    let (k_eff, v_eff) = if enable_gqa {
        (repeat_kv_gqa(ctx, q, k), repeat_kv_gqa(ctx, q, v))
    } else {
        (k, v)
    };
    let q_c = ctx.builder.cast(q, compute_dt);
    let k_c = ctx.builder.cast(k_eff, compute_dt);
    let v_c = ctx.builder.cast(v_eff, compute_dt);

    let (q_scale, k_scale) = match scale {
        Some(sc) => {
            let mag = sc.abs().sqrt();
            let q_factor = if sc < 0.0 { -mag } else { mag };
            (
                ctx.builder.const_scalar(q_factor, compute_dt)?,
                ctx.builder.const_scalar(mag, compute_dt)?,
            )
        }
        None => {
            let q_shape = ctx.builder.shape(q_c, None, None);
            let neg_one = ctx.builder.const_i64(-1);
            let head_dim = ctx.builder.gather(q_shape, neg_one, 0);
            let head_dim_f = ctx.builder.cast(head_dim, compute_dt);
            let one = ctx.builder.const_scalar(1.0, compute_dt)?;
            let sq = ctx.builder.sqrt(head_dim_f);
            let fourth = ctx.builder.sqrt(sq);
            let half_scale = ctx.builder.div(one, fourth);
            (half_scale, half_scale)
        }
    };

    let q_scaled = ctx.builder.mul(q_c, q_scale);
    let k_scaled = ctx.builder.mul(k_c, k_scale);
    let k_t = transpose_last_two(ctx, k_scaled);
    let mut scores = ctx.builder.matmul(q_scaled, k_t);

    if is_causal {
        let l = ctx.builder.shape(q_c, Some(-2), Some(-1));
        let s = ctx.builder.shape(k_c, Some(-2), Some(-1));
        let ls = ctx.builder.concat(&[l, s], 0);
        let ones = ctx.builder.constant_of_shape(ls, 1.0, DataType::Float32)?;
        let tril = ctx.builder.trilu(ones, None, false);
        let zero_f = ctx.builder.const_f32(0.0);
        let neg_inf = ctx.builder.const_f32(f32::NEG_INFINITY);
        let eq_zero = ctx.builder.equal(tril, zero_f);
        let causal_mask = ctx.builder.where_op(eq_zero, neg_inf, zero_f);
        let causal_mask = ctx.builder.cast(causal_mask, compute_dt);
        scores = ctx.builder.add(scores, causal_mask);
    }
    if let Some(mask) = attn_mask {
        let additive_mask = if ctx.builder.dtype(mask) == DataType::Bool {
            let zero = ctx.builder.const_scalar(0.0, compute_dt)?;
            let neg_inf = ctx.builder.const_scalar(f64::NEG_INFINITY, compute_dt)?;
            ctx.builder.where_op(mask, zero, neg_inf)
        } else {
            ctx.builder.cast(mask, compute_dt)
        };
        scores = ctx.builder.add(scores, additive_mask);
    }

    // Explicitly identify fully-masked rows (every entry is -inf) so Softmax never yields NaN
    // and CPU flash `logsumexp` follows PyTorch's zeroing convention on all-masked rows.
    let last_ax = ctx.builder.const_i64_vec(&[-1]);
    let row_max = ctx
        .builder
        .reduce("ReduceMax", scores, Some(last_ax), true, false);
    let neg_inf_c = ctx.builder.const_scalar(f64::NEG_INFINITY, compute_dt)?;
    let zero_c = ctx.builder.const_scalar(0.0, compute_dt)?;
    let all_masked = ctx.builder.equal(row_max, neg_inf_c);

    let lse_opt = if need_logsumexp {
        let lse_raw = ctx
            .builder
            .reduce("ReduceLogSumExp", scores, Some(last_ax), false, false);
        let lse_masked = if is_cpu_flash {
            let all_masked_sq = ctx.builder.squeeze(all_masked, Some(last_ax));
            ctx.builder.where_op(all_masked_sq, zero_c, lse_raw)
        } else {
            lse_raw
        };
        let lse_dt = ctx
            .node
            .outputs
            .get(1)
            .and_then(|a| a.as_tensor_name())
            .and_then(|name| ctx.fx_tensor_values.get(name))
            .and_then(|meta| meta.dtype.to_onnx_storage_dtype("sdpa logsumexp").ok())
            .unwrap_or(DataType::Float32);
        Some(ctx.builder.cast(lse_masked, lse_dt))
    } else {
        None
    };

    let safe_scores = ctx.builder.where_op(all_masked, zero_c, scores);
    let weights_raw = ctx.builder.softmax(safe_scores, -1);
    let mut weights = ctx.builder.where_op(all_masked, zero_c, weights_raw);

    if dropout_p > 0.0 {
        let ratio = ctx.builder.const_f32(dropout_p as f32);
        let mode = ctx.builder.const_bool(true);
        weights = ctx.builder.emit(
            "Dropout",
            vec![Some(weights), Some(ratio), Some(mode)],
            &[compute_dt, DataType::Bool],
            Vec::new(),
        )[0];
    }
    let y_c = ctx.builder.matmul(weights, v_c);
    let y = ctx.builder.cast(y_c, dt);
    Ok(match lse_opt {
        Some(lse) => vec![y, lse],
        None => vec![y],
    })
}

fn transpose_last_two(ctx: &mut LoweringCtx<'_, '_>, x: ValueId) -> ValueId {
    if let Some(rank) = ctx.builder.rank(x)
        && rank >= 2
    {
        let mut perm: Vec<i64> = (0..rank as i64).collect();
        perm.swap(rank - 2, rank - 1);
        return ctx.builder.transpose(x, perm);
    }
    let first = ctx.builder.shape(x, None, Some(-2));
    let d1 = ctx.builder.shape(x, Some(-2), Some(-1));
    let d2 = ctx.builder.shape(x, Some(-1), None);
    let neg_one = ctx.builder.const_i64_vec(&[-1]);
    let flat_shape = ctx.builder.concat(&[neg_one, d1, d2], 0);
    let flat = ctx.builder.reshape(x, flat_shape, false);
    let flat_t = ctx.builder.transpose(flat, vec![0, 2, 1]);
    let out_shape = ctx.builder.concat(&[first, d2, d1], 0);
    ctx.builder.reshape(flat_t, out_shape, false)
}

fn repeat_kv_gqa(ctx: &mut LoweringCtx<'_, '_>, q: ValueId, kv: ValueId) -> ValueId {
    let q_heads = ctx.builder.shape(q, Some(-3), Some(-2));
    let prefix = ctx.builder.shape(kv, None, Some(-3));
    let kv_heads = ctx.builder.shape(kv, Some(-3), Some(-2));
    let tail = ctx.builder.shape(kv, Some(-2), None);
    let repeats = ctx.builder.div(q_heads, kv_heads);
    let unsqueezed = ctx.builder.unsqueeze(kv, &[-3]);
    let exp_shape = ctx.builder.concat(&[prefix, kv_heads, repeats, tail], 0);
    let expanded = ctx.builder.expand(unsqueezed, exp_shape);
    let out_shape = ctx.builder.concat(&[prefix, q_heads, tail], 0);
    ctx.builder.reshape(expanded, out_shape, true)
}
