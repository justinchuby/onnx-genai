//! Lowering for residual ATen operators using ONNX opset 29 native ops (`BitCast`,
//! `LogCumSumExp`, `Unique`, `CenterCropPad`, `com.microsoft::CDist`, `Det`, `STFT`,
//! `Compress`, `TopK`, `ScatterElements`, `ScatterND`, etc.).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx, ScalarOrTensor};
use crate::promotion::PromotionKind;

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // BitCast & bit-level float ops (opset 26+)
        "aten.view.dtype"
            | "aten.signbit.default"
            | "aten.nextafter.default"
            | "aten.copysign.Tensor"
            | "aten.copysign.Scalar"
            // Cumulative / scan ops (opset 29+)
            | "aten.logcumsumexp.default"
            // Pairwise distance (com.microsoft::CDist + general Lp)
            | "aten._cdist_forward.default"
            | "aten.cdist.default"
            // Unique & consecutive unique
            | "aten._unique.default"
            | "aten._unique2.default"
            | "aten.unique_dim.default"
            | "aten.unique_consecutive.default"
            // CenterCropPad
            | "torchvision.center_crop.default"
            | "aten.center_crop_pad.default"
            // Diagonal & trace
            | "aten.diag.default"
            | "aten.diagonal.default"
            | "aten.diagonal_copy.default"
            | "aten.diag_embed.default"
            | "aten.trace.default"
            // Search & histogram & counting
            | "aten.bucketize.Tensor"
            | "aten.bucketize.Scalar"
            | "aten.searchsorted.Tensor"
            | "aten.searchsorted.Scalar"
            | "aten.bincount.default"
            | "aten.histc.default"
            // Order statistics
            | "aten.kthvalue.default"
            | "aten.median.default"
            | "aten.median.dim"
            | "aten.nanmedian.default"
            | "aten.nanmedian.dim"
            | "aten.mode.default"
            | "aten.argsort.default"
            | "aten.argsort.stable"
            // Elementwise math
            | "aten.hypot.default"
            | "aten.heaviside.default"
            | "aten.fmax.default"
            | "aten.fmin.default"
            // Residual ops from torch-onnx residual.py
            | "aten.allclose.default"
            | "aten.isclose.default"
            | "aten.equal.default"
            | "aten.bilinear.default"
            | "aten.complex.default"
            | "aten.polar.default"
            | "aten.linalg_cross.default"
            | "aten.cross.default"
            | "aten.rrelu_with_noise_functional.default"
            | "aten._grouped_mm.default"
            | "aten.is_nonzero.default"
            | "aten.det.default"
            | "aten.linalg_det.default"
            | "aten.logdet.default"
            | "aten.stft.default"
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
        "aten.view.dtype" => lower_view_dtype(ctx),
        "aten.signbit.default" => lower_signbit(ctx),
        "aten.nextafter.default" => lower_nextafter(ctx),
        "aten.copysign.Tensor" | "aten.copysign.Scalar" => lower_copysign(ctx),
        "aten.logcumsumexp.default" => lower_logcumsumexp(ctx),
        "aten._cdist_forward.default" | "aten.cdist.default" => lower_cdist(ctx),
        "aten._unique.default" => lower_unique(ctx, false, false, false),
        "aten._unique2.default" => lower_unique(ctx, true, false, false),
        "aten.unique_dim.default" => lower_unique(ctx, true, true, false),
        "aten.unique_consecutive.default" => lower_unique_consecutive(ctx),
        "torchvision.center_crop.default" | "aten.center_crop_pad.default" => {
            lower_center_crop_pad(ctx)
        }
        "aten.diag.default" => lower_diag(ctx),
        "aten.diagonal.default" | "aten.diagonal_copy.default" => lower_diagonal(ctx),
        "aten.diag_embed.default" => lower_diag_embed(ctx),
        "aten.trace.default" => lower_trace(ctx),
        "aten.bucketize.Tensor" | "aten.bucketize.Scalar" => lower_bucketize(ctx),
        "aten.searchsorted.Tensor" | "aten.searchsorted.Scalar" => lower_searchsorted(ctx),
        "aten.bincount.default" => lower_bincount(ctx),
        "aten.histc.default" => lower_histc(ctx),
        "aten.kthvalue.default" => lower_kthvalue(ctx),
        "aten.median.default" => lower_median_all(ctx, false),
        "aten.median.dim" => lower_median_dim(ctx, false),
        "aten.nanmedian.default" => lower_median_all(ctx, true),
        "aten.nanmedian.dim" => lower_median_dim(ctx, true),
        "aten.mode.default" => lower_mode(ctx),
        "aten.argsort.default" | "aten.argsort.stable" => lower_argsort(ctx, target),
        "aten.hypot.default" => lower_hypot(ctx),
        "aten.heaviside.default" => lower_heaviside(ctx),
        "aten.fmax.default" => lower_fminmax(ctx, true),
        "aten.fmin.default" => lower_fminmax(ctx, false),
        "aten.allclose.default" => lower_isclose(ctx, true),
        "aten.isclose.default" => lower_isclose(ctx, false),
        "aten.equal.default" => lower_equal(ctx),
        "aten.bilinear.default" => lower_bilinear(ctx),
        "aten.complex.default" => lower_complex(ctx),
        "aten.polar.default" => lower_polar(ctx),
        "aten.linalg_cross.default" | "aten.cross.default" => lower_cross(ctx),
        "aten.rrelu_with_noise_functional.default" => lower_rrelu_with_noise(ctx),
        "aten._grouped_mm.default" => lower_grouped_mm(ctx),
        "aten.is_nonzero.default" => lower_is_nonzero(ctx),
        "aten.det.default" | "aten.linalg_det.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "Det",
                vec![Some(x)],
                dt,
                Vec::new(),
            )])
        }
        "aten.logdet.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            let det = ctx.builder.emit1("Det", vec![Some(x)], dt, Vec::new());
            Ok(vec![ctx.builder.log(det)])
        }
        "aten.stft.default" => lower_stft(ctx),
        _ => unreachable!(),
    }
}

fn signed_int_of_same_width(dt: DataType) -> Option<DataType> {
    Some(match dt {
        DataType::Float16 | DataType::BFloat16 => DataType::Int16,
        DataType::Float32 => DataType::Int32,
        DataType::Float64 => DataType::Int64,
        _ => return None,
    })
}

fn is_unsigned_int(dt: DataType) -> bool {
    matches!(
        dt,
        DataType::Uint8 | DataType::Uint16 | DataType::Uint32 | DataType::Uint64
    )
}

fn is_signed_int(dt: DataType) -> bool {
    matches!(
        dt,
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
    )
}

/// Lower `aten.view.dtype(self, dtype)` -> opset 26 native `BitCast`.
fn lower_view_dtype(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let target = ctx
        .opt_dtype_arg("dtype", 1)?
        .ok_or_else(|| ctx.err("aten.view.dtype missing target 'dtype'"))?;
    let source = ctx.builder.dtype(x);
    if source == target {
        return Ok(vec![x]);
    }
    if source.byte_size() != target.byte_size() {
        return Err(ctx.err(format!(
            "aten.view.dtype cannot reinterpret {source:?} ({} bytes) as {target:?} ({} bytes) via ONNX BitCast; \
             use equal-width dtypes or reshape/repack explicitly before exporting",
            source.byte_size(),
            target.byte_size()
        )));
    }
    Ok(vec![ctx.builder.bit_cast(x, target)])
}

/// Lower `aten.signbit.default` using opset 26 `BitCast` for floating-point dtypes so `-0.0`
/// and `-NaN` accurately report `true`.
fn emit_signbit(ctx: &mut LoweringCtx<'_, '_>, x: ValueId) -> Result<ValueId> {
    let dt = ctx.builder.dtype(x);
    if dt == DataType::Bool || is_unsigned_int(dt) {
        let sh = ctx.builder.shape(x, None, None);
        return ctx.builder.constant_of_shape_int(sh, 0, DataType::Bool);
    }
    if is_signed_int(dt) {
        let zero = ctx.builder.const_int_scalar(0, dt)?;
        return Ok(ctx.builder.less(x, zero));
    }
    if let Some(int_dt) = signed_int_of_same_width(dt) {
        let bits = ctx.builder.bit_cast(x, int_dt);
        let zero = ctx.builder.const_int_scalar(0, int_dt)?;
        return Ok(ctx.builder.less(bits, zero));
    }
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    Ok(ctx.builder.less(x, zero))
}

fn lower_signbit(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    Ok(vec![emit_signbit(ctx, x)?])
}

/// Exact IEEE-754 `aten.nextafter(self, other)` using opset 26 `BitCast`.
fn lower_nextafter(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;

    let int_dt = signed_int_of_same_width(dt).ok_or_else(|| {
        ctx.err(format!(
            "aten.nextafter requires Float16/BFloat16/Float32/Float64, got {dt:?}"
        ))
    })?;
    // Broadcast only when `av` and `bv` do not already share the same known shape.
    let zero_f = ctx.builder.const_scalar(0.0, dt)?;
    let same_shape = match (ctx.builder.known_shape(av), ctx.builder.known_shape(bv)) {
        (Some(sa), Some(sb)) => sa == sb,
        _ => false,
    };
    let (a_exp, b_exp) = if same_shape {
        (av, bv)
    } else {
        let bv_zero = ctx.builder.mul(bv, zero_f);
        let a_b = ctx.builder.add(av, bv_zero);
        let shape = ctx.builder.shape(a_b, None, None);
        (ctx.builder.expand(av, shape), ctx.builder.expand(bv, shape))
    };

    let a_bits = ctx.builder.bit_cast(a_exp, int_dt);
    let zero_i = ctx.builder.const_int_scalar(0, int_dt)?;
    let one_i = ctx.builder.const_int_scalar(1, int_dt)?;
    let neg_one_i = ctx.builder.const_int_scalar(-1, int_dt)?;
    // Sign-bit mask (INT_MIN) for the smallest negative subnormal (-0 + 1 ULP -> sign_mask | 1).
    let neg_subnormal_i = match int_dt {
        DataType::Int16 => ctx
            .builder
            .const_int_scalar(i64::from(i16::MIN) + 1, int_dt)?,
        DataType::Int32 => ctx
            .builder
            .const_int_scalar(i64::from(i32::MIN) + 1, int_dt)?,
        DataType::Int64 => ctx.builder.const_int_scalar(i64::MIN + 1, int_dt)?,
        _ => unreachable!(),
    };

    let a_is_zero = ctx.builder.equal(a_exp, zero_f);
    let a_is_neg = ctx.builder.less(a_bits, zero_i);
    let up = ctx.builder.less(a_exp, b_exp);
    // Positive values step +1 when moving up, -1 down; negative (sign-magnitude) reverse that.
    let inc_bits = ctx.builder.xor(a_is_neg, up);
    let step = ctx.builder.where_op(inc_bits, one_i, neg_one_i);
    let nonzero_next_bits = ctx.builder.add(a_bits, step);

    let zero_next_bits = ctx.builder.where_op(up, one_i, neg_subnormal_i);
    let next_bits = ctx
        .builder
        .where_op(a_is_zero, zero_next_bits, nonzero_next_bits);
    let next_val = ctx.builder.bit_cast(next_bits, dt);

    // If a == b, return b (preserves signed zero); if either is NaN, return NaN (`a + b`).
    let eq = ctx.builder.equal(a_exp, b_exp);
    let res_no_nan = ctx.builder.where_op(eq, b_exp, next_val);
    let a_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(a_exp)], DataType::Bool, Vec::new());
    let b_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(b_exp)], DataType::Bool, Vec::new());
    let any_nan = ctx.builder.or(a_nan, b_nan);
    let nan_val = ctx.builder.add(a_exp, b_exp);
    Ok(vec![ctx.builder.where_op(any_nan, nan_val, res_no_nan)])
}

/// Lower `aten.copysign(.Tensor/.Scalar)` using opset 26 `BitCast`-backed `signbit`.
fn lower_copysign(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, _dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
    let mag = ctx.builder.abs(av);
    let neg_mag = ctx.builder.neg(mag);
    let b_neg = emit_signbit(ctx, bv)?;
    Ok(vec![ctx.builder.where_op(b_neg, neg_mag, mag)])
}

/// Lower `aten.logcumsumexp.default(self, dim)` -> opset 29 native `LogCumSumExp`.
fn lower_logcumsumexp(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 1, None)?;
    if ctx.builder.rank(x) == Some(0) {
        return Ok(vec![x]);
    }
    Ok(vec![ctx.builder.log_cum_sum_exp(x, dim)])
}

/// Lower `aten._cdist_forward` / `aten.cdist`:
/// uses `com.microsoft::CDist(metric="euclidean")` for rank-2 Euclidean distance (`p == 2.0`)
/// and general Lp reduction for all other `p` or batched rank >= 3 inputs.
fn lower_cdist(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x1 = ctx.tensor_arg("x1", 0)?;
    let x2 = ctx.tensor_arg("x2", 1)?;
    let p = ctx.float_arg("p", 2, Some(2.0))?;
    let dt = ctx.builder.dtype(x1);
    let x2 = ctx.builder.cast(x2, dt);

    // Emit native `com.microsoft::CDist` for 2-D Euclidean distance (p == 2.0).
    if (p - 2.0).abs() == 0.0 && ctx.builder.rank(x1) == Some(2) && ctx.builder.rank(x2) == Some(2)
    {
        let x1_f64 = ctx.builder.cast(x1, DataType::Float64);
        let x2_f64 = ctx.builder.cast(x2, DataType::Float64);
        let out_f64 = ctx.builder.emit_domain(
            "com.microsoft",
            1,
            "CDist",
            vec![Some(x1_f64), Some(x2_f64)],
            &[DataType::Float64],
            vec![("metric", Attribute::String(b"euclidean".to_vec()))],
        )[0];
        return Ok(vec![ctx.builder.cast(out_f64, dt)]);
    }

    let x1_u = ctx.builder.unsqueeze(x1, &[-2]);
    let x2_u = ctx.builder.unsqueeze(x2, &[-3]);
    let raw_diff = ctx.builder.sub(x1_u, x2_u);
    let diff = ctx.builder.abs(raw_diff);
    let last_ax = ctx.builder.const_i64_vec(&[-1]);

    if p == 0.0 {
        let zero = ctx.builder.const_scalar(0.0, dt)?;
        let eq_z = ctx.builder.equal(diff, zero);
        let neq = ctx.builder.not(eq_z);
        let neq_f = ctx.builder.cast(neq, dt);
        return Ok(vec![ctx.builder.reduce(
            "ReduceSum",
            neq_f,
            Some(last_ax),
            false,
            false,
        )]);
    }
    if p.is_infinite() && p.is_sign_positive() {
        let max_v = ctx
            .builder
            .reduce("ReduceMax", diff, Some(last_ax), false, false);
        let zero = ctx.builder.const_scalar(0.0, dt)?;
        return Ok(vec![ctx.builder.max2(max_v, zero)]);
    }
    if (p - 1.0).abs() == 0.0 {
        return Ok(vec![ctx.builder.reduce(
            "ReduceSum",
            diff,
            Some(last_ax),
            false,
            false,
        )]);
    }
    let p_v = ctx.builder.const_scalar(p, dt)?;
    let inv_p = ctx.builder.const_scalar(1.0 / p, dt)?;
    let powered = ctx.builder.pow(diff, p_v);
    let summed = ctx
        .builder
        .reduce("ReduceSum", powered, Some(last_ax), false, false);
    Ok(vec![ctx.builder.pow(summed, inv_p)])
}

/// Lower `aten._unique`, `aten._unique2`, and `aten.unique_dim` via native ONNX `Unique`.
fn lower_unique(
    ctx: &mut LoweringCtx<'_, '_>,
    has_counts: bool,
    has_dim: bool,
    _unused: bool,
) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dt = ctx.builder.dtype(x);
    let (dim_opt, sorted, return_inverse, return_counts) = if has_dim {
        let dim = ctx.int_arg("dim", 1, None)?;
        let sorted = ctx.bool_arg("sorted", 2, Some(true))?;
        let ret_inv = ctx.bool_arg("return_inverse", 3, Some(false))?;
        let ret_cnt = ctx.bool_arg("return_counts", 4, Some(false))?;
        (Some(dim), sorted, ret_inv, ret_cnt)
    } else {
        let sorted = ctx.bool_arg("sorted", 1, Some(true))?;
        let ret_inv = ctx.bool_arg("return_inverse", 2, Some(false))?;
        let ret_cnt = if has_counts {
            ctx.bool_arg("return_counts", 3, Some(false))?
        } else {
            false
        };
        (None, sorted, ret_inv, ret_cnt)
    };

    let mut attrs = vec![("sorted", Attribute::Int(i64::from(sorted)))];
    if let Some(d) = dim_opt {
        attrs.push(("axis", Attribute::Int(d)));
    }
    // Emit only the ONNX optional outputs that are requested so unused data-dependent slots
    // (such as `indices`) are omitted cleanly.
    let out_slots: Vec<Option<DataType>> = if return_counts {
        vec![
            Some(dt),
            None,
            return_inverse.then_some(DataType::Int64),
            Some(DataType::Int64),
        ]
    } else if return_inverse {
        vec![Some(dt), None, Some(DataType::Int64)]
    } else {
        vec![Some(dt)]
    };
    let outs = ctx
        .builder
        .emit_with_optional_outputs("Unique", vec![Some(x)], &out_slots, attrs);
    let unique_vals = outs[0].expect("Unique output 0 always present");

    let inverse = if return_inverse {
        let raw_inv = outs[2].expect("Unique output 2 present when return_inverse=true");
        if let Some(d) = dim_opt {
            let norm_d = if let Some(r) = ctx.builder.rank(x) {
                ctx.normalize_axis(d, r)?
            } else {
                d
            };
            let dim_len = ctx.builder.shape(x, Some(norm_d), Some(norm_d + 1));
            ctx.builder.reshape(raw_inv, dim_len, true)
        } else {
            let in_sh = ctx.builder.shape(x, None, None);
            ctx.builder.reshape(raw_inv, in_sh, true)
        }
    } else {
        ctx.builder.const_i64_vec(&[])
    };

    if !has_counts {
        return Ok(vec![unique_vals, inverse]);
    }
    let counts = if return_counts {
        outs[3].expect("Unique output 3 present when return_counts=true")
    } else {
        ctx.builder.const_i64_vec(&[])
    };
    Ok(vec![unique_vals, inverse, counts])
}

/// Lower `aten.unique_consecutive` via adjacent comparison + native ONNX `Compress` + `CumSum`.
fn lower_unique_consecutive(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let orig = ctx.tensor_arg("self", 0)?;
    let return_inverse = ctx.bool_arg("return_inverse", 1, Some(false))?;
    let return_counts = ctx.bool_arg("return_counts", 2, Some(false))?;
    let dim = ctx.opt_int_arg("dim", 3)?;
    let dt = ctx.builder.dtype(orig);

    let x = if let Some(d) = dim {
        if ctx.builder.rank(orig) != Some(1) || d != 0 {
            return Err(ctx.err(format!(
                "aten.unique_consecutive with dim={d} currently supports 1-D tensors; omit dim or flatten first"
            )));
        }
        orig
    } else {
        let neg1 = ctx.builder.const_i64_vec(&[-1]);
        ctx.builder.reshape(orig, neg1, false)
    };

    let zero_v = ctx.builder.const_i64_vec(&[0]);
    let one_v = ctx.builder.const_i64_vec(&[1]);
    let neg1_v = ctx.builder.const_i64_vec(&[-1]);
    let shape_x = ctx.builder.shape(x, None, None);

    let lag = ctx.builder.slice(x, zero_v, neg1_v, Some(zero_v), None);
    let tail = ctx.builder.slice(x, one_v, shape_x, Some(zero_v), None);
    let eq_adj = ctx.builder.equal(tail, lag);
    let neq = ctx.builder.not(eq_adj);

    let first_len = ctx.builder.min2(shape_x, one_v);
    let true_s = ctx.builder.const_bool(true);
    let true_1d = ctx.builder.unsqueeze(true_s, &[0]);
    let first = ctx.builder.expand(true_1d, first_len);
    let diff = ctx.builder.concat(&[first, neq], 0);

    let res = ctx.builder.emit1(
        "Compress",
        vec![Some(x), Some(diff)],
        dt,
        vec![("axis", Attribute::Int(0))],
    );

    let inverse = if return_inverse {
        let diff_i64 = ctx.builder.cast(diff, DataType::Int64);
        let zero_s = ctx.builder.const_i64(0);
        let cs = ctx.builder.emit1(
            "CumSum",
            vec![Some(diff_i64), Some(zero_s)],
            DataType::Int64,
            Vec::new(),
        );
        let inv_1d = ctx.builder.sub(cs, one_v);
        let orig_sh = ctx.builder.shape(orig, None, None);
        ctx.builder.reshape(inv_1d, orig_sh, true)
    } else {
        ctx.builder.const_i64_vec(&[])
    };

    let counts = if return_counts {
        let zero_s = ctx.builder.const_i64(0);
        let one_s = ctx.builder.const_i64(1);
        let len_s = ctx.builder.squeeze(shape_x, Some(zero_v));
        let indices = ctx.builder.range(zero_s, len_s, one_s);
        let points = ctx.builder.emit1(
            "Compress",
            vec![Some(indices), Some(diff)],
            DataType::Int64,
            vec![("axis", Attribute::Int(0))],
        );
        let sh_pts = ctx.builder.shape(points, None, None);
        let pts_tail = ctx.builder.slice(points, one_v, sh_pts, Some(zero_v), None);
        let tail_len = ctx.builder.min2(sh_pts, one_v);
        let end_pt = ctx.builder.expand(shape_x, tail_len);
        let next_pts = ctx.builder.concat(&[pts_tail, end_pt], 0);
        ctx.builder.sub(next_pts, points)
    } else {
        ctx.builder.const_i64_vec(&[])
    };

    Ok(vec![res, inverse, counts])
}

/// Lower `torchvision.center_crop` / `aten.center_crop_pad` -> native opset 18/29 `CenterCropPad`.
fn lower_center_crop_pad(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let shape_elems = ctx.symints_arg("shape", 1)?;
    let shape_t = ctx.builder.build_shape_tensor(&shape_elems);
    let axes = ctx.opt_ints_arg("axes", 2)?.or_else(|| {
        // torchvision.center_crop crops the last `shape.len()` spatial axes.
        let rank = ctx.builder.rank(x)?;
        let n = shape_elems.len();
        if n <= rank {
            Some(((rank - n)..rank).map(|i| i as i64).collect())
        } else {
            None
        }
    });
    Ok(vec![ctx.builder.center_crop_pad(x, shape_t, axes)])
}

/// Lower `aten.diag.default(self, diagonal=0)`.
fn lower_diag(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let diag = ctx.int_arg("diagonal", 1, Some(0))?;
    let dt = ctx.builder.dtype(x);
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.diag requires known input rank (1 or 2)"))?;

    match rank {
        1 => {
            // 1-D [L] -> 2-D [L + |d|, L + |d|] with x along diagonal d.
            let abs_d = diag.abs();
            let row_off = (-diag).max(0);
            let col_off = diag.max(0);
            if let Some(len) = ctx
                .builder
                .known_shape(x)
                .and_then(|s| s.first())
                .and_then(|d| d.as_static())
                .map(|n| n as i64)
            {
                let side = len + abs_d;
                let mat_shape = ctx.builder.const_i64_vec(&[side, side]);
                let zeros = ctx.builder.constant_of_shape_int(mat_shape, 0, dt)?;
                let mut coord_bytes = Vec::with_capacity(len as usize * 16);
                for k in 0..len {
                    coord_bytes.extend_from_slice(&(k + row_off).to_le_bytes());
                    coord_bytes.extend_from_slice(&(k + col_off).to_le_bytes());
                }
                let coords = ctx
                    .builder
                    .constant_tensor(onnx_runtime_ir::TensorData::from_raw(
                        DataType::Int64,
                        vec![len as usize, 2],
                        coord_bytes,
                    ));
                return Ok(vec![ctx.builder.scatter_nd(zeros, coords, x, None)]);
            }
            let len_1d = ctx.builder.shape(x, Some(0), Some(1));
            let abs_d_v = ctx.builder.const_i64_vec(&[abs_d]);
            let side_1d = ctx.builder.add(len_1d, abs_d_v);
            let mat_shape = ctx.builder.concat(&[side_1d, side_1d], 0);
            let zeros = ctx.builder.constant_of_shape_int(mat_shape, 0, dt)?;

            let zero_s = ctx.builder.const_i64(0);
            let one_s = ctx.builder.const_i64(1);
            let ax0 = ctx.builder.const_i64_vec(&[0]);
            let len_s = ctx.builder.squeeze(len_1d, Some(ax0));
            let idx = ctx.builder.range(zero_s, len_s, one_s);
            let row_off_v = ctx.builder.const_i64(row_off);
            let col_off_v = ctx.builder.const_i64(col_off);
            let rows = ctx.builder.add(idx, row_off_v);
            let cols = ctx.builder.add(idx, col_off_v);
            let rows_2d = ctx.builder.unsqueeze(rows, &[1]);
            let cols_2d = ctx.builder.unsqueeze(cols, &[1]);
            let coords = ctx.builder.concat(&[rows_2d, cols_2d], 1);
            Ok(vec![ctx.builder.scatter_nd(zeros, coords, x, None)])
        }
        2 => {
            // 2-D [M, N] -> 1-D diagonal via Gather on flattened [M*N].
            let out = extract_diagonal_last2(ctx, x, diag)?;
            Ok(vec![out])
        }
        other => Err(ctx.err(format!(
            "aten.diag expects a 1-D or 2-D tensor, got rank {other}"
        ))),
    }
}

/// Extract diagonal `offset` along the last two axes of `x` (shape `[..., M, N]` -> `[..., diag_len]`).
fn extract_diagonal_last2(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    offset: i64,
) -> Result<ValueId> {
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("diagonal extraction requires known input rank >= 2"))?;

    // Static-matrix fast path: precompute flat shape + gather index vector (2 nodes total!).
    if let Some(sh) = ctx.builder.known_shape(x)
        && let (Some(m), Some(n)) = (
            sh[rank - 2].as_static().map(|v| v as i64),
            sh[rank - 1].as_static().map(|v| v as i64),
        )
    {
        let (row_start, col_start, diag_len) = if offset >= 0 {
            (0i64, offset, m.min((n - offset).max(0)))
        } else {
            (-offset, 0i64, (m + offset).max(0).min(n))
        };
        let flat_shape = if rank == 2 {
            ctx.builder.const_i64_vec(&[m * n])
        } else {
            let mut dims = vec![0i64; rank - 1];
            dims[rank - 2] = m * n;
            ctx.builder.const_i64_vec(&dims)
        };
        let x_flat = ctx.builder.reshape(x, flat_shape, false);
        let indices: Vec<i64> = (0..diag_len)
            .map(|k| row_start * n + col_start + k * (n + 1))
            .collect();
        let gather_idx = ctx.builder.const_i64_vec(&indices);
        return Ok(ctx.builder.gather(x_flat, gather_idx, (rank - 2) as i64));
    }

    let m_1d = ctx
        .builder
        .shape(x, Some((rank - 2) as i64), Some((rank - 1) as i64));
    let n_1d = ctx
        .builder
        .shape(x, Some((rank - 1) as i64), Some(rank as i64));
    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let m = ctx.builder.squeeze(m_1d, Some(ax0));
    let n = ctx.builder.squeeze(n_1d, Some(ax0));

    let zero = ctx.builder.const_i64(0);
    let one = ctx.builder.const_i64(1);
    let (row_start, col_start, diag_len) = if offset >= 0 {
        let off = ctx.builder.const_i64(offset);
        let n_minus_off = ctx.builder.sub(n, off);
        let rem_cols = ctx.builder.max2(n_minus_off, zero);
        let len = ctx.builder.min2(m, rem_cols);
        (zero, off, len)
    } else {
        let abs_off = ctx.builder.const_i64(-offset);
        let m_minus_off = ctx.builder.sub(m, abs_off);
        let rem_rows = ctx.builder.max2(m_minus_off, zero);
        let len = ctx.builder.min2(rem_rows, n);
        (abs_off, zero, len)
    };

    // Flatten last two dims `[..., M, N]` -> `[..., M*N]` and gather `row_start*N + col_start + k*(N+1)`.
    let flat_last = ctx.builder.mul(m_1d, n_1d);
    let flat_shape = if rank == 2 {
        flat_last
    } else {
        let prefix = ctx.builder.shape(x, Some(0), Some((rank - 2) as i64));
        ctx.builder.concat(&[prefix, flat_last], 0)
    };
    let x_flat = ctx.builder.reshape(x, flat_shape, true);

    let k = ctx.builder.range(zero, diag_len, one);
    let stride = ctx.builder.add(n, one);
    let row_mul_n = ctx.builder.mul(row_start, n);
    let start_flat = ctx.builder.add(row_mul_n, col_start);
    let k_stride = ctx.builder.mul(k, stride);
    let gather_idx = ctx.builder.add(start_flat, k_stride);
    Ok(ctx.builder.gather(x_flat, gather_idx, (rank - 2) as i64))
}

/// Lower `aten.diagonal` / `aten.diagonal_copy(self, offset=0, dim1=0, dim2=1)`.
fn lower_diagonal(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let offset = ctx.int_arg("offset", 1, Some(0))?;
    let dim1 = ctx.int_arg("dim1", 2, Some(0))?;
    let dim2 = ctx.int_arg("dim2", 3, Some(1))?;
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.diagonal requires known input rank >= 2"))?;
    let d1 = ctx.normalize_axis(dim1, rank)? as usize;
    let d2 = ctx.normalize_axis(dim2, rank)? as usize;
    if d1 == d2 {
        return Err(ctx.err(format!(
            "aten.diagonal requires dim1 ({dim1}) != dim2 ({dim2})"
        )));
    }
    let mut perm: Vec<i64> = (0..rank)
        .filter(|&i| i != d1 && i != d2)
        .map(|i| i as i64)
        .collect();
    perm.push(d1 as i64);
    perm.push(d2 as i64);
    let x_p = if perm.iter().enumerate().all(|(i, &p)| p == i as i64) {
        x
    } else {
        ctx.builder.transpose(x, perm)
    };
    Ok(vec![extract_diagonal_last2(ctx, x_p, offset)?])
}

/// Lower `aten.diag_embed(self, offset=0, dim1=-2, dim2=-1)`.
fn lower_diag_embed(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let offset = ctx.int_arg("offset", 1, Some(0))?;
    let dim1 = ctx.int_arg("dim1", 2, Some(-2))?;
    let dim2 = ctx.int_arg("dim2", 3, Some(-1))?;
    let dt = ctx.builder.dtype(x);
    let in_rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.diag_embed requires known input rank >= 1"))?;
    let out_rank = in_rank + 1;
    let d1 = ctx.normalize_axis(dim1, out_rank)? as usize;
    let d2 = ctx.normalize_axis(dim2, out_rank)? as usize;
    if d1 == d2 {
        return Err(ctx.err(format!(
            "aten.diag_embed requires dim1 ({dim1}) != dim2 ({dim2})"
        )));
    }

    let len_1d = ctx
        .builder
        .shape(x, Some((in_rank - 1) as i64), Some(in_rank as i64));
    let abs_off_1d = ctx.builder.const_i64_vec(&[offset.abs()]);
    let side_1d = ctx.builder.add(len_1d, abs_off_1d);
    let flat_mat_1d = ctx.builder.mul(side_1d, side_1d);

    let batch_shape = if in_rank > 1 {
        Some(ctx.builder.shape(x, Some(0), Some((in_rank - 1) as i64)))
    } else {
        None
    };
    let flat_out_shape = match batch_shape {
        Some(bs) => ctx.builder.concat(&[bs, flat_mat_1d], 0),
        None => flat_mat_1d,
    };
    let zeros = ctx.builder.constant_of_shape_int(flat_out_shape, 0, dt)?;

    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let len_s = ctx.builder.squeeze(len_1d, Some(ax0));
    let side_s = ctx.builder.squeeze(side_1d, Some(ax0));
    let zero_s = ctx.builder.const_i64(0);
    let one_s = ctx.builder.const_i64(1);
    let k = ctx.builder.range(zero_s, len_s, one_s);
    let row_off = ctx.builder.const_i64((-offset).max(0));
    let col_off = ctx.builder.const_i64(offset.max(0));
    let row_mul_side = ctx.builder.mul(row_off, side_s);
    let start_flat = ctx.builder.add(row_mul_side, col_off);
    let stride = ctx.builder.add(side_s, one_s);
    let k_stride = ctx.builder.mul(k, stride);
    let idx_1d = ctx.builder.add(start_flat, k_stride);

    // Broadcast idx_1d to x's shape `[..., L]` and ScatterElements along the last axis.
    let x_shape = ctx.builder.shape(x, None, None);
    let idx_b = ctx.builder.expand(idx_1d, x_shape);
    let scattered = ctx
        .builder
        .scatter_elements(zeros, idx_b, x, (in_rank - 1) as i64, None);

    let mat_out_shape = match batch_shape {
        Some(bs) => ctx.builder.concat(&[bs, side_1d, side_1d], 0),
        None => ctx.builder.concat(&[side_1d, side_1d], 0),
    };
    let mut out = ctx.builder.reshape(scattered, mat_out_shape, true);

    // Move the trailing two dims `[out_rank-2, out_rank-1]` into positions `(d1, d2)` if needed.
    if d1 != out_rank - 2 || d2 != out_rank - 1 {
        let mut perm = vec![0i64; out_rank];
        let mut batch_cursor = 0i64;
        for (pos, slot) in perm.iter_mut().enumerate() {
            if pos == d1 {
                *slot = (out_rank - 2) as i64;
            } else if pos == d2 {
                *slot = (out_rank - 1) as i64;
            } else {
                *slot = batch_cursor;
                batch_cursor += 1;
            }
        }
        out = ctx.builder.transpose(out, perm);
    }
    Ok(vec![out])
}

/// Lower `aten.trace.default(self)` -> sum of main diagonal of 2-D matrix.
fn lower_trace(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let diag = extract_diagonal_last2(ctx, x, 0)?;
    Ok(vec![ctx.builder.reduce(
        "ReduceSum",
        diag,
        None,
        false,
        false,
    )])
}

fn lower_bucketize(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input_op = ctx.scalar_or_tensor_arg("self", 0)?;
    let boundaries = ctx.tensor_arg("boundaries", 1)?;
    let out_int32 = ctx.bool_arg("out_int32", 2, Some(false))?;
    let right = ctx.bool_arg("right", 3, Some(false))?;
    emit_search_buckets(ctx, &input_op, boundaries, out_int32, right, None)
}

fn lower_searchsorted(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let boundaries = ctx.tensor_arg("sorted_sequence", 0)?;
    let input_op = ctx.scalar_or_tensor_arg("self", 1)?;
    let out_int32 = ctx.bool_arg("out_int32", 2, Some(false))?;
    let right_bool = ctx.bool_arg("right", 3, Some(false))?;
    let side = ctx.opt_str_arg("side", 4)?;
    let sorter = ctx.opt_tensor_arg("sorter", 5)?;
    let right = match side {
        Some("right") => true,
        Some("left") => false,
        _ => right_bool,
    };
    emit_search_buckets(ctx, &input_op, boundaries, out_int32, right, sorter)
}

fn emit_search_buckets(
    ctx: &mut LoweringCtx<'_, '_>,
    input_op: &ScalarOrTensor,
    mut boundaries: ValueId,
    out_int32: bool,
    right: bool,
    sorter: Option<ValueId>,
) -> Result<Vec<ValueId>> {
    if let Some(s) = sorter {
        let s_i64 = ctx.builder.cast(s, DataType::Int64);
        boundaries = ctx.builder.gather_elements(boundaries, s_i64, -1);
    }
    let b_op = ScalarOrTensor::Tensor(boundaries);
    let (inp, bound, _) = ctx.promote_pair_values(input_op, &b_op, PromotionKind::CommonDtype)?;

    let bound_rank = ctx.builder.rank(bound).unwrap_or(1);
    let (cmp_lhs, cmp_rhs) = if bound_rank == 1 {
        let inp_u = ctx.builder.unsqueeze(inp, &[-1]);
        (bound, inp_u)
    } else {
        // N-D sorted_sequence `[..., B]` and self `[..., M]`: compare `[..., 1, B]` vs `[..., M, 1]`.
        let b_u = ctx.builder.unsqueeze(bound, &[-2]);
        let i_u = ctx.builder.unsqueeze(inp, &[-1]);
        (b_u, i_u)
    };

    let mask = if right {
        ctx.builder.less_or_equal(cmp_lhs, cmp_rhs)
    } else {
        ctx.builder.less(cmp_lhs, cmp_rhs)
    };
    let out_dt = if out_int32 {
        DataType::Int32
    } else {
        DataType::Int64
    };
    let mask_int = ctx.builder.cast(mask, DataType::Int64);
    let last_ax = ctx.builder.const_i64_vec(&[-1]);
    let mut counts = ctx
        .builder
        .reduce("ReduceSum", mask_int, Some(last_ax), false, false);
    // PyTorch maps NaN queries to the final bucket `boundaries.shape[-1]`.
    if ctx.builder.dtype(inp).is_float() {
        let inp_nan = ctx
            .builder
            .emit1("IsNaN", vec![Some(inp)], DataType::Bool, Vec::new());
        let n_bounds = if let Some(b_len) = ctx
            .builder
            .known_shape(bound)
            .and_then(|s| s.last())
            .and_then(|d| d.as_static())
        {
            ctx.builder.const_i64(b_len as i64)
        } else {
            let b_last = ctx.builder.shape(bound, Some(-1), None);
            let empty = ctx.builder.const_i64_vec(&[]);
            ctx.builder.reshape(b_last, empty, false)
        };
        counts = ctx.builder.where_op(inp_nan, n_bounds, counts);
    }
    Ok(vec![ctx.builder.cast(counts, out_dt)])
}

/// Lower `aten.bincount.default(self, weights=None, minlength=0)` via `ScatterElements(reduction="add")`.
fn lower_bincount(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let weights = ctx.opt_tensor_arg("weights", 1)?;
    let minlength = ctx.int_arg("minlength", 2, Some(0))?;

    let x_i64 = ctx.builder.cast(x, DataType::Int64);
    let static_len = ctx
        .builder
        .known_shape(x_i64)
        .and_then(|s| s.first())
        .and_then(|d| d.as_static());

    // Static empty input: emit ConstantOfShape([minlength], 0) directly (1 node).
    if static_len == Some(0) {
        let depth = ctx.builder.const_i64_vec(&[minlength.max(0)]);
        if let Some(w) = weights {
            let w_dt = match ctx.builder.dtype(w) {
                DataType::Float32 => DataType::Float32,
                _ => DataType::Float64,
            };
            return Ok(vec![ctx.builder.constant_of_shape(depth, 0.0, w_dt)?]);
        }
        return Ok(vec![ctx.builder.constant_of_shape_int(
            depth,
            0,
            DataType::Int64,
        )?]);
    }

    let one_1d = ctx.builder.const_i64_vec(&[1]);
    let mut depth = if static_len.is_some_and(|n| n > 0) {
        // Static non-empty input: skip Concat([x, 0]) and Size/Greater/Mul empty guards.
        let max_s = ctx.builder.reduce("ReduceMax", x_i64, None, false, false);
        let max_1d = ctx.builder.unsqueeze(max_s, &[0]);
        ctx.builder.add(max_1d, one_1d)
    } else {
        let zero_1d = ctx.builder.const_i64_vec(&[0]);
        let zero_s = ctx.builder.const_i64(0);
        let padded = ctx.builder.concat(&[x_i64, zero_1d], 0);
        let max_s = ctx.builder.reduce("ReduceMax", padded, None, false, false);
        let max_1d = ctx.builder.unsqueeze(max_s, &[0]);
        let x_size = ctx.builder.size(x_i64);
        let has_elems = ctx.builder.greater(x_size, zero_s);
        let non_empty_s = ctx.builder.cast(has_elems, DataType::Int64);
        let non_empty_1d = ctx.builder.unsqueeze(non_empty_s, &[0]);
        let max_plus_one = ctx.builder.add(max_1d, one_1d);
        ctx.builder.mul(max_plus_one, non_empty_1d)
    };
    if minlength > 0 {
        let minlen_v = ctx.builder.const_i64_vec(&[minlength]);
        depth = ctx.builder.max2(depth, minlen_v);
    }

    if let Some(w) = weights {
        // PyTorch returns Float64 when weights is Float64, Float32 otherwise (Float64 for integer weights too).
        let w_dt = match ctx.builder.dtype(w) {
            DataType::Float32 => DataType::Float32,
            _ => DataType::Float64,
        };
        let w_cast = ctx.builder.cast(w, w_dt);
        let zeros = ctx.builder.constant_of_shape(depth, 0.0, w_dt)?;
        Ok(vec![ctx.builder.scatter_elements(
            zeros,
            x_i64,
            w_cast,
            0,
            Some("add"),
        )])
    } else {
        let zeros = ctx
            .builder
            .constant_of_shape_int(depth, 0, DataType::Int64)?;
        let x_sh = ctx.builder.shape(x_i64, None, None);
        let ones = ctx
            .builder
            .constant_of_shape_int(x_sh, 1, DataType::Int64)?;
        Ok(vec![ctx.builder.scatter_elements(
            zeros,
            x_i64,
            ones,
            0,
            Some("add"),
        )])
    }
}

/// Lower `aten.histc.default(self, bins=100, min=0, max=0)`.
fn lower_histc(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let bins = ctx.int_arg("bins", 1, Some(100))?;
    let min_v = ctx.float_arg("min", 2, Some(0.0))?;
    let max_v = ctx.float_arg("max", 3, Some(0.0))?;
    let dt = ctx.builder.dtype(x);
    if bins <= 0 {
        return Err(ctx.err(format!("aten.histc requires bins > 0, got {bins}")));
    }

    let neg1_v = ctx.builder.const_i64_vec(&[-1]);
    let flat = ctx.builder.reshape(x, neg1_v, false);
    let flat_f = ctx.builder.cast(flat, DataType::Float32);

    // Support both explicit [min, max] and dynamic data range when min == max.
    let (lo, hi) = if (min_v - max_v).abs() == 0.0 {
        let lo = ctx.builder.reduce("ReduceMin", flat_f, None, false, false);
        let hi = ctx.builder.reduce("ReduceMax", flat_f, None, false, false);
        (lo, hi)
    } else {
        (
            ctx.builder.const_f32(min_v as f32),
            ctx.builder.const_f32(max_v as f32),
        )
    };

    let in_lo = ctx.builder.greater_or_equal(flat_f, lo);
    let in_hi = ctx.builder.less_or_equal(flat_f, hi);
    let is_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(flat_f)], DataType::Bool, Vec::new());
    let not_nan = ctx.builder.not(is_nan);
    let in_bounds = ctx.builder.and(in_lo, in_hi);
    let valid = ctx.builder.and(in_bounds, not_nan);

    let offset_x = ctx.builder.sub(flat_f, lo);
    let norm_scaled = if (min_v - max_v).abs() > 0.0 {
        let inv_step = ctx
            .builder
            .const_f32((bins as f64 / (max_v - min_v)) as f32);
        ctx.builder.mul(offset_x, inv_step)
    } else {
        let span = ctx.builder.sub(hi, lo);
        let eps = ctx.builder.const_f32(1e-30);
        let zero_f = ctx.builder.const_f32(0.0);
        let span_is_zero = ctx.builder.equal(span, zero_f);
        let safe_span = ctx.builder.where_op(span_is_zero, eps, span);
        let bins_f = ctx.builder.const_f32(bins as f32);
        let norm = ctx.builder.div(offset_x, safe_span);
        ctx.builder.mul(norm, bins_f)
    };
    let scaled = ctx.builder.floor(norm_scaled);
    let bin_i = ctx.builder.cast(scaled, DataType::Int64);
    let zero_i = ctx.builder.const_i64(0);
    let last_bin = ctx.builder.const_i64(bins - 1);
    let clamped_bin = ctx.builder.clip(bin_i, Some(zero_i), Some(last_bin));
    // Valid elements add 1.0, out-of-range elements add 0.0 into bin 0.
    let safe_bin = ctx.builder.where_op(valid, clamped_bin, zero_i);
    let weights = ctx.builder.cast(valid, dt);

    let bins_shape = ctx.builder.const_i64_vec(&[bins]);
    let zeros = ctx.builder.constant_of_shape(bins_shape, 0.0, dt)?;
    Ok(vec![ctx.builder.scatter_elements(
        zeros,
        safe_bin,
        weights,
        0,
        Some("add"),
    )])
}

/// Run ONNX `TopK(largest, sorted=1)` across all PyTorch dtypes cleanly on CPU EP:
/// - `Int32` and float dtypes (`Float16`/`BFloat16`/`Float32`/`Float64`) pass directly to `TopK`.
/// - `Bool` and narrow integers (`Int8`/`Int16`/`Uint8`/`Uint16`) widen losslessly to `Int32`
///   for `TopK` and convert/gather back to exact original dtype.
/// - `Int64`/`Uint32`/`Uint64` sort via `Float64` key (CPU EP `TopK` does not yet implement
///   native `Int64`) and gather exact original-dtype values via `GatherElements`.
pub(crate) fn topk_sorted(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    k_1d: ValueId,
    axis: i64,
    largest: bool,
) -> (ValueId, ValueId) {
    let dt = ctx.builder.dtype(x);
    let attrs = vec![
        ("axis", Attribute::Int(axis)),
        ("largest", Attribute::Int(i64::from(largest))),
        ("sorted", Attribute::Int(1)),
    ];
    if dt.is_float() || dt == DataType::Int32 {
        let outs = ctx.builder.emit(
            "TopK",
            vec![Some(x), Some(k_1d)],
            &[dt, DataType::Int64],
            attrs,
        );
        return (outs[0], outs[1]);
    }
    let key_dt = match dt {
        DataType::Bool | DataType::Int8 | DataType::Int16 | DataType::Uint8 | DataType::Uint16 => {
            DataType::Int32
        }
        _ => DataType::Float64,
    };
    let x_key = ctx.builder.cast(x, key_dt);
    let outs = ctx.builder.emit(
        "TopK",
        vec![Some(x_key), Some(k_1d)],
        &[key_dt, DataType::Int64],
        attrs,
    );
    let exact_vals = if dt == DataType::Bool {
        ctx.builder.cast(outs[0], DataType::Bool)
    } else {
        ctx.builder.gather_elements(x, outs[1], axis)
    };
    (exact_vals, outs[1])
}

/// Lower `aten.kthvalue.default(self, k, dim=-1, keepdim=False) -> (values, indices)`.
fn lower_kthvalue(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let k = ctx.int_arg("k", 1, None)?;
    let dim = ctx.int_arg("dim", 2, Some(-1))?;
    let keepdim = ctx.bool_arg("keepdim", 3, Some(false))?;
    if k <= 0 {
        return Err(ctx.err(format!("aten.kthvalue requires k >= 1, got {k}")));
    }
    let k_t = ctx.builder.const_i64_vec(&[k]);
    let (top_vals, top_inds) = topk_sorted(ctx, x, k_t, dim, false);
    let idx = ctx.builder.const_i64(k - 1);
    let mut vals = ctx.builder.gather(top_vals, idx, dim);
    let mut inds = ctx.builder.gather(top_inds, idx, dim);
    if keepdim {
        vals = ctx.builder.unsqueeze(vals, &[dim]);
        inds = ctx.builder.unsqueeze(inds, &[dim]);
    }
    Ok(vec![vals, inds])
}

/// Lower `aten.median.default` and `aten.nanmedian.default` (all-element reduction).
fn lower_median_all(ctx: &mut LoweringCtx<'_, '_>, ignore_nan: bool) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dt = ctx.builder.dtype(x);
    let flat = if ctx.builder.rank(x) == Some(1) {
        x
    } else {
        let neg1 = ctx.builder.const_i64_vec(&[-1]);
        ctx.builder.reshape(x, neg1, false)
    };
    let static_numel: Option<i64> = ctx.builder.known_shape(x).and_then(|sh| {
        sh.iter()
            .try_fold(1i64, |acc, d| acc.checked_mul(d.as_static()? as i64))
    });
    let n_1d = match static_numel {
        Some(n) => ctx.builder.const_i64_vec(&[n]),
        None => ctx.builder.shape(flat, None, None),
    };

    let (sort_input, valid_count, any_nan) = if dt.is_float() {
        let is_nan = ctx
            .builder
            .emit1("IsNaN", vec![Some(flat)], DataType::Bool, Vec::new());
        if ignore_nan {
            let pos_inf = ctx.builder.const_scalar(f64::INFINITY, dt)?;
            let replaced = ctx.builder.where_op(is_nan, pos_inf, flat);
            let not_nan = ctx.builder.not(is_nan);
            let not_nan_i = ctx.builder.cast(not_nan, DataType::Int64);
            let cnt = ctx
                .builder
                .reduce("ReduceSum", not_nan_i, None, false, false);
            (replaced, Some(cnt), None)
        } else {
            let is_nan_i = ctx.builder.cast(is_nan, DataType::Int64);
            let max_nan = ctx
                .builder
                .reduce("ReduceMax", is_nan_i, None, false, false);
            let has_nan = ctx.builder.cast(max_nan, DataType::Bool);
            (flat, None, Some(has_nan))
        }
    } else {
        (flat, None, None)
    };

    let (sorted_vals, _) = topk_sorted(ctx, sort_input, n_1d, 0, false);
    let mid_idx = match (valid_count, static_numel) {
        (None, Some(n)) => ctx.builder.const_i64((n.max(1) - 1) / 2),
        (Some(cnt), _) => {
            let one = ctx.builder.const_i64(1);
            let two = ctx.builder.const_i64(2);
            let safe_cnt = ctx.builder.max2(cnt, one);
            let safe_cnt_m1 = ctx.builder.sub(safe_cnt, one);
            ctx.builder.div(safe_cnt_m1, two)
        }
        (None, None) => {
            let ax0 = ctx.builder.const_i64_vec(&[0]);
            let n_s = ctx.builder.squeeze(n_1d, Some(ax0));
            let one = ctx.builder.const_i64(1);
            let two = ctx.builder.const_i64(2);
            let safe_cnt = ctx.builder.max2(n_s, one);
            let safe_cnt_m1 = ctx.builder.sub(safe_cnt, one);
            ctx.builder.div(safe_cnt_m1, two)
        }
    };
    let val = ctx.builder.gather(sorted_vals, mid_idx, 0);
    if let Some(cnt) = valid_count {
        let zero = ctx.builder.const_i64(0);
        let all_nan = ctx.builder.equal(cnt, zero);
        let nan_s = ctx.builder.const_scalar(f64::NAN, dt)?;
        return Ok(vec![ctx.builder.where_op(all_nan, nan_s, val)]);
    }
    if let Some(has_nan) = any_nan {
        let nan_s = ctx.builder.const_scalar(f64::NAN, dt)?;
        return Ok(vec![ctx.builder.where_op(has_nan, nan_s, val)]);
    }
    Ok(vec![val])
}

fn axis_extent_1d(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    norm_dim: i64,
) -> (Option<i64>, ValueId) {
    let static_dim = ctx
        .builder
        .known_shape(x)
        .and_then(|s| s.get(norm_dim as usize))
        .and_then(|d| d.as_static())
        .map(|n| n as i64);
    let dim_1d = match static_dim {
        Some(n) => ctx.builder.const_i64_vec(&[n]),
        None => ctx.builder.shape(x, Some(norm_dim), Some(norm_dim + 1)),
    };
    (static_dim, dim_1d)
}

/// Lower `aten.median.dim` and `aten.nanmedian.dim` -> `(values, indices)`.
fn lower_median_dim(ctx: &mut LoweringCtx<'_, '_>, ignore_nan: bool) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 1, Some(-1))?;
    let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
    let dt = ctx.builder.dtype(x);
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.median.dim requires known input rank"))?;
    let norm_dim = ctx.normalize_axis(dim, rank)?;
    let (static_dim, dim_1d) = axis_extent_1d(ctx, x, norm_dim);

    let (sort_input, nan_state) = if dt.is_float() {
        let is_nan = ctx
            .builder
            .emit1("IsNaN", vec![Some(x)], DataType::Bool, Vec::new());
        if ignore_nan {
            let pos_inf = ctx.builder.const_scalar(f64::INFINITY, dt)?;
            let replaced = ctx.builder.where_op(is_nan, pos_inf, x);
            let not_nan = ctx.builder.not(is_nan);
            let not_nan_i = ctx.builder.cast(not_nan, DataType::Int64);
            let ax = ctx.builder.const_i64_vec(&[norm_dim]);
            let cnt = ctx
                .builder
                .reduce("ReduceSum", not_nan_i, Some(ax), true, false);
            (replaced, Some((is_nan, pos_inf, Some(cnt))))
        } else {
            (x, Some((is_nan, x, None)))
        }
    } else {
        (x, None)
    };

    let (sorted_vals, sorted_inds) = topk_sorted(ctx, sort_input, dim_1d, norm_dim, false);

    let one = ctx.builder.const_i64(1);
    let two = ctx.builder.const_i64(2);
    let (vals, inds) = match nan_state {
        Some((is_nan, pos_inf, Some(cnt_keep))) => {
            // `nanmedian.dim`: keep validity mask so a NaN index is never chosen over a genuine `+inf`.
            let safe_cnt = ctx.builder.max2(cnt_keep, one);
            let safe_cnt_m1 = ctx.builder.sub(safe_cnt, one);
            let mid_idx = ctx.builder.div(safe_cnt_m1, two);
            let v = ctx.builder.gather_elements(sorted_vals, mid_idx, norm_dim);
            let mut i = ctx.builder.gather_elements(sorted_inds, mid_idx, norm_dim);

            let not_nan = ctx.builder.not(is_nan);
            let lt_inf = ctx.builder.less(x, pos_inf);
            let is_finite = ctx.builder.and(not_nan, lt_inf);
            let is_finite_i = ctx.builder.cast(is_finite, DataType::Int64);
            let ax = ctx.builder.const_i64_vec(&[norm_dim]);
            let n_finite = ctx
                .builder
                .reduce("ReduceSum", is_finite_i, Some(ax), true, false);

            let eq_inf = ctx.builder.equal(x, pos_inf);
            let is_genuine_inf = ctx.builder.and(not_nan, eq_inf);
            let is_genuine_inf_i = ctx.builder.cast(is_genuine_inf, DataType::Int64);
            let dim_s = ctx.builder.const_i64(norm_dim);
            let inf_rank = ctx.builder.emit1(
                "CumSum",
                vec![Some(is_genuine_inf_i), Some(dim_s)],
                DataType::Int64,
                Vec::new(),
            );
            let mid_minus_fin = ctx.builder.sub(mid_idx, n_finite);
            let target_rank = ctx.builder.add(mid_minus_fin, one);
            let rank_match = ctx.builder.equal(inf_rank, target_rank);
            let target_inf_mask = ctx.builder.and(is_genuine_inf, rank_match);
            let target_inf_i = ctx.builder.cast(target_inf_mask, DataType::Int64);
            let inf_idx = ctx.builder.emit1(
                "ArgMax",
                vec![Some(target_inf_i)],
                DataType::Int64,
                vec![
                    ("axis", Attribute::Int(norm_dim)),
                    ("keepdims", Attribute::Int(1)),
                    ("select_last_index", Attribute::Int(0)),
                ],
            );
            let zero = ctx.builder.const_i64(0);
            let all_nan = ctx.builder.equal(cnt_keep, zero);
            let hits_inf = ctx.builder.greater_or_equal(mid_idx, n_finite);
            let not_all_nan = ctx.builder.not(all_nan);
            let use_inf_idx = ctx.builder.and(not_all_nan, hits_inf);
            i = ctx.builder.where_op(use_inf_idx, inf_idx, i);

            let nan_s = ctx.builder.const_scalar(f64::NAN, dt)?;
            let v_clean = ctx.builder.where_op(all_nan, nan_s, v);
            let i_clean = ctx.builder.where_op(all_nan, zero, i);
            if keepdim {
                (v_clean, i_clean)
            } else {
                (
                    ctx.builder.squeeze(v_clean, Some(ax)),
                    ctx.builder.squeeze(i_clean, Some(ax)),
                )
            }
        }
        other_nan => {
            let mid_idx = match static_dim {
                Some(n) => ctx.builder.const_i64((n.max(1) - 1) / 2),
                None => {
                    let ax0 = ctx.builder.const_i64_vec(&[0]);
                    let dim_s = ctx.builder.squeeze(dim_1d, Some(ax0));
                    let dim_m1 = ctx.builder.sub(dim_s, one);
                    ctx.builder.div(dim_m1, two)
                }
            };
            let mut v = ctx.builder.gather(sorted_vals, mid_idx, norm_dim);
            let mut i = ctx.builder.gather(sorted_inds, mid_idx, norm_dim);
            if keepdim {
                v = ctx.builder.unsqueeze(v, &[norm_dim]);
                i = ctx.builder.unsqueeze(i, &[norm_dim]);
            }
            if let Some((is_nan, _, None)) = other_nan {
                let is_nan_i = ctx.builder.cast(is_nan, DataType::Int64);
                let ax = ctx.builder.const_i64_vec(&[norm_dim]);
                let max_nan = ctx
                    .builder
                    .reduce("ReduceMax", is_nan_i, Some(ax), keepdim, false);
                let has_nan = ctx.builder.cast(max_nan, DataType::Bool);
                let first_nan_idx = ctx.builder.emit1(
                    "ArgMax",
                    vec![Some(is_nan_i)],
                    DataType::Int64,
                    vec![
                        ("axis", Attribute::Int(norm_dim)),
                        ("keepdims", Attribute::Int(i64::from(keepdim))),
                        ("select_last_index", Attribute::Int(0)),
                    ],
                );
                let nan_s = ctx.builder.const_scalar(f64::NAN, dt)?;
                v = ctx.builder.where_op(has_nan, nan_s, v);
                i = ctx.builder.where_op(has_nan, first_nan_idx, i);
            }
            (v, i)
        }
    };
    Ok(vec![vals, inds])
}

/// Lower `aten.mode.default(self, dim=-1, keepdim=False) -> (values, indices)` in O(N) space
/// using sorted-run lengths (breaking ties toward the smallest value and returning PyTorch CPU's
/// last-occurrence index within the winning run).
fn lower_mode(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 1, Some(-1))?;
    let keepdim = ctx.bool_arg("keepdim", 2, Some(false))?;
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.mode requires known input rank"))?;
    let norm_dim = ctx.normalize_axis(dim, rank)?;
    let (static_dim, dim_1d) = axis_extent_1d(ctx, x, norm_dim);

    // 1. Sort ascending stably along `norm_dim`: equal runs are contiguous and sorted by original index.
    let (s_vals, s_inds) = topk_sorted(ctx, x, dim_1d, norm_dim, false);

    // 2. Identify run starts & run ends in O(N) space using adjacent slices.
    let ax_1d = ctx.builder.const_i64_vec(&[norm_dim]);
    let zero_1d = ctx.builder.const_i64_vec(&[0]);
    let one_1d = ctx.builder.const_i64_vec(&[1]);
    let n_minus_1 = match static_dim {
        Some(n) => ctx.builder.const_i64_vec(&[(n - 1).max(0)]),
        None => {
            let zero_s = ctx.builder.const_i64(0);
            let sub = ctx.builder.sub(dim_1d, one_1d);
            ctx.builder.max2(sub, zero_s)
        }
    };
    let prev = ctx
        .builder
        .slice(s_vals, zero_1d, n_minus_1, Some(ax_1d), None);
    let curr = ctx.builder.slice(s_vals, one_1d, dim_1d, Some(ax_1d), None);
    let adj_eq = ctx.builder.equal(curr, prev);
    let is_new_tail = ctx.builder.not(adj_eq);

    // Shape with extent 1 along `norm_dim` for boundary true flags.
    let boundary_shape = if let Some(sh) = ctx.builder.known_shape(x)
        && let Some(mut dims) = sh
            .iter()
            .map(|d| d.as_static().map(|v| v as i64))
            .collect::<Option<Vec<_>>>()
    {
        dims[norm_dim as usize] = 1;
        ctx.builder.const_i64_vec(&dims)
    } else {
        let mut parts = Vec::new();
        if norm_dim > 0 {
            parts.push(ctx.builder.shape(x, Some(0), Some(norm_dim)));
        }
        parts.push(one_1d);
        if (norm_dim as usize) + 1 < rank {
            parts.push(ctx.builder.shape(x, Some(norm_dim + 1), None));
        }
        if parts.len() == 1 {
            parts[0]
        } else {
            ctx.builder.concat(&parts, 0)
        }
    };
    let true_boundary = ctx
        .builder
        .constant_of_shape_int(boundary_shape, 1, DataType::Bool)?;

    // `is_new` marks run starts; `is_end` marks run ends (the last occurrence of each value).
    let is_new = ctx.builder.concat(&[true_boundary, is_new_tail], norm_dim);
    let is_end = ctx.builder.concat(&[is_new_tail, true_boundary], norm_dim);

    // 3. Assign 0-based run IDs and accumulate exact run counts with O(N) ScatterElements(add).
    let is_new_i = ctx.builder.cast(is_new, DataType::Int64);
    let dim_s = ctx.builder.const_i64(norm_dim);
    let run_id_1based = ctx.builder.emit1(
        "CumSum",
        vec![Some(is_new_i), Some(dim_s)],
        DataType::Int64,
        Vec::new(),
    );
    let one_s = ctx.builder.const_i64(1);
    let run_id = ctx.builder.sub(run_id_1based, one_s);

    let full_shape = ctx.builder.shape(s_vals, None, None);
    let zeros = ctx
        .builder
        .constant_of_shape_int(full_shape, 0, DataType::Int64)?;
    let ones = ctx
        .builder
        .constant_of_shape_int(full_shape, 1, DataType::Int64)?;
    let run_counts = ctx
        .builder
        .scatter_elements(zeros, run_id, ones, norm_dim, Some("add"));
    let elem_counts = ctx.builder.gather_elements(run_counts, run_id, norm_dim);

    // Keep counts only at run-end positions so `ArgMax(select_last_index=0)` picks the first
    // (smallest-value) maximum-frequency run AND its last occurrence index (matching PyTorch CPU).
    let zero_s = ctx.builder.const_i64(0);
    let end_counts = ctx.builder.where_op(is_end, elem_counts, zero_s);
    let best_pos = ctx.builder.emit1(
        "ArgMax",
        vec![Some(end_counts)],
        DataType::Int64,
        vec![
            ("axis", Attribute::Int(norm_dim)),
            ("keepdims", Attribute::Int(1)),
            ("select_last_index", Attribute::Int(0)),
        ],
    );
    let mut vals = ctx.builder.gather_elements(s_vals, best_pos, norm_dim);
    let mut inds = ctx.builder.gather_elements(s_inds, best_pos, norm_dim);
    if !keepdim {
        vals = ctx.builder.squeeze(vals, Some(ax_1d));
        inds = ctx.builder.squeeze(inds, Some(ax_1d));
    }
    Ok(vec![vals, inds])
}

/// Lower `aten.argsort.default` / `aten.argsort.stable` -> indices output of `TopK`.
fn lower_argsort(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let (dim, descending) = if target == "aten.argsort.stable" {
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
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.argsort requires known input rank"))?;
    let norm_dim = ctx.normalize_axis(dim, rank)?;
    let (_, dim_1d) = axis_extent_1d(ctx, x, norm_dim);
    let (_, inds) = topk_sorted(ctx, x, dim_1d, norm_dim, descending);
    Ok(vec![inds])
}

/// Overflow-safe `aten.hypot(self, other)` = `max(|a|,|b|) * sqrt(1 + (min(|a|,|b|)/max(|a|,|b|))^2)`.
fn lower_hypot(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
    let abs_a = ctx.builder.abs(av);
    let abs_b = ctx.builder.abs(bv);
    let big = ctx.builder.max2(abs_a, abs_b);
    let small = ctx.builder.min2(abs_a, abs_b);
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let is_zero = ctx.builder.equal(big, zero);
    let safe_big = ctx.builder.where_op(is_zero, one, big);
    let ratio = ctx.builder.div(small, safe_big);
    let r2 = ctx.builder.mul(ratio, ratio);
    let one_plus_r2 = ctx.builder.add(one, r2);
    let root = ctx.builder.sqrt(one_plus_r2);
    let res = ctx.builder.mul(big, root);
    Ok(vec![ctx.builder.where_op(is_zero, zero, res)])
}

/// Lower `aten.heaviside.default(self, values)`.
fn lower_heaviside(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("values", 1)?;
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let lt = ctx.builder.less(av, zero);
    let eq = ctx.builder.equal(av, zero);
    let non_zero = ctx.builder.where_op(lt, zero, one);
    Ok(vec![ctx.builder.where_op(eq, bv, non_zero)])
}

/// Lower `aten.fmax` / `aten.fmin` (NaN-ignoring elementwise max/min).
fn lower_fminmax(ctx: &mut LoweringCtx<'_, '_>, is_max: bool) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
    let mm = if is_max {
        ctx.builder.max2(av, bv)
    } else {
        ctx.builder.min2(av, bv)
    };
    if !dt.is_float() {
        return Ok(vec![mm]);
    }
    let a_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(av)], DataType::Bool, Vec::new());
    let b_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(bv)], DataType::Bool, Vec::new());
    let pick_b = ctx.builder.where_op(a_nan, bv, mm);
    Ok(vec![ctx.builder.where_op(b_nan, av, pick_b)])
}

/// Lower `aten.isclose` and `aten.allclose` with full `equal_nan` support.
fn lower_isclose(ctx: &mut LoweringCtx<'_, '_>, reduce_all: bool) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let rtol = ctx.float_arg("rtol", 2, Some(1e-5))?;
    let atol = ctx.float_arg("atol", 3, Some(1e-8))?;
    let equal_nan = ctx.bool_arg("equal_nan", 4, Some(false))?;

    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
    let atol_v = ctx.builder.const_scalar(atol, dt)?;
    let rtol_v = ctx.builder.const_scalar(rtol, dt)?;
    let diff = ctx.builder.sub(av, bv);
    let lhs = ctx.builder.abs(diff);
    let abs_b = ctx.builder.abs(bv);
    let scaled_b = ctx.builder.mul(rtol_v, abs_b);
    let rhs = ctx.builder.add(atol_v, scaled_b);
    // Require finite `|a - b|` in the tolerance branch so `isclose(1.0, inf)` and
    // `isclose(-inf, inf)` evaluate to false, while exact `Equal` still admits `inf == inf`.
    let tol_le = ctx.builder.less_or_equal(lhs, rhs);
    let within_tol = if dt.is_float() {
        let pos_inf = ctx.builder.const_scalar(f64::INFINITY, dt)?;
        let lhs_finite = ctx.builder.less(lhs, pos_inf);
        ctx.builder.and(lhs_finite, tol_le)
    } else {
        tol_le
    };
    let exact_eq = ctx.builder.equal(av, bv);
    let mut close = ctx.builder.or(within_tol, exact_eq);
    if equal_nan && dt.is_float() {
        let a_nan = ctx
            .builder
            .emit1("IsNaN", vec![Some(av)], DataType::Bool, Vec::new());
        let b_nan = ctx
            .builder
            .emit1("IsNaN", vec![Some(bv)], DataType::Bool, Vec::new());
        let both_nan = ctx.builder.and(a_nan, b_nan);
        close = ctx.builder.or(close, both_nan);
    }
    if !reduce_all {
        return Ok(vec![close]);
    }
    let close_i = ctx.builder.cast(close, DataType::Int64);
    let min_v = ctx.builder.reduce("ReduceMin", close_i, None, false, false);
    Ok(vec![ctx.builder.cast(min_v, DataType::Bool)])
}

/// Lower `aten.equal.default(self, other) -> bool`.
fn lower_equal(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.tensor_arg("self", 0)?;
    let b = ctx.tensor_arg("other", 1)?;
    let eq = ctx.builder.equal(a, b);
    let eq_i = ctx.builder.cast(eq, DataType::Int64);
    let all_eq = ctx.builder.reduce("ReduceMin", eq_i, None, false, false);
    Ok(vec![ctx.builder.cast(all_eq, DataType::Bool)])
}

/// Lower `aten.bilinear.default(input1, input2, weight, bias=None)`.
fn lower_bilinear(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x1 = ctx.tensor_arg("input1", 0)?;
    let x2 = ctx.tensor_arg("input2", 1)?;
    let w = ctx.tensor_arg("weight", 2)?;
    let bias = ctx.opt_tensor_arg("bias", 3)?;

    let batch_sh = ctx.builder.shape(x1, Some(0), Some(-1));
    let in1_sh = ctx.builder.shape(x1, Some(-1), None);
    let in2_sh = ctx.builder.shape(x2, Some(-1), None);
    let out_sh = ctx.builder.shape(w, Some(0), Some(1));

    let w_perm = ctx.builder.transpose(w, vec![1, 0, 2]);
    let flat_cols = ctx.builder.mul(out_sh, in2_sh);
    let w_flat_sh = ctx.builder.concat(&[in1_sh, flat_cols], 0);
    let w_flat = ctx.builder.reshape(w_perm, w_flat_sh, false);

    let tmp = ctx.builder.matmul(x1, w_flat);
    let tmp_sh = ctx.builder.concat(&[batch_sh, out_sh, in2_sh], 0);
    let tmp_3d = ctx.builder.reshape(tmp, tmp_sh, false);

    let x2_u = ctx.builder.unsqueeze(x2, &[-1]);
    let prod = ctx.builder.matmul(tmp_3d, x2_u);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let mut out = ctx.builder.squeeze(prod, Some(neg1));
    if let Some(b) = bias {
        let dt = ctx.builder.dtype(out);
        let b_cast = ctx.builder.cast(b, dt);
        out = ctx.builder.add(out, b_cast);
    }
    Ok(vec![out])
}

/// Lower `aten.complex(real, imag)` -> packed `[..., 2]` complex tensor.
fn lower_complex(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let real = ctx.tensor_arg("real", 0)?;
    let imag = ctx.tensor_arg("imag", 1)?;
    let dt = ctx.builder.dtype(real);
    let imag_c = ctx.builder.cast(imag, dt);
    let same_shape = match (
        ctx.builder.known_shape(real),
        ctx.builder.known_shape(imag_c),
    ) {
        (Some(sr), Some(si)) => sr == si,
        _ => false,
    };
    let (r_ready, i_ready) = if same_shape {
        (real, imag_c)
    } else {
        let zero = ctx.builder.const_scalar(0.0, dt)?;
        let imag_zero = ctx.builder.mul(imag_c, zero);
        let b_ref = ctx.builder.add(real, imag_zero);
        let b_sh = ctx.builder.shape(b_ref, None, None);
        (
            ctx.builder.expand(real, b_sh),
            ctx.builder.expand(imag_c, b_sh),
        )
    };
    let r_u = ctx.builder.unsqueeze(r_ready, &[-1]);
    let i_u = ctx.builder.unsqueeze(i_ready, &[-1]);
    let out = ctx.builder.concat(&[r_u, i_u], -1);
    ctx.builder.mark_complex(out);
    Ok(vec![out])
}

/// Lower `aten.polar(abs, angle)` -> packed `[..., 2]` complex tensor `[abs*cos(angle), abs*sin(angle)]`.
fn lower_polar(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let abs_v = ctx.tensor_arg("abs", 0)?;
    let angle = ctx.tensor_arg("angle", 1)?;
    let dt = ctx.builder.dtype(abs_v);
    let ang_c = ctx.builder.cast(angle, dt);
    let cos_a = ctx.builder.emit1("Cos", vec![Some(ang_c)], dt, Vec::new());
    let sin_a = ctx.builder.emit1("Sin", vec![Some(ang_c)], dt, Vec::new());
    let re_v = ctx.builder.mul(abs_v, cos_a);
    let im_v = ctx.builder.mul(abs_v, sin_a);
    let re = ctx.builder.unsqueeze(re_v, &[-1]);
    let im = ctx.builder.unsqueeze(im_v, &[-1]);
    let out = ctx.builder.concat(&[re, im], -1);
    ctx.builder.mark_complex(out);
    Ok(vec![out])
}

/// Lower `aten.linalg_cross` and `aten.cross`.
fn lower_cross(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.tensor_arg("self", 0)?;
    let b = ctx.tensor_arg("other", 1)?;
    let dim = match ctx.opt_int_arg("dim", 2)? {
        Some(d) => d,
        None => {
            // Find the first dimension of size 3 (or default -1).
            ctx.builder
                .known_shape(a)
                .and_then(|s| s.iter().position(|d| d.as_static() == Some(3)))
                .map(|i| i as i64)
                .unwrap_or(-1)
        }
    };
    let dt = ctx.builder.dtype(a);
    let b = ctx.builder.cast(b, dt);
    let a_parts = ctx.builder.emit(
        "Split",
        vec![Some(a)],
        &[dt, dt, dt],
        vec![
            ("axis", Attribute::Int(dim)),
            ("num_outputs", Attribute::Int(3)),
        ],
    );
    let b_parts = ctx.builder.emit(
        "Split",
        vec![Some(b)],
        &[dt, dt, dt],
        vec![
            ("axis", Attribute::Int(dim)),
            ("num_outputs", Attribute::Int(3)),
        ],
    );
    let p12 = ctx.builder.mul(a_parts[1], b_parts[2]);
    let p21 = ctx.builder.mul(a_parts[2], b_parts[1]);
    let c0 = ctx.builder.sub(p12, p21);
    let p20 = ctx.builder.mul(a_parts[2], b_parts[0]);
    let p02 = ctx.builder.mul(a_parts[0], b_parts[2]);
    let c1 = ctx.builder.sub(p20, p02);
    let p01 = ctx.builder.mul(a_parts[0], b_parts[1]);
    let p10 = ctx.builder.mul(a_parts[1], b_parts[0]);
    let c2 = ctx.builder.sub(p01, p10);
    Ok(vec![ctx.builder.concat(&[c0, c1, c2], dim)])
}

/// Lower `aten.rrelu_with_noise_functional(self, noise, lower, upper, training)`.
fn lower_rrelu_with_noise(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let noise = ctx.tensor_arg("noise", 1)?;
    let lower_v = ctx.float_arg("lower", 2, Some(0.125))?;
    let upper_v = ctx.float_arg("upper", 3, Some(1.0 / 3.0))?;
    let training = ctx.bool_arg("training", 4, Some(false))?;
    if training {
        return Err(ctx.err(
            "aten.rrelu_with_noise_functional with training=True requires stochastic noise; export in eval() mode",
        ));
    }
    let dt = ctx.builder.dtype(x);
    let alpha = ((lower_v + upper_v) / 2.0) as f32;
    let out = ctx.builder.emit1(
        "LeakyRelu",
        vec![Some(x)],
        dt,
        vec![("alpha", Attribute::Float(alpha))],
    );
    Ok(vec![out, ctx.builder.identity(noise)])
}

/// Lower `aten._grouped_mm(self, mat2, offs=None, bias=None, out_dtype=None)`.
fn lower_grouped_mm(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut a = ctx.tensor_arg("self", 0)?;
    let mut b = ctx.tensor_arg("mat2", 1)?;
    let offs = ctx.opt_tensor_arg("offs", 2)?;
    let mut bias = ctx.opt_tensor_arg("bias", 3)?;
    let out_dtype = ctx.opt_dtype_arg("out_dtype", 4)?;

    if let Some(odt) = out_dtype {
        a = ctx.builder.cast(a, odt);
        b = ctx.builder.cast(b, odt);
        bias = bias.map(|v| ctx.builder.cast(v, odt));
    }

    let Some(offs_t) = offs else {
        let mut res = ctx.builder.matmul(a, b);
        if let Some(bi) = bias {
            res = ctx.builder.add(res, bi);
        }
        return Ok(vec![res]);
    };

    let a_rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("_grouped_mm requires known operand ranks"))?;
    let b_rank = ctx
        .builder
        .rank(b)
        .ok_or_else(|| ctx.err("_grouped_mm requires known operand ranks"))?;
    let groups = ctx
        .builder
        .known_shape(offs_t)
        .and_then(|s| s.first())
        .and_then(|d| d.as_static())
        .ok_or_else(|| ctx.err("_grouped_mm with offs requires a static number of groups"))?;

    let a_is_2d = a_rank == 2;
    let b_is_2d = b_rank == 2;
    let ends = ctx.builder.cast(offs_t, DataType::Int64);
    let mut start = ctx.builder.const_i64_vec(&[0]);
    let mut outputs = Vec::with_capacity(groups);

    for i in 0..groups {
        let idx_1d = ctx.builder.const_i64_vec(&[i as i64]);
        let idx_s = ctx.builder.const_i64(i as i64);
        let end = ctx.builder.gather(ends, idx_1d, 0);
        let a_slice = if a_is_2d {
            let ax = ctx.builder.const_i64_vec(&[if b_is_2d { 1 } else { 0 }]);
            ctx.builder.slice(a, start, end, Some(ax), None)
        } else {
            ctx.builder.gather(a, idx_s, 0)
        };
        let b_slice = if b_is_2d {
            let ax = ctx.builder.const_i64_vec(&[if a_is_2d { 0 } else { 1 }]);
            ctx.builder.slice(b, start, end, Some(ax), None)
        } else {
            ctx.builder.gather(b, idx_s, 0)
        };
        let mut prod = ctx.builder.matmul(a_slice, b_slice);
        if let Some(bi) = bias {
            let gb = if ctx.builder.rank(bi).unwrap_or(1) > 1 {
                ctx.builder.gather(bi, idx_s, 0)
            } else {
                bi
            };
            prod = ctx.builder.add(prod, gb);
        }
        if a_is_2d && b_is_2d {
            prod = ctx.builder.unsqueeze(prod, &[0]);
        }
        outputs.push(prod);
        start = end;
    }

    if a_is_2d && b_is_2d {
        return Ok(vec![ctx.builder.concat(&outputs, 0)]);
    }
    let axis = if a_is_2d { 0 } else { 1 };
    Ok(vec![ctx.builder.concat(&outputs, axis)])
}

/// Lower `aten.is_nonzero.default(self) -> bool`.
fn lower_is_nonzero(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let size = ctx.builder.size(x);
    let one = ctx.builder.const_i64(1);
    let is_one = ctx.builder.equal(size, one);
    let as_bool = ctx.builder.cast(x, DataType::Bool);
    let as_i64 = ctx.builder.cast(as_bool, DataType::Int64);
    let any_true = ctx.builder.reduce("ReduceMax", as_i64, None, false, false);
    let any_bool = ctx.builder.cast(any_true, DataType::Bool);
    Ok(vec![ctx.builder.and(is_one, any_bool)])
}

/// Lower `aten.stft.default` -> native ONNX `STFT`.
fn lower_stft(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let n_fft = ctx.int_arg("n_fft", 1, None)?;
    let hop_length = ctx.opt_int_arg("hop_length", 2)?.unwrap_or(n_fft / 4);
    let win_length = ctx.opt_int_arg("win_length", 3)?;
    let window = ctx.opt_tensor_arg("window", 4)?;
    let normalized = ctx.bool_arg("normalized", 5, Some(false))?;
    let onesided = ctx.bool_arg("onesided", 6, Some(true))?;
    let dt = ctx.builder.dtype(x);

    let is_rank1 = ctx.builder.rank(x) == Some(1);
    if is_rank1 {
        x = ctx.builder.unsqueeze(x, &[0, -1]);
    } else {
        x = ctx.builder.unsqueeze(x, &[-1]);
    }

    let win_ready = if let Some(w) = window {
        ctx.builder.cast(w, dt)
    } else if let Some(wl) = win_length {
        if wl < n_fft {
            let left = (n_fft - wl) / 2;
            let right = n_fft - left - wl;
            let sh_l = ctx.builder.const_i64_vec(&[left]);
            let z_l = ctx.builder.constant_of_shape(sh_l, 0.0, dt)?;
            let sh_w = ctx.builder.const_i64_vec(&[wl]);
            let ones = ctx.builder.constant_of_shape(sh_w, 1.0, dt)?;
            let sh_r = ctx.builder.const_i64_vec(&[right]);
            let z_r = ctx.builder.constant_of_shape(sh_r, 0.0, dt)?;
            ctx.builder.concat(&[z_l, ones, z_r], 0)
        } else {
            let sh_n = ctx.builder.const_i64_vec(&[n_fft]);
            ctx.builder.constant_of_shape(sh_n, 1.0, dt)?
        }
    } else {
        let sh_n = ctx.builder.const_i64_vec(&[n_fft]);
        ctx.builder.constant_of_shape(sh_n, 1.0, dt)?
    };

    let hop_t = ctx.builder.const_i64(hop_length);
    let dft_t = ctx.builder.const_i64(n_fft);
    let stft = ctx.builder.emit1(
        "STFT",
        vec![Some(x), Some(hop_t), Some(win_ready), Some(dft_t)],
        dt,
        vec![("onesided", Attribute::Int(i64::from(onesided)))],
    );
    let mut out = ctx.builder.transpose(stft, vec![0, 2, 1, 3]);
    if is_rank1 {
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        out = ctx.builder.squeeze(out, Some(ax0));
    }
    if normalized {
        let scale = ctx.builder.const_scalar((n_fft as f64).sqrt(), dt)?;
        out = ctx.builder.div(out, scale);
    }
    Ok(vec![out])
}
