//! Lowering for standard ONNX linalg operators (no `com.microsoft` additions) and
//! remaining `core.py` ATen operators.

use onnx_runtime_ir::{Attribute, DataType, Graph, ValueId};

use crate::builder::IrBuilder;
use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};
use crate::promotion::PromotionKind;
use crate::{DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Standard ONNX linalg ops
        "aten._linalg_det.default"
            | "aten.linalg_vector_norm.default"
            | "aten.linalg_matrix_norm.default"
            | "aten.linalg_matrix_norm.str_ord"
            | "aten.linalg_norm.default"
            | "aten.norm.Scalar"
            | "aten.norm.ScalarOpt_dim"
            | "aten.linalg_diagonal.default"
            | "aten.linalg_vecdot.default"
            | "aten.linalg_multi_dot.default"
            | "aten.linalg_householder_product.default"
            | "aten.linalg_vander.default"
            | "aten.addbmm.default"
            | "aten.addmv.default"
            | "aten.addr.default"
            | "aten.outer.default"
            | "aten.kron.default"
            | "aten.tensordot.default"
            | "aten.tril_indices.default"
            | "aten.triu_indices.default"
            // Remaining core.py ops
            | "aten.round.decimals"
            | "aten.gcd.default"
            | "aten.lcm.default"
            | "aten.ldexp.Tensor"
            | "aten.frexp.Tensor"
            | "aten.renorm.default"
            | "aten.take.default"
            | "aten.put.default"
            | "aten.masked_scatter.default"
            | "aten.index_add.default"
            | "aten.diagonal_scatter.default"
            | "aten.unfold.default"
            | "aten.movedim.int"
            | "aten.moveaxis.int"
            | "aten.swapaxes.default"
            | "aten.swapdims.default"
            | "aten.meshgrid.default"
            | "aten.meshgrid.indexing"
            | "aten.cartesian_prod.default"
            | "aten.combinations.default"
            | "aten.block_diag.default"
            | "aten.diff.default"
            | "aten.gradient.scalarint"
            | "aten.trapezoid.x"
            | "aten.trapezoid.dx"
            | "aten.cumulative_trapezoid.dx"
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
        "aten._linalg_det.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dt = ctx.builder.dtype(x);
            Ok(vec![ctx.builder.emit1(
                "Det",
                vec![Some(x)],
                dt,
                Vec::new(),
            )])
        }
        "aten.linalg_vector_norm.default" => lower_vector_norm(ctx),
        "aten.linalg_matrix_norm.default" | "aten.linalg_matrix_norm.str_ord" => {
            lower_matrix_norm(ctx)
        }
        "aten.linalg_norm.default" | "aten.norm.Scalar" | "aten.norm.ScalarOpt_dim" => {
            lower_norm(ctx, target)
        }
        "aten.linalg_diagonal.default" => {
            // Same semantics as aten.diagonal(self, offset=0, dim1=-2, dim2=-1)
            let x = ctx.tensor_arg("self", 0)?;
            let offset = ctx.int_arg("offset", 1, Some(0))?;
            let dim1 = ctx.int_arg("dim1", 2, Some(-2))?;
            let dim2 = ctx.int_arg("dim2", 3, Some(-1))?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("linalg_diagonal requires known input rank >= 2"))?;
            let d1 = ctx.normalize_axis(dim1, rank)? as usize;
            let d2 = ctx.normalize_axis(dim2, rank)? as usize;
            let mut perm: Vec<i64> = (0..rank)
                .filter(|&i| i != d1 && i != d2)
                .map(|i| i as i64)
                .collect();
            perm.push(d1 as i64);
            perm.push(d2 as i64);
            let xp = if perm.iter().enumerate().all(|(i, &p)| p == i as i64) {
                x
            } else {
                ctx.builder.transpose(x, perm)
            };
            Ok(vec![crate::ops::residual::extract_diagonal_last2(
                ctx, xp, offset,
            )?])
        }
        "aten.linalg_vecdot.default" => {
            let x = ctx.tensor_arg("x", 0)?;
            let y = ctx.tensor_arg("y", 1)?;
            let dim = ctx.int_arg("dim", 2, Some(-1))?;
            let dt = ctx.builder.dtype(x);
            let yc = ctx.builder.cast(y, dt);
            let prod = ctx.builder.mul(x, yc);
            let ax = ctx.builder.const_i64_vec(&[dim]);
            Ok(vec![ctx.builder.reduce(
                "ReduceSum",
                prod,
                Some(ax),
                false,
                false,
            )])
        }
        "aten.linalg_multi_dot.default" => lower_multi_dot(ctx),
        "aten.linalg_householder_product.default" => lower_householder_product(ctx),
        "aten.linalg_vander.default" => lower_vander(ctx),
        "aten.addbmm.default" => {
            let self_t = ctx.tensor_arg("self", 0)?;
            let b1 = ctx.tensor_arg("batch1", 1)?;
            let b2 = ctx.tensor_arg("batch2", 2)?;
            let beta = ctx.float_arg("beta", 3, Some(1.0))?;
            let alpha = ctx.float_arg("alpha", 4, Some(1.0))?;
            let dt = ctx.builder.dtype(b1);
            let mm = ctx.builder.matmul(b1, b2);
            let ax0 = ctx.builder.const_i64_vec(&[0]);
            let mut sum = ctx.builder.reduce("ReduceSum", mm, Some(ax0), false, false);
            if (alpha - 1.0).abs() > 0.0 {
                let av = ctx.builder.const_scalar(alpha, dt)?;
                sum = ctx.builder.mul(sum, av);
            }
            if beta == 0.0 {
                return Ok(vec![sum]);
            }
            let mut s = ctx.builder.cast(self_t, dt);
            if (beta - 1.0).abs() > 0.0 {
                let bv = ctx.builder.const_scalar(beta, dt)?;
                s = ctx.builder.mul(s, bv);
            }
            Ok(vec![ctx.builder.add(s, sum)])
        }
        "aten.addmv.default" => {
            let self_t = ctx.tensor_arg("self", 0)?;
            let mat = ctx.tensor_arg("mat", 1)?;
            let vec_t = ctx.tensor_arg("vec", 2)?;
            let beta = ctx.float_arg("beta", 3, Some(1.0))?;
            let alpha = ctx.float_arg("alpha", 4, Some(1.0))?;
            let dt = ctx.builder.dtype(mat);
            let mut prod = ctx.builder.matmul(mat, vec_t);
            if (alpha - 1.0).abs() > 0.0 {
                let av = ctx.builder.const_scalar(alpha, dt)?;
                prod = ctx.builder.mul(prod, av);
            }
            if beta == 0.0 {
                return Ok(vec![prod]);
            }
            let mut s = ctx.builder.cast(self_t, dt);
            if (beta - 1.0).abs() > 0.0 {
                let bv = ctx.builder.const_scalar(beta, dt)?;
                s = ctx.builder.mul(s, bv);
            }
            Ok(vec![ctx.builder.add(s, prod)])
        }
        "aten.addr.default" => {
            let self_t = ctx.tensor_arg("self", 0)?;
            let v1 = ctx.tensor_arg("vec1", 1)?;
            let v2 = ctx.tensor_arg("vec2", 2)?;
            let beta = ctx.float_arg("beta", 3, Some(1.0))?;
            let alpha = ctx.float_arg("alpha", 4, Some(1.0))?;
            let dt = ctx.builder.dtype(self_t);
            let v1_c = ctx.builder.cast(v1, dt);
            let v2_c = ctx.builder.cast(v2, dt);
            let v_2 = ctx.builder.unsqueeze(v1_c, &[1]);
            let v_3 = ctx.builder.unsqueeze(v2_c, &[0]);
            let mut outer = ctx.builder.matmul(v_2, v_3);
            if (alpha - 1.0).abs() > 0.0 {
                let av = ctx.builder.const_scalar(alpha, dt)?;
                outer = ctx.builder.mul(outer, av);
            }
            if beta == 0.0 {
                return Ok(vec![outer]);
            }
            let mut s = self_t;
            if (beta - 1.0).abs() > 0.0 {
                let bv = ctx.builder.const_scalar(beta, dt)?;
                s = ctx.builder.mul(s, bv);
            }
            Ok(vec![ctx.builder.add(s, outer)])
        }
        "aten.outer.default" => {
            let a = ctx.scalar_or_tensor_arg("self", 0)?;
            let b = ctx.scalar_or_tensor_arg("vec2", 1)?;
            let (av, bv, _) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
            let a2 = ctx.builder.unsqueeze(av, &[1]);
            let b2 = ctx.builder.unsqueeze(bv, &[0]);
            Ok(vec![ctx.builder.mul(a2, b2)])
        }
        "aten.kron.default" => lower_kron(ctx),
        "aten.tensordot.default" => lower_tensordot(ctx),
        "aten.tril_indices.default" => lower_tri_indices(ctx, false),
        "aten.triu_indices.default" => lower_tri_indices(ctx, true),

        // ── Remaining core.py ops ───────────────────────────────────────────
        "aten.round.decimals" => {
            let x = ctx.tensor_arg("self", 0)?;
            let decimals = ctx.int_arg("decimals", 1, Some(0))?;
            if decimals == 0 {
                return Ok(vec![ctx.builder.round(x)]);
            }
            let dt = ctx.builder.dtype(x);
            let scale = 10.0f64.powi(decimals as i32);
            let sc = ctx.builder.const_scalar(scale, dt)?;
            let inv = ctx.builder.const_scalar(1.0 / scale, dt)?;
            let scaled = ctx.builder.mul(x, sc);
            let rounded = ctx.builder.round(scaled);
            Ok(vec![ctx.builder.mul(rounded, inv)])
        }
        "aten.gcd.default" => lower_gcd_lcm(ctx, false),
        "aten.lcm.default" => lower_gcd_lcm(ctx, true),
        "aten.ldexp.Tensor" => lower_ldexp(ctx),
        "aten.frexp.Tensor" => lower_frexp(ctx),
        "aten.renorm.default" => lower_renorm(ctx),
        "aten.take.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let idx = ctx.tensor_arg("index", 1)?;
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            let flat = ctx.builder.reshape(x, neg1, false);
            let idx_i64 = ctx.builder.cast(idx, DataType::Int64);
            Ok(vec![ctx.builder.gather(flat, idx_i64, 0)])
        }
        "aten.put.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let idx = ctx.tensor_arg("index", 1)?;
            let src = ctx.tensor_arg("source", 2)?;
            let accumulate = ctx.bool_arg("accumulate", 3, Some(false))?;
            let dt = ctx.builder.dtype(x);
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            let flat_x = ctx.builder.reshape(x, neg1, false);
            let v_4 = ctx.builder.cast(idx, DataType::Int64);
            let flat_idx = ctx.builder.reshape(v_4, neg1, false);
            let v_5 = ctx.builder.cast(src, dt);
            let flat_src = ctx.builder.reshape(v_5, neg1, false);
            let red = if accumulate { Some("add") } else { None };
            let scattered = ctx
                .builder
                .scatter_elements(flat_x, flat_idx, flat_src, 0, red);
            let orig_sh = ctx.builder.shape(x, None, None);
            Ok(vec![ctx.builder.reshape(scattered, orig_sh, true)])
        }
        "aten.masked_scatter.default" => lower_masked_scatter(ctx),
        "aten.index_add.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let dim = ctx.int_arg("dim", 1, None)?;
            let idx = ctx.tensor_arg("index", 2)?;
            let mut src = ctx.tensor_arg("source", 3)?;
            let alpha = ctx.opt_float_arg("alpha", 4)?.unwrap_or(1.0);
            let dt = ctx.builder.dtype(x);
            src = ctx.builder.cast(src, dt);
            if (alpha - 1.0).abs() > 0.0 {
                let av = ctx.builder.const_scalar(alpha, dt)?;
                src = ctx.builder.mul(src, av);
            }
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("index_add requires known input rank"))?;
            let norm_dim = ctx.normalize_axis(dim, rank)? as usize;
            let idx_i64 = ctx.builder.cast(idx, DataType::Int64);
            let unsq_axes: Vec<i64> = (0..rank)
                .filter(|&i| i != norm_dim)
                .map(|i| i as i64)
                .collect();
            let idx_u = if unsq_axes.is_empty() {
                idx_i64
            } else {
                ctx.builder.unsqueeze(idx_i64, &unsq_axes)
            };
            let src_sh = ctx.builder.shape(src, None, None);
            let idx_b = ctx.builder.expand(idx_u, src_sh);
            Ok(vec![ctx.builder.scatter_elements(
                x,
                idx_b,
                src,
                norm_dim as i64,
                Some("add"),
            )])
        }
        "aten.diagonal_scatter.default" => lower_diagonal_scatter(ctx),
        "aten.unfold.default" => lower_unfold(ctx),
        "aten.movedim.int" | "aten.moveaxis.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let src = ctx.int_arg("source", 1, None)?;
            let dst = ctx.int_arg("destination", 2, None)?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("movedim requires known input rank"))?;
            let s = ctx.normalize_axis(src, rank)? as usize;
            let d = ctx.normalize_axis(dst, rank)? as usize;
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            let moved = perm.remove(s);
            perm.insert(d, moved);
            Ok(vec![ctx.builder.transpose(x, perm)])
        }
        "aten.swapaxes.default" | "aten.swapdims.default" => {
            let x = ctx.tensor_arg("self", 0)?;
            let d0 = ctx.int_arg("axis0", 1, None)?;
            let d1 = ctx.int_arg("axis1", 2, None)?;
            let rank = ctx
                .builder
                .rank(x)
                .ok_or_else(|| ctx.err("swapaxes requires known input rank"))?;
            let a = ctx.normalize_axis(d0, rank)? as usize;
            let b = ctx.normalize_axis(d1, rank)? as usize;
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            perm.swap(a, b);
            Ok(vec![ctx.builder.transpose(x, perm)])
        }
        "aten.meshgrid.default" | "aten.meshgrid.indexing" => lower_meshgrid(ctx),
        "aten.cartesian_prod.default" => lower_cartesian_prod(ctx),
        "aten.combinations.default" => lower_combinations(ctx),
        "aten.block_diag.default" => lower_block_diag(ctx),
        "aten.diff.default" => lower_diff(ctx),
        "aten.gradient.scalarint" => lower_gradient(ctx),
        "aten.trapezoid.x" | "aten.trapezoid.dx" | "aten.cumulative_trapezoid.dx" => {
            lower_trapezoid(ctx, target)
        }
        _ => unreachable!(),
    }
}

fn lower_vector_norm(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let ord = ctx.float_arg("ord", 1, Some(2.0))?;
    let dim_opt = ctx.opt_ints_arg("dim", 2)?;
    let keepdim = ctx.bool_arg("keepdim", 3, Some(false))?;
    if let Some(dt) = ctx.opt_dtype_arg("dtype", 4)? {
        x = ctx.builder.cast(x, dt);
    }
    emit_vector_norm(ctx, x, ord, dim_opt.as_deref(), keepdim)
}

fn emit_vector_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    ord: f64,
    dims: Option<&[i64]>,
    keepdim: bool,
) -> Result<Vec<ValueId>> {
    let dt = ctx.builder.dtype(x);
    let axes = dims
        .filter(|d| !d.is_empty())
        .map(|d| ctx.builder.const_i64_vec(d));
    if ord.is_infinite() {
        let abs_x = ctx.builder.abs(x);
        let op = if ord > 0.0 { "ReduceMax" } else { "ReduceMin" };
        return Ok(vec![ctx.builder.reduce(op, abs_x, axes, keepdim, false)]);
    }
    if ord == 0.0 {
        let as_bool = ctx.builder.cast(x, DataType::Bool);
        let as_dt = ctx.builder.cast(as_bool, dt);
        return Ok(vec![ctx.builder.reduce(
            "ReduceSum",
            as_dt,
            axes,
            keepdim,
            false,
        )]);
    }
    if (ord - 1.0).abs() == 0.0 {
        return Ok(vec![
            ctx.builder.reduce("ReduceL1", x, axes, keepdim, false),
        ]);
    }
    if (ord - 2.0).abs() == 0.0 {
        return Ok(vec![
            ctx.builder.reduce("ReduceL2", x, axes, keepdim, false),
        ]);
    }
    let base = if ord < 0.0 || (ord % 2.0).abs() > 0.0 {
        ctx.builder.abs(x)
    } else {
        x
    };
    let p_v = ctx.builder.const_scalar(ord, dt)?;
    let inv_p = ctx.builder.const_scalar(1.0 / ord, dt)?;
    let powed = ctx.builder.pow(base, p_v);
    let summed = ctx.builder.reduce("ReduceSum", powed, axes, keepdim, false);
    Ok(vec![ctx.builder.pow(summed, inv_p)])
}

fn lower_matrix_norm(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let is_complex = ctx.builder.is_complex(x);
    let dim = ctx.opt_ints_arg("dim", 2)?.unwrap_or_else(|| vec![-2, -1]);
    let keepdim = ctx.bool_arg("keepdim", 3, Some(false))?;
    if let Some(dt) = ctx.opt_dtype_arg("dtype", 4)? {
        x = ctx.builder.cast(x, dt);
        if is_complex {
            ctx.builder.mark_complex(x);
        }
    }
    let rank = ctx
        .builder
        .logical_rank(x)
        .ok_or_else(|| ctx.err("linalg_matrix_norm requires known input rank"))?;
    let d0 = ctx.normalize_axis(dim[0], rank)?;
    let d1 = ctx.normalize_axis(dim[1], rank)?;
    if let Ok(Some(ord_str)) = ctx.opt_str_arg("ord", 1) {
        if ord_str == "fro" {
            let norm = crate::ops::linalg::emit_scaled_frobenius_norm(
                ctx,
                x,
                is_complex,
                &[d0, d1],
                keepdim,
            )?;
            return Ok(vec![norm]);
        }
        if ord_str == "nuc" {
            return crate::ops::linalg::lower_svd_matrix_norm(
                ctx,
                x,
                d0,
                d1,
                keepdim,
                crate::ops::linalg::SvdMatrixNormKind::Nuclear,
            );
        }
        return Err(ctx.err(format!(
            "linalg_matrix_norm unsupported string ord '{ord_str}'; expected \"fro\" or \"nuc\""
        )));
    }
    let ord = ctx.float_arg("ord", 1, Some(2.0))?;
    if (ord - 2.0).abs() == 0.0 {
        return crate::ops::linalg::lower_svd_matrix_norm(
            ctx,
            x,
            d0,
            d1,
            keepdim,
            crate::ops::linalg::SvdMatrixNormKind::SpectralMax,
        );
    }
    if (ord + 2.0).abs() == 0.0 {
        return crate::ops::linalg::lower_svd_matrix_norm(
            ctx,
            x,
            d0,
            d1,
            keepdim,
            crate::ops::linalg::SvdMatrixNormKind::SpectralMin,
        );
    }
    let mag = if is_complex {
        crate::ops::complex::emit_complex_abs(ctx.builder, x)?
    } else {
        x
    };
    if (ord - 1.0).abs() == 0.0 {
        // max column L1 sum: sum over d0, max over d1
        let ax0 = ctx.builder.const_i64_vec(&[d0]);
        let col_sum = ctx.builder.reduce("ReduceL1", mag, Some(ax0), true, false);
        let ax1 = ctx.builder.const_i64_vec(&[d1]);
        let mut out = ctx
            .builder
            .reduce("ReduceMax", col_sum, Some(ax1), true, false);
        if !keepdim {
            let both = ctx.builder.const_i64_vec(&[d0, d1]);
            out = ctx.builder.squeeze(out, Some(both));
        }
        return Ok(vec![out]);
    }
    if (ord + 1.0).abs() == 0.0 {
        let ax0 = ctx.builder.const_i64_vec(&[d0]);
        let col_sum = ctx.builder.reduce("ReduceL1", mag, Some(ax0), true, false);
        let ax1 = ctx.builder.const_i64_vec(&[d1]);
        let mut out = ctx
            .builder
            .reduce("ReduceMin", col_sum, Some(ax1), true, false);
        if !keepdim {
            let both = ctx.builder.const_i64_vec(&[d0, d1]);
            out = ctx.builder.squeeze(out, Some(both));
        }
        return Ok(vec![out]);
    }
    if ord.is_infinite() {
        // max/min row L1 sum: sum over d1, max/min over d0
        let ax1 = ctx.builder.const_i64_vec(&[d1]);
        let row_sum = ctx.builder.reduce("ReduceL1", mag, Some(ax1), true, false);
        let ax0 = ctx.builder.const_i64_vec(&[d0]);
        let op = if ord > 0.0 { "ReduceMax" } else { "ReduceMin" };
        let mut out = ctx.builder.reduce(op, row_sum, Some(ax0), true, false);
        if !keepdim {
            let both = ctx.builder.const_i64_vec(&[d0, d1]);
            out = ctx.builder.squeeze(out, Some(both));
        }
        return Ok(vec![out]);
    }
    Err(ctx.err(format!(
        "aten.linalg_matrix_norm unsupported numeric ord={ord}; supported matrix norm orders are \
         \"fro\", \"nuc\", 1, -1, 2, -2, inf, -inf"
    )))
}

/// Lower `aten.linalg_multi_dot(tensors)` using classic O(n^3) matrix-chain DP when static shapes
/// are known (treating 1-D endpoint vectors as row/column matrices), falling back to left-to-right.
fn lower_multi_dot(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let tensors = ctx.tensor_list_arg("tensors", 0)?;
    if tensors.len() < 2 {
        return Err(ctx.err("linalg_multi_dot requires at least 2 tensors"));
    }
    let dt = ctx.builder.dtype(tensors[0]);
    let casted: Vec<ValueId> = tensors.iter().map(|&t| ctx.builder.cast(t, dt)).collect();

    let n = casted.len();
    if n == 2 {
        return Ok(vec![ctx.builder.matmul(casted[0], casted[1])]);
    }

    // Attempt to extract static matrix-chain dimensions `(p[0], p[1], ..., p[n])`.
    let mut chain_dims: Option<Vec<u128>> = Some(Vec::with_capacity(n + 1));
    for (idx, &t) in casted.iter().enumerate() {
        let Some(sh) = ctx.builder.known_shape(t) else {
            chain_dims = None;
            break;
        };
        let (rows, cols) = match sh.len() {
            1 if idx == 0 => {
                let Some(k) = sh[0].as_static() else {
                    chain_dims = None;
                    break;
                };
                (1u128, k as u128)
            }
            1 if idx + 1 == n => {
                let Some(k) = sh[0].as_static() else {
                    chain_dims = None;
                    break;
                };
                (k as u128, 1u128)
            }
            2 => {
                let (Some(r), Some(c)) = (sh[0].as_static(), sh[1].as_static()) else {
                    chain_dims = None;
                    break;
                };
                (r as u128, c as u128)
            }
            _ => {
                chain_dims = None;
                break;
            }
        };
        if let Some(ref mut p) = chain_dims {
            if idx == 0 {
                p.push(rows);
                p.push(cols);
            } else if *p.last().unwrap() == rows {
                p.push(cols);
            } else {
                chain_dims = None;
                break;
            }
        }
    }

    let Some(p) = chain_dims else {
        let mut acc = casted[0];
        for &t in &casted[1..] {
            acc = ctx.builder.matmul(acc, t);
        }
        return Ok(vec![acc]);
    };

    // Standard matrix-chain multiplication DP.
    let mut cost = vec![vec![0u128; n]; n];
    let mut split = vec![vec![0usize; n]; n];
    for len in 2..=n {
        for i in 0..=(n - len) {
            let j = i + len - 1;
            let mut best_cost = u128::MAX;
            let mut best_k = i;
            for k in i..j {
                let c = cost[i][k]
                    .saturating_add(cost[k + 1][j])
                    .saturating_add(p[i].saturating_mul(p[k + 1]).saturating_mul(p[j + 1]));
                if c < best_cost {
                    best_cost = c;
                    best_k = k;
                }
            }
            cost[i][j] = best_cost;
            split[i][j] = best_k;
        }
    }

    fn emit_chain(
        builder: &mut IrBuilder<'_>,
        mats: &[ValueId],
        split: &[Vec<usize>],
        i: usize,
        j: usize,
    ) -> ValueId {
        if i == j {
            return mats[i];
        }
        let k = split[i][j];
        let lhs = emit_chain(builder, mats, split, i, k);
        let rhs = emit_chain(builder, mats, split, k + 1, j);
        builder.matmul(lhs, rhs)
    }

    Ok(vec![emit_chain(ctx.builder, &casted, &split, 0, n - 1)])
}

fn lower_norm(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let ord = ctx
        .opt_float_arg("p", 1)?
        .or(ctx.opt_float_arg("ord", 1)?)
        .unwrap_or(2.0);
    if target == "aten.norm.Scalar" {
        return emit_vector_norm(ctx, x, ord, None, false);
    }
    let dim_opt = ctx.opt_ints_arg("dim", 2)?;
    let keepdim = ctx.bool_arg("keepdim", 3, Some(false))?;
    if let Some(dt) = ctx.opt_dtype_arg("dtype", 4)? {
        x = ctx.builder.cast(x, dt);
    }
    emit_vector_norm(ctx, x, ord, dim_opt.as_deref(), keepdim)
}

/// Lower `aten.linalg_householder_product(input, tau)` via explicit reflector product `H_0 H_1 ... H_{k-1}`.
fn lower_householder_product(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.tensor_arg("input", 0)?;
    let tau = ctx.tensor_arg("tau", 1)?;
    let dt = ctx.builder.dtype(a);
    let a_sh = ctx
        .builder
        .known_shape(a)
        .ok_or_else(|| ctx.err("linalg_householder_product requires static matrix shape"))?;
    let rank = a_sh.len();
    let m = a_sh[rank - 2]
        .as_static()
        .ok_or_else(|| ctx.err("linalg_householder_product requires static M dimension"))?
        as i64;
    let n = a_sh[rank - 1]
        .as_static()
        .ok_or_else(|| ctx.err("linalg_householder_product requires static N dimension"))?
        as i64;
    let k = ctx
        .builder
        .known_shape(tau)
        .and_then(|s| s.last())
        .and_then(|d| d.as_static())
        .ok_or_else(|| ctx.err("linalg_householder_product requires static tau length"))?
        as i64;

    // Build initial Q = I_{m x n} (truncated identity).
    let mut eye_bytes = Vec::with_capacity((m * n) as usize * dt.byte_size());
    for r in 0..m {
        for c in 0..n {
            let v = if r == c { 1.0 } else { 0.0 };
            let td = crate::builder::scalar_tensor_data(v, dt, Vec::new())?;
            eye_bytes.extend_from_slice(&td.data);
        }
    }
    let mut q = ctx
        .builder
        .constant_tensor(onnx_runtime_ir::TensorData::from_raw(
            dt,
            vec![m as usize, n as usize],
            eye_bytes,
        ));
    if rank > 2 {
        let mut lead = vec![1i64; rank - 2];
        lead.push(m);
        lead.push(n);
        let sh = ctx.builder.const_i64_vec(&lead);
        q = ctx.builder.reshape(q, sh, false);
        let batch = ctx.builder.shape(a, Some(0), Some((rank - 2) as i64));
        let mn = ctx.builder.const_i64_vec(&[m, n]);
        let full = ctx.builder.concat(&[batch, mn], 0);
        q = ctx.builder.expand(q, full);
    }

    // Apply reflectors in reverse order: Q = H_0 * H_1 * ... * H_{k-1} * I_{m x n}.
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let row_range = ctx.builder.const_i64_vec(&(0..m).collect::<Vec<_>>());
    for idx in (0..k).rev() {
        let j = ctx.builder.const_i64(idx);
        let col = ctx.builder.gather(a, j, -1); // [..., m]
        let lt_j = ctx.builder.less(row_range, j);
        let eq_j = ctx.builder.equal(row_range, j);
        let v_tail = ctx.builder.where_op(lt_j, zero, col);
        let v = ctx.builder.where_op(eq_j, one, v_tail); // [..., m]
        let tau_j = ctx.builder.gather(tau, j, -1); // [...]
        let v_col = ctx.builder.unsqueeze(v, &[-1]); // [..., m, 1]
        let v_row = ctx.builder.unsqueeze(v, &[-2]); // [..., 1, m]
        let tau_u = ctx.builder.unsqueeze(tau_j, &[-2, -1]); // [..., 1, 1]
        let vt_q = ctx.builder.matmul(v_row, q); // [..., 1, n]
        let v_6 = ctx.builder.mul(tau_u, v_col);
        let update = ctx.builder.matmul(v_6, vt_q);
        q = ctx.builder.sub(q, update);
    }
    Ok(vec![q])
}

/// Lower `aten.linalg_vander(x, N=None)` -> `[..., M, N]` Vandermonde matrix.
fn lower_vander(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("x", 0)?;
    let n_opt = ctx.opt_int_arg("N", 1)?;
    let dt = ctx.builder.dtype(x);
    let n_val = match n_opt {
        Some(n) => ctx.builder.const_i64(n),
        None => {
            if let Some(m) = ctx
                .builder
                .known_shape(x)
                .and_then(|s| s.last())
                .and_then(|d| d.as_static())
            {
                ctx.builder.const_i64(m as i64)
            } else {
                let last = ctx.builder.shape(x, Some(-1), None);
                let empty = ctx.builder.const_i64_vec(&[]);
                ctx.builder.reshape(last, empty, false)
            }
        }
    };
    let zero = ctx.builder.const_i64(0);
    let one = ctx.builder.const_i64(1);
    let v_7 = ctx.builder.range(zero, n_val, one);
    let exps = ctx.builder.cast(v_7, dt);
    let x_u = ctx.builder.unsqueeze(x, &[-1]);
    Ok(vec![ctx.builder.pow(x_u, exps)])
}

/// Lower `aten.kron(self, other)` via broadcast-reshape-mul-reshape.
fn lower_kron(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (mut av, mut bv, _) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
    let ra = ctx
        .builder
        .rank(av)
        .ok_or_else(|| ctx.err("aten.kron requires known operand ranks"))?;
    let rb = ctx
        .builder
        .rank(bv)
        .ok_or_else(|| ctx.err("aten.kron requires known operand ranks"))?;
    let r = ra.max(rb);
    if ra < r {
        let pad_axes: Vec<i64> = (0..(r - ra) as i64).collect();
        av = ctx.builder.unsqueeze(av, &pad_axes);
    }
    if rb < r {
        let pad_axes: Vec<i64> = (0..(r - rb) as i64).collect();
        bv = ctx.builder.unsqueeze(bv, &pad_axes);
    }
    let a_axes: Vec<i64> = (0..r).map(|i| (2 * i + 1) as i64).collect();
    let b_axes: Vec<i64> = (0..r).map(|i| (2 * i) as i64).collect();
    let a_exp = ctx.builder.unsqueeze(av, &a_axes);
    let b_exp = ctx.builder.unsqueeze(bv, &b_axes);
    let prod = ctx.builder.mul(a_exp, b_exp);
    let sh_a = ctx.builder.shape(av, None, None);
    let sh_b = ctx.builder.shape(bv, None, None);
    let out_sh = ctx.builder.mul(sh_a, sh_b);
    Ok(vec![ctx.builder.reshape(prod, out_sh, true)])
}

/// Lower `aten.tensordot(self, other, dims_self, dims_other)` via native ONNX `Einsum`.
fn lower_tensordot(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let dims_a = ctx.opt_ints_arg("dims_self", 2)?.unwrap_or_default();
    let dims_b = ctx.opt_ints_arg("dims_other", 3)?.unwrap_or_default();
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
    let ra = ctx
        .builder
        .rank(av)
        .ok_or_else(|| ctx.err("aten.tensordot requires known operand ranks"))?;
    let rb = ctx
        .builder
        .rank(bv)
        .ok_or_else(|| ctx.err("aten.tensordot requires known operand ranks"))?;
    if dims_a.len() != dims_b.len() {
        return Err(ctx.err("aten.tensordot dims_self and dims_other must have equal length"));
    }
    let norm_a: Vec<usize> = dims_a
        .iter()
        .map(|&d| Ok(ctx.normalize_axis(d, ra)? as usize))
        .collect::<Result<_>>()?;
    let norm_b: Vec<usize> = dims_b
        .iter()
        .map(|&d| Ok(ctx.normalize_axis(d, rb)? as usize))
        .collect::<Result<_>>()?;

    // Build canonical Einsum equation using ASCII letters `a..z`, `A..Z`.
    let letters: Vec<char> = ('a'..='z').chain('A'..='Z').collect();
    let mut next_l = 0usize;
    let mut alloc = || -> Result<char> {
        let ch = *letters
            .get(next_l)
            .ok_or_else(|| ctx.err("aten.tensordot exceeded maximum Einsum label count (52)"))?;
        next_l += 1;
        Ok(ch)
    };

    let mut a_labels = vec!['?'; ra];
    let mut b_labels = vec!['?'; rb];
    for (&da, &db) in norm_a.iter().zip(norm_b.iter()) {
        let l = alloc()?;
        a_labels[da] = l;
        b_labels[db] = l;
    }
    let mut out_labels = Vec::new();
    for slot in &mut a_labels {
        if *slot == '?' {
            let l = alloc()?;
            *slot = l;
            out_labels.push(l);
        }
    }
    for slot in &mut b_labels {
        if *slot == '?' {
            let l = alloc()?;
            *slot = l;
            out_labels.push(l);
        }
    }
    let eq = format!(
        "{},{}->{}",
        a_labels.iter().collect::<String>(),
        b_labels.iter().collect::<String>(),
        out_labels.iter().collect::<String>()
    );
    Ok(vec![ctx.builder.emit1(
        "Einsum",
        vec![Some(av), Some(bv)],
        dt,
        vec![("equation", Attribute::String(eq.into_bytes()))],
    )])
}

/// Lower `aten.tril_indices(row, col, offset=0, dtype=int64)` and `aten.triu_indices`.
fn lower_tri_indices(ctx: &mut LoweringCtx<'_, '_>, upper: bool) -> Result<Vec<ValueId>> {
    let row = ctx.int_arg("row", 0, None)?;
    let col = ctx.int_arg("col", 1, None)?;
    let offset = ctx.int_arg("offset", 2, Some(0))?;
    let out_dt = ctx.opt_dtype_arg("dtype", 3)?.unwrap_or(DataType::Int64);

    let mut rows = Vec::new();
    let mut cols = Vec::new();
    for r in 0..row {
        for c in 0..col {
            let keep = if upper {
                c - r >= offset
            } else {
                c - r <= offset
            };
            if keep {
                rows.push(r);
                cols.push(c);
            }
        }
    }
    let k = rows.len();
    let mut bytes = Vec::with_capacity(2 * k * 8);
    for &r in &rows {
        bytes.extend_from_slice(&r.to_le_bytes());
    }
    for &c in &cols {
        bytes.extend_from_slice(&c.to_le_bytes());
    }
    let t = ctx
        .builder
        .constant_tensor(onnx_runtime_ir::TensorData::from_raw(
            DataType::Int64,
            vec![2, k],
            bytes,
        ));
    Ok(vec![ctx.builder.cast(t, out_dt)])
}

/// Lower `aten.gcd` and `aten.lcm` using ONNX `Loop` Euclidean GCD.
fn lower_gcd_lcm(ctx: &mut LoweringCtx<'_, '_>, is_lcm: bool) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let (av, bv, orig_dt) = ctx.promote_pair_values(&a, &b, PromotionKind::CommonDtype)?;
    let v_8 = ctx.builder.cast(av, DataType::Int64);
    let a64 = ctx.builder.abs(v_8);
    let v_9 = ctx.builder.cast(bv, DataType::Int64);
    let b64 = ctx.builder.abs(v_9);

    // Broadcast a64 and b64 to common shape before Loop.
    let zero_s = ctx.builder.const_i64(0);
    let b_z = ctx.builder.mul(b64, zero_s);
    let v_10 = ctx.builder.add(a64, b_z);
    let common_sh = ctx.builder.shape(v_10, None, None);
    let a_init = ctx.builder.expand(a64, common_sh);
    let b_init = ctx.builder.expand(b64, common_sh);

    let mut body = Graph::new();
    body.name = ctx.builder.fresh_name("gcd_loop_body");
    body.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    body.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

    let visible = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut body, start_id, visible);
        let iter_name = sub.fresh_name("iter");
        let iter = sub
            .graph
            .create_named_value(iter_name, DataType::Int64, Vec::new());
        sub.graph.add_input(iter);
        let cond_name = sub.fresh_name("cond");
        let cond_in = sub
            .graph
            .create_named_value(cond_name, DataType::Bool, Vec::new());
        sub.graph.add_input(cond_in);
        let a_name = sub.fresh_name("a");
        let cur_a = sub
            .graph
            .create_named_value(a_name, DataType::Int64, Vec::new());
        sub.graph.mark_value_shape_unknown(cur_a);
        sub.graph.add_input(cur_a);
        let b_name = sub.fresh_name("b");
        let cur_b = sub
            .graph
            .create_named_value(b_name, DataType::Int64, Vec::new());
        sub.graph.mark_value_shape_unknown(cur_b);
        sub.graph.add_input(cur_b);

        let z = sub.const_i64(0);
        let one = sub.const_i64(1);
        let b_nz = sub.greater(cur_b, z);
        let safe_b = sub.where_op(b_nz, cur_b, one);
        let rem = sub.emit1(
            "Mod",
            vec![Some(cur_a), Some(safe_b)],
            DataType::Int64,
            vec![("fmod", Attribute::Int(1))],
        );
        let next_a = sub.where_op(b_nz, cur_b, cur_a);
        let next_b = sub.where_op(b_nz, rem, z);
        let still = sub.greater(next_b, z);
        let v_11 = sub.cast(still, DataType::Int64);
        let sum_still = sub.reduce("ReduceSum", v_11, None, false, false);
        let cond_out = sub.greater(sum_still, z);

        sub.graph.add_output(cond_out);
        sub.graph.add_output(next_a);
        sub.graph.add_output(next_b);
        end_id = sub.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    let init_nz = ctx.builder.greater(b_init, zero_s);
    let v_12 = ctx.builder.cast(init_nz, DataType::Int64);
    let init_sum = ctx.builder.reduce("ReduceSum", v_12, None, false, false);
    let init_cond = ctx.builder.greater(init_sum, zero_s);
    let max_iters = ctx.builder.const_i64(128);
    let outs = ctx.builder.emit_with_subgraphs(
        "Loop",
        vec![Some(max_iters), Some(init_cond), Some(a_init), Some(b_init)],
        &[DataType::Int64, DataType::Int64],
        Vec::new(),
        vec![("body", body)],
    );
    let gcd_val = outs[0];
    if !is_lcm {
        return Ok(vec![ctx.builder.cast(gcd_val, orig_dt)]);
    }
    // lcm(a, b) = |a / gcd(a, b) * b| (0 when gcd == 0).
    let one_s = ctx.builder.const_i64(1);
    let g_nz = ctx.builder.greater(gcd_val, zero_s);
    let safe_g = ctx.builder.where_op(g_nz, gcd_val, one_s);
    let q = ctx.builder.div(a_init, safe_g);
    let prod = ctx.builder.mul(q, b_init);
    let lcm = ctx.builder.where_op(g_nz, prod, zero_s);
    Ok(vec![ctx.builder.cast(lcm, orig_dt)])
}

/// Overflow/underflow-safe `aten.ldexp(self, other)` = `self * 2^other` via 3-stage integer
/// exponent splitting (plus exact `2^frac` factor for floating-point exponents) so intermediate
/// powers of two never overflow or flush to zero (e.g., `ldexp(0.5, 128) == 2^127` in `Float32`,
/// `ldexp(1.0, 0.5) == sqrt(2)`).
fn lower_ldexp(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a = ctx.scalar_or_tensor_arg("self", 0)?;
    let b = ctx.scalar_or_tensor_arg("other", 1)?;
    let b_is_float = match &b {
        crate::ops::ScalarOrTensor::Float(_) => true,
        crate::ops::ScalarOrTensor::Tensor(v) => ctx.builder.dtype(*v).is_float(),
        _ => false,
    };
    let (av, bv, dt) = ctx.promote_pair_values(&a, &b, PromotionKind::IntToFloat)?;
    let work_dt = if dt == DataType::Float64 {
        DataType::Float64
    } else {
        DataType::Float32
    };
    let x = ctx.builder.cast(av, work_dt);
    let two_f = ctx.builder.const_scalar(2.0, work_dt)?;
    let zero = ctx.builder.const_scalar(0.0, work_dt)?;

    // Clamp integer exponent to a bound wide enough to span subnormal->overflow while keeping each
    // of the 3 integer parts strictly within normal finite exponent range (`[-100, 100]` for f32,
    // `[-734, 734]` for f64).
    let bound = if work_dt == DataType::Float64 {
        2200i64
    } else {
        300i64
    };
    let lo_i = ctx.builder.const_i64(-bound);
    let hi_i = ctx.builder.const_i64(bound);

    let (x_with_frac, e_clamped, b_nan_opt) = if b_is_float {
        let bf = ctx.builder.cast(bv, work_dt);
        let b_nan = ctx
            .builder
            .emit1("IsNaN", vec![Some(bf)], DataType::Bool, Vec::new());
        let b_inf = ctx
            .builder
            .emit1("IsInf", vec![Some(bf)], DataType::Bool, Vec::new());
        let b_bad = ctx.builder.or(b_nan, b_inf);
        let bf_safe = ctx.builder.where_op(b_bad, zero, bf);
        let e_floor = ctx.builder.floor(bf_safe);
        let frac = ctx.builder.sub(bf_safe, e_floor);
        let frac_scale = ctx.builder.pow(two_f, frac);
        let x_frac = ctx.builder.mul(x, frac_scale);

        let lo_f = ctx.builder.const_scalar(-(bound as f64), work_dt)?;
        let hi_f = ctx.builder.const_scalar(bound as f64, work_dt)?;
        let b_lt_0 = ctx.builder.less(bf, zero);
        let inf_bound = ctx.builder.where_op(b_lt_0, lo_f, hi_f);
        let e_clipped_f = ctx.builder.clip(e_floor, Some(lo_f), Some(hi_f));
        let e_final_f = ctx.builder.where_op(b_inf, inf_bound, e_clipped_f);
        let e_i = ctx.builder.cast(e_final_f, DataType::Int64);
        (x_frac, e_i, Some(b_nan))
    } else {
        let e_i64 = ctx.builder.cast(bv, DataType::Int64);
        (x, ctx.builder.clip(e_i64, Some(lo_i), Some(hi_i)), None)
    };

    let three = ctx.builder.const_i64(3);
    let two_i = ctx.builder.const_i64(2);
    let e1 = ctx.builder.div(e_clamped, three);
    let rem = ctx.builder.sub(e_clamped, e1);
    let e2 = ctx.builder.div(rem, two_i);
    let e3 = ctx.builder.sub(rem, e2);

    let e1_f = ctx.builder.cast(e1, work_dt);
    let e2_f = ctx.builder.cast(e2, work_dt);
    let e3_f = ctx.builder.cast(e3, work_dt);
    let p1 = ctx.builder.pow(two_f, e1_f);
    let p2 = ctx.builder.pow(two_f, e2_f);
    let p3 = ctx.builder.pow(two_f, e3_f);

    let s1 = ctx.builder.mul(x_with_frac, p1);
    let s2 = ctx.builder.mul(s1, p2);
    let scaled = ctx.builder.mul(s2, p3);

    // Preserve special values (`x == 0`, `±inf`, `NaN`) so `ldexp(0, 1000) == 0`, while still
    // propagating `NaN` from a floating-point exponent.
    let is_zero = ctx.builder.equal(x, zero);
    let is_inf = ctx
        .builder
        .emit1("IsInf", vec![Some(x)], DataType::Bool, Vec::new());
    let is_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(x)], DataType::Bool, Vec::new());
    let inf_or_nan = ctx.builder.or(is_inf, is_nan);
    let special = ctx.builder.or(is_zero, inf_or_nan);
    let mut res = ctx.builder.where_op(special, x, scaled);
    if let Some(b_nan) = b_nan_opt {
        let nan_v = ctx.builder.const_scalar(f64::NAN, work_dt)?;
        res = ctx.builder.where_op(b_nan, nan_v, res);
    }
    Ok(vec![ctx.builder.cast(res, dt)])
}

/// Exact subnormal-safe `aten.frexp.Tensor(self) -> (mantissa, exponent: Int32)` via opset 26
/// `BitCast` + `BitwiseAnd`/`BitwiseOr` exponent extraction (so `frexp(2^-149) == (0.5, -148)`).
fn lower_frexp(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x_orig = ctx.tensor_arg("self", 0)?;
    let orig_dt = ctx.builder.dtype(x_orig);
    let is_f64 = orig_dt == DataType::Float64;
    let work_dt = if is_f64 {
        DataType::Float64
    } else {
        DataType::Float32
    };
    let int_dt = if is_f64 {
        DataType::Int64
    } else {
        DataType::Int32
    };
    let x = ctx.builder.cast(x_orig, work_dt);

    let zero = ctx.builder.const_scalar(0.0, work_dt)?;
    let one = ctx.builder.const_scalar(1.0, work_dt)?;
    let abs_x = ctx.builder.abs(x);
    let is_zero = ctx.builder.equal(x, zero);
    let is_inf = ctx
        .builder
        .emit1("IsInf", vec![Some(x)], DataType::Bool, Vec::new());
    let is_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(x)], DataType::Bool, Vec::new());
    let inf_or_nan = ctx.builder.or(is_inf, is_nan);
    let special = ctx.builder.or(is_zero, inf_or_nan);

    // Normalize subnormals by scaling up by 2^24 (f32) or 2^54 (f64) and compensating the exponent.
    let (
        min_normal,
        sub_scale,
        sub_exp_adj,
        exp_mask,
        exp_div,
        mant_clear_mask,
        half_exp_bits,
        bias_m1,
    ) = if is_f64 {
        (
            f64::MIN_POSITIVE,
            f64::from_bits(0x4350_0000_0000_0000), // 2^54
            -54i64,
            0x7FF0_0000_0000_0000i64,
            1i64 << 52,
            !0x7FF0_0000_0000_0000i64,
            0x3FE0_0000_0000_0000i64,
            1022i64,
        )
    } else {
        (
            f64::from(f32::MIN_POSITIVE),
            f64::from(16_777_216.0f32), // 2^24
            -24i64,
            0x7F80_0000i64,
            1i64 << 23,
            i64::from(!0x7F80_0000i32),
            0x3F00_0000i64,
            126i64,
        )
    };

    let min_norm_v = ctx.builder.const_scalar(min_normal, work_dt)?;
    let sub_scale_v = ctx.builder.const_scalar(sub_scale, work_dt)?;
    let not_special = ctx.builder.not(special);
    let lt_min_norm = ctx.builder.less(abs_x, min_norm_v);
    let is_subnormal = ctx.builder.and(not_special, lt_min_norm);
    let scaled_sub = ctx.builder.mul(x, sub_scale_v);
    let norm_or_x = ctx.builder.where_op(is_subnormal, scaled_sub, x);
    let safe_norm = ctx.builder.where_op(special, one, norm_or_x);

    let bits = ctx.builder.emit1(
        "BitCast",
        vec![Some(safe_norm)],
        int_dt,
        vec![("to", Attribute::Int(i64::from(int_dt.to_onnx())))],
    );

    let exp_mask_v = ctx.builder.const_int_scalar(exp_mask, int_dt)?;
    let exp_div_v = ctx.builder.const_int_scalar(exp_div, int_dt)?;
    let bias_v = ctx.builder.const_int_scalar(bias_m1, int_dt)?;
    let sub_adj_v = ctx.builder.const_int_scalar(sub_exp_adj, int_dt)?;
    let zero_i = ctx.builder.const_int_scalar(0, int_dt)?;

    let exp_field = ctx.builder.emit1(
        "BitwiseAnd",
        vec![Some(bits), Some(exp_mask_v)],
        int_dt,
        Vec::new(),
    );
    let biased_exp = ctx.builder.div(exp_field, exp_div_v);
    let base_exp = ctx.builder.sub(biased_exp, bias_v);
    let adj = ctx.builder.where_op(is_subnormal, sub_adj_v, zero_i);
    let raw_exp = ctx.builder.add(base_exp, adj);
    let exp_final = ctx.builder.where_op(special, zero_i, raw_exp);
    let exp_i32 = ctx.builder.cast(exp_final, DataType::Int32);

    let mant_mask_v = ctx.builder.const_int_scalar(mant_clear_mask, int_dt)?;
    let half_bits_v = ctx.builder.const_int_scalar(half_exp_bits, int_dt)?;
    let stripped = ctx.builder.emit1(
        "BitwiseAnd",
        vec![Some(bits), Some(mant_mask_v)],
        int_dt,
        Vec::new(),
    );
    let mant_bits = ctx.builder.emit1(
        "BitwiseOr",
        vec![Some(stripped), Some(half_bits_v)],
        int_dt,
        Vec::new(),
    );
    let mant_raw = ctx.builder.emit1(
        "BitCast",
        vec![Some(mant_bits)],
        work_dt,
        vec![("to", Attribute::Int(i64::from(work_dt.to_onnx())))],
    );
    let mant = ctx.builder.where_op(special, x, mant_raw);
    let mant_out = ctx.builder.cast(mant, orig_dt);
    Ok(vec![mant_out, exp_i32])
}

/// Lower `aten.renorm(self, p, dim, maxnorm)`.
fn lower_renorm(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let p = ctx.float_arg("p", 1, Some(2.0))?;
    let dim = ctx.int_arg("dim", 2, None)?;
    let maxnorm = ctx.float_arg("maxnorm", 3, None)?;
    let dt = ctx.builder.dtype(x);
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.renorm requires known input rank"))?;
    let norm_dim = ctx.normalize_axis(dim, rank)? as usize;
    let reduce_dims: Vec<i64> = (0..rank)
        .filter(|&i| i != norm_dim)
        .map(|i| i as i64)
        .collect();
    let norm = emit_vector_norm(ctx, x, p, Some(&reduce_dims), true)?[0];
    let eps = ctx.builder.const_scalar(1e-7, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let max_v = ctx.builder.const_scalar(maxnorm, dt)?;
    let denom = ctx.builder.add(norm, eps);
    let ratio = ctx.builder.div(max_v, denom);
    let factor = ctx.builder.min2(ratio, one);
    Ok(vec![ctx.builder.mul(x, factor)])
}

/// Lower `aten.masked_scatter(self, mask, source)` via prefix sum on `mask` + `Gather` + `Where`.
fn lower_masked_scatter(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let mask = ctx.tensor_arg("mask", 1)?;
    let src = ctx.tensor_arg("source", 2)?;
    let dt = ctx.builder.dtype(x);
    let mask_b = ctx.builder.cast(mask, DataType::Bool);
    let x_sh = ctx.builder.shape(x, None, None);
    let mask_exp = ctx.builder.expand(mask_b, x_sh);

    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let flat_x = ctx.builder.reshape(x, neg1, false);
    let flat_mask = ctx.builder.reshape(mask_exp, neg1, false);
    let v_17 = ctx.builder.cast(src, dt);
    let flat_src = ctx.builder.reshape(v_17, neg1, false);

    let mask_i = ctx.builder.cast(flat_mask, DataType::Int64);
    let zero_s = ctx.builder.const_i64(0);
    let one_s = ctx.builder.const_i64(1);
    let cs = ctx.builder.emit1(
        "CumSum",
        vec![Some(mask_i), Some(zero_s)],
        DataType::Int64,
        Vec::new(),
    );
    let v_18 = ctx.builder.sub(cs, one_s);
    let idx = ctx.builder.max2(v_18, zero_s);
    let gathered = ctx.builder.gather(flat_src, idx, 0);
    let flat_out = ctx.builder.where_op(flat_mask, gathered, flat_x);
    Ok(vec![ctx.builder.reshape(flat_out, x_sh, true)])
}

/// Lower `aten.diagonal_scatter(self, src, offset=0, dim1=0, dim2=1)`.
fn lower_diagonal_scatter(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let src = ctx.tensor_arg("src", 1)?;
    let offset = ctx.int_arg("offset", 2, Some(0))?;
    let dim1 = ctx.int_arg("dim1", 3, Some(0))?;
    let dim2 = ctx.int_arg("dim2", 4, Some(1))?;
    let dt = ctx.builder.dtype(x);
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.diagonal_scatter requires known input rank >= 2"))?;
    let d1 = ctx.normalize_axis(dim1, rank)? as usize;
    let d2 = ctx.normalize_axis(dim2, rank)? as usize;

    // Permute (d1, d2) to the trailing two axes, scatter on flattened last dim, then inverse-permute.
    let mut perm: Vec<i64> = (0..rank)
        .filter(|&i| i != d1 && i != d2)
        .map(|i| i as i64)
        .collect();
    perm.push(d1 as i64);
    perm.push(d2 as i64);
    let mut inv_perm = vec![0i64; rank];
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        inv_perm[old_pos as usize] = new_pos as i64;
    }

    let xp = ctx.builder.transpose(x, perm);
    let m_1d = ctx
        .builder
        .shape(xp, Some((rank - 2) as i64), Some((rank - 1) as i64));
    let n_1d = ctx
        .builder
        .shape(xp, Some((rank - 1) as i64), Some(rank as i64));
    let flat_last = ctx.builder.mul(m_1d, n_1d);
    let flat_shape = if rank == 2 {
        flat_last
    } else {
        let prefix = ctx.builder.shape(xp, Some(0), Some((rank - 2) as i64));
        ctx.builder.concat(&[prefix, flat_last], 0)
    };
    let xp_flat = ctx.builder.reshape(xp, flat_shape, true);

    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let n_s = ctx.builder.squeeze(n_1d, Some(ax0));
    let v_19 = ctx.builder.shape(src, Some(-1), None);
    let src_len = ctx.builder.squeeze(v_19, Some(ax0));
    let zero = ctx.builder.const_i64(0);
    let one = ctx.builder.const_i64(1);
    let k = ctx.builder.range(zero, src_len, one);
    let row_off = ctx.builder.const_i64((-offset).max(0));
    let col_off = ctx.builder.const_i64(offset.max(0));
    let v_20 = ctx.builder.mul(row_off, n_s);
    let start_flat = ctx.builder.add(v_20, col_off);
    let stride = ctx.builder.add(n_s, one);
    let v_21 = ctx.builder.mul(k, stride);
    let idx_1d = ctx.builder.add(start_flat, v_21);
    let src_c = ctx.builder.cast(src, dt);
    let src_sh = ctx.builder.shape(src_c, None, None);
    let idx_b = ctx.builder.expand(idx_1d, src_sh);

    let scattered_flat =
        ctx.builder
            .scatter_elements(xp_flat, idx_b, src_c, (rank - 2) as i64, None);
    let xp_sh = ctx.builder.shape(xp, None, None);
    let scattered = ctx.builder.reshape(scattered_flat, xp_sh, true);
    Ok(vec![ctx.builder.transpose(scattered, inv_perm)])
}

/// Lower `aten.unfold(self, dimension, size, step)` via `Gather` + `Transpose`.
fn lower_unfold(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dimension", 1, None)?;
    let size = ctx.int_arg("size", 2, None)?;
    let step = ctx.int_arg("step", 3, None)?;
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("aten.unfold requires known input rank"))?;
    let norm_dim = ctx.normalize_axis(dim, rank)? as usize;

    const STATIC_INDEX_CAP: usize = 4096;
    let idx_2d = if let Some(d_len) = ctx
        .builder
        .known_shape(x)
        .and_then(|s| s.get(norm_dim))
        .and_then(|d| d.as_static())
        .and_then(|v| i64::try_from(v).ok())
        && size >= 0
        && step > 0
        && d_len >= size
        && let Some(n_win) = (d_len - size)
            .checked_div(step)
            .and_then(|q| q.checked_add(1))
        && let (Ok(n_win_u), Ok(size_u)) = (usize::try_from(n_win), usize::try_from(size))
        && let Some(total_elems) = n_win_u.checked_mul(size_u)
        && total_elems <= STATIC_INDEX_CAP
    {
        let mut bytes = Vec::with_capacity(total_elems * 8);
        for w in 0..n_win {
            for k in 0..size {
                bytes.extend_from_slice(&(w * step + k).to_le_bytes());
            }
        }
        ctx.builder
            .constant_tensor(onnx_runtime_ir::TensorData::from_raw(
                DataType::Int64,
                vec![n_win_u, size_u],
                bytes,
            ))
    } else {
        let d_1d = ctx
            .builder
            .shape(x, Some(norm_dim as i64), Some(norm_dim as i64 + 1));
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        let d_s = ctx.builder.squeeze(d_1d, Some(ax0));
        let zero = ctx.builder.const_i64(0);
        let one = ctx.builder.const_i64(1);
        let v_22 = ctx.builder.const_i64(size);
        let v_23 = ctx.builder.sub(d_s, v_22);
        let limit = ctx.builder.add(v_23, one);
        let step_v = ctx.builder.const_i64(step);
        let starts_r = ctx.builder.range(zero, limit, step_v);
        let starts = ctx.builder.unsqueeze(starts_r, &[1]);
        let size_v = ctx.builder.const_i64(size);
        let offsets_r = ctx.builder.range(zero, size_v, one);
        let offsets = ctx.builder.unsqueeze(offsets_r, &[0]);
        ctx.builder.add(starts, offsets)
    };

    // Gather replaces axis `norm_dim` with `(n_win, size)`; move `size` to the very last axis!
    let gathered = ctx.builder.gather(x, idx_2d, norm_dim as i64);
    let mut perm: Vec<i64> = (0..(rank + 1) as i64).collect();
    let win_axis = perm.remove(norm_dim + 1);
    perm.push(win_axis);
    Ok(vec![ctx.builder.transpose(gathered, perm)])
}

/// Lower `aten.meshgrid.default` / `aten.meshgrid.indexing`.
fn lower_meshgrid(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let tensors = ctx.tensor_list_arg("tensors", 0)?;
    let indexing = ctx.opt_str_arg("indexing", 1)?.unwrap_or("ij");
    let n = tensors.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let swap_xy = indexing == "xy" && n >= 2;
    let mut lens = Vec::with_capacity(n);
    for &t in &tensors {
        let l = if ctx.builder.rank(t) == Some(0) {
            ctx.builder.const_i64_vec(&[1])
        } else {
            ctx.builder.shape(t, Some(0), Some(1))
        };
        lens.push(l);
    }
    if swap_xy {
        lens.swap(0, 1);
    }
    let full_shape = if lens.len() == 1 {
        lens[0]
    } else {
        ctx.builder.concat(&lens, 0)
    };

    let mut outs = Vec::with_capacity(n);
    for (i, &t) in tensors.iter().enumerate() {
        let target_axis = if swap_xy && i == 0 {
            1
        } else if swap_xy && i == 1 {
            0
        } else {
            i
        };
        let mut sh = vec![1i64; n];
        sh[target_axis] = -1;
        let sh_t = ctx.builder.const_i64_vec(&sh);
        let reshaped = ctx.builder.reshape(t, sh_t, false);
        outs.push(ctx.builder.expand(reshaped, full_shape));
    }
    Ok(outs)
}

/// Lower `aten.cartesian_prod(tensors)`.
fn lower_cartesian_prod(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let tensors = ctx.tensor_list_arg("tensors", 0)?;
    if tensors.len() == 1 {
        return Ok(vec![ctx.builder.identity(tensors[0])]);
    }
    let n = tensors.len();
    let lens: Vec<ValueId> = tensors
        .iter()
        .map(|&t| ctx.builder.shape(t, Some(0), Some(1)))
        .collect();
    let full_shape = ctx.builder.concat(&lens, 0);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let mut cols = Vec::with_capacity(n);
    for (i, &t) in tensors.iter().enumerate() {
        let mut sh = vec![1i64; n];
        sh[i] = -1;
        let v_26 = ctx.builder.const_i64_vec(&sh);
        let r = ctx.builder.reshape(t, v_26, false);
        let exp = ctx.builder.expand(r, full_shape);
        let flat = ctx.builder.reshape(exp, neg1, false);
        cols.push(ctx.builder.unsqueeze(flat, &[1]));
    }
    Ok(vec![ctx.builder.concat(&cols, 1)])
}

/// Lower `aten.combinations(self, r=2, with_replacement=False)` for static 1-D inputs.
fn lower_combinations(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let r = ctx.int_arg("r", 1, Some(2))? as usize;
    let with_rep = ctx.bool_arg("with_replacement", 2, Some(false))?;
    let n = ctx
        .builder
        .known_shape(x)
        .and_then(|s| s.first())
        .and_then(|d| d.as_static())
        .ok_or_else(|| ctx.err("aten.combinations requires static 1-D input length"))?;

    let mut combos: Vec<Vec<i64>> = Vec::new();
    let mut cur = Vec::with_capacity(r);
    fn gen_combos(
        start: usize,
        n: usize,
        r: usize,
        with_rep: bool,
        cur: &mut Vec<i64>,
        out: &mut Vec<Vec<i64>>,
    ) {
        if cur.len() == r {
            out.push(cur.clone());
            return;
        }
        for i in start..n {
            cur.push(i as i64);
            let next = if with_rep { i } else { i + 1 };
            gen_combos(next, n, r, with_rep, cur, out);
            cur.pop();
        }
    }
    gen_combos(0, n, r, with_rep, &mut cur, &mut combos);

    let m = combos.len();
    let mut bytes = Vec::with_capacity(m * r * 8);
    for row in &combos {
        for &idx in row {
            bytes.extend_from_slice(&idx.to_le_bytes());
        }
    }
    let idx_t = ctx
        .builder
        .constant_tensor(onnx_runtime_ir::TensorData::from_raw(
            DataType::Int64,
            vec![m, r],
            bytes,
        ));
    Ok(vec![ctx.builder.gather(x, idx_t, 0)])
}

/// Lower `aten.block_diag(tensors)` via `Pad` + `Concat`.
fn lower_block_diag(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let tensors = ctx.tensor_list_arg("tensors", 0)?;
    if tensors.is_empty() {
        return Ok(vec![ctx.builder.constant_tensor(
            onnx_runtime_ir::TensorData::from_raw(DataType::Float32, vec![1, 0], Vec::new()),
        )]);
    }
    let promoted = crate::ops::sequences::promote_tensor_list(ctx, &tensors)?;
    let dt = ctx.builder.dtype(promoted[0]);
    let mats: Vec<ValueId> = promoted
        .into_iter()
        .map(|t| match ctx.builder.rank(t) {
            Some(0) => ctx.builder.unsqueeze(t, &[0, 1]),
            Some(1) => ctx.builder.unsqueeze(t, &[0]),
            _ => t,
        })
        .collect();
    if mats.len() == 1 {
        return Ok(vec![mats[0]]);
    }

    let col_dims: Vec<ValueId> = mats
        .iter()
        .map(|&m| ctx.builder.shape(m, Some(1), Some(2)))
        .collect();
    let zero_1d = ctx.builder.const_i64_vec(&[0]);
    let mut rows = Vec::with_capacity(mats.len());
    let mut left_cols = zero_1d;
    let total_cols = col_dims
        .iter()
        .copied()
        .reduce(|a, b| ctx.builder.add(a, b))
        .unwrap();

    for (i, &m) in mats.iter().enumerate() {
        let v_27 = ctx.builder.add(left_cols, col_dims[i]);
        let right_cols = ctx.builder.sub(total_cols, v_27);
        let pads = ctx
            .builder
            .concat(&[zero_1d, left_cols, zero_1d, right_cols], 0);
        let padded = ctx
            .builder
            .emit1("Pad", vec![Some(m), Some(pads)], dt, Vec::new());
        rows.push(padded);
        left_cols = ctx.builder.add(left_cols, col_dims[i]);
    }
    Ok(vec![ctx.builder.concat(&rows, 0)])
}

/// Lower `aten.diff(self, n=1, dim=-1, prepend=None, append=None)`.
fn lower_diff(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let n = ctx.int_arg("n", 1, Some(1))?;
    let dim = ctx.int_arg("dim", 2, Some(-1))?;
    let prepend = ctx.opt_tensor_arg("prepend", 3)?;
    let append = ctx.opt_tensor_arg("append", 4)?;
    let dt = ctx.builder.dtype(x);

    let mut pieces = Vec::new();
    if let Some(p) = prepend {
        pieces.push(ctx.builder.cast(p, dt));
    }
    pieces.push(x);
    if let Some(a) = append {
        pieces.push(ctx.builder.cast(a, dt));
    }
    if pieces.len() > 1 {
        x = ctx.builder.concat(&pieces, dim);
    }

    let ax = ctx.builder.const_i64_vec(&[dim]);
    let zero = ctx.builder.const_i64_vec(&[0]);
    let one = ctx.builder.const_i64_vec(&[1]);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let max_v = ctx.builder.const_i64_vec(&[i64::MAX]);
    for _ in 0..n {
        let head = ctx.builder.slice(x, zero, neg1, Some(ax), None);
        let tail = ctx.builder.slice(x, one, max_v, Some(ax), None);
        x = ctx.builder.sub(tail, head);
    }
    Ok(vec![x])
}

/// Lower `aten.gradient.scalarint(self, spacing=1, dim=None, edge_order=1)` supporting both
/// `edge_order=1` (2-point) and `edge_order=2` (3-point one-sided) boundary differences,
/// promoting integer inputs to floating-point before differencing.
fn lower_gradient(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x_raw = ctx.tensor_arg("self", 0)?;
    let spacing = ctx.float_arg("spacing", 1, Some(1.0))?;
    let dims = match ctx.opt_ints_arg("dim", 2)? {
        Some(d) => d,
        None => {
            let r = ctx
                .builder
                .rank(x_raw)
                .ok_or_else(|| ctx.err("aten.gradient requires known input rank"))?;
            (0..r as i64).collect()
        }
    };
    let edge_order = ctx.int_arg("edge_order", 3, Some(1))?;
    if edge_order != 1 && edge_order != 2 {
        return Err(ctx.err(format!(
            "aten.gradient edge_order must be 1 or 2, got {edge_order}"
        )));
    }
    let orig_dt = ctx.builder.dtype(x_raw);
    let out_dt = if orig_dt.is_float() {
        orig_dt
    } else {
        DataType::Float32
    };
    // Compute sample differences in a signed integer dtype BEFORE casting to float so large
    // integer inputs (e.g. `[1_000_000_000, 1_000_000_001, 1_000_000_002]`) do not lose precision
    // in `Float32` prior to subtraction.
    let diff_dt = if orig_dt.is_float()
        || matches!(
            orig_dt,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
        ) {
        orig_dt
    } else {
        DataType::Int64
    };
    let x = ctx.builder.cast(x_raw, diff_dt);

    let h = ctx.builder.const_scalar(spacing, out_dt)?;
    let two_h = ctx.builder.const_scalar(2.0 * spacing, out_dt)?;
    let zero = ctx.builder.const_i64_vec(&[0]);
    let one = ctx.builder.const_i64_vec(&[1]);
    let two = ctx.builder.const_i64_vec(&[2]);
    let three = ctx.builder.const_i64_vec(&[3]);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let neg2 = ctx.builder.const_i64_vec(&[-2]);
    let neg3 = ctx.builder.const_i64_vec(&[-3]);
    let max_v = ctx.builder.const_i64_vec(&[i64::MAX]);

    let mut outs = Vec::with_capacity(dims.len());
    for d in dims {
        let ax = ctx.builder.const_i64_vec(&[d]);
        let x0 = ctx.builder.slice(x, zero, one, Some(ax), None);
        let x1 = ctx.builder.slice(x, one, two, Some(ax), None);
        let first = if edge_order == 2 {
            // (-3*x[0] + 4*x[1] - x[2]) / (2*h) == (3*(x[1]-x[0]) - (x[2]-x[1])) / (2*h)
            // Rewrite in adjacent differences to avoid integer overflow on large values!
            let x2 = ctx.builder.slice(x, two, three, Some(ax), None);
            let d01 = ctx.builder.sub(x1, x0);
            let d12 = ctx.builder.sub(x2, x1);
            let c_3 = if diff_dt.is_float() {
                ctx.builder.const_scalar(3.0, diff_dt)?
            } else {
                ctx.builder.const_int_scalar(3, diff_dt)?
            };
            let t0 = ctx.builder.mul(c_3, d01);
            let num = ctx.builder.sub(t0, d12);
            let num_f = ctx.builder.cast(num, out_dt);
            ctx.builder.div(num_f, two_h)
        } else {
            let num = ctx.builder.sub(x1, x0);
            let num_f = ctx.builder.cast(num, out_dt);
            ctx.builder.div(num_f, h)
        };

        let mid_hi = ctx.builder.slice(x, two, max_v, Some(ax), None);
        let mid_lo = ctx.builder.slice(x, zero, neg2, Some(ax), None);
        let mid_diff = ctx.builder.sub(mid_hi, mid_lo);
        let mid_f = ctx.builder.cast(mid_diff, out_dt);
        let mid = ctx.builder.div(mid_f, two_h);

        let xn = ctx.builder.slice(x, neg1, max_v, Some(ax), None);
        let xn1 = ctx.builder.slice(x, neg2, neg1, Some(ax), None);
        let last = if edge_order == 2 {
            // (x[-3] - 4*x[-2] + 3*x[-1]) / (2*h) == (3*(x[-1]-x[-2]) - (x[-2]-x[-3])) / (2*h)
            let xn2 = ctx.builder.slice(x, neg3, neg2, Some(ax), None);
            let d_hi = ctx.builder.sub(xn, xn1);
            let d_lo = ctx.builder.sub(xn1, xn2);
            let c_3 = if diff_dt.is_float() {
                ctx.builder.const_scalar(3.0, diff_dt)?
            } else {
                ctx.builder.const_int_scalar(3, diff_dt)?
            };
            let t0 = ctx.builder.mul(c_3, d_hi);
            let num = ctx.builder.sub(t0, d_lo);
            let num_f = ctx.builder.cast(num, out_dt);
            ctx.builder.div(num_f, two_h)
        } else {
            let num = ctx.builder.sub(xn, xn1);
            let num_f = ctx.builder.cast(num, out_dt);
            ctx.builder.div(num_f, h)
        };
        outs.push(ctx.builder.concat(&[first, mid, last], d));
    }
    Ok(outs)
}

/// Lower `aten.trapezoid.{x,dx}` and `aten.cumulative_trapezoid.dx`.
fn lower_trapezoid(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let y = ctx.tensor_arg("y", 0)?;
    let dt = if ctx.builder.dtype(y).is_float() {
        ctx.builder.dtype(y)
    } else {
        DataType::Float32
    };
    let yf = ctx.builder.cast(y, dt);
    let is_x = target == "aten.trapezoid.x";
    let is_cum = target.starts_with("aten.cumulative_trapezoid");
    let dim = ctx.int_arg("dim", 2, Some(-1))?;
    let y_rank = ctx.builder.rank(yf);
    let norm_dim = match y_rank {
        Some(r) => ctx.normalize_axis(dim, r)?,
        None => dim,
    };
    let ax = ctx.builder.const_i64_vec(&[norm_dim]);
    let zero = ctx.builder.const_i64_vec(&[0]);
    let one = ctx.builder.const_i64_vec(&[1]);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let max_v = ctx.builder.const_i64_vec(&[i64::MAX]);

    let y_lo = ctx.builder.slice(yf, zero, neg1, Some(ax), None);
    let y_hi = ctx.builder.slice(yf, one, max_v, Some(ax), None);
    let half = ctx.builder.const_scalar(0.5, dt)?;
    let v_31 = ctx.builder.add(y_lo, y_hi);
    let avg = ctx.builder.mul(v_31, half);

    let step = if is_x {
        let x_raw = ctx.tensor_arg("x", 1)?;
        let x = ctx.builder.cast(x_raw, dt);
        let x_is_1d = ctx.builder.rank(x) == Some(1);
        let x_ax = if x_is_1d { zero } else { ax };
        let x_lo = ctx.builder.slice(x, zero, neg1, Some(x_ax), None);
        let x_hi = ctx.builder.slice(x, one, max_v, Some(x_ax), None);
        let dx = ctx.builder.sub(x_hi, x_lo);
        // Broadcast 1-D coordinate diffs along `norm_dim` when integrating higher-rank `y`.
        if x_is_1d
            && let Some(r) = y_rank
            && r > 1
        {
            let unsq_axes: Vec<i64> = (0..r as i64).filter(|&i| i != norm_dim).collect();
            ctx.builder.unsqueeze(dx, &unsq_axes)
        } else {
            dx
        }
    } else {
        let dx = ctx.float_arg("dx", 1, Some(1.0))?;
        ctx.builder.const_scalar(dx, dt)?
    };

    let areas = ctx.builder.mul(avg, step);
    if is_cum {
        let dim_s = ctx.builder.const_i64(norm_dim);
        Ok(vec![ctx.builder.emit1(
            "CumSum",
            vec![Some(areas), Some(dim_s)],
            dt,
            Vec::new(),
        )])
    } else {
        Ok(vec![ctx.builder.reduce(
            "ReduceSum",
            areas,
            Some(ax),
            false,
            false,
        )])
    }
}
