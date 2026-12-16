//! Lowering for PyTorch ATen matrix inverse, decompositions, linear solves, and derived
//! linear-algebra operators onto the fast `pkg.torch.aten` opset-1 operator set (never
//! `com.microsoft`), attaching portable standard-ONNX opset-29 model-local `FunctionProto`s
//! via [`crate::ops::linalg_functions`].

use onnx_runtime_ir::linalg_ops::{OPSET as ATEN_LINALG_OPSET, TORCH_ATEN_DOMAIN};
use onnx_runtime_ir::{Attribute, DataType, Graph, ValueId};

use crate::builder::IrBuilder;
use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};
use crate::promotion::PromotionKind;
use crate::{DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Direct pkg.torch.aten opset-1 operators
        "aten.linalg_inv.default"
            | "aten.linalg_inv_ex.default"
            | "aten.inverse.default"
            | "aten.linalg_cholesky.default"
            | "aten.linalg_cholesky_ex.default"
            | "aten.cholesky.default"
            | "aten.cholesky_inverse.default"
            | "aten.cholesky_solve.default"
            | "aten.linalg_solve_triangular.default"
            | "aten.linalg_lu_factor_ex.default"
            | "aten.linalg_lu.default"
            | "aten.linalg_lu_solve.default"
            | "aten.linalg_solve.default"
            | "aten.linalg_solve_ex.default"
            | "aten.linalg_qr.default"
            | "aten.linalg_svd.default"
            | "aten._linalg_svd.default"
            | "aten.linalg_svdvals.default"
            | "aten.linalg_eigh.default"
            | "aten._linalg_eigh.default"
            | "aten.linalg_eigvalsh.default"
            // Derived operators built on pkg.torch.aten decompositions
            | "aten.linalg_slogdet.default"
            | "aten._linalg_slogdet.default"
            | "aten.linalg_pinv.default"
            | "aten.linalg_pinv.atol_rtol_tensor"
            | "aten.linalg_pinv.atol_rtol_float"
            | "aten.linalg_matrix_rank.default"
            | "aten.linalg_matrix_rank.atol_rtol_tensor"
            | "aten.linalg_matrix_rank.atol_rtol_float"
            | "aten.linalg_cond.default"
            | "aten.linalg_lstsq.default"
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
        "aten.linalg_inv.default" | "aten.inverse.default" => lower_inv(ctx),
        "aten.linalg_inv_ex.default" => lower_inv_ex(ctx),
        "aten.linalg_cholesky.default"
        | "aten.linalg_cholesky_ex.default"
        | "aten.cholesky.default" => {
            lower_cholesky(ctx, target == "aten.linalg_cholesky_ex.default")
        }
        "aten.cholesky_inverse.default" => lower_cholesky_inverse(ctx),
        "aten.cholesky_solve.default" => lower_cholesky_solve(ctx),
        "aten.linalg_solve_triangular.default" => lower_solve_triangular(ctx),
        "aten.linalg_lu_factor_ex.default" => lower_lu_factor_ex(ctx),
        "aten.linalg_lu.default" => lower_lu(ctx),
        "aten.linalg_lu_solve.default" => lower_lu_solve(ctx),
        "aten.linalg_solve.default" | "aten.linalg_solve_ex.default" => {
            lower_solve(ctx, target == "aten.linalg_solve_ex.default")
        }
        "aten.linalg_qr.default" => lower_qr(ctx),
        "aten.linalg_svd.default" | "aten._linalg_svd.default" => lower_svd(ctx),
        "aten.linalg_svdvals.default" => lower_svdvals(ctx),
        "aten.linalg_eigh.default" | "aten._linalg_eigh.default" => lower_eigh(ctx, false),
        "aten.linalg_eigvalsh.default" => lower_eigh(ctx, true),
        "aten.linalg_slogdet.default" | "aten._linalg_slogdet.default" => lower_slogdet(ctx),
        "aten.linalg_pinv.default"
        | "aten.linalg_pinv.atol_rtol_tensor"
        | "aten.linalg_pinv.atol_rtol_float" => lower_pinv(ctx, target),
        "aten.linalg_matrix_rank.default"
        | "aten.linalg_matrix_rank.atol_rtol_tensor"
        | "aten.linalg_matrix_rank.atol_rtol_float" => lower_matrix_rank(ctx, target),
        "aten.linalg_cond.default" => lower_cond(ctx),
        "aten.linalg_lstsq.default" => lower_lstsq(ctx),
        _ => unreachable!(),
    }
}

/// Emit a `pkg.torch.aten` opset-1 operator with optional output slots and attach its portable
/// standard-ONNX opset-29 model-local `FunctionProto` fallback if available.
pub(crate) fn emit_aten_linalg(
    builder: &mut IrBuilder<'_>,
    op_type: &str,
    inputs: Vec<Option<ValueId>>,
    output_dtypes: &[Option<DataType>],
    attrs: Vec<(&str, Attribute)>,
) -> Vec<Option<ValueId>> {
    builder
        .graph
        .ensure_opset_import(TORCH_ATEN_DOMAIN, ATEN_LINALG_OPSET);
    crate::ops::linalg_functions::ensure_attached(builder.graph, op_type);

    let mut out_ids = Vec::with_capacity(output_dtypes.len());
    for (idx, dt_opt) in output_dtypes.iter().enumerate() {
        if let Some(dt) = dt_opt {
            let prefix = format!("{op_type}_{idx}");
            out_ids.push(Some(builder.create_unknown_shape_value(&prefix, *dt)));
        } else {
            out_ids.push(None);
        }
    }
    let mut node = onnx_runtime_ir::Node::new_with_output_slots(
        onnx_runtime_ir::NodeId(0),
        op_type,
        inputs,
        out_ids.clone(),
    );
    node.set_domain(TORCH_ATEN_DOMAIN);
    node.name = builder.fresh_name(op_type);
    for (k, v) in attrs {
        node.attributes.insert(k.to_string(), v);
    }
    builder.graph.insert_node(node);
    out_ids
}

/// Emit a 2-D identity matrix `I_{N x N}` of `dt` matching the trailing square order `N` of `a`.
fn emit_eye_for_square(ctx: &mut LoweringCtx<'_, '_>, a: ValueId, dt: DataType) -> Result<ValueId> {
    let rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("linalg op requires known input rank >= 2"))?;
    let n_1d = ctx
        .builder
        .shape(a, Some((rank - 1) as i64), Some(rank as i64));
    let nn = ctx.builder.concat(&[n_1d, n_1d], 0);
    let zeros = ctx.builder.constant_of_shape(nn, 0.0, dt)?;
    Ok(ctx.builder.emit1(
        "EyeLike",
        vec![Some(zeros)],
        dt,
        vec![("dtype", Attribute::Int(i64::from(dt.to_onnx())))],
    ))
}

/// Transpose the trailing two axes `(-2, -1)` of a tensor of rank >= 2.
fn transpose_last2(ctx: &mut LoweringCtx<'_, '_>, x: ValueId) -> Result<ValueId> {
    let rank = ctx
        .builder
        .rank(x)
        .ok_or_else(|| ctx.err("linalg transpose requires known input rank >= 2"))?;
    if rank < 2 {
        return Err(ctx.err(format!("expected rank >= 2, got rank {rank}")));
    }
    let mut perm: Vec<i64> = (0..rank as i64).collect();
    perm.swap(rank - 2, rank - 1);
    Ok(ctx.builder.transpose(x, perm))
}

/// Transpose the trailing two axes `(-2, -1)` given an explicit known rank >= 2.
fn transpose_last2_with_rank(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    rank: usize,
) -> Result<ValueId> {
    if rank < 2 {
        return Err(ctx.err(format!("expected rank >= 2, got rank {rank}")));
    }
    let mut perm: Vec<i64> = (0..rank as i64).collect();
    perm.swap(rank - 2, rank - 1);
    Ok(ctx.builder.transpose(x, perm))
}

/// Stamp known shape metadata from `src` onto `dst` (preserving `dst`'s own dtype) so
/// downstream lowerings like `extract_diagonal_last2` see the rank immediately before Stage 5.
fn copy_shape_from(builder: &mut IrBuilder<'_>, dst: ValueId, src: ValueId) {
    if let Some(sh) = builder.known_shape(src).map(|s| s.to_vec()) {
        let dt = builder.dtype(dst);
        builder.set_value_meta(dst, dt, sh);
    }
}

/// Ensure floating dtype supported by `pkg.torch.aten` (`Float16`, `BFloat16`, `Float32`, `Float64`).
fn ensure_linalg_float(ctx: &mut LoweringCtx<'_, '_>, x: ValueId) -> Result<(ValueId, DataType)> {
    let dt = ctx.builder.dtype(x);
    if onnx_runtime_ir::linalg_ops::is_supported_float(dt) {
        Ok((x, dt))
    } else {
        let casted = ctx.builder.cast(x, DataType::Float32);
        Ok((casted, DataType::Float32))
    }
}

/// Emit spectral/nuclear matrix norm (`ord = 2`, `ord = -2`, `ord = "nuc"`) via
/// `pkg.torch.aten::linalg_svd(compute_uv=0)`. Called from `ops/linalg_std.rs`.
pub(crate) fn lower_svd_matrix_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    d0: i64,
    d1: i64,
    keepdim: bool,
    kind: SvdMatrixNormKind,
) -> Result<Vec<ValueId>> {
    let (xf, dt) = ensure_linalg_float(ctx, x)?;
    let rank = ctx
        .builder
        .rank(xf)
        .ok_or_else(|| ctx.err("linalg_matrix_norm requires known input rank >= 2"))?;
    let u0 = d0 as usize;
    let u1 = d1 as usize;
    let mut perm: Vec<i64> = (0..rank)
        .filter(|&i| i != u0 && i != u1)
        .map(|i| i as i64)
        .collect();
    perm.push(d0);
    perm.push(d1);
    let xp = if perm.iter().enumerate().all(|(i, &p)| p == i as i64) {
        xf
    } else {
        ctx.builder.transpose(xf, perm)
    };

    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_svd",
        vec![Some(xp)],
        &[Some(dt)],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(0)),
        ],
    );
    let s = outs[0].unwrap();
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    let reduce_op = match kind {
        SvdMatrixNormKind::SpectralMax => "ReduceMax",
        SvdMatrixNormKind::SpectralMin => "ReduceMin",
        SvdMatrixNormKind::Nuclear => "ReduceSum",
    };
    let mut out = ctx
        .builder
        .reduce(reduce_op, s, Some(ax_last), false, false);
    if keepdim {
        let mut axes = vec![d0, d1];
        axes.sort_unstable();
        out = ctx.builder.unsqueeze(out, &axes);
    }
    Ok(vec![out])
}

#[derive(Clone, Copy)]
pub(crate) enum SvdMatrixNormKind {
    SpectralMax,
    SpectralMin,
    Nuclear,
}

// ── Direct pkg.torch.aten op lowerings ──────────────────────────────────────

fn lower_inv(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_inv",
        vec![Some(a)],
        &[Some(dt)],
        vec![],
    );
    Ok(vec![outs[0].unwrap()])
}

fn lower_inv_ex(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let check_errors = ctx.bool_arg("check_errors", 1, Some(false))?;
    let info_live = ctx.output_slot_is_live(1);

    // Fast path: when `info` output is unused and `check_errors=true`, emit single `linalg_inv`.
    if !info_live && check_errors {
        let outs = emit_aten_linalg(
            ctx.builder,
            "linalg_inv",
            vec![Some(a)],
            &[Some(dt)],
            vec![],
        );
        return Ok(vec![outs[0].unwrap()]);
    }

    // Bind `info` through `linalg_lu_factor_ex` + `linalg_lu_solve(LU, piv, I)` so singular
    // matrices return nonzero `info` without failing when `check_errors=false`.
    let lu_outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[Some(dt), Some(DataType::Int32), Some(DataType::Int32)],
        vec![("pivot", Attribute::Int(1))],
    );
    let lu = lu_outs[0].unwrap();
    let piv = lu_outs[1].unwrap();
    let info = lu_outs[2].unwrap();
    let eye = emit_eye_for_square(ctx, a, dt)?;
    let inv_outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(eye)],
        &[Some(dt)],
        vec![("left", Attribute::Int(1)), ("adjoint", Attribute::Int(0))],
    );
    Ok(vec![inv_outs[0].unwrap(), info])
}

fn lower_cholesky(ctx: &mut LoweringCtx<'_, '_>, is_ex: bool) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let upper = ctx.bool_arg("upper", 1, Some(false))?;
    let check_errors = if is_ex {
        ctx.bool_arg("check_errors", 2, Some(false))?
    } else {
        true
    };
    let bind_info = is_ex && (ctx.output_slot_is_live(1) || !check_errors);
    let out_types: Vec<Option<DataType>> = if bind_info {
        vec![Some(dt), Some(DataType::Int32)]
    } else {
        vec![Some(dt)]
    };
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_cholesky_ex",
        vec![Some(a)],
        &out_types,
        vec![("upper", Attribute::Int(i64::from(upper)))],
    );
    if bind_info {
        Ok(vec![outs[0].unwrap(), outs[1].unwrap()])
    } else {
        Ok(vec![outs[0].unwrap()])
    }
}

fn lower_cholesky_inverse(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let factor_raw = ctx.tensor_arg("self", 0)?;
    let (factor, dt) = ensure_linalg_float(ctx, factor_raw)?;
    let upper = ctx.bool_arg("upper", 1, Some(false))?;
    let eye = emit_eye_for_square(ctx, factor, dt)?;
    let inv_f = emit_aten_linalg(
        ctx.builder,
        "linalg_solve_triangular",
        vec![Some(factor), Some(eye)],
        &[Some(dt)],
        vec![
            ("upper", Attribute::Int(i64::from(upper))),
            ("left", Attribute::Int(1)),
            ("unitriangular", Attribute::Int(0)),
        ],
    )[0]
    .unwrap();
    copy_shape_from(ctx.builder, inv_f, factor);
    let inv_f_t = transpose_last2(ctx, inv_f)?;
    let out = if upper {
        // U^{-1} @ U^{-T}
        ctx.builder.matmul(inv_f, inv_f_t)
    } else {
        // L^{-T} @ L^{-1}
        ctx.builder.matmul(inv_f_t, inv_f)
    };
    Ok(vec![out])
}

fn lower_cholesky_solve(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let b_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let u_arg = ctx.scalar_or_tensor_arg("input2", 1)?;
    let (b_p, u_p, _) = ctx.promote_pair_values(&b_arg, &u_arg, PromotionKind::IntToFloat)?;
    let (b, dt) = ensure_linalg_float(ctx, b_p)?;
    let u = ctx.builder.cast(u_p, dt);
    let upper = ctx.bool_arg("upper", 2, Some(false))?;
    let u_t = transpose_last2(ctx, u)?;

    let (first_mat, first_upper, second_mat, second_upper) = if upper {
        // A = U^T U -> solve U^T y = B (lower), then U x = y (upper)
        (u_t, false, u, true)
    } else {
        // A = L L^T -> solve L y = B (lower), then L^T x = y (upper)
        (u, false, u_t, true)
    };
    let y = emit_aten_linalg(
        ctx.builder,
        "linalg_solve_triangular",
        vec![Some(first_mat), Some(b)],
        &[Some(dt)],
        vec![
            ("upper", Attribute::Int(i64::from(first_upper))),
            ("left", Attribute::Int(1)),
            ("unitriangular", Attribute::Int(0)),
        ],
    )[0]
    .unwrap();
    let x = emit_aten_linalg(
        ctx.builder,
        "linalg_solve_triangular",
        vec![Some(second_mat), Some(y)],
        &[Some(dt)],
        vec![
            ("upper", Attribute::Int(i64::from(second_upper))),
            ("left", Attribute::Int(1)),
            ("unitriangular", Attribute::Int(0)),
        ],
    )[0]
    .unwrap();
    Ok(vec![x])
}

fn lower_solve_triangular(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let b_arg = ctx.scalar_or_tensor_arg("B", 1)?;
    let (a_p, b_p, _) = ctx.promote_pair_values(&a_arg, &b_arg, PromotionKind::IntToFloat)?;
    let (a, dt) = ensure_linalg_float(ctx, a_p)?;
    let b = ctx.builder.cast(b_p, dt);
    let upper = ctx.bool_arg("upper", 2, Some(false))?;
    let left = ctx.bool_arg("left", 3, Some(true))?;
    let unitriangular = ctx.bool_arg("unitriangular", 4, Some(false))?;
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_solve_triangular",
        vec![Some(a), Some(b)],
        &[Some(dt)],
        vec![
            ("upper", Attribute::Int(i64::from(upper))),
            ("left", Attribute::Int(i64::from(left))),
            ("unitriangular", Attribute::Int(i64::from(unitriangular))),
        ],
    );
    Ok(vec![outs[0].unwrap()])
}

fn lower_lu_factor_ex(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let pivot = ctx.bool_arg("pivot", 1, Some(true))?;
    let check_errors = ctx.bool_arg("check_errors", 2, Some(false))?;
    let bind_info = ctx.output_slot_is_live(2) || !check_errors;
    let out_types = if bind_info {
        vec![Some(dt), Some(DataType::Int32), Some(DataType::Int32)]
    } else {
        vec![Some(dt), Some(DataType::Int32)]
    };
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &out_types,
        vec![("pivot", Attribute::Int(i64::from(pivot)))],
    );
    if bind_info {
        Ok(vec![outs[0].unwrap(), outs[1].unwrap(), outs[2].unwrap()])
    } else {
        Ok(vec![outs[0].unwrap(), outs[1].unwrap()])
    }
}

/// Lower `aten.linalg_lu(A, pivot=True) -> (P, L, U)` from `pkg.torch.aten::linalg_lu_factor_ex`.
fn lower_lu(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("A", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let pivot = ctx.bool_arg("pivot", 1, Some(true))?;
    let rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_lu requires known input rank >= 2"))?;

    let lu_outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[Some(dt), Some(DataType::Int32), Some(DataType::Int32)],
        vec![("pivot", Attribute::Int(i64::from(pivot)))],
    );
    let lu = lu_outs[0].unwrap();
    let pivots = lu_outs[1].unwrap();

    // K = min(M, N)
    let m_1d = ctx
        .builder
        .shape(a, Some((rank - 2) as i64), Some((rank - 1) as i64));
    let n_1d = ctx
        .builder
        .shape(a, Some((rank - 1) as i64), Some(rank as i64));
    let k_1d = ctx.builder.min2(m_1d, n_1d);
    let zero_1d = ctx.builder.const_i64_vec(&[0]);
    let ax_m = ctx.builder.const_i64_vec(&[(rank - 2) as i64]);
    let ax_n = ctx.builder.const_i64_vec(&[(rank - 1) as i64]);

    // L = strict lower triangle of LU[..., :, :K] + Eye(M, K)
    let lu_mk = ctx.builder.slice(lu, zero_1d, k_1d, Some(ax_n), None);
    let neg1 = ctx.builder.const_i64(-1);
    let l_strict = ctx.builder.emit1(
        "Trilu",
        vec![Some(lu_mk), Some(neg1)],
        dt,
        vec![("upper", Attribute::Int(0))],
    );
    let mk_sh = ctx.builder.concat(&[m_1d, k_1d], 0);
    let mk_zeros = ctx.builder.constant_of_shape(mk_sh, 0.0, dt)?;
    let eye_mk = ctx.builder.emit1(
        "EyeLike",
        vec![Some(mk_zeros)],
        dt,
        vec![("dtype", Attribute::Int(i64::from(dt.to_onnx())))],
    );
    let l = ctx.builder.add(l_strict, eye_mk);

    // U = upper triangle of LU[..., :K, :]
    let lu_kn = ctx.builder.slice(lu, zero_1d, k_1d, Some(ax_m), None);
    let zero_s = ctx.builder.const_i64(0);
    let u = ctx.builder.emit1(
        "Trilu",
        vec![Some(lu_kn), Some(zero_s)],
        dt,
        vec![("upper", Attribute::Int(1))],
    );

    // P: empty `[0]` when pivot=false or unused, else permutation matrix `[..., M, M]` with `P @ L @ U == A`.
    let p = if !pivot || !ctx.output_slot_is_live(0) {
        let z0 = ctx.builder.const_i64_vec(&[0]);
        ctx.builder.constant_of_shape(z0, 0.0, dt)?
    } else {
        build_perm_matrix_from_pivots(ctx, a, pivots, dt)?
    };
    Ok(vec![p, l, u])
}

/// Build permutation matrix `P[..., M, M]` from 1-based LAPACK `pivots[..., K]` so `P @ L @ U == A`
/// (applying column swaps `(k, pivots[k] - 1)` to `I_M` for `k = 0..K`).
fn build_perm_matrix_from_pivots(
    ctx: &mut LoweringCtx<'_, '_>,
    a: ValueId,
    pivots: ValueId,
    dt: DataType,
) -> Result<ValueId> {
    let rank = ctx.builder.rank(a).unwrap();
    let m_1d = ctx
        .builder
        .shape(a, Some((rank - 2) as i64), Some((rank - 1) as i64));
    let k_1d = ctx
        .builder
        .shape(pivots, Some((rank - 2) as i64), Some((rank - 1) as i64));
    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let m_s = ctx.builder.squeeze(m_1d, Some(ax0));
    let k_s = ctx.builder.squeeze(k_1d, Some(ax0));

    // Flatten leading batch dims into `[B, K]` and `[B, M]` so the loop is uniform for any rank.
    let piv_i64 = ctx.builder.cast(pivots, DataType::Int64);
    let one_s = ctx.builder.const_i64(1);
    let piv_0based = ctx.builder.sub(piv_i64, one_s);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let flat_piv_sh = ctx.builder.concat(&[neg1, k_1d], 0);
    let piv_2d = ctx.builder.reshape(piv_0based, flat_piv_sh, false); // [B, K]
    let b_1d = ctx.builder.shape(piv_2d, Some(0), Some(1));
    let zero_s = ctx.builder.const_i64(0);
    let base_idx = ctx.builder.range(zero_s, m_s, one_s); // [M]
    let bm_sh = ctx.builder.concat(&[b_1d, m_1d], 0);
    let init_perm = ctx.builder.expand(base_idx, bm_sh); // [B, M]

    // Loop `k = 0..K`: swap entries at positions `k` and `piv_2d[:, k]` in `perm[B, M]`.
    let mut body = Graph::new();
    body.name = ctx.builder.fresh_name("lu_perm_body");
    body.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    body.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

    let visible = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut body, start_id, visible);
        let iter_n = sub.fresh_name("iter");
        let iter = sub
            .graph
            .create_named_value(iter_n, DataType::Int64, Vec::new());
        sub.graph.add_input(iter);
        let cond_n = sub.fresh_name("cond");
        let cond_in = sub
            .graph
            .create_named_value(cond_n, DataType::Bool, Vec::new());
        sub.graph.add_input(cond_in);
        let perm_n = sub.fresh_name("perm");
        let perm = sub
            .graph
            .create_named_value(perm_n, DataType::Int64, Vec::new());
        sub.graph.mark_value_shape_unknown(perm);
        sub.graph.add_input(perm);

        let cap_piv = sub.graph.create_named_value(
            ctx.builder
                .graph
                .value(piv_2d)
                .name
                .as_deref()
                .unwrap()
                .to_string(),
            DataType::Int64,
            Vec::new(),
        );
        sub.graph.mark_value_shape_unknown(cap_piv);

        // p_col = cap_piv[:, iter:iter+1] -> [B, 1]
        let iter_1d = sub.unsqueeze(iter, &[0]);
        let p_col = sub.gather(cap_piv, iter_1d, 1); // [B, 1]
        let p_sh = sub.shape(p_col, None, None);
        let k_col = sub.expand(iter_1d, p_sh); // [B, 1]
        let val_k = sub.gather_elements(perm, k_col, 1);
        let val_p = sub.gather_elements(perm, p_col, 1);
        let swapped1 = sub.scatter_elements(perm, k_col, val_p, 1, None);
        let swapped2 = sub.scatter_elements(swapped1, p_col, val_k, 1, None);

        let cond_out = sub.const_bool(true);
        sub.graph.add_output(cond_out);
        sub.graph.add_output(swapped2);
        end_id = sub.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    let init_cond = ctx.builder.const_bool(true);
    let perm_2d = ctx.builder.emit_with_subgraphs(
        "Loop",
        vec![Some(k_s), Some(init_cond), Some(init_perm)],
        &[DataType::Int64],
        Vec::new(),
        vec![("body", body)],
    )[0];

    // Convert `perm_2d[B, M]` (where row `r` of P^T has 1 at `perm_2d[b, r]`, so P has 1 at
    // row `perm_2d[b, c]`, col `c`) into matrix `P[B, M, M]` via `OneHot(perm_2d, M, axis=-2)`!
    let zero_f = ctx.builder.const_scalar(0.0, dt)?;
    let one_f = ctx.builder.const_scalar(1.0, dt)?;
    let z_1d = ctx.builder.unsqueeze(zero_f, &[0]);
    let o_1d = ctx.builder.unsqueeze(one_f, &[0]);
    let vals = ctx.builder.concat(&[z_1d, o_1d], 0);
    // OneHot on axis=1: output [B, M, M] has `out[b, perm_2d[b, c], c] = 1`!
    let p_3d = ctx.builder.emit1(
        "OneHot",
        vec![Some(perm_2d), Some(m_s), Some(vals)],
        dt,
        vec![("axis", Attribute::Int(1))],
    );
    let out_sh = if rank == 2 {
        ctx.builder.concat(&[m_1d, m_1d], 0)
    } else {
        let batch_sh = ctx.builder.shape(a, Some(0), Some((rank - 2) as i64));
        ctx.builder.concat(&[batch_sh, m_1d, m_1d], 0)
    };
    Ok(ctx.builder.reshape(p_3d, out_sh, false))
}

fn lower_lu_solve(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let lu_raw = ctx.tensor_arg("LU", 0)?;
    let piv_raw = ctx.tensor_arg("pivots", 1)?;
    let b_raw = ctx.tensor_arg("B", 2)?;
    let (lu, dt) = ensure_linalg_float(ctx, lu_raw)?;
    let piv = ctx.builder.cast(piv_raw, DataType::Int32);
    let b = ctx.builder.cast(b_raw, dt);
    let left = ctx.bool_arg("left", 3, Some(true))?;
    let adjoint = ctx.bool_arg("adjoint", 4, Some(false))?;
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(b)],
        &[Some(dt)],
        vec![
            ("left", Attribute::Int(i64::from(left))),
            ("adjoint", Attribute::Int(i64::from(adjoint))),
        ],
    );
    Ok(vec![outs[0].unwrap()])
}

fn lower_solve(ctx: &mut LoweringCtx<'_, '_>, is_ex: bool) -> Result<Vec<ValueId>> {
    let a_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let b_arg = ctx.scalar_or_tensor_arg("B", 1)?;
    let (a_p, b_p, _) = ctx.promote_pair_values(&a_arg, &b_arg, PromotionKind::IntToFloat)?;
    let (a, dt) = ensure_linalg_float(ctx, a_p)?;
    let b = ctx.builder.cast(b_p, dt);
    let left = ctx.bool_arg("left", 2, Some(true))?;
    let check_errors = if is_ex {
        ctx.bool_arg("check_errors", 3, Some(false))?
    } else {
        true
    };

    // PyTorch `linalg.solve` accepts a vector RHS `B[..., N]` (rank = A.rank - 1, or rank 1 for 2D A).
    // `pkg.torch.aten::linalg_lu_solve` expects matrix `B` with rank >= 2, so unsqueeze & squeeze.
    let a_rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_solve requires known input ranks"))?;
    let b_rank = ctx
        .builder
        .rank(b)
        .ok_or_else(|| ctx.err("aten.linalg_solve requires known input ranks"))?;
    let b_is_vec = b_rank == 1 || (b_rank + 1 == a_rank && left);
    let b_mat = if b_is_vec {
        let axis = if left { -1 } else { -2 };
        ctx.builder.unsqueeze(b, &[axis])
    } else {
        b
    };

    let bind_info = is_ex && (ctx.output_slot_is_live(1) || !check_errors);
    let lu_types = if bind_info {
        vec![Some(dt), Some(DataType::Int32), Some(DataType::Int32)]
    } else {
        vec![Some(dt), Some(DataType::Int32)]
    };
    let lu_outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &lu_types,
        vec![("pivot", Attribute::Int(1))],
    );
    let lu = lu_outs[0].unwrap();
    let piv = lu_outs[1].unwrap();
    let mut x = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(b_mat)],
        &[Some(dt)],
        vec![
            ("left", Attribute::Int(i64::from(left))),
            ("adjoint", Attribute::Int(0)),
        ],
    )[0]
    .unwrap();
    if b_is_vec {
        let ax = ctx.builder.const_i64_vec(&[if left { -1 } else { -2 }]);
        x = ctx.builder.squeeze(x, Some(ax));
    }
    if bind_info {
        Ok(vec![x, lu_outs[2].unwrap()])
    } else {
        Ok(vec![x])
    }
}

fn lower_qr(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let mode = ctx.opt_str_arg("mode", 1)?.unwrap_or("reduced");
    let q_live = ctx.output_slot_is_live(0);
    let r_live = ctx.output_slot_is_live(1);
    let out_types = if mode == "r" && !q_live {
        vec![None, Some(dt)]
    } else if !r_live && q_live && mode != "r" {
        vec![Some(dt), None]
    } else {
        vec![Some(dt), Some(dt)]
    };
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_qr",
        vec![Some(a)],
        &out_types,
        vec![("mode", Attribute::String(mode.as_bytes().to_vec()))],
    );
    let q = match outs[0] {
        Some(v) => v,
        None => {
            let empty_sh = ctx.builder.const_i64_vec(&[0, 0]);
            ctx.builder.constant_of_shape(empty_sh, 0.0, dt)?
        }
    };
    let r = match outs[1] {
        Some(v) => v,
        None => {
            let empty_sh = ctx.builder.const_i64_vec(&[0, 0]);
            ctx.builder.constant_of_shape(empty_sh, 0.0, dt)?
        }
    };
    Ok(vec![q, r])
}

fn lower_svd(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("A", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let full_matrices = ctx.bool_arg("full_matrices", 1, Some(true))?;
    let compute_uv = if ctx.find_named("compute_uv").is_some() {
        ctx.bool_arg("compute_uv", 2, Some(true))?
    } else {
        ctx.output_slot_is_live(0) || ctx.output_slot_is_live(2)
    };
    if !compute_uv {
        let outs = emit_aten_linalg(
            ctx.builder,
            "linalg_svd",
            vec![Some(a)],
            &[Some(dt)],
            vec![
                ("full_matrices", Attribute::Int(0)),
                ("compute_uv", Attribute::Int(0)),
            ],
        );
        let s = outs[0].unwrap();
        let empty_sh = ctx.builder.const_i64_vec(&[0, 0]);
        let empty = ctx.builder.constant_of_shape(empty_sh, 0.0, dt)?;
        return Ok(vec![empty, s, empty]);
    }
    let out_types = [
        if ctx.output_slot_is_live(0) {
            Some(dt)
        } else {
            None
        },
        if ctx.output_slot_is_live(1) {
            Some(dt)
        } else {
            None
        },
        if ctx.output_slot_is_live(2) {
            Some(dt)
        } else {
            None
        },
    ];
    let out_types = if out_types.iter().all(Option::is_none) {
        [Some(dt), Some(dt), Some(dt)]
    } else {
        out_types
    };
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_svd",
        vec![Some(a)],
        &out_types,
        vec![
            ("full_matrices", Attribute::Int(i64::from(full_matrices))),
            ("compute_uv", Attribute::Int(1)),
        ],
    );
    let empty_sh = ctx.builder.const_i64_vec(&[0, 0]);
    let mut res = Vec::with_capacity(3);
    for slot in outs {
        if let Some(v) = slot {
            res.push(v);
        } else {
            res.push(ctx.builder.constant_of_shape(empty_sh, 0.0, dt)?);
        }
    }
    Ok(res)
}

fn lower_svdvals(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("A", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_svd",
        vec![Some(a)],
        &[Some(dt)],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(0)),
        ],
    );
    Ok(vec![outs[0].unwrap()])
}

fn lower_eigh(ctx: &mut LoweringCtx<'_, '_>, vals_only: bool) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let raw_uplo = ctx
        .opt_str_arg("UPLO", 1)?
        .or(ctx.opt_str_arg("uplo", 1)?)
        .unwrap_or("L");
    let uplo = match raw_uplo {
        "L" | "l" => "L",
        "U" | "u" => "U",
        other => {
            return Err(ctx.err(format!(
                "aten.linalg_eigh expected UPLO \"L\" or \"U\", got {other:?}"
            )));
        }
    };
    let want_vecs = !vals_only && ctx.output_slot_is_live(1);
    let out_types = if want_vecs {
        vec![Some(dt), Some(dt)]
    } else {
        vec![Some(dt)]
    };
    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_eigh",
        vec![Some(a)],
        &out_types,
        vec![("uplo", Attribute::String(uplo.as_bytes().to_vec()))],
    );
    if want_vecs {
        Ok(vec![outs[0].unwrap(), outs[1].unwrap()])
    } else {
        Ok(vec![outs[0].unwrap()])
    }
}

// ── Derived ops built cleanly on pkg.torch.aten decompositions ──────────────

/// Overflow-safe `aten.linalg_slogdet` via `pkg.torch.aten::linalg_lu_factor_ex`:
/// `logabsdet = sum(log(|diag(U)|))`, `sign = prod(sign(diag(U))) * (-1)^(pivot swaps)`.
fn lower_slogdet(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;
    let rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_slogdet requires known input rank >= 2"))?;

    // Bind `info` so singular matrices return (sign=0, logabsdet=-inf) instead of raising.
    let lu_outs = emit_aten_linalg(
        ctx.builder,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[Some(dt), Some(DataType::Int32), Some(DataType::Int32)],
        vec![("pivot", Attribute::Int(1))],
    );
    let lu = lu_outs[0].unwrap();
    let pivots = lu_outs[1].unwrap();
    copy_shape_from(ctx.builder, lu, a);

    // Diagonal of U has shape [..., N]
    let diag = crate::ops::residual::extract_diagonal_last2(ctx, lu, 0)?;
    let abs_diag = ctx.builder.abs(diag);
    let log_abs_diag = ctx.builder.log(abs_diag);
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    let logabsdet = ctx
        .builder
        .reduce("ReduceSum", log_abs_diag, Some(ax_last), false, false);

    let diag_signs = ctx.builder.emit1("Sign", vec![Some(diag)], dt, Vec::new());
    let diag_sign_prod = ctx
        .builder
        .reduce("ReduceProd", diag_signs, Some(ax_last), false, false);

    // Count pivot swaps: 1-based `pivots[i] != i + 1`.
    let n_1d = ctx
        .builder
        .shape(a, Some((rank - 1) as i64), Some(rank as i64));
    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let n_s = ctx.builder.squeeze(n_1d, Some(ax0));
    let one_i64 = ctx.builder.const_i64(1);
    let n_plus_1 = ctx.builder.add(n_s, one_i64);
    let expected_1based = ctx.builder.range(one_i64, n_plus_1, one_i64);
    let expected_i32 = ctx.builder.cast(expected_1based, DataType::Int32);
    let no_swap = ctx.builder.equal(pivots, expected_i32);
    let swapped = ctx.builder.not(no_swap);
    let swapped_i64 = ctx.builder.cast(swapped, DataType::Int64);
    let swap_count = ctx
        .builder
        .reduce("ReduceSum", swapped_i64, Some(ax_last), false, false);
    let two_i64 = ctx.builder.const_i64(2);
    let parity = ctx.builder.emit1(
        "Mod",
        vec![Some(swap_count), Some(two_i64)],
        DataType::Int64,
        Vec::new(),
    );
    let is_odd = ctx.builder.equal(parity, one_i64);
    let pos_one = ctx.builder.const_scalar(1.0, dt)?;
    let neg_one = ctx.builder.const_scalar(-1.0, dt)?;
    let piv_sign = ctx.builder.where_op(is_odd, neg_one, pos_one);

    let sign = ctx.builder.mul(diag_sign_prod, piv_sign);
    Ok(vec![sign, logabsdet])
}

fn dtype_eps(dt: DataType) -> f64 {
    match dt {
        DataType::Float64 => f64::EPSILON,
        DataType::Float32 => f64::from(f32::EPSILON),
        DataType::Float16 => 2.0f64.powi(-10),
        DataType::BFloat16 => 2.0f64.powi(-7),
        _ => f64::from(f32::EPSILON),
    }
}

/// Compute SVD cutoff tolerance `max(atol, rtol * max(S))` with PyTorch default `rtol = max(M, N) * eps`.
fn svd_cutoff_tol(
    ctx: &mut LoweringCtx<'_, '_>,
    a: ValueId,
    s: ValueId,
    dt: DataType,
    atol: Option<ValueId>,
    rtol: Option<ValueId>,
) -> Result<ValueId> {
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    let s_max = ctx
        .builder
        .reduce("ReduceMax", s, Some(ax_last), true, false);
    let rtol_v = if let Some(r) = rtol {
        let rc = ctx.builder.cast(r, dt);
        ctx.builder.unsqueeze(rc, &[-1])
    } else if atol.is_some() {
        ctx.builder.const_scalar(0.0, dt)?
    } else {
        let rank = ctx
            .builder
            .rank(a)
            .ok_or_else(|| ctx.err("SVD cutoff requires known input rank >= 2"))?;
        let m_1d = ctx
            .builder
            .shape(a, Some((rank - 2) as i64), Some((rank - 1) as i64));
        let n_1d = ctx
            .builder
            .shape(a, Some((rank - 1) as i64), Some(rank as i64));
        let max_mn = ctx.builder.max2(m_1d, n_1d);
        let max_mn_f = ctx.builder.cast(max_mn, dt);
        let eps = ctx.builder.const_scalar(dtype_eps(dt), dt)?;
        ctx.builder.mul(max_mn_f, eps)
    };
    let rtol_term = ctx.builder.mul(rtol_v, s_max);
    if let Some(at) = atol {
        let ac = ctx.builder.cast(at, dt);
        let ac_u = ctx.builder.unsqueeze(ac, &[-1]);
        Ok(ctx.builder.max2(ac_u, rtol_term))
    } else {
        Ok(rtol_term)
    }
}

fn lower_pinv(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;

    let (atol, rtol) = match target {
        "aten.linalg_pinv.default" => {
            let rcond = ctx
                .opt_float_arg("rcond", 1)?
                .map(|r| ctx.builder.const_scalar(r, dt))
                .transpose()?;
            (None, rcond)
        }
        "aten.linalg_pinv.atol_rtol_tensor" => (
            ctx.opt_tensor_arg("atol", 1)?,
            ctx.opt_tensor_arg("rtol", 2)?,
        ),
        "aten.linalg_pinv.atol_rtol_float" => (
            ctx.opt_float_arg("atol", 1)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?,
            ctx.opt_float_arg("rtol", 2)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?,
        ),
        _ => (None, None),
    };

    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_svd",
        vec![Some(a)],
        &[Some(dt), Some(dt), Some(dt)],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(1)),
        ],
    );
    let u = outs[0].unwrap();
    let s = outs[1].unwrap();
    let vh = outs[2].unwrap();
    let a_rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_pinv requires known input rank >= 2"))?;

    let tol = svd_cutoff_tol(ctx, a, s, dt, atol, rtol)?;
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let keep = ctx.builder.greater(s, tol);
    let safe_s = ctx.builder.where_op(keep, s, one);
    let inv_s_raw = ctx.builder.reciprocal(safe_s);
    let inv_s = ctx.builder.where_op(keep, inv_s_raw, zero);

    // pinv(A) = V * inv_s @ U^T
    let v = transpose_last2_with_rank(ctx, vh, a_rank)?;
    let ut = transpose_last2_with_rank(ctx, u, a_rank)?;
    let inv_s_row = ctx.builder.unsqueeze(inv_s, &[-2]);
    let v_scaled = ctx.builder.mul(v, inv_s_row);
    Ok(vec![ctx.builder.matmul(v_scaled, ut)])
}

fn lower_matrix_rank(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;

    let (atol, rtol) = match target {
        "aten.linalg_matrix_rank.default" => {
            let tol = ctx
                .opt_float_arg("tol", 1)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?;
            (tol, None)
        }
        "aten.linalg_matrix_rank.atol_rtol_tensor" => (
            ctx.opt_tensor_arg("atol", 1)?,
            ctx.opt_tensor_arg("rtol", 2)?,
        ),
        "aten.linalg_matrix_rank.atol_rtol_float" => (
            ctx.opt_float_arg("atol", 1)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?,
            ctx.opt_float_arg("rtol", 2)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?,
        ),
        _ => (None, None),
    };

    let s = emit_aten_linalg(
        ctx.builder,
        "linalg_svd",
        vec![Some(a)],
        &[Some(dt)],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(0)),
        ],
    )[0]
    .unwrap();
    let tol = svd_cutoff_tol(ctx, a, s, dt, atol, rtol)?;
    let keep = ctx.builder.greater(s, tol);
    let keep_i64 = ctx.builder.cast(keep, DataType::Int64);
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    Ok(vec![ctx.builder.reduce(
        "ReduceSum",
        keep_i64,
        Some(ax_last),
        false,
        false,
    )])
}

fn lower_cond(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt) = ensure_linalg_float(ctx, a_raw)?;

    if let Ok(Some(p_str)) = ctx.opt_str_arg("p", 1) {
        if p_str == "fro" {
            let inv_a = emit_aten_linalg(
                ctx.builder,
                "linalg_inv",
                vec![Some(a)],
                &[Some(dt)],
                vec![],
            )[0]
            .unwrap();
            let ax = ctx.builder.const_i64_vec(&[-2, -1]);
            let na = ctx.builder.reduce("ReduceL2", a, Some(ax), false, false);
            let ni = ctx
                .builder
                .reduce("ReduceL2", inv_a, Some(ax), false, false);
            return Ok(vec![ctx.builder.mul(na, ni)]);
        }
        return Err(ctx.err(format!(
            "aten.linalg_cond unsupported string p={p_str:?}; expected \"fro\" or numeric order"
        )));
    }

    let p = ctx.opt_float_arg("p", 1)?.unwrap_or(2.0);
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    if (p - 2.0).abs() == 0.0 || (p + 2.0).abs() == 0.0 {
        let s = emit_aten_linalg(
            ctx.builder,
            "linalg_svd",
            vec![Some(a)],
            &[Some(dt)],
            vec![
                ("full_matrices", Attribute::Int(0)),
                ("compute_uv", Attribute::Int(0)),
            ],
        )[0]
        .unwrap();
        let s_max = ctx
            .builder
            .reduce("ReduceMax", s, Some(ax_last), false, false);
        let s_min = ctx
            .builder
            .reduce("ReduceMin", s, Some(ax_last), false, false);
        return Ok(vec![if p > 0.0 {
            ctx.builder.div(s_max, s_min)
        } else {
            ctx.builder.div(s_min, s_max)
        }]);
    }

    // Matrix-norm product `||A||_p * ||A^{-1}||_p` for p in {1, -1, inf, -inf}.
    let inv_a = emit_aten_linalg(
        ctx.builder,
        "linalg_inv",
        vec![Some(a)],
        &[Some(dt)],
        vec![],
    )[0]
    .unwrap();
    copy_shape_from(ctx.builder, inv_a, a);
    let norm_of = |ctx: &mut LoweringCtx<'_, '_>, m: ValueId| -> Result<ValueId> {
        let rank = ctx
            .builder
            .rank(m)
            .ok_or_else(|| ctx.err("aten.linalg_cond requires known input rank >= 2"))?;
        let d0 = (rank - 2) as i64;
        let d1 = (rank - 1) as i64;
        let (sum_ax, red_ax, red_op) = if (p - 1.0).abs() == 0.0 {
            (d0, d1, "ReduceMax")
        } else if (p + 1.0).abs() == 0.0 {
            (d0, d1, "ReduceMin")
        } else if p.is_infinite() && p > 0.0 {
            (d1, d0, "ReduceMax")
        } else if p.is_infinite() && p < 0.0 {
            (d1, d0, "ReduceMin")
        } else {
            return Err(ctx.err(format!(
                "aten.linalg_cond unsupported numeric p={p}; expected 2, -2, 1, -1, inf, or -inf"
            )));
        };
        let a_sum = ctx.builder.const_i64_vec(&[sum_ax]);
        let sums = ctx.builder.reduce("ReduceL1", m, Some(a_sum), true, false);
        let a_red = ctx.builder.const_i64_vec(&[red_ax]);
        let reduced = ctx.builder.reduce(red_op, sums, Some(a_red), true, false);
        let both = ctx.builder.const_i64_vec(&[d0, d1]);
        Ok(ctx.builder.squeeze(reduced, Some(both)))
    };
    let na = norm_of(ctx, a)?;
    let ni = norm_of(ctx, inv_a)?;
    Ok(vec![ctx.builder.mul(na, ni)])
}

/// Lower `aten.linalg_lstsq(A, B, rcond=None, driver=None) -> (solution, residuals, rank, singular_values)`
/// via reduced SVD pseudoinverse `X = V * S^+ @ (U^T @ B)`.
fn lower_lstsq(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let b_arg = ctx.scalar_or_tensor_arg("b", 1)?;
    let (a_p, b_p, _) = ctx.promote_pair_values(&a_arg, &b_arg, PromotionKind::IntToFloat)?;
    let (a, dt) = ensure_linalg_float(ctx, a_p)?;
    let b = ctx.builder.cast(b_p, dt);
    let rcond = ctx
        .opt_float_arg("rcond", 2)?
        .map(|v| ctx.builder.const_scalar(v, dt))
        .transpose()?;

    let a_rank = ctx
        .builder
        .rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_lstsq requires known input ranks"))?;
    let b_rank = ctx
        .builder
        .rank(b)
        .ok_or_else(|| ctx.err("aten.linalg_lstsq requires known input ranks"))?;
    let b_is_vec = b_rank == 1 || b_rank + 1 == a_rank;
    let b_mat = if b_is_vec {
        ctx.builder.unsqueeze(b, &[-1])
    } else {
        b
    };

    let outs = emit_aten_linalg(
        ctx.builder,
        "linalg_svd",
        vec![Some(a)],
        &[Some(dt), Some(dt), Some(dt)],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(1)),
        ],
    );
    let u = outs[0].unwrap();
    let s = outs[1].unwrap();
    let vh = outs[2].unwrap();

    let tol = svd_cutoff_tol(ctx, a, s, dt, None, rcond)?;
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let keep = ctx.builder.greater(s, tol);
    let safe_s = ctx.builder.where_op(keep, s, one);
    let inv_s_raw = ctx.builder.reciprocal(safe_s);
    let inv_s = ctx.builder.where_op(keep, inv_s_raw, zero);

    let ut = transpose_last2_with_rank(ctx, u, a_rank)?;
    let v = transpose_last2_with_rank(ctx, vh, a_rank)?;
    let ut_b = ctx.builder.matmul(ut, b_mat);
    let inv_s_col = ctx.builder.unsqueeze(inv_s, &[-1]);
    let scaled = ctx.builder.mul(inv_s_col, ut_b);
    let sol_mat = ctx.builder.matmul(v, scaled);
    let solution = if b_is_vec {
        let neg1 = ctx.builder.const_i64_vec(&[-1]);
        ctx.builder.squeeze(sol_mat, Some(neg1))
    } else {
        sol_mat
    };

    // Residuals: sum((A @ X - B)^2, axis=-2) when live; empty otherwise.
    let residuals = if ctx.output_slot_is_live(1) {
        let ax = ctx.builder.matmul(a, sol_mat);
        let diff = ctx.builder.sub(ax, b_mat);
        let sq = ctx.builder.mul(diff, diff);
        let ax_m = ctx.builder.const_i64_vec(&[-2]);
        let r_mat = ctx
            .builder
            .reduce("ReduceSum", sq, Some(ax_m), false, false);
        if b_is_vec {
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            ctx.builder.squeeze(r_mat, Some(neg1))
        } else {
            r_mat
        }
    } else {
        let z0 = ctx.builder.const_i64_vec(&[0]);
        ctx.builder.constant_of_shape(z0, 0.0, dt)?
    };

    let rank_out = if ctx.output_slot_is_live(2) {
        let keep_i64 = ctx.builder.cast(keep, DataType::Int64);
        let ax_last = ctx.builder.const_i64_vec(&[-1]);
        ctx.builder
            .reduce("ReduceSum", keep_i64, Some(ax_last), false, false)
    } else {
        ctx.builder.const_i64(0)
    };

    Ok(vec![solution, residuals, rank_out, s])
}
