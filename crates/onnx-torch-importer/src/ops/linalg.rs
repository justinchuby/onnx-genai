//! Lowering for PyTorch ATen matrix inverse, decompositions, linear solves, and derived
//! linear-algebra operators onto the fast `pkg.torch.aten` opset-1 operator set (never
//! `com.microsoft`), supporting both real (`Float16`/`BFloat16`/`Float32`/`Float64`) and packed
//! complex (`complex64`/`complex128` via `complex=1`) matrices and attaching portable
//! standard-ONNX opset-29 model-local `FunctionProto`s for real-only calls via
//! [`crate::ops::linalg_functions`].

use std::collections::HashSet;

use onnx_runtime_ir::linalg_ops::{OPSET as ATEN_LINALG_OPSET, TORCH_ATEN_DOMAIN};
use onnx_runtime_ir::{Attribute, DataType, Graph, ModelFunctionKey, ValueId};

use crate::builder::IrBuilder;
use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx, ScalarOrTensor};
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
            | "aten.linalg_lu_factor.default"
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
            | "aten.linalg_pinv.rcond_tensor"
            | "aten.linalg_pinv.atol_rtol_tensor"
            | "aten.linalg_pinv.atol_rtol_float"
            | "aten.linalg_matrix_rank.default"
            | "aten.linalg_matrix_rank.tol_tensor"
            | "aten.linalg_matrix_rank.atol_rtol_tensor"
            | "aten.linalg_matrix_rank.atol_rtol_float"
            | "aten.linalg_cond.default"
            | "aten.linalg_cond.p_str"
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
        "aten.linalg_lu_factor.default" | "aten.linalg_lu_factor_ex.default" => {
            lower_lu_factor_ex(ctx, target == "aten.linalg_lu_factor_ex.default")
        }
        "aten.linalg_lu.default" => lower_lu(ctx),
        "aten.linalg_lu_solve.default" => lower_lu_solve(ctx),
        "aten.linalg_solve.default" | "aten.linalg_solve_ex.default" => {
            lower_solve(ctx, target == "aten.linalg_solve_ex.default")
        }
        "aten.linalg_qr.default" => lower_qr(ctx),
        "aten.linalg_svd.default" | "aten._linalg_svd.default" => {
            lower_svd(ctx, target == "aten._linalg_svd.default")
        }
        "aten.linalg_svdvals.default" => lower_svdvals(ctx),
        "aten.linalg_eigh.default" | "aten._linalg_eigh.default" => {
            lower_eigh(ctx, false, target == "aten._linalg_eigh.default")
        }
        "aten.linalg_eigvalsh.default" => lower_eigh(ctx, true, false),
        "aten.linalg_slogdet.default" | "aten._linalg_slogdet.default" => {
            lower_slogdet(ctx, target == "aten._linalg_slogdet.default")
        }
        "aten.linalg_pinv.default"
        | "aten.linalg_pinv.rcond_tensor"
        | "aten.linalg_pinv.atol_rtol_tensor"
        | "aten.linalg_pinv.atol_rtol_float" => lower_pinv(ctx, target),
        "aten.linalg_matrix_rank.default"
        | "aten.linalg_matrix_rank.tol_tensor"
        | "aten.linalg_matrix_rank.atol_rtol_tensor"
        | "aten.linalg_matrix_rank.atol_rtol_float" => lower_matrix_rank(ctx, target),
        "aten.linalg_cond.default" | "aten.linalg_cond.p_str" => lower_cond(ctx),
        "aten.linalg_lstsq.default" => lower_lstsq(ctx),
        _ => unreachable!(),
    }
}

fn graph_has_complex_linalg_op(graph: &Graph, op_type: &str) -> bool {
    graph.nodes().values().any(|n| {
        n.domain() == TORCH_ATEN_DOMAIN
            && n.op_type == op_type
            && n.attr("complex").and_then(Attribute::as_int) == Some(1)
    }) || graph
        .subgraphs()
        .values()
        .any(|sub| graph_has_complex_linalg_op(sub, op_type))
}

fn collect_linalg_ops(
    graph: &Graph,
    real_ops: &mut HashSet<String>,
    complex_ops: &mut HashSet<String>,
) {
    for node in graph.nodes().values() {
        if node.domain() == TORCH_ATEN_DOMAIN {
            if node.attr("complex").and_then(Attribute::as_int) == Some(1) {
                complex_ops.insert(node.op_type.clone());
            } else {
                real_ops.insert(node.op_type.clone());
            }
        }
    }
    for sub in graph.subgraphs().values() {
        collect_linalg_ops(sub, real_ops, complex_ops);
    }
}

/// Reconcile `pkg.torch.aten` model-local `FunctionProto`s against the surviving nodes of `graph`
/// (recursively across subgraphs):
/// - Removes any real-only `FunctionProto` whose op is either dead (eliminated by DCE) or invoked
///   with `complex=1` anywhere in the graph.
/// - Attaches the real-only portable `FunctionProto` for every surviving op invoked exclusively
///   with `complex=0` (recovering the fallback if a dead `complex=1` call was removed by DCE).
pub(crate) fn reconcile_linalg_functions(graph: &mut Graph) {
    let mut real_ops = HashSet::new();
    let mut complex_ops = HashSet::new();
    collect_linalg_ops(graph, &mut real_ops, &mut complex_ops);
    let to_remove: Vec<ModelFunctionKey> = graph
        .model_functions
        .keys()
        .filter(|k| {
            k.domain == TORCH_ATEN_DOMAIN
                && (!real_ops.contains(&k.name) || complex_ops.contains(&k.name))
        })
        .cloned()
        .collect();
    for key in to_remove {
        graph.model_functions.remove(&key);
    }
    for op_type in real_ops {
        if !complex_ops.contains(&op_type) {
            crate::ops::linalg_functions::ensure_attached(graph, &op_type);
        }
    }
}

/// Emit a `pkg.torch.aten` opset-1 operator with optional output slots (`Some((dtype, is_complex))`),
/// setting `complex=1` when `complex == true` and attaching the real-only portable standard-ONNX
/// opset-29 model-local `FunctionProto` fallback only when `complex == false` and no conflicting
/// complex call exists in the graph.
///
/// Rejects graphs that already import `pkg.torch.aten` at a conflicting opset version (!= 1).
pub(crate) fn emit_aten_linalg(
    ctx: &mut LoweringCtx<'_, '_>,
    op_type: &str,
    inputs: Vec<Option<ValueId>>,
    output_specs: &[Option<(DataType, bool)>],
    mut attrs: Vec<(&str, Attribute)>,
    complex: bool,
) -> Result<Vec<Option<ValueId>>> {
    if let Some(&existing) = ctx.builder.graph.opset_imports().get(TORCH_ATEN_DOMAIN)
        && existing != ATEN_LINALG_OPSET
    {
        return Err(ctx.err(format!(
            "{TORCH_ATEN_DOMAIN}::{op_type} requires opset {ATEN_LINALG_OPSET}, \
             conflicting with existing graph import {TORCH_ATEN_DOMAIN} version {existing}"
        )));
    }
    ctx.builder
        .graph
        .ensure_opset_import(TORCH_ATEN_DOMAIN, ATEN_LINALG_OPSET);
    if complex {
        attrs.push(("complex", Attribute::Int(1)));
        ctx.builder
            .graph
            .model_functions
            .remove(&ModelFunctionKey::new(TORCH_ATEN_DOMAIN, op_type, ""));
    } else if !graph_has_complex_linalg_op(ctx.builder.graph, op_type) {
        crate::ops::linalg_functions::ensure_attached(ctx.builder.graph, op_type);
    }

    let mut out_ids = Vec::with_capacity(output_specs.len());
    for (idx, spec_opt) in output_specs.iter().enumerate() {
        if let Some((dt, is_cplx_out)) = spec_opt {
            let prefix = format!("{op_type}_{idx}");
            let vid = ctx.builder.create_unknown_shape_value(&prefix, *dt);
            if *is_cplx_out {
                ctx.builder.mark_complex(vid);
            }
            out_ids.push(Some(vid));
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
    node.name = ctx.builder.fresh_name(op_type);
    for (k, v) in attrs {
        node.attributes.insert(k.to_string(), v);
    }
    ctx.builder.graph.insert_node(node);
    Ok(out_ids)
}

/// Emit an all-zero `Int32` status (`info`) tensor matching the leading batch shape of
/// `primary_out` (`[...batch, M, N]` real or `[...batch, M, N, 2]` packed complex), data-dependent
/// on `primary_out` so DCE never eliminates the checked linalg op when only `info` is consumed.
fn emit_zero_info_for_batch(
    ctx: &mut LoweringCtx<'_, '_>,
    primary_out: ValueId,
    is_complex: bool,
) -> Result<ValueId> {
    let axes = if is_complex {
        ctx.builder.const_i64_vec(&[-3, -2, -1])
    } else {
        ctx.builder.const_i64_vec(&[-2, -1])
    };
    let reduced = ctx
        .builder
        .reduce("ReduceSum", primary_out, Some(axes), false, false);
    let is_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(reduced)], DataType::Bool, Vec::new());
    let as_i32 = ctx.builder.cast(is_nan, DataType::Int32);
    let zero_i32 = ctx.builder.const_int_scalar(0, DataType::Int32)?;
    Ok(ctx.builder.mul(as_i32, zero_i32))
}

/// Emit an empty rank-1 tensor matching PyTorch's canonical disabled-factor shape:
/// `[0]` for real tensors, or packed `[0, 2]` (marked complex) for complex tensors.
fn emit_empty_1d(ctx: &mut LoweringCtx<'_, '_>, dt: DataType, is_complex: bool) -> Result<ValueId> {
    if is_complex {
        let sh = ctx.builder.const_i64_vec(&[0, 2]);
        let v = ctx.builder.constant_of_shape(sh, 0.0, dt)?;
        ctx.builder.mark_complex(v);
        Ok(v)
    } else {
        let z0 = ctx.builder.const_i64_vec(&[0]);
        ctx.builder.constant_of_shape(z0, 0.0, dt)
    }
}

/// Emit a 2-D identity matrix `I_{N x N}` of `dt` (lifted to packed `[N, N, 2]` when `is_complex`)
/// matching the trailing square matrix order `N` of `a`.
fn emit_eye_for_square(
    ctx: &mut LoweringCtx<'_, '_>,
    a: ValueId,
    dt: DataType,
    is_complex: bool,
) -> Result<ValueId> {
    let log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("linalg op requires known input rank >= 2"))?;
    let n_1d = ctx
        .builder
        .shape(a, Some((log_rank - 1) as i64), Some(log_rank as i64));
    let nn = ctx.builder.concat(&[n_1d, n_1d], 0);
    let zeros = ctx.builder.constant_of_shape(nn, 0.0, dt)?;
    let eye = ctx.builder.emit1(
        "EyeLike",
        vec![Some(zeros)],
        dt,
        vec![("dtype", Attribute::Int(i64::from(dt.to_onnx())))],
    );
    if is_complex {
        crate::ops::complex::lift_real(ctx.builder, eye, dt)
    } else {
        Ok(eye)
    }
}

/// Transpose (real) or conjugate-transpose (complex) the trailing two logical matrix axes
/// `(-2, -1)` given an explicit known logical rank >= 2.
fn adjoint_last2_with_rank(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    logical_rank: usize,
    is_complex: bool,
) -> Result<ValueId> {
    if logical_rank < 2 {
        return Err(ctx.err(format!(
            "expected matrix rank >= 2, got rank {logical_rank}"
        )));
    }
    let phys_rank = if is_complex {
        logical_rank + 1
    } else {
        logical_rank
    };
    let mut perm: Vec<i64> = (0..phys_rank as i64).collect();
    perm.swap(logical_rank - 2, logical_rank - 1);
    let transposed = ctx.builder.transpose(x, perm);
    if is_complex {
        ctx.builder.mark_complex(transposed);
        crate::ops::complex::emit_conj(ctx.builder, transposed)
    } else {
        Ok(transposed)
    }
}

/// Matrix multiplication `a @ b` for either real or packed complex matrices.
fn matmul_maybe_complex(
    builder: &mut IrBuilder<'_>,
    a: ValueId,
    b: ValueId,
    is_complex: bool,
) -> ValueId {
    if is_complex {
        crate::ops::complex::complex_matmul_matrices(builder, a, b)
    } else {
        builder.matmul(a, b)
    }
}

/// Stamp known shape metadata from `src` onto `dst` (preserving `dst`'s own dtype).
fn copy_shape_from(builder: &mut IrBuilder<'_>, dst: ValueId, src: ValueId) {
    if let Some(sh) = builder.known_shape(src).map(|s| s.to_vec()) {
        let dt = builder.dtype(dst);
        builder.set_value_meta(dst, dt, sh);
    }
}

/// Stamp logical shape metadata (stripping the trailing `2` lane if `src` is complex) onto real `dst`.
fn copy_logical_shape_from(builder: &mut IrBuilder<'_>, dst: ValueId, src: ValueId) {
    if let Some(sh) = builder.known_shape(src).map(|s| s.to_vec()) {
        let log_sh = if builder.is_complex(src) && sh.len() >= 2 {
            sh[..sh.len() - 1].to_vec()
        } else {
            sh
        };
        let dt = builder.dtype(dst);
        builder.set_value_meta(dst, dt, log_sh);
    }
}

/// Validate and normalize a single linalg operand (`Float16`/`BFloat16`/`Float32`/`Float64` for
/// real inputs, or `Float32`/`Float64` packed `[..., 2]` for complex64/complex128 inputs).
fn ensure_linalg_operand(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
) -> Result<(ValueId, DataType, bool)> {
    let dt = ctx.builder.dtype(x);
    if ctx.builder.is_complex(x) {
        if !onnx_runtime_ir::linalg_ops::is_supported_complex_float(dt) {
            return Err(ctx.err(format!(
                "complex {TORCH_ATEN_DOMAIN} linalg operator '{}' requires complex64 (Float32) \
                 or complex128 (Float64) storage, got {dt:?}",
                ctx.canonical_target
            )));
        }
        return Ok((x, dt, true));
    }
    if onnx_runtime_ir::linalg_ops::is_supported_float(dt) {
        Ok((x, dt, false))
    } else {
        let casted = ctx.builder.cast(x, DataType::Float32);
        Ok((casted, DataType::Float32, false))
    }
}

/// Promote a binary linalg tensor pair `(a_arg, b_arg)` supporting real+real, complex+complex,
/// and mixed real+complex operands (lifting real operands to `[real, 0]`).
fn ensure_linalg_pair(
    ctx: &mut LoweringCtx<'_, '_>,
    a_arg: &ScalarOrTensor,
    b_arg: &ScalarOrTensor,
) -> Result<(ValueId, ValueId, DataType, bool)> {
    let a_is_cplx = matches!(a_arg, ScalarOrTensor::Tensor(v) if ctx.builder.is_complex(*v));
    let b_is_cplx = matches!(b_arg, ScalarOrTensor::Tensor(v) if ctx.builder.is_complex(*v));
    if !a_is_cplx && !b_is_cplx {
        let (a_p, b_p, _) = ctx.promote_pair_values(a_arg, b_arg, PromotionKind::IntToFloat)?;
        let (a, dt, _) = ensure_linalg_operand(ctx, a_p)?;
        let (b_f, _, _) = ensure_linalg_operand(ctx, b_p)?;
        let b = ctx.builder.cast(b_f, dt);
        return Ok((a, b, dt, false));
    }
    let a_raw = match *a_arg {
        ScalarOrTensor::Tensor(v) => v,
        _ => return Err(ctx.err("binary linalg operator expects tensor operands")),
    };
    let b_raw = match *b_arg {
        ScalarOrTensor::Tensor(v) => v,
        _ => return Err(ctx.err("binary linalg operator expects tensor operands")),
    };
    if a_is_cplx {
        ensure_linalg_operand(ctx, a_raw)?;
    }
    if b_is_cplx {
        ensure_linalg_operand(ctx, b_raw)?;
    }
    let dt = if ctx.builder.dtype(a_raw) == DataType::Float64
        || ctx.builder.dtype(b_raw) == DataType::Float64
    {
        DataType::Float64
    } else {
        DataType::Float32
    };
    let a_c = if a_is_cplx {
        let v = ctx.builder.cast(a_raw, dt);
        copy_shape_from(ctx.builder, v, a_raw);
        ctx.builder.mark_complex(v);
        v
    } else {
        crate::ops::complex::lift_real(ctx.builder, a_raw, dt)?
    };
    let b_c = if b_is_cplx {
        let v = ctx.builder.cast(b_raw, dt);
        copy_shape_from(ctx.builder, v, b_raw);
        ctx.builder.mark_complex(v);
        v
    } else {
        crate::ops::complex::lift_real(ctx.builder, b_raw, dt)?
    };
    Ok((a_c, b_c, dt, true))
}

/// Overflow-safe scaled Frobenius norm over `logical_axes` of real or packed complex tensor `x`:
/// `max_mag * sqrt(sum((mag / safe_max)^2))`, returning `0.0` for all-zero / empty slices and
/// propagating `+inf` / `NaN` cleanly without overflowing intermediate squares (e.g. `1e20+1e20j`).
pub(crate) fn emit_scaled_frobenius_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    is_complex: bool,
    logical_axes: &[i64],
    keepdim: bool,
) -> Result<ValueId> {
    let dt = ctx.builder.dtype(x);
    let mag = if is_complex {
        crate::ops::complex::emit_complex_abs(ctx.builder, x)?
    } else {
        ctx.builder.abs(x)
    };
    let ax_v = ctx.builder.const_i64_vec(logical_axes);
    let max_mag = ctx
        .builder
        .reduce("ReduceMax", mag, Some(ax_v), true, false);
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    // Since `mag >= 0`, `max_mag <= 0` iff all elements are 0 or the reduced slice is empty (`-inf`).
    let is_zero_or_empty = ctx.builder.less_or_equal(max_mag, zero);
    let is_inf = ctx
        .builder
        .emit1("IsInf", vec![Some(max_mag)], DataType::Bool, Vec::new());
    let is_nan = ctx
        .builder
        .emit1("IsNaN", vec![Some(max_mag)], DataType::Bool, Vec::new());
    let non_finite = ctx.builder.or(is_inf, is_nan);
    let non_normal = ctx.builder.or(is_zero_or_empty, non_finite);
    let safe_max = ctx.builder.where_op(non_normal, one, max_mag);
    let scaled = ctx.builder.div(mag, safe_max);
    let sq = ctx.builder.mul(scaled, scaled);
    let sum_sq = ctx.builder.reduce("ReduceSum", sq, Some(ax_v), true, false);
    let root = ctx.builder.sqrt(sum_sq);
    let raw_norm = ctx.builder.mul(max_mag, root);
    let non_zero_res = ctx.builder.where_op(non_finite, max_mag, raw_norm);
    let mut out = ctx.builder.where_op(is_zero_or_empty, zero, non_zero_res);
    if !keepdim {
        out = ctx.builder.squeeze(out, Some(ax_v));
    }
    Ok(out)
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
    let (xf, dt, is_complex) = ensure_linalg_operand(ctx, x)?;
    let log_rank = ctx
        .builder
        .logical_rank(xf)
        .ok_or_else(|| ctx.err("linalg_matrix_norm requires known input rank >= 2"))?;
    let u0 = d0 as usize;
    let u1 = d1 as usize;
    let mut perm: Vec<i64> = (0..log_rank)
        .filter(|&i| i != u0 && i != u1)
        .map(|i| i as i64)
        .collect();
    perm.push(d0);
    perm.push(d1);
    if is_complex {
        perm.push(log_rank as i64);
    }
    let xp = if perm.iter().enumerate().all(|(i, &p)| p == i as i64) {
        xf
    } else {
        let t = ctx.builder.transpose(xf, perm);
        if is_complex {
            ctx.builder.mark_complex(t);
        }
        t
    };

    let outs = emit_aten_linalg(
        ctx,
        "linalg_svd",
        vec![Some(xp)],
        &[Some((dt, false))],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(0)),
        ],
        is_complex,
    )?;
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
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let outs = emit_aten_linalg(
        ctx,
        "linalg_inv",
        vec![Some(a)],
        &[Some((dt, is_complex))],
        vec![],
        is_complex,
    )?;
    Ok(vec![outs[0].unwrap()])
}

fn lower_inv_ex(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let check_errors = ctx.bool_arg("check_errors", 1, Some(false))?;
    let info_live = ctx.output_slot_is_live(1);

    // When `check_errors=true`, always execute the checked `linalg_inv` path so singular matrices
    // error at runtime; if `info` is also live, a succeeding checked call always has `info == 0`.
    if check_errors {
        let outs = emit_aten_linalg(
            ctx,
            "linalg_inv",
            vec![Some(a)],
            &[Some((dt, is_complex))],
            vec![],
            is_complex,
        )?;
        let inv = outs[0].unwrap();
        if info_live {
            let zero_info = emit_zero_info_for_batch(ctx, inv, is_complex)?;
            return Ok(vec![inv, zero_info]);
        }
        return Ok(vec![inv]);
    }

    // `check_errors=false`: bind `info` through `linalg_lu_factor_ex` + `linalg_lu_solve(LU, piv, I)`
    // so singular matrices return nonzero `info` without raising.
    let lu_outs = emit_aten_linalg(
        ctx,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((DataType::Int32, false)),
            Some((DataType::Int32, false)),
        ],
        vec![("pivot", Attribute::Int(1))],
        is_complex,
    )?;
    let lu = lu_outs[0].unwrap();
    let piv = lu_outs[1].unwrap();
    let info = lu_outs[2].unwrap();
    let eye = emit_eye_for_square(ctx, a, dt, is_complex)?;
    let inv_outs = emit_aten_linalg(
        ctx,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(eye)],
        &[Some((dt, is_complex))],
        vec![("left", Attribute::Int(1)), ("adjoint", Attribute::Int(0))],
        is_complex,
    )?;
    Ok(vec![inv_outs[0].unwrap(), info])
}

fn lower_cholesky(ctx: &mut LoweringCtx<'_, '_>, is_ex: bool) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let upper = ctx.bool_arg("upper", 1, Some(false))?;
    let check_errors = if is_ex {
        ctx.bool_arg("check_errors", 2, Some(false))?
    } else {
        true
    };
    let info_live = is_ex && ctx.output_slot_is_live(1);

    // Always emit full 2-slot arity `[Some(L), info_slot]` matching `FunctionProto` declaration.
    // When `check_errors=true`, keep slot 1 absent (`None` -> `""`) so CPU/CUDA EP checks SPD/HPD
    // and fails on invalid inputs; materialize all-zero `info` if slot 1 is live.
    if check_errors {
        let outs = emit_aten_linalg(
            ctx,
            "linalg_cholesky_ex",
            vec![Some(a)],
            &[Some((dt, is_complex)), None],
            vec![("upper", Attribute::Int(i64::from(upper)))],
            is_complex,
        )?;
        let l = outs[0].unwrap();
        if info_live {
            let zero_info = emit_zero_info_for_batch(ctx, l, is_complex)?;
            return Ok(vec![l, zero_info]);
        }
        return Ok(vec![l]);
    }

    let outs = emit_aten_linalg(
        ctx,
        "linalg_cholesky_ex",
        vec![Some(a)],
        &[Some((dt, is_complex)), Some((DataType::Int32, false))],
        vec![("upper", Attribute::Int(i64::from(upper)))],
        is_complex,
    )?;
    Ok(vec![outs[0].unwrap(), outs[1].unwrap()])
}

fn lower_cholesky_inverse(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let factor_raw = ctx.tensor_arg("self", 0)?;
    let (factor, dt, is_complex) = ensure_linalg_operand(ctx, factor_raw)?;
    let log_rank = ctx
        .builder
        .logical_rank(factor)
        .ok_or_else(|| ctx.err("aten.cholesky_inverse requires known input rank >= 2"))?;
    let upper = ctx.bool_arg("upper", 1, Some(false))?;
    let eye = emit_eye_for_square(ctx, factor, dt, is_complex)?;
    let inv_f = emit_aten_linalg(
        ctx,
        "linalg_solve_triangular",
        vec![Some(factor), Some(eye)],
        &[Some((dt, is_complex))],
        vec![
            ("upper", Attribute::Int(i64::from(upper))),
            ("left", Attribute::Int(1)),
            ("unitriangular", Attribute::Int(0)),
        ],
        is_complex,
    )?[0]
        .unwrap();
    copy_shape_from(ctx.builder, inv_f, factor);
    let inv_f_h = adjoint_last2_with_rank(ctx, inv_f, log_rank, is_complex)?;
    let out = if upper {
        // A = U^H U => A^{-1} = U^{-1} @ (U^{-1})^H
        matmul_maybe_complex(ctx.builder, inv_f, inv_f_h, is_complex)
    } else {
        // A = L L^H => A^{-1} = (L^{-1})^H @ L^{-1}
        matmul_maybe_complex(ctx.builder, inv_f_h, inv_f, is_complex)
    };
    Ok(vec![out])
}

fn lower_cholesky_solve(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let b_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let u_arg = ctx.scalar_or_tensor_arg("input2", 1)?;
    let (b, u, dt, is_complex) = ensure_linalg_pair(ctx, &b_arg, &u_arg)?;
    let u_log_rank = ctx
        .builder
        .logical_rank(u)
        .ok_or_else(|| ctx.err("aten.cholesky_solve requires known factor rank >= 2"))?;
    let upper = ctx.bool_arg("upper", 2, Some(false))?;
    let u_h = adjoint_last2_with_rank(ctx, u, u_log_rank, is_complex)?;

    let (first_mat, first_upper, second_mat, second_upper) = if upper {
        // A = U^H U -> solve U^H y = B (lower), then U x = y (upper)
        (u_h, false, u, true)
    } else {
        // A = L L^H -> solve L y = B (lower), then L^H x = y (upper)
        (u, false, u_h, true)
    };
    let y = emit_aten_linalg(
        ctx,
        "linalg_solve_triangular",
        vec![Some(first_mat), Some(b)],
        &[Some((dt, is_complex))],
        vec![
            ("upper", Attribute::Int(i64::from(first_upper))),
            ("left", Attribute::Int(1)),
            ("unitriangular", Attribute::Int(0)),
        ],
        is_complex,
    )?[0]
        .unwrap();
    let x = emit_aten_linalg(
        ctx,
        "linalg_solve_triangular",
        vec![Some(second_mat), Some(y)],
        &[Some((dt, is_complex))],
        vec![
            ("upper", Attribute::Int(i64::from(second_upper))),
            ("left", Attribute::Int(1)),
            ("unitriangular", Attribute::Int(0)),
        ],
        is_complex,
    )?[0]
        .unwrap();
    Ok(vec![x])
}

fn lower_solve_triangular(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let b_arg = ctx.scalar_or_tensor_arg("B", 1)?;
    let (a, b, dt, is_complex) = ensure_linalg_pair(ctx, &a_arg, &b_arg)?;
    let upper = ctx.bool_arg("upper", 2, Some(false))?;
    let left = ctx.bool_arg("left", 3, Some(true))?;
    let unitriangular = ctx.bool_arg("unitriangular", 4, Some(false))?;
    let outs = emit_aten_linalg(
        ctx,
        "linalg_solve_triangular",
        vec![Some(a), Some(b)],
        &[Some((dt, is_complex))],
        vec![
            ("upper", Attribute::Int(i64::from(upper))),
            ("left", Attribute::Int(i64::from(left))),
            ("unitriangular", Attribute::Int(i64::from(unitriangular))),
        ],
        is_complex,
    )?;
    Ok(vec![outs[0].unwrap()])
}

fn lower_lu_factor_ex(ctx: &mut LoweringCtx<'_, '_>, is_ex: bool) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let pivot = ctx.bool_arg("pivot", 1, Some(true))?;
    let check_errors = if is_ex {
        ctx.bool_arg("check_errors", 2, Some(false))?
    } else {
        true
    };
    let info_live = is_ex && ctx.output_slot_is_live(2);

    // Full 3-slot arity matching `FunctionProto` declaration. When `check_errors=true`, keep
    // slot 2 absent (`None`) so singular matrices error at runtime, and synthesize zero `info`
    // if slot 2 is live.
    if check_errors {
        let outs = emit_aten_linalg(
            ctx,
            "linalg_lu_factor_ex",
            vec![Some(a)],
            &[Some((dt, is_complex)), Some((DataType::Int32, false)), None],
            vec![("pivot", Attribute::Int(i64::from(pivot)))],
            is_complex,
        )?;
        let lu = outs[0].unwrap();
        let piv = outs[1].unwrap();
        if info_live {
            let zero_info = emit_zero_info_for_batch(ctx, lu, is_complex)?;
            return Ok(vec![lu, piv, zero_info]);
        }
        return Ok(vec![lu, piv]);
    }

    let outs = emit_aten_linalg(
        ctx,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((DataType::Int32, false)),
            Some((DataType::Int32, false)),
        ],
        vec![("pivot", Attribute::Int(i64::from(pivot)))],
        is_complex,
    )?;
    Ok(vec![outs[0].unwrap(), outs[1].unwrap(), outs[2].unwrap()])
}

/// Lower `aten.linalg_lu(A, pivot=True) -> (P, L, U)` from `pkg.torch.aten::linalg_lu_factor_ex`.
fn lower_lu(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("A", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let pivot = ctx.bool_arg("pivot", 1, Some(true))?;
    let log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_lu requires known input rank >= 2"))?;

    let lu_outs = emit_aten_linalg(
        ctx,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((DataType::Int32, false)),
            Some((DataType::Int32, false)),
        ],
        vec![("pivot", Attribute::Int(i64::from(pivot)))],
        is_complex,
    )?;
    let lu = lu_outs[0].unwrap();
    let pivots = lu_outs[1].unwrap();

    // K = min(M, N)
    let m_1d = ctx
        .builder
        .shape(a, Some((log_rank - 2) as i64), Some((log_rank - 1) as i64));
    let n_1d = ctx
        .builder
        .shape(a, Some((log_rank - 1) as i64), Some(log_rank as i64));
    let k_1d = ctx.builder.min2(m_1d, n_1d);
    let zero_1d = ctx.builder.const_i64_vec(&[0]);
    let ax_m = ctx.builder.const_i64_vec(&[(log_rank - 2) as i64]);
    let ax_n = ctx.builder.const_i64_vec(&[(log_rank - 1) as i64]);
    let neg1 = ctx.builder.const_i64(-1);
    let zero_s = ctx.builder.const_i64(0);
    let mk_sh = ctx.builder.concat(&[m_1d, k_1d], 0);
    let mk_zeros = ctx.builder.constant_of_shape(mk_sh, 0.0, dt)?;
    let eye_mk = ctx.builder.emit1(
        "EyeLike",
        vec![Some(mk_zeros)],
        dt,
        vec![("dtype", Attribute::Int(i64::from(dt.to_onnx())))],
    );

    let (l, u) = if is_complex {
        let (lu_re, lu_im) = crate::ops::complex::split_parts(ctx.builder, lu);
        let lu_re_mk = ctx.builder.slice(lu_re, zero_1d, k_1d, Some(ax_n), None);
        let lu_im_mk = ctx.builder.slice(lu_im, zero_1d, k_1d, Some(ax_n), None);
        let l_strict_re = ctx.builder.emit1(
            "Trilu",
            vec![Some(lu_re_mk), Some(neg1)],
            dt,
            vec![("upper", Attribute::Int(0))],
        );
        let l_strict_im = ctx.builder.emit1(
            "Trilu",
            vec![Some(lu_im_mk), Some(neg1)],
            dt,
            vec![("upper", Attribute::Int(0))],
        );
        let l_re = ctx.builder.add(l_strict_re, eye_mk);
        let l_c = crate::ops::complex::pack_parts(ctx.builder, l_re, l_strict_im);

        let lu_re_kn = ctx.builder.slice(lu_re, zero_1d, k_1d, Some(ax_m), None);
        let lu_im_kn = ctx.builder.slice(lu_im, zero_1d, k_1d, Some(ax_m), None);
        let u_re = ctx.builder.emit1(
            "Trilu",
            vec![Some(lu_re_kn), Some(zero_s)],
            dt,
            vec![("upper", Attribute::Int(1))],
        );
        let u_im = ctx.builder.emit1(
            "Trilu",
            vec![Some(lu_im_kn), Some(zero_s)],
            dt,
            vec![("upper", Attribute::Int(1))],
        );
        let u_c = crate::ops::complex::pack_parts(ctx.builder, u_re, u_im);
        (l_c, u_c)
    } else {
        // L = strict lower triangle of LU[..., :, :K] + Eye(M, K)
        let lu_mk = ctx.builder.slice(lu, zero_1d, k_1d, Some(ax_n), None);
        let l_strict = ctx.builder.emit1(
            "Trilu",
            vec![Some(lu_mk), Some(neg1)],
            dt,
            vec![("upper", Attribute::Int(0))],
        );
        let l = ctx.builder.add(l_strict, eye_mk);

        // U = upper triangle of LU[..., :K, :]
        let lu_kn = ctx.builder.slice(lu, zero_1d, k_1d, Some(ax_m), None);
        let u = ctx.builder.emit1(
            "Trilu",
            vec![Some(lu_kn), Some(zero_s)],
            dt,
            vec![("upper", Attribute::Int(1))],
        );
        (l, u)
    };

    // P: empty `[0]` (`[0, 2]` complex) when pivot=false or unused, else permutation matrix
    // `[..., M, M]` (lifted to complex if `is_complex`) with `P @ L @ U == A`.
    let p = if !pivot || !ctx.output_slot_is_live(0) {
        emit_empty_1d(ctx, dt, is_complex)?
    } else {
        let p_real = build_perm_matrix_from_pivots(ctx, a, pivots, dt, log_rank)?;
        if is_complex {
            crate::ops::complex::lift_real(ctx.builder, p_real, dt)?
        } else {
            p_real
        }
    };
    Ok(vec![p, l, u])
}

/// Build real permutation matrix `P[..., M, M]` from 1-based LAPACK `pivots[..., K]` so
/// `P @ L @ U == A` (applying column swaps `(k, pivots[k] - 1)` to `I_M` for `k = 0..K`).
fn build_perm_matrix_from_pivots(
    ctx: &mut LoweringCtx<'_, '_>,
    a: ValueId,
    pivots: ValueId,
    dt: DataType,
    log_rank: usize,
) -> Result<ValueId> {
    let m_1d = ctx
        .builder
        .shape(a, Some((log_rank - 2) as i64), Some((log_rank - 1) as i64));
    let k_1d = ctx.builder.shape(
        pivots,
        Some((log_rank - 2) as i64),
        Some((log_rank - 1) as i64),
    );
    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let m_s = ctx.builder.squeeze(m_1d, Some(ax0));
    let k_s = ctx.builder.squeeze(k_1d, Some(ax0));

    // Flatten leading batch dims into `[B, K]` and `[B, M]` explicitly with `allowzero=1`
    // (no `-1`) so empty matrices like `[2, 0]` (`K == 0`) or `[0, 2, 2]` (`B == 0`) work cleanly.
    let piv_i64 = ctx.builder.cast(pivots, DataType::Int64);
    let one_s = ctx.builder.const_i64(1);
    let piv_0based = ctx.builder.sub(piv_i64, one_s);
    let b_1d = if log_rank == 2 {
        ctx.builder.const_i64_vec(&[1])
    } else {
        let batch_sh = ctx.builder.shape(a, Some(0), Some((log_rank - 2) as i64));
        ctx.builder
            .reduce("ReduceProd", batch_sh, Some(ax0), true, false)
    };
    let flat_piv_sh = ctx.builder.concat(&[b_1d, k_1d], 0);
    let piv_2d = ctx.builder.reshape(piv_0based, flat_piv_sh, true); // [B, K]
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

    // Convert `perm_2d[B, M]` into matrix `P[B, M, M]` via `OneHot(perm_2d, M, axis=1)`.
    let zero_f = ctx.builder.const_scalar(0.0, dt)?;
    let one_f = ctx.builder.const_scalar(1.0, dt)?;
    let z_1d = ctx.builder.unsqueeze(zero_f, &[0]);
    let o_1d = ctx.builder.unsqueeze(one_f, &[0]);
    let vals = ctx.builder.concat(&[z_1d, o_1d], 0);
    let p_3d = ctx.builder.emit1(
        "OneHot",
        vec![Some(perm_2d), Some(m_s), Some(vals)],
        dt,
        vec![("axis", Attribute::Int(1))],
    );
    let out_sh = if log_rank == 2 {
        ctx.builder.concat(&[m_1d, m_1d], 0)
    } else {
        let batch_sh = ctx.builder.shape(a, Some(0), Some((log_rank - 2) as i64));
        ctx.builder.concat(&[batch_sh, m_1d, m_1d], 0)
    };
    Ok(ctx.builder.reshape(p_3d, out_sh, true))
}

fn lower_lu_solve(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let lu_arg = ctx.scalar_or_tensor_arg("LU", 0)?;
    let piv_raw = ctx.tensor_arg("pivots", 1)?;
    let b_arg = ctx.scalar_or_tensor_arg("B", 2)?;
    let (lu, b, dt, is_complex) = ensure_linalg_pair(ctx, &lu_arg, &b_arg)?;
    let piv = ctx.builder.cast(piv_raw, DataType::Int32);
    let left = ctx.bool_arg("left", 3, Some(true))?;
    let adjoint = ctx.bool_arg("adjoint", 4, Some(false))?;
    let outs = emit_aten_linalg(
        ctx,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(b)],
        &[Some((dt, is_complex))],
        vec![
            ("left", Attribute::Int(i64::from(left))),
            ("adjoint", Attribute::Int(i64::from(adjoint))),
        ],
        is_complex,
    )?;
    Ok(vec![outs[0].unwrap()])
}

/// PyTorch's exact vector-RHS predicate for `linalg.solve` (in logical matrix coordinates,
/// stripping the trailing `[real, imag]` lane of packed complex tensors):
/// `B.ndim == 1 || B.shape == A.shape[:-1]`.
fn is_solve_vector_rhs(ctx: &LoweringCtx<'_, '_>, a: ValueId, b: ValueId) -> Result<bool> {
    let a_sh = ctx
        .builder
        .known_shape(a)
        .ok_or_else(|| ctx.err("aten.linalg_solve requires known input shapes"))?;
    let b_sh = ctx
        .builder
        .known_shape(b)
        .ok_or_else(|| ctx.err("aten.linalg_solve requires known input shapes"))?;
    let a_log = if ctx.builder.is_complex(a) && !a_sh.is_empty() {
        &a_sh[..a_sh.len() - 1]
    } else {
        a_sh
    };
    let b_log = if ctx.builder.is_complex(b) && !b_sh.is_empty() {
        &b_sh[..b_sh.len() - 1]
    } else {
        b_sh
    };
    if b_log.len() == 1 {
        return Ok(true);
    }
    if b_log.len() + 1 == a_log.len() {
        return Ok(b_log == &a_log[..a_log.len() - 1]);
    }
    Ok(false)
}

fn lower_solve(ctx: &mut LoweringCtx<'_, '_>, is_ex: bool) -> Result<Vec<ValueId>> {
    let a_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let b_arg = ctx.scalar_or_tensor_arg("B", 1)?;
    let (a, b, dt, is_complex) = ensure_linalg_pair(ctx, &a_arg, &b_arg)?;
    let left = ctx.bool_arg("left", 2, Some(true))?;
    let check_errors = if is_ex {
        ctx.bool_arg("check_errors", 3, Some(false))?
    } else {
        true
    };

    let b_is_vec = is_solve_vector_rhs(ctx, a, b)?;
    if b_is_vec && !left {
        return Err(ctx.err(
            "aten.linalg_solve does not support `left=False` with a vector RHS `B` \
             (`B.ndim == 1` or `B.shape == A.shape[:-1]`); pass `left=True` or reshape `B` to `[..., 1, N]`",
        ));
    }
    let b_mat = if b_is_vec {
        let ax = if is_complex { -2 } else { -1 };
        let u = ctx.builder.unsqueeze(b, &[ax]);
        if is_complex {
            ctx.builder.mark_complex(u);
        }
        u
    } else {
        b
    };

    let info_live = is_ex && ctx.output_slot_is_live(1);
    let lu_types = if check_errors {
        vec![Some((dt, is_complex)), Some((DataType::Int32, false)), None]
    } else {
        vec![
            Some((dt, is_complex)),
            Some((DataType::Int32, false)),
            Some((DataType::Int32, false)),
        ]
    };
    let lu_outs = emit_aten_linalg(
        ctx,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &lu_types,
        vec![("pivot", Attribute::Int(1))],
        is_complex,
    )?;
    let lu = lu_outs[0].unwrap();
    let piv = lu_outs[1].unwrap();
    let mut x = emit_aten_linalg(
        ctx,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(b_mat)],
        &[Some((dt, is_complex))],
        vec![
            ("left", Attribute::Int(i64::from(left))),
            ("adjoint", Attribute::Int(0)),
        ],
        is_complex,
    )?[0]
        .unwrap();
    if b_is_vec {
        let ax = ctx
            .builder
            .const_i64_vec(&[if is_complex { -2 } else { -1 }]);
        x = ctx.builder.squeeze(x, Some(ax));
        if is_complex {
            ctx.builder.mark_complex(x);
        }
    }
    if is_ex {
        if check_errors {
            if info_live {
                let zero_info = emit_zero_info_for_batch(ctx, lu_outs[0].unwrap(), is_complex)?;
                return Ok(vec![x, zero_info]);
            }
            return Ok(vec![x]);
        }
        return Ok(vec![x, lu_outs[2].unwrap()]);
    }
    Ok(vec![x])
}

fn lower_qr(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let mode = ctx.opt_str_arg("mode", 1)?.unwrap_or("reduced");
    let q_live = ctx.output_slot_is_live(0);
    let r_live = ctx.output_slot_is_live(1);
    // In `mode="r"`, PyTorch returns an empty logical `[0]` tensor for Q (never `[..., 0, 0]`).
    let out_types = if mode == "r" {
        vec![None, Some((dt, is_complex))]
    } else if !r_live && q_live {
        vec![Some((dt, is_complex)), None]
    } else if !q_live && r_live {
        vec![None, Some((dt, is_complex))]
    } else {
        vec![Some((dt, is_complex)), Some((dt, is_complex))]
    };
    let outs = emit_aten_linalg(
        ctx,
        "linalg_qr",
        vec![Some(a)],
        &out_types,
        vec![("mode", Attribute::String(mode.as_bytes().to_vec()))],
        is_complex,
    )?;
    let q = match outs[0] {
        Some(v) => v,
        None => emit_empty_1d(ctx, dt, is_complex)?,
    };
    let r = match outs[1] {
        Some(v) => v,
        None => emit_empty_1d(ctx, dt, is_complex)?,
    };
    Ok(vec![q, r])
}

fn lower_svd(ctx: &mut LoweringCtx<'_, '_>, is_internal: bool) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("A", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    // `aten._linalg_svd.default` defaults `full_matrices=False`, while public `linalg_svd` defaults `True`.
    let default_full = !is_internal;
    let full_matrices = ctx.bool_arg("full_matrices", 1, Some(default_full))?;
    let compute_uv = if ctx.find_named("compute_uv").is_some() || is_internal {
        ctx.bool_arg("compute_uv", 2, Some(true))?
    } else {
        ctx.output_slot_is_live(0) || ctx.output_slot_is_live(2)
    };
    if !compute_uv {
        let outs = emit_aten_linalg(
            ctx,
            "linalg_svd",
            vec![Some(a)],
            &[Some((dt, false))],
            vec![
                ("full_matrices", Attribute::Int(0)),
                ("compute_uv", Attribute::Int(0)),
            ],
            is_complex,
        )?;
        let s = outs[0].unwrap();
        let empty = emit_empty_1d(ctx, dt, is_complex)?;
        return Ok(vec![empty, s, empty]);
    }
    let out_types = [
        if ctx.output_slot_is_live(0) {
            Some((dt, is_complex))
        } else {
            None
        },
        if ctx.output_slot_is_live(1) {
            // Singular values S are always real!
            Some((dt, false))
        } else {
            None
        },
        if ctx.output_slot_is_live(2) {
            Some((dt, is_complex))
        } else {
            None
        },
    ];
    let out_types = if out_types.iter().all(Option::is_none) {
        [
            Some((dt, is_complex)),
            Some((dt, false)),
            Some((dt, is_complex)),
        ]
    } else {
        out_types
    };
    let outs = emit_aten_linalg(
        ctx,
        "linalg_svd",
        vec![Some(a)],
        &out_types,
        vec![
            ("full_matrices", Attribute::Int(i64::from(full_matrices))),
            ("compute_uv", Attribute::Int(1)),
        ],
        is_complex,
    )?;
    let mut res = Vec::with_capacity(3);
    for (idx, slot) in outs.into_iter().enumerate() {
        if let Some(v) = slot {
            res.push(v);
        } else {
            // Slot 1 is S (always real); slots 0 & 2 are U & Vh (complex if `is_complex`).
            res.push(emit_empty_1d(ctx, dt, is_complex && idx != 1)?);
        }
    }
    Ok(res)
}

fn lower_svdvals(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("A", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let outs = emit_aten_linalg(
        ctx,
        "linalg_svd",
        vec![Some(a)],
        &[Some((dt, false))],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(0)),
        ],
        is_complex,
    )?;
    Ok(vec![outs[0].unwrap()])
}

fn lower_eigh(
    ctx: &mut LoweringCtx<'_, '_>,
    vals_only: bool,
    is_internal: bool,
) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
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
    let compute_v = if is_internal {
        ctx.bool_arg("compute_v", 2, Some(true))?
    } else {
        !vals_only
    };
    let want_vecs = !vals_only && compute_v && ctx.output_slot_is_live(1);
    let out_types = if want_vecs {
        // Eigenvalues are always real; eigenvectors are complex if `is_complex`.
        vec![Some((dt, false)), Some((dt, is_complex))]
    } else {
        vec![Some((dt, false)), None]
    };
    let outs = emit_aten_linalg(
        ctx,
        "linalg_eigh",
        vec![Some(a)],
        &out_types,
        vec![("uplo", Attribute::String(uplo.as_bytes().to_vec()))],
        is_complex,
    )?;
    if want_vecs {
        Ok(vec![outs[0].unwrap(), outs[1].unwrap()])
    } else if !vals_only && !compute_v && ctx.output_slot_is_live(1) {
        // `_linalg_eigh(..., compute_v=False)` returns an empty logical `[0]` tensor for eigenvectors.
        let empty = emit_empty_1d(ctx, dt, is_complex)?;
        Ok(vec![outs[0].unwrap(), empty])
    } else {
        Ok(vec![outs[0].unwrap()])
    }
}

// ── Derived ops built cleanly on pkg.torch.aten decompositions ──────────────

/// Overflow-safe `aten.linalg_slogdet` via `pkg.torch.aten::linalg_lu_factor_ex`:
/// - Real: `logabsdet = sum(log(|diag(U)|))`, `sign = prod(sign(diag(U))) * (-1)^(pivot swaps)`.
/// - Complex: `logabsdet = sum(log(|diag(U)|))` (real), `sign = exp(i * sum(arg(diag(U)))) * (-1)^(pivot swaps)`
///   (unit-magnitude complex `[..., 2]`, or `0+0j` with `logabsdet = -inf` when singular).
fn lower_slogdet(ctx: &mut LoweringCtx<'_, '_>, is_internal: bool) -> Result<Vec<ValueId>> {
    if is_internal && (ctx.output_slot_is_live(2) || ctx.output_slot_is_live(3)) {
        return Err(ctx.err(
            "aten._linalg_slogdet auxiliary outputs (slot 2 `LU` / slot 3 `pivots`) are not \
             supported because PyTorch's internal transpose layout differs from row-major LU; \
             use `torch.linalg.slogdet` (outputs 0..1) or `torch.linalg.lu_factor_ex` explicitly",
        ));
    }
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_slogdet requires known input rank >= 2"))?;

    // Bind `info` so singular matrices return (sign=0, logabsdet=-inf) instead of raising.
    let lu_outs = emit_aten_linalg(
        ctx,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((DataType::Int32, false)),
            Some((DataType::Int32, false)),
        ],
        vec![("pivot", Attribute::Int(1))],
        is_complex,
    )?;
    let lu = lu_outs[0].unwrap();
    let pivots = lu_outs[1].unwrap();
    copy_shape_from(ctx.builder, lu, a);

    let ax_last = ctx.builder.const_i64_vec(&[-1]);

    // Count pivot swaps: 1-based `pivots[i] != i + 1`.
    let n_1d = ctx
        .builder
        .shape(a, Some((log_rank - 1) as i64), Some(log_rank as i64));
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

    if is_complex {
        let (lu_re, lu_im) = crate::ops::complex::split_parts(ctx.builder, lu);
        copy_logical_shape_from(ctx.builder, lu_re, a);
        copy_logical_shape_from(ctx.builder, lu_im, a);
        let diag_re = crate::ops::residual::extract_diagonal_last2(ctx, lu_re, 0)?;
        let diag_im = crate::ops::residual::extract_diagonal_last2(ctx, lu_im, 0)?;
        let abs_diag = crate::ops::complex::emit_hypot(ctx.builder, diag_re, diag_im)?;
        let log_abs_diag = ctx.builder.log(abs_diag);
        let logabsdet = ctx
            .builder
            .reduce("ReduceSum", log_abs_diag, Some(ax_last), false, false);

        // Normalize each complex pivot `u_k = diag[k] / |diag[k]|`:
        // - singular (`|diag[k]| == 0`) -> `0 + 0j`
        // - infinite (`|diag[k]| == +inf`) -> `NaN + NaN*j`
        let zero = ctx.builder.const_scalar(0.0, dt)?;
        let one = ctx.builder.const_scalar(1.0, dt)?;
        let nan_v = ctx.builder.const_scalar(f64::NAN, dt)?;
        let is_zero = ctx.builder.equal(abs_diag, zero);
        let is_inf = ctx
            .builder
            .emit1("IsInf", vec![Some(abs_diag)], DataType::Bool, Vec::new());
        let safe_abs = ctx.builder.where_op(is_zero, one, abs_diag);
        let ur_raw = ctx.builder.div(diag_re, safe_abs);
        let ui_raw = ctx.builder.div(diag_im, safe_abs);
        let ur_nz = ctx.builder.where_op(is_inf, nan_v, ur_raw);
        let ui_nz = ctx.builder.where_op(is_inf, nan_v, ui_raw);
        let u_re = ctx.builder.where_op(is_zero, zero, ur_nz);
        let u_im = ctx.builder.where_op(is_zero, zero, ui_nz);

        // Multiply normalized complex pivots directly via `Loop(trips = N)` initialized to `1 + 0j`
        // (exact on real/orthogonal pivots like `-I_1024`, returns `1 + 0j` on `[0, 0]`, `0 + 0j`
        // on singular matrices, and `NaN + NaN*j` on infinite pivots).
        let (prod_re0, prod_im0) = if log_rank == 2 {
            (one, zero)
        } else {
            let batch_sh = ctx.builder.shape(a, Some(0), Some((log_rank - 2) as i64));
            (
                ctx.builder.constant_of_shape(batch_sh, 1.0, dt)?,
                ctx.builder.constant_of_shape(batch_sh, 0.0, dt)?,
            )
        };

        let mut body = Graph::new();
        body.name = ctx.builder.fresh_name("slogdet_cplx_prod_body");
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
            let pr_n = sub.fresh_name("prod_re");
            let prod_re = sub.graph.create_named_value(pr_n, dt, Vec::new());
            sub.graph.mark_value_shape_unknown(prod_re);
            sub.graph.add_input(prod_re);
            let pi_n = sub.fresh_name("prod_im");
            let prod_im = sub.graph.create_named_value(pi_n, dt, Vec::new());
            sub.graph.mark_value_shape_unknown(prod_im);
            sub.graph.add_input(prod_im);

            let cap_ur = sub.graph.create_named_value(
                ctx.builder
                    .graph
                    .value(u_re)
                    .name
                    .as_deref()
                    .unwrap()
                    .to_string(),
                dt,
                Vec::new(),
            );
            sub.graph.mark_value_shape_unknown(cap_ur);
            let cap_ui = sub.graph.create_named_value(
                ctx.builder
                    .graph
                    .value(u_im)
                    .name
                    .as_deref()
                    .unwrap()
                    .to_string(),
                dt,
                Vec::new(),
            );
            sub.graph.mark_value_shape_unknown(cap_ui);

            let ur = sub.gather(cap_ur, iter, -1);
            let ui = sub.gather(cap_ui, iter, -1);
            let pr_ur = sub.mul(prod_re, ur);
            let pi_ui = sub.mul(prod_im, ui);
            let next_re = sub.sub(pr_ur, pi_ui);
            let pr_ui = sub.mul(prod_re, ui);
            let pi_ur = sub.mul(prod_im, ur);
            let next_im = sub.add(pr_ui, pi_ur);

            let cond_out = sub.const_bool(true);
            sub.graph.add_output(cond_out);
            sub.graph.add_output(next_re);
            sub.graph.add_output(next_im);
            end_id = sub.next_id();
        }
        ctx.builder.advance_next_id(end_id);

        let init_cond = ctx.builder.const_bool(true);
        let prod_outs = ctx.builder.emit_with_subgraphs(
            "Loop",
            vec![Some(n_s), Some(init_cond), Some(prod_re0), Some(prod_im0)],
            &[dt, dt],
            Vec::new(),
            vec![("body", body)],
        );
        let sign_re = ctx.builder.mul(prod_outs[0], piv_sign);
        let sign_im = ctx.builder.mul(prod_outs[1], piv_sign);
        let sign = crate::ops::complex::pack_parts(ctx.builder, sign_re, sign_im);
        return Ok(vec![sign, logabsdet]);
    }

    // Diagonal of U has shape [..., N]
    let diag = crate::ops::residual::extract_diagonal_last2(ctx, lu, 0)?;
    let abs_diag = ctx.builder.abs(diag);
    let log_abs_diag = ctx.builder.log(abs_diag);
    let logabsdet = ctx
        .builder
        .reduce("ReduceSum", log_abs_diag, Some(ax_last), false, false);

    let diag_signs = ctx.builder.emit1("Sign", vec![Some(diag)], dt, Vec::new());
    let diag_sign_prod = ctx
        .builder
        .reduce("ReduceProd", diag_signs, Some(ax_last), false, false);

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

/// Compute default `rtol = max(M, N) * eps(dtype)` as a 1-D tensor `[1]`.
fn default_svd_rtol(ctx: &mut LoweringCtx<'_, '_>, a: ValueId, dt: DataType) -> Result<ValueId> {
    let log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("SVD cutoff requires known input rank >= 2"))?;
    let m_1d = ctx
        .builder
        .shape(a, Some((log_rank - 2) as i64), Some((log_rank - 1) as i64));
    let n_1d = ctx
        .builder
        .shape(a, Some((log_rank - 1) as i64), Some(log_rank as i64));
    let max_mn = ctx.builder.max2(m_1d, n_1d);
    let max_mn_f = ctx.builder.cast(max_mn, dt);
    let eps = ctx.builder.const_scalar(dtype_eps(dt), dt)?;
    Ok(ctx.builder.mul(max_mn_f, eps))
}

/// Compute modern PyTorch `atol`/`rtol` cutoff `max(atol, eff_rtol * max(S))`:
/// when `rtol` is omitted, `eff_rtol` defaults to `max(M, N) * eps` wherever `atol <= 0`
/// (including `atol = 0.0`) and `0.0` only where `atol > 0`.
fn svd_cutoff_modern(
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
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let atol_u = atol.map(|at| {
        let ac = ctx.builder.cast(at, dt);
        ctx.builder.unsqueeze(ac, &[-1])
    });
    let rtol_u = if let Some(r) = rtol {
        let rc = ctx.builder.cast(r, dt);
        ctx.builder.unsqueeze(rc, &[-1])
    } else {
        let def_r = default_svd_rtol(ctx, a, dt)?;
        if let Some(au) = atol_u {
            // Elementwise: zero out default rtol only where `atol > 0`.
            let at_pos = ctx.builder.greater(au, zero);
            ctx.builder.where_op(at_pos, zero, def_r)
        } else {
            def_r
        }
    };
    let rtol_term = ctx.builder.mul(rtol_u, s_max);
    if let Some(au) = atol_u {
        Ok(ctx.builder.max2(au, rtol_term))
    } else {
        Ok(rtol_term)
    }
}

fn lower_pinv(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let a_log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_pinv requires known input rank >= 2"))?;

    let is_legacy = matches!(
        target,
        "aten.linalg_pinv.default" | "aten.linalg_pinv.rcond_tensor"
    );
    let herm_pos = if is_legacy { 2 } else { 3 };
    let hermitian = ctx.bool_arg("hermitian", herm_pos, Some(false))?;

    let (atol, rtol) = match target {
        "aten.linalg_pinv.default" => {
            let rcond = ctx
                .opt_float_arg("rcond", 1)?
                .map(|r| ctx.builder.const_scalar(r, dt))
                .transpose()?;
            (None, rcond)
        }
        "aten.linalg_pinv.rcond_tensor" => (None, ctx.opt_tensor_arg("rcond", 1)?),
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

    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;

    if hermitian {
        // Symmetric/Hermitian: read lower triangle via `linalg_eigh`, threshold `|w|`, signed `1/w`.
        let outs = emit_aten_linalg(
            ctx,
            "linalg_eigh",
            vec![Some(a)],
            &[Some((dt, false)), Some((dt, is_complex))],
            vec![("uplo", Attribute::String(b"L".to_vec()))],
            is_complex,
        )?;
        let w = outs[0].unwrap();
        let v = outs[1].unwrap();
        let abs_w = ctx.builder.abs(w);
        let tol = svd_cutoff_modern(ctx, a, abs_w, dt, atol, rtol)?;
        let keep = ctx.builder.greater(abs_w, tol);
        let safe_w = ctx.builder.where_op(keep, w, one);
        let inv_w_raw = ctx.builder.reciprocal(safe_w);
        let inv_w = ctx.builder.where_op(keep, inv_w_raw, zero);
        let vh = adjoint_last2_with_rank(ctx, v, a_log_rank, is_complex)?;
        let inv_w_row = if is_complex {
            ctx.builder.unsqueeze(inv_w, &[-3, -1])
        } else {
            ctx.builder.unsqueeze(inv_w, &[-2])
        };
        let v_scaled = ctx.builder.mul(v, inv_w_row);
        if is_complex {
            ctx.builder.mark_complex(v_scaled);
        }
        return Ok(vec![matmul_maybe_complex(
            ctx.builder,
            v_scaled,
            vh,
            is_complex,
        )]);
    }

    let outs = emit_aten_linalg(
        ctx,
        "linalg_svd",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((dt, false)),
            Some((dt, is_complex)),
        ],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(1)),
        ],
        is_complex,
    )?;
    let u = outs[0].unwrap();
    let s = outs[1].unwrap();
    let vh = outs[2].unwrap();

    let tol = svd_cutoff_modern(ctx, a, s, dt, atol, rtol)?;
    let keep = ctx.builder.greater(s, tol);
    let safe_s = ctx.builder.where_op(keep, s, one);
    let inv_s_raw = ctx.builder.reciprocal(safe_s);
    let inv_s = ctx.builder.where_op(keep, inv_s_raw, zero);

    // pinv(A) = V * inv_s @ U^H  where V = (Vh)^H
    let v = adjoint_last2_with_rank(ctx, vh, a_log_rank, is_complex)?;
    let uh = adjoint_last2_with_rank(ctx, u, a_log_rank, is_complex)?;
    let inv_s_row = if is_complex {
        ctx.builder.unsqueeze(inv_s, &[-3, -1])
    } else {
        ctx.builder.unsqueeze(inv_s, &[-2])
    };
    let v_scaled = ctx.builder.mul(v, inv_s_row);
    if is_complex {
        ctx.builder.mark_complex(v_scaled);
    }
    Ok(vec![matmul_maybe_complex(
        ctx.builder,
        v_scaled,
        uh,
        is_complex,
    )])
}

fn lower_matrix_rank(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;

    let is_legacy = matches!(
        target,
        "aten.linalg_matrix_rank.default" | "aten.linalg_matrix_rank.tol_tensor"
    );
    let herm_pos = if is_legacy { 2 } else { 3 };
    let hermitian = ctx.bool_arg("hermitian", herm_pos, Some(false))?;

    let s = if hermitian {
        let w = emit_aten_linalg(
            ctx,
            "linalg_eigh",
            vec![Some(a)],
            &[Some((dt, false)), None],
            vec![("uplo", Attribute::String(b"L".to_vec()))],
            is_complex,
        )?[0]
            .unwrap();
        ctx.builder.abs(w)
    } else {
        emit_aten_linalg(
            ctx,
            "linalg_svd",
            vec![Some(a)],
            &[Some((dt, false))],
            vec![
                ("full_matrices", Attribute::Int(0)),
                ("compute_uv", Attribute::Int(0)),
            ],
            is_complex,
        )?[0]
            .unwrap()
    };

    let tol = match target {
        "aten.linalg_matrix_rank.default" => {
            if let Some(t) = ctx.opt_float_arg("tol", 1)? {
                // Legacy `tol=0.0` explicitly preserves zero tolerance.
                ctx.builder.const_scalar(t, dt)?
            } else {
                svd_cutoff_modern(ctx, a, s, dt, None, None)?
            }
        }
        "aten.linalg_matrix_rank.tol_tensor" => {
            if let Some(t) = ctx.opt_tensor_arg("tol", 1)? {
                let tc = ctx.builder.cast(t, dt);
                ctx.builder.unsqueeze(tc, &[-1])
            } else {
                svd_cutoff_modern(ctx, a, s, dt, None, None)?
            }
        }
        "aten.linalg_matrix_rank.atol_rtol_tensor" => {
            let atol = ctx.opt_tensor_arg("atol", 1)?;
            let rtol = ctx.opt_tensor_arg("rtol", 2)?;
            svd_cutoff_modern(ctx, a, s, dt, atol, rtol)?
        }
        "aten.linalg_matrix_rank.atol_rtol_float" => {
            let atol = ctx
                .opt_float_arg("atol", 1)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?;
            let rtol = ctx
                .opt_float_arg("rtol", 2)?
                .map(|v| ctx.builder.const_scalar(v, dt))
                .transpose()?;
            svd_cutoff_modern(ctx, a, s, dt, atol, rtol)?
        }
        _ => svd_cutoff_modern(ctx, a, s, dt, None, None)?,
    };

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

/// Unchecked inverse `(inv_a, is_singular)` via `linalg_lu_factor_ex` + `linalg_lu_solve` so
/// singular matrices yield `is_singular = true` without throwing.
fn unchecked_inv_with_singular_mask(
    ctx: &mut LoweringCtx<'_, '_>,
    a: ValueId,
    dt: DataType,
    is_complex: bool,
) -> Result<(ValueId, ValueId)> {
    let lu_outs = emit_aten_linalg(
        ctx,
        "linalg_lu_factor_ex",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((DataType::Int32, false)),
            Some((DataType::Int32, false)),
        ],
        vec![("pivot", Attribute::Int(1))],
        is_complex,
    )?;
    let lu = lu_outs[0].unwrap();
    let piv = lu_outs[1].unwrap();
    let info = lu_outs[2].unwrap();
    let eye = emit_eye_for_square(ctx, a, dt, is_complex)?;
    let inv_a = emit_aten_linalg(
        ctx,
        "linalg_lu_solve",
        vec![Some(lu), Some(piv), Some(eye)],
        &[Some((dt, is_complex))],
        vec![("left", Attribute::Int(1)), ("adjoint", Attribute::Int(0))],
        is_complex,
    )?[0]
        .unwrap();
    copy_shape_from(ctx.builder, inv_a, a);
    let zero_i32 = ctx.builder.const_int_scalar(0, DataType::Int32)?;
    let is_ok = ctx.builder.equal(info, zero_i32);
    let is_sing = ctx.builder.not(is_ok);
    Ok((inv_a, is_sing))
}

fn lower_cond(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_raw = ctx.tensor_arg("self", 0)?;
    let (a, dt, is_complex) = ensure_linalg_operand(ctx, a_raw)?;
    let log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_cond requires known input rank >= 2"))?;
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    let pos_inf = ctx.builder.const_scalar(f64::INFINITY, dt)?;
    let zero = ctx.builder.const_scalar(0.0, dt)?;

    // PyTorch returns real zeros of `A`'s batch shape when either logical matrix extent is 0
    // across all `cond` orders (while nonempty all-zero matrices still return `NaN` for `±2`/`"nuc"`).
    let batch_zeros = if log_rank == 2 {
        zero
    } else {
        let batch_sh = ctx.builder.shape(a, Some(0), Some((log_rank - 2) as i64));
        ctx.builder.constant_of_shape(batch_sh, 0.0, dt)?
    };
    let static_empty = ctx.builder.known_shape(a).is_some_and(|sh| {
        sh[log_rank - 2].as_static() == Some(0) || sh[log_rank - 1].as_static() == Some(0)
    });
    if static_empty {
        return Ok(vec![batch_zeros]);
    }
    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let m_1d = ctx
        .builder
        .shape(a, Some((log_rank - 2) as i64), Some((log_rank - 1) as i64));
    let n_1d = ctx
        .builder
        .shape(a, Some((log_rank - 1) as i64), Some(log_rank as i64));
    let m_s = ctx.builder.squeeze(m_1d, Some(ax0));
    let n_s = ctx.builder.squeeze(n_1d, Some(ax0));
    let zero_i64 = ctx.builder.const_i64(0);
    let m_is_0 = ctx.builder.equal(m_s, zero_i64);
    let n_is_0 = ctx.builder.equal(n_s, zero_i64);
    let is_empty_mat = ctx.builder.or(m_is_0, n_is_0);

    if let Ok(Some(p_str)) = ctx.opt_str_arg("p", 1) {
        if p_str == "fro" {
            let (inv_a, is_sing) = unchecked_inv_with_singular_mask(ctx, a, dt, is_complex)?;
            let d0 = (log_rank - 2) as i64;
            let d1 = (log_rank - 1) as i64;
            let na = emit_scaled_frobenius_norm(ctx, a, is_complex, &[d0, d1], false)?;
            let ni = emit_scaled_frobenius_norm(ctx, inv_a, is_complex, &[d0, d1], false)?;
            let prod = ctx.builder.mul(na, ni);
            let res = ctx.builder.where_op(is_sing, pos_inf, prod);
            return Ok(vec![ctx.builder.where_op(is_empty_mat, batch_zeros, res)]);
        }
        if p_str == "nuc" {
            let s = emit_aten_linalg(
                ctx,
                "linalg_svd",
                vec![Some(a)],
                &[Some((dt, false))],
                vec![
                    ("full_matrices", Attribute::Int(0)),
                    ("compute_uv", Attribute::Int(0)),
                ],
                is_complex,
            )?[0]
                .unwrap();
            let one = ctx.builder.const_scalar(1.0, dt)?;
            let nan_v = ctx.builder.const_scalar(f64::NAN, dt)?;
            let s_max = ctx
                .builder
                .reduce("ReduceMax", s, Some(ax_last), false, false);
            let s_min = ctx
                .builder
                .reduce("ReduceMin", s, Some(ax_last), false, false);
            let is_zero_mat = ctx.builder.equal(s_max, zero);
            let is_sing = ctx.builder.equal(s_min, zero);
            let s_is_0 = ctx.builder.equal(s, zero);
            let safe_s = ctx.builder.where_op(s_is_0, one, s);
            let inv_s = ctx.builder.reciprocal(safe_s);
            let sum_s = ctx
                .builder
                .reduce("ReduceSum", s, Some(ax_last), false, false);
            let sum_inv_s = ctx
                .builder
                .reduce("ReduceSum", inv_s, Some(ax_last), false, false);
            let prod = ctx.builder.mul(sum_s, sum_inv_s);
            let sing_or_prod = ctx.builder.where_op(is_sing, pos_inf, prod);
            let res = ctx.builder.where_op(is_zero_mat, nan_v, sing_or_prod);
            return Ok(vec![ctx.builder.where_op(is_empty_mat, batch_zeros, res)]);
        }
        return Err(ctx.err(format!(
            "aten.linalg_cond unsupported string p={p_str:?}; expected \"fro\" or \"nuc\""
        )));
    }

    let p = ctx.opt_float_arg("p", 1)?.unwrap_or(2.0);
    if (p - 2.0).abs() == 0.0 || (p + 2.0).abs() == 0.0 {
        let s = emit_aten_linalg(
            ctx,
            "linalg_svd",
            vec![Some(a)],
            &[Some((dt, false))],
            vec![
                ("full_matrices", Attribute::Int(0)),
                ("compute_uv", Attribute::Int(0)),
            ],
            is_complex,
        )?[0]
            .unwrap();
        let s_max = ctx
            .builder
            .reduce("ReduceMax", s, Some(ax_last), false, false);
        let s_min = ctx
            .builder
            .reduce("ReduceMin", s, Some(ax_last), false, false);
        let res = if p > 0.0 {
            ctx.builder.div(s_max, s_min)
        } else {
            ctx.builder.div(s_min, s_max)
        };
        return Ok(vec![ctx.builder.where_op(is_empty_mat, batch_zeros, res)]);
    }

    // Matrix-norm product `||A||_p * ||A^{-1}||_p` for p in {1, -1, inf, -inf}, returning `+inf`
    // for singular matrices via unchecked LU + `info` (and `0.0` for empty `0x0` matrices).
    let (inv_a, is_sing) = unchecked_inv_with_singular_mask(ctx, a, dt, is_complex)?;
    let norm_of = |ctx: &mut LoweringCtx<'_, '_>, m: ValueId| -> Result<ValueId> {
        let m_real = if is_complex {
            crate::ops::complex::emit_complex_abs(ctx.builder, m)?
        } else {
            m
        };
        let d0 = (log_rank - 2) as i64;
        let d1 = (log_rank - 1) as i64;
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
        let sums = ctx
            .builder
            .reduce("ReduceL1", m_real, Some(a_sum), true, false);
        let a_red = ctx.builder.const_i64_vec(&[red_ax]);
        let reduced = ctx.builder.reduce(red_op, sums, Some(a_red), true, false);
        let both = ctx.builder.const_i64_vec(&[d0, d1]);
        Ok(ctx.builder.squeeze(reduced, Some(both)))
    };
    let na = norm_of(ctx, a)?;
    let ni = norm_of(ctx, inv_a)?;
    let prod = ctx.builder.mul(na, ni);
    let res = ctx.builder.where_op(is_sing, pos_inf, prod);
    Ok(vec![ctx.builder.where_op(is_empty_mat, batch_zeros, res)])
}

/// Lower `aten.linalg_lstsq(A, B, rcond=None, driver=None) -> (solution, residuals, rank, singular_values)`
/// matching PyTorch 2.15 CPU driver semantics for both real and complex matrices:
/// - `driver = None | "gelsy"`: minimum-norm solution + rank, empty `[0]` residuals & singular_values.
/// - `driver = "gelsd" | "gelss"`: minimum-norm solution + rank + real singular_values `S`, and real
///   residuals only when `M > N` and full column rank (`rank == N`, shape `[..., K]` or `[..., 1]`
///   for 1-D `B`), else empty `[0]`.
/// - `driver = "gels"` (or unknown): rejected with an actionable error.
fn lower_lstsq(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let a_arg = ctx.scalar_or_tensor_arg("self", 0)?;
    let b_arg = ctx.scalar_or_tensor_arg("b", 1)?;
    let (a, b, dt, is_complex) = ensure_linalg_pair(ctx, &a_arg, &b_arg)?;
    let driver = ctx.opt_str_arg("driver", 3)?;
    let is_svd_driver = match driver {
        None | Some("gelsy") => false,
        Some("gelsd") | Some("gelss") => true,
        Some("gels") => {
            return Err(ctx.err(
                "aten.linalg_lstsq driver=\"gels\" (full-rank QR that errors on rank-deficient \
                 inputs) is not supported; pass driver=\"gelsd\", \"gelss\", or \"gelsy\" (default)",
            ));
        }
        Some(other) => {
            return Err(ctx.err(format!(
                "aten.linalg_lstsq unrecognized driver={other:?}; expected None, \"gelsy\", \"gelsd\", or \"gelss\""
            )));
        }
    };
    // LAPACK SVD drivers (`gelsd`/`gelss`) treat any negative `rcond` as machine-precision default
    // `eps * max(M, N)` (matching PyTorch 2.15).
    let rcond = match ctx.opt_float_arg("rcond", 2)? {
        Some(v) if is_svd_driver && v < 0.0 => None,
        Some(v) => Some(ctx.builder.const_scalar(v, dt)?),
        None => None,
    };

    let a_log_rank = ctx
        .builder
        .logical_rank(a)
        .ok_or_else(|| ctx.err("aten.linalg_lstsq requires known input ranks"))?;
    let b_is_vec = is_solve_vector_rhs(ctx, a, b)?;
    let b_mat = if b_is_vec {
        let ax = if is_complex { -2 } else { -1 };
        let u = ctx.builder.unsqueeze(b, &[ax]);
        if is_complex {
            ctx.builder.mark_complex(u);
        }
        u
    } else {
        b
    };

    let outs = emit_aten_linalg(
        ctx,
        "linalg_svd",
        vec![Some(a)],
        &[
            Some((dt, is_complex)),
            Some((dt, false)),
            Some((dt, is_complex)),
        ],
        vec![
            ("full_matrices", Attribute::Int(0)),
            ("compute_uv", Attribute::Int(1)),
        ],
        is_complex,
    )?;
    let u = outs[0].unwrap();
    let s = outs[1].unwrap();
    let vh = outs[2].unwrap();

    let tol = svd_cutoff_modern(ctx, a, s, dt, None, rcond)?;
    let zero = ctx.builder.const_scalar(0.0, dt)?;
    let one = ctx.builder.const_scalar(1.0, dt)?;
    let keep = ctx.builder.greater(s, tol);
    let safe_s = ctx.builder.where_op(keep, s, one);
    let inv_s_raw = ctx.builder.reciprocal(safe_s);
    let inv_s = ctx.builder.where_op(keep, inv_s_raw, zero);

    let uh = adjoint_last2_with_rank(ctx, u, a_log_rank, is_complex)?;
    let v = adjoint_last2_with_rank(ctx, vh, a_log_rank, is_complex)?;
    let uh_b = matmul_maybe_complex(ctx.builder, uh, b_mat, is_complex);
    let inv_s_col = if is_complex {
        ctx.builder.unsqueeze(inv_s, &[-2, -1])
    } else {
        ctx.builder.unsqueeze(inv_s, &[-1])
    };
    let scaled = ctx.builder.mul(inv_s_col, uh_b);
    if is_complex {
        ctx.builder.mark_complex(scaled);
    }
    let sol_mat = matmul_maybe_complex(ctx.builder, v, scaled, is_complex);
    let solution = if b_is_vec {
        let ax = ctx
            .builder
            .const_i64_vec(&[if is_complex { -2 } else { -1 }]);
        let sq = ctx.builder.squeeze(sol_mat, Some(ax));
        if is_complex {
            ctx.builder.mark_complex(sq);
        }
        sq
    } else {
        sol_mat
    };

    let keep_i64 = ctx.builder.cast(keep, DataType::Int64);
    let ax_last = ctx.builder.const_i64_vec(&[-1]);
    let rank_val = ctx
        .builder
        .reduce("ReduceSum", keep_i64, Some(ax_last), false, false);

    // Residuals (always real):
    // - `driver = None | "gelsy"`: always empty `[0]`.
    // - `driver = "gelsd" | "gelss"`: `sum(|A @ X - B|^2, axis=-2)` (shape `[..., K]` or `[..., 1]`
    //   for 1-D `B`) iff `M > N` and every batch matrix has full column rank `rank == N`, else `[0]`.
    let residuals = if !is_svd_driver || !ctx.output_slot_is_live(1) {
        emit_empty_1d(ctx, dt, false)?
    } else {
        let static_mn = ctx.builder.known_shape(a).and_then(|sh| {
            Some((
                sh[a_log_rank - 2].as_static()?,
                sh[a_log_rank - 1].as_static()?,
            ))
        });
        if matches!(static_mn, Some((m, n)) if m <= n) {
            emit_empty_1d(ctx, dt, false)?
        } else {
            let ax0 = ctx.builder.const_i64_vec(&[0]);
            let m_1d = ctx.builder.shape(
                a,
                Some((a_log_rank - 2) as i64),
                Some((a_log_rank - 1) as i64),
            );
            let m_s = ctx.builder.squeeze(m_1d, Some(ax0));
            let n_1d = ctx
                .builder
                .shape(a, Some((a_log_rank - 1) as i64), Some(a_log_rank as i64));
            let n_s = ctx.builder.squeeze(n_1d, Some(ax0));
            let m_gt_n = ctx.builder.greater(m_s, n_s);
            // Count batch entries with `rank != N` so empty batches (0 entries) cleanly evaluate
            // `bad_count == 0` -> `full_rank == true` and preserve `[0, K]` residuals shape.
            let eq_n = ctx.builder.equal(rank_val, n_s);
            let not_full = ctx.builder.not(eq_n);
            let not_full_i64 = ctx.builder.cast(not_full, DataType::Int64);
            let bad_count = ctx
                .builder
                .reduce("ReduceSum", not_full_i64, None, false, false);
            let zero_i64 = ctx.builder.const_i64(0);
            let full_rank = ctx.builder.equal(bad_count, zero_i64);
            let want_res = ctx.builder.and(m_gt_n, full_rank);

            let ax = matmul_maybe_complex(ctx.builder, a, sol_mat, is_complex);
            let diff = ctx.builder.sub(ax, b_mat);
            let sq = ctx.builder.mul(diff, diff);
            let red_axes = if is_complex {
                ctx.builder.const_i64_vec(&[-3, -1])
            } else {
                ctx.builder.const_i64_vec(&[-2])
            };
            let r_mat = ctx
                .builder
                .reduce("ReduceSum", sq, Some(red_axes), false, false);
            let empty_res = emit_empty_1d(ctx, dt, false)?;

            let mut then_g = Graph::new();
            then_g.name = ctx.builder.fresh_name("lstsq_res_then");
            then_g.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
            then_g.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);
            let mut else_g = Graph::new();
            else_g.name = ctx.builder.fresh_name("lstsq_res_else");
            else_g.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
            else_g.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);

            let vis = ctx.builder.visible_value_names();
            let mut nid = ctx.builder.next_id();
            {
                let mut sub = IrBuilder::new_child(&mut then_g, nid, vis.clone());
                let cap = sub.graph.create_named_value(
                    ctx.builder
                        .graph
                        .value(r_mat)
                        .name
                        .as_deref()
                        .unwrap()
                        .to_string(),
                    dt,
                    Vec::new(),
                );
                sub.graph.mark_value_shape_unknown(cap);
                let out = sub.identity(cap);
                sub.graph.add_output(out);
                nid = sub.next_id();
            }
            {
                let mut sub = IrBuilder::new_child(&mut else_g, nid, vis);
                let cap = sub.graph.create_named_value(
                    ctx.builder
                        .graph
                        .value(empty_res)
                        .name
                        .as_deref()
                        .unwrap()
                        .to_string(),
                    dt,
                    Vec::new(),
                );
                sub.graph.mark_value_shape_unknown(cap);
                let out = sub.identity(cap);
                sub.graph.add_output(out);
                nid = sub.next_id();
            }
            ctx.builder.advance_next_id(nid);

            ctx.builder.emit_with_subgraphs(
                "If",
                vec![Some(want_res)],
                &[dt],
                Vec::new(),
                vec![("then_branch", then_g), ("else_branch", else_g)],
            )[0]
        }
    };

    let rank_out = if ctx.output_slot_is_live(2) {
        rank_val
    } else {
        ctx.builder.const_i64(0)
    };
    let sv_out = if is_svd_driver {
        s
    } else {
        emit_empty_1d(ctx, dt, false)?
    };

    Ok(vec![solution, residuals, rank_out, sv_out])
}
