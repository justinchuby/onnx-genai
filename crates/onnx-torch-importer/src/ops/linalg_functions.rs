//! Portable standard-ONNX opset-29 model-local [`ModelFunction`] fallbacks for
//! `pkg.torch.aten` opset-1 linear-algebra operators.
//!
//! When `onnx-torch-importer` emits a `pkg.torch.aten::*` node, it attaches a self-contained
//! standard-ONNX (`ai.onnx` opset 29) `FunctionProto` to `graph.model_functions`. Runtimes with
//! native `pkg.torch.aten` kernels (such as `onnx-runtime-ep-cpu`) claim and execute the fast
//! BLAS-3 operator directly without inlining, while generic ONNX runtimes can inline the attached
//! model-local function and obtain numerically equivalent results using only standard ONNX ops.

use onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN;
use onnx_runtime_ir::onnx::{AttributeProto, FunctionProto, OperatorSetIdProto, attribute_proto};
use onnx_runtime_ir::{Attribute, DataType, Graph, ModelFunction, ModelFunctionKey, ValueId};

use crate::DEFAULT_IMPORT_OPSET_VERSION;
use crate::builder::IrBuilder;

/// Ensure the portable standard-ONNX opset-29 model-local `FunctionProto` for `op_type` (if
/// available) is attached to `graph.model_functions`.
pub(crate) fn ensure_attached(graph: &mut Graph, op_type: &str) {
    let key = ModelFunctionKey::new(TORCH_ATEN_DOMAIN, op_type, "");
    if graph.model_functions.contains_key(&key) {
        return;
    }
    let Some(func) = build_function(op_type) else {
        return;
    };
    graph.model_functions.insert(key, func);
}

fn build_function(op_type: &str) -> Option<ModelFunction> {
    match op_type {
        "linalg_inv" => Some(build_linalg_inv()),
        "linalg_solve_triangular" => Some(build_linalg_solve_triangular()),
        "linalg_cholesky_ex" => Some(build_linalg_cholesky_ex()),
        "linalg_lu_factor_ex" => Some(build_linalg_lu_factor_ex()),
        "linalg_lu_solve" => Some(build_linalg_lu_solve()),
        _ => None,
    }
}

fn int_attr_default(name: &str, default: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: attribute_proto::AttributeType::Int as i32,
        i: Some(default),
        ..Default::default()
    }
}

fn new_fn_body() -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);
    g
}

fn new_sub_graph(name: String) -> Graph {
    let mut g = Graph::new();
    g.name = name;
    g.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);
    g
}

fn wrap_model_function(
    name: &str,
    inputs: &[&str],
    outputs: &[&str],
    default_attrs: Vec<AttributeProto>,
    mut body: Graph,
) -> ModelFunction {
    mark_polymorphic_floats_untyped(&mut body);
    let declaration = FunctionProto {
        name: name.to_string(),
        domain: TORCH_ATEN_DOMAIN.to_string(),
        overload: String::new(),
        input: inputs.iter().map(|s| (*s).to_string()).collect(),
        output: outputs.iter().map(|s| (*s).to_string()).collect(),
        attribute_proto: default_attrs,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: DEFAULT_IMPORT_OPSET_VERSION as i64,
        }],
        doc_string: format!(
            "Portable standard-ONNX opset-29 fallback for {TORCH_ATEN_DOMAIN}::{name}."
        ),
        ..Default::default()
    };
    ModelFunction { declaration, body }
}

/// Emit `Constant(value_int = @formal_attr)` returning an `Int64` scalar tensor inside a function body.
fn emit_ref_int_attr(b: &mut IrBuilder<'_>, formal_name: &str) -> ValueId {
    b.emit1(
        "Constant",
        Vec::new(),
        DataType::Int64,
        vec![(
            "value_int",
            Attribute::Ref {
                name: formal_name.to_string(),
                kind: attribute_proto::AttributeType::Int,
            },
        )],
    )
}

/// Emit `CastLike(val, like)` so portable function bodies stay polymorphic across all float dtypes.
fn cast_like(b: &mut IrBuilder<'_>, val: ValueId, like: ValueId) -> ValueId {
    b.emit1(
        "CastLike",
        vec![Some(val), Some(like)],
        DataType::Float32,
        Vec::new(),
    )
}

/// Emit `ConstantOfShape(shape, 0.0)` cast to match `like`'s dtype.
fn zeros_like_shape(b: &mut IrBuilder<'_>, shape: ValueId, like: ValueId) -> ValueId {
    let z = b.constant_of_shape(shape, 0.0, DataType::Float32).unwrap();
    cast_like(b, z, like)
}

/// Emit a polymorphic scalar float constant cast to match `like`'s dtype.
fn scalar_like(b: &mut IrBuilder<'_>, val: f32, like: ValueId) -> ValueId {
    let c = b.const_f32(val);
    cast_like(b, c, like)
}

/// Add a typed-unknown formal input to a function body graph.
fn add_fn_input(b: &mut IrBuilder<'_>, name: &str, hint_dtype: DataType) -> ValueId {
    let id = b.graph.create_named_value(name, hint_dtype, Vec::new());
    b.graph.mark_value_shape_unknown(id);
    b.graph.mark_value_type_unknown(id);
    b.graph.add_input(id);
    id
}

/// Add a typed-unknown formal carry input to a `Loop` body subgraph.
/// Polymorphic floating carries (`DataType::Float32` placeholder) are explicitly marked
/// type-unknown so `onnx.checker` accepts `Float16`, `BFloat16`, `Float32`, and `Float64`.
fn add_carry_input(sub: &mut IrBuilder<'_>, prefix: &str, hint_dtype: DataType) -> ValueId {
    let name = sub.fresh_name(prefix);
    let id = sub.graph.create_named_value(name, hint_dtype, Vec::new());
    sub.graph.mark_value_shape_unknown(id);
    if hint_dtype.is_float() {
        sub.graph.mark_value_type_unknown(id);
    }
    sub.graph.add_input(id);
    id
}

/// Recursively mark all polymorphic floating values (every `Float32` value not produced by a
/// literal `Constant` node) as type- and shape-unknown so exported `FunctionProto`s pass
/// `onnx.checker.check_model(..., full_check=True)` for any floating input dtype (`Float16`,
/// `BFloat16`, `Float32`, `Float64`).
fn mark_polymorphic_floats_untyped(graph: &mut Graph) {
    let const_outputs: std::collections::HashSet<ValueId> = graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "Constant")
        .flat_map(|(_, n)| n.outputs().iter().copied().flatten())
        .collect();
    let float_ids: Vec<ValueId> = graph
        .values()
        .iter()
        .filter(|(vid, val)| val.dtype().is_float() && !const_outputs.contains(vid))
        .map(|(vid, _)| vid)
        .collect();
    for vid in float_ids {
        graph.mark_value_type_unknown(vid);
        graph.mark_value_shape_unknown(vid);
    }
    for sub in graph.subgraph_values_mut() {
        mark_polymorphic_floats_untyped(sub);
    }
}

/// Compute explicit flattened batch count `[prod(batch_dims)]` of a matrix tensor `[...batch, M, N]`
/// via `Flatten(axis=-2)` + `Shape(0, 1)`. Returns `[1]` for rank-2 inputs and `[0]` if any batch
/// dim is 0, without `-1`, while preserving static `ShapeData` for shape inference.
fn batch_numel_of_mat_1d(b: &mut IrBuilder<'_>, mat: ValueId) -> ValueId {
    let flat2 = b.emit1(
        "Flatten",
        vec![Some(mat)],
        b.dtype(mat),
        vec![("axis", Attribute::Int(-2))],
    );
    b.shape(flat2, Some(0), Some(1))
}

/// Flatten `[..., M, N]` -> `[B, M, N]` using explicit batch product and `allowzero=1` (handling
/// empty matrices like `[0, 0]` and `[2, 0, 0]` safely without `-1`).
fn flatten_to_3d(
    b: &mut IrBuilder<'_>,
    x: ValueId,
) -> (ValueId, ValueId, ValueId, ValueId, ValueId) {
    let orig_sh = b.shape(x, None, None);
    let batch_sh = b.shape(x, Some(0), Some(-2));
    let m_1d = b.shape(x, Some(-2), Some(-1));
    let n_1d = b.shape(x, Some(-1), None);
    let b_1d = batch_numel_of_mat_1d(b, x);
    let flat_sh = b.concat(&[b_1d, m_1d, n_1d], 0);
    let flat = b.reshape(x, flat_sh, true);
    (flat, orig_sh, batch_sh, m_1d, n_1d)
}

/// Swap row `k` (scalar `Int64`) and per-batch row `p` (`[B]`, `Int64`) in `mat` (`[B, M, W]`),
/// returning `(swapped_mat, old_row_p[B, 1, W], is_k[1, M, 1])`.
fn emit_batched_row_swap(
    sub: &mut IrBuilder<'_>,
    mat: ValueId,
    rows: ValueId,
    k: ValueId,
    p: ValueId,
) -> (ValueId, ValueId, ValueId) {
    let zero_f = scalar_like(sub, 0.0, mat);
    let eq_k = sub.equal(rows, k);
    let is_k = sub.unsqueeze(eq_k, &[0, 2]); // [1, M, 1]
    let rows_2d = sub.unsqueeze(rows, &[0]); // [1, M]
    let p_2d = sub.unsqueeze(p, &[1]); // [B, 1]
    let eq_p = sub.equal(rows_2d, p_2d);
    let is_p = sub.unsqueeze(eq_p, &[2]); // [B, M, 1]

    let k_1d = sub.unsqueeze(k, &[0]);
    let row_k = sub.gather(mat, k_1d, 1); // [B, 1, W]
    let masked_p = sub.where_op(is_p, mat, zero_f);
    let ax1 = sub.const_i64_vec(&[1]);
    let row_p = sub.reduce("ReduceSum", masked_p, Some(ax1), true, false); // [B, 1, W]

    let put_k_at_p = sub.where_op(is_p, row_k, mat);
    let swapped = sub.where_op(is_k, row_p, put_k_at_p);
    (swapped, row_p, is_k)
}

// ── 1. pkg.torch.aten::linalg_inv(A) -> X ───────────────────────────────────

/// Portable Gauss-Jordan matrix inversion with partial pivoting (`Loop(N)` over `[A | I]`).
fn build_linalg_inv() -> ModelFunction {
    let mut body = new_fn_body();
    {
        let mut b = IrBuilder::new(&mut body);
        let a = add_fn_input(&mut b, "A", DataType::Float32);
        let (a3, orig_sh, _, n_1d, _) = flatten_to_3d(&mut b, a);
        let b_1d = b.shape(a3, Some(0), Some(1));
        let ax0 = b.const_i64_vec(&[0]);
        let n_s = b.squeeze(n_1d, Some(ax0));

        // Build augmented matrix M0 = [A3 | I_N] of shape [B, N, 2*N].
        let nn = b.concat(&[n_1d, n_1d], 0);
        let z_nn = zeros_like_shape(&mut b, nn, a3);
        let eye_2d = b.emit1("EyeLike", vec![Some(z_nn)], DataType::Float32, Vec::new());
        let bnn = b.concat(&[b_1d, n_1d, n_1d], 0);
        let eye_3d = b.expand(eye_2d, bnn);
        let aug0 = b.concat(&[a3, eye_3d], 2);

        let zero_s = b.const_i64(0);
        let one_s = b.const_i64(1);
        let rows = b.range(zero_s, n_s, one_s); // [N]

        let mut loop_body = new_sub_graph(b.fresh_name("linalg_inv_loop"));
        let visible = b.visible_value_names();
        let start_id = b.next_id();
        let end_id;
        {
            let mut sub = IrBuilder::new_child(&mut loop_body, start_id, visible);
            let k_n = sub.fresh_name("k");
            let k = sub
                .graph
                .create_named_value(k_n, DataType::Int64, Vec::new());
            sub.graph.add_input(k);
            let c_n = sub.fresh_name("cond");
            let c_in = sub
                .graph
                .create_named_value(c_n, DataType::Bool, Vec::new());
            sub.graph.add_input(c_in);
            let mat = add_carry_input(&mut sub, "aug", DataType::Float32);
            let cap_rows = add_carry_input(&mut sub, "rows", DataType::Int64);

            // Partial pivot in rows >= k.
            let col_k = sub.gather(mat, k, 2); // [B, N]
            let abs_col = sub.abs(col_k);
            let neg_one = scalar_like(&mut sub, -1.0, mat);
            let ge_k = sub.greater_or_equal(cap_rows, k);
            let cand = sub.where_op(ge_k, abs_col, neg_one);
            let p = sub.emit1(
                "ArgMax",
                vec![Some(cand)],
                DataType::Int64,
                vec![("axis", Attribute::Int(1)), ("keepdims", Attribute::Int(0))],
            );

            let (swapped, row_p, is_k) = emit_batched_row_swap(&mut sub, mat, cap_rows, k, p);
            let k_1d = sub.unsqueeze(k, &[0]);
            let piv = sub.gather(row_p, k_1d, 2); // [B, 1, 1]
            let row_k_norm = sub.div(row_p, piv); // [B, 1, 2N]

            let col_k_sw = sub.gather(swapped, k_1d, 2); // [B, N, 1]
            let outer = sub.matmul(col_k_sw, row_k_norm); // [B, N, 2N]
            let elim = sub.sub(swapped, outer);
            let next_mat = sub.where_op(is_k, row_k_norm, elim);

            let cond_out = sub.const_bool(true);
            sub.graph.add_output(cond_out);
            sub.graph.add_output(next_mat);
            sub.graph.add_output(cap_rows);
            end_id = sub.next_id();
        }
        b.advance_next_id(end_id);

        let init_cond = b.const_bool(true);
        let aug_final = b.emit_with_subgraphs(
            "Loop",
            vec![Some(n_s), Some(init_cond), Some(aug0), Some(rows)],
            &[DataType::Float32, DataType::Int64],
            Vec::new(),
            vec![("body", loop_body)],
        )[0];

        let two_1d = b.const_i64_vec(&[2]);
        let two_n = b.mul(n_1d, two_1d);
        let ax2 = b.const_i64_vec(&[2]);
        let inv_3d = b.slice(aug_final, n_1d, two_n, Some(ax2), None);
        let out = b.reshape(inv_3d, orig_sh, true);
        b.graph.value_mut(out).set_name(Some("X".to_string()));
        b.graph.mark_value_shape_unknown(out);
        b.graph.mark_value_type_unknown(out);
        b.graph.add_output(out);
    }
    wrap_model_function("linalg_inv", &["A"], &["X"], Vec::new(), body)
}

// ── 2. pkg.torch.aten::linalg_solve_triangular(A, B) -> X ───────────────────

/// Align `b3` to shape `[B, N, K']` explicitly with `allowzero=1` (avoiding `-1` and handling
/// `N == 0` empty matrices safely) so static shape inference on gated loops never reports a false
/// contraction mismatch when `B` is non-square.
fn align_rhs_rows_to_n(sub: &mut IrBuilder<'_>, a3: ValueId, b3: ValueId) -> ValueId {
    let b_1d = sub.shape(a3, Some(0), Some(1));
    let n_1d = sub.shape(a3, Some(1), Some(2));
    let bm_1d = sub.shape(b3, Some(1), Some(2));
    let bk_1d = sub.shape(b3, Some(2), Some(3));
    let total_mk = sub.mul(bm_1d, bk_1d);
    let one_1d = sub.const_i64_vec(&[1]);
    // Use `Max(N, 1)` so `N == 0` divides `0 / 1 == 0` without `Where` (keeping `ShapeData` intact).
    let safe_n = sub.emit1(
        "Max",
        vec![Some(n_1d), Some(one_1d)],
        DataType::Int64,
        Vec::new(),
    );
    let k_1d = sub.div(total_mk, safe_n);
    let target = sub.concat(&[b_1d, n_1d, k_1d], 0);
    sub.reshape(b3, target, true)
}

/// Helper: emit a single capture-free gated `Loop` triangular solve `A X = B` for flattened
/// `[B, N, N]` `a3` and `[B, N, K]` `b3` when `active` is true (runs 0 iterations and returns
/// `b3` unchanged when `active` is false).
fn emit_trsm_left_loop_gated(
    b: &mut IrBuilder<'_>,
    a3: ValueId,
    b3_in: ValueId,
    upper_i: ValueId,
    unit_i: ValueId,
    active: ValueId,
) -> ValueId {
    let orig_b3_sh = b.shape(b3_in, None, None);
    let b3 = align_rhs_rows_to_n(b, a3, b3_in);
    let n_1d = b.shape(a3, Some(1), Some(2));
    let ax0 = b.const_i64_vec(&[0]);
    let n_s = b.squeeze(n_1d, Some(ax0));
    let zero_s = b.const_i64(0);
    let one_s = b.const_i64(1);
    let n_m1 = b.sub(n_s, one_s);
    let rows = b.range(zero_s, n_s, one_s); // [N]
    let eq_u = b.equal(upper_i, zero_s);
    let is_upper = b.not(eq_u);
    let eq_unit = b.equal(unit_i, zero_s);
    let is_unit = b.not(eq_unit);
    let b3_sh = b.shape(b3, None, None);
    let z_x0 = zeros_like_shape(b, b3_sh, b3);
    // When `active` is false, trip_count == 0 returns `x0` unchanged, so initialize to `b3`!
    let x0 = b.where_op(active, z_x0, b3);
    let trips = b.where_op(active, n_s, zero_s);

    let mut loop_body = new_sub_graph(b.fresh_name("trsm_loop"));
    let visible = b.visible_value_names();
    let start_id = b.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut loop_body, start_id, visible);
        let k_n = sub.fresh_name("k");
        let k = sub
            .graph
            .create_named_value(k_n, DataType::Int64, Vec::new());
        sub.graph.add_input(k);
        let c_n = sub.fresh_name("cond");
        let c_in = sub
            .graph
            .create_named_value(c_n, DataType::Bool, Vec::new());
        sub.graph.add_input(c_in);
        let x = add_carry_input(&mut sub, "x", DataType::Float32);
        let cap_a = add_carry_input(&mut sub, "a", DataType::Float32);
        let cap_b = add_carry_input(&mut sub, "b", DataType::Float32);
        let cap_rows = add_carry_input(&mut sub, "rows", DataType::Int64);
        let cap_nm1 = add_carry_input(&mut sub, "nm1", DataType::Int64);
        let cap_upper = add_carry_input(&mut sub, "upper", DataType::Bool);
        let cap_unit = add_carry_input(&mut sub, "unit", DataType::Bool);

        let rev_k = sub.sub(cap_nm1, k);
        let r = sub.where_op(cap_upper, rev_k, k);
        let r_1d = sub.unsqueeze(r, &[0]);

        let a_row = sub.gather(cap_a, r_1d, 1); // [B, 1, N]
        let b_row = sub.gather(cap_b, r_1d, 1); // [B, 1, K]
        // Mask out the diagonal and ignored triangle BEFORE `MatMul` so NaNs in the ignored
        // triangle or diagonal (when `unitriangular=1`) never participate via `NaN * 0`.
        let zero_f = scalar_like(&mut sub, 0.0, x);
        let gt_r = sub.greater(cap_rows, r);
        let lt_r = sub.less(cap_rows, r);
        let strict_tri = sub.where_op(cap_upper, gt_r, lt_r);
        let strict_tri_3d = sub.unsqueeze(strict_tri, &[0, 1]); // [1, 1, N]
        let a_row_strict = sub.where_op(strict_tri_3d, a_row, zero_f);
        let sum_known = sub.matmul(a_row_strict, x); // [B, 1, K]
        let rhs = sub.sub(b_row, sum_known);
        let diag = sub.gather(a_row, r_1d, 2); // [B, 1, 1]
        let one_f = scalar_like(&mut sub, 1.0, x);
        let safe_diag = sub.where_op(cap_unit, one_f, diag);
        let x_row = sub.div(rhs, safe_diag);

        let eq_r = sub.equal(cap_rows, r);
        let is_r = sub.unsqueeze(eq_r, &[0, 2]); // [1, N, 1]
        let x_next = sub.where_op(is_r, x_row, x);

        let cond_out = sub.const_bool(true);
        let cap_a_out = sub.identity(cap_a);
        let cap_b_out = sub.identity(cap_b);
        sub.graph.add_output(cond_out);
        sub.graph.add_output(x_next);
        sub.graph.add_output(cap_a_out);
        sub.graph.add_output(cap_b_out);
        sub.graph.add_output(cap_rows);
        sub.graph.add_output(cap_nm1);
        sub.graph.add_output(cap_upper);
        sub.graph.add_output(cap_unit);
        end_id = sub.next_id();
    }
    b.advance_next_id(end_id);

    let init_cond = b.const_bool(true);
    let raw = b.emit_with_subgraphs(
        "Loop",
        vec![
            Some(trips),
            Some(init_cond),
            Some(x0),
            Some(a3),
            Some(b3),
            Some(rows),
            Some(n_m1),
            Some(is_upper),
            Some(is_unit),
        ],
        &[
            DataType::Float32,
            DataType::Float32,
            DataType::Float32,
            DataType::Int64,
            DataType::Int64,
            DataType::Bool,
            DataType::Bool,
        ],
        Vec::new(),
        vec![("body", loop_body)],
    )[0];
    b.reshape(raw, orig_b3_sh, true)
}

/// Emit a capture-free `trsm` supporting BOTH `left=1` (`A X = B`) and `left=0` (`X A = B`)
/// with zero `If` subgraphs and zero lexical captures.
fn emit_trsm_both_sides(
    b: &mut IrBuilder<'_>,
    a3: ValueId,
    b3: ValueId,
    upper_i: ValueId,
    left_i: ValueId,
    unit_i: ValueId,
) -> ValueId {
    let zero_s = b.const_i64(0);
    let one_s = b.const_i64(1);
    let is_right = b.equal(left_i, zero_s);
    let is_left = b.not(is_right);

    // Phase 1 (`left == 1`): solves `A X = B`; runs 0 iterations when `left == 0`.
    let after_left = emit_trsm_left_loop_gated(b, a3, b3, upper_i, unit_i, is_left);

    // Phase 2 (`left == 0`): solves `A^T X^T = B^T` with `!upper`; runs 0 iterations when `left == 1`.
    let at = b.transpose(a3, vec![0, 2, 1]);
    let bt = b.transpose(after_left, vec![0, 2, 1]);
    let flip_u = b.sub(one_s, upper_i);
    let xt = emit_trsm_left_loop_gated(b, at, bt, flip_u, unit_i, is_right);
    b.transpose(xt, vec![0, 2, 1])
}

/// Broadcast batch dimensions of `a` (`[..., M1, N1]`) and `b` (`[..., M2, N2]`), flatten both
/// to `[B, M1, N1]` and `[B, M2, N2]`, returning `(a3, b3, out_batch_sh)`.
fn broadcast_batch_to_3d(
    builder: &mut IrBuilder<'_>,
    a: ValueId,
    b: ValueId,
) -> (ValueId, ValueId, ValueId) {
    let a_batch = builder.shape(a, Some(0), Some(-2));
    let b_batch = builder.shape(b, Some(0), Some(-2));
    let a_tail = builder.shape(a, Some(-2), None);
    let b_tail = builder.shape(b, Some(-2), None);

    // Compute broadcast batch shape via `Shape(ConstantOfShape(a_batch, 0) + ConstantOfShape(b_batch, 0))`.
    let za = builder
        .constant_of_shape(a_batch, 0.0, DataType::Float32)
        .unwrap();
    let zb = builder
        .constant_of_shape(b_batch, 0.0, DataType::Float32)
        .unwrap();
    let b_ref = builder.add(za, zb);
    let out_batch = builder.shape(b_ref, None, None);

    let a_full = builder.concat(&[out_batch, a_tail], 0);
    let b_full = builder.concat(&[out_batch, b_tail], 0);
    let a_exp = builder.expand(a, a_full);
    let b_exp = builder.expand(b, b_full);

    let b_1d = batch_numel_of_mat_1d(builder, a_exp);
    let a3_sh = builder.concat(&[b_1d, a_tail], 0);
    let b3_sh = builder.concat(&[b_1d, b_tail], 0);
    let a3 = builder.reshape(a_exp, a3_sh, true);
    let b3 = builder.reshape(b_exp, b3_sh, true);
    (a3, b3, out_batch)
}

fn build_linalg_solve_triangular() -> ModelFunction {
    let mut body = new_fn_body();
    {
        let mut b = IrBuilder::new(&mut body);
        let a = add_fn_input(&mut b, "A", DataType::Float32);
        let rhs = add_fn_input(&mut b, "B", DataType::Float32);

        let upper_i = emit_ref_int_attr(&mut b, "upper");
        let left_i = emit_ref_int_attr(&mut b, "left");
        let unit_i = emit_ref_int_attr(&mut b, "unitriangular");

        let (a3, b3, out_batch) = broadcast_batch_to_3d(&mut b, a, rhs);
        let b_tail = b.shape(rhs, Some(-2), None);
        let x3 = emit_trsm_both_sides(&mut b, a3, b3, upper_i, left_i, unit_i);

        let out_sh = b.concat(&[out_batch, b_tail], 0);
        let out = b.reshape(x3, out_sh, true);
        b.graph.value_mut(out).set_name(Some("X".to_string()));
        b.graph.mark_value_shape_unknown(out);
        b.graph.mark_value_type_unknown(out);
        b.graph.add_output(out);
    }
    wrap_model_function(
        "linalg_solve_triangular",
        &["A", "B"],
        &["X"],
        vec![
            int_attr_default("upper", 0),
            int_attr_default("left", 1),
            int_attr_default("unitriangular", 0),
        ],
        body,
    )
}

// ── 3. pkg.torch.aten::linalg_cholesky_ex(A) -> (L, info) ───────────────────

fn build_linalg_cholesky_ex() -> ModelFunction {
    let mut body = new_fn_body();
    {
        let mut b = IrBuilder::new(&mut body);
        let a = add_fn_input(&mut b, "A", DataType::Float32);
        let upper_i = emit_ref_int_attr(&mut b, "upper");

        let (a3_raw, orig_sh, batch_sh, n_1d, _) = flatten_to_3d(&mut b, a);
        let b_1d = b.shape(a3_raw, Some(0), Some(1));
        let ax0 = b.const_i64_vec(&[0]);
        let n_s = b.squeeze(n_1d, Some(ax0));
        let zero_s = b.const_i64(0);
        let one_s = b.const_i64(1);
        let eq_upper = b.equal(upper_i, zero_s);
        let is_upper = b.not(eq_upper);
        // When `upper=1`, transpose `A` BEFORE the lower-Cholesky loop so the loop reads `A`'s
        // upper triangle and completely ignores the lower triangle.
        let a3_t = b.transpose(a3_raw, vec![0, 2, 1]);
        let a3 = b.where_op(is_upper, a3_t, a3_raw);
        let idx = b.range(zero_s, n_s, one_s); // [N]
        let a3_sh = b.shape(a3, None, None);
        let l0 = zeros_like_shape(&mut b, a3_sh, a3);
        let info0 = b.constant_of_shape(b_1d, 0.0, DataType::Int32).unwrap();

        let mut loop_body = new_sub_graph(b.fresh_name("chol_loop"));
        let visible = b.visible_value_names();
        let start_id = b.next_id();
        let end_id;
        {
            let mut sub = IrBuilder::new_child(&mut loop_body, start_id, visible);
            let j_n = sub.fresh_name("j");
            let j = sub
                .graph
                .create_named_value(j_n, DataType::Int64, Vec::new());
            sub.graph.add_input(j);
            let c_n = sub.fresh_name("cond");
            let c_in = sub
                .graph
                .create_named_value(c_n, DataType::Bool, Vec::new());
            sub.graph.add_input(c_in);
            let l_mat = add_carry_input(&mut sub, "L", DataType::Float32);
            let info = add_carry_input(&mut sub, "info", DataType::Int32);
            let cap_a = add_carry_input(&mut sub, "a", DataType::Float32);
            let cap_idx = add_carry_input(&mut sub, "idx", DataType::Int64);

            let j_1d = sub.unsqueeze(j, &[0]);
            let l_row_j = sub.gather(l_mat, j_1d, 1); // [B, 1, N]
            let l_row_jt = sub.transpose(l_row_j, vec![0, 2, 1]); // [B, N, 1]
            let dot_col = sub.matmul(l_mat, l_row_jt); // [B, N, 1]
            let a_col_j = sub.gather(cap_a, j_1d, 2); // [B, N, 1]
            let rem_col = sub.sub(a_col_j, dot_col); // [B, N, 1]

            let d_val = sub.gather(rem_col, j_1d, 1); // [B, 1, 1]
            let zero_f = scalar_like(&mut sub, 0.0, l_mat);
            let one_f = scalar_like(&mut sub, 1.0, l_mat);
            let bad_3d = sub.less_or_equal(d_val, zero_f); // [B, 1, 1]
            let safe_d = sub.where_op(bad_3d, one_f, d_val);
            let diag_l = sub.sqrt(safe_d); // [B, 1, 1]

            let sub_col = sub.div(rem_col, diag_l); // [B, N, 1]
            let gt_j = sub.greater(cap_idx, j);
            let eq_j = sub.equal(cap_idx, j);
            let gt_j_3d = sub.unsqueeze(gt_j, &[0, 2]); // [1, N, 1]
            let eq_j_3d = sub.unsqueeze(eq_j, &[0, 2]); // [1, N, 1]
            let diag_or_z = sub.where_op(eq_j_3d, diag_l, zero_f);
            let col_j = sub.where_op(gt_j_3d, sub_col, diag_or_z); // [B, N, 1]

            let col_mask = sub.unsqueeze(eq_j, &[0, 1]); // [1, 1, N]
            let l_next = sub.where_op(col_mask, col_j, l_mat);

            // Record first 1-based failing leading minor index in `info[B]`.
            let ax12 = sub.const_i64_vec(&[1, 2]);
            let bad_1d = sub.squeeze(bad_3d, Some(ax12)); // [B]
            let zero_i32 = sub.const_int_scalar(0, DataType::Int32).unwrap();
            let info_ok = sub.equal(info, zero_i32);
            let record_fail = sub.and(info_ok, bad_1d);
            let one_i64 = sub.const_i64(1);
            let j_plus_1 = sub.add(j, one_i64);
            let j1_i32 = sub.cast(j_plus_1, DataType::Int32);
            let info_next = sub.where_op(record_fail, j1_i32, info);

            let cond_out = sub.const_bool(true);
            let cap_a_out = sub.identity(cap_a);
            sub.graph.add_output(cond_out);
            sub.graph.add_output(l_next);
            sub.graph.add_output(info_next);
            sub.graph.add_output(cap_a_out);
            sub.graph.add_output(cap_idx);
            end_id = sub.next_id();
        }
        b.advance_next_id(end_id);

        let init_cond = b.const_bool(true);
        let outs = b.emit_with_subgraphs(
            "Loop",
            vec![
                Some(n_s),
                Some(init_cond),
                Some(l0),
                Some(info0),
                Some(a3),
                Some(idx),
            ],
            &[
                DataType::Float32,
                DataType::Int32,
                DataType::Float32,
                DataType::Int64,
            ],
            Vec::new(),
            vec![("body", loop_body)],
        );
        let l3_raw = outs[0];
        let info_1d = outs[1];

        let l3_t = b.transpose(l3_raw, vec![0, 2, 1]);
        let l3 = b.where_op(is_upper, l3_t, l3_raw);

        let l_out = b.reshape(l3, orig_sh, true);
        let info_out = b.reshape(info_1d, batch_sh, true);

        b.graph.value_mut(l_out).set_name(Some("L".to_string()));
        b.graph.mark_value_shape_unknown(l_out);
        b.graph.mark_value_type_unknown(l_out);
        b.graph.add_output(l_out);

        b.graph
            .value_mut(info_out)
            .set_name(Some("info".to_string()));
        b.graph.mark_value_shape_unknown(info_out);
        b.graph.add_output(info_out);
    }
    wrap_model_function(
        "linalg_cholesky_ex",
        &["A"],
        &["L", "info"],
        vec![int_attr_default("upper", 0)],
        body,
    )
}

// ── 4. pkg.torch.aten::linalg_lu_factor_ex(A) -> (LU, pivots, info) ─────────

fn build_linalg_lu_factor_ex() -> ModelFunction {
    let mut body = new_fn_body();
    {
        let mut b = IrBuilder::new(&mut body);
        let a = add_fn_input(&mut b, "A", DataType::Float32);
        let pivot_i = emit_ref_int_attr(&mut b, "pivot");

        let (a3, orig_sh, batch_sh, m_1d, n_1d) = flatten_to_3d(&mut b, a);
        let b_1d = b.shape(a3, Some(0), Some(1));
        let k_1d = b.min2(m_1d, n_1d);
        let ax0 = b.const_i64_vec(&[0]);
        let m_s = b.squeeze(m_1d, Some(ax0));
        let n_s = b.squeeze(n_1d, Some(ax0));
        let k_s = b.squeeze(k_1d, Some(ax0));

        let zero_s = b.const_i64(0);
        let one_s = b.const_i64(1);
        let rows = b.range(zero_s, m_s, one_s); // [M]
        let cols = b.range(zero_s, n_s, one_s); // [N]
        let k_idx = b.range(zero_s, k_s, one_s); // [K]
        let eq_piv = b.equal(pivot_i, zero_s);
        let do_pivot = b.not(eq_piv);

        let bk_sh = b.concat(&[b_1d, k_1d], 0);
        let piv0 = b.constant_of_shape(bk_sh, 0.0, DataType::Int32).unwrap();
        let info0 = b.constant_of_shape(b_1d, 0.0, DataType::Int32).unwrap();

        let mut loop_body = new_sub_graph(b.fresh_name("lu_factor_loop"));
        let visible = b.visible_value_names();
        let start_id = b.next_id();
        let end_id;
        {
            let mut sub = IrBuilder::new_child(&mut loop_body, start_id, visible);
            let k_n = sub.fresh_name("k");
            let k = sub
                .graph
                .create_named_value(k_n, DataType::Int64, Vec::new());
            sub.graph.add_input(k);
            let c_n = sub.fresh_name("cond");
            let c_in = sub
                .graph
                .create_named_value(c_n, DataType::Bool, Vec::new());
            sub.graph.add_input(c_in);
            let lu = add_carry_input(&mut sub, "LU", DataType::Float32);
            let pivs = add_carry_input(&mut sub, "pivs", DataType::Int32);
            let info = add_carry_input(&mut sub, "info", DataType::Int32);
            let cap_rows = add_carry_input(&mut sub, "rows", DataType::Int64);
            let cap_cols = add_carry_input(&mut sub, "cols", DataType::Int64);
            let cap_kidx = add_carry_input(&mut sub, "kidx", DataType::Int64);
            let cap_do_piv = add_carry_input(&mut sub, "do_piv", DataType::Bool);

            let col_k = sub.gather(lu, k, 2); // [B, M]
            let abs_col = sub.abs(col_k);
            let neg_one = scalar_like(&mut sub, -1.0, lu);
            let ge_k = sub.greater_or_equal(cap_rows, k);
            let cand = sub.where_op(ge_k, abs_col, neg_one);
            let argmax_p = sub.emit1(
                "ArgMax",
                vec![Some(cand)],
                DataType::Int64,
                vec![("axis", Attribute::Int(1)), ("keepdims", Attribute::Int(0))],
            );
            let p = sub.where_op(cap_do_piv, argmax_p, k); // [B]

            let (swapped, row_p, _) = emit_batched_row_swap(&mut sub, lu, cap_rows, k, p);

            // Store 1-based pivot `p + 1` into `pivs[:, k]`.
            let one_i64 = sub.const_i64(1);
            let p_1based = sub.add(p, one_i64);
            let p_i32 = sub.cast(p_1based, DataType::Int32);
            let p_i32_2d = sub.unsqueeze(p_i32, &[1]); // [B, 1]
            let eq_k_col = sub.equal(cap_kidx, k);
            let eq_k_2d = sub.unsqueeze(eq_k_col, &[0]); // [1, K]
            let pivs_next = sub.where_op(eq_k_2d, p_i32_2d, pivs);

            let k_1d = sub.unsqueeze(k, &[0]);
            let piv_val = sub.gather(row_p, k_1d, 2); // [B, 1, 1]
            let zero_f = scalar_like(&mut sub, 0.0, lu);
            let one_f = scalar_like(&mut sub, 1.0, lu);
            let is_sing_3d = sub.equal(piv_val, zero_f); // [B, 1, 1]
            let safe_piv = sub.where_op(is_sing_3d, one_f, piv_val);

            // Subdiagonal multipliers l_col[B, M, 1] and superdiagonal row u_row[B, 1, N].
            let col_sw = sub.gather(swapped, k_1d, 2); // [B, M, 1]
            let l_raw = sub.div(col_sw, safe_piv);
            let l_nonzero = sub.where_op(is_sing_3d, zero_f, l_raw);
            let gt_r_raw = sub.greater(cap_rows, k);
            let gt_k_r = sub.unsqueeze(gt_r_raw, &[0, 2]); // [1, M, 1]
            let l_col = sub.where_op(gt_k_r, l_nonzero, zero_f); // [B, M, 1]

            let gt_c_raw = sub.greater(cap_cols, k);
            let gt_k_c = sub.unsqueeze(gt_c_raw, &[0, 1]); // [1, 1, N]
            let u_row = sub.where_op(gt_k_c, row_p, zero_f); // [B, 1, N]

            let outer_lu = sub.matmul(l_col, u_row);
            let schur = sub.sub(swapped, outer_lu);
            let eq_c_raw = sub.equal(cap_cols, k);
            let eq_k_c = sub.unsqueeze(eq_c_raw, &[0, 1]); // [1, 1, N]
            let in_l_col = sub.and(gt_k_r, eq_k_c);
            let lu_next = sub.where_op(in_l_col, l_col, schur);

            // Record first 1-based singular pivot index in `info[B]`.
            let ax12 = sub.const_i64_vec(&[1, 2]);
            let sing_1d = sub.squeeze(is_sing_3d, Some(ax12));
            let zero_i32 = sub.const_int_scalar(0, DataType::Int32).unwrap();
            let info_ok = sub.equal(info, zero_i32);
            let record_fail = sub.and(info_ok, sing_1d);
            let k_plus_1 = sub.add(k, one_i64);
            let k1_i32 = sub.cast(k_plus_1, DataType::Int32);
            let info_next = sub.where_op(record_fail, k1_i32, info);

            let cond_out = sub.const_bool(true);
            sub.graph.add_output(cond_out);
            sub.graph.add_output(lu_next);
            sub.graph.add_output(pivs_next);
            sub.graph.add_output(info_next);
            sub.graph.add_output(cap_rows);
            sub.graph.add_output(cap_cols);
            sub.graph.add_output(cap_kidx);
            sub.graph.add_output(cap_do_piv);
            end_id = sub.next_id();
        }
        b.advance_next_id(end_id);

        let init_cond = b.const_bool(true);
        let outs = b.emit_with_subgraphs(
            "Loop",
            vec![
                Some(k_s),
                Some(init_cond),
                Some(a3),
                Some(piv0),
                Some(info0),
                Some(rows),
                Some(cols),
                Some(k_idx),
                Some(do_pivot),
            ],
            &[
                DataType::Float32,
                DataType::Int32,
                DataType::Int32,
                DataType::Int64,
                DataType::Int64,
                DataType::Int64,
                DataType::Bool,
            ],
            Vec::new(),
            vec![("body", loop_body)],
        );
        let lu_out = b.reshape(outs[0], orig_sh, true);
        let piv_sh = b.concat(&[batch_sh, k_1d], 0);
        let piv_out = b.reshape(outs[1], piv_sh, true);
        let info_out = b.reshape(outs[2], batch_sh, true);

        b.graph.value_mut(lu_out).set_name(Some("LU".to_string()));
        b.graph.mark_value_shape_unknown(lu_out);
        b.graph.mark_value_type_unknown(lu_out);
        b.graph.add_output(lu_out);

        b.graph
            .value_mut(piv_out)
            .set_name(Some("pivots".to_string()));
        b.graph.mark_value_shape_unknown(piv_out);
        b.graph.add_output(piv_out);

        b.graph
            .value_mut(info_out)
            .set_name(Some("info".to_string()));
        b.graph.mark_value_shape_unknown(info_out);
        b.graph.add_output(info_out);
    }
    wrap_model_function(
        "linalg_lu_factor_ex",
        &["A"],
        &["LU", "pivots", "info"],
        vec![int_attr_default("pivot", 1)],
        body,
    )
}

// ── 5. pkg.torch.aten::linalg_lu_solve(LU, pivots, B) -> X ──────────────────

/// Apply 1-based row swaps from `piv2d[B, N]` to `mat[B, N, K]` when `active` is true (runs 0
/// iterations when `active` is false; capture-free `Loop` body).
fn emit_apply_pivots_loop_gated(
    b: &mut IrBuilder<'_>,
    lu3: ValueId,
    mat_in: ValueId,
    piv2d: ValueId,
    reverse: bool,
    active: ValueId,
) -> ValueId {
    let orig_sh = b.shape(mat_in, None, None);
    let mat = align_rhs_rows_to_n(b, lu3, mat_in);
    let n_1d = b.shape(lu3, Some(1), Some(2));
    let ax0 = b.const_i64_vec(&[0]);
    let n_s = b.squeeze(n_1d, Some(ax0));
    let zero_s = b.const_i64(0);
    let one_s = b.const_i64(1);
    let n_m1 = b.sub(n_s, one_s);
    let rows = b.range(zero_s, n_s, one_s);
    let piv_i64 = b.cast(piv2d, DataType::Int64);
    let piv_0 = b.sub(piv_i64, one_s); // [B, N]
    let trips = b.where_op(active, n_s, zero_s);

    let mut loop_body = new_sub_graph(b.fresh_name("lu_apply_piv_loop"));
    let visible = b.visible_value_names();
    let start_id = b.next_id();
    let end_id;
    {
        let mut sub = IrBuilder::new_child(&mut loop_body, start_id, visible);
        let i_n = sub.fresh_name("i");
        let i = sub
            .graph
            .create_named_value(i_n, DataType::Int64, Vec::new());
        sub.graph.add_input(i);
        let c_n = sub.fresh_name("cond");
        let c_in = sub
            .graph
            .create_named_value(c_n, DataType::Bool, Vec::new());
        sub.graph.add_input(c_in);
        let cur = add_carry_input(&mut sub, "cur", DataType::Float32);
        let cap_piv = add_carry_input(&mut sub, "piv", DataType::Int64);
        let cap_rows = add_carry_input(&mut sub, "rows", DataType::Int64);
        let cap_nm1 = add_carry_input(&mut sub, "nm1", DataType::Int64);

        let k = if reverse { sub.sub(cap_nm1, i) } else { i };
        let p = sub.gather(cap_piv, k, 1); // [B]
        let (swapped, _, _) = emit_batched_row_swap(&mut sub, cur, cap_rows, k, p);
        let cond_out = sub.const_bool(true);
        sub.graph.add_output(cond_out);
        sub.graph.add_output(swapped);
        sub.graph.add_output(cap_piv);
        sub.graph.add_output(cap_rows);
        sub.graph.add_output(cap_nm1);
        end_id = sub.next_id();
    }
    b.advance_next_id(end_id);

    let init_cond = b.const_bool(true);
    let raw = b.emit_with_subgraphs(
        "Loop",
        vec![
            Some(trips),
            Some(init_cond),
            Some(mat),
            Some(piv_0),
            Some(rows),
            Some(n_m1),
        ],
        &[
            DataType::Float32,
            DataType::Int64,
            DataType::Int64,
            DataType::Int64,
        ],
        Vec::new(),
        vec![("body", loop_body)],
    )[0];
    b.reshape(raw, orig_sh, true)
}

/// Capture-free gated left LU solve (`active_plain` solves `P L U X = B`; `active_adj` solves
/// `(P L U)^T X = B`; when both are false, returns `b3` unchanged with 0 loop iterations).
fn emit_lu_solve_left_gated(
    b: &mut IrBuilder<'_>,
    lu3: ValueId,
    piv2d: ValueId,
    b3: ValueId,
    active_plain: ValueId,
    active_adj: ValueId,
) -> ValueId {
    let z0 = b.const_i64(0);
    let o1 = b.const_i64(1);
    let lut = b.transpose(lu3, vec![0, 2, 1]);

    // Plain path: P B -> L y = P B (lower, unit=1) -> U x = y (upper, unit=0)
    let p1 = emit_apply_pivots_loop_gated(b, lu3, b3, piv2d, false, active_plain);
    let p2 = emit_trsm_left_loop_gated(b, lu3, p1, z0, o1, active_plain);
    let p3 = emit_trsm_left_loop_gated(b, lu3, p2, o1, z0, active_plain);

    // Adjoint path: U^T y = B (lower, unit=0) -> L^T z = y (upper, unit=1) -> P^T z (reverse swaps)
    let a1 = emit_trsm_left_loop_gated(b, lut, p3, z0, z0, active_adj);
    let a2 = emit_trsm_left_loop_gated(b, lut, a1, o1, o1, active_adj);
    emit_apply_pivots_loop_gated(b, lu3, a2, piv2d, true, active_adj)
}

fn build_linalg_lu_solve() -> ModelFunction {
    let mut body = new_fn_body();
    {
        let mut b = IrBuilder::new(&mut body);
        let lu = add_fn_input(&mut b, "LU", DataType::Float32);
        let pivots = add_fn_input(&mut b, "pivots", DataType::Int32);
        let rhs = add_fn_input(&mut b, "B", DataType::Float32);

        let left_i = emit_ref_int_attr(&mut b, "left");
        let adj_i = emit_ref_int_attr(&mut b, "adjoint");

        // Broadcast leading batch dims across LU[..., N, N], pivots[..., N], and B[..., M, K].
        let lu_batch = b.shape(lu, Some(0), Some(-2));
        let piv_batch = b.shape(pivots, Some(0), Some(-1));
        let b_batch = b.shape(rhs, Some(0), Some(-2));
        let lu_tail = b.shape(lu, Some(-2), None);
        let piv_tail = b.shape(pivots, Some(-1), None);
        let b_tail = b.shape(rhs, Some(-2), None);

        let z_lu = b
            .constant_of_shape(lu_batch, 0.0, DataType::Float32)
            .unwrap();
        let z_piv = b
            .constant_of_shape(piv_batch, 0.0, DataType::Float32)
            .unwrap();
        let z_b = b
            .constant_of_shape(b_batch, 0.0, DataType::Float32)
            .unwrap();
        let sum1 = b.add(z_lu, z_piv);
        let sum2 = b.add(sum1, z_b);
        let out_batch = b.shape(sum2, None, None);

        let lu_full = b.concat(&[out_batch, lu_tail], 0);
        let piv_full = b.concat(&[out_batch, piv_tail], 0);
        let b_full = b.concat(&[out_batch, b_tail], 0);
        let lu_exp = b.expand(lu, lu_full);
        let piv_exp = b.expand(pivots, piv_full);
        let b_exp = b.expand(rhs, b_full);

        let b_1d = batch_numel_of_mat_1d(&mut b, lu_exp);
        let lu3_sh = b.concat(&[b_1d, lu_tail], 0);
        let piv2_sh = b.concat(&[b_1d, piv_tail], 0);
        let b3_sh = b.concat(&[b_1d, b_tail], 0);
        let lu3 = b.reshape(lu_exp, lu3_sh, true);
        let piv2 = b.reshape(piv_exp, piv2_sh, true);
        let b3 = b.reshape(b_exp, b3_sh, true);

        let zero_s = b.const_i64(0);
        let is_right = b.equal(left_i, zero_s);
        let is_left = b.not(is_right);
        let is_plain = b.equal(adj_i, zero_s);
        let is_adj = b.not(is_plain);

        // Left side (`left == 1`): plain when adjoint==0, adj when adjoint==1.
        let left_plain = b.and(is_left, is_plain);
        let left_adj = b.and(is_left, is_adj);
        let after_left = emit_lu_solve_left_gated(&mut b, lu3, piv2, b3, left_plain, left_adj);

        // Right side (`left == 0`): X op(A) = B <=> op(A)^T X^T = B^T (adjoint flips!).
        let right_plain = b.and(is_right, is_adj);
        let right_adj = b.and(is_right, is_plain);
        let bt = b.transpose(after_left, vec![0, 2, 1]);
        let xt = emit_lu_solve_left_gated(&mut b, lu3, piv2, bt, right_plain, right_adj);
        let x3 = b.transpose(xt, vec![0, 2, 1]);

        let out_sh = b.concat(&[out_batch, b_tail], 0);
        let out = b.reshape(x3, out_sh, true);
        b.graph.value_mut(out).set_name(Some("X".to_string()));
        b.graph.mark_value_shape_unknown(out);
        b.graph.mark_value_type_unknown(out);
        b.graph.add_output(out);
    }
    wrap_model_function(
        "linalg_lu_solve",
        &["LU", "pivots", "B"],
        &["X"],
        vec![int_attr_default("left", 1), int_attr_default("adjoint", 0)],
        body,
    )
}
