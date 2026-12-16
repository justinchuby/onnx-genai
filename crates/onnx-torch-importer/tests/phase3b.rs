//! Phase 3b pure-Rust integration tests for `onnx-torch-importer`:
//! 1. All `pkg.torch.aten` opset-1 linalg ops (`linalg_inv`, `linalg_inv_ex`, `linalg_cholesky_ex`,
//!    `cholesky_inverse`, `cholesky_solve`, `linalg_solve_triangular`, `linalg_lu_factor_ex`,
//!    `linalg_lu`, `linalg_lu_solve`, `linalg_solve`, `linalg_solve_ex`, `linalg_qr`, `linalg_svd`,
//!    `linalg_svdvals`, `linalg_eigh`, `linalg_eigvalsh`) with zero `com.microsoft` additions
//! 2. Derived linalg ops (`linalg_slogdet` including `diag(1e20, 1e20)`, spectral/nuclear
//!    `linalg_matrix_norm`, `linalg_pinv`, `linalg_matrix_rank`, `linalg_cond`, `linalg_lstsq`)
//! 3. Portable standard-ONNX opset-29 model-local `FunctionProto` round-trip:
//!    - Exported `.onnx` keeps fast `pkg.torch.aten` CPU EP direct claim when loaded via `InferenceSession`
//!    - Explicit `inline_functions` produces a pure standard-ONNX graph whose CPU EP outputs match
//!      the fast `pkg.torch.aten` CPU EP outputs numerically
//! 4. `StandardOpFusion` at `.pt2` import time (`RotaryEmbedding`, `RMSNormalization`, `Swish`,
//!    and `LinearAttention`) with exact numerical parity against unfused execution

use std::io::{Cursor, Write};

use onnx_runtime_ir::ModelFunctionKey;
use onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN;
use onnx_runtime_loader::{
    encode_model, encode_model_proto, function_inline::inline_functions,
    load_model_bytes_with_weights,
};
#[cfg(feature = "session")]
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use onnx_torch_importer::{ImportOptions, import_pt2_bytes};
use serde_json::{Value, json};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

struct Pt2Builder {
    entries: Vec<(String, Vec<u8>)>,
}

impl Pt2Builder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn add_bytes(&mut self, rel_path: &str, data: Vec<u8>) {
        self.entries.push((format!("package/{rel_path}"), data));
    }

    fn add_json(&mut self, rel_path: &str, value: &Value) {
        self.add_bytes(rel_path, serde_json::to_vec(value).unwrap());
    }

    fn add_model(&mut self, ep: &Value, weights_cfg: &Value) {
        self.add_json("models/model.json", ep);
        self.add_json("data/weights/model_weights_config.json", weights_cfg);
        self.add_json(
            "data/constants/model_constants_config.json",
            &json!({"config": {}}),
        );
    }

    fn build(mut self) -> Vec<u8> {
        self.add_bytes("archive_format", b"pt2".to_vec());
        self.add_bytes("archive_version", b"0".to_vec());
        self.add_bytes(".data/version", b"6".to_vec());
        self.add_bytes("byteorder", b"little".to_vec());
        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts =
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
            for (name, bytes) in self.entries {
                zw.start_file(name, opts).unwrap();
                zw.write_all(&bytes).unwrap();
            }
            zw.finish().unwrap();
        }
        buf.into_inner()
    }
}

fn dense_meta(dtype: i32, sizes: &[i64]) -> Value {
    let mut strides = vec![1i64; sizes.len()];
    let mut acc = 1i64;
    for i in (0..sizes.len()).rev() {
        strides[i] = acc;
        acc *= sizes[i];
    }
    json!({
        "dtype": dtype,
        "sizes": sizes.iter().map(|&s| json!({"as_int": s})).collect::<Vec<_>>(),
        "requires_grad": false,
        "device": {"type": "cpu", "index": null},
        "strides": strides.iter().map(|&s| json!({"as_int": s})).collect::<Vec<_>>(),
        "storage_offset": {"as_int": 0},
        "layout": 7
    })
}

fn wrap_ep(graph: Value, input_specs: Value, output_specs: Value) -> Value {
    json!({
        "graph_module": {
            "graph": graph,
            "signature": {
                "input_specs": input_specs,
                "output_specs": output_specs
            },
            "module_call_graph": [{
                "fqn": "",
                "signature": {
                    "inputs": [],
                    "outputs": [],
                    "in_spec": "",
                    "out_spec": "",
                    "forward_arg_names": null
                }
            }],
            "metadata": {},
            "treespec_namedtuple_fields": {}
        },
        "opset_version": {"aten": 29},
        "range_constraints": {},
        "schema_version": {"major": 8, "minor": 13},
        "verifiers": [],
        "torch_version": "2.15.0"
    })
}

fn build_stateless_pt2(
    inputs: &[(&str, i32, &[i64])],
    outputs: &[&str],
    nodes: Value,
    extra_meta: Vec<(&str, i32, &[i64])>,
) -> Vec<u8> {
    let mut tvals = serde_json::Map::new();
    let mut g_in = Vec::new();
    let mut in_specs = Vec::new();
    for &(name, dt, shape) in inputs {
        tvals.insert(name.to_string(), dense_meta(dt, shape));
        g_in.push(json!({"as_tensor": {"name": name}}));
        in_specs.push(json!({"user_input": {"arg": {"as_tensor": {"name": name}}}}));
    }
    for (name, dt, shape) in extra_meta {
        tvals.insert(name.to_string(), dense_meta(dt, shape));
    }
    let g_out: Vec<Value> = outputs
        .iter()
        .map(|n| json!({"as_tensor": {"name": n}}))
        .collect();
    let out_specs: Vec<Value> = outputs
        .iter()
        .map(|n| json!({"user_output": {"arg": {"as_tensor": {"name": n}}}}))
        .collect();
    let graph = json!({
        "inputs": g_in,
        "outputs": g_out,
        "nodes": nodes,
        "tensor_values": tvals,
        "sym_int_values": {},
        "sym_bool_values": {},
        "is_single_tensor_return": outputs.len() == 1
    });
    let ep = wrap_ep(graph, Value::Array(in_specs), Value::Array(out_specs));
    let mut b = Pt2Builder::new();
    b.add_model(&ep, &json!({"config": {}}));
    b.build()
}

fn has_op(graph: &onnx_runtime_ir::Graph, domain: &str, op_type: &str) -> bool {
    graph
        .nodes()
        .iter()
        .any(|(_, n)| n.domain() == domain && n.op_type == op_type)
}

#[cfg(feature = "session")]
fn run_cpu(bytes: &[u8], opts: &ImportOptions, feeds: &[(&str, &Tensor)]) -> Vec<Tensor> {
    let prog = import_pt2_bytes(bytes, opts).unwrap();
    let mut session = prog
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    session.run(feeds).unwrap()
}

#[cfg(feature = "session")]
fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual={actual:?} expected={expected:?}"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "mismatch at index {i}: actual={a} expected={e} (tol={tol})"
        );
    }
}

#[cfg(feature = "session")]
fn read_i32(t: &Tensor) -> Vec<i32> {
    t.as_bytes()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[cfg(feature = "session")]
fn matmul_2d(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                c[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    c
}

// ============================================================================
// 1. Direct pkg.torch.aten opset-1 linalg ops
// ============================================================================

#[test]
fn pkg_torch_aten_direct_linalg_ops_lower_and_execute() {
    // ScalarType: Int=4, Float=7
    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "a_inv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_inv_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "a_inv_ex"}}, {"as_tensor": {"name": "inv_info"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spd"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "chol_l"}}, {"as_tensor": {"name": "chol_info"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cholesky_inverse.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "spd_inv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cholesky_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "b_mat"}}, "kind": 1},
                {"name": "input2", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "chol_sol"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve_triangular.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b_mat"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2},
                {"name": "left", "arg": {"as_bool": true}, "kind": 2},
                {"name": "unitriangular", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "tri_sol"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu.default",
            "inputs": [
                {"name": "A", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 2}
            ],
            "outputs": [
                {"as_tensor": {"name": "lu_p"}},
                {"as_tensor": {"name": "lu_l"}},
                {"as_tensor": {"name": "lu_u"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b_vec"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "sol_vec"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_qr.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "rect"}}, "kind": 1},
                {"name": "mode", "arg": {"as_string": "reduced"}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "qr_q"}}, {"as_tensor": {"name": "qr_r"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_svd.default",
            "inputs": [
                {"name": "A", "arg": {"as_tensor": {"name": "rect"}}, "kind": 1},
                {"name": "full_matrices", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [
                {"as_tensor": {"name": "svd_u"}},
                {"as_tensor": {"name": "svd_s"}},
                {"as_tensor": {"name": "svd_vh"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_svdvals.default",
            "inputs": [{"name": "A", "arg": {"as_tensor": {"name": "rect"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "svd_only"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_eigh.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spd"}}, "kind": 1},
                {"name": "UPLO", "arg": {"as_string": "L"}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "eig_w"}}, {"as_tensor": {"name": "eig_v"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_eigvalsh.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spd"}}, "kind": 1},
                {"name": "UPLO", "arg": {"as_string": "U"}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "eig_w_only"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("a", 7, &[3, 3]),
            ("spd", 7, &[3, 3]),
            ("b_mat", 7, &[3, 2]),
            ("b_vec", 7, &[3]),
            ("rect", 7, &[3, 2]),
        ],
        &[
            "a_inv",
            "a_inv_ex",
            "inv_info",
            "chol_l",
            "chol_info",
            "spd_inv",
            "chol_sol",
            "tri_sol",
            "lu_p",
            "lu_l",
            "lu_u",
            "sol_vec",
            "qr_q",
            "qr_r",
            "svd_u",
            "svd_s",
            "svd_vh",
            "svd_only",
            "eig_w",
            "eig_v",
            "eig_w_only",
        ],
        nodes,
        vec![
            ("a_inv", 7, &[3, 3]),
            ("a_inv_ex", 7, &[3, 3]),
            ("inv_info", 4, &[]),
            ("chol_l", 7, &[3, 3]),
            ("chol_info", 4, &[]),
            ("spd_inv", 7, &[3, 3]),
            ("chol_sol", 7, &[3, 2]),
            ("tri_sol", 7, &[3, 2]),
            ("lu_p", 7, &[3, 3]),
            ("lu_l", 7, &[3, 3]),
            ("lu_u", 7, &[3, 3]),
            ("sol_vec", 7, &[3]),
            ("qr_q", 7, &[3, 2]),
            ("qr_r", 7, &[2, 2]),
            ("svd_u", 7, &[3, 2]),
            ("svd_s", 7, &[2]),
            ("svd_vh", 7, &[2, 2]),
            ("svd_only", 7, &[2]),
            ("eig_w", 7, &[3]),
            ("eig_v", 7, &[3, 3]),
            ("eig_w_only", 7, &[3]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    // Verify pkg.torch.aten opset 1 is imported and ZERO com.microsoft ops exist!
    assert_eq!(prog.graph.opset_imports().get(TORCH_ATEN_DOMAIN), Some(&1));
    assert!(
        !prog
            .graph
            .nodes()
            .iter()
            .any(|(_, n)| n.domain() == "com.microsoft"),
        "must not emit any com.microsoft linalg ops"
    );
    for op in [
        "linalg_inv",
        "linalg_cholesky_ex",
        "linalg_solve_triangular",
        "linalg_lu_factor_ex",
        "linalg_lu_solve",
        "linalg_qr",
        "linalg_svd",
        "linalg_eigh",
    ] {
        assert!(
            has_op(&prog.graph, TORCH_ATEN_DOMAIN, op),
            "expected pkg.torch.aten::{op}"
        );
    }

    #[cfg(feature = "session")]
    {
        let a_data = [2.0f32, 1.0, 1.0, 4.0, -6.0, 0.0, -2.0, 7.0, 2.0];
        let spd_data = [4.0f32, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 6.0];
        let b_mat_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_vec_data = [5.0f32, -2.0, 9.0];
        let rect_data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 1.0];

        let a = Tensor::from_f32(&[3, 3], &a_data).unwrap();
        let spd = Tensor::from_f32(&[3, 3], &spd_data).unwrap();
        let b_mat = Tensor::from_f32(&[3, 2], &b_mat_data).unwrap();
        let b_vec = Tensor::from_f32(&[3], &b_vec_data).unwrap();
        let rect = Tensor::from_f32(&[3, 2], &rect_data).unwrap();
        let outs = run_cpu(
            &bytes,
            &ImportOptions::default(),
            &[
                ("a", &a),
                ("spd", &spd),
                ("b_mat", &b_mat),
                ("b_vec", &b_vec),
                ("rect", &rect),
            ],
        );

        let eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        // A @ A^{-1} == I
        assert_close(
            &matmul_2d(&a_data, 3, 3, &outs[0].to_vec_f32(), 3),
            &eye3,
            1e-4,
        );
        assert_close(&outs[1].to_vec_f32(), &outs[0].to_vec_f32(), 1e-4);
        assert_eq!(read_i32(&outs[2]), vec![0]);

        // Cholesky: L @ L^T == SPD, info == 0
        let l = outs[3].to_vec_f32();
        let lt: Vec<f32> = (0..9).map(|idx| l[(idx % 3) * 3 + (idx / 3)]).collect();
        assert_close(&matmul_2d(&l, 3, 3, &lt, 3), &spd_data, 1e-4);
        assert_eq!(read_i32(&outs[4]), vec![0]);

        // cholesky_inverse: SPD @ SPD^{-1} == I
        assert_close(
            &matmul_2d(&spd_data, 3, 3, &outs[5].to_vec_f32(), 3),
            &eye3,
            1e-4,
        );
        // cholesky_solve: SPD @ X == B
        assert_close(
            &matmul_2d(&spd_data, 3, 3, &outs[6].to_vec_f32(), 2),
            &b_mat_data,
            1e-4,
        );
        // solve_triangular: L @ X == B
        assert_close(
            &matmul_2d(&l, 3, 3, &outs[7].to_vec_f32(), 2),
            &b_mat_data,
            1e-4,
        );

        // linalg_lu: P @ L @ U == A
        let lu_p = outs[8].to_vec_f32();
        let lu_l = outs[9].to_vec_f32();
        let lu_u = outs[10].to_vec_f32();
        let pl = matmul_2d(&lu_p, 3, 3, &lu_l, 3);
        let plu = matmul_2d(&pl, 3, 3, &lu_u, 3);
        assert_close(&plu, &a_data, 1e-4);

        // linalg_solve (1-D RHS): A @ x == b_vec
        let x_vec = outs[11].to_vec_f32();
        assert_eq!(outs[11].shape, vec![3]);
        assert_close(&matmul_2d(&a_data, 3, 3, &x_vec, 1), &b_vec_data, 1e-4);

        // linalg_qr: Q @ R == rect
        assert_close(
            &matmul_2d(&outs[12].to_vec_f32(), 3, 2, &outs[13].to_vec_f32(), 2),
            &rect_data,
            1e-4,
        );

        // linalg_svd: U @ diag(S) @ Vh == rect, and svdvals == S
        let u = outs[14].to_vec_f32();
        let s = outs[15].to_vec_f32();
        let vh = outs[16].to_vec_f32();
        let mut us = u.clone();
        for r in 0..3 {
            for c in 0..2 {
                us[r * 2 + c] *= s[c];
            }
        }
        assert_close(&matmul_2d(&us, 3, 2, &vh, 2), &rect_data, 1e-4);
        assert_close(&outs[17].to_vec_f32(), &s, 1e-4);

        // linalg_eigh: V @ diag(W) @ V^T == SPD, and eigvalsh == W
        let w = outs[18].to_vec_f32();
        let v = outs[19].to_vec_f32();
        let mut vw = v.clone();
        for r in 0..3 {
            for c in 0..3 {
                vw[r * 3 + c] *= w[c];
            }
        }
        let vt: Vec<f32> = (0..9).map(|idx| v[(idx % 3) * 3 + (idx / 3)]).collect();
        assert_close(&matmul_2d(&vw, 3, 3, &vt, 3), &spd_data, 1e-4);
        assert_close(&outs[20].to_vec_f32(), &w, 1e-4);
    }
}

// ============================================================================
// 2. Derived linalg ops (slogdet, spectral/nuclear norm, pinv, rank, cond, lstsq)
// ============================================================================

#[cfg(feature = "session")]
#[test]
fn derived_linalg_ops_slogdet_norms_pinv_rank_cond_lstsq() {
    // ScalarType: Long=5, Float=7
    let nodes = json!([
        // Overflow-safe slogdet on diag(1e20, 1e20), negative-det swap, and singular matrix
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "slog_in"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "s_sign"}}, {"as_tensor": {"name": "s_log"}}],
            "metadata": {}
        },
        // Spectral (2, -2) and nuclear ("nuc") matrix norms
        {
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "diag3"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": 2.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "n2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "diag3"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": -2.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "nm2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.str_ord",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "diag3"}}, "kind": 1},
                {"name": "ord", "arg": {"as_string": "nuc"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "nnuc"}}],
            "metadata": {}
        },
        // pinv, matrix_rank, cond, lstsq
        {
            "target": "torch.ops.aten.linalg_pinv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "rect"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "pinv_out"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_rank.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "rank_in"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "rank_out"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "diag3"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "cond2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lstsq.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ls_a"}}, "kind": 1},
                {"name": "b", "arg": {"as_tensor": {"name": "ls_b"}}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "ls_sol"}},
                {"as_tensor": {"name": "ls_res"}},
                {"as_tensor": {"name": "ls_rank"}},
                {"as_tensor": {"name": "ls_sv"}}
            ],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("slog_in", 7, &[3, 2, 2]),
            ("diag3", 7, &[3, 3]),
            ("rect", 7, &[3, 2]),
            ("rank_in", 7, &[2, 3, 3]),
            ("ls_a", 7, &[4, 2]),
            ("ls_b", 7, &[4]),
        ],
        &[
            "s_sign", "s_log", "n2", "nm2", "nnuc", "pinv_out", "rank_out", "cond2", "ls_sol",
            "ls_res", "ls_rank", "ls_sv",
        ],
        nodes,
        vec![
            ("s_sign", 7, &[3]),
            ("s_log", 7, &[3]),
            ("n2", 7, &[]),
            ("nm2", 7, &[]),
            ("nnuc", 7, &[]),
            ("pinv_out", 7, &[2, 3]),
            ("rank_out", 5, &[2]),
            ("cond2", 7, &[]),
            ("ls_sol", 7, &[2]),
            ("ls_res", 7, &[]),
            ("ls_rank", 5, &[]),
            ("ls_sv", 7, &[2]),
        ],
    );

    // Batched slogdet: [diag(1e20, 1e20), [[0, 2], [3, 0]], [[1, 2], [2, 4]]]
    let slog_in = Tensor::from_f32(
        &[3, 2, 2],
        &[
            1e20, 0.0, 0.0,
            1e20, // det = 1e40 (overflows f32 Det!) -> sign=1, logabs=2*ln(1e20)
            0.0, 2.0, 3.0, 0.0, // det = -6 -> sign=-1, logabs=ln(6)
            1.0, 2.0, 2.0, 4.0, // singular -> sign=0, logabs=-inf
        ],
    )
    .unwrap();
    // diag(2, 5, 10) -> spectral max=10, min=2, nuc=17, cond=5
    let diag3 = Tensor::from_f32(&[3, 3], &[2.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 10.0]).unwrap();
    let rect_data = [1.0f32, 0.0, 0.0, 2.0, 1.0, 2.0];
    let rect = Tensor::from_f32(&[3, 2], &rect_data).unwrap();
    // rank_in: batch 0 rank-2, batch 1 rank-1
    let rank_in = Tensor::from_f32(
        &[2, 3, 3],
        &[
            1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, // rank 2
            1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0, // rank 1
        ],
    )
    .unwrap();
    // Overdetermined linear fit: y ≈ 2*x + 1 at x = [0, 1, 2, 3], b = [1, 3, 5, 7] (exact!)
    let ls_a = Tensor::from_f32(&[4, 2], &[0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0]).unwrap();
    let ls_b = Tensor::from_f32(&[4], &[1.0, 3.0, 5.0, 7.0]).unwrap();

    let outs = run_cpu(
        &bytes,
        &ImportOptions::default(),
        &[
            ("slog_in", &slog_in),
            ("diag3", &diag3),
            ("rect", &rect),
            ("rank_in", &rank_in),
            ("ls_a", &ls_a),
            ("ls_b", &ls_b),
        ],
    );

    // slogdet
    assert_close(&outs[0].to_vec_f32(), &[1.0, -1.0, 0.0], 1e-5);
    let logs = outs[1].to_vec_f32();
    assert!(
        (logs[0] - 2.0 * (1e20_f32).ln()).abs() < 1e-3,
        "got {}",
        logs[0]
    );
    assert!((logs[1] - 6.0_f32.ln()).abs() < 1e-4, "got {}", logs[1]);
    assert!(logs[2].is_infinite() && logs[2].is_sign_negative());

    // spectral & nuclear norms
    assert_close(&outs[2].to_vec_f32(), &[10.0], 1e-4);
    assert_close(&outs[3].to_vec_f32(), &[2.0], 1e-4);
    assert_close(&outs[4].to_vec_f32(), &[17.0], 1e-4);

    // pinv: A @ pinv(A) @ A == A
    let pinv = outs[5].to_vec_f32();
    let a_pinv = matmul_2d(&rect_data, 3, 2, &pinv, 3);
    assert_close(&matmul_2d(&a_pinv, 3, 3, &rect_data, 2), &rect_data, 1e-4);

    // matrix_rank
    assert_eq!(outs[6].to_vec_i64(), vec![2, 1]);

    // cond(diag(2, 5, 10), p=2) == 5.0
    assert_close(&outs[7].to_vec_f32(), &[5.0], 1e-4);

    // lstsq: solution == [2.0, 1.0], residuals == 0.0, rank == 2
    assert_close(&outs[8].to_vec_f32(), &[2.0, 1.0], 1e-4);
    assert_close(&outs[9].to_vec_f32(), &[0.0], 1e-4);
    assert_eq!(outs[10].to_vec_i64(), vec![2]);
}

// ============================================================================
// 3. Portable Model-Local FunctionProtos: Fast Direct Claim & Inlined Parity
// ============================================================================

#[test]
fn portable_model_local_functions_roundtrip_direct_claim_and_inlined_parity() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "a_inv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spd"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "chol_l"}}, {"as_tensor": {"name": "chol_info"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve_triangular.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2},
                {"name": "left", "arg": {"as_bool": true}, "kind": 2},
                {"name": "unitriangular", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "tri_x"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_factor_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 2}
            ],
            "outputs": [
                {"as_tensor": {"name": "lu"}},
                {"as_tensor": {"name": "piv"}},
                {"as_tensor": {"name": "lu_info"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_solve.default",
            "inputs": [
                {"name": "LU", "arg": {"as_tensor": {"name": "lu"}}, "kind": 1},
                {"name": "pivots", "arg": {"as_tensor": {"name": "piv"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 2},
                {"name": "adjoint", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "lu_x"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("a", 7, &[2, 3, 3]),
            ("spd", 7, &[2, 3, 3]),
            ("b", 7, &[2, 3, 2]),
        ],
        &[
            "a_inv",
            "chol_l",
            "chol_info",
            "tri_x",
            "lu",
            "piv",
            "lu_info",
            "lu_x",
        ],
        nodes,
        vec![
            ("a_inv", 7, &[2, 3, 3]),
            ("chol_l", 7, &[2, 3, 3]),
            ("chol_info", 4, &[2]),
            ("tri_x", 7, &[2, 3, 2]),
            ("lu", 7, &[2, 3, 3]),
            ("piv", 4, &[2, 3]),
            ("lu_info", 4, &[2]),
            ("lu_x", 7, &[2, 3, 2]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();

    // Verify all 5 portable FunctionProtos are attached to `graph.model_functions` and serialized!
    for op in [
        "linalg_inv",
        "linalg_cholesky_ex",
        "linalg_solve_triangular",
        "linalg_lu_factor_ex",
        "linalg_lu_solve",
    ] {
        assert!(
            prog.graph
                .model_functions
                .contains_key(&ModelFunctionKey::new(TORCH_ATEN_DOMAIN, op, "")),
            "missing model-local FunctionProto for {op}"
        );
    }

    let onnx_model = prog.to_onnx_model();
    let proto = encode_model_proto(&onnx_model).unwrap();
    assert_eq!(proto.functions.len(), 5);
    let onnx_bytes = encode_model(&onnx_model).unwrap();

    // Inline ALL model-local functions via `inline_functions` and verify zero pkg.torch.aten nodes remain!
    let inlined_proto =
        inline_functions(&proto, &onnx_runtime_loader::OnnxLoadLimits::default()).unwrap();
    let inlined_graph_proto = inlined_proto.graph.as_ref().unwrap();
    assert!(
        !inlined_graph_proto
            .node
            .iter()
            .any(|n| n.domain == TORCH_ATEN_DOMAIN),
        "inlined graph must contain zero pkg.torch.aten nodes"
    );

    // Loading with `load_model_bytes_with_weights` (InlineAll) must produce a valid pure-standard-ONNX IR graph!
    let (inlined_ir, inlined_weights) = load_model_bytes_with_weights(
        &onnx_bytes,
        std::path::Path::new("."),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    assert!(
        !inlined_ir
            .nodes()
            .iter()
            .any(|(_, n)| n.domain() == TORCH_ATEN_DOMAIN),
        "InlineAll loaded IR graph must contain zero pkg.torch.aten nodes"
    );

    #[cfg(feature = "session")]
    {
        // Path A: load exported .onnx with functions attached -> fast native CPU EP direct claim!
        let mut fast_sess = InferenceSession::builder()
            .model_bytes(onnx_bytes)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        assert!(
            fast_sess
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.domain() == TORCH_ATEN_DOMAIN && n.op_type == "linalg_inv"),
            "native CPU EP session must keep pkg.torch.aten::linalg_inv as a single fast op"
        );

        // Path B: load the inlined pure-standard-ONNX IR graph -> executes purely via Loop/MatMul/Where!
        let mut portable_sess = InferenceSession::builder()
            .model_graph(inlined_ir, inlined_weights)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();

        let a = Tensor::from_f32(
            &[2, 3, 3],
            &[
                2.0, 1.0, 1.0, 4.0, -6.0, 0.0, -2.0, 7.0, 2.0, 3.0, 2.0, -1.0, 2.0, -2.0, 4.0,
                -1.0, 0.5, -1.0,
            ],
        )
        .unwrap();
        let spd = Tensor::from_f32(
            &[2, 3, 3],
            &[
                4.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 6.0, 9.0, 3.0, 0.0, 3.0, 5.0, 1.0, 0.0,
                1.0, 4.0,
            ],
        )
        .unwrap();
        let b = Tensor::from_f32(
            &[2, 3, 2],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, 3.0, 2.0, -2.0, 4.0, 1.0],
        )
        .unwrap();

        let fast_outs = fast_sess
            .run(&[("a", &a), ("spd", &spd), ("b", &b)])
            .unwrap();
        let port_outs = portable_sess
            .run(&[("a", &a), ("spd", &spd), ("b", &b)])
            .unwrap();

        // Compare every single output (a_inv, chol_l, chol_info, tri_x, lu, piv, lu_info, lu_x)!
        for idx in [0usize, 1, 3, 4, 7] {
            assert_close(
                &port_outs[idx].to_vec_f32(),
                &fast_outs[idx].to_vec_f32(),
                1e-4,
            );
        }
        for idx in [2usize, 5, 6] {
            assert_eq!(read_i32(&port_outs[idx]), read_i32(&fast_outs[idx]));
        }
    }
    #[cfg(not(feature = "session"))]
    let _ = (onnx_bytes, inlined_ir, inlined_weights);
}

// ============================================================================
// 4. StandardOpFusion at .pt2 Import Time (RoPE, RMSNorm, Swish, LinearAttention)
// ============================================================================

#[test]
fn standard_op_fusion_fuses_rope_rmsnorm_swiglu_and_linear_attention_at_import() {
    // Part A: Decomposed RMSNorm + Swish + GPT-NeoX rotate-half RoPE in one .pt2 model!
    let transformer_nodes = json!([
        // Decomposed RMSNorm: x * rsqrt(mean(x^2, dim=-1, keepdim=True) + 1e-6) * weight
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "x2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mean.dim",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x2"}}, "kind": 1},
                {"name": "dim", "arg": {"as_ints": [-1]}, "kind": 1},
                {"name": "keepdim", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "m2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.add.Scalar",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m2"}}, "kind": 1},
                {"name": "other", "arg": {"as_float": 1e-6}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "m2e"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.rsqrt.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "m2e"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "inv_rms"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "inv_rms"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "normed"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "normed"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "w"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "rms_out"}}],
            "metadata": {}
        },
        // Decomposed Swish: rms_out * sigmoid(rms_out)
        {
            "target": "torch.ops.aten.sigmoid.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "rms_out"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sig"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "rms_out"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "sig"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "swish_out"}}],
            "metadata": {}
        },
        // Decomposed GPT-NeoX rotate-half RoPE on swish_out[1, 2, 3, 4]:
        //   x1, x2 = split(swish_out, 2, dim=-1)
        //   rot = cat([-x2, x1], dim=-1)
        //   cos_full = cat([cos_cache, cos_cache], dim=-1)
        //   sin_full = cat([sin_cache, sin_cache], dim=-1)
        //   out = swish_out * cos_full + rot * sin_full
        {
            "target": "torch.ops.aten.split.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "swish_out"}}, "kind": 1},
                {"name": "split_size", "arg": {"as_int": 2}, "kind": 1},
                {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
            ],
            "outputs": [{"as_tensors": [{"name": "r1"}, {"name": "r2"}]}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.neg.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "r2"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "neg_r2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cat.default",
            "inputs": [
                {"name": "tensors", "arg": {"as_tensors": [{"name": "neg_r2"}, {"name": "r1"}]}, "kind": 1},
                {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "rot"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cat.default",
            "inputs": [
                {"name": "tensors", "arg": {"as_tensors": [{"name": "cos_half"}, {"name": "cos_half"}]}, "kind": 1},
                {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "cos_full"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cat.default",
            "inputs": [
                {"name": "tensors", "arg": {"as_tensors": [{"name": "sin_half"}, {"name": "sin_half"}]}, "kind": 1},
                {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "sin_full"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "swish_out"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "cos_full"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "xc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "rot"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "sin_full"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "rs"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "xc"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "rs"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let tf_bytes = build_stateless_pt2(
        &[
            ("x", 7, &[1, 2, 3, 4]),
            ("w", 7, &[4]),
            ("cos_half", 7, &[1, 1, 3, 2]),
            ("sin_half", 7, &[1, 1, 3, 2]),
        ],
        &["y"],
        transformer_nodes,
        vec![
            ("x2", 7, &[1, 2, 3, 4]),
            ("m2", 7, &[1, 2, 3, 1]),
            ("m2e", 7, &[1, 2, 3, 1]),
            ("inv_rms", 7, &[1, 2, 3, 1]),
            ("normed", 7, &[1, 2, 3, 4]),
            ("rms_out", 7, &[1, 2, 3, 4]),
            ("sig", 7, &[1, 2, 3, 4]),
            ("swish_out", 7, &[1, 2, 3, 4]),
            ("r1", 7, &[1, 2, 3, 2]),
            ("r2", 7, &[1, 2, 3, 2]),
            ("neg_r2", 7, &[1, 2, 3, 2]),
            ("rot", 7, &[1, 2, 3, 4]),
            ("cos_full", 7, &[1, 1, 3, 4]),
            ("sin_full", 7, &[1, 1, 3, 4]),
            ("xc", 7, &[1, 2, 3, 4]),
            ("rs", 7, &[1, 2, 3, 4]),
            ("y", 7, &[1, 2, 3, 4]),
        ],
    );

    let fused_prog = import_pt2_bytes(&tf_bytes, &ImportOptions::default()).unwrap();
    assert!(
        has_op(&fused_prog.graph, "", "RMSNormalization"),
        "expected fused RMSNormalization"
    );
    assert!(
        has_op(&fused_prog.graph, "", "Swish"),
        "expected fused Swish"
    );
    assert!(
        has_op(&fused_prog.graph, "", "RotaryEmbedding"),
        "expected fused RotaryEmbedding"
    );

    // Part B: Decomposed recurrent gated LinearAttention step:
    //   s_dec = exp(g) * s_prev
    //   update = transpose(k, -2, -1) @ v
    //   s_out = s_dec + update
    //   y = q @ s_out
    let la_nodes = json!([
        {
            "target": "torch.ops.aten.exp.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "g"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "decay"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "s_prev"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "decay"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "s_dec"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.transpose.int",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                {"name": "dim0", "arg": {"as_int": -2}, "kind": 1},
                {"name": "dim1", "arg": {"as_int": -1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "kt"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.matmul.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "kt"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "v"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "upd"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "s_dec"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "upd"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "s_out"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.matmul.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "s_out"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let la_bytes = build_stateless_pt2(
        &[
            ("s_prev", 7, &[1, 2, 4, 4]),
            ("g", 7, &[1, 2, 1, 1]),
            ("q", 7, &[1, 2, 1, 4]),
            ("k", 7, &[1, 2, 1, 4]),
            ("v", 7, &[1, 2, 1, 4]),
        ],
        &["y", "s_out"],
        la_nodes,
        vec![
            ("decay", 7, &[1, 2, 1, 1]),
            ("s_dec", 7, &[1, 2, 4, 4]),
            ("kt", 7, &[1, 2, 4, 1]),
            ("upd", 7, &[1, 2, 4, 4]),
            ("s_out", 7, &[1, 2, 4, 4]),
            ("y", 7, &[1, 2, 1, 4]),
        ],
    );
    let la_fused = import_pt2_bytes(&la_bytes, &ImportOptions::default()).unwrap();
    assert!(
        has_op(&la_fused.graph, "", "LinearAttention"),
        "expected fused opset-29 LinearAttention"
    );

    #[cfg(feature = "session")]
    {
        let unfused_opts = ImportOptions {
            fuse_standard_ops: false,
            ..ImportOptions::default()
        };

        // Numerical parity for Transformer block (RMSNorm + Swish + RoPE)
        let x = Tensor::from_f32(
            &[1, 2, 3, 4],
            &(0..24).map(|i| (i as f32) * 0.2 - 2.0).collect::<Vec<_>>(),
        )
        .unwrap();
        let w = Tensor::from_f32(&[4], &[1.1, 0.9, 1.2, 0.8]).unwrap();
        let angles: Vec<f32> = (0..6).map(|i| (i as f32) * 0.3).collect();
        let cos_h = Tensor::from_f32(
            &[1, 1, 3, 2],
            &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
        )
        .unwrap();
        let sin_h = Tensor::from_f32(
            &[1, 1, 3, 2],
            &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
        )
        .unwrap();
        let fused_tf_out = run_cpu(
            &tf_bytes,
            &ImportOptions::default(),
            &[
                ("x", &x),
                ("w", &w),
                ("cos_half", &cos_h),
                ("sin_half", &sin_h),
            ],
        );
        let unfused_tf_out = run_cpu(
            &tf_bytes,
            &unfused_opts,
            &[
                ("x", &x),
                ("w", &w),
                ("cos_half", &cos_h),
                ("sin_half", &sin_h),
            ],
        );
        assert_close(
            &fused_tf_out[0].to_vec_f32(),
            &unfused_tf_out[0].to_vec_f32(),
            1e-5,
        );

        // Numerical parity for LinearAttention
        let s_prev = Tensor::from_f32(
            &[1, 2, 4, 4],
            &(0..32).map(|i| (i as f32) * 0.05).collect::<Vec<_>>(),
        )
        .unwrap();
        let g = Tensor::from_f32(&[1, 2, 1, 1], &[-0.2, -0.5]).unwrap();
        let q =
            Tensor::from_f32(&[1, 2, 1, 4], &[0.5, -0.3, 0.2, 0.8, -0.1, 0.4, 0.7, -0.2]).unwrap();
        let k =
            Tensor::from_f32(&[1, 2, 1, 4], &[0.3, 0.6, -0.4, 0.1, 0.2, -0.5, 0.3, 0.6]).unwrap();
        let v = Tensor::from_f32(
            &[1, 2, 1, 4],
            &[1.0, -0.5, 0.25, 0.75, -0.2, 0.8, -0.4, 0.5],
        )
        .unwrap();
        let fused_la_out = run_cpu(
            &la_bytes,
            &ImportOptions::default(),
            &[
                ("s_prev", &s_prev),
                ("g", &g),
                ("q", &q),
                ("k", &k),
                ("v", &v),
            ],
        );
        let unfused_la_out = run_cpu(
            &la_bytes,
            &unfused_opts,
            &[
                ("s_prev", &s_prev),
                ("g", &g),
                ("q", &q),
                ("k", &k),
                ("v", &v),
            ],
        );
        assert_close(
            &fused_la_out[0].to_vec_f32(),
            &unfused_la_out[0].to_vec_f32(),
            1e-5,
        );
        assert_close(
            &fused_la_out[1].to_vec_f32(),
            &unfused_la_out[1].to_vec_f32(),
            1e-5,
        );
    }
}
