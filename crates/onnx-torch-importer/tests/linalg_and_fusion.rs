//! Pure-Rust integration tests for `onnx-torch-importer` covering `pkg.torch.aten` linear algebra,
//! portable model-local `FunctionProto` fallbacks, and import-time `StandardOpFusion`:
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
                {"name": "b", "arg": {"as_tensor": {"name": "ls_b"}}, "kind": 1},
                {"name": "driver", "arg": {"as_string": "gelsd"}, "kind": 1}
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

// ── Linear algebra, FunctionProto, and complex edge-case regressions ────────

/// `ComplexHalf` (`ScalarType::ComplexHalf = 9`) is unsupported by `pkg.torch.aten` complex
/// linalg kernels (which require `complex64`/`complex128`) and must fail closed cleanly.
#[test]
fn linalg_rejects_unsupported_complex_half_inputs() {
    for (target, extra_in) in [
        ("torch.ops.aten.linalg_inv.default", None),
        ("torch.ops.aten.linalg_cholesky_ex.default", None),
        ("torch.ops.aten.linalg_svd.default", None),
        ("torch.ops.aten.linalg_eigh.default", None),
        ("torch.ops.aten.linalg_slogdet.default", None),
        ("torch.ops.aten.linalg_pinv.default", None),
        ("torch.ops.aten.linalg_matrix_rank.default", None),
        ("torch.ops.aten.linalg_cond.default", None),
        (
            "torch.ops.aten.linalg_matrix_norm.default",
            Some(json!({"name": "ord", "arg": {"as_float": 2.0}, "kind": 1})),
        ),
    ] {
        let mut inputs =
            vec![json!({"name": "self", "arg": {"as_tensor": {"name": "z"}}, "kind": 1})];
        if let Some(ex) = extra_in {
            inputs.push(ex);
        }
        let nodes = json!([
            {
                "target": target,
                "inputs": inputs,
                "outputs": [{"as_tensor": {"name": "out"}}],
                "metadata": {}
            }
        ]);
        // dtype 9 = ComplexHalf -> Float16 storage [..., 2], unsupported by complex64/128 kernels
        let bytes = build_stateless_pt2(
            &[("z", 9, &[2, 2])],
            &["out"],
            nodes,
            vec![("out", 9, &[2, 2])],
        );
        let err = match import_pt2_bytes(&bytes, &ImportOptions::default()) {
            Err(e) => e,
            Ok(_) => panic!("{target} unexpectedly accepted ComplexHalf tensor"),
        };
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("complex64") || msg.contains("complex"),
            "{target} should reject ComplexHalf tensor with actionable error, got: {err}"
        );
    }
}

/// Items 2 & 4: `check_errors=True` with live `info` must still check errors at runtime on singular
/// / non-SPD inputs, while emitting full-arity optional empty slots (`""`) on `FunctionProto` calls.
#[test]
fn linalg_check_errors_and_full_arity_optional_outputs() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "inv_checked"}},
                {"as_tensor": {"name": "inv_info"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "chol_checked"}},
                {"as_tensor": {"name": "chol_info"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_factor_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "lu_checked"}},
                {"as_tensor": {"name": "lu_piv"}},
                {"as_tensor": {"name": "lu_info"}}
            ],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("a", 7, &[2, 2])],
        &[
            "inv_checked",
            "inv_info",
            "chol_checked",
            "chol_info",
            "lu_checked",
            "lu_piv",
            "lu_info",
        ],
        nodes,
        vec![
            ("inv_checked", 7, &[2, 2]),
            ("inv_info", 4, &[]),
            ("chol_checked", 7, &[2, 2]),
            ("chol_info", 4, &[]),
            ("lu_checked", 7, &[2, 2]),
            ("lu_piv", 4, &[2]),
            ("lu_info", 4, &[]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    let proto = encode_model_proto(&prog.to_onnx_model()).unwrap();
    let gp = proto.graph.as_ref().unwrap();
    // Verify full arity with explicit "" absent optional output slots!
    let chol_node = gp
        .node
        .iter()
        .find(|n| n.domain == TORCH_ATEN_DOMAIN && n.op_type == "linalg_cholesky_ex")
        .unwrap();
    assert_eq!(chol_node.output.len(), 2);
    assert_eq!(chol_node.output[1], "");
    let lu_node = gp
        .node
        .iter()
        .find(|n| n.domain == TORCH_ATEN_DOMAIN && n.op_type == "linalg_lu_factor_ex")
        .unwrap();
    assert_eq!(lu_node.output.len(), 3);
    assert_eq!(lu_node.output[2], "");

    #[cfg(feature = "session")]
    {
        let onnx_bytes = encode_model(&prog.to_onnx_model()).unwrap();
        let mut sess = InferenceSession::builder()
            .model_bytes(onnx_bytes)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        // Well-conditioned SPD matrix succeeds with all-zero synthesized info outputs.
        let spd = Tensor::from_f32(&[2, 2], &[4.0, 2.0, 2.0, 5.0]).unwrap();
        let ok_outs = sess.run(&[("a", &spd)]).unwrap();
        assert_eq!(read_i32(&ok_outs[1]), vec![0]);
        assert_eq!(read_i32(&ok_outs[3]), vec![0]);
        assert_eq!(read_i32(&ok_outs[6]), vec![0]);

        // Singular diag(1, 0) MUST fail at runtime even though `info` is live!
        let singular = Tensor::from_f32(&[2, 2], &[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(
            sess.run(&[("a", &singular)]).is_err(),
            "check_errors=True must fail on singular diag(1, 0) even with live info"
        );
    }
}

/// Item 3: `linalg_solve` broadcasts matrix RHS `B[3, 2]` against batched `A[2, 3, 3]` -> `[2, 3, 2]`
/// (not mistakenly treated as a vector RHS!), and rejects vector RHS when `left=False`.
#[test]
fn linalg_solve_broadcast_matrix_rhs_and_left_false_vector_rejection() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "x"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("a", 7, &[2, 3, 3]), ("b", 7, &[3, 2])],
        &["x"],
        nodes,
        vec![("x", 7, &[2, 3, 2])],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert_eq!(prog.graph.outputs().len(), 1);

    #[cfg(feature = "session")]
    {
        let a = Tensor::from_f32(
            &[2, 3, 3],
            &[
                2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 5.0, // diag(2, 4, 5)
                1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 4.0, // diag(1, 2, 4)
            ],
        )
        .unwrap();
        let b = Tensor::from_f32(&[3, 2], &[2.0, 4.0, 8.0, 12.0, 20.0, 40.0]).unwrap();
        let outs = run_cpu(&bytes, &ImportOptions::default(), &[("a", &a), ("b", &b)]);
        assert_eq!(outs[0].shape.as_slice(), &[2, 3, 2]);
        assert_close(
            &outs[0].to_vec_f32(),
            &[
                1.0, 2.0, 2.0, 3.0, 4.0, 8.0, // batch 0
                2.0, 4.0, 4.0, 6.0, 5.0, 10.0, // batch 1
            ],
            1e-5,
        );
    }

    // Vector RHS with left=False must be rejected cleanly.
    let bad_nodes = json!([
        {
            "target": "torch.ops.aten.linalg_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "x"}}],
            "metadata": {}
        }
    ]);
    let bad_bytes = build_stateless_pt2(
        &[("a", 7, &[3, 3]), ("b", 7, &[3])],
        &["x"],
        bad_nodes,
        vec![("x", 7, &[3])],
    );
    assert!(import_pt2_bytes(&bad_bytes, &ImportOptions::default()).is_err());
}

/// Items 5, 6, 13: polymorphic `Float64` portable `FunctionProto`s, ignored triangles (`upper=True`
/// Cholesky & `NaN`-filled ignored triangle in `solve_triangular`), and empty matrices `[2, 0, 0]`.
#[cfg(feature = "session")]
#[test]
fn portable_functions_float64_ignored_triangles_and_empty_matrices() {
    // Part A: Float64 portable inlined parity + ignored-triangle tests!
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
                {"name": "self", "arg": {"as_tensor": {"name": "chol_in"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": true}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "chol_u"}},
                {"as_tensor": {"name": "chol_info"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve_triangular.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "tri_a"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "tri_b"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": true}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1},
                {"name": "unitriangular", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "tri_x"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_factor_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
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
                {"name": "B", "arg": {"as_tensor": {"name": "tri_b"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1},
                {"name": "adjoint", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "lu_x"}}],
            "metadata": {}
        }
    ]);
    // dtype 8 = Float64
    let bytes = build_stateless_pt2(
        &[
            ("a", 8, &[2, 2]),
            ("chol_in", 8, &[2, 2]),
            ("tri_a", 8, &[2, 2]),
            ("tri_b", 8, &[2, 1]),
        ],
        &["a_inv", "chol_u", "chol_info", "tri_x", "lu_x"],
        nodes,
        vec![
            ("a_inv", 8, &[2, 2]),
            ("chol_u", 8, &[2, 2]),
            ("chol_info", 4, &[]),
            ("tri_x", 8, &[2, 1]),
            ("lu", 8, &[2, 2]),
            ("piv", 4, &[2]),
            ("lu_info", 4, &[]),
            ("lu_x", 8, &[2, 1]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    let onnx_bytes = encode_model(&prog.to_onnx_model()).unwrap();
    let (inlined_ir, inlined_weights) = load_model_bytes_with_weights(
        &onnx_bytes,
        std::path::Path::new("."),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();

    let mut fast_sess = InferenceSession::builder()
        .model_bytes(onnx_bytes)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let mut port_sess = InferenceSession::builder()
        .model_graph(inlined_ir, inlined_weights)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let mk_f64 = |shape: &[usize], vals: &[f64]| -> Tensor {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Tensor::from_raw(onnx_runtime_ir::DataType::Float64, shape.to_vec(), &bytes).unwrap()
    };
    let a = mk_f64(&[2, 2], &[4.0, 1.0, 2.0, 3.0]);
    // Upper triangle is SPD [[4, 2], [2, 4]], lower triangle has poison 20.0 -> must be ignored!
    let chol_in = mk_f64(&[2, 2], &[4.0, 2.0, 20.0, 4.0]);
    // Upper unitriangular with NaN on diagonal & lower triangle -> [[1, 2], [0, 1]] X = [[1], [1]] => [[-1], [1]]
    let tri_a = mk_f64(&[2, 2], &[f64::NAN, 2.0, f64::NAN, f64::NAN]);
    let tri_b = mk_f64(&[2, 1], &[1.0, 1.0]);

    let fast_outs = fast_sess
        .run(&[
            ("a", &a),
            ("chol_in", &chol_in),
            ("tri_a", &tri_a),
            ("tri_b", &tri_b),
        ])
        .unwrap();
    let port_outs = port_sess
        .run(&[
            ("a", &a),
            ("chol_in", &chol_in),
            ("tri_a", &tri_a),
            ("tri_b", &tri_b),
        ])
        .unwrap();

    let read_f64 = |t: &Tensor| -> Vec<f64> {
        t.as_bytes()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    assert_eq!(read_i32(&port_outs[2]), vec![0]);
    assert_eq!(read_i32(&fast_outs[2]), vec![0]);
    for idx in [0usize, 1, 3, 4] {
        assert_eq!(port_outs[idx].dtype, onnx_runtime_ir::DataType::Float64);
        assert_eq!(fast_outs[idx].dtype, onnx_runtime_ir::DataType::Float64);
        let p = read_f64(&port_outs[idx]);
        let f = read_f64(&fast_outs[idx]);
        assert_eq!(p.len(), f.len());
        // Cholesky uses ONNX `Sqrt` (whose CPU EP kernel evaluates in f32 precision); all other
        // ops match to < 1e-10 in f64.
        let tol = if idx == 1 { 1e-6 } else { 1e-10 };
        for (i, (pv, fv)) in p.iter().zip(f.iter()).enumerate() {
            assert!(
                (pv - fv).abs() < tol,
                "f64 mismatch out[{idx}][{i}]: portable={pv} fast={fv}"
            );
        }
    }
    let tri_x_vals = read_f64(&port_outs[3]);
    assert!((tri_x_vals[0] - (-1.0)).abs() < 1e-12 && (tri_x_vals[1] - 1.0).abs() < 1e-12);

    // Part B: Empty [2, 0, 0] batched matrices in portable inlined functions!
    let empty_nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "e"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "e_inv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "e_l"}},
                {"as_tensor": {"name": "e_ci"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve_triangular.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1},
                {"name": "unitriangular", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "e_tri"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_factor_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "e_lu"}},
                {"as_tensor": {"name": "e_piv"}},
                {"as_tensor": {"name": "e_li"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_solve.default",
            "inputs": [
                {"name": "LU", "arg": {"as_tensor": {"name": "e_lu"}}, "kind": 1},
                {"name": "pivots", "arg": {"as_tensor": {"name": "e_piv"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1},
                {"name": "adjoint", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "e_ls"}}],
            "metadata": {}
        }
    ]);
    let empty_bytes = build_stateless_pt2(
        &[("e", 7, &[2, 0, 0])],
        &["e_inv", "e_l", "e_ci", "e_tri", "e_ls"],
        empty_nodes,
        vec![
            ("e_inv", 7, &[2, 0, 0]),
            ("e_l", 7, &[2, 0, 0]),
            ("e_ci", 4, &[2]),
            ("e_tri", 7, &[2, 0, 0]),
            ("e_lu", 7, &[2, 0, 0]),
            ("e_piv", 4, &[2, 0]),
            ("e_li", 4, &[2]),
            ("e_ls", 7, &[2, 0, 0]),
        ],
    );
    let empty_prog = import_pt2_bytes(&empty_bytes, &ImportOptions::default()).unwrap();
    let empty_onnx = encode_model(&empty_prog.to_onnx_model()).unwrap();
    let (empty_ir, empty_w) = load_model_bytes_with_weights(
        &empty_onnx,
        std::path::Path::new("."),
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut empty_sess = InferenceSession::builder()
        .model_graph(empty_ir, empty_w)
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let e_in = Tensor::from_f32(&[2, 0, 0], &[]).unwrap();
    let e_outs = empty_sess.run(&[("e", &e_in)]).unwrap();
    assert_eq!(e_outs[0].shape.as_slice(), &[2, 0, 0]);
    assert_eq!(e_outs[1].shape.as_slice(), &[2, 0, 0]);
    assert_eq!(read_i32(&e_outs[2]), vec![0, 0]);
    assert_eq!(e_outs[3].shape.as_slice(), &[2, 0, 0]);
    assert_eq!(e_outs[4].shape.as_slice(), &[2, 0, 0]);
}

/// Items 7, 8, 9, 10, 11: Hermitian `pinv`/`matrix_rank` + tolerance overloads, `lstsq` drivers,
/// `linalg_cond.p_str` & singular `+inf`, disabled factor `[0]` shapes, and `_linalg_slogdet` aux rejection.
#[test]
fn linalg_derived_edge_cases_hermitian_lstsq_cond_disabled_factors_and_slogdet() {
    // Item 11: `_linalg_slogdet` rejects live auxiliary LU / pivots slots (2 and 3).
    let bad_slogdet = build_stateless_pt2(
        &[("a", 7, &[2, 2])],
        &["s", "l", "lu"],
        json!([{
            "target": "torch.ops.aten._linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [
                {"as_tensor": {"name": "s"}},
                {"as_tensor": {"name": "l"}},
                {"as_tensor": {"name": "lu"}},
                {"as_tensor": {"name": "piv"}}
            ],
            "metadata": {}
        }]),
        vec![
            ("s", 7, &[]),
            ("l", 7, &[]),
            ("lu", 7, &[2, 2]),
            ("piv", 4, &[2]),
        ],
    );
    assert!(import_pt2_bytes(&bad_slogdet, &ImportOptions::default()).is_err());

    // Item 8: `lstsq(driver="gels")` rejected cleanly.
    let bad_lstsq = build_stateless_pt2(
        &[("a", 7, &[3, 2]), ("b", 7, &[3])],
        &["sol"],
        json!([{
            "target": "torch.ops.aten.linalg_lstsq.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "b", "arg": {"as_tensor": {"name": "b"}}, "kind": 1},
                {"name": "driver", "arg": {"as_string": "gels"}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "sol"}},
                {"as_tensor": {"name": "res"}},
                {"as_tensor": {"name": "rk"}},
                {"as_tensor": {"name": "sv"}}
            ],
            "metadata": {}
        }]),
        vec![
            ("sol", 7, &[2]),
            ("res", 7, &[0]),
            ("rk", 5, &[]),
            ("sv", 7, &[0]),
        ],
    );
    assert!(import_pt2_bytes(&bad_lstsq, &ImportOptions::default()).is_err());

    #[cfg(feature = "session")]
    {
        let nodes = json!([
            // Item 7: Hermitian matrix_rank & pinv on [[1, 8], [1, 1]] (lower triangle = [[1, 1], [1, 1]], rank 1!)
            {
                "target": "torch.ops.aten.linalg_matrix_rank.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "hmat"}}, "kind": 1},
                    {"name": "hermitian", "arg": {"as_bool": true}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "h_rank"}}],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.linalg_pinv.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "hmat"}}, "kind": 1},
                    {"name": "hermitian", "arg": {"as_bool": true}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "h_pinv"}}],
                "metadata": {}
            },
            // Item 7: modern atol=0.0 preserves default rtol (diag(1, 1e-10) -> rank 1),
            // whereas legacy tol_tensor=0.0 keeps zero tolerance (rank 2)!
            {
                "target": "torch.ops.aten.linalg_matrix_rank.atol_rtol_float",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "tiny_diag"}}, "kind": 1},
                    {"name": "atol", "arg": {"as_float": 0.0}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "rank_atol0"}}],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.linalg_matrix_rank.tol_tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "tiny_diag"}}, "kind": 1},
                    {"name": "tol", "arg": {"as_tensor": {"name": "zero_tol"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "rank_tol0"}}],
                "metadata": {}
            },
            // Item 8: lstsq driver=None ("gelsy") -> empty [0] residuals & singular_values;
            // rank-deficient gelsd -> empty [0] residuals!
            {
                "target": "torch.ops.aten.linalg_lstsq.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ls_a"}}, "kind": 1},
                    {"name": "b", "arg": {"as_tensor": {"name": "ls_b"}}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "gelsy_sol"}},
                    {"as_tensor": {"name": "gelsy_res"}},
                    {"as_tensor": {"name": "gelsy_rk"}},
                    {"as_tensor": {"name": "gelsy_sv"}}
                ],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.linalg_lstsq.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ls_def_a"}}, "kind": 1},
                    {"name": "b", "arg": {"as_tensor": {"name": "ls_b"}}, "kind": 1},
                    {"name": "driver", "arg": {"as_string": "gelsd"}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "def_sol"}},
                    {"as_tensor": {"name": "def_res"}},
                    {"as_tensor": {"name": "def_rk"}},
                    {"as_tensor": {"name": "def_sv"}}
                ],
                "metadata": {}
            },
            // Item 9: cond.p_str ("fro", "nuc") on diag(2, 4) and singular diag(1, 0) -> +inf!
            {
                "target": "torch.ops.aten.linalg_cond.p_str",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "d24"}}, "kind": 1},
                    {"name": "p", "arg": {"as_string": "nuc"}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "cond_nuc"}}],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.linalg_cond.p_str",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "sing2"}}, "kind": 1},
                    {"name": "p", "arg": {"as_string": "fro"}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "cond_fro_sing"}}],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.linalg_cond.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "sing2"}}, "kind": 1},
                    {"name": "p", "arg": {"as_float": 1.0}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "cond_1_sing"}}],
                "metadata": {}
            },
            // Item 10: disabled factor [0] shapes for qr(mode="r"), _linalg_svd(compute_uv=False), _linalg_eigh(compute_v=False)
            {
                "target": "torch.ops.aten.linalg_qr.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ls_a"}}, "kind": 1},
                    {"name": "mode", "arg": {"as_string": "r"}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "qr_q_empty"}},
                    {"as_tensor": {"name": "qr_r"}}
                ],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten._linalg_svd.default",
                "inputs": [
                    {"name": "A", "arg": {"as_tensor": {"name": "ls_a"}}, "kind": 1},
                    {"name": "full_matrices", "arg": {"as_bool": false}, "kind": 1},
                    {"name": "compute_uv", "arg": {"as_bool": false}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "svd_u_empty"}},
                    {"as_tensor": {"name": "svd_s"}},
                    {"as_tensor": {"name": "svd_vh_empty"}}
                ],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten._linalg_eigh.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "d24"}}, "kind": 1},
                    {"name": "UPLO", "arg": {"as_string": "L"}, "kind": 1},
                    {"name": "compute_v", "arg": {"as_bool": false}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "eigh_w"}},
                    {"as_tensor": {"name": "eigh_v_empty"}}
                ],
                "metadata": {}
            }
        ]);
        let bytes = build_stateless_pt2(
            &[
                ("hmat", 7, &[2, 2]),
                ("tiny_diag", 7, &[2, 2]),
                ("zero_tol", 7, &[]),
                ("ls_a", 7, &[4, 2]),
                ("ls_def_a", 7, &[4, 2]),
                ("ls_b", 7, &[4]),
                ("d24", 7, &[2, 2]),
                ("sing2", 7, &[2, 2]),
            ],
            &[
                "h_rank",
                "h_pinv",
                "rank_atol0",
                "rank_tol0",
                "gelsy_res",
                "gelsy_sv",
                "def_res",
                "cond_nuc",
                "cond_fro_sing",
                "cond_1_sing",
                "qr_q_empty",
                "svd_u_empty",
                "svd_vh_empty",
                "eigh_v_empty",
            ],
            nodes,
            vec![
                ("h_rank", 5, &[]),
                ("h_pinv", 7, &[2, 2]),
                ("rank_atol0", 5, &[]),
                ("rank_tol0", 5, &[]),
                ("gelsy_sol", 7, &[2]),
                ("gelsy_res", 7, &[0]),
                ("gelsy_rk", 5, &[]),
                ("gelsy_sv", 7, &[0]),
                ("def_sol", 7, &[2]),
                ("def_res", 7, &[0]),
                ("def_rk", 5, &[]),
                ("def_sv", 7, &[2]),
                ("cond_nuc", 7, &[]),
                ("cond_fro_sing", 7, &[]),
                ("cond_1_sing", 7, &[]),
                ("qr_q_empty", 7, &[0]),
                ("qr_r", 7, &[2, 2]),
                ("svd_u_empty", 7, &[0]),
                ("svd_s", 7, &[2]),
                ("svd_vh_empty", 7, &[0]),
                ("eigh_w", 7, &[2]),
                ("eigh_v_empty", 7, &[0]),
            ],
        );

        let hmat = Tensor::from_f32(&[2, 2], &[1.0, 8.0, 1.0, 1.0]).unwrap();
        let tiny_diag = Tensor::from_f32(&[2, 2], &[1.0, 0.0, 0.0, 1e-10]).unwrap();
        let zero_tol = Tensor::from_f32(&[], &[0.0]).unwrap();
        let ls_a = Tensor::from_f32(&[4, 2], &[0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0]).unwrap();
        let ls_def_a =
            Tensor::from_f32(&[4, 2], &[1.0, 2.0, 2.0, 4.0, 3.0, 6.0, 4.0, 8.0]).unwrap();
        let ls_b = Tensor::from_f32(&[4], &[1.0, 3.0, 5.0, 7.0]).unwrap();
        let d24 = Tensor::from_f32(&[2, 2], &[2.0, 0.0, 0.0, 4.0]).unwrap();
        let sing2 = Tensor::from_f32(&[2, 2], &[1.0, 0.0, 0.0, 0.0]).unwrap();

        let outs = run_cpu(
            &bytes,
            &ImportOptions::default(),
            &[
                ("hmat", &hmat),
                ("tiny_diag", &tiny_diag),
                ("zero_tol", &zero_tol),
                ("ls_a", &ls_a),
                ("ls_def_a", &ls_def_a),
                ("ls_b", &ls_b),
                ("d24", &d24),
                ("sing2", &sing2),
            ],
        );
        let read_i64 = |t: &Tensor| -> Vec<i64> {
            t.as_bytes()
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        assert_eq!(read_i64(&outs[0]), vec![1]); // hermitian [[1,1],[1,1]] has rank 1
        assert_close(&outs[1].to_vec_f32(), &[0.25, 0.25, 0.25, 0.25], 1e-5); // pinv([[1,1],[1,1]])
        assert_eq!(read_i64(&outs[2]), vec![1]); // atol=0 keeps default rtol
        assert_eq!(read_i64(&outs[3]), vec![2]); // legacy tol=0 keeps zero tol
        assert_eq!(outs[4].shape.as_slice(), &[0]); // gelsy residuals empty
        assert_eq!(outs[5].shape.as_slice(), &[0]); // gelsy singular_values empty
        assert_eq!(outs[6].shape.as_slice(), &[0]); // rank-deficient gelsd residuals empty
        // cond("nuc") on diag(2, 4) = (2 + 4) * (1/2 + 1/4) = 6 * 0.75 = 4.5
        assert_close(&outs[7].to_vec_f32(), &[4.5], 1e-5);
        assert!(
            outs[8].to_vec_f32()[0].is_infinite() && outs[8].to_vec_f32()[0].is_sign_positive()
        );
        assert!(
            outs[9].to_vec_f32()[0].is_infinite() && outs[9].to_vec_f32()[0].is_sign_positive()
        );
        assert_eq!(outs[10].shape.as_slice(), &[0]); // qr(mode="r") Q
        assert_eq!(outs[11].shape.as_slice(), &[0]); // _linalg_svd(compute_uv=False) U
        assert_eq!(outs[12].shape.as_slice(), &[0]); // _linalg_svd(compute_uv=False) Vh
        assert_eq!(outs[13].shape.as_slice(), &[0]); // _linalg_eigh(compute_v=False) V
    }
}

/// Item 12: nested `cond` subgraph calling `linalg_inv` hoists its portable `FunctionProto` up into
/// the root `graph.model_functions` and executes accurately both direct and inlined.
#[test]
fn linalg_inside_cond_hoists_model_functions() {
    let then_graph = json!({
        "inputs": [{"as_tensor": {"name": "x"}}],
        "outputs": [{"as_tensor": {"name": "y"}}],
        "nodes": [{
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }],
        "tensor_values": {
            "x": {"dtype": 7, "sizes": [{"as_int": 2}, {"as_int": 2}], "requires_grad": false, "device": {"type": "cpu"}},
            "y": {"dtype": 7, "sizes": [{"as_int": 2}, {"as_int": 2}], "requires_grad": false, "device": {"type": "cpu"}}
        }
    });
    let else_graph = json!({
        "inputs": [{"as_tensor": {"name": "x"}}],
        "outputs": [{"as_tensor": {"name": "y"}}],
        "nodes": [{
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }],
        "tensor_values": {
            "x": {"dtype": 7, "sizes": [{"as_int": 2}, {"as_int": 2}], "requires_grad": false, "device": {"type": "cpu"}},
            "y": {"dtype": 7, "sizes": [{"as_int": 2}, {"as_int": 2}], "requires_grad": false, "device": {"type": "cpu"}}
        }
    });
    let nodes = json!([{
        "target": "torch.ops.higher_order.cond",
        "inputs": [
            {"name": "pred", "arg": {"as_tensor": {"name": "pred"}}, "kind": 1},
            {"name": "true_fn", "arg": {"as_graph": {"name": "true_branch", "graph": then_graph}}, "kind": 1},
            {"name": "false_fn", "arg": {"as_graph": {"name": "false_branch", "graph": else_graph}}, "kind": 1},
            {"name": "operands", "arg": {"as_tensors": [{"name": "a"}]}, "kind": 1}
        ],
        "outputs": [{"as_tensor": {"name": "out"}}],
        "metadata": {}
    }]);
    let bytes = build_stateless_pt2(
        &[("pred", 12, &[]), ("a", 7, &[2, 2])],
        &["out"],
        nodes,
        vec![("out", 7, &[2, 2])],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(
        prog.graph
            .model_functions
            .contains_key(&ModelFunctionKey::new(TORCH_ATEN_DOMAIN, "linalg_inv", "")),
        "linalg_inv FunctionProto must be hoisted from cond branch into root graph.model_functions"
    );

    #[cfg(feature = "session")]
    {
        let onnx_bytes = encode_model(&prog.to_onnx_model()).unwrap();
        let (inlined_ir, inlined_w) = load_model_bytes_with_weights(
            &onnx_bytes,
            std::path::Path::new("."),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        let mut sess = InferenceSession::builder()
            .model_graph(inlined_ir, inlined_w)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let pred_t = Tensor::from_raw(onnx_runtime_ir::DataType::Bool, vec![], &[1u8]).unwrap();
        let a = Tensor::from_f32(&[2, 2], &[2.0, 0.0, 0.0, 4.0]).unwrap();
        let outs = sess.run(&[("pred", &pred_t), ("a", &a)]).unwrap();
        assert_close(&outs[0].to_vec_f32(), &[0.5, 0.0, 0.0, 0.25], 1e-5);
    }
}

/// Item 14: complex literals infer `Float64` component precision from FX `ComplexDouble` metadata,
/// and complex `add`/`sub` support complex `alpha` (e.g. `alpha = 1j`).
#[test]
fn complex_literal_fx_precision_and_complex_alpha() {
    let nodes = json!([
        // aten.full with AsComplex and no explicit dtype, FX output is ComplexDouble (10) -> Float64 storage!
        {
            "target": "torch.ops.aten.full.default",
            "inputs": [
                {"name": "size", "arg": {"as_ints": [2]}, "kind": 1},
                {"name": "fill_value", "arg": {"as_complex": {"real": 1.25, "imag": -0.5}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "c_full"}}],
            "metadata": {}
        },
        // aten.add.Tensor with complex alpha=1j: (1+2i) + (1i)*(3+4i) = (1+2i) + (-4+3i) = (-3+5i)
        {
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z1"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "z2"}}, "kind": 1},
                {"name": "alpha", "arg": {"as_complex": {"real": 0.0, "imag": 1.0}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_add"}}],
            "metadata": {}
        }
    ]);
    // dtype 11 = ComplexDouble, dtype 10 = ComplexFloat
    let bytes = build_stateless_pt2(
        &[("z1", 10, &[1]), ("z2", 10, &[1])],
        &["c_full", "z_add"],
        nodes,
        vec![("c_full", 11, &[2]), ("z_add", 10, &[1])],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    let out0 = prog.graph.outputs()[0];
    assert_eq!(
        prog.graph.value(out0).dtype(),
        onnx_runtime_ir::DataType::Float64,
        "ComplexDouble aten.full literal must emit Float64 component storage"
    );

    #[cfg(feature = "session")]
    {
        let z1 = Tensor::from_f32(&[1, 2], &[1.0, 2.0]).unwrap();
        let z2 = Tensor::from_f32(&[1, 2], &[3.0, 4.0]).unwrap();
        let outs = run_cpu(
            &bytes,
            &ImportOptions::default(),
            &[("z1", &z1), ("z2", &z2)],
        );
        assert_eq!(outs[0].dtype, onnx_runtime_ir::DataType::Float64);
        assert_close(&outs[1].to_vec_f32(), &[-3.0, 5.0], 1e-5);
    }
}

/// Regressions for `info`-only `check_errors=True` DCE liveness, explicit real `dtype` on
/// complex `aten.full` literals, and `linalg_cond(zeros, p="nuc") == NaN`.
#[test]
fn linalg_info_only_dce_real_full_and_cond_nuc_zero() {
    // 1. info-only cholesky_ex(check_errors=True) with optimize=true
    let chol_info_only = build_stateless_pt2(
        &[("a", 7, &[2, 2])],
        &["chol_info"],
        json!([{
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "chol_l"}},
                {"as_tensor": {"name": "chol_info"}}
            ],
            "metadata": {}
        }]),
        vec![("chol_l", 7, &[2, 2]), ("chol_info", 4, &[])],
    );
    let chol_prog = import_pt2_bytes(
        &chol_info_only,
        &ImportOptions {
            optimize: true,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    assert!(
        has_op(&chol_prog.graph, TORCH_ATEN_DOMAIN, "linalg_cholesky_ex"),
        "DCE must keep checked linalg_cholesky_ex alive when only `info` is consumed"
    );

    // 2. torch.full((2,), 1+0j, dtype=torch.float32).relu() -> real [1.0, 1.0], NOT packed complex!
    let real_full = build_stateless_pt2(
        &[],
        &["y"],
        json!([
            {
                "target": "torch.ops.aten.full.default",
                "inputs": [
                    {"name": "size", "arg": {"as_ints": [2]}, "kind": 1},
                    {"name": "fill_value", "arg": {"as_complex": {"real": 1.0, "imag": 0.0}}, "kind": 1},
                    {"name": "dtype", "arg": {"as_scalar_type": 7}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "f"}}],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.relu.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "f"}}, "kind": 1}],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {}
            }
        ]),
        vec![("f", 7, &[2]), ("y", 7, &[2])],
    );
    let real_full_prog = import_pt2_bytes(&real_full, &ImportOptions::default()).unwrap();
    let y_out = real_full_prog.graph.outputs()[0];
    assert_eq!(
        real_full_prog.graph.value(y_out).dtype(),
        onnx_runtime_ir::DataType::Float32
    );

    // 3. linalg_cond(..., p="nuc") on zeros(2, 2) -> NaN, diag(1, 0) -> +inf
    let cond_nuc_bytes = build_stateless_pt2(
        &[("z", 7, &[2, 2]), ("s", 7, &[2, 2])],
        &["c_zero", "c_sing"],
        json!([
            {
                "target": "torch.ops.aten.linalg_cond.p_str",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "z"}}, "kind": 1},
                    {"name": "p", "arg": {"as_string": "nuc"}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "c_zero"}}],
                "metadata": {}
            },
            {
                "target": "torch.ops.aten.linalg_cond.p_str",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "s"}}, "kind": 1},
                    {"name": "p", "arg": {"as_string": "nuc"}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "c_sing"}}],
                "metadata": {}
            }
        ]),
        vec![("c_zero", 7, &[]), ("c_sing", 7, &[])],
    );
    let cond_nuc_prog = import_pt2_bytes(&cond_nuc_bytes, &ImportOptions::default()).unwrap();
    assert_eq!(cond_nuc_prog.graph.outputs().len(), 2);

    #[cfg(feature = "session")]
    {
        // 1. info-only cholesky_ex(check_errors=True): fails on diag(1, 0), returns 0 on SPD.
        let chol_onnx = encode_model(&chol_prog.to_onnx_model()).unwrap();
        let mut chol_sess = InferenceSession::builder()
            .model_bytes(chol_onnx)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let spd = Tensor::from_f32(&[2, 2], &[4.0, 2.0, 2.0, 5.0]).unwrap();
        let ok_info = chol_sess.run(&[("a", &spd)]).unwrap();
        assert_eq!(read_i32(&ok_info[0]), vec![0]);
        let non_spd = Tensor::from_f32(&[2, 2], &[1.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(
            chol_sess.run(&[("a", &non_spd)]).is_err(),
            "info-only cholesky_ex(check_errors=True) must still error on diag(1, 0) with optimize=true"
        );

        // 2. torch.full((2,), 1+0j, dtype=torch.float32).relu() -> [1.0, 1.0] with shape [2]
        let rf_outs = run_cpu(&real_full, &ImportOptions::default(), &[]);
        assert_eq!(rf_outs[0].shape.as_slice(), &[2]);
        assert_close(&rf_outs[0].to_vec_f32(), &[1.0, 1.0], 1e-6);

        // 3. cond(zeros(2, 2), p="nuc") == NaN; cond(diag(1, 0), p="nuc") == +inf
        let z = Tensor::from_f32(&[2, 2], &[0.0, 0.0, 0.0, 0.0]).unwrap();
        let s = Tensor::from_f32(&[2, 2], &[1.0, 0.0, 0.0, 0.0]).unwrap();
        let cond_outs = run_cpu(
            &cond_nuc_bytes,
            &ImportOptions::default(),
            &[("z", &z), ("s", &s)],
        );
        assert!(
            cond_outs[0].to_vec_f32()[0].is_nan(),
            "cond(zeros(2, 2), p='nuc') must be NaN, got {}",
            cond_outs[0].to_vec_f32()[0]
        );
        let c_sing = cond_outs[1].to_vec_f32()[0];
        assert!(
            c_sing.is_infinite() && c_sing.is_sign_positive(),
            "cond(diag(1, 0), p='nuc') must be +inf, got {c_sing}"
        );
    }
}

#[test]
fn linalg_zero_int_attributes_serialize_explicit_wire_presence() {
    fn decode_varint(bytes: &[u8], cursor: &mut usize) -> u64 {
        let mut val = 0u64;
        let mut shift = 0u32;
        loop {
            let b = bytes[*cursor];
            *cursor += 1;
            val |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return val;
            }
            shift += 7;
        }
    }

    fn length_delimited_fields(msg: &[u8], wanted_field: u64) -> Vec<&[u8]> {
        let mut out = Vec::new();
        let mut cursor = 0;
        while cursor < msg.len() {
            let key = decode_varint(msg, &mut cursor);
            let field = key >> 3;
            match key & 7 {
                0 => {
                    decode_varint(msg, &mut cursor);
                }
                1 => cursor += 8,
                2 => {
                    let len = decode_varint(msg, &mut cursor) as usize;
                    let slice = &msg[cursor..cursor + len];
                    cursor += len;
                    if field == wanted_field {
                        out.push(slice);
                    }
                }
                5 => cursor += 4,
                wire => panic!("unexpected wire type {wire}"),
            }
        }
        out
    }

    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "chol_l"}}, {"as_tensor": {"name": "chol_info"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_factor_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": false}, "kind": 2}
            ],
            "outputs": [
                {"as_tensor": {"name": "lu"}},
                {"as_tensor": {"name": "piv"}},
                {"as_tensor": {"name": "lu_info"}}
            ],
            "metadata": {}
        }
    ]);
    let pt2 = build_stateless_pt2(
        &[("a", 7, &[2, 3, 3])],
        &["chol_l", "chol_info", "lu", "piv", "lu_info"],
        nodes,
        vec![
            ("chol_l", 7, &[2, 3, 3]),
            ("chol_info", 4, &[2]),
            ("lu", 7, &[2, 3, 3]),
            ("piv", 4, &[2, 3]),
            ("lu_info", 4, &[2]),
        ],
    );
    let prog = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    let onnx_model = prog.to_onnx_model();
    let proto = encode_model_proto(&onnx_model).unwrap();
    let wire = encode_model(&onnx_model).unwrap();

    // Verify decoded proto preserves Some(0) on call-site attributes and None on ref_attr_name.
    let graph = proto.graph.as_ref().unwrap();
    for (op, attr_name) in [
        ("linalg_cholesky_ex", "upper"),
        ("linalg_lu_factor_ex", "pivot"),
    ] {
        let node = graph
            .node
            .iter()
            .find(|n| n.domain == TORCH_ATEN_DOMAIN && n.op_type == op)
            .unwrap_or_else(|| panic!("missing {op} node"));
        let attr = node
            .attribute
            .iter()
            .find(|a| a.name == attr_name)
            .unwrap_or_else(|| panic!("missing {op}.{attr_name} attribute"));
        assert_eq!(attr.i, Some(0), "{op}.{attr_name} must be Some(0)");
    }
    for func in &proto.functions {
        for node in &func.node {
            for attr in &node.attribute {
                if !attr.ref_attr_name.is_empty() {
                    assert_eq!(
                        attr.i, None,
                        "ref_attr_name attribute {} in {} must not populate i",
                        attr.name, func.name
                    );
                }
            }
        }
    }

    // Verify raw wire bytes of the serialized ModelProto contain tag 0x18 0x00 (field 3 = 0)
    // inside both `upper` and `pivot` AttributeProto messages.
    let graph_wire = length_delimited_fields(&wire, 7)[0];
    let mut found = Vec::new();
    for node_wire in length_delimited_fields(graph_wire, 1) {
        for attr_wire in length_delimited_fields(node_wire, 5) {
            let name = length_delimited_fields(attr_wire, 1)
                .into_iter()
                .next()
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("");
            if matches!(name, "upper" | "pivot") {
                assert!(
                    attr_wire.windows(2).any(|w| w == [0x18, 0x00]),
                    "wire bytes for attribute {name:?} must contain tag 0x18 0x00: {attr_wire:02x?}"
                );
                found.push(name.to_string());
            }
        }
    }
    found.sort();
    assert_eq!(found, vec!["pivot".to_string(), "upper".to_string()]);
}

/// Complex64 (`ScalarType::ComplexFloat = 10`) direct and derived `pkg.torch.aten` linalg ops
/// execute end-to-end on CPU EP with exact PyTorch 2.15 parity.
#[test]
fn complex64_linalg_direct_and_derived_ops_execute_with_pytorch_parity() {
    let nodes = json!([
        // Direct ops: inv, inv_ex, cholesky_ex, cholesky_inverse, cholesky_solve,
        // solve_triangular (mixed complex L + real B!), lu_factor_ex, lu, lu_solve (adjoint=True),
        // solve (vector RHS!), qr (reduced + mode="r"), svdvals, eigh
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
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "a_inv_ex"}}, {"as_tensor": {"name": "a_inv_info"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "h"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "chol_l"}}, {"as_tensor": {"name": "chol_info"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cholesky_inverse.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "chol_inv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.cholesky_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "b_mat"}}, "kind": 1},
                {"name": "input2", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "chol_sol"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve_triangular.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "chol_l"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b_real"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1},
                {"name": "unitriangular", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "tri_mixed"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu_factor_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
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
                {"name": "B", "arg": {"as_tensor": {"name": "b_mat"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1},
                {"name": "adjoint", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "lu_adj_sol"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b_vec"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "solve_vec"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lu.default",
            "inputs": [
                {"name": "A", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "lu_p"}},
                {"as_tensor": {"name": "lu_l"}},
                {"as_tensor": {"name": "lu_u"}}
            ],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.matmul.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "lu_p"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "lu_l"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "pl"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.matmul.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "pl"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "lu_u"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "plu"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_qr.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "mode", "arg": {"as_string": "reduced"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "qr_q"}}, {"as_tensor": {"name": "qr_r"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.matmul.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "qr_q"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "qr_r"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "qr_recon"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_qr.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "mode", "arg": {"as_string": "r"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "qr_q_empty"}}, {"as_tensor": {"name": "qr_r_only"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_svdvals.default",
            "inputs": [{"name": "A", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_eigh.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "h"}}, "kind": 1},
                {"name": "UPLO", "arg": {"as_string": "L"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "eigh_w"}}, {"as_tensor": {"name": "eigh_v"}}],
            "metadata": {}
        },
        // Derived ops: slogdet (regular + singular), matrix_norm, pinv (general + hermitian),
        // matrix_rank, cond, lstsq
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sd_sign"}}, {"as_tensor": {"name": "sd_log"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a_sing"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sd_s_sign"}}, {"as_tensor": {"name": "sd_s_log"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.str_ord",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "ord", "arg": {"as_string": "fro"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "mn_fro"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.str_ord",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "ord", "arg": {"as_string": "nuc"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "mn_nuc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": 2.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "mn_2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": 1.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "mn_1"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": "Infinity"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "mn_inf"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_pinv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "pinv_a"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_pinv.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "h_dirty"}}, "kind": 1},
                {"name": "hermitian", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "pinv_herm"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_rank.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a_sing"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "rk_sing"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_rank.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "h_dirty"}}, "kind": 1},
                {"name": "hermitian", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "rk_herm"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "cond_2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.p_str",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "p", "arg": {"as_string": "fro"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "cond_fro"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.p_str",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "p", "arg": {"as_string": "nuc"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "cond_nuc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "p", "arg": {"as_float": 1.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "cond_1"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_lstsq.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a_rect"}}, "kind": 1},
                {"name": "b", "arg": {"as_tensor": {"name": "b_rect"}}, "kind": 1},
                {"name": "driver", "arg": {"as_string": "gelsd"}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "ls_sol"}},
                {"as_tensor": {"name": "ls_res"}},
                {"as_tensor": {"name": "ls_rk"}},
                {"as_tensor": {"name": "ls_sv"}}
            ],
            "metadata": {}
        }
    ]);

    let bytes = build_stateless_pt2(
        &[
            ("a", 10, &[2, 2]),
            ("h", 10, &[2, 2]),
            ("b_mat", 10, &[2, 2]),
            ("b_vec", 10, &[2]),
            ("b_real", 7, &[2, 2]),
            ("a_sing", 10, &[2, 2]),
            ("h_dirty", 10, &[2, 2]),
            ("a_rect", 10, &[3, 2]),
            ("b_rect", 10, &[3, 1]),
        ],
        &[
            "a_inv",
            "a_inv_info",
            "chol_l",
            "chol_inv",
            "chol_sol",
            "tri_mixed",
            "lu_adj_sol",
            "solve_vec",
            "plu",
            "qr_recon",
            "qr_q_empty",
            "sv",
            "eigh_w",
            "sd_sign",
            "sd_log",
            "sd_s_sign",
            "sd_s_log",
            "mn_fro",
            "mn_nuc",
            "mn_2",
            "mn_1",
            "mn_inf",
            "pinv_a",
            "pinv_herm",
            "rk_sing",
            "rk_herm",
            "cond_2",
            "cond_fro",
            "cond_nuc",
            "cond_1",
            "ls_sol",
            "ls_res",
            "ls_rk",
            "ls_sv",
        ],
        nodes,
        vec![
            ("a_inv", 10, &[2, 2]),
            ("a_inv_ex", 10, &[2, 2]),
            ("a_inv_info", 4, &[]),
            ("chol_l", 10, &[2, 2]),
            ("chol_info", 4, &[]),
            ("chol_inv", 10, &[2, 2]),
            ("chol_sol", 10, &[2, 2]),
            ("tri_mixed", 10, &[2, 2]),
            ("lu", 10, &[2, 2]),
            ("piv", 4, &[2]),
            ("lu_info", 4, &[]),
            ("lu_adj_sol", 10, &[2, 2]),
            ("solve_vec", 10, &[2]),
            ("lu_p", 10, &[2, 2]),
            ("lu_l", 10, &[2, 2]),
            ("lu_u", 10, &[2, 2]),
            ("pl", 10, &[2, 2]),
            ("plu", 10, &[2, 2]),
            ("qr_q", 10, &[2, 2]),
            ("qr_r", 10, &[2, 2]),
            ("qr_recon", 10, &[2, 2]),
            ("qr_q_empty", 10, &[0]),
            ("qr_r_only", 10, &[2, 2]),
            ("sv", 7, &[2]),
            ("eigh_w", 7, &[2]),
            ("eigh_v", 10, &[2, 2]),
            ("sd_sign", 10, &[]),
            ("sd_log", 7, &[]),
            ("sd_s_sign", 10, &[]),
            ("sd_s_log", 7, &[]),
            ("mn_fro", 7, &[]),
            ("mn_nuc", 7, &[]),
            ("mn_2", 7, &[]),
            ("mn_1", 7, &[]),
            ("mn_inf", 7, &[]),
            ("pinv_a", 10, &[2, 2]),
            ("pinv_herm", 10, &[2, 2]),
            ("rk_sing", 5, &[]),
            ("rk_herm", 5, &[]),
            ("cond_2", 7, &[]),
            ("cond_fro", 7, &[]),
            ("cond_nuc", 7, &[]),
            ("cond_1", 7, &[]),
            ("ls_sol", 10, &[2, 1]),
            ("ls_res", 7, &[1]),
            ("ls_rk", 5, &[]),
            ("ls_sv", 7, &[2]),
        ],
    );

    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    // All pkg.torch.aten nodes must stamp `complex = 1`, zero real-only FunctionProtos attached,
    // and zero `com.microsoft` ops emitted.
    assert!(prog.graph.model_functions.is_empty());
    assert!(
        !prog
            .graph
            .nodes()
            .iter()
            .any(|(_, n)| n.domain() == "com.microsoft")
    );
    assert!(
        prog.graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.domain() == TORCH_ATEN_DOMAIN)
            .all(|(_, n)| n.attr("complex").and_then(|a| a.as_int()) == Some(1))
    );

    #[cfg(feature = "session")]
    {
        let a_data = [2.0f32, 1.0, 1.0, -0.5, 0.5, 0.25, 3.0, -1.0];
        let a = Tensor::from_f32(&[2, 2, 2], &a_data).unwrap();
        let h = Tensor::from_f32(
            &[2, 2, 2],
            &[6.3125, 0.0, 2.75, -3.25, 2.75, 3.25, 12.25, 0.0],
        )
        .unwrap();
        let b_mat =
            Tensor::from_f32(&[2, 2, 2], &[1.0, 2.0, -0.5, 0.25, 0.75, -1.0, 2.0, 0.5]).unwrap();
        let b_vec = Tensor::from_f32(&[2, 2], &[1.0, 2.0, -0.5, 0.25]).unwrap();
        let b_real = Tensor::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let a_sing =
            Tensor::from_f32(&[2, 2, 2], &[1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0]).unwrap();
        let h_dirty =
            Tensor::from_f32(&[2, 2, 2], &[4.0, 0.0, 99.0, 99.0, 1.0, 2.0, 5.0, 0.0]).unwrap();
        let a_rect = Tensor::from_f32(
            &[3, 2, 2],
            &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, -1.0, 0.0, 1.0, 1.0, 0.5],
        )
        .unwrap();
        let b_rect = Tensor::from_f32(&[3, 1, 2], &[1.0, 0.0, 2.0, 1.0, 0.5, -0.5]).unwrap();

        let outs = run_cpu(
            &bytes,
            &ImportOptions::default(),
            &[
                ("a", &a),
                ("h", &h),
                ("b_mat", &b_mat),
                ("b_vec", &b_vec),
                ("b_real", &b_real),
                ("a_sing", &a_sing),
                ("h_dirty", &h_dirty),
                ("a_rect", &a_rect),
                ("b_rect", &b_rect),
            ],
        );

        let read_i64 = |t: &Tensor| -> Vec<i64> {
            t.as_bytes()
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };

        // 0: inv(a)
        assert_close(
            &outs[0].to_vec_f32(),
            &[
                0.435272, -0.225141, -0.141088, 0.100563, -0.082552, -0.026266, 0.330206, 0.105066,
            ],
            1e-4,
        );
        // 1: inv_ex info == 0
        assert_eq!(read_i32(&outs[1]), vec![0]);
        // 2: cholesky L
        assert_close(
            &outs[2].to_vec_f32(),
            &[2.512469, 0.0, 0.0, 0.0, 1.094541, 1.293548, 3.062468, 0.0],
            1e-4,
        );
        // 3: cholesky_inverse(L)
        assert_close(
            &outs[3].to_vec_f32(),
            &[
                0.206915, 0.0, -0.046450, 0.054896, -0.046450, -0.054896, 0.106624, 0.0,
            ],
            1e-4,
        );
        // 4: cholesky_solve(b_mat, L)
        assert_close(
            &outs[4].to_vec_f32(),
            &[
                0.226973, 0.501452, -0.223806, 0.138295, 0.143310, -0.254421, 0.250198, 0.069148,
            ],
            1e-4,
        );
        // 5: solve_triangular(L, real b_real)
        assert_close(
            &outs[5].to_vec_f32(),
            &[
                0.398015, 0.0, 0.796030, 0.0, 0.837350, -0.168117, 1.021631, -0.336233,
            ],
            1e-4,
        );
        // 6: lu_solve(adjoint=True)
        assert_close(
            &outs[6].to_vec_f32(),
            &[
                -0.050657, 1.197936, -0.452158, 0.007505, 0.202627, -0.791745, 0.808630, -0.030019,
            ],
            1e-4,
        );
        // 7: solve(a, b_vec) -> packed [2, 2]
        assert_eq!(outs[7].shape.as_slice(), &[2, 2]);
        assert_close(
            &outs[7].to_vec_f32(),
            &[0.930957, 0.559850, -0.221388, -0.161351],
            1e-4,
        );
        // 8: P @ L @ U == a
        assert_close(&outs[8].to_vec_f32(), &a_data, 1e-4);
        // 9: Q @ R == a
        assert_close(&outs[9].to_vec_f32(), &a_data, 1e-4);
        // 10: qr(mode="r") empty Q has packed complex shape [0, 2]
        assert_eq!(outs[10].shape.as_slice(), &[0, 2]);
        // 11: svdvals(a) -> REAL [2]
        assert_eq!(outs[11].shape.as_slice(), &[2]);
        assert_close(&outs[11].to_vec_f32(), &[3.670_352, 1.758_13], 1e-4);
        // 12: eigh eigenvalues -> REAL [2]
        assert_eq!(outs[12].shape.as_slice(), &[2]);
        assert_close(&outs[12].to_vec_f32(), &[4.091021, 14.471479], 1e-4);
        // 13-14: slogdet(a) -> complex unit sign [2], real logabsdet []
        assert_eq!(outs[13].shape.as_slice(), &[2]);
        assert_close(&outs[13].to_vec_f32(), &[0.987920, 0.154968], 1e-4);
        assert_close(&outs[14].to_vec_f32(), &[1.864538], 1e-4);
        // 15-16: slogdet(a_sing) -> sign = 0+0j, logabsdet = -inf
        assert_close(&outs[15].to_vec_f32(), &[0.0, 0.0], 1e-5);
        assert!(outs[16].to_vec_f32()[0].is_infinite() && outs[16].to_vec_f32()[0] < 0.0);
        // 17-21: matrix_norm (all REAL scalars)
        assert_close(&outs[17].to_vec_f32(), &[4.069705], 1e-4);
        assert_close(&outs[18].to_vec_f32(), &[5.428482], 1e-4);
        assert_close(&outs[19].to_vec_f32(), &[3.670352], 1e-4);
        assert_close(&outs[20].to_vec_f32(), &[4.280312], 1e-4);
        assert_close(&outs[21].to_vec_f32(), &[3.721295], 1e-4);
        // 22-23: pinv(a) & pinv(h_dirty, hermitian=True)
        assert_close(
            &outs[22].to_vec_f32(),
            &[
                0.435272, -0.225141, -0.141088, 0.100563, -0.082552, -0.026266, 0.330206, 0.105066,
            ],
            1e-4,
        );
        assert_close(
            &outs[23].to_vec_f32(),
            &[
                0.333333, 0.0, -0.066667, 0.133333, -0.066667, -0.133333, 0.266667, 0.0,
            ],
            1e-4,
        );
        // 24-25: matrix_rank (singular=1, hermitian=2)
        assert_eq!(read_i64(&outs[24]), vec![1]);
        assert_eq!(read_i64(&outs[25]), vec![2]);
        // 26-29: cond (2, fro, nuc, 1) -> all REAL
        assert_close(&outs[26].to_vec_f32(), &[2.087645], 1e-4);
        assert_close(&outs[27].to_vec_f32(), &[2.566653], 1e-4);
        assert_close(&outs[28].to_vec_f32(), &[4.566654], 1e-4);
        assert_close(&outs[29].to_vec_f32(), &[2.468373], 1e-4);
        // 30-33: lstsq (complex sol, REAL residuals, rank=2, REAL singular_values)
        assert_eq!(outs[30].shape.as_slice(), &[2, 1, 2]);
        assert_close(
            &outs[30].to_vec_f32(),
            &[-0.1, -0.442857, 0.457143, 0.571429],
            1e-4,
        );
        assert_eq!(outs[31].shape.as_slice(), &[1]);
        assert_close(&outs[31].to_vec_f32(), &[2.542857], 1e-4);
        assert_eq!(read_i64(&outs[32]), vec![2]);
        assert_eq!(outs[33].shape.as_slice(), &[2]);
        assert_close(&outs[33].to_vec_f32(), &[2.568_553, 1.628_66], 1e-4);
    }
}

/// Complex128 (`ScalarType::ComplexDouble = 11`) linalg ops preserve full Float64 precision.
#[cfg(feature = "session")]
#[test]
fn complex128_linalg_ops_execute_with_f64_precision() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "a_inv"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_eigvalsh.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "h"}}, "kind": 1},
                {"name": "UPLO", "arg": {"as_string": "L"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "eigh_w"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("a", 11, &[2, 2]), ("h", 11, &[2, 2])],
        &["a_inv", "eigh_w"],
        nodes,
        vec![("a_inv", 11, &[2, 2]), ("eigh_w", 8, &[2])],
    );
    let mk_f64 = |shape: &[usize], vals: &[f64]| -> Tensor {
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        Tensor::from_raw(onnx_runtime_ir::DataType::Float64, shape.to_vec(), &raw).unwrap()
    };
    let read_f64 = |t: &Tensor| -> Vec<f64> {
        t.as_bytes()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let a = mk_f64(&[2, 2, 2], &[2.0, 1.0, 1.0, -0.5, 0.5, 0.25, 3.0, -1.0]);
    let h = mk_f64(
        &[2, 2, 2],
        &[6.3125, 0.0, 2.75, -3.25, 2.75, 3.25, 12.25, 0.0],
    );
    let outs = run_cpu(&bytes, &ImportOptions::default(), &[("a", &a), ("h", &h)]);

    assert_eq!(outs[0].dtype, onnx_runtime_ir::DataType::Float64);
    assert_eq!(outs[0].shape.as_slice(), &[2, 2, 2]);
    let inv_got = read_f64(&outs[0]);
    let inv_exp = [
        0.435272045028,
        -0.225140712946,
        -0.141088180113,
        0.100562851782,
        -0.082551594747,
        -0.026266416510,
        0.330206378987,
        0.105065666041,
    ];
    for (g, e) in inv_got.iter().zip(inv_exp) {
        assert!((g - e).abs() < 1e-10, "complex128 inv mismatch: {g} vs {e}");
    }

    assert_eq!(outs[1].dtype, onnx_runtime_ir::DataType::Float64);
    assert_eq!(outs[1].shape.as_slice(), &[2]);
    let w_got = read_f64(&outs[1]);
    for (g, e) in w_got.iter().zip([4.091021049125, 14.471478950875]) {
        assert!(
            (g - e).abs() < 1e-10,
            "complex128 eigvalsh mismatch: {g} vs {e}"
        );
    }
}

/// Mixed real + complex graph: calling `linalg_inv` with both real (`complex=0`) and complex
/// (`complex=1`) prunes the real-only `linalg_inv` `FunctionProto` so serialization & reload
/// stay clean, while keeping the real-only `linalg_cholesky_ex` `FunctionProto` intact.
#[test]
fn mixed_real_and_complex_linalg_prunes_conflicting_function_proto_and_roundtrips() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a_real"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "inv_real"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a_cplx"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "inv_cplx"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cholesky_ex.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spd_real"}}, "kind": 1},
                {"name": "upper", "arg": {"as_bool": false}, "kind": 1},
                {"name": "check_errors", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "chol_l"}}, {"as_tensor": {"name": "chol_info"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("a_real", 7, &[2, 2]),
            ("a_cplx", 10, &[2, 2]),
            ("spd_real", 7, &[2, 2]),
        ],
        &["inv_real", "inv_cplx", "chol_l"],
        nodes,
        vec![
            ("inv_real", 7, &[2, 2]),
            ("inv_cplx", 10, &[2, 2]),
            ("chol_l", 7, &[2, 2]),
            ("chol_info", 4, &[]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(
        !prog
            .graph
            .model_functions
            .contains_key(&ModelFunctionKey::new(TORCH_ATEN_DOMAIN, "linalg_inv", "")),
        "real-only linalg_inv FunctionProto must be pruned when complex=1 call exists"
    );
    assert!(
        prog.graph
            .model_functions
            .contains_key(&ModelFunctionKey::new(
                TORCH_ATEN_DOMAIN,
                "linalg_cholesky_ex",
                ""
            )),
        "real-only linalg_cholesky_ex FunctionProto must remain attached"
    );

    let onnx_bytes = encode_model(&prog.to_onnx_model()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = InferenceSession::builder()
            .model_bytes(onnx_bytes)
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let a_real = Tensor::from_f32(&[2, 2], &[2.0, 0.0, 0.0, 4.0]).unwrap();
        let a_cplx =
            Tensor::from_f32(&[2, 2, 2], &[0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0]).unwrap();
        let spd_real = Tensor::from_f32(&[2, 2], &[4.0, 0.0, 0.0, 9.0]).unwrap();
        let outs = sess
            .run(&[
                ("a_real", &a_real),
                ("a_cplx", &a_cplx),
                ("spd_real", &spd_real),
            ])
            .unwrap();
        assert_close(&outs[0].to_vec_f32(), &[0.5, 0.0, 0.0, 0.25], 1e-5);
        // inv(diag(2i, 4)) == diag(-0.5i, 0.25)
        assert_close(
            &outs[1].to_vec_f32(),
            &[0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0],
            1e-5,
        );
        assert_close(&outs[2].to_vec_f32(), &[2.0, 0.0, 0.0, 3.0], 1e-5);
    }
    #[cfg(not(feature = "session"))]
    let _ = onnx_bytes;
}

/// Regression tests for complex linalg edge cases:
/// 1. Mixed real/complex `solve` (lifted real shape preserved for vector vs matrix RHS).
/// 2. `complex128 diag(2e-60, 1e-61)` native Float64 reductions (spectral norm, cond, matrix_rank).
/// 3. Exact complex `slogdet` pivot product on `-I_1024` (im == 0), `[[inf+0j]]` (NaN+NaN*j), `[0, 0]`.
/// 4. Scaled Frobenius norm & Frobenius `cond` on `complex64 [[1e20+1e20j]]` without overflow.
/// 5. Empty `[2, 0]` complex `linalg_lu` returns 2x2 complex identity `P`.
/// 6. Empty `[0, 0]` / `[2, 0, 0]` complex `linalg_cond` returns real zeros of batch shape.
/// 7. Negative `rcond=-1` in SVD `linalg_lstsq` normalizes to machine precision.
/// 8. Empty-batch `A[0, 3, 2], B[0, 3, 1]` `linalg_lstsq(driver="gelsd")` returns residuals `[0, 1]`.
/// 9. Dead complex `linalg_inv` eliminated by DCE preserves the real `linalg_inv` `FunctionProto`.
#[test]
fn complex_linalg_precision_empty_scaled_fro_slogdet_and_dce_reconciliation() {
    // Item 9: dead complex linalg_inv eliminated by DCE must NOT strip real linalg_inv FunctionProto!
    let dce_nodes = json!([
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a_cplx"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "dead_inv_cplx"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_inv.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a_real"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "live_inv_real"}}],
            "metadata": {}
        }
    ]);
    let dce_bytes = build_stateless_pt2(
        &[("a_cplx", 10, &[2, 2]), ("a_real", 7, &[2, 2])],
        &["live_inv_real"],
        dce_nodes,
        vec![
            ("dead_inv_cplx", 10, &[2, 2]),
            ("live_inv_real", 7, &[2, 2]),
        ],
    );
    let dce_prog = import_pt2_bytes(&dce_bytes, &ImportOptions::default()).unwrap();
    assert!(
        dce_prog
            .graph
            .model_functions
            .contains_key(&ModelFunctionKey::new(TORCH_ATEN_DOMAIN, "linalg_inv", "")),
        "post-DCE reconciliation must retain real linalg_inv FunctionProto when dead complex call is removed"
    );

    // Items 1, 3, 4, 5, 6, 7, 8 in one complex64 execution graph + Item 2 in a complex128 graph
    let c64_nodes = json!([
        // 1: mixed real A + complex vector B -> solve
        {
            "target": "torch.ops.aten.linalg_solve.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a_real"}}, "kind": 1},
                {"name": "B", "arg": {"as_tensor": {"name": "b_cvec"}}, "kind": 1},
                {"name": "left", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "sol_mixed_vec"}}],
            "metadata": {}
        },
        // 3a: slogdet(-I_1024) -> exact (1+0j, 0)
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "neg_eye_1024"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sd1024_sign"}}, {"as_tensor": {"name": "sd1024_log"}}],
            "metadata": {}
        },
        // 3b: slogdet([[inf+0j]]) -> (nan+nanj, +inf)
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "inf_mat"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sd_inf_sign"}}, {"as_tensor": {"name": "sd_inf_log"}}],
            "metadata": {}
        },
        // 3c: slogdet([0, 0]) -> (1+0j, 0)
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "empty_sq"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sd_e_sign"}}, {"as_tensor": {"name": "sd_e_log"}}],
            "metadata": {}
        },
        // 4: scaled Frobenius norm & cond on [[1e20+1e20j]]
        {
            "target": "torch.ops.aten.linalg_matrix_norm.str_ord",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "huge_1x1"}}, "kind": 1},
                {"name": "ord", "arg": {"as_string": "fro"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "huge_fro"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.p_str",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "huge_1x1"}}, "kind": 1},
                {"name": "p", "arg": {"as_string": "fro"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "huge_cond_fro"}}],
            "metadata": {}
        },
        // 5: empty [2, 0] complex linalg_lu -> P is 2x2 complex identity
        {
            "target": "torch.ops.aten.linalg_lu.default",
            "inputs": [
                {"name": "A", "arg": {"as_tensor": {"name": "empty_2x0"}}, "kind": 1},
                {"name": "pivot", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "lu_e_p"}},
                {"as_tensor": {"name": "lu_e_l"}},
                {"as_tensor": {"name": "lu_e_u"}}
            ],
            "metadata": {}
        },
        // 6: empty [2, 0, 0] complex linalg_cond for p=2, p="fro", p=1
        {
            "target": "torch.ops.aten.linalg_cond.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "empty_b2"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "cond_e2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.p_str",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "empty_b2"}}, "kind": 1},
                {"name": "p", "arg": {"as_string": "fro"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "cond_efro"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "empty_b2"}}, "kind": 1},
                {"name": "p", "arg": {"as_float": 1.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "cond_e1"}}],
            "metadata": {}
        },
        // 7: negative rcond=-1.0 in SVD lstsq(driver="gelsd") on rank-1 matrix
        {
            "target": "torch.ops.aten.linalg_lstsq.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ls_def_a"}}, "kind": 1},
                {"name": "b", "arg": {"as_tensor": {"name": "ls_def_b"}}, "kind": 1},
                {"name": "rcond", "arg": {"as_float": -1.0}, "kind": 1},
                {"name": "driver", "arg": {"as_string": "gelsd"}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "ls_neg_sol"}},
                {"as_tensor": {"name": "ls_neg_res"}},
                {"as_tensor": {"name": "ls_neg_rk"}},
                {"as_tensor": {"name": "ls_neg_sv"}}
            ],
            "metadata": {}
        },
        // 8: empty-batch [0, 3, 2] lstsq(driver="gelsd") returns residuals shape [0, 1]
        {
            "target": "torch.ops.aten.linalg_lstsq.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ls_eb_a"}}, "kind": 1},
                {"name": "b", "arg": {"as_tensor": {"name": "ls_eb_b"}}, "kind": 1},
                {"name": "driver", "arg": {"as_string": "gelsd"}, "kind": 1}
            ],
            "outputs": [
                {"as_tensor": {"name": "ls_eb_sol"}},
                {"as_tensor": {"name": "ls_eb_res"}},
                {"as_tensor": {"name": "ls_eb_rk"}},
                {"as_tensor": {"name": "ls_eb_sv"}}
            ],
            "metadata": {}
        }
    ]);
    let c64_bytes = build_stateless_pt2(
        &[
            ("a_real", 7, &[2, 2]),
            ("b_cvec", 10, &[2]),
            ("neg_eye_1024", 10, &[1024, 1024]),
            ("inf_mat", 10, &[1, 1]),
            ("empty_sq", 10, &[0, 0]),
            ("huge_1x1", 10, &[1, 1]),
            ("empty_2x0", 10, &[2, 0]),
            ("empty_b2", 10, &[2, 0, 0]),
            ("ls_def_a", 10, &[3, 2]),
            ("ls_def_b", 10, &[3, 1]),
            ("ls_eb_a", 10, &[0, 3, 2]),
            ("ls_eb_b", 10, &[0, 3, 1]),
        ],
        &[
            "sol_mixed_vec",
            "sd1024_sign",
            "sd1024_log",
            "sd_inf_sign",
            "sd_inf_log",
            "sd_e_sign",
            "sd_e_log",
            "huge_fro",
            "huge_cond_fro",
            "lu_e_p",
            "cond_e2",
            "cond_efro",
            "cond_e1",
            "ls_neg_sol",
            "ls_neg_rk",
            "ls_eb_res",
        ],
        c64_nodes,
        vec![
            ("sol_mixed_vec", 10, &[2]),
            ("sd1024_sign", 10, &[]),
            ("sd1024_log", 7, &[]),
            ("sd_inf_sign", 10, &[]),
            ("sd_inf_log", 7, &[]),
            ("sd_e_sign", 10, &[]),
            ("sd_e_log", 7, &[]),
            ("huge_fro", 7, &[]),
            ("huge_cond_fro", 7, &[]),
            ("lu_e_p", 10, &[2, 2]),
            ("lu_e_l", 10, &[2, 0]),
            ("lu_e_u", 10, &[0, 0]),
            ("cond_e2", 7, &[2]),
            ("cond_efro", 7, &[2]),
            ("cond_e1", 7, &[2]),
            ("ls_neg_sol", 10, &[2, 1]),
            ("ls_neg_res", 7, &[0]),
            ("ls_neg_rk", 5, &[]),
            ("ls_neg_sv", 7, &[2]),
            ("ls_eb_sol", 10, &[0, 2, 1]),
            ("ls_eb_res", 7, &[0, 1]),
            ("ls_eb_rk", 5, &[0]),
            ("ls_eb_sv", 7, &[0, 2]),
        ],
    );
    let c64_prog = import_pt2_bytes(&c64_bytes, &ImportOptions::default()).unwrap();
    assert_eq!(c64_prog.graph.outputs().len(), 16);

    // Item 2: complex128 diag(2e-60, 1e-61) spectral norm, cond, matrix_rank(rtol=0.25)
    let c128_nodes = json!([
        {
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "tiny"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": 2.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "tiny_n2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_cond.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "tiny"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "tiny_cond"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_matrix_rank.atol_rtol_float",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "tiny"}}, "kind": 1},
                {"name": "rtol", "arg": {"as_float": 0.25}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "tiny_rk"}}],
            "metadata": {}
        }
    ]);
    let c128_bytes = build_stateless_pt2(
        &[("tiny", 11, &[2, 2])],
        &["tiny_n2", "tiny_cond", "tiny_rk"],
        c128_nodes,
        vec![
            ("tiny_n2", 8, &[]),
            ("tiny_cond", 8, &[]),
            ("tiny_rk", 5, &[]),
        ],
    );
    let c128_prog = import_pt2_bytes(&c128_bytes, &ImportOptions::default()).unwrap();
    assert_eq!(c128_prog.graph.outputs().len(), 3);

    #[cfg(feature = "session")]
    {
        let read_i64 = |t: &Tensor| -> Vec<i64> {
            t.as_bytes()
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let read_f64 = |t: &Tensor| -> Vec<f64> {
            t.as_bytes()
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let mk_f64 = |shape: &[usize], vals: &[f64]| -> Tensor {
            let mut raw = Vec::with_capacity(vals.len() * 8);
            for &v in vals {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            Tensor::from_raw(onnx_runtime_ir::DataType::Float64, shape.to_vec(), &raw).unwrap()
        };

        // Run complex64 edge-case suite
        let a_real = Tensor::from_f32(&[2, 2], &[2.0, 0.0, 0.0, 4.0]).unwrap();
        let b_cvec = Tensor::from_f32(&[2, 2], &[2.0, 4.0, 8.0, -4.0]).unwrap();
        let mut neg_eye = vec![0.0f32; 1024 * 1024 * 2];
        for i in 0..1024 {
            neg_eye[(i * 1024 + i) * 2] = -1.0;
        }
        let neg_eye_1024 = Tensor::from_f32(&[1024, 1024, 2], &neg_eye).unwrap();
        let inf_mat = Tensor::from_f32(&[1, 1, 2], &[f32::INFINITY, 0.0]).unwrap();
        let empty_sq = Tensor::from_f32(&[0, 0, 2], &[]).unwrap();
        let huge_1x1 = Tensor::from_f32(&[1, 1, 2], &[1e20, 1e20]).unwrap();
        let empty_2x0 = Tensor::from_f32(&[2, 0, 2], &[]).unwrap();
        let empty_b2 = Tensor::from_f32(&[2, 0, 0, 2], &[]).unwrap();
        let ls_def_a = Tensor::from_f32(
            &[3, 2, 2],
            &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let ls_def_b = Tensor::from_f32(&[3, 1, 2], &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let ls_eb_a = Tensor::from_f32(&[0, 3, 2, 2], &[]).unwrap();
        let ls_eb_b = Tensor::from_f32(&[0, 3, 1, 2], &[]).unwrap();

        let outs = run_cpu(
            &c64_bytes,
            &ImportOptions::default(),
            &[
                ("a_real", &a_real),
                ("b_cvec", &b_cvec),
                ("neg_eye_1024", &neg_eye_1024),
                ("inf_mat", &inf_mat),
                ("empty_sq", &empty_sq),
                ("huge_1x1", &huge_1x1),
                ("empty_2x0", &empty_2x0),
                ("empty_b2", &empty_b2),
                ("ls_def_a", &ls_def_a),
                ("ls_def_b", &ls_def_b),
                ("ls_eb_a", &ls_eb_a),
                ("ls_eb_b", &ls_eb_b),
            ],
        );

        // 1: mixed real diag(2, 4) solve [2+4j, 8-4j] == [1+2j, 2-1j]
        assert_eq!(outs[0].shape.as_slice(), &[2, 2]);
        assert_close(&outs[0].to_vec_f32(), &[1.0, 2.0, 2.0, -1.0], 1e-5);
        // 3a: slogdet(-I_1024) == (1.0 + 0.0j, 0.0) with exact 0.0 imaginary part!
        let s1024 = outs[1].to_vec_f32();
        assert_eq!(s1024[0], 1.0);
        assert_eq!(
            s1024[1], 0.0,
            "imag part of slogdet(-I_1024) must be exact 0.0"
        );
        assert_close(&outs[2].to_vec_f32(), &[0.0], 1e-6);
        // 3b: slogdet([[inf+0j]]) == (nan+nanj, +inf)
        let sinf = outs[3].to_vec_f32();
        assert!(sinf[0].is_nan() && sinf[1].is_nan());
        assert!(outs[4].to_vec_f32()[0].is_infinite() && outs[4].to_vec_f32()[0] > 0.0);
        // 3c: slogdet([0, 0]) == (1+0j, 0.0)
        assert_close(&outs[5].to_vec_f32(), &[1.0, 0.0], 1e-6);
        assert_close(&outs[6].to_vec_f32(), &[0.0], 1e-6);
        // 4: scaled Frobenius norm & cond on [[1e20+1e20j]]
        let expected_fro = 1e20_f32 * std::f32::consts::SQRT_2;
        assert!((outs[7].to_vec_f32()[0] - expected_fro).abs() / expected_fro < 1e-5);
        assert_close(&outs[8].to_vec_f32(), &[1.0], 1e-5);
        // 5: linalg_lu([2, 0]) -> P is 2x2 complex identity
        assert_eq!(outs[9].shape.as_slice(), &[2, 2, 2]);
        assert_close(
            &outs[9].to_vec_f32(),
            &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            1e-6,
        );
        // 6: empty [2, 0, 0] cond returns [0.0, 0.0] across p=2, "fro", 1
        assert_close(&outs[10].to_vec_f32(), &[0.0, 0.0], 1e-6);
        assert_close(&outs[11].to_vec_f32(), &[0.0, 0.0], 1e-6);
        assert_close(&outs[12].to_vec_f32(), &[0.0, 0.0], 1e-6);
        // 7: negative rcond=-1.0 in gelsd returns rank 1 and finite solution [0.5-0.5j, 0+0j]
        assert_close(&outs[13].to_vec_f32(), &[0.5, -0.5, 0.0, 0.0], 1e-5);
        assert_eq!(read_i64(&outs[14]), vec![1]);
        // 8: empty-batch [0, 3, 2] lstsq(driver="gelsd") returns residuals of shape [0, 1]
        assert_eq!(outs[15].shape.as_slice(), &[0, 1]);

        // Run complex128 sub-f32-range suite
        let tiny = mk_f64(&[2, 2, 2], &[2e-60, 0.0, 0.0, 0.0, 0.0, 0.0, 1e-61, 0.0]);
        let outs128 = run_cpu(&c128_bytes, &ImportOptions::default(), &[("tiny", &tiny)]);
        let n2 = read_f64(&outs128[0])[0];
        let cond2 = read_f64(&outs128[1])[0];
        assert!(
            (n2 - 2e-60).abs() <= 1e-72,
            "complex128 spectral norm must preserve 2e-60, got {n2}"
        );
        assert!(
            (cond2 - 20.0).abs() < 1e-10,
            "complex128 cond must be 20.0, got {cond2}"
        );
        assert_eq!(read_i64(&outs128[2]), vec![1]);
    }
}
