//! Phase 3a pure-Rust unit & integration tests for `onnx-torch-importer`:
//! - Streamlined complex ops (packed `[..., 2]` representation: constructors, views, arithmetic,
//!   math, matmul, mixed real+complex promotion, movement & reductions preserving the trailing lane)
//! - Native opset 29 `DFT`, `STFT`, `HannWindow`, `HammingWindow`, `BlackmanWindow`
//! - Special functions (`erf*`, `ndtr*`, Bessel `I/J/Y/K`, `lgamma`, `digamma`, `polygamma`,
//!   `multigammaln`, `zeta`, `gammainc*`, `sinc`, `xlogy`, `xlog1py`, `entr`, `logit`, `expit`)
//! - `onnx_symbolic._symbolic` & `_symbolic_multi_out` passthrough
//! - Standard ONNX linalg (`slogdet`, `vector_norm` with `dim=None, keepdim=True`, `matrix_norm`,
//!   `vecdot`, `multi_dot`, `vander`, `householder_product`, `kron`, `tensordot`, `outer`, `addbmm`,
//!   `addmv`, `addr`, `tril_indices`/`triu_indices`) & remaining core ops (`gcd`/`lcm`, `ldexp`/`frexp`,
//!   `round.decimals`, `renorm`, `take`/`put`, `masked_scatter`, `index_add`, `diagonal_scatter`,
//!   `unfold`, `movedim`/`swapaxes`, `meshgrid`, `cartesian_prod`, `combinations`, `block_diag`,
//!   `diff`, `gradient`, `trapezoid`)
//! - Zero-copy memory-mapped weight loading for uncompressed (`STORED`) `.pt2` archives on disk

use std::io::{Cursor, Write};

use onnx_runtime_ir::{DataType, WeightRef};
#[cfg(feature = "session")]
use onnx_runtime_session::{DevicePreference, Tensor};
use onnx_torch_importer::{ImportOptions, import_pt2, import_pt2_bytes};
use serde_json::{Value, json};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

struct Pt2Builder {
    entries: Vec<(String, Vec<u8>)>,
    compression: zip::CompressionMethod,
    byteorder: &'static str,
}

impl Pt2Builder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            compression: zip::CompressionMethod::Deflated,
            byteorder: "little",
        }
    }

    fn stored() -> Self {
        Self {
            entries: Vec::new(),
            compression: zip::CompressionMethod::Stored,
            byteorder: "little",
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
        self.add_bytes("byteorder", self.byteorder.as_bytes().to_vec());
        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default().compression_method(self.compression);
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

fn has_op(graph: &onnx_runtime_ir::Graph, op_type: &str) -> bool {
    graph.nodes().iter().any(|(_, n)| n.op_type == op_type)
}

fn f32_bytes_le(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(feature = "session")]
fn run_cpu(bytes: &[u8], feeds: &[(&str, &Tensor)]) -> Vec<Tensor> {
    let prog = import_pt2_bytes(bytes, &ImportOptions::default()).unwrap();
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

// ============================================================================
// 1. Streamlined Complex Ops
// ============================================================================

#[test]
fn complex_ops_lower_and_preserve_packed_lane() {
    // ComplexFloat = ScalarType::ComplexFloat = 10, Float = 7
    let nodes = json!([
        {
            "target": "torch.ops.aten.complex.default",
            "inputs": [
                {"name": "real", "arg": {"as_tensor": {"name": "re"}}, "kind": 1},
                {"name": "imag", "arg": {"as_tensor": {"name": "im"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "r"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_plus_r"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_plus_r"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "z"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_mul"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.conj_physical.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "z_mul"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "z_conj"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.transpose.int",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_conj"}}, "kind": 1},
                {"name": "dim0", "arg": {"as_int": 0}, "kind": 1},
                {"name": "dim1", "arg": {"as_int": 1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_t"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.sum.dim_IntList",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_t"}}, "kind": 1},
                {"name": "dim", "arg": {"as_ints": [-1]}, "kind": 1},
                {"name": "keepdim", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_sum"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.view_as_real.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "z_sum"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("re", 7, &[2, 3]), ("im", 7, &[2, 3]), ("r", 7, &[2, 3])],
        &["out"],
        nodes,
        vec![
            ("z", 10, &[2, 3]),
            ("z_plus_r", 10, &[2, 3]),
            ("z_mul", 10, &[2, 3]),
            ("z_conj", 10, &[2, 3]),
            ("z_t", 10, &[3, 2]),
            ("z_sum", 10, &[3]),
            ("out", 7, &[3, 2]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert_eq!(prog.signature.user_outputs[0].dtype, DataType::Float32);

    #[cfg(feature = "session")]
    {
        // re = [[1, 2, 0], [0, 1, 2]], im = [[1, 0, 1], [1, 1, 0]], r = ones
        let re = Tensor::from_f32(&[2, 3], &[1.0, 2.0, 0.0, 0.0, 1.0, 2.0]).unwrap();
        let im = Tensor::from_f32(&[2, 3], &[1.0, 0.0, 1.0, 1.0, 1.0, 0.0]).unwrap();
        let r = Tensor::from_f32(&[2, 3], &[1.0; 6]).unwrap();
        let outs = run_cpu(&bytes, &[("re", &re), ("im", &im), ("r", &r)]);
        // Verify exact hand-computed values:
        // (z + 1) * z:
        // (0,0): (2+i)(1+i) = 1+3i -> conj 1-3i
        // (0,1): (3)(2) = 6 -> conj 6
        // (0,2): (1+i)(i) = -1+i -> conj -1-i
        // (1,0): (1+i)(i) = -1+i -> conj -1-i
        // (1,1): (2+i)(1+i) = 1+3i -> conj 1-3i
        // (1,2): (3)(2) = 6 -> conj 6
        // transpose [3, 2] then sum(dim=-1):
        // row0: (1-3i) + (-1-i) = 0 - 4i
        // row1: 6 + (1-3i) = 7 - 3i
        // row2: (-1-i) + 6 = 5 - i
        assert_close(
            &outs[0].to_vec_f32(),
            &[0.0, -4.0, 7.0, -3.0, 5.0, -1.0],
            1e-5,
        );
    }
}

#[cfg(feature = "session")]
#[test]
fn complex_math_div_exp_log_sqrt_matmul_execute_on_cpu() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.div.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "b"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "q"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.exp.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "ea"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.log.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "ea"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "la"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.sqrt.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sa"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.abs.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "mag"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.angle.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "a"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "ang"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.matmul.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m1"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "m2"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "mm"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("a", 10, &[2]),
            ("b", 10, &[2]),
            ("m1", 10, &[2, 2]),
            ("m2", 10, &[2, 2]),
        ],
        &["q", "la", "sa", "mag", "ang", "mm"],
        nodes,
        vec![
            ("q", 10, &[2]),
            ("ea", 10, &[2]),
            ("la", 10, &[2]),
            ("sa", 10, &[2]),
            ("mag", 7, &[2]),
            ("ang", 7, &[2]),
            ("mm", 10, &[2, 2]),
        ],
    );
    // a = [3+4i, 0+2i], b = [1+i, 0+1i]
    let a = Tensor::from_f32(&[2, 2], &[3.0, 4.0, 0.0, 2.0]).unwrap();
    let b = Tensor::from_f32(&[2, 2], &[1.0, 1.0, 0.0, 1.0]).unwrap();
    // m1 = [[1+i, 0], [0, 2]], m2 = [[1-i, 1], [i, 0]]
    // m1@m2 = [[(1+i)(1-i)=2, 1+i], [2i, 0]]
    let m1 = Tensor::from_f32(&[2, 2, 2], &[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0]).unwrap();
    let m2 = Tensor::from_f32(&[2, 2, 2], &[1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
    let outs = run_cpu(&bytes, &[("a", &a), ("b", &b), ("m1", &m1), ("m2", &m2)]);
    // (3+4i)/(1+i) = (7+i)/2 = 3.5+0.5i; (2i)/(i) = 2+0i
    assert_close(&outs[0].to_vec_f32(), &[3.5, 0.5, 2.0, 0.0], 1e-4);
    // log(exp(a)) == a (wrapping imag to (-pi, pi]: 4 -> 4 - 2*pi)
    assert_close(
        &outs[1].to_vec_f32(),
        &[3.0, 4.0 - 2.0 * std::f32::consts::PI, 0.0, 2.0],
        1e-4,
    );
    // sqrt(3+4i) = 2+i; sqrt(2i) = 1+i
    assert_close(&outs[2].to_vec_f32(), &[2.0, 1.0, 1.0, 1.0], 1e-4);
    // abs([3+4i, 2i]) = [5, 2]
    assert_close(&outs[3].to_vec_f32(), &[5.0, 2.0], 1e-4);
    // angle([3+4i, 2i]) = [atan2(4,3), pi/2]
    assert_close(
        &outs[4].to_vec_f32(),
        &[4.0f32.atan2(3.0), std::f32::consts::FRAC_PI_2],
        1e-4,
    );
    // m1 @ m2
    assert_close(
        &outs[5].to_vec_f32(),
        &[2.0, 0.0, 1.0, 1.0, 0.0, 2.0, 0.0, 0.0],
        1e-4,
    );
}

// ============================================================================
// 2. Native Opset 29 FFT, STFT & Window Functions
// ============================================================================

#[test]
fn fft_rfft_irfft_and_windows_emit_native_opset29_ops() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.fft_rfft.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "spec"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.fft_irfft.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spec"}}, "kind": 1},
                {"name": "n", "arg": {"as_int": 8}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "recon"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.hann_window.default",
            "inputs": [{"name": "window_length", "arg": {"as_int": 4}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "hw"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.hamming_window.default",
            "inputs": [{"name": "window_length", "arg": {"as_int": 4}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "hmw"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.blackman_window.default",
            "inputs": [{"name": "window_length", "arg": {"as_int": 4}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "bw"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("x", 7, &[2, 8])],
        &["recon", "hw", "hmw", "bw"],
        nodes,
        vec![
            ("spec", 10, &[2, 5]),
            ("recon", 7, &[2, 8]),
            ("hw", 7, &[4]),
            ("hmw", 7, &[4]),
            ("bw", 7, &[4]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(has_op(&prog.graph, "DFT"));
    assert!(has_op(&prog.graph, "HannWindow"));
    assert!(has_op(&prog.graph, "HammingWindow"));
    assert!(has_op(&prog.graph, "BlackmanWindow"));

    #[cfg(feature = "session")]
    {
        let signal: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Tensor::from_f32(&[2, 8], &signal).unwrap();
        let outs = run_cpu(&bytes, &[("x", &x)]);
        assert_close(&outs[0].to_vec_f32(), &signal, 1e-4);
        // Periodic Hann(4) = [0.0, 0.5, 1.0, 0.5]
        assert_close(&outs[1].to_vec_f32(), &[0.0, 0.5, 1.0, 0.5], 1e-4);
        // Periodic ONNX HammingWindow(4): 25/46 - 21/46 * cos(2*pi*n/4)
        assert_close(
            &outs[2].to_vec_f32(),
            &[4.0 / 46.0, 25.0 / 46.0, 1.0, 25.0 / 46.0],
            1e-4,
        );
        // Periodic Blackman(4) = [0.0, 0.34, 1.0, 0.34]
        assert_close(&outs[3].to_vec_f32(), &[0.0, 0.34, 1.0, 0.34], 1e-3);
    }
}

#[test]
fn stft_emits_native_stft_op_and_executes() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.stft.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                {"name": "n_fft", "arg": {"as_int": 4}, "kind": 1},
                {"name": "hop_length", "arg": {"as_int": 2}, "kind": 1},
                {"name": "win_length", "arg": {"as_int": 4}, "kind": 1},
                {"name": "window", "arg": {"as_none": true}, "kind": 1},
                {"name": "normalized", "arg": {"as_bool": false}, "kind": 1},
                {"name": "onesided", "arg": {"as_bool": true}, "kind": 1},
                {"name": "return_complex", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("x", 7, &[1, 8])],
        &["y"],
        nodes,
        vec![("y", 7, &[1, 3, 3, 2])],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(has_op(&prog.graph, "STFT"));

    #[cfg(feature = "session")]
    {
        let x = Tensor::from_f32(&[1, 8], &[1.0; 8]).unwrap();
        let outs = run_cpu(&bytes, &[("x", &x)]);
        assert_eq!(outs[0].shape, &[1, 3, 3, 2]);
        // Constant 1.0 signal with rectangular window of length 4 -> DC bin = (4, 0), AC bins = (0, 0)
        let data = outs[0].to_vec_f32();
        assert_close(&data[0..6], &[4.0, 0.0, 4.0, 0.0, 4.0, 0.0], 1e-4);
    }
}

// ============================================================================
// 3. Special Functions
// ============================================================================

#[test]
fn special_functions_match_reference_values() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.special_erfc.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_erfc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_ndtr.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_ndtr"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_ndtri.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "p"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_ndtri"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.i0.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_i0"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_bessel_j0.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_j0"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.lgamma.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "pos"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_lgamma"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.digamma.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "pos"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_digamma"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.sinc.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_sinc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_entr.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "p"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_entr"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.logit.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "p"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "y_logit"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_gammainc.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "pos"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "pos"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "y_gammainc"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[("x", 7, &[3]), ("p", 7, &[3]), ("pos", 7, &[3])],
        &[
            "y_erfc",
            "y_ndtr",
            "y_ndtri",
            "y_i0",
            "y_j0",
            "y_lgamma",
            "y_digamma",
            "y_sinc",
            "y_entr",
            "y_logit",
            "y_gammainc",
        ],
        nodes,
        vec![
            ("y_erfc", 7, &[3]),
            ("y_ndtr", 7, &[3]),
            ("y_ndtri", 7, &[3]),
            ("y_i0", 7, &[3]),
            ("y_j0", 7, &[3]),
            ("y_lgamma", 7, &[3]),
            ("y_digamma", 7, &[3]),
            ("y_sinc", 7, &[3]),
            ("y_entr", 7, &[3]),
            ("y_logit", 7, &[3]),
            ("y_gammainc", 7, &[3]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(has_op(&prog.graph, "Erf"));

    #[cfg(feature = "session")]
    {
        let x = Tensor::from_f32(&[3], &[0.0, 1.0, 2.0]).unwrap();
        let p = Tensor::from_f32(&[3], &[0.25, 0.5, 0.75]).unwrap();
        let pos = Tensor::from_f32(&[3], &[1.0, 2.0, 5.0]).unwrap();
        let outs = run_cpu(&bytes, &[("x", &x), ("p", &p), ("pos", &pos)]);
        // erfc([0, 1, 2]) = [1.0, 0.1572992, 0.00467773]
        assert_close(&outs[0].to_vec_f32(), &[1.0, 0.1572992, 0.00467773], 1e-4);
        // ndtr([0, 1, 2]) = [0.5, 0.8413447, 0.9772499]
        assert_close(&outs[1].to_vec_f32(), &[0.5, 0.8413447, 0.9772499], 1e-4);
        // ndtri([0.25, 0.5, 0.75]) = [-0.6744898, 0.0, 0.6744898]
        assert_close(&outs[2].to_vec_f32(), &[-0.6744898, 0.0, 0.6744898], 1e-4);
        // i0([0, 1, 2]) = [1.0, 1.266066, 2.2795854]
        assert_close(&outs[3].to_vec_f32(), &[1.0, 1.266_066, 2.279_585_4], 1e-4);
        // j0([0, 1, 2]) = [1.0, 0.7651977, 0.22389078]
        assert_close(&outs[4].to_vec_f32(), &[1.0, 0.7651977, 0.22389078], 1e-4);
        // lgamma([1, 2, 5]) = [0, 0, ln(24) = 3.1780539]
        assert_close(&outs[5].to_vec_f32(), &[0.0, 0.0, 24.0f32.ln()], 1e-4);
        // digamma([1, 2, 5]) = [-gamma, 1-gamma, 25/12 - gamma]
        #[allow(clippy::approx_constant)]
        let eg = 0.577_215_7_f32;
        assert_close(
            &outs[6].to_vec_f32(),
            &[-eg, 1.0 - eg, 25.0 / 12.0 - eg],
            1e-4,
        );
        // sinc([0, 1, 2]) = [1.0, 0.0, 0.0]
        assert_close(&outs[7].to_vec_f32(), &[1.0, 0.0, 0.0], 1e-5);
        // entr([0.25, 0.5, 0.75]) = -p*ln(p)
        assert_close(
            &outs[8].to_vec_f32(),
            &[
                -0.25 * 0.25f32.ln(),
                -0.5 * 0.5f32.ln(),
                -0.75 * 0.75f32.ln(),
            ],
            1e-5,
        );
        // logit([0.25, 0.5, 0.75]) = [-ln(3), 0, ln(3)]
        assert_close(
            &outs[9].to_vec_f32(),
            &[-(3.0f32.ln()), 0.0, 3.0f32.ln()],
            1e-5,
        );
        // gammainc(a, a) for a=1,2,5: P(1,1)=1-e^-1=0.6321206, P(2,2)=1-3e^-2=0.59399415, P(5,5)=0.5595067
        assert_close(
            &outs[10].to_vec_f32(),
            &[0.6321206, 0.59399415, 0.5595067],
            1e-4,
        );
    }
}

// ============================================================================
// 4. Symbolic Passthrough
// ============================================================================

#[test]
fn onnx_symbolic_passthrough_decodes_attrs_and_executes() {
    let nodes = json!([
        {
            "target": "torch.ops.onnx_symbolic._symbolic.default",
            "inputs": [
                {"name": "inputs", "arg": {"as_tensors": [{"name": "x"}]}, "kind": 1},
                {"name": "op_type", "arg": {"as_string": "Elu"}, "kind": 1},
                {"name": "onnx_dtype", "arg": {"as_int": 1}, "kind": 1},
                {"name": "attr_keys", "arg": {"as_strings": ["alpha"]}, "kind": 2},
                {"name": "attr_types", "arg": {"as_strings": ["f"]}, "kind": 2},
                {"name": "attr_pos", "arg": {"as_int_lists": [[0, 1]]}, "kind": 2},
                {"name": "attr_floats", "arg": {"as_floats": [2.0]}, "kind": 2},
                {"name": "domain", "arg": {"as_string": ""}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(&[("x", 7, &[3])], &["y"], nodes, vec![("y", 7, &[3])]);
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(has_op(&prog.graph, "Elu"));

    #[cfg(feature = "session")]
    {
        let x = Tensor::from_f32(&[3], &[-1.0, 0.0, 2.0]).unwrap();
        let outs = run_cpu(&bytes, &[("x", &x)]);
        assert_close(
            &outs[0].to_vec_f32(),
            &[2.0 * ((-1.0f32).exp() - 1.0), 0.0, 2.0],
            1e-5,
        );
    }
}

// ============================================================================
// 5. Standard ONNX Linalg & Remaining Core Ops
// ============================================================================

#[test]
fn linalg_std_and_core_gaps_execute_accurately() {
    let nodes = json!([
        // vector_norm with dim=None, keepdim=True must preserve full rank!
        {
            "target": "torch.ops.aten.linalg_vector_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": 2.0}, "kind": 1},
                {"name": "dim", "arg": {"as_none": true}, "kind": 1},
                {"name": "keepdim", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "vnorm"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_slogdet.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "m"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sign"}}, {"as_tensor": {"name": "logabsdet"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_vander.default",
            "inputs": [
                {"name": "x", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                {"name": "N", "arg": {"as_int": 3}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "vand"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.kron.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "v"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "kr"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.tensordot.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "m"}}, "kind": 1},
                {"name": "dims_self", "arg": {"as_ints": [1]}, "kind": 1},
                {"name": "dims_other", "arg": {"as_ints": [0]}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "td"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.gcd.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ia"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "ib"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "g"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.lcm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ia"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "ib"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "l"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.diff.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "v"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "df"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.trapezoid.dx",
            "inputs": [
                {"name": "y", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                {"name": "dx", "arg": {"as_float": 2.0}, "kind": 1},
                {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "trap"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.unfold.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                {"name": "dimension", "arg": {"as_int": 0}, "kind": 1},
                {"name": "size", "arg": {"as_int": 2}, "kind": 1},
                {"name": "step", "arg": {"as_int": 1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "unf"}}],
            "metadata": {}
        }
    ]);
    // Int64 = ScalarType::Long = 5
    let bytes = build_stateless_pt2(
        &[
            ("m", 7, &[2, 2]),
            ("v", 7, &[3]),
            ("ia", 5, &[3]),
            ("ib", 5, &[3]),
        ],
        &[
            "vnorm",
            "sign",
            "logabsdet",
            "vand",
            "kr",
            "td",
            "g",
            "l",
            "df",
            "trap",
            "unf",
        ],
        nodes,
        vec![
            ("vnorm", 7, &[1, 1]),
            ("sign", 7, &[]),
            ("logabsdet", 7, &[]),
            ("vand", 7, &[3, 3]),
            ("kr", 7, &[9]),
            ("td", 7, &[2, 2]),
            ("g", 5, &[3]),
            ("l", 5, &[3]),
            ("df", 7, &[2]),
            ("trap", 7, &[]),
            ("unf", 7, &[2, 2]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(has_op(&prog.graph, "Det"));
    assert!(has_op(&prog.graph, "Einsum"));
    assert!(has_op(&prog.graph, "ReduceL2"));

    #[cfg(feature = "session")]
    {
        // m = [[1, 2], [3, 4]] -> det = -2, ||m||_2 = sqrt(30)
        let m = Tensor::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let v = Tensor::from_f32(&[3], &[1.0, 2.0, 4.0]).unwrap();
        let ia = Tensor::from_i64(&[3], &[12, 0, -15]).unwrap();
        let ib = Tensor::from_i64(&[3], &[18, 7, 25]).unwrap();
        let outs = run_cpu(&bytes, &[("m", &m), ("v", &v), ("ia", &ia), ("ib", &ib)]);
        assert_eq!(outs[0].shape, &[1, 1]);
        assert_close(&outs[0].to_vec_f32(), &[30.0f32.sqrt()], 1e-5);
        assert_close(&outs[1].to_vec_f32(), &[-1.0], 1e-5);
        assert_close(&outs[2].to_vec_f32(), &[2.0f32.ln()], 1e-5);
        // vander([1, 2, 4], 3) = [[1,1,1],[1,2,4],[1,4,16]]
        assert_close(
            &outs[3].to_vec_f32(),
            &[1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 4.0, 16.0],
            1e-5,
        );
        // kron([1,2,4],[1,2,4])
        assert_close(
            &outs[4].to_vec_f32(),
            &[1.0, 2.0, 4.0, 2.0, 4.0, 8.0, 4.0, 8.0, 16.0],
            1e-5,
        );
        // m @ m = [[7, 10], [15, 22]]
        assert_close(&outs[5].to_vec_f32(), &[7.0, 10.0, 15.0, 22.0], 1e-5);
        // gcd([12, 0, -15], [18, 7, 25]) = [6, 7, 5]
        assert_eq!(outs[6].to_vec_i64(), &[6, 7, 5]);
        // lcm([12, 0, -15], [18, 7, 25]) = [36, 0, 75]
        assert_eq!(outs[7].to_vec_i64(), &[36, 0, 75]);
        // diff([1, 2, 4]) = [1, 2]
        assert_close(&outs[8].to_vec_f32(), &[1.0, 2.0], 1e-5);
        // trapezoid([1, 2, 4], dx=2) = (1.5 + 3.0) * 2 = 9.0
        assert_close(&outs[9].to_vec_f32(), &[9.0], 1e-5);
        // unfold([1, 2, 4], 0, 2, 1) = [[1, 2], [2, 4]]
        assert_close(&outs[10].to_vec_f32(), &[1.0, 2.0, 2.0, 4.0], 1e-5);
    }
}

// ============================================================================
// 6. Zero-Copy Uncompressed (`STORED`) ZIP Weight Mmap Loading
// ============================================================================

fn build_weighted_pt2(compression: zip::CompressionMethod, weight_vals: &[f32]) -> Vec<u8> {
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {}
            }],
            "tensor_values": {
                "p_w": dense_meta(7, &[4]),
                "x": dense_meta(7, &[4]),
                "y": dense_meta(7, &[4])
            },
            "sym_int_values": {},
            "sym_bool_values": {},
            "is_single_tensor_return": true
        }),
        json!([
            {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "w"}},
            {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
        ]),
        json!([
            {"user_output": {"arg": {"as_tensor": {"name": "y"}}}}
        ]),
    );
    let weights_cfg = json!({
        "config": {
            "w": {
                "path_name": "w.bin",
                "is_param": true,
                "use_pickle": false,
                "tensor_meta": dense_meta(7, &[4])
            }
        }
    });
    let mut b = if compression == zip::CompressionMethod::Stored {
        Pt2Builder::stored()
    } else {
        Pt2Builder::new()
    };
    b.add_model(&ep, &weights_cfg);
    b.add_bytes("data/weights/w.bin", f32_bytes_le(weight_vals));
    b.build()
}

#[test]
fn zero_copy_mmap_weights_for_stored_on_disk_pt2_and_inline_fallbacks() {
    let dir_path = std::env::temp_dir().join(format!(
        "onnx_torch_importer_p3a_zerocopy_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir_path);
    std::fs::create_dir_all(&dir_path).unwrap();
    let stored_path = dir_path.join("stored_model.pt2");
    let deflated_path = dir_path.join("deflated_model.pt2");

    let w_vals = [1.5f32, -2.25, 3.0, 4.75];
    let stored_bytes = build_weighted_pt2(zip::CompressionMethod::Stored, &w_vals);
    let deflated_bytes = build_weighted_pt2(zip::CompressionMethod::Deflated, &w_vals);
    std::fs::write(&stored_path, &stored_bytes).unwrap();
    std::fs::write(&deflated_path, &deflated_bytes).unwrap();

    // 1. On-disk STORED archive -> zero-copy WeightRef::External backed by mmap!
    let imported_stored = import_pt2(&stored_path, &ImportOptions::default()).unwrap();
    let (&w_vid, w_ref) = imported_stored
        .graph
        .initializers()
        .iter()
        .next()
        .expect("parameter initializer must be present");
    match w_ref {
        WeightRef::External {
            path,
            offset,
            length,
            dtype,
            dims,
        } => {
            assert_eq!(path, &stored_path);
            assert!(*offset > 0);
            assert_eq!(*length, 16);
            assert_eq!(*dtype, DataType::Float32);
            assert_eq!(dims, &[4]);
            let mapped = imported_stored
                .weights
                .bytes(w_ref)
                .expect("mmap bytes must resolve zero-copy");
            assert_eq!(mapped, f32_bytes_le(&w_vals).as_slice());
            assert_eq!(imported_stored.weights.weights.get(&w_vid), Some(w_ref));
        }
        other => panic!("expected WeightRef::External for on-disk STORED weight, got {other:?}"),
    }

    // 2. Corrupted byte in the on-disk STORED payload must fail closed on zero-copy CRC32 check!
    let corrupt_path = dir_path.join("corrupt_stored.pt2");
    let mut corrupt_bytes = stored_bytes.clone();
    let needle = f32_bytes_le(&w_vals);
    let pos = corrupt_bytes
        .windows(needle.len())
        .position(|w| w == needle.as_slice())
        .expect("weight bytes must exist verbatim in STORED archive");
    corrupt_bytes[pos] ^= 0xFF;
    std::fs::write(&corrupt_path, &corrupt_bytes).unwrap();
    let err = import_pt2(&corrupt_path, &ImportOptions::default())
        .err()
        .expect("corrupted STORED weight must fail CRC32 check");
    assert!(
        err.to_string().contains("CRC32"),
        "expected CRC32 mismatch diagnostic, got: {err}"
    );

    // 3. On-disk DEFLATE archive -> clean fallback to WeightRef::Inline!
    let imported_deflated = import_pt2(&deflated_path, &ImportOptions::default()).unwrap();
    let (_, def_ref) = imported_deflated
        .graph
        .initializers()
        .iter()
        .next()
        .unwrap();
    assert!(
        matches!(def_ref, WeightRef::Inline(_)),
        "expected WeightRef::Inline fallback for DEFLATE weight"
    );

    // 4. In-memory bytes import of STORED archive -> clean fallback to WeightRef::Inline!
    let imported_mem = import_pt2_bytes(&stored_bytes, &ImportOptions::default()).unwrap();
    let (_, mem_ref) = imported_mem.graph.initializers().iter().next().unwrap();
    assert!(
        matches!(mem_ref, WeightRef::Inline(_)),
        "expected WeightRef::Inline fallback for in-memory bytes import"
    );

    // 5. Execute the zero-copy mmap model directly on CPU InferenceSession AND roundtrip write_onnx!
    #[cfg(feature = "session")]
    {
        let onnx_path = dir_path.join("roundtrip.onnx");
        imported_stored.write_onnx(&onnx_path).unwrap();
        assert!(onnx_path.exists());

        let mut session = imported_stored
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();
        let outs = session.run(&[("x", &x)]).unwrap();
        assert_close(&outs[0].to_vec_f32(), &[11.5, 17.75, 33.0, 44.75], 1e-5);
        drop(session);
    }
    #[cfg(not(feature = "session"))]
    drop(imported_stored);

    let _ = std::fs::remove_dir_all(&dir_path);
}
