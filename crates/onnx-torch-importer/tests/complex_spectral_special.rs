//! Pure-Rust unit & integration tests for `onnx-torch-importer` covering complex tensors,
//! spectral ops (`DFT`, `STFT`, window generators), special functions, symbolic passthrough,
//! standard linear algebra, and zero-copy mmap weight loading:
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
fn t_f64(shape: &[usize], vals: &[f64]) -> Tensor {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::from_raw(DataType::Float64, shape.to_vec(), &bytes).unwrap()
}

#[cfg(feature = "session")]
fn t_i32(shape: &[usize], vals: &[i32]) -> Tensor {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Tensor::from_raw(DataType::Int32, shape.to_vec(), &bytes).unwrap()
}

#[cfg(feature = "session")]
fn read_f64_vec(t: &Tensor) -> Vec<f64> {
    t.as_bytes()
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
        .collect()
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
    assert!(
        prog.graph.nodes().iter().any(|(_, n)| {
            n.op_type == "HammingWindow"
                && n.attr("alpha").and_then(|a| a.as_float()) == Some(0.54)
                && n.attr("beta").and_then(|a| a.as_float()) == Some(0.46)
        }),
        "aten.hamming_window must emit native opset-29 HammingWindow(alpha=0.54, beta=0.46)"
    );
    assert!(has_op(&prog.graph, "BlackmanWindow"));

    #[cfg(feature = "session")]
    {
        let signal: Vec<f32> = (0..16).map(|i| (i as f32 * 0.37).sin()).collect();
        let x = Tensor::from_f32(&[2, 8], &signal).unwrap();
        let outs = run_cpu(&bytes, &[("x", &x)]);
        assert_close(&outs[0].to_vec_f32(), &signal, 1e-4);
        // Periodic Hann(4) = [0.0, 0.5, 1.0, 0.5]
        assert_close(&outs[1].to_vec_f32(), &[0.0, 0.5, 1.0, 0.5], 1e-4);
        // Periodic PyTorch Hamming(4): 0.54 - 0.46 * cos(2*pi*n/4) = [0.08, 0.54, 1.0, 0.54]
        assert_close(&outs[2].to_vec_f32(), &[0.08, 0.54, 1.0, 0.54], 1e-5);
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
            "target": "torch.ops.aten._linalg_det.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "m"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "det_v"}}],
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
            "vnorm", "det_v", "vand", "kr", "td", "g", "l", "df", "trap", "unf",
        ],
        nodes,
        vec![
            ("vnorm", 7, &[1, 1]),
            ("det_v", 7, &[]),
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
        assert_close(&outs[1].to_vec_f32(), &[-2.0], 1e-5);
        // vander([1, 2, 4], 3) = [[1,1,1],[1,2,4],[1,4,16]]
        assert_close(
            &outs[2].to_vec_f32(),
            &[1.0, 1.0, 1.0, 1.0, 2.0, 4.0, 1.0, 4.0, 16.0],
            1e-5,
        );
        // kron([1,2,4],[1,2,4])
        assert_close(
            &outs[3].to_vec_f32(),
            &[1.0, 2.0, 4.0, 2.0, 4.0, 8.0, 4.0, 8.0, 16.0],
            1e-5,
        );
        // m @ m = [[7, 10], [15, 22]]
        assert_close(&outs[4].to_vec_f32(), &[7.0, 10.0, 15.0, 22.0], 1e-5);
        // gcd([12, 0, -15], [18, 7, 25]) = [6, 7, 5]
        assert_eq!(outs[5].to_vec_i64(), &[6, 7, 5]);
        // lcm([12, 0, -15], [18, 7, 25]) = [36, 0, 75]
        assert_eq!(outs[6].to_vec_i64(), &[36, 0, 75]);
        // diff([1, 2, 4]) = [1, 2]
        assert_close(&outs[7].to_vec_f32(), &[1.0, 2.0], 1e-5);
        // trapezoid([1, 2, 4], dx=2) = (1.5 + 3.0) * 2 = 9.0
        assert_close(&outs[8].to_vec_f32(), &[9.0], 1e-5);
        // unfold([1, 2, 4], 0, 2, 1) = [[1, 2], [2, 4]]
        assert_close(&outs[9].to_vec_f32(), &[1.0, 2.0, 2.0, 4.0], 1e-5);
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

    // 0. Default ImportOptions (`zero_copy_mmap: false`) decodes owned WeightRef::Inline even for
    //    on-disk STORED archives so callers may delete/mutate the `.pt2` file after import.
    let imported_default = import_pt2(&stored_path, &ImportOptions::default()).unwrap();
    let (_, default_ref) = imported_default.graph.initializers().iter().next().unwrap();
    assert!(
        matches!(default_ref, WeightRef::Inline(_)),
        "default import_pt2 must produce safe owned WeightRef::Inline weights"
    );

    // 1. Opt-in `zero_copy_mmap: true` on an on-disk STORED archive -> single-backing mmap
    //    WeightRef::External without reopening the path or copying into Vec<u8>!
    let mmap_opts = ImportOptions {
        zero_copy_mmap: true,
        ..ImportOptions::default()
    };
    let imported_stored = import_pt2(&stored_path, &mmap_opts).unwrap();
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
    let err = import_pt2(&corrupt_path, &mmap_opts)
        .err()
        .expect("corrupted STORED weight must fail CRC32 check");
    assert!(
        err.to_string().contains("CRC32"),
        "expected CRC32 mismatch diagnostic, got: {err}"
    );

    // 2b. Zeroed Central Directory CRC32 (0x0000_0000) on a non-empty entry must NOT bypass CRC32!
    let mut zero_crc_bytes = stored_bytes.clone();
    let cd_sig: &[u8] = &[0x50, 0x4b, 0x01, 0x02];
    let mut patched = false;
    let mut i = 0usize;
    while i + 46 <= zero_crc_bytes.len() {
        if &zero_crc_bytes[i..i + 4] == cd_sig {
            let name_len =
                u16::from_le_bytes([zero_crc_bytes[i + 28], zero_crc_bytes[i + 29]]) as usize;
            let name =
                std::str::from_utf8(&zero_crc_bytes[i + 46..i + 46 + name_len]).unwrap_or("");
            if name.ends_with("w.bin") {
                zero_crc_bytes[i + 16..i + 20].copy_from_slice(&0u32.to_le_bytes());
                patched = true;
            }
        }
        i += 1;
    }
    assert!(patched, "must locate w.bin Central Directory header");
    let zero_crc_path = dir_path.join("zero_crc.pt2");
    std::fs::write(&zero_crc_path, &zero_crc_bytes).unwrap();
    for opts in [ImportOptions::default(), mmap_opts.clone()] {
        let err = import_pt2(&zero_crc_path, &opts)
            .err()
            .expect("zeroed Central Directory CRC32 on non-empty entry must fail verification");
        assert!(
            err.to_string().contains("CRC32"),
            "expected CRC32 mismatch when expected_crc32 == 0, got: {err}"
        );
    }

    // 3. On-disk DEFLATE archive with `zero_copy_mmap: true` -> clean fallback to WeightRef::Inline!
    let imported_deflated = import_pt2(&deflated_path, &mmap_opts).unwrap();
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
    let imported_mem = import_pt2_bytes(&stored_bytes, &mmap_opts).unwrap();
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

// ============================================================================
// 7. Edge-Case Regression Tests
// ============================================================================

#[test]
fn symbolic_domain_normalization_opset29_preservation_and_conflicts() {
    // 1. `"ai.onnx"` normalizes to `""` and preserves opset 29 even when `version = 18` is passed.
    let ok_nodes = json!([
        {
            "target": "torch.ops.onnx_symbolic._symbolic.default",
            "inputs": [
                {"name": "inputs", "arg": {"as_tensors": [{"name": "x"}]}, "kind": 1},
                {"name": "op_type", "arg": {"as_string": "Elu"}, "kind": 1},
                {"name": "onnx_dtype", "arg": {"as_int": 1}, "kind": 1},
                {"name": "attr_keys", "arg": {"as_strings": ["alpha"]}, "kind": 2},
                {"name": "attr_types", "arg": {"as_strings": ["f"]}, "kind": 2},
                {"name": "attr_pos", "arg": {"as_int_lists": [[0, 1]]}, "kind": 2},
                {"name": "attr_floats", "arg": {"as_floats": [1.5]}, "kind": 2},
                {"name": "domain", "arg": {"as_string": "ai.onnx"}, "kind": 2},
                {"name": "version", "arg": {"as_int": 18}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let ok_bytes = build_stateless_pt2(&[("x", 7, &[3])], &["y"], ok_nodes, vec![("y", 7, &[3])]);
    let prog = import_pt2_bytes(&ok_bytes, &ImportOptions::default()).unwrap();
    assert_eq!(prog.graph.opset_imports().get(""), Some(&29));
    assert!(!prog.graph.opset_imports().contains_key("ai.onnx"));

    // 2. Legacy incompatible default-domain schema (`Squeeze` with `axes` attr at opset 11) is rejected.
    let bad_legacy = json!([
        {
            "target": "torch.ops.onnx_symbolic._symbolic.default",
            "inputs": [
                {"name": "inputs", "arg": {"as_tensors": [{"name": "x"}]}, "kind": 1},
                {"name": "op_type", "arg": {"as_string": "Squeeze"}, "kind": 1},
                {"name": "onnx_dtype", "arg": {"as_int": 1}, "kind": 1},
                {"name": "attr_keys", "arg": {"as_strings": ["axes"]}, "kind": 2},
                {"name": "attr_types", "arg": {"as_strings": ["is"]}, "kind": 2},
                {"name": "attr_pos", "arg": {"as_int_lists": [[0, 1]]}, "kind": 2},
                {"name": "attr_ints", "arg": {"as_ints": [0]}, "kind": 2},
                {"name": "domain", "arg": {"as_string": "ai.onnx"}, "kind": 2},
                {"name": "version", "arg": {"as_int": 11}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let bad_legacy_bytes = build_stateless_pt2(
        &[("x", 7, &[1, 3])],
        &["y"],
        bad_legacy,
        vec![("y", 7, &[3])],
    );
    let err = import_pt2_bytes(&bad_legacy_bytes, &ImportOptions::default())
        .err()
        .expect("incompatible legacy opset 11 Squeeze(axes=...) must be rejected");
    assert!(err.to_string().contains("incompatible with opset 29"));

    // 3. Conflicting custom-domain version requests are rejected instead of silently overwritten.
    let conflict_nodes = json!([
        {
            "target": "torch.ops.onnx_symbolic._symbolic.default",
            "inputs": [
                {"name": "inputs", "arg": {"as_tensors": [{"name": "x"}]}, "kind": 1},
                {"name": "op_type", "arg": {"as_string": "CustomA"}, "kind": 1},
                {"name": "onnx_dtype", "arg": {"as_int": 1}, "kind": 1},
                {"name": "domain", "arg": {"as_string": "com.custom"}, "kind": 2},
                {"name": "version", "arg": {"as_int": 1}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "h"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.onnx_symbolic._symbolic.default",
            "inputs": [
                {"name": "inputs", "arg": {"as_tensors": [{"name": "h"}]}, "kind": 1},
                {"name": "op_type", "arg": {"as_string": "CustomB"}, "kind": 1},
                {"name": "onnx_dtype", "arg": {"as_int": 1}, "kind": 1},
                {"name": "domain", "arg": {"as_string": "com.custom"}, "kind": 2},
                {"name": "version", "arg": {"as_int": 2}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "metadata": {}
        }
    ]);
    let conflict_bytes = build_stateless_pt2(
        &[("x", 7, &[3])],
        &["y"],
        conflict_nodes,
        vec![("h", 7, &[3]), ("y", 7, &[3])],
    );
    let err = import_pt2_bytes(&conflict_bytes, &ImportOptions::default())
        .err()
        .expect("conflicting custom domain versions must fail");
    assert!(err.to_string().contains("conflicting"));
}

#[cfg(feature = "session")]
#[test]
fn complex_div_sqrt_log_atan2_movement_and_promotion() {
    // ScalarType: Float=7, Double=8, ComplexFloat=10, ComplexDouble=11
    let nodes = json!([
        // Overflow/underflow-safe Smith complex/complex and real/complex division
        {
            "target": "torch.ops.aten.div.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_ext"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "z_ext"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_self_div"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.div.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "r_ext"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "z_ext"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "r_over_z"}}],
            "metadata": {}
        },
        // Cancellation-free sqrt & -0.0 branch cut
        {
            "target": "torch.ops.aten.sqrt.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "z_sqrt"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sq"}}],
            "metadata": {}
        },
        // Overflow-safe log(3e38 + 3e38j) in complex64
        {
            "target": "torch.ops.aten.log.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "z_huge"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "lg"}}],
            "metadata": {}
        },
        // Sign-bit-aware angle(-1 - 0j) == -pi vs angle(-1 + 0j) == +pi
        {
            "target": "torch.ops.aten.angle.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "z_branch"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "ang"}}],
            "metadata": {}
        },
        // Non-singleton squeeze.dim is a no-op; negative narrow start normalizes before adding length
        {
            "target": "torch.ops.aten.squeeze.dim",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_seq"}}, "kind": 1},
                {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_sqz"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.narrow.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_sqz"}}, "kind": 1},
                {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                {"name": "start", "arg": {"as_int": -2}, "kind": 1},
                {"name": "length", "arg": {"as_int": 2}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_nar"}}],
            "metadata": {}
        },
        // Rank-aware promotion: 1-D complex64 * 0-D float64 -> stays complex64 (Float32)
        {
            "target": "torch.ops.aten.mul.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_seq"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "f64_scalar"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_prom"}}],
            "metadata": {}
        },
        // Complex sum with dtype=ComplexDouble (11) casts before reducing to Float64
        {
            "target": "torch.ops.aten.sum.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_seq"}}, "kind": 1},
                {"name": "dtype", "arg": {"as_scalar_type": 11}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "z_sum64"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("z_ext", 10, &[2]),
            ("r_ext", 7, &[2]),
            ("z_sqrt", 10, &[2]),
            ("z_huge", 10, &[1]),
            ("z_branch", 10, &[2]),
            ("z_seq", 10, &[4]),
            ("f64_scalar", 8, &[]),
        ],
        &[
            "z_self_div",
            "r_over_z",
            "sq",
            "lg",
            "ang",
            "z_nar",
            "z_prom",
            "z_sum64",
        ],
        nodes,
        vec![
            ("z_self_div", 10, &[2]),
            ("r_over_z", 10, &[2]),
            ("sq", 10, &[2]),
            ("lg", 10, &[1]),
            ("ang", 7, &[2]),
            ("z_sqz", 10, &[4]),
            ("z_nar", 10, &[2]),
            ("z_prom", 10, &[4]),
            ("z_sum64", 11, &[]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert_eq!(prog.signature.user_outputs[6].dtype, DataType::Float32);
    assert_eq!(prog.signature.user_outputs[7].dtype, DataType::Float64);

    let z_ext = Tensor::from_f32(&[2, 2], &[1e20, 1e20, 1e-30, 1e-30]).unwrap();
    let r_ext = Tensor::from_f32(&[2], &[1e20, 1e-30]).unwrap();
    let z_sqrt = Tensor::from_f32(&[2, 2], &[1e8, 1.0, -1.0, -0.0]).unwrap();
    let z_huge = Tensor::from_f32(&[1, 2], &[3e38, 3e38]).unwrap();
    let z_branch = Tensor::from_f32(&[2, 2], &[-1.0, -0.0, -1.0, 0.0]).unwrap();
    let z_seq = Tensor::from_f32(&[4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
    let f64_scalar = t_f64(&[], &[2.0]);

    let outs = run_cpu(
        &bytes,
        &[
            ("z_ext", &z_ext),
            ("r_ext", &r_ext),
            ("z_sqrt", &z_sqrt),
            ("z_huge", &z_huge),
            ("z_branch", &z_branch),
            ("z_seq", &z_seq),
            ("f64_scalar", &f64_scalar),
        ],
    );
    // Smith division: z/z == [1+0j, 1+0j], r/z == [0.5-0.5j, 0.5-0.5j]
    assert_close(&outs[0].to_vec_f32(), &[1.0, 0.0, 1.0, 0.0], 1e-5);
    assert_close(&outs[1].to_vec_f32(), &[0.5, -0.5, 0.5, -0.5], 1e-5);
    // sqrt(1e8+1j) == 1e4 + 5e-5j; sqrt(-1-0j) == 0 - 1j
    assert_close(&outs[2].to_vec_f32(), &[1e4, 5e-5, 0.0, -1.0], 1e-5);
    // log(3e38+3e38j) stays finite: re = ln(3e38) + 0.5*ln(2) ≈ 88.9438, im = pi/4
    let lg_v = outs[3].to_vec_f32();
    assert!(lg_v[0].is_finite() && lg_v[1].is_finite());
    assert_close(
        &lg_v,
        &[
            (3e38_f64.ln() + 0.5 * 2.0_f64.ln()) as f32,
            std::f32::consts::FRAC_PI_4,
        ],
        1e-3,
    );
    // angle(-1 - 0j) == -pi, angle(-1 + 0j) == +pi
    assert_close(
        &outs[4].to_vec_f32(),
        &[-std::f32::consts::PI, std::f32::consts::PI],
        1e-5,
    );
    // narrow(0, -2, 2) -> last 2 complex elements [5+6j, 7+8j]
    assert_close(&outs[5].to_vec_f32(), &[5.0, 6.0, 7.0, 8.0], 1e-5);
    // 1-D complex64 * 0-D float64 -> Float32 output
    assert_eq!(outs[6].dtype, DataType::Float32);
    assert_close(
        &outs[6].to_vec_f32(),
        &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0],
        1e-5,
    );
    // sum(dtype=complex128) -> Float64 [16.0, 20.0]
    assert_eq!(outs[7].dtype, DataType::Float64);
    assert_eq!(read_f64_vec(&outs[7]), vec![16.0, 20.0]);
}

#[cfg(feature = "session")]
#[test]
fn complex_symbolic_split_and_fft_stft_window_edge_cases() {
    // 1. Complex symbolic `split(split_size=6)` on runtime length 10 -> [6, 4] (NOT [5, 5]).
    let sym_ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "z"}}],
            "outputs": [{"as_tensor": {"name": "p0"}}, {"as_tensor": {"name": "p1"}}],
            "nodes": [{
                "target": "torch.ops.aten.split.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "z"}}, "kind": 1},
                    {"name": "split_size", "arg": {"as_int": 6}, "kind": 1},
                    {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
                ],
                "outputs": [{"as_tensors": [{"name": "p0"}, {"name": "p1"}]}],
                "metadata": {}
            }],
            "tensor_values": {
                "z": {
                    "dtype": 10,
                    "sizes": [{"as_expr": {"expr_str": "Symbol('s0')"}}],
                    "requires_grad": false,
                    "device": {"type": "cpu", "index": null},
                    "strides": [{"as_int": 1}],
                    "storage_offset": {"as_int": 0},
                    "layout": 7
                },
                "p0": {
                    "dtype": 10,
                    "sizes": [{"as_expr": {"expr_str": "Symbol('s1')"}}],
                    "requires_grad": false,
                    "device": {"type": "cpu", "index": null},
                    "strides": [{"as_int": 1}],
                    "storage_offset": {"as_int": 0},
                    "layout": 7
                },
                "p1": {
                    "dtype": 10,
                    "sizes": [{"as_expr": {"expr_str": "Symbol('s2')"}}],
                    "requires_grad": false,
                    "device": {"type": "cpu", "index": null},
                    "strides": [{"as_int": 1}],
                    "storage_offset": {"as_int": 0},
                    "layout": 7
                }
            },
            "sym_int_values": {},
            "sym_bool_values": {},
            "is_single_tensor_return": false
        }),
        json!([{"user_input": {"arg": {"as_tensor": {"name": "z"}}}}]),
        json!([
            {"user_output": {"arg": {"as_tensor": {"name": "p0"}}}},
            {"user_output": {"arg": {"as_tensor": {"name": "p1"}}}}
        ]),
    );
    let mut b = Pt2Builder::new();
    b.add_model(&sym_ep, &json!({"config": {}}));
    let sym_bytes = b.build();
    let z10 = Tensor::from_f32(&[10, 2], &(0..20).map(|i| i as f32).collect::<Vec<_>>()).unwrap();
    let split_outs = run_cpu(&sym_bytes, &[("z", &z10)]);
    assert_eq!(split_outs[0].shape, vec![6, 2]);
    assert_eq!(split_outs[1].shape, vec![4, 2]);

    // 2. FFT `irfft` with `optimize: false` (no DCE), `fftn`/`irfftn` with `s=[-1,-1]`,
    //    STFT short supplied window & complex 1-D signal, and length-1 windows.
    let nodes = json!([
        {
            "target": "torch.ops.aten.fft_rfftn.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "mat"}}, "kind": 1},
                {"name": "s", "arg": {"as_ints": [-1, -1]}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "spec2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.fft_irfftn.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "spec2"}}, "kind": 1},
                {"name": "s", "arg": {"as_ints": [-1, -1]}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "recon2"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.stft.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "sig"}}, "kind": 1},
                {"name": "n_fft", "arg": {"as_int": 4}, "kind": 1},
                {"name": "hop_length", "arg": {"as_int": 2}, "kind": 1},
                {"name": "win_length", "arg": {"as_int": 2}, "kind": 1},
                {"name": "window", "arg": {"as_tensor": {"name": "short_win"}}, "kind": 1},
                {"name": "normalized", "arg": {"as_bool": false}, "kind": 1},
                {"name": "onesided", "arg": {"as_bool": true}, "kind": 1},
                {"name": "return_complex", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "stft_short"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.stft.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "csig"}}, "kind": 1},
                {"name": "n_fft", "arg": {"as_int": 4}, "kind": 1},
                {"name": "hop_length", "arg": {"as_int": 2}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "stft_cplx"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.hann_window.periodic",
            "inputs": [
                {"name": "window_length", "arg": {"as_int": 1}, "kind": 1},
                {"name": "periodic", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "h1"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.hamming_window.periodic",
            "inputs": [
                {"name": "window_length", "arg": {"as_int": 1}, "kind": 1},
                {"name": "periodic", "arg": {"as_bool": true}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "hm1"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.blackman_window.periodic",
            "inputs": [
                {"name": "window_length", "arg": {"as_int": 1}, "kind": 1},
                {"name": "periodic", "arg": {"as_bool": false}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "b1"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("mat", 7, &[2, 4]),
            ("sig", 7, &[1, 6]),
            ("short_win", 7, &[2]),
            ("csig", 10, &[6]),
        ],
        &["recon2", "stft_short", "stft_cplx", "h1", "hm1", "b1"],
        nodes,
        vec![
            ("spec2", 10, &[2, 3]),
            ("recon2", 7, &[2, 4]),
            ("stft_short", 7, &[1, 3, 2, 2]),
            ("stft_cplx", 7, &[4, 2, 2]),
            ("h1", 7, &[1]),
            ("hm1", 7, &[1]),
            ("b1", 7, &[1]),
        ],
    );
    // Run with `optimize: false` to ensure irfft's Squeeze(-1) never references lane 1!
    let no_opt = ImportOptions {
        optimize: false,
        ..ImportOptions::default()
    };
    let prog = import_pt2_bytes(&bytes, &no_opt).unwrap();
    let mut sess = prog
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let mat_vals = [1.0f32, 2.0, -1.0, 0.5, 3.0, -2.0, 0.25, 1.5];
    let mat = Tensor::from_f32(&[2, 4], &mat_vals).unwrap();
    let sig = Tensor::from_f32(&[1, 6], &[1.0; 6]).unwrap();
    let short_win = Tensor::from_f32(&[2], &[1.0, 1.0]).unwrap();
    let csig = Tensor::from_f32(
        &[6, 2],
        &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    )
    .unwrap();
    let outs = sess
        .run(&[
            ("mat", &mat),
            ("sig", &sig),
            ("short_win", &short_win),
            ("csig", &csig),
        ])
        .unwrap();
    assert_close(&outs[0].to_vec_f32(), &mat_vals, 1e-4);
    // Short window [0, 1, 1, 0] on constant 1.0 -> DC bin = (2, 0)
    assert_close(&outs[1].to_vec_f32()[0..4], &[2.0, 0.0, 2.0, 0.0], 1e-4);
    // Complex 1-D signal defaults to onesided=false -> shape [4, 2, 2]
    assert_eq!(outs[2].shape, vec![4, 2, 2]);
    // Length-1 windows all return [1.0]
    assert_close(&outs[3].to_vec_f32(), &[1.0], 1e-6);
    assert_close(&outs[4].to_vec_f32(), &[1.0], 1e-6);
    assert_close(&outs[5].to_vec_f32(), &[1.0], 1e-6);
}

#[cfg(feature = "session")]
#[test]
fn special_xlogy_nan_large_gammainc_small_ndtri_k_and_negative_zeta() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.xlogy.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "zero_f32"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "nan_f32"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "xl"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_xlog1py.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "zero_f32"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "nan_f32"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "xl1p"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_gammainc.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "big_a"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "big_a"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "ginc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_gammaincc.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "big_a"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "big_a"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "gincc"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_ndtri.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "tiny_f64"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "ndtri_tiny"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_modified_bessel_k0.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "tiny_f64"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "k0_tiny"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_zeta.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_s"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "z_q"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "zeta_neg"}}],
            "metadata": {}
        }
    ]);
    // ScalarType: Float=7, Double=8
    let bytes = build_stateless_pt2(
        &[
            ("zero_f32", 7, &[1]),
            ("nan_f32", 7, &[1]),
            ("big_a", 8, &[1]),
            ("tiny_f64", 8, &[1]),
            ("z_s", 8, &[1]),
            ("z_q", 8, &[1]),
        ],
        &[
            "xl",
            "xl1p",
            "ginc",
            "gincc",
            "ndtri_tiny",
            "k0_tiny",
            "zeta_neg",
        ],
        nodes,
        vec![
            ("xl", 7, &[1]),
            ("xl1p", 7, &[1]),
            ("ginc", 8, &[1]),
            ("gincc", 8, &[1]),
            ("ndtri_tiny", 8, &[1]),
            ("k0_tiny", 8, &[1]),
            ("zeta_neg", 8, &[1]),
        ],
    );
    let zero_f32 = Tensor::from_f32(&[1], &[0.0]).unwrap();
    let nan_f32 = Tensor::from_f32(&[1], &[f32::NAN]).unwrap();
    let big_a = t_f64(&[1], &[1e6]);
    let tiny_f64 = t_f64(&[1], &[1e-40]);
    let z_s = t_f64(&[1], &[2.0]);
    let z_q = t_f64(&[1], &[-12.5]);
    let outs = run_cpu(
        &bytes,
        &[
            ("zero_f32", &zero_f32),
            ("nan_f32", &nan_f32),
            ("big_a", &big_a),
            ("tiny_f64", &tiny_f64),
            ("z_s", &z_s),
            ("z_q", &z_q),
        ],
    );
    assert!(
        outs[0].to_vec_f32()[0].is_nan(),
        "xlogy(0, NaN) must be NaN"
    );
    assert!(
        outs[1].to_vec_f32()[0].is_nan(),
        "xlog1py(0, NaN) must be NaN"
    );
    let ginc = read_f64_vec(&outs[2])[0];
    let gincc = read_f64_vec(&outs[3])[0];
    assert!(
        (ginc - 0.50013298).abs() < 1e-5,
        "gammainc(1e6, 1e6) got {ginc}"
    );
    assert!(
        (gincc - 0.49986702).abs() < 1e-5,
        "gammaincc(1e6, 1e6) got {gincc}"
    );
    // ndtri(1e-40) ≈ -13.3137 (NOT clamped to ndtri(1e-35) ≈ -12.42)
    let nd = read_f64_vec(&outs[4])[0];
    assert!((nd - (-13.3137)).abs() < 1e-2, "ndtri(1e-40) got {nd}");
    // K0(1e-40) ≈ -ln(1e-40 / 2) - gamma ≈ 92.219 (NOT clamped to ~69.2)
    let k0 = read_f64_vec(&outs[5])[0];
    assert!((k0 - 92.219).abs() < 1e-2, "bessel_k0(1e-40) got {k0}");
    // zeta(2, -12.5) ≈ 9.792719
    let z = read_f64_vec(&outs[6])[0];
    assert!((z - 9.79271918).abs() < 1e-5, "zeta(2, -12.5) got {z}");
}

#[test]
fn linalg_std_and_core_edge_cases() {
    // 1. Reject unsupported matrix_norm orders with actionable diagnostics.
    let bad_norm_bytes = build_stateless_pt2(
        &[("m", 7, &[2, 2])],
        &["s"],
        json!([{
            "target": "torch.ops.aten.linalg_matrix_norm.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m"}}, "kind": 1},
                {"name": "ord", "arg": {"as_float": 3.0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "s"}}],
            "metadata": {}
        }]),
        vec![("s", 7, &[])],
    );
    let err = import_pt2_bytes(&bad_norm_bytes, &ImportOptions::default())
        .err()
        .expect("unsupported matrix norm ord=3.0 must fail");
    assert!(
        err.to_string().contains("unsupported numeric ord"),
        "expected actionable unsupported ord error: {err}"
    );

    // 2. Large `unfold` does NOT allocate a static index constant (emits `Range`), and
    //    `multi_dot([1000,2], [2,1000], [1000,2])` parenthesizes the last two matrices first.
    let struct_nodes = json!([
        {
            "target": "torch.ops.aten.unfold.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "big_vec"}}, "kind": 1},
                {"name": "dimension", "arg": {"as_int": 0}, "kind": 1},
                {"name": "size", "arg": {"as_int": 64}, "kind": 1},
                {"name": "step", "arg": {"as_int": 1}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "big_unf"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.linalg_multi_dot.default",
            "inputs": [{
                "name": "tensors",
                "arg": {"as_tensors": [{"name": "a"}, {"name": "b"}, {"name": "c"}]},
                "kind": 1
            }],
            "outputs": [{"as_tensor": {"name": "md"}}],
            "metadata": {}
        }
    ]);
    let struct_bytes = build_stateless_pt2(
        &[
            ("big_vec", 7, &[100_000]),
            ("a", 7, &[1000, 2]),
            ("b", 7, &[2, 1000]),
            ("c", 7, &[1000, 2]),
        ],
        &["big_unf", "md"],
        struct_nodes,
        vec![("big_unf", 7, &[99_937, 64]), ("md", 7, &[1000, 2])],
    );
    let struct_prog = import_pt2_bytes(&struct_bytes, &ImportOptions::default()).unwrap();
    assert!(
        has_op(&struct_prog.graph, "Range"),
        "large unfold must emit Range instead of materializing an oversized static index table"
    );
    // Verify the first MatMul in multi_dot produces [2, 2] (b @ c), NOT [1000, 1000] (a @ b)!
    let matmul_shapes: Vec<Vec<usize>> = struct_prog
        .graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "MatMul")
        .map(|(_, n)| {
            struct_prog
                .graph
                .value(n.outputs()[0].unwrap())
                .shape()
                .iter()
                .filter_map(|d| d.as_static())
                .collect()
        })
        .collect();
    assert!(
        matmul_shapes.iter().any(|s| s == &[2, 2]),
        "multi_dot DP must multiply [2, 1000] @ [1000, 2] -> [2, 2] first; got shapes {matmul_shapes:?}"
    );
    assert!(
        !matmul_shapes.iter().any(|s| s == &[1000, 1000]),
        "multi_dot DP must not materialize [1000, 1000] intermediate; got shapes {matmul_shapes:?}"
    );

    // 3. Numerical execution of matrix_norm.str_ord("fro"), frexp(2^-149), ldexp(0.5, 128),
    //    integer gradient(edge_order=2), and 2-D trapezoid.x with 1-D x along dim=0.
    let exec_nodes = json!([
        {
            "target": "torch.ops.aten.linalg_matrix_norm.str_ord",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m"}}, "kind": 1},
                {"name": "ord", "arg": {"as_string": "fro"}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "fro"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.frexp.Tensor",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "sub_x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "fm"}}, {"as_tensor": {"name": "fe"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.ldexp.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "half_x"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "exp128"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "ld"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.gradient.scalarint",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "quad_i64"}}, "kind": 1},
                {"name": "spacing", "arg": {"as_int": 1}, "kind": 2},
                {"name": "edge_order", "arg": {"as_int": 2}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "grad_q"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.trapezoid.x",
            "inputs": [
                {"name": "y", "arg": {"as_tensor": {"name": "y2d"}}, "kind": 1},
                {"name": "x", "arg": {"as_tensor": {"name": "x1d"}}, "kind": 1},
                {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "trap2d"}}],
            "metadata": {}
        }
    ]);
    // ScalarType: Int=4, Long=5, Float=7
    let exec_bytes = build_stateless_pt2(
        &[
            ("m", 7, &[2, 2]),
            ("sub_x", 7, &[2]),
            ("half_x", 7, &[1]),
            ("exp128", 4, &[1]),
            ("quad_i64", 5, &[5]),
            ("y2d", 7, &[2, 3]),
            ("x1d", 7, &[2]),
        ],
        &["fro", "fm", "fe", "ld", "grad_q", "trap2d"],
        exec_nodes,
        vec![
            ("fro", 7, &[]),
            ("fm", 7, &[2]),
            ("fe", 4, &[2]),
            ("ld", 7, &[1]),
            ("grad_q", 7, &[5]),
            ("trap2d", 7, &[3]),
        ],
    );
    let _ = import_pt2_bytes(&exec_bytes, &ImportOptions::default()).unwrap();

    #[cfg(feature = "session")]
    {
        let m = Tensor::from_f32(&[2, 2], &[3.0, 4.0, 0.0, 0.0]).unwrap();
        let min_sub = f32::from_bits(1); // 2^-149
        let sub_x = Tensor::from_f32(&[2], &[min_sub, -3.0]).unwrap();
        let half_x = Tensor::from_f32(&[1], &[0.5]).unwrap();
        let exp128 = t_i32(&[1], &[128]);
        let quad_i64 = Tensor::from_i64(&[5], &[0, 1, 4, 9, 16]).unwrap();
        let y2d = Tensor::from_f32(&[2, 3], &[1.0, 2.0, 3.0, 5.0, 6.0, 7.0]).unwrap();
        let x1d = Tensor::from_f32(&[2], &[0.0, 2.0]).unwrap();
        let outs = run_cpu(
            &exec_bytes,
            &[
                ("m", &m),
                ("sub_x", &sub_x),
                ("half_x", &half_x),
                ("exp128", &exp128),
                ("quad_i64", &quad_i64),
                ("y2d", &y2d),
                ("x1d", &x1d),
            ],
        );
        // fro([[3,4],[0,0]]) == 5.0
        assert_close(&outs[0].to_vec_f32(), &[5.0], 1e-5);
        // frexp([2^-149, -3.0]) == ([0.5, -0.75], [-148, 2])
        assert_close(&outs[1].to_vec_f32(), &[0.5, -0.75], 1e-6);
        let fe_i32: Vec<i32> = outs[2]
            .as_bytes()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(fe_i32, vec![-148, 2]);
        // ldexp(0.5, 128) == 2^127 (finite!)
        assert_eq!(outs[3].to_vec_f32(), vec![2.0f32.powi(127)]);
        // gradient([0, 1, 4, 9, 16], edge_order=2) == exact 2*x = [0, 2, 4, 6, 8]
        assert_close(&outs[4].to_vec_f32(), &[0.0, 2.0, 4.0, 6.0, 8.0], 1e-5);
        // trapezoid.x(y=[[1,2,3],[5,6,7]], x=[0,2], dim=0) == [6, 8, 10]
        assert_close(&outs[5].to_vec_f32(), &[6.0, 8.0, 10.0], 1e-5);
    }
}

#[test]
fn ldexp_fp16_hamming_int64_gradient_bessel_k_and_negative_zeta() {
    // ScalarType: Long=5, Half=6, Float=7, Double=8
    let nodes = json!([
        // 1. ldexp with floating-point exponents: ldexp([1.0, 0.5], [0.5, 128.0]) == [sqrt(2), 2^127]
        {
            "target": "torch.ops.aten.ldexp.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ld_x"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "ld_e"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "ld_out"}}],
            "metadata": {}
        },
        // 2. Long FP16 Hamming window (length=12000): angle computed in FP32 so no FP16 overflow
        {
            "target": "torch.ops.aten.hamming_window.default",
            "inputs": [
                {"name": "window_length", "arg": {"as_int": 12000}, "kind": 1},
                {"name": "dtype", "arg": {"as_scalar_type": 6}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "ham_f16"}}],
            "metadata": {}
        },
        // 3. Large Int64 gradient differences computed in Int64 before Float32 cast
        {
            "target": "torch.ops.aten.gradient.scalarint",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "big_i64"}}, "kind": 1},
                {"name": "spacing", "arg": {"as_int": 1}, "kind": 2},
                {"name": "edge_order", "arg": {"as_int": 1}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "g_e1"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.gradient.scalarint",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "big_i64"}}, "kind": 1},
                {"name": "spacing", "arg": {"as_int": 1}, "kind": 2},
                {"name": "edge_order", "arg": {"as_int": 2}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "g_e2"}}],
            "metadata": {}
        },
        // 4. All four Bessel K variants preserve NaN
        {
            "target": "torch.ops.aten.special_modified_bessel_k0.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "nan_x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "bk0"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_modified_bessel_k1.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "nan_x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "bk1"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_scaled_modified_bessel_k0.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "nan_x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sbk0"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.special_scaled_modified_bessel_k1.default",
            "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "nan_x"}}, "kind": 1}],
            "outputs": [{"as_tensor": {"name": "sbk1"}}],
            "metadata": {}
        },
        // 5. Hurwitz zeta with dynamic Ceil trip count for negative non-integer q
        {
            "target": "torch.ops.aten.special_zeta.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "z_s"}}, "kind": 1},
                {"name": "other", "arg": {"as_tensor": {"name": "z_q"}}, "kind": 1}
            ],
            "outputs": [{"as_tensor": {"name": "z_out"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[
            ("ld_x", 7, &[2]),
            ("ld_e", 7, &[2]),
            ("big_i64", 5, &[3]),
            ("nan_x", 7, &[1]),
            ("z_s", 8, &[1]),
            ("z_q", 8, &[1]),
        ],
        &[
            "ld_out", "ham_f16", "g_e1", "g_e2", "bk0", "bk1", "sbk0", "sbk1", "z_out",
        ],
        nodes,
        vec![
            ("ld_out", 7, &[2]),
            ("ham_f16", 6, &[12000]),
            ("g_e1", 7, &[3]),
            ("g_e2", 7, &[3]),
            ("bk0", 7, &[1]),
            ("bk1", 7, &[1]),
            ("sbk0", 7, &[1]),
            ("sbk1", 7, &[1]),
            ("z_out", 8, &[1]),
        ],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    // Verify Hurwitz zeta computes dynamic Ceil trip count rather than a fixed cap.
    assert!(has_op(&prog.graph, "Ceil"));

    #[cfg(feature = "session")]
    {
        let ld_x = Tensor::from_f32(&[2], &[1.0, 0.5]).unwrap();
        let ld_e = Tensor::from_f32(&[2], &[0.5, 128.0]).unwrap();
        let big_i64 =
            Tensor::from_i64(&[3], &[1_000_000_000, 1_000_000_001, 1_000_000_002]).unwrap();
        let nan_x = Tensor::from_f32(&[1], &[f32::NAN]).unwrap();
        let z_s = t_f64(&[1], &[2.0]);
        let z_q = t_f64(&[1], &[-1000.5]);
        let outs = run_cpu(
            &bytes,
            &[
                ("ld_x", &ld_x),
                ("ld_e", &ld_e),
                ("big_i64", &big_i64),
                ("nan_x", &nan_x),
                ("z_s", &z_s),
                ("z_q", &z_q),
            ],
        );
        // 1. ldexp(1.0, 0.5) == sqrt(2), ldexp(0.5, 128.0) == 2^127
        let ld = outs[0].to_vec_f32();
        assert!((ld[0] - std::f32::consts::SQRT_2).abs() < 1e-6);
        assert_eq!(ld[1], 2.0f32.powi(127));
        // 2. FP16 Hamming(12000): all 12000 values finite in [0.07, 1.01] and peak 1.0 at midpoint
        assert_eq!(outs[1].dtype, DataType::Float16);
        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = u32::from(bits >> 15) << 31;
            let exp = u32::from((bits >> 10) & 0x1F);
            let frac = u32::from(bits & 0x3FF);
            if exp == 0 {
                if frac == 0 {
                    f32::from_bits(sign)
                } else {
                    let s = if sign != 0 { -1.0f32 } else { 1.0f32 };
                    s * (frac as f32) * 2.0f32.powi(-24)
                }
            } else if exp == 31 {
                f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
            } else {
                f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
            }
        };
        let ham: Vec<f32> = outs[1]
            .as_bytes()
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(ham.len(), 12000);
        assert!(
            ham.iter()
                .all(|v| v.is_finite() && *v >= 0.07 && *v <= 1.01)
        );
        assert!((ham[0] - 0.08).abs() < 1e-3);
        assert!((ham[6000] - 1.0).abs() < 1e-3);
        // 3. Large Int64 gradient returns exact [1.0, 1.0, 1.0] for both edge_order=1 and 2
        assert_close(&outs[2].to_vec_f32(), &[1.0, 1.0, 1.0], 1e-6);
        assert_close(&outs[3].to_vec_f32(), &[1.0, 1.0, 1.0], 1e-6);
        // 4. All 4 Bessel K variants return NaN for NaN input
        assert!(outs[4].to_vec_f32()[0].is_nan(), "k0(NaN) must be NaN");
        assert!(outs[5].to_vec_f32()[0].is_nan(), "k1(NaN) must be NaN");
        assert!(
            outs[6].to_vec_f32()[0].is_nan(),
            "scaled_k0(NaN) must be NaN"
        );
        assert!(
            outs[7].to_vec_f32()[0].is_nan(),
            "scaled_k1(NaN) must be NaN"
        );
        // 5. zeta(2, -1000.5) matches exact finite shift + pi^2/2
        let expected_zeta: f64 = (0..1001)
            .map(|k| (-1000.5 + k as f64).abs().powi(-2))
            .sum::<f64>()
            + std::f64::consts::PI * std::f64::consts::PI / 2.0;
        let actual_zeta = read_f64_vec(&outs[8])[0];
        assert!(
            (actual_zeta - expected_zeta).abs() < 1e-5,
            "zeta(2, -1000.5): actual={actual_zeta} expected={expected_zeta}"
        );
    }
}

/// Float64 `hamming_window` with custom non-f32-representable `alpha = 1e40` stays finite in
/// `Float64` instead of narrowing `alpha` to `f32::INFINITY`, while default `Float64` uses native
/// opset-29 `HammingWindow` with exact `f64` defaults.
#[test]
fn float64_hamming_window_custom_non_f32_alpha_and_default_native() {
    let nodes = json!([
        {
            "target": "torch.ops.aten.hamming_window.periodic_alpha_beta",
            "inputs": [
                {"name": "window_length", "arg": {"as_int": 4}, "kind": 1},
                {"name": "periodic", "arg": {"as_bool": true}, "kind": 1},
                {"name": "alpha", "arg": {"as_float": 1e40}, "kind": 1},
                {"name": "beta", "arg": {"as_float": 0.46}, "kind": 1},
                {"name": "dtype", "arg": {"as_scalar_type": 8}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "ham_huge"}}],
            "metadata": {}
        },
        {
            "target": "torch.ops.aten.hamming_window.default",
            "inputs": [
                {"name": "window_length", "arg": {"as_int": 4}, "kind": 1},
                {"name": "dtype", "arg": {"as_scalar_type": 8}, "kind": 2}
            ],
            "outputs": [{"as_tensor": {"name": "ham_f64_def"}}],
            "metadata": {}
        }
    ]);
    let bytes = build_stateless_pt2(
        &[],
        &["ham_huge", "ham_f64_def"],
        nodes,
        vec![("ham_huge", 8, &[4]), ("ham_f64_def", 8, &[4])],
    );
    let prog = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert!(prog.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "HammingWindow" && n.attr("alpha").is_none() && n.attr("beta").is_none()
    }));

    #[cfg(feature = "session")]
    {
        let outs = run_cpu(&bytes, &[]);
        let huge = read_f64_vec(&outs[0]);
        assert_eq!(huge.len(), 4);
        assert!(
            huge.iter()
                .all(|v| v.is_finite() && (*v - 1e40).abs() <= 1e26),
            "Float64 hamming_window(alpha=1e40) must remain finite ~1e40, got {huge:?}"
        );
        let def_v = read_f64_vec(&outs[1]);
        for (a, e) in def_v.iter().zip([0.08_f64, 0.54, 1.0, 0.54]) {
            assert!((a - e).abs() < 1e-12, "f64 default mismatch: {a} vs {e}");
        }
    }
}
