//! Pure-Rust unit & integration tests for `onnx-torch-importer` covering control flow, sequences,
//! quantization, vision, recurrent networks, and residual opset-29 operators:
//! - Higher-order ops (`cond` -> `If`, `while_loop` -> `Loop`, `scan` -> `Scan`, `invoke_subgraph`, `auto_functionalized[_v2]`)
//! - Sequences (`SequenceType`, `SequenceConstruct`, `SequenceAt`, `SequenceLength`, `SequenceInsert`, `SequenceErase`, `SplitToSequence`, `ConcatFromSequence`, variadic `Split` fast path, `tensor_split`, `repeat_interleave.Tensor`)
//! - Quantization (`quantized_decomposed.*`, `fake_quantize_*`, `torchao.*` blockwise `QuantizeLinear`/`DequantizeLinear`, `_weight_int8pack_mm`, packed `int4_weight_only` via standard `DequantizeLinear` + `MatMul`)
//! - Vision (`GridSample`, `AffineGrid`, `Col2Im`/`im2col`, opset 29 `Resize` with `axes`/`antialias`/`exclude_outside`/`cubic_coeff_a`, `DeformConv`, `RoiAlign`, `NonMaxSuppression`, `DepthToSpace(CRD)` & opset 28+ `SpaceToDepth(CRD)`)
//! - Recurrent (`LSTM`, `GRU`, `RNN` with multi-layer, bidirectional, `batch_first`, biases on CPU EP)
//! - Residual opset 29 native ops (`BitCast` for `view.dtype`/`signbit`/`nextafter`/`copysign`, `LogCumSumExp`, standard ONNX `cdist`, `Unique`, `CenterCropPad`, `diag`/`diagonal`/`diag_embed`/`trace`, `bucketize`/`searchsorted`, `bincount`, exact `Int64` `TopK`/`kthvalue`/`median`/`nanmedian`/`mode`, `hypot`, `heaviside`, `fmax`/`fmin`, `allclose(equal_nan=True)`, `bilinear`, `linalg_cross`)

use std::io::{Cursor, Write};

use onnx_runtime_ir::DataType;
#[cfg(feature = "session")]
use onnx_runtime_session::{DevicePreference, Tensor};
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

fn has_op(graph: &onnx_runtime_ir::Graph, op_type: &str) -> bool {
    graph.nodes().iter().any(|(_, n)| n.op_type == op_type)
}

#[cfg(feature = "session")]
fn t_f32(shape: &[usize], data: &[f32]) -> Tensor {
    Tensor::from_f32(shape, data).unwrap()
}

#[cfg(feature = "session")]
fn t_i64(shape: &[usize], data: &[i64]) -> Tensor {
    Tensor::from_i64(shape, data).unwrap()
}

#[cfg(feature = "session")]
fn t_bool(shape: &[usize], data: &[bool]) -> Tensor {
    let bytes: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
    Tensor::from_raw(DataType::Bool, shape.to_vec(), &bytes).unwrap()
}

#[cfg(feature = "session")]
fn to_vec_i32(t: &Tensor) -> Vec<i32> {
    t.as_bytes()
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[cfg(feature = "session")]
fn to_vec_bool(t: &Tensor) -> Vec<bool> {
    t.as_bytes().iter().map(|&b| b != 0).collect()
}

#[cfg(feature = "session")]
fn assert_f32_close(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual={actual:?} expected={expected:?}"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol || (a.is_nan() && e.is_nan()),
            "index {i}: actual={a} expected={e} (tol={tol})\nactual={actual:?}\nexpected={expected:?}"
        );
    }
}

// ============================================================================
// 1. Higher-Order Ops (HOP): cond, while_loop, scan, invoke_subgraph, auto_functionalized[_v2]
// ============================================================================

#[test]
fn hop_cond_while_scan_invoke_and_auto_functionalized_ir_and_execution() {
    // --- 1a. higher_order.cond -> ONNX If with lexical outer capture ---
    let true_graph = json!({
        "inputs": [{"as_tensor": {"name": "tx"}}],
        "outputs": [{"as_tensor": {"name": "tout"}}],
        "nodes": [
            {
                "target": "torch.ops.aten.mul.Scalar",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "tx"}}},
                    {"name": "other", "arg": {"as_float": 2.0}}
                ],
                "outputs": [{"as_tensor": {"name": "tscaled"}}],
                "name": "t_mul"
            },
            {
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "tscaled"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "bias"}}}
                ],
                "outputs": [{"as_tensor": {"name": "tout"}}],
                "name": "t_add_cap"
            }
        ],
        "tensor_values": {
            "tx": dense_meta(7, &[3]),
            "tscaled": dense_meta(7, &[3]),
            "tout": dense_meta(7, &[3])
        }
    });
    let false_graph = json!({
        "inputs": [{"as_tensor": {"name": "fx"}}],
        "outputs": [{"as_tensor": {"name": "fout"}}],
        "nodes": [
            {
                "target": "torch.ops.aten.sub.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "fx"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "bias"}}}
                ],
                "outputs": [{"as_tensor": {"name": "fout"}}],
                "name": "f_sub_cap"
            }
        ],
        "tensor_values": {
            "fx": dense_meta(7, &[3]),
            "fout": dense_meta(7, &[3])
        }
    });
    let cond_pt2 = build_stateless_pt2(
        &[("pred", 12, &[]), ("x", 7, &[3]), ("bias", 7, &[3])],
        &["y"],
        json!([{
            "target": "torch.ops.higher_order.cond",
            "inputs": [
                {"name": "pred", "arg": {"as_tensor": {"name": "pred"}}},
                {"name": "true_fn", "arg": {"as_graph": {"name": "true_g", "graph": true_graph}}},
                {"name": "false_fn", "arg": {"as_graph": {"name": "false_g", "graph": false_graph}}},
                {"name": "operands", "arg": {"as_tensors": [{"name": "x"}]}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "name": "cond_node"
        }]),
        vec![("y", 7, &[3])],
    );
    let cond_imp = import_pt2_bytes(&cond_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&cond_imp.graph, "If"));

    #[cfg(feature = "session")]
    {
        let mut sess = cond_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(&[3], &[1.0, 2.0, 3.0]);
        let bias = t_f32(&[3], &[0.5, 1.0, 1.5]);
        let p_true = t_bool(&[], &[true]);
        let out_t = sess
            .run(&[("pred", &p_true), ("x", &x), ("bias", &bias)])
            .unwrap();
        assert_f32_close(&out_t[0].to_vec_f32(), &[2.5, 5.0, 7.5], 1e-5);

        let p_false = t_bool(&[], &[false]);
        let out_f = sess
            .run(&[("pred", &p_false), ("x", &x), ("bias", &bias)])
            .unwrap();
        assert_f32_close(&out_f[0].to_vec_f32(), &[0.5, 1.0, 1.5], 1e-5);
    }

    // --- 1b. higher_order.while_loop -> ONNX Loop ---
    let cond_fn = json!({
        "inputs": [{"as_tensor": {"name": "c_acc"}}, {"as_tensor": {"name": "c_lim"}}],
        "outputs": [{"as_tensor": {"name": "c_out"}}],
        "nodes": [{
            "target": "torch.ops.aten.lt.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "c_acc"}}},
                {"name": "other", "arg": {"as_tensor": {"name": "c_lim"}}}
            ],
            "outputs": [{"as_tensor": {"name": "c_out"}}],
            "name": "wl_lt"
        }],
        "tensor_values": {
            "c_acc": dense_meta(5, &[]),
            "c_lim": dense_meta(5, &[]),
            "c_out": dense_meta(12, &[])
        }
    });
    let body_fn = json!({
        "inputs": [{"as_tensor": {"name": "b_acc"}}, {"as_tensor": {"name": "b_lim"}}],
        "outputs": [{"as_tensor": {"name": "b_next"}}],
        "nodes": [{
            "target": "torch.ops.aten.add.Scalar",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}},
                {"name": "other", "arg": {"as_int": 3}}
            ],
            "outputs": [{"as_tensor": {"name": "b_next"}}],
            "name": "wl_add"
        }],
        "tensor_values": {
            "b_acc": dense_meta(5, &[]),
            "b_lim": dense_meta(5, &[]),
            "b_next": dense_meta(5, &[])
        }
    });
    let wl_pt2 = build_stateless_pt2(
        &[("init_acc", 5, &[]), ("limit", 5, &[])],
        &["final_acc"],
        json!([{
            "target": "torch.ops.higher_order.while_loop",
            "inputs": [
                {"name": "cond_fn", "arg": {"as_graph": {"name": "wl_cond", "graph": cond_fn}}},
                {"name": "body_fn", "arg": {"as_graph": {"name": "wl_body", "graph": body_fn}}},
                {"name": "carried_inputs", "arg": {"as_tensors": [{"name": "init_acc"}]}},
                {"name": "additional_inputs", "arg": {"as_tensors": [{"name": "limit"}]}}
            ],
            "outputs": [{"as_tensor": {"name": "final_acc"}}],
            "name": "while_node"
        }]),
        vec![("final_acc", 5, &[])],
    );
    let wl_imp = import_pt2_bytes(&wl_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&wl_imp.graph, "Loop"));

    #[cfg(feature = "session")]
    {
        let mut sess = wl_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let a0 = t_i64(&[], &[0]);
        let lim = t_i64(&[], &[10]);
        let res = sess.run(&[("init_acc", &a0), ("limit", &lim)]).unwrap();
        assert_eq!(res[0].to_vec_i64(), vec![12]);

        // 0 iterations when initial condition is false:
        let a15 = t_i64(&[], &[15]);
        let res0 = sess.run(&[("init_acc", &a15), ("limit", &lim)]).unwrap();
        assert_eq!(res0[0].to_vec_i64(), vec![15]);
    }

    // --- 1c. higher_order.scan (forward + reverse) -> ONNX Loop ---
    for reverse in [false, true] {
        let combine_fn = json!({
            "inputs": [{"as_tensor": {"name": "carry"}}, {"as_tensor": {"name": "x_t"}}],
            "outputs": [{"as_tensor": {"name": "next_carry"}}, {"as_tensor": {"name": "y_t"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "carry"}}},
                        {"name": "other", "arg": {"as_tensor": {"name": "x_t"}}}
                    ],
                    "outputs": [{"as_tensor": {"name": "next_carry"}}],
                    "name": "sc_add"
                },
                {
                    "target": "torch.ops.aten.mul.Scalar",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "next_carry"}}},
                        {"name": "other", "arg": {"as_float": 2.0}}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_t"}}],
                    "name": "sc_mul"
                }
            ],
            "tensor_values": {
                "carry": dense_meta(7, &[2]),
                "x_t": dense_meta(7, &[2]),
                "next_carry": dense_meta(7, &[2]),
                "y_t": dense_meta(7, &[2])
            }
        });
        let scan_pt2 = build_stateless_pt2(
            &[("c0", 7, &[2]), ("xs", 7, &[3, 2])],
            &["c_final", "ys"],
            json!([{
                "target": "torch.ops.higher_order.scan",
                "inputs": [
                    {"name": "combine_fn", "arg": {"as_graph": {"name": "comb", "graph": combine_fn}}},
                    {"name": "init", "arg": {"as_tensors": [{"name": "c0"}]}},
                    {"name": "xs", "arg": {"as_tensors": [{"name": "xs"}]}},
                    {"name": "additional_inputs", "arg": {"as_tensors": []}},
                    {"name": "reverse", "arg": {"as_bool": reverse}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "c_final"}},
                    {"as_tensor": {"name": "ys"}}
                ],
                "name": "scan_node"
            }]),
            vec![("c_final", 7, &[2]), ("ys", 7, &[3, 2])],
        );
        let scan_imp = import_pt2_bytes(&scan_pt2, &ImportOptions::default()).unwrap();
        assert!(has_op(&scan_imp.graph, "Scan"));
        assert!(!has_op(&scan_imp.graph, "Loop"));

        #[cfg(feature = "session")]
        {
            let mut sess = scan_imp
                .into_session_builder()
                .device(DevicePreference::Cpu)
                .build()
                .unwrap();
            let c0 = t_f32(&[2], &[0.0, 0.0]);
            let xs = t_f32(&[3, 2], &[1.0, 10.0, 2.0, 20.0, 3.0, 30.0]);
            let out = sess.run(&[("c0", &c0), ("xs", &xs)]).unwrap();
            assert_f32_close(&out[0].to_vec_f32(), &[6.0, 60.0], 1e-5);
            let expected_ys = if !reverse {
                // cumsum: [1,10], [3,30], [6,60] * 2
                vec![2.0, 20.0, 6.0, 60.0, 12.0, 120.0]
            } else {
                // reverse cumsum aligned with xs: [6,60], [5,50], [3,30] * 2
                vec![12.0, 120.0, 10.0, 100.0, 6.0, 60.0]
            };
            assert_f32_close(&out[1].to_vec_f32(), &expected_ys, 1e-5);
        }
    }

    // --- 1d. higher_order.invoke_subgraph + auto_functionalized + auto_functionalized_v2 ---
    let sub_g = json!({
        "inputs": [{"as_tensor": {"name": "a"}}, {"as_tensor": {"name": "b"}}],
        "outputs": [{"as_tensor": {"name": "s"}}],
        "nodes": [{
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}},
                {"name": "other", "arg": {"as_tensor": {"name": "b"}}}
            ],
            "outputs": [{"as_tensor": {"name": "s"}}],
            "name": "sub_add"
        }],
        "tensor_values": {
            "a": dense_meta(7, &[4]),
            "b": dense_meta(7, &[4]),
            "s": dense_meta(7, &[4])
        }
    });
    let af_pt2 = build_stateless_pt2(
        &[("x", 7, &[4]), ("y", 7, &[4]), ("patch", 7, &[2])],
        &["inv_out", "af1_mut", "af2_mut"],
        json!([
            {
                "target": "torch.ops.higher_order.invoke_subgraph",
                "inputs": [
                    {"name": "subgraph", "arg": {"as_graph": {"name": "sub0", "graph": sub_g}}},
                    {"name": "identifier", "arg": {"as_string": "sub0"}},
                    {"name": "op0", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "op1", "arg": {"as_tensor": {"name": "y"}}}
                ],
                "outputs": [{"as_tensor": {"name": "inv_out"}}],
                "name": "invoke_node"
            },
            {
                "target": "torch.ops.higher_order.auto_functionalized",
                "inputs": [
                    {"name": "_mutable_op", "arg": {"as_operator": "torch.ops.aten.add_.Tensor"}},
                    {"name": "self", "arg": {"as_tensor": {"name": "inv_out"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "y"}}}
                ],
                "outputs": [
                    {"as_none": true},
                    {"as_tensor": {"name": "af1_mut"}}
                ],
                "name": "af1_node"
            },
            {
                "target": "torch.ops.higher_order.auto_functionalized_v2",
                "inputs": [
                    {"name": "_mutable_op", "arg": {"as_operator": "torch.ops.aten.copy_.default"}},
                    {"name": "self_base_index", "arg": {"as_int": 0}},
                    {"name": "self_slice_dim", "arg": {"as_int": 0}},
                    {"name": "self_slice_start", "arg": {"as_int": 1}},
                    {"name": "self_slice_end", "arg": {"as_int": 3}},
                    {"name": "src", "arg": {"as_tensor": {"name": "patch"}}},
                    {"name": "_all_bases", "arg": {"as_tensors": [{"name": "af1_mut"}]}}
                ],
                "outputs": [
                    {"as_none": true},
                    {"as_tensor": {"name": "af2_mut"}}
                ],
                "name": "af2_node"
            }
        ]),
        vec![
            ("inv_out", 7, &[4]),
            ("af1_mut", 7, &[4]),
            ("af2_mut", 7, &[4]),
        ],
    );
    let af_imp = import_pt2_bytes(&af_pt2, &ImportOptions::default()).unwrap();
    #[cfg(not(feature = "session"))]
    let _ = af_imp;
    #[cfg(feature = "session")]
    {
        let mut sess = af_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let y = t_f32(&[4], &[10.0, 20.0, 30.0, 40.0]);
        let patch = t_f32(&[2], &[-5.0, -6.0]);
        let outs = sess
            .run(&[("x", &x), ("y", &y), ("patch", &patch)])
            .unwrap();
        assert_f32_close(&outs[0].to_vec_f32(), &[11.0, 22.0, 33.0, 44.0], 1e-5);
        assert_f32_close(&outs[1].to_vec_f32(), &[21.0, 42.0, 63.0, 84.0], 1e-5);
        // Slice [1..3] overwritten with [-5.0, -6.0]:
        assert_f32_close(&outs[2].to_vec_f32(), &[21.0, -5.0, -6.0, 84.0], 1e-5);
    }
}

// ============================================================================
// 2. Sequences: SequenceType, SplitToSequence, SequenceAt/Length/Insert/Erase,
//    ConcatFromSequence, variadic Split fast path, tensor_split, repeat_interleave.Tensor
// ============================================================================

#[test]
fn sequences_container_ops_and_variadic_split_fast_path() {
    // Dynamic sequence pipeline: SplitToSequence -> SequenceInsert -> SequenceErase -> SequenceAt + SequenceLength + ConcatFromSequence
    let seq_pt2 = build_stateless_pt2(
        &[("x", 7, &[4, 2]), ("extra", 7, &[2, 2])],
        &["item0", "seq_len", "cat_out"],
        json!([
            {
                "target": "torch.ops.aten.split.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "split_size", "arg": {"as_int": 2}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "seq0"}}],
                "name": "split_seq"
            },
            {
                "target": "torch.ops.aten.append.t",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "seq0"}}},
                    {"name": "el", "arg": {"as_tensor": {"name": "extra"}}}
                ],
                "outputs": [{"as_tensor": {"name": "seq1"}}],
                "name": "append_seq"
            },
            {
                "target": "torch.ops.aten.delete.t",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "seq1"}}},
                    {"name": "position", "arg": {"as_int": 1}}
                ],
                "outputs": [{"as_tensor": {"name": "seq2"}}],
                "name": "erase_seq"
            },
            {
                "target": "operator.getitem",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "seq2"}}},
                    {"name": "index", "arg": {"as_int": 1}}
                ],
                "outputs": [{"as_tensor": {"name": "item0"}}],
                "name": "seq_at"
            },
            {
                "target": "operator.len",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "seq2"}}}
                ],
                "outputs": [{"as_tensor": {"name": "seq_len"}}],
                "name": "seq_len_op"
            },
            {
                "target": "torch.ops.aten.cat.default",
                "inputs": [
                    {"name": "tensors", "arg": {"as_tensor": {"name": "seq2"}}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "cat_out"}}],
                "name": "cat_from_seq"
            }
        ]),
        vec![
            ("item0", 7, &[2, 2]),
            ("seq_len", 5, &[]),
            ("cat_out", 7, &[4, 2]),
        ],
    );
    let seq_imp = import_pt2_bytes(&seq_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&seq_imp.graph, "SplitToSequence"));
    assert!(has_op(&seq_imp.graph, "SequenceInsert"));
    assert!(has_op(&seq_imp.graph, "SequenceErase"));
    assert!(has_op(&seq_imp.graph, "SequenceAt"));
    assert!(has_op(&seq_imp.graph, "SequenceLength"));
    assert!(has_op(&seq_imp.graph, "ConcatFromSequence"));

    #[cfg(feature = "session")]
    {
        let mut sess = seq_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(&[4, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let extra = t_f32(&[2, 2], &[9.0, 10.0, 11.0, 12.0]);
        let outs = sess.run(&[("x", &x), ("extra", &extra)]).unwrap();
        // seq0 = [[1,2;3,4], [5,6;7,8]] -> append extra -> erase index 1 -> [[1,2;3,4], [9,10;11,12]]
        assert_f32_close(&outs[0].to_vec_f32(), &[9.0, 10.0, 11.0, 12.0], 1e-5);
        assert_eq!(outs[1].to_vec_i64(), vec![2]);
        assert_f32_close(
            &outs[2].to_vec_f32(),
            &[1.0, 2.0, 3.0, 4.0, 9.0, 10.0, 11.0, 12.0],
            1e-5,
        );
    }

    // Variadic Split fast path + tensor_split.sections + repeat_interleave.Tensor
    let fast_pt2 = build_stateless_pt2(
        &[("x", 7, &[5]), ("reps", 5, &[3])],
        &["s0", "s1", "s2", "ri"],
        json!([
            {
                "target": "torch.ops.aten.tensor_split.sections",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "sections", "arg": {"as_int": 3}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensors": [{"name": "s0"}, {"name": "s1"}, {"name": "s2"}]}],
                "name": "tsplit"
            },
            {
                "target": "torch.ops.aten.repeat_interleave.Tensor",
                "inputs": [
                    {"name": "repeats", "arg": {"as_tensor": {"name": "reps"}}}
                ],
                "outputs": [{"as_tensor": {"name": "ri"}}],
                "name": "ri_op"
            }
        ]),
        vec![
            ("s0", 7, &[2]),
            ("s1", 7, &[2]),
            ("s2", 7, &[1]),
            ("ri", 5, &[6]),
        ],
    );
    let fast_imp = import_pt2_bytes(&fast_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&fast_imp.graph, "Split"));
    assert!(!has_op(&fast_imp.graph, "SplitToSequence"));

    #[cfg(feature = "session")]
    {
        let mut sess = fast_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(&[5], &[10.0, 20.0, 30.0, 40.0, 50.0]);
        let reps = t_i64(&[3], &[1, 2, 3]);
        let outs = sess.run(&[("x", &x), ("reps", &reps)]).unwrap();
        assert_f32_close(&outs[0].to_vec_f32(), &[10.0, 20.0], 1e-5);
        assert_f32_close(&outs[1].to_vec_f32(), &[30.0, 40.0], 1e-5);
        assert_f32_close(&outs[2].to_vec_f32(), &[50.0], 1e-5);
        assert_eq!(outs[3].to_vec_i64(), vec![0, 1, 1, 2, 2, 2]);
    }
}

// ============================================================================
// 3. Quantization: quantized_decomposed + torchao blockwise opset 29 Q/DQ + int8pack_mm
// ============================================================================

#[test]
fn quantization_per_tensor_per_channel_and_torchao_blockwise_opset29() {
    let q_pt2 = build_stateless_pt2(
        &[
            ("x", 7, &[2, 8]),
            ("scale_1d", 7, &[1]),
            ("zp_1d", 5, &[1]),
            ("ch_scale", 7, &[2]),
            ("ch_zp", 5, &[2]),
            ("blk_scale", 7, &[2, 2]),
            ("blk_zp", 5, &[2, 2]),
        ],
        &["pt_deq", "pc_deq", "blk_deq", "chosen_s", "chosen_zp"],
        json!([
            // Per-tensor (.tensor overload with [1] scale/zp!)
            {
                "target": "torch.ops.quantized_decomposed.quantize_per_tensor.tensor",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "scale_1d"}}},
                    {"name": "zero_point", "arg": {"as_tensor": {"name": "zp_1d"}}},
                    {"name": "quant_min", "arg": {"as_int": -128}},
                    {"name": "quant_max", "arg": {"as_int": 127}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "pt_q"}}],
                "name": "q_pt"
            },
            {
                "target": "torch.ops.quantized_decomposed.dequantize_per_tensor.tensor",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "pt_q"}}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "scale_1d"}}},
                    {"name": "zero_point", "arg": {"as_tensor": {"name": "zp_1d"}}},
                    {"name": "quant_min", "arg": {"as_int": -128}},
                    {"name": "quant_max", "arg": {"as_int": 127}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "pt_deq"}}],
                "name": "dq_pt"
            },
            // Per-channel along axis 0
            {
                "target": "torch.ops.quantized_decomposed.quantize_per_channel.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "scales", "arg": {"as_tensor": {"name": "ch_scale"}}},
                    {"name": "zero_points", "arg": {"as_tensor": {"name": "ch_zp"}}},
                    {"name": "axis", "arg": {"as_int": 0}},
                    {"name": "quant_min", "arg": {"as_int": -128}},
                    {"name": "quant_max", "arg": {"as_int": 127}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "pc_q"}}],
                "name": "q_pc"
            },
            {
                "target": "torch.ops.quantized_decomposed.dequantize_per_channel.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "pc_q"}}},
                    {"name": "scales", "arg": {"as_tensor": {"name": "ch_scale"}}},
                    {"name": "zero_points", "arg": {"as_tensor": {"name": "ch_zp"}}},
                    {"name": "axis", "arg": {"as_int": 0}},
                    {"name": "quant_min", "arg": {"as_int": -128}},
                    {"name": "quant_max", "arg": {"as_int": 127}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "pc_deq"}}],
                "name": "dq_pc"
            },
            // torchao blockwise [1, 4] -> native opset 29 QuantizeLinear/DequantizeLinear(axis=1, block_size=4)
            {
                "target": "torch.ops.torchao.quantize_affine.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "block_size", "arg": {"as_ints": [1, 4]}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "blk_scale"}}},
                    {"name": "zero_point", "arg": {"as_tensor": {"name": "blk_zp"}}},
                    {"name": "output_dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "blk_q"}}],
                "name": "q_blk"
            },
            {
                "target": "torch.ops.torchao.dequantize_affine.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "blk_q"}}},
                    {"name": "block_size", "arg": {"as_ints": [1, 4]}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "blk_scale"}}},
                    {"name": "zero_point", "arg": {"as_tensor": {"name": "blk_zp"}}},
                    {"name": "input_dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "blk_deq"}}],
                "name": "dq_blk"
            },
            // choose_qparams.tensor
            {
                "target": "torch.ops.quantized_decomposed.choose_qparams.tensor",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "quant_min", "arg": {"as_int": 0}},
                    {"name": "quant_max", "arg": {"as_int": 255}},
                    {"name": "eps", "arg": {"as_float": 1e-6}},
                    {"name": "dtype", "arg": {"as_scalar_type": 1}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "chosen_s"}},
                    {"as_tensor": {"name": "chosen_zp"}}
                ],
                "name": "choose_qp"
            }
        ]),
        vec![
            ("pt_q", 2, &[2, 8]),
            ("pt_deq", 7, &[2, 8]),
            ("pc_q", 2, &[2, 8]),
            ("pc_deq", 7, &[2, 8]),
            ("blk_q", 2, &[2, 8]),
            ("blk_deq", 7, &[2, 8]),
            ("chosen_s", 8, &[1]),
            ("chosen_zp", 5, &[1]),
        ],
    );
    let q_imp = import_pt2_bytes(&q_pt2, &ImportOptions::default()).unwrap();
    // Verify native opset 29 block_size=4 attribute was emitted on QuantizeLinear & DequantizeLinear!
    let has_blockwise_q = q_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "QuantizeLinear"
            && n.attr("block_size").and_then(|a| a.as_int()) == Some(4)
            && n.attr("axis").and_then(|a| a.as_int()) == Some(1)
    });
    let has_blockwise_dq = q_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "DequantizeLinear"
            && n.attr("block_size").and_then(|a| a.as_int()) == Some(4)
            && n.attr("axis").and_then(|a| a.as_int()) == Some(1)
    });
    assert!(
        has_blockwise_q,
        "expected native block_size=4 QuantizeLinear"
    );
    assert!(
        has_blockwise_dq,
        "expected native block_size=4 DequantizeLinear"
    );

    #[cfg(feature = "session")]
    {
        let mut sess = q_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let data: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * 0.5).collect();
        let x = t_f32(&[2, 8], &data);
        let scale_1d = t_f32(&[1], &[0.5]);
        let zp_1d = t_i64(&[1], &[0]);
        let ch_scale = t_f32(&[2], &[0.5, 0.25]);
        let ch_zp = t_i64(&[2], &[0, 0]);
        let blk_scale = t_f32(&[2, 2], &[0.5, 0.25, 0.5, 0.25]);
        let blk_zp = t_i64(&[2, 2], &[0, 0, 0, 0]);
        let outs = sess
            .run(&[
                ("x", &x),
                ("scale_1d", &scale_1d),
                ("zp_1d", &zp_1d),
                ("ch_scale", &ch_scale),
                ("ch_zp", &ch_zp),
                ("blk_scale", &blk_scale),
                ("blk_zp", &blk_zp),
            ])
            .unwrap();
        // Exact multiples of 0.5 and 0.25 round-trip losslessly!
        assert_f32_close(&outs[0].to_vec_f32(), &data, 1e-5);
        assert_f32_close(&outs[1].to_vec_f32(), &data, 1e-5);
        assert_f32_close(&outs[2].to_vec_f32(), &data, 1e-5);
        assert_eq!(outs[3].dtype, DataType::Float64);
        assert_eq!(outs[3].shape, vec![1]);
        let chosen_s = f64::from_le_bytes(outs[3].as_bytes().try_into().unwrap());
        assert!(chosen_s > 0.0);
        assert_eq!(outs[4].shape, vec![1]);
    }
}

// ============================================================================
// 4. Vision: GridSample, AffineGrid, Col2Im/im2col, opset 29 Resize, DeformConv,
//    RoiAlign, NonMaxSuppression, DepthToSpace(CRD) & SpaceToDepth(CRD)
// ============================================================================

#[test]
fn vision_opset29_ops_ir_and_execution() {
    let vis_pt2 = build_stateless_pt2(
        &[
            ("img", 7, &[1, 4, 2, 2]),
            ("theta", 7, &[1, 2, 3]),
            ("feat", 7, &[1, 1, 4, 4]),
            ("rois", 7, &[1, 5]),
            ("boxes", 7, &[2, 4]),
            ("scores", 7, &[2]),
        ],
        &[
            "ps_roundtrip",
            "grid_out",
            "sampled",
            "unfolded",
            "folded",
            "resized_aa",
            "roi_out",
            "nms_out",
        ],
        json!([
            // pixel_shuffle -> DepthToSpace(CRD) -> pixel_unshuffle -> SpaceToDepth(CRD)
            {
                "target": "torch.ops.aten.pixel_shuffle.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "img"}}},
                    {"name": "upscale_factor", "arg": {"as_int": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "ps"}}],
                "name": "pixel_shuffle"
            },
            {
                "target": "torch.ops.aten.pixel_unshuffle.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ps"}}},
                    {"name": "downscale_factor", "arg": {"as_int": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "ps_roundtrip"}}],
                "name": "pixel_unshuffle"
            },
            // affine_grid_generator -> AffineGrid + grid_sampler_2d -> GridSample
            {
                "target": "torch.ops.aten.affine_grid_generator.default",
                "inputs": [
                    {"name": "theta", "arg": {"as_tensor": {"name": "theta"}}},
                    {"name": "size", "arg": {"as_ints": [1, 1, 4, 4]}},
                    {"name": "align_corners", "arg": {"as_bool": true}}
                ],
                "outputs": [{"as_tensor": {"name": "grid_out"}}],
                "name": "affine_grid"
            },
            {
                "target": "torch.ops.aten.grid_sampler_2d.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "feat"}}},
                    {"name": "grid", "arg": {"as_tensor": {"name": "grid_out"}}},
                    {"name": "interpolation_mode", "arg": {"as_int": 0}},
                    {"name": "padding_mode", "arg": {"as_int": 0}},
                    {"name": "align_corners", "arg": {"as_bool": true}}
                ],
                "outputs": [{"as_tensor": {"name": "sampled"}}],
                "name": "grid_sample"
            },
            // im2col -> col2im round-trip (stride=2, kernel=2 -> non-overlapping exact identity!)
            {
                "target": "torch.ops.aten.im2col.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "feat"}}},
                    {"name": "kernel_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "dilation", "arg": {"as_ints": [1, 1]}},
                    {"name": "padding", "arg": {"as_ints": [0, 0]}},
                    {"name": "stride", "arg": {"as_ints": [2, 2]}}
                ],
                "outputs": [{"as_tensor": {"name": "unfolded"}}],
                "name": "im2col"
            },
            {
                "target": "torch.ops.aten.col2im.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "unfolded"}}},
                    {"name": "output_size", "arg": {"as_ints": [4, 4]}},
                    {"name": "kernel_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "dilation", "arg": {"as_ints": [1, 1]}},
                    {"name": "padding", "arg": {"as_ints": [0, 0]}},
                    {"name": "stride", "arg": {"as_ints": [2, 2]}}
                ],
                "outputs": [{"as_tensor": {"name": "folded"}}],
                "name": "col2im"
            },
            // upsample_bicubic2d -> opset 29 Resize(mode="cubic", cubic_coeff_a=-0.75, axes=[2,3])
            {
                "target": "torch.ops.aten.upsample_bicubic2d.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "feat"}}},
                    {"name": "output_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "align_corners", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "resized_aa"}}],
                "name": "resize_cubic"
            },
            // torchvision.roi_align -> RoiAlign
            {
                "target": "torch.ops.torchvision.roi_align.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "feat"}}},
                    {"name": "rois", "arg": {"as_tensor": {"name": "rois"}}},
                    {"name": "spatial_scale", "arg": {"as_float": 1.0}},
                    {"name": "pooled_height", "arg": {"as_int": 2}},
                    {"name": "pooled_width", "arg": {"as_int": 2}},
                    {"name": "sampling_ratio", "arg": {"as_int": 1}},
                    {"name": "aligned", "arg": {"as_bool": true}}
                ],
                "outputs": [{"as_tensor": {"name": "roi_out"}}],
                "name": "roi_align"
            },
            // torchvision.nms -> NonMaxSuppression
            {
                "target": "torch.ops.torchvision.nms.default",
                "inputs": [
                    {"name": "boxes", "arg": {"as_tensor": {"name": "boxes"}}},
                    {"name": "scores", "arg": {"as_tensor": {"name": "scores"}}},
                    {"name": "iou_threshold", "arg": {"as_float": 0.5}}
                ],
                "outputs": [{"as_tensor": {"name": "nms_out"}}],
                "name": "nms"
            }
        ]),
        vec![
            ("ps", 7, &[1, 1, 4, 4]),
            ("ps_roundtrip", 7, &[1, 4, 2, 2]),
            ("grid_out", 7, &[1, 4, 4, 2]),
            ("sampled", 7, &[1, 1, 4, 4]),
            ("unfolded", 7, &[1, 4, 4]),
            ("folded", 7, &[1, 1, 4, 4]),
            ("resized_aa", 7, &[1, 1, 2, 2]),
            ("roi_out", 7, &[1, 1, 2, 2]),
            ("nms_out", 5, &[1]),
        ],
    );
    let vis_imp = import_pt2_bytes(&vis_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&vis_imp.graph, "DepthToSpace"));
    assert!(has_op(&vis_imp.graph, "SpaceToDepth"));
    assert!(has_op(&vis_imp.graph, "AffineGrid"));
    assert!(has_op(&vis_imp.graph, "GridSample"));
    assert!(has_op(&vis_imp.graph, "Col2Im"));
    assert!(has_op(&vis_imp.graph, "Resize"));
    assert!(has_op(&vis_imp.graph, "RoiAlign"));
    assert!(has_op(&vis_imp.graph, "NonMaxSuppression"));
    // Verify SpaceToDepth uses opset 28+ mode="CRD" and Resize uses cubic_coeff_a=-0.75 & axes=[2,3]!
    assert!(vis_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "SpaceToDepth" && n.attr("mode").and_then(|a| a.as_str()) == Some("CRD")
    }));
    assert!(vis_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "Resize"
            && n.attr("mode").and_then(|a| a.as_str()) == Some("cubic")
            && n.attr("cubic_coeff_a").and_then(|a| a.as_float()) == Some(-0.75)
            && n.attr("axes").and_then(|a| a.as_ints()) == Some(&[2, 3])
    }));

    // Also verify antialiased bilinear & bicubic Resize (`antialias=1`, `exclude_outside=1`,
    // `cubic_coeff_a=-0.5` for bicubic) end-to-end on CPU EP against exact PyTorch 2.15 outputs,
    // and verify `antialias=true` + `align_corners=true` is rejected cleanly.
    let aa_pt2 = build_stateless_pt2(
        &[("ramp6", 7, &[1, 1, 6, 6])],
        &["aa_bi", "aa_bic"],
        json!([
            {
                "target": "torch.ops.aten._upsample_bilinear2d_aa.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ramp6"}}},
                    {"name": "output_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "align_corners", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "aa_bi"}}],
                "name": "resize_aa_bi"
            },
            {
                "target": "torch.ops.aten._upsample_bicubic2d_aa.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ramp6"}}},
                    {"name": "output_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "align_corners", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "aa_bic"}}],
                "name": "resize_aa_bic"
            }
        ]),
        vec![("aa_bi", 7, &[1, 1, 2, 2]), ("aa_bic", 7, &[1, 1, 2, 2])],
    );
    let aa_imp = import_pt2_bytes(&aa_pt2, &ImportOptions::default()).unwrap();
    assert!(aa_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "Resize"
            && n.attr("mode").and_then(|a| a.as_str()) == Some("linear")
            && n.attr("antialias").and_then(|a| a.as_int()) == Some(1)
            && n.attr("exclude_outside").and_then(|a| a.as_int()) == Some(1)
            && n.attr("axes").and_then(|a| a.as_ints()) == Some(&[2, 3])
    }));
    assert!(aa_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "Resize"
            && n.attr("mode").and_then(|a| a.as_str()) == Some("cubic")
            && n.attr("antialias").and_then(|a| a.as_int()) == Some(1)
            && n.attr("exclude_outside").and_then(|a| a.as_int()) == Some(1)
            && n.attr("cubic_coeff_a").and_then(|a| a.as_float()) == Some(-0.5)
    }));

    // Antialiased upsample with `align_corners=true` must fail closed cleanly.
    let aa_ac_pt2 = build_stateless_pt2(
        &[("ramp6", 7, &[1, 1, 6, 6])],
        &["aa_ac"],
        json!([{
            "target": "torch.ops.aten._upsample_bilinear2d_aa.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "ramp6"}}},
                {"name": "output_size", "arg": {"as_ints": [2, 2]}},
                {"name": "align_corners", "arg": {"as_bool": true}}
            ],
            "outputs": [{"as_tensor": {"name": "aa_ac"}}],
            "name": "resize_aa_ac"
        }]),
        vec![("aa_ac", 7, &[1, 1, 2, 2])],
    );
    assert!(
        import_pt2_bytes(&aa_ac_pt2, &ImportOptions::default()).is_err(),
        "antialiased upsample with align_corners=true must be rejected cleanly"
    );

    #[cfg(feature = "session")]
    {
        let mut aa_sess = aa_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let ramp6: Vec<f32> = (1..=36).map(|i| i as f32).collect();
        let ramp6_t = t_f32(&[1, 1, 6, 6], &ramp6);
        let aa_outs = aa_sess.run(&[("ramp6", &ramp6_t)]).unwrap();
        // Exact PyTorch 2.15 F.interpolate(ramp6, (2, 2), mode=..., align_corners=False, antialias=True):
        assert_f32_close(&aa_outs[0].to_vec_f32(), &[9.75, 12.25, 24.75, 27.25], 1e-4);
        assert_f32_close(
            &aa_outs[1].to_vec_f32(),
            &[8.921_053, 11.657_895, 25.342_106, 28.078_947],
            1e-4,
        );
    }

    #[cfg(feature = "session")]
    {
        let mut sess = vis_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let img_data: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let img = t_f32(&[1, 4, 2, 2], &img_data);
        // Identity affine transform [[1, 0, 0], [0, 1, 0]]
        let theta = t_f32(&[1, 2, 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let feat_data: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let feat = t_f32(&[1, 1, 4, 4], &feat_data);
        let rois = t_f32(&[1, 5], &[0.0, 0.0, 0.0, 4.0, 4.0]);
        // Two overlapping boxes: box 0 has higher score -> only box 0 kept.
        let boxes = t_f32(&[2, 4], &[0.0, 0.0, 10.0, 10.0, 1.0, 1.0, 10.0, 10.0]);
        let scores = t_f32(&[2], &[0.9, 0.7]);

        let outs = sess
            .run(&[
                ("img", &img),
                ("theta", &theta),
                ("feat", &feat),
                ("rois", &rois),
                ("boxes", &boxes),
                ("scores", &scores),
            ])
            .unwrap();
        // pixel_unshuffle(pixel_shuffle(img)) == img (verifies CRD SpaceToDepth!)
        assert_f32_close(&outs[0].to_vec_f32(), &img_data, 1e-5);
        // Identity AffineGrid + GridSample == feat!
        assert_f32_close(&outs[2].to_vec_f32(), &feat_data, 1e-4);
        // Col2Im(im2col(feat, k=2, s=2)) == feat!
        assert_f32_close(&outs[4].to_vec_f32(), &feat_data, 1e-5);
        assert_eq!(outs[5].shape, vec![1, 1, 2, 2]);
        assert_eq!(outs[6].shape, vec![1, 1, 2, 2]);
        assert_eq!(outs[7].to_vec_i64(), vec![0]);
    }
}

#[test]
fn vision_deform_conv2d_ir_and_execution() {
    let dc_pt2 = build_stateless_pt2(
        &[
            ("x", 7, &[1, 1, 3, 3]),
            ("w", 7, &[1, 1, 2, 2]),
            ("offset", 7, &[1, 8, 2, 2]),
            ("mask", 7, &[1, 4, 2, 2]),
            ("bias", 7, &[1]),
        ],
        &["y"],
        json!([{
            "target": "torch.ops.torchvision.deform_conv2d.default",
            "inputs": [
                {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "weight", "arg": {"as_tensor": {"name": "w"}}},
                {"name": "offset", "arg": {"as_tensor": {"name": "offset"}}},
                {"name": "mask", "arg": {"as_tensor": {"name": "mask"}}},
                {"name": "bias", "arg": {"as_tensor": {"name": "bias"}}},
                {"name": "stride_h", "arg": {"as_int": 1}},
                {"name": "stride_w", "arg": {"as_int": 1}},
                {"name": "pad_h", "arg": {"as_int": 0}},
                {"name": "pad_w", "arg": {"as_int": 0}},
                {"name": "dilation_h", "arg": {"as_int": 1}},
                {"name": "dilation_w", "arg": {"as_int": 1}},
                {"name": "groups", "arg": {"as_int": 1}},
                {"name": "offset_groups", "arg": {"as_int": 1}},
                {"name": "use_mask", "arg": {"as_bool": true}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "name": "dconv"
        }]),
        vec![("y", 7, &[1, 1, 2, 2])],
    );
    let dc_imp = import_pt2_bytes(&dc_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&dc_imp.graph, "DeformConv"));

    #[cfg(feature = "session")]
    {
        let mut sess = dc_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(
            &[1, 1, 3, 3],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        );
        let w = t_f32(&[1, 1, 2, 2], &[1.0, 1.0, 1.0, 1.0]);
        let offset = t_f32(&[1, 8, 2, 2], &[0.0; 32]);
        let mask = t_f32(&[1, 4, 2, 2], &[1.0; 16]);
        let bias = t_f32(&[1], &[0.5]);
        let outs = sess
            .run(&[
                ("x", &x),
                ("w", &w),
                ("offset", &offset),
                ("mask", &mask),
                ("bias", &bias),
            ])
            .unwrap();
        // Zero offsets + ones mask/weight + bias 0.5 => 2x2 box sums + 0.5: [12.5, 16.5, 24.5, 28.5]
        assert_f32_close(&outs[0].to_vec_f32(), &[12.5, 16.5, 24.5, 28.5], 1e-5);
    }
}

// ============================================================================
// 5. Recurrent: RNN, LSTM & GRU end-to-end CPU EP execution against PyTorch 2.15
// ============================================================================

#[test]
fn recurrent_rnn_gru_and_lstm_lowering_and_execution() {
    // 5a. Bidirectional batch_first RNN_tanh -> executes end-to-end on CPU EP!
    let rnn_pt2 = build_stateless_pt2(
        &[
            ("x", 7, &[1, 2, 2]),
            ("h0", 7, &[2, 1, 2]),
            ("w_ih_f", 7, &[2, 2]),
            ("w_hh_f", 7, &[2, 2]),
            ("b_ih_f", 7, &[2]),
            ("b_hh_f", 7, &[2]),
            ("w_ih_r", 7, &[2, 2]),
            ("w_hh_r", 7, &[2, 2]),
            ("b_ih_r", 7, &[2]),
            ("b_hh_r", 7, &[2]),
        ],
        &["y", "hn"],
        json!([{
            "target": "torch.ops.aten.rnn_tanh.input",
            "inputs": [
                {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "hx", "arg": {"as_tensor": {"name": "h0"}}},
                {"name": "params", "arg": {"as_tensors": [
                    {"name": "w_ih_f"}, {"name": "w_hh_f"}, {"name": "b_ih_f"}, {"name": "b_hh_f"},
                    {"name": "w_ih_r"}, {"name": "w_hh_r"}, {"name": "b_ih_r"}, {"name": "b_hh_r"}
                ]}},
                {"name": "has_biases", "arg": {"as_bool": true}},
                {"name": "num_layers", "arg": {"as_int": 1}},
                {"name": "dropout", "arg": {"as_float": 0.0}},
                {"name": "train", "arg": {"as_bool": false}},
                {"name": "bidirectional", "arg": {"as_bool": true}},
                {"name": "batch_first", "arg": {"as_bool": true}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}, {"as_tensor": {"name": "hn"}}],
            "name": "rnn_bi"
        }]),
        vec![("y", 7, &[1, 2, 4]), ("hn", 7, &[2, 1, 2])],
    );
    let rnn_imp = import_pt2_bytes(&rnn_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&rnn_imp.graph, "RNN"));

    #[cfg(feature = "session")]
    {
        let mut sess = rnn_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let h0 = t_f32(&[2, 1, 2], &[0.0; 4]);
        let eye = t_f32(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
        let z22 = t_f32(&[2, 2], &[0.0; 4]);
        let z2 = t_f32(&[2], &[0.0; 2]);
        let outs = sess
            .run(&[
                ("x", &x),
                ("h0", &h0),
                ("w_ih_f", &eye),
                ("w_hh_f", &z22),
                ("b_ih_f", &z2),
                ("b_hh_f", &z2),
                ("w_ih_r", &eye),
                ("w_hh_r", &z22),
                ("b_ih_r", &z2),
                ("b_hh_r", &z2),
            ])
            .unwrap();
        let t1 = 1.0f32.tanh();
        // Both forward and reverse have W_ih=I, W_hh=0, b=0 => y[0, t] = [tanh(x[t]), tanh(x[t])]
        assert_f32_close(
            &outs[0].to_vec_f32(),
            &[t1, 0.0, t1, 0.0, 0.0, t1, 0.0, t1],
            1e-5,
        );
        // h_n[0] (fwd last = t=1) = [0, t1], h_n[1] (rev last = t=0) = [t1, 0]
        assert_f32_close(&outs[1].to_vec_f32(), &[0.0, t1, t1, 0.0], 1e-5);
    }

    // 5b. LSTM (2-layer, batch_first, biases) -> native ONNX LSTM with CPU EP execution parity
    let lstm_pt2 = build_stateless_pt2(
        &[
            ("x", 7, &[1, 2, 2]),
            ("h0", 7, &[2, 1, 2]),
            ("c0", 7, &[2, 1, 2]),
            ("w_ih0", 7, &[8, 2]),
            ("w_hh0", 7, &[8, 2]),
            ("b_ih0", 7, &[8]),
            ("b_hh0", 7, &[8]),
            ("w_ih1", 7, &[8, 2]),
            ("w_hh1", 7, &[8, 2]),
            ("b_ih1", 7, &[8]),
            ("b_hh1", 7, &[8]),
        ],
        &["y", "hn", "cn"],
        json!([{
            "target": "torch.ops.aten.lstm.input",
            "inputs": [
                {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "hx", "arg": {"as_tensors": [{"name": "h0"}, {"name": "c0"}]}},
                {"name": "params", "arg": {"as_tensors": [
                    {"name": "w_ih0"}, {"name": "w_hh0"}, {"name": "b_ih0"}, {"name": "b_hh0"},
                    {"name": "w_ih1"}, {"name": "w_hh1"}, {"name": "b_ih1"}, {"name": "b_hh1"}
                ]}},
                {"name": "has_biases", "arg": {"as_bool": true}},
                {"name": "num_layers", "arg": {"as_int": 2}},
                {"name": "dropout", "arg": {"as_float": 0.0}},
                {"name": "train", "arg": {"as_bool": false}},
                {"name": "bidirectional", "arg": {"as_bool": false}},
                {"name": "batch_first", "arg": {"as_bool": true}}
            ],
            "outputs": [
                {"as_tensor": {"name": "y"}},
                {"as_tensor": {"name": "hn"}},
                {"as_tensor": {"name": "cn"}}
            ],
            "name": "lstm_2layer"
        }]),
        vec![
            ("y", 7, &[1, 2, 2]),
            ("hn", 7, &[2, 1, 2]),
            ("cn", 7, &[2, 1, 2]),
        ],
    );
    let lstm_imp = import_pt2_bytes(&lstm_pt2, &ImportOptions::default()).unwrap();
    let lstm_nodes: Vec<_> = lstm_imp
        .graph
        .nodes()
        .iter()
        .filter(|(_, n)| n.op_type == "LSTM")
        .collect();
    assert_eq!(lstm_nodes.len(), 2);
    assert_eq!(
        lstm_nodes[0].1.attr("hidden_size").and_then(|a| a.as_int()),
        Some(2)
    );
    #[cfg(feature = "session")]
    {
        let linspace = |start: f32, end: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| start + (end - start) * (i as f32) / ((n - 1) as f32))
                .collect()
        };
        let mut lstm_sess = lstm_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x_l = t_f32(&[1, 2, 2], &[0.5, -0.3, 0.2, 0.8]);
        let h0_l = t_f32(&[2, 1, 2], &[0.1, -0.2, 0.3, 0.0]);
        let c0_l = t_f32(&[2, 1, 2], &[-0.1, 0.2, 0.0, -0.3]);
        let w16 = t_f32(&[8, 2], &linspace(-0.4, 0.5, 16));
        let b8 = t_f32(&[8], &linspace(-0.4, 0.5, 8));
        let outs = lstm_sess
            .run(&[
                ("x", &x_l),
                ("h0", &h0_l),
                ("c0", &c0_l),
                ("w_ih0", &w16),
                ("w_hh0", &w16),
                ("b_ih0", &b8),
                ("b_hh0", &b8),
                ("w_ih1", &w16),
                ("w_hh1", &w16),
                ("b_ih1", &b8),
                ("b_hh1", &b8),
            ])
            .unwrap();
        assert_eq!(outs[0].shape, vec![1, 2, 2]);
        assert_eq!(outs[1].shape, vec![2, 1, 2]);
        assert_eq!(outs[2].shape, vec![2, 1, 2]);
        assert_f32_close(
            &outs[0].to_vec_f32(),
            &[0.052604, 0.025889, 0.075412, 0.150213],
            1e-4,
        );
        assert_f32_close(
            &outs[1].to_vec_f32(),
            &[0.069212, 0.261460, 0.075412, 0.150213],
            1e-4,
        );
        assert_f32_close(
            &outs[2].to_vec_f32(),
            &[0.090639, 0.326160, 0.106753, 0.198133],
            1e-4,
        );
    }

    // 5c. GRU (bidirectional, biases) -> native ONNX GRU with linear_before_reset=1 & CPU EP parity
    let gru_pt2 = build_stateless_pt2(
        &[
            ("x", 7, &[2, 1, 2]),
            ("h0", 7, &[2, 1, 2]),
            ("w_ih_f", 7, &[6, 2]),
            ("w_hh_f", 7, &[6, 2]),
            ("b_ih_f", 7, &[6]),
            ("b_hh_f", 7, &[6]),
            ("w_ih_r", 7, &[6, 2]),
            ("w_hh_r", 7, &[6, 2]),
            ("b_ih_r", 7, &[6]),
            ("b_hh_r", 7, &[6]),
        ],
        &["y", "hn"],
        json!([{
            "target": "torch.ops.aten.gru.input",
            "inputs": [
                {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "hx", "arg": {"as_tensor": {"name": "h0"}}},
                {"name": "params", "arg": {"as_tensors": [
                    {"name": "w_ih_f"}, {"name": "w_hh_f"}, {"name": "b_ih_f"}, {"name": "b_hh_f"},
                    {"name": "w_ih_r"}, {"name": "w_hh_r"}, {"name": "b_ih_r"}, {"name": "b_hh_r"}
                ]}},
                {"name": "has_biases", "arg": {"as_bool": true}},
                {"name": "num_layers", "arg": {"as_int": 1}},
                {"name": "dropout", "arg": {"as_float": 0.0}},
                {"name": "train", "arg": {"as_bool": false}},
                {"name": "bidirectional", "arg": {"as_bool": true}},
                {"name": "batch_first", "arg": {"as_bool": false}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}, {"as_tensor": {"name": "hn"}}],
            "name": "gru_bi"
        }]),
        vec![("y", 7, &[2, 1, 4]), ("hn", 7, &[2, 1, 2])],
    );
    let gru_imp = import_pt2_bytes(&gru_pt2, &ImportOptions::default()).unwrap();
    assert!(gru_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "GRU"
            && n.attr("linear_before_reset").and_then(|a| a.as_int()) == Some(1)
            && n.attr("direction").and_then(|a| a.as_str()) == Some("bidirectional")
    }));
    #[cfg(feature = "session")]
    {
        let linspace = |start: f32, end: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| start + (end - start) * (i as f32) / ((n - 1) as f32))
                .collect()
        };
        let mut gru_sess = gru_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x_g = t_f32(&[2, 1, 2], &[0.4, -0.2, -0.5, 0.7]);
        let h0_g = t_f32(&[2, 1, 2], &[0.1, 0.2, -0.1, 0.3]);
        let w12 = t_f32(&[6, 2], &linspace(-0.3, 0.4, 12));
        let b6 = t_f32(&[6], &linspace(-0.3, 0.4, 6));
        let outs = gru_sess
            .run(&[
                ("x", &x_g),
                ("h0", &h0_g),
                ("w_ih_f", &w12),
                ("w_hh_f", &w12),
                ("b_ih_f", &b6),
                ("b_hh_f", &b6),
                ("w_ih_r", &w12),
                ("w_hh_r", &w12),
                ("b_ih_r", &b6),
                ("b_hh_r", &b6),
            ])
            .unwrap();
        assert_eq!(outs[0].shape, vec![2, 1, 4]);
        assert_eq!(outs[1].shape, vec![2, 1, 2]);
        assert_f32_close(
            &outs[0].to_vec_f32(),
            &[
                0.242911, 0.362752, 0.281063, 0.503884, 0.343290, 0.477332, 0.162680, 0.430960,
            ],
            1e-4,
        );
        assert_f32_close(
            &outs[1].to_vec_f32(),
            &[0.343290, 0.477332, 0.281063, 0.503884],
            1e-4,
        );
    }
}

// ============================================================================
// 6. Residual opset 29 native ops: BitCast, LogCumSumExp, CDist, Unique,
//    CenterCropPad, diag/diagonal/diag_embed/trace, bucketize/searchsorted,
//    bincount, kthvalue/median/nanmedian/mode, hypot/copysign/heaviside/fmax/fmin/nextafter/allclose
// ============================================================================

#[test]
fn residual_opset29_native_ops_ir_and_execution() {
    let res_pt2 = build_stateless_pt2(
        &[
            ("v", 7, &[4]),
            ("u", 7, &[4]),
            ("m", 7, &[3, 3]),
            ("p1", 7, &[2, 2]),
            ("p2", 7, &[2, 2]),
            ("bins_in", 5, &[5]),
            ("mode_in", 4, &[5]),
            ("bounds", 7, &[3]),
        ],
        &[
            "bits_i32",
            "sb",
            "nxt",
            "csign",
            "lcse",
            "cdist_l2",
            "uniq_v",
            "crop_m",
            "diag_m",
            "tr_m",
            "bkt",
            "bcnt",
            "kth_v",
            "med_v",
            "mode_v",
            "hyp",
            "hside",
            "fm",
            "aclose_nan",
        ],
        json!([
            // view.dtype -> BitCast
            {
                "target": "torch.ops.aten.view.dtype",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "dtype", "arg": {"as_scalar_type": 4}}
                ],
                "outputs": [{"as_tensor": {"name": "bits_i32"}}],
                "name": "view_dtype"
            },
            // signbit -> BitCast + Less(0) (distinguishes -0.0 from +0.0!)
            {
                "target": "torch.ops.aten.signbit.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "u"}}}],
                "outputs": [{"as_tensor": {"name": "sb"}}],
                "name": "signbit"
            },
            // nextafter -> BitCast exact IEEE-754 ULP step
            {
                "target": "torch.ops.aten.nextafter.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "u"}}}
                ],
                "outputs": [{"as_tensor": {"name": "nxt"}}],
                "name": "nextafter"
            },
            // copysign
            {
                "target": "torch.ops.aten.copysign.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "u"}}}
                ],
                "outputs": [{"as_tensor": {"name": "csign"}}],
                "name": "copysign"
            },
            // logcumsumexp -> opset 29 LogCumSumExp
            {
                "target": "torch.ops.aten.logcumsumexp.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "lcse"}}],
                "name": "lcse_op"
            },
            // _cdist_forward (p=2, rank 2) -> standard ONNX opset-29 Euclidean distance (zero com.microsoft)
            {
                "target": "torch.ops.aten._cdist_forward.default",
                "inputs": [
                    {"name": "x1", "arg": {"as_tensor": {"name": "p1"}}},
                    {"name": "x2", "arg": {"as_tensor": {"name": "p2"}}},
                    {"name": "p", "arg": {"as_float": 2.0}}
                ],
                "outputs": [{"as_tensor": {"name": "cdist_l2"}}],
                "name": "cdist_op"
            },
            // _unique2 -> Unique
            {
                "target": "torch.ops.aten._unique2.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "bins_in"}}},
                    {"name": "sorted", "arg": {"as_bool": true}},
                    {"name": "return_inverse", "arg": {"as_bool": false}},
                    {"name": "return_counts", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "uniq_v"}},
                    {"as_none": true},
                    {"as_none": true}
                ],
                "name": "unique_op"
            },
            // center_crop_pad -> CenterCropPad
            {
                "target": "torch.ops.aten.center_crop_pad.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "m"}}},
                    {"name": "shape", "arg": {"as_ints": [2, 2]}},
                    {"name": "axes", "arg": {"as_ints": [0, 1]}}
                ],
                "outputs": [{"as_tensor": {"name": "crop_m"}}],
                "name": "crop_op"
            },
            // diag (2-D -> 1-D) & trace
            {
                "target": "torch.ops.aten.diag.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "m"}}},
                    {"name": "diagonal", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "diag_m"}}],
                "name": "diag_op"
            },
            {
                "target": "torch.ops.aten.trace.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "m"}}}],
                "outputs": [{"as_tensor": {"name": "tr_m"}}],
                "name": "trace_op"
            },
            // bucketize
            {
                "target": "torch.ops.aten.bucketize.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "boundaries", "arg": {"as_tensor": {"name": "bounds"}}},
                    {"name": "out_int32", "arg": {"as_bool": false}},
                    {"name": "right", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "bkt"}}],
                "name": "bucketize_op"
            },
            // bincount
            {
                "target": "torch.ops.aten.bincount.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "bins_in"}}},
                    {"name": "weights", "arg": {"as_none": true}},
                    {"name": "minlength", "arg": {"as_int": 4}}
                ],
                "outputs": [{"as_tensor": {"name": "bcnt"}}],
                "name": "bincount_op"
            },
            // kthvalue (2nd smallest)
            {
                "target": "torch.ops.aten.kthvalue.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "k", "arg": {"as_int": 2}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "kth_v"}},
                    {"as_none": true}
                ],
                "name": "kth_op"
            },
            // median.default
            {
                "target": "torch.ops.aten.median.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "v"}}}],
                "outputs": [{"as_tensor": {"name": "med_v"}}],
                "name": "median_op"
            },
            // mode.default (Int32 executes natively on CPU EP without Float64 widening)
            {
                "target": "torch.ops.aten.mode.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "mode_in"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "mode_v"}},
                    {"as_none": true}
                ],
                "name": "mode_op"
            },
            // hypot
            {
                "target": "torch.ops.aten.hypot.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "u"}}}
                ],
                "outputs": [{"as_tensor": {"name": "hyp"}}],
                "name": "hypot_op"
            },
            // heaviside
            {
                "target": "torch.ops.aten.heaviside.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "u"}}},
                    {"name": "values", "arg": {"as_tensor": {"name": "v"}}}
                ],
                "outputs": [{"as_tensor": {"name": "hside"}}],
                "name": "heaviside_op"
            },
            // fmax
            {
                "target": "torch.ops.aten.fmax.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "u"}}}
                ],
                "outputs": [{"as_tensor": {"name": "fm"}}],
                "name": "fmax_op"
            },
            // allclose with equal_nan=true
            {
                "target": "torch.ops.aten.allclose.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "u"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "u"}}},
                    {"name": "rtol", "arg": {"as_float": 1e-5}},
                    {"name": "atol", "arg": {"as_float": 1e-8}},
                    {"name": "equal_nan", "arg": {"as_bool": true}}
                ],
                "outputs": [{"as_tensor": {"name": "aclose_nan"}}],
                "name": "allclose_op"
            }
        ]),
        vec![
            ("bits_i32", 4, &[4]),
            ("sb", 12, &[4]),
            ("nxt", 7, &[4]),
            ("csign", 7, &[4]),
            ("lcse", 7, &[4]),
            ("cdist_l2", 7, &[2, 2]),
            ("uniq_v", 5, &[3]),
            ("crop_m", 7, &[2, 2]),
            ("diag_m", 7, &[3]),
            ("tr_m", 7, &[]),
            ("bkt", 5, &[4]),
            ("bcnt", 5, &[4]),
            ("kth_v", 7, &[]),
            ("med_v", 7, &[]),
            ("mode_v", 4, &[]),
            ("hyp", 7, &[4]),
            ("hside", 7, &[4]),
            ("fm", 7, &[4]),
            ("aclose_nan", 12, &[]),
        ],
    );
    let res_imp = import_pt2_bytes(&res_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&res_imp.graph, "BitCast"));
    assert!(has_op(&res_imp.graph, "LogCumSumExp"));
    assert!(!has_op(&res_imp.graph, "CDist"));
    assert!(
        !res_imp.graph.opset_imports().contains_key("com.microsoft"),
        "residual ops must not import com.microsoft"
    );
    assert!(has_op(&res_imp.graph, "Unique"));
    assert!(has_op(&res_imp.graph, "CenterCropPad"));
    assert_eq!(
        res_imp
            .graph
            .value(res_imp.signature.user_outputs[0].value_id)
            .dtype(),
        DataType::Int32
    );

    #[cfg(feature = "session")]
    {
        let mut sess = res_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let v = t_f32(&[4], &[0.0, 1.0, 3.0, 2.0]);
        let u = t_f32(&[4], &[-0.0, 2.0, -4.0, f32::NAN]);
        let m = t_f32(&[3, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let p1 = t_f32(&[2, 2], &[0.0, 0.0, 3.0, 4.0]);
        let p2 = t_f32(&[2, 2], &[3.0, 4.0, 0.0, 0.0]);
        let bins_in = t_i64(&[5], &[2, 0, 2, 1, 2]);
        let mode_in_bytes: Vec<u8> = [2i32, 0, 2, 1, 2]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mode_in = Tensor::from_raw(DataType::Int32, vec![5], &mode_in_bytes).unwrap();
        let bounds = t_f32(&[3], &[0.5, 1.5, 2.5]);

        let outs = sess
            .run(&[
                ("v", &v),
                ("u", &u),
                ("m", &m),
                ("p1", &p1),
                ("p2", &p2),
                ("bins_in", &bins_in),
                ("mode_in", &mode_in),
                ("bounds", &bounds),
            ])
            .unwrap();

        // 0: BitCast(1.0f32) == 0x3f800000
        assert_eq!(
            to_vec_i32(&outs[0]),
            vec![0, 0x3f80_0000, 0x4040_0000, 0x4000_0000]
        );
        // 1: signbit([-0.0, 2.0, -4.0, +NaN]) == [true, false, true, false]
        assert_eq!(to_vec_bool(&outs[1]), vec![true, false, true, false]);
        // 2: nextafter([0.0, 1.0, 3.0, 2.0], [-0.0, 2.0, -4.0, NaN])
        let nxt = outs[2].to_vec_f32();
        assert_eq!(nxt[0], 0.0);
        assert_eq!(nxt[1].to_bits(), 1.0f32.to_bits() + 1);
        assert_eq!(nxt[2].to_bits(), 3.0f32.to_bits() - 1);
        assert!(nxt[3].is_nan());
        // 3: copysign([0, 1, 3, 2], [-0.0, 2.0, -4.0, +NaN]) -> [-0.0, 1.0, -3.0, 2.0]
        let cs = outs[3].to_vec_f32();
        assert!(cs[0].is_sign_negative());
        assert_f32_close(&cs[1..3], &[1.0, -3.0], 1e-6);
        // 4: LogCumSumExp([0, 1, 3, 2])
        let e0 = 0.0f32.exp();
        let e1 = e0 + 1.0f32.exp();
        let e2 = e1 + 3.0f32.exp();
        let e3 = e2 + 2.0f32.exp();
        assert_f32_close(
            &outs[4].to_vec_f32(),
            &[e0.ln(), e1.ln(), e2.ln(), e3.ln()],
            1e-5,
        );
        // 5: CDist([(0,0),(3,4)], [(3,4),(0,0)]) == [[5, 0], [0, 5]]
        assert_f32_close(&outs[5].to_vec_f32(), &[5.0, 0.0, 0.0, 5.0], 1e-5);
        // 6: Unique([2, 0, 2, 1, 2]) == [0, 1, 2]
        assert_eq!(outs[6].to_vec_i64(), vec![0, 1, 2]);
        // 7: CenterCropPad(3x3 -> 2x2) == [[1, 2], [4, 5]]
        assert_f32_close(&outs[7].to_vec_f32(), &[1.0, 2.0, 4.0, 5.0], 1e-5);
        // 8: diag(m) == [1, 5, 9]
        assert_f32_close(&outs[8].to_vec_f32(), &[1.0, 5.0, 9.0], 1e-5);
        // 9: trace(m) == 15
        assert_f32_close(&outs[9].to_vec_f32(), &[15.0], 1e-5);
        // 10: bucketize([0, 1, 3, 2], [0.5, 1.5, 2.5]) == [0, 1, 3, 2]
        assert_eq!(outs[10].to_vec_i64(), vec![0, 1, 3, 2]);
        // 11: bincount([2, 0, 2, 1, 2], minlength=4) == [1, 1, 3, 0]
        assert_eq!(outs[11].to_vec_i64(), vec![1, 1, 3, 0]);
        // 12: kthvalue([0, 1, 3, 2], k=2) == 1.0
        assert_f32_close(&outs[12].to_vec_f32(), &[1.0], 1e-5);
        // 13: median([0, 1, 3, 2]) == 1.0 (PyTorch lower median at index (4-1)/2 = 1)
        assert_f32_close(&outs[13].to_vec_f32(), &[1.0], 1e-5);
        // 14: mode([2, 0, 2, 1, 2]) == 2
        assert_eq!(to_vec_i32(&outs[14]), vec![2]);
        // 15: hypot([0, 1, 3, 2], [-0, 2, -4, NaN]) -> [0, sqrt(5), 5, NaN]
        assert_f32_close(
            &outs[15].to_vec_f32(),
            &[0.0, 5.0f32.sqrt(), 5.0, f32::NAN],
            1e-5,
        );
        // 16: heaviside([-0.0, 2.0, -4.0, NaN], [0, 1, 3, 2]) -> [0, 1, 0, ...]
        assert_f32_close(&outs[16].to_vec_f32()[0..3], &[0.0, 1.0, 0.0], 1e-5);
        // 17: fmax([0, 1, 3, 2], [-0, 2, -4, NaN]) -> [0, 2, 3, 2] (ignores NaN!)
        assert_f32_close(&outs[17].to_vec_f32(), &[0.0, 2.0, 3.0, 2.0], 1e-5);
        // 18: allclose(u, u, equal_nan=True) == true!
        assert_eq!(to_vec_bool(&outs[18]), vec![true]);
    }
}

#[test]
fn residual_and_quantized_additional_ops_execution() {
    let pt2 = build_stateless_pt2(
        &[
            ("vec", 7, &[3]),
            ("mat", 7, &[2, 3, 3]),
            ("vals", 7, &[3]),
            ("bounds", 7, &[3]),
            ("ids", 5, &[4]),
            ("wts", 7, &[4]),
            ("nan_v", 7, &[4]),
            ("a3", 7, &[3]),
            ("b3", 7, &[3]),
            ("u_con", 5, &[6]),
            ("unb_img", 7, &[1, 4, 4]),
            ("act", 7, &[1, 4]),
            ("w_i8", 2, &[2, 4]),
            ("w_sc", 7, &[2]),
            ("blk_x", 7, &[2, 4]),
        ],
        &[
            "d_emb", "diag_b", "ss_r", "bc_w", "nmed", "fmin_v", "crs", "uc_v", "uc_inv", "uc_cnt",
            "unb_fold", "i8mm", "ao_sc", "ao_zp",
        ],
        json!([
            {
                "target": "torch.ops.aten.diag_embed.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "vec"}}},
                    {"name": "offset", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "d_emb"}}],
                "name": "diag_embed"
            },
            {
                "target": "torch.ops.aten.diagonal.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "mat"}}},
                    {"name": "offset", "arg": {"as_int": 0}},
                    {"name": "dim1", "arg": {"as_int": 1}},
                    {"name": "dim2", "arg": {"as_int": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "diag_b"}}],
                "name": "diagonal"
            },
            {
                "target": "torch.ops.aten.searchsorted.Tensor",
                "inputs": [
                    {"name": "sorted_sequence", "arg": {"as_tensor": {"name": "bounds"}}},
                    {"name": "self", "arg": {"as_tensor": {"name": "vals"}}},
                    {"name": "out_int32", "arg": {"as_bool": false}},
                    {"name": "right", "arg": {"as_bool": true}}
                ],
                "outputs": [{"as_tensor": {"name": "ss_r"}}],
                "name": "searchsorted"
            },
            {
                "target": "torch.ops.aten.bincount.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ids"}}},
                    {"name": "weights", "arg": {"as_tensor": {"name": "wts"}}},
                    {"name": "minlength", "arg": {"as_int": 3}}
                ],
                "outputs": [{"as_tensor": {"name": "bc_w"}}],
                "name": "bincount_w"
            },
            {
                "target": "torch.ops.aten.nanmedian.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "nan_v"}}}],
                "outputs": [{"as_tensor": {"name": "nmed"}}],
                "name": "nanmedian"
            },
            {
                "target": "torch.ops.aten.fmin.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a3"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "b3"}}}
                ],
                "outputs": [{"as_tensor": {"name": "fmin_v"}}],
                "name": "fmin"
            },
            {
                "target": "torch.ops.aten.linalg_cross.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a3"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "b3"}}},
                    {"name": "dim", "arg": {"as_int": -1}}
                ],
                "outputs": [{"as_tensor": {"name": "crs"}}],
                "name": "cross"
            },
            {
                "target": "torch.ops.aten.unique_consecutive.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "u_con"}}},
                    {"name": "return_inverse", "arg": {"as_bool": true}},
                    {"name": "return_counts", "arg": {"as_bool": true}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "uc_v"}},
                    {"as_tensor": {"name": "uc_inv"}},
                    {"as_tensor": {"name": "uc_cnt"}}
                ],
                "name": "ucon"
            },
            // Unbatched 3-D im2col -> 2-D col2im round-trip
            {
                "target": "torch.ops.aten.im2col.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "unb_img"}}},
                    {"name": "kernel_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "dilation", "arg": {"as_ints": [1, 1]}},
                    {"name": "padding", "arg": {"as_ints": [0, 0]}},
                    {"name": "stride", "arg": {"as_ints": [2, 2]}}
                ],
                "outputs": [{"as_tensor": {"name": "unb_cols"}}],
                "name": "unb_im2col"
            },
            {
                "target": "torch.ops.aten.col2im.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "unb_cols"}}},
                    {"name": "output_size", "arg": {"as_ints": [4, 4]}},
                    {"name": "kernel_size", "arg": {"as_ints": [2, 2]}},
                    {"name": "dilation", "arg": {"as_ints": [1, 1]}},
                    {"name": "padding", "arg": {"as_ints": [0, 0]}},
                    {"name": "stride", "arg": {"as_ints": [2, 2]}}
                ],
                "outputs": [{"as_tensor": {"name": "unb_fold"}}],
                "name": "unb_col2im"
            },
            // _weight_int8pack_mm -> DequantizeLinear + Transpose + MatMul
            {
                "target": "torch.ops.aten._weight_int8pack_mm.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "act"}}},
                    {"name": "mat2", "arg": {"as_tensor": {"name": "w_i8"}}},
                    {"name": "scales", "arg": {"as_tensor": {"name": "w_sc"}}}
                ],
                "outputs": [{"as_tensor": {"name": "i8mm"}}],
                "name": "int8_mm"
            },
            // torchao.choose_qparams_affine
            {
                "target": "torch.ops.torchao.choose_qparams_affine.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "blk_x"}}},
                    {"name": "mapping_type", "arg": {"as_string": "SYMMETRIC"}},
                    {"name": "block_size", "arg": {"as_ints": [1, 2]}},
                    {"name": "target_dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "ao_sc"}},
                    {"as_tensor": {"name": "ao_zp"}}
                ],
                "name": "ao_choose"
            }
        ]),
        vec![
            ("d_emb", 7, &[3, 3]),
            ("diag_b", 7, &[2, 3]),
            ("ss_r", 5, &[3]),
            ("bc_w", 7, &[3]),
            ("nmed", 7, &[]),
            ("fmin_v", 7, &[3]),
            ("crs", 7, &[3]),
            ("uc_v", 5, &[3]),
            ("uc_inv", 5, &[6]),
            ("uc_cnt", 5, &[3]),
            ("unb_cols", 7, &[4, 4]),
            ("unb_fold", 7, &[1, 4, 4]),
            ("i8mm", 7, &[1, 2]),
            ("ao_sc", 7, &[2, 2]),
            ("ao_zp", 4, &[2, 2]),
        ],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    #[cfg(not(feature = "session"))]
    let _ = imp;
    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let vec = t_f32(&[3], &[2.0, 4.0, 6.0]);
        let mat_data: Vec<f32> = (1..=18).map(|i| i as f32).collect();
        let mat = t_f32(&[2, 3, 3], &mat_data);
        let vals = t_f32(&[3], &[1.0, 2.0, 3.5]);
        let bounds = t_f32(&[3], &[1.0, 2.0, 3.0]);
        let ids = t_i64(&[4], &[0, 2, 0, 1]);
        let wts = t_f32(&[4], &[1.5, 2.0, 0.5, 3.0]);
        let nan_v = t_f32(&[4], &[10.0, f32::NAN, 2.0, 6.0]);
        let a3 = t_f32(&[3], &[1.0, 0.0, 0.0]);
        let b3 = t_f32(&[3], &[0.0, 1.0, 0.0]);
        let u_con = t_i64(&[6], &[1, 1, 2, 2, 2, 1]);
        let unb_data: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let unb_img = t_f32(&[1, 4, 4], &unb_data);
        let act = t_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let w_i8_bytes: Vec<u8> = [1i8, 1, 1, 1, 2, 2, 2, 2]
            .iter()
            .map(|&v| v as u8)
            .collect();
        let w_i8 = Tensor::from_raw(DataType::Int8, vec![2, 4], &w_i8_bytes).unwrap();
        let w_sc = t_f32(&[2], &[0.5, 1.0]);
        let blk_x = t_f32(&[2, 4], &[-1.0, 1.0, -2.0, 2.0, -4.0, 4.0, -8.0, 8.0]);

        let outs = sess
            .run(&[
                ("vec", &vec),
                ("mat", &mat),
                ("vals", &vals),
                ("bounds", &bounds),
                ("ids", &ids),
                ("wts", &wts),
                ("nan_v", &nan_v),
                ("a3", &a3),
                ("b3", &b3),
                ("u_con", &u_con),
                ("unb_img", &unb_img),
                ("act", &act),
                ("w_i8", &w_i8),
                ("w_sc", &w_sc),
                ("blk_x", &blk_x),
            ])
            .unwrap();
        assert_f32_close(
            &outs[0].to_vec_f32(),
            &[2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0],
            1e-5,
        );
        assert_f32_close(
            &outs[1].to_vec_f32(),
            &[1.0, 5.0, 9.0, 10.0, 14.0, 18.0],
            1e-5,
        );
        assert_eq!(outs[2].to_vec_i64(), vec![1, 2, 3]);
        assert_f32_close(&outs[3].to_vec_f32(), &[2.0, 3.0, 2.0], 1e-5);
        assert_f32_close(&outs[4].to_vec_f32(), &[6.0], 1e-5);
        assert_f32_close(&outs[5].to_vec_f32(), &[0.0, 0.0, 0.0], 1e-5);
        // [1,0,0] x [0,1,0] == [0,0,1]
        assert_f32_close(&outs[6].to_vec_f32(), &[0.0, 0.0, 1.0], 1e-5);
        assert_eq!(outs[7].to_vec_i64(), vec![1, 2, 1]);
        assert_eq!(outs[8].to_vec_i64(), vec![0, 0, 1, 1, 1, 2]);
        assert_eq!(outs[9].to_vec_i64(), vec![2, 3, 1]);
        assert_f32_close(&outs[10].to_vec_f32(), &unb_data, 1e-5);
        // act=[1,2,3,4], row0=0.5*[1,1,1,1]->dot=5.0, row1=1.0*[2,2,2,2]->dot=20.0
        assert_f32_close(&outs[11].to_vec_f32(), &[5.0, 20.0], 1e-5);
        assert_eq!(outs[12].shape, vec![2, 2]);
        assert_eq!(outs[13].shape, vec![2, 2]);
    }
}

#[test]
fn static_fast_paths_emit_minimal_opset29_graphs() {
    let non_const_ops = |graph: &onnx_runtime_ir::Graph| -> Vec<String> {
        graph
            .nodes()
            .iter()
            .filter(|(_, n)| n.op_type != "Constant")
            .map(|(_, n)| n.op_type.clone())
            .collect()
    };

    // 1. torchao blockwise quantize_affine with matching scale/zp shape -> single QuantizeLinear (zero Reshape wrappers!)
    let blk_pt2 = build_stateless_pt2(
        &[("x", 7, &[2, 8]), ("sc", 7, &[2, 2]), ("zp", 2, &[2, 2])],
        &["q"],
        json!([{
            "target": "torch.ops.torchao.quantize_affine.default",
            "inputs": [
                {"name": "input", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "block_size", "arg": {"as_ints": [1, 4]}},
                {"name": "scale", "arg": {"as_tensor": {"name": "sc"}}},
                {"name": "zero_point", "arg": {"as_tensor": {"name": "zp"}}},
                {"name": "output_dtype", "arg": {"as_scalar_type": 2}}
            ],
            "outputs": [{"as_tensor": {"name": "q"}}],
            "name": "q_blk"
        }]),
        vec![("q", 2, &[2, 8])],
    );
    let blk_imp = import_pt2_bytes(&blk_pt2, &ImportOptions::default()).unwrap();
    assert_eq!(non_const_ops(&blk_imp.graph), vec!["QuantizeLinear"]);

    // 2. Static tensor_split.sections -> single Split node (zero Shape/Range/Div/Mod!)
    let split_pt2 = build_stateless_pt2(
        &[("x", 7, &[5])],
        &["a", "b", "c"],
        json!([{
            "target": "torch.ops.aten.tensor_split.sections",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "sections", "arg": {"as_int": 3}},
                {"name": "dim", "arg": {"as_int": 0}}
            ],
            "outputs": [{"as_tensors": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}],
            "name": "ts"
        }]),
        vec![("a", 7, &[2]), ("b", 7, &[2]), ("c", 7, &[1])],
    );
    let split_imp = import_pt2_bytes(&split_pt2, &ImportOptions::default()).unwrap();
    assert_eq!(non_const_ops(&split_imp.graph), vec!["Split"]);

    // 3. Static 2-D diag -> Reshape + Gather (2 ops total, zero Shape/Range/Mul/Add!)
    let diag_pt2 = build_stateless_pt2(
        &[("m", 7, &[3, 3])],
        &["d"],
        json!([{
            "target": "torch.ops.aten.diag.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "m"}}},
                {"name": "diagonal", "arg": {"as_int": 0}}
            ],
            "outputs": [{"as_tensor": {"name": "d"}}],
            "name": "diag"
        }]),
        vec![("d", 7, &[3])],
    );
    let diag_imp = import_pt2_bytes(&diag_pt2, &ImportOptions::default()).unwrap();
    assert_eq!(non_const_ops(&diag_imp.graph), vec!["Reshape", "Gather"]);

    // 4. Static unpadded im2col -> Gather + Gather + Transpose + Reshape (4 ops total, zero Shape/Range!)
    let im2col_pt2 = build_stateless_pt2(
        &[("x", 7, &[1, 1, 4, 4])],
        &["cols"],
        json!([{
            "target": "torch.ops.aten.im2col.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "kernel_size", "arg": {"as_ints": [2, 2]}},
                {"name": "dilation", "arg": {"as_ints": [1, 1]}},
                {"name": "padding", "arg": {"as_ints": [0, 0]}},
                {"name": "stride", "arg": {"as_ints": [2, 2]}}
            ],
            "outputs": [{"as_tensor": {"name": "cols"}}],
            "name": "im2col"
        }]),
        vec![("cols", 7, &[1, 4, 4])],
    );
    let im2col_imp = import_pt2_bytes(&im2col_pt2, &ImportOptions::default()).unwrap();
    assert_eq!(
        non_const_ops(&im2col_imp.graph),
        vec!["Gather", "Gather", "Transpose", "Reshape"]
    );

    // 5. pixel_unshuffle -> single opset 28+ SpaceToDepth(mode="CRD")
    let pu_pt2 = build_stateless_pt2(
        &[("x", 7, &[1, 1, 4, 4])],
        &["y"],
        json!([{
            "target": "torch.ops.aten.pixel_unshuffle.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "downscale_factor", "arg": {"as_int": 2}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "name": "pu"
        }]),
        vec![("y", 7, &[1, 4, 2, 2])],
    );
    let pu_imp = import_pt2_bytes(&pu_pt2, &ImportOptions::default()).unwrap();
    assert_eq!(non_const_ops(&pu_imp.graph), vec!["SpaceToDepth"]);

    // 6. logcumsumexp -> single opset 29 LogCumSumExp
    let lcse_pt2 = build_stateless_pt2(
        &[("x", 7, &[4])],
        &["y"],
        json!([{
            "target": "torch.ops.aten.logcumsumexp.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "dim", "arg": {"as_int": 0}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "name": "lcse"
        }]),
        vec![("y", 7, &[4])],
    );
    let lcse_imp = import_pt2_bytes(&lcse_pt2, &ImportOptions::default()).unwrap();
    assert_eq!(non_const_ops(&lcse_imp.graph), vec!["LogCumSumExp"]);
}

#[test]
fn hop_capture_names_while_meta_and_af_strictness() {
    // 1. while_loop with colliding FX node name `shared_add` (Int64 in body_fn vs Float32 in cond_fn)
    //    AND outer Add_0 captured into subgraph without local SSA name collision!
    let cond_fn = json!({
        "inputs": [{"as_tensor": {"name": "c_acc"}}, {"as_tensor": {"name": "c_lim"}}],
        "outputs": [{"as_tensor": {"name": "c_out"}}],
        "nodes": [
            {
                "target": "torch.ops.aten.add.Scalar",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "c_lim"}}},
                    {"name": "other", "arg": {"as_float": 0.0}}
                ],
                "outputs": [{"as_tensor": {"name": "shared_add"}}],
                "name": "cond_add"
            },
            {
                "target": "torch.ops.aten.lt.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "c_acc"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "shared_add"}}}
                ],
                "outputs": [{"as_tensor": {"name": "c_out"}}],
                "name": "cond_lt"
            }
        ],
        "tensor_values": {
            "c_acc": dense_meta(5, &[]),
            "c_lim": dense_meta(7, &[]),
            "shared_add": dense_meta(7, &[]),
            "c_out": dense_meta(12, &[])
        }
    });
    let body_fn = json!({
        "inputs": [{"as_tensor": {"name": "b_acc"}}, {"as_tensor": {"name": "b_lim"}}],
        "outputs": [{"as_tensor": {"name": "shared_add"}}],
        "nodes": [{
            "target": "torch.ops.aten.add.Scalar",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}},
                {"name": "other", "arg": {"as_int": 2}}
            ],
            "outputs": [{"as_tensor": {"name": "shared_add"}}],
            "name": "body_add"
        }],
        "tensor_values": {
            "b_acc": dense_meta(5, &[]),
            "b_lim": dense_meta(7, &[]),
            "shared_add": dense_meta(5, &[])
        }
    });
    let wl_pt2 = build_stateless_pt2(
        &[("x", 5, &[]), ("lim", 7, &[])],
        &["final_acc"],
        json!([
            {
                "target": "torch.ops.aten.add.Scalar",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "other", "arg": {"as_int": 1}}
                ],
                "outputs": [{"as_tensor": {"name": "a0"}}],
                "name": "outer_add"
            },
            {
                "target": "torch.ops.higher_order.while_loop",
                "inputs": [
                    {"name": "cond_fn", "arg": {"as_graph": {"name": "wl_cond", "graph": cond_fn}}},
                    {"name": "body_fn", "arg": {"as_graph": {"name": "wl_body", "graph": body_fn}}},
                    {"name": "carried_inputs", "arg": {"as_tensors": [{"name": "a0"}]}},
                    {"name": "additional_inputs", "arg": {"as_tensors": [{"name": "lim"}]}}
                ],
                "outputs": [{"as_tensor": {"name": "final_acc"}}],
                "name": "wl"
            }
        ]),
        vec![("a0", 5, &[]), ("final_acc", 5, &[])],
    );
    let wl_imp = import_pt2_bytes(&wl_pt2, &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = wl_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_i64(&[], &[0]);
        let lim = t_f32(&[], &[5.5]);
        let outs = sess.run(&[("x", &x), ("lim", &lim)]).unwrap();
        // a0 = 1 -> 3 -> 5 -> 7 (>= 5.5)
        assert_eq!(outs[0].to_vec_i64(), vec![7]);
    }
    #[cfg(not(feature = "session"))]
    let _ = wl_imp;

    // 2. If subgraph capturing outer `Add_0` must never emit a colliding local `Add_0`!
    let branch_g = json!({
        "inputs": [{"as_tensor": {"name": "v"}}],
        "outputs": [{"as_tensor": {"name": "r"}}],
        "nodes": [{
            "target": "torch.ops.aten.add.Tensor",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "v"}}},
                {"name": "other", "arg": {"as_tensor": {"name": "outer_sum"}}}
            ],
            "outputs": [{"as_tensor": {"name": "r"}}],
            "name": "inner_add"
        }],
        "tensor_values": {"v": dense_meta(7, &[2]), "r": dense_meta(7, &[2])}
    });
    let cap_pt2 = build_stateless_pt2(
        &[("pred", 12, &[]), ("a", 7, &[2]), ("b", 7, &[2])],
        &["y"],
        json!([
            {
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "b"}}}
                ],
                "outputs": [{"as_tensor": {"name": "outer_sum"}}],
                "name": "outer_add"
            },
            {
                "target": "torch.ops.higher_order.cond",
                "inputs": [
                    {"name": "pred", "arg": {"as_tensor": {"name": "pred"}}},
                    {"name": "true_fn", "arg": {"as_graph": {"name": "t_g", "graph": branch_g}}},
                    {"name": "false_fn", "arg": {"as_graph": {"name": "f_g", "graph": branch_g}}},
                    {"name": "operands", "arg": {"as_tensors": [{"name": "a"}]}}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "name": "cond_cap"
            }
        ]),
        vec![("outer_sum", 7, &[2]), ("y", 7, &[2])],
    );
    let cap_imp = import_pt2_bytes(&cap_pt2, &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = cap_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let pred = t_bool(&[], &[true]);
        let a = t_f32(&[2], &[1.0, 2.0]);
        let b = t_f32(&[2], &[3.0, 4.0]);
        let outs = sess.run(&[("pred", &pred), ("a", &a), ("b", &b)]).unwrap();
        // outer_sum = [4, 6], a + outer_sum = [5, 8]
        assert_f32_close(&outs[0].to_vec_f32(), &[5.0, 8.0], 1e-5);
    }
    #[cfg(not(feature = "session"))]
    let _ = cap_imp;

    // 3. auto_functionalized_v2 must reject strided/offset view metadata (`_size`/`_stride`/`_storage_offset`)
    //    instead of silently dropping it and mutating the whole base!
    let bad_view_pt2 = build_stateless_pt2(
        &[("x", 7, &[4]), ("src", 7, &[2])],
        &["out"],
        json!([{
            "target": "torch.ops.higher_order.auto_functionalized_v2",
            "inputs": [
                {"name": "_mutable_op", "arg": {"as_operator": "torch.ops.aten.copy_.default"}},
                {"name": "self_base_index", "arg": {"as_int": 0}},
                {"name": "self_size", "arg": {"as_ints": [2]}},
                {"name": "self_stride", "arg": {"as_ints": [2]}},
                {"name": "self_storage_offset", "arg": {"as_int": 1}},
                {"name": "src", "arg": {"as_tensor": {"name": "src"}}},
                {"name": "_all_bases", "arg": {"as_tensors": [{"name": "x"}]}}
            ],
            "outputs": [{"as_none": true}, {"as_tensor": {"name": "out"}}],
            "name": "bad_af2"
        }]),
        vec![("out", 7, &[4])],
    );
    let err = import_pt2_bytes(&bad_view_pt2, &ImportOptions::default())
        .err()
        .expect("strided view in auto_functionalized_v2 must fail closed");
    assert!(
        err.to_string().contains("as_strided") || err.to_string().contains("view metadata"),
        "unexpected error: {err}"
    );
}

#[test]
fn sequences_symbolic_zero_split_and_decreasing_tensor_split() {
    // 1. Symbolic dim fixed-arity split(split_size=6) on runtime length 10 -> [6, 4] (NOT [5, 5]!)
    let mut tvals = serde_json::Map::new();
    tvals.insert(
        "x".to_string(),
        json!({
            "dtype": 7,
            "sizes": [{"as_expr": {"expr_str": "Symbol('s0')", "hint": {"as_int": 10}}}],
            "requires_grad": false,
            "device": {"type": "cpu", "index": null},
            "strides": [{"as_int": 1}],
            "storage_offset": {"as_int": 0},
            "layout": 7
        }),
    );
    let ep_sym = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "a"}}, {"as_tensor": {"name": "b"}}],
            "nodes": [{
                "target": "torch.ops.aten.split.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "split_size", "arg": {"as_int": 6}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensors": [{"name": "a"}, {"name": "b"}]}],
                "name": "sym_split"
            }],
            "tensor_values": tvals,
            "sym_int_values": {},
            "sym_bool_values": {},
            "is_single_tensor_return": false
        }),
        json!([{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}]),
        json!([
            {"user_output": {"arg": {"as_tensor": {"name": "a"}}}},
            {"user_output": {"arg": {"as_tensor": {"name": "b"}}}}
        ]),
    );
    let mut b = Pt2Builder::new();
    b.add_model(&ep_sym, &json!({"config": {}}));
    let sym_imp = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = sym_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let x = t_f32(&[10], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        let outs = sess.run(&[("x", &x)]).unwrap();
        assert_eq!(outs[0].shape, vec![6]);
        assert_eq!(outs[1].shape, vec![4]);
        assert_f32_close(&outs[0].to_vec_f32(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], 1e-5);
        assert_f32_close(&outs[1].to_vec_f32(), &[6.0, 7.0, 8.0, 9.0], 1e-5);
    }
    #[cfg(not(feature = "session"))]
    let _ = sym_imp;

    // 2. Static zero extent `empty(0).split(2)` -> 1 empty tensor of shape [0]
    //    + decreasing `tensor_split([0,1,2,3,4], [3, 1])` -> ([0,1,2], [], [1,2,3,4])!
    let pt2 = build_stateless_pt2(
        &[("empty", 7, &[0]), ("x", 7, &[5])],
        &["e0", "s0", "s1", "s2"],
        json!([
            {
                "target": "torch.ops.aten.split.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "empty"}}},
                    {"name": "split_size", "arg": {"as_int": 2}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensors": [{"name": "e0"}]}],
                "name": "empty_split"
            },
            {
                "target": "torch.ops.aten.tensor_split.indices",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "indices", "arg": {"as_ints": [3, 1]}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensors": [{"name": "s0"}, {"name": "s1"}, {"name": "s2"}]}],
                "name": "dec_tsplit"
            }
        ]),
        vec![
            ("e0", 7, &[0]),
            ("s0", 7, &[3]),
            ("s1", 7, &[0]),
            ("s2", 7, &[4]),
        ],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let empty = t_f32(&[0], &[]);
        let x = t_f32(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0]);
        let outs = sess.run(&[("empty", &empty), ("x", &x)]).unwrap();
        assert_eq!(outs[0].shape, vec![0]);
        assert_f32_close(&outs[1].to_vec_f32(), &[0.0, 1.0, 2.0], 1e-5);
        assert_eq!(outs[2].shape, vec![0]);
        assert_f32_close(&outs[3].to_vec_f32(), &[1.0, 2.0, 3.0, 4.0], 1e-5);
    }
    #[cfg(not(feature = "session"))]
    let _ = imp;
}

#[test]
fn quantized_vision_and_residual_edge_cases() {
    // 1. TorchAO zero_point=None -> Int8 (not Uint8!), quantize_per_tensor.tensor2 dynamic bounds,
    //    choose_qparams_per_token all-zero -> 1e-5/127 & float zp, SYMMETRIC_NO_CLIPPING_ERR,
    //    Resize nearest-exact ([10,20,30,40]->[20,40]) & linear ([10,20,30,40]->[25]),
    //    O(N) mode([2,1,2])->(2,2) & tie [3,1,3,1]->(1,3), median NaN propagation,
    //    nanmedian([NaN, inf], dim=0)->(inf, 1), bucketize(NaN)->len(boundaries),
    //    isclose(1, inf)==false, isclose(-inf, inf)==false, isclose(inf, inf)==true!
    let pt2 = build_stateless_pt2(
        &[
            ("qx", 7, &[2, 4]),
            ("qsc", 7, &[2, 1]),
            ("qmin_t", 5, &[]),
            ("qmax_t", 5, &[]),
            ("zeros_tok", 7, &[1, 4]),
            ("asym_x", 7, &[1, 2]),
            ("sig", 7, &[1, 1, 4]),
            ("m1", 4, &[3]),
            ("m2", 4, &[4]),
            ("med_nan", 7, &[3]),
            ("nmed_inf", 7, &[2]),
            ("bkt_q", 7, &[2]),
            ("bkt_b", 7, &[3]),
            ("ic_a", 7, &[3]),
            ("ic_b", 7, &[3]),
        ],
        &[
            "q_no_zp",
            "q_t2",
            "tok_sc",
            "tok_zp",
            "noclip_sc",
            "rs_exact",
            "rs_lin1",
            "m1_v",
            "m1_i",
            "m2_v",
            "m2_i",
            "med_out",
            "nmed_v",
            "nmed_i",
            "bkt_out",
            "ic_out",
        ],
        json!([
            // TorchAO quantize_affine with zero_point=None & output_dtype=Int8
            {
                "target": "torch.ops.torchao.quantize_affine.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "qx"}}},
                    {"name": "block_size", "arg": {"as_ints": [1, 4]}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "qsc"}}},
                    {"name": "zero_point", "arg": {"as_none": true}},
                    {"name": "output_dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "q_no_zp"}}],
                "name": "q_no_zp_op"
            },
            // quantize_per_tensor.tensor2 with runtime tensor quant_min / quant_max
            {
                "target": "torch.ops.quantized_decomposed.quantize_per_tensor.tensor2",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "qx"}}},
                    {"name": "scale", "arg": {"as_float": 1.0}},
                    {"name": "zero_point", "arg": {"as_int": 0}},
                    {"name": "quant_min", "arg": {"as_tensor": {"name": "qmin_t"}}},
                    {"name": "quant_max", "arg": {"as_tensor": {"name": "qmax_t"}}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [{"as_tensor": {"name": "q_t2"}}],
                "name": "q_t2_op"
            },
            // choose_qparams_per_token on all-zero tensor
            {
                "target": "torch.ops.quantized_decomposed.choose_qparams_per_token.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "zeros_tok"}}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "tok_sc"}},
                    {"as_tensor": {"name": "tok_zp"}}
                ],
                "name": "tok_qp"
            },
            // torchao.choose_qparams_affine with SYMMETRIC_NO_CLIPPING_ERR on [-128, 127]
            {
                "target": "torch.ops.torchao.choose_qparams_affine.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "asym_x"}}},
                    {"name": "mapping_type", "arg": {"as_string": "SYMMETRIC_NO_CLIPPING_ERR"}},
                    {"name": "block_size", "arg": {"as_ints": [1, 2]}},
                    {"name": "target_dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "noclip_sc"}},
                    {"as_none": true}
                ],
                "name": "noclip_qp"
            },
            // Resize nearest-exact1d: [10,20,30,40] -> len 2 => [20, 40]
            {
                "target": "torch.ops.aten._upsample_nearest_exact1d.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "sig"}}},
                    {"name": "output_size", "arg": {"as_ints": [2]}}
                ],
                "outputs": [{"as_tensor": {"name": "rs_exact"}}],
                "name": "rs_ex"
            },
            // Resize linear1d (align_corners=False): [10,20,30,40] -> len 1 => [25]
            {
                "target": "torch.ops.aten.upsample_linear1d.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "sig"}}},
                    {"name": "output_size", "arg": {"as_ints": [1]}},
                    {"name": "align_corners", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "rs_lin1"}}],
                "name": "rs_l1"
            },
            // O(N) mode([2,1,2]) -> (2, 2) and tie mode([3,1,3,1]) -> (1, 3)
            {
                "target": "torch.ops.aten.mode.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "m1"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "m1_v"}},
                    {"as_tensor": {"name": "m1_i"}}
                ],
                "name": "mode1"
            },
            {
                "target": "torch.ops.aten.mode.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "m2"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "m2_v"}},
                    {"as_tensor": {"name": "m2_i"}}
                ],
                "name": "mode2"
            },
            // median([1, 2, NaN]) -> NaN
            {
                "target": "torch.ops.aten.median.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "med_nan"}}}],
                "outputs": [{"as_tensor": {"name": "med_out"}}],
                "name": "med_nan_op"
            },
            // nanmedian([NaN, +inf], dim=0) -> (+inf, 1)
            {
                "target": "torch.ops.aten.nanmedian.dim",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "nmed_inf"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "nmed_v"}},
                    {"as_tensor": {"name": "nmed_i"}}
                ],
                "name": "nmed_inf_op"
            },
            // bucketize([1.0, NaN], [0.5, 1.5, 2.5]) -> [1, 3]
            {
                "target": "torch.ops.aten.bucketize.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "bkt_q"}}},
                    {"name": "boundaries", "arg": {"as_tensor": {"name": "bkt_b"}}}
                ],
                "outputs": [{"as_tensor": {"name": "bkt_out"}}],
                "name": "bkt_nan_op"
            },
            // isclose([1.0, -inf, +inf], [+inf, +inf, +inf]) -> [false, false, true]
            {
                "target": "torch.ops.aten.isclose.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "ic_a"}}},
                    {"name": "other", "arg": {"as_tensor": {"name": "ic_b"}}}
                ],
                "outputs": [{"as_tensor": {"name": "ic_out"}}],
                "name": "ic_op"
            }
        ]),
        vec![
            ("q_no_zp", 2, &[2, 4]),
            ("q_t2", 2, &[2, 4]),
            ("tok_sc", 7, &[1, 1]),
            ("tok_zp", 7, &[1, 1]),
            ("noclip_sc", 7, &[1, 1]),
            ("rs_exact", 7, &[1, 1, 2]),
            ("rs_lin1", 7, &[1, 1, 1]),
            ("m1_v", 4, &[]),
            ("m1_i", 5, &[]),
            ("m2_v", 4, &[]),
            ("m2_i", 5, &[]),
            ("med_out", 7, &[]),
            ("nmed_v", 7, &[]),
            ("nmed_i", 5, &[]),
            ("bkt_out", 5, &[2]),
            ("ic_out", 12, &[3]),
        ],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let qx = t_f32(&[2, 4], &[-10.0, -2.0, 2.0, 10.0, -4.0, 0.0, 4.0, 8.0]);
        let qsc = t_f32(&[2, 1], &[1.0, 2.0]);
        let qmin_t = t_i64(&[], &[-5]);
        let qmax_t = t_i64(&[], &[5]);
        let zeros_tok = t_f32(&[1, 4], &[0.0; 4]);
        // [-128, 0] -> SYMMETRIC_NO_CLIPPING_ERR gives 128/128 = 1.0 (whereas SYMMETRIC gives 128/127.5 = 1.0039)
        let asym_x = t_f32(&[1, 2], &[-128.0, 0.0]);
        let sig = t_f32(&[1, 1, 4], &[10.0, 20.0, 30.0, 40.0]);
        let m1_bytes: Vec<u8> = [2i32, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let m1 = Tensor::from_raw(DataType::Int32, vec![3], &m1_bytes).unwrap();
        let m2_bytes: Vec<u8> = [3i32, 1, 3, 1]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let m2 = Tensor::from_raw(DataType::Int32, vec![4], &m2_bytes).unwrap();
        let med_nan = t_f32(&[3], &[1.0, 2.0, f32::NAN]);
        let nmed_inf = t_f32(&[2], &[f32::NAN, f32::INFINITY]);
        let bkt_q = t_f32(&[2], &[1.0, f32::NAN]);
        let bkt_b = t_f32(&[3], &[0.5, 1.5, 2.5]);
        let ic_a = t_f32(&[3], &[1.0, f32::NEG_INFINITY, f32::INFINITY]);
        let ic_b = t_f32(&[3], &[f32::INFINITY, f32::INFINITY, f32::INFINITY]);

        let outs = sess
            .run(&[
                ("qx", &qx),
                ("qsc", &qsc),
                ("qmin_t", &qmin_t),
                ("qmax_t", &qmax_t),
                ("zeros_tok", &zeros_tok),
                ("asym_x", &asym_x),
                ("sig", &sig),
                ("m1", &m1),
                ("m2", &m2),
                ("med_nan", &med_nan),
                ("nmed_inf", &nmed_inf),
                ("bkt_q", &bkt_q),
                ("bkt_b", &bkt_b),
                ("ic_a", &ic_a),
                ("ic_b", &ic_b),
            ])
            .unwrap();

        // 0: zero_point=None -> Int8 output!
        assert_eq!(outs[0].dtype, DataType::Int8);
        let q_i8: Vec<i8> = outs[0].as_bytes().iter().map(|&b| b as i8).collect();
        assert_eq!(q_i8, vec![-10, -2, 2, 10, -2, 0, 2, 4]);
        // 1: tensor2 dynamic clip [-5, 5]
        let qt2_i8: Vec<i8> = outs[1].as_bytes().iter().map(|&b| b as i8).collect();
        assert_eq!(qt2_i8, vec![-5, -2, 2, 5, -4, 0, 4, 5]);
        // 2-3: choose_qparams_per_token all-zero -> scale = 1e-5/127, floating zp = 0.0
        assert_f32_close(&outs[2].to_vec_f32(), &[1e-5f32 / 127.0], 1e-9);
        assert_eq!(outs[3].dtype, DataType::Float32);
        assert_f32_close(&outs[3].to_vec_f32(), &[0.0], 1e-9);
        // 4: SYMMETRIC_NO_CLIPPING_ERR on [-128, 0] -> scale = 1.0
        assert_f32_close(&outs[4].to_vec_f32(), &[1.0], 1e-6);
        // 5-6: Resize nearest-exact & linear length-1
        assert_f32_close(&outs[5].to_vec_f32(), &[20.0, 40.0], 1e-5);
        assert_f32_close(&outs[6].to_vec_f32(), &[25.0], 1e-5);
        // 7-10: O(N) mode
        assert_eq!(to_vec_i32(&outs[7]), vec![2]);
        assert_eq!(outs[8].to_vec_i64(), vec![2]);
        assert_eq!(to_vec_i32(&outs[9]), vec![1]);
        assert_eq!(outs[10].to_vec_i64(), vec![3]);
        // 11: median([1, 2, NaN]) -> NaN
        assert!(outs[11].to_vec_f32()[0].is_nan());
        // 12-13: nanmedian([NaN, +inf], dim=0) -> (+inf, 1)
        assert_eq!(outs[12].to_vec_f32(), vec![f32::INFINITY]);
        assert_eq!(outs[13].to_vec_i64(), vec![1]);
        // 14: bucketize([1.0, NaN], [0.5, 1.5, 2.5]) -> [1, 3]
        assert_eq!(outs[14].to_vec_i64(), vec![1, 3]);
        // 15: isclose([1, -inf, +inf], [+inf, +inf, +inf]) -> [false, false, true]
        assert_eq!(to_vec_bool(&outs[15]), vec![false, false, true]);
    }
    #[cfg(not(feature = "session"))]
    let _ = imp;

    // 2. Verify IR-level FP8 scalar + rowwise [M,1], Int64 TopK preservation (no Float64 cast),
    //    and symbolic AsSymInts Resize output_size!
    let fp8_pt2 = build_stateless_pt2(
        &[
            ("x", 7, &[3, 4]),
            ("s_scalar", 7, &[]),
            ("s_row", 7, &[3, 1]),
        ],
        &["q_sc", "q_rw"],
        json!([
            {
                "target": "torch.ops.torchao.quantize_affine_float8_non_decomposed.default",
                "inputs": [
                    {"name": "tensor", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "s_scalar"}}},
                    {"name": "float8_dtype", "arg": {"as_scalar_type": 29}}
                ],
                "outputs": [{"as_tensor": {"name": "q_sc"}}],
                "name": "fp8_sc"
            },
            {
                "target": "torch.ops.torchao.quantize_affine_float8_non_decomposed.default",
                "inputs": [
                    {"name": "tensor", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "scale", "arg": {"as_tensor": {"name": "s_row"}}},
                    {"name": "float8_dtype", "arg": {"as_scalar_type": 29}}
                ],
                "outputs": [{"as_tensor": {"name": "q_rw"}}],
                "name": "fp8_rw"
            }
        ]),
        vec![("q_sc", 29, &[3, 4]), ("q_rw", 29, &[3, 4])],
    );
    let fp8_imp = import_pt2_bytes(&fp8_pt2, &ImportOptions::default()).unwrap();
    assert!(fp8_imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "QuantizeLinear"
            && n.attr("axis").and_then(|a| a.as_int()) == Some(0)
            && n.attr("output_dtype").and_then(|a| a.as_int())
                == Some(i64::from(DataType::Float8E4M3FN.to_onnx()))
    }));

    // Verify Int32 exact zero-cast preservation into TopK
    let i32_topk_pt2 = build_stateless_pt2(
        &[("x", 4, &[4])],
        &["idx"],
        json!([{
            "target": "torch.ops.aten.argsort.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                {"name": "dim", "arg": {"as_int": 0}},
                {"name": "descending", "arg": {"as_bool": false}}
            ],
            "outputs": [{"as_tensor": {"name": "idx"}}],
            "name": "i32_argsort"
        }]),
        vec![("idx", 5, &[4])],
    );
    let i32_topk_imp = import_pt2_bytes(&i32_topk_pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&i32_topk_imp.graph, "TopK"));
    assert!(!has_op(&i32_topk_imp.graph, "Cast"));
}

#[test]
fn upsample_scale_int64_sort_qparams_and_empty_split_execution() {
    let pt2 = build_stateless_pt2(
        &[
            ("sig", 7, &[1, 1, 4]),
            ("bvec", 12, &[3]),
            ("i64vec", 5, &[4]),
            ("sym_range", 7, &[2]),
            ("empty0", 7, &[0]),
        ],
        &[
            "rs_3_s2",
            "bmode_v",
            "bmode_i",
            "i64_sort_v",
            "i64_sort_i",
            "i64_med",
            "i64_mode_v",
            "i64_mode_i",
            "qp_sc",
            "qp_zp",
            "split0_out",
        ],
        json!([
            // 1. upsample_linear1d(len4, [3], False, scales=2.0) -> shape [1,1,3], values [10.0, 12.5, 17.5]
            {
                "target": "torch.ops.aten.upsample_linear1d.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "sig"}}},
                    {"name": "output_size", "arg": {"as_ints": [3]}},
                    {"name": "align_corners", "arg": {"as_bool": false}},
                    {"name": "scales", "arg": {"as_float": 2.0}}
                ],
                "outputs": [{"as_tensor": {"name": "rs_3_s2"}}],
                "name": "rs_len3_s2"
            },
            // 2a. Bool mode([True, False, True]) -> (True, 2)
            {
                "target": "torch.ops.aten.mode.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "bvec"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "bmode_v"}},
                    {"as_tensor": {"name": "bmode_i"}}
                ],
                "name": "bool_mode"
            },
            // 2b. Int64 sort, median, mode executing on CPU EP
            {
                "target": "torch.ops.aten.sort.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "i64vec"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "descending", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "i64_sort_v"}},
                    {"as_tensor": {"name": "i64_sort_i"}}
                ],
                "name": "i64_sort"
            },
            {
                "target": "torch.ops.aten.median.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "i64vec"}}}],
                "outputs": [{"as_tensor": {"name": "i64_med"}}],
                "name": "i64_med_op"
            },
            {
                "target": "torch.ops.aten.mode.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "i64vec"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "keepdim", "arg": {"as_bool": false}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "i64_mode_v"}},
                    {"as_tensor": {"name": "i64_mode_i"}}
                ],
                "name": "i64_mode"
            },
            // 3. choose_qparams.tensor([-1.0, 1.0], -128, 127) -> zp == -1
            {
                "target": "torch.ops.quantized_decomposed.choose_qparams.tensor",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "sym_range"}}},
                    {"name": "quant_min", "arg": {"as_int": -128}},
                    {"name": "quant_max", "arg": {"as_int": 127}},
                    {"name": "eps", "arg": {"as_float": 1e-7}},
                    {"name": "dtype", "arg": {"as_scalar_type": 2}}
                ],
                "outputs": [
                    {"as_tensor": {"name": "qp_sc"}},
                    {"as_tensor": {"name": "qp_zp"}}
                ],
                "name": "qp_sym"
            },
            // 4. empty(0).split(0) -> 1 empty tensor of shape [0]
            {
                "target": "torch.ops.aten.split.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "empty0"}}},
                    {"name": "split_size", "arg": {"as_int": 0}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensors": [{"name": "split0_out"}]}],
                "name": "split_zero_empty"
            }
        ]),
        vec![
            ("rs_3_s2", 7, &[1, 1, 3]),
            ("bmode_v", 12, &[]),
            ("bmode_i", 5, &[]),
            ("i64_sort_v", 5, &[4]),
            ("i64_sort_i", 5, &[4]),
            ("i64_med", 5, &[]),
            ("i64_mode_v", 5, &[]),
            ("i64_mode_i", 5, &[]),
            ("qp_sc", 8, &[1]),
            ("qp_zp", 5, &[1]),
            ("split0_out", 7, &[0]),
        ],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let sig = t_f32(&[1, 1, 4], &[10.0, 20.0, 30.0, 40.0]);
        let bvec = t_bool(&[3], &[true, false, true]);
        let i64vec = t_i64(&[4], &[30, 10, 30, 20]);
        let sym_range = t_f32(&[2], &[-1.0, 1.0]);
        let empty0 = t_f32(&[0], &[]);

        let outs = sess
            .run(&[
                ("sig", &sig),
                ("bvec", &bvec),
                ("i64vec", &i64vec),
                ("sym_range", &sym_range),
                ("empty0", &empty0),
            ])
            .unwrap();

        // 1. upsample_linear1d(len4, [3], False, 2.0) -> [10.0, 12.5, 17.5]
        assert_eq!(outs[0].shape, vec![1, 1, 3]);
        assert_f32_close(&outs[0].to_vec_f32(), &[10.0, 12.5, 17.5], 1e-5);
        // 2a. Bool mode([True, False, True]) -> (True, 2)
        assert_eq!(to_vec_bool(&outs[1]), vec![true]);
        assert_eq!(outs[2].to_vec_i64(), vec![2]);
        // 2b. Int64 sort, median, mode
        assert_eq!(outs[3].to_vec_i64(), vec![10, 20, 30, 30]);
        assert_eq!(outs[4].to_vec_i64(), vec![1, 3, 0, 2]);
        assert_eq!(outs[5].to_vec_i64(), vec![20]);
        assert_eq!(outs[6].to_vec_i64(), vec![30]);
        assert_eq!(outs[7].to_vec_i64(), vec![2]);
        // 3. choose_qparams([-1.0, 1.0], -128, 127) -> Float64 scale & zp == -1
        assert_eq!(outs[8].dtype, DataType::Float64);
        assert_eq!(outs[9].to_vec_i64(), vec![-1]);
        // 4. empty(0).split(0) -> shape [0]
        assert_eq!(outs[10].shape, vec![0]);
    }
    #[cfg(not(feature = "session"))]
    let _ = imp;
}

/// Exact `Int64` `TopK` (without lossy `Float64` cast): `sort`, `argsort`, `kthvalue`, `median`,
/// and `mode` must distinguish `2^53 = 9007199254740992` from `2^53 + 1 = 9007199254740993`.
#[test]
fn exact_int64_topk_distinguishes_above_2_pow_53() {
    let pt2 = build_stateless_pt2(
        &[("x", 5, &[4]), ("x_mode", 5, &[5])],
        &["s_vals", "s_inds", "as_inds", "kth_v", "med_v", "mode_v"],
        json!([
            {
                "target": "torch.ops.aten.sort.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "descending", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "s_vals"}}, {"as_tensor": {"name": "s_inds"}}],
                "name": "sort_i64"
            },
            {
                "target": "torch.ops.aten.argsort.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "dim", "arg": {"as_int": 0}},
                    {"name": "descending", "arg": {"as_bool": false}}
                ],
                "outputs": [{"as_tensor": {"name": "as_inds"}}],
                "name": "argsort_i64"
            },
            {
                "target": "torch.ops.aten.kthvalue.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}},
                    {"name": "k", "arg": {"as_int": 3}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "kth_v"}}, {"as_tensor": {"name": "kth_i"}}],
                "name": "kth_i64"
            },
            {
                "target": "torch.ops.aten.median.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}}],
                "outputs": [{"as_tensor": {"name": "med_v"}}],
                "name": "med_i64"
            },
            {
                "target": "torch.ops.aten.mode.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x_mode"}}},
                    {"name": "dim", "arg": {"as_int": 0}}
                ],
                "outputs": [{"as_tensor": {"name": "mode_v"}}, {"as_tensor": {"name": "mode_i"}}],
                "name": "mode_i64"
            }
        ]),
        vec![
            ("s_vals", 5, &[4]),
            ("s_inds", 5, &[4]),
            ("as_inds", 5, &[4]),
            ("kth_v", 5, &[]),
            ("kth_i", 5, &[]),
            ("med_v", 5, &[]),
            ("mode_v", 5, &[]),
            ("mode_i", 5, &[]),
        ],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    // Verify TopK runs directly on Int64 with zero Cast-to-Float64!
    assert!(imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "TopK"
            && n.inputs()[0].is_some_and(|v| imp.graph.value(v).dtype() == DataType::Int64)
    }));
    assert!(!imp.graph.nodes().iter().any(|(_, n)| {
        n.op_type == "Cast"
            && n.attr("to").and_then(|a| a.as_int()) == Some(i64::from(DataType::Float64.to_onnx()))
    }));

    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let base: i64 = 1i64 << 53; // 9007199254740992 (exact boundary where f64 loses +1)
        let x = t_i64(&[4], &[base + 1, base - 1, base + 2, base]);
        let x_mode = t_i64(&[5], &[base, base + 1, base + 1, base, base + 1]);
        let outs = sess.run(&[("x", &x), ("x_mode", &x_mode)]).unwrap();
        assert_eq!(
            outs[0].to_vec_i64(),
            vec![base - 1, base, base + 1, base + 2]
        );
        assert_eq!(outs[1].to_vec_i64(), vec![1, 3, 0, 2]);
        assert_eq!(outs[2].to_vec_i64(), vec![1, 3, 0, 2]);
        assert_eq!(outs[3].to_vec_i64(), vec![base + 1]);
        assert_eq!(outs[4].to_vec_i64(), vec![base]);
        assert_eq!(outs[5].to_vec_i64(), vec![base + 1]);
    }
}

/// Packed `torchao.int4_weight_only` lowers to portable opset-29 `DequantizeLinear` + `MatMul`
/// with zero `com.microsoft` ops and executes accurately on CPU EP.
#[test]
fn torchao_int4_packed_emits_portable_dequantize_linear_without_com_microsoft() {
    // A: [1, 4], B_packed: [2, 2, 1] Uint8 (N=2, G=2 groups of size 2 -> 1 byte per group: lo=even, hi=odd)
    // qScaleAndZeros: [2, 2, 2] Float32 ([G, N, 2] = (scale, offset))
    // Group 0 (cols 0,1), row 0: byte 0xA9 -> q=[9, 10], scale=0.5, offset=1.0 -> w=[(9-8)*0.5+1, (10-8)*0.5+1] = [1.5, 2.0]
    // Group 1 (cols 2,3), row 0: byte 0x87 -> q=[7, 8], scale=1.0, offset=0.0 -> w=[-1.0, 0.0]
    // Row 1: all bytes 0x88 -> q=[8, 8], scale=1.0, offset=2.0 -> w=[2.0, 2.0, 2.0, 2.0]
    let pt2 = build_stateless_pt2(
        &[
            ("a", 7, &[1, 4]),
            ("b_packed", 1, &[2, 2, 1]),
            ("sz", 7, &[2, 2, 2]),
        ],
        &["out"],
        json!([{
            "target": "torch.ops.torchao.int4_weight_only.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a"}}},
                {"name": "mat2", "arg": {"as_tensor": {"name": "b_packed"}}},
                {"name": "qGroupSize", "arg": {"as_int": 2}},
                {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sz"}}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "name": "int4_mm"
        }]),
        vec![("out", 7, &[1, 2])],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&imp.graph, "DequantizeLinear"));
    assert!(has_op(&imp.graph, "MatMul"));
    assert!(
        !imp.graph.opset_imports().contains_key("com.microsoft")
            && !imp
                .graph
                .nodes()
                .iter()
                .any(|(_, n)| n.domain() == "com.microsoft"),
        "torchao.int4_weight_only must emit zero com.microsoft ops"
    );

    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let a = t_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
        let b_packed =
            Tensor::from_raw(DataType::Uint8, vec![2, 2, 1], &[0xA9, 0x87, 0x88, 0x88]).unwrap();
        // sz shape [G=2, N=2, 2]:
        // g=0, n=0: (0.5, 1.0); g=0, n=1: (1.0, 2.0)
        // g=1, n=0: (1.0, 0.0); g=1, n=1: (1.0, 2.0)
        let sz = t_f32(&[2, 2, 2], &[0.5, 1.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0]);
        let outs = sess
            .run(&[("a", &a), ("b_packed", &b_packed), ("sz", &sz)])
            .unwrap();
        // row 0: 1*1.5 + 2*2.0 + 3*(-1.0) + 4*0.0 = 2.5
        // row 1: (1+2+3+4)*2.0 = 20.0
        assert_f32_close(&outs[0].to_vec_f32(), &[2.5, 20.0], 1e-5);
    }

    // Separate `[N, G]` scales with omitted `zero_points` (defaults to midpoint 8 -> 0x88 => 0.0)
    // and with packed nibble `Uint8` `zero_points` (`[N, G/2]`).
    let zp_pt2 = build_stateless_pt2(
        &[
            ("a", 7, &[1, 4]),
            ("b_packed", 1, &[2, 2, 1]),
            ("sc", 7, &[2, 2]),
            ("zp_packed", 1, &[2, 1]),
        ],
        &["out_default_zp", "out_packed_zp"],
        json!([
            {
                "target": "torch.ops.torchao.int4_weight_only.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a"}}},
                    {"name": "mat2", "arg": {"as_tensor": {"name": "b_packed"}}},
                    {"name": "qGroupSize", "arg": {"as_int": 2}},
                    {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sc"}}}
                ],
                "outputs": [{"as_tensor": {"name": "out_default_zp"}}],
                "name": "int4_default_zp"
            },
            {
                "target": "torch.ops.torchao.int4_weight_only.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a"}}},
                    {"name": "mat2", "arg": {"as_tensor": {"name": "b_packed"}}},
                    {"name": "qGroupSize", "arg": {"as_int": 2}},
                    {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sc"}}},
                    {"name": "zero_points", "arg": {"as_tensor": {"name": "zp_packed"}}}
                ],
                "outputs": [{"as_tensor": {"name": "out_packed_zp"}}],
                "name": "int4_packed_zp"
            }
        ]),
        vec![
            ("out_default_zp", 7, &[1, 2]),
            ("out_packed_zp", 7, &[1, 2]),
        ],
    );
    let zp_imp = import_pt2_bytes(&zp_pt2, &ImportOptions::default()).unwrap();
    #[cfg(feature = "session")]
    {
        let mut sess = zp_imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        let a = t_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
        // Row 0: group 0 = 0xA9 (q=[9,10]), group 1 = 0x87 (q=[7,8]); Row 1: 0x88, 0x88 (q=[8,8,8,8])
        let b_packed =
            Tensor::from_raw(DataType::Uint8, vec![2, 2, 1], &[0xA9, 0x87, 0x88, 0x88]).unwrap();
        let sc = t_f32(&[2, 2], &[0.5, 1.0, 2.0, 2.0]);
        // Packed zero points [N=2, G/2=1]:
        // Row 0: 0x79 -> zp=[9, 7] => q-zp = [0, 1, 0, 1] -> w = [0, 0.5, 0, 1.0] -> dot([1,2,3,4]) = 1 + 4 = 5.0
        // Row 1: 0x67 -> zp=[7, 6] => q-zp = [1, 1, 2, 2] -> w = [2, 2, 4, 4] -> dot([1,2,3,4]) = 2+4+12+16 = 34.0
        let zp_packed = Tensor::from_raw(DataType::Uint8, vec![2, 1], &[0x79, 0x67]).unwrap();
        let outs = sess
            .run(&[
                ("a", &a),
                ("b_packed", &b_packed),
                ("sc", &sc),
                ("zp_packed", &zp_packed),
            ])
            .unwrap();
        // Default midpoint zp=8:
        // Row 0: w = [(9-8)*0.5, (10-8)*0.5, (7-8)*1.0, (8-8)*1.0] = [0.5, 1.0, -1.0, 0.0] -> dot = 0.5+2-3+0 = -0.5
        // Row 1: 0x88 with midpoint 8 -> all zeros -> dot = 0.0
        assert_f32_close(&outs[0].to_vec_f32(), &[-0.5, 0.0], 1e-5);
        assert_f32_close(&outs[1].to_vec_f32(), &[5.0, 34.0], 1e-5);
    }
    #[cfg(not(feature = "session"))]
    let _ = zp_imp;

    // Hardware-tiled ATen `_weight_int4pack_mm*` must fail closed instead of decoding as row-major.
    for target in [
        "torch.ops.aten._weight_int4pack_mm.default",
        "torch.ops.aten._weight_int4pack_mm_for_cpu.default",
    ] {
        let bad = build_stateless_pt2(
            &[
                ("a", 7, &[1, 4]),
                ("b_packed", 1, &[2, 2, 1]),
                ("sz", 7, &[2, 2, 2]),
            ],
            &["out"],
            json!([{
                "target": target,
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a"}}},
                    {"name": "mat2", "arg": {"as_tensor": {"name": "b_packed"}}},
                    {"name": "qGroupSize", "arg": {"as_int": 2}},
                    {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sz"}}}
                ],
                "outputs": [{"as_tensor": {"name": "out"}}],
                "name": "bad_int4"
            }]),
            vec![("out", 7, &[1, 2])],
        );
        assert!(
            import_pt2_bytes(&bad, &ImportOptions::default()).is_err(),
            "{target} must reject opaque hardware-tiled int4 layout"
        );
    }
}

/// `cdist` FP16 overflow prevention, `p=0`/`p=+inf` NaN semantics, Gram `MatMul` path on large/mm
/// `p=2`, and antialiased `Resize` float64 scale floor (`10 * 0.7 -> 7`, not `6`).
#[test]
fn cdist_fp16_nan_gram_and_antialiased_resize_scale_floor() {
    let pt2 = build_stateless_pt2(
        &[
            ("h1", 6, &[1, 1]),
            ("h2", 6, &[1, 1]),
            ("n1", 7, &[1, 2]),
            ("n2", 7, &[1, 2]),
            ("all_nan", 7, &[1, 2]),
            ("big1", 7, &[26, 3]),
            ("big2", 7, &[4, 3]),
            ("line10", 7, &[1, 1, 1, 10]),
        ],
        &[
            "c_fp16",
            "c_p0_nan",
            "c_pinf_nan",
            "c_pinf_all_nan",
            "c_gram",
            "aa_scale7",
        ],
        json!([
            {
                "target": "torch.ops.aten.cdist.default",
                "inputs": [
                    {"name": "x1", "arg": {"as_tensor": {"name": "h1"}}},
                    {"name": "x2", "arg": {"as_tensor": {"name": "h2"}}},
                    {"name": "p", "arg": {"as_float": 2.0}}
                ],
                "outputs": [{"as_tensor": {"name": "c_fp16"}}],
                "name": "cdist_fp16"
            },
            {
                "target": "torch.ops.aten.cdist.default",
                "inputs": [
                    {"name": "x1", "arg": {"as_tensor": {"name": "n1"}}},
                    {"name": "x2", "arg": {"as_tensor": {"name": "n2"}}},
                    {"name": "p", "arg": {"as_float": 0.0}}
                ],
                "outputs": [{"as_tensor": {"name": "c_p0_nan"}}],
                "name": "cdist_p0"
            },
            {
                "target": "torch.ops.aten.cdist.default",
                "inputs": [
                    {"name": "x1", "arg": {"as_tensor": {"name": "n1"}}},
                    {"name": "x2", "arg": {"as_tensor": {"name": "n2"}}},
                    {"name": "p", "arg": {"as_float": "Infinity"}}
                ],
                "outputs": [{"as_tensor": {"name": "c_pinf_nan"}}],
                "name": "cdist_pinf"
            },
            {
                "target": "torch.ops.aten.cdist.default",
                "inputs": [
                    {"name": "x1", "arg": {"as_tensor": {"name": "all_nan"}}},
                    {"name": "x2", "arg": {"as_tensor": {"name": "all_nan"}}},
                    {"name": "p", "arg": {"as_float": "Infinity"}}
                ],
                "outputs": [{"as_tensor": {"name": "c_pinf_all_nan"}}],
                "name": "cdist_pinf_all_nan"
            },
            {
                "target": "torch.ops.aten.cdist.default",
                "inputs": [
                    {"name": "x1", "arg": {"as_tensor": {"name": "big1"}}},
                    {"name": "x2", "arg": {"as_tensor": {"name": "big2"}}},
                    {"name": "p", "arg": {"as_float": 2.0}}
                ],
                "outputs": [{"as_tensor": {"name": "c_gram"}}],
                "name": "cdist_gram"
            },
            {
                "target": "torch.ops.aten._upsample_bilinear2d_aa.vec",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "line10"}}},
                    {"name": "output_size", "arg": {"as_none": true}},
                    {"name": "align_corners", "arg": {"as_bool": false}},
                    {"name": "scale_factors", "arg": {"as_floats": [1.0, 0.7]}}
                ],
                "outputs": [{"as_tensor": {"name": "aa_scale7"}}],
                "name": "aa_scale7_op"
            }
        ]),
        vec![
            ("c_fp16", 6, &[1, 1]),
            ("c_p0_nan", 7, &[1, 1]),
            ("c_pinf_nan", 7, &[1, 1]),
            ("c_pinf_all_nan", 7, &[1, 1]),
            ("c_gram", 7, &[26, 4]),
            ("aa_scale7", 7, &[1, 1, 1, 7]),
        ],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    // Large M=26 > 25 Euclidean cdist must use Gram MatMul instead of [M, N, D] broadcast diff.
    assert!(has_op(&imp.graph, "MatMul"));

    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        // FP16 256.0 = 0x5C00, 0.0 = 0x0000
        let h1 = Tensor::from_raw(DataType::Float16, vec![1, 1], &0x5C00u16.to_le_bytes()).unwrap();
        let h2 = Tensor::from_raw(DataType::Float16, vec![1, 1], &0x0000u16.to_le_bytes()).unwrap();
        let n1 = t_f32(&[1, 2], &[f32::NAN, 2.0]);
        let n2 = t_f32(&[1, 2], &[f32::NAN, 0.0]);
        let all_nan = t_f32(&[1, 2], &[f32::NAN, f32::NAN]);
        let big1_v: Vec<f32> = (0..78).map(|i| (i as f32) * 0.1).collect();
        let big2_v: Vec<f32> = (0..12).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let big1 = t_f32(&[26, 3], &big1_v);
        let big2 = t_f32(&[4, 3], &big2_v);
        let line10 = t_f32(
            &[1, 1, 1, 10],
            &(0..10).map(|i| i as f32).collect::<Vec<_>>(),
        );
        let outs = sess
            .run(&[
                ("h1", &h1),
                ("h2", &h2),
                ("n1", &n1),
                ("n2", &n2),
                ("all_nan", &all_nan),
                ("big1", &big1),
                ("big2", &big2),
                ("line10", &line10),
            ])
            .unwrap();

        // 1. FP16 cdist([[256]], [[0]]) == [[256]] (bits 0x5C00, NOT inf 0x7C00)
        assert_eq!(outs[0].as_bytes(), &0x5C00u16.to_le_bytes());
        // 2. cdist p=0 propagates NaN
        assert!(outs[1].to_vec_f32()[0].is_nan());
        // 3. cdist p=inf ignores NaN -> 2.0 (and all-NaN -> 0.0)
        assert_f32_close(&outs[2].to_vec_f32(), &[2.0], 1e-6);
        assert_f32_close(&outs[3].to_vec_f32(), &[0.0], 1e-6);
        // 4. Gram MatMul cdist matches direct Euclidean distances
        let got_gram = outs[4].to_vec_f32();
        let mut exp_gram = Vec::with_capacity(26 * 4);
        for i in 0..26 {
            for j in 0..4 {
                let mut s = 0.0f32;
                for d in 0..3 {
                    let diff = big1_v[i * 3 + d] - big2_v[j * 3 + d];
                    s += diff * diff;
                }
                exp_gram.push(s.sqrt());
            }
        }
        assert_f32_close(&got_gram, &exp_gram, 1e-4);
        // 5. Antialiased bilinear resize [1, 1, 1, 10] with scale=0.7 -> exact width 7 and values!
        assert_eq!(outs[5].shape, vec![1, 1, 1, 7]);
        assert_f32_close(
            &outs[5].to_vec_f32(),
            &[
                0.346_153_86,
                1.629_629_5,
                3.064_516_3,
                4.5,
                5.935_484,
                7.370_370_4,
                8.653_847,
            ],
            1e-4,
        );
    }
}

#[test]
fn int4_single_group_packed_zp_and_partial_k_slice_execute() {
    // 1. Single-group packed Uint8 zero_points with non-zero high padding nibble (0x79 -> low nibble 9)
    // 2. Non-divisible K=3 with group_size=2 (n_groups = ceil(3/2) = 2, padded_k = 4, sliced to 3).
    let pt2 = build_stateless_pt2(
        &[
            ("a1", 7, &[1, 2]),
            ("b1", 1, &[2, 1, 1]),
            ("sc1", 7, &[2, 1]),
            ("zp1", 1, &[2, 1]),
            ("a_part", 7, &[1, 3]),
            ("b_part", 1, &[1, 2, 1]),
            ("sc_part", 7, &[1, 2]),
        ],
        &["out_single_zp", "out_partial_k"],
        json!([
            {
                "target": "torch.ops.torchao.int4_weight_only.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a1"}}},
                    {"name": "mat2", "arg": {"as_tensor": {"name": "b1"}}},
                    {"name": "qGroupSize", "arg": {"as_int": 2}},
                    {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sc1"}}},
                    {"name": "zero_points", "arg": {"as_tensor": {"name": "zp1"}}}
                ],
                "outputs": [{"as_tensor": {"name": "out_single_zp"}}],
                "name": "int4_single_zp"
            },
            {
                "target": "torch.ops.torchao.int4_weight_only.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "a_part"}}},
                    {"name": "mat2", "arg": {"as_tensor": {"name": "b_part"}}},
                    {"name": "qGroupSize", "arg": {"as_int": 2}},
                    {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sc_part"}}}
                ],
                "outputs": [{"as_tensor": {"name": "out_partial_k"}}],
                "name": "int4_partial_k"
            }
        ]),
        vec![("out_single_zp", 7, &[1, 2]), ("out_partial_k", 7, &[1, 1])],
    );
    let imp = import_pt2_bytes(&pt2, &ImportOptions::default()).unwrap();
    assert!(has_op(&imp.graph, "DequantizeLinear"));
    assert!(has_op(&imp.graph, "Slice"));
    assert!(has_op(&imp.graph, "MatMul"));

    // Overflowing qGroupSize must return a clean import error, never panic.
    let bad_group_pt2 = build_stateless_pt2(
        &[
            ("a1", 7, &[1, 2]),
            ("b1", 1, &[2, 1, 1]),
            ("sc1", 7, &[2, 1]),
        ],
        &["out_bad"],
        json!([{
            "target": "torch.ops.torchao.int4_weight_only.default",
            "inputs": [
                {"name": "self", "arg": {"as_tensor": {"name": "a1"}}},
                {"name": "mat2", "arg": {"as_tensor": {"name": "b1"}}},
                {"name": "qGroupSize", "arg": {"as_int": i64::MAX - 1}},
                {"name": "qScaleAndZeros", "arg": {"as_tensor": {"name": "sc1"}}}
            ],
            "outputs": [{"as_tensor": {"name": "out_bad"}}],
            "name": "int4_bad_group"
        }]),
        vec![("out_bad", 7, &[1, 2])],
    );
    assert!(import_pt2_bytes(&bad_group_pt2, &ImportOptions::default()).is_err());

    #[cfg(feature = "session")]
    {
        let mut sess = imp
            .into_session_builder()
            .device(DevicePreference::Cpu)
            .build()
            .unwrap();
        // Single group:
        // Row 0: b1=0xBA -> q=[10, 11], zp=0x79 -> low nibble 9 (ignore high 7), scale=0.5 -> w=[0.5, 1.0]
        // Row 1: b1=0x88 -> q=[8, 8],   zp=0xF8 -> low nibble 8, scale=2.0 -> w=[0.0, 0.0]
        // a1=[2.0, 3.0] -> out=[2*0.5 + 3*1.0, 0.0] = [4.0, 0.0]
        let a1 = Tensor::from_f32(&[1, 2], &[2.0, 3.0]).unwrap();
        let b1 = Tensor::from_raw(DataType::Uint8, vec![2, 1, 1], &[0xBAu8, 0x88]).unwrap();
        let sc1 = Tensor::from_f32(&[2, 1], &[0.5, 2.0]).unwrap();
        let zp1 = Tensor::from_raw(DataType::Uint8, vec![2, 1], &[0x79u8, 0xF8]).unwrap();

        // Partial K=3, group_size=2 (padded_k=4):
        // Group 0: 0xA9 -> q=[9, 10], zp=8, scale=1.0 -> w=[1.0, 2.0]
        // Group 1: 0xF9 -> q=[9, 15(pad)], zp=8, scale=0.5 -> w=[0.5, 3.5(sliced off)]
        // a_part=[1.0, 2.0, 4.0] -> 1*1 + 2*2 + 4*0.5 = 7.0
        let a_part = Tensor::from_f32(&[1, 3], &[1.0, 2.0, 4.0]).unwrap();
        let b_part = Tensor::from_raw(DataType::Uint8, vec![1, 2, 1], &[0xA9u8, 0xF9]).unwrap();
        let sc_part = Tensor::from_f32(&[1, 2], &[1.0, 0.5]).unwrap();

        let outs = sess
            .run(&[
                ("a1", &a1),
                ("b1", &b1),
                ("sc1", &sc1),
                ("zp1", &zp1),
                ("a_part", &a_part),
                ("b_part", &b_part),
                ("sc_part", &sc_part),
            ])
            .unwrap();
        assert_f32_close(&outs[0].to_vec_f32(), &[4.0, 0.0], 1e-6);
        assert_f32_close(&outs[1].to_vec_f32(), &[7.0], 1e-6);
    }
}

/// Source-level policy guard: `crates/onnx-torch-importer/src` must never emit `com.microsoft` ops.
#[test]
fn importer_source_emits_zero_com_microsoft_ops() {
    fn visit(dir: &std::path::Path, hits: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                visit(&path, hits);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                let text = std::fs::read_to_string(&path).unwrap();
                for (lineno, line) in text.lines().enumerate() {
                    if line.contains("\"com.microsoft\"") {
                        hits.push(format!(
                            "{}:{}: {}",
                            path.display(),
                            lineno + 1,
                            line.trim()
                        ));
                    }
                }
            }
        }
    }
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut hits = Vec::new();
    visit(&src_dir, &mut hits);
    assert!(
        hits.is_empty(),
        "onnx-torch-importer/src must not emit com.microsoft domain ops, found:\n{}",
        hits.join("\n")
    );
}
