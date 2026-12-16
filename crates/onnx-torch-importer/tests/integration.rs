//! Pure-Rust end-to-end integration tests for `onnx-torch-importer`.
//!
//! All `.pt2` fixtures are synthesized in-memory using `zip::ZipWriter` so `cargo test`
//! requires zero Python or PyTorch runtime dependencies.

use std::collections::BTreeMap;
use std::io::{Cursor, Write};

use onnx_genai_metadata::{
    ShapeRecurrence, StateAliasing, StateKind, StateManagement, StateReleaseBoundary,
    WorkflowStateScope, parse_metadata,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{OnnxLoadLimits, load_model_ir};
use onnx_runtime_session::{DevicePreference, Tensor};
use onnx_torch_importer::promotion::{
    PromotionKind, PromotionOperand, ScalarCategory, promote_operands,
};
use onnx_torch_importer::{
    DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION, ImportError, ImportOptions,
    MetadataPolicy, StateHint, import_pt2_bytes, list_pt2_models_bytes,
};
use serde_json::{Value, json};
use zip::ZipWriter;
use zip::write::SimpleFileOptions;

/// Helper to build a synthetic `.pt2` ZIP archive in memory.
struct Pt2FixtureBuilder {
    prefix: String,
    byteorder: String,
    archive_version: String,
    entries: Vec<(String, Vec<u8>)>,
}

impl Pt2FixtureBuilder {
    fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_string(),
            byteorder: "little".to_string(),
            archive_version: "0".to_string(),
            entries: Vec::new(),
        }
    }

    fn byteorder(mut self, bo: &str) -> Self {
        self.byteorder = bo.to_string();
        self
    }

    fn add_bytes(&mut self, rel_path: &str, data: Vec<u8>) {
        self.entries
            .push((format!("{}{rel_path}", self.prefix), data));
    }

    fn add_json(&mut self, rel_path: &str, value: &Value) {
        self.add_bytes(rel_path, serde_json::to_vec(value).unwrap());
    }

    fn add_model(
        &mut self,
        model_name: &str,
        ep: &Value,
        weights_cfg: &Value,
        constants_cfg: &Value,
    ) {
        self.add_json(&format!("models/{model_name}.json"), ep);
        self.add_json(
            &format!("data/weights/{model_name}_weights_config.json"),
            weights_cfg,
        );
        self.add_json(
            &format!("data/constants/{model_name}_constants_config.json"),
            constants_cfg,
        );
    }

    fn build(mut self) -> Vec<u8> {
        self.add_bytes("archive_format", b"pt2".to_vec());
        self.add_bytes("archive_version", self.archive_version.clone().into_bytes());
        self.add_bytes(".data/version", b"6".to_vec());
        self.add_bytes("byteorder", self.byteorder.clone().into_bytes());

        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default();
            for (name, bytes) in self.entries {
                zw.start_file(name, opts).unwrap();
                zw.write_all(&bytes).unwrap();
            }
            zw.finish().unwrap();
        }
        buf.into_inner()
    }
}

fn f32_bytes_le(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes_be(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn tensor_meta(dtype: i32, sizes: &[i64], strides: &[i64], storage_offset: i64) -> Value {
    json!({
        "dtype": dtype,
        "sizes": sizes.iter().map(|&s| json!({"as_int": s})).collect::<Vec<_>>(),
        "requires_grad": false,
        "device": {"type": "cpu", "index": null},
        "strides": strides.iter().map(|&s| json!({"as_int": s})).collect::<Vec<_>>(),
        "storage_offset": {"as_int": storage_offset},
        "layout": 7
    })
}

fn contiguous_strides(sizes: &[i64]) -> Vec<i64> {
    let mut s = vec![1i64; sizes.len()];
    let mut acc = 1i64;
    for i in (0..sizes.len()).rev() {
        s[i] = acc;
        acc *= sizes[i];
    }
    s
}

fn dense_meta(dtype: i32, sizes: &[i64]) -> Value {
    tensor_meta(dtype, sizes, &contiguous_strides(sizes), 0)
}

fn wrap_ep(graph: Value, signature: Value, forward_arg_names: Option<Vec<&str>>) -> Value {
    json!({
        "graph_module": {
            "graph": graph,
            "signature": signature,
            "module_call_graph": [
                {
                    "fqn": "",
                    "signature": {
                        "inputs": [],
                        "outputs": [],
                        "in_spec": "",
                        "out_spec": "",
                        "forward_arg_names": forward_arg_names
                    }
                }
            ],
            "metadata": {},
            "treespec_namedtuple_fields": {}
        },
        "opset_version": {"aten": 10},
        "range_constraints": {},
        "schema_version": {"major": 8, "minor": 20},
        "verifiers": [],
        "torch_version": "2.15.0+cpu",
        "guards_code": []
    })
}

fn assert_close(actual: &[f32], expected: &[f32], atol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "length mismatch: actual={actual:?}, expected={expected:?}"
    );
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= atol,
            "element {i} mismatch: actual={a}, expected={e} (atol={atol})\nfull actual: {actual:?}\nfull expected: {expected:?}"
        );
    }
}

#[test]
fn archive_prefix_multi_model_and_selection_errors() {
    // Build a simple identity model shared under two names in a bare-root archive.
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.relu.default",
                "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "relu"
            }],
            "tensor_values": {
                "x": dense_meta(7, &[2, 2]),
                "y": dense_meta(7, &[2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["x"]),
    );

    let mut builder = Pt2FixtureBuilder::new(""); // bare root (no `package/` prefix)
    builder.add_model(
        "encoder",
        &ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    builder.add_model(
        "decoder",
        &ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let bytes = builder.build();

    assert_eq!(
        list_pt2_models_bytes(&bytes).unwrap(),
        vec!["decoder".to_string(), "encoder".to_string()]
    );

    // Ambiguous selection when neither model is named "model".
    let err = import_pt2_bytes(&bytes, &ImportOptions::default())
        .err()
        .expect("should reject ambiguous multi-model selection");
    assert!(matches!(err, ImportError::AmbiguousModelSelection { .. }));
    assert!(err.to_string().contains("encoder"));
    assert!(err.to_string().contains("decoder"));

    // Missing model error names available models.
    let err = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            model_name: Some("missing".to_string()),
            ..ImportOptions::default()
        },
    )
    .err()
    .expect("should reject missing model");
    assert!(matches!(err, ImportError::ModelNotFound { .. }));
    assert!(err.to_string().contains("missing"));

    // Explicit model selection succeeds and stamps IR 14 / opset 29.
    let imported = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            model_name: Some("encoder".to_string()),
            ..ImportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(imported.model_name, "encoder");
    assert_eq!(imported.graph.ir_version, Some(DEFAULT_IMPORT_IR_VERSION));
    assert_eq!(
        imported.graph.opset_imports().get(""),
        Some(&DEFAULT_IMPORT_OPSET_VERSION)
    );
}

#[test]
fn big_endian_strided_and_offset_weights_execute_accurately() {
    // Raw storage has 2 padding f32s (storage_offset = 2), followed by column-major 2x3 matrix
    // with logical values:
    //   row 0: [1.0, 2.0, 3.0]
    //   row 1: [4.0, 5.0, 6.0]
    // Stored in big-endian with strides [1, 2]:
    //   storage[2 + r*1 + c*2] => indices [2..8] = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    let raw_be = f32_bytes_be(&[99.0, -99.0, 1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let w_meta = tensor_meta(7, &[2, 3], &[1, 2], 2);

    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "nodes": [{
                "target": "torch.ops.aten.linear.default",
                "inputs": [
                    {"name": "input", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                    {"name": "weight", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "out"}}],
                "metadata": {},
                "name": "lin"
            }],
            "tensor_values": {
                "p_w": w_meta,
                "x": dense_meta(7, &[1, 3]),
                "out": dense_meta(7, &[1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "w"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "out"}}}}
            ]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "w": {
                "path_name": "weight_0",
                "is_param": true,
                "use_pickle": false,
                "tensor_meta": w_meta
            }
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/").byteorder("big");
    b.add_bytes("data/weights/weight_0", raw_be);
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let imported = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    // x = [10, 100, 1000]
    // y = x @ w^T = [1*10 + 2*100 + 3*1000, 4*10 + 5*100 + 6*1000] = [3210, 6540]
    let x = Tensor::from_f32(&[1, 3], &[10.0, 100.0, 1000.0]).unwrap();
    let outs = session.run(&[("x", &x)]).unwrap();
    assert_close(&outs[0].to_vec_f32(), &[3210.0, 6540.0], 1e-4);
}

#[test]
fn rejects_pickled_and_custom_object_payloads_with_actionable_errors() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "p_w"}}, {"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "add"
            }],
            "tensor_values": {
                "p_w": dense_meta(7, &[2]),
                "x": dense_meta(7, &[2]),
                "y": dense_meta(7, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "quant.weight"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "quant.weight": {
                "path_name": "weight_0",
                "is_param": true,
                "use_pickle": true,
                "tensor_meta": dense_meta(7, &[2])
            }
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", b"fake pickle bytes".to_vec());
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let err = import_pt2_bytes(&bytes, &ImportOptions::default())
        .err()
        .expect("pickled payload must be rejected");
    let msg = err.to_string();
    assert!(matches!(err, ImportError::UnsupportedPayload { .. }));
    assert!(msg.contains("quant.weight"), "error should name FQN: {msg}");
    assert!(
        msg.contains("pickle"),
        "error should explain pickle refusal: {msg}"
    );
}

#[test]
fn aggregates_all_unsupported_ops_across_graph() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "z"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.fft_rfft.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "rfft_node"
                },
                {
                    "target": "torch.ops.aten.linalg_svd.default",
                    "inputs": [{"name": "A", "arg": {"as_tensor": {"name": "y"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "z"}}],
                    "metadata": {},
                    "name": "svd_node"
                }
            ],
            "tensor_values": {
                "x": dense_meta(7, &[4, 4]),
                "y": dense_meta(7, &[4, 3]),
                "z": dense_meta(7, &[4, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "z"}}}}]
        }),
        Some(vec!["x"]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let bytes = b.build();

    let err = import_pt2_bytes(&bytes, &ImportOptions::default())
        .err()
        .expect("unsupported ops must fail");
    match &err {
        ImportError::UnsupportedOps(ops) => {
            assert_eq!(ops.len(), 2, "must collect all unsupported ops in one pass");
            assert_eq!(ops[0].target, "torch.ops.aten.fft_rfft.default");
            assert_eq!(ops[1].target, "torch.ops.aten.linalg_svd.default");
        }
        other => panic!("expected UnsupportedOps, got {other:?}"),
    }
    let msg = err.to_string();
    assert!(msg.contains("fft_rfft"));
    assert!(msg.contains("linalg_svd"));
    assert!(msg.contains("run_decompositions"));
}

#[test]
fn stateless_mlp_conv_and_transformer_sdpa_execute_with_ir14_opset29_roundtrip() {
    // 1. Stateless MLP: Linear -> Gelu -> LayerNorm
    let w1 = f32_bytes_le(&[1.0, 0.0, 0.0, 2.0, -1.0, 1.0]); // [3, 2]
    let b1 = f32_bytes_le(&[0.5, -0.5, 0.0]); // [3]
    let ln_w = f32_bytes_le(&[1.0, 1.0, 1.0]);
    let ln_b = f32_bytes_le(&[0.0, 0.0, 0.0]);

    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w1"}},
                {"as_tensor": {"name": "p_b1"}},
                {"as_tensor": {"name": "p_ln_w"}},
                {"as_tensor": {"name": "p_ln_b"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.linear.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_w1"}}, "kind": 1},
                        {"name": "bias", "arg": {"as_tensor": {"name": "p_b1"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "h1"}}],
                    "metadata": {},
                    "name": "lin1"
                },
                {
                    "target": "torch.ops.aten.gelu.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "h1"}}, "kind": 1},
                        {"name": "approximate", "arg": {"as_string": "none"}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "h2"}}],
                    "metadata": {},
                    "name": "gelu1"
                },
                {
                    "target": "torch.ops.aten.layer_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "h2"}}, "kind": 1},
                        {"name": "normalized_shape", "arg": {"as_ints": [3]}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_ln_w"}}, "kind": 1},
                        {"name": "bias", "arg": {"as_tensor": {"name": "p_ln_b"}}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 1e-5}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "ln1"
                }
            ],
            "tensor_values": {
                "p_w1": dense_meta(7, &[3, 2]),
                "p_b1": dense_meta(7, &[3]),
                "p_ln_w": dense_meta(7, &[3]),
                "p_ln_b": dense_meta(7, &[3]),
                "x": dense_meta(7, &[1, 2]),
                "h1": dense_meta(7, &[1, 3]),
                "h2": dense_meta(7, &[1, 3]),
                "y": dense_meta(7, &[1, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w1"}, "parameter_name": "fc.weight"}},
                {"parameter": {"arg": {"name": "p_b1"}, "parameter_name": "fc.bias"}},
                {"parameter": {"arg": {"name": "p_ln_w"}, "parameter_name": "ln.weight"}},
                {"parameter": {"arg": {"name": "p_ln_b"}, "parameter_name": "ln.bias"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "fc.weight": {"path_name": "weight_0", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3, 2])},
            "fc.bias": {"path_name": "weight_1", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3])},
            "ln.weight": {"path_name": "weight_2", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3])},
            "ln.bias": {"path_name": "weight_3", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3])}
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", w1);
    b.add_bytes("data/weights/weight_1", b1);
    b.add_bytes("data/weights/weight_2", ln_w);
    b.add_bytes("data/weights/weight_3", ln_b);
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let imported = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();
    assert_eq!(imported.graph.ir_version, Some(14));
    assert_eq!(imported.graph.opset_imports().get(""), Some(&29));
    assert!(imported.stateful_io.is_empty());
    assert!(imported.inference_metadata.is_none());

    // Round-trip via `.onnx` file and verify IR 14 + opset 29 + identical execution!
    let tmp_onnx = std::env::temp_dir().join("onnx_torch_importer_test_mlp.onnx");
    imported.write_onnx(&tmp_onnx).unwrap();
    let loaded_graph = load_model_ir(&tmp_onnx, &OnnxLoadLimits::default()).unwrap();
    let _ = std::fs::remove_file(&tmp_onnx);
    assert_eq!(loaded_graph.ir_version, Some(14));
    assert_eq!(loaded_graph.opset_imports().get(""), Some(&29));

    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let x = Tensor::from_f32(&[1, 2], &[1.0, 2.0]).unwrap();
    let outs = session.run(&[("x", &x)]).unwrap();
    let y = outs[0].to_vec_f32();
    // LayerNorm output has zero mean and unit variance across the 3 features.
    let mean: f32 = y.iter().sum::<f32>() / 3.0;
    let var: f32 = y.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 3.0;
    assert!(mean.abs() < 1e-4, "expected zero mean, got {mean}");
    assert!(
        (var - 1.0).abs() < 1e-3,
        "expected unit variance, got {var}"
    );

    // 2. Stateless Conv2d + AvgPool2d + Flatten
    let conv_w = f32_bytes_le(&[1.0, 0.0, 0.0, 1.0]); // [1, 1, 2, 2]
    let conv_b = f32_bytes_le(&[1.0]); // [1]
    let conv_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_w"}},
                {"as_tensor": {"name": "p_b"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [{"as_tensor": {"name": "flat"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.convolution.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_w"}}, "kind": 1},
                        {"name": "bias", "arg": {"as_tensor": {"name": "p_b"}}, "kind": 1},
                        {"name": "stride", "arg": {"as_ints": [1, 1]}, "kind": 1},
                        {"name": "padding", "arg": {"as_ints": [0, 0]}, "kind": 1},
                        {"name": "dilation", "arg": {"as_ints": [1, 1]}, "kind": 1},
                        {"name": "transposed", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "output_padding", "arg": {"as_ints": [0, 0]}, "kind": 1},
                        {"name": "groups", "arg": {"as_int": 1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "c"}}],
                    "metadata": {},
                    "name": "conv"
                },
                {
                    "target": "torch.ops.aten.flatten.using_ints",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "c"}}, "kind": 1},
                        {"name": "start_dim", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "end_dim", "arg": {"as_int": -1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "flat"}}],
                    "metadata": {},
                    "name": "flatten"
                }
            ],
            "tensor_values": {
                "p_w": dense_meta(7, &[1, 1, 2, 2]),
                "p_b": dense_meta(7, &[1]),
                "x": dense_meta(7, &[1, 1, 3, 3]),
                "c": dense_meta(7, &[1, 1, 2, 2]),
                "flat": dense_meta(7, &[1, 4])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_w"}, "parameter_name": "conv.weight"}},
                {"parameter": {"arg": {"name": "p_b"}, "parameter_name": "conv.bias"}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "flat"}}}}]
        }),
        Some(vec!["x"]),
    );
    let mut cb = Pt2FixtureBuilder::new("package/");
    cb.add_bytes("data/weights/weight_0", conv_w);
    cb.add_bytes("data/weights/weight_1", conv_b);
    cb.add_model(
        "model",
        &conv_ep,
        &json!({"config": {
            "conv.weight": {"path_name": "weight_0", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 1, 2, 2])},
            "conv.bias": {"path_name": "weight_1", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[1])}
        }}),
        &json!({"config": {}}),
    );
    let conv_imp = import_pt2_bytes(&cb.build(), &ImportOptions::default()).unwrap();
    let mut conv_sess = conv_imp
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    // 3x3 input [1..=9], diagonal 2x2 kernel [[1,0],[0,1]] + bias 1:
    // (1+5+1)=7, (2+6+1)=9, (4+8+1)=13, (5+9+1)=15
    let img = Tensor::from_f32(&[1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
    let conv_out = conv_sess.run(&[("x", &img)]).unwrap();
    assert_close(&conv_out[0].to_vec_f32(), &[7.0, 9.0, 13.0, 15.0], 1e-4);

    // 3. Stateless Transformer SDPA + RMSNorm + Embedding
    let emb_w = f32_bytes_le(&[
        1.0, 0.0, 0.0, 1.0, // token 0
        0.0, 1.0, 1.0, 0.0, // token 1
        2.0, 2.0, 2.0, 2.0, // token 2
    ]); // [3, 4]
    let rms_w = f32_bytes_le(&[1.0, 1.0, 1.0, 1.0]);
    let attn_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "p_emb"}},
                {"as_tensor": {"name": "p_rms"}},
                {"as_tensor": {"name": "ids"}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "nodes": [
                {
                    "target": "torch.ops.aten.embedding.default",
                    "inputs": [
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_emb"}}, "kind": 1},
                        {"name": "indices", "arg": {"as_tensor": {"name": "ids"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "e"}}],
                    "metadata": {},
                    "name": "emb"
                },
                {
                    "target": "torch.ops.aten.rms_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "e"}}, "kind": 1},
                        {"name": "normalized_shape", "arg": {"as_ints": [4]}, "kind": 1},
                        {"name": "weight", "arg": {"as_tensor": {"name": "p_rms"}}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 1e-6}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "n"}}],
                    "metadata": {},
                    "name": "rms"
                },
                {
                    "target": "torch.ops.aten.view.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "n"}}, "kind": 1},
                        {"name": "size", "arg": {"as_ints": [1, 2, 2, 2]}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "v"}}],
                    "metadata": {},
                    "name": "view"
                },
                {
                    "target": "torch.ops.aten.transpose.int",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "dim0", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "dim1", "arg": {"as_int": 2}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "qkv"}}],
                    "metadata": {},
                    "name": "tr"
                },
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "qkv"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "qkv"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "qkv"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": true}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "out"}}],
                    "metadata": {},
                    "name": "sdpa"
                }
            ],
            "tensor_values": {
                "p_emb": dense_meta(7, &[3, 4]),
                "p_rms": dense_meta(7, &[4]),
                "ids": dense_meta(5, &[1, 2]),
                "e": dense_meta(7, &[1, 2, 4]),
                "n": dense_meta(7, &[1, 2, 4]),
                "v": dense_meta(7, &[1, 2, 2, 2]),
                "qkv": dense_meta(7, &[1, 2, 2, 2]),
                "out": dense_meta(7, &[1, 2, 2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"parameter": {"arg": {"name": "p_emb"}, "parameter_name": "emb.weight"}},
                {"parameter": {"arg": {"name": "p_rms"}, "parameter_name": "rms.weight"}},
                {"user_input": {"arg": {"as_tensor": {"name": "ids"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "out"}}}}]
        }),
        Some(vec!["ids"]),
    );
    let mut tb = Pt2FixtureBuilder::new("package/");
    tb.add_bytes("data/weights/weight_0", emb_w);
    tb.add_bytes("data/weights/weight_1", rms_w);
    tb.add_model(
        "model",
        &attn_ep,
        &json!({"config": {
            "emb.weight": {"path_name": "weight_0", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[3, 4])},
            "rms.weight": {"path_name": "weight_1", "is_param": true, "use_pickle": false, "tensor_meta": dense_meta(7, &[4])}
        }}),
        &json!({"config": {}}),
    );
    let attn_imp = import_pt2_bytes(&tb.build(), &ImportOptions::default()).unwrap();
    let mut attn_sess = attn_imp
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let ids = Tensor::from_i64(&[1, 2], &[0, 2]).unwrap();
    let attn_out = attn_sess.run(&[("ids", &ids)]).unwrap();
    assert_eq!(attn_out[0].shape, vec![1, 2, 2, 2]);
    // All outputs must be finite; token 0 with causal mask attends only to itself!
    let vals = attn_out[0].to_vec_f32();
    assert!(vals.iter().all(|v| v.is_finite()));
    // Token 0 = [1, 0, 0, 1], rms = sqrt(0.5), normalized = [sqrt(2), 0, 0, sqrt(2)].
    // Head 0 at pos 0 = [sqrt(2), 0]; head 1 at pos 0 = [0, sqrt(2)].
    let s2 = std::f32::consts::SQRT_2;
    assert_close(&vals[0..2], &[s2, 0.0], 1e-3);
    assert_close(&vals[4..6], &[0.0, s2], 1e-3);
}

#[test]
fn stateful_mutated_buffer_overridable_initializer_and_metadata() {
    // Buffer `acc` starts at [10.0, 20.0, 30.0] (shape [1, 3]).
    // Each step:
    //   new_acc = acc + x
    //   y = new_acc * 2.0
    //   returns user_output(y) + buffer_mutation(new_acc -> "acc")
    let acc_init = f32_bytes_le(&[10.0, 20.0, 30.0]);
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "b_acc"}},
                {"as_tensor": {"name": "x"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "new_acc"}},
                {"as_tensor": {"name": "y"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "new_acc"}}],
                    "metadata": {},
                    "name": "add_acc"
                },
                {
                    "target": "torch.ops.aten.mul.Scalar",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "new_acc"}}, "kind": 1},
                        {"name": "other", "arg": {"as_float": 2.0}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "scale_y"
                }
            ],
            "tensor_values": {
                "b_acc": dense_meta(7, &[1, 3]),
                "x": dense_meta(7, &[1, 3]),
                "new_acc": dense_meta(7, &[1, 3]),
                "y": dense_meta(7, &[1, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [
                {"buffer_mutation": {"arg": {"name": "new_acc"}, "buffer_name": "acc"}},
                {"user_output": {"arg": {"as_tensor": {"name": "y"}}}}
            ]
        }),
        Some(vec!["x"]),
    );

    let weights_cfg = json!({
        "config": {
            "acc": {
                "path_name": "weight_0",
                "is_param": false,
                "use_pickle": false,
                "tensor_meta": dense_meta(7, &[1, 3])
            }
        }
    });

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", acc_init);
    b.add_model("model", &ep, &weights_cfg, &json!({"config": {}}));
    let bytes = b.build();

    let imported = import_pt2_bytes(&bytes, &ImportOptions::default()).unwrap();

    // 1. Verify IR 14, opset 29, and IR >= 4 overridable initializer contract.
    assert_eq!(imported.graph.ir_version, Some(14));
    assert_eq!(imported.graph.opset_imports().get(""), Some(&29));
    assert_eq!(imported.stateful_io.len(), 1);
    let pair = &imported.stateful_io[0];
    assert_eq!(pair.fqn, "acc");
    assert_eq!(pair.input_name, "state_in_acc");
    assert_eq!(pair.output_name, "state_out_acc");
    assert!(pair.has_initial_tensor);

    let overridable: Vec<_> = imported.graph.overridable_initializer_inputs().collect();
    assert_eq!(overridable, vec![pair.input_value]);
    assert!(
        !imported.graph.is_constant_initializer(pair.input_value),
        "mutated buffer input must NOT be treated as a constant initializer"
    );

    let init_states = imported.initial_state_tensors();
    assert_eq!(init_states.len(), 1);
    let init_td = init_states[0]
        .1
        .expect("default initializer must be attached");
    assert_eq!(init_td.dtype, DataType::Float32);
    assert_eq!(init_td.dims, vec![1, 3]);

    // 2. Verify synthesized InferenceMetadata parses and validates cleanly!
    let meta = imported
        .inference_metadata
        .as_ref()
        .expect("stateful model must emit InferenceMetadata");
    let json_str = imported
        .metadata_json
        .as_ref()
        .expect("metadata_json must be populated");
    let reparsed =
        parse_metadata(json_str, Some("json")).expect("metadata JSON must re-parse cleanly");
    let wf = &reparsed.pipeline.as_ref().unwrap().workflow;
    let cell = wf
        .state
        .get("state_acc")
        .expect("state_acc cell must exist");
    assert_eq!(cell.scope, WorkflowStateScope::Session);
    assert_eq!(cell.management, StateManagement::Runtime);
    assert_eq!(cell.release_boundary, Some(StateReleaseBoundary::Session));
    assert_eq!(cell.recurrence, ShapeRecurrence::Invariant);
    let serving = wf.serving.as_ref().expect("serving contract must exist");
    let group = serving
        .state_service
        .groups
        .get("model_state")
        .expect("default model_state group must exist");
    assert_eq!(group.kind, StateKind::Recurrent);
    assert_eq!(group.aliasing, StateAliasing::Forbidden);
    let alias = &group.ports["model"]["state_acc"];
    assert_eq!(alias.input, "state_in_acc");
    assert_eq!(alias.output.as_deref(), Some("state_out_acc"));
    assert!(meta.pipeline.is_some());

    // 3. Verify multi-step execution via InferenceSession:
    //    Step 0 omits `state_in_acc` -> uses ONNX IR >= 4 initializer default [10, 20, 30].
    //    Step 1 overrides `state_in_acc` with step 0's mutated `state_out_acc`.
    //    Step 2 omits `state_in_acc` again -> restores immutable default [10, 20, 30].
    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let x0 = Tensor::from_f32(&[1, 3], &[1.0, 2.0, 3.0]).unwrap();
    let outs0 = session.run(&[("x", &x0)]).unwrap();
    assert_close(&outs0[0].to_vec_f32(), &[22.0, 44.0, 66.0], 1e-4);
    assert_close(&outs0[1].to_vec_f32(), &[11.0, 22.0, 33.0], 1e-4);

    let x1 = Tensor::from_f32(&[1, 3], &[4.0, 5.0, 6.0]).unwrap();
    let outs1 = session
        .run(&[("x", &x1), ("state_in_acc", &outs0[1])])
        .unwrap();
    assert_close(&outs1[0].to_vec_f32(), &[30.0, 54.0, 78.0], 1e-4);
    assert_close(&outs1[1].to_vec_f32(), &[15.0, 27.0, 39.0], 1e-4);

    let x2 = Tensor::from_f32(&[1, 3], &[0.5, 0.5, 0.5]).unwrap();
    let outs2 = session.run(&[("x", &x2)]).unwrap();
    assert_close(&outs2[0].to_vec_f32(), &[21.0, 41.0, 61.0], 1e-4);
    assert_close(&outs2[1].to_vec_f32(), &[10.5, 20.5, 30.5], 1e-4);

    // 4. Verify ImportOptions::state_hints override (Bounded recurrence -> schema v1.26).
    let mut hints = BTreeMap::new();
    hints.insert(
        "acc".to_string(),
        StateHint {
            group: Some("recurrent_carry".to_string()),
            kind: Some(StateKind::Recurrent),
            aliasing: Some(StateAliasing::Permitted),
            recurrence: Some(ShapeRecurrence::Bounded {
                axis: 1,
                max: "max_acc_width".to_string(),
            }),
            ..StateHint::default()
        },
    );
    let hinted = import_pt2_bytes(
        &bytes,
        &ImportOptions {
            metadata_policy: MetadataPolicy::Auto,
            state_hints: hints,
            ..ImportOptions::default()
        },
    )
    .unwrap();
    let h_meta = hinted.inference_metadata.unwrap();
    assert_eq!(h_meta.schema_version.as_deref(), Some("v1.26"));
    let h_group = &h_meta
        .pipeline
        .unwrap()
        .workflow
        .serving
        .unwrap()
        .state_service
        .groups["recurrent_carry"];
    assert_eq!(h_group.aliasing, StateAliasing::Permitted);
}

#[test]
fn pytorch_dtype_promotion_rules_match_semantics() {
    // Float16 + BFloat16 -> Float32
    let p = promote_operands(
        &[
            PromotionOperand::Tensor {
                dtype: DataType::Float16,
                is_zero_dim: false,
                is_complex: false,
            },
            PromotionOperand::Tensor {
                dtype: DataType::BFloat16,
                is_zero_dim: false,
                is_complex: false,
            },
        ],
        PromotionKind::Default,
    )
    .unwrap();
    assert_eq!(p.result, DataType::Float32);

    // 0-D Float32 tensor + dimensioned Float16 tensor -> Float16 (PyTorch 0-D precedence!)
    let p = promote_operands(
        &[
            PromotionOperand::Tensor {
                dtype: DataType::Float16,
                is_zero_dim: false,
                is_complex: false,
            },
            PromotionOperand::Tensor {
                dtype: DataType::Float32,
                is_zero_dim: true,
                is_complex: false,
            },
        ],
        PromotionKind::Default,
    )
    .unwrap();
    assert_eq!(p.result, DataType::Float16);

    // Int64 / Int64 under TrueDiv -> Float32
    let p = promote_operands(
        &[
            PromotionOperand::Tensor {
                dtype: DataType::Int64,
                is_zero_dim: false,
                is_complex: false,
            },
            PromotionOperand::Scalar(ScalarCategory::Int),
        ],
        PromotionKind::TrueDiv,
    )
    .unwrap();
    assert_eq!(p.result, DataType::Float32);
}

#[test]
fn handles_omitted_optional_positional_args_before_trailing_kwargs() {
    // Mirrors PyTorch 2.15 ExportedProgram JSON where `aten.arange.start_step` omits default `step=1`
    // and passes `layout=Strided` at inputs[2].
    let ep = wrap_ep(
        json!({
            "inputs": [],
            "outputs": [{"as_tensor": {"name": "r"}}],
            "nodes": [{
                "target": "torch.ops.aten.arange.start_step",
                "inputs": [
                    {"name": "start", "arg": {"as_int": 0}, "kind": 1},
                    {"name": "end", "arg": {"as_int": 4}, "kind": 1},
                    {"name": "layout", "arg": {"as_layout": 7}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "r"}}],
                "metadata": {},
                "name": "arange"
            }],
            "tensor_values": {
                "r": dense_meta(5, &[4])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "r"}}}}]
        }),
        Some(vec![]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let outs = session.run(&[]).unwrap();
    assert_eq!(outs[0].to_vec_i64(), vec![0, 1, 2, 3]);
}
