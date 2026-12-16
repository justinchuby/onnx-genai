//! Pure-Rust end-to-end integration tests for `onnx-torch-importer`.
//!
//! All `.pt2` fixtures are synthesized in-memory using `zip::ZipWriter` so `cargo test`
//! requires zero Python or PyTorch runtime dependencies.

use std::collections::BTreeMap;
use std::io::{Cursor, Write};

use onnx_genai_metadata::{
    LiteralValue, ScalarValue, ShapeRecurrence, StateAliasing, StateKind, StateManagement,
    StateReleaseBoundary, WorkflowStateScope, parse_metadata,
};
use onnx_runtime_ir::DataType;
#[cfg(feature = "session")]
use onnx_runtime_loader::{OnnxLoadLimits, load_model_ir};
#[cfg(feature = "session")]
use onnx_runtime_session::{DevicePreference, Tensor};
use onnx_torch_importer::promotion::{
    PromotionKind, PromotionOperand, ScalarCategory, promote_operands,
};
use onnx_torch_importer::{
    DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION, ImportError, ImportOptions,
    MetadataPolicy, StateHint, UserOutputSlot, import_pt2_bytes, list_pt2_models_bytes,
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

    #[cfg(feature = "session")]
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

    fn build(self) -> Vec<u8> {
        self.build_with_compression(zip::CompressionMethod::Deflated)
    }

    fn build_stored(self) -> Vec<u8> {
        self.build_with_compression(zip::CompressionMethod::Stored)
    }

    fn build_with_compression(mut self, method: zip::CompressionMethod) -> Vec<u8> {
        self.add_bytes("archive_format", b"pt2".to_vec());
        self.add_bytes("archive_version", self.archive_version.clone().into_bytes());
        self.add_bytes(".data/version", b"6".to_vec());
        self.add_bytes("byteorder", self.byteorder.clone().into_bytes());

        let mut buf = Cursor::new(Vec::new());
        {
            let mut zw = ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default().compression_method(method);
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

#[cfg(feature = "session")]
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

#[cfg(feature = "session")]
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

#[cfg(feature = "session")]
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
                    "target": "torch.ops.custom_ext.frobnicate.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "metadata": {},
                    "name": "frob_node"
                },
                {
                    "target": "torch.ops.custom_ext.quuxify.default",
                    "inputs": [{"name": "A", "arg": {"as_tensor": {"name": "y"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "z"}}],
                    "metadata": {},
                    "name": "quux_node"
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
            assert_eq!(ops[0].target, "torch.ops.custom_ext.frobnicate.default");
            assert_eq!(ops[1].target, "torch.ops.custom_ext.quuxify.default");
        }
        other => panic!("expected UnsupportedOps, got {other:?}"),
    }
    let msg = err.to_string();
    assert!(msg.contains("frobnicate"));
    assert!(msg.contains("quuxify"));
    assert!(msg.contains("run_decompositions"));
}

#[cfg(feature = "session")]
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
    // Nonzero state initializer default must be preserved losslessly (never overwritten with 0.0).
    let init_wf_input = wf.inputs.get("init_acc").expect("init_acc workflow input");
    assert_eq!(
        init_wf_input.default,
        Some(LiteralValue::Elements(vec![
            ScalarValue::Float(10.0),
            ScalarValue::Float(20.0),
            ScalarValue::Float(30.0),
        ]))
    );
    assert!(meta.pipeline.is_some());

    // 3. Verify multi-step execution via InferenceSession (when `session` feature is enabled):
    //    Step 0 omits `state_in_acc` -> uses ONNX IR >= 4 initializer default [10, 20, 30].
    //    Step 1 overrides `state_in_acc` with step 0's mutated `state_out_acc`.
    //    Step 2 omits `state_in_acc` again -> restores immutable default [10, 20, 30].
    #[cfg(feature = "session")]
    {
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
    }

    // 4. Verify ImportOptions::state_hints override (Bounded recurrence -> unified schema v1).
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
    assert_eq!(h_meta.schema_version.as_deref(), Some("v1"));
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

#[cfg(feature = "session")]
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

#[test]
fn rejects_non_functionalized_inplace_mutating_ops() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "b_acc"}}, {"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "add_"}}],
            "nodes": [{
                "target": "torch.ops.aten.add_.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "add_"}}],
                "metadata": {},
                "name": "add_"
            }],
            "tensor_values": {
                "b_acc": dense_meta(7, &[1, 3]),
                "x": dense_meta(7, &[1, 3]),
                "add_": dense_meta(7, &[1, 3])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"buffer": {"arg": {"name": "b_acc"}, "buffer_name": "acc", "persistent": true}},
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "add_"}}}}]
        }),
        Some(vec!["x"]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_bytes("data/weights/weight_0", f32_bytes_le(&[1.0, 2.0, 3.0]));
    b.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 3])}}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b.build(), &ImportOptions::default())
        .err()
        .expect("non-functionalized in-place add_ must be rejected");
    let msg = err.to_string();
    assert!(matches!(err, ImportError::InvalidSignature { .. }));
    assert!(msg.contains("add_.Tensor"), "{msg}");
    assert!(msg.contains("run_decompositions({})"), "{msg}");
}

#[test]
fn rejects_corrupted_weight_crc32_and_non_finite_metadata_state() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "b_acc"}}, {"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "new_acc"}}, {"as_tensor": {"name": "new_acc"}}],
            "nodes": [{
                "target": "torch.ops.aten.add.Tensor",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "b_acc"}}, "kind": 1},
                    {"name": "other", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "new_acc"}}],
                "metadata": {},
                "name": "add"
            }],
            "tensor_values": {
                "b_acc": dense_meta(7, &[1, 2]),
                "x": dense_meta(7, &[1, 2]),
                "new_acc": dense_meta(7, &[1, 2])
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
                {"user_output": {"arg": {"as_tensor": {"name": "new_acc"}}}}
            ]
        }),
        Some(vec!["x"]),
    );

    // 1. Corrupt stored weight bytes inside the ZIP archive -> CRC32 failure!
    let mut b = Pt2FixtureBuilder::new("package/");
    let sentinel = f32_bytes_le(&[123.5, 456.25]);
    b.add_bytes("data/weights/weight_0", sentinel.clone());
    b.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 2])}}}),
        &json!({"config": {}}),
    );
    let mut archive_bytes = b.build_stored();
    // Flip a byte inside the stored weight payload (first occurrence of sentinel bytes).
    let pos = archive_bytes
        .windows(sentinel.len())
        .position(|w| w == sentinel.as_slice())
        .expect("stored weight bytes must be present");
    archive_bytes[pos] ^= 0xFF;
    let err = import_pt2_bytes(&archive_bytes, &ImportOptions::default())
        .err()
        .expect("corrupted weight bytes must fail CRC32 validation");
    assert!(matches!(err, ImportError::InvalidArchive { .. }));
    assert!(err.to_string().contains("CRC32"), "{err}");

    // 2. Non-finite (NaN) state initializer cannot be losslessly represented in JSON metadata.
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_bytes("data/weights/weight_0", f32_bytes_le(&[f32::NAN, 1.0]));
    b2.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 2])}}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b2.build(), &ImportOptions::default())
        .err()
        .expect("non-finite state must fail metadata synthesis");
    assert!(matches!(err, ImportError::MetadataSynthesis(_)));
    assert!(err.to_string().contains("non-finite"), "{err}");

    // 3. Uniform nonzero state collapses cleanly to LiteralValue::Scalar(5.0).
    let mut b3 = Pt2FixtureBuilder::new("package/");
    b3.add_bytes("data/weights/weight_0", f32_bytes_le(&[5.0, 5.0]));
    b3.add_model(
        "model",
        &ep,
        &json!({"config": {"acc": {"path_name": "weight_0", "is_param": false, "use_pickle": false, "tensor_meta": dense_meta(7, &[1, 2])}}}),
        &json!({"config": {}}),
    );
    let imp3 = import_pt2_bytes(&b3.build(), &ImportOptions::default()).unwrap();
    let wf3 = &imp3.inference_metadata.unwrap().pipeline.unwrap().workflow;
    assert_eq!(
        wf3.inputs["init_acc"].default,
        Some(LiteralValue::Scalar(ScalarValue::Float(5.0)))
    );
}

#[test]
fn handles_non_tensor_user_outputs_and_rejects_unsupported_variants() {
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_tensor": {"name": "x"}}, {"as_none": true}, {"as_int": 42}],
            "nodes": [],
            "tensor_values": { "x": dense_meta(7, &[2]) },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "x"}}}},
                {"user_output": {"arg": {"as_none": true}}},
                {"user_output": {"arg": {"as_int": 42}}}
            ]
        }),
        Some(vec!["x"]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    assert_eq!(
        imported.signature.user_output_mapping,
        vec![
            UserOutputSlot::Port(0),
            UserOutputSlot::None,
            UserOutputSlot::Port(1)
        ]
    );
    assert_eq!(imported.signature.user_outputs.len(), 2);
    assert_eq!(imported.signature.user_outputs[1].dtype, DataType::Int64);

    // Unsupported UserOutput variant (e.g. AsString) fails with output index.
    let bad_ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}],
            "outputs": [{"as_string": "unsupported"}],
            "nodes": [],
            "tensor_values": { "x": dense_meta(7, &[2]) },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [{"user_input": {"arg": {"as_tensor": {"name": "x"}}}}],
            "output_specs": [{"user_output": {"arg": {"as_string": "unsupported"}}}]
        }),
        Some(vec!["x"]),
    );
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_model(
        "model",
        &bad_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b2.build(), &ImportOptions::default())
        .err()
        .expect("unsupported user output variant must error");
    assert!(matches!(err, ImportError::InvalidSignature { .. }));
    assert!(err.to_string().contains("#0"), "{err}");
}

#[cfg(feature = "session")]
#[test]
fn emits_and_executes_native_opset29_ops_and_4d_gqa_attention() {
    // 1. Native Log1p, Expm1, Swish (from silu), CumProd (plus rank-0 cumprod/cumsum bypass).
    let ep = wrap_ep(
        json!({
            "inputs": [{"as_tensor": {"name": "x"}}, {"as_tensor": {"name": "s"}}],
            "outputs": [
                {"as_tensor": {"name": "y_log1p"}},
                {"as_tensor": {"name": "y_expm1"}},
                {"as_tensor": {"name": "y_silu"}},
                {"as_tensor": {"name": "y_cumprod"}},
                {"as_tensor": {"name": "y_r0_cp"}},
                {"as_tensor": {"name": "y_r0_cs"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.log1p.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y_log1p"}}],
                    "metadata": {},
                    "name": "log1p"
                },
                {
                    "target": "torch.ops.aten.expm1.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y_expm1"}}],
                    "metadata": {},
                    "name": "expm1"
                },
                {
                    "target": "torch.ops.aten.silu.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "y_silu"}}],
                    "metadata": {},
                    "name": "silu"
                },
                {
                    "target": "torch.ops.aten.cumprod.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "x"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_cumprod"}}],
                    "metadata": {},
                    "name": "cumprod"
                },
                {
                    "target": "torch.ops.aten.cumprod.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "s"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_r0_cp"}}],
                    "metadata": {},
                    "name": "r0_cp"
                },
                {
                    "target": "torch.ops.aten.cumsum.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "s"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": -1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_r0_cs"}}],
                    "metadata": {},
                    "name": "r0_cs"
                }
            ],
            "tensor_values": {
                "x": dense_meta(7, &[3]),
                "s": dense_meta(7, &[]),
                "y_log1p": dense_meta(7, &[3]),
                "y_expm1": dense_meta(7, &[3]),
                "y_silu": dense_meta(7, &[3]),
                "y_cumprod": dense_meta(7, &[3]),
                "y_r0_cp": dense_meta(7, &[]),
                "y_r0_cs": dense_meta(7, &[])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "x"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "s"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y_log1p"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_expm1"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_silu"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_cumprod"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_r0_cp"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_r0_cs"}}}}
            ]
        }),
        Some(vec!["x", "s"]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let ops: Vec<&str> = imported
        .graph
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert!(ops.contains(&"Log1p"), "expected native Log1p in {ops:?}");
    assert!(ops.contains(&"Expm1"), "expected native Expm1 in {ops:?}");
    assert!(ops.contains(&"Swish"), "expected native Swish in {ops:?}");
    assert!(
        ops.contains(&"CumProd"),
        "expected native CumProd in {ops:?}"
    );

    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let x = Tensor::from_f32(&[3], &[1e-5, 2.0, 3.0]).unwrap();
    let s = Tensor::from_f32(&[], &[7.5]).unwrap();
    let outs = session.run(&[("x", &x), ("s", &s)]).unwrap();
    assert_close(
        &outs[0].to_vec_f32(),
        &[1e-5_f32.ln_1p(), 2.0_f32.ln_1p(), 3.0_f32.ln_1p()],
        1e-6,
    );
    assert_close(
        &outs[1].to_vec_f32(),
        &[1e-5_f32.exp_m1(), 2.0_f32.exp_m1(), 3.0_f32.exp_m1()],
        1e-5,
    );
    let silu_ref = |v: f32| v / (1.0 + (-v).exp());
    assert_close(
        &outs[2].to_vec_f32(),
        &[silu_ref(1e-5), silu_ref(2.0), silu_ref(3.0)],
        1e-5,
    );
    assert_close(&outs[3].to_vec_f32(), &[1e-5, 2e-5, 6e-5], 1e-6);
    assert_close(&outs[4].to_vec_f32(), &[7.5], 1e-6);
    assert_close(&outs[5].to_vec_f32(), &[7.5], 1e-6);

    // 2. 4-D zero-dropout GQA emits native ONNX `Attention` directly (no Expand/Reshape KV repeat!).
    let gqa_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "out"}}],
            "nodes": [{
                "target": "torch.ops.aten.scaled_dot_product_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": true}, "kind": 1},
                    {"name": "enable_gqa", "arg": {"as_bool": true}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "out"}}],
                "metadata": {},
                "name": "gqa"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 4, 2, 2]),
                "k": dense_meta(7, &[1, 2, 2, 2]),
                "v": dense_meta(7, &[1, 2, 2, 2]),
                "out": dense_meta(7, &[1, 4, 2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "out"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut gb = Pt2FixtureBuilder::new("package/");
    gb.add_model(
        "model",
        &gqa_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let gqa_imp = import_pt2_bytes(&gb.build(), &ImportOptions::default()).unwrap();
    let gqa_ops: Vec<&str> = gqa_imp
        .graph
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(
        gqa_ops,
        vec!["Attention"],
        "4-D GQA must emit single native Attention node"
    );
    let mut gqa_sess = gqa_imp
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let q = Tensor::from_f32(&[1, 4, 2, 2], &[1.0; 16]).unwrap();
    let k = Tensor::from_f32(&[1, 2, 2, 2], &[1.0; 8]).unwrap();
    let v = Tensor::from_f32(&[1, 2, 2, 2], &[2.0; 8]).unwrap();
    let gqa_out = gqa_sess.run(&[("q", &q), ("k", &k), ("v", &v)]).unwrap();
    assert_close(&gqa_out[0].to_vec_f32(), &[2.0; 16], 1e-4);
}

#[cfg(feature = "session")]
#[test]
fn exact_int64_floor_div_float_rem_complex_mul_and_bool_ops() {
    let big_i64: i64 = (1i64 << 53) + 1;
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "a_i64"}},
                {"as_tensor": {"name": "f_a"}},
                {"as_tensor": {"name": "f_b"}},
                {"as_tensor": {"name": "c_a"}},
                {"as_tensor": {"name": "c_b"}},
                {"as_tensor": {"name": "b_a"}},
                {"as_tensor": {"name": "b_b"}},
                {"as_tensor": {"name": "f_truth"}},
                {"as_tensor": {"name": "empty_f"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "big_sum"}},
                {"as_tensor": {"name": "signed_fdiv"}},
                {"as_tensor": {"name": "float_fdiv"}},
                {"as_tensor": {"name": "float_rem"}},
                {"as_tensor": {"name": "c_prod"}},
                {"as_tensor": {"name": "b_add"}},
                {"as_tensor": {"name": "b_mul"}},
                {"as_tensor": {"name": "truth_all"}},
                {"as_tensor": {"name": "empty_all"}},
                {"as_tensor": {"name": "empty_any"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.add.Scalar",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "a_i64"}}, "kind": 1},
                        {"name": "other", "arg": {"as_int": big_i64}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "big_sum"}}],
                    "metadata": {},
                    "name": "big_sum"
                },
                {
                    "target": "torch.ops.aten.floor_divide.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "a_i64"}}, "kind": 1},
                        {"name": "other", "arg": {"as_int": 2}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "signed_fdiv"}}],
                    "metadata": {},
                    "name": "signed_fdiv"
                },
                {
                    "target": "torch.ops.aten.floor_divide.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "f_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "f_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "float_fdiv"}}],
                    "metadata": {},
                    "name": "float_fdiv"
                },
                {
                    "target": "torch.ops.aten.remainder.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "f_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "f_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "float_rem"}}],
                    "metadata": {},
                    "name": "float_rem"
                },
                {
                    "target": "torch.ops.aten.mul.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "c_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "c_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "c_prod"}}],
                    "metadata": {},
                    "name": "c_prod"
                },
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "b_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "b_add"}}],
                    "metadata": {},
                    "name": "b_add"
                },
                {
                    "target": "torch.ops.aten.mul.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_a"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "b_b"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "b_mul"}}],
                    "metadata": {},
                    "name": "b_mul"
                },
                {
                    "target": "torch.ops.aten.all.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "f_truth"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "truth_all"}}],
                    "metadata": {},
                    "name": "truth_all"
                },
                {
                    "target": "torch.ops.aten.all.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "empty_f"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "empty_all"}}],
                    "metadata": {},
                    "name": "empty_all"
                },
                {
                    "target": "torch.ops.aten.any.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "empty_f"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "empty_any"}}],
                    "metadata": {},
                    "name": "empty_any"
                }
            ],
            "tensor_values": {
                "a_i64": dense_meta(5, &[2]),
                "f_a": dense_meta(7, &[2]),
                "f_b": dense_meta(7, &[2]),
                "c_a": dense_meta(10, &[1]),
                "c_b": dense_meta(10, &[1]),
                "b_a": dense_meta(12, &[2]),
                "b_b": dense_meta(12, &[2]),
                "f_truth": dense_meta(7, &[2]),
                "empty_f": dense_meta(7, &[0]),
                "big_sum": dense_meta(5, &[2]),
                "signed_fdiv": dense_meta(5, &[2]),
                "float_fdiv": dense_meta(7, &[2]),
                "float_rem": dense_meta(7, &[2]),
                "c_prod": dense_meta(10, &[1]),
                "b_add": dense_meta(12, &[2]),
                "b_mul": dense_meta(12, &[2]),
                "truth_all": dense_meta(12, &[]),
                "empty_all": dense_meta(12, &[]),
                "empty_any": dense_meta(12, &[])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "a_i64"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_a"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_b"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_a"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_b"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_a"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_b"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_truth"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "empty_f"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "big_sum"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "signed_fdiv"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "float_fdiv"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "float_rem"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "c_prod"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "b_add"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "b_mul"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "truth_all"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "empty_all"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "empty_any"}}}}
            ]
        }),
        Some(vec![
            "a_i64", "f_a", "f_b", "c_a", "c_b", "b_a", "b_b", "f_truth", "empty_f",
        ]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let a_i64 = Tensor::from_i64(&[2], &[-7, 0]).unwrap();
    let f_a = Tensor::from_f32(&[2], &[-3.5, 5.5]).unwrap();
    let f_b = Tensor::from_f32(&[2], &[2.0, -2.0]).unwrap();
    // (1 + 2i) * (3 + 4i) = (3 - 8) + (4 + 6)i = -5 + 10i
    let c_a = Tensor::from_f32(&[1, 2], &[1.0, 2.0]).unwrap();
    let c_b = Tensor::from_f32(&[1, 2], &[3.0, 4.0]).unwrap();
    let b_a = Tensor::from_raw(DataType::Bool, vec![2], &[1, 0]).unwrap();
    let b_b = Tensor::from_raw(DataType::Bool, vec![2], &[1, 1]).unwrap();
    let f_truth = Tensor::from_f32(&[2], &[0.5, -0.25]).unwrap();
    let empty_f = Tensor::from_f32(&[0], &[]).unwrap();

    let outs = session
        .run(&[
            ("a_i64", &a_i64),
            ("f_a", &f_a),
            ("f_b", &f_b),
            ("c_a", &c_a),
            ("c_b", &c_b),
            ("b_a", &b_a),
            ("b_b", &b_b),
            ("f_truth", &f_truth),
            ("empty_f", &empty_f),
        ])
        .unwrap();

    assert_eq!(outs[0].to_vec_i64(), vec![big_i64 - 7, big_i64]);
    assert_eq!(outs[1].to_vec_i64(), vec![-4, 0]);
    assert_close(&outs[2].to_vec_f32(), &[-2.0, -3.0], 1e-5);
    assert_close(&outs[3].to_vec_f32(), &[0.5, -0.5], 1e-5);
    assert_close(&outs[4].to_vec_f32(), &[-5.0, 10.0], 1e-5);
    assert_eq!(outs[5].as_bytes(), &[1, 1]);
    assert_eq!(outs[6].as_bytes(), &[1, 0]);
    assert_eq!(outs[7].as_bytes(), &[1]); // all([0.5, -0.25]) == True
    assert_eq!(outs[8].as_bytes(), &[1]); // all([]) == True
    assert_eq!(outs[9].as_bytes(), &[0]); // any([]) == False
}

#[cfg(feature = "session")]
#[test]
fn views_negative_indices_scatter_reduce_index_put_and_uint8_mask() {
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "empty3d"}},
                {"as_tensor": {"name": "vec4"}},
                {"as_tensor": {"name": "sc_dst"}},
                {"as_tensor": {"name": "sc_idx"}},
                {"as_tensor": {"name": "sc_big_src"}},
                {"as_tensor": {"name": "ip_dst"}},
                {"as_tensor": {"name": "ip_idx"}},
                {"as_tensor": {"name": "ip_vals"}},
                {"as_tensor": {"name": "u8_mask"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "flat_empty"}},
                {"as_tensor": {"name": "narrow_neg"}},
                {"as_tensor": {"name": "sel_scat_neg"}},
                {"as_tensor": {"name": "roll_neg"}},
                {"as_tensor": {"name": "sc_mean_inc"}},
                {"as_tensor": {"name": "sc_sum_exc"}},
                {"as_tensor": {"name": "ip_out"}},
                {"as_tensor": {"name": "mask_out"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.flatten.using_ints",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "empty3d"}}, "kind": 1},
                        {"name": "start_dim", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "end_dim", "arg": {"as_int": 2}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "flat_empty"}}],
                    "metadata": {},
                    "name": "flat_empty"
                },
                {
                    "target": "torch.ops.aten.narrow.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": -1}, "kind": 1},
                        {"name": "start", "arg": {"as_int": -1}, "kind": 1},
                        {"name": "length", "arg": {"as_int": 1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "narrow_neg"}}],
                    "metadata": {},
                    "name": "narrow_neg"
                },
                {
                    "target": "torch.ops.aten.scalar_tensor.default",
                    "inputs": [
                        {"name": "s", "arg": {"as_float": 99.0}, "kind": 1},
                        {"name": "dtype", "arg": {"as_scalar_type": 7}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "ninety_nine"}}],
                    "metadata": {},
                    "name": "c99"
                },
                {
                    "target": "torch.ops.aten.select_scatter.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "ninety_nine"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": -1}, "kind": 1},
                        {"name": "index", "arg": {"as_int": -1}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "sel_scat_neg"}}],
                    "metadata": {},
                    "name": "sel_scat_neg"
                },
                {
                    "target": "torch.ops.aten.roll.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "shifts", "arg": {"as_ints": [1]}, "kind": 1},
                        {"name": "dims", "arg": {"as_ints": [-1]}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "roll_neg"}}],
                    "metadata": {},
                    "name": "roll_neg"
                },
                {
                    "target": "torch.ops.aten.scatter_reduce.two",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "sc_dst"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "index", "arg": {"as_tensor": {"name": "sc_idx"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "sc_big_src"}}, "kind": 1},
                        {"name": "reduce", "arg": {"as_string": "mean"}, "kind": 1},
                        {"name": "include_self", "arg": {"as_bool": true}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "sc_mean_inc"}}],
                    "metadata": {},
                    "name": "sc_mean_inc"
                },
                {
                    "target": "torch.ops.aten.scatter_reduce.two",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "sc_dst"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "index", "arg": {"as_tensor": {"name": "sc_idx"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "sc_big_src"}}, "kind": 1},
                        {"name": "reduce", "arg": {"as_string": "sum"}, "kind": 1},
                        {"name": "include_self", "arg": {"as_bool": false}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "sc_sum_exc"}}],
                    "metadata": {},
                    "name": "sc_sum_exc"
                },
                {
                    "target": "torch.ops.aten.index_put.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "ip_dst"}}, "kind": 1},
                        {"name": "indices", "arg": {"as_optional_tensors": [
                            {"as_none": true},
                            {"as_tensor": {"name": "ip_idx"}}
                        ]}, "kind": 1},
                        {"name": "values", "arg": {"as_tensor": {"name": "ip_vals"}}, "kind": 1},
                        {"name": "accumulate", "arg": {"as_bool": false}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "ip_out"}}],
                    "metadata": {},
                    "name": "ip_out"
                },
                {
                    "target": "torch.ops.aten.index.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "vec4"}}, "kind": 1},
                        {"name": "indices", "arg": {"as_optional_tensors": [
                            {"as_tensor": {"name": "u8_mask"}}
                        ]}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "mask_out"}}],
                    "metadata": {},
                    "name": "mask_out"
                }
            ],
            "tensor_values": {
                "empty3d": dense_meta(7, &[0, 2, 3]),
                "vec4": dense_meta(7, &[4]),
                "sc_dst": dense_meta(7, &[3]),
                "sc_idx": dense_meta(5, &[2]),
                "sc_big_src": dense_meta(7, &[4]),
                "ip_dst": dense_meta(7, &[2, 3]),
                "ip_idx": dense_meta(5, &[2]),
                "ip_vals": dense_meta(7, &[2, 2]),
                "u8_mask": dense_meta(1, &[4]),
                "ninety_nine": dense_meta(7, &[]),
                "flat_empty": dense_meta(7, &[0, 6]),
                "narrow_neg": dense_meta(7, &[1]),
                "sel_scat_neg": dense_meta(7, &[4]),
                "roll_neg": dense_meta(7, &[4]),
                "sc_mean_inc": dense_meta(7, &[3]),
                "sc_sum_exc": dense_meta(7, &[3]),
                "ip_out": dense_meta(7, &[2, 3]),
                "mask_out": dense_meta(7, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "empty3d"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "vec4"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "sc_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "sc_idx"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "sc_big_src"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "ip_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "ip_idx"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "ip_vals"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "u8_mask"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "flat_empty"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "narrow_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "sel_scat_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "roll_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "sc_mean_inc"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "sc_sum_exc"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "ip_out"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "mask_out"}}}}
            ]
        }),
        Some(vec![
            "empty3d",
            "vec4",
            "sc_dst",
            "sc_idx",
            "sc_big_src",
            "ip_dst",
            "ip_idx",
            "ip_vals",
            "u8_mask",
        ]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let empty3d = Tensor::from_f32(&[0, 2, 3], &[]).unwrap();
    let vec4 = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let sc_dst = Tensor::from_f32(&[3], &[10.0, 20.0, 30.0]).unwrap();
    let sc_idx = Tensor::from_i64(&[2], &[0, 0]).unwrap();
    // Oversized src [4] -> first 2 elements [2.0, 6.0] scatter into index 0.
    let sc_big_src = Tensor::from_f32(&[4], &[2.0, 6.0, 999.0, 999.0]).unwrap();
    let ip_dst = Tensor::from_f32(&[2, 3], &[0.0; 6]).unwrap();
    let ip_idx = Tensor::from_i64(&[2], &[0, 2]).unwrap();
    // Row 0 -> cols (0, 2) = [1, 2]; Row 1 -> cols (0, 2) = [3, 4]
    let ip_vals = Tensor::from_f32(&[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let u8_mask = Tensor::from_raw(DataType::Uint8, vec![4], &[0, 1, 0, 1]).unwrap();

    let outs = session
        .run(&[
            ("empty3d", &empty3d),
            ("vec4", &vec4),
            ("sc_dst", &sc_dst),
            ("sc_idx", &sc_idx),
            ("sc_big_src", &sc_big_src),
            ("ip_dst", &ip_dst),
            ("ip_idx", &ip_idx),
            ("ip_vals", &ip_vals),
            ("u8_mask", &u8_mask),
        ])
        .unwrap();

    assert_eq!(outs[0].shape, vec![0, 6]);
    assert_close(&outs[1].to_vec_f32(), &[40.0], 1e-5);
    assert_close(&outs[2].to_vec_f32(), &[10.0, 20.0, 30.0, 99.0], 1e-5);
    assert_close(&outs[3].to_vec_f32(), &[40.0, 10.0, 20.0, 30.0], 1e-5);
    // mean(include_self=true): idx 0 = (10 + 2 + 6)/3 = 6.0, untouched [20, 30]
    assert_close(&outs[4].to_vec_f32(), &[6.0, 20.0, 30.0], 1e-5);
    // sum(include_self=false): idx 0 = 2 + 6 = 8.0, untouched [20, 30]
    assert_close(&outs[5].to_vec_f32(), &[8.0, 20.0, 30.0], 1e-5);
    assert_close(&outs[6].to_vec_f32(), &[1.0, 0.0, 2.0, 3.0, 0.0, 4.0], 1e-5);
    assert_close(&outs[7].to_vec_f32(), &[20.0, 40.0], 1e-5);
}

#[cfg(feature = "session")]
#[test]
fn sdpa_signed_scale_fully_masked_rows_and_live_aux_outputs() {
    // 1. 3-D SDPA fallback with negative scale + fully masked row + live native_group_norm stats.
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}},
                {"as_tensor": {"name": "mask"}},
                {"as_tensor": {"name": "gn_x"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "sdpa_out"}},
                {"as_tensor": {"name": "gn_y"}},
                {"as_tensor": {"name": "gn_mean"}},
                {"as_tensor": {"name": "gn_rstd"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_tensor": {"name": "mask"}}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": -1.0}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "sdpa_out"}}],
                    "metadata": {},
                    "name": "sdpa_neg"
                },
                {
                    "target": "torch.ops.aten.native_group_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "gn_x"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_none": true}, "kind": 1},
                        {"name": "bias", "arg": {"as_none": true}, "kind": 1},
                        {"name": "N", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "C", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "HxW", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "group", "arg": {"as_int": 1}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 0.0}, "kind": 1}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "gn_y"}},
                        {"as_tensor": {"name": "gn_mean"}},
                        {"as_tensor": {"name": "gn_rstd"}}
                    ],
                    "metadata": {},
                    "name": "gn"
                }
            ],
            "tensor_values": {
                "q": dense_meta(7, &[1, 2, 2]),
                "k": dense_meta(7, &[1, 2, 2]),
                "v": dense_meta(7, &[1, 2, 2]),
                "mask": dense_meta(12, &[2, 2]),
                "gn_x": dense_meta(7, &[1, 2, 2]),
                "sdpa_out": dense_meta(7, &[1, 2, 2]),
                "gn_y": dense_meta(7, &[1, 2, 2]),
                "gn_mean": dense_meta(7, &[1, 1]),
                "gn_rstd": dense_meta(7, &[1, 1])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "mask"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "gn_x"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "sdpa_out"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_mean"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_rstd"}}}}
            ]
        }),
        Some(vec!["q", "k", "v", "mask", "gn_x"]),
    );

    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let q = Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 1.0, 0.0]).unwrap();
    let k = Tensor::from_f32(&[1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let v = Tensor::from_f32(&[1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    // Row 0 fully masked (all false -> zero output, no NaN); Row 1 unmasked (all true, scale=-1.0).
    let mask = Tensor::from_raw(DataType::Bool, vec![2, 2], &[0, 0, 1, 1]).unwrap();
    // gn_x = [1, 3, 5, 7] -> mean = 4.0, var = 5.0, rstd = 1/sqrt(5)
    let gn_x = Tensor::from_f32(&[1, 2, 2], &[1.0, 3.0, 5.0, 7.0]).unwrap();

    let outs = session
        .run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("mask", &mask),
            ("gn_x", &gn_x),
        ])
        .unwrap();
    let sdpa_vals = outs[0].to_vec_f32();
    assert!(
        sdpa_vals.iter().all(|v| v.is_finite()),
        "no NaNs: {sdpa_vals:?}"
    );
    assert_close(&sdpa_vals[0..2], &[0.0, 0.0], 1e-5);
    assert_close(&outs[2].to_vec_f32(), &[4.0], 1e-4);
    assert_close(&outs[3].to_vec_f32(), &[1.0 / 5.0_f32.sqrt()], 1e-4);
}

#[cfg(feature = "session")]
#[test]
fn flash_dead_slots_efficient_attn_negative_scale_and_cpu_flash_lse() {
    // 1. Flash attention with serialized named-tuple dead slots 1..=8 uses native Attention
    //    and succeeds without rejecting dead slots.
    let flash_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten._scaled_dot_product_flash_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "y"}},
                    {"as_tensor": {"name": "dead_lse"}},
                    {"as_tensor": {"name": "dead_cum_q"}},
                    {"as_tensor": {"name": "dead_cum_k"}},
                    {"as_sym_int": {"as_name": "dead_max_q"}},
                    {"as_sym_int": {"as_name": "dead_max_k"}},
                    {"as_tensor": {"name": "dead_rng"}},
                    {"as_tensor": {"name": "dead_unused"}},
                    {"as_tensor": {"name": "dead_debug"}}
                ],
                "metadata": {},
                "name": "flash"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 2, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "y": dense_meta(7, &[1, 1, 2, 2]),
                "dead_lse": dense_meta(7, &[1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model(
        "model",
        &flash_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    let ops: Vec<&str> = imp
        .graph
        .nodes()
        .values()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(ops, vec!["Attention"]);

    // 2. Efficient attention forwards attn_bias at slot 3 and honors dropout_p/is_causal/scale
    //    at slots 5/6/7; 4-D negative scale routes away from native Attention; CPU flash zeroes
    //    live logsumexp on all-masked rows.
    let combo_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}},
                {"as_tensor": {"name": "bias"}},
                {"as_tensor": {"name": "mask"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "eff_y"}},
                {"as_tensor": {"name": "neg_y"}},
                {"as_tensor": {"name": "cpu_y"}},
                {"as_tensor": {"name": "cpu_lse"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten._scaled_dot_product_efficient_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "attn_bias", "arg": {"as_tensor": {"name": "bias"}}, "kind": 1},
                        {"name": "compute_log_sumexp", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": 1.0}, "kind": 2}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "eff_y"}},
                        {"as_tensor": {"name": "eff_dead_lse"}},
                        {"as_tensor": {"name": "eff_dead_seed"}},
                        {"as_tensor": {"name": "eff_dead_off"}}
                    ],
                    "metadata": {},
                    "name": "eff_attn"
                },
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": -1.0}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "neg_y"}}],
                    "metadata": {},
                    "name": "neg_sdpa"
                },
                {
                    "target": "torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_tensor": {"name": "mask"}}, "kind": 2}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "cpu_y"}},
                        {"as_tensor": {"name": "cpu_lse"}}
                    ],
                    "metadata": {},
                    "name": "cpu_flash"
                }
            ],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 2, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "bias": dense_meta(7, &[1, 1, 2, 2]),
                "mask": dense_meta(7, &[1, 1, 2, 2]),
                "eff_y": dense_meta(7, &[1, 1, 2, 2]),
                "neg_y": dense_meta(7, &[1, 1, 2, 2]),
                "cpu_y": dense_meta(7, &[1, 1, 2, 2]),
                "cpu_lse": dense_meta(7, &[1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "bias"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "mask"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "eff_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "neg_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "cpu_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "cpu_lse"}}}}
            ]
        }),
        Some(vec!["q", "k", "v", "bias", "mask"]),
    );
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_model(
        "model",
        &combo_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp2 = import_pt2_bytes(&b2.build(), &ImportOptions::default()).unwrap();
    let mut sess = imp2
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let q = Tensor::from_f32(&[1, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let k = Tensor::from_f32(&[1, 1, 2, 2], &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let v = Tensor::from_f32(&[1, 1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    // Large bias on col 1 forces row 0 to select v[1] = [30, 40] cleanly.
    let bias = Tensor::from_f32(&[1, 1, 2, 2], &[0.0, 100.0, 100.0, 0.0]).unwrap();
    // Row 0 all -inf -> cpu_y[0] == [0, 0] and cpu_lse[0] == 0.0!
    let mask = Tensor::from_f32(
        &[1, 1, 2, 2],
        &[f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0],
    )
    .unwrap();
    let outs = sess
        .run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("bias", &bias),
            ("mask", &mask),
        ])
        .unwrap();
    assert_close(&outs[0].to_vec_f32(), &[30.0, 40.0, 10.0, 20.0], 1e-4);
    assert!(outs[1].to_vec_f32().iter().all(|x| x.is_finite()));
    assert_close(&outs[2].to_vec_f32()[0..2], &[0.0, 0.0], 1e-5);
    assert_close(&outs[3].to_vec_f32()[0..1], &[0.0], 1e-5);
    assert!(outs[3].to_vec_f32()[1].is_finite());

    // 3. FP16 SDPA fallback computes in Float32 opmath so large Q/K magnitudes don't overflow
    //    intermediate FP16 products (400 * 400 = 160000 > 65504 FP16 max, scaled by -1e-4 -> -16).
    let fp16_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.scaled_dot_product_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                    {"name": "scale", "arg": {"as_float": -1e-4}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "fp16_sdpa"
            }],
            "tensor_values": {
                "q": dense_meta(6, &[1, 1, 1, 2]),
                "k": dense_meta(6, &[1, 1, 2, 2]),
                "v": dense_meta(6, &[1, 1, 2, 2]),
                "y": dense_meta(6, &[1, 1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b3 = Pt2FixtureBuilder::new("package/");
    b3.add_model(
        "model",
        &fp16_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp3 = import_pt2_bytes(&b3.build(), &ImportOptions::default()).unwrap();
    let mut sess3 = imp3
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let f16_bits_to_f32 = |h: u16| -> f32 {
        let s = ((h >> 15) as u32) << 31;
        let e = ((h >> 10) & 0x1F) as u32;
        let m = (h & 0x3FF) as u32;
        let bits = match e {
            0 if m == 0 => s,
            0 => {
                let mut frac = m;
                let mut exp = 127 - 14;
                while (frac & 0x400) == 0 {
                    frac <<= 1;
                    exp -= 1;
                }
                s | (exp << 23) | ((frac & 0x3FF) << 13)
            }
            31 => s | (0xFF << 23) | (m << 13),
            _ => s | ((e + 112) << 23) | (m << 13),
        };
        f32::from_bits(bits)
    };
    let u16s_to_bytes =
        |vals: &[u16]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
    // IEEE-754 f16 bit patterns: 400.0 = 0x5E40, 0.0 = 0x0000, 1.0 = 0x3C00, 2.0 = 0x4000,
    // 10.0 = 0x4900, 20.0 = 0x4D00.
    let q16 = Tensor::from_raw(
        DataType::Float16,
        vec![1, 1, 1, 2],
        &u16s_to_bytes(&[0x5E40, 0x0000]),
    )
    .unwrap();
    let k16 = Tensor::from_raw(
        DataType::Float16,
        vec![1, 1, 2, 2],
        &u16s_to_bytes(&[0x5E40, 0x0000, 0x0000, 0x0000]),
    )
    .unwrap();
    let v16 = Tensor::from_raw(
        DataType::Float16,
        vec![1, 1, 2, 2],
        &u16s_to_bytes(&[0x3C00, 0x4000, 0x4900, 0x4D00]),
    )
    .unwrap();
    let out16 = sess3.run(&[("q", &q16), ("k", &k16), ("v", &v16)]).unwrap();
    // Score 0 = -16.0, Score 1 = 0.0 -> weight on v[1] = [10, 20] is ~1.0 (not NaN from FP16 inf!).
    let vals16: Vec<f32> = out16[0]
        .as_bytes()
        .chunks_exact(2)
        .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect();
    assert!(vals16.iter().all(|x| x.is_finite()), "got {vals16:?}");
    assert_close(&vals16, &[10.0, 20.0], 0.1);
}

#[cfg(feature = "session")]
#[test]
fn review_pass2_math_alpha_empty_dims_int8_scatter_gn_and_complex_copy() {
    let big_alpha: i64 = 9_007_199_254_740_993; // 2^53 + 1
    let exact_f64: f64 = 1.234_567_890_123_456_7;
    let ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "f_special"}},
                {"as_tensor": {"name": "f_two"}},
                {"as_tensor": {"name": "b_x"}},
                {"as_tensor": {"name": "b_y"}},
                {"as_tensor": {"name": "i64_x"}},
                {"as_tensor": {"name": "i64_y"}},
                {"as_tensor": {"name": "truth_in"}},
                {"as_tensor": {"name": "i8_dst"}},
                {"as_tensor": {"name": "i8_idx"}},
                {"as_tensor": {"name": "i8_src"}},
                {"as_tensor": {"name": "gn_empty"}},
                {"as_tensor": {"name": "c_dst"}},
                {"as_tensor": {"name": "r_src"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "fdiv_special"}},
                {"as_tensor": {"name": "b_add_false"}},
                {"as_tensor": {"name": "i64_big_alpha"}},
                {"as_tensor": {"name": "all_empty_dim"}},
                {"as_tensor": {"name": "any_empty_dim"}},
                {"as_tensor": {"name": "i8_sc_mean"}},
                {"as_tensor": {"name": "gn_y"}},
                {"as_tensor": {"name": "gn_mean"}},
                {"as_tensor": {"name": "gn_rstd"}},
                {"as_tensor": {"name": "int_isnan"}},
                {"as_tensor": {"name": "int_isinf"}},
                {"as_tensor": {"name": "int_isfinite"}},
                {"as_tensor": {"name": "c_copied"}},
                {"as_float": exact_f64}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.floor_divide.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "f_special"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "f_two"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "fdiv_special"}}],
                    "metadata": {},
                    "name": "fdiv_special"
                },
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "b_x"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "b_y"}}, "kind": 1},
                        {"name": "alpha", "arg": {"as_bool": false}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "b_add_false"}}],
                    "metadata": {},
                    "name": "b_add_false"
                },
                {
                    "target": "torch.ops.aten.add.Tensor",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "i64_x"}}, "kind": 1},
                        {"name": "other", "arg": {"as_tensor": {"name": "i64_y"}}, "kind": 1},
                        {"name": "alpha", "arg": {"as_int": big_alpha}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "i64_big_alpha"}}],
                    "metadata": {},
                    "name": "i64_big_alpha"
                },
                {
                    "target": "torch.ops.aten.all.dims",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "truth_in"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_ints": []}, "kind": 1},
                        {"name": "keepdim", "arg": {"as_bool": false}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "all_empty_dim"}}],
                    "metadata": {},
                    "name": "all_empty_dim"
                },
                {
                    "target": "torch.ops.aten.any.dims",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "truth_in"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_ints": []}, "kind": 1},
                        {"name": "keepdim", "arg": {"as_bool": false}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "any_empty_dim"}}],
                    "metadata": {},
                    "name": "any_empty_dim"
                },
                {
                    "target": "torch.ops.aten.scatter_reduce.two",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "i8_dst"}}, "kind": 1},
                        {"name": "dim", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "index", "arg": {"as_tensor": {"name": "i8_idx"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "i8_src"}}, "kind": 1},
                        {"name": "reduce", "arg": {"as_string": "mean"}, "kind": 1},
                        {"name": "include_self", "arg": {"as_bool": false}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "i8_sc_mean"}}],
                    "metadata": {},
                    "name": "i8_sc_mean"
                },
                {
                    "target": "torch.ops.aten.native_group_norm.default",
                    "inputs": [
                        {"name": "input", "arg": {"as_tensor": {"name": "gn_empty"}}, "kind": 1},
                        {"name": "weight", "arg": {"as_none": true}, "kind": 1},
                        {"name": "bias", "arg": {"as_none": true}, "kind": 1},
                        {"name": "N", "arg": {"as_int": 0}, "kind": 1},
                        {"name": "C", "arg": {"as_int": 4}, "kind": 1},
                        {"name": "HxW", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "group", "arg": {"as_int": 2}, "kind": 1},
                        {"name": "eps", "arg": {"as_float": 1e-5}, "kind": 1}
                    ],
                    "outputs": [
                        {"as_tensor": {"name": "gn_y"}},
                        {"as_tensor": {"name": "gn_mean"}},
                        {"as_tensor": {"name": "gn_rstd"}}
                    ],
                    "metadata": {},
                    "name": "gn_empty"
                },
                {
                    "target": "torch.ops.aten.isnan.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "i64_x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "int_isnan"}}],
                    "metadata": {},
                    "name": "int_isnan"
                },
                {
                    "target": "torch.ops.aten.isinf.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "i64_x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "int_isinf"}}],
                    "metadata": {},
                    "name": "int_isinf"
                },
                {
                    "target": "torch.ops.aten.isfinite.default",
                    "inputs": [{"name": "self", "arg": {"as_tensor": {"name": "b_x"}}, "kind": 1}],
                    "outputs": [{"as_tensor": {"name": "int_isfinite"}}],
                    "metadata": {},
                    "name": "int_isfinite"
                },
                {
                    "target": "torch.ops.aten.copy.default",
                    "inputs": [
                        {"name": "self", "arg": {"as_tensor": {"name": "c_dst"}}, "kind": 1},
                        {"name": "src", "arg": {"as_tensor": {"name": "r_src"}}, "kind": 1}
                    ],
                    "outputs": [{"as_tensor": {"name": "c_copied"}}],
                    "metadata": {},
                    "name": "c_copied"
                }
            ],
            "tensor_values": {
                "f_special": dense_meta(7, &[2]),
                "f_two": dense_meta(7, &[2]),
                "b_x": dense_meta(12, &[2]),
                "b_y": dense_meta(12, &[2]),
                "i64_x": dense_meta(5, &[1]),
                "i64_y": dense_meta(5, &[1]),
                "truth_in": dense_meta(7, &[2]),
                "i8_dst": dense_meta(2, &[2]),
                "i8_idx": dense_meta(5, &[256]),
                "i8_src": dense_meta(2, &[256]),
                "gn_empty": dense_meta(7, &[0, 4, 2]),
                "c_dst": dense_meta(10, &[2]),
                "r_src": dense_meta(7, &[2]),
                "fdiv_special": dense_meta(7, &[2]),
                "b_add_false": dense_meta(12, &[2]),
                "i64_big_alpha": dense_meta(5, &[1]),
                "all_empty_dim": dense_meta(12, &[2]),
                "any_empty_dim": dense_meta(12, &[2]),
                "i8_sc_mean": dense_meta(2, &[2]),
                "gn_y": dense_meta(7, &[0, 4, 2]),
                "gn_mean": dense_meta(7, &[0, 2]),
                "gn_rstd": dense_meta(7, &[0, 2]),
                "int_isnan": dense_meta(12, &[1]),
                "int_isinf": dense_meta(12, &[1]),
                "int_isfinite": dense_meta(12, &[2]),
                "c_copied": dense_meta(10, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "f_special"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "f_two"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_x"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "b_y"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i64_x"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i64_y"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "truth_in"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i8_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i8_idx"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "i8_src"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "gn_empty"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "r_src"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "fdiv_special"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "b_add_false"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "i64_big_alpha"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "all_empty_dim"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "any_empty_dim"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "i8_sc_mean"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_mean"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "gn_rstd"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "int_isnan"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "int_isinf"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "int_isfinite"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "c_copied"}}}},
                {"user_output": {"arg": {"as_float": exact_f64}}}
            ]
        }),
        Some(vec![
            "f_special",
            "f_two",
            "b_x",
            "b_y",
            "i64_x",
            "i64_y",
            "truth_in",
            "i8_dst",
            "i8_idx",
            "i8_src",
            "gn_empty",
            "c_dst",
            "r_src",
        ]),
    );
    let mut b = Pt2FixtureBuilder::new("package/");
    b.add_model("model", &ep, &json!({"config": {}}), &json!({"config": {}}));
    let imported = import_pt2_bytes(&b.build(), &ImportOptions::default()).unwrap();
    assert_eq!(imported.signature.user_outputs[13].dtype, DataType::Float64);

    let mut session = imported
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();

    let f_special = Tensor::from_f32(&[2], &[f32::INFINITY, -0.0]).unwrap();
    let f_two = Tensor::from_f32(&[2], &[2.0, 2.0]).unwrap();
    let b_x = Tensor::from_raw(DataType::Bool, vec![2], &[0, 1]).unwrap();
    let b_y = Tensor::from_raw(DataType::Bool, vec![2], &[1, 1]).unwrap();
    let i64_x = Tensor::from_i64(&[1], &[0]).unwrap();
    let i64_y = Tensor::from_i64(&[1], &[1]).unwrap();
    let truth_in = Tensor::from_f32(&[2], &[0.0, 0.5]).unwrap();
    let i8_dst = Tensor::from_raw(DataType::Int8, vec![2], &[0, 0]).unwrap();
    let i8_idx = Tensor::from_i64(&[256], &[0; 256]).unwrap();
    let mut i8_src_bytes = vec![1u8; 256];
    i8_src_bytes[255] = 3; // sum = 258 -> int8(2), count = 256 -> int8(0) -> guarded to 1 -> 2
    let i8_src = Tensor::from_raw(DataType::Int8, vec![256], &i8_src_bytes).unwrap();
    let gn_empty = Tensor::from_f32(&[0, 4, 2], &[]).unwrap();
    let c_dst = Tensor::from_f32(&[2, 2], &[0.0; 4]).unwrap();
    let r_src = Tensor::from_f32(&[2], &[3.0, 4.0]).unwrap();

    let outs = session
        .run(&[
            ("f_special", &f_special),
            ("f_two", &f_two),
            ("b_x", &b_x),
            ("b_y", &b_y),
            ("i64_x", &i64_x),
            ("i64_y", &i64_y),
            ("truth_in", &truth_in),
            ("i8_dst", &i8_dst),
            ("i8_idx", &i8_idx),
            ("i8_src", &i8_src),
            ("gn_empty", &gn_empty),
            ("c_dst", &c_dst),
            ("r_src", &r_src),
        ])
        .unwrap();

    // floor_divide(+inf, 2) == NaN, floor_divide(-0.0, 2) == -0.0
    let fdiv = outs[0].to_vec_f32();
    assert!(
        fdiv[0].is_nan(),
        "expected NaN for +inf // 2, got {}",
        fdiv[0]
    );
    assert_eq!(fdiv[1].to_bits(), (-0.0f32).to_bits(), "expected -0.0");

    // add(bool, bool, alpha=False) == self
    assert_eq!(outs[1].as_bytes(), &[0, 1]);

    // add(0, 1, alpha=2^53+1) == exact 2^53+1
    assert_eq!(outs[2].to_vec_i64(), vec![big_alpha]);

    // all/any with explicit dim=[] -> elementwise [False, True]
    assert_eq!(outs[3].as_bytes(), &[0, 1]);
    assert_eq!(outs[4].as_bytes(), &[0, 1]);

    // 256 int8 scatter_reduce mean (include_self=false) -> [2, 0] (no div-by-0!)
    assert_eq!(outs[5].as_bytes(), &[2, 0]);

    // Empty-batch native_group_norm -> [0, 4, 2], [0, 2], [0, 2]
    assert_eq!(outs[6].shape, vec![0, 4, 2]);
    assert_eq!(outs[7].shape, vec![0, 2]);
    assert_eq!(outs[8].shape, vec![0, 2]);

    // Integral/bool isnan/isinf/isfinite
    assert_eq!(outs[9].as_bytes(), &[0]);
    assert_eq!(outs[10].as_bytes(), &[0]);
    assert_eq!(outs[11].as_bytes(), &[1, 1]);

    // Complex copy lifts real [3.0, 4.0] -> [[3.0, 0.0], [4.0, 0.0]]
    assert_close(&outs[12].to_vec_f32(), &[3.0, 0.0, 4.0, 0.0], 1e-5);

    // Float scalar UserOutput retains full f64 precision
    assert_eq!(outs[13].dtype, DataType::Float64);
    let out_f64 = f64::from_le_bytes(outs[13].as_bytes().try_into().unwrap());
    assert_eq!(out_f64, exact_f64);

    // Complex-to-real aten.copy.default is explicitly rejected rather than corrupting shape.
    let bad_copy_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "r_dst"}},
                {"as_tensor": {"name": "c_src"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.copy.default",
                "inputs": [
                    {"name": "self", "arg": {"as_tensor": {"name": "r_dst"}}, "kind": 1},
                    {"name": "src", "arg": {"as_tensor": {"name": "c_src"}}, "kind": 1}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "bad_copy"
            }],
            "tensor_values": {
                "r_dst": dense_meta(7, &[2]),
                "c_src": dense_meta(10, &[2]),
                "y": dense_meta(7, &[2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "r_dst"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "c_src"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["r_dst", "c_src"]),
    );
    let mut b_bad = Pt2FixtureBuilder::new("package/");
    b_bad.add_model(
        "model",
        &bad_copy_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b_bad.build(), &ImportOptions::default())
        .err()
        .expect("complex-to-real copy must fail");
    assert!(
        err.to_string().contains("complex"),
        "unexpected error: {err}"
    );
}

#[cfg(feature = "session")]
#[test]
fn sdpa_zero_scale_split_scale_causal_plus_mask_and_efficient_lse_rejection() {
    // 1. Explicit scale == 0.0 on 4D SDPA routes through fallback (not native Attention) and
    //    produces exact uniform average of V (all scores == 0.0).
    let zero_scale_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [{"as_tensor": {"name": "y"}}],
            "nodes": [{
                "target": "torch.ops.aten.scaled_dot_product_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                    {"name": "scale", "arg": {"as_float": 0.0}, "kind": 2}
                ],
                "outputs": [{"as_tensor": {"name": "y"}}],
                "metadata": {},
                "name": "sdpa_zero"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 1, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "y": dense_meta(7, &[1, 1, 1, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [{"user_output": {"arg": {"as_tensor": {"name": "y"}}}}]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b0 = Pt2FixtureBuilder::new("package/");
    b0.add_model(
        "model",
        &zero_scale_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp0 = import_pt2_bytes(&b0.build(), &ImportOptions::default()).unwrap();
    assert!(
        !imp0
            .graph
            .nodes()
            .values()
            .any(|n| n.op_type == "Attention"),
        "scale == 0.0 must not use native Attention"
    );
    let mut sess0 = imp0
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let q0 = Tensor::from_f32(&[1, 1, 1, 2], &[100.0, 0.0]).unwrap();
    let k0 = Tensor::from_f32(&[1, 1, 2, 2], &[100.0, 0.0, -100.0, 0.0]).unwrap();
    let v0 = Tensor::from_f32(&[1, 1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let out0 = sess0.run(&[("q", &q0), ("k", &k0), ("v", &v0)]).unwrap();
    assert_close(&out0[0].to_vec_f32(), &[20.0, 30.0], 1e-4);

    // 2. Fallback split sqrt(abs(scale)) across Q and K prevents overflow on large Q * tiny K
    //    with large scale (Q=1e25, K=1e-25, scale=1e15 on 3D; negative scale -1e15 on 4D).
    let split_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q3"}},
                {"as_tensor": {"name": "k3"}},
                {"as_tensor": {"name": "v3"}},
                {"as_tensor": {"name": "mask3"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "y_split_pos"}},
                {"as_tensor": {"name": "y_split_neg"}},
                {"as_tensor": {"name": "y_causal_mask"}}
            ],
            "nodes": [
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q3"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k3"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v3"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": 1e15}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_split_pos"}}],
                    "metadata": {},
                    "name": "split_pos"
                },
                {
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q3"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k3"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v3"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_none": true}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": -1e15}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_split_neg"}}],
                    "metadata": {},
                    "name": "split_neg"
                },
                {
                    // 3. is_causal=true AND explicit attn_mask are both applied independently.
                    "target": "torch.ops.aten.scaled_dot_product_attention.default",
                    "inputs": [
                        {"name": "query", "arg": {"as_tensor": {"name": "q3"}}, "kind": 1},
                        {"name": "key", "arg": {"as_tensor": {"name": "k3"}}, "kind": 1},
                        {"name": "value", "arg": {"as_tensor": {"name": "v3"}}, "kind": 1},
                        {"name": "attn_mask", "arg": {"as_tensor": {"name": "mask3"}}, "kind": 1},
                        {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                        {"name": "is_causal", "arg": {"as_bool": true}, "kind": 1},
                        {"name": "scale", "arg": {"as_float": 0.0}, "kind": 2}
                    ],
                    "outputs": [{"as_tensor": {"name": "y_causal_mask"}}],
                    "metadata": {},
                    "name": "causal_plus_mask"
                }
            ],
            "tensor_values": {
                "q3": dense_meta(7, &[1, 2, 2]),
                "k3": dense_meta(7, &[1, 2, 2]),
                "v3": dense_meta(7, &[1, 2, 2]),
                "mask3": dense_meta(7, &[2, 2]),
                "y_split_pos": dense_meta(7, &[1, 2, 2]),
                "y_split_neg": dense_meta(7, &[1, 2, 2]),
                "y_causal_mask": dense_meta(7, &[1, 2, 2])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q3"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k3"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v3"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "mask3"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y_split_pos"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_split_neg"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "y_causal_mask"}}}}
            ]
        }),
        Some(vec!["q3", "k3", "v3", "mask3"]),
    );
    let mut b1 = Pt2FixtureBuilder::new("package/");
    b1.add_model(
        "model",
        &split_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let imp1 = import_pt2_bytes(&b1.build(), &ImportOptions::default()).unwrap();
    let mut sess1 = imp1
        .into_session_builder()
        .device(DevicePreference::Cpu)
        .build()
        .unwrap();
    let q3 = Tensor::from_f32(&[1, 2, 2], &[1e25, 0.0, 1e25, 0.0]).unwrap();
    let k3 = Tensor::from_f32(&[1, 2, 2], &[1e-25, 0.0, 0.0, 0.0]).unwrap();
    let v3 = Tensor::from_f32(&[1, 2, 2], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    // Row 0: causal blocks col 1 despite +100 bias -> [10, 20].
    // Row 1: causal allows cols 0 & 1, mask suppresses col 0 (-100) -> [30, 40].
    let mask3 = Tensor::from_f32(&[2, 2], &[0.0, 100.0, -100.0, 0.0]).unwrap();
    let outs1 = sess1
        .run(&[("q3", &q3), ("k3", &k3), ("v3", &v3), ("mask3", &mask3)])
        .unwrap();
    // Positive split scale: score col 0 = +1e15, col 1 = 0 -> selects v[0] = [10, 20] (no overflow NaN!).
    assert_close(&outs1[0].to_vec_f32(), &[10.0, 20.0, 10.0, 20.0], 1e-4);
    // Negative split scale: score col 0 = -1e15, col 1 = 0 -> selects v[1] = [30, 40].
    assert_close(&outs1[1].to_vec_f32(), &[30.0, 40.0, 30.0, 40.0], 1e-4);
    // Combined causal + explicit attn_mask:
    assert_close(&outs1[2].to_vec_f32(), &[10.0, 20.0, 30.0, 40.0], 1e-4);

    // 4. Efficient attention rejects live logsumexp output explicitly.
    let eff_live_lse_ep = wrap_ep(
        json!({
            "inputs": [
                {"as_tensor": {"name": "q"}},
                {"as_tensor": {"name": "k"}},
                {"as_tensor": {"name": "v"}}
            ],
            "outputs": [
                {"as_tensor": {"name": "y"}},
                {"as_tensor": {"name": "lse"}}
            ],
            "nodes": [{
                "target": "torch.ops.aten._scaled_dot_product_efficient_attention.default",
                "inputs": [
                    {"name": "query", "arg": {"as_tensor": {"name": "q"}}, "kind": 1},
                    {"name": "key", "arg": {"as_tensor": {"name": "k"}}, "kind": 1},
                    {"name": "value", "arg": {"as_tensor": {"name": "v"}}, "kind": 1},
                    {"name": "attn_bias", "arg": {"as_none": true}, "kind": 1},
                    {"name": "compute_log_sumexp", "arg": {"as_bool": true}, "kind": 1},
                    {"name": "dropout_p", "arg": {"as_float": 0.0}, "kind": 1},
                    {"name": "is_causal", "arg": {"as_bool": false}, "kind": 1}
                ],
                "outputs": [
                    {"as_tensor": {"name": "y"}},
                    {"as_tensor": {"name": "lse"}},
                    {"as_tensor": {"name": "dead_seed"}},
                    {"as_tensor": {"name": "dead_off"}}
                ],
                "metadata": {},
                "name": "eff_live_lse"
            }],
            "tensor_values": {
                "q": dense_meta(7, &[1, 1, 2, 2]),
                "k": dense_meta(7, &[1, 1, 2, 2]),
                "v": dense_meta(7, &[1, 1, 2, 2]),
                "y": dense_meta(7, &[1, 1, 2, 2]),
                "lse": dense_meta(7, &[1, 1, 32])
            },
            "sym_int_values": {},
            "sym_bool_values": {}
        }),
        json!({
            "input_specs": [
                {"user_input": {"arg": {"as_tensor": {"name": "q"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "k"}}}},
                {"user_input": {"arg": {"as_tensor": {"name": "v"}}}}
            ],
            "output_specs": [
                {"user_output": {"arg": {"as_tensor": {"name": "y"}}}},
                {"user_output": {"arg": {"as_tensor": {"name": "lse"}}}}
            ]
        }),
        Some(vec!["q", "k", "v"]),
    );
    let mut b2 = Pt2FixtureBuilder::new("package/");
    b2.add_model(
        "model",
        &eff_live_lse_ep,
        &json!({"config": {}}),
        &json!({"config": {}}),
    );
    let err = import_pt2_bytes(&b2.build(), &ImportOptions::default())
        .err()
        .expect("live efficient_attention logsumexp must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("logsumexp") && msg.contains("32-element"),
        "unexpected error: {msg}"
    );
}
