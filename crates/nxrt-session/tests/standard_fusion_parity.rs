//! End-to-end numerical parity and fusion verification for portable standard
//! ONNX opset 17–29 operator fusion (`StandardOpFusion`) across BOTH:
//!
//! * loaded ONNX models (`SessionBuilder::model_bytes` with default optimization)
//! * imported IR graphs (`InferenceSession::from_graph` and `SessionBuilder::model_graph`)
//!
//! Every fused operator is compared against its `optimization="none"` unfused
//! decomposition on real `InferenceSession` execution:
//! - `RotaryEmbedding` (opset 23): `interleaved=0` (full, partial, with `position_ids`),
//!   `interleaved=1` (strided slice and reshape-split)
//! - `LinearAttention` (opset 29): `linear`, `gated`, `delta`, `gated_delta`, and `Scan`
//! - `RMSNormalization` (opset 23): FP32 and FP16 upcast-stash (`stash_type=1`)
//! - `Swish` (opset 24): SiLU (`alpha=1`) and explicit `alpha`
//! - `Gelu` (opset 20): exact `Erf` and `tanh` approximation
//! - `LayerNormalization` (opset 17): with bias, without bias, and FP16 stash
//! - `Attention` (opset 24): 4-D SDPA unmasked and masked

use std::collections::HashMap;
use std::sync::Arc;

use half::f16;
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use nxrt_loader::{Model, WeightStore, encode_model};
use nxrt_session::{InferenceSession, Tensor};

fn f32_init(g: &mut Graph, name: &str, dims: &[usize], data: &[f32]) -> ValueId {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let v = g.create_named_value(name, DataType::Float32, static_shape(dims.iter().copied()));
    g.set_initializer(
        v,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, dims.to_vec(), bytes).into()),
    );
    v
}

fn i64_init(g: &mut Graph, name: &str, data: &[i64]) -> ValueId {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    let v = g.create_named_value(name, DataType::Int64, static_shape([data.len()]));
    g.set_initializer(
        v,
        WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![data.len()], bytes).into()),
    );
    v
}

fn op(
    g: &mut Graph,
    op_type: &str,
    inputs: &[ValueId],
    dtype: DataType,
    dims: &[usize],
) -> ValueId {
    let out = g.create_value(dtype, static_shape(dims.iter().copied()));
    g.insert_node(Node::new(
        NodeId(0),
        op_type,
        inputs.iter().map(|&v| Some(v)).collect(),
        vec![out],
    ));
    out
}

fn op_attrs(
    g: &mut Graph,
    op_type: &str,
    inputs: &[ValueId],
    dtype: DataType,
    dims: &[usize],
    attrs: HashMap<String, Attribute>,
) -> ValueId {
    let out = g.create_value(dtype, static_shape(dims.iter().copied()));
    let mut node = Node::new(
        NodeId(0),
        op_type,
        inputs.iter().map(|&v| Some(v)).collect(),
        vec![out],
    );
    node.attributes = attrs;
    g.insert_node(node);
    out
}

fn count_std_op(g: &Graph, op_type: &str) -> usize {
    g.nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == op_type)
        .count()
}

fn tensor_f16(shape: &[usize], vals: &[f32]) -> Tensor {
    let bytes: Vec<u8> = vals
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
        .collect();
    Tensor::from_raw(DataType::Float16, shape.to_vec(), &bytes).expect("build f16 tensor")
}

fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    match t.dtype {
        DataType::Float32 => t.to_vec_f32(),
        DataType::Float16 => t
            .as_bytes()
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        other => panic!("unexpected output dtype {other:?}"),
    }
}

fn assert_close(label: &str, actual: &[Tensor], expected: &[Tensor], atol: f32) {
    assert_eq!(actual.len(), expected.len(), "{label}: output count");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.shape, e.shape, "{label}[{i}]: shape mismatch");
        assert_eq!(a.dtype, e.dtype, "{label}[{i}]: dtype mismatch");
        let av = to_f32_vec(a);
        let ev = to_f32_vec(e);
        let max_diff = av
            .iter()
            .zip(&ev)
            .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()));
        assert!(
            max_diff <= atol,
            "{label}[{i}]: max_abs_diff={max_diff:.3e} > atol={atol:.3e}\nactual={av:?}\nexpected={ev:?}"
        );
    }
}

/// Execute `graph` three ways:
/// 1. `optimization="none"` (unfused ONNX bytes reference)
/// 2. default `model_bytes` (loaded ONNX model with default `OptimizationLevel::All`)
/// 3. default `from_graph` + `model_graph` (imported IR graph with default `OptimizationLevel::All`)
///
/// Asserts that `expected_std_op` fused on BOTH loaded bytes and imported graph
/// paths and that all outputs match within `atol`.
fn assert_fusion_parity(
    label: &str,
    graph: Graph,
    feeds: &[(&str, &Tensor)],
    expected_std_op: &str,
    expected_op_count: usize,
    atol: f32,
) {
    let bytes = encode_model(&Model::new(&graph)).expect("encode ONNX bytes");

    let mut unfused = InferenceSession::builder()
        .model_bytes(bytes.clone())
        .option("optimization", "none")
        .build()
        .expect("build unfused session");
    let expected = unfused.run(feeds).expect("run unfused");

    // Path A: loaded ONNX bytes (default optimization = All).
    let mut fused_bytes = InferenceSession::builder()
        .model_bytes(bytes)
        .build()
        .expect("build default bytes session");
    assert_eq!(
        count_std_op(fused_bytes.graph(), expected_std_op),
        expected_op_count,
        "{label} [bytes]: expected {expected_op_count} standard ai.onnx::{expected_std_op}"
    );
    let out_bytes = fused_bytes.run(feeds).expect("run fused bytes");
    assert_close(&format!("{label} [bytes]"), &out_bytes, &expected, atol);

    // Path B: imported graph via `InferenceSession::from_graph` (default optimization = All).
    let mut fused_from_graph =
        InferenceSession::from_graph(graph.clone()).expect("build from_graph session");
    assert_eq!(
        count_std_op(fused_from_graph.graph(), expected_std_op),
        expected_op_count,
        "{label} [from_graph]: expected {expected_op_count} standard ai.onnx::{expected_std_op}"
    );
    let out_from_graph = fused_from_graph.run(feeds).expect("run from_graph");
    assert_close(
        &format!("{label} [from_graph]"),
        &out_from_graph,
        &expected,
        atol,
    );

    // Path C: imported graph via `SessionBuilder::model_graph` (default optimization = All).
    let mut fused_model_graph = InferenceSession::builder()
        .model_graph(graph, Arc::new(WeightStore::new()))
        .build()
        .expect("build model_graph session");
    assert_eq!(
        count_std_op(fused_model_graph.graph(), expected_std_op),
        expected_op_count,
        "{label} [model_graph]: expected {expected_op_count} standard ai.onnx::{expected_std_op}"
    );
    let out_model_graph = fused_model_graph.run(feeds).expect("run model_graph");
    assert_close(
        &format!("{label} [model_graph]"),
        &out_model_graph,
        &expected,
        atol,
    );
}

// ─── 1. Swish (SiLU & alpha) ─────────────────────────────────────────────────

#[test]
fn parity_swish_silu_and_alpha() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[2, 4]);
    let y1 = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[2, 4]);

    let alpha = f32_init(&mut g, "alpha", &[], &[1.702]);
    let ax = op(&mut g, "Mul", &[alpha, x], DataType::Float32, &[2, 4]);
    let sig2 = op(&mut g, "Sigmoid", &[ax], DataType::Float32, &[2, 4]);
    let y2 = op(&mut g, "Mul", &[sig2, x], DataType::Float32, &[2, 4]);
    g.add_output(y1);
    g.add_output(y2);

    let x_t = Tensor::from_f32(&[2, 4], &[-3.0, -1.5, -0.5, 0.0, 0.5, 1.0, 2.0, 4.0]).unwrap();
    assert_fusion_parity("Swish", g, &[("x", &x_t)], "Swish", 2, 1e-5);
}

// ─── 2. Gelu (exact Erf & tanh) ──────────────────────────────────────────────

#[test]
fn parity_gelu_exact_and_tanh() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let sqrt2 = f32_init(&mut g, "sqrt2", &[], &[std::f32::consts::SQRT_2]);
    let one = f32_init(&mut g, "one", &[], &[1.0]);
    let half = f32_init(&mut g, "half", &[], &[0.5]);

    // Exact Erf
    let inner = op(&mut g, "Div", &[x, sqrt2], DataType::Float32, &[2, 4]);
    let erf = op(&mut g, "Erf", &[inner], DataType::Float32, &[2, 4]);
    let ep1 = op(&mut g, "Add", &[erf, one], DataType::Float32, &[2, 4]);
    let hx = op(&mut g, "Mul", &[x, half], DataType::Float32, &[2, 4]);
    let y_exact = op(&mut g, "Mul", &[hx, ep1], DataType::Float32, &[2, 4]);

    // Tanh approx (Mul cube form)
    let c = f32_init(&mut g, "c", &[], &[0.044715]);
    let k = f32_init(&mut g, "k", &[], &[0.797_884_6]);
    let x2 = op(&mut g, "Mul", &[x, x], DataType::Float32, &[2, 4]);
    let x3 = op(&mut g, "Mul", &[x2, x], DataType::Float32, &[2, 4]);
    let cx3 = op(&mut g, "Mul", &[c, x3], DataType::Float32, &[2, 4]);
    let poly = op(&mut g, "Add", &[x, cx3], DataType::Float32, &[2, 4]);
    let arg = op(&mut g, "Mul", &[k, poly], DataType::Float32, &[2, 4]);
    let t = op(&mut g, "Tanh", &[arg], DataType::Float32, &[2, 4]);
    let tp1 = op(&mut g, "Add", &[one, t], DataType::Float32, &[2, 4]);
    let xtp1 = op(&mut g, "Mul", &[x, tp1], DataType::Float32, &[2, 4]);
    let y_tanh = op(&mut g, "Mul", &[xtp1, half], DataType::Float32, &[2, 4]);

    g.add_output(y_exact);
    g.add_output(y_tanh);

    let x_t = Tensor::from_f32(&[2, 4], &[-2.5, -1.0, -0.3, 0.0, 0.3, 1.0, 2.0, 3.0]).unwrap();
    assert_fusion_parity("Gelu(exact+tanh)", g, &[("x", &x_t)], "Gelu", 2, 1e-5);
}

// ─── 3. LayerNormalization (with bias, without bias, FP16 stash) ─────────────

#[test]
fn parity_layernorm_with_and_without_bias_and_fp16_stash() {
    // FP32 with bias + without bias
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
    let scale = g.create_named_value("scale", DataType::Float32, static_shape([4]));
    let bias = g.create_named_value("bias", DataType::Float32, static_shape([4]));
    for inp in [x, scale, bias] {
        g.add_input(inp);
    }
    let eps = f32_init(&mut g, "eps", &[], &[1e-5]);
    let axes = i64_init(&mut g, "axes", &[-1]);

    // With bias
    let m1 = op_attrs(
        &mut g,
        "ReduceMean",
        &[x, axes],
        DataType::Float32,
        &[2, 3, 1],
        HashMap::from([("keepdims".into(), Attribute::Int(1))]),
    );
    let d1 = op(&mut g, "Sub", &[x, m1], DataType::Float32, &[2, 3, 4]);
    let sq1 = op(&mut g, "Mul", &[d1, d1], DataType::Float32, &[2, 3, 4]);
    let v1 = op_attrs(
        &mut g,
        "ReduceMean",
        &[sq1, axes],
        DataType::Float32,
        &[2, 3, 1],
        HashMap::from([("keepdims".into(), Attribute::Int(1))]),
    );
    let ve1 = op(&mut g, "Add", &[v1, eps], DataType::Float32, &[2, 3, 1]);
    let sd1 = op(&mut g, "Sqrt", &[ve1], DataType::Float32, &[2, 3, 1]);
    let n1 = op(&mut g, "Div", &[d1, sd1], DataType::Float32, &[2, 3, 4]);
    let s1 = op(&mut g, "Mul", &[n1, scale], DataType::Float32, &[2, 3, 4]);
    let y1 = op(&mut g, "Add", &[s1, bias], DataType::Float32, &[2, 3, 4]);

    // Without bias
    let m2 = op_attrs(
        &mut g,
        "ReduceMean",
        &[x, axes],
        DataType::Float32,
        &[2, 3, 1],
        HashMap::from([("keepdims".into(), Attribute::Int(1))]),
    );
    let d2 = op(&mut g, "Sub", &[x, m2], DataType::Float32, &[2, 3, 4]);
    let sq2 = op(&mut g, "Mul", &[d2, d2], DataType::Float32, &[2, 3, 4]);
    let v2 = op_attrs(
        &mut g,
        "ReduceMean",
        &[sq2, axes],
        DataType::Float32,
        &[2, 3, 1],
        HashMap::from([("keepdims".into(), Attribute::Int(1))]),
    );
    let ve2 = op(&mut g, "Add", &[v2, eps], DataType::Float32, &[2, 3, 1]);
    let sd2 = op(&mut g, "Sqrt", &[ve2], DataType::Float32, &[2, 3, 1]);
    let n2 = op(&mut g, "Div", &[d2, sd2], DataType::Float32, &[2, 3, 4]);
    let y2 = op(&mut g, "Mul", &[n2, scale], DataType::Float32, &[2, 3, 4]);

    g.add_output(y1);
    g.add_output(y2);

    let x_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 11.5) * 0.25).collect();
    let x_t = Tensor::from_f32(&[2, 3, 4], &x_vals).unwrap();
    let s_t = Tensor::from_f32(&[4], &[0.5, 1.2, 0.8, 1.5]).unwrap();
    let b_t = Tensor::from_f32(&[4], &[-0.2, 0.1, 0.3, -0.4]).unwrap();
    assert_fusion_parity(
        "LayerNormalization(f32)",
        g,
        &[("x", &x_t), ("scale", &s_t), ("bias", &b_t)],
        "LayerNormalization",
        2,
        1e-5,
    );

    // FP16 upcast-normalize-downcast LayerNorm (`stash_type=1`)
    {
        let mut g16 = Graph::new();
        g16.set_opset_import("", 18);
        let x = g16.create_named_value("x", DataType::Float16, static_shape([2, 3, 4]));
        let scale = g16.create_named_value("scale", DataType::Float16, static_shape([4]));
        let bias = g16.create_named_value("bias", DataType::Float16, static_shape([4]));
        for inp in [x, scale, bias] {
            g16.add_input(inp);
        }
        let eps = f32_init(&mut g16, "eps", &[], &[1e-5]);
        let axes = i64_init(&mut g16, "axes", &[-1]);
        let x_f32 = op_attrs(
            &mut g16,
            "Cast",
            &[x],
            DataType::Float32,
            &[2, 3, 4],
            HashMap::from([("to".into(), Attribute::Int(DataType::Float32 as i64))]),
        );
        let m = op_attrs(
            &mut g16,
            "ReduceMean",
            &[x_f32, axes],
            DataType::Float32,
            &[2, 3, 1],
            HashMap::from([("keepdims".into(), Attribute::Int(1))]),
        );
        let d = op(&mut g16, "Sub", &[x_f32, m], DataType::Float32, &[2, 3, 4]);
        let sq = op(&mut g16, "Mul", &[d, d], DataType::Float32, &[2, 3, 4]);
        let v = op_attrs(
            &mut g16,
            "ReduceMean",
            &[sq, axes],
            DataType::Float32,
            &[2, 3, 1],
            HashMap::from([("keepdims".into(), Attribute::Int(1))]),
        );
        let ve = op(&mut g16, "Add", &[v, eps], DataType::Float32, &[2, 3, 1]);
        let sd = op(&mut g16, "Sqrt", &[ve], DataType::Float32, &[2, 3, 1]);
        let nf = op(&mut g16, "Div", &[d, sd], DataType::Float32, &[2, 3, 4]);
        let n16 = op_attrs(
            &mut g16,
            "Cast",
            &[nf],
            DataType::Float16,
            &[2, 3, 4],
            HashMap::from([("to".into(), Attribute::Int(DataType::Float16 as i64))]),
        );
        let sc = op(
            &mut g16,
            "Mul",
            &[n16, scale],
            DataType::Float16,
            &[2, 3, 4],
        );
        let out = op(&mut g16, "Add", &[sc, bias], DataType::Float16, &[2, 3, 4]);
        g16.add_output(out);

        let x16 = tensor_f16(&[2, 3, 4], &x_vals);
        let s16 = tensor_f16(&[4], &[0.5, 1.2, 0.8, 1.5]);
        let b16 = tensor_f16(&[4], &[-0.2, 0.1, 0.3, -0.4]);
        assert_fusion_parity(
            "LayerNormalization(f16-stash)",
            g16,
            &[("x", &x16), ("scale", &s16), ("bias", &b16)],
            "LayerNormalization",
            1,
            3e-3,
        );
    }
}

// ─── 4. RMSNormalization (FP32 & FP16 stash) ─────────────────────────────────

#[test]
fn parity_rmsnorm_fp32_and_fp16_stash() {
    // FP32 RMSNorm (Div form)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        let w = g.create_named_value("w", DataType::Float32, static_shape([4]));
        g.add_input(x);
        g.add_input(w);
        let two = f32_init(&mut g, "two", &[], &[2.0]);
        let eps = f32_init(&mut g, "eps", &[], &[1e-6]);
        let axes = i64_init(&mut g, "axes", &[-1]);
        let sq = op(&mut g, "Pow", &[x, two], DataType::Float32, &[2, 3, 4]);
        let mean = op_attrs(
            &mut g,
            "ReduceMean",
            &[sq, axes],
            DataType::Float32,
            &[2, 3, 1],
            HashMap::from([("keepdims".into(), Attribute::Int(1))]),
        );
        let ve = op(&mut g, "Add", &[mean, eps], DataType::Float32, &[2, 3, 1]);
        let rms = op(&mut g, "Sqrt", &[ve], DataType::Float32, &[2, 3, 1]);
        let norm = op(&mut g, "Div", &[x, rms], DataType::Float32, &[2, 3, 4]);
        let out = op(&mut g, "Mul", &[norm, w], DataType::Float32, &[2, 3, 4]);
        g.add_output(out);

        let x_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.3).collect();
        let x_t = Tensor::from_f32(&[2, 3, 4], &x_vals).unwrap();
        let w_t = Tensor::from_f32(&[4], &[1.1, 0.9, 1.3, 0.7]).unwrap();
        assert_fusion_parity(
            "RMSNormalization(f32)",
            g,
            &[("x", &x_t), ("w", &w_t)],
            "RMSNormalization",
            1,
            1e-5,
        );
    }

    // FP16 upcast-normalize-downcast RMSNorm (`stash_type=1`)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_named_value("x", DataType::Float16, static_shape([2, 3, 4]));
        let w = g.create_named_value("w", DataType::Float16, static_shape([4]));
        g.add_input(x);
        g.add_input(w);
        let eps = f32_init(&mut g, "eps", &[], &[1e-5]);
        let axes = i64_init(&mut g, "axes", &[-1]);
        let x_f32 = op_attrs(
            &mut g,
            "Cast",
            &[x],
            DataType::Float32,
            &[2, 3, 4],
            HashMap::from([("to".into(), Attribute::Int(DataType::Float32 as i64))]),
        );
        let sq = op(
            &mut g,
            "Mul",
            &[x_f32, x_f32],
            DataType::Float32,
            &[2, 3, 4],
        );
        let mean = op_attrs(
            &mut g,
            "ReduceMean",
            &[sq, axes],
            DataType::Float32,
            &[2, 3, 1],
            HashMap::from([("keepdims".into(), Attribute::Int(1))]),
        );
        let ve = op(&mut g, "Add", &[mean, eps], DataType::Float32, &[2, 3, 1]);
        let rms = op(&mut g, "Sqrt", &[ve], DataType::Float32, &[2, 3, 1]);
        let inv = op(&mut g, "Reciprocal", &[rms], DataType::Float32, &[2, 3, 1]);
        let norm_f32 = op(&mut g, "Mul", &[x_f32, inv], DataType::Float32, &[2, 3, 4]);
        let norm = op_attrs(
            &mut g,
            "Cast",
            &[norm_f32],
            DataType::Float16,
            &[2, 3, 4],
            HashMap::from([("to".into(), Attribute::Int(DataType::Float16 as i64))]),
        );
        let out = op(&mut g, "Mul", &[norm, w], DataType::Float16, &[2, 3, 4]);
        g.add_output(out);

        let x_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.25).collect();
        let x_t = tensor_f16(&[2, 3, 4], &x_vals);
        let w_t = tensor_f16(&[4], &[1.1, 0.9, 1.3, 0.7]);
        assert_fusion_parity(
            "RMSNormalization(f16-stash)",
            g,
            &[("x", &x_t), ("w", &w_t)],
            "RMSNormalization",
            1,
            3e-3,
        );
    }
}

// ─── 5. Attention (4-D SDPA unmasked & masked) ───────────────────────────────

#[test]
fn parity_4d_attention_unmasked_and_masked() {
    for masked in [false, true] {
        let mut g = Graph::new();
        g.set_opset_import("", 17);
        let q = g.create_named_value("Q", DataType::Float32, static_shape([1, 2, 3, 4]));
        let k = g.create_named_value("K", DataType::Float32, static_shape([1, 2, 5, 4]));
        let v = g.create_named_value("V", DataType::Float32, static_shape([1, 2, 5, 4]));
        g.add_input(q);
        g.add_input(k);
        g.add_input(v);

        let scale_c = f32_init(&mut g, "scale_c", &[], &[0.5]);
        let kt = op_attrs(
            &mut g,
            "Transpose",
            &[k],
            DataType::Float32,
            &[1, 2, 4, 5],
            HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
        );
        let scores = op(&mut g, "MatMul", &[q, kt], DataType::Float32, &[1, 2, 3, 5]);
        let scaled = op(
            &mut g,
            "Mul",
            &[scores, scale_c],
            DataType::Float32,
            &[1, 2, 3, 5],
        );
        let sm_in = if masked {
            // Constant causal/finite mask with at least one finite entry per row.
            let mask = f32_init(
                &mut g,
                "mask",
                &[1, 1, 3, 5],
                &[
                    0.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    0.0,
                    0.0,
                    -1.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    0.0,
                    0.0,
                    0.0,
                    -0.5,
                    -10.0,
                ],
            );
            op(
                &mut g,
                "Add",
                &[scaled, mask],
                DataType::Float32,
                &[1, 2, 3, 5],
            )
        } else {
            scaled
        };
        let probs = op_attrs(
            &mut g,
            "Softmax",
            &[sm_in],
            DataType::Float32,
            &[1, 2, 3, 5],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let out = op(
            &mut g,
            "MatMul",
            &[probs, v],
            DataType::Float32,
            &[1, 2, 3, 4],
        );
        g.add_output(out);

        let q_t = Tensor::from_f32(
            &[1, 2, 3, 4],
            &(0..24).map(|i| (i as f32 - 12.0) * 0.1).collect::<Vec<_>>(),
        )
        .unwrap();
        let k_t = Tensor::from_f32(
            &[1, 2, 5, 4],
            &(0..40)
                .map(|i| (i as f32 - 20.0) * 0.08)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let v_t = Tensor::from_f32(
            &[1, 2, 5, 4],
            &(0..40).map(|i| (i as f32) * 0.05 - 1.0).collect::<Vec<_>>(),
        )
        .unwrap();

        let feeds: Vec<(&str, &Tensor)> = vec![("Q", &q_t), ("K", &k_t), ("V", &v_t)];
        assert_fusion_parity(
            &format!("Attention(masked={masked})"),
            g,
            &feeds,
            "Attention",
            1,
            1e-5,
        );
    }
}

// ─── 6. RotaryEmbedding (interleaved=0 full/partial/pos_ids & interleaved=1) ─

#[test]
fn parity_rotary_neox_full_partial_and_position_ids() {
    // (a) Full NeoX RoPE with Gather(cache, position_ids)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
        let cos_t = g.create_named_value("cos_t", DataType::Float32, static_shape([8, 4]));
        let sin_t = g.create_named_value("sin_t", DataType::Float32, static_shape([8, 4]));
        let pos = g.create_named_value("pos", DataType::Int64, static_shape([1, 3]));
        for inp in [x, cos_t, sin_t, pos] {
            g.add_input(inp);
        }
        let cos3 = op_attrs(
            &mut g,
            "Gather",
            &[cos_t, pos],
            DataType::Float32,
            &[1, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(0))]),
        );
        let sin3 = op_attrs(
            &mut g,
            "Gather",
            &[sin_t, pos],
            DataType::Float32,
            &[1, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(0))]),
        );
        let cos_dup = op_attrs(
            &mut g,
            "Concat",
            &[cos3, cos3],
            DataType::Float32,
            &[1, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let sin_dup = op_attrs(
            &mut g,
            "Concat",
            &[sin3, sin3],
            DataType::Float32,
            &[1, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let ax1 = i64_init(&mut g, "ax1", &[1]);
        let cos4 = op(
            &mut g,
            "Unsqueeze",
            &[cos_dup, ax1],
            DataType::Float32,
            &[1, 1, 3, 8],
        );
        let sin4 = op(
            &mut g,
            "Unsqueeze",
            &[sin_dup, ax1],
            DataType::Float32,
            &[1, 1, 3, 8],
        );

        let x1 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
        let x2 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
        let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![x1, x2]);
        split.attributes.insert("axis".into(), Attribute::Int(-1));
        g.insert_node(split);
        let neg_x2 = op(&mut g, "Neg", &[x2], DataType::Float32, &[1, 2, 3, 4]);
        let rot = op_attrs(
            &mut g,
            "Concat",
            &[neg_x2, x1],
            DataType::Float32,
            &[1, 2, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let xc = op(&mut g, "Mul", &[x, cos4], DataType::Float32, &[1, 2, 3, 8]);
        let rs = op(
            &mut g,
            "Mul",
            &[rot, sin4],
            DataType::Float32,
            &[1, 2, 3, 8],
        );
        let y = op(&mut g, "Add", &[xc, rs], DataType::Float32, &[1, 2, 3, 8]);
        g.add_output(y);

        let x_val = Tensor::from_f32(
            &[1, 2, 3, 8],
            &(0..48).map(|i| (i as f32 - 24.0) * 0.1).collect::<Vec<_>>(),
        )
        .unwrap();
        let angles: Vec<f32> = (0..32).map(|i| (i as f32) * 0.17).collect();
        let cos_val =
            Tensor::from_f32(&[8, 4], &angles.iter().map(|a| a.cos()).collect::<Vec<_>>()).unwrap();
        let sin_val =
            Tensor::from_f32(&[8, 4], &angles.iter().map(|a| a.sin()).collect::<Vec<_>>()).unwrap();
        let pos_val = Tensor::from_i64(&[1, 3], &[2, 5, 1]).unwrap();

        assert_fusion_parity(
            "RotaryEmbedding(neox+pos_ids)",
            g,
            &[
                ("x", &x_val),
                ("cos_t", &cos_val),
                ("sin_t", &sin_val),
                ("pos", &pos_val),
            ],
            "RotaryEmbedding",
            1,
            1e-5,
        );
    }

    // (b) Partial NeoX RoPE (rotary_embedding_dim = 4 out of head_dim = 8)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 18);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
        let cos = g.create_named_value("cos", DataType::Float32, static_shape([1, 3, 2]));
        let sin = g.create_named_value("sin", DataType::Float32, static_shape([1, 3, 2]));
        for inp in [x, cos, sin] {
            g.add_input(inp);
        }
        let ax1 = i64_init(&mut g, "ax1", &[1]);
        let cos_dup = op_attrs(
            &mut g,
            "Concat",
            &[cos, cos],
            DataType::Float32,
            &[1, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let sin_dup = op_attrs(
            &mut g,
            "Concat",
            &[sin, sin],
            DataType::Float32,
            &[1, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let cos4 = op(
            &mut g,
            "Unsqueeze",
            &[cos_dup, ax1],
            DataType::Float32,
            &[1, 1, 3, 4],
        );
        let sin4 = op(
            &mut g,
            "Unsqueeze",
            &[sin_dup, ax1],
            DataType::Float32,
            &[1, 1, 3, 4],
        );

        let s0 = i64_init(&mut g, "s0", &[0]);
        let s4 = i64_init(&mut g, "s4", &[4]);
        let s8 = i64_init(&mut g, "s8", &[8]);
        let ax_last = i64_init(&mut g, "ax_last", &[-1]);
        let x_rot = op(
            &mut g,
            "Slice",
            &[x, s0, s4, ax_last],
            DataType::Float32,
            &[1, 2, 3, 4],
        );
        let x_pass = op(
            &mut g,
            "Slice",
            &[x, s4, s8, ax_last],
            DataType::Float32,
            &[1, 2, 3, 4],
        );

        let s2 = i64_init(&mut g, "s2", &[2]);
        let x1 = op(
            &mut g,
            "Slice",
            &[x_rot, s0, s2, ax_last],
            DataType::Float32,
            &[1, 2, 3, 2],
        );
        let x2 = op(
            &mut g,
            "Slice",
            &[x_rot, s2, s4, ax_last],
            DataType::Float32,
            &[1, 2, 3, 2],
        );
        let neg_x2 = op(&mut g, "Neg", &[x2], DataType::Float32, &[1, 2, 3, 2]);
        let rot = op_attrs(
            &mut g,
            "Concat",
            &[neg_x2, x1],
            DataType::Float32,
            &[1, 2, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let xc = op(
            &mut g,
            "Mul",
            &[x_rot, cos4],
            DataType::Float32,
            &[1, 2, 3, 4],
        );
        let rs = op(
            &mut g,
            "Mul",
            &[rot, sin4],
            DataType::Float32,
            &[1, 2, 3, 4],
        );
        let y_rot = op(&mut g, "Add", &[xc, rs], DataType::Float32, &[1, 2, 3, 4]);
        let y = op_attrs(
            &mut g,
            "Concat",
            &[y_rot, x_pass],
            DataType::Float32,
            &[1, 2, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        g.add_output(y);

        let x_val = Tensor::from_f32(
            &[1, 2, 3, 8],
            &(0..48)
                .map(|i| (i as f32 - 20.0) * 0.12)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let angles: Vec<f32> = (0..6).map(|i| (i as f32) * 0.31).collect();
        let cos_val = Tensor::from_f32(
            &[1, 3, 2],
            &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
        )
        .unwrap();
        let sin_val = Tensor::from_f32(
            &[1, 3, 2],
            &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
        )
        .unwrap();

        assert_fusion_parity(
            "RotaryEmbedding(partial-neox)",
            g,
            &[("x", &x_val), ("cos", &cos_val), ("sin", &sin_val)],
            "RotaryEmbedding",
            1,
            1e-5,
        );
    }
}

#[test]
fn parity_rotary_gptj_interleaved() {
    // Interleaved GPT-J via strided even/odd Slice
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
    let cos = g.create_named_value("cos", DataType::Float32, static_shape([1, 3, 4]));
    let sin = g.create_named_value("sin", DataType::Float32, static_shape([1, 3, 4]));
    for inp in [x, cos, sin] {
        g.add_input(inp);
    }
    let ax1 = i64_init(&mut g, "ax1", &[1]);
    let cos4 = op(
        &mut g,
        "Unsqueeze",
        &[cos, ax1],
        DataType::Float32,
        &[1, 1, 3, 4],
    );
    let sin4 = op(
        &mut g,
        "Unsqueeze",
        &[sin, ax1],
        DataType::Float32,
        &[1, 1, 3, 4],
    );

    let s0 = i64_init(&mut g, "s0", &[0]);
    let s1 = i64_init(&mut g, "s1", &[1]);
    let end = i64_init(&mut g, "end", &[8]);
    let ax_last = i64_init(&mut g, "ax_last", &[-1]);
    let step2 = i64_init(&mut g, "step2", &[2]);
    let xe = op(
        &mut g,
        "Slice",
        &[x, s0, end, ax_last, step2],
        DataType::Float32,
        &[1, 2, 3, 4],
    );
    let xo = op(
        &mut g,
        "Slice",
        &[x, s1, end, ax_last, step2],
        DataType::Float32,
        &[1, 2, 3, 4],
    );
    let xec = op(&mut g, "Mul", &[xe, cos4], DataType::Float32, &[1, 2, 3, 4]);
    let xos = op(&mut g, "Mul", &[xo, sin4], DataType::Float32, &[1, 2, 3, 4]);
    let real = op(&mut g, "Sub", &[xec, xos], DataType::Float32, &[1, 2, 3, 4]);
    let xes = op(&mut g, "Mul", &[xe, sin4], DataType::Float32, &[1, 2, 3, 4]);
    let xoc = op(&mut g, "Mul", &[xo, cos4], DataType::Float32, &[1, 2, 3, 4]);
    let imag = op(&mut g, "Add", &[xes, xoc], DataType::Float32, &[1, 2, 3, 4]);
    let ru = op(
        &mut g,
        "Unsqueeze",
        &[real, ax_last],
        DataType::Float32,
        &[1, 2, 3, 4, 1],
    );
    let iu = op(
        &mut g,
        "Unsqueeze",
        &[imag, ax_last],
        DataType::Float32,
        &[1, 2, 3, 4, 1],
    );
    let pairs = op_attrs(
        &mut g,
        "Concat",
        &[ru, iu],
        DataType::Float32,
        &[1, 2, 3, 4, 2],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let out_shape = i64_init(&mut g, "out_shape", &[1, 2, 3, 8]);
    let y = op(
        &mut g,
        "Reshape",
        &[pairs, out_shape],
        DataType::Float32,
        &[1, 2, 3, 8],
    );
    g.add_output(y);

    let x_val = Tensor::from_f32(
        &[1, 2, 3, 8],
        &(0..48).map(|i| (i as f32 - 24.0) * 0.1).collect::<Vec<_>>(),
    )
    .unwrap();
    let angles: Vec<f32> = (0..12).map(|i| (i as f32) * 0.23).collect();
    let cos_val = Tensor::from_f32(
        &[1, 3, 4],
        &angles.iter().map(|a| a.cos()).collect::<Vec<_>>(),
    )
    .unwrap();
    let sin_val = Tensor::from_f32(
        &[1, 3, 4],
        &angles.iter().map(|a| a.sin()).collect::<Vec<_>>(),
    )
    .unwrap();

    assert_fusion_parity(
        "RotaryEmbedding(interleaved=1-slice)",
        g,
        &[("x", &x_val), ("cos", &cos_val), ("sin", &sin_val)],
        "RotaryEmbedding",
        1,
        1e-5,
    );

    // Interleaved GPT-J via Reshape([..., half, 2]) + Split + Concat + Reshape
    {
        let mut g2 = Graph::new();
        g2.set_opset_import("", 18);
        let x = g2.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
        let cos = g2.create_named_value("cos", DataType::Float32, static_shape([1, 3, 4]));
        let sin = g2.create_named_value("sin", DataType::Float32, static_shape([1, 3, 4]));
        for inp in [x, cos, sin] {
            g2.add_input(inp);
        }
        let ax_1_last = i64_init(&mut g2, "ax_1_last", &[1, 4]);
        let cos5 = op(
            &mut g2,
            "Unsqueeze",
            &[cos, ax_1_last],
            DataType::Float32,
            &[1, 1, 3, 4, 1],
        );
        let sin5 = op(
            &mut g2,
            "Unsqueeze",
            &[sin, ax_1_last],
            DataType::Float32,
            &[1, 1, 3, 4, 1],
        );
        let pair_shape = i64_init(&mut g2, "pair_shape", &[1, 2, 3, 4, 2]);
        let x_pairs = op(
            &mut g2,
            "Reshape",
            &[x, pair_shape],
            DataType::Float32,
            &[1, 2, 3, 4, 2],
        );
        let xe = g2.create_value(DataType::Float32, static_shape([1, 2, 3, 4, 1]));
        let xo = g2.create_value(DataType::Float32, static_shape([1, 2, 3, 4, 1]));
        let mut split = Node::new(NodeId(0), "Split", vec![Some(x_pairs)], vec![xe, xo]);
        split.attributes.insert("axis".into(), Attribute::Int(-1));
        g2.insert_node(split);
        let xec = op(
            &mut g2,
            "Mul",
            &[xe, cos5],
            DataType::Float32,
            &[1, 2, 3, 4, 1],
        );
        let xos = op(
            &mut g2,
            "Mul",
            &[xo, sin5],
            DataType::Float32,
            &[1, 2, 3, 4, 1],
        );
        let real = op(
            &mut g2,
            "Sub",
            &[xec, xos],
            DataType::Float32,
            &[1, 2, 3, 4, 1],
        );
        let xes = op(
            &mut g2,
            "Mul",
            &[xe, sin5],
            DataType::Float32,
            &[1, 2, 3, 4, 1],
        );
        let xoc = op(
            &mut g2,
            "Mul",
            &[xo, cos5],
            DataType::Float32,
            &[1, 2, 3, 4, 1],
        );
        let imag = op(
            &mut g2,
            "Add",
            &[xes, xoc],
            DataType::Float32,
            &[1, 2, 3, 4, 1],
        );
        let pairs = op_attrs(
            &mut g2,
            "Concat",
            &[real, imag],
            DataType::Float32,
            &[1, 2, 3, 4, 2],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let out_shape = i64_init(&mut g2, "out_shape", &[1, 2, 3, 8]);
        let y = op(
            &mut g2,
            "Reshape",
            &[pairs, out_shape],
            DataType::Float32,
            &[1, 2, 3, 8],
        );
        g2.add_output(y);

        assert_fusion_parity(
            "RotaryEmbedding(interleaved=1-reshape-split)",
            g2,
            &[("x", &x_val), ("cos", &cos_val), ("sin", &sin_val)],
            "RotaryEmbedding",
            1,
            1e-5,
        );
    }
}

// ─── 7. LinearAttention (linear, gated, delta, gated_delta, Scan) ────────────

fn build_linear_attention_step_graph(with_decay: bool, with_delta: bool) -> Graph {
    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 1, 8]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 1, 8]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 1, 8]));
    let s_prev = g.create_named_value("s_prev", DataType::Float32, static_shape([1, 2, 4, 4]));
    for inp in [q, k, v, s_prev] {
        g.add_input(inp);
    }
    let sh_qkv = i64_init(&mut g, "sh_qkv", &[1, 2, 1, 4]);
    let sh_gb = i64_init(&mut g, "sh_gb", &[1, 2, 1, 1]);
    let sh_out = i64_init(&mut g, "sh_out", &[1, 1, 8]);
    let q4 = op(
        &mut g,
        "Reshape",
        &[q, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let k4 = op(
        &mut g,
        "Reshape",
        &[k, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let v4 = op(
        &mut g,
        "Reshape",
        &[v, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );

    let s_base = if with_decay {
        let g_in = g.create_named_value("g", DataType::Float32, static_shape([1, 1, 2]));
        g.add_input(g_in);
        let g4 = op(
            &mut g,
            "Reshape",
            &[g_in, sh_gb],
            DataType::Float32,
            &[1, 2, 1, 1],
        );
        let decay = op(&mut g, "Exp", &[g4], DataType::Float32, &[1, 2, 1, 1]);
        op(
            &mut g,
            "Mul",
            &[s_prev, decay],
            DataType::Float32,
            &[1, 2, 4, 4],
        )
    } else {
        s_prev
    };

    let rhs_v = if with_delta {
        let beta_in = g.create_named_value("beta", DataType::Float32, static_shape([1, 1, 2]));
        g.add_input(beta_in);
        let beta4 = op(
            &mut g,
            "Reshape",
            &[beta_in, sh_gb],
            DataType::Float32,
            &[1, 2, 1, 1],
        );
        let pred = op(
            &mut g,
            "MatMul",
            &[k4, s_base],
            DataType::Float32,
            &[1, 2, 1, 4],
        );
        let diff = op(&mut g, "Sub", &[v4, pred], DataType::Float32, &[1, 2, 1, 4]);
        op(
            &mut g,
            "Mul",
            &[beta4, diff],
            DataType::Float32,
            &[1, 2, 1, 4],
        )
    } else {
        v4
    };

    let kt = op_attrs(
        &mut g,
        "Transpose",
        &[k4],
        DataType::Float32,
        &[1, 2, 4, 1],
        HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
    );
    let update = op(
        &mut g,
        "MatMul",
        &[kt, rhs_v],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let s_out = op(
        &mut g,
        "Add",
        &[s_base, update],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let y4 = op(
        &mut g,
        "MatMul",
        &[q4, s_out],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let y = op(
        &mut g,
        "Reshape",
        &[y4, sh_out],
        DataType::Float32,
        &[1, 1, 8],
    );
    g.add_output(y);
    g.add_output(s_out);
    g
}

#[test]
fn parity_linear_attention_all_four_update_rules() {
    let q_t = Tensor::from_f32(&[1, 1, 8], &[0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3]).unwrap();
    let k_t = Tensor::from_f32(&[1, 1, 8], &[0.5, 0.2, -0.4, 0.1, 0.3, -0.2, 0.4, 0.2]).unwrap();
    let v_t = Tensor::from_f32(&[1, 1, 8], &[1.0, -0.5, 0.25, 0.75, -1.0, 0.5, 0.2, 0.8]).unwrap();
    let s_t = Tensor::from_f32(
        &[1, 2, 4, 4],
        &(0..32)
            .map(|i| (i as f32 - 16.0) * 0.05)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let g_t = Tensor::from_f32(&[1, 1, 2], &[-0.25, -0.6]).unwrap();
    let b_t = Tensor::from_f32(&[1, 1, 2], &[0.7, 0.4]).unwrap();

    for (name, with_decay, with_delta) in [
        ("linear", false, false),
        ("gated", true, false),
        ("delta", false, true),
        ("gated_delta", true, true),
    ] {
        let graph = build_linear_attention_step_graph(with_decay, with_delta);
        let mut feeds: Vec<(&str, &Tensor)> =
            vec![("q", &q_t), ("k", &k_t), ("v", &v_t), ("s_prev", &s_t)];
        if with_decay {
            feeds.push(("g", &g_t));
        }
        if with_delta {
            feeds.push(("beta", &b_t));
        }
        assert_fusion_parity(
            &format!("LinearAttention({name})"),
            graph,
            &feeds,
            "LinearAttention",
            1,
            1e-5,
        );
    }
}

#[test]
fn parity_linear_attention_scan_multi_step() {
    // Build a multi-step T=3 forward Scan whose body is a gated_delta step.
    let mut body = Graph::new();
    body.set_opset_import("", 21);
    let s_in = body.create_named_value("s_in", DataType::Float32, static_shape([1, 2, 4, 4]));
    let q_t = body.create_named_value("q_t", DataType::Float32, static_shape([1, 8]));
    let k_t = body.create_named_value("k_t", DataType::Float32, static_shape([1, 8]));
    let v_t = body.create_named_value("v_t", DataType::Float32, static_shape([1, 8]));
    let g_t = body.create_named_value("g_t", DataType::Float32, static_shape([1, 2]));
    let b_t = body.create_named_value("b_t", DataType::Float32, static_shape([1, 2]));
    for inp in [s_in, q_t, k_t, v_t, g_t, b_t] {
        body.add_input(inp);
    }
    let sh_qkv = i64_init(&mut body, "sh_qkv", &[1, 2, 1, 4]);
    let sh_gb = i64_init(&mut body, "sh_gb", &[1, 2, 1, 1]);
    let sh_out = i64_init(&mut body, "sh_out", &[1, 8]);
    let q4 = op(
        &mut body,
        "Reshape",
        &[q_t, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let k4 = op(
        &mut body,
        "Reshape",
        &[k_t, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let v4 = op(
        &mut body,
        "Reshape",
        &[v_t, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let g4 = op(
        &mut body,
        "Reshape",
        &[g_t, sh_gb],
        DataType::Float32,
        &[1, 2, 1, 1],
    );
    let b4 = op(
        &mut body,
        "Reshape",
        &[b_t, sh_gb],
        DataType::Float32,
        &[1, 2, 1, 1],
    );
    let decay = op(&mut body, "Exp", &[g4], DataType::Float32, &[1, 2, 1, 1]);
    let s_dec = op(
        &mut body,
        "Mul",
        &[s_in, decay],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let pred = op(
        &mut body,
        "MatMul",
        &[k4, s_dec],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let diff = op(
        &mut body,
        "Sub",
        &[v4, pred],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let delta = op(
        &mut body,
        "Mul",
        &[b4, diff],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let kt = op_attrs(
        &mut body,
        "Transpose",
        &[k4],
        DataType::Float32,
        &[1, 2, 4, 1],
        HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
    );
    let upd = op(
        &mut body,
        "MatMul",
        &[kt, delta],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let s_out = op(
        &mut body,
        "Add",
        &[s_dec, upd],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let y4 = op(
        &mut body,
        "MatMul",
        &[q4, s_out],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let y_t = op(
        &mut body,
        "Reshape",
        &[y4, sh_out],
        DataType::Float32,
        &[1, 8],
    );
    body.add_output(s_out);
    body.add_output(y_t);

    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let past_s = g.create_named_value("past_s", DataType::Float32, static_shape([1, 2, 4, 4]));
    let q_seq = g.create_named_value("q_seq", DataType::Float32, static_shape([1, 3, 8]));
    let k_seq = g.create_named_value("k_seq", DataType::Float32, static_shape([1, 3, 8]));
    let v_seq = g.create_named_value("v_seq", DataType::Float32, static_shape([1, 3, 8]));
    let g_seq = g.create_named_value("g_seq", DataType::Float32, static_shape([1, 3, 2]));
    let b_seq = g.create_named_value("b_seq", DataType::Float32, static_shape([1, 3, 2]));
    for inp in [past_s, q_seq, k_seq, v_seq, g_seq, b_seq] {
        g.add_input(inp);
    }
    let final_s = g.create_named_value("final_s", DataType::Float32, static_shape([1, 2, 4, 4]));
    let y_seq = g.create_named_value("y_seq", DataType::Float32, static_shape([1, 3, 8]));
    g.add_output(y_seq);
    g.add_output(final_s);

    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![
            Some(past_s),
            Some(q_seq),
            Some(k_seq),
            Some(v_seq),
            Some(g_seq),
            Some(b_seq),
        ],
        vec![final_s, y_seq],
    );
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(5));
    scan.attributes.insert(
        "scan_input_axes".into(),
        Attribute::Ints(vec![1, 1, 1, 1, 1]),
    );
    scan.attributes
        .insert("scan_output_axes".into(), Attribute::Ints(vec![1]));
    scan.attributes
        .insert("body".into(), Attribute::Graph(Box::new(body.clone())));
    let scan_id = g.insert_node(scan);
    g.set_subgraph(scan_id, "body", body);

    let past_t = Tensor::from_f32(
        &[1, 2, 4, 4],
        &(0..32)
            .map(|i| (i as f32 - 16.0) * 0.03)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let q_t = Tensor::from_f32(
        &[1, 3, 8],
        &(0..24)
            .map(|i| (i as f32 - 12.0) * 0.08)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let k_t = Tensor::from_f32(
        &[1, 3, 8],
        &(0..24)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let v_t = Tensor::from_f32(
        &[1, 3, 8],
        &(0..24)
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let g_t = Tensor::from_f32(&[1, 3, 2], &[-0.2, -0.5, -0.3, -0.4, -0.1, -0.7]).unwrap();
    let b_t = Tensor::from_f32(&[1, 3, 2], &[0.5, 0.8, 0.3, 0.6, 0.9, 0.2]).unwrap();

    assert_fusion_parity(
        "LinearAttention(Scan-T3)",
        g,
        &[
            ("past_s", &past_t),
            ("q_seq", &q_t),
            ("k_seq", &k_t),
            ("v_seq", &v_t),
            ("g_seq", &g_t),
            ("b_seq", &b_t),
        ],
        "LinearAttention",
        1,
        1e-5,
    );
}

// ─── 8. Negative end-to-end test: escaping intermediate must NOT fuse ────────

#[test]
fn negative_unclosed_intermediate_is_not_falsely_fused() {
    let mut g = Graph::new();
    g.set_opset_import("", 24);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[2, 4]);
    g.add_output(y);
    g.add_output(sig); // escapes as a graph output!

    let x_t = Tensor::from_f32(&[2, 4], &[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]).unwrap();
    assert_fusion_parity(
        "Swish(escaping-sigmoid)",
        g,
        &[("x", &x_t)],
        "Swish",
        0,
        1e-6,
    );
}

// ─── 9. End-to-end regression tests for PR #3596 soundness fixes ─────────────

/// Bugs #1 + #2 end-to-end:
/// - Root opset-11 graph has SiLU whose output is consumed ONLY via lexical
///   capture inside an `If` branch (must NOT be orphaned/deleted by GC).
/// - Inside the `If` branch, opset-11 `Softmax` (default `axis = 1` on rank 3,
///   flattening trailing dims) must keep opset-11 semantics after root bumps to 24.
#[test]
fn parity_subgraph_lexical_capture_and_opset11_softmax_preserved() {
    let mut g = Graph::new();
    g.set_opset_import("", 11);
    let cond = g.create_named_value("cond", DataType::Bool, static_shape([]));
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    g.add_input(cond);
    g.add_input(x);

    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[1, 2, 3]);
    let silu = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[1, 2, 3]);
    g.value_mut(silu).set_name(Some("silu_cap".into()));

    let mut then_g = Graph::new();
    let tx = then_g.create_named_value("silu_cap", DataType::Float32, static_shape([1, 2, 3]));
    // Opset-11 Softmax with default axis=1 (normalizes over 2*3=6 elements, NOT last 3!).
    let t_out = op(&mut then_g, "Softmax", &[tx], DataType::Float32, &[1, 2, 3]);
    then_g.add_output(t_out);

    let mut else_g = Graph::new();
    let ex = else_g.create_named_value("silu_cap", DataType::Float32, static_shape([1, 2, 3]));
    let e_out = op(
        &mut else_g,
        "Identity",
        &[ex],
        DataType::Float32,
        &[1, 2, 3],
    );
    else_g.add_output(e_out);

    let out = g.create_named_value("out", DataType::Float32, static_shape([1, 2, 3]));
    let mut if_node = Node::new(NodeId(0), "If", vec![Some(cond)], vec![out]);
    if_node.attributes.insert(
        "then_branch".into(),
        Attribute::Graph(Box::new(then_g.clone())),
    );
    if_node.attributes.insert(
        "else_branch".into(),
        Attribute::Graph(Box::new(else_g.clone())),
    );
    let if_id = g.insert_node(if_node);
    g.set_subgraph(if_id, "then_branch", then_g);
    g.set_subgraph(if_id, "else_branch", else_g);
    g.add_output(out);

    let cond_t = Tensor::from_raw(DataType::Bool, vec![], &[1u8]).unwrap();
    let x_t = Tensor::from_f32(&[1, 2, 3], &[0.5, -1.0, 2.0, -0.5, 1.5, 0.25]).unwrap();
    assert_fusion_parity(
        "Swish+If(opset11-Softmax)",
        g,
        &[("cond", &cond_t), ("x", &x_t)],
        "Swish",
        1,
        1e-5,
    );
}

/// Bug #5 end-to-end: RoPE with runtime `position_ids` containing `-1` must
/// keep `Gather` (which supports negative indexing) while still fusing to a
/// 3-input `RotaryEmbedding` and matching unfused outputs.
#[test]
fn parity_rotary_negative_runtime_position_ids_keeps_gather() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
    let cos_t = g.create_named_value("cos_t", DataType::Float32, static_shape([8, 4]));
    let sin_t = g.create_named_value("sin_t", DataType::Float32, static_shape([8, 4]));
    let pos = g.create_named_value("pos", DataType::Int64, static_shape([1, 3]));
    for inp in [x, cos_t, sin_t, pos] {
        g.add_input(inp);
    }
    let cos3 = op_attrs(
        &mut g,
        "Gather",
        &[cos_t, pos],
        DataType::Float32,
        &[1, 3, 4],
        HashMap::from([("axis".into(), Attribute::Int(0))]),
    );
    let sin3 = op_attrs(
        &mut g,
        "Gather",
        &[sin_t, pos],
        DataType::Float32,
        &[1, 3, 4],
        HashMap::from([("axis".into(), Attribute::Int(0))]),
    );
    let cos_dup = op_attrs(
        &mut g,
        "Concat",
        &[cos3, cos3],
        DataType::Float32,
        &[1, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let sin_dup = op_attrs(
        &mut g,
        "Concat",
        &[sin3, sin3],
        DataType::Float32,
        &[1, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let ax1 = i64_init(&mut g, "ax1", &[1]);
    let cos4 = op(
        &mut g,
        "Unsqueeze",
        &[cos_dup, ax1],
        DataType::Float32,
        &[1, 1, 3, 8],
    );
    let sin4 = op(
        &mut g,
        "Unsqueeze",
        &[sin_dup, ax1],
        DataType::Float32,
        &[1, 1, 3, 8],
    );
    let x1 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
    let x2 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
    let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![x1, x2]);
    split.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(split);
    let neg_x2 = op(&mut g, "Neg", &[x2], DataType::Float32, &[1, 2, 3, 4]);
    let rot = op_attrs(
        &mut g,
        "Concat",
        &[neg_x2, x1],
        DataType::Float32,
        &[1, 2, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let xc = op(&mut g, "Mul", &[x, cos4], DataType::Float32, &[1, 2, 3, 8]);
    let rs = op(
        &mut g,
        "Mul",
        &[rot, sin4],
        DataType::Float32,
        &[1, 2, 3, 8],
    );
    let y = op(&mut g, "Add", &[xc, rs], DataType::Float32, &[1, 2, 3, 8]);
    g.add_output(y);

    let x_val = Tensor::from_f32(
        &[1, 2, 3, 8],
        &(0..48).map(|i| (i as f32 - 24.0) * 0.1).collect::<Vec<_>>(),
    )
    .unwrap();
    let angles: Vec<f32> = (0..32).map(|i| (i as f32) * 0.17).collect();
    let cos_val =
        Tensor::from_f32(&[8, 4], &angles.iter().map(|a| a.cos()).collect::<Vec<_>>()).unwrap();
    let sin_val =
        Tensor::from_f32(&[8, 4], &angles.iter().map(|a| a.sin()).collect::<Vec<_>>()).unwrap();
    // Negative position index `-1` is valid for ONNX Gather!
    let pos_val = Tensor::from_i64(&[1, 3], &[-1, 0, -2]).unwrap();

    assert_fusion_parity(
        "RotaryEmbedding(negative-runtime-pos)",
        g,
        &[
            ("x", &x_val),
            ("cos_t", &cos_val),
            ("sin_t", &sin_val),
            ("pos", &pos_val),
        ],
        "RotaryEmbedding",
        1,
        1e-5,
    );
}

/// Bug #7 end-to-end: Runtime additive mask fed an all-`-inf` row must NOT be
/// fused into standard `Attention` (which would turn Softmax's `NaN` into `0`).
#[test]
fn parity_runtime_all_neg_inf_mask_preserves_softmax_nan() {
    let mut g = Graph::new();
    g.set_opset_import("", 24);
    let q = g.create_named_value("Q", DataType::Float32, static_shape([1, 1, 2, 4]));
    let k = g.create_named_value("K", DataType::Float32, static_shape([1, 1, 3, 4]));
    let v = g.create_named_value("V", DataType::Float32, static_shape([1, 1, 3, 4]));
    let mask = g.create_named_value("mask", DataType::Float32, static_shape([1, 1, 2, 3]));
    for inp in [q, k, v, mask] {
        g.add_input(inp);
    }
    let scale_c = f32_init(&mut g, "scale_c", &[], &[0.5]);
    let kt = op_attrs(
        &mut g,
        "Transpose",
        &[k],
        DataType::Float32,
        &[1, 1, 4, 3],
        HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
    );
    let scores = op(&mut g, "MatMul", &[q, kt], DataType::Float32, &[1, 1, 2, 3]);
    let scaled = op(
        &mut g,
        "Mul",
        &[scores, scale_c],
        DataType::Float32,
        &[1, 1, 2, 3],
    );
    let masked = op(
        &mut g,
        "Add",
        &[scaled, mask],
        DataType::Float32,
        &[1, 1, 2, 3],
    );
    let probs = op_attrs(
        &mut g,
        "Softmax",
        &[masked],
        DataType::Float32,
        &[1, 1, 2, 3],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let out = op(
        &mut g,
        "MatMul",
        &[probs, v],
        DataType::Float32,
        &[1, 1, 2, 4],
    );
    g.add_output(out);

    let q_t = Tensor::from_f32(&[1, 1, 2, 4], &[0.1; 8]).unwrap();
    let k_t = Tensor::from_f32(&[1, 1, 3, 4], &[0.2; 12]).unwrap();
    let v_t = Tensor::from_f32(&[1, 1, 3, 4], &[1.0; 12]).unwrap();
    let m_t = Tensor::from_f32(
        &[1, 1, 2, 3],
        &[
            0.0,
            0.0,
            0.0,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
    )
    .unwrap();

    let mut session = InferenceSession::from_graph(g).expect("build session");
    assert_eq!(count_std_op(session.graph(), "Attention"), 0);
    let outs = session
        .run(&[("Q", &q_t), ("K", &k_t), ("V", &v_t), ("mask", &m_t)])
        .expect("run");
    let vals = outs[0].to_vec_f32();
    assert!(vals[..4].iter().all(|v| v.is_finite()));
    assert!(
        vals[4..].iter().all(|v| v.is_nan()),
        "all--inf row must remain NaN, got {:?}",
        &vals[4..]
    );
}

/// Bug #8 end-to-end: Mixed-precision FP16 X + native FP32 scale RMSNorm keeps
/// the trailing Cast so output dtype stays Float16 and matches unfused.
#[test]
fn parity_mixed_precision_rmsnorm_fp32_scale_keeps_fp16_output() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", DataType::Float16, static_shape([2, 3, 4]));
    let w_f32 = g.create_named_value("w_f32", DataType::Float32, static_shape([4]));
    g.add_input(x);
    g.add_input(w_f32);
    let eps = f32_init(&mut g, "eps", &[], &[1e-5]);
    let axes = i64_init(&mut g, "axes", &[-1]);
    let x_f32 = op_attrs(
        &mut g,
        "Cast",
        &[x],
        DataType::Float32,
        &[2, 3, 4],
        HashMap::from([("to".into(), Attribute::Int(DataType::Float32 as i64))]),
    );
    let sq = op(
        &mut g,
        "Mul",
        &[x_f32, x_f32],
        DataType::Float32,
        &[2, 3, 4],
    );
    let mean = op_attrs(
        &mut g,
        "ReduceMean",
        &[sq, axes],
        DataType::Float32,
        &[2, 3, 1],
        HashMap::from([("keepdims".into(), Attribute::Int(1))]),
    );
    let ve = op(&mut g, "Add", &[mean, eps], DataType::Float32, &[2, 3, 1]);
    let rms = op(&mut g, "Sqrt", &[ve], DataType::Float32, &[2, 3, 1]);
    let norm_f32 = op(&mut g, "Div", &[x_f32, rms], DataType::Float32, &[2, 3, 4]);
    let scaled_f32 = op(
        &mut g,
        "Mul",
        &[norm_f32, w_f32],
        DataType::Float32,
        &[2, 3, 4],
    );
    let out = op_attrs(
        &mut g,
        "Cast",
        &[scaled_f32],
        DataType::Float16,
        &[2, 3, 4],
        HashMap::from([("to".into(), Attribute::Int(DataType::Float16 as i64))]),
    );
    g.add_output(out);

    let x_vals: Vec<f32> = (0..24).map(|i| (i as f32 - 10.0) * 0.25).collect();
    let x_t = tensor_f16(&[2, 3, 4], &x_vals);
    let w_t = Tensor::from_f32(&[4], &[1.1, 0.9, 1.3, 0.7]).unwrap();
    assert_fusion_parity(
        "RMSNormalization(f16-x,f32-scale)",
        g,
        &[("x", &x_t), ("w_f32", &w_t)],
        "RMSNormalization",
        1,
        3e-3,
    );
}

#[test]
fn native_narrow_fused_matmul_scales_before_output_rounding() {
    for (dtype, [left, right], alpha, expected) in [
        (DataType::Float16, [49984., 2.], 0.50024, 49984.),
        (DataType::BFloat16, [1.0078125, 1.5], 0.75, 1.1328125),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import("", 13);
        graph.set_opset_import("com.microsoft", 1);
        let [a, b, y] =
            ["a", "b", "y"].map(|name| graph.create_named_value(name, dtype, static_shape([1, 1])));
        graph.set_inputs(vec![a, b]);
        graph.set_outputs(vec![y]);
        let mut node = Node::new(NodeId(0), "FusedMatMul", vec![Some(a), Some(b)], vec![y]);
        node.set_domain("com.microsoft");
        node.attributes
            .insert("alpha".into(), Attribute::Float(alpha));
        graph.insert_node(node);
        let encode = |value| match dtype {
            DataType::Float16 => f16::from_f32(value).to_le_bytes(),
            DataType::BFloat16 => half::bf16::from_f32(value).to_le_bytes(),
            _ => unreachable!(),
        };
        let left = Tensor::from_raw(dtype, vec![1, 1], &encode(left)).unwrap();
        let right = Tensor::from_raw(dtype, vec![1, 1], &encode(right)).unwrap();
        let result = InferenceSession::from_graph(graph)
            .unwrap()
            .run(&[("a", &left), ("b", &right)])
            .unwrap();
        assert_eq!(result[0].dtype, dtype);
        assert_eq!(result[0].as_bytes(), encode(expected));
    }
}

/// Bug #10 end-to-end: Exporting EPContext on an opset-17 graph containing SiLU
/// with default optimization must succeed without mixed-node-version failures.
#[test]
fn ep_context_export_succeeds_on_opset17_graph_with_silu() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let r = op(&mut g, "Relu", &[x], DataType::Float32, &[2, 4]);
    let sig = op(&mut g, "Sigmoid", &[r], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[r, sig], DataType::Float32, &[2, 4]);
    g.add_output(y);

    let bytes = encode_model(&Model::new(&g)).expect("encode opset-17 SiLU model");
    let temp = std::env::temp_dir().join(format!(
        "nxrt_epctx_opset17_silu_{}.onnx",
        std::process::id()
    ));
    let temp_str = temp.to_string_lossy().into_owned();

    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .option("ep.context_enable", "1")
        .option("ep.context_file_path", &temp_str)
        .build()
        .expect("build session with ep.context_enable=1");

    let exported = session
        .export_ep_context(std::path::Path::new("model.onnx"), &[])
        .expect("export_ep_context must succeed without mixed node versions");
    assert_eq!(exported, temp);
    assert!(temp.exists());
    let _ = std::fs::remove_file(&temp);
}

/// Re-review #1 end-to-end: On an opset-29 graph containing SiLU, fusion emits
/// standard `Swish` with `node.version == None`, and EPContext export succeeds.
#[test]
fn ep_context_export_succeeds_on_opset29_graph_with_silu() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let r = op(&mut g, "Relu", &[x], DataType::Float32, &[2, 4]);
    let sig = op(&mut g, "Sigmoid", &[r], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[r, sig], DataType::Float32, &[2, 4]);
    g.add_output(y);

    let bytes = encode_model(&Model::new(&g)).expect("encode opset-29 SiLU model");
    let temp = std::env::temp_dir().join(format!(
        "nxrt_epctx_opset29_silu_{}.onnx",
        std::process::id()
    ));
    let temp_str = temp.to_string_lossy().into_owned();

    let session = InferenceSession::builder()
        .model_bytes(bytes)
        .option("ep.context_enable", "1")
        .option("ep.context_file_path", &temp_str)
        .build()
        .expect("build opset-29 session with ep.context_enable=1");

    assert_eq!(count_std_op(session.graph(), "Swish"), 1);
    let swish = session
        .graph()
        .nodes()
        .values()
        .find(|n| n.op_type == "Swish")
        .unwrap();
    assert_eq!(swish.version, None);

    let exported = session
        .export_ep_context(std::path::Path::new("model29.onnx"), &[])
        .expect("export_ep_context must succeed on opset-29 graph with fused Swish");
    assert_eq!(exported, temp);
    assert!(temp.exists());
    let _ = std::fs::remove_file(&temp);
}

/// Re-review #3 end-to-end: A `Scan` whose body returns `[B, H, 1, d_v]`
/// (outer `Scan` output 5-D `[B, T, H, 1, d_v]`) collapses into
/// `LinearAttention` + `Reshape`, preserving exact 5-D output rank and parity.
#[test]
fn parity_linear_attention_scan_preserves_5d_body_output_rank() {
    let mut body = Graph::new();
    body.set_opset_import("", 21);
    let s_in = body.create_named_value("s_in", DataType::Float32, static_shape([1, 2, 4, 4]));
    let q_t = body.create_named_value("q_t", DataType::Float32, static_shape([1, 8]));
    let k_t = body.create_named_value("k_t", DataType::Float32, static_shape([1, 8]));
    let v_t = body.create_named_value("v_t", DataType::Float32, static_shape([1, 8]));
    for inp in [s_in, q_t, k_t, v_t] {
        body.add_input(inp);
    }
    let sh_qkv = i64_init(&mut body, "sh_qkv", &[1, 2, 1, 4]);
    let q4 = op(
        &mut body,
        "Reshape",
        &[q_t, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let k4 = op(
        &mut body,
        "Reshape",
        &[k_t, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let v4 = op(
        &mut body,
        "Reshape",
        &[v_t, sh_qkv],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let kt = op_attrs(
        &mut body,
        "Transpose",
        &[k4],
        DataType::Float32,
        &[1, 2, 4, 1],
        HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
    );
    let upd = op(
        &mut body,
        "MatMul",
        &[kt, v4],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let s_out = op(
        &mut body,
        "Add",
        &[s_in, upd],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    // Body returns 4-D `[B, H, 1, d_v]` directly (NO Reshape to `[B, H*d_v]`).
    let y4 = op(
        &mut body,
        "MatMul",
        &[q4, s_out],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    body.add_output(s_out);
    body.add_output(y4);

    let mut g = Graph::new();
    g.set_opset_import("", 21);
    let past_s = g.create_named_value("past_s", DataType::Float32, static_shape([1, 2, 4, 4]));
    let q_seq = g.create_named_value("q_seq", DataType::Float32, static_shape([1, 3, 8]));
    let k_seq = g.create_named_value("k_seq", DataType::Float32, static_shape([1, 3, 8]));
    let v_seq = g.create_named_value("v_seq", DataType::Float32, static_shape([1, 3, 8]));
    for inp in [past_s, q_seq, k_seq, v_seq] {
        g.add_input(inp);
    }
    let final_s = g.create_named_value("final_s", DataType::Float32, static_shape([1, 2, 4, 4]));
    // Outer Scan stacks axis 1 -> 5-D `[B=1, T=3, H=2, 1, d_v=4]`!
    let y_seq = g.create_named_value("y_seq", DataType::Float32, static_shape([1, 3, 2, 1, 4]));
    g.add_output(y_seq);
    g.add_output(final_s);

    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        vec![Some(past_s), Some(q_seq), Some(k_seq), Some(v_seq)],
        vec![final_s, y_seq],
    );
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(3));
    scan.attributes
        .insert("scan_input_axes".into(), Attribute::Ints(vec![1, 1, 1]));
    scan.attributes
        .insert("scan_output_axes".into(), Attribute::Ints(vec![1]));
    scan.attributes
        .insert("body".into(), Attribute::Graph(Box::new(body.clone())));
    let scan_id = g.insert_node(scan);
    g.set_subgraph(scan_id, "body", body);

    let past_t = Tensor::from_f32(
        &[1, 2, 4, 4],
        &(0..32)
            .map(|i| (i as f32 - 16.0) * 0.03)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let q_t = Tensor::from_f32(
        &[1, 3, 8],
        &(0..24)
            .map(|i| (i as f32 - 12.0) * 0.08)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let k_t = Tensor::from_f32(
        &[1, 3, 8],
        &(0..24)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.1)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let v_t = Tensor::from_f32(
        &[1, 3, 8],
        &(0..24)
            .map(|i| ((i * 5 % 13) as f32 - 6.0) * 0.1)
            .collect::<Vec<_>>(),
    )
    .unwrap();

    assert_fusion_parity(
        "LinearAttention(Scan-5D-output)",
        g,
        &[
            ("past_s", &past_t),
            ("q_seq", &q_t),
            ("k_seq", &k_t),
            ("v_seq", &v_t),
        ],
        "LinearAttention",
        1,
        1e-5,
    );
}

/// Re-review #4 end-to-end: An `If` branch with an opset-11 rank-3 `Softmax`
/// (default `axis=1`, normalizing over all 6 elements so sum == 1.0, NOT 2.0)
/// keeps exact opset-11 semantics after an unrelated root SiLU fusion bumps
/// the root opset from 11 to 24.
#[test]
fn parity_unrelated_root_silu_preserves_if_branch_opset11_softmax_semantics() {
    let mut g = Graph::new();
    g.set_opset_import("", 11);
    let cond = g.create_named_value("cond", DataType::Bool, static_shape([]));
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    let z = g.create_named_value("z", DataType::Float32, static_shape([2, 4]));
    g.add_input(cond);
    g.add_input(x);
    g.add_input(z);

    // Unrelated root SiLU forces opset bump 11 -> 24.
    let sig = op(&mut g, "Sigmoid", &[z], DataType::Float32, &[2, 4]);
    let silu_out = op(&mut g, "Mul", &[z, sig], DataType::Float32, &[2, 4]);

    // Explicitly scoped `then_branch` with opset 11 Softmax on rank-3 input `x`.
    let mut then_g = Graph::new();
    then_g.set_opset_import("", 11);
    let tx = then_g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    let t_sm = op_attrs(
        &mut then_g,
        "Softmax",
        &[tx],
        DataType::Float32,
        &[1, 2, 3],
        HashMap::from([("axis".into(), Attribute::Int(1))]),
    );
    then_g.add_output(t_sm);

    let mut else_g = Graph::new();
    else_g.set_opset_import("", 11);
    let ex = else_g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    let e_out = op(
        &mut else_g,
        "Identity",
        &[ex],
        DataType::Float32,
        &[1, 2, 3],
    );
    else_g.add_output(e_out);

    let if_out = g.create_named_value("if_out", DataType::Float32, static_shape([1, 2, 3]));
    let mut if_node = Node::new(NodeId(0), "If", vec![Some(cond)], vec![if_out]);
    if_node.attributes.insert(
        "then_branch".into(),
        Attribute::Graph(Box::new(then_g.clone())),
    );
    if_node.attributes.insert(
        "else_branch".into(),
        Attribute::Graph(Box::new(else_g.clone())),
    );
    let if_id = g.insert_node(if_node);
    g.set_subgraph(if_id, "then_branch", then_g);
    g.set_subgraph(if_id, "else_branch", else_g);
    g.add_output(if_out);
    g.add_output(silu_out);

    let cond_t = Tensor::from_raw(DataType::Bool, vec![], &[1u8]).unwrap();
    let x_t = Tensor::from_f32(&[1, 2, 3], &[0.5, -1.0, 2.0, -0.5, 1.5, 0.25]).unwrap();
    let z_t = Tensor::from_f32(&[2, 4], &[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0]).unwrap();
    assert_fusion_parity(
        "UnrelatedSiLU+If(explicit-opset11-Softmax)",
        g.clone(),
        &[("cond", &cond_t), ("x", &x_t), ("z", &z_t)],
        "Swish",
        1,
        1e-5,
    );

    // Explicitly verify opset-11 flattened Softmax semantics (sum over all 6 elements == 1.0,
    // NOT opset-13 axis=1 column-wise sum == 3.0!).
    let mut session = InferenceSession::from_graph(g).expect("build session");
    let outs = session
        .run(&[("cond", &cond_t), ("x", &x_t), ("z", &z_t)])
        .expect("run");
    let total_sum: f32 = outs[0].to_vec_f32().into_iter().sum();
    assert!(
        (total_sum - 1.0).abs() < 1e-5,
        "opset-11 Softmax(axis=1) on [1,2,3] must sum to 1.0 across all 6 elements, got {total_sum}"
    );
}
