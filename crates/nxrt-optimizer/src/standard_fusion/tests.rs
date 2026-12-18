use super::*;
use crate::{run_passes, standard_fusion_passes};
use nxrt_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};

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

fn count_op(g: &Graph, op_type: &str) -> usize {
    g.nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == op_type)
        .count()
}

// ─── Swish ───────────────────────────────────────────────────────────────────

#[test]
fn fuses_silu_and_swish_alpha() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[2, 4]);
    let y1 = op(&mut g, "Mul", &[sig, x], DataType::Float32, &[2, 4]);

    let alpha = f32_init(&mut g, "alpha", &[], &[1.702]);
    let scaled = op(&mut g, "Mul", &[x, alpha], DataType::Float32, &[2, 4]);
    let sig2 = op(&mut g, "Sigmoid", &[scaled], DataType::Float32, &[2, 4]);
    let y2 = op(&mut g, "Mul", &[x, sig2], DataType::Float32, &[2, 4]);
    g.add_output(y1);
    g.add_output(y2);

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "Swish"), 2);
    assert_eq!(count_op(&g, "Sigmoid"), 0);
    assert_eq!(count_op(&g, "Mul"), 0);
    assert_eq!(g.opset_imports().get("").copied(), Some(24));
    let n2 = g.node(g.value(y2).producer().unwrap());
    assert_eq!(n2.attr("alpha").and_then(Attribute::as_float), Some(1.702));
}

#[test]
fn narrow_silu_keeps_the_sigmoid_store_at_opset_24() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        let x = g.create_named_value("x", dtype, static_shape([2, 4]));
        g.add_input(x);
        let sig = op(&mut g, "Sigmoid", &[x], dtype, &[2, 4]);
        let y = op(&mut g, "Mul", &[x, sig], dtype, &[2, 4]);
        g.add_output(y);

        StandardOpFusion::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(count_op(&g, "Swish"), 0);
        assert_eq!(count_op(&g, "Sigmoid"), 1);
        assert_eq!(
            g.node(g.value(y).producer().unwrap()).inputs(),
            [Some(x), Some(sig)]
        );
    }
}

#[test]
fn rejects_swish_when_sigmoid_escapes() {
    let mut g = Graph::new();
    g.set_opset_import("", 24);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[2, 4]);
    g.add_output(y);
    g.add_output(sig);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();

    assert_eq!(count_op(&g, "Swish"), 0);
    assert_eq!(count_op(&g, "Sigmoid"), 1);
}

// ─── Gelu ────────────────────────────────────────────────────────────────────

#[test]
fn fuses_exact_and_tanh_gelu() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);

    // Exact Erf GELU: 0.5 * (x * (1 + Erf(x / sqrt(2))))
    let sqrt2 = f32_init(&mut g, "sqrt2", &[], &[std::f32::consts::SQRT_2]);
    let one = f32_init(&mut g, "one", &[], &[1.0]);
    let half = f32_init(&mut g, "half", &[], &[0.5]);
    let inner = op(&mut g, "Div", &[x, sqrt2], DataType::Float32, &[2, 4]);
    let erf = op(&mut g, "Erf", &[inner], DataType::Float32, &[2, 4]);
    let p1 = op(&mut g, "Add", &[erf, one], DataType::Float32, &[2, 4]);
    let mid = op(&mut g, "Mul", &[x, p1], DataType::Float32, &[2, 4]);
    let y_exact = op(&mut g, "Mul", &[mid, half], DataType::Float32, &[2, 4]);

    // Tanh GELU: (0.5 * x) * (1 + Tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    let three = f32_init(&mut g, "three", &[], &[3.0]);
    let c = f32_init(&mut g, "c", &[], &[0.044715]);
    let k = f32_init(&mut g, "k", &[], &[0.797_884_6]);
    let x3 = op(&mut g, "Pow", &[x, three], DataType::Float32, &[2, 4]);
    let cx3 = op(&mut g, "Mul", &[c, x3], DataType::Float32, &[2, 4]);
    let poly = op(&mut g, "Add", &[x, cx3], DataType::Float32, &[2, 4]);
    let arg = op(&mut g, "Mul", &[k, poly], DataType::Float32, &[2, 4]);
    let t = op(&mut g, "Tanh", &[arg], DataType::Float32, &[2, 4]);
    let tp1 = op(&mut g, "Add", &[one, t], DataType::Float32, &[2, 4]);
    let hx = op(&mut g, "Mul", &[half, x], DataType::Float32, &[2, 4]);
    let y_tanh = op(&mut g, "Mul", &[hx, tp1], DataType::Float32, &[2, 4]);

    g.add_output(y_exact);
    g.add_output(y_tanh);

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "Gelu"), 2);
    assert_eq!(g.num_nodes(), 2);
    let exact_node = g.node(g.value(y_exact).producer().unwrap());
    assert!(exact_node.attr("approximate").is_none());
    let tanh_node = g.node(g.value(y_tanh).producer().unwrap());
    assert_eq!(
        tanh_node.attr("approximate").and_then(Attribute::as_str),
        Some("tanh")
    );
    assert_eq!(g.opset_imports().get("").copied(), Some(20));
}

#[test]
fn rejects_tanh_gelu_with_wrong_constant() {
    let mut g = Graph::new();
    g.set_opset_import("", 20);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let three = f32_init(&mut g, "three", &[], &[3.0]);
    let bad_c = f32_init(&mut g, "bad_c", &[], &[0.05]); // wrong cubic coeff
    let k = f32_init(&mut g, "k", &[], &[0.797_884_6]);
    let one = f32_init(&mut g, "one", &[], &[1.0]);
    let half = f32_init(&mut g, "half", &[], &[0.5]);
    let x3 = op(&mut g, "Pow", &[x, three], DataType::Float32, &[2, 4]);
    let cx3 = op(&mut g, "Mul", &[bad_c, x3], DataType::Float32, &[2, 4]);
    let poly = op(&mut g, "Add", &[x, cx3], DataType::Float32, &[2, 4]);
    let arg = op(&mut g, "Mul", &[k, poly], DataType::Float32, &[2, 4]);
    let t = op(&mut g, "Tanh", &[arg], DataType::Float32, &[2, 4]);
    let tp1 = op(&mut g, "Add", &[one, t], DataType::Float32, &[2, 4]);
    let hx = op(&mut g, "Mul", &[half, x], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[hx, tp1], DataType::Float32, &[2, 4]);
    g.add_output(y);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();
    assert_eq!(count_op(&g, "Gelu"), 0);
}

// ─── RMSNormalization & LayerNormalization ───────────────────────────────────

#[test]
fn fuses_rmsnorm_fp32_and_fp16_cast_stash() {
    // FP16 upcast-normalize-downcast RMSNorm
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", DataType::Float16, static_shape([2, 3, 4]));
    let w = g.create_named_value("w", DataType::Float16, static_shape([4]));
    g.add_input(x);
    g.add_input(w);
    let eps = f32_init(&mut g, "eps", &[], &[1e-6]);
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RMSNormalization"), 1);
    assert_eq!(g.num_nodes(), 1);
    assert_eq!(g.opset_imports().get("").copied(), Some(23));
    let n = g.node(g.value(out).producer().unwrap());
    assert_eq!(n.inputs(), &[Some(x), Some(w)]);
    assert_eq!(n.attr("axis").and_then(Attribute::as_int), Some(-1));
    assert_eq!(n.attr("stash_type").and_then(Attribute::as_int), Some(1));
    assert!((n.attr("epsilon").and_then(Attribute::as_float).unwrap() - 1e-6).abs() < 1e-9);
}

#[test]
fn rejects_rmsnorm_on_non_suffix_axis() {
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
    let w = g.create_named_value("w", DataType::Float32, static_shape([4]));
    g.add_input(x);
    g.add_input(w);
    let eps = f32_init(&mut g, "eps", &[], &[1e-5]);
    let axes = i64_init(&mut g, "axes", &[1]); // middle axis, NOT a suffix!
    let sq = op(&mut g, "Mul", &[x, x], DataType::Float32, &[2, 3, 4]);
    let mean = op_attrs(
        &mut g,
        "ReduceMean",
        &[sq, axes],
        DataType::Float32,
        &[2, 1, 4],
        HashMap::from([("keepdims".into(), Attribute::Int(1))]),
    );
    let ve = op(&mut g, "Add", &[mean, eps], DataType::Float32, &[2, 1, 4]);
    let rms = op(&mut g, "Sqrt", &[ve], DataType::Float32, &[2, 1, 4]);
    let norm = op(&mut g, "Div", &[x, rms], DataType::Float32, &[2, 3, 4]);
    let out = op(&mut g, "Mul", &[norm, w], DataType::Float32, &[2, 3, 4]);
    g.add_output(out);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();
    assert_eq!(count_op(&g, "RMSNormalization"), 0);
}

// ─── Attention ───────────────────────────────────────────────────────────────

#[test]
fn fuses_4d_sdpa_and_rejects_invalid_mask_or_3d() {
    let mut g = Graph::new();
    g.set_opset_import("", 17);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 3, 4]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 5, 4]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 5, 4]));
    for inp in [q, k, v] {
        g.add_input(inp);
    }
    // Constant causal/finite additive mask with at least one finite entry per row.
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
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            0.0,
            0.0,
            0.0,
            -1.0,
            f32::NEG_INFINITY,
        ],
    );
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
    let masked = op(
        &mut g,
        "Add",
        &[scaled, mask],
        DataType::Float32,
        &[1, 2, 3, 5],
    );
    let probs = op_attrs(
        &mut g,
        "Softmax",
        &[masked],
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "Attention"), 1);
    assert_eq!(g.num_nodes(), 1);
    assert_eq!(g.opset_imports().get("").copied(), Some(24));
    let attn = g.node(g.value(out).producer().unwrap());
    assert_eq!(attn.inputs(), &[Some(q), Some(k), Some(v), Some(mask)]);
    assert_eq!(attn.attr("scale").and_then(Attribute::as_float), Some(0.5));
}

#[test]
fn rejects_attention_with_negative_scale_or_size1_last_mask_dim() {
    let mut g = Graph::new();
    g.set_opset_import("", 24);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 3, 4]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 5, 4]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 5, 4]));
    // Trailing dim = 1 < S_k = 5: Attention would pad j>=1 with -inf instead of broadcasting!
    let bad_mask = g.create_named_value("bad_mask", DataType::Float32, static_shape([1, 1, 3, 1]));
    for inp in [q, k, v, bad_mask] {
        g.add_input(inp);
    }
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
    let masked = op(
        &mut g,
        "Add",
        &[scaled, bad_mask],
        DataType::Float32,
        &[1, 2, 3, 5],
    );
    let probs = op_attrs(
        &mut g,
        "Softmax",
        &[masked],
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

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();
    assert_eq!(count_op(&g, "Attention"), 0);
}

// ─── RotaryEmbedding ─────────────────────────────────────────────────────────

#[test]
fn fuses_rotary_neox_shared_q_k_with_position_ids_and_cleans_adapters() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 3, 8]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 3, 8]));
    let cos_table = g.create_named_value("cos_table", DataType::Float32, static_shape([16, 4]));
    let sin_table = g.create_named_value("sin_table", DataType::Float32, static_shape([16, 4]));
    // Provably nonnegative position_ids (cast from Uint32) with equal table shapes -> folds Gather!
    let pos_u32 = g.create_named_value("pos_u32", DataType::Uint32, static_shape([1, 3]));
    for inp in [q, k, cos_table, sin_table, pos_u32] {
        g.add_input(inp);
    }
    let pos_ids = op_attrs(
        &mut g,
        "Cast",
        &[pos_u32],
        DataType::Int64,
        &[1, 3],
        HashMap::from([("to".into(), Attribute::Int(DataType::Int64 as i64))]),
    );

    let cos_3d = op_attrs(
        &mut g,
        "Gather",
        &[cos_table, pos_ids],
        DataType::Float32,
        &[1, 3, 4],
        HashMap::from([("axis".into(), Attribute::Int(0))]),
    );
    let sin_3d = op_attrs(
        &mut g,
        "Gather",
        &[sin_table, pos_ids],
        DataType::Float32,
        &[1, 3, 4],
        HashMap::from([("axis".into(), Attribute::Int(0))]),
    );
    let cos_dup = op_attrs(
        &mut g,
        "Concat",
        &[cos_3d, cos_3d],
        DataType::Float32,
        &[1, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let sin_dup = op_attrs(
        &mut g,
        "Concat",
        &[sin_3d, sin_3d],
        DataType::Float32,
        &[1, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let ax1 = i64_init(&mut g, "ax1", &[1]);
    let cos_4d = op(
        &mut g,
        "Unsqueeze",
        &[cos_dup, ax1],
        DataType::Float32,
        &[1, 1, 3, 8],
    );
    let sin_4d = op(
        &mut g,
        "Unsqueeze",
        &[sin_dup, ax1],
        DataType::Float32,
        &[1, 1, 3, 8],
    );

    let build_rope = |g: &mut Graph, x: ValueId| -> ValueId {
        let x1 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
        let x2 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 4]));
        let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![x1, x2]);
        split.attributes.insert("axis".into(), Attribute::Int(-1));
        g.insert_node(split);
        let neg_x2 = op(g, "Neg", &[x2], DataType::Float32, &[1, 2, 3, 4]);
        let rot = op_attrs(
            g,
            "Concat",
            &[neg_x2, x1],
            DataType::Float32,
            &[1, 2, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let xc = op(g, "Mul", &[x, cos_4d], DataType::Float32, &[1, 2, 3, 8]);
        let rs = op(g, "Mul", &[rot, sin_4d], DataType::Float32, &[1, 2, 3, 8]);
        op(g, "Add", &[xc, rs], DataType::Float32, &[1, 2, 3, 8])
    };
    let q_out = build_rope(&mut g, q);
    let k_out = build_rope(&mut g, k);
    g.add_output(q_out);
    g.add_output(k_out);

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RotaryEmbedding"), 2);
    // Shared Gather/Concat/Unsqueeze became dead after both Q and K fused (Cast + 2 RotaryEmbedding remain)!
    assert_eq!(g.num_nodes(), 3);
    assert_eq!(g.opset_imports().get("").copied(), Some(23));
    let q_node = g.node(g.value(q_out).producer().unwrap());
    assert_eq!(
        q_node.inputs(),
        &[Some(q), Some(cos_table), Some(sin_table), Some(pos_ids)]
    );
}

#[test]
fn fuses_rotary_gptj_interleaved_slice() {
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
    let out = op(
        &mut g,
        "Reshape",
        &[pairs, out_shape],
        DataType::Float32,
        &[1, 2, 3, 8],
    );
    g.add_output(out);

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RotaryEmbedding"), 1);
    assert_eq!(g.num_nodes(), 1);
    let n = g.node(g.value(out).producer().unwrap());
    assert_eq!(n.inputs(), &[Some(x), Some(cos), Some(sin)]);
    assert_eq!(n.attr("interleaved").and_then(Attribute::as_int), Some(1));
}

// ─── LinearAttention ─────────────────────────────────────────────────────────

#[test]
fn fuses_linear_attention_gated_delta_single_step() {
    let mut g = Graph::new();
    g.set_opset_import("", 21);
    // B=1, T=1, H=2, d_k=4, d_v=4
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 1, 8]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 1, 8]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 1, 8]));
    let s_prev = g.create_named_value("s_prev", DataType::Float32, static_shape([1, 2, 4, 4]));
    let g_in = g.create_named_value("g", DataType::Float32, static_shape([1, 1, 2]));
    let beta_in = g.create_named_value("beta", DataType::Float32, static_shape([1, 1, 2]));
    for inp in [q, k, v, s_prev, g_in, beta_in] {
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
    let g4 = op(
        &mut g,
        "Reshape",
        &[g_in, sh_gb],
        DataType::Float32,
        &[1, 2, 1, 1],
    );
    let beta4 = op(
        &mut g,
        "Reshape",
        &[beta_in, sh_gb],
        DataType::Float32,
        &[1, 2, 1, 1],
    );

    let decay = op(&mut g, "Exp", &[g4], DataType::Float32, &[1, 2, 1, 1]);
    let s_dec = op(
        &mut g,
        "Mul",
        &[s_prev, decay],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let pred = op(
        &mut g,
        "MatMul",
        &[k4, s_dec],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    let diff = op(&mut g, "Sub", &[v4, pred], DataType::Float32, &[1, 2, 1, 4]);
    let delta = op(
        &mut g,
        "Mul",
        &[beta4, diff],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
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
        &[kt, delta],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let s_out = op(
        &mut g,
        "Add",
        &[s_dec, update],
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "LinearAttention"), 1);
    assert_eq!(g.num_nodes(), 1);
    assert_eq!(g.opset_imports().get("").copied(), Some(29));
    let n = g.node(g.value(y).producer().unwrap());
    assert_eq!(
        n.inputs(),
        &[
            Some(q),
            Some(k),
            Some(v),
            Some(s_prev),
            Some(g_in),
            Some(beta_in)
        ]
    );
    assert_eq!(
        n.attr("update_rule").and_then(Attribute::as_str),
        Some("gated_delta")
    );
    assert_eq!(n.attr("q_num_heads").and_then(Attribute::as_int), Some(2));
    assert_eq!(n.attr("kv_num_heads").and_then(Attribute::as_int), Some(2));
    assert_eq!(n.attr("scale").and_then(Attribute::as_float), Some(1.0));
}

#[test]
fn rejects_gated_linear_attention_without_exp() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 1, 4]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 1, 4]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 1, 4]));
    let s_prev = g.create_named_value("s_prev", DataType::Float32, static_shape([1, 2, 4, 4]));
    let raw_alpha = g.create_named_value("alpha", DataType::Float32, static_shape([1, 2, 1, 1]));
    for inp in [q, k, v, s_prev, raw_alpha] {
        g.add_input(inp);
    }
    // Directly multiplying by raw_alpha (not Exp(g)) must NOT fuse to LinearAttention
    // because LinearAttention applies exp(decay).
    let s_dec = op(
        &mut g,
        "Mul",
        &[s_prev, raw_alpha],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let kt = op_attrs(
        &mut g,
        "Transpose",
        &[k],
        DataType::Float32,
        &[1, 2, 4, 1],
        HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
    );
    let upd = op(&mut g, "MatMul", &[kt, v], DataType::Float32, &[1, 2, 4, 4]);
    let s_out = op(
        &mut g,
        "Add",
        &[s_dec, upd],
        DataType::Float32,
        &[1, 2, 4, 4],
    );
    let y = op(
        &mut g,
        "MatMul",
        &[q, s_out],
        DataType::Float32,
        &[1, 2, 1, 4],
    );
    g.add_output(y);
    g.add_output(s_out);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();
    // Gated rule must NOT absorb the non-Exp `Mul(s_prev, raw_alpha)`; the
    // upstream Mul stays intact (while the trailing linear step may fuse with
    // update_rule="linear" taking `s_dec` as `past_state`).
    assert_eq!(count_op(&g, "Mul"), 1);
    let la = g.node(g.value(s_out).producer().unwrap());
    assert_eq!(la.op_type, "LinearAttention");
    assert_eq!(
        la.attr("update_rule").and_then(Attribute::as_str),
        Some("linear")
    );
    assert_eq!(la.inputs().get(3).copied().flatten(), Some(s_dec));
}

#[test]
fn fuses_linear_attention_scan_multi_step() {
    // Build a forward Scan over T=3 steps with body = gated_delta step.
    let mut body = Graph::new();
    body.set_opset_import("", 21);
    let s_in = body.create_named_value("s_in", DataType::Float32, static_shape([1, 2, 4, 4]));
    let q_t = body.create_named_value("q_t", DataType::Float32, static_shape([1, 8]));
    let k_t_in = body.create_named_value("k_t", DataType::Float32, static_shape([1, 8]));
    let v_t = body.create_named_value("v_t", DataType::Float32, static_shape([1, 8]));
    let g_t = body.create_named_value("g_t", DataType::Float32, static_shape([1, 2]));
    let b_t = body.create_named_value("b_t", DataType::Float32, static_shape([1, 2]));
    for inp in [s_in, q_t, k_t_in, v_t, g_t, b_t] {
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
        &[k_t_in, sh_qkv],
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "Scan"), 0);
    assert_eq!(count_op(&g, "LinearAttention"), 1);
    assert_eq!(g.num_nodes(), 1);
    assert!(g.subgraphs().is_empty());
    assert_eq!(g.opset_imports().get("").copied(), Some(29));
    let n = g.node(g.value(y_seq).producer().unwrap());
    assert_eq!(
        n.inputs(),
        &[
            Some(q_seq),
            Some(k_seq),
            Some(v_seq),
            Some(past_s),
            Some(g_seq),
            Some(b_seq)
        ]
    );
    assert_eq!(n.outputs(), &[Some(y_seq), Some(final_s)]);
    assert_eq!(
        n.attr("update_rule").and_then(Attribute::as_str),
        Some("gated_delta")
    );
}

#[test]
fn fuses_partial_rotary_embedding() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    // Head dim = 8, rotary_embedding_dim = 4 (half = 2), pass-through = 4.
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

    let x1 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 2]));
    let x2 = g.create_value(DataType::Float32, static_shape([1, 2, 3, 2]));
    let mut split = Node::new(NodeId(0), "Split", vec![Some(x_rot)], vec![x1, x2]);
    split.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(split);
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RotaryEmbedding"), 1);
    assert_eq!(g.num_nodes(), 1);
    let n = g.node(g.value(y).producer().unwrap());
    assert_eq!(n.inputs(), &[Some(x), Some(cos), Some(sin)]);
    assert_eq!(
        n.attr("rotary_embedding_dim").and_then(Attribute::as_int),
        Some(4)
    );
}

// ─── Config & Opset Ceiling ──────────────────────────────────────────────────

#[test]
fn respects_max_opset_ceiling_and_allow_opset_bump_false() {
    let build_silu = |opset: u64| {
        let mut g = Graph::new();
        g.set_opset_import("", opset);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[2, 4]);
        let y = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[2, 4]);
        g.add_output(y);
        g
    };

    // max_opset = 23 blocks Swish (opset 24).
    let mut g1 = build_silu(21);
    StandardOpFusion::with_config(StandardOpFusionConfig {
        allow_opset_bump: true,
        max_opset: Some(23),
    })
    .run(&mut g1, &PassContext::new())
    .unwrap();
    assert_eq!(count_op(&g1, "Swish"), 0);
    assert_eq!(g1.opset_imports().get("").copied(), Some(21));

    // allow_opset_bump = false blocks Swish on opset 21, allows it on opset 24.
    let mut g2 = build_silu(21);
    StandardOpFusion::with_config(StandardOpFusionConfig {
        allow_opset_bump: false,
        max_opset: Some(29),
    })
    .run(&mut g2, &PassContext::new())
    .unwrap();
    assert_eq!(count_op(&g2, "Swish"), 0);

    let mut g3 = build_silu(24);
    StandardOpFusion::with_config(StandardOpFusionConfig {
        allow_opset_bump: false,
        max_opset: Some(29),
    })
    .run(&mut g3, &PassContext::new())
    .unwrap();
    assert_eq!(count_op(&g3, "Swish"), 1);
    assert_eq!(g3.opset_imports().get("").copied(), Some(24));
}

#[test]
fn opset_bump_preserves_legacy_node_versions() {
    let mut g = Graph::new();
    g.set_opset_import("", 12);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    // Pre-existing opset-12 Softmax (unmatched) + SiLU (fuses to opset-24 Swish).
    let sm = op(&mut g, "Softmax", &[x], DataType::Float32, &[2, 4]);
    let sig = op(&mut g, "Sigmoid", &[sm], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[sm, sig], DataType::Float32, &[2, 4]);
    g.add_output(y);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();

    assert_eq!(g.opset_imports().get("").copied(), Some(24));
    let sm_node = g.node(g.value(sm).producer().unwrap());
    assert_eq!(sm_node.version, Some(12));
    let swish_node = g.node(g.value(y).producer().unwrap());
    assert_eq!(swish_node.op_type, "Swish");
    assert_eq!(swish_node.version, None);
}

// ─── Regression Tests for PR #3596 Soundness Findings ────────────────────────

/// Bug #1: Bumping root opset must recursively pin default-domain nodes inside
/// inheriting subgraphs (`If`, `Loop`, `Scan`), while preserving explicit node
/// versions and leaving subgraphs with independent `""` opset imports untouched.
#[test]
fn opset_bump_pins_inheriting_subgraphs_and_preserves_independent_scopes() {
    let mut g = Graph::new();
    g.set_opset_import("", 11);
    let cond = g.create_named_value("cond", DataType::Bool, static_shape([]));
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3]));
    g.add_input(cond);
    g.add_input(x);

    // Root SiLU triggers bump 11 -> 24.
    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[1, 2, 3]);
    let silu = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[1, 2, 3]);
    g.value_mut(silu).set_name(Some("silu".into()));

    // Inheriting `then_branch` (no own opset import): Softmax (version None)
    // plus an explicit-version Relu (version Some(10)).
    let mut then_g = Graph::new();
    let tx = then_g.create_named_value("silu", DataType::Float32, static_shape([1, 2, 3]));
    let t_sm = op(&mut then_g, "Softmax", &[tx], DataType::Float32, &[1, 2, 3]);
    let t_relu = op(&mut then_g, "Relu", &[t_sm], DataType::Float32, &[1, 2, 3]);
    let t_relu_id = then_g.value(t_relu).producer().unwrap();
    then_g.node_mut(t_relu_id).set_version(Some(10));
    then_g.add_output(t_relu);

    // Independently scoped `else_branch` (declares its own `""` opset 13).
    let mut else_g = Graph::new();
    else_g.set_opset_import("", 13);
    let ex = else_g.create_named_value("silu", DataType::Float32, static_shape([1, 2, 3]));
    let e_sm = op(&mut else_g, "Softmax", &[ex], DataType::Float32, &[1, 2, 3]);
    else_g.add_output(e_sm);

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

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();

    assert_eq!(g.opset_imports().get("").copied(), Some(24));
    assert_eq!(count_op(&g, "Swish"), 1);
    // Bug #2 check simultaneously: `silu` was ONLY consumed via lexical capture inside `If`!
    assert!(g.try_value(silu).is_some());
    assert_eq!(g.node(g.value(silu).producer().unwrap()).op_type, "Swish");

    // Inheriting subgraph: Softmax pinned to 11, explicit Relu kept at 10.
    let then_sub = g.subgraph(if_id, &"then_branch".into()).unwrap();
    let then_sm = then_sub
        .nodes()
        .values()
        .find(|n| n.op_type == "Softmax")
        .unwrap();
    let then_relu = then_sub
        .nodes()
        .values()
        .find(|n| n.op_type == "Relu")
        .unwrap();
    assert_eq!(then_sm.version, Some(11));
    assert_eq!(then_relu.version, Some(10));

    // Independently scoped subgraph: Softmax pinned to its own declared opset 13
    // (surviving ChildExecutor overwriting child imports with root's bumped 24).
    let else_sub = g.subgraph(if_id, &"else_branch".into()).unwrap();
    let else_sm = else_sub
        .nodes()
        .values()
        .find(|n| n.op_type == "Softmax")
        .unwrap();
    assert_eq!(else_sm.version, Some(13));
    assert_eq!(else_sub.opset_imports().get("").copied(), Some(13));
}

/// Bug #4: Reject RoPE cache whose shape broadcasts over head `H` instead of
/// batch `B` (`X = [2, 2, 1, 4]`, cache `[2, 1, 2]` right-aligns to `[1, 2, 1, 2]`).
#[test]
fn rejects_rotary_cache_broadcasting_over_heads_instead_of_batch() {
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 2, 1, 4]));
    let cos = g.create_named_value("cos", DataType::Float32, static_shape([2, 1, 2]));
    let sin = g.create_named_value("sin", DataType::Float32, static_shape([2, 1, 2]));
    for inp in [x, cos, sin] {
        g.add_input(inp);
    }
    let x1 = g.create_value(DataType::Float32, static_shape([2, 2, 1, 2]));
    let x2 = g.create_value(DataType::Float32, static_shape([2, 2, 1, 2]));
    let mut split = Node::new(NodeId(0), "Split", vec![Some(x)], vec![x1, x2]);
    split.attributes.insert("axis".into(), Attribute::Int(-1));
    g.insert_node(split);
    let x1c = op(&mut g, "Mul", &[x1, cos], DataType::Float32, &[2, 2, 1, 2]);
    let x2s = op(&mut g, "Mul", &[x2, sin], DataType::Float32, &[2, 2, 1, 2]);
    let real = op(&mut g, "Sub", &[x1c, x2s], DataType::Float32, &[2, 2, 1, 2]);
    let x1s = op(&mut g, "Mul", &[x1, sin], DataType::Float32, &[2, 2, 1, 2]);
    let x2c = op(&mut g, "Mul", &[x2, cos], DataType::Float32, &[2, 2, 1, 2]);
    let imag = op(&mut g, "Add", &[x1s, x2c], DataType::Float32, &[2, 2, 1, 2]);
    let out = op_attrs(
        &mut g,
        "Concat",
        &[real, imag],
        DataType::Float32,
        &[2, 2, 1, 4],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    g.add_output(out);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();
    assert_eq!(count_op(&g, "RotaryEmbedding"), 0);
}

/// Bug #5: Do not fold `Gather(cos_table, pos)` when `pos` may be negative
/// (opaque runtime input) or when cos/sin tables have different row counts;
/// keep the `Gather`s and still fuse 3-input `RotaryEmbedding`.
#[test]
fn rotary_keeps_gathers_when_pos_unproven_or_tables_mismatched() {
    for mismatched_tables in [false, true] {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
        let cos_table = g.create_named_value("cos_table", DataType::Float32, static_shape([8, 4]));
        let sin_rows = if mismatched_tables { 16 } else { 8 };
        let sin_table =
            g.create_named_value("sin_table", DataType::Float32, static_shape([sin_rows, 4]));
        // Even with constant nonnegative pos, mismatched table lengths must keep Gather!
        let pos_ids = if mismatched_tables {
            let bytes: Vec<u8> = [0i64, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
            let v = g.create_named_value("pos_ids", DataType::Int64, static_shape([1, 3]));
            g.set_initializer(
                v,
                WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![1, 3], bytes).into()),
            );
            v
        } else {
            let v = g.create_named_value("pos_ids", DataType::Int64, static_shape([1, 3]));
            g.add_input(v);
            v
        };
        for inp in [x, cos_table, sin_table] {
            g.add_input(inp);
        }
        let cos_3d = op_attrs(
            &mut g,
            "Gather",
            &[cos_table, pos_ids],
            DataType::Float32,
            &[1, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(0))]),
        );
        let sin_3d = op_attrs(
            &mut g,
            "Gather",
            &[sin_table, pos_ids],
            DataType::Float32,
            &[1, 3, 4],
            HashMap::from([("axis".into(), Attribute::Int(0))]),
        );
        let cos_dup = op_attrs(
            &mut g,
            "Concat",
            &[cos_3d, cos_3d],
            DataType::Float32,
            &[1, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let sin_dup = op_attrs(
            &mut g,
            "Concat",
            &[sin_3d, sin_3d],
            DataType::Float32,
            &[1, 3, 8],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let ax1 = i64_init(&mut g, "ax1", &[1]);
        let cos_4d = op(
            &mut g,
            "Unsqueeze",
            &[cos_dup, ax1],
            DataType::Float32,
            &[1, 1, 3, 8],
        );
        let sin_4d = op(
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
        let xc = op(
            &mut g,
            "Mul",
            &[x, cos_4d],
            DataType::Float32,
            &[1, 2, 3, 8],
        );
        let rs = op(
            &mut g,
            "Mul",
            &[rot, sin_4d],
            DataType::Float32,
            &[1, 2, 3, 8],
        );
        let out = op(&mut g, "Add", &[xc, rs], DataType::Float32, &[1, 2, 3, 8]);
        g.add_output(out);

        run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

        assert_eq!(count_op(&g, "RotaryEmbedding"), 1);
        assert_eq!(
            count_op(&g, "Gather"),
            2,
            "mismatched_tables={mismatched_tables}: Gather nodes must be preserved"
        );
        let rope = g.node(g.value(out).producer().unwrap());
        assert_eq!(rope.inputs(), &[Some(x), Some(cos_3d), Some(sin_3d)]);
    }
}

/// Bug #6: Reject LinearAttention decay/beta gates that broadcast across `d_v`
/// instead of heads (`state = [1, 2, 1, 2]`, `g = [1, 1, 2]` right-aligns to `[1, 1, 1, 2]`).
#[test]
fn rejects_linear_attention_gate_broadcasting_over_value_dim() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    // B=1, H=2, d_k=1, d_v=2
    let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 1, 1]));
    let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 1, 1]));
    let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 1, 2]));
    let s_prev = g.create_named_value("s_prev", DataType::Float32, static_shape([1, 2, 1, 2]));
    // Shape [1, 1, 2] right-aligned to [1, 2, 1, 2] gates d_v=2, NOT H=2!
    let bad_g = g.create_named_value("bad_g", DataType::Float32, static_shape([1, 1, 2]));
    let bad_beta = g.create_named_value("bad_beta", DataType::Float32, static_shape([1, 1, 2]));
    for inp in [q, k, v, s_prev, bad_g, bad_beta] {
        g.add_input(inp);
    }
    let decay = op(&mut g, "Exp", &[bad_g], DataType::Float32, &[1, 1, 2]);
    let s_dec = op(
        &mut g,
        "Mul",
        &[s_prev, decay],
        DataType::Float32,
        &[1, 2, 1, 2],
    );
    let pred = op(
        &mut g,
        "MatMul",
        &[k, s_dec],
        DataType::Float32,
        &[1, 2, 1, 2],
    );
    let diff = op(&mut g, "Sub", &[v, pred], DataType::Float32, &[1, 2, 1, 2]);
    let delta = op(
        &mut g,
        "Mul",
        &[bad_beta, diff],
        DataType::Float32,
        &[1, 2, 1, 2],
    );
    let kt = op_attrs(
        &mut g,
        "Transpose",
        &[k],
        DataType::Float32,
        &[1, 2, 1, 1],
        HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
    );
    let upd = op(
        &mut g,
        "MatMul",
        &[kt, delta],
        DataType::Float32,
        &[1, 2, 1, 2],
    );
    let s_out = op(
        &mut g,
        "Add",
        &[s_dec, upd],
        DataType::Float32,
        &[1, 2, 1, 2],
    );
    let y = op(
        &mut g,
        "MatMul",
        &[q, s_out],
        DataType::Float32,
        &[1, 2, 1, 2],
    );
    g.add_output(y);
    g.add_output(s_out);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();
    // Must NOT absorb either the bad decay or bad beta!
    assert_eq!(count_op(&g, "Exp"), 1);
    for node in g.nodes().values() {
        if node.op_type == "LinearAttention" {
            assert_eq!(
                node.attr("update_rule").and_then(Attribute::as_str),
                Some("linear")
            );
        }
    }
}

/// Bug #7: Reject additive-mask Attention fusion on runtime masks and on
/// constant masks with an all-`-inf` row (Softmax emits NaN; Attention emits 0).
#[test]
fn rejects_attention_on_runtime_or_all_neg_inf_row_mask() {
    for runtime_mask in [true, false] {
        let mut g = Graph::new();
        g.set_opset_import("", 24);
        let q = g.create_named_value("q", DataType::Float32, static_shape([1, 2, 2, 4]));
        let k = g.create_named_value("k", DataType::Float32, static_shape([1, 2, 3, 4]));
        let v = g.create_named_value("v", DataType::Float32, static_shape([1, 2, 3, 4]));
        for inp in [q, k, v] {
            g.add_input(inp);
        }
        let mask = if runtime_mask {
            let m = g.create_named_value("mask", DataType::Float32, static_shape([1, 1, 2, 3]));
            g.add_input(m);
            m
        } else {
            // Row 1 is all -inf -> must NOT fuse!
            f32_init(
                &mut g,
                "mask",
                &[1, 1, 2, 3],
                &[
                    0.0,
                    0.0,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                    f32::NEG_INFINITY,
                ],
            )
        };
        let scale_c = f32_init(&mut g, "scale_c", &[], &[0.5]);
        let kt = op_attrs(
            &mut g,
            "Transpose",
            &[k],
            DataType::Float32,
            &[1, 2, 4, 3],
            HashMap::from([("perm".into(), Attribute::Ints(vec![0, 1, 3, 2]))]),
        );
        let scores = op(&mut g, "MatMul", &[q, kt], DataType::Float32, &[1, 2, 2, 3]);
        let scaled = op(
            &mut g,
            "Mul",
            &[scores, scale_c],
            DataType::Float32,
            &[1, 2, 2, 3],
        );
        let masked = op(
            &mut g,
            "Add",
            &[scaled, mask],
            DataType::Float32,
            &[1, 2, 2, 3],
        );
        let probs = op_attrs(
            &mut g,
            "Softmax",
            &[masked],
            DataType::Float32,
            &[1, 2, 2, 3],
            HashMap::from([("axis".into(), Attribute::Int(-1))]),
        );
        let out = op(
            &mut g,
            "MatMul",
            &[probs, v],
            DataType::Float32,
            &[1, 2, 2, 4],
        );
        g.add_output(out);

        StandardOpFusion::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(
            count_op(&g, "Attention"),
            0,
            "runtime_mask={runtime_mask}: must not fuse unverified/all--inf additive mask"
        );
    }
}

/// Bug #8: Mixed-precision RMSNorm with native FP32 `scale` and FP16 output
/// must keep the trailing Cast to FP16 (fusing only the inner FP32 RMSNorm).
#[test]
fn mixed_precision_rmsnorm_with_fp32_scale_keeps_trailing_cast() {
    let mut g = Graph::new();
    g.set_opset_import("", 18);
    let x = g.create_named_value("x", DataType::Float16, static_shape([2, 3, 4]));
    let scale_f32 = g.create_named_value("scale_f32", DataType::Float32, static_shape([4]));
    g.add_input(x);
    g.add_input(scale_f32);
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
        &[norm_f32, scale_f32],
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RMSNormalization"), 1);
    assert_eq!(count_op(&g, "Cast"), 2);
    assert_eq!(g.value(out).dtype(), DataType::Float16);
    assert_eq!(g.node(g.value(out).producer().unwrap()).op_type, "Cast");
}

/// Bug #9: Integer exponents (2, 3) and exact algebraic constants (0.5, 1.0)
/// must require exact equality, rejecting near-misses like 2.00001 / 3.00001.
#[test]
fn rejects_inexact_integer_exponents_and_algebraic_constants() {
    // 1. Tanh GELU with Pow(x, 3.00001)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 20);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        let bad_three = f32_init(&mut g, "three", &[], &[3.00001]);
        let c = f32_init(&mut g, "c", &[], &[0.044715]);
        let k = f32_init(&mut g, "k", &[], &[0.797_884_6]);
        let one = f32_init(&mut g, "one", &[], &[1.0]);
        let half = f32_init(&mut g, "half", &[], &[0.5]);
        let x3 = op(&mut g, "Pow", &[x, bad_three], DataType::Float32, &[2, 4]);
        let cx3 = op(&mut g, "Mul", &[c, x3], DataType::Float32, &[2, 4]);
        let poly = op(&mut g, "Add", &[x, cx3], DataType::Float32, &[2, 4]);
        let arg = op(&mut g, "Mul", &[k, poly], DataType::Float32, &[2, 4]);
        let t = op(&mut g, "Tanh", &[arg], DataType::Float32, &[2, 4]);
        let tp1 = op(&mut g, "Add", &[one, t], DataType::Float32, &[2, 4]);
        let hx = op(&mut g, "Mul", &[half, x], DataType::Float32, &[2, 4]);
        let y = op(&mut g, "Mul", &[hx, tp1], DataType::Float32, &[2, 4]);
        g.add_output(y);

        StandardOpFusion::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(count_op(&g, "Gelu"), 0);
    }

    // 2. RMSNorm with Pow(x, 2.00001)
    {
        let mut g = Graph::new();
        g.set_opset_import("", 23);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        let w = g.create_named_value("w", DataType::Float32, static_shape([4]));
        g.add_input(x);
        g.add_input(w);
        let bad_two = f32_init(&mut g, "two", &[], &[2.00001]);
        let eps = f32_init(&mut g, "eps", &[], &[1e-5]);
        let axes = i64_init(&mut g, "axes", &[-1]);
        let sq = op(&mut g, "Pow", &[x, bad_two], DataType::Float32, &[2, 3, 4]);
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

        StandardOpFusion::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(count_op(&g, "RMSNormalization"), 0);
    }

    // 3. Exact GELU with 0.500001 instead of 0.5
    {
        let mut g = Graph::new();
        g.set_opset_import("", 20);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        g.add_input(x);
        let sqrt2 = f32_init(&mut g, "sqrt2", &[], &[std::f32::consts::SQRT_2]);
        let one = f32_init(&mut g, "one", &[], &[1.0]);
        let bad_half = f32_init(&mut g, "half", &[], &[0.500001]);
        let inner = op(&mut g, "Div", &[x, sqrt2], DataType::Float32, &[2, 4]);
        let erf = op(&mut g, "Erf", &[inner], DataType::Float32, &[2, 4]);
        let p1 = op(&mut g, "Add", &[erf, one], DataType::Float32, &[2, 4]);
        let hx = op(&mut g, "Mul", &[x, bad_half], DataType::Float32, &[2, 4]);
        let y = op(&mut g, "Mul", &[hx, p1], DataType::Float32, &[2, 4]);
        g.add_output(y);

        StandardOpFusion::new()
            .run(&mut g, &PassContext::new())
            .unwrap();
        assert_eq!(count_op(&g, "Gelu"), 0);
    }
}

/// Re-review #1: On an opset-29 graph, emitting Swish (required opset 24) must
/// leave `node.version == None` so the graph stays single-opset for EPContext export.
#[test]
fn emitted_op_leaves_node_version_none_when_graph_opset_already_covers_it() {
    let mut g = Graph::new();
    g.set_opset_import("", 29);
    let x = g.create_named_value("x", DataType::Float32, static_shape([2, 4]));
    g.add_input(x);
    let sig = op(&mut g, "Sigmoid", &[x], DataType::Float32, &[2, 4]);
    let y = op(&mut g, "Mul", &[x, sig], DataType::Float32, &[2, 4]);
    g.add_output(y);

    StandardOpFusion::new()
        .run(&mut g, &PassContext::new())
        .unwrap();

    assert_eq!(g.opset_imports().get("").copied(), Some(29));
    let swish = g.node(g.value(y).producer().unwrap());
    assert_eq!(swish.op_type, "Swish");
    assert_eq!(swish.version, None);
}

/// Re-review #2: Casting `Uint32` to `Int32` can wrap values >= 2^31 to
/// negative integers, so RoPE must NOT fold `Gather` into `position_ids`.
#[test]
fn rotary_keeps_gathers_on_narrowing_uint32_to_int32_cast() {
    let mut g = Graph::new();
    g.set_opset_import("", 23);
    let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 3, 8]));
    let cos_table = g.create_named_value("cos_table", DataType::Float32, static_shape([16, 4]));
    let sin_table = g.create_named_value("sin_table", DataType::Float32, static_shape([16, 4]));
    let pos_u32 = g.create_named_value("pos_u32", DataType::Uint32, static_shape([1, 3]));
    for inp in [x, cos_table, sin_table, pos_u32] {
        g.add_input(inp);
    }
    let pos_i32 = op_attrs(
        &mut g,
        "Cast",
        &[pos_u32],
        DataType::Int32,
        &[1, 3],
        HashMap::from([("to".into(), Attribute::Int(DataType::Int32 as i64))]),
    );
    let cos_3d = op_attrs(
        &mut g,
        "Gather",
        &[cos_table, pos_i32],
        DataType::Float32,
        &[1, 3, 4],
        HashMap::from([("axis".into(), Attribute::Int(0))]),
    );
    let sin_3d = op_attrs(
        &mut g,
        "Gather",
        &[sin_table, pos_i32],
        DataType::Float32,
        &[1, 3, 4],
        HashMap::from([("axis".into(), Attribute::Int(0))]),
    );
    let cos_dup = op_attrs(
        &mut g,
        "Concat",
        &[cos_3d, cos_3d],
        DataType::Float32,
        &[1, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let sin_dup = op_attrs(
        &mut g,
        "Concat",
        &[sin_3d, sin_3d],
        DataType::Float32,
        &[1, 3, 8],
        HashMap::from([("axis".into(), Attribute::Int(-1))]),
    );
    let ax1 = i64_init(&mut g, "ax1", &[1]);
    let cos_4d = op(
        &mut g,
        "Unsqueeze",
        &[cos_dup, ax1],
        DataType::Float32,
        &[1, 1, 3, 8],
    );
    let sin_4d = op(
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
    let xc = op(
        &mut g,
        "Mul",
        &[x, cos_4d],
        DataType::Float32,
        &[1, 2, 3, 8],
    );
    let rs = op(
        &mut g,
        "Mul",
        &[rot, sin_4d],
        DataType::Float32,
        &[1, 2, 3, 8],
    );
    let out = op(&mut g, "Add", &[xc, rs], DataType::Float32, &[1, 2, 3, 8]);
    g.add_output(out);

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RotaryEmbedding"), 1);
    assert_eq!(
        count_op(&g, "Gather"),
        2,
        "Uint32->Int32 cast is not sign-safe; Gather nodes must remain"
    );
    let rope = g.node(g.value(out).producer().unwrap());
    assert_eq!(rope.inputs(), &[Some(x), Some(cos_3d), Some(sin_3d)]);
}

/// Re-review #5: In `DownAfterScale` (even when `scale` is also Cast from FP16
/// to FP32), fuse only the inner FP32 normalization + scale into an FP32
/// `RMSNormalization(stash_type=1)`, keeping input and output casts intact.
#[test]
fn rmsnorm_down_after_scale_keeps_casts_for_exact_fp32_scale_rounding() {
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
    let w_f32 = op_attrs(
        &mut g,
        "Cast",
        &[w],
        DataType::Float32,
        &[4],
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

    run_passes(&mut g, &standard_fusion_passes(), &PassContext::new()).unwrap();

    assert_eq!(count_op(&g, "RMSNormalization"), 1);
    assert_eq!(count_op(&g, "Cast"), 3);
    let rms_node = g.node(g.value(scaled_f32).producer().unwrap());
    assert_eq!(rms_node.op_type, "RMSNormalization");
    assert_eq!(rms_node.inputs(), &[Some(x_f32), Some(w_f32)]);
    assert_eq!(g.node(g.value(out).producer().unwrap()).op_type, "Cast");
    assert_eq!(g.value(out).dtype(), DataType::Float16);
}
