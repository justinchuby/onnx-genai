use onnx_runtime_ir::{
    Attribute as A, DataType as D, Graph, Node, NodeId, TensorData, ValueId, static_shape,
};
use onnx_runtime_ir::{dequantize_packed::Format, routed_moe::OP};
use onnx_runtime_session::{InferenceSession, Tensor};

struct Fixture {
    graph: Graph,
    selected: ValueId,
    banks: [ValueId; 2],
    top: NodeId,
}

fn op(
    g: &mut Graph,
    name: &str,
    inputs: &[ValueId],
    dtype: D,
    shape: &[usize],
    attrs: &[(&str, A)],
) -> ValueId {
    let v = g.create_value(dtype, static_shape(shape.iter().copied()));
    let mut node = Node::new(
        NodeId(0),
        name,
        inputs.iter().copied().map(Some).collect(),
        vec![v],
    );
    node.attributes
        .extend(attrs.iter().map(|(k, a)| ((*k).into(), a.clone())));
    g.insert_node(node);
    v
}

fn ints(g: &mut Graph, v: &[i64]) -> ValueId {
    op(
        g,
        "Constant",
        &[],
        D::Int64,
        &[v.len()],
        &[("value_ints", A::Ints(v.to_vec()))],
    )
}

fn f32_const(g: &mut Graph, v: f32) -> ValueId {
    op(
        g,
        "Constant",
        &[],
        D::Float32,
        &[],
        &[("value_float", A::Float(v))],
    )
}

fn input(g: &mut Graph, name: &str, dtype: D, shape: &[usize]) -> ValueId {
    let v = g.create_named_value(name, dtype, static_shape(shape.iter().copied()));
    g.add_input(v);
    v
}

fn unpack(g: &mut Graph, x: ValueId, e: usize, n: usize, b: usize, final_dim: i64) -> ValueId {
    let byte = |g: &mut Graph, v| {
        op(
            g,
            "Constant",
            &[],
            D::Uint8,
            &[],
            &[(
                "value",
                A::Tensor(TensorData::from_raw(D::Uint8, vec![], vec![v])),
            )],
        )
    };
    let mask = byte(g, 15);
    let shift = byte(g, 4);
    let axis = ints(g, &[-1]);
    let flat = ints(g, &[e as i64, n as i64, final_dim]);
    let low = op(g, "BitwiseAnd", &[x, mask], D::Uint8, &[e, n, b], &[]);
    let high = op(
        g,
        "BitShift",
        &[x, shift],
        D::Uint8,
        &[e, n, b],
        &[("direction", A::String("RIGHT".into()))],
    );
    let lo = op(g, "Unsqueeze", &[low, axis], D::Uint8, &[e, n, b, 1], &[]);
    let hi = op(g, "Unsqueeze", &[high, axis], D::Uint8, &[e, n, b, 1], &[]);
    let pairs = op(
        g,
        "Concat",
        &[lo, hi],
        D::Uint8,
        &[e, n, b, 2],
        &[("axis", A::Int(-1))],
    );
    op(g, "Reshape", &[pairs, flat], D::Uint8, &[e, n, 2 * b], &[])
}

fn bank(g: &mut Graph, names: [&str; 3], n: usize, d: usize) -> ValueId {
    const BLOCK: usize = 16;
    let blocks = d / BLOCK;
    let w = input(g, names[0], D::Uint8, &[3, n, d / 2]);
    let s = input(g, names[1], D::Float32, &[3, n, blocks]);
    let zero_bytes = blocks.div_ceil(2);
    let z = input(g, names[2], D::Uint8, &[3, n, zero_bytes]);
    let codes = unpack(g, w, 3, n, d / 2, d as i64);
    let zero = unpack(g, z, 3, n, zero_bytes, -1);
    let zero_axis = ints(g, &[2]);
    let zero_start = ints(g, &[0]);
    let zero_end = ints(g, &[blocks as i64]);
    let zero = op(
        g,
        "Slice",
        &[zero, zero_start, zero_end, zero_axis],
        D::Uint8,
        &[3, n, blocks],
        &[],
    );
    let attr = [("to", A::Int(21))];
    let codes = op(g, "Cast", &[codes], D::Uint4, &[3, n, d], &attr);
    let zero = op(g, "Cast", &[zero], D::Uint4, &[3, n, blocks], &attr);
    op(
        g,
        "DequantizeLinear",
        &[codes, s, zero],
        D::Float32,
        &[3, n, d],
        &[("axis", A::Int(2)), ("block_size", A::Int(BLOCK as i64))],
    )
}

fn encoded_bank(
    g: &mut Graph,
    names: [&str; 3],
    n: usize,
    d: usize,
    format: Option<Format>,
) -> ValueId {
    let Some(format) = format else {
        return bank(g, names, n, d);
    };
    let (width, bytes) = format.block();
    let codes = input(g, names[0], D::Uint8, &[3 * n * (d / width) * bytes]);
    op(
        g,
        "DequantizePacked",
        &[codes],
        D::Float32,
        &[3, n, d],
        &[
            ("format", A::String(format.name().into())),
            ("shape", A::Ints(vec![3, n as i64, d as i64])),
        ],
    )
}

// Pinned Mobius qmoe.py FLOAT, selected-logit Softmax, clipped interleaved SwiGLU, no biases.
fn fixture(t: usize) -> Fixture {
    fixture_banks(t, 16, 32, [None, None])
}
fn fixture_banks(t: usize, h: usize, i: usize, formats: [Option<Format>; 2]) -> Fixture {
    let mut g = Graph::new();
    g.opset_imports.insert(String::new(), 29);
    let x = input(&mut g, "x", D::Float32, &[1, t, h]);
    let router = input(&mut g, "router", D::Float32, &[t, 3]);
    let w1 = encoded_bank(&mut g, ["w1", "s1", "z1"], 2 * i, h, formats[0]);
    let w2 = encoded_bank(&mut g, ["w2", "s2", "z2"], h, i, formats[1]);
    let start = ints(&mut g, &[2]);
    let end = ints(&mut g, &[-4]);
    let axis1 = ints(&mut g, &[1]);
    let step = ints(&mut g, &[-1]);
    let reversed = op(
        &mut g,
        "Slice",
        &[router, start, end, axis1, step],
        D::Float32,
        &[t, 3],
        &[],
    );
    let k = ints(&mut g, &[2]);
    let logits = g.create_value(D::Float32, static_shape([t, 2]));
    let indices = g.create_value(D::Int64, static_shape([t, 2]));
    let mut top = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(reversed), Some(k)],
        vec![logits, indices],
    );
    top.attributes
        .extend([("axis".into(), A::Int(1)), ("sorted".into(), A::Int(1))]);
    let top = g.insert_node(top);
    let selected = op(&mut g, "Sub", &[start, indices], D::Int64, &[t, 2], &[]);
    let routing = op(
        &mut g,
        "Softmax",
        &[logits],
        D::Float32,
        &[t, 2],
        &[("axis", A::Int(1))],
    );
    let threshold = f32_const(&mut g, 1e-8);
    let active = op(
        &mut g,
        "Greater",
        &[routing, threshold],
        D::Bool,
        &[t, 2],
        &[],
    );
    let flat_shape = ints(&mut g, &[-1, h as i64]);
    let flat = op(
        &mut g,
        "Reshape",
        &[x, flat_shape],
        D::Float32,
        &[t, h],
        &[],
    );
    let trans = [("transB", A::Int(1))];
    let proj1 = op(
        &mut g,
        "GroupedMatMul",
        &[flat, w1, selected],
        D::Float32,
        &[t, 2, 2 * i],
        &trans,
    );
    let gate_start = ints(&mut g, &[0]);
    let up_start = ints(&mut g, &[1]);
    let axis2 = ints(&mut g, &[2]);
    let end = ints(&mut g, &[(2 * i) as i64]);
    let gate = op(
        &mut g,
        "Slice",
        &[proj1, gate_start, end, axis2, axis2],
        D::Float32,
        &[t, 2, i],
        &[],
    );
    let up = op(
        &mut g,
        "Slice",
        &[proj1, up_start, end, axis2, axis2],
        D::Float32,
        &[t, 2, i],
        &[],
    );
    let max = f32_const(&mut g, 0.75);
    let min = f32_const(&mut g, -0.75);
    let beta = f32_const(&mut g, 0.125);
    let gate = op(&mut g, "Min", &[gate, max], D::Float32, &[t, 2, i], &[]);
    let up = op(&mut g, "Clip", &[up, min, max], D::Float32, &[t, 2, i], &[]);
    let up = op(&mut g, "Add", &[up, beta], D::Float32, &[t, 2, i], &[]);
    let act = op(
        &mut g,
        "SwiGLU",
        &[gate, up],
        D::Float32,
        &[t, 2, i],
        &[("alpha", A::Float(1.702))],
    );
    let act_shape = ints(&mut g, &[-1, i as i64]);
    let selected_shape = ints(&mut g, &[-1, 1]);
    let act = op(
        &mut g,
        "Reshape",
        &[act, act_shape],
        D::Float32,
        &[t * 2, i],
        &[],
    );
    let selected_flat = op(
        &mut g,
        "Reshape",
        &[selected, selected_shape],
        D::Int64,
        &[t * 2, 1],
        &[],
    );
    let proj2 = op(
        &mut g,
        "GroupedMatMul",
        &[act, w2, selected_flat],
        D::Float32,
        &[t * 2, 1, h],
        &trans,
    );
    let down_shape = ints(&mut g, &[-1, 2, h as i64]);
    let down = op(
        &mut g,
        "Reshape",
        &[proj2, down_shape],
        D::Float32,
        &[t, 2, h],
        &[],
    );
    let routing = op(
        &mut g,
        "Unsqueeze",
        &[routing, axis2],
        D::Float32,
        &[t, 2, 1],
        &[],
    );
    let active = op(
        &mut g,
        "Unsqueeze",
        &[active, axis2],
        D::Bool,
        &[t, 2, 1],
        &[],
    );
    let weighted = op(&mut g, "Mul", &[down, routing], D::Float32, &[t, 2, h], &[]);
    let zero = f32_const(&mut g, 0.0);
    let masked = op(
        &mut g,
        "Where",
        &[active, weighted, zero],
        D::Float32,
        &[t, 2, h],
        &[],
    );
    let sum = op(
        &mut g,
        "ReduceSum",
        &[masked, axis1],
        D::Float32,
        &[t, h],
        &[("keepdims", A::Int(0))],
    );
    let shape = op(&mut g, "Shape", &[x], D::Int64, &[3], &[]);
    let result = op(
        &mut g,
        "Reshape",
        &[sum, shape],
        D::Float32,
        &[1, t, h],
        &[("allowzero", A::Int(1))],
    );
    g.add_output(result);
    Fixture {
        graph: g,
        selected,
        banks: [w1, w2],
        top,
    }
}

fn unfused_reference(graph: &Graph, banks: [ValueId; 2]) -> Graph {
    let mut reference = graph.clone();
    for bank in banks {
        let dq = reference.value(bank).producer.unwrap();
        if reference.node(dq).op_type == "DequantizePacked" {
            reference.add_output(bank);
            continue;
        }
        assert_eq!(reference.node(dq).op_type, "DequantizeLinear");
        // Standalone Cast cannot write UINT4. The fixture's nibble unpack
        // bounds both codes and zero points to 0..=15 before the Casts. Keeping
        // both as UINT8 preserves the values and the blocked affine DQ math.
        for index in [0, 2] {
            let packed = reference.node(dq).inputs[index].unwrap();
            let cast = reference.value(packed).producer.unwrap();
            assert_eq!(reference.node(cast).op_type, "Cast");
            let lanes = reference.node(cast).inputs[0].unwrap();
            assert_eq!(reference.value(packed).dtype, D::Uint4);
            assert_eq!(reference.value(lanes).dtype, D::Uint8);
            reference.replace_input(dq, index, Some(lanes));
            reference.remove_node(cast);
        }
        // Keep both separate DQ and standard GroupedMatMul on the oracle path.
        reference.add_output(bank);
    }
    reference
}

#[test]
fn affine_moe_cpu_executes_selected_fusion_against_standard_graph() {
    for t in [1, 4] {
        let Fixture {
            mut graph, banks, ..
        } = fixture(t);
        let mut reference = InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
        // Serialized ONNX uses names as SSA edges; the original in-memory
        // fixture deliberately left its intermediate values anonymous.
        let value_ids: Vec<_> = graph.values.iter().map(|(id, _)| id).collect();
        for id in value_ids {
            let value = graph.value_mut(id);
            if value.name.is_none() {
                value.name = Some(format!("moe_value_{}", id.0));
            }
        }
        let source_bytes =
            onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
        let decoded = onnx_runtime_loader::load_model_bytes(&source_bytes).unwrap();
        let mut fused = InferenceSession::from_graph(decoded).unwrap();
        assert_eq!(
            fused
                .graph()
                .node(
                    fused
                        .graph()
                        .value(fused.graph().outputs[0])
                        .producer
                        .unwrap()
                )
                .op_type,
            OP
        );
        assert!(fused.execution_provider_fallback_report().is_none());
        assert_eq!(
            fused.graph().opset_imports.get("pkg.nxrt._private"),
            Some(&1)
        );
        let fused_bytes =
            onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                .unwrap();
        let mut reloaded = InferenceSession::from_graph(
            onnx_runtime_loader::load_model_bytes(&fused_bytes).unwrap(),
        )
        .unwrap();
        let target = fused.graph().node(
            fused
                .graph()
                .value(fused.graph().outputs[0])
                .producer
                .unwrap(),
        );
        assert_eq!(target.domain, "pkg.nxrt._private");
        assert_eq!(fused.graph().effective_opset(target), Some(1));
        assert!(
            fused
                .graph()
                .nodes
                .values()
                .all(|node| node.domain != "pkg.nxrt")
        );
        assert!(
            reference
                .graph()
                .nodes
                .values()
                .filter(|n| n.op_type == "GroupedMatMul")
                .all(|n| n.is_default_domain() && reference.graph().effective_opset(n) == Some(29))
        );
        assert_eq!(
            reference
                .graph()
                .nodes
                .values()
                .filter(|n| n.op_type == "GroupedMatMul")
                .count(),
            2
        );
        let mut x: Vec<_> = (0..t * 16).map(|i| (i as f32 % 17.0 - 8.0) / 8.0).collect();
        if t > 1 {
            x[32] = f32::NAN;
        }
        let logits = [
            2.0f32,
            2.0,
            7.0,
            -30.0,
            2.0,
            -31.0,
            -31.0,
            2.0,
            1.0,
            f32::NAN,
            1.0,
            1.0,
        ];
        let packed = |n: usize, d: usize| {
            (0..3 * n * (d / 2))
                .map(|i| (i.wrapping_mul(47) ^ (i / 9)) as u8)
                .collect::<Vec<_>>()
        };
        let w1 = packed(64usize, 16usize);
        let w2 = packed(16usize, 32usize);
        let s2: Vec<_> = (0..96)
            .map(|i| {
                // Expert 0 is selected with a small but nonzero probability on
                // row 1. Its down projection is nonfinite, and must be masked.
                if i < 32 {
                    f32::MAX
                } else if i % 2 == 0 {
                    0.0625
                } else {
                    0.125
                }
            })
            .collect();
        let tensors = [
            ("x", Tensor::from_f32(&[1, t, 16], &x).unwrap()),
            (
                "router",
                Tensor::from_f32(&[t, 3], &logits[..t * 3]).unwrap(),
            ),
            (
                "w1",
                Tensor::from_raw(D::Uint8, vec![3, 64, 8], &w1).unwrap(),
            ),
            (
                "s1",
                Tensor::from_f32(&[3, 64, 1], &[0.125f32; 192]).unwrap(),
            ),
            (
                "z1",
                Tensor::from_raw(D::Uint8, vec![3, 64, 1], &[0xf7u8; 192]).unwrap(),
            ),
            (
                "w2",
                Tensor::from_raw(D::Uint8, vec![3, 16, 16], &w2).unwrap(),
            ),
            ("s2", Tensor::from_f32(&[3, 16, 2], &s2).unwrap()),
            (
                "z2",
                Tensor::from_raw(D::Uint8, vec![3, 16, 1], &[0xe9u8; 48]).unwrap(),
            ),
        ];
        let inputs: Vec<_> = tensors
            .iter()
            .map(|(name, tensor)| (*name, tensor))
            .collect();
        let got = fused.run(&inputs).unwrap();
        let reloaded_output = reloaded.run(&inputs).unwrap();
        let got_bits = got[0]
            .to_vec_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        let reloaded_bits = reloaded_output[0]
            .to_vec_f32()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        assert_eq!(
            got_bits, reloaded_bits,
            "private fused model must survive serialization and execute identically"
        );
        let want = reference.run(&inputs).unwrap();
        assert_eq!(got[0].shape, [1, t, 16]);
        let got = got[0].to_vec_f32();
        let want = want[0].to_vec_f32();
        assert!(want[..16].iter().any(|v| v.abs() > 0.01));
        if t > 1 {
            assert!(want[16..32].iter().all(|v| v.is_finite()));
            assert!(want[32..48].iter().all(|v| v.is_nan()));
            assert!(want[48..64].iter().all(|&v| v == 0.0));
        }
        for (got, want) in got.into_iter().zip(want) {
            if want.is_nan() {
                assert!(got.is_nan());
                continue;
            }
            assert!(
                (got - want).abs() <= 1e-6 * (1.0 + want.abs()),
                "{got} != {want}"
            );
        }
    }
}

#[test]
fn affine_moe_declines_observable_routes_and_changed_topk() {
    for expose in [true, false] {
        let Fixture {
            mut graph,
            selected,
            top,
            ..
        } = fixture(2);
        if expose {
            graph.add_output(selected);
        } else {
            graph
                .node_mut(top)
                .attributes
                .insert("largest".into(), A::Int(0));
        }
        let session = InferenceSession::from_graph(graph).unwrap();
        assert!(!session.graph().nodes.values().any(|n| n.op_type == OP));
        assert!(session.graph().nodes.values().any(|n| n.op_type == "TopK"));
    }
}

fn encoded_inputs(
    t: usize,
    h: usize,
    i: usize,
    formats: [Option<Format>; 2],
) -> Vec<(String, Tensor)> {
    let mut x = (0..t * h)
        .map(|j| (j as f32 % 17. - 8.) * 0.13)
        .collect::<Vec<_>>();
    if t > 2 {
        x[2 * h] = f32::NAN;
    }
    let logits = [2., 2., 7., -30., 2., -31., -31., 2., 1., f32::NAN, 1., 1.];
    let mut inputs = vec![
        ("x".into(), Tensor::from_f32(&[1, t, h], &x).unwrap()),
        (
            "router".into(),
            Tensor::from_f32(&[t, 3], &logits[..t * 3]).unwrap(),
        ),
    ];
    for (p, (n, d)) in [(2 * i, h), (h, i)].into_iter().enumerate() {
        let w = format!("w{}", p + 1);
        if let Some(format) = formats[p] {
            let (width, bytes) = format.block();
            let per_expert = n * (d / width) * bytes;
            let mut data = vec![0x11u8; 3 * per_expert];
            // Expert zero is an inactive, nonfinite branch for token one.
            data[..per_expert].fill(0xff);
            inputs.push((
                w,
                Tensor::from_raw(D::Uint8, vec![data.len()], &data).unwrap(),
            ));
        } else {
            let blocks = d / 16;
            inputs.push((
                w,
                Tensor::from_raw(D::Uint8, vec![3, n, d / 2], &vec![0x88; 3 * n * d / 2]).unwrap(),
            ));
            let mut scales = vec![0.013f32; 3 * n * blocks];
            if p == 1 {
                scales[..n * blocks].fill(f32::MAX);
            }
            inputs.push((
                format!("s{}", p + 1),
                Tensor::from_f32(&[3, n, blocks], &scales).unwrap(),
            ));
            inputs.push((
                format!("z{}", p + 1),
                Tensor::from_raw(
                    D::Uint8,
                    vec![3, n, blocks.div_ceil(2)],
                    &vec![0x77; 3 * n * blocks.div_ceil(2)],
                )
                .unwrap(),
            ));
        }
    }
    inputs
}

#[test]
fn whole_routed_moe_fuses_all_canonical_formats_and_mixed_banks_through_serialization() {
    for &format in Format::ALL {
        for formats in [
            [Some(format), Some(format)],
            [Some(format), None],
            [None, Some(format)],
        ] {
            let h = formats[0].map_or(16, |f| f.block().0);
            let i = formats[1].map_or(32, |f| f.block().0);
            let Fixture {
                mut graph, banks, ..
            } = fixture_banks(4, h, i, formats);
            let mut reference =
                InferenceSession::from_graph(unfused_reference(&graph, banks)).unwrap();
            let ids = graph.values.iter().map(|(id, _)| id).collect::<Vec<_>>();
            for id in ids {
                if graph.value(id).name.is_none() {
                    graph.value_mut(id).name = Some(format!("routed_{}", id.0));
                }
            }
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut fused = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(&bytes).unwrap(),
            )
            .unwrap();
            let target = fused.graph().node(
                fused
                    .graph()
                    .value(fused.graph().outputs[0])
                    .producer
                    .unwrap(),
            );
            assert_eq!(target.op_type, OP, "{} {formats:?}", format.name());
            assert_eq!(target.domain, "pkg.nxrt._private");
            assert_eq!(target.inputs.len(), 8);
            for (p, format) in formats.iter().enumerate() {
                if format.is_some() {
                    assert_eq!(&target.inputs[3 + 3 * p..5 + 3 * p], &[None, None]);
                }
            }
            let bytes =
                onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(fused.graph()))
                    .unwrap();
            let mut reloaded = InferenceSession::from_graph(
                onnx_runtime_loader::load_model_bytes(&bytes).unwrap(),
            )
            .unwrap();
            let tensors = encoded_inputs(4, h, i, formats);
            let inputs = tensors
                .iter()
                .map(|(n, t)| (n.as_str(), t))
                .collect::<Vec<_>>();
            let got = fused.run(&inputs).unwrap()[0].to_vec_f32();
            let reloaded = reloaded.run(&inputs).unwrap()[0].to_vec_f32();
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                reloaded.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            let want = reference.run(&inputs).unwrap()[0].to_vec_f32();
            assert_eq!(got.len(), 4 * h);
            assert!(
                want[h..2 * h].iter().all(|v| v.is_finite()),
                "inactive NaN expert must be masked"
            );
            assert!(want[2 * h..3 * h].iter().all(|v| v.is_nan()));
            assert!(want[3 * h..].iter().all(|&v| v == 0.));
            for (index, (&a, &b)) in got.iter().zip(&want).enumerate() {
                assert!(
                    a.to_bits() == b.to_bits() || a.is_nan() && b.is_nan(),
                    "{} {formats:?} output {index}: {a:?} != {b:?}",
                    format.name()
                );
            }
        }
    }
}

#[test]
fn rounded_packed_decoding_and_observable_routes_keep_the_original_graph() {
    for dtype in [D::Float16, D::BFloat16] {
        let Fixture {
            mut graph, banks, ..
        } = fixture_banks(1, 32, 32, [Some(Format::Q4_0); 2]);
        let dq = graph.value(banks[0]).producer.unwrap();
        let mut node = graph.node(dq).clone();
        let rounded = graph.create_value(dtype, static_shape([3, 64, 32]));
        node.outputs = vec![Some(rounded)];
        node.attributes
            .insert("output_dtype".into(), A::Int(dtype.to_onnx() as i64));
        graph.replace_node(dq, node);
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(rounded)], vec![banks[0]]);
        cast.attributes
            .insert("to".into(), A::Int(D::Float32.to_onnx() as i64));
        graph.insert_node(cast);
        let session = InferenceSession::from_graph(graph).unwrap();
        assert!(!session.graph().nodes.values().any(|n| n.op_type == OP));
        assert!(
            session
                .graph()
                .nodes
                .values()
                .any(|n| n.op_type == "GroupedMatMul")
        );
    }
    let Fixture {
        mut graph,
        selected,
        ..
    } = fixture_banks(1, 32, 32, [Some(Format::Q4_0); 2]);
    graph.add_output(selected);
    let session = InferenceSession::from_graph(graph).unwrap();
    assert!(!session.graph().nodes.values().any(|n| n.op_type == OP));
    assert!(session.graph().nodes.values().any(|n| n.op_type == "TopK"));
}

#[test]
fn packed_and_mixed_fusions_use_one_exact_governed_lane_and_trim_it() {
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, MemoryGovernor,
        ProcessMemoryManager,
    };
    use std::sync::Arc;
    let peak = (100 * 4usize).next_multiple_of(align_of::<usize>()) as u64
        + (3 * size_of::<usize>()) as u64;
    for formats in [
        [Some(Format::Q4_0), Some(Format::Q8_0)],
        [Some(Format::Q4_0), None],
        [None, Some(Format::Q8_0)],
    ] {
        for budget in [peak - 1, peak] {
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                budget,
                0,
            )));
            let manager = ProcessMemoryManager::new().unwrap();
            let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
            let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
                onnx_runtime_ep_cpu::DerivedWeightMemory::governed(
                    books.as_ref(),
                    HolderId::new(13),
                )
                .unwrap(),
                Default::default(),
            )
            .unwrap()
            .with_workspace_pool(pool.clone())
            .unwrap();
            let cpu =
                onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)
                    .unwrap();
            let mut graph = fixture_banks(2, 32, 32, formats).graph;
            let ids = graph.values.iter().map(|(id, _)| id).collect::<Vec<_>>();
            for id in ids {
                if graph.value(id).name.is_none() {
                    graph.value_mut(id).name = Some(format!("budget_{}", id.0));
                }
            }
            let bytes = onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph))
                .unwrap();
            let mut session = InferenceSession::builder()
                .model_bytes(&bytes)
                .execution_provider(Arc::new(cpu))
                .build()
                .unwrap();
            assert!(session.graph().nodes.values().any(|n| n.op_type == OP));
            let tensors = encoded_inputs(2, 32, 32, formats);
            let inputs = tensors
                .iter()
                .map(|(n, t)| (n.as_str(), t))
                .collect::<Vec<_>>();
            let report = session
                .prepare_with_device_bindings(&inputs, &mut [])
                .unwrap();
            assert!(report.require_complete().is_err());
            assert_eq!(books.used(Tier::Host), 0);
            if budget < peak {
                assert!(session.run(&inputs).is_err());
                assert_eq!(books.used(Tier::Host), 0);
                assert!(manager.snapshot().unwrap().allocations.is_empty());
                continue;
            }
            let mut identity = None;
            for iteration in 0..4 {
                let output = session.run(&inputs).unwrap();
                assert_eq!(output[0].shape, [1, 2, 32]);
                assert!(output[0].to_vec_f32().iter().all(|v| v.is_finite()));
                let snapshot = manager.snapshot().unwrap();
                assert_eq!(snapshot.allocations.len(), 1);
                assert_eq!(
                    snapshot.allocations[0].identity,
                    *identity.get_or_insert(snapshot.allocations[0].identity)
                );
                assert_eq!(books.used(Tier::Host), peak);
                if iteration == 1 {
                    pool.trim_idle(u64::MAX).unwrap();
                    identity = None;
                    assert_eq!(books.used(Tier::Host), 0);
                }
            }
            drop(session);
            pool.trim_idle(u64::MAX).unwrap();
            assert_eq!(manager.process_used(Tier::Host), 0);
        }
    }
}
