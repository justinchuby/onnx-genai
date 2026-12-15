//! Real CPU execution against independently generated decoded coefficients.
//! LoRA preserves the original packed projection and adds no dense delta matrix.
use onnx_runtime_ir::parameter_overlay::{MatrixAxes, plan_parameter_overlays};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, ValueId, WeightRef, static_shape,
};
use onnx_runtime_session::{InferenceSession, Tensor};
use std::sync::Arc;

const K: usize = 19;
const N: usize = 3;
const BLOCK: usize = 16;
fn constant(
    graph: &mut Graph,
    name: &str,
    dtype: DataType,
    shape: &[usize],
    bytes: Vec<u8>,
) -> ValueId {
    let value = graph.create_named_value(name, dtype, static_shape(shape.iter().copied()));
    graph.set_initializer(
        value,
        WeightRef::Inline(Arc::new(TensorData::from_raw(dtype, shape.to_vec(), bytes))),
    );
    value
}
fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
struct Model {
    graph: Graph,
    coefficients: Vec<f32>,
    packed: Vec<u8>,
    bias: Vec<f32>,
    nodes: Vec<NodeId>,
    source: ValueId,
}
fn model(bits: usize, asymmetric: bool, bias: bool, shared: bool) -> Model {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.set_opset_import(String::new(), 17);
    graph.set_opset_import("com.microsoft", 1);
    let blocks = K.div_ceil(BLOCK);
    let blob = BLOCK * bits / 8;
    let levels = 1usize << bits;
    let mut packed = vec![0u8; N * blocks * blob];
    let mut points = vec![0u8; N * (blocks * bits).div_ceil(8)];
    let mut scales = Vec::new();
    let mut coefficients = vec![0.; N * K];
    for n in 0..N {
        for block in 0..blocks {
            let scale = ((n + 1) * (block + 1)) as f32 * 0.25;
            scales.push(scale);
            let zero = if asymmetric {
                (n + block) % levels
            } else {
                levels / 2
            };
            if asymmetric {
                let index = n * (blocks * bits).div_ceil(8) + block * bits / 8;
                points[index] |= (zero << (block * bits % 8)) as u8;
            }
            for lane in 0..BLOCK {
                let k = block * BLOCK + lane;
                // Nonzero tail padding must not become logical coefficients.
                let q = if k < K {
                    (n + 2 * k) % levels
                } else {
                    levels - 1
                };
                let index = (n * blocks + block) * blob + lane * bits / 8;
                packed[index] |= (q << (lane * bits % 8)) as u8;
                if k < K {
                    coefficients[n * K + k] = (q as f32 - zero as f32) * scale;
                }
            }
        }
    }
    let source = constant(
        &mut graph,
        "logical.coefficients",
        DataType::Uint8,
        &[N, blocks, blob],
        packed.clone(),
    );
    let scales = constant(
        &mut graph,
        "scales",
        DataType::Float32,
        &[N * blocks],
        floats(&scales),
    );
    let points = asymmetric.then(|| {
        constant(
            &mut graph,
            "points",
            DataType::Uint8,
            &[N * (blocks * bits).div_ceil(8)],
            points,
        )
    });
    let bias_values = if bias {
        vec![0.25, -0.5, 1.]
    } else {
        vec![0.; N]
    };
    let bias = bias.then(|| {
        constant(
            &mut graph,
            "bias",
            DataType::Float32,
            &[N],
            floats(&bias_values),
        )
    });
    let activation =
        graph.create_named_value("activation", DataType::Float32, static_shape([2, 1, K]));
    graph.add_input(activation);
    let alias = graph.create_named_value(
        "packed.view",
        DataType::Uint8,
        static_shape([N, blocks, blob]),
    );
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(source)],
        vec![alias],
    ));
    let mut nodes = Vec::new();
    for site in 0..if shared { 2 } else { 1 } {
        let output = graph.create_named_value(
            format!("output{site}"),
            DataType::Float32,
            static_shape([2, 1, N]),
        );
        let mut node = Node::new(
            NodeId(0),
            "MatMulNBits",
            vec![
                Some(activation),
                Some(if site == 0 { source } else { alias }),
                Some(scales),
                points,
                None,
                bias,
            ],
            vec![output],
        );
        node.set_domain("com.microsoft");
        for (name, value) in [("K", K), ("N", N), ("block_size", BLOCK), ("bits", bits)] {
            node.attributes
                .insert(name.into(), Attribute::Int(value as i64));
        }
        nodes.push(graph.insert_node(node));
        graph.add_output(output);
    }
    graph.add_output(source);
    Model {
        graph,
        coefficients,
        packed,
        bias: bias_values,
        nodes,
        source,
    }
}
fn activation() -> Vec<f32> {
    let mut x = vec![0.; 2 * K];
    x[0] = 0.5;
    x[K - 1] = 0.25;
    x[K] = -0.25;
    x[2 * K - 1] = 1.;
    x
}
fn factors() -> (Vec<f32>, Vec<f32>) {
    let u = vec![1., -0.5, -2., 0.25, 0.5, 1.5];
    let mut v = vec![0.; 2 * K];
    v[0] = 2.;
    v[K - 1] = -1.;
    v[K] = 0.5;
    v[2 * K - 1] = 3.;
    (u, v)
}
#[test]
fn packed_base_low_rank_updates_match_scalar_coefficients_tail_bias_alias_sites_and_masks() {
    for bits in [2, 4, 8] {
        for asymmetric in [false, true] {
            for bias in [false, true] {
                let mut model = model(bits, asymmetric, bias, true);
                if bias {
                    let other_bias = constant(
                        &mut model.graph,
                        "second.site.bias",
                        DataType::Float32,
                        &[N],
                        floats(
                            &model
                                .bias
                                .iter()
                                .map(|value| value + 0.75)
                                .collect::<Vec<_>>(),
                        ),
                    );
                    model
                        .graph
                        .replace_input(model.nodes[1], 5, Some(other_bias));
                }
                let baseline_node_count = model.nodes.len();
                let source = model.source;
                let plan =
                    plan_parameter_overlays(model.graph, &["logical.coefficients".into()]).unwrap();
                let parameter = &plan.parameters()[0];
                assert_eq!(parameter.initializer(), source);
                assert_eq!((parameter.rows(), parameter.columns()), (N, K));
                assert_eq!(parameter.output_dtype(), DataType::Float32);
                assert_eq!(parameter.required_axes(), Some(MatrixAxes::OutIn));
                assert_eq!(parameter.uses().len(), baseline_node_count);
                let lowered = plan.lower().unwrap();
                let ports = lowered.inputs()[0].clone();
                let (graph, _) = lowered.into_parts();
                assert_eq!(
                    graph
                        .nodes()
                        .iter()
                        .filter(|(_, n)| n.op_type == "MatMulNBits")
                        .count(),
                    2
                );
                let mut session = InferenceSession::from_graph(graph).unwrap();
                let allocator = session.host_tensor_allocator().unwrap();
                let x = activation();
                let (u, v) = factors();
                let activation = allocator.from_f32(&[2, 1, K], &x).unwrap();
                let enabled = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
                let mask = Tensor::from_raw(DataType::Bool, vec![2, 1, 1], &[1, 0]).unwrap();
                let u = allocator.from_f32(&[N, 2], &u).unwrap();
                let v = allocator.from_f32(&[2, K], &v).unwrap();
                let baseline = session.run(&[("activation", &activation)]).unwrap();
                let actual = session
                    .run(&[
                        ("activation", &activation),
                        (ports.active(), &enabled),
                        (ports.left_factor(), &u),
                        (ports.right_factor(), &v),
                        (ports.output_mask(), &mask),
                    ])
                    .unwrap();
                let (uf, vf) = factors();
                for site in 0..2 {
                    for row in 0..2 {
                        for n in 0..N {
                            let base = model.bias[n]
                                + if bias && site == 1 { 0.75 } else { 0. }
                                + (0..K)
                                    .map(|k| x[row * K + k] * model.coefficients[n * K + k])
                                    .sum::<f32>();
                            let delta = (0..2)
                                .map(|r| {
                                    uf[n * 2 + r]
                                        * (0..K)
                                            .map(|k| x[row * K + k] * vf[r * K + k])
                                            .sum::<f32>()
                                })
                                .sum::<f32>();
                            let expected = base + if row == 0 { delta } else { 0. };
                            let value = actual[site].try_as_slice_f32().unwrap()[row * N + n];
                            assert!(
                                (value - expected).abs() < 1e-5,
                                "bits={bits} asymmetric={asymmetric} bias={bias} row={row} n={n}: {value} != {expected}"
                            );
                            assert_eq!(
                                baseline[site].try_as_slice_f32().unwrap()[row * N + n],
                                base
                            );
                        }
                    }
                }
                assert_eq!(actual[2].as_bytes(), model.packed);
                let reset = session.run(&[("activation", &activation)]).unwrap();
                assert_eq!(reset[0].as_bytes(), baseline[0].as_bytes());
            }
        }
    }
}
#[test]
fn inconsistent_decode_contracts_and_dynamic_quantization_refuse_before_lowering() {
    for what in [
        "scales",
        "geometry",
        "encoding",
        "encoding_default_presence",
        "rounding",
        "dynamic",
        "zero_points",
        "groups",
    ] {
        let mut model = model(4, false, false, true);
        match what {
            "scales" => {
                let other = constant(
                    &mut model.graph,
                    "other.scales",
                    DataType::Float32,
                    &[6],
                    floats(&[1.; 6]),
                );
                model.graph.replace_input(model.nodes[1], 2, Some(other));
            }
            "zero_points" => {
                let other = constant(
                    &mut model.graph,
                    "other.zeros",
                    DataType::Uint8,
                    &[N],
                    vec![0; N],
                );
                model.graph.replace_input(model.nodes[1], 3, Some(other));
            }
            "groups" => {
                let other = constant(
                    &mut model.graph,
                    "other.groups",
                    DataType::Int32,
                    &[K],
                    vec![0; K * 4],
                );
                model.graph.replace_input(model.nodes[1], 4, Some(other));
            }
            "geometry" => {
                model
                    .graph
                    .node_mut(model.nodes[1])
                    .attributes_mut()
                    .insert("K".into(), Attribute::Int(18));
            }
            "encoding" => {
                model
                    .graph
                    .node_mut(model.nodes[1])
                    .attributes_mut()
                    .insert("weight_prepacked".into(), Attribute::Int(1));
            }
            "encoding_default_presence" => {
                // No public v1 declaration proves this extension's omitted
                // value. Do not infer the CPU provider's private default.
                model
                    .graph
                    .node_mut(model.nodes[1])
                    .attributes_mut()
                    .insert("weight_prepacked".into(), Attribute::Int(0));
            }
            "rounding" => {
                model
                    .graph
                    .node_mut(model.nodes[1])
                    .attributes_mut()
                    .insert("_nxrt_round_affine_weights".into(), Attribute::Int(1));
            }
            "dynamic" => {
                let scale = model.graph.node(model.nodes[0]).inputs()[2].unwrap();
                model.graph.add_input(scale);
            }
            _ => unreachable!(),
        }
        let error = plan_parameter_overlays(model.graph, &["logical.coefficients".into()])
            .err()
            .expect("unproved coefficient sources must be refused");
        let text = error.to_string();
        assert!(
            text.contains("logical.coefficients") && text.contains("MatMulNBits"),
            "{what}: {text}"
        );
        assert!(
            text.contains("contract") || text.contains("immutable"),
            "{what}: {text}"
        );
    }
}

fn narrow(dtype: DataType, values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| match dtype {
            DataType::Float16 => half::f16::from_f32(value).to_bits().to_le_bytes(),
            DataType::BFloat16 => half::bf16::from_f32(value).to_bits().to_le_bytes(),
            _ => unreachable!("half-precision fixture"),
        })
        .collect()
}
fn rounded(dtype: DataType, value: f32) -> f32 {
    match dtype {
        DataType::Float16 => half::f16::from_f32(value).to_f32(),
        DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
        _ => unreachable!(),
    }
}
fn half_values(dtype: DataType, tensor: &Tensor) -> Vec<f32> {
    tensor
        .as_bytes()
        .chunks_exact(2)
        .map(|bytes| {
            let bits = u16::from_le_bytes(bytes.try_into().unwrap());
            match dtype {
                DataType::Float16 => half::f16::from_bits(bits).to_f32(),
                DataType::BFloat16 => half::bf16::from_bits(bits).to_f32(),
                _ => unreachable!(),
            }
        })
        .collect()
}
#[test]
fn packed_half_bases_use_f32_factors_and_preserve_original_projection_rounding() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        for bits in [2, 4, 8] {
            let mut model = model(bits, true, true, false);
            let values = model
                .graph
                .values()
                .iter()
                .map(|(id, _)| id)
                .collect::<Vec<_>>();
            for id in values {
                let mut value = model.graph.value_mut(id);
                if value.dtype() == DataType::Float32 {
                    value.set_tensor_facts(dtype, value.shape().to_vec());
                }
            }
            for (_, weight) in model.graph.initializers_mut() {
                if weight.dtype() == DataType::Float32 {
                    let WeightRef::Inline(tensor) = weight else {
                        unreachable!("authored inline fixture")
                    };
                    let values = tensor
                        .data
                        .chunks_exact(4)
                        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                        .collect::<Vec<_>>();
                    *weight = WeightRef::Inline(Arc::new(TensorData::from_raw(
                        dtype,
                        tensor.dims.clone(),
                        narrow(dtype, &values),
                    )));
                }
            }
            let plan =
                plan_parameter_overlays(model.graph, &["logical.coefficients".into()]).unwrap();
            assert_eq!(plan.parameters()[0].output_dtype(), dtype);
            assert_eq!(plan.parameters()[0].overlay_dtype(), DataType::Float32);
            let lowered = plan.lower().unwrap();
            let ports = lowered.inputs()[0].clone();
            let mut session = InferenceSession::from_graph(lowered.into_parts().0).unwrap();
            let allocator = session.host_tensor_allocator().unwrap();
            let x = activation();
            let (u, v) = factors();
            let encoded = narrow(dtype, &x);
            let activation = allocator
                .fill(dtype, vec![2, 1, K], |bytes| {
                    bytes.copy_from_slice(&encoded);
                    Ok(())
                })
                .unwrap();
            let u_tensor = allocator.from_f32(&[N, 2], &u).unwrap();
            let v_tensor = allocator.from_f32(&[2, K], &v).unwrap();
            let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
            let baseline = session.run(&[("activation", &activation)]).unwrap();
            let actual = session
                .run(&[
                    ("activation", &activation),
                    (ports.active(), &active),
                    (ports.left_factor(), &u_tensor),
                    (ports.right_factor(), &v_tensor),
                ])
                .unwrap();
            let values = half_values(dtype, &actual[0]);
            let original = half_values(dtype, &baseline[0]);
            for row in 0..2 {
                for n in 0..N {
                    let base = rounded(
                        dtype,
                        model.bias[n]
                            + (0..K)
                                .map(|k| x[row * K + k] * model.coefficients[n * K + k])
                                .sum::<f32>(),
                    );
                    assert_eq!(original[row * N + n], base);
                    let delta = (0..2)
                        .map(|r| {
                            u[n * 2 + r]
                                * (0..K).map(|k| x[row * K + k] * v[r * K + k]).sum::<f32>()
                        })
                        .sum::<f32>();
                    assert_eq!(
                        values[row * N + n],
                        rounded(dtype, base + delta),
                        "{dtype:?} bits={bits} row={row} n={n}"
                    );
                }
            }
            assert_eq!(actual[1].as_bytes(), model.packed);
            assert_eq!(
                session.run(&[("activation", &activation)]).unwrap()[0].as_bytes(),
                baseline[0].as_bytes()
            );
        }
    }
}
#[test]
fn ordinary_double_matrix_keeps_double_factor_and_activation_precision() {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.set_opset_import(String::new(), 17);
    let a = graph.create_named_value("activation", DataType::Float64, static_shape([1, 2]));
    graph.add_input(a);
    let weight = constant(
        &mut graph,
        "double.source",
        DataType::Float64,
        &[2, 2],
        [1_f64, 2., 3., 4.]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    );
    let y = graph.create_named_value("result", DataType::Float64, static_shape([1, 2]));
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(weight)],
        vec![y],
    ));
    let lowered = plan_parameter_overlays(graph, &["double.source".into()])
        .unwrap()
        .lower()
        .unwrap();
    let ports = lowered.inputs()[0].clone();
    assert_eq!(ports.factor_dtype(), DataType::Float64);
    let mut session = InferenceSession::from_graph(lowered.into_parts().0).unwrap();
    let allocator = session.host_tensor_allocator().unwrap();
    let tensor = |shape: Vec<usize>, values: &[f64]| {
        allocator
            .fill(DataType::Float64, shape, |bytes| {
                for (chunk, value) in bytes.chunks_exact_mut(8).zip(values) {
                    chunk.copy_from_slice(&value.to_le_bytes());
                }
                Ok(())
            })
            .unwrap()
    };
    let a = tensor(vec![1, 2], &[2., -1.]);
    let u = tensor(vec![2, 1], &[0.5, -1.]);
    let v = tensor(vec![1, 2], &[2., 0.25]);
    let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let actual = session
        .run(&[
            ("activation", &a),
            (ports.active(), &active),
            (ports.left_factor(), &u),
            (ports.right_factor(), &v),
        ])
        .unwrap();
    let observed = actual[0]
        .as_bytes()
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(observed, [3., 0.5]);
}

#[test]
fn fixed_group_indices_and_identity_decode_operands_preserve_one_coefficient_source() {
    for bits in [2, 4, 8] {
        let mut model = model(bits, true, true, true);
        let groups = (0..K)
            .map(|k| ((k + 1) % K.div_ceil(BLOCK)) as i32)
            .collect::<Vec<_>>();
        let group = constant(
            &mut model.graph,
            "groups",
            DataType::Int32,
            &[K],
            groups.iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        for &node in &model.nodes {
            model.graph.replace_input(node, 4, Some(group));
        }
        for slot in [2, 3, 4] {
            let original = model.graph.node(model.nodes[0]).inputs()[slot].unwrap();
            let value = model.graph.value(original);
            let alias = model.graph.create_named_value(
                format!("decode.alias{slot}"),
                value.dtype(),
                value.shape().to_vec(),
            );
            model.graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(original)],
                vec![alias],
            ));
            model.graph.replace_input(model.nodes[1], slot, Some(alias));
        }
        // The schema's int4 default and explicit bits=4 denote one encoding.
        if bits == 4 {
            model
                .graph
                .node_mut(model.nodes[1])
                .attributes_mut()
                .remove("bits");
        }
        model
            .graph
            .node_mut(model.nodes[1])
            .attributes_mut()
            .insert("accuracy_level".into(), Attribute::Int(1));
        for n in 0..N {
            for (k, &group) in groups.iter().enumerate() {
                let group = group as usize;
                let q = (n + 2 * k) % (1 << bits);
                let zero = (n + group) % (1 << bits);
                model.coefficients[n * K + k] =
                    (q as f32 - zero as f32) * ((n + 1) * (group + 1)) as f32 * 0.25;
            }
        }
        let lowered = plan_parameter_overlays(model.graph, &["logical.coefficients".into()])
            .unwrap()
            .lower()
            .unwrap();
        let ports = lowered.inputs()[0].clone();
        let mut session = InferenceSession::from_graph(lowered.into_parts().0).unwrap();
        let allocator = session.host_tensor_allocator().unwrap();
        let x = activation();
        let (u, v) = factors();
        let a = allocator.from_f32(&[2, 1, K], &x).unwrap();
        let u_tensor = allocator.from_f32(&[N, 2], &u).unwrap();
        let v_tensor = allocator.from_f32(&[2, K], &v).unwrap();
        let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        let values = session
            .run(&[
                ("activation", &a),
                (ports.active(), &active),
                (ports.left_factor(), &u_tensor),
                (ports.right_factor(), &v_tensor),
            ])
            .unwrap();
        for (site, value) in values.iter().take(2).enumerate() {
            for row in 0..2 {
                for n in 0..N {
                    let base = model.bias[n]
                        + (0..K)
                            .map(|k| x[row * K + k] * model.coefficients[n * K + k])
                            .sum::<f32>();
                    let delta = (0..2)
                        .map(|r| {
                            u[n * 2 + r]
                                * (0..K).map(|k| x[row * K + k] * v[r * K + k]).sum::<f32>()
                        })
                        .sum::<f32>();
                    assert_eq!(
                        value.try_as_slice_f32().unwrap()[row * N + n],
                        base + delta,
                        "bits={bits} site={site} row={row} n={n}"
                    );
                }
            }
        }
        assert_eq!(values[2].as_bytes(), model.packed);
    }
}
