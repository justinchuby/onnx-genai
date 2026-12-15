//! CPU pass composition must preserve packed storage through a trailing bias.
//! Complete values compare to the actual standard DQP/F32 path, not performance.
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, dequantize_packed::Format,
    packed_arithmetic::ActivationArithmetic, static_shape,
};
use onnx_runtime_session::{InferenceSession, Tensor};

const N: usize = 5;

fn payload(format: Format) -> Vec<u8> {
    let (_, bytes) = format.block();
    let mut packed = Vec::with_capacity(N * 2 * bytes);
    for block in 0..N * 2 {
        let mut data = (0..bytes)
            .map(|lane| ((lane * 37 + block * 19 + 11) % 251) as u8)
            .collect::<Vec<_>>();
        // Every bit-coded integer payload is valid. Explicit finite f16 scales
        // keep these authored nonzero wire blocks out of NaN/overflow controls.
        let scale = half::f16::from_f32(0.015625 * (block + 1) as f32).to_bits();
        match format {
            Format::Q8_0 => data[..2].copy_from_slice(&scale.to_le_bytes()),
            Format::Q4K | Format::Q5K => {
                data[..2].copy_from_slice(&scale.to_le_bytes());
                let minimum = half::f16::from_f32(0.0078125 * (block + 1) as f32).to_bits();
                data[2..4].copy_from_slice(&minimum.to_le_bytes());
            }
            Format::Q6K => data[bytes - 2..].copy_from_slice(&scale.to_le_bytes()),
            _ => panic!("fixture declares only original Q8_0/Q4_K/Q5_K/Q6_K blocks"),
        }
        packed.extend_from_slice(&data);
    }
    packed
}

struct Fixture {
    graph: Graph,
    original: WeightRef,
    packed: Vec<u8>,
    k: usize,
    activation_shape: Vec<usize>,
}
fn fixture(
    format: Format,
    leading_shape: &[usize],
    swap: bool,
    expose_decoded: bool,
    override_source: bool,
) -> Fixture {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let k = 2 * format.block().0;
    let mut activation_shape = leading_shape.to_vec();
    activation_shape.push(k);
    let mut output_shape = leading_shape.to_vec();
    output_shape.push(N);
    let a = graph.create_named_value(
        "A",
        DataType::Float32,
        static_shape(activation_shape.iter().copied()),
    );
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([N]));
    graph.add_input(a);
    graph.add_input(bias);
    let packed = payload(format);
    let source = graph.create_named_value("packed", DataType::Uint8, static_shape([packed.len()]));
    let original = WeightRef::Inline(
        TensorData::from_raw(DataType::Uint8, vec![packed.len()], packed.clone()).into(),
    );
    graph.set_initializer(source, original.clone());
    if override_source {
        graph.add_input(source);
    }
    let decoded = graph.create_named_value("decoded", DataType::Float32, static_shape([N, k]));
    let rhs = graph.create_named_value("rhs", DataType::Float32, static_shape([k, N]));
    let base = graph.create_named_value(
        "base",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let y = graph.create_named_value(
        "Y",
        DataType::Float32,
        static_shape(output_shape.iter().copied()),
    );
    let mut dq = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(source)],
        vec![decoded],
    );
    dq.attributes.insert(
        "format".into(),
        Attribute::String(format.name().as_bytes().to_vec()),
    );
    dq.attributes
        .insert("shape".into(), Attribute::Ints(vec![N as i64, k as i64]));
    graph.insert_node(dq);
    let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(decoded)], vec![rhs]);
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![1, 0]));
    graph.insert_node(transpose);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(a), Some(rhs)],
        vec![base],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        if swap {
            vec![Some(bias), Some(base)]
        } else {
            vec![Some(base), Some(bias)]
        },
        vec![y],
    ));
    graph.add_output(y);
    if expose_decoded {
        graph.add_output(decoded);
    }
    Fixture {
        graph,
        original,
        packed,
        k,
        activation_shape,
    }
}
fn count(session: &InferenceSession, op: &str) -> usize {
    session
        .graph()
        .nodes()
        .values()
        .filter(|node| node.op_type == op)
        .count()
}
fn input(shape: &[usize], phase: f32) -> Tensor {
    let values = (0..shape.iter().product::<usize>())
        .map(|i| phase * ((i * 17 % 113) as f32 - 56.) / 57.)
        .collect::<Vec<_>>();
    Tensor::from_f32(shape, &values).unwrap()
}
fn bias(phase: f32) -> Tensor {
    Tensor::from_f32(
        &[N],
        &(0..N)
            .map(|i| phase * ((i as f32 - 2.) * 0.125 + 0.03125))
            .collect::<Vec<_>>(),
    )
    .unwrap()
}
fn compare(actual: &[f32], reference: &[f32], label: &str) {
    assert_eq!(actual.len(), reference.len());
    assert!(
        reference.iter().all(|v| v.is_finite()) && actual.iter().all(|v| v.is_finite()),
        "{label}"
    );
    assert!(
        reference.iter().any(|v| v.abs() > 0.001),
        "nondegenerate reference: {label}"
    );
    // Same predeclared Native packed-vs-standard tolerance as quantized_matmul.
    let scale = reference.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    for (i, (&a, &b)) in actual.iter().zip(reference).enumerate() {
        assert!((a - b).abs() <= 4e-6 * scale, "{label}[{i}] {a} versus {b}");
    }
}

#[test]
fn packed_bias_cpu_passes_keep_streamed_two_input_base_original_add_and_payload_owner() {
    for format in [Format::Q8_0, Format::Q4K, Format::Q5K, Format::Q6K] {
        for leading in [vec![1], vec![3], vec![1, 3], vec![2, 3]] {
            for swap in [false, true] {
                let f = fixture(format, &leading, swap, false, false);
                let original = f.original.clone();
                let packed = f.packed;
                let activation_shape = f.activation_shape;
                let mut output_shape = leading.clone();
                output_shape.push(N);
                let mut session = InferenceSession::from_graph(f.graph).unwrap();
                let mut reference = InferenceSession::from_graph(
                    fixture(format, &leading, swap, true, false).graph,
                )
                .unwrap();
                assert_eq!(count(&session, "BlockQuantizedMatMul"), 1);
                assert_eq!(count(&session, "Add"), 1);
                for op in ["DequantizePacked", "Transpose", "FusedMatMulBias"] {
                    assert_eq!(count(&session, op), 0, "{format:?} {op}");
                }
                assert_eq!(count(&reference, "BlockQuantizedMatMul"), 0);
                assert_eq!(count(&reference, "DequantizePacked"), 1);
                let graph = session.graph();
                let base = graph
                    .nodes()
                    .values()
                    .find(|node| node.op_type == "BlockQuantizedMatMul")
                    .unwrap();
                assert_eq!(
                    base.inputs().len(),
                    2,
                    "LoRA cold base proof retains exactly two inputs"
                );
                assert_eq!(
                    base.attr("_nxrt_stream_decoded_rows")
                        .and_then(Attribute::as_int),
                    Some(1)
                );
                assert_eq!(
                    ActivationArithmetic::from_node(base).unwrap(),
                    ActivationArithmetic::Float32
                );
                let output = base.outputs()[0].unwrap();
                assert_eq!(graph.value(output).name.as_deref(), Some("base"));
                let add = graph
                    .nodes()
                    .values()
                    .find(|node| node.op_type == "Add")
                    .unwrap();
                assert_eq!(
                    add.inputs()[usize::from(swap)],
                    Some(output),
                    "original Add order preserved"
                );
                let rewritten = graph
                    .initializers()
                    .get(&base.inputs()[1].unwrap())
                    .unwrap();
                let (WeightRef::Inline(before), WeightRef::Inline(after)) = (&original, rewritten)
                else {
                    panic!("actual original inline source");
                };
                assert_eq!(before.dims, vec![packed.len()]);
                assert_eq!(after.dims, vec![N, 2, format.block().1]);
                assert_eq!(before.data.as_slice(), packed.as_slice());
                assert_eq!(after.data.as_slice(), packed.as_slice());
                assert!(
                    before.data.shares_owner_with(&after.data),
                    "shape-only lowering retains actual byte owner"
                );
                let mut previous = None;
                for phase in [1., -0.375] {
                    let a = input(&activation_shape, phase);
                    let b = bias(phase);
                    let actual_outputs = session.run(&[("A", &a), ("bias", &b)]).unwrap();
                    let reference_outputs = reference.run(&[("A", &a), ("bias", &b)]).unwrap();
                    assert_eq!(actual_outputs[0].shape, output_shape);
                    assert_eq!(reference_outputs[0].shape, output_shape);
                    let actual = actual_outputs[0].to_vec_f32();
                    let expected = reference_outputs[0].to_vec_f32();
                    assert_eq!(actual.len(), output_shape.iter().product::<usize>());
                    compare(
                        &actual,
                        &expected,
                        &format!("{format:?} leading{leading:?} swap{swap}"),
                    );
                    if let Some(previous) = previous {
                        assert_ne!(
                            actual, previous,
                            "warm invocation consumes actual current A/bias"
                        );
                    }
                    previous = Some(actual);
                }
                let WeightRef::Inline(before) = &original else {
                    unreachable!()
                };
                assert_eq!(before.data.as_slice(), packed.as_slice());
            }
        }
    }
}

#[test]
fn packed_bias_observable_decoded_output_or_overrideable_source_keep_standard_fallback() {
    for (expose, overridable) in [(true, false), (false, true)] {
        let f = fixture(Format::Q4K, &[3], false, expose, overridable);
        let activation_shape = f.activation_shape;
        let k = f.k;
        let packed = Tensor::from_raw(DataType::Uint8, vec![f.packed.len()], &f.packed).unwrap();
        let mut session = InferenceSession::from_graph(f.graph).unwrap();
        assert_eq!(count(&session, "BlockQuantizedMatMul"), 0);
        assert_eq!(count(&session, "DequantizePacked"), 1);
        let a = input(&activation_shape, 1.);
        let b = bias(1.);
        let mut inputs = vec![("A", &a), ("bias", &b)];
        if overridable {
            inputs.push(("packed", &packed));
        }
        let actual = session.run(&inputs).unwrap();
        assert_eq!(actual[0].shape, vec![3, N]);
        assert!(actual[0].to_vec_f32().iter().all(|v| v.is_finite()));
        if expose {
            assert_eq!(actual[1].shape, vec![N, k]);
            assert!(actual[1].to_vec_f32().iter().all(|v| v.is_finite()));
        }
    }
}
