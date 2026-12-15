//! Standard softmax-first graph with independently placed projections. The
//! oracle retains original decoded banks, full activation and ordered combine.
use super::*;
use onnx_runtime_ir::dequantize_packed::Format;
use onnx_runtime_ort_testkit::routed_moe::{softmax_first_fixture, unfused_reference};

const HIDDEN: usize = 16;
const INTERMEDIATE: usize = 16;
fn fixture(rows: usize) -> (Graph, Graph) {
    encoded_fixture(rows, HIDDEN, INTERMEDIATE, [None; 2])
}
fn encoded_fixture(
    rows: usize,
    hidden: usize,
    intermediate: usize,
    formats: [Option<Format>; 2],
) -> (Graph, Graph) {
    let source = softmax_first_fixture(rows, 2, hidden, intermediate, 16, formats);
    let mut graph = source.graph;
    let banks = graph.inputs().to_vec();
    for id in banks {
        let value = graph.value(id);
        let name = value.name.as_deref().unwrap();
        if matches!(name, "x" | "router") {
            continue;
        }
        let shape = onnx_runtime_ir::as_static_shape(value.tensor_shape().unwrap()).unwrap();
        let count = shape.iter().product::<usize>();
        let dtype = value.dtype();
        let bytes = match dtype {
            DataType::Uint8
                if matches!(name, "w1" | "w2") && formats[usize::from(name == "w2")].is_some() =>
            {
                let bank = usize::from(name == "w2");
                let format = formats[bank].unwrap();
                let (_, block_bytes) = format.block();
                assert!(count.is_multiple_of(block_bytes));
                let mut payload = Vec::with_capacity(count);
                for block in 0..count / block_bytes {
                    // Finite, nonzero half scale; all remaining bytes are codes.
                    payload.extend_from_slice(
                        &(if bank == 0 { 0x2800u16 } else { 0x2400u16 }).to_le_bytes(),
                    );
                    match format {
                        Format::Q4_0 => payload.extend((0..16).map(|j| {
                            let low = 9 + (block + j) % 6;
                            let high = 9 + (block * 3 + j * 5) % 6;
                            ((high << 4) | low) as u8
                        })),
                        Format::Q8_0 => {
                            payload.extend((0..32).map(|j| (1 + (block * 3 + j) % 7) as u8))
                        }
                        _ => panic!(
                            "this finite fixture supports Q4_0/Q8_0; supply a format-specific legal block"
                        ),
                    }
                }
                assert_eq!(payload.len(), count);
                payload
            }
            DataType::Uint8 => (0..count)
                .map(|i| {
                    if name.starts_with('z') {
                        0x77
                    } else {
                        0x88 + (i % 3) as u8
                    }
                })
                .collect::<Vec<_>>(),
            DataType::Float32 => (0..count)
                .flat_map(|i| ((1 + i % 5) as f32 / 256.).to_le_bytes())
                .collect(),
            _ => panic!("unexpected source bank dtype"),
        };
        graph.remove_input(
            graph
                .inputs()
                .iter()
                .position(|&input| input == id)
                .unwrap(),
        );
        graph.set_initializer(id, aligned_fixture_weight(dtype, shape, &bytes));
    }
    let oracle = unfused_reference(&graph, source.banks);
    (graph, oracle)
}
fn compare(
    session: &mut crate::InferenceSession,
    reference: &mut crate::InferenceSession,
    rows: usize,
    logits: &[f32],
) -> Vec<f32> {
    let hidden = session
        .graph()
        .inputs()
        .iter()
        .find_map(|&id| {
            let value = session.graph().value(id);
            (value.name.as_deref() == Some("x")).then(|| {
                value
                    .tensor_shape()
                    .unwrap()
                    .last()
                    .unwrap()
                    .as_static()
                    .unwrap()
            })
        })
        .unwrap();
    assert_eq!(logits.len(), rows * 3);
    let x = Tensor::from_f32(
        &[rows, hidden],
        &(0..rows * hidden)
            .map(|i| (i % 7) as f32 / 32. + 0.125)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let router = Tensor::from_f32(&[1, rows, 3], logits).unwrap();
    let inputs = [("x", &x), ("router", &router)];
    let expected = reference.run(&inputs).unwrap()[0].to_vec_f32();
    let outputs = session.run(&inputs).unwrap();
    assert_eq!(outputs[0].shape, [rows, hidden]);
    let actual = outputs[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            if b.is_nan() {
                a.is_nan()
            } else if b.is_infinite() {
                *a == b
            } else {
                a.is_finite() && (*a - b).abs() <= 0.0002 * (1. + b.abs())
            },
            "softmax-first placed={a}, original={b}"
        );
    }
    actual
}
fn authored(graph: Graph) -> Graph {
    let session = crate::InferenceSession::from_graph(graph).unwrap();
    assert_eq!(
        session
            .graph()
            .nodes()
            .values()
            .filter(|node| { node.op_type == onnx_runtime_ir::routed_moe::softmax_first::OP })
            .count(),
        1,
        "ordinary Native preparation must produce the private source contract"
    );
    session.graph().clone()
}
fn warm_and_split(hardware: bool) {
    warm_and_split_source(hardware, false);
}
fn warm_and_split_source(hardware: bool, private: bool) {
    let (graph, oracle) = fixture(1);
    let graph = if private { authored(graph) } else { graph };
    let mut reference = crate::InferenceSession::from_graph(oracle).unwrap();
    // First bank fits two experts; the smaller down bank fits all three.
    let first_expert_bytes = 2 * INTERMEDIATE * (HIDDEN / 2 + 4 + 1);
    let (mut session, observation) =
        configured_impl(graph, (2 * first_expert_bytes) as u64, 1., 2, hardware);
    let graph = session.graph();
    for (op, count) in [
        ("Softmax", 1),
        ("TopK", 1),
        ("Exp", 1),
        ("ReduceSum", 1),
        (onnx_runtime_ir::quantized_grouped::OP, 2),
        (onnx_runtime_ir::routed_moe::softmax_first::OP, 0),
    ] {
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == op)
                .count(),
            count,
            "{op}"
        );
    }
    for (logits, calls) in [([3., 2., 1.], 4), ([1., 3., 2.], 3), ([3., 2., 1.], 4)] {
        let before = observation.calls.load(Ordering::Relaxed);
        let output = compare(&mut session, &mut reference, 1, &logits);
        assert!(
            output
                .iter()
                .any(|value| value.is_finite() && value.abs() > 1e-6)
        );
        assert_eq!(observation.calls.load(Ordering::Relaxed) - before, calls);
    }
}
#[test]
fn softmax_first_cached_projections_keep_complete_activation_and_split_cpu_misses() {
    // Two routed rows each contribute 16 Exp elements; only the complete tensor
    // reaches SIMD_MIN_LEN=32. Per-expert activation would choose another path.
    warm_and_split(false);
}
#[test]
#[ignore = "requires real resource-enabled GPU plugin with affine expert-body support"]
fn softmax_first_cached_projections_gpu_keep_original_standard_graph_semantics() {
    warm_and_split(true);
    dynamic_rows(true);
}
#[test]
fn softmax_first_cached_projections_preserve_zero_nonfinite_probabilities_and_retry() {
    nonfinite_and_retry(false);
    nonfinite_and_retry(true);
}
fn nonfinite_and_retry(private: bool) {
    let (graph, oracle) = fixture(4);
    let graph = if private { authored(graph) } else { graph };
    let mut reference = crate::InferenceSession::from_graph(oracle).unwrap();
    let (mut session, observation) = configured(graph, 4096, 0., 16);
    let logits = [3., 2., 1., -1000., 0., -2000., f32::NAN, 1., 2., 0., 0., 0.];
    let previous = compare(&mut session, &mut reference, 4, &logits);
    assert!(previous.iter().any(|value| value.is_nan()));
    assert!(observation.calls.load(Ordering::Relaxed) > 0);
    let x = Tensor::from_f32(&[4, HIDDEN], &vec![0.25; 4 * HIDDEN]).unwrap();
    let router = Tensor::from_f32(&[1, 4, 3], &logits).unwrap();
    observation.failures.store(true, Ordering::Relaxed);
    assert!(
        session
            .run(&[("x", &x), ("router", &router)])
            .unwrap_err()
            .to_string()
            .contains("injected cached expert failure")
    );
    observation.failures.store(false, Ordering::Relaxed);
    let current = compare(&mut session, &mut reference, 4, &logits);
    for (a, b) in current.iter().zip(previous) {
        assert!(if b.is_nan() {
            a.is_nan()
        } else {
            a.to_bits() == b.to_bits()
        });
    }
}

fn dynamic_rows(hardware: bool) {
    dynamic_source(hardware, false);
}
fn dynamic_source(hardware: bool, private: bool) {
    let (graph, mut oracle) = fixture(5);
    let mut graph = if private { authored(graph) } else { graph };
    for source in [&mut graph, &mut oracle] {
        let tokens = source.intern_symbol("placed_tokens");
        let routes = source.intern_symbol("placed_routes");
        let ids: Vec<_> = source.values().iter().map(|(id, _)| id).collect();
        for id in ids {
            let new_shape = source
                .value(id)
                .shape()
                .iter()
                .map(|&dim| match dim {
                    onnx_runtime_ir::Dim::Static(5) => onnx_runtime_ir::Dim::Symbolic(tokens),
                    onnx_runtime_ir::Dim::Static(10) => onnx_runtime_ir::Dim::Symbolic(routes),
                    dim => dim,
                })
                .collect();
            source.value_mut(id).set_shape(new_shape);
        }
    }
    let mut reference = crate::InferenceSession::from_graph(oracle).unwrap();
    let (mut session, observation) = configured_impl(graph, 832, 1., 16, hardware);
    assert!(
        !session
            .graph()
            .nodes()
            .values()
            .any(|node| node.op_type == onnx_runtime_ir::routed_moe::softmax_first::OP)
    );
    for rows in [0, 1, 2, 0, 3, 9, 1] {
        let logits: Vec<_> = [3., 2., 1., 1., 3., 2., -1000., 0., -2000.]
            .into_iter()
            .cycle()
            .take(rows * 3)
            .collect();
        let before = observation.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, rows, &logits);
        let calls = observation.calls.load(Ordering::Relaxed) - before;
        if rows == 0 {
            assert_eq!(calls, 0);
        } else {
            assert!(calls > 0);
        }
    }
}
#[test]
fn softmax_first_cached_projections_reuse_dynamic_empty_and_large_row_specializations() {
    dynamic_rows(false);
}

#[test]
fn authored_softmax_first_cached_projections_preserve_full_activation_and_cpu_misses() {
    warm_and_split_source(false, true);
    dynamic_source(false, true);
}

#[test]
#[ignore = "requires an explicitly configured real MLX expert target"]
fn authored_softmax_first_cached_projections_execute_real_mlx() {
    warm_and_split_source(true, true);
    dynamic_source(true, true);
}

#[test]
fn authored_softmax_first_packed_and_mixed_projections_execute_against_unfused_oracle() {
    for formats in [
        [Some(Format::Q4_0), Some(Format::Q4_0)],
        [Some(Format::Q4_0), None],
        [None, Some(Format::Q4_0)],
        [Some(Format::Q4_0), Some(Format::Q8_0)],
    ] {
        let (graph, oracle) = encoded_fixture(2, 32, 32, formats);
        // Fund actual immutable bank payloads for all experts, without an
        // affine-only byte formula or a quota per selected expert.
        let cache_bytes = graph
            .initializers()
            .iter()
            .filter_map(|(&id, weight)| {
                let name = graph.value(id).name.as_deref()?;
                if !matches!(name, "w1" | "s1" | "z1" | "w2" | "s2" | "z2") {
                    return None;
                }
                match weight {
                    onnx_runtime_ir::WeightRef::Inline(t) => Some(t.data.len() as u64),
                    _ => None,
                }
            })
            .sum::<u64>();
        assert!(cache_bytes > 0);
        let graph = authored(graph);
        let mut reference = crate::InferenceSession::from_graph(oracle).unwrap();
        let (mut session, observation) = configured(graph, cache_bytes, 1.0, 4);
        assert!(
            !session
                .graph()
                .nodes()
                .values()
                .any(|n| n.op_type == onnx_runtime_ir::routed_moe::softmax_first::OP)
        );
        assert_eq!(
            session
                .graph()
                .nodes()
                .values()
                .filter(|n| n.op_type == "Exp")
                .count(),
            1
        );
        for op in [
            onnx_runtime_ir::quantized_grouped::OP,
            onnx_runtime_ir::quantized_grouped::PACKED_OP,
        ] {
            let packed = formats.iter().filter(|f| f.is_some()).count();
            let expected = if op == onnx_runtime_ir::quantized_grouped::PACKED_OP {
                packed
            } else {
                2 - packed
            };
            assert_eq!(
                session
                    .graph()
                    .nodes()
                    .values()
                    .filter(|n| n.op_type == op)
                    .count(),
                expected
            );
        }
        let a = [3., 2., 1., 3., 2., 1.];
        let b = [1., 3., 2., 1., 3., 2.];
        let mut first = None;
        for (turn, logits) in [&a, &a, &b, &a, &a].into_iter().enumerate() {
            let before = observation.calls.load(Ordering::Relaxed);
            let output = compare(&mut session, &mut reference, 2, logits);
            assert!(output.iter().all(|v| v.is_finite()));
            assert!(output.iter().any(|v| v.abs() > 0.001));
            if turn == 0 {
                first = Some(output);
            } else if turn != 2 {
                for (&actual, &initial) in output.iter().zip(first.as_ref().unwrap()) {
                    assert!((actual - initial).abs() <= 0.0002 * (1.0 + initial.abs()));
                }
                assert!(
                    observation.calls.load(Ordering::Relaxed) > before,
                    "warm expert bodies must actually execute"
                );
            }
        }
        assert!(observation.calls.load(Ordering::Relaxed) > 0);
    }
}
