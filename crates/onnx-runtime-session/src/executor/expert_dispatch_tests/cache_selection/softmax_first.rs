//! Standard softmax-first graph with independently placed projections. The
//! oracle retains original decoded banks, full activation and ordered combine.
use super::*;
use onnx_runtime_ir::dequantize_packed::Format;
use onnx_runtime_ort_testkit::routed_moe::{softmax_first_fixture, unfused_reference};

const HIDDEN: usize = 16;
const INTERMEDIATE: usize = 16;
fn fixture(rows: usize) -> (Graph, Graph) {
    let source = softmax_first_fixture(rows, 2, HIDDEN, INTERMEDIATE, 16, [None::<Format>; 2]);
    let mut graph = source.graph;
    let banks = graph.inputs.clone();
    for id in banks {
        let value = graph.value(id);
        let name = value.name.as_deref().unwrap();
        if matches!(name, "x" | "router") {
            continue;
        }
        let shape = onnx_runtime_ir::as_static_shape(value.tensor_shape().unwrap()).unwrap();
        let count = shape.iter().product::<usize>();
        let dtype = value.dtype;
        let bytes = match dtype {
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
        graph.remove_input(graph.inputs.iter().position(|&input| input == id).unwrap());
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
    assert_eq!(logits.len(), rows * 3);
    let x = Tensor::from_f32(
        &[rows, HIDDEN],
        &(0..rows * HIDDEN)
            .map(|i| (i % 7) as f32 / 32. + 0.125)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let router = Tensor::from_f32(&[1, rows, 3], logits).unwrap();
    let inputs = [("x", &x), ("router", &router)];
    let expected = reference.run(&inputs).unwrap()[0].to_vec_f32();
    let outputs = session.run(&inputs).unwrap();
    assert_eq!(outputs[0].shape, [rows, HIDDEN]);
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
fn warm_and_split(hardware: bool) {
    let (graph, oracle) = fixture(1);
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
                .nodes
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
    let (graph, oracle) = fixture(4);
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
    let (mut graph, mut oracle) = fixture(5);
    for source in [&mut graph, &mut oracle] {
        let tokens = source.intern_symbol("placed_tokens");
        let routes = source.intern_symbol("placed_routes");
        let ids: Vec<_> = source.values.iter().map(|(id, _)| id).collect();
        for id in ids {
            for dim in &mut source.value_mut(id).shape {
                *dim = match *dim {
                    onnx_runtime_ir::Dim::Static(5) => onnx_runtime_ir::Dim::Symbolic(tokens),
                    onnx_runtime_ir::Dim::Static(10) => onnx_runtime_ir::Dim::Symbolic(routes),
                    dim => dim,
                };
            }
        }
    }
    let mut reference = crate::InferenceSession::from_graph(oracle).unwrap();
    let (mut session, observation) = configured_impl(graph, 832, 1., 16, hardware);
    assert!(
        !session
            .graph()
            .nodes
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
