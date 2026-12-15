//! Dense standard GroupedMatMul cache placement over the original F32 banks.
//! CPU reference targets prove scheduling/correctness, never GPU performance.
use super::*;
use onnx_runtime_ir::{Attribute, ValueId, static_shape};

const EXPERTS: usize = 3;
const DEPTH: usize = 16;
const WIDTH: usize = 8;

struct Fixture {
    graph: Graph,
    weights: Vec<f32>,
    bias: Option<Vec<f32>>,
    weight_id: ValueId,
    bias_id: Option<ValueId>,
    transposed: bool,
}
impl Fixture {
    fn weight_shape(&self) -> Vec<usize> {
        if self.transposed {
            vec![EXPERTS, WIDTH, DEPTH]
        } else {
            vec![EXPERTS, DEPTH, WIDTH]
        }
    }
    fn expert_bytes(&self) -> u64 {
        (WIDTH * (DEPTH + usize::from(self.bias.is_some())) * size_of::<f32>()) as u64
    }
    fn make_mutable(&mut self, weight: bool, bias: bool) {
        if weight {
            self.graph.remove_initializer(self.weight_id);
            self.graph.add_input(self.weight_id);
        }
        if bias {
            let id = self.bias_id.expect("fixture has a separate bias bank");
            self.graph.remove_initializer(id);
            self.graph.add_input(id);
        }
    }
    fn expected(
        &self,
        x: &[f32],
        ids: &[i64],
        lanes: usize,
        weights: &[f32],
        bias: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut result = Vec::with_capacity(ids.len() * WIDTH);
        for (selection, &expert) in ids.iter().enumerate() {
            let expert = usize::try_from(expert).unwrap();
            assert!(expert < EXPERTS);
            for column in 0..WIDTH {
                let mut sum = 0.;
                for k in 0..DEPTH {
                    let offset = expert * DEPTH * WIDTH
                        + if self.transposed {
                            column * DEPTH + k
                        } else {
                            k * WIDTH + column
                        };
                    sum += x[(selection / lanes) * DEPTH + k] * weights[offset];
                }
                if let Some(bias) = bias {
                    sum += bias[expert * WIDTH + column];
                }
                result.push(sum);
            }
        }
        result
    }
}
fn fixture(rows: usize, lanes: usize, transposed: bool, with_bias: bool) -> Fixture {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([rows, DEPTH]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([rows, lanes]));
    graph.add_input(x);
    graph.add_input(routes);
    let shape = if transposed {
        vec![EXPERTS, WIDTH, DEPTH]
    } else {
        vec![EXPERTS, DEPTH, WIDTH]
    };
    let weight_id = graph.create_named_value(
        "weights",
        DataType::Float32,
        static_shape(shape.iter().copied()),
    );
    let mut weights = vec![0.; EXPERTS * DEPTH * WIDTH];
    for expert in 0..EXPERTS {
        for k in 0..DEPTH {
            for column in 0..WIDTH {
                let offset = expert * DEPTH * WIDTH
                    + if transposed {
                        column * DEPTH + k
                    } else {
                        k * WIDTH + column
                    };
                weights[offset] = (1 + expert * 3 + (k * 7 + column * 5) % 13) as f32 / 64.;
            }
        }
    }
    let bytes: Vec<_> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        weight_id,
        aligned_fixture_weight(DataType::Float32, shape, &bytes),
    );
    let bias = with_bias.then(|| {
        (0..EXPERTS * WIDTH)
            .map(|i| (i as f32 - 7.) / 32.)
            .collect::<Vec<_>>()
    });
    let bias_id = bias.as_ref().map(|values| {
        let id =
            graph.create_named_value("bias", DataType::Float32, static_shape([EXPERTS, WIDTH]));
        let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        graph.set_initializer(
            id,
            aligned_fixture_weight(DataType::Float32, vec![EXPERTS, WIDTH], &bytes),
        );
        id
    });
    let y = graph.create_named_value("y", DataType::Float32, static_shape([rows, lanes, WIDTH]));
    graph.add_output(y);
    let mut inputs = vec![Some(x), Some(weight_id), Some(routes)];
    if let Some(id) = bias_id {
        inputs.push(Some(id));
    }
    let mut projection = Node::new(NodeId(0), "GroupedMatMul", inputs, vec![y]);
    projection
        .attributes
        .insert("transB".into(), Attribute::Int(i64::from(transposed)));
    graph.insert_node(projection);
    graph.validate().unwrap();
    Fixture {
        graph,
        weights,
        bias,
        weight_id,
        bias_id,
        transposed,
    }
}
fn activation(rows: usize) -> Vec<f32> {
    (0..rows * DEPTH)
        .map(|i| (i % 17) as f32 / 16. - 0.125)
        .collect()
}
fn compare(
    session: &mut crate::InferenceSession,
    source: &Fixture,
    rows: usize,
    lanes: usize,
    ids: &[i64],
    weights: Option<&[f32]>,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    assert_eq!(ids.len(), rows * lanes);
    let values = activation(rows);
    let expected = source.expected(
        &values,
        ids,
        lanes,
        weights.unwrap_or(&source.weights),
        bias.or(source.bias.as_deref()),
    );
    let x = Tensor::from_f32(&[rows, DEPTH], &values).unwrap();
    let routes = Tensor::from_i64(&[rows, lanes], ids).unwrap();
    let supplied_weight =
        weights.map(|values| Tensor::from_f32(&source.weight_shape(), values).unwrap());
    let supplied_bias = bias.map(|values| Tensor::from_f32(&[EXPERTS, WIDTH], values).unwrap());
    let mut args = vec![("x", &x), ("routes", &routes)];
    if let Some(weight) = &supplied_weight {
        args.push(("weights", weight));
    }
    if let Some(bias) = &supplied_bias {
        args.push(("bias", bias));
    }
    let outputs = session.run(&args).unwrap();
    assert_eq!(outputs[0].shape, [rows, lanes, WIDTH]);
    let actual = outputs[0].to_vec_f32();
    if source.graph.outputs().contains(&source.weight_id) {
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[1].shape, source.weight_shape());
        assert_eq!(
            outputs[1].to_vec_f32(),
            source.weights,
            "an observed matrix transpose must still produce its actual source output"
        );
    }
    assert_eq!(actual.len(), expected.len());
    if !expected.is_empty() {
        assert!(expected.iter().any(|v| v.abs() > 1e-5));
    }
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (*a - b).abs() <= 0.0002 * (1. + b.abs()),
            "dense transB={} bias={} routes={ids:?}: actual={a}, source={b}",
            source.transposed,
            source.bias.is_some()
        );
    }
    actual
}
fn warm_and_split(hardware: bool) {
    for transposed in [false, true] {
        for signature in 0..3 {
            let bias = signature == 2;
            let mut source = fixture(1, 2, transposed, bias);
            if signature == 1 {
                // The standard optional bias also permits an explicit absent
                // fourth positional slot, not just a three-input signature.
                let gmm_id = source
                    .graph
                    .nodes()
                    .iter()
                    .find(|(_, node)| node.op_type == "GroupedMatMul")
                    .unwrap()
                    .0;
                source.graph.push_input(gmm_id, None);
            }
            let (mut session, observation) = configured_impl(
                source.graph.clone(),
                2 * source.expert_bytes(),
                1.,
                1,
                hardware,
            );
            for (ids, calls) in [([0, 1], 2), ([1, 2], 1), ([0, 2], 1), ([0, 1], 2)] {
                let before = observation.calls.load(Ordering::Relaxed);
                compare(&mut session, &source, 1, 2, &ids, None, None);
                assert_eq!(
                    observation.calls.load(Ordering::Relaxed) - before,
                    calls,
                    "transB={transposed}, bias signature={signature}, routes={ids:?}"
                );
                assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
            }
        }
    }
}
#[test]
fn dense_hybrid_cache_both_weight_layouts_and_bias_keep_hits_and_cpu_misses() {
    warm_and_split(false);
}
#[test]
#[ignore = "requires an actual resource-enabled GPU tensor-body plugin supporting MatMul/Add"]
fn dense_hybrid_cache_gpu_retains_original_both_layouts_and_separate_bias() {
    warm_and_split(true);
    large_batch_bypass(true);
    matrix_transpose_warm_and_split(true);
}
#[test]
fn dense_hybrid_cache_preserves_repeated_route_order_and_more_lanes_than_experts() {
    for transposed in [false, true] {
        let source = fixture(2, 4, transposed, true);
        let (mut session, observation) =
            configured(source.graph.clone(), 2 * source.expert_bytes(), 1., 2);
        for ids in [[0, 1, 0, 2, 2, 2, 1, 2], [1, 0, 1, 2, 0, 0, 2, 0]] {
            let actual = compare(&mut session, &source, 2, 4, &ids, None, None);
            assert_eq!(&actual[..WIDTH], &actual[2 * WIDTH..3 * WIDTH]);
            assert_eq!(&actual[4 * WIDTH..5 * WIDTH], &actual[5 * WIDTH..6 * WIDTH]);
            assert_eq!(&actual[4 * WIDTH..5 * WIDTH], &actual[7 * WIDTH..8 * WIDTH]);
        }
        assert!(observation.calls.load(Ordering::Relaxed) > 0);
    }
}
#[test]
fn dense_hybrid_cache_target_failure_returns_no_result_and_recovers_without_recompile() {
    for transposed in [false, true] {
        let source = fixture(1, 2, transposed, true);
        let (mut session, observation) =
            configured(source.graph.clone(), 2 * source.expert_bytes(), 0., 1);
        let expected = compare(&mut session, &source, 1, 2, &[0, 1], None, None);
        let compiled = observation.compiles.load(Ordering::Relaxed);
        let x = Tensor::from_f32(&[1, DEPTH], &activation(1)).unwrap();
        let routes = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
        observation.failures.store(true, Ordering::Relaxed);
        let before = observation.calls.load(Ordering::Relaxed);
        let error = session
            .run(&[("x", &x), ("routes", &routes)])
            .expect_err("computed target failure must not publish a result");
        assert!(
            error.to_string().contains("injected cached expert failure"),
            "{error}"
        );
        assert!(observation.calls.load(Ordering::Relaxed) > before);
        observation.failures.store(false, Ordering::Relaxed);
        assert_eq!(
            compare(&mut session, &source, 1, 2, &[0, 1], None, None),
            expected
        );
        assert_eq!(observation.compiles.load(Ordering::Relaxed), compiled);
        let invalid = Tensor::from_i64(&[1, 2], &[0, EXPERTS as i64]).unwrap();
        let before = observation.calls.load(Ordering::Relaxed);
        assert!(session.run(&[("x", &x), ("routes", &invalid)]).is_err());
        assert_eq!(
            observation.calls.load(Ordering::Relaxed),
            before,
            "invalid routes fail before target execution"
        );
        compare(&mut session, &source, 1, 2, &[1, 0], None, None);
    }
}
#[test]
fn dense_hybrid_cache_mutable_weights_or_bias_use_current_values_without_retention() {
    for transposed in [false, true] {
        for mutable_weight in [false, true] {
            let mut source = fixture(1, 2, transposed, true);
            source.make_mutable(mutable_weight, !mutable_weight);
            let (mut session, observation) =
                configured(source.graph.clone(), 2 * source.expert_bytes(), 0., 1);
            let mut previous = None;
            for factor in [1., 3., 1.] {
                let weights = mutable_weight.then(|| {
                    source
                        .weights
                        .iter()
                        .map(|v| v * factor)
                        .collect::<Vec<_>>()
                });
                let bias = (!mutable_weight).then(|| {
                    source
                        .bias
                        .as_ref()
                        .unwrap()
                        .iter()
                        .map(|v| v * factor)
                        .collect::<Vec<_>>()
                });
                let actual = compare(
                    &mut session,
                    &source,
                    1,
                    2,
                    &[0, 1],
                    weights.as_deref(),
                    bias.as_deref(),
                );
                if let Some(previous) = previous {
                    assert_ne!(actual, previous, "mutable_weight={mutable_weight}");
                }
                previous = Some(actual);
            }
            assert_eq!(
                observation.calls.load(Ordering::Relaxed),
                0,
                "unproved current banks must remain CPU cache misses"
            );
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 1);
        }
    }
}
fn large_batch_bypass(hardware: bool) {
    for transposed in [false, true] {
        let mut source = fixture(3, 2, transposed, true);
        source.make_mutable(true, true);
        let (mut session, observation) = configured_impl(
            source.graph.clone(),
            2 * source.expert_bytes(),
            1.,
            1,
            hardware,
        );
        let mut previous = None;
        for factor in [1., 2., 1.] {
            let weights = source
                .weights
                .iter()
                .map(|v| v * factor)
                .collect::<Vec<_>>();
            let bias = source
                .bias
                .as_ref()
                .unwrap()
                .iter()
                .map(|v| v + factor)
                .collect::<Vec<_>>();
            let before = observation.calls.load(Ordering::Relaxed);
            let actual = compare(
                &mut session,
                &source,
                3,
                2,
                &[0, 1, 1, 2, 0, 2],
                Some(&weights),
                Some(&bias),
            );
            if let Some(previous) = previous {
                assert_ne!(actual, previous);
            }
            previous = Some(actual);
            assert_eq!(
                observation.calls.load(Ordering::Relaxed) - before,
                3,
                "large rows use the already compiled uncached target body"
            );
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 1);
        }
    }
}
#[test]
fn dense_hybrid_cache_large_batch_bypasses_retention_and_binds_live_weights_and_bias() {
    large_batch_bypass(false);
}

#[test]
fn dense_hybrid_cache_empty_rows_and_selections_execute_no_target_body() {
    for transposed in [false, true] {
        for (rows, lanes) in [(0, 2), (2, 0)] {
            let source = fixture(rows, lanes, transposed, true);
            let (mut session, observation) =
                configured(source.graph.clone(), 2 * source.expert_bytes(), 1., 3);
            assert!(compare(&mut session, &source, rows, lanes, &[], None, None).is_empty());
            assert_eq!(observation.calls.load(Ordering::Relaxed), 0);
        }
    }
}

#[test]
fn dense_hybrid_cache_refuses_graph_strided_bank_without_silently_copying_it() {
    for transposed in [false, true] {
        let mut source = fixture(1, 2, transposed, true);
        source.graph.remove_initializer(source.weight_id);
        // Swapping the expert axis is not the matrix transpose identity. It
        // must remain a genuine noncontiguous original bank at placement.
        let raw_shape = if transposed {
            vec![WIDTH, EXPERTS, DEPTH]
        } else {
            vec![DEPTH, EXPERTS, WIDTH]
        };
        let raw = source.graph.create_named_value(
            "raw_weights",
            DataType::Float32,
            static_shape(raw_shape.iter().copied()),
        );
        source.graph.add_input(raw);
        let mut transpose = Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(raw)],
            vec![source.weight_id],
        );
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0, 2]));
        source.graph.insert_node(transpose);
        let mut raw_values = vec![0.; source.weights.len()];
        for expert in 0..EXPERTS {
            for k in 0..DEPTH {
                for column in 0..WIDTH {
                    let canonical = expert * DEPTH * WIDTH
                        + if transposed {
                            column * DEPTH + k
                        } else {
                            k * WIDTH + column
                        };
                    let raw_offset = if transposed {
                        (column * EXPERTS + expert) * DEPTH + k
                    } else {
                        (k * EXPERTS + expert) * WIDTH + column
                    };
                    raw_values[raw_offset] = source.weights[canonical];
                }
            }
        }
        let raw = Tensor::from_f32(&raw_shape, &raw_values).unwrap();
        let x_values = activation(1);
        let x = Tensor::from_f32(&[1, DEPTH], &x_values).unwrap();
        let routes = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
        let args = [("x", &x), ("routes", &routes), ("raw_weights", &raw)];
        let mut native = crate::InferenceSession::from_graph(source.graph.clone()).unwrap();
        let native_output = native.run(&args).unwrap()[0].to_vec_f32();
        let expected = source.expected(
            &x_values,
            &[0, 1],
            2,
            &source.weights,
            source.bias.as_deref(),
        );
        for (a, b) in native_output.iter().zip(&expected) {
            assert!(a.is_finite() && (*a - b).abs() <= 0.0002 * (1. + b.abs()));
        }
        let (mut placed, observation) =
            configured(source.graph.clone(), 2 * source.expert_bytes(), 1., 1);
        let error = placed.run(&args).expect_err("placed projection requires the original contiguous bank; no implicit whole-bank materialization");
        let message = error.to_string();
        assert!(
            message.contains("contiguous") && message.contains('1'),
            "{message}"
        );
        assert_eq!(observation.calls.load(Ordering::Relaxed), 0);
        // The explicit remedy is a contiguous bank (or Native execution above),
        // not a hidden copy inside placement. Rebuild with that authored source.
        let contiguous = fixture(1, 2, transposed, true);
        let (mut healthy, observation) = configured(
            contiguous.graph.clone(),
            2 * contiguous.expert_bytes(),
            1.,
            1,
        );
        compare(&mut healthy, &contiguous, 1, 2, &[0, 1], None, None);
        assert_eq!(observation.calls.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn dense_projection_independent_dynamic_symbols_validate_actual_rows_before_target() {
    let source = fixture(2, 2, false, true);
    let mut graph = source.graph.clone();
    let x = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("x"))
        .unwrap();
    let routes = graph
        .inputs()
        .iter()
        .copied()
        .find(|&id| graph.value(id).name.as_deref() == Some("routes"))
        .unwrap();
    let y = graph.outputs()[0];
    let dimensions: Vec<_> = (0..5)
        .map(|i| graph.intern_symbol(&format!("independent_{i}")))
        .collect();
    graph
        .value_mut(x)
        .set_dim(0, onnx_runtime_ir::Dim::Symbolic(dimensions[0]));
    graph
        .value_mut(routes)
        .set_dim(0, onnx_runtime_ir::Dim::Symbolic(dimensions[1]));
    graph
        .value_mut(routes)
        .set_dim(1, onnx_runtime_ir::Dim::Symbolic(dimensions[2]));
    graph
        .value_mut(y)
        .set_dim(0, onnx_runtime_ir::Dim::Symbolic(dimensions[3]));
    graph
        .value_mut(y)
        .set_dim(1, onnx_runtime_ir::Dim::Symbolic(dimensions[4]));
    let (mut session, observation) = configured(graph, 2 * source.expert_bytes(), 0., 4);
    let original = compare(&mut session, &source, 2, 2, &[0, 1, 1, 2], None, None);
    let x = Tensor::from_f32(&[2, DEPTH], &activation(2)).unwrap();
    let routes = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let before = observation.calls.load(Ordering::Relaxed);
    let error = session
        .run(&[("x", &x), ("routes", &routes)])
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("dimension") || error.contains("shape"),
        "{error}"
    );
    assert_eq!(
        observation.calls.load(Ordering::Relaxed),
        before,
        "invalid actual row geometry must not execute a target body"
    );
    assert_eq!(
        compare(&mut session, &source, 2, 2, &[0, 1, 1, 2], None, None),
        original
    );
}

fn matrix_transpose_source(transposed: bool, observed: bool) -> (Fixture, ValueId) {
    let mut source = fixture(1, 2, transposed, true);
    source.graph.remove_initializer(source.weight_id);
    let raw_shape = if transposed {
        vec![EXPERTS, DEPTH, WIDTH]
    } else {
        vec![EXPERTS, WIDTH, DEPTH]
    };
    let mut raw_values = vec![0.; source.weights.len()];
    for expert in 0..EXPERTS {
        for k in 0..DEPTH {
            for column in 0..WIDTH {
                let output_index = expert * DEPTH * WIDTH
                    + if transposed {
                        column * DEPTH + k
                    } else {
                        k * WIDTH + column
                    };
                let input_index = expert * DEPTH * WIDTH
                    + if transposed {
                        k * WIDTH + column
                    } else {
                        column * DEPTH + k
                    };
                raw_values[input_index] = source.weights[output_index];
            }
        }
    }
    let raw = source.graph.create_named_value(
        "original_bank",
        DataType::Float32,
        static_shape(raw_shape.iter().copied()),
    );
    let bytes: Vec<_> = raw_values.iter().flat_map(|v| v.to_le_bytes()).collect();
    source.graph.set_initializer(
        raw,
        aligned_fixture_weight(DataType::Float32, raw_shape, &bytes),
    );
    let mut node = Node::new(
        NodeId(0),
        "Transpose",
        vec![Some(raw)],
        vec![source.weight_id],
    );
    node.attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    source.graph.insert_node(node);
    if observed {
        source.graph.add_output(source.weight_id);
    }
    source.graph.validate().unwrap();
    (source, raw)
}
fn assert_matrix_transpose_folded(graph: &Graph, transposed: bool, observed: bool) {
    let projections = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "GroupedMatMul")
        .collect::<Vec<_>>();
    assert_eq!(projections.len(), 1);
    let node = projections[0];
    assert_eq!(
        node.attr("transB").and_then(Attribute::as_int),
        Some(i64::from(!transposed))
    );
    let bank = node.inputs()[1].unwrap();
    assert_eq!(graph.value(bank).name.as_deref(), Some("original_bank"));
    assert!(
        graph.initializers().contains_key(&bank),
        "retain the original physical bank, not a materialized transpose"
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|n| n.op_type == "Transpose")
            .count(),
        usize::from(observed)
    );
    if observed {
        assert!(graph.outputs().iter().any(|&id| {
            graph
                .value(id)
                .producer()
                .is_some_and(|producer| graph.node(producer).op_type == "Transpose")
        }));
    }
}
fn matrix_transpose_warm_and_split(hardware: bool) {
    for transposed in [false, true] {
        for observed in [false, true] {
            let (source, _) = matrix_transpose_source(transposed, observed);
            // Provider preparation passes are part of Native session building,
            // including the real-plugin helper's optimization=none path.
            let (mut session, observation) = configured_impl(
                source.graph.clone(),
                2 * source.expert_bytes(),
                1.,
                1,
                hardware,
            );
            assert_matrix_transpose_folded(session.graph(), transposed, observed);
            for (ids, calls) in [([0, 1], 2), ([1, 2], 1), ([0, 2], 1), ([0, 1], 2)] {
                let before = observation.calls.load(Ordering::Relaxed);
                compare(&mut session, &source, 1, 2, &ids, None, None);
                assert_eq!(
                    observation.calls.load(Ordering::Relaxed) - before,
                    calls,
                    "matrix-transpose transB={transposed}, observed={observed}, routes={ids:?}"
                );
                assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
            }
        }
    }
}
#[test]
fn dense_hybrid_cache_folds_matrix_transposes_to_original_bank_with_bias_and_cpu_misses() {
    matrix_transpose_warm_and_split(false);
}

fn row_shape_rebinding(hardware: bool) {
    use onnx_runtime_ir::Dim;
    for transposed in [false, true] {
        let mut source = fixture(1, 2, transposed, true);
        let x = source.graph.inputs()[0];
        let routes = source.graph.inputs()[1];
        let output = source.graph.outputs()[0];
        let rows = Dim::Symbolic(source.graph.intern_symbol("rebound_rows"));
        let selections = Dim::Symbolic(source.graph.intern_symbol("rebound_selections"));
        source
            .graph
            .value_mut(x)
            .set_tensor_facts(DataType::Float32, vec![rows, Dim::Static(DEPTH)]);
        source
            .graph
            .value_mut(routes)
            .set_tensor_facts(DataType::Int64, vec![rows, selections]);
        source.graph.value_mut(output).set_tensor_facts(
            DataType::Float32,
            vec![rows, selections, Dim::Static(WIDTH)],
        );
        let (mut session, observation) = configured_impl(
            source.graph.clone(),
            2 * source.expert_bytes(),
            1.,
            7,
            hardware,
        );
        // More than four shapes, plus empty and bypassed batches, must not
        // multiply original-bank caches or recompile the prototype body.
        for (rows, lanes) in [
            (1, 2),
            (2, 3),
            (5, 2),
            (3, 2),
            (7, 3),
            (0, 2),
            (9, 2),
            (1, 2),
            (4, 2),
            (1, 2),
        ] {
            let ids = (0..rows * lanes)
                .map(|slot| (slot % 2) as i64)
                .collect::<Vec<_>>();
            let before = observation.calls.load(Ordering::Relaxed);
            compare(&mut session, &source, rows, lanes, &ids, None, None);
            assert_eq!(
                observation.compiles.load(Ordering::Relaxed),
                3,
                "rows={rows}, lanes={lanes}: one prototype and two cached expert programs survive rebinding"
            );
            if rows == 0 {
                assert_eq!(observation.calls.load(Ordering::Relaxed), before);
            } else {
                assert!(observation.calls.load(Ordering::Relaxed) > before);
            }
        }
        let x = Tensor::from_f32(&[2, DEPTH], &activation(2)).unwrap();
        let routes = Tensor::from_i64(&[2, 2], &[0, 1, 0, 1]).unwrap();
        observation.failures.store(true, Ordering::Relaxed);
        assert!(
            session
                .run(&[("x", &x), ("routes", &routes)])
                .unwrap_err()
                .to_string()
                .contains("injected cached expert failure")
        );
        observation.failures.store(false, Ordering::Relaxed);
        compare(&mut session, &source, 1, 2, &[0, 1], None, None);
        assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    }
}
#[test]
fn dense_cached_programs_survive_row_rebinding_and_workspace_replanning() {
    row_shape_rebinding(false);
}
#[test]
#[ignore = "requires an explicitly configured real MLX expert target"]
fn dense_cached_programs_survive_row_rebinding_on_real_mlx() {
    row_shape_rebinding(true);
}

#[test]
fn dense_cold_warmup_failures_do_not_retain_programs() {
    for transposed in [false, true] {
        for failure in [
            ColdFailure::Preparation,
            ColdFailure::Execution,
            ColdFailure::Unwind,
        ] {
            let source = fixture(1, 2, transposed, true);
            let (mut session, observation) =
                configured(source.graph.clone(), 2 * source.expert_bytes(), 0., 1);
            compare(&mut session, &source, 1, 2, &[1, 2], None, None);
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
            assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 3);
            let x = Tensor::from_f32(&[1, DEPTH], &activation(1)).unwrap();
            let routes = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
            injected_target_failure(
                &mut session,
                &observation,
                failure,
                &[("x", &x), ("routes", &routes)],
            );
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 4);
            assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 2);
            compare(&mut session, &source, 1, 2, &[1, 2], None, None);
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 5);
            compare(&mut session, &source, 1, 2, &[0, 1], None, None);
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 6);
            compare(&mut session, &source, 1, 2, &[0, 1], None, None);
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 6);
            drop(session);
            assert_eq!(observation.live_bodies.load(Ordering::Relaxed), 0);
        }
    }
}
