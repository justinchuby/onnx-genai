//! Real Q4_K bytes, standard unfused projection oracle and the existing Native
//! reference target. No routing softmax or model-specific source rewrite.
use super::*;
use onnx_runtime_ir::{Attribute, ValueId, static_shape};

const WIDTH: usize = 8;
const DEPTH: usize = 256;
const EXPERT_BYTES: usize = WIDTH * 144;
const CACHE_BYTES: u64 = (2 * EXPERT_BYTES) as u64;

struct Fixture {
    graph: Graph,
    oracle: Graph,
    bank: Vec<u8>,
    bank_id: ValueId,
}
fn fixture(rows: usize, lanes: usize) -> Fixture {
    fixture_experts(rows, lanes, 3)
}
fn fixture_experts(rows: usize, lanes: usize, experts: usize) -> Fixture {
    fixture_layout(rows, lanes, experts, false)
}
fn fixture_layout(rows: usize, lanes: usize, experts: usize, transpose_input: bool) -> Fixture {
    assert!((1..=3).contains(&experts));
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    graph
        .opset_imports
        .insert(onnx_runtime_ir::RUNTIME_DOMAIN.into(), 1);
    let input_shape = if transpose_input {
        [DEPTH, rows]
    } else {
        [rows, DEPTH]
    };
    let raw_x = graph.create_named_value("x", DataType::Float32, static_shape(input_shape));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([rows, lanes]));
    graph.add_input(raw_x);
    graph.add_input(routes);
    let x = if transpose_input {
        let x = graph.create_value(DataType::Float32, static_shape([rows, DEPTH]));
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(raw_x)], vec![x]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(transpose);
        x
    } else {
        raw_x
    };
    let bank_id = graph.create_named_value(
        "bank",
        DataType::Uint8,
        static_shape([experts * EXPERT_BYTES]),
    );
    let mut bank = Vec::with_capacity(experts * EXPERT_BYTES);
    for expert in 0..experts {
        for row in 0..WIDTH {
            // Q4_K: little-endian half d, dmin; 12 packed scale/min bytes;
            // 128 low/high-nibble code bytes. Every expert and row differs.
            bank.extend_from_slice(&[0x2000u16, 0x2400, 0x2800][expert].to_le_bytes());
            bank.extend_from_slice(&[0x1400u16, 0x1800, 0x1c00][expert].to_le_bytes());
            bank.extend((0..12).map(|i| (1 + (expert + row + i) % 7) as u8));
            bank.extend((0..128).map(|i| {
                let low = 8 + (expert * 3 + row + i * 5) % 7;
                let high = 8 + (expert * 5 + row * 3 + i * 7) % 7;
                ((high << 4) | low) as u8
            }));
        }
    }
    assert_eq!(bank.len(), experts * EXPERT_BYTES);
    graph.set_initializer(
        bank_id,
        aligned_fixture_weight(DataType::Uint8, vec![bank.len()], &bank),
    );
    let y = graph.create_named_value("y", DataType::Float32, static_shape([rows, lanes, WIDTH]));
    graph.add_output(y);
    let mut oracle = graph.clone();
    let mut projection = Node::new(
        NodeId(0),
        onnx_runtime_ir::quantized_grouped::PACKED_OP,
        vec![Some(x), Some(bank_id), Some(routes)],
        vec![y],
    );
    projection.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
    projection
        .attributes
        .insert("format".into(), Attribute::String(b"gguf:q4_k".to_vec()));
    projection.attributes.insert(
        "shape".into(),
        Attribute::Ints(vec![experts as i64, WIDTH as i64, DEPTH as i64]),
    );
    projection
        .attributes
        .insert("output_dtype".into(), Attribute::Int(1));
    graph.insert_node(projection.clone());
    let decoded = oracle.create_value(DataType::Float32, static_shape([experts, WIDTH, DEPTH]));
    let mut decode = Node::new(
        NodeId(0),
        "DequantizePacked",
        vec![Some(bank_id)],
        vec![decoded],
    );
    decode.attributes = projection.attributes;
    oracle.insert_node(decode);
    // Keep decoded bytes observable so provider passes cannot fuse the oracle
    // back into the private packed source operation being tested.
    oracle.add_output(decoded);
    let transposed = oracle.create_value(DataType::Float32, static_shape([experts, DEPTH, WIDTH]));
    let mut transpose = Node::new(
        NodeId(0),
        "Transpose",
        vec![Some(decoded)],
        vec![transposed],
    );
    transpose
        .attributes
        .insert("perm".into(), Attribute::Ints(vec![0, 2, 1]));
    oracle.insert_node(transpose);
    oracle.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(transposed), Some(routes)],
        vec![y],
    ));
    graph.validate().unwrap();
    oracle.validate().unwrap();
    Fixture {
        graph,
        oracle,
        bank,
        bank_id,
    }
}
fn activation(rows: usize, transpose_input: bool) -> Tensor {
    let values: Vec<_> = (0..rows * DEPTH)
        .map(|i| 0.125 + (i % 19) as f32 / 128.)
        .collect();
    if !transpose_input {
        return Tensor::from_f32(&[rows, DEPTH], &values).unwrap();
    }
    // Public Session uploads remain contiguous. The graph's Transpose produces
    // the projection view, instead of bypassing the public input contract.
    let mut transposed = vec![0.; values.len()];
    for row in 0..rows {
        for col in 0..DEPTH {
            transposed[col * rows + row] = values[row * DEPTH + col];
        }
    }
    Tensor::from_f32(&[DEPTH, rows], &transposed).unwrap()
}

fn compare(
    session: &mut crate::InferenceSession,
    reference: &mut crate::InferenceSession,
    rows: usize,
    lanes: usize,
    ids: &[i64],
    transpose_input: bool,
    bank: Option<&Tensor>,
) -> Vec<f32> {
    assert_eq!(ids.len(), rows * lanes);
    let x = activation(rows, transpose_input);
    let routes = Tensor::from_i64(&[rows, lanes], ids).unwrap();
    let mut args = vec![("x", &x), ("routes", &routes)];
    if let Some(bank) = bank {
        args.push(("bank", bank));
    }
    let expected_outputs = reference.run(&args).unwrap();
    let actual_outputs = session.run(&args).unwrap();
    assert_eq!(actual_outputs[0].shape, [rows, lanes, WIDTH]);
    assert_eq!(actual_outputs[0].shape, expected_outputs[0].shape);
    let expected = expected_outputs[0].to_vec_f32();
    let actual = actual_outputs[0].to_vec_f32();
    assert_eq!(actual.len(), rows * lanes * WIDTH);
    assert_eq!(actual.len(), expected.len());
    if !expected.is_empty() {
        assert!(expected.iter().any(|v| v.abs() > 1e-5));
    }
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (*a - b).abs() <= 0.0002 * (1. + b.abs()),
            "Q4_K expert projection actual={a}, original={b}, routes={ids:?}"
        );
    }
    actual
}
fn warm_and_split(hardware: bool) {
    let f = fixture(1, 2);
    let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
    let (mut session, observation) = configured_impl(f.graph, CACHE_BYTES, 1., 1, hardware);
    for (ids, calls) in [([0, 1], 2), ([1, 2], 1), ([0, 2], 1), ([0, 1], 2)] {
        let before = observation.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, 1, 2, &ids, false, None);
        assert_eq!(observation.calls.load(Ordering::Relaxed) - before, calls);
        assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    }
}
#[test]
fn packed_hybrid_cache_q4k_warms_and_keeps_hits_while_cpu_computes_misses() {
    warm_and_split(false);
}
#[test]
#[ignore = "requires resource-enabled compatible GPU plugin with Q4_K tensor-body support"]
fn packed_hybrid_cache_q4k_gpu_loads_original_mapped_bytes_and_splits_misses() {
    warm_and_split(true);
}
#[test]
fn packed_hybrid_cache_q4k_evicts_unselected_experts_and_retries_after_failure() {
    let f = fixture(1, 2);
    let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
    let (mut session, observation) = configured(f.graph, CACHE_BYTES, 0., 1);
    for (ids, compiles) in [([0, 1], 3), ([1, 2], 4), ([0, 1], 5)] {
        compare(&mut session, &mut reference, 1, 2, &ids, false, None);
        assert_eq!(observation.compiles.load(Ordering::Relaxed), compiles);
    }
    observation.failures.store(true, Ordering::Relaxed);
    let x = activation(1, false);
    let routes = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    let error = session
        .run(&[("x", &x), ("routes", &routes)])
        .expect_err("completed target failure");
    assert!(error.to_string().contains("injected cached expert failure"));
    observation.failures.store(false, Ordering::Relaxed);
    compare(&mut session, &mut reference, 1, 2, &[0, 1], false, None);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 5);
}
#[test]
fn packed_hybrid_cache_q4k_uses_current_mutable_bank_without_target_retention() {
    let mut f = fixture(1, 2);
    for graph in [&mut f.graph, &mut f.oracle] {
        graph.initializers.remove(&f.bank_id);
        let mut inputs = graph.inputs.clone();
        inputs.push(f.bank_id);
        graph.set_inputs(inputs);
    }
    let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
    let (mut session, observation) = configured(f.graph, CACHE_BYTES, 0., 1);
    let mut previous = None;
    for changed in [false, true, false] {
        let mut bytes = f.bank.clone();
        if changed {
            for block in bytes.chunks_exact_mut(144) {
                block[0..2].copy_from_slice(&0x2c00u16.to_le_bytes());
            }
        }
        let bank = Tensor::from_raw(DataType::Uint8, vec![bytes.len()], &bytes).unwrap();
        let actual = compare(
            &mut session,
            &mut reference,
            1,
            2,
            &[0, 1],
            false,
            Some(&bank),
        );
        if let Some(previous) = previous {
            assert_ne!(actual, previous);
        }
        previous = Some(actual);
    }
    assert_eq!(observation.calls.load(Ordering::Relaxed), 0);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 1);
}
#[test]
fn packed_hybrid_cache_q4k_preserves_multirow_repeated_routes_after_transpose() {
    for transpose_input in [false, true] {
        let f = fixture_layout(3, 2, 3, transpose_input);
        let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
        let (mut session, observation) = configured(f.graph, CACHE_BYTES, 0., 3);
        let ids = [0, 0, 1, 1, 2, 2];
        for _ in 0..2 {
            let actual = compare(
                &mut session,
                &mut reference,
                3,
                2,
                &ids,
                transpose_input,
                None,
            );
            for row in actual.chunks_exact(2 * WIDTH) {
                assert_eq!(&row[..WIDTH], &row[WIDTH..]);
            }
        }
        assert_eq!(observation.calls.load(Ordering::Relaxed), 4);
        assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    }
}

#[test]
fn packed_hybrid_cache_q4k_empty_rows_and_selections_execute_no_target_body() {
    for (rows, lanes) in [(0, 2), (2, 0)] {
        let f = fixture(rows, lanes);
        let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
        let (mut session, observation) = configured(f.graph, CACHE_BYTES, 0., 3);
        assert!(compare(&mut session, &mut reference, rows, lanes, &[], false, None).is_empty());
        assert_eq!(observation.calls.load(Ordering::Relaxed), 0);
    }
}
#[test]
fn packed_hybrid_cache_q4k_bypasses_large_batches_without_populating_cache() {
    let f = fixture(3, 2);
    let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
    let (mut session, observation) = configured(f.graph, CACHE_BYTES, 1., 1);
    compare(
        &mut session,
        &mut reference,
        3,
        2,
        &[0, 1, 1, 2, 0, 2],
        false,
        None,
    );
    assert_eq!(observation.compiles.load(Ordering::Relaxed), 1);
    assert_eq!(observation.calls.load(Ordering::Relaxed), 3);
}

#[test]
fn packed_hybrid_cache_q4k_keeps_duplicate_lanes_when_selections_exceed_experts() {
    let f = fixture_experts(1, 3, 2);
    let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
    let (mut session, observation) = configured(f.graph, CACHE_BYTES, 1., 1);
    for ids in [[0, 1, 0], [1, 0, 1]] {
        let before = observation.calls.load(Ordering::Relaxed);
        let actual = compare(&mut session, &mut reference, 1, 3, &ids, false, None);
        assert_eq!(&actual[..WIDTH], &actual[2 * WIDTH..]);
        assert_ne!(&actual[..WIDTH], &actual[WIDTH..2 * WIDTH]);
        assert_eq!(observation.calls.load(Ordering::Relaxed) - before, 2);
        assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
    }
}

#[test]
fn packed_hybrid_cache_q4k_resolves_dynamic_source_rows_and_selection_axes() {
    use onnx_runtime_ir::Dim;
    let mut f = fixture(1, 2);
    for graph in [&mut f.graph, &mut f.oracle] {
        let rows = Dim::Symbolic(graph.intern_symbol("live_projection_rows"));
        let lanes = Dim::Symbolic(graph.intern_symbol("live_projection_selections"));
        // Source output annotations need not reuse input symbol labels. These
        // remain unbound until the graph kernel resolves its live output shape.
        let output_rows = Dim::Symbolic(graph.intern_symbol("unbound_projection_output_rows"));
        let output_lanes =
            Dim::Symbolic(graph.intern_symbol("unbound_projection_output_selections"));
        assert_ne!(output_rows, rows);
        assert_ne!(output_lanes, lanes);
        let x = graph.inputs[0];
        let routes = graph.inputs[1];
        let y = graph.outputs[0];
        graph
            .value_mut(x)
            .set_tensor_facts(DataType::Float32, vec![rows, Dim::Static(DEPTH)]);
        graph
            .value_mut(routes)
            .set_tensor_facts(DataType::Int64, vec![rows, lanes]);
        graph.value_mut(y).set_tensor_facts(
            DataType::Float32,
            vec![output_rows, output_lanes, Dim::Static(WIDTH)],
        );
    }
    let mut reference = crate::InferenceSession::from_graph(f.oracle).unwrap();
    let (mut session, observation) = configured(f.graph, CACHE_BYTES, 1., 3);
    for (rows, lanes, ids) in [
        (1, 2, vec![0, 1]),
        (3, 2, vec![0, 1, 1, 2, 0, 2]),
        (2, 3, vec![0, 1, 0, 2, 1, 2]),
        (0, 2, vec![]),
        (2, 0, vec![]),
        (1, 2, vec![1, 0]),
    ] {
        let before = observation.calls.load(Ordering::Relaxed);
        compare(&mut session, &mut reference, rows, lanes, &ids, false, None);
        if rows * lanes == 0 {
            assert_eq!(observation.calls.load(Ordering::Relaxed), before);
        } else {
            assert_eq!(observation.calls.load(Ordering::Relaxed) - before, 2);
        }
        if rows * lanes != 0 {
            // The source dispatcher supports row/selection rebinding: retain
            // one prototype and its two resident programs across all shapes.
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
            let compiled = observation.compiles.load(Ordering::Relaxed);
            let calls = observation.calls.load(Ordering::Relaxed);
            compare(&mut session, &mut reference, rows, lanes, &ids, false, None);
            assert_eq!(observation.calls.load(Ordering::Relaxed) - calls, 2);
            assert_eq!(observation.compiles.load(Ordering::Relaxed), compiled);
        }
    }
}

#[test]
fn packed_hybrid_projection_minimum_and_parallel_workspace_preserve_output_and_recovery() {
    use onnx_runtime_ep_api::{OutputMetadata, TensorMetadata};
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        for unaligned in [false, true] {
            let f = fixture(3, 2);
            let x = activation(3, false);
            let routes = Tensor::from_i64(&[3, 2], &[0, 1, 1, 2, 2, 0]).unwrap();
            let mut oracle = crate::InferenceSession::from_graph(f.oracle).unwrap();
            let expected = oracle.run(&[("x", &x), ("routes", &routes)]).unwrap()[0].to_vec_f32();
            let host = provider(Arc::new(WeightStore::new()));
            let observation = Arc::new(Observation::default());
            let target = Arc::new(Target {
                reference: true,
                inner: host.clone(),
                observation: observation.clone(),
            });
            let cpu = host
                .fork_with_all_expert_body_provider(
                    target,
                    ExpertPlacementPolicy::Cached(
                        ExpertCachePolicy::new(CACHE_BYTES, 0., 3).unwrap(),
                    ),
                )
                .unwrap();
            let node = f.graph.topological_order().unwrap()[0];
            let kernel = compile(&f.graph, node, &cpu);
            let WeightRef::Inline(bank) = &f.graph.initializers[&f.bank_id] else {
                panic!("inline fixture")
            };
            let mut unaligned_x = vec![0u8; x.as_bytes().len() + 1];
            unaligned_x[1..].copy_from_slice(x.as_bytes());
            let xv = if unaligned {
                TensorView::new(
                    DevicePtr(unaligned_x[1..].as_ptr().cast()),
                    DataType::Float32,
                    &[3, DEPTH],
                    &[DEPTH as i64, 1],
                    onnx_runtime_ir::DeviceId::cpu(),
                )
            } else {
                view(&x, &[DEPTH as i64, 1])
            };
            let bank_shape = [bank.data.len()];
            let inputs = [
                xv,
                TensorView::new(
                    DevicePtr(bank.data.as_ptr().cast()),
                    DataType::Uint8,
                    &bank_shape,
                    &[1],
                    onnx_runtime_ir::DeviceId::cpu(),
                ),
                view(&routes, &[2, 1]),
            ];
            let metadata = inputs
                .iter()
                .map(|v| TensorMetadata::new(v.dtype, v.shape, true))
                .collect::<Vec<_>>();
            let request = kernel
                .workspace_requirement(
                    &metadata,
                    &[OutputMetadata::tensor(DataType::Float32, &[3, 2, WIDTH])],
                )
                .unwrap()
                .require_ready()
                .unwrap();
            assert!(request.capacity.preferred() > request.capacity.minimum());
            for size in [request.capacity.minimum(), request.capacity.preferred()] {
                let mut backing = vec![0u128; (size as usize).div_ceil(16)];
                let workspace =
                    WorkspaceView::new(DevicePtrMut(backing.as_mut_ptr().cast()), size as usize);
                for fail in [false, true, false] {
                    observation.failures.store(fail, Ordering::Relaxed);
                    let mut output = vec![123.; 3 * 2 * WIDTH];
                    let result = kernel.execute_in_context(
                        &inputs,
                        &mut [TensorMut::new(
                            DevicePtrMut(output.as_mut_ptr().cast()),
                            DataType::Float32,
                            &[3, 2, WIDTH],
                            &[(2 * WIDTH) as i64, WIDTH as i64, 1],
                            onnx_runtime_ir::DeviceId::cpu(),
                        )],
                        onnx_runtime_ep_api::resources::KernelExecutionContext::new(
                            Some(workspace),
                            None,
                        ),
                    );
                    if fail {
                        let error = result.unwrap_err();
                        assert!(error.to_string().contains("injected cached expert failure"));
                        assert_eq!(output, vec![123.; 3 * 2 * WIDTH]);
                        observation.failures.store(false, Ordering::Relaxed);
                    } else {
                        result.unwrap();
                        for (a, b) in output.iter().zip(&expected) {
                            assert!((a - b).abs() <= 0.0002 * (1. + b.abs()), "{a} vs {b}");
                        }
                    }
                }
            }
            assert!(observation.calls.load(Ordering::Relaxed) > 0);
        }
    });
}

#[cfg(feature = "expert-cost-calibration")]
#[test]
#[ignore = "requires resource-enabled compatible MLX plugin and actual Apple GPU"]
fn packed_hybrid_gpu_overlaps_cpu_misses_with_target_applications() {
    use onnx_runtime_tracer::{TraceContext, TraceVerbosity};
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let f = fixture(32, 2);
        let mut oracle = crate::InferenceSession::from_graph(f.oracle).unwrap();
        let (mut session, observation) = configured_impl(f.graph, CACHE_BYTES, 0., 32, true);
        let (trace, collector) = TraceContext::in_memory();
        trace.set_enabled(true);
        trace.set_verbosity(TraceVerbosity::Full);
        session.set_trace_context(trace);
        let ids = (0..64).map(|i| (i % 3) as i64).collect::<Vec<_>>();
        for _ in 0..2 { compare(&mut session, &mut oracle, 32, 2, &ids, false, None); }
        let events = collector.events();
        let cpus = events.iter().filter(|e| e.name == "cpu.expert.projection.cpu").collect::<Vec<_>>();
        let targets = events.iter().filter(|e| e.name == "cpu.expert.projection.target").collect::<Vec<_>>();
        let overlaps = cpus.iter().filter(|cpu| targets.iter().any(|target| {
            cpu.tid != target.tid && cpu.ts < target.ts + target.dur.unwrap()
                && target.ts < cpu.ts + cpu.dur.unwrap()
        })).count();
        let parallel = events.iter().filter(|e| e.name == "cpu.expert.projection"
            && e.args.as_ref().is_some_and(|a| a["parallel"] == true && a["cpu_groups"] == 1 && a["target_groups"] == 2)).count();
        assert_eq!(cpus.len(), 2);
        assert_eq!(targets.len(), 2);
        assert_eq!(parallel, 2, "both requests must execute mixed parallel placement");
        assert!(overlaps > 0, "real CPU work and synchronous MLX applications must overlap across threads");
        assert_eq!(observation.calls.load(Ordering::Relaxed), 4);
        eprintln!("hybrid_projection_overlap={}", serde_json::json!({
            "cpu_spans": cpus.len(), "target_spans":targets.len(), "overlapping_cpu_spans": overlaps,
            "parallel_mixed_projections":parallel, "actual_target_calls":observation.calls.load(Ordering::Relaxed),
            "scope":"CPU projection work versus synchronous target applications; no device timeline or throughput claim",
            "cpu":cpus,"target":targets
        }));
    });
}
