//! Original affine codes/scales/packed zeros, independently decoded scalar
//! oracle and the existing nonzero CPU reference target. No GPU claim in CPU CI.
use super::*;
use onnx_runtime_ir::{Attribute, ValueId, static_shape};

const EXPERTS: usize = 3;
const WIDTH: usize = 8;
const BLOCK: usize = 16;
const BLOCKS: usize = 3;
const DEPTH: usize = BLOCK * BLOCKS;

struct Fixture {
    graph: Graph,
    codes: Vec<u8>,
    scales: Vec<f32>,
    zeros: Option<Vec<u8>>,
    scale_id: ValueId,
}
impl Fixture {
    fn expert_bytes(&self) -> u64 {
        (WIDTH * (DEPTH / 2 + BLOCKS * 4 + self.zeros.as_ref().map_or(0, |_| BLOCKS.div_ceil(2))))
            as u64
    }
    fn expected(&self, x: &[f32], routes: &[i64], lanes: usize) -> Vec<f32> {
        let mut result = Vec::with_capacity(routes.len() * WIDTH);
        for (selection, &expert) in routes.iter().enumerate() {
            let expert = usize::try_from(expert).unwrap();
            assert!(expert < EXPERTS);
            for column in 0..WIDTH {
                let bank_row = expert * WIDTH + column;
                let mut sum = 0.;
                for k in 0..DEPTH {
                    let packed = self.codes[bank_row * (DEPTH / 2) + k / 2];
                    let code = (packed >> (4 * (k % 2))) & 15;
                    let block = k / BLOCK;
                    let zero = self.zeros.as_ref().map_or(8, |zeros| {
                        (zeros[bank_row * BLOCKS.div_ceil(2) + block / 2] >> (4 * (block % 2))) & 15
                    });
                    let weight = (f32::from(code) - f32::from(zero))
                        * self.scales[bank_row * BLOCKS + block];
                    sum += x[(selection / lanes) * DEPTH + k] * weight;
                }
                result.push(sum);
            }
        }
        result
    }
}
fn fixture(rows: usize, lanes: usize, packed_zeros: bool) -> Fixture {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 29);
    graph
        .opset_imports
        .insert(onnx_runtime_ir::RUNTIME_DOMAIN.into(), 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([rows, DEPTH]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([rows, lanes]));
    graph.add_input(x);
    graph.add_input(routes);
    let codes: Vec<u8> = (0..EXPERTS * WIDTH * DEPTH / 2)
        .map(|i| (((i * 7 + 13) % 16) << 4 | ((i * 3 + 9) % 16)) as u8)
        .collect();
    let scales: Vec<f32> = (0..EXPERTS * WIDTH * BLOCKS)
        .map(|i| (1 + i % 11) as f32 / 128.)
        .collect();
    // Every row has three zero nibbles and one unused padding nibble. Keeping
    // padding distinct catches treating the entire bank as a flat nibble stream.
    let zeros = packed_zeros.then(|| {
        (0..EXPERTS * WIDTH)
            .flat_map(|row| {
                [
                    ((3 + row % 5) | ((7 + row % 4) << 4)) as u8,
                    (0xf0 | (5 + row % 6)) as u8,
                ]
            })
            .collect::<Vec<_>>()
    });
    let bank = graph.create_named_value(
        "codes",
        DataType::Uint8,
        static_shape([EXPERTS, WIDTH, DEPTH / 2]),
    );
    graph.set_initializer(
        bank,
        aligned_fixture_weight(DataType::Uint8, vec![EXPERTS, WIDTH, DEPTH / 2], &codes),
    );
    let scale_id = graph.create_named_value(
        "scales",
        DataType::Float32,
        static_shape([EXPERTS, WIDTH, BLOCKS]),
    );
    let bytes: Vec<_> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        scale_id,
        aligned_fixture_weight(DataType::Float32, vec![EXPERTS, WIDTH, BLOCKS], &bytes),
    );
    let mut inputs = vec![Some(x), Some(bank), Some(routes), Some(scale_id)];
    if let Some(zeros) = &zeros {
        let z = graph.create_named_value(
            "zeros",
            DataType::Uint8,
            static_shape([EXPERTS, WIDTH, BLOCKS.div_ceil(2)]),
        );
        graph.set_initializer(
            z,
            aligned_fixture_weight(
                DataType::Uint8,
                vec![EXPERTS, WIDTH, BLOCKS.div_ceil(2)],
                zeros,
            ),
        );
        inputs.push(Some(z));
    }
    let y = graph.create_named_value("y", DataType::Float32, static_shape([rows, lanes, WIDTH]));
    graph.add_output(y);
    let mut node = Node::new(
        NodeId(0),
        onnx_runtime_ir::quantized_grouped::OP,
        inputs,
        vec![y],
    );
    node.domain = onnx_runtime_ir::RUNTIME_DOMAIN.into();
    for (name, value) in [("depth", DEPTH), ("block_size", BLOCK), ("zero", 8)] {
        node.attributes
            .insert(name.into(), Attribute::Int(value as i64));
    }
    graph.insert_node(node);
    graph.validate().unwrap();
    Fixture {
        graph,
        codes,
        scales,
        zeros,
        scale_id,
    }
}
fn activation(rows: usize) -> Vec<f32> {
    (0..rows * DEPTH)
        .map(|i| (i % 19) as f32 / 32. - 0.125)
        .collect()
}
fn compare(
    session: &mut crate::InferenceSession,
    source: &Fixture,
    rows: usize,
    lanes: usize,
    ids: &[i64],
) -> Vec<f32> {
    assert_eq!(ids.len(), rows * lanes);
    let values = activation(rows);
    let expected = source.expected(&values, ids, lanes);
    let x = Tensor::from_f32(&[rows, DEPTH], &values).unwrap();
    let routes = Tensor::from_i64(&[rows, lanes], ids).unwrap();
    let outputs = session.run(&[("x", &x), ("routes", &routes)]).unwrap();
    assert_eq!(outputs[0].shape, [rows, lanes, WIDTH]);
    let actual = outputs[0].to_vec_f32();
    assert_eq!(actual.len(), expected.len());
    if !expected.is_empty() {
        assert!(expected.iter().any(|v| v.abs() > 1e-5));
    }
    for (a, b) in actual.iter().zip(expected) {
        assert!(
            a.is_finite() && (*a - b).abs() <= 0.0002 * (1. + b.abs()),
            "affine actual={a}, source={b}, routes={ids:?}"
        );
    }
    actual
}
fn warm_and_split(hardware: bool) {
    for zeros in [false, true] {
        let source = fixture(1, 2, zeros);
        let (mut session, observation) = configured_impl(
            source.graph.clone(),
            2 * source.expert_bytes(),
            1.,
            1,
            hardware,
        );
        for (ids, calls) in [([0, 1], 2), ([1, 2], 1), ([0, 2], 1), ([0, 1], 2)] {
            let before = observation.calls.load(Ordering::Relaxed);
            compare(&mut session, &source, 1, 2, &ids);
            assert_eq!(observation.calls.load(Ordering::Relaxed) - before, calls);
            assert_eq!(observation.compiles.load(Ordering::Relaxed), 3);
        }
    }
}
#[test]
fn affine_hybrid_cache_warms_hits_and_computes_cpu_misses_from_original_banks() {
    warm_and_split(false);
}
#[test]
#[ignore = "requires resource-enabled compatible GPU plugin with affine tensor-body support"]
fn affine_hybrid_cache_gpu_uses_original_codes_scales_and_optional_zeros() {
    warm_and_split(true);
}
#[test]
fn affine_hybrid_cache_preserves_odd_zero_rows_and_duplicate_route_lanes() {
    for zeros in [false, true] {
        let source = fixture(3, 3, zeros);
        let (mut session, observation) =
            configured(source.graph.clone(), 2 * source.expert_bytes(), 1., 3);
        for ids in [[0, 1, 0, 1, 2, 1, 2, 0, 2], [2, 1, 2, 0, 2, 0, 1, 0, 1]] {
            let actual = compare(&mut session, &source, 3, 3, &ids);
            for row in actual.chunks_exact(3 * WIDTH) {
                assert_eq!(&row[..WIDTH], &row[2 * WIDTH..]);
                assert_ne!(&row[..WIDTH], &row[WIDTH..2 * WIDTH]);
            }
        }
        assert!(observation.calls.load(Ordering::Relaxed) > 0);
    }
}
#[test]
fn affine_hybrid_cache_target_failure_publishes_no_result_and_healthy_retry_reuses_hits() {
    let source = fixture(1, 2, true);
    let (mut session, observation) =
        configured(source.graph.clone(), 2 * source.expert_bytes(), 0., 1);
    let previous = compare(&mut session, &source, 1, 2, &[0, 1]);
    let compiles = observation.compiles.load(Ordering::Relaxed);
    let x = Tensor::from_f32(&[1, DEPTH], &activation(1)).unwrap();
    let routes = Tensor::from_i64(&[1, 2], &[0, 1]).unwrap();
    observation.failures.store(true, Ordering::Relaxed);
    let before = observation.calls.load(Ordering::Relaxed);
    let error = session
        .run(&[("x", &x), ("routes", &routes)])
        .expect_err("target computation must not publish a result on failure");
    assert!(error.to_string().contains("injected cached expert failure"));
    assert!(observation.calls.load(Ordering::Relaxed) > before);
    observation.failures.store(false, Ordering::Relaxed);
    assert_eq!(compare(&mut session, &source, 1, 2, &[0, 1]), previous);
    assert_eq!(observation.compiles.load(Ordering::Relaxed), compiles);
}
#[test]
fn affine_hybrid_cache_empty_execution_validates_current_scales_then_recovers() {
    for (rows, lanes) in [(0, 2), (2, 0), (1, 2)] {
        let mut source = fixture(rows, lanes, true);
        source.graph.initializers.remove(&source.scale_id);
        source.graph.add_input(source.scale_id);
        let (mut session, observation) =
            configured(source.graph.clone(), 2 * source.expert_bytes(), 0., 3);
        let x = Tensor::from_f32(&[rows, DEPTH], &activation(rows)).unwrap();
        let ids = vec![0; rows * lanes];
        let routes = Tensor::from_i64(&[rows, lanes], &ids).unwrap();
        for invalid in [0., -1., f32::NAN, f32::INFINITY] {
            let mut scales = source.scales.clone();
            *scales.last_mut().unwrap() = invalid;
            let bad = Tensor::from_f32(&[EXPERTS, WIDTH, BLOCKS], &scales).unwrap();
            let error = session
                .run(&[("x", &x), ("routes", &routes), ("scales", &bad)])
                .expect_err("even empty execution validates the complete affine bank");
            assert!(
                error.to_string().to_lowercase().contains("scale"),
                "{error}"
            );
            let good = Tensor::from_f32(&[EXPERTS, WIDTH, BLOCKS], &source.scales).unwrap();
            let result = session
                .run(&[("x", &x), ("routes", &routes), ("scales", &good)])
                .unwrap();
            let expected = source.expected(&activation(rows), &ids, lanes);
            let actual = result[0].to_vec_f32();
            assert_eq!(result[0].shape, [rows, lanes, WIDTH]);
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert!(a.is_finite() && (*a - b).abs() <= 0.0002 * (1. + b.abs()));
            }
        }
        assert_eq!(
            observation.calls.load(Ordering::Relaxed),
            0,
            "mutable scales must not certify a retained target bank"
        );
    }
}
