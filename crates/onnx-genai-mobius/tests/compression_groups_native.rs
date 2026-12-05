//! Real Native grouping across padding, unequal batches and packed boundaries.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module},
    nn::{CompressionCountLayout, CompressionGroups, CompressionGroupsInputs},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
const G: usize = 3;
const D: usize = 3;
fn session(batch: usize, packed: bool) -> InferenceSession {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 8192,
    });
    let s = graph.symbol("query").unwrap();
    let l = graph.symbol("full_counts").unwrap();
    let states = graph
        .input("states", DataType::Float32, vec![batch.into(), s, D.into()])
        .unwrap();
    let counts = graph
        .input(
            "counts",
            DataType::Int64,
            if packed {
                vec![l]
            } else {
                vec![batch.into(), l]
            },
        )
        .unwrap();
    let tail = graph
        .input(
            "tail",
            DataType::Float32,
            vec![batch.into(), G.into(), D.into()],
        )
        .unwrap();
    let module = CompressionGroups::new(
        G,
        D,
        DataType::Float32,
        if packed {
            CompressionCountLayout::Packed
        } else {
            CompressionCountLayout::Batched
        },
    )
    .unwrap();
    let mut other = GraphBuilder::new(Limits {
        max_nodes: 1,
        max_inline_bytes: 0,
    });
    let bad = other
        .input(
            "foreign",
            DataType::Float32,
            vec![batch.into(), G.into(), D.into()],
        )
        .unwrap();
    assert!(
        module
            .forward(
                &mut graph.ops(),
                CompressionGroupsInputs {
                    states: states.clone(),
                    boundary_counts: counts.clone(),
                    past_tail: bad
                }
            )
            .is_err()
    );
    let result = module
        .forward(
            &mut graph.ops(),
            CompressionGroupsInputs {
                states,
                boundary_counts: counts,
                past_tail: tail,
            },
        )
        .unwrap();
    graph.output("groups", &result.groups).unwrap();
    graph.output("present_tail", &result.tail).unwrap();
    graph.output("past_groups", &result.past_groups).unwrap();
    graph
        .output("completed_groups", &result.completed_groups)
        .unwrap();
    InferenceSession::builder()
        .model_graph_with_keyed_weights(graph.finish().unwrap(), vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap()
}
fn row(n: f32) -> [f32; D] {
    [n, n + 0.25, n + 0.5]
}
fn values(ids: &[i32]) -> Vec<f32> {
    ids.iter()
        .flat_map(|&n| if n == 0 { [0.; D] } else { row(n as f32) })
        .collect()
}
fn call(
    session: &mut InferenceSession,
    batch: usize,
    ids: &[i32],
    counts: &[i64],
    tail: &Tensor,
    packed: bool,
) -> Vec<Tensor> {
    let states = Tensor::from_f32(&[batch, ids.len() / batch, D], &values(ids)).unwrap();
    let counts = Tensor::from_i64(
        if packed {
            vec![counts.len()]
        } else {
            vec![batch, counts.len() / batch]
        }
        .as_slice(),
        counts,
    )
    .unwrap();
    session
        .run(&[("states", &states), ("counts", &counts), ("tail", tail)])
        .unwrap()
}
#[test]
fn compression_groups_batched_padding_and_unequal_tails_match_literal_whole_and_chunks() {
    let mut session = session(2, false);
    let zero = Tensor::from_f32(&[2, G, D], &[0.; 2 * G * D]).unwrap();
    // Rows 9/8 and 7 are padding, so their nonzero data MUST never enter pools.
    let first = call(
        &mut session,
        2,
        &[1, 9, 2, 3, 8, 4, 5, 7],
        &[0, 1, 1, 2, 3, 0, 0, 1, 2, 2],
        &zero,
        false,
    );
    assert_eq!(first[0].shape, vec![2, 2, G, D]);
    assert_eq!(
        first[0].to_vec_f32(),
        values(&[1, 2, 3, 0, 0, 0, 4, 5, 0, 0, 0, 0])
    );
    assert_eq!(first[1].to_vec_f32(), values(&[0, 0, 0, 4, 5, 0]));
    assert_eq!(first[2].to_vec_i64(), vec![0, 0]);
    assert_eq!(first[3].to_vec_i64(), vec![1, 0]);
    let next = call(
        &mut session,
        2,
        &[6, 7, 8, 9],
        &[0, 1, 1, 2, 3, 4, 5, 0, 0, 1, 2, 2, 3, 4],
        &first[1],
        false,
    );
    assert_eq!(next[0].to_vec_f32(), values(&[6, 7, 0, 4, 5, 8]));
    assert_eq!(next[1].to_vec_f32(), values(&[6, 7, 0, 9, 0, 0]));
    assert_eq!(next[2].to_vec_i64(), vec![1, 0]);
    assert_eq!(next[3].to_vec_i64(), vec![0, 1]);
    let whole = call(
        &mut session,
        2,
        &[1, 9, 2, 3, 6, 7, 8, 4, 5, 7, 8, 9],
        &[0, 1, 1, 2, 3, 4, 5, 0, 0, 1, 2, 2, 3, 4],
        &zero,
        false,
    );
    assert_eq!(
        whole[0].to_vec_f32(),
        values(&[1, 2, 3, 6, 7, 0, 4, 5, 8, 9, 0, 0])
    );
    assert_eq!(whole[1].to_vec_f32(), next[1].to_vec_f32());
}
#[test]
fn compression_groups_packed_negative_prefix_reserves_real_boundary_capacity() {
    let mut session = session(1, true);
    let zero = Tensor::from_f32(&[1, G, D], &[0.; G * D]).unwrap();
    // Two packed sequences of length2. Counts jump 2→4; prefix reserves G.
    let whole = call(
        &mut session,
        1,
        &[1, 2, 3, 4],
        &[-3, -2, -1, 0, 1, 2, 4, 5],
        &zero,
        true,
    );
    assert_eq!(whole[0].shape, vec![1, 3, G, D]);
    assert_eq!(whole[0].to_vec_f32(), values(&[1, 2, 0, 3, 4, 0, 0, 0, 0]));
    assert_eq!(whole[1].to_vec_f32(), values(&[3, 4, 0]));
    assert_eq!(whole[3].to_vec_i64(), vec![1]);
    let first = call(&mut session, 1, &[1, 2], &[0, 1, 2], &zero, true);
    let second = call(
        &mut session,
        1,
        &[3, 4],
        &[-3, -2, -1, 0, 1, 2, 4, 5],
        &first[1],
        true,
    );
    assert_eq!(whole[0].to_vec_f32(), second[0].to_vec_f32());
    assert_eq!(whole[1].to_vec_f32(), second[1].to_vec_f32());
}
