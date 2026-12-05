//! Actual Native upper_bound results, independently enumerated from boundaries.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module, Operator},
    nn::rank_to_physical::{RankToPhysical, RankToPhysicalInputs},
};
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
fn limits() -> Limits {
    Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    }
}
fn graph(batch: usize, queries: usize, width: usize, length: usize, dynamic: bool) -> Graph {
    let mut task = GraphBuilder::new(limits());
    let ranks = task
        .input(
            "ranks",
            DataType::Int64,
            vec![batch.into(), queries.into(), width.into()],
        )
        .unwrap();
    let length = if dynamic {
        task.symbol("boundary_count_length").unwrap()
    } else {
        length.into()
    };
    let counts = task
        .input("counts", DataType::Int64, vec![batch.into(), length])
        .unwrap();
    let result = RankToPhysical
        .forward(
            &mut task.ops(),
            RankToPhysicalInputs {
                selected_ranks: ranks,
                boundary_counts: counts,
            },
        )
        .unwrap();
    task.output("physical", &result).unwrap();
    task.finish().unwrap()
}
fn check(
    session: &mut InferenceSession,
    b: usize,
    s: usize,
    w: usize,
    l: usize,
    counts: &[i64],
    ranks: &[i64],
) {
    assert_eq!(counts.len(), b * l);
    assert_eq!(ranks.len(), b * s * w);
    let expected = (0..b)
        .flat_map(|batch| {
            let row = &counts[batch * l..(batch + 1) * l];
            assert!(row.windows(2).all(|pair| pair[0] <= pair[1]));
            ranks[batch * s * w..(batch + 1) * s * w]
                .iter()
                .map(move |rank| row.partition_point(|count| count <= rank) as i64 - 1 + counts[0])
        })
        .collect::<Vec<_>>();
    let counts = Tensor::from_i64(&[b, l], counts).unwrap();
    let ranks = Tensor::from_i64(&[b, s, w], ranks).unwrap();
    let result = session
        .run(&[("ranks", &ranks), ("counts", &counts)])
        .unwrap();
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].shape, &[b, s, w]);
    assert_eq!(result[0].to_vec_i64(), expected);
}
fn session(graph: Graph) -> InferenceSession {
    InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap()
}
#[test]
fn physical_rank_lookup_matches_upper_bound_for_padding_jumps_and_negative_prefix() {
    let mut plain = session(graph(2, 2, 5, 8, false));
    check(
        &mut plain,
        2,
        2,
        5,
        8,
        &[0, 0, 1, 2, 2, 3, 4, 5, 0, 1, 1, 4, 4, 5, 6, 6],
        &[
            -2,
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            i64::MAX,
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            i64::MIN,
        ],
    );
    let mut negative = session(graph(2, 2, 5, 7, false));
    check(
        &mut negative,
        2,
        2,
        5,
        7,
        &[-3, -2, -1, 0, 1, 2, 3, -3, -3, -1, -1, 2, 2, 4],
        &[
            i64::MIN,
            -4,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            i64::MAX,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
        ],
    );
    // No incoming tokens still has its single real mask boundary. Different
    // row prefixes deliberately retain HF's common first-row prefix addition.
    let mut single = session(graph(2, 1, 4, 1, false));
    check(
        &mut single,
        2,
        1,
        4,
        1,
        &[-2, -1],
        &[-3, -2, -1, 9, -3, -2, -1, 9],
    );
}
#[test]
fn physical_rank_lookup_reuses_dynamic_boundary_axis_and_preserves_empty_selections() {
    let mut dynamic = session(graph(2, 1, 4, 1, true));
    for (l, counts) in [
        (1, vec![0, 0]),
        (4, vec![0, 1, 1, 3, 0, 0, 2, 4]),
        (7, vec![-2, -1, 0, 1, 2, 3, 4, -2, -2, 0, 0, 2, 3, 5]),
    ] {
        check(
            &mut dynamic,
            2,
            1,
            4,
            l,
            &counts,
            &[-1, 0, 1, 4, -1, 0, 1, 5],
        );
    }
    for (s, w) in [(0, 3), (2, 0), (0, 0)] {
        let mut empty = session(graph(2, s, w, 3, false));
        check(&mut empty, 2, s, w, 3, &[0, 1, 2, 0, 0, 1], &[]);
    }
}
#[test]
fn physical_rank_lookup_rejects_foreign_unknown_and_bad_contracts_before_healthy_retry() {
    use onnx_runtime_shape_inference::{InferenceContext, InferenceRegistry, ShapeInferError};
    fn unknown(_: &mut InferenceContext) -> std::result::Result<(), ShapeInferError> {
        Ok(())
    }
    let mut registry = InferenceRegistry::default_registry();
    registry.register("test.rank_contract", "Unknown", 1, unknown);
    let mut task = GraphBuilder::with_registry(limits(), registry);
    let ranks = task
        .input("ranks", DataType::Int64, vec![2.into(), 1.into(), 3.into()])
        .unwrap();
    let counts = task
        .input("counts", DataType::Int64, vec![2.into(), 4.into()])
        .unwrap();
    let unknown = task
        .ops()
        .op(
            Operator {
                domain: "test.rank_contract",
                name: "Unknown",
                version: 1,
                outputs: 1,
            },
            &[(&counts).into()],
            &[],
        )
        .unwrap();
    let mut other = GraphBuilder::new(limits());
    let foreign = other
        .input("counts", DataType::Int64, vec![2.into(), 4.into()])
        .unwrap();
    assert!(
        RankToPhysical
            .forward(
                &mut task.ops(),
                RankToPhysicalInputs {
                    selected_ranks: ranks.clone(),
                    boundary_counts: foreign
                }
            )
            .unwrap_err()
            .to_string()
            .contains("different graph")
    );
    assert!(
        RankToPhysical
            .forward(
                &mut task.ops(),
                RankToPhysicalInputs {
                    selected_ranks: ranks.clone(),
                    boundary_counts: unknown
                }
            )
            .is_err()
    );
    let empty = task
        .input("empty", DataType::Int64, vec![2.into(), 0.into()])
        .unwrap();
    assert!(
        RankToPhysical
            .forward(
                &mut task.ops(),
                RankToPhysicalInputs {
                    selected_ranks: ranks.clone(),
                    boundary_counts: empty
                }
            )
            .is_err()
    );
    let wrong = task
        .input("wrong", DataType::Float32, vec![2.into(), 4.into()])
        .unwrap();
    assert!(
        RankToPhysical
            .forward(
                &mut task.ops(),
                RankToPhysicalInputs {
                    selected_ranks: ranks.clone(),
                    boundary_counts: wrong
                }
            )
            .is_err()
    );
    let output = RankToPhysical
        .forward(
            &mut task.ops(),
            RankToPhysicalInputs {
                selected_ranks: ranks,
                boundary_counts: counts,
            },
        )
        .unwrap();
    task.output("physical", &output).unwrap();
    let graph = task.finish().unwrap();
    // One intentionally unknown-contract node; failed mapping calls add none.
    assert_eq!(
        graph.num_nodes(),
        self::graph(2, 1, 3, 4, false).num_nodes() + 1
    );
}
