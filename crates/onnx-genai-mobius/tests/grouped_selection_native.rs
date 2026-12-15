//! Actual Native valid-token ranks, independently enumerated per query.
use onnx_genai_mobius::{
    builder::{GraphBuilder, Limits, Module},
    nn::grouped_selection::{GroupSelectionInputs, GroupedCausalSelection},
};
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};

fn graph(group: usize, budget: usize, candidates: usize) -> Graph {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    });
    let scores = graph
        .input(
            "scores",
            DataType::Float32,
            vec![2.into(), 5.into(), candidates.into()],
        )
        .unwrap();
    let query_counts = graph
        .input("counts", DataType::Int64, vec![2.into(), 5.into()])
        .unwrap();
    let sequence_starts = graph
        .input("starts", DataType::Int64, vec![2.into(), 5.into()])
        .unwrap();
    let selected = GroupedCausalSelection::new(group, budget)
        .unwrap()
        .forward(
            &mut graph.ops(),
            GroupSelectionInputs {
                scores,
                query_counts,
                sequence_starts,
            },
        )
        .unwrap();
    graph.output("ranks", &selected).unwrap();
    graph.finish().unwrap()
}
fn counts(group: usize) -> (Vec<i64>, Vec<i64>) {
    let g = group as i64;
    (
        vec![
            0,
            1,
            g,
            3 * g + 1,
            5 * g,
            1,
            2 * g,
            2 * g + 1,
            4 * g,
            5 * g + 1,
        ],
        vec![0, 0, 0, 0, 0, 0, 0, 0, 3 * g, 3 * g],
    )
}
fn expected(
    scores: &[f32],
    candidates: usize,
    query: i64,
    start: i64,
    group: usize,
    budget: usize,
) -> Vec<i64> {
    let g = group as i64;
    let mut groups = (0..candidates)
        .filter(|&i| (i as i64) >= start / g && (i as i64) < query / g)
        .collect::<Vec<_>>();
    groups.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
    groups.truncate(budget / group);
    let mut ranks = groups
        .into_iter()
        .flat_map(|i| (0..group).map(move |offset| (i * group + offset) as i64))
        .collect::<Vec<_>>();
    ranks.resize(budget, -1);
    ranks.extend((0..group - 1).map(|offset| {
        let rank = (query / g) * g + offset as i64;
        if rank < query { rank } else { -1 }
    }));
    ranks
}
#[test]
fn static_candidate_width_only_pads_to_the_top_k_requirement() {
    for (candidates, width) in [(0, 2), (1, 2), (2, 3), (6, 7)] {
        let graph = graph(4, 8, candidates);
        let top_k = graph
            .topological_order()
            .unwrap()
            .into_iter()
            .map(|id| graph.node(id))
            .find(|node| node.op_type == "TopK")
            .unwrap();
        let scores = graph.value(top_k.inputs()[0].unwrap());
        assert_eq!(scores.shape()[2].as_static(), Some(width));
    }
}

#[test]
fn standard_group_selection_matches_scalar_for_budget_tail_and_empty_candidates() {
    // Nontrivial exclusion, non-multiple budget, no complete-group budget,
    // group-size one, and a genuinely zero-length candidate axis.
    for (group, budget, candidates) in [(3, 7, 6), (4, 2, 6), (1, 3, 6), (4, 8, 0), (2, 0, 4)] {
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(graph(group, budget, candidates), vec![])
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let (count_values, start_values) = counts(group);
        let scores = (0..10)
            .flat_map(|row| (0..candidates).map(move |i| ((i * 13 + row * 7) % 19) as f32))
            .collect::<Vec<_>>();
        let expected = (0..10)
            .flat_map(|row| {
                expected(
                    &scores[row * candidates..(row + 1) * candidates],
                    candidates,
                    count_values[row],
                    start_values[row],
                    group,
                    budget,
                )
            })
            .collect::<Vec<_>>();
        let scores = Tensor::from_f32(&[2, 5, candidates], &scores).unwrap();
        let counts = Tensor::from_i64(&[2, 5], &count_values).unwrap();
        let starts = Tensor::from_i64(&[2, 5], &start_values).unwrap();
        let output = session
            .run(&[
                ("scores", &scores),
                ("counts", &counts),
                ("starts", &starts),
            ])
            .unwrap();
        assert_eq!(
            output[0].to_vec_i64(),
            expected,
            "group={group}, budget={budget}, candidates={candidates}"
        );
    }
}
#[test]
fn zero_score_ties_keep_valid_causal_groups_instead_of_treating_them_as_padding() {
    let (group, budget, candidates) = (3, 7, 6);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph(group, budget, candidates), vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let (count_values, start_values) = counts(group);
    let scores = Tensor::from_f32(&[2, 5, candidates], &vec![0.; 10 * candidates]).unwrap();
    let counts = Tensor::from_i64(&[2, 5], &count_values).unwrap();
    let starts = Tensor::from_i64(&[2, 5], &start_values).unwrap();
    let output = session
        .run(&[
            ("scores", &scores),
            ("counts", &counts),
            ("starts", &starts),
        ])
        .unwrap();
    let ranks = output[0].to_vec_i64();
    for (row, selected) in ranks.chunks_exact(budget + group - 1).enumerate() {
        let first = start_values[row] / group as i64;
        let complete = count_values[row] / group as i64;
        let available = (complete.min(candidates as i64) - first).max(0) as usize;
        let valid = selected[..budget]
            .iter()
            .copied()
            .filter(|&i| i >= 0)
            .collect::<Vec<_>>();
        assert_eq!(valid.len(), available.min(budget / group) * group);
        assert_eq!(
            valid
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len(),
            valid.len()
        );
        for rank in valid {
            assert!(rank / (group as i64) >= first && rank / (group as i64) < complete);
        }
        let reference = expected(
            &vec![0.; candidates],
            candidates,
            count_values[row],
            start_values[row],
            group,
            budget,
        );
        assert_eq!(&selected[budget..], &reference[budget..]);
    }
}

#[test]
fn late_foreign_count_refuses_before_any_operator_then_same_builder_retries() {
    let limits = Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    };
    let mut task = GraphBuilder::new(limits);
    let scores = task
        .input(
            "scores",
            DataType::Float32,
            vec![2.into(), 5.into(), 6.into()],
        )
        .unwrap();
    let query_counts = task
        .input("counts", DataType::Int64, vec![2.into(), 5.into()])
        .unwrap();
    let starts = task
        .input("starts", DataType::Int64, vec![2.into(), 5.into()])
        .unwrap();
    let mut foreign = GraphBuilder::new(limits);
    let foreign_starts = foreign
        .input("starts", DataType::Int64, vec![2.into(), 5.into()])
        .unwrap();
    let selection = GroupedCausalSelection::new(3, 7).unwrap();
    let error = selection
        .forward(
            &mut task.ops(),
            GroupSelectionInputs {
                scores: scores.clone(),
                query_counts: query_counts.clone(),
                sequence_starts: foreign_starts,
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("different graph"), "{error}");
    let selected = selection
        .forward(
            &mut task.ops(),
            GroupSelectionInputs {
                scores,
                query_counts,
                sequence_starts: starts,
            },
        )
        .unwrap();
    task.output("ranks", &selected).unwrap();
    let actual = task.finish().unwrap();
    let healthy = graph(3, 7, 6);
    assert_eq!(
        actual.num_nodes(),
        healthy.num_nodes(),
        "foreign refusal must precede all Shape/constants/operator construction"
    );
    assert_eq!(actual.initializers().len(), healthy.initializers().len());
}
