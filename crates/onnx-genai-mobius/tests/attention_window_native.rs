//! Actual Native execution of the same local mask module across canonical layouts.
use onnx_genai_mobius::{
    Result,
    builder::{GraphBuilder, Limits, Module},
    nn::{PrefixWindowInputs, PrefixWindowMask, SlidingWindowMask, WindowInputs},
};
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};

fn task() -> Result<Graph> {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    });
    let sequence = graph.symbol("sequence")?;
    let past = graph.symbol("past")?;
    let query3 = graph.input(
        "query3",
        DataType::Float32,
        vec![1.into(), sequence, 6.into()],
    )?;
    let query4 = graph.input(
        "query4",
        DataType::Float32,
        vec![1.into(), 2.into(), sequence, 3.into()],
    )?;
    let cache = graph.input(
        "past_key",
        DataType::Float32,
        vec![1.into(), 1.into(), past, 3.into()],
    )?;
    let module = SlidingWindowMask::new(2)?;
    let mask3 = module.forward(
        &mut graph.ops(),
        WindowInputs {
            query: query3,
            past_key: cache.clone(),
        },
    )?;
    let mask4 = module.forward(
        &mut graph.ops(),
        WindowInputs {
            query: query4,
            past_key: cache,
        },
    )?;
    graph.output("mask3", &mask3)?;
    graph.output("mask4", &mask4)?;
    graph.finish()
}
#[test]
fn canonical_3d_and_4d_queries_execute_identical_causal_window_masks() {
    let graph = task().unwrap();
    assert_eq!(graph.outputs().len(), 2);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    // S=3 differs from H=2, exposing an accidental query-axis-1 implementation.
    // P=0/2/5 exercise actual full-prefill and retained-cache append offsets.
    for (past, sequence) in [(0usize, 3usize), (2, 3), (5, 1)] {
        let query3 = Tensor::zeros(DataType::Float32, vec![1, sequence, 6]).unwrap();
        let query4 = Tensor::zeros(DataType::Float32, vec![1, 2, sequence, 3]).unwrap();
        let cache = Tensor::zeros(DataType::Float32, vec![1, 1, past, 3]).unwrap();
        let outputs = session
            .run(&[
                ("query3", &query3),
                ("query4", &query4),
                ("past_key", &cache),
            ])
            .unwrap();
        let total = past + sequence;
        let expected = (0..sequence)
            .flat_map(|row| {
                let query = past + row;
                (0..total).map(move |key| u8::from(key <= query && key + 2 > query))
            })
            .collect::<Vec<_>>();
        for mask in &outputs {
            assert_eq!(mask.dtype, DataType::Bool);
            assert_eq!(mask.shape, vec![sequence, total]);
            assert_eq!(mask.as_bytes(), expected.as_slice());
        }
        assert_eq!(outputs[0].as_bytes(), outputs[1].as_bytes());
    }
}

#[test]
fn prefix_window_mask_keeps_causal_prefix_through_eviction() {
    let mut graph = GraphBuilder::new(Limits {
        max_nodes: 100,
        max_inline_bytes: 4096,
    });
    let queries = graph.symbol("queries").unwrap();
    let keys = graph.symbol("keys").unwrap();
    let query_positions = graph
        .input("queries", DataType::Int64, vec![queries])
        .unwrap();
    let key_positions = graph.input("keys", DataType::Int64, vec![keys]).unwrap();
    let mask = PrefixWindowMask::new(2, 3)
        .unwrap()
        .forward(
            &mut graph.ops(),
            PrefixWindowInputs {
                query_positions,
                key_positions,
            },
        )
        .unwrap();
    graph.output("mask", &mask).unwrap();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph.finish().unwrap(), vec![])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let run = |session: &mut InferenceSession, queries: &[i64], keys: &[i64]| {
        let q = Tensor::from_i64(&[queries.len()], queries).unwrap();
        let k = Tensor::from_i64(&[keys.len()], keys).unwrap();
        let out = session.run(&[("queries", &q), ("keys", &k)]).unwrap();
        assert_eq!(out[0].shape, [queries.len(), keys.len()]);
        assert_eq!(out[0].dtype, DataType::Bool);
        out[0].as_bytes().to_vec()
    };
    assert_eq!(
        run(&mut session, &[0, 3, 4], &[0, 1, 2, 3, 4]),
        [1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1,]
    );
    let dense = run(&mut session, &[7, 8], &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    let compact = run(&mut session, &[7, 8], &[0, 1, 5, 6, 7, 8]);
    assert_eq!(compact, [1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1]);
    for (full, kept) in dense.chunks_exact(9).zip(compact.chunks_exact(6)) {
        assert_eq!(full[2..5], [0, 0, 0]);
        assert_eq!(kept, [full[0], full[1], full[5], full[6], full[7], full[8]]);
    }
}
