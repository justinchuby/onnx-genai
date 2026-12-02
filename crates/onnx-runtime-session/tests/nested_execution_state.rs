//! Actual CPU control-flow state, independent of shape caches and eviction.
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::{InferenceSession, NodeExecutionStatePath};
use std::collections::BTreeMap;

// Independently generated Python integer counter permutation for seed7; the
// first20 values exactly match the separately checked Native fixture oracle.
const ORACLE: [f32; 128] = [
    f32::from_bits(0x3f56b805),
    f32::from_bits(0x3eee7232),
    f32::from_bits(0x3ecf1af5),
    f32::from_bits(0x3f773562),
    f32::from_bits(0x3ed1253f),
    f32::from_bits(0x3b1c7b44),
    f32::from_bits(0x3d6dd4cb),
    f32::from_bits(0x3f41a6d8),
    f32::from_bits(0x3f4cf32c),
    f32::from_bits(0x3d7ddda9),
    f32::from_bits(0x3ee56c53),
    f32::from_bits(0x3d9442ac),
    f32::from_bits(0x3f69b12a),
    f32::from_bits(0x3f31f5c8),
    f32::from_bits(0x3ede01ce),
    f32::from_bits(0x3e2e31ef),
    f32::from_bits(0x3f107d59),
    f32::from_bits(0x3e8c1fd0),
    f32::from_bits(0x3e38bf37),
    f32::from_bits(0x3ee9f694),
    f32::from_bits(0x3f567bac),
    f32::from_bits(0x3f399317),
    f32::from_bits(0x3f7299ab),
    f32::from_bits(0x3dd0ff16),
    f32::from_bits(0x3eebc362),
    f32::from_bits(0x3f3e310f),
    f32::from_bits(0x3f1d686b),
    f32::from_bits(0x3e6f6fad),
    f32::from_bits(0x3f7cc446),
    f32::from_bits(0x3ef6d108),
    f32::from_bits(0x3f0599fc),
    f32::from_bits(0x3ca29735),
    f32::from_bits(0x3eca9d9a),
    f32::from_bits(0x3ec94536),
    f32::from_bits(0x3f022674),
    f32::from_bits(0x3e00c3ee),
    f32::from_bits(0x3d84e7b0),
    f32::from_bits(0x3f6e8823),
    f32::from_bits(0x3f131dfa),
    f32::from_bits(0x3d94d643),
    f32::from_bits(0x3dbb45cf),
    f32::from_bits(0x3e9c851a),
    f32::from_bits(0x3f390539),
    f32::from_bits(0x3d823e71),
    f32::from_bits(0x3e61483c),
    f32::from_bits(0x3f6f2bb8),
    f32::from_bits(0x3eb7501d),
    f32::from_bits(0x3d0eb3ef),
    f32::from_bits(0x3e7c4d57),
    f32::from_bits(0x3f7bf541),
    f32::from_bits(0x3ebbb6e7),
    f32::from_bits(0x3dfcbb6b),
    f32::from_bits(0x3e36bdfa),
    f32::from_bits(0x3e3f2995),
    f32::from_bits(0x3f0c458f),
    f32::from_bits(0x3f51bb1c),
    f32::from_bits(0x3ea56508),
    f32::from_bits(0x3f2bab9a),
    f32::from_bits(0x3f6adbbe),
    f32::from_bits(0x3a53d18c),
    f32::from_bits(0x3ee97b70),
    f32::from_bits(0x3e803341),
    f32::from_bits(0x3f1a3044),
    f32::from_bits(0x3f2ecb1a),
    f32::from_bits(0x3eaabb6a),
    f32::from_bits(0x3f55ef12),
    f32::from_bits(0x3e302a9d),
    f32::from_bits(0x3f7ce4b4),
    f32::from_bits(0x3f778403),
    f32::from_bits(0x3e26b963),
    f32::from_bits(0x3ec97fad),
    f32::from_bits(0x3f234ef7),
    f32::from_bits(0x3ebdea9d),
    f32::from_bits(0x3f1673a0),
    f32::from_bits(0x3f62d747),
    f32::from_bits(0x3f07ea36),
    f32::from_bits(0x3f1e571a),
    f32::from_bits(0x3f79cb52),
    f32::from_bits(0x3f245e6e),
    f32::from_bits(0x3f3006d6),
    f32::from_bits(0x3f26d354),
    f32::from_bits(0x3f104c8d),
    f32::from_bits(0x3eb480de),
    f32::from_bits(0x3f54cec5),
    f32::from_bits(0x3eb7a179),
    f32::from_bits(0x3f1c1b05),
    f32::from_bits(0x3ea8017c),
    f32::from_bits(0x3f5e7696),
    f32::from_bits(0x3ed9210f),
    f32::from_bits(0x3d0c0eb3),
    f32::from_bits(0x3f53a56b),
    f32::from_bits(0x3f54c3f9),
    f32::from_bits(0x3edaa0f5),
    f32::from_bits(0x3ed7d730),
    f32::from_bits(0x3eabe212),
    f32::from_bits(0x3d4863fe),
    f32::from_bits(0x3dda93b8),
    f32::from_bits(0x3f47fbc6),
    f32::from_bits(0x3f4c20cb),
    f32::from_bits(0x3e319b34),
    f32::from_bits(0x3f7794c5),
    f32::from_bits(0x3f451b11),
    f32::from_bits(0x3eb7dd07),
    f32::from_bits(0x3f3988a0),
    f32::from_bits(0x3f42c6e8),
    f32::from_bits(0x3eb21bd6),
    f32::from_bits(0x3d6525ce),
    f32::from_bits(0x3d8825a5),
    f32::from_bits(0x3e31e36a),
    f32::from_bits(0x3f65cde1),
    f32::from_bits(0x3e9fdd23),
    f32::from_bits(0x3f6cda96),
    f32::from_bits(0x3f094838),
    f32::from_bits(0x3f7ac47f),
    f32::from_bits(0x3e6973b6),
    f32::from_bits(0x3ef13e9b),
    f32::from_bits(0x3e8f9463),
    f32::from_bits(0x3e07906d),
    f32::from_bits(0x3db76b92),
    f32::from_bits(0x3ec12950),
    f32::from_bits(0x3f7ae509),
    f32::from_bits(0x3f7c6cc5),
    f32::from_bits(0x3f7c9f0e),
    f32::from_bits(0x3e3b1e76),
    f32::from_bits(0x3eff0101),
    f32::from_bits(0x3eb37f8e),
    f32::from_bits(0x3f65a07a),
    f32::from_bits(0x3e893d09),
];

fn graph() -> Graph {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 17);
    graph
}
fn random(
    graph: &mut Graph,
    input: onnx_runtime_ir::ValueId,
    shape: Vec<Dim>,
    seed: Option<f32>,
) -> onnx_runtime_ir::ValueId {
    let output = graph.create_named_value("random", DataType::Float32, shape);
    let mut node = Node::new(
        NodeId(0),
        "RandomUniformLike",
        vec![Some(input)],
        vec![output],
    );
    node.name = "same-named-logical-stream".into();
    if let Some(seed) = seed {
        node.attributes
            .insert("seed".into(), Attribute::Float(seed));
    }
    graph.insert_node(node);
    output
}
fn if_session() -> InferenceSession {
    if_session_with_seed(Some(7.0))
}
fn if_session_with_seed(seed: Option<f32>) -> InferenceSession {
    let mut root = graph();
    let width = root.intern_symbol("width");
    let input = root.create_named_value("data", DataType::Float32, vec![Dim::Symbolic(width)]);
    root.add_input(input);
    let cond = root.create_named_value("cond", DataType::Bool, static_shape([]));
    root.add_input(cond);
    let output = root.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(width)]);
    let branch = root.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![output]));
    for attribute in ["then_branch", "else_branch"] {
        let mut body = graph();
        let width = body.intern_symbol("width");
        let captured =
            body.create_named_value("data", DataType::Float32, vec![Dim::Symbolic(width)]);
        let output = random(&mut body, captured, vec![Dim::Symbolic(width)], seed);
        body.add_output(output);
        root.subgraphs.insert((branch, attribute.into()), body);
    }
    root.add_output(output);
    InferenceSession::from_graph(root).unwrap()
}
fn run_if(session: &mut InferenceSession, width: usize, branch: bool) -> Vec<f32> {
    let allocator = session.host_tensor_allocator().unwrap();
    let data = allocator.from_f32(&[width], &vec![0.; width]).unwrap();
    let cond = allocator
        .from_raw(DataType::Bool, vec![], &[u8::from(branch)])
        .unwrap();
    session.run(&[("data", &data), ("cond", &cond)]).unwrap()[0]
        .try_as_slice_f32()
        .unwrap()
        .to_vec()
}
type Snapshot = BTreeMap<NodeExecutionStatePath, Vec<u8>>;
fn capture(session: &mut InferenceSession) -> Snapshot {
    let mut saved = BTreeMap::new();
    session
        .visit_node_execution_states(|path, codec| {
            let mut bytes = vec![0; codec.portable_len()];
            codec.write_portable(&mut bytes)?;
            assert!(saved.insert(path.clone(), bytes).is_none());
            Ok(())
        })
        .unwrap();
    saved
}
fn restore(session: &mut InferenceSession, saved: &Snapshot) {
    let mut found = 0;
    session
        .visit_node_execution_states(|path, codec| {
            codec.validate_portable(saved.get(path).expect("complete logical path"))?;
            found += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(found, saved.len());
    session
        .visit_node_execution_states(|path, codec| {
            codec.restore_portable(&saved[path])?;
            Ok(())
        })
        .unwrap();
}
#[test]
fn if_branches_share_progress_across_shapes_and_eviction_but_not_each_other() {
    let mut source = if_session();
    let cold = capture(&mut source);
    assert_eq!(
        cold.len(),
        2,
        "inventory includes the unseen sibling before execution"
    );
    let paths: Vec<_> = cold.keys().collect();
    assert_eq!(
        paths[0].node, paths[1].node,
        "leaf ids deliberately collide"
    );
    assert_ne!(paths[0].graphs, paths[1].graphs);
    let mut cursor = 0;
    for width in [1, 2, 3] {
        for branch in [false, true] {
            assert_eq!(
                run_if(&mut source, width, branch),
                ORACLE[cursor..cursor + width]
            );
        }
        cursor += width;
    }
    let saved = capture(&mut source);
    let continuation = |session: &mut InferenceSession| {
        let mut cursor = 6;
        for width in [4, 5, 1] {
            for branch in [false, true] {
                assert_eq!(
                    run_if(session, width, branch),
                    ORACLE[cursor..cursor + width]
                );
            }
            cursor += width;
        }
    };
    continuation(&mut source);
    assert_eq!(
        source.control_flow_stats().subgraph_builds,
        12,
        "six distinct/missed signatures per branch prove the return-to-width1 eviction case ran"
    );
    restore(&mut source, &saved);
    continuation(&mut source);
    let mut fresh = if_session();
    restore(&mut fresh, &saved);
    continuation(&mut fresh);
    restore(&mut fresh, &cold);
    assert_eq!(run_if(&mut fresh, 2, false), ORACLE[..2]);
    assert_eq!(run_if(&mut fresh, 2, true), ORACLE[..2]);
}

fn loop_session() -> InferenceSession {
    InferenceSession::from_graph(loop_graph()).unwrap()
}
fn loop_graph() -> Graph {
    let mut root = graph();
    let width = root.intern_symbol("width");
    let input = root.create_named_value("data", DataType::Float32, vec![Dim::Symbolic(width)]);
    root.add_input(input);
    let trip = root.create_named_value("trip", DataType::Int64, static_shape([]));
    root.add_input(trip);
    let cond = root.create_named_value("cond", DataType::Bool, static_shape([]));
    root.add_input(cond);
    let output = root.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(width)]);
    let owner = root.insert_node(Node::new(
        NodeId(0),
        "Loop",
        vec![Some(trip), Some(cond), Some(input)],
        vec![output],
    ));
    let mut body = graph();
    let iter = body.create_named_value("iter", DataType::Int64, static_shape([]));
    body.add_input(iter);
    let condition = body.create_named_value("condition", DataType::Bool, static_shape([]));
    body.add_input(condition);
    let width = body.intern_symbol("width");
    let carried = body.create_named_value("carried", DataType::Float32, vec![Dim::Symbolic(width)]);
    body.add_input(carried);
    let keep = body.create_named_value("keep", DataType::Bool, static_shape([]));
    body.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(condition)],
        vec![keep],
    ));
    let next = random(&mut body, carried, vec![Dim::Symbolic(width)], Some(7.0));
    body.add_output(keep);
    body.add_output(next);
    root.subgraphs.insert((owner, "body".into()), body);
    root.add_output(output);
    root
}
fn run_loop(session: &mut InferenceSession, width: usize) -> Vec<f32> {
    let allocator = session.host_tensor_allocator().unwrap();
    let data = allocator.from_f32(&[width], &vec![0.; width]).unwrap();
    let trip = allocator.from_i64(&[], &[2]).unwrap();
    let cond = allocator.from_raw(DataType::Bool, vec![], &[1]).unwrap();
    session
        .run(&[("data", &data), ("trip", &trip), ("cond", &cond)])
        .unwrap()[0]
        .try_as_slice_f32()
        .unwrap()
        .to_vec()
}
#[test]
fn loop_body_progress_survives_shape_plan_eviction_and_fresh_restore() {
    let mut source = loop_session();
    let mut cursor = 0;
    for width in [1, 2, 3] {
        assert_eq!(
            run_loop(&mut source, width),
            ORACLE[cursor + width..cursor + 2 * width]
        );
        cursor += 2 * width;
    }
    let saved = capture(&mut source);
    assert_eq!(saved.len(), 1);
    let continuation = |session: &mut InferenceSession| {
        let mut cursor = 12;
        for width in [4, 5, 1] {
            assert_eq!(
                run_loop(session, width),
                ORACLE[cursor + width..cursor + 2 * width]
            );
            cursor += 2 * width;
        }
    };
    continuation(&mut source);
    assert_eq!(
        source.control_flow_stats().subgraph_builds,
        6,
        "five widths plus rebuilt width1 exceed the four-plan cache"
    );
    restore(&mut source, &saved);
    continuation(&mut source);
    let mut fresh = loop_session();
    restore(&mut fresh, &saved);
    continuation(&mut fresh);
}
fn scan_session() -> InferenceSession {
    let mut root = graph();
    let width = root.intern_symbol("width");
    let input = root.create_named_value(
        "data",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width)],
    );
    root.add_input(input);
    let output = root.create_named_value(
        "output",
        DataType::Float32,
        vec![Dim::Static(2), Dim::Symbolic(width)],
    );
    let mut node = Node::new(NodeId(0), "Scan", vec![Some(input)], vec![output]);
    node.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(1));
    let owner = root.insert_node(node);
    let mut body = graph();
    let width = body.intern_symbol("width");
    let row = body.create_named_value("row", DataType::Float32, vec![Dim::Symbolic(width)]);
    body.add_input(row);
    let next = random(&mut body, row, vec![Dim::Symbolic(width)], Some(7.0));
    body.add_output(next);
    root.subgraphs.insert((owner, "body".into()), body);
    root.add_output(output);
    InferenceSession::from_graph(root).unwrap()
}
fn run_scan(session: &mut InferenceSession, width: usize) -> Vec<f32> {
    let data = session
        .host_tensor_allocator()
        .unwrap()
        .from_f32(&[2, width], &vec![0.; 2 * width])
        .unwrap();
    let output = session.run(&[("data", &data)]).unwrap();
    assert_eq!(output[0].shape, [2, width]);
    output[0].try_as_slice_f32().unwrap().to_vec()
}
#[test]
fn scan_body_progress_survives_shape_plan_eviction_and_fresh_restore() {
    let mut source = scan_session();
    let mut cursor = 0;
    for width in [1, 2, 3] {
        assert_eq!(
            run_scan(&mut source, width),
            ORACLE[cursor..cursor + 2 * width]
        );
        cursor += 2 * width;
    }
    let saved = capture(&mut source);
    assert_eq!(saved.len(), 1);
    let continuation = |session: &mut InferenceSession| {
        let mut cursor = 12;
        for width in [4, 5, 1] {
            assert_eq!(run_scan(session, width), ORACLE[cursor..cursor + 2 * width]);
            cursor += 2 * width;
        }
    };
    continuation(&mut source);
    assert_eq!(
        source.control_flow_stats().subgraph_builds,
        6,
        "five widths plus rebuilt width1 exceed the four-plan cache"
    );
    restore(&mut source, &saved);
    continuation(&mut source);
    let mut fresh = scan_session();
    restore(&mut fresh, &saved);
    continuation(&mut fresh);
}

#[test]
fn initialized_unseeded_branch_keys_and_counters_restore_without_reseeding() {
    let mut source = if_session_with_seed(None);
    let initial = capture(&mut source);
    for branch in [false, true] {
        run_if(&mut source, 2, branch);
    }
    let saved = capture(&mut source);
    assert_ne!(
        saved, initial,
        "both real unseeded streams have materialized key/counter state"
    );
    let expected: Vec<_> = [3, 4, 5, 1]
        .into_iter()
        .flat_map(|width| [false, true].into_iter().map(move |branch| (width, branch)))
        .map(|(width, branch)| (width, branch, run_if(&mut source, width, branch)))
        .collect();
    let continuation = |target: &mut InferenceSession| {
        for (width, branch, values) in &expected {
            assert_eq!(run_if(target, *width, *branch), *values);
        }
    };
    restore(&mut source, &saved);
    assert_eq!(
        capture(&mut source),
        saved,
        "restore actual saved keys, not new entropy"
    );
    continuation(&mut source);
    let mut fresh = if_session_with_seed(None);
    restore(&mut fresh, &saved);
    assert_eq!(capture(&mut fresh), saved);
    continuation(&mut fresh);
}

fn nested_loop_session() -> InferenceSession {
    let mut root = loop_graph();
    let body = root.subgraphs.get_mut(&(NodeId(0), "body".into())).unwrap();
    let random_id = body
        .nodes
        .iter()
        .find(|(_, node)| node.op_type == "RandomUniformLike")
        .unwrap()
        .0;
    let output = body.node(random_id).outputs[0].unwrap();
    let condition = body
        .values
        .iter()
        .find(|(_, value)| value.name.as_deref() == Some("condition"))
        .unwrap()
        .0;
    body.replace_node(
        random_id,
        Node::new(random_id, "If", vec![Some(condition)], vec![output]),
    );
    for attribute in ["then_branch", "else_branch"] {
        let mut branch = graph();
        let width = branch.intern_symbol("width");
        let carried =
            branch.create_named_value("carried", DataType::Float32, vec![Dim::Symbolic(width)]);
        let output = random(&mut branch, carried, vec![Dim::Symbolic(width)], Some(7.0));
        branch.add_output(output);
        body.subgraphs.insert((random_id, attribute.into()), branch);
    }
    InferenceSession::from_graph(root).unwrap()
}
#[test]
fn nested_if_state_outlives_eviction_of_the_outer_loop_shape_plan() {
    let mut source = nested_loop_session();
    let initial = capture(&mut source);
    assert_eq!(initial.len(), 2);
    assert!(initial.keys().all(|path| path.graphs.len() == 2));
    let mut cursor = 0;
    for width in [1, 2, 3] {
        assert_eq!(
            run_loop(&mut source, width),
            ORACLE[cursor + width..cursor + 2 * width]
        );
        cursor += 2 * width;
    }
    let saved = capture(&mut source);
    let continuation = |target: &mut InferenceSession| {
        let mut cursor = 12;
        for width in [4, 5, 1] {
            assert_eq!(
                run_loop(target, width),
                ORACLE[cursor + width..cursor + 2 * width]
            );
            cursor += 2 * width;
        }
    };
    continuation(&mut source);
    assert_eq!(source.control_flow_stats().subgraph_builds, 6);
    restore(&mut source, &saved);
    continuation(&mut source);
    let mut fresh = nested_loop_session();
    restore(&mut fresh, &saved);
    continuation(&mut fresh);
}
#[test]
fn nested_visitor_error_keeps_the_exact_path_and_original_error_source() {
    use std::error::Error;
    let mut session = nested_loop_session();
    let expected = capture(&mut session).keys().next().unwrap().clone();
    let error = session
        .visit_node_execution_states(|path, _| {
            if *path == expected {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "injected codec caller cause",
                )
                .into());
            }
            Ok(())
        })
        .unwrap_err();
    assert!(error.to_string().contains(&expected.to_string()));
    assert_eq!(
        error.source().unwrap().to_string(),
        "injected codec caller cause"
    );
}
