//! Real Session state codecs, including capture before first kernel execution.
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
use onnx_runtime_session::InferenceSession;

fn session() -> InferenceSession {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.opset_imports.insert(String::new(), 17);
    let output = graph.create_named_value("random", DataType::Float32, static_shape([2]));
    let mut node = Node::new(NodeId(0), "RandomUniform", vec![], vec![output]);
    node.name = "seeded".into();
    node.attributes
        .insert("shape".into(), Attribute::Ints(vec![2]));
    node.attributes.insert("seed".into(), Attribute::Float(7.0));
    node.attributes.insert("dtype".into(), Attribute::Int(1));
    graph.insert_node(node);
    graph.add_output(output);
    InferenceSession::from_graph(graph).unwrap()
}
fn capture(session: &mut InferenceSession) -> Vec<u8> {
    let mut payload = Vec::new();
    let mut participants = 0;
    session
        .visit_node_execution_states(|_, state| {
            participants += 1;
            payload.resize(state.portable_len(), 0);
            state.write_portable(&mut payload)?;
            Ok(())
        })
        .unwrap();
    assert_eq!(participants, 1);
    payload
}
fn values(session: &mut InferenceSession) -> Vec<f32> {
    session.run(&[]).unwrap()[0]
        .try_as_slice_f32()
        .unwrap()
        .to_vec()
}
#[test]
fn preexecution_and_advanced_state_resume_exactly_in_same_and_fresh_session() {
    let mut source = session();
    let initial = capture(&mut source);
    let first = values(&mut source);
    assert_eq!(first, [0.8387454, 0.465715]);
    let advanced = capture(&mut source);
    let second = values(&mut source);
    assert_eq!(second, [0.40450254, 0.9656583]);
    for mut target in [source, session()] {
        target
            .visit_node_execution_states(|_, state| {
                state.validate_portable(&advanced)?;
                state.restore_portable(&advanced)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(values(&mut target), second);
        target
            .visit_node_execution_states(|_, state| {
                state.restore_portable(&initial)?;
                Ok(())
            })
            .unwrap();
        assert_eq!(values(&mut target), first);
    }
}
#[test]
fn malformed_codec_payload_preserves_progression_and_allows_valid_retry() {
    let mut source = session();
    values(&mut source);
    let before = capture(&mut source);
    let mut malformed = before.clone();
    malformed.truncate(malformed.len() - 1);
    assert!(
        source
            .visit_node_execution_states(|_, state| {
                state.restore_portable(&malformed)?;
                Ok(())
            })
            .is_err()
    );
    assert_eq!(capture(&mut source), before);
    source
        .visit_node_execution_states(|_, state| {
            state.restore_portable(&before)?;
            Ok(())
        })
        .unwrap();
    assert_eq!(values(&mut source), [0.40450254, 0.9656583]);
}
