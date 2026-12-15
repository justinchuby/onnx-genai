//! A graph-kernel's shape proof cannot replace existing boundary facts or
//! overflow the allocation that the executor will admit after validation.
use super::dispatch::validate_graph_metadata_output_shapes;
use super::*;
use onnx_runtime_ir::{Dim, SymbolId};

fn fixture(dtype: DataType, shape: Vec<Dim>) -> (Graph, Node, ValueId) {
    let mut graph = Graph::new();
    let output = graph.create_named_value("result", dtype, shape);
    let mut node = Node::new(NodeId(0), "DeclaredProjection", vec![], vec![output]);
    node.push_output(None);
    (graph, node, output)
}
fn matrix(dtype: DataType) -> (Graph, Node, ValueId) {
    fixture(dtype, vec![Dim::Symbolic(SymbolId(0)), Dim::Static(4)])
}
fn error(graph: &Graph, node: &Node, shapes: Vec<Vec<usize>>) -> String {
    validate_graph_metadata_output_shapes(
        graph,
        node,
        node.inputs(),
        shapes,
        &FastMap::default(),
        "shape_target",
    )
    .unwrap_err()
    .to_string()
}

#[test]
fn graph_metadata_shapes_preserve_optional_slots_and_zero_extents() {
    let (graph, node, _) = matrix(DataType::Float32);
    let known = FastMap::default();
    let actual = validate_graph_metadata_output_shapes(
        &graph,
        &node,
        node.inputs(),
        vec![vec![0, 4], vec![usize::MAX]],
        &known,
        "shape_target",
    )
    .unwrap();
    assert_eq!(actual, [vec![0, 4]]);
    assert!(known.is_empty(), "validation never publishes partial facts");
}

#[test]
fn graph_metadata_shapes_reject_arity_rank_and_static_conflicts() {
    let (graph, node, _) = matrix(DataType::Float32);
    for (shapes, reason) in [
        (vec![vec![3, 4]], "expected 2"),
        (vec![vec![3], vec![]], "graph declares rank 2"),
        (vec![vec![3, 5], vec![]], "static extent 4"),
    ] {
        let message = error(&graph, &node, shapes);
        assert!(message.contains(reason), "{message}");
        assert!(
            message.contains("shape_target") && message.contains("DeclaredProjection"),
            "{message}"
        );
    }
}

#[test]
fn graph_metadata_shapes_reject_conflicting_current_facts() {
    let (graph, node, value) = matrix(DataType::Float32);
    let known: FastMap<_, _> = [(value, vec![2, 4])].into_iter().collect();
    let message = validate_graph_metadata_output_shapes(
        &graph,
        &node,
        node.inputs(),
        vec![vec![3, 4], vec![]],
        &known,
        "shape_target",
    )
    .unwrap_err()
    .to_string();
    assert!(
        message.contains("this execution resolved [2, 4]"),
        "{message}"
    );
    assert_eq!(known[&value], [2, 4]);
}

#[test]
fn graph_metadata_shapes_reject_unaddressable_storage_and_variable_width() {
    let (graph, node, _) = matrix(DataType::Float32);
    for (shape, reason) in [
        (
            vec![usize::MAX, 4],
            if usize::BITS >= 64 {
                "representable tensor dimensions"
            } else {
                "addressable storage"
            },
        ),
        (vec![i64::MAX as usize, 4], "addressable storage"),
        (vec![isize::MAX as usize / 16 + 1, 4], "allocation layout"),
    ] {
        let message = error(&graph, &node, vec![shape, vec![]]);
        assert!(message.contains(reason), "{message}");
    }
    let (graph, node, _) = matrix(DataType::String);
    let message = error(&graph, &node, vec![vec![3, 4], vec![]]);
    assert!(
        message.contains("variable-width or undefined dtype String"),
        "{message}"
    );
}

#[test]
fn graph_metadata_shapes_keep_scalar_and_missing_response_distinct() {
    let (graph, node, _) = fixture(DataType::Float32, vec![]);
    let scalar = validate_graph_metadata_output_shapes(
        &graph,
        &node,
        node.inputs(),
        vec![vec![], vec![]],
        &FastMap::default(),
        "shape_target",
    )
    .unwrap();
    assert_eq!(scalar, [Vec::<usize>::new()]);
    assert!(error(&graph, &node, vec![]).contains("kernel returned 0 output slots"));
}

#[test]
fn graph_metadata_shapes_preserve_local_symbol_equalities() {
    let symbol = Dim::Symbolic(SymbolId(0));
    let (mut graph, mut node, _) = fixture(DataType::Float32, vec![symbol, symbol]);
    let message = error(&graph, &node, vec![vec![2, 3], vec![]]);
    assert!(
        message.contains("symbolic dimension") && message.contains("already resolves to 2"),
        "{message}"
    );
    let input = graph.create_named_value("input", DataType::Float32, vec![symbol, symbol]);
    node.push_input(Some(input));
    let known: FastMap<_, _> = [(input, vec![2, 2])].into_iter().collect();
    let message = validate_graph_metadata_output_shapes(
        &graph,
        &node,
        node.inputs(),
        vec![vec![3, 3], vec![]],
        &known,
        "shape_target",
    )
    .unwrap_err()
    .to_string();
    assert!(message.contains("already resolves to 2"), "{message}");
    let second = graph.create_named_value("second", DataType::Float32, vec![symbol, symbol]);
    node.set_inputs(Vec::new());
    node.push_output(Some(second));
    let message = error(&graph, &node, vec![vec![2, 2], vec![], vec![3, 3]]);
    assert!(message.contains("already resolves to 2"), "{message}");
}
