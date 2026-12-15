//! Independent data-dependent extents are not equality constraints, even when
//! their symbols were allocated by inference rather than named by a model.
use onnx_runtime_ir::{DataType, Dim, Graph, Node, NodeId, SymbolId, ValueId};
use onnx_runtime_shape_inference::{InferenceRegistry, MergePolicy};

fn cardinality_graph(unknown_input_rank: bool) -> (Graph, [NodeId; 2], [ValueId; 2], ValueId) {
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let mut producers = Vec::new();
    let mut counts = Vec::new();
    for (name, symbol) in [
        ("left", SymbolId(0x8000_0007)),
        ("right", SymbolId(0x8000_0009)),
    ] {
        let input =
            graph.create_named_value(format!("{name}_data"), DataType::Bool, vec![Dim::Static(8)]);
        graph.add_input(input);
        if unknown_input_rank {
            graph.mark_value_shape_unknown(input);
        }
        // Intermediate value_info may describe a known-rank index tensor even
        // when its source has unknown rank. Its cardinality remains unknown.
        let count = graph.create_named_value(
            name,
            DataType::Int64,
            vec![Dim::Static(1), Dim::Symbolic(symbol)],
        );
        producers.push(graph.insert_node(Node::new(
            NodeId(0),
            "NonZero",
            vec![Some(input)],
            vec![count],
        )));
        graph.add_output(count);
        counts.push(count);
    }
    let output = graph.create_named_value("sum", DataType::Int64, vec![]);
    graph.mark_value_type_unknown(output);
    graph.mark_value_shape_unknown(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(counts[0]), Some(counts[1])],
        vec![output],
    ));
    graph.add_output(output);
    (
        graph,
        producers.try_into().unwrap(),
        counts.try_into().unwrap(),
        output,
    )
}

fn infer(graph: &mut Graph) -> Result<(), onnx_runtime_shape_inference::ShapeInferError> {
    let imports = graph.opset_imports.clone();
    InferenceRegistry::default_registry().infer_graph(graph, &imports, MergePolicy::Strict)?;
    Ok(())
}

#[test]
fn anonymous_cardinality_broadcast_keeps_independent_extents_across_growth_and_reset() {
    for unknown_input_rank in [false, true] {
        let (mut graph, producers, inputs, output) = cardinality_graph(unknown_input_rank);
        infer(&mut graph).unwrap();
        let symbol = |value| match graph.value(value).shape()[1] {
            Dim::Symbolic(symbol) => symbol,
            other => panic!("expected unknown cardinality, got {other:?}"),
        };
        let left = symbol(inputs[0]);
        let right = symbol(inputs[1]);
        let result = symbol(output);
        assert_ne!(left, right);
        assert_ne!(
            result, left,
            "unit broadcasting must not assert output == left"
        );
        assert_ne!(
            result, right,
            "unit broadcasting must not assert output == right"
        );
        assert!(graph.symbol_unifications.is_empty());
        assert!(graph.symbol_derivations.contains(&(result, left)));
        assert!(graph.symbol_derivations.contains(&(result, right)));

        // Model a partition boundary after the data-dependent producers have
        // executed. Reuse its inferred graph through growth, zero-cardinality
        // cases, an invalid request, and reset; do not weaken symbol binding.
        graph.remove_nodes(&producers);
        graph.set_inputs(inputs.to_vec());
        for (a, b) in [
            (1, 1),
            (1, 2),
            (1, 3),
            (2, 1),
            (0, 1),
            (1, 0),
            (2, 3),
            (1, 1),
        ] {
            let mut concrete = graph.clone();
            for (input, count) in inputs.into_iter().zip([a, b]) {
                concrete
                    .value_mut(input)
                    .set_tensor_facts(DataType::Int64, vec![Dim::Static(1), Dim::Static(count)]);
            }
            let reference = onnx_runtime_ir::broadcast_shapes(&[1, a], &[1, b]);
            match reference {
                Ok(expected) => {
                    infer(&mut concrete).unwrap();
                    assert_eq!(
                        concrete.value(output).shape(),
                        expected.into_iter().map(Dim::Static).collect::<Vec<_>>(),
                        "unknown_input_rank={unknown_input_rank}: {a} versus {b}"
                    );
                }
                Err(_) => assert!(
                    infer(&mut concrete).is_err(),
                    "incompatible cardinalities must remain errors"
                ),
            }
        }
    }
}

#[test]
fn concat_nonconcat_axes_retain_actual_symbol_equalities_and_reject_unit_mismatch() {
    for (left, right) in [
        (SymbolId(3), SymbolId(0x8000_0007)),
        (SymbolId(0x8000_0007), SymbolId(0x8000_0009)),
    ] {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let a = graph.create_named_value(
            "a",
            DataType::Float32,
            vec![Dim::Symbolic(left), Dim::Static(3)],
        );
        let b = graph.create_named_value(
            "b",
            DataType::Float32,
            vec![Dim::Symbolic(right), Dim::Static(5)],
        );
        graph.set_inputs(vec![a, b]);
        let output = graph.create_named_value("concat", DataType::Float32, vec![]);
        graph.mark_value_type_unknown(output);
        graph.mark_value_shape_unknown(output);
        let mut concat = Node::new(NodeId(0), "Concat", vec![Some(a), Some(b)], vec![output]);
        concat
            .attributes
            .insert("axis".into(), onnx_runtime_ir::Attribute::Int(1));
        graph.insert_node(concat);
        graph.add_output(output);
        infer(&mut graph).unwrap();
        assert!(
            graph
                .symbol_unifications
                .iter()
                .any(|&(a, b)| a == left && b == right || a == right && b == left)
        );
        for (left_extent, right_extent) in [(1, 1), (2, 2), (1, 2), (1, 1)] {
            let mut concrete = graph.clone();
            concrete.value_mut(a).set_tensor_facts(
                DataType::Float32,
                vec![Dim::Static(left_extent), Dim::Static(3)],
            );
            concrete.value_mut(b).set_tensor_facts(
                DataType::Float32,
                vec![Dim::Static(right_extent), Dim::Static(5)],
            );
            if left_extent == right_extent {
                infer(&mut concrete).unwrap();
                assert_eq!(
                    concrete.value(output).shape(),
                    vec![Dim::Static(left_extent), Dim::Static(8)]
                );
            } else {
                assert!(
                    infer(&mut concrete).is_err(),
                    "Concat non-concat axes require equality, not broadcasting"
                );
            }
        }
    }
}

#[test]
fn broadcast_retains_true_shared_symbols_and_static_unit_rules() {
    use onnx_runtime_shape_inference::{DimExpr, NodeIo, SymbolInterner, TypeInfo};
    let symbol = SymbolId(0x8000_0007);
    let symbolic = DimExpr::symbol(symbol);
    let constant = DimExpr::constant;
    let node = Node::new(
        NodeId(0),
        "Add",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    let imports = std::collections::HashMap::from([(String::new(), 17)]);
    for (right, expected) in [
        (symbolic.clone(), symbolic.clone()),
        (constant(1), symbolic.clone()),
        (constant(8), constant(8)),
    ] {
        let inputs = [symbolic.clone(), right]
            .into_iter()
            .map(|dim| NodeIo {
                type_info: Some(TypeInfo::new(DataType::Float32, vec![dim])),
                ..Default::default()
            })
            .collect();
        let mut interner = SymbolInterner::new(symbol.0 + 1);
        let output = InferenceRegistry::default_registry()
            .infer_node(&node, &imports, inputs, MergePolicy::Strict, &mut interner)
            .unwrap();
        assert_eq!(output[0].type_info.as_ref().unwrap().shape, vec![expected]);
        assert!(
            interner.fresh_symbols().is_empty(),
            "proved identities need no fresh extent"
        );
    }
}

#[test]
fn known_scalar_output_remains_a_strict_declaration() {
    let (mut graph, _, _, output) = cardinality_graph(false);
    // Unknown rank must not be mistaken for scalar, but an actual known
    // scalar declaration must still reject this rank-two Add result.
    graph
        .value_mut(output)
        .set_tensor_facts(DataType::Int64, vec![]);
    assert!(
        matches!(infer(&mut graph), Err(onnx_runtime_shape_inference::ShapeInferError::RankConflict {
        value, inferred: 2, declared: 0,
    }) if value == output)
    );
}
