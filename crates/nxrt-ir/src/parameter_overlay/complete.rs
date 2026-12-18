//! Complete source-parameter semantics, distinct from selective linear overlays.
use super::*;

/// Inspect one immutable original F32 or privately decoded packed matrix without mutating/copying its graph.
/// Every consumer of its Identity/2-D Transpose views must be a proved linear
/// coefficient use. No tensor/output/capture escape is silently left unchanged.
/// This is source admission only; execution still requires provider/owner proof.
pub fn inspect_complete_linear_parameter(
    graph: &Graph,
    initializer_name: &str,
) -> Result<MatrixParameter, ParameterOverlayError> {
    let mut analysis = analyze_parameter_overlays(graph, &[initializer_name.to_owned()])?;
    let parameter = analysis.parameters.pop().ok_or_else(|| {
        refusal(
            initializer_name,
            "source inspection",
            "coefficient analysis produced no parameter",
        )
    })?;
    let stored = &graph.initializers()[&parameter.initializer];
    if !((stored.dtype() == DataType::Float32 && stored.dims().len() == 2)
        || parameter.streaming.is_some())
    {
        return Err(refusal(
            initializer_name,
            "complete source storage",
            "complete-source adapters require an original F32 rank-two coefficient or a proved private F32 DQP29 packed matrix; narrow Cast, embeddings and expert paths need their own complete contract",
        ));
    }
    // Match lexical names directly rather than collapsing them through the
    // parent's name->ValueId map: ambiguous duplicate names cannot hide an
    // escape behind whichever value that map happened to retain.
    let captures = graph
        .subgraphs()
        .values()
        .flat_map(Graph::required_outer_names)
        .collect::<HashSet<_>>();
    let mut pending = vec![parameter.initializer];
    let mut seen = HashSet::new();
    while let Some(value) = pending.pop() {
        if !seen.insert(value) {
            continue;
        }
        if graph.outputs().contains(&value) {
            return Err(refusal(
                initializer_name,
                "graph output",
                "the source coefficient or one of its views escapes as a graph output; an activation-only update cannot implement the complete source parameter",
            ));
        }
        if let Some(name) = graph.value(value).name.as_ref() {
            if captures.contains(name) {
                return Err(refusal(
                    initializer_name,
                    "subgraph capture",
                    "the source coefficient or one of its views is captured by a graph body; supply an explicit complete nested application contract",
                ));
            }
            for function in graph.model_functions.values() {
                if function.body.required_outer_names().contains(name) {
                    return Err(refusal(
                        initializer_name,
                        "function capture",
                        format!(
                            "model-local function {:?} captures source view {name:?}; supply an explicit complete function application contract",
                            function.key()
                        ),
                    ));
                }
            }
        }
        for (consumer, slot) in graph.uses(value) {
            let node = graph.node(consumer);
            // A verified `pkg.gguf::MulMat` call whose ModelFunction body was
            // already proven equivalent to DQP29 -> Transpose -> MatMul is a
            // complete linear coefficient use; reject all other overloads/functions.
            if parameter.streaming.is_some()
                && crate::packed_matmul::verified_packed_mul_mat(graph, node).is_some()
                && parameter
                    .uses
                    .iter()
                    .any(|use_| use_.node == consumer && use_.operand.index() == slot as usize)
            {
                continue;
            }
            if !node.overload.is_empty() {
                return Err(refusal(
                    initializer_name,
                    format!(
                        "{}::{} overload {:?}",
                        node.domain, node.op_type, node.overload
                    ),
                    "an overloaded source consumer has no proved complete primitive coefficient contract; legalize its actual function first",
                ));
            }
            if graph
                .model_functions
                .contains_key(&crate::ModelFunctionKey::from_node(node))
            {
                return Err(refusal(
                    initializer_name,
                    format!("model-local function {}::{}", node.domain, node.op_type),
                    "a source view enters a model-local function rather than a proved primitive coefficient use; legalize and prove the complete function before adapting this parameter",
                ));
            }
            if let Some(output) = analysis.decoded_edges.get(&(value, consumer, slot)) {
                pending.push(*output);
                continue;
            }
            if slot == 0
                && let [Some(output)] = node.outputs.as_slice()
                && analysis
                    .views
                    .get(output)
                    .is_some_and(|view| view.source == parameter.initializer)
            {
                pending.push(*output);
                continue;
            }
            if parameter
                .uses
                .iter()
                .any(|use_| use_.node == consumer && use_.operand.index() == slot as usize)
            {
                continue;
            }
            return Err(refusal(
                initializer_name,
                format!(
                    "{}::{}#{} input{slot}",
                    node.domain, node.op_type, consumer.0
                ),
                "source/view consumer is not one of the proved linear coefficient uses; adapting only a subset would change the meaning of the original parameter",
            ));
        }
    }
    Ok(parameter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TensorData, static_shape};
    fn matrix_graph() -> (Graph, ValueId, ValueId) {
        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import(String::new(), 29);
        let input = graph.create_named_value("activation", DataType::Float32, static_shape([1, 3]));
        graph.add_input(input);
        let weight =
            graph.create_named_value("original.weight", DataType::Float32, static_shape([2, 3]));
        graph.set_initializer(
            weight,
            crate::WeightRef::Inline(
                TensorData::from_raw(
                    DataType::Float32,
                    vec![2, 3],
                    (1..=6).flat_map(|v| (v as f32).to_le_bytes()).collect(),
                )
                .into(),
            ),
        );
        let view =
            graph.create_named_value("weight.transposed", DataType::Float32, static_shape([3, 2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Transpose",
            vec![Some(weight)],
            vec![view],
        ));
        let output =
            graph.create_named_value("projection", DataType::Float32, static_shape([1, 2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(input), Some(view)],
            vec![output],
        ));
        graph.add_output(output);
        (graph, weight, view)
    }
    #[test]
    fn complete_f32_matrix_and_transpose_prove_all_coefficient_uses() {
        let (graph, _, _) = matrix_graph();
        let proof = inspect_complete_linear_parameter(&graph, "original.weight").unwrap();
        assert_eq!(proof.uses().len(), 1);
        assert_eq!(proof.output_dtype(), DataType::Float32);
        assert_eq!(proof.coefficient_axes().unwrap(), MatrixAxes::OutIn);
    }
    #[test]
    fn complete_source_refuses_gather_while_selective_overlay_keeps_its_semantics() {
        let (mut graph, weight, _) = matrix_graph();
        let ids = graph.create_named_value("ids", DataType::Int64, static_shape([1]));
        graph.add_input(ids);
        let selected =
            graph.create_named_value("selected", DataType::Float32, static_shape([1, 3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(weight), Some(ids)],
            vec![selected],
        ));
        graph.add_output(selected);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(error.to_string().contains("Gather"), "{error}");
        assert!(
            plan_parameter_overlays(graph, &["original.weight".into()]).is_ok(),
            "selective projection overlays deliberately leave unrelated source consumers unchanged"
        );
    }
    #[test]
    fn complete_source_refuses_transposed_graph_output_escape() {
        let (mut graph, _, view) = matrix_graph();
        graph.add_output(view);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(error.to_string().contains("graph output"), "{error}");
    }
    #[test]
    fn complete_source_checks_repeated_gemm_coefficient_and_bias_slots() {
        for transposed in [false, true] {
            let mut graph = Graph::new();
            graph.ir_version = Some(10);
            graph.set_opset_import(String::new(), 29);
            let input =
                graph.create_named_value("activation", DataType::Float32, static_shape([2, 2]));
            graph.add_input(input);
            let weight = graph.create_named_value(
                "original.weight",
                DataType::Float32,
                static_shape([2, 2]),
            );
            graph.set_initializer(
                weight,
                crate::WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![2, 2], vec![0; 16]).into(),
                ),
            );
            let coefficient = if transposed {
                let view =
                    graph.create_named_value("transposed", DataType::Float32, static_shape([2, 2]));
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Transpose",
                    vec![Some(weight)],
                    vec![view],
                ));
                view
            } else {
                weight
            };
            let out = graph.create_named_value("result", DataType::Float32, static_shape([2, 2]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Gemm",
                vec![Some(input), Some(coefficient), Some(coefficient)],
                vec![out],
            ));
            graph.add_output(out);
            let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
            assert!(error.to_string().contains("input2"), "{error}");
            assert!(
                plan_parameter_overlays(graph, &["original.weight".into()]).is_ok(),
                "selective ordinary Gemm coefficient updates retain existing C-bias semantics"
            );
        }
    }
    fn capturing_body(name: &str) -> Graph {
        let mut body = Graph::new();
        body.set_opset_import(String::new(), 29);
        let outer = body.create_named_value(name, DataType::Float32, static_shape([3, 2]));
        let out = body.create_named_value("body.result", DataType::Float32, static_shape([3, 2]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(outer)],
            vec![out],
        ));
        body.add_output(out);
        body
    }
    #[test]
    fn complete_source_refuses_implicit_subgraph_view_capture() {
        let (mut graph, _, _) = matrix_graph();
        let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
        graph.add_input(condition);
        let out =
            graph.create_named_value("branch.result", DataType::Float32, static_shape([3, 2]));
        let owner = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(condition)], vec![out]));
        graph.set_subgraph(owner, "then_branch", capturing_body("weight.transposed"));
        graph.set_subgraph(owner, "else_branch", capturing_body("weight.transposed"));
        graph.add_output(out);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(error.to_string().contains("subgraph capture"), "{error}");
        let duplicate =
            graph.create_named_value("weight.transposed", DataType::Float32, static_shape([3, 2]));
        graph.add_input(duplicate);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(
            error.to_string().contains("subgraph capture"),
            "ambiguous names must not launder a capture: {error}"
        );
    }
    #[test]
    fn complete_source_refuses_function_outer_capture_and_primitive_override() {
        let (mut graph, _, _) = matrix_graph();
        let declaration = crate::onnx::FunctionProto {
            name: "capturing".into(),
            domain: "fixture".into(),
            ..Default::default()
        };
        let function = crate::ModelFunction {
            declaration,
            body: capturing_body("weight.transposed"),
        };
        graph.model_functions.insert(function.key(), function);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(error.to_string().contains("function capture"), "{error}");
        graph.model_functions.clear();
        let declaration = crate::onnx::FunctionProto {
            name: "Transpose".into(),
            ..Default::default()
        };
        let function = crate::ModelFunction {
            declaration,
            body: Graph::new(),
        };
        graph.model_functions.insert(function.key(), function);
        let error = inspect_complete_linear_parameter(&graph, "original.weight").unwrap_err();
        assert!(
            error.to_string().contains("model-local function"),
            "{error}"
        );
    }
}
