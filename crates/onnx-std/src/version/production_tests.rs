use super::*;
use nxrt_ir::{DataType, ModelFunction, TensorData, ValueId, WeightRef, static_shape};

fn graph(opset: u32) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import("", u64::from(opset));
    graph
}

fn input(graph: &mut Graph, name: &str, dtype: DataType, dims: &[usize]) -> ValueId {
    let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
    graph.add_input(value);
    value
}

fn output(graph: &mut Graph, name: &str, dtype: DataType, dims: &[usize]) -> ValueId {
    let value = graph.create_named_value(name, dtype, static_shape(dims.iter().copied()));
    graph.add_output(value);
    value
}

fn node(
    graph: &mut Graph,
    name: &str,
    op: &str,
    inputs: &[Option<ValueId>],
    outputs: &[ValueId],
) -> NodeId {
    let mut node = Node::new(NodeId(0), op, inputs.to_vec(), outputs.to_vec());
    node.name = name.into();
    graph.insert_node(node)
}

fn attr(graph: &mut Graph, id: NodeId, name: &str, value: Attribute) {
    graph
        .node_mut(id)
        .attributes_mut()
        .insert(name.into(), value);
}

fn find<'a>(graph: &'a Graph, op: &str) -> &'a Node {
    graph
        .nodes()
        .values()
        .find(|node| node.op_type == op)
        .unwrap()
}

fn constant(graph: &Graph, value: ValueId) -> &TensorData {
    let producer = graph.value(value).producer().unwrap();
    let node = graph.node(producer);
    assert_eq!(node.op_type, "Constant");
    let Attribute::Tensor(tensor) = &node.attributes["value"] else {
        panic!("Constant value")
    };
    tensor
}

#[test]
fn standard_revision_history_and_explicit_target_bounds() {
    assert_eq!(TARGET_OPSET, 29);
    assert!(revisions::standard_revisions("MatMul").is_some());
    assert!(revisions::standard_revisions("FutureOp").is_none());
    let mut model = Model::new(graph(11));
    assert!(matches!(
        VersionConverter::new().convert(&mut model, 0),
        Err(ConvertError::InvalidTargetOpset {
            target: 0,
            maximum: 29
        })
    ));
    assert!(matches!(
        VersionConverter::new().convert(&mut model, 30),
        Err(ConvertError::InvalidTargetOpset {
            target: 30,
            maximum: 29
        })
    ));
}

#[test]
fn softmax_unknown_rank_positive_axis_and_explicit_last_axis() {
    for axis in [1, -1] {
        let mut graph = graph(11);
        let x = input(&mut graph, "x", DataType::Float32, &[2, 3, 4]);
        graph.mark_value_shape_unknown(x);
        let y = output(&mut graph, "y", DataType::Float32, &[2, 3, 4]);
        let id = node(&mut graph, "softmax", "Softmax", &[Some(x)], &[y]);
        attr(&mut graph, id, "axis", Attribute::Int(axis));
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        assert_eq!(graph.opset_import(""), Some(29));
        assert_eq!(
            find(&graph, "Softmax").attr("axis").unwrap().as_int(),
            Some(-1)
        );
        assert_eq!(
            graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "Flatten")
                .count(),
            usize::from(axis == 1)
        );
        assert!(graph.nodes().values().all(|node| node.version.is_none()));
    }
}

#[test]
fn reductions_move_axes_to_typed_constants_at_both_boundaries() {
    for (op, source) in [
        ("ReduceSum", 12),
        ("ReduceMean", 17),
        ("Squeeze", 12),
        ("Unsqueeze", 12),
    ] {
        let mut graph = graph(source);
        let dims = if op == "Squeeze" {
            &[2, 1][..]
        } else {
            &[2, 3][..]
        };
        let x = input(&mut graph, "x", DataType::Float32, dims);
        let y = output(&mut graph, "y", DataType::Float32, &[2]);
        let id = node(&mut graph, op, op, &[Some(x)], &[y]);
        attr(&mut graph, id, "axes", Attribute::Ints(vec![1]));
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        let converted = find(&graph, op);
        assert!(!converted.attributes.contains_key("axes"));
        let tensor = constant(&graph, converted.inputs()[1].unwrap());
        assert_eq!(tensor.dtype, DataType::Int64);
        assert_eq!(tensor.dims, vec![1]);
        assert_eq!(tensor.data.as_slice(), &1i64.to_le_bytes());
    }
}

#[test]
fn split_legacy_attribute_and_implicit_output_count() {
    for (source, explicit) in [(12, true), (17, false)] {
        let mut graph = graph(source);
        let x = input(&mut graph, "x", DataType::Float32, &[2, 4]);
        let a = output(&mut graph, "a", DataType::Float32, &[2, 2]);
        let b = output(&mut graph, "b", DataType::Float32, &[2, 2]);
        let id = node(&mut graph, "split", "Split", &[Some(x)], &[a, b]);
        attr(&mut graph, id, "axis", Attribute::Int(1));
        if explicit {
            attr(&mut graph, id, "split", Attribute::Ints(vec![2, 2]));
        }
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        let converted = find(&graph, "Split");
        if explicit {
            assert!(!converted.attributes.contains_key("split"));
            assert_eq!(
                constant(&graph, converted.inputs()[1].unwrap()).dims,
                vec![2]
            );
        } else {
            assert_eq!(converted.attr("num_outputs").unwrap().as_int(), Some(2));
        }
    }
}

#[test]
fn clip_materializes_typed_scalar_and_optional_holes() {
    let mut graph = graph(10);
    let x = input(&mut graph, "x", DataType::Float16, &[2]);
    let y = output(&mut graph, "y", DataType::Float16, &[2]);
    let id = node(&mut graph, "clip", "Clip", &[Some(x)], &[y]);
    attr(&mut graph, id, "max", Attribute::Float(2.0));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = find(&graph, "Clip");
    assert_eq!(converted.inputs().len(), 3);
    assert_eq!(
        constant(&graph, converted.inputs()[1].unwrap())
            .data
            .as_slice(),
        &half::f16::NEG_INFINITY.to_le_bytes()
    );
    let tensor = constant(&graph, converted.inputs()[2].unwrap());
    assert_eq!(tensor.dtype, DataType::Float16);
    assert_eq!(
        tensor.data.as_slice(),
        &half::f16::from_f32(2.0).to_le_bytes()
    );
}

#[test]
fn dropout_ratio_becomes_a_float_scalar_input() {
    let mut graph = graph(11);
    let x = input(&mut graph, "x", DataType::Float16, &[2]);
    let y = output(&mut graph, "y", DataType::Float16, &[2]);
    let id = node(&mut graph, "drop", "Dropout", &[Some(x)], &[y]);
    attr(&mut graph, id, "ratio", Attribute::Float(0.25));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = find(&graph, "Dropout");
    assert!(!converted.attributes.contains_key("ratio"));
    let ratio = constant(&graph, converted.inputs()[1].unwrap());
    assert_eq!(ratio.dtype, DataType::Float32);
    assert!(ratio.dims.is_empty());
    assert_eq!(ratio.data.as_slice(), &0.25f32.to_le_bytes());
}

#[test]
fn slice_topk_and_pad_convert_legacy_attributes() {
    for op in ["Slice", "TopK", "Pad"] {
        let mut graph = graph(if op == "TopK" { 9 } else { 10 });
        let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
        let y = output(&mut graph, "y", DataType::Float32, &[2, 3]);
        let id = node(&mut graph, op, op, &[Some(x)], &[y]);
        match op {
            "Slice" => {
                graph.set_opset_import("", 9);
                attr(&mut graph, id, "starts", Attribute::Ints(vec![0]));
                attr(&mut graph, id, "ends", Attribute::Ints(vec![1]));
            }
            "TopK" => attr(&mut graph, id, "k", Attribute::Int(1)),
            "Pad" => attr(&mut graph, id, "pads", Attribute::Ints(vec![1, 1, 1, 1])),
            _ => unreachable!(),
        }
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{op}: {}", report.diagnostics());
        let converted = find(&graph, op);
        assert!(converted.inputs().get(1).is_some_and(Option::is_some));
        assert!(converted.attributes.is_empty() || op == "TopK");
    }
}

#[test]
fn reshape4_materializes_initializer_and_legacy_ir_input() {
    let mut graph = graph(4);
    graph.ir_version = Some(3);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
    let y = output(&mut graph, "y", DataType::Float32, &[3, 2]);
    let id = node(&mut graph, "reshape", "Reshape", &[Some(x)], &[y]);
    attr(&mut graph, id, "shape", Attribute::Ints(vec![3, 2]));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = find(&graph, "Reshape");
    assert!(!converted.attributes.contains_key("shape"));
    assert_eq!(converted.attr("allowzero").unwrap().as_int(), Some(0));
    let shape = converted.inputs()[1].unwrap();
    assert!(graph.inputs().contains(&shape));
    assert!(matches!(
        graph.initializer(shape),
        Some(WeightRef::Inline(_))
    ));
}

#[test]
fn hamming_window_pins_legacy_defaults_at_29() {
    let mut graph = graph(17);
    let x = input(&mut graph, "x", DataType::Int64, &[]);
    let y = output(&mut graph, "y", DataType::Float32, &[3]);
    node(&mut graph, "window", "HammingWindow", &[Some(x)], &[y]);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = find(&graph, "HammingWindow");
    assert_eq!(
        converted.attr("alpha").unwrap().as_float(),
        Some((25.0f64 / 46.0) as f32)
    );
    assert_eq!(
        converted.attr("beta").unwrap().as_float(),
        Some((21.0f64 / 46.0) as f32)
    );
}

#[test]
fn grid_sample_renames_only_legacy_mode_spellings() {
    for (old, new) in [
        ("bilinear", "linear"),
        ("bicubic", "cubic"),
        ("nearest", "nearest"),
    ] {
        let mut graph = graph(19);
        let x = input(&mut graph, "x", DataType::Float32, &[1, 1, 2, 2]);
        let grid = input(&mut graph, "grid", DataType::Float32, &[1, 2, 2, 2]);
        let y = output(&mut graph, "y", DataType::Float32, &[1, 1, 2, 2]);
        let id = node(
            &mut graph,
            "grid",
            "GridSample",
            &[Some(x), Some(grid)],
            &[y],
        );
        attr(
            &mut graph,
            id,
            "mode",
            Attribute::String(old.as_bytes().to_vec()),
        );
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        assert_eq!(
            find(&graph, "GridSample").attr("mode").unwrap().as_str(),
            Some(new)
        );
    }
}

#[test]
fn group_norm_expands_group_parameters_and_preserves_stash_dtype() {
    let mut graph = graph(20);
    let x = input(&mut graph, "x", DataType::Float16, &[2, 4, 3]);
    let scale = input(&mut graph, "scale", DataType::Float16, &[2]);
    let bias = input(&mut graph, "bias", DataType::Float16, &[2]);
    let y = output(&mut graph, "y", DataType::Float16, &[2, 4, 3]);
    let id = node(
        &mut graph,
        "group",
        "GroupNormalization",
        &[Some(x), Some(scale), Some(bias)],
        &[y],
    );
    attr(&mut graph, id, "num_groups", Attribute::Int(2));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = find(&graph, "GroupNormalization");
    assert_eq!(
        converted.attr("stash_type").unwrap().as_int(),
        Some(DataType::Float16 as i64)
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Expand")
            .count(),
        2
    );
}

#[test]
fn quantize_revision_rejects_known_dtype_mismatch_transactionally() {
    let mut graph = graph(18);
    let x = input(&mut graph, "x", DataType::Float16, &[2]);
    let scale = input(&mut graph, "scale", DataType::Float32, &[]);
    let y = output(&mut graph, "y", DataType::Uint8, &[2]);
    node(
        &mut graph,
        "quant",
        "QuantizeLinear",
        &[Some(x), Some(scale)],
        &[y],
    );
    let before = graph.opset_import("");
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert_eq!(graph.opset_import(""), before);
    assert!(report.diagnostics().contains("x and y_scale"));
}

#[test]
fn legacy_mvn_expands_instead_of_selecting_v29_centered_variance() {
    let mut graph = graph(28);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3, 4]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3, 4]);
    node(
        &mut graph,
        "mvn",
        "MeanVarianceNormalization",
        &[Some(x)],
        &[y],
    );
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert!(
        graph
            .nodes()
            .values()
            .all(|node| node.op_type != "MeanVarianceNormalization")
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "ReduceMean")
            .count(),
        2
    );
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Pow")
            .count(),
        2
    );
    assert_eq!(find(&graph, "Div").name, "mvn");
    assert_eq!(graph.value(y).producer(), Some(find(&graph, "Div").id()));
}

#[test]
fn linear_attention_rejects_zero_head_width_at_29() {
    let mut graph = graph(28);
    let q = input(&mut graph, "q", DataType::Float32, &[1, 2, 0]);
    let k = input(&mut graph, "k", DataType::Float32, &[1, 2, 4]);
    let v = input(&mut graph, "v", DataType::Float32, &[1, 2, 4]);
    let y = output(&mut graph, "y", DataType::Float32, &[1, 2, 4]);
    let state = output(&mut graph, "state", DataType::Float32, &[1, 2, 0, 2]);
    let id = node(
        &mut graph,
        "attention",
        "LinearAttention",
        &[Some(q), Some(k), Some(v)],
        &[y, state],
    );
    attr(&mut graph, id, "q_num_heads", Attribute::Int(2));
    attr(&mut graph, id, "kv_num_heads", Attribute::Int(2));
    attr(
        &mut graph,
        id,
        "update_rule",
        Attribute::String(b"linear".to_vec()),
    );
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert_eq!(graph.opset_import(""), Some(28));
    assert!(report.diagnostics().contains("zero head width"));
}

#[test]
fn explicit_node_versions_convert_without_downgrading_other_nodes() {
    let mut graph = graph(29);
    let x = input(&mut graph, "x", DataType::Float32, &[1, 2, 3]);
    let y = output(&mut graph, "y", DataType::Float32, &[1, 2, 3]);
    let id = node(&mut graph, "softmax", "Softmax", &[Some(x)], &[y]);
    graph.node_mut(id).set_version(Some(11));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert_eq!(graph.opset_import(""), Some(29));
    assert!(graph.nodes().values().all(|node| node.version.is_none()));
    assert_eq!(
        graph
            .nodes()
            .values()
            .filter(|node| node.op_type == "Flatten")
            .count(),
        1
    );
}

#[test]
fn custom_domain_is_preserved_and_unknown_standard_is_actionable() {
    let mut graph = graph(11);
    graph.set_opset_import("vendor.test", 1);
    let x = input(&mut graph, "x", DataType::Float32, &[2]);
    let y = output(&mut graph, "y", DataType::Float32, &[2]);
    let id = node(&mut graph, "custom", "VendorOp", &[Some(x)], &[y]);
    graph.node_mut(id).set_domain("vendor.test");
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert_eq!(graph.opset_import("vendor.test"), Some(1));
    assert_eq!(find(&graph, "VendorOp").domain(), "vendor.test");
    let mut graph = Graph::new();
    graph.set_opset_import("", 11);
    let x = input(&mut graph, "x", DataType::Float32, &[2]);
    let y = output(&mut graph, "y", DataType::Float32, &[2]);
    node(&mut graph, "unknown", "FutureOp", &[Some(x)], &[y]);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert_eq!(report.ops_incompatible[0].scope, "model");
    assert!(report.diagnostics().contains("FutureOp"));
}

#[test]
fn model_functions_have_independent_imports_and_diagnostics() {
    let mut graph = graph(13);
    let mut body = Graph::new();
    body.set_opset_import("", 13);
    let x = input(&mut body, "x", DataType::Float32, &[2, 3]);
    let y = output(&mut body, "y", DataType::Float32, &[2, 3]);
    node(&mut body, "relu", "Relu", &[Some(x)], &[y]);
    let declaration = nxrt_ir::onnx::FunctionProto {
        domain: "vendor.test".into(),
        name: "F".into(),
        input: vec!["x".into()],
        output: vec!["y".into()],
        opset_import: vec![nxrt_ir::onnx::OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        ..Default::default()
    };
    let function = ModelFunction { declaration, body };
    let key = function.key();
    graph.model_functions.insert(key.clone(), function);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert_eq!(graph.model_functions[&key].body.opset_import(""), Some(29));
    assert_eq!(
        graph.model_functions[&key].declaration.opset_import[0].version,
        29
    );
    assert!(report.scopes_upgraded >= 1);
}

fn model_with_function_graph_default(
    model_opset: u32,
    function_opset: u32,
    kind: AttributeType,
) -> nxrt_ir::onnx::ModelProto {
    use nxrt_ir::onnx::{AttributeProto, FunctionProto, NodeProto, OperatorSetIdProto};

    let mut root = graph(model_opset);
    root.set_opset_import("vendor.test", 1);
    let cond = input(&mut root, "cond", DataType::Bool, &[]);
    let x = input(&mut root, "x", DataType::Float32, &[1, 2, 2]);
    let y = output(&mut root, "y", DataType::Float32, &[1, 2, 2]);
    node(&mut root, "root_softmax", "Softmax", &[Some(x)], &[y]);
    let chosen = output(&mut root, "chosen", DataType::Float32, &[1, 2, 2]);
    let call = node(
        &mut root,
        "choose",
        "Choice",
        &[Some(cond), Some(x)],
        &[chosen],
    );
    root.node_mut(call).set_domain("vendor.test");

    let mut branch = graph(function_opset);
    let x = input(&mut branch, "x", DataType::Float32, &[1, 2, 2]);
    let y = output(&mut branch, "branch_out", DataType::Float32, &[1, 2, 2]);
    node(&mut branch, "", "Softmax", &[Some(x)], &[y]);
    let mut then_branch = Model::new(branch).to_proto().unwrap().graph.unwrap();
    then_branch.input.clear(); // If branches capture x from their enclosing function.
    let mut else_branch = then_branch.clone();
    else_branch.node[0].op_type = "Identity".into();

    let mut default = AttributeProto {
        name: "fallback_body".into(),
        r#type: kind as i32,
        ..Default::default()
    };
    let mut then_attr = AttributeProto {
        name: "then_branch".into(),
        r#type: AttributeType::Graph as i32,
        ..Default::default()
    };
    if kind == AttributeType::Graph {
        default.g = Some(then_branch);
        then_attr.ref_attr_name = default.name.clone();
    } else {
        default.graphs.push(then_branch.clone());
        then_attr.g = Some(then_branch);
    }

    let mut proto = Model::new(root).to_proto().unwrap();
    proto.functions.push(FunctionProto {
        domain: "vendor.test".into(),
        name: "Choice".into(),
        input: vec!["cond".into(), "x".into()],
        output: vec!["choice_out".into()],
        opset_import: vec![OperatorSetIdProto {
            version: i64::from(function_opset),
            ..Default::default()
        }],
        attribute_proto: vec![default],
        node: vec![NodeProto {
            op_type: "If".into(),
            input: vec!["cond".into()],
            output: vec!["choice_out".into()],
            attribute: vec![
                then_attr,
                AttributeProto {
                    name: "else_branch".into(),
                    r#type: AttributeType::Graph as i32,
                    g: Some(else_branch),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }],
        ..Default::default()
    });
    proto
}

#[test]
fn graph_function_defaults_decline_import_changes_transactionally() {
    let converter = VersionConverter::new();
    for kind in [AttributeType::Graph, AttributeType::Graphs] {
        let source = model_with_function_graph_default(11, 11, kind);
        let mut model = Model::from_proto(source.clone()).unwrap();

        for error in [
            converter.convert(&mut model, 29).unwrap_err(),
            converter.convert_copy(&model, 29).map(drop).unwrap_err(),
            converter
                .convert_graph_candidate(&model.graph, 29)
                .unwrap_err(),
        ] {
            assert!(matches!(error, ConvertError::Rejected { .. }));
            let diagnostic = error.to_string();
            assert!(
                diagnostic.contains("model/function vendor.test::Choice"),
                "{diagnostic}"
            );
            assert!(diagnostic.contains("\"fallback_body\""), "{diagnostic}");
            assert!(
                diagnostic.contains("standard opset 11 to 29"),
                "{diagnostic}"
            );
        }
        assert_eq!(model.to_proto().unwrap(), source);
        assert_eq!(model.graph.opset_import(""), Some(11));
        assert!(find(&model.graph, "Softmax").attr("axis").is_none());
        assert!(converter.convert(&mut model, 11).unwrap().is_success());
        let (candidate, report) = converter.convert_graph_candidate(&model.graph, 11).unwrap();
        assert!(candidate.is_none() && report.is_success());
        assert_eq!(model.to_proto().unwrap(), source);
    }
}

#[test]
fn upgrading_the_model_keeps_defaults_when_the_function_import_is_already_at_target() {
    let source = model_with_function_graph_default(11, 29, AttributeType::Graph);
    let mut model = Model::from_proto(source.clone()).unwrap();
    let report = VersionConverter::new().convert(&mut model, 29).unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = model.to_proto().unwrap();
    assert_eq!(model.graph.opset_import(""), Some(29));
    assert_eq!(
        converted.functions[0].attribute_proto,
        source.functions[0].attribute_proto
    );
}

#[test]
fn protobuf_conversion_preserves_model_and_graph_metadata() {
    let mut graph = graph(12);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3]);
    node(&mut graph, "softmax", "Softmax", &[Some(x)], &[y]);
    let mut proto = Model::new(graph).to_proto().unwrap();
    proto.opset_import[0].domain = "ai.onnx".into();
    proto
        .training_info
        .push(nxrt_ir::onnx::TrainingInfoProto::default());
    proto
        .configuration
        .push(nxrt_ir::onnx::DeviceConfigurationProto::default());
    let raw = proto.graph.as_mut().unwrap();
    raw.doc_string = "graph docs".into();
    raw.metadata_props
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "graph".into(),
            value: "kept".into(),
        });
    raw.node[0]
        .metadata_props
        .push(nxrt_ir::onnx::StringStringEntryProto {
            key: "node".into(),
            value: "kept".into(),
        });
    raw.input[0].doc_string = "input docs".into();
    let mut model = Model::from_proto(proto).unwrap();
    let report = VersionConverter::new().convert(&mut model, 29).unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = model.to_proto().unwrap();
    assert_eq!(converted.opset_import[0].domain, "ai.onnx");
    assert_eq!(converted.opset_import[0].version, 29);
    assert_eq!(converted.training_info.len(), 1);
    assert_eq!(converted.configuration.len(), 1);
    let raw = converted.graph.unwrap();
    assert_eq!(raw.doc_string, "graph docs");
    assert_eq!(raw.metadata_props[0].key, "graph");
    assert_eq!(raw.node[0].metadata_props[0].key, "node");
    assert_eq!(raw.input[0].doc_string, "input docs");
    assert_eq!(
        raw.node[0]
            .attribute
            .iter()
            .find(|a| a.name == "axis")
            .unwrap()
            .i,
        Some(-1)
    );
}

#[test]
fn same_target_is_a_noop_and_rejections_leave_model_unchanged() {
    let mut graph = graph(29);
    let x = input(&mut graph, "x", DataType::Float32, &[2]);
    let y = output(&mut graph, "y", DataType::Float32, &[2]);
    node(&mut graph, "relu", "Relu", &[Some(x)], &[y]);
    let mut model = Model::new(graph);
    let report = VersionConverter::new().convert(&mut model, 29).unwrap();
    assert_eq!(report.ops_unchanged, 0);
    assert!(report.is_success());
    model.graph.set_opset_import("", 11);
    let x = model.graph.inputs()[0];
    let y = model.graph.outputs()[0];
    let id = model.graph.nodes().keys().next().unwrap();
    model.graph.node_mut(id).set_op_type("FutureOp");
    let before = model.graph.node(id).clone();
    let report = VersionConverter::new().convert(&mut model, 29).unwrap();
    assert!(!report.is_success());
    assert_eq!(model.graph.opset_import(""), Some(11));
    assert_eq!(model.graph.node(id).op_type, before.op_type);
    assert_eq!(model.graph.node(id).inputs(), &[Some(x)]);
    assert_eq!(model.graph.node(id).outputs(), &[Some(y)]);
}

#[test]
fn legacy_tile_builds_repeats_and_rejects_dynamic_axis() {
    for axis in [Some(1i64), None] {
        let mut graph = graph(5);
        let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
        let tiles = input(&mut graph, "tiles", DataType::Int64, &[]);
        let axis_value = if let Some(axis) = axis {
            let value = graph.create_named_value("axis", DataType::Int64, static_shape([]));
            graph.set_initializer(
                value,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Int64, vec![], axis.to_le_bytes().to_vec())
                        .into(),
                ),
            );
            value
        } else {
            input(&mut graph, "axis", DataType::Int64, &[])
        };
        let y = output(&mut graph, "y", DataType::Float32, &[2, 6]);
        node(
            &mut graph,
            "tile",
            "Tile",
            &[Some(x), Some(tiles), Some(axis_value)],
            &[y],
        );
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        if axis.is_some() {
            assert!(report.is_success(), "{}", report.diagnostics());
            let converted = find(&graph, "Tile");
            assert_eq!(converted.inputs().len(), 2);
            let concat = graph
                .value(converted.inputs()[1].unwrap())
                .producer()
                .unwrap();
            assert_eq!(graph.node(concat).op_type, "Concat");
        } else {
            assert!(!report.is_success());
            assert!(report.diagnostics().contains("static Int64 axis"));
        }
    }
}

#[test]
fn legacy_logical_broadcast_and_recurrent_output_sequence_convert() {
    let mut graph = graph(6);
    let a = input(&mut graph, "a", DataType::Bool, &[2, 3]);
    let b = input(&mut graph, "b", DataType::Bool, &[3]);
    let y = output(&mut graph, "y", DataType::Bool, &[2, 3]);
    let id = node(&mut graph, "and", "And", &[Some(a), Some(b)], &[y]);
    attr(&mut graph, id, "broadcast", Attribute::Int(1));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert!(!find(&graph, "And").attributes.contains_key("broadcast"));
    let mut graph = Graph::new();
    graph.set_opset_import("", 6);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3, 4]);
    let w = input(&mut graph, "w", DataType::Float32, &[1, 4, 4]);
    let r = input(&mut graph, "r", DataType::Float32, &[1, 4, 4]);
    let y = output(&mut graph, "y", DataType::Float32, &[1, 3, 4]);
    let id = node(&mut graph, "rnn", "RNN", &[Some(x), Some(w), Some(r)], &[y]);
    attr(&mut graph, id, "output_sequence", Attribute::Int(0));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert!(report.diagnostics().contains("output_sequence=0"));
}

#[test]
fn converted_protobuf_keeps_external_initializer_descriptors() {
    use prost::Message;
    let dir = std::env::temp_dir().join(format!("onnx_std_converter_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model_path = dir.join("model.onnx");
    let converted_path = dir.join("converted.onnx");
    let weights_path = dir.join("weights.bin");
    let mut graph = graph(11);
    let x = input(&mut graph, "x", DataType::Float32, &[2]);
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2]));
    graph.set_initializer(
        w,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]).into()),
    );
    let y = output(&mut graph, "y", DataType::Float32, &[2]);
    node(&mut graph, "add", "Add", &[Some(x), Some(w)], &[y]);
    let mut proto = Model::new(graph).to_proto().unwrap();
    let weight = &mut proto.graph.as_mut().unwrap().initializer[0];
    weight.data_location = nxrt_ir::onnx::tensor_proto::DataLocation::External as i32;
    weight.raw_data.clear();
    weight.external_data = vec![
        nxrt_ir::onnx::StringStringEntryProto {
            key: "location".into(),
            value: "weights.bin".into(),
        },
        nxrt_ir::onnx::StringStringEntryProto {
            key: "offset".into(),
            value: "0".into(),
        },
        nxrt_ir::onnx::StringStringEntryProto {
            key: "length".into(),
            value: "8".into(),
        },
    ];
    std::fs::write(&model_path, proto.encode_to_vec()).unwrap();
    std::fs::write(
        &weights_path,
        [1.0f32.to_le_bytes(), 2.0f32.to_le_bytes()].concat(),
    )
    .unwrap();
    let mut model = crate::load_model(&model_path).unwrap();
    let copy = VersionConverter::new().convert_copy(&model, 29).unwrap();
    assert_eq!(model.graph.opset_import(""), Some(11));
    assert_eq!(copy.graph.opset_import(""), Some(29));
    let copied_weight = copy
        .graph
        .values()
        .iter()
        .find(|(_, value)| value.name.as_deref() == Some("w"))
        .unwrap()
        .0;
    assert!(matches!(
        copy.graph.initializer(copied_weight),
        Some(WeightRef::External { .. })
    ));
    assert_eq!(
        copy.to_proto().unwrap().graph.unwrap().initializer[0]
            .external_data
            .len(),
        3
    );
    let report = VersionConverter::new().convert(&mut model, 29).unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    crate::save_model(&model, &converted_path).unwrap();
    let converted = crate::load_model(&converted_path)
        .unwrap()
        .to_proto()
        .unwrap();
    let tensor = &converted.graph.unwrap().initializer[0];
    assert_eq!(
        tensor.data_location,
        nxrt_ir::onnx::tensor_proto::DataLocation::External as i32
    );
    assert_eq!(tensor.external_data.len(), 3);
    assert!(tensor.raw_data.is_empty());
    std::fs::remove_file(model_path).unwrap();
    std::fs::remove_file(converted_path).unwrap();
    std::fs::remove_file(weights_path).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn graph_candidates_share_ownership_only_when_conversion_is_needed() {
    let mut source = graph(11);
    let x = input(&mut source, "x", DataType::Float32, &[2]);
    let y = output(&mut source, "y", DataType::Float32, &[2]);
    let id = node(&mut source, "relu", "Relu", &[Some(x)], &[y]);
    let converter = VersionConverter::new();
    let (candidate, report) = converter.convert_graph_candidate(&source, 29).unwrap();
    assert!(report.is_success());
    let candidate = candidate.unwrap();
    assert_eq!(source.opset_import(""), Some(11));
    assert_eq!(candidate.opset_import(""), Some(29));
    assert_eq!(source.node(id).op_type, candidate.node(id).op_type);
    assert!(
        converter
            .convert_graph_candidate(&candidate, 29)
            .unwrap()
            .0
            .is_none()
    );
    let mut invalid = graph(11);
    let x = input(&mut invalid, "x", DataType::Float32, &[2]);
    let y = output(&mut invalid, "y", DataType::Float32, &[2]);
    node(&mut invalid, "future", "FutureOp", &[Some(x)], &[y]);
    let (candidate, report) = converter.convert_graph_candidate(&invalid, 29).unwrap();
    assert!(candidate.is_none());
    assert!(!report.is_success());
    assert_eq!(invalid.opset_import(""), Some(11));
    let model = Model::new(invalid);
    assert!(
        matches!(converter.convert_copy(&model, 29), Err(ConvertError::Rejected { diagnostics }) if diagnostics.contains("FutureOp"))
    );
    assert_eq!(model.graph.opset_import(""), Some(11));
}

#[test]
fn legacy_broadcast_helper_is_converted_to_target_schema() {
    for target in [7, 29] {
        let mut graph = graph(6);
        let a = input(&mut graph, "a", DataType::Float32, &[2, 3, 4]);
        let b = input(&mut graph, "b", DataType::Float32, &[3]);
        let y = output(&mut graph, "y", DataType::Float32, &[2, 3, 4]);
        let id = node(&mut graph, "add", "Add", &[Some(a), Some(b)], &[y]);
        attr(&mut graph, id, "broadcast", Attribute::Int(1));
        attr(&mut graph, id, "axis", Attribute::Int(1));
        let report = VersionConverter::new()
            .convert_graph(&mut graph, target)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        let unsqueeze = find(&graph, "Unsqueeze");
        if target == 7 {
            assert_eq!(unsqueeze.attr("axes").unwrap().as_ints(), Some(&[0, 2][..]));
        } else {
            assert!(!unsqueeze.attributes.contains_key("axes"));
            assert_eq!(
                constant(&graph, unsqueeze.inputs()[1].unwrap())
                    .data
                    .as_slice(),
                &[0i64.to_le_bytes(), 2i64.to_le_bytes()].concat()
            );
        }
    }
}

#[test]
fn scan8_rejects_instead_of_changing_batch_axis() {
    let mut graph = graph(8);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3, 4]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3, 4]);
    node(&mut graph, "scan", "Scan", &[None, Some(x)], &[y]);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert_eq!(graph.opset_import(""), Some(8));
    assert!(report.diagnostics().contains("batch/time axis"));
}

#[test]
fn resize_unknown_rank_supplies_valid_roi_for_all_targets() {
    for target in [11, 12, 13, 29] {
        let mut graph = graph(10);
        let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
        graph.mark_value_shape_unknown(x);
        let scales = input(&mut graph, "scales", DataType::Float32, &[2]);
        let y = output(&mut graph, "y", DataType::Float32, &[4, 6]);
        node(
            &mut graph,
            "resize",
            "Resize",
            &[Some(x), Some(scales)],
            &[y],
        );
        let report = VersionConverter::new()
            .convert_graph(&mut graph, target)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        let resize = find(&graph, "Resize");
        let roi = constant(&graph, resize.inputs()[1].unwrap());
        assert_eq!(roi.dtype, DataType::Float32);
        assert_eq!(roi.dims, vec![0]);
        assert!(roi.data.is_empty());
        assert!(
            !graph
                .nodes()
                .values()
                .any(|node| node.op_type == "ConstantOfShape")
        );
    }
}

#[test]
fn legacy_inference_mode_is_explicit_and_training_is_rejected_transactionally() {
    for op in ["BatchNormalization", "Dropout"] {
        for (value, success) in [
            (None, false),
            (Some(0), false),
            (Some(1), true),
            (Some(2), true),
        ] {
            let mut graph = graph(6);
            let x = input(&mut graph, "x", DataType::Float32, &[2]);
            let y = output(&mut graph, "y", DataType::Float32, &[2]);
            let id = node(&mut graph, op, op, &[Some(x)], &[y]);
            if let Some(value) = value {
                attr(&mut graph, id, "is_test", Attribute::Int(value));
            }
            let original = graph.clone();
            let report = VersionConverter::new()
                .convert_graph(&mut graph, 7)
                .unwrap();
            assert_eq!(
                report.is_success(),
                success,
                "{op} {value:?}: {}",
                report.diagnostics()
            );
            if success {
                assert!(!find(&graph, op).attributes.contains_key("is_test"));
            } else {
                assert_eq!(graph.opset_import(""), Some(6));
                assert_eq!(
                    graph.node(id).attr("is_test").and_then(Attribute::as_int),
                    original
                        .node(id)
                        .attr("is_test")
                        .and_then(Attribute::as_int)
                );
                assert!(report.diagnostics().contains(if value.is_none() {
                    "defaults to 0"
                } else {
                    "is_test=0"
                }));
            }
        }
    }
}

#[test]
fn legacy_cast_string_types_become_integer_enums() {
    for (name, dtype) in [
        ("FLOAT", DataType::Float32),
        ("DOUBLE", DataType::Float64),
        ("INT64", DataType::Int64),
        ("BOOL", DataType::Bool),
    ] {
        let mut graph = graph(1);
        let x = input(&mut graph, "x", DataType::Float32, &[2]);
        let y = output(&mut graph, "y", dtype, &[2]);
        let id = node(&mut graph, "cast", "Cast", &[Some(x)], &[y]);
        attr(
            &mut graph,
            id,
            "to",
            Attribute::String(name.as_bytes().to_vec()),
        );
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        assert_eq!(
            find(&graph, "Cast").attr("to").unwrap().as_int(),
            Some(i64::from(dtype.to_onnx()))
        );
        assert!(
            report
                .changed_nodes
                .iter()
                .any(|node| node.op_type == "Cast" && node.source_version == Some(1))
        );
    }
    for bad in [
        None,
        Some(Attribute::String(b"UNKNOWN".to_vec())),
        Some(Attribute::Int(999)),
    ] {
        let mut graph = graph(5);
        let x = input(&mut graph, "x", DataType::Float32, &[2]);
        let y = output(&mut graph, "y", DataType::Float32, &[2]);
        let id = node(&mut graph, "cast", "Cast", &[Some(x)], &[y]);
        if let Some(bad) = bad {
            attr(&mut graph, id, "to", bad);
        }
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(!report.is_success());
        assert_eq!(graph.opset_import(""), Some(5));
        assert!(report.diagnostics().contains("Cast"));
    }
}

#[test]
fn batch14_enables_training_only_for_legacy_training_outputs() {
    for (stats, training, expected_outputs) in [
        ([false, false], false, vec!["Y"]),
        ([true, true], true, vec!["Y", "running_mean", "running_var"]),
        ([true, false], true, vec!["Y", "running_mean", ""]),
        ([false, false], true, vec!["Y", "", ""]),
    ] {
        let mut graph = legacy_batch_norm(stats, training);
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(report.is_success(), "{}", report.diagnostics());
        let proto = Model::new(graph).to_proto().unwrap();
        let batch = &proto.graph.unwrap().node[0];
        assert_eq!(batch.input, ["X", "scale", "B", "mean", "var"]);
        assert_eq!(batch.output, expected_outputs);
        let mode = batch
            .attribute
            .iter()
            .find(|attr| attr.name == "training_mode");
        assert_eq!(
            mode.map(|attr| (attr.r#type, attr.i)),
            training.then_some((
                nxrt_ir::onnx::attribute_proto::AttributeType::Int as i32,
                Some(1)
            ))
        );
    }
}

fn legacy_batch_norm(stats: [bool; 2], training: bool) -> Graph {
    let mut graph = graph(13);
    let x = input(&mut graph, "X", DataType::Float32, &[2, 3]);
    let inputs = ["scale", "B", "mean", "var"]
        .map(|name| Some(input(&mut graph, name, DataType::Float32, &[3])));
    let mut outputs = vec![Some(output(&mut graph, "Y", DataType::Float32, &[2, 3]))];
    if training {
        for (present, name) in stats.into_iter().zip(["running_mean", "running_var"]) {
            outputs.push(present.then(|| output(&mut graph, name, DataType::Float32, &[3])));
        }
        outputs.resize(5, None);
    }
    graph.insert_node(Node::new_with_output_slots(
        NodeId(0),
        "BatchNormalization",
        [vec![Some(x)], inputs.to_vec()].concat(),
        outputs,
    ));
    graph
}

#[test]
fn batch14_rejects_unrepresentable_outputs_transactionally() {
    for (slot, shape, diagnostic) in [
        (3, vec![3], "training outputs 4 and 5"),
        (1, vec![2, 3], "incompatible shape"),
    ] {
        let mut graph = legacy_batch_norm([false, true], true);
        let id = graph.nodes().keys().next().unwrap();
        let result = output(&mut graph, "legacy_stat", DataType::Float32, &shape);
        graph.replace_output(id, slot, Some(result));
        let source = Model::new(graph.clone()).to_proto().unwrap();
        let report = VersionConverter::new()
            .convert_graph(&mut graph, 29)
            .unwrap();
        assert!(!report.is_success());
        assert!(
            report.diagnostics().contains(diagnostic),
            "{}",
            report.diagnostics()
        );
        assert_eq!(Model::new(graph).to_proto().unwrap(), source);
    }
}

#[test]
fn compatible_nodes_record_effective_source_and_rewritten_helpers_are_distinct() {
    let mut graph = graph(11);
    let x = input(&mut graph, "x", DataType::Float32, &[2]);
    let y = output(&mut graph, "y", DataType::Float32, &[2]);
    let id = node(&mut graph, "relu", "Relu", &[Some(x)], &[y]);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert!(
        report
            .changed_nodes
            .iter()
            .any(|node| node.node_id == id && node.source_version == Some(11))
    );

    let mut graph = self::graph(12);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3]);
    let id = node(&mut graph, "softmax", "Softmax", &[Some(x)], &[y]);
    attr(&mut graph, id, "axis", Attribute::Int(0));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert!(
        report
            .changed_nodes
            .iter()
            .any(|node| node.node_id == id && node.source_version == Some(12))
    );
    assert!(
        report
            .changed_nodes
            .iter()
            .any(|node| node.op_type == "Flatten" && node.source_version.is_none())
    );
    let distinct = report
        .changed_nodes
        .iter()
        .map(|node| {
            assert_eq!(node.op_type, graph.node(node.node_id).op_type);
            node.node_id
        })
        .collect::<HashSet<_>>();
    assert_eq!(report.changed_nodes.len(), distinct.len());
    assert_eq!(distinct.len(), graph.num_nodes());
}

#[test]
fn failed_shape_inference_discards_partial_subgraph_facts() {
    let mut source = graph(29);
    let condition = input(&mut source, "condition", DataType::Bool, &[]);
    let y = output(&mut source, "y", DataType::Float32, &[2]);
    let owner = node(&mut source, "choose", "If", &[Some(condition)], &[y]);
    let mut good = graph(29);
    let x = input(&mut good, "x", DataType::Float32, &[2]);
    let result = output(&mut good, "result", DataType::Float32, &[2]);
    good.mark_value_shape_unknown(result);
    node(&mut good, "identity", "Identity", &[Some(x)], &[result]);
    source.set_subgraph(owner, "else_branch", good);

    let mut bad = graph(29);
    let x = input(&mut bad, "x", DataType::Int64, &[2]);
    let y = output(&mut bad, "y", DataType::Int64, &[2]);
    node(&mut bad, "identity", "Identity", &[Some(x)], &[y]);
    source.set_subgraph(owner, "then_branch", bad);

    let mut candidate = source.clone();
    let mut report = ConvertReport::default();
    infer_scope(&mut candidate, &source, "model", &mut report);
    assert!(
        report
            .diagnostics()
            .contains("branch output element types differ"),
        "{}",
        report.diagnostics()
    );
    let branch = candidate
        .subgraph(owner, &GraphAttribute::single("else_branch"))
        .unwrap();
    assert!(!branch.value_shape_is_known(result));
}

#[test]
fn changed_node_scopes_distinguish_graph_and_graph_list_with_same_label() {
    let body = |op| {
        let mut body = graph(13);
        let x = input(&mut body, "x", DataType::Float32, &[2]);
        let y = output(&mut body, "y", DataType::Float32, &[2]);
        node(&mut body, "", op, &[Some(x)], &[y]);
        body
    };
    let mut source = graph(13);
    source.set_opset_import("test", 1);
    let y = output(&mut source, "y", DataType::Float32, &[2]);
    let mut owner = Node::new(NodeId(0), "GraphOwner", vec![], vec![y]);
    owner.name = "owner".into();
    owner.set_domain("test");
    owner
        .attributes
        .insert("bodies[0]".into(), Attribute::Graph(Box::new(body("Relu"))));
    owner
        .attributes
        .insert("bodies".into(), Attribute::Graphs(vec![body("Identity")]));
    source.insert_node(owner);

    let (candidate, report) = VersionConverter::new()
        .convert_graph_candidate(&source, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let candidate = candidate.unwrap();
    let [first, second] = report.changed_nodes.as_slice() else {
        panic!("both lexical scopes must produce distinct changed nodes");
    };
    assert_eq!(first.scope, second.scope);
    assert_eq!(first.node_id, second.node_id);
    assert_ne!(first.op_type, second.op_type);
    for changed in [first, second] {
        for root in [&source, &candidate] {
            let scope = changed.resolve_scope(root).unwrap();
            assert_eq!(scope.node(changed.node_id).op_type, changed.op_type);
        }
    }
}

#[test]
fn softmax_target13_does_not_emit_allowzero() {
    let mut graph = graph(12);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3, 4]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3, 4]);
    let id = node(&mut graph, "softmax", "Softmax", &[Some(x)], &[y]);
    attr(&mut graph, id, "axis", Attribute::Int(1));
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 13)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    assert!(!find(&graph, "Reshape").attributes.contains_key("allowzero"));
}

#[test]
fn softmax_like_restore_preserves_static_and_runtime_zero_extents() {
    for op in ["Softmax", "LogSoftmax", "Hardmax"] {
        for symbolic in [false, true] {
            let mut source = graph(12);
            let x = input(&mut source, "x", DataType::Float32, &[2, 3, 0, 4, 5]);
            let y = output(&mut source, "y", DataType::Float32, &[2, 3, 0, 4, 5]);
            if symbolic {
                let extent = nxrt_ir::Dim::Symbolic(source.intern_symbol("extent"));
                source.value_mut(x).set_dim(2, extent);
                source.value_mut(y).set_dim(2, extent);
            }
            let id = node(&mut source, "legacy", op, &[Some(x)], &[y]);
            attr(&mut source, id, "axis", Attribute::Int(3));
            let original = Model::new(source.clone()).to_proto().unwrap();
            let converter = VersionConverter::new();
            let report = converter.convert_graph(&mut source, 13).unwrap();
            assert!(!report.is_success(), "{op} symbolic={symbolic}");
            assert!(report.diagnostics().contains("target opset 14"));
            assert_eq!(Model::new(source.clone()).to_proto().unwrap(), original);

            for target in [14, 29] {
                let (candidate, report) =
                    converter.convert_graph_candidate(&source, target).unwrap();
                assert!(report.is_success(), "{}", report.diagnostics());
                let candidate = candidate.unwrap();
                let restore = find(&candidate, "Reshape");
                assert_eq!(candidate.effective_opset(restore), Some(u64::from(target)));
                assert_eq!(
                    restore.attr("allowzero").and_then(Attribute::as_int),
                    Some(1)
                );
                assert_eq!(restore.inputs()[1], find(&candidate, "Shape").outputs()[0]);
                let proto = Model::new(candidate).to_proto().unwrap();
                let restore = proto
                    .graph
                    .unwrap()
                    .node
                    .into_iter()
                    .find(|node| node.op_type == "Reshape")
                    .unwrap();
                assert!(
                    restore
                        .attribute
                        .iter()
                        .any(|attr| attr.name == "allowzero" && attr.i == Some(1))
                );
            }
        }
    }
}

#[test]
fn grid_sample_rejects_unresolved_function_mode() {
    let mut graph = graph(19);
    let x = input(&mut graph, "x", DataType::Float32, &[1, 1, 2, 2]);
    let grid = input(&mut graph, "grid", DataType::Float32, &[1, 2, 2, 2]);
    let y = output(&mut graph, "y", DataType::Float32, &[1, 1, 2, 2]);
    let id = node(
        &mut graph,
        "grid",
        "GridSample",
        &[Some(x), Some(grid)],
        &[y],
    );
    attr(
        &mut graph,
        id,
        "mode",
        Attribute::Ref {
            name: "mode".into(),
            kind: nxrt_ir::onnx::attribute_proto::AttributeType::String,
        },
    );
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert!(report.diagnostics().contains("function attribute mode"));
}

#[test]
fn tile_rejects_custom_constant_axis() {
    let mut graph = graph(5);
    graph.set_opset_import("vendor.test", 1);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
    let tiles = input(&mut graph, "tiles", DataType::Int64, &[]);
    let axis = graph.create_named_value("axis", DataType::Int64, static_shape([]));
    let producer = node(&mut graph, "custom", "Constant", &[], &[axis]);
    graph.node_mut(producer).set_domain("vendor.test");
    attr(
        &mut graph,
        producer,
        "value",
        Attribute::Tensor(TensorData::from_raw(
            DataType::Int64,
            vec![],
            1i64.to_le_bytes().to_vec(),
        )),
    );
    let y = output(&mut graph, "y", DataType::Float32, &[2, 6]);
    node(
        &mut graph,
        "tile",
        "Tile",
        &[Some(x), Some(tiles), Some(axis)],
        &[y],
    );
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(!report.is_success());
    assert!(report.diagnostics().contains("static Int64 axis"));
}

#[test]
fn clip_float64_preserves_legacy_default_bounds() {
    let mut graph = graph(10);
    let x = input(&mut graph, "x", DataType::Float64, &[2]);
    let y = output(&mut graph, "y", DataType::Float64, &[2]);
    node(&mut graph, "clip", "Clip", &[Some(x)], &[y]);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let clip = find(&graph, "Clip");
    assert_eq!(
        constant(&graph, clip.inputs()[1].unwrap()).data.as_slice(),
        &f64::from(-f32::MAX).to_le_bytes()
    );
    assert_eq!(
        constant(&graph, clip.inputs()[2].unwrap()).data.as_slice(),
        &f64::from(f32::MAX).to_le_bytes()
    );
}

#[test]
fn clip_float32_preserves_legacy_default_bounds() {
    let mut graph = graph(10);
    let x = input(&mut graph, "x", DataType::Float32, &[2]);
    let y = output(&mut graph, "y", DataType::Float32, &[2]);
    node(&mut graph, "clip", "Clip", &[Some(x)], &[y]);
    let report = VersionConverter::new()
        .convert_graph(&mut graph, 29)
        .unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let clip = find(&graph, "Clip");
    assert_eq!(
        constant(&graph, clip.inputs()[1].unwrap()).data.as_slice(),
        &(-f32::MAX).to_le_bytes()
    );
    assert_eq!(
        constant(&graph, clip.inputs()[2].unwrap()).data.as_slice(),
        &f32::MAX.to_le_bytes()
    );
}

#[test]
fn training_graphs_convert_transactionally() {
    let mut graph = graph(12);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3]);
    node(&mut graph, "relu", "Relu", &[Some(x)], &[y]);
    let mut proto = Model::new(graph).to_proto().unwrap();
    let mut training = nxrt_ir::onnx::GraphProto::default();
    training.input.push(nxrt_ir::onnx::ValueInfoProto {
        name: "x".into(),
        r#type: Some(nxrt_ir::onnx::TypeProto {
            value: Some(nxrt_ir::onnx::type_proto::Value::TensorType(
                nxrt_ir::onnx::type_proto::Tensor {
                    elem_type: DataType::Float32 as i32,
                    shape: None,
                },
            )),
            ..Default::default()
        }),
        ..Default::default()
    });
    training.output.push(nxrt_ir::onnx::ValueInfoProto {
        name: "y".into(),
        ..Default::default()
    });
    training.node.push(nxrt_ir::onnx::NodeProto {
        name: "unsqueeze".into(),
        op_type: "Unsqueeze".into(),
        input: vec!["x".into()],
        output: vec!["y".into()],
        attribute: vec![nxrt_ir::onnx::AttributeProto {
            name: "axes".into(),
            r#type: nxrt_ir::onnx::attribute_proto::AttributeType::Ints as i32,
            ints: vec![1],
            ..Default::default()
        }],
        ..Default::default()
    });
    proto.training_info.push(nxrt_ir::onnx::TrainingInfoProto {
        algorithm: Some(training),
        ..Default::default()
    });
    let mut model = Model::from_proto(proto).unwrap();
    let report = VersionConverter::new().convert(&mut model, 29).unwrap();
    assert!(report.is_success(), "{}", report.diagnostics());
    let converted = model.to_proto().unwrap();
    let algorithm = converted.training_info[0].algorithm.as_ref().unwrap();
    let unsqueeze = &algorithm
        .node
        .iter()
        .find(|node| node.op_type == "Unsqueeze")
        .unwrap();
    assert!(!unsqueeze.attribute.iter().any(|attr| attr.name == "axes"));
    assert_eq!(unsqueeze.input.len(), 2);
}

#[test]
fn sharding_references_on_rewired_nodes_reject_transactionally() {
    let mut graph = graph(12);
    let x = input(&mut graph, "x", DataType::Float32, &[2, 3, 4]);
    let y = output(&mut graph, "y", DataType::Float32, &[2, 3, 4]);
    let id = node(&mut graph, "softmax", "Softmax", &[Some(x)], &[y]);
    attr(&mut graph, id, "axis", Attribute::Int(1));
    let mut proto = Model::new(graph).to_proto().unwrap();
    proto.graph.as_mut().unwrap().node[0]
        .device_configurations
        .push(nxrt_ir::onnx::NodeDeviceConfigurationProto {
            configuration_id: "cfg".into(),
            sharding_spec: vec![nxrt_ir::onnx::ShardingSpecProto {
                tensor_name: "x".into(),
                ..Default::default()
            }],
            ..Default::default()
        });
    let mut model = Model::from_proto(proto).unwrap();
    let error = VersionConverter::new().convert(&mut model, 29).unwrap_err();
    assert!(error.to_string().contains("sharding references tensor"));
    assert_eq!(model.graph.opset_import(""), Some(12));
    assert_eq!(model.to_proto().unwrap().opset_import[0].version, 12);
}
