//! Execute the IR-produced factorized graph against an independently updated
//! source matrix. These are real CPU forwards, not artifact/manifest mocks.
use onnx_runtime_ir::parameter_overlay::{MatrixOperand, ParameterSource, plan_parameter_overlays};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
};
use onnx_runtime_session::{InferenceSession, Tensor};
use std::sync::Arc;

fn floats(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
fn constant(
    graph: &mut Graph,
    name: &str,
    shape: &[usize],
    data: &[f32],
) -> onnx_runtime_ir::ValueId {
    let value =
        graph.create_named_value(name, DataType::Float32, static_shape(shape.iter().copied()));
    graph.set_initializer(
        value,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float32,
            shape.to_vec(),
            floats(data),
        ))),
    );
    value
}
#[derive(Clone, Copy)]
struct Case {
    side: MatrixOperand,
    view_transpose: bool,
    gemm: bool,
    trans_a: bool,
    trans_b: bool,
}
fn model(case: Case, weight: &[f32]) -> (Graph, Vec<usize>) {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.set_opset_import(String::new(), 17);
    let source = constant(&mut graph, "arbitrary.source.weight", &[2, 3], weight);
    let view = if case.view_transpose {
        let view = graph.create_named_value("view", DataType::Float32, static_shape([3, 2]));
        let mut transpose = Node::new(NodeId(0), "Transpose", vec![Some(source)], vec![view]);
        transpose
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        graph.insert_node(transpose);
        view
    } else {
        source
    };
    let t = case.view_transpose
        ^ (case.gemm
            && if case.side == MatrixOperand::Right {
                case.trans_b
            } else {
                case.trans_a
            });
    let (rows, columns) = if t { (3, 2) } else { (2, 3) };
    let (effective, output) = if case.side == MatrixOperand::Right {
        (vec![4, rows], vec![4, columns])
    } else {
        (vec![columns, 4], vec![rows, 4])
    };
    let activation_transpose = case.gemm
        && if case.side == MatrixOperand::Right {
            case.trans_a
        } else {
            case.trans_b
        };
    let activation = if activation_transpose {
        vec![effective[1], effective[0]]
    } else {
        effective
    };
    let x = graph.create_named_value(
        "activation",
        DataType::Float32,
        static_shape(activation.iter().copied()),
    );
    graph.add_input(x);
    let y = graph.create_named_value(
        "result",
        DataType::Float32,
        static_shape(output.iter().copied()),
    );
    graph.add_output(y);
    // A non-target observer of the source must keep its original storage/value.
    graph.add_output(source);
    let operands = if case.side == MatrixOperand::Right {
        vec![Some(x), Some(view)]
    } else {
        vec![Some(view), Some(x)]
    };
    let mut node = Node::new(
        NodeId(0),
        if case.gemm { "Gemm" } else { "MatMul" },
        operands,
        vec![y],
    );
    if case.gemm {
        let bias = (0..output.iter().product::<usize>())
            .map(|i| (i + 1) as f32 * 0.125)
            .collect::<Vec<_>>();
        let bias = constant(&mut graph, "bias", &output, &bias);
        node.push_input(Some(bias));
        for (name, value) in [
            ("transA", i64::from(case.trans_a)),
            ("transB", i64::from(case.trans_b)),
        ] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        node.attributes
            .insert("alpha".into(), Attribute::Float(-1.25));
        node.attributes
            .insert("beta".into(), Attribute::Float(0.375));
    }
    graph.insert_node(node);
    (graph, activation)
}
fn cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for side in [MatrixOperand::Left, MatrixOperand::Right] {
        for view_transpose in [false, true] {
            cases.push(Case {
                side,
                view_transpose,
                gemm: false,
                trans_a: false,
                trans_b: false,
            });
            for trans_a in [false, true] {
                for trans_b in [false, true] {
                    cases.push(Case {
                        side,
                        view_transpose,
                        gemm: true,
                        trans_a,
                        trans_b,
                    });
                }
            }
        }
    }
    cases
}
#[test]
fn generated_parameter_overlay_matches_real_stored_weight_update_for_all_matrix_sides_and_gemm_attributes()
 {
    let weight = [-0.5, 0.25, 1.25, 2.0, -1.0, 0.75];
    let u = [1.0, 0.5, -0.25, 2.0];
    let v = [0.25, -1.0, 0.5, 1.5, 0.75, -0.5];
    // Independent scalar definition of ΔW=U@V in the stored [2,3] axes.
    let updated = (0..2)
        .flat_map(|row| {
            (0..3).map(move |column| {
                weight[row * 3 + column]
                    + (0..2)
                        .map(|rank| u[row * 2 + rank] * v[rank * 3 + column])
                        .sum::<f32>()
            })
        })
        .collect::<Vec<_>>();
    assert_eq!(cases().len(), 20);
    for case in cases() {
        let (graph, shape) = model(case, &weight);
        let source = graph
            .initializers()
            .values()
            .find(|weight| weight.dims() == [2, 3])
            .unwrap()
            .clone();
        let plan = plan_parameter_overlays(graph, &["arbitrary.source.weight".into()]).unwrap();
        assert_eq!(plan.parameters()[0].uses().len(), 1);
        assert_eq!(plan.parameters()[0].rows(), 2);
        assert_eq!(plan.parameters()[0].columns(), 3);
        let lowered = plan.lower().unwrap();
        let ports = lowered.inputs()[0].clone();
        let (graph, _) = lowered.into_parts();
        assert!(graph.nodes().iter().any(|(_, node)| node.op_type == "If"));
        let mut actual = InferenceSession::from_graph(graph).unwrap();
        let mut original = InferenceSession::from_graph(model(case, &weight).0).unwrap();
        let mut oracle = InferenceSession::from_graph(model(case, &updated).0).unwrap();
        let allocator = actual.host_tensor_allocator().unwrap();
        let x = allocator
            .from_f32(
                &shape,
                &(0..shape.iter().product::<usize>())
                    .map(|i| (i % 7) as f32 * 0.25 - 0.5)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        let u = allocator.from_f32(&[2, 2], &u).unwrap();
        let v = allocator.from_f32(&[2, 3], &v).unwrap();
        let base = original.run(&[("activation", &x)]).unwrap();
        assert_eq!(
            actual.run(&[("activation", &x)]).unwrap()[0].as_bytes(),
            base[0].as_bytes()
        );
        let observed = actual
            .run(&[
                ("activation", &x),
                (ports.active(), &active),
                (ports.left_factor(), &u),
                (ports.right_factor(), &v),
            ])
            .unwrap();
        let expected = oracle.run(&[("activation", &x)]).unwrap();
        for (observed, expected) in observed[0]
            .try_as_slice_f32()
            .unwrap()
            .iter()
            .zip(expected[0].try_as_slice_f32().unwrap())
        {
            assert!(
                (observed - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                "side {:?} view={} Gemm={} transA={} transB={}: actual={observed} expected={expected}",
                case.side,
                case.view_transpose,
                case.gemm,
                case.trans_a,
                case.trans_b
            );
        }
        assert_eq!(
            observed[1].as_bytes(),
            floats(&weight),
            "non-target source observer remains base"
        );
        assert_eq!(
            actual.run(&[("activation", &x)]).unwrap()[0].as_bytes(),
            base[0].as_bytes(),
            "next omission must restore the base branch"
        );
        if let WeightRef::Inline(source) = source {
            assert_eq!(source.data.as_slice(), floats(&weight));
        }
    }
}
#[test]
fn generated_parameter_overlay_preserves_inactive_nan_payloads_and_signed_zero_bits() {
    let case = Case {
        side: MatrixOperand::Right,
        view_transpose: false,
        gemm: false,
        trans_a: false,
        trans_b: false,
    };
    let weight = [1., 0., 0., 0., 1., 0.];
    let (graph, shape) = model(case, &weight);
    let lowered = plan_parameter_overlays(graph, &["arbitrary.source.weight".into()])
        .unwrap()
        .lower()
        .unwrap();
    let ports = lowered.inputs()[0].clone();
    let (graph, _) = lowered.into_parts();
    let mut actual = InferenceSession::from_graph(graph).unwrap();
    let mut original = InferenceSession::from_graph(model(case, &weight).0).unwrap();
    let allocator = actual.host_tensor_allocator().unwrap();
    let x = allocator
        .from_f32(
            &shape,
            &[
                1.,
                2.,
                f32::from_bits(0x7fc12345),
                -0.,
                -0.,
                0.,
                f32::INFINITY,
                -1.,
            ],
        )
        .unwrap();
    let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let mask = Tensor::from_raw(DataType::Bool, vec![4, 1], &[1, 0, 0, 0]).unwrap();
    let u = allocator.from_f32(&[2, 1], &[1., 1.]).unwrap();
    let v = allocator.from_f32(&[1, 3], &[1., 1., 1.]).unwrap();
    let base = original.run(&[("activation", &x)]).unwrap();
    let observed = actual
        .run(&[
            ("activation", &x),
            (ports.active(), &active),
            (ports.left_factor(), &u),
            (ports.right_factor(), &v),
            (ports.output_mask(), &mask),
        ])
        .unwrap();
    assert_ne!(&observed[0].as_bytes()[..12], &base[0].as_bytes()[..12]);
    assert_eq!(
        &observed[0].as_bytes()[12..],
        &base[0].as_bytes()[12..],
        "inactive outputs copy base bits even when the candidate produces NaNs"
    );
    assert_eq!(
        actual.run(&[("activation", &x)]).unwrap()[0].as_bytes(),
        base[0].as_bytes()
    );
}

#[test]
fn loaded_session_builder_lowers_before_basic_optimization_and_restores_defaults() {
    let case = Case {
        side: MatrixOperand::Right,
        view_transpose: false,
        gemm: false,
        trans_a: false,
        trans_b: false,
    };
    let graph = model(case, &[1., 2., 3., 4., 5., 6.]).0;
    let bytes =
        onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    let original_bytes = bytes.clone();
    let (mut actual, layouts) = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .option("optimization", "basic")
        .build_with_parameter_overlays(&[ParameterSource::InitializerName(
            "arbitrary.source.weight".into(),
        )])
        .unwrap();
    assert_eq!(layouts.len(), 1);
    let ports = &layouts[0];
    let allocator = actual.host_tensor_allocator().unwrap();
    let x = allocator
        .from_f32(&[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.])
        .unwrap();
    let u = allocator.from_f32(&[2, 1], &[1., -1.]).unwrap();
    let v = allocator.from_f32(&[1, 3], &[0.5, 1., 2.]).unwrap();
    let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let base = actual.run(&[("activation", &x)]).unwrap();
    let updated = actual
        .run(&[
            ("activation", &x),
            (ports.active(), &active),
            (ports.left_factor(), &u),
            (ports.right_factor(), &v),
        ])
        .unwrap();
    assert_eq!(
        &updated[0].try_as_slice_f32().unwrap()[..3],
        &[8.5, 11., 13.]
    );
    assert_eq!(
        updated[1].as_bytes(),
        base[1].as_bytes(),
        "a separate source-weight consumer remains unchanged"
    );
    assert_eq!(
        actual.run(&[("activation", &x)]).unwrap()[0].as_bytes(),
        base[0].as_bytes()
    );
    assert_eq!(
        bytes, original_bytes,
        "the loaded ONNX artifact is immutable"
    );
}
#[test]
fn parameter_overlay_shared_source_updates_both_linear_sides_and_preserves_other_consumers() {
    fn shared(weight: &[f32]) -> Graph {
        let case = Case {
            side: MatrixOperand::Right,
            view_transpose: false,
            gemm: false,
            trans_a: false,
            trans_b: false,
        };
        let mut graph = model(case, weight).0;
        let source = graph
            .initializers()
            .keys()
            .copied()
            .find(|&id| graph.value(id).name.as_deref() == Some("arbitrary.source.weight"))
            .unwrap();
        let x =
            graph.create_named_value("other.activation", DataType::Float32, static_shape([3, 4]));
        graph.add_input(x);
        let output =
            graph.create_named_value("other.result", DataType::Float32, static_shape([2, 4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(source), Some(x)],
            vec![output],
        ));
        graph.add_output(output);
        let observer = graph.create_named_value("source.sum", DataType::Float32, static_shape([]));
        let mut sum = Node::new(NodeId(0), "ReduceSum", vec![Some(source)], vec![observer]);
        sum.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(sum);
        graph.add_output(observer);
        graph
    }
    let weight = [1., 2., 3., 4., 5., 6.];
    let updated = [1.5, 3., 5., 3.75, 4.5, 5.];
    let plan =
        plan_parameter_overlays(shared(&weight), &["arbitrary.source.weight".into()]).unwrap();
    assert_eq!(plan.parameters().len(), 1);
    assert_eq!(plan.parameters()[0].uses().len(), 2);
    let lowered = plan.lower().unwrap();
    let ports = lowered.inputs()[0].clone();
    let mut actual = InferenceSession::from_graph(lowered.into_parts().0).unwrap();
    let mut oracle = InferenceSession::from_graph(shared(&updated)).unwrap();
    let x = Tensor::from_f32(&[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    let other = Tensor::from_f32(
        &[3, 4],
        &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.],
    )
    .unwrap();
    let base = actual
        .run(&[("activation", &x), ("other.activation", &other)])
        .unwrap();
    let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let u = Tensor::from_f32(&[2, 1], &[1., -0.5]).unwrap();
    let v = Tensor::from_f32(&[1, 3], &[0.5, 1., 2.]).unwrap();
    let observed = actual
        .run(&[
            ("activation", &x),
            ("other.activation", &other),
            (ports.active(), &active),
            (ports.left_factor(), &u),
            (ports.right_factor(), &v),
        ])
        .unwrap();
    let expected = oracle
        .run(&[("activation", &x), ("other.activation", &other)])
        .unwrap();
    assert_eq!(observed[0].as_bytes(), expected[0].as_bytes());
    assert_eq!(observed[2].as_bytes(), expected[2].as_bytes());
    assert_eq!(observed[1].as_bytes(), base[1].as_bytes());
    assert_eq!(
        observed[3].as_bytes(),
        base[3].as_bytes(),
        "nonlinear/source observers retain the original immutable matrix"
    );
    assert_ne!(
        observed[3].as_bytes(),
        expected[3].as_bytes(),
        "the oracle must distinguish source mutation from per-use application"
    );
}

#[test]
fn parameter_overlay_discovery_refuses_legacy_mutable_missing_and_duplicated_source_requests() {
    let case = Case {
        side: MatrixOperand::Right,
        view_transpose: false,
        gemm: false,
        trans_a: false,
        trans_b: false,
    };
    let original = model(case, &[1., 2., 3., 4., 5., 6.]).0;
    for (graph, names, expected) in [
        (
            original.clone(),
            vec!["missing.parameter".into()],
            "no exact initializer identity",
        ),
        (
            original.clone(),
            vec![
                "arbitrary.source.weight".into(),
                "arbitrary.source.weight".into(),
            ],
            "requested more than once",
        ),
        (
            {
                let mut graph = original.clone();
                graph.ir_version = Some(3);
                graph
            },
            vec!["arbitrary.source.weight".into()],
            "IR versions before 4",
        ),
        (
            {
                let mut graph = original.clone();
                let source = *graph.initializers().keys().next().unwrap();
                graph.add_input(source);
                graph
            },
            vec!["arbitrary.source.weight".into()],
            "source is mutable",
        ),
    ] {
        let error = plan_parameter_overlays(graph, &names)
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(expected), "{error}");
        assert!(error.contains("parameter overlay"));
    }
}

#[test]
fn loaded_parameter_identity_uses_declared_metadata_and_preserves_unicode_provenance() {
    let case = Case {
        side: MatrixOperand::Right,
        view_transpose: false,
        gemm: false,
        trans_a: false,
        trans_b: false,
    };
    let mut graph = model(case, &[1., 2., 3., 4., 5., 6.]).0;
    let source = *graph.initializers().keys().next().unwrap();
    graph
        .value_mut(source)
        .set_name(Some("opaque.initializer.73".into()));
    let property = "producer.original.parameter";
    let identity = "模块.矩阵.weight";
    graph
        .value_mut(source)
        .initializer_metadata_props_mut()
        .push(onnx_runtime_ir::onnx::StringStringEntryProto {
            key: property.into(),
            value: identity.into(),
        });
    graph
        .value_mut(source)
        .initializer_metadata_props_mut()
        .push(onnx_runtime_ir::onnx::StringStringEntryProto {
            key: "producer.saved.axes".into(),
            value: "in_out".into(),
        });
    graph.value_mut(source).metadata_props_mut().push(
        onnx_runtime_ir::onnx::StringStringEntryProto {
            key: "export.note".into(),
            value: "保留此来源".into(),
        },
    );
    let bytes =
        onnx_runtime_loader::encode_model(&onnx_runtime_loader::Model::new(&graph)).unwrap();
    let loaded = onnx_runtime_loader::load_model_ir_bytes(
        &bytes,
        &onnx_runtime_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let roundtrip =
        onnx_runtime_loader::encode_model_proto(&onnx_runtime_loader::Model::new(&loaded))
            .unwrap()
            .graph
            .unwrap();
    assert_eq!(
        roundtrip.initializer[0].metadata_props,
        graph.value(source).initializer_metadata_props
    );
    let info = roundtrip
        .output
        .iter()
        .chain(&roundtrip.value_info)
        .find(|info| info.name == "opaque.initializer.73")
        .unwrap();
    assert_eq!(info.metadata_props, graph.value(source).metadata_props);
    let (mut session, layouts) = InferenceSession::builder()
        .model_bytes(bytes.to_vec())
        .option("optimization", "basic")
        .build_with_parameter_overlays(&[ParameterSource::OriginalName {
            property: property.into(),
            name: identity.into(),
        }])
        .unwrap();
    assert_eq!(layouts[0].parameter().name(), "opaque.initializer.73");
    assert_eq!(
        layouts[0]
            .parameter()
            .source_property("producer.saved.axes")
            .unwrap(),
        Some("in_out")
    );
    assert_eq!(
        layouts[0]
            .parameter()
            .source_property("unmentioned.property")
            .unwrap(),
        None
    );

    let x = Tensor::from_f32(&[4, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]).unwrap();
    let active = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    let u = Tensor::from_f32(&[2, 1], &[1., -1.]).unwrap();
    let v = Tensor::from_f32(&[1, 3], &[0.5, 1., 2.]).unwrap();
    let ports = &layouts[0];
    let result = session
        .run(&[
            ("activation", &x),
            (ports.active(), &active),
            (ports.left_factor(), &u),
            (ports.right_factor(), &v),
        ])
        .unwrap();
    assert_eq!(
        &result[0].try_as_slice_f32().unwrap()[..3],
        &[8.5, 11., 13.]
    );
}

#[test]
fn parameter_source_identity_rejects_conflicts_ambiguity_and_same_backing_aliases() {
    use onnx_runtime_ir::parameter_overlay::resolve_parameter_sources;
    let case = Case {
        side: MatrixOperand::Right,
        view_transpose: false,
        gemm: false,
        trans_a: false,
        trans_b: false,
    };
    let mut graph = model(case, &[1., 2., 3., 4., 5., 6.]).0;
    let source = *graph.initializers().keys().next().unwrap();
    let property = "producer.original.parameter";
    let query = ParameterSource::OriginalName {
        property: property.into(),
        name: "saved.weight".into(),
    };
    graph
        .value_mut(source)
        .initializer_metadata_props_mut()
        .push(onnx_runtime_ir::onnx::StringStringEntryProto {
            key: property.into(),
            value: "saved.weight".into(),
        });
    assert_eq!(
        resolve_parameter_sources(&graph, std::slice::from_ref(&query)).unwrap(),
        ["arbitrary.source.weight"]
    );
    let explicit = ParameterSource::InitializerName("arbitrary.source.weight".into());
    assert!(
        resolve_parameter_sources(&graph, &[query.clone(), explicit.clone()])
            .unwrap_err()
            .to_string()
            .contains("multiple source identities")
    );
    let wrong_fallback = ParameterSource::OriginalName {
        property: property.into(),
        name: "arbitrary.source.weight".into(),
    };
    assert!(
        resolve_parameter_sources(&graph, &[wrong_fallback]).is_err(),
        "a conflicting original-name annotation must never be bypassed by the SSA display name"
    );
    let mut conflicting = graph.clone();
    conflicting.value_mut(source).metadata_props_mut().push(
        onnx_runtime_ir::onnx::StringStringEntryProto {
            key: property.into(),
            value: "different.weight".into(),
        },
    );
    assert!(
        resolve_parameter_sources(&conflicting, std::slice::from_ref(&query))
            .unwrap_err()
            .to_string()
            .contains("conflicting values")
    );
    let mut ambiguous = graph.clone();
    constant(
        &mut ambiguous,
        "saved.weight",
        &[2, 3],
        &[1., 2., 3., 4., 5., 6.],
    );
    assert!(
        resolve_parameter_sources(&ambiguous, &[query])
            .unwrap_err()
            .to_string()
            .contains("multiple initializers")
    );
    assert_eq!(
        resolve_parameter_sources(&graph, &[explicit]).unwrap(),
        ["arbitrary.source.weight"]
    );
}

#[test]
fn generated_parameter_overlay_preserves_inactive_half_bias_fusion_bits() {
    let mut graph = Graph::new();
    graph.ir_version = Some(10);
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("activation", DataType::Float16, static_shape([1, 1]));
    graph.add_input(x);
    let weight =
        graph.create_named_value("literal.weight", DataType::Float16, static_shape([1, 1]));
    graph.set_initializer(
        weight,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float16,
            vec![1, 1],
            0x3555u16.to_le_bytes().to_vec(),
        ))),
    );
    let bias = graph.create_named_value("literal.bias", DataType::Float16, static_shape([1]));
    graph.set_initializer(
        bias,
        WeightRef::Inline(Arc::new(TensorData::from_raw(
            DataType::Float16,
            vec![1],
            0x0201u16.to_le_bytes().to_vec(),
        ))),
    );
    let mm = graph.create_named_value("projection", DataType::Float16, static_shape([1, 1]));
    let y = graph.create_named_value("result", DataType::Float16, static_shape([1, 1]));
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(weight)],
        vec![mm],
    ));
    graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(mm), Some(bias)],
        vec![y],
    ));
    let lowered = plan_parameter_overlays(graph.clone(), &["literal.weight".into()])
        .unwrap()
        .lower()
        .unwrap();
    let mut reference = InferenceSession::from_graph(graph).unwrap();
    let mut actual = InferenceSession::from_graph(lowered.into_parts().0).unwrap();
    assert!(
        reference
            .graph()
            .nodes()
            .iter()
            .any(|(_, node)| node.domain() == "com.microsoft" && node.op_type == "FusedMatMulBias"),
        "the control must really compile the unmodified half projection/bias fusion"
    );
    let activation =
        Tensor::from_raw(DataType::Float16, vec![1, 1], &0x3555u16.to_le_bytes()).unwrap();
    let expected = reference.run(&[("activation", &activation)]).unwrap();
    let observed = actual.run(&[("activation", &activation)]).unwrap();
    // This oracle contains the unmodified, actually compiled original graph.
    // Do not compare two adapter-aware instances or disable EP fusion to pass.
    assert_eq!(
        observed[0].as_bytes(),
        expected[0].as_bytes(),
        "inactive LoRA must preserve the actual unmodified model's half projection/bias rounding"
    );
}
