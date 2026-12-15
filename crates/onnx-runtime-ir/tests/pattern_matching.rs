use onnx_runtime_ir::pattern::{
    AttributeType, BoundaryPolicy, DimensionValue, Input, MatchBudget, MatchOptions, MatchSession,
    Pattern, PatternError, PatternErrorKind, PatternLibrary,
};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, NodeId, SparseTensorData, TensorData, ValueId, WeightRef,
};

fn input(graph: &mut Graph, name: &str) -> ValueId {
    let value = graph.create_value(DataType::Float32, vec![2.into()]);
    graph.value_mut(value).set_name(Some(name.into()));
    let mut inputs = graph.inputs().to_vec();
    inputs.push(value);
    graph.set_inputs(inputs);
    value
}

fn op(
    graph: &mut Graph,
    name: &str,
    inputs: &[Option<ValueId>],
    count: usize,
) -> (NodeId, Vec<ValueId>) {
    let outputs = (0..count)
        .map(|_| graph.create_value(DataType::Float32, vec![2.into()]))
        .collect::<Vec<_>>();
    let node = graph.insert_node(Node::new(NodeId(0), name, inputs.to_vec(), outputs.clone()));
    (node, outputs)
}

fn options(boundary: BoundaryPolicy) -> MatchOptions {
    MatchOptions {
        boundary,
        ..Default::default()
    }
}

fn registered(domain: &str, op: &str) -> bool {
    domain.is_empty()
        && [
            "Identity",
            "Sigmoid",
            "Neg",
            "Add",
            "If",
            "Loop",
            "Scan",
            "Clip",
            "Split",
            "Mul",
            "Softmax",
            "LeakyRelu",
            "CastLike",
        ]
        .contains(&op)
}

fn library(source: &str) -> Result<PatternLibrary, PatternError> {
    PatternLibrary::parse_ort(source, &registered)
}

#[test]
fn builder_qdq_shared_dag_has_text_acceptance_and_capture_parity() {
    let text = Pattern::parse_ort(
        "(x,packed,scale,zero:tensor[...]|None)=>{
            weights=DequantizeLinear(packed,scale,zero)
            a=MatMul(x,weights);b=MatMul(x,weights);return Add(a,b)
        }",
    )
    .unwrap();
    let mut p = Pattern::builder();
    let [x, packed, scale] = p.inputs(["x", "packed", "scale"]);
    let zero = p.optional_input("zero");
    let weights = p.op("DequantizeLinear", [packed, scale, zero]);
    let a = p.op("MatMul", [x, weights]);
    let b = p.op("MatMul", [x, weights]);
    let y = p.op("Add", [a, b]);
    // Naming after uses must preserve both SSA identity and normal capture access.
    p.capture("weights", weights);
    let built = p.finish(y).unwrap();
    let key = built.value_capture("weights").unwrap();
    for slots in 0..4 {
        for shared_weight in [false, true] {
            for shared_operator in [false, true] {
                let mut graph = Graph::new();
                let x = input(&mut graph, "x");
                let packed = input(&mut graph, "packed");
                let scale = input(&mut graph, "scale");
                let zero = input(&mut graph, "zero");
                let mut inputs = vec![Some(packed), Some(scale)];
                match slots {
                    0 => {}
                    1 => inputs.push(None),
                    2 => inputs.push(Some(zero)),
                    _ => inputs.extend([Some(zero), Some(scale)]),
                }
                let (_, weights) = op(&mut graph, "DequantizeLinear", &inputs, 1);
                let (_, a) = op(&mut graph, "MatMul", &[Some(x), Some(weights[0])], 1);
                let b = if shared_operator {
                    a[0]
                } else {
                    op(
                        &mut graph,
                        "MatMul",
                        &[
                            Some(x),
                            Some(if shared_weight { weights[0] } else { packed }),
                        ],
                        1,
                    )
                    .1[0]
                };
                let (root, outputs) = op(&mut graph, "Add", &[Some(a[0]), Some(b)], 1);
                graph.set_outputs(outputs);
                let session = MatchSession::new(&graph).unwrap();
                let expected = session.match_at(&text, root, Default::default()).unwrap();
                let actual = session.match_at(&built, root, Default::default()).unwrap();
                assert_eq!(actual.is_some(), expected.is_some());
                assert_eq!(
                    actual.is_some(),
                    slots < 3 && shared_weight && !shared_operator
                );
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert_eq!(actual.nodes(), expected.nodes());
                    for name in ["x", "packed", "scale", "zero", "weights"] {
                        assert_eq!(actual.value(name).unwrap(), expected.value(name).unwrap());
                    }
                    assert_eq!(actual.captured(&key).unwrap().unwrap().id(), weights[0]);
                }
            }
        }
    }
}

#[test]
fn builder_sequences_aliases_and_ordered_alternatives_have_text_parity() {
    let text = Pattern::parse_native(
        "(x,slots:slots[0:2])=>{
            a=vendor.Custom(x,...slots);b=vendor.Custom(a,...slots);
            choice=a|Neg(a);out=Add(choice,b)|Add(b,choice);return out
        }",
    )
    .unwrap();
    let mut p = Pattern::builder();
    let x = p.input("x");
    let slots = p.slot_sequence("slots", 0, Some(2));
    let a = p
        .node("Custom", [Input::Value(x), Input::Sequence(slots)])
        .domain("vendor")
        .output();
    let b = p
        .node("Custom", [Input::Value(a), Input::Sequence(slots)])
        .domain("vendor")
        .output();
    let choice = p.alias(a).or_node("Neg", [a]).output();
    let out = p
        .node("Add", [choice, b])
        .or_node("Add", [b, choice])
        .output();
    for (name, value) in [("a", a), ("b", b), ("choice", choice), ("out", out)] {
        p.capture(name, value);
    }
    let built = p.finish(out).unwrap();
    for length in 0..=3 {
        for absent in [false, true] {
            for same in [false, true] {
                for negate in [false, true] {
                    for swapped in [false, true] {
                        for domain in ["vendor", ""] {
                            let mut graph = Graph::new();
                            graph.set_opset_import("vendor", 1);
                            let x = input(&mut graph, "x");
                            let other = input(&mut graph, "other");
                            let slots = vec![if absent { None } else { Some(x) }; length];
                            let mut first_inputs = vec![Some(x)];
                            first_inputs.extend_from_slice(&slots);
                            let (a_node, a) = op(&mut graph, "Custom", &first_inputs, 1);
                            graph.node_mut(a_node).set_domain("vendor");
                            let mut second_inputs = vec![Some(a[0])];
                            second_inputs.extend_from_slice(&slots);
                            if !same && length != 0 {
                                second_inputs[1] = Some(other);
                            }
                            let (b_node, b) = op(&mut graph, "Custom", &second_inputs, 1);
                            graph.node_mut(b_node).set_domain(domain);
                            let choice = if negate {
                                op(&mut graph, "Neg", &[Some(a[0])], 1).1[0]
                            } else {
                                a[0]
                            };
                            let mut inputs = [Some(choice), Some(b[0])];
                            if swapped {
                                inputs.swap(0, 1);
                            }
                            let (root, outputs) = op(&mut graph, "Add", &inputs, 1);
                            graph.set_outputs(outputs);
                            let session = MatchSession::new(&graph).unwrap();
                            let expected =
                                session.match_at(&text, root, Default::default()).unwrap();
                            let actual =
                                session.match_at(&built, root, Default::default()).unwrap();
                            assert_eq!(
                                actual.is_some(),
                                length <= 2 && (same || length == 0) && domain == "vendor"
                            );
                            assert_eq!(actual.is_some(), expected.is_some());
                            if let (Some(actual), Some(expected)) = (actual, expected) {
                                assert_eq!(
                                    actual.selected_alternative(),
                                    expected.selected_alternative()
                                );
                                assert_eq!(
                                    actual.selected_alternative(),
                                    usize::from(negate) * 2 + usize::from(swapped)
                                );
                                assert_eq!(actual.nodes(), expected.nodes());
                                assert_eq!(
                                    actual.sequence("slots").unwrap(),
                                    expected.sequence("slots").unwrap()
                                );
                                for name in ["x", "a", "b", "choice", "out"] {
                                    assert_eq!(
                                        actual.value(name).unwrap(),
                                        expected.value(name).unwrap()
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn builder_sequence_minimum_and_empty_bounds_match_text() {
    for (min, max, source) in [
        (1, None, "(x,rest:slots[1:*])=>return Custom(x,...rest)"),
        (0, Some(0), "(x,rest:slots[0:0])=>return Custom(x,...rest)"),
    ] {
        let text = Pattern::parse_native(source).unwrap();
        let mut p = Pattern::builder();
        let x = p.input("x");
        let rest = p.slot_sequence("rest", min, max);
        let out = p.op("Custom", [Input::Value(x), Input::Sequence(rest)]);
        let built = p.finish(out).unwrap();
        for length in 0..=3 {
            let mut graph = Graph::new();
            let x = input(&mut graph, "x");
            let mut inputs = vec![Some(x)];
            inputs.extend(std::iter::repeat_n(None, length));
            let (root, outputs) = op(&mut graph, "Custom", &inputs, 1);
            graph.set_outputs(outputs);
            let session = MatchSession::new(&graph).unwrap();
            let actual = session.match_at(&built, root, Default::default()).unwrap();
            let expected = session.match_at(&text, root, Default::default()).unwrap();
            assert_eq!(
                actual.is_some(),
                length >= min && max.is_none_or(|max| length <= max)
            );
            assert_eq!(actual.is_some(), expected.is_some());
            if let Some(actual) = actual {
                assert_eq!(actual.sequence("rest").unwrap().len(), length);
                assert!(actual.sequence("rest").unwrap().iter().all(Option::is_none));
            }
        }
    }
}

#[test]
fn builder_alternative_attributes_and_domains_stay_branch_local() {
    let text = Pattern::parse_ort(
        "(x,alpha:float|None)=>{out=Identity(x)|vendor.LeakyRelu(x,alpha=alpha);return out}",
    )
    .unwrap();
    let mut p = Pattern::builder();
    let x = p.input("x");
    let alpha = p.optional_attribute("alpha", AttributeType::Float);
    let out = p
        .node("Identity", [x])
        .or_node("LeakyRelu", [x])
        .domain("vendor")
        .attr("alpha", alpha)
        .output();
    p.capture("out", out);
    let built = p.finish(out).unwrap();
    for name in ["Identity", "LeakyRelu"] {
        for domain in ["", "vendor"] {
            for alpha in [None, Some(Attribute::Float(0.25)), Some(Attribute::Int(1))] {
                let mut graph = Graph::new();
                graph.set_opset_import("vendor", 1);
                let x = input(&mut graph, "x");
                let (root, outputs) = op(&mut graph, name, &[Some(x)], 1);
                graph.node_mut(root).set_domain(domain);
                if let Some(alpha) = &alpha {
                    graph
                        .node_mut(root)
                        .attributes_mut()
                        .insert("alpha".into(), alpha.clone());
                }
                graph.set_outputs(outputs);
                let session = MatchSession::new(&graph).unwrap();
                let expected = session.match_at(&text, root, Default::default()).unwrap();
                let actual = session.match_at(&built, root, Default::default()).unwrap();
                assert_eq!(actual.is_some(), expected.is_some());
                assert_eq!(
                    actual.is_some(),
                    (name == "Identity" && domain.is_empty())
                        || (name == "LeakyRelu"
                            && domain == "vendor"
                            && !matches!(alpha, Some(Attribute::Int(_))))
                );
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert_eq!(
                        actual.selected_alternative(),
                        expected.selected_alternative()
                    );
                    if name == "Identity" {
                        assert_eq!(
                            actual.attribute("alpha").unwrap_err().kind,
                            PatternErrorKind::InvalidCapture
                        );
                        assert_eq!(
                            expected.attribute("alpha").unwrap_err().kind,
                            PatternErrorKind::InvalidCapture
                        );
                    } else {
                        assert_eq!(
                            actual.attribute("alpha").unwrap().map(std::ptr::from_ref),
                            expected.attribute("alpha").unwrap().map(std::ptr::from_ref)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn builder_explicit_slots_and_multioutputs_preserve_order_and_identity() {
    for repeated in [false, true] {
        let text = Pattern::parse_ort(if repeated {
            "(x)=>{a,b=Split(x);return Add(a,a)}"
        } else {
            "(x)=>{a,b=Split(x);return Add(a,b)}"
        })
        .unwrap();
        let mut p = Pattern::builder();
        let x = p.input("x");
        let [a, b] = p.node("Split", [x]).outputs();
        p.capture("a", a);
        p.capture("b", b);
        let y = p.op("Add", [a, if repeated { a } else { b }]);
        let built = p.finish(y).unwrap();
        for order in [[0, 0], [0, 1], [1, 0], [1, 1]] {
            let mut graph = Graph::new();
            let x = input(&mut graph, "x");
            let (_, values) = op(&mut graph, "Split", &[Some(x)], 2);
            let (root, outputs) = op(&mut graph, "Add", &order.map(|i| Some(values[i])), 1);
            graph.set_outputs(outputs);
            let session = MatchSession::new(&graph).unwrap();
            let actual = session.match_at(&built, root, Default::default()).unwrap();
            let expected = session.match_at(&text, root, Default::default()).unwrap();
            assert_eq!(actual.is_some(), expected.is_some(), "{order:?}");
            assert_eq!(
                actual.is_some(),
                order == if repeated { [0, 0] } else { [0, 1] }
            );
            if let Some(actual) = actual {
                assert_eq!(actual.value("a").unwrap().unwrap().id(), values[0]);
                assert_eq!(actual.value("b").unwrap().unwrap().id(), values[1]);
            }
        }
    }
    let mut p = Pattern::builder();
    let x = p.input("x");
    let [a, b] = p.node("Split", [x]).outputs();
    let built = p.finish_outputs([b, a]).unwrap();
    let text = Pattern::parse_ort("(x)=>{a,b=Split(x);return b,a}").unwrap();
    for count in 1..=3 {
        for reverse in [false, true] {
            let mut graph = Graph::new();
            let x = input(&mut graph, "x");
            let (root, mut outputs) = op(&mut graph, "Split", &[Some(x)], count);
            if reverse {
                outputs.reverse();
            }
            graph.set_outputs(outputs);
            let session = MatchSession::new(&graph).unwrap();
            assert_eq!(
                session
                    .match_at(&built, root, Default::default())
                    .unwrap()
                    .is_some(),
                count == 2
            );
            let actual = session.match_graph(&built, Default::default()).unwrap();
            let expected = session.match_graph(&text, Default::default()).unwrap();
            assert_eq!(actual.is_some(), expected.is_some());
            assert_eq!(actual.is_some(), count == 2 && reverse);
        }
    }
    for wildcard in [false, true] {
        let text = Pattern::parse_ort(if wildcard {
            "(x)=>return Clip(x,_,None)"
        } else {
            "(x)=>return Clip(x,None,None)"
        })
        .unwrap();
        let mut p = Pattern::builder();
        let x = p.input("x");
        let y = p.op(
            "Clip",
            [
                Input::Value(x),
                if wildcard { Input::Any } else { Input::Absent },
                Input::Absent,
            ],
        );
        let built = p.finish(y).unwrap();
        for tail in [
            vec![],
            vec![None],
            vec![Some(0)],
            vec![None, None],
            vec![Some(0), None],
            vec![None, None, None],
        ] {
            let mut graph = Graph::new();
            let x = input(&mut graph, "x");
            let inputs = std::iter::once(Some(x))
                .chain(tail.iter().map(|slot| slot.map(|_| x)))
                .collect::<Vec<_>>();
            let (root, outputs) = op(&mut graph, "Clip", &inputs, 1);
            graph.set_outputs(outputs);
            let session = MatchSession::new(&graph).unwrap();
            assert_eq!(
                session
                    .match_at(&built, root, Default::default())
                    .unwrap()
                    .is_some(),
                session
                    .match_at(&text, root, Default::default())
                    .unwrap()
                    .is_some()
            );
        }
    }
}

#[test]
fn builder_domains_and_attribute_captures_share_text_semantics() {
    let text = Pattern::parse_ort(
        "(x,axis:int|None)=>{a=vendor.Act(x,axis=axis,alpha=0.25,tag='ok',axes=[1,2],weights=[0.5,1.0]);return vendor.Act(a,axis=axis)}"
    ).unwrap();
    let mut p = Pattern::builder();
    let x = p.input("x");
    let axis = p.optional_attribute("axis", AttributeType::Int);
    let a = p
        .node("Act", [x])
        .domain("vendor")
        .attr("axis", axis)
        .attr("alpha", 0.25_f32)
        .attr("tag", "ok")
        .attr("axes", vec![1_i64, 2])
        .attr("weights", vec![0.5_f32, 1.0])
        .output();
    let y = p
        .node("Act", [a])
        .domain("vendor")
        .attr("axis", axis)
        .output();
    let built = p.finish(y).unwrap();
    let key = built.attribute_capture("axis").unwrap();
    assert!(built.value_capture("axis").is_err());
    assert!(built.attribute_capture("x").is_err());
    for first in [None, Some(Attribute::Int(1)), Some(Attribute::Float(1.0))] {
        for second in [None, Some(Attribute::Int(1)), Some(Attribute::Int(2))] {
            for domain in ["vendor", ""] {
                let mut graph = Graph::new();
                graph.set_opset_import("vendor", 1);
                let x = input(&mut graph, "x");
                let (a, values) = op(&mut graph, "Act", &[Some(x)], 1);
                let (root, outputs) = op(&mut graph, "Act", &[Some(values[0])], 1);
                graph.node_mut(a).set_domain(domain);
                graph.node_mut(root).set_domain(domain);
                for (name, value) in [
                    ("alpha", Attribute::Float(0.25)),
                    ("tag", Attribute::String(b"ok".to_vec())),
                    ("axes", Attribute::Ints(vec![1, 2])),
                    ("weights", Attribute::Floats(vec![0.5, 1.0])),
                ] {
                    graph
                        .node_mut(a)
                        .attributes_mut()
                        .insert(name.into(), value);
                }
                for (node, attr) in [(a, &first), (root, &second)] {
                    if let Some(attr) = attr {
                        graph
                            .node_mut(node)
                            .attributes_mut()
                            .insert("axis".into(), attr.clone());
                    }
                }
                graph.set_outputs(outputs);
                let session = MatchSession::new(&graph).unwrap();
                let actual = session.match_at(&built, root, Default::default()).unwrap();
                let expected = session.match_at(&text, root, Default::default()).unwrap();
                assert_eq!(actual.is_some(), expected.is_some());
                if let (Some(actual), Some(expected)) = (actual, expected) {
                    assert_eq!(
                        actual.attribute("axis").unwrap().map(std::ptr::from_ref),
                        expected.attribute("axis").unwrap().map(std::ptr::from_ref)
                    );
                    assert_eq!(
                        actual
                            .captured_attribute(&key)
                            .unwrap()
                            .map(Attribute::as_int),
                        first.as_ref().map(Attribute::as_int)
                    );
                }
            }
        }
    }
}

#[test]
fn builder_repeated_optional_values_agree_on_identity_and_absence() {
    let text = Pattern::parse_ort(
        "(x,limit:tensor[...]|None)=>{a=Clip(x,limit,limit);return Identity(a)}",
    )
    .unwrap();
    let mut p = Pattern::builder();
    let x = p.input("x");
    let limit = p.optional_input("limit");
    let a = p.op("Clip", [x, limit, limit]);
    let y = p.node("Identity", [a]).domain("ai.onnx").output();
    let built = p.finish(y).unwrap();
    for slots in [
        vec![],
        vec![None],
        vec![None, None],
        vec![Some(0), Some(0)],
        vec![Some(0), Some(1)],
        vec![Some(0), None],
        vec![None, Some(0)],
    ] {
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let limits = [input(&mut graph, "low"), input(&mut graph, "high")];
        let inputs = std::iter::once(Some(x))
            .chain(slots.iter().map(|slot| slot.map(|i| limits[i])))
            .collect::<Vec<_>>();
        let (_, values) = op(&mut graph, "Clip", &inputs, 1);
        let (root, outputs) = op(&mut graph, "Identity", &[Some(values[0])], 1);
        graph.set_outputs(outputs);
        let session = MatchSession::new(&graph).unwrap();
        let actual = session.match_at(&built, root, Default::default()).unwrap();
        let expected = session.match_at(&text, root, Default::default()).unwrap();
        assert_eq!(actual.is_some(), expected.is_some(), "{slots:?}");
        if let (Some(actual), Some(expected)) = (actual, expected) {
            assert_eq!(
                actual.value("limit").unwrap(),
                expected.value("limit").unwrap()
            );
        }
    }
}

#[test]
fn builder_control_flow_bodies_are_hygienic_and_cover_complete_graphs() {
    let text = library(
        "pattern Branch(x){y=Identity(x);return y}
         pattern P(c){y=If(c,then_branch=Branch,else_branch=Branch);return y}",
    )
    .unwrap()
    .pattern("P")
    .unwrap();
    let mut body = Pattern::builder();
    let x = body.input("x");
    let y = body.op("Identity", [x]);
    body.capture("y", y);
    let body = body.finish_body([y]).unwrap();
    let mut p = Pattern::builder();
    let c = p.input("c");
    let y = p
        .node("If", [c])
        .attr("then_branch", body.clone())
        .attr("else_branch", body)
        .output();
    p.capture("y", y);
    let built = p.finish(y).unwrap();
    for dead_work in [false, true] {
        let mut graph = Graph::new();
        let condition = input(&mut graph, "cond");
        let outer = input(&mut graph, "outer");
        let (root, outputs) = op(&mut graph, "If", &[Some(condition)], 1);
        for attr in ["then_branch", "else_branch"] {
            let mut body = branch("outer");
            if dead_work && attr == "then_branch" {
                let x = body.node(NodeId(0)).inputs()[0];
                op(&mut body, "Neg", &[x], 1);
            }
            graph
                .node_mut(root)
                .attributes_mut()
                .insert(attr.into(), Attribute::Graph(Box::new(body)));
        }
        graph.set_outputs(outputs);
        let session = MatchSession::new(&graph).unwrap();
        let actual = session.match_at(&built, root, Default::default()).unwrap();
        let expected = session.match_at(&text, root, Default::default()).unwrap();
        assert_eq!(actual.is_some(), expected.is_some());
        assert_eq!(actual.is_some(), !dead_work);
        if let (Some(actual), Some(expected)) = (actual, expected) {
            for scope in ["y.then_branch", "y.else_branch"] {
                let a = actual.instance(scope).unwrap();
                let b = expected.instance(scope).unwrap();
                assert_eq!(a.value("x").unwrap(), b.value("x").unwrap());
                assert_eq!(a.resolve_input("x", &graph).unwrap().id(), outer);
            }
            assert_ne!(
                actual
                    .instance("y.then_branch")
                    .unwrap()
                    .value("x")
                    .unwrap(),
                actual
                    .instance("y.else_branch")
                    .unwrap()
                    .value("x")
                    .unwrap()
            );
        }
    }
    // A Loop body may return its formals (including duplicate SSA identities).
    let mut body = Pattern::builder();
    let [_iter, cond, state] = body.inputs(["iter", "cond", "state"]);
    let body = body.finish_body([cond, state, state]).unwrap();
    let mut p = Pattern::builder();
    let trip = p.optional_input("trip");
    let [cond, state] = p.inputs(["cond", "state"]);
    let [a, b] = p
        .node("Loop", [trip, cond, state])
        .attr("body", body)
        .outputs();
    assert!(p.finish_outputs([a, b]).is_ok());
}

#[test]
fn builder_diagnoses_foreign_handles_duplicates_scopes_and_invalid_definitions() {
    let mut other = Pattern::builder();
    let foreign = other.input("foreign");
    let foreign_attr = other.attribute("alpha", AttributeType::Float);
    let mut p = Pattern::builder();
    let x = p.input("x");
    let y = p
        .node("Add", [x, foreign])
        .attr("alpha", foreign_attr)
        .output();
    let error = p.finish_outputs([y, foreign]).unwrap_err();
    assert_eq!(error.kind, PatternErrorKind::InvalidPattern);
    for context in [
        "operator \"Add\" input 1",
        "attribute \"alpha\"",
        "return 1",
        "another builder/scope",
    ] {
        assert!(error.message.contains(context), "{error}");
    }
    let mut body = Pattern::builder();
    let y = body.op("Identity", [foreign]);
    assert!(
        body.finish_body([y])
            .unwrap_err()
            .message
            .contains("local input")
    );

    for source in [
        "(x)=>{a=Identity(x);return x}",
        "(x)=>{a=Identity(x);b=Neg(x);return a,b}",
        "(x)=>{a=Identity(x);return a,a}",
    ] {
        assert!(Pattern::parse_ort(source).is_err());
    }
    for failure in 0..12 {
        let mut p = Pattern::builder();
        let x = p.input("x");
        let y = p.op("Identity", [x]);
        let expected = match failure {
            0 => {
                p.input("x");
                "duplicate capture"
            }
            1 => {
                p.capture("x", y);
                "duplicate capture"
            }
            2 => {
                p.attribute("x", AttributeType::Int);
                "duplicate capture"
            }
            3 => {
                p.capture("None", y);
                "ASCII identifier"
            }
            4 => {
                p.op("Neg", [x]);
                "does not reach any return"
            }
            5 => {
                return_builder_error(p.finish_outputs([y, y]), "distinct produced");
                continue;
            }
            6 => {
                return_builder_error(p.finish(x), "does not reach any return");
                continue;
            }
            7 => {
                let z = p.op("Neg", [x]);
                return_builder_error(p.finish_outputs([y, z]), "disconnected");
                continue;
            }
            8 => {
                p.node("Split", [y]).outputs::<0>();
                "zero outputs"
            }
            9 => {
                let node = p.node("Identity", [y]);
                drop(node);
                "not completed"
            }
            10 => {
                p.node("Identity", [y])
                    .attr("axis", 1_i64)
                    .attr("axis", 2_i64)
                    .output();
                "duplicated"
            }
            _ => {
                p.node("Identity", [y]).domain("a").domain("b").output();
                "domain is specified twice"
            }
        };
        return_builder_error(p.finish(y), expected);
    }
    let mut p = Pattern::builder();
    let x = p.input("x");
    p.attribute("axis", AttributeType::Int);
    let y = p.op("Identity", [x]);
    return_builder_error(p.finish(y), "attribute capture \"axis\" is unused");
    let mut p = Pattern::builder();
    let x = p.input("x");
    let y = p.op("vendor.Identity", [x]);
    return_builder_error(p.finish(y), ".domain(");
    let mut p = Pattern::builder();
    let x = p.input("x");
    return_builder_error(p.finish(x), "no anchor");

    let foreign_slots = other.slot_sequence("foreign_slots", 0, None);
    let mut p = Pattern::builder();
    let x = p.input("x");
    let out = p
        .node("Identity", [x])
        .or_node("Custom", [Input::Value(x), Input::Sequence(foreign_slots)])
        .output();
    return_builder_error(p.finish(out), "operator \"Custom\" input 1");

    let mut p = Pattern::builder();
    let slots = p.slot_sequence("bad", 3, Some(2));
    let out = p.op("Custom", [slots]);
    return_builder_error(p.finish(out), "maximum 2 below minimum 3");

    let mut p = Pattern::builder();
    let first = p.slot_sequence("first", 0, None);
    let second = p.slot_sequence("second", 0, None);
    let out = p.op("Custom", [first, second]);
    return_builder_error(p.finish(out), "only one variadic segment");

    let mut p = Pattern::builder();
    let x = p.input("x");
    let out = p.alias(x).domain("vendor").output();
    return_builder_error(p.finish(out), "value alternative has no operator domain");

    let mut p = Pattern::builder();
    let x = p.input("x");
    let out = p.alias(x).attr("axis", 1_i64).output();
    return_builder_error(p.finish(out), "value alternative has no attributes");
}

fn return_builder_error(result: Result<Pattern, PatternError>, expected: &str) {
    let error = result.unwrap_err();
    assert_eq!(error.kind, PatternErrorKind::InvalidPattern);
    assert!(error.message.contains(expected), "{error}");
}

#[test]
fn builder_checks_empty_returns_unused_inputs_and_shared_compiler_limits() {
    let mut p = Pattern::builder();
    let x = p.input("x");
    let y = p.op("Identity", [x]);
    p.capture("y", y);
    p.capture("second_name", y);
    return_builder_error(p.finish(y), "already named");

    let p = Pattern::builder();
    return_builder_error(p.finish_outputs([]), "return list is empty");
    let mut p = Pattern::builder();
    p.input("unused");
    let x = p.input("x");
    let y = p.op("Identity", [x]);
    return_builder_error(p.finish(y), "required header parameter is unused");

    let mut p = Pattern::builder();
    let mut y = p.input("x");
    for _ in 0..65 {
        y = p.op("Identity", [y]);
    }
    let error = p.finish(y).unwrap_err();
    assert_eq!(error.kind, PatternErrorKind::BudgetExceeded);
    assert!(error.message.contains("64 plans/nodes"), "{error}");

    for count in [64, 65] {
        let mut p = Pattern::builder();
        let x = p.input("x");
        let mut node = p.node("Identity", [x]);
        for _ in 1..count {
            node = node.or_node("Identity", [x]);
        }
        let out = node.output();
        let result = p.finish(out);
        if count == 64 {
            assert!(result.is_ok());
        } else {
            assert_eq!(result.unwrap_err().kind, PatternErrorKind::BudgetExceeded);
        }
    }

    let mut p = Pattern::builder();
    let x = p.input("x");
    let mut body = p.finish_body([x]).unwrap();
    for depth in 1..=32 {
        let mut p = Pattern::builder();
        let x = p.input("x");
        let y = p.node("Control", [x]).attr("body", body).output();
        let result = p.finish_body([y]);
        if depth == 32 {
            let error = result.unwrap_err();
            assert!(error.message.contains("nesting reaches 32"), "{error}");
            break;
        }
        body = result.unwrap();
    }
}

#[test]
fn native_optional_values_do_not_require_tensor_metadata() {
    let source = "(x:value|None)=>return Maybe(x)";
    assert_eq!(
        Pattern::parse_ort(source).unwrap_err().kind,
        PatternErrorKind::Unsupported
    );
    let text = Pattern::parse_native(source).unwrap();
    let mut p = Pattern::builder();
    let x = p.optional_value("x");
    let out = p.op("Maybe", [x]);
    let built = p.finish(out).unwrap();
    for pattern in [&text, &built] {
        let mut graph = Graph::new();
        let x = graph.create_value(DataType::Undefined, vec![]);
        graph.add_input(x);
        let (root, output) = op(&mut graph, "Maybe", &[Some(x)], 1);
        graph.add_output(output[0]);
        assert!(!graph.value_type_is_known(x));
        let matched = MatchSession::new(&graph)
            .unwrap()
            .match_at(pattern, root, MatchOptions::default())
            .unwrap()
            .unwrap();
        assert_eq!(matched.value("x").unwrap().unwrap().id(), x);
        for inputs in [vec![None], vec![]] {
            let mut node = graph.node(root).clone();
            node.set_inputs(inputs);
            graph.replace_node(root, node);
            let matched = MatchSession::new(&graph)
                .unwrap()
                .match_at(pattern, root, MatchOptions::default())
                .unwrap()
                .unwrap();
            assert!(matched.value("x").unwrap().is_none());
        }
    }
    for invalid in [
        "(x:value[2])=>return Maybe(x)",
        "(x:value<float>)=>return Maybe(x)",
    ] {
        assert_eq!(
            Pattern::parse_native(invalid).unwrap_err().kind,
            PatternErrorKind::InvalidPattern
        );
    }
}

#[test]
fn compiled_chain_uses_arbitrary_ports_and_rolls_back_dead_outputs() {
    let pattern =
        Pattern::operator_chain(&[("", "Split"), ("", "Concat"), ("", "Identity")]).unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (split, parts) = op(&mut graph, "Split", &[Some(x)], 2);
    let mut split_node = graph.node(split).clone();
    split_node.insert_output(1, None);
    graph.replace_node(split, split_node);
    let (concat, joined) = op(
        &mut graph,
        "Concat",
        &[None, Some(x), Some(parts[1]), Some(parts[1])],
        1,
    );
    let (last, out) = op(&mut graph, "Identity", &[Some(joined[0])], 1);
    graph.add_output(out[0]);

    let session = MatchSession::new(&graph).unwrap();
    let anchor = pattern.value_capture("step_0").unwrap();
    assert!(anchor.is_producer_candidate(graph.node(split)));
    assert!(!anchor.is_producer_candidate(graph.node(concat)));
    let textual = Pattern::parse_ort("(x)=>{a=Split(x);return Concat(a)}").unwrap();
    let non_root = textual.value_capture("a").unwrap();
    assert!(non_root.is_producer_candidate(graph.node(split)));
    assert!(!non_root.is_producer_candidate(graph.node(concat)));
    let matched = session
        .match_at(&pattern, split, MatchOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!(matched.nodes(), [split, concat, last]);
    assert_eq!(
        session
            .find_matches(&pattern, MatchOptions::default())
            .unwrap()
            .len(),
        1
    );
    assert_eq!(matched.value("step_0").unwrap().unwrap().id(), parts[1]);
    assert!(
        session
            .match_at(&pattern, split, options(BoundaryPolicy::OrtBoundary))
            .unwrap()
            .is_some()
    );
    assert_eq!(
        session
            .match_at(
                &pattern,
                split,
                MatchOptions {
                    budget: MatchBudget {
                        steps: 0,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .unwrap_err()
            .kind,
        PatternErrorKind::BudgetExceeded
    );

    let (_, escaped) = op(&mut graph, "Identity", &[Some(parts[0])], 1);
    graph.add_output(escaped[0]);
    let session = MatchSession::new(&graph).unwrap();
    assert!(
        session
            .match_at(&pattern, split, MatchOptions::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&pattern, split, options(BoundaryPolicy::OrtBoundary))
            .unwrap()
            .is_none()
    );
}

#[test]
fn compiled_chain_checks_domains_and_terminal_identity() {
    assert!(Pattern::operator_chain(&[]).is_err());
    let pattern = Pattern::operator_chain(&[("", "Neg"), ("com.test", "Copy")]).unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (neg, value) = op(&mut graph, "Neg", &[Some(x)], 1);
    let (copy, out) = op(&mut graph, "Copy", &[Some(value[0])], 1);
    graph.add_output(out[0]);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, neg, MatchOptions::default())
            .unwrap()
            .is_none()
    );
    let mut node = graph.node(copy).clone();
    node.set_domain("com.test");
    graph.replace_node(copy, node);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, neg, MatchOptions::default())
            .unwrap()
            .is_some()
    );
    let mut node = graph.node(copy).clone();
    node.push_output(None);
    graph.replace_node(copy, node);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, neg, MatchOptions::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn bounded_upstream_search_preserves_slots_depth_and_errors() {
    let pattern = Pattern::parse_ort("(x,w)=>return MatMul(x,w)").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let w = input(&mut graph, "w");
    let (matmul, product) = op(&mut graph, "MatMul", &[Some(x), Some(w)], 1);
    let (_, split) = op(&mut graph, "Split", &[Some(product[0])], 2);
    let (_, added) = op(&mut graph, "Add", &[Some(x), Some(split[1])], 1);
    graph.set_outputs(vec![added[0]]);
    let session = MatchSession::new(&graph).unwrap();
    let options = MatchOptions::default();
    assert!(
        session
            .match_upstream(&pattern, split[1], 0, 1, options)
            .unwrap()
            .is_none()
    );
    let matched = session
        .match_upstream(&pattern, split[1], 0, 2, options)
        .unwrap()
        .unwrap();
    assert_eq!(matched.nodes(), [matmul]);
    assert_eq!(matched.value("x").unwrap().unwrap().id(), x);
    assert!(
        session
            .match_upstream(&pattern, added[0], 0, 12, options)
            .unwrap()
            .is_none()
    );
    assert!(
        session
            .match_upstream(&pattern, added[0], 1, 12, options)
            .unwrap()
            .is_none()
    );
    let mut exhausted = options;
    exhausted.budget.steps = 0;
    assert_eq!(
        session
            .match_upstream(&pattern, split[1], 0, 12, exhausted)
            .unwrap_err()
            .kind,
        PatternErrorKind::BudgetExceeded
    );
    assert_eq!(
        session
            .match_upstream(&pattern, ValueId(u32::MAX), 0, 12, options)
            .unwrap_err()
            .kind,
        PatternErrorKind::InvalidGraph
    );
}

#[test]
fn anonymous_calls_have_independent_attribute_and_dimension_scopes() {
    for body in [
        "return act(x), act(y)",
        "root=act(x);return root,act(y)",
        "_,a=pair(x);_,b=pair(y);return a,b",
    ] {
        let source = format!(
            "pattern act(x:float[N])->(y:float[N]) {{y=LeakyRelu(x,alpha=alpha);return y}}
             pattern pair(x:float[N]) {{a=act(x);b=Identity(a);return a,b}}
             pattern P(x,y)->(left,right) {{{body}}}"
        );
        let pattern = library(&source).unwrap().graph_pattern("P").unwrap();
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let y = input(&mut graph, "y");
        graph.value_mut(y).set_shape(vec![3.into()]);
        let mut returned = Vec::new();
        for (value, alpha) in [(x, 0.1), (y, 0.2)] {
            let (node, values) = op(&mut graph, "LeakyRelu", &[Some(value)], 1);
            graph
                .node_mut(node)
                .attributes_mut()
                .insert("alpha".into(), Attribute::Float(alpha));
            let value_shape = graph.value(value).shape().to_vec();
            graph.value_mut(values[0]).set_shape(value_shape.clone());
            let result = if body.contains("pair(") {
                let (_, output) = op(&mut graph, "Identity", &[Some(values[0])], 1);
                graph.value_mut(output[0]).set_shape(value_shape);
                output[0]
            } else {
                values[0]
            };
            returned.push(result);
        }
        graph.set_outputs(returned);
        assert!(
            MatchSession::new(&graph)
                .unwrap()
                .match_graph(&pattern, Default::default())
                .unwrap()
                .is_some(),
            "{body}"
        );
    }
}

#[test]
fn pinned_interfaces_anonymous_alternatives_and_hygienic_scopes() {
    let fixture = include_str!("fixtures/patterns/interfaces.ortpattern");
    for call in ["Forms", "(first | second)"] {
        let source = format!(
            "{fixture}\npattern P(x,z) {{ a={call}(x); b={call}(z); return Add(a.y,b.y) }}"
        );
        let pattern = library(&source).unwrap().pattern("P").unwrap();
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let z = input(&mut graph, "z");
        graph.value_mut(z).set_shape(vec![3.into()]);
        let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
        let (_, b) = op(&mut graph, "Identity", &[Some(z)], 1);
        graph.value_mut(b[0]).set_shape(vec![3.into()]);
        let (root, outputs) = op(&mut graph, "Add", &[Some(a[0]), Some(b[0])], 1);
        graph.set_outputs(outputs);
        let mut attempts = 0;
        MatchSession::new(&graph)
            .unwrap()
            .visit_at(&pattern, root, Default::default(), |matched| {
                attempts += 1;
                assert_eq!(matched.value("a.y")?.unwrap().id(), a[0]);
                assert_eq!(matched.instance("b")?.value("local")?.unwrap().id(), b[0]);
                assert_eq!(matched.dimension("a.N")?, Some(&DimensionValue::Static(2)));
                assert_eq!(matched.dimension("b.N")?, Some(&DimensionValue::Static(3)));
                Ok(true)
            })
            .unwrap();
        assert_eq!(attempts, 4);
    }
}

#[test]
fn pinned_legacy_ports_aliases_and_implicit_results() {
    let library = library(include_str!("fixtures/patterns/legacy_ports.ortpattern")).unwrap();
    assert!(library.pattern("identity").is_err());
    assert!(library.pattern("mixed").is_err());
    for entry in ["entry", "use_identity", "use_implicit", "use_mixed"] {
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let a = if entry == "use_identity" {
            x
        } else {
            op(&mut graph, "Identity", &[Some(x)], 1).1[0]
        };
        let (root, output) = if entry == "use_mixed" {
            op(&mut graph, "Add", &[Some(x), Some(a)], 1)
        } else {
            op(&mut graph, "Identity", &[Some(a)], 1)
        };
        graph.set_outputs(output);
        if entry == "use_identity" {
            let anonymous = Pattern::parse_ort("(output)=>return Identity(output)").unwrap();
            let matched = MatchSession::new(&graph)
                .unwrap()
                .match_at(&anonymous, root, Default::default())
                .unwrap()
                .unwrap();
            assert_eq!(matched.value("output").unwrap().unwrap().id(), x);
        }
        assert!(
            MatchSession::new(&graph)
                .unwrap()
                .match_at(&library.pattern(entry).unwrap(), root, Default::default())
                .unwrap()
                .is_some(),
            "{entry}"
        );
    }
}

#[test]
fn legacy_multi_result_instance_preserves_port_order_and_identity() {
    let source = r"
        interface Pair(x) -> (left,right)
        pattern pair implements Pair { a,b=Split(x);return (right=b,left=a) }
        pattern P(x) { p=pair(x);return Add(p.left,p.right) }
    ";
    let pattern = library(source).unwrap().pattern("P").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, values) = op(&mut graph, "Split", &[Some(x)], 2);
    let (root, outputs) = op(&mut graph, "Add", &[Some(values[0]), Some(values[1])], 1);
    graph.set_outputs(outputs);
    let found = MatchSession::new(&graph)
        .unwrap()
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(found.value("p.left").unwrap().unwrap().id(), values[0]);
    assert_eq!(found.value("p.right").unwrap().unwrap().id(), values[1]);
    assert!(found.value("p").is_err());
    // Pinned Parse orders explicit interface mappings by label; an ordinary
    // output signature still consumes returned values positionally.
    let ordinary = source.replace(
        "pattern pair implements Pair",
        "pattern pair(x) -> (left,right)",
    );
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(
                &library(&ordinary).unwrap().pattern("P").unwrap(),
                root,
                Default::default()
            )
            .unwrap()
            .is_none()
    );
    let incorrect = source.replace("Add(p.left,p.right)", "Add(p.left,p.left)");
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(
                &library(&incorrect).unwrap().pattern("P").unwrap(),
                root,
                Default::default()
            )
            .unwrap()
            .is_none()
    );
    for body in [
        "return Identity(p)",
        "p=Identity(x);return Add(p.left,p.right)",
    ] {
        let invalid = source.replace("return Add(p.left,p.right)", body);
        assert!(library(&invalid).is_err(), "{invalid}");
    }
}

#[test]
fn discovered_inputs_and_attributes_are_not_callable_ports() {
    let source = r"
        interface Unary(x:float[N]) -> (y:float[N])
        pattern scale implements Unary: (alpha:float[N],axis:int) -> {
            v=Mul(x,alpha); y=Softmax(v,axis=axis);return y
        }
        pattern P(x,z) { a=scale(x);b=scale(z);return Add(a.y,b.y) }
    ";
    let pattern = library(source).unwrap().pattern("P").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let z = input(&mut graph, "z");
    let alpha = input(&mut graph, "alpha");
    let beta = input(&mut graph, "beta");
    let (_, a) = op(&mut graph, "Mul", &[Some(x), Some(alpha)], 1);
    let (a_node, a) = op(&mut graph, "Softmax", &[Some(a[0])], 1);
    graph
        .node_mut(a_node)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(0));
    let (_, b) = op(&mut graph, "Mul", &[Some(z), Some(beta)], 1);
    let (b_node, b) = op(&mut graph, "Softmax", &[Some(b[0])], 1);
    graph
        .node_mut(b_node)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(1));
    let (root, output) = op(&mut graph, "Add", &[Some(a[0]), Some(b[0])], 1);
    graph.set_outputs(output);
    let found = MatchSession::new(&graph)
        .unwrap()
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(found.value("a.alpha").unwrap().unwrap().id(), alpha);
    assert_eq!(found.value("b.alpha").unwrap().unwrap().id(), beta);
    assert!(matches!(
        found.attribute("a.axis").unwrap(),
        Some(Attribute::Int(0))
    ));
    assert!(matches!(
        found.attribute("b.axis").unwrap(),
        Some(Attribute::Int(1))
    ));
    assert!(library(&source.replace("a=scale(x)", "a=scale(x,x,x)")).is_err());
}

#[test]
fn interface_alias_outputs_and_required_callee_inputs_cannot_bind_absence() {
    let source = r"
        interface I(v:float | None) -> (y)
        pattern P implements I {return (y=v)}
        pattern Alias=P
        pattern Wrapped implements I {p=Alias(v);return (y=p.y)}
        pattern Entry(x,v:float | None) {p=P(v);return Clip(x,p.y)}
        pattern Nested(x,v:float | None) {p=Wrapped(v);return Clip(x,p.y)}
        pattern required(v) {return (y=v)}
        pattern Required(x,v:float | None) {p=required(v);return Clip(x,p.y)}
    ";
    let library = library(source).unwrap();
    for entry in ["Entry", "Nested", "Required"] {
        for scenario in 0..3 {
            let mut graph = Graph::new();
            let x = input(&mut graph, "x");
            let mut inputs = vec![Some(x)];
            if scenario == 1 {
                inputs.push(None);
            }
            if scenario == 2 {
                let min = input(&mut graph, "min");
                graph.value_mut(min).set_shape(Vec::new());
                inputs.push(Some(min));
            }
            let (root, output) = op(&mut graph, "Clip", &inputs, 1);
            graph.set_outputs(output);
            let found = MatchSession::new(&graph)
                .unwrap()
                .match_at(&library.pattern(entry).unwrap(), root, Default::default())
                .unwrap();
            assert_eq!(found.is_some(), scenario == 2, "{entry}/{scenario}");
        }
    }
}

#[test]
fn library_contract_errors_are_construction_errors_not_nonmatches() {
    for source in [
        "interface I(x)->(y) pattern P(x){a=I(x);return a.y}",
        "pattern P implements Missing {return (y=x)}",
        "interface I(x)->(y) pattern P implements I {a=Identity(x);return (wrong=a)}",
        "interface I(x)->(y) pattern P implements I {a=Identity(x);return (y=a,y=a)}",
        "interface I(x)->(x)",
        "interface I(x:float[x])->(y)",
        "interface I(x)->(y:float|None)",
        "interface I(x,alpha:float)->(y) pattern P implements I {y=LeakyRelu(x,alpha=alpha);return y}",
        "interface I(x)->(y) interface J(x)->(y) pattern P implements I {y=Identity(x);return y} pattern Q implements J {y=Identity(x);return y} pattern Forms=P|Q",
        "pattern P(x){return Identity(x)} pattern Forms=P|P",
        "pattern Pair(x){a,b=Split(x);return a,b} pattern P(x){p:float=Pair(x);return Add(p.a,p.b)}",
        "pattern Pair(x){a,b=Split(x);return a,b} pattern P(x:float[p]){p=Pair(x);return Add(p.a,p.b)}",
        "interface I(x)->(y) pattern P implements I:(unused:float[])->{y=Identity(x);return y}",
        "pattern P(x)->(x){return x}",
        "pattern A(x){y:float[N]=Identity(x);return y} pattern B(x){y:float[M]=Identity(x);return y} pattern Forms=A|B",
    ] {
        assert!(library(source).is_err(), "{source}");
    }
    let error = library("pattern P(x){return Add(x,Identity(x))}").unwrap_err();
    assert_eq!(error.kind, PatternErrorKind::Unsupported);
    assert!(error.message.contains("assign each call"));
    let error = library(
        r"
        pattern A(x)->(y:float[N]){y=Identity(x);return y}
        pattern B(x)->(y:float[M]){y=Identity(x);return y}
        pattern P(x){p=A(x)|B(x);return Identity(p)}
    ",
    )
    .unwrap_err();
    assert!(error.message.contains("incompatible result annotations"));
    assert!(
        library(
            r"
        pattern A(x:float[])->(y:float[]){y=Identity(x);return y}
        pattern B(x:float[...])->(y:float[...]){y=Identity(x);return y}
        pattern Forms=A|B
    "
        )
        .is_ok()
    );
}

#[test]
fn inferred_results_do_not_add_constraints_from_other_alternatives() {
    // Pinned InferredExpressionOutputsAllowUnconstrainedBranches expectations.
    for branches in ["x | Identity(x)", "Identity(x) | x"] {
        let source = format!(
            r"
            pattern Symbolic(x:float[M]) {{ y={branches};return y }}
            pattern Nested(x) {{ y=Symbolic(x);return y }}
            pattern Entry(x) {{ y=Nested(x);return Sigmoid(y) }}
        "
        );
        let pattern = library(&source).unwrap().pattern("Entry").unwrap();
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let anonymous = graph.create_symbol(None);
        graph
            .value_mut(x)
            .set_shape(vec![onnx_runtime_ir::Dim::Symbolic(anonymous)]);
        let (_, y) = op(&mut graph, "Identity", &[Some(x)], 1);
        graph
            .value_mut(y[0])
            .set_shape(vec![onnx_runtime_ir::Dim::Symbolic(anonymous)]);
        let (root, output) = op(&mut graph, "Sigmoid", &[Some(y[0])], 1);
        graph.set_outputs(output);
        let mut count = 0;
        MatchSession::new(&graph)
            .unwrap()
            .visit_at(&pattern, root, Default::default(), |matched| {
                assert_eq!(matched.dimension("y.y.M")?, None);
                count += 1;
                Ok(true)
            })
            .unwrap();
        assert_eq!(count, 2);
    }
}

#[test]
fn annotation_search_order_survives_reordered_and_aliased_calls() {
    // Pinned AnnotationPrioritySurvivesReorderedAndAliasedCalls expectations.
    let source = r"
        pattern F(x:float[M,_]|float[_,M],z:float[_,M]|float[M,_]) {
            y=CastLike(x,z);return y
        }
        pattern Reordered(v,w) {p=F(w,v);return p.y}
        pattern Aliased(v) {p=F(v,v);return p.y}
        pattern Alias=F
        pattern Nested(v,w) {p=Alias(w,v);return p.y}
    ";
    let library = library(source).unwrap();
    for entry in ["F", "Reordered", "Aliased", "Nested"] {
        let mut graph = Graph::new();
        let v = input(&mut graph, "v");
        graph.value_mut(v).set_shape(vec![2.into(), 3.into()]);
        let w = if entry == "Aliased" {
            v
        } else {
            let w = input(&mut graph, "w");
            graph.value_mut(w).set_shape(vec![2.into(), 3.into()]);
            w
        };
        let (root, output) = op(&mut graph, "CastLike", &[Some(w), Some(v)], 1);
        graph.set_outputs(output);
        let matched = MatchSession::new(&graph)
            .unwrap()
            .match_at(&library.pattern(entry).unwrap(), root, Default::default())
            .unwrap()
            .unwrap();
        assert_eq!(
            matched
                .dimension(if entry == "F" { "M" } else { "p.M" })
                .unwrap(),
            Some(&DimensionValue::Static(2)),
            "{entry}"
        );
    }
}

#[test]
fn ort_boundary_keeps_anonymous_call_inputs_outside_the_footprint() {
    let pattern = library(
        r"
        pattern Copy(x){return Identity(x)}
        pattern P(x){a=Identity(x);b=Copy(_);return Add(a,b)}
    ",
    )
    .unwrap()
    .pattern("P")
    .unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
    let (_, b) = op(&mut graph, "Identity", &[Some(a[0])], 1);
    let (root, output) = op(&mut graph, "Add", &[Some(a[0]), Some(b[0])], 1);
    graph.set_outputs(output);
    let session = MatchSession::new(&graph).unwrap();
    assert!(
        session
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&pattern, root, options(BoundaryPolicy::OrtBoundary))
            .unwrap()
            .is_none()
    );
}

#[test]
fn qdq_shared_output_is_structural_not_deletion_safe() {
    let pattern = Pattern::parse_ort(
        "(x,w,s,z : tensor[...] | None)=>{d=DequantizeLinear(w,s,z);return MatMul(x,d)}",
    )
    .unwrap();
    let key = pattern.value_capture("w").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let w = input(&mut graph, "w");
    let s = input(&mut graph, "s");
    let (_, d) = op(&mut graph, "DequantizeLinear", &[Some(w), Some(s)], 1);
    let (root, y) = op(&mut graph, "MatMul", &[Some(x), Some(d[0])], 1);
    op(&mut graph, "Identity", &[Some(d[0])], 1);
    graph.set_outputs(y);
    let session = MatchSession::new(&graph).unwrap();
    let found = session
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(found.captured(&key).unwrap().unwrap().id(), w);
    assert!(found.value("z").unwrap().is_none());
    assert!(
        session
            .match_at(&pattern, root, options(BoundaryPolicy::OrtBoundary))
            .unwrap()
            .is_none()
    );
    let wrong = Pattern::parse_ort("(x)=>return Identity(x)")
        .unwrap()
        .value_capture("x")
        .unwrap();
    assert_eq!(
        found.captured(&wrong).unwrap_err().kind,
        PatternErrorKind::InvalidCapture
    );
}

#[test]
fn absent_slots_present_wildcards_repeated_optional_and_exact_arity() {
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (missing, _) = op(&mut graph, "Clip", &[Some(x), None], 1);
    let (mixed, _) = op(&mut graph, "Clip", &[Some(x), None, Some(x)], 1);
    let (repeated, _) = op(&mut graph, "Clip", &[Some(x), Some(x), Some(x)], 1);
    let absent = Pattern::parse_ort("(x)=>return Clip(x,None,None)").unwrap();
    let repeated_pattern =
        Pattern::parse_ort("(x,v:tensor[...]|None)=>return Clip(x,v,v)").unwrap();
    let present = Pattern::parse_ort("(x)=>return Clip(x,_,_)").unwrap();
    let short = Pattern::parse_ort("(x)=>return Clip(x)").unwrap();
    let session = MatchSession::new(&graph).unwrap();
    assert!(
        session
            .match_at(&absent, missing, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&absent, mixed, Default::default())
            .unwrap()
            .is_none()
    );
    assert!(
        session
            .match_at(&repeated_pattern, missing, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&repeated_pattern, mixed, Default::default())
            .unwrap()
            .is_none()
    );
    assert!(
        session
            .match_at(&present, mixed, Default::default())
            .unwrap()
            .is_none()
    );
    assert!(
        session
            .match_at(&present, repeated, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&short, missing, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn absent_output_slots_are_distinct_from_present_wildcards() {
    let absent =
        Pattern::parse_ort("(x)=>{y,None=Dropout(x);return y}").expect("absent output pattern");
    let present =
        Pattern::parse_ort("(x)=>{y,_=Dropout(x);return y}").expect("present output pattern");

    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let y = graph.create_value(DataType::Float32, vec![2.into()]);
    let root = graph.insert_node(Node::new_with_output_slots(
        NodeId(0),
        "Dropout",
        vec![Some(x)],
        vec![Some(y), None],
    ));
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&absent, root, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&present, root, Default::default())
            .unwrap()
            .is_none()
    );

    let mask = graph.create_value(DataType::Bool, vec![2.into()]);
    graph.replace_node(
        root,
        Node::new(NodeId(0), "Dropout", vec![Some(x)], vec![y, mask]),
    );
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&absent, root, Default::default())
            .unwrap()
            .is_none()
    );
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&present, root, Default::default())
            .unwrap()
            .is_some()
    );
}

#[test]
fn literal_ort_alternative_fixture_and_predicate_rollback() {
    // ORT Pattern_Rewriter.md, "Matching alternatives at one root", pinned in
    // docs/architecture/IR_PATTERNS.md. Independently constructed IR fixture.
    let library = library(include_str!("fixtures/patterns/alternatives.ortpattern")).unwrap();
    let pattern = library.pattern("E").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, identity) = op(&mut graph, "Identity", &[Some(x)], 1);
    let (root, _) = op(&mut graph, "Sigmoid", &[Some(identity[0])], 1);
    let session = MatchSession::new(&graph).unwrap();
    let mut seen = Vec::new();
    session
        .visit_at(&pattern, root, Default::default(), |m| {
            seen.push((m.selected_alternative(), m.value("x")?.unwrap().id()));
            Ok(true)
        })
        .unwrap();
    assert_eq!(seen, [(0, x), (1, identity[0])]);
    let accepted = session
        .match_at_where(&pattern, root, Default::default(), |m| {
            Ok(m.selected_alternative() == 1)
        })
        .unwrap()
        .unwrap();
    assert_eq!(accepted.value("x").unwrap().unwrap().id(), identity[0]);
    let error = session
        .match_at_where(&pattern, root, Default::default(), |_| {
            Err(PatternError::predicate(
                "test predicate needs metadata; supply its facts",
            ))
        })
        .unwrap_err();
    assert_eq!(error.kind, PatternErrorKind::Predicate);
}

#[test]
fn composition_is_hygienic_and_required_formals_do_not_become_optional() {
    let compiled = library(
        "
        pattern Copy(x){y=Identity(x);return y}
        pattern Pair(x,z){a=Copy(x);b=Copy(z);return Add(a,b)}
    ",
    )
    .unwrap();
    let pattern = compiled.pattern("Pair").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let z = input(&mut graph, "z");
    let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
    let (_, b) = op(&mut graph, "Identity", &[Some(z)], 1);
    let (root, _) = op(&mut graph, "Add", &[Some(a[0]), Some(b[0])], 1);
    let session = MatchSession::new(&graph).unwrap();
    let matched = session
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(
        matched
            .instance("a")
            .unwrap()
            .value("x")
            .unwrap()
            .unwrap()
            .id(),
        x
    );
    assert_eq!(
        matched
            .instance("b")
            .unwrap()
            .value("x")
            .unwrap()
            .unwrap()
            .id(),
        z
    );
    let optional = library(
        "pattern P(x){y=Identity(x);return y} pattern Q(x:tensor[...]|None){y=P(x);return y}",
    )
    .unwrap()
    .pattern("Q")
    .unwrap();
    let mut absent_graph = Graph::new();
    let (root, _) = op(&mut absent_graph, "Identity", &[None], 1);
    assert!(
        MatchSession::new(&absent_graph)
            .unwrap()
            .match_at(&optional, root, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn multioutput_identity_and_connected_multi_sink_enumeration() {
    let pattern = Pattern::parse_ort("(x)=>{a,b=Split(x,axis=0);return Sub(a,b)}").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (split, outputs) = op(&mut graph, "Split", &[Some(x)], 2);
    graph
        .node_mut(split)
        .attributes_mut()
        .insert("axis".into(), Attribute::Int(0));
    let (good, _) = op(&mut graph, "Sub", &[Some(outputs[0]), Some(outputs[1])], 1);
    let (bad, _) = op(&mut graph, "Sub", &[Some(outputs[0]), Some(outputs[0])], 1);
    let session = MatchSession::new(&graph).unwrap();
    assert!(
        session
            .match_at(&pattern, good, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&pattern, bad, Default::default())
            .unwrap()
            .is_none()
    );
    let sinks =
        Pattern::parse_ort("(x)=>{c=Identity(x);state=Neg(c);y=Abs(c);return y,state}").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, c) = op(&mut graph, "Identity", &[Some(x)], 1);
    let (neg1, _) = op(&mut graph, "Neg", &[Some(c[0])], 1);
    let (neg2, _) = op(&mut graph, "Neg", &[Some(c[0])], 1);
    let (root, _) = op(&mut graph, "Abs", &[Some(c[0])], 1);
    let found = MatchSession::new(&graph)
        .unwrap()
        .find_matches(&sinks, Default::default())
        .unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found[0].nodes(), &[NodeId(0), neg1, root]);
    assert_eq!(found[1].nodes(), &[NodeId(0), neg2, root]);
}

#[test]
fn distinct_pattern_operators_cannot_alias_one_model_node() {
    let pattern = Pattern::parse_ort("(x)=>{a=Identity(x);b=Identity(x);return Add(a,b)}").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
    let (root, _) = op(&mut graph, "Add", &[Some(a[0]), Some(a[0])], 1);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn attributes_optional_presence_types_and_repeated_values() {
    let pattern =
        Pattern::parse_ort("(x,p:ints|None)=>{a=Transpose(x,perm=p);return Transpose(a,perm=p)}")
            .unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (first, a) = op(&mut graph, "Transpose", &[Some(x)], 1);
    let (root, _) = op(&mut graph, "Transpose", &[Some(a[0])], 1);
    {
        let session = MatchSession::new(&graph).unwrap();
        let found = session
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .unwrap();
        assert!(found.attribute("p").unwrap().is_none());
    }
    graph
        .node_mut(first)
        .attributes_mut()
        .insert("perm".into(), Attribute::Ints(vec![0]));
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("perm".into(), Attribute::Ints(vec![0]));
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_some()
    );
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("perm".into(), Attribute::Int(0));
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn global_type_alternative_search_repeated_unknown_dimensions_and_unknown_rank() {
    let pattern =
        Pattern::parse_ort("(x:float[M]|float[_,M],y:float[M])=>return Add(x,y)").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let y = input(&mut graph, "y");
    graph.value_mut(x).set_shape(vec![3.into(), 2.into()]);
    let (root, _) = op(&mut graph, "Add", &[Some(x), Some(y)], 1);
    {
        let session = MatchSession::new(&graph).unwrap();
        let matched = session
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .unwrap();
        assert_eq!(
            matched.dimension("M").unwrap(),
            Some(&DimensionValue::Static(2))
        );
    }
    let symbol = graph.create_symbol(None);
    graph.value_mut(y).set_shape(vec![symbol.into()]);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
    let singleton = Pattern::parse_ort("(x:float[_,N])=>return Identity(x)").unwrap();
    graph.value_mut(x).set_shape(vec![2.into(), symbol.into()]);
    let (id, _) = op(&mut graph, "Identity", &[Some(x)], 1);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&singleton, id, Default::default())
            .unwrap()
            .unwrap()
            .dimension("N")
            .unwrap()
            .is_none()
    );
    graph.mark_value_shape_unknown(x);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&singleton, id, Default::default())
            .unwrap()
            .is_none()
    );
    let any_rank = Pattern::parse_ort("(x:float[])=>return Identity(x)").unwrap();
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&any_rank, id, Default::default())
            .unwrap()
            .is_some()
    );
}

#[test]
fn constants_preserve_dtype_rank_immutability_and_storage_errors() {
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let constant = graph.create_value(DataType::Int64, vec![]);
    graph.set_initializer(
        constant,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 3i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let (root, _) = op(&mut graph, "Add", &[Some(x), Some(constant)], 1);
    for (text, expected) in [
        ("(x)=>return Add(x,3)", true),
        ("(x)=>return Add(x,3.0)", false),
        ("(x)=>return Add(x,[3])", false),
    ] {
        let pattern = Pattern::parse_ort(text).unwrap();
        assert_eq!(
            MatchSession::new(&graph)
                .unwrap()
                .match_at(&pattern, root, Default::default())
                .unwrap()
                .is_some(),
            expected
        );
    }
    let pattern = Pattern::parse_ort("(x)=>return Add(x,3)").unwrap();
    graph.set_inputs(vec![x, constant]);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
    graph.set_inputs(vec![x]);
    graph.set_initializer(
        constant,
        WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![], vec![1]).into()),
    );
    assert_eq!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap_err()
            .kind,
        PatternErrorKind::InvalidGraph
    );
}

#[test]
fn unresolved_initializer_is_local_but_cannot_prove_a_literal_until_bound() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let x = graph.create_named_value("x", DataType::Int64, vec![]);
    graph.add_input(x);
    let constant = graph.create_named_value("local", DataType::Int64, vec![]);
    graph.set_initializer(
        constant,
        WeightRef::Unresolved {
            dtype: DataType::Int64,
            dims: vec![],
        },
    );
    let output = graph.create_value(DataType::Int64, vec![]);
    let root = graph.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(x), Some(constant)],
        vec![output],
    ));
    graph.add_output(output);
    graph.validate().unwrap();
    assert!(graph.is_constant_initializer(constant));
    assert!(graph.required_outer_names().is_empty());
    let pattern = Pattern::parse_ort("(x)=>return Add(x,3)").unwrap();
    let error = MatchSession::new(&graph)
        .unwrap()
        .match_at(&pattern, root, Default::default())
        .unwrap_err();
    assert_eq!(error.kind, PatternErrorKind::MissingMetadata);
    assert!(
        error.message.contains("bind real initializer bytes"),
        "{error}"
    );
    graph.set_initializer(
        constant,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 3i64.to_le_bytes().to_vec()).into(),
        ),
    );
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_some()
    );
}

fn branch(name: &str) -> Graph {
    let mut graph = Graph::new();
    let capture = graph.create_value(DataType::Float32, vec![2.into()]);
    graph.value_mut(capture).set_name(Some(name.into()));
    let (_, output) = op(&mut graph, "Identity", &[Some(capture)], 1);
    graph.set_outputs(output);
    graph
}

#[test]
fn unresolved_body_initializer_shadows_same_named_ancestor_without_escaping() {
    let library = library(
        "pattern Branch(x){y=Identity(x);return y}
pattern Conditional(c){y=If(c,then_branch=Branch,else_branch=Branch);return y}",
    )
    .unwrap();
    let pattern = library.pattern("Conditional").unwrap();
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 24);
    let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
    graph.add_input(condition);
    let outer = input(&mut graph, "bank");
    let (root, outputs) = op(&mut graph, "If", &[Some(condition)], 1);
    let mut local = branch("bank");
    let local_value = local.node(NodeId(0)).inputs()[0].unwrap();
    local.set_initializer(
        local_value,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims: vec![2],
        },
    );
    let otherwise = branch("bank");
    for (name, body) in [("then_branch", local), ("else_branch", otherwise)] {
        graph
            .node_mut(root)
            .attributes_mut()
            .insert(name.into(), Attribute::Graph(Box::new(body.clone())));
        graph.set_subgraph(root, name, body);
    }
    graph.set_outputs(outputs);
    assert_eq!(graph.captured_inputs_by_node()[&root], [outer]);
    let session = MatchSession::new(&graph).unwrap();
    let matched = session
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    let error = matched
        .instance("y.then_branch")
        .unwrap()
        .resolve_input("x", &graph)
        .unwrap_err();
    assert!(error.message.contains("local to this body"), "{error}");
    assert_eq!(
        matched
            .instance("y.else_branch")
            .unwrap()
            .resolve_input("x", &graph)
            .unwrap()
            .id(),
        outer
    );
}

#[test]
fn graph_attributes_have_independent_scopes_and_explicit_origin_resolution() {
    let library = library(
        "
        pattern Branch(x:float[N]){y=Identity(x);return y}
        pattern Conditional(c){y=If(c,then_branch=Branch,else_branch=Branch);return y}
    ",
    )
    .unwrap();
    let pattern = library.pattern("Conditional").unwrap();
    let mut graph = Graph::new();
    let condition = input(&mut graph, "cond");
    let outer = input(&mut graph, "outer");
    let (root, _) = op(&mut graph, "If", &[Some(condition)], 1);
    graph.node_mut(root).attributes_mut().insert(
        "then_branch".into(),
        Attribute::Graph(Box::new(branch("outer"))),
    );
    graph.node_mut(root).attributes_mut().insert(
        "else_branch".into(),
        Attribute::Graph(Box::new(branch("outer"))),
    );
    let session = MatchSession::new(&graph).unwrap();
    let matched = session
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    let then = matched.instance("y.then_branch").unwrap();
    let otherwise = matched.instance("y.else_branch").unwrap();
    assert_ne!(then.value("x").unwrap(), otherwise.value("x").unwrap());
    assert_eq!(then.resolve_input("x", &graph).unwrap().id(), outer);
    assert_eq!(otherwise.resolve_input("x", &graph).unwrap().id(), outer);
    assert_eq!(
        then.dimension("N").unwrap(),
        Some(&DimensionValue::Static(2))
    );
}

#[test]
fn whole_graph_formals_passthrough_and_dead_work() {
    let library = library("pattern Body(iter,cond,state){return cond,state}").unwrap();
    let body = library.graph_pattern("Body").unwrap();
    assert!(library.pattern("Body").is_err());
    let mut graph = Graph::new();
    input(&mut graph, "iter");
    let cond = input(&mut graph, "cond");
    let state = input(&mut graph, "state");
    graph.set_outputs(vec![cond, state]);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_graph(&body, Default::default())
            .unwrap()
            .is_some()
    );
    op(&mut graph, "Neg", &[Some(state)], 1);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_graph(&body, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn invalid_ir_diagnostics_and_budgets_are_not_nonmatches() {
    let pattern = Pattern::parse_ort("(x)=>return Identity(x)").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (root, _) = op(&mut graph, "Identity", &[Some(x)], 1);
    let session = MatchSession::new(&graph).unwrap();
    let options = MatchOptions {
        budget: MatchBudget {
            steps: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    assert_eq!(
        session.match_at(&pattern, root, options).unwrap_err().kind,
        PatternErrorKind::BudgetExceeded
    );
    assert_eq!(
        session
            .match_at(&pattern, NodeId(999), Default::default())
            .unwrap_err()
            .kind,
        PatternErrorKind::InvalidGraph
    );
    let bad_root = graph
        .node(root)
        .clone()
        .with_inputs(vec![Some(ValueId(999))]);
    graph.replace_node(root, bad_root);
    assert_eq!(
        MatchSession::new(&graph).err().unwrap().kind,
        PatternErrorKind::InvalidGraph
    );
    for source in [
        "(x)=>return Identity(unknown)",
        "(x)=>{a=Identity(x);a=Neg(a);return a}",
        "(x)=>return Add(x,[1,2.0])",
        "(x)=>return Add(x,1e99)",
    ] {
        let error = Pattern::parse_ort(source).unwrap_err();
        assert!(!error.message.is_empty());
        assert!(error.span.start <= error.span.end);
    }
    assert!(library("pattern A(x){y=B(x);return y} pattern B(x){y=A(x);return y}").is_err());
}

// Fuzz regressions (crates/onnx-runtime-ir/fuzz): each input once panicked or
// overflowed the stack instead of returning a diagnostic.
#[test]
fn malformed_sources_return_diagnostics_with_char_aligned_spans() {
    let deep_list = format!(
        "(x)=>return Clip(x,{}{})",
        "[".repeat(30_000),
        "]".repeat(30_000)
    );
    let cases = [
        (
            "(x:fl\u{FFFD}oat)=>return Identity(x)",
            PatternErrorKind::Syntax,
        ),
        (
            "(x:tensor[\"\"])=>return Identity(x)",
            PatternErrorKind::Unsupported,
        ),
        ("(x)=>return Clip(x,[\"\"])", PatternErrorKind::Unsupported),
        ("(x)=>return Clip(x,[[1]])", PatternErrorKind::Unsupported),
        (deep_list.as_str(), PatternErrorKind::Unsupported),
    ];
    for (source, kind) in cases {
        for error in [
            Pattern::parse_ort(source).unwrap_err(),
            Pattern::parse_native(source).unwrap_err(),
        ] {
            assert_eq!(error.kind, kind, "{source:.80}: {error}");
            let span = error.span.start..error.span.end;
            assert!(source.get(span).is_some(), "{source:.80}: {error}");
        }
    }
}

#[test]
fn native_sequences_preserve_order_absence_bounds_and_repeated_identity() {
    let pattern = Pattern::parse_native(
        "(head, xs:slots[0:3], tail)=>{a=Custom(head,...xs,tail);return Custom(a,...xs,tail)}",
    )
    .unwrap();
    assert!(Pattern::parse_ort("(xs:values[0:*])=>return Concat(...xs)").is_err());
    assert!(
        Pattern::parse_native("(xs:slots[0:*],ys:slots[0:*])=>return Add(...xs,...ys)").is_err()
    );
    let mut graph = Graph::new();
    let head = input(&mut graph, "head");
    let tail = input(&mut graph, "tail");
    let (_, a) = op(
        &mut graph,
        "Custom",
        &[Some(head), None, Some(head), Some(tail)],
        1,
    );
    let (root, _) = op(
        &mut graph,
        "Custom",
        &[Some(a[0]), None, Some(head), Some(tail)],
        1,
    );
    {
        let session = MatchSession::new(&graph).unwrap();
        let matched = session
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .unwrap();
        assert_eq!(
            matched
                .sequence("xs")
                .unwrap()
                .iter()
                .map(|value| value.map(|v| v.id()))
                .collect::<Vec<_>>(),
            [None, Some(head)]
        );
        assert!(matched.value("xs").is_err());
        assert!(pattern.value_capture("xs").is_err());
        let present = Pattern::parse_native("(xs:values[0:*])=>return Custom(...xs)").unwrap();
        assert!(
            session
                .match_at(&present, root, Default::default())
                .unwrap()
                .is_none()
        );
    }
    // Rebuild an otherwise identical root with the middle order changed.
    let (bad, _) = op(
        &mut graph,
        "Custom",
        &[Some(a[0]), Some(head), None, Some(tail)],
        1,
    );
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, bad, Default::default())
            .unwrap()
            .is_none()
    );
    let zero = Pattern::parse_native("(head,xs:values[0:0],tail)=>return Custom(head,...xs,tail)")
        .unwrap();
    let (empty, _) = op(&mut graph, "Custom", &[Some(head), Some(tail)], 1);
    let matched = MatchSession::new(&graph)
        .unwrap()
        .match_at(&zero, empty, Default::default())
        .unwrap()
        .unwrap();
    assert!(matched.sequence("xs").unwrap().is_empty());
}

#[test]
fn native_operator_wildcard_and_graph_lists_are_explicit() {
    let pattern = Pattern::parse_native("(xs:values[1:*])=>return *(...xs)").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (node, _) = op(&mut graph, "Anything", &[Some(x)], 1);
    graph.node_mut(node).set_domain("vendor");
    assert_eq!(
        MatchSession::new(&graph)
            .unwrap()
            .find_matches(&pattern, Default::default())
            .unwrap()
            .len(),
        1
    );
    assert!(Pattern::parse_ort("(x)=>return *(x)").is_err());
    let source = "pattern Branch(x){return x} pattern Owner(x){y=custom.Owner(x,bodies=[Branch,Branch]);return y}";
    let library = PatternLibrary::parse_native(source, &registered).unwrap();
    let pattern = library.pattern("Owner").unwrap();
    let mut body = Graph::new();
    let formal = input(&mut body, "local");
    body.set_outputs(vec![formal]);
    let (root, _) = op(&mut graph, "Owner", &[Some(x)], 1);
    graph.node_mut(root).set_domain("custom");
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("bodies".into(), Attribute::Graphs(vec![body.clone(), body]));
    let matched = MatchSession::new(&graph)
        .unwrap()
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    assert_ne!(
        matched.instance("y.bodies[0]").unwrap().value("x").unwrap(),
        matched.instance("y.bodies[1]").unwrap().value("x").unwrap()
    );
    assert!(PatternLibrary::parse_ort(source, &registered).is_err());
}

#[test]
fn nested_loop_if_formals_captures_and_local_values_do_not_escape() {
    let source = "
            pattern Branch(x){y=Identity(x);return y}
            pattern Body(iter,cond,state){c=Identity(cond);y=If(cond,then_branch=Branch,else_branch=Branch);return c,y}
            pattern Outer(trip:tensor[...]|None,cond:tensor[...]|None,state){y=Loop(trip,cond,state,body=Body);return y}
        ";
    let pattern = library(source).unwrap().pattern("Outer").unwrap();
    let mut graph = Graph::new();
    let cond = input(&mut graph, "cond");
    let state = input(&mut graph, "outer_state");
    let mut body = Graph::new();
    input(&mut body, "iteration");
    let body_cond = input(&mut body, "body_cond");
    let body_state = input(&mut body, "body_state");
    let (_, continue_loop) = op(&mut body, "Identity", &[Some(body_cond)], 1);
    let (conditional, next) = op(&mut body, "If", &[Some(body_cond)], 1);
    body.node_mut(conditional).attributes_mut().insert(
        "then_branch".into(),
        Attribute::Graph(Box::new(branch("body_state"))),
    );
    body.node_mut(conditional).attributes_mut().insert(
        "else_branch".into(),
        Attribute::Graph(Box::new(branch("body_state"))),
    );
    body.set_outputs(vec![continue_loop[0], next[0]]);
    let (root, _) = op(&mut graph, "Loop", &[None, Some(cond), Some(state)], 1);
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("body".into(), Attribute::Graph(Box::new(body)));
    let session = MatchSession::new(&graph).unwrap();
    let matched = session
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    let body = matched.instance("y.body").unwrap();
    let nested = body.instance("y.then_branch").unwrap();
    assert_eq!(
        nested.resolve_input("x", body.graph()).unwrap().id(),
        body_state
    );
    assert!(nested.resolve_input("x", &graph).is_err());
    assert!(body.resolve_input("state", &graph).is_err());
    assert_ne!(
        body.value("state").unwrap(),
        matched.value("state").unwrap()
    );
}

#[test]
fn grandparent_capture_can_resolve_through_an_intermediate_proxy() {
    let source = "
            pattern Leaf(x){y=Identity(x);return y}
            pattern Middle(c,x){local=Identity(x);y=If(c,then_branch=Leaf,else_branch=Leaf);return local,y}
            pattern Root(c){a,b=custom.Region(c,body=Middle);return b}
        ";
    let pattern = library(source).unwrap().pattern("Root").unwrap();
    let mut graph = Graph::new();
    let c = input(&mut graph, "cond");
    let outer = input(&mut graph, "outside");
    let mut middle = Graph::new();
    let cond = input(&mut middle, "middle_cond");
    let proxy = middle.create_value(DataType::Float32, vec![2.into()]);
    middle.value_mut(proxy).set_name(Some("outside".into()));
    let (_, local) = op(&mut middle, "Identity", &[Some(proxy)], 1);
    let (conditional, y) = op(&mut middle, "If", &[Some(cond)], 1);
    middle.node_mut(conditional).attributes_mut().insert(
        "then_branch".into(),
        Attribute::Graph(Box::new(branch("outside"))),
    );
    middle.node_mut(conditional).attributes_mut().insert(
        "else_branch".into(),
        Attribute::Graph(Box::new(branch("outside"))),
    );
    middle.set_outputs(vec![local[0], y[0]]);
    let (root, _) = op(&mut graph, "Region", &[Some(c)], 2);
    graph.node_mut(root).set_domain("custom");
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("body".into(), Attribute::Graph(Box::new(middle)));
    let session = MatchSession::new(&graph).unwrap();
    let matched = session
        .match_at(&pattern, root, Default::default())
        .unwrap()
        .unwrap();
    let middle = matched.instance("a.body").unwrap();
    let leaf = middle.instance("y.then_branch").unwrap();
    assert_eq!(leaf.resolve_input("x", middle.graph()).unwrap().id(), proxy);
    assert_eq!(leaf.resolve_input("x", &graph).unwrap().id(), outer);
}

#[test]
fn descendant_capture_is_a_boundary_use_and_capture_dependencies_cannot_cycle() {
    let pattern = Pattern::parse_ort("(x)=>{a=Identity(x);return Neg(a)}").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
    graph.value_mut(a[0]).set_name(Some("captured".into()));
    let (root, _) = op(&mut graph, "Neg", &[Some(a[0])], 1);
    let (owner, _) = op(&mut graph, "Region", &[], 1);
    graph.node_mut(owner).attributes_mut().insert(
        "body".into(),
        Attribute::Graph(Box::new(branch("captured"))),
    );
    let session = MatchSession::new(&graph).unwrap();
    assert!(
        session
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_some()
    );
    assert!(
        session
            .match_at(&pattern, root, options(BoundaryPolicy::OrtBoundary))
            .unwrap()
            .is_none()
    );
    drop(session);
    // owner -> a -> capture(owner) is an implicit dependency cycle.
    let replacement = Node::new(
        NodeId(0),
        "Identity",
        vec![graph.node(owner).outputs()[0]],
        a,
    );
    graph.replace_node(NodeId(0), replacement);
    let error = MatchSession::new(&graph).err().unwrap();
    assert_eq!(error.kind, PatternErrorKind::InvalidGraph);
    assert!(error.message.contains("cycle"));
}

#[test]
fn unknown_library_calls_and_incompatible_named_alternatives_are_diagnostics() {
    assert!(
        library("pattern Typo(x){y=Identitty(x);return y}")
            .unwrap_err()
            .message
            .contains("unresolved call")
    );
    let source = "pattern A(x:float[]){y=Identity(x);return y} pattern B(x:int64[]){y=Identity(x);return y} pattern Either=A|B";
    assert!(library(source).is_err());
    let valid = library(
        "pattern A(x){y=Identity(x);return y} pattern B(x){y=Neg(x);return y} pattern Either=A|B",
    )
    .unwrap();
    assert!(valid.pattern("Either").is_ok());
    assert!(
        library(
            r"
        interface I(x)->(left,right)
        pattern P implements I:(left:float[])->{
            a=Identity(x);return(left=left,right=a)
        }
    "
        )
        .is_ok()
    );
    assert!(Pattern::parse_ort("(x:float[]|float[...])=>return Identity(x)").is_err());
    assert!(Pattern::parse_ort("(x:tensor<T>[T])=>return Identity(x)").is_err());
}

#[test]
fn required_callee_attribute_cannot_be_weakened_by_optional_caller() {
    let pattern = library(
        "
            pattern P(x,p:int){y=custom.Op(x,axis=p);return y}
            pattern Q(x,p:int|None){y=P(x,p);return y}
        ",
    )
    .unwrap()
    .pattern("Q")
    .unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (root, _) = op(&mut graph, "Op", &[Some(x)], 1);
    graph.node_mut(root).set_domain("custom");
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn domains_comments_strings_and_float_literal_zero_equality() {
    let pattern = Pattern::parse_ort(
        "# header\n(x)=>{y=ai.onnx::Identity(x);return custom.Op(y,text='a#b',value=-0.0)} # done",
    )
    .unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
    let (root, _) = op(&mut graph, "Op", &[Some(a[0])], 1);
    graph.node_mut(root).set_domain("custom");
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("text".into(), Attribute::String(b"a#b".to_vec()));
    graph
        .node_mut(root)
        .attributes_mut()
        .insert("value".into(), Attribute::Float(0.0));
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_some()
    );
    graph.node_mut(NodeId(0)).set_domain("other");
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_none()
    );
    let pattern = Pattern::parse_ort("(x)=>return Add(x,0.0)").unwrap();
    let scalar = graph.create_value(DataType::Float32, vec![]);
    graph.set_initializer(
        scalar,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![], (-0.0f32).to_le_bytes().to_vec())
                .into(),
        ),
    );
    let (root, _) = op(&mut graph, "Add", &[Some(x), Some(scalar)], 1);
    assert!(
        MatchSession::new(&graph)
            .unwrap()
            .match_at(&pattern, root, Default::default())
            .unwrap()
            .is_some()
    );
}

#[test]
fn repeated_capture_property_matches_reference_identity_for_small_graphs() {
    let pattern = Pattern::parse_ort("(x)=>return Add(x,x)").unwrap();
    for lhs in 0..4 {
        for rhs in 0..4 {
            let mut graph = Graph::new();
            let sources = (0..4)
                .map(|i| input(&mut graph, &format!("x{i}")))
                .collect::<Vec<_>>();
            let (root, _) = op(
                &mut graph,
                "Add",
                &[Some(sources[lhs]), Some(sources[rhs])],
                1,
            );
            let found = MatchSession::new(&graph)
                .unwrap()
                .match_at(&pattern, root, Default::default())
                .unwrap()
                .is_some();
            assert_eq!(found, lhs == rhs);
        }
    }
}

#[test]
fn pinned_upstream_optional_and_union_expectations() {
    let optional =
        Pattern::parse_ort(include_str!("fixtures/patterns/optional.ortpattern")).unwrap();
    for scenario in 0..4 {
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let bound = input(&mut graph, "bound");
        let other = input(&mut graph, "other");
        let (_, a) = op(&mut graph, "Identity", &[Some(x)], 1);
        let low = if scenario == 0 { None } else { Some(bound) };
        let high = if scenario < 2 {
            None
        } else if scenario == 2 {
            Some(bound)
        } else {
            Some(other)
        };
        let (root, _) = op(&mut graph, "Clip", &[Some(a[0]), low, high], 1);
        let matched = MatchSession::new(&graph)
            .unwrap()
            .match_at(&optional, root, Default::default())
            .unwrap()
            .is_some();
        assert_eq!(
            matched,
            scenario == 0 || scenario == 2,
            "upstream optional scenario {scenario}"
        );
    }
    let union =
        Pattern::parse_ort(include_str!("fixtures/patterns/type_union.ortpattern")).unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    graph.value_mut(x).set_shape(vec![2.into(), 3.into()]);
    let y = input(&mut graph, "y");
    graph.value_mut(y).set_shape(vec![3.into()]);
    let (root, _) = op(&mut graph, "CastLike", &[Some(x), Some(y)], 1);
    let matched = MatchSession::new(&graph)
        .unwrap()
        .match_at(&union, root, Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(
        matched.dimension("M").unwrap(),
        Some(&DimensionValue::Static(3))
    );
    assert_eq!(matched.element_type("T").unwrap(), None);
    assert_eq!(matched.element_type("U").unwrap(), Some(DataType::Float32));
}

#[test]
fn parser_expansion_and_search_limits_are_explicit() {
    let nested = format!("(x)=>return {}x{}", "(".repeat(70), ")".repeat(70));
    assert_eq!(
        Pattern::parse_ort(&nested).unwrap_err().kind,
        PatternErrorKind::BudgetExceeded
    );
    let mut chain = "(x)=>{".to_string();
    let mut previous = "x".to_string();
    for i in 0..65 {
        let next = format!("v{i}");
        chain.push_str(&format!("{next}=Identity({previous});"));
        previous = next;
    }
    chain.push_str(&format!("return {previous}}}"));
    assert_eq!(
        Pattern::parse_ort(&chain).unwrap_err().kind,
        PatternErrorKind::BudgetExceeded
    );
    let mut definitions = "pattern P0(x){y=Identity(x);return y}".to_string();
    for i in 1..36 {
        definitions.push_str(&format!("pattern P{i}(x){{y=P{}(x);return y}}", i - 1));
    }
    assert_eq!(
        library(&definitions).unwrap_err().kind,
        PatternErrorKind::BudgetExceeded
    );
}

#[test]
fn documented_parser_limits_accept_the_boundary_and_reject_one_past_it() {
    fn budget(result: Result<(), PatternError>, message: &str) {
        let error = result.unwrap_err();
        assert_eq!(error.kind, PatternErrorKind::BudgetExceeded, "{error}");
        assert!(error.message.contains(message), "{error}");
    }
    fn syntax(result: Result<Pattern, PatternError>, message: &str) {
        let error = result.unwrap_err();
        assert_eq!(error.kind, PatternErrorKind::Syntax, "{error}");
        assert!(error.message.contains(message), "{error}");
    }
    let inline = |source: &str| Pattern::parse_ort(source).map(|_| ());
    let lib = |source: &str| library(source).map(|_| ());

    // 1 MiB of source, padded by a comment so only the byte length varies;
    // the oversized source is rejected before it is tokenized.
    let mut source = "(x)=>return Identity(x)\n#".to_string();
    source.push_str(&"a".repeat((1 << 20) - source.len()));
    Pattern::parse_ort(&source).unwrap();
    source.push('a');
    let error = Pattern::parse_ort(&source).unwrap_err();
    assert_eq!((error.span.start, error.span.end), (0, source.len()));
    syntax(Err(error), "exceeds 1 MiB");

    // 65,536 tokens: 11 structural tokens plus skipped empty statements.
    let tokens = |n: usize| format!("(x)=>{{{}return Identity(x)}}", ";".repeat(n - 11));
    Pattern::parse_ort(&tokens(65_536)).unwrap();
    syntax(Pattern::parse_ort(&tokens(65_537)), "exceeds 65536 tokens");

    let nested = |n: usize| format!("(x)=>return {}Identity(x){}", "(".repeat(n), ")".repeat(n));
    // The call's own parentheses are the 64th level.
    inline(&nested(62)).unwrap();
    budget(inline(&nested(63)), "expression nesting reaches 64");

    let alternatives = |n: usize| format!("(x)=>return {}", vec!["Identity(x)"; n].join("|"));
    inline(&alternatives(64)).unwrap();
    budget(inline(&alternatives(65)), "more than 64 alternatives");

    // 256 aliases parse but exceed 256 compiled values (x plus 256 names).
    let statements = |n: usize| {
        let aliases: String = (0..n).map(|i| format!("a{i}=x;")).collect();
        format!("(x)=>{{{aliases}return Identity(x)}}")
    };
    inline(&statements(255)).unwrap();
    budget(inline(&statements(256)), "256 values");
    budget(inline(&statements(257)), "more than 256 statements");

    let union = |n: usize| {
        let shapes: Vec<_> = (0..n).map(|i| format!("tensor[{i}]")).collect();
        format!("(x:{})=>return Identity(x)", shapes.join("|"))
    };
    inline(&union(64)).unwrap();
    budget(inline(&union(65)), "64 alternatives");

    let rank = |n: usize| format!("(x:tensor[{}])=>return Identity(x)", vec!["1"; n].join(","));
    inline(&rank(64)).unwrap();
    budget(inline(&rank(65)), "64 dimensions");

    let definitions = |n: usize| -> String {
        (0..n)
            .map(|i| format!("pattern P{i}(x){{return Identity(x)}}"))
            .collect()
    };
    lib(&definitions(256)).unwrap();
    budget(lib(&definitions(257)), "256 definitions");

    let chain = |n: usize| {
        let mut source = "pattern P0(x){return Identity(x)}".to_string();
        for i in 1..n {
            source.push_str(&format!("pattern P{i}(x){{return P{}(x)}}", i - 1));
        }
        source
    };
    lib(&chain(32)).unwrap();
    budget(lib(&chain(33)), "factor or simplify");
}

#[test]
fn whole_graph_extra_header_inputs_bind_structural_leaves_like_ort() {
    let pattern = library("pattern Body(x,w){return Add(x,w)}")
        .unwrap()
        .graph_pattern("Body")
        .unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let weight = graph.create_value(DataType::Float32, vec![2.into()]);
    graph.set_initializer(
        weight,
        WeightRef::Inline(TensorData::from_raw(DataType::Float32, vec![2], vec![0; 8]).into()),
    );
    let (_, output) = op(&mut graph, "Add", &[Some(x), Some(weight)], 1);
    graph.set_outputs(output);
    let session = MatchSession::new(&graph).unwrap();
    let matched = session
        .match_graph(&pattern, Default::default())
        .unwrap()
        .unwrap();
    assert_eq!(matched.value("w").unwrap().unwrap().id(), weight);
    let unbound = library("pattern Body(x,w,unused){return Add(x,w)}")
        .unwrap()
        .graph_pattern("Body")
        .unwrap();
    assert!(
        session
            .match_graph(&unbound, Default::default())
            .unwrap()
            .is_none()
    );
}

#[test]
fn repeated_sparse_attributes_compare_float_representation_bits() {
    let pattern =
        Pattern::parse_ort("(x,p)=>{a=Identity(x,value=p);return Identity(a,value=p)}").unwrap();
    for left in [0u32, 0x8000_0000, 0x7fc0_0000] {
        for right in [0u32, 0x8000_0000, 0x7fc0_0000] {
            let mut graph = Graph::new();
            let x = input(&mut graph, "x");
            let (first, a) = op(&mut graph, "Identity", &[Some(x)], 1);
            let (root, _) = op(&mut graph, "Identity", &[Some(a[0])], 1);
            for (node, bits) in [(first, left), (root, right)] {
                graph.node_mut(node).attributes_mut().insert(
                    "value".into(),
                    Attribute::SparseTensor(SparseTensorData {
                        dims: vec![1],
                        values: TensorData::from_raw(
                            DataType::Float32,
                            vec![1],
                            bits.to_le_bytes().to_vec(),
                        ),
                        indices: TensorData::from_raw(DataType::Int64, vec![1], vec![0; 8]),
                    }),
                );
            }
            assert_eq!(
                MatchSession::new(&graph)
                    .unwrap()
                    .match_at(&pattern, root, Default::default())
                    .unwrap()
                    .is_some(),
                left == right
            );
        }
    }
}

#[test]
fn repeated_tensor_attributes_charge_string_names_and_sparse_dimensions() {
    let pattern =
        Pattern::parse_ort("(x,p)=>{a=Identity(x,value=p);return Identity(a,value=p)}").unwrap();
    let string = TensorData {
        name: None,
        dtype: DataType::String,
        dims: vec![1],
        data: vec![].into(),
        strings: vec![vec![b'x'; 512]].into(),
    };
    let mut named = TensorData::from_raw(DataType::Float32, vec![0], vec![]);
    named.name = Some("n".repeat(512));
    for attribute in [
        Attribute::Tensor(string.clone()),
        Attribute::Tensors(vec![string]),
        Attribute::Tensor(named),
        Attribute::SparseTensor(SparseTensorData {
            dims: vec![1; 32],
            values: TensorData::from_raw(DataType::Float32, vec![1], vec![0; 4]),
            indices: TensorData::from_raw(DataType::Int64, vec![1], vec![0; 8]),
        }),
    ] {
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let (first, a) = op(&mut graph, "Identity", &[Some(x)], 1);
        let (root, _) = op(&mut graph, "Identity", &[Some(a[0])], 1);
        for node in [first, root] {
            graph
                .node_mut(node)
                .attributes_mut()
                .insert("value".into(), attribute.clone());
        }
        let session = MatchSession::new(&graph).unwrap();
        assert!(
            session
                .match_at(&pattern, root, Default::default())
                .unwrap()
                .is_some()
        );
        assert_eq!(
            session
                .match_at(
                    &pattern,
                    root,
                    MatchOptions {
                        budget: MatchBudget {
                            tensor_bytes: 64,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .unwrap_err()
                .kind,
            PatternErrorKind::BudgetExceeded
        );
    }
}

#[test]
fn literal_attribute_comparisons_obey_the_byte_budget() {
    for (literal, attribute) in [
        ("'abc'", Attribute::String(b"abc".to_vec())),
        ("[1,2]", Attribute::Ints(vec![1, 2])),
        ("[1.0,2.0]", Attribute::Floats(vec![1.0, 2.0])),
    ] {
        let pattern =
            Pattern::parse_ort(&format!("(x)=>return Identity(x,value={literal})")).unwrap();
        let mut graph = Graph::new();
        let x = input(&mut graph, "x");
        let (root, _) = op(&mut graph, "Identity", &[Some(x)], 1);
        graph
            .node_mut(root)
            .attributes_mut()
            .insert("value".into(), attribute);
        let session = MatchSession::new(&graph).unwrap();
        assert!(
            session
                .match_at(&pattern, root, Default::default())
                .unwrap()
                .is_some()
        );
        assert_eq!(
            session
                .match_at(
                    &pattern,
                    root,
                    MatchOptions {
                        budget: MatchBudget {
                            tensor_bytes: 0,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                )
                .unwrap_err()
                .kind,
            PatternErrorKind::BudgetExceeded
        );
    }
}

#[test]
fn root_scoped_budget_scales_the_scan_but_preserves_each_root_limit() {
    use onnx_runtime_ir::pattern::MatchBudgetScope;
    let pattern = Pattern::parse_ort("(x)=>return Identity(x)").unwrap();
    let mut graph = Graph::new();
    let x = input(&mut graph, "x");
    let outputs = (0..24)
        .map(|_| op(&mut graph, "Identity", &[Some(x)], 1).1[0])
        .collect();
    graph.set_outputs(outputs);
    let session = MatchSession::new(&graph).unwrap();
    let mut options = MatchOptions {
        budget: MatchBudget {
            steps: 8,
            candidates: 1,
            tensor_bytes: 1024,
        },
        ..Default::default()
    };
    assert_eq!(
        session.find_matches(&pattern, options).unwrap_err().kind,
        PatternErrorKind::BudgetExceeded
    );
    options.budget_scope = MatchBudgetScope::Root;
    assert_eq!(session.find_matches(&pattern, options).unwrap().len(), 24);
    options.budget.candidates = 0;
    assert_eq!(
        session.find_matches(&pattern, options).unwrap_err().kind,
        PatternErrorKind::BudgetExceeded
    );
}
