fn two_node_weight_delivery_fixture() -> (Graph, Arc<WeightStore>, std::path::PathBuf) {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap().join("target"))
        .join("weight-handle-tests");
    std::fs::create_dir_all(&root).unwrap();
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let path = root.join(format!("matmul-nbits-pair-{}-{id}.bin", std::process::id()));
    std::fs::write(&path, [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();

    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let first_weight = graph.create_named_value("first_weight", DataType::Uint8, static_shape([4]));
    let second_weight =
        graph.create_named_value("second_weight", DataType::Uint8, static_shape([4]));
    graph.set_initializer(
        first_weight,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        },
    );
    graph.set_initializer(
        second_weight,
        WeightRef::External {
            path: path.clone(),
            offset: 4,
            length: 4,
            dtype: DataType::Uint8,
            dims: vec![4],
        },
    );
    let first_output = graph.create_named_value("first_output", DataType::Uint8, static_shape([4]));
    let final_output = graph.create_named_value("final_output", DataType::Uint8, static_shape([4]));
    let mut first = Node::new(
        NodeId(0),
        "MatMulNBits",
        vec![Some(first_weight)],
        vec![first_output],
    );
    first.set_domain("com.microsoft");
    graph.insert_node(first);
    let mut second = Node::new(
        NodeId(1),
        "MatMulNBits",
        vec![Some(second_weight), Some(first_output)],
        vec![final_output],
    );
    second.set_domain("com.microsoft");
    graph.insert_node(second);
    graph.add_output(final_output);

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    (graph, Arc::new(store), path)
}

/// Metadata-only diagnostic graph with two expert partitions. It deliberately
/// is not a complete numerical QMoE model: packed rows do not fill block_size
/// and scales use Uint8. Keep malformed geometry/extent tests independent of the
/// valid external-bank fixture used by delivery and policy positive controls.
fn qmoe_expert_region_diagnostic_fixture() -> (Graph, Arc<WeightStore>, std::path::PathBuf) {
    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);
    let root = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap().join("target"))
        .join("weight-handle-tests");
    std::fs::create_dir_all(&root).unwrap();
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let path = root.join(format!(
        "qmoe-expert-region-{}-{id}.bin",
        std::process::id()
    ));
    // fc1 packed: 2 experts * 3 rows * 4 storage elements (Uint8) = 24 bytes.
    // Uint8 diagnostic scales: 2 experts * 3 rows * 1 block = 6 bytes.
    // This declaration supports partition diagnostics, not numerical execution.
    std::fs::write(&path, [0u8; 24 + 6]).unwrap();

    let mut graph = Graph::new();
    graph.set_opset_import("com.microsoft", 1);
    let activation =
        graph.create_named_value("activation", DataType::Float32, static_shape([1, 4]));
    graph.add_input(activation);
    let packed = graph.create_named_value("fc1_packed", DataType::Uint8, static_shape([2, 3, 4]));
    graph.set_initializer(
        packed,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 24,
            dtype: DataType::Uint8,
            dims: vec![2, 3, 4],
        },
    );
    let scales = graph.create_named_value("fc1_scales", DataType::Uint8, static_shape([2, 3, 1]));
    graph.set_initializer(
        scales,
        WeightRef::External {
            path: path.clone(),
            offset: 24,
            length: 6,
            dtype: DataType::Uint8,
            dims: vec![2, 3, 1],
        },
    );
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 4]));
    let mut node = Node::new(
        NodeId(0),
        "QMoE",
        vec![
            Some(activation),
            None,
            Some(packed),
            Some(scales),
            None,
            Some(packed),
            Some(scales),
        ],
        vec![output],
    );
    node.set_domain("com.microsoft");
    node.attributes
        .insert("expert_weight_bits".to_owned(), Attribute::Int(4));
    node.attributes
        .insert("block_size".to_owned(), Attribute::Int(32));
    graph.insert_node(node);
    graph.add_output(output);

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    (graph, Arc::new(store), path)
}

/// Positive delivery/policy fixtures use the complete CPU-validated QMoE
/// signature and actual external Float32 scales/packed banks. The small
/// diagnostic fixture above intentionally remains independent for malformed
/// extent/unknown-geometry tests; it is not a numerical or lazy-delivery model.
fn complete_qmoe_weight_delivery_fixture() -> (Graph, Arc<WeightStore>) {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../nxrt-ep-cpu/tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let (graph, weights) = nxrt_loader::load_model_with_weights(
        &fixture,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    assert_eq!(graph.initializers().len(), 4);
    assert!(graph.initializers().values().all(|weight| {
        matches!(weight, WeightRef::External { .. })
            && weights.external_mmap_provenance(weight).is_some()
    }));
    (graph, weights)
}

#[test]
fn atomic_qmoe_shared_source_conflict_keeps_complete_bank_resident_and_executes_cpu() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../nxrt-ep-cpu/tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let (mut graph, weights) = nxrt_loader::load_model_with_weights(
        &fixture,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let qmoe = graph
        .nodes()
        .values()
        .find(|node| node.op_type == "QMoE")
        .unwrap()
        .clone();
    let x = qmoe.inputs()[0].unwrap();
    let router = qmoe.inputs()[1].unwrap();
    let x_values: Vec<f32> = (0..64).map(|i| i as f32 * 0.03125 - 1.).collect();
    let router_values = [
        9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9.,
    ];
    for (value, dims, data) in [
        (x, vec![4, 16], x_values.as_slice()),
        (router, vec![4, 4], router_values.as_slice()),
    ] {
        while let Some(index) = graph.inputs().iter().position(|input| *input == value) {
            graph.remove_input(index);
        }
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(nxrt_ir::TensorData::from_raw(
                DataType::Float32,
                dims,
                data.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            ))),
        );
    }
    let scales = qmoe.inputs()[3].unwrap();
    let scales_meta = graph.value(scales).clone();
    let observed = graph.create_value(scales_meta.dtype(), scales_meta.shape().to_vec());
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(scales)],
        vec![observed],
    ));
    graph.add_output(observed);
    let mut reference = crate::executor::session_build::build(
        graph.clone(),
        weights.clone(),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let expected: Vec<_> = reference
        .run(&[])
        .unwrap()
        .iter()
        .map(|tensor| tensor.to_vec_f32())
        .collect();
    assert!(expected[0].iter().all(|v| v.is_finite()));
    assert!(expected[0].iter().any(|v| v.abs() > 1e-5));
    let mut observer = WeightDeliveryEp::new(true, Arc::new(std::sync::Mutex::new(Vec::new())));
    observer.native_metadata_observer = Some(true);
    let observer = Arc::new(observer);
    let mut exec = crate::executor::session_build::build(
        graph.clone(),
        weights,
        observer.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        exec.weight_handles.is_empty(),
        "one shared-source conflict must keep the entire atomic bank resident"
    );
    assert!(
        exec.plan
            .iter()
            .all(|plan| !plan.has_lazy_bindings && !plan.routed_residency)
    );
    let banks = super::build::finalized_expert_banks(
        &graph,
        &test_selected_node_contracts(&graph, observer.as_ref()),
        &exec.weight_handles,
        &exec.expert_region_candidates,
    )
    .unwrap();
    assert_eq!(banks.len(), 1);
    assert!(!banks[0].group().members.contains(&x));
    assert!(!banks[0].group().members.contains(&router));
    assert!(matches!(
        banks[0].delivery(),
        nxrt_ep_api::ExpertBankDelivery::Resident
    ));
    assert!(banks[0].lazy_members().is_none());
    for _ in 0..2 {
        let actual: Vec<_> = exec
            .run(&[])
            .unwrap()
            .iter()
            .map(|tensor| tensor.to_vec_f32())
            .collect();
        assert_eq!(actual, expected);
    }
    assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
}

/// This intentionally exercises the host ChildExecutor. Whole-graph EP claim
/// execution is a separate mandatory graph_kernel_tests acceptance boundary.
#[test]
fn nested_if_captured_external_qmoe_conflict_is_resident_and_preserves_scope() {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../nxrt-ep-cpu/tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let (flat, weights) = nxrt_loader::load_model_with_weights(
        &fixture,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let original = flat
        .nodes()
        .values()
        .find(|node| node.op_type == "QMoE")
        .unwrap()
        .clone();
    let scales = original.inputs()[3].unwrap();
    let scale_metadata = flat.value(scales).clone();
    let expected_echo: Vec<f32> = weights
        .bytes(&flat.initializers()[&scales])
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let mut graph = Graph::new();
    graph.ir_version = flat.ir_version;
    graph.set_opset_imports(flat.opset_imports().clone());
    graph.set_opset_import(String::new(), 18);
    graph.set_opset_import("com.microsoft", 1);
    let condition = graph.create_named_value("condition", DataType::Bool, vec![]);
    let x = graph.create_named_value("X", DataType::Float32, static_shape([4, 16]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([4, 4]));
    graph.set_inputs(vec![condition, x, router]);
    let mut root_banks = HashMap::new();
    for (&value, weight) in flat.initializers() {
        let name = flat.value(value).name.as_ref().unwrap().clone();
        let root = graph.create_named_value(
            &name,
            weight.dtype(),
            static_shape(weight.dims().iter().copied()),
        );
        graph.set_initializer(root, weight.clone());
        root_banks.insert(name, root);
    }
    let y = graph.create_named_value("selected", DataType::Float32, static_shape([4, 16]));
    let echo = graph.create_named_value(
        "scale_echo",
        scale_metadata.dtype(),
        scale_metadata.shape().to_vec(),
    );
    graph.set_outputs(vec![y, echo]);
    let owner = graph.insert_node(Node::new(
        NodeId(0),
        "If",
        vec![Some(condition)],
        vec![y, echo],
    ));
    for (attribute, negative) in [("then_branch", false), ("else_branch", true)] {
        let mut body = flat.clone();
        // GraphProto bodies inherit imports; no made-up body-level model table.
        body.clear_opset_imports();
        while !body.inputs().is_empty() {
            body.remove_input(0);
        }
        body.clear_initializers();
        let qmoe = body.nodes().keys().next().unwrap();
        assert_eq!(qmoe, owner, "overlapping local NodeIds must not mix scopes");
        body.node_mut(qmoe).set_version(None); // inherit real com.microsoft revision 1
        let source_y = body.node(qmoe).outputs()[0].unwrap();
        let scale_echo = body.create_named_value(
            "nested_scale_echo_value",
            scale_metadata.dtype(),
            scale_metadata.shape().to_vec(),
        );
        let mut identity = Node::new(NodeId(0), "Identity", vec![Some(scales)], vec![scale_echo]);
        identity.name = "nested_scale_echo".into();
        identity.version = Some(13); // effective node revision overrides parent standard 18
        body.insert_node(identity);
        let result = if negative {
            let result =
                body.create_named_value("negative_y", DataType::Float32, static_shape([4, 16]));
            body.insert_node(Node::new(
                NodeId(0),
                "Neg",
                vec![Some(source_y)],
                vec![result],
            ));
            result
        } else {
            source_y
        };
        body.set_outputs(vec![result, scale_echo]);
        assert!(!body.required_outer_names().is_empty());
        graph
            .node_mut(owner)
            .attributes_mut()
            .insert(attribute.into(), Attribute::Graph(Box::new(body.clone())));
        graph.set_subgraph(owner, attribute, body);
    }
    let mut reference = crate::executor::session_build::build(
        flat,
        weights.clone(),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let mut observer = WeightDeliveryEp::new(true, Arc::new(std::sync::Mutex::new(Vec::new())));
    observer.native_metadata_observer = Some(true);
    let observer = Arc::new(observer);
    let mut exec = crate::executor::session_build::build(
        graph,
        weights.clone(),
        observer.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let assert_run = |exec: &mut Executor, reference: &mut Executor, selected: bool, shift: f32| {
        let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.03125 - 1. + shift).collect();
        let input = Tensor::from_f32(&[4, 16], &values).unwrap();
        let router = Tensor::from_f32(
            &[4, 4],
            &[
                9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9., 0., 0., 0., 0., 9.,
            ],
        )
        .unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[u8::from(selected)]).unwrap();
        let expected = reference
            .run(&[("X", &input), ("router", &router)])
            .unwrap()[0]
            .to_vec_f32();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|v| if selected { v } else { -v })
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()));
        assert!(expected.iter().any(|v| v.abs() > 1e-5));
        let actual = exec
            .run(&[
                ("condition", &condition),
                ("X", &input),
                ("router", &router),
            ])
            .unwrap();
        assert_eq!(actual[0].to_vec_f32(), expected);
        assert_eq!(actual[1].to_vec_f32(), expected_echo);
        expected
    };
    let a = assert_run(&mut exec, &mut reference, true, 0.);
    let b = assert_run(&mut exec, &mut reference, false, 0.5);
    let invalid = Tensor::from_f32(&[4, 15], &[0.25; 60]).unwrap();
    let router_input = Tensor::from_f32(&[4, 4], &[1.; 16]).unwrap();
    let condition_input = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
    assert!(
        exec.run(&[
            ("condition", &condition_input),
            ("X", &invalid),
            ("router", &router_input)
        ])
        .is_err()
    );
    let again = assert_run(&mut exec, &mut reference, true, 0.25);
    assert!(a.iter().zip(&b).any(|(a, b)| (a - b).abs() > 1e-4));
    assert!(
        a.iter().zip(&again).any(|(a, b)| (a - b).abs() > 1e-4),
        "last A must rebind its current values, not replay first A"
    );
    assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
    for attribute in ["then_branch", "else_branch"] {
        let child = &exec.subgraph_execs[&(owner, attribute.into())];
        assert!(child.runs > 0 && !child.compiled.is_empty());
        for compiled in &child.compiled {
            let child_exec = &compiled.exec;
            assert!(Arc::ptr_eq(&child_exec.weights, &weights));
            assert_eq!(child_exec.graph.opset_imports()[""], 18);
            assert_eq!(child_exec.graph.opset_imports()["com.microsoft"], 1);
            assert_eq!(
                child_exec.graph.initializers().len(),
                root_banks.len(),
                "every external bank must really close as an immutable child initializer"
            );
            assert_eq!(child_exec.expert_region_candidates.len(), root_banks.len());
            assert!(
                child_exec
                    .expert_region_candidates
                    .values()
                    .all(|catalog| catalog.is_pageable()),
                "fallback must be caused by the shared consumer, not missing geometry/backing"
            );
            assert!(
                child_exec.graph.initializers().keys().any(|local| *local
                    != root_banks[child_exec.graph.value(*local).name.as_ref().unwrap()])
            );
            assert!(child_exec.weight_handles.is_empty());
            assert!(child_exec.residency_plan().is_empty());
            assert!(
                child_exec
                    .plan
                    .iter()
                    .all(|plan| !plan.has_lazy_bindings && !plan.routed_residency)
            );
            let banks = super::build::finalized_expert_banks(
                &child_exec.graph,
                &test_selected_node_contracts(&child_exec.graph, observer.as_ref()),
                &child_exec.weight_handles,
                &child_exec.expert_region_candidates,
            )
            .unwrap();
            assert_eq!(banks.len(), 1);
            assert_eq!(
                banks[0].group().members.len(),
                root_banks.len(),
                "activation/router captures are not weight members"
            );
            assert!(matches!(
                banks[0].delivery(),
                nxrt_ep_api::ExpertBankDelivery::Resident
            ));
            assert!(banks[0].lazy_members().is_none());
            for (&local, weight) in child_exec.graph.initializers() {
                let name = child_exec.graph.value(local).name.as_ref().unwrap();
                let parent = root_banks[name];
                assert_eq!(weight, &exec.graph.initializers()[&parent]);
                let provenance = weights
                    .external_mmap_provenance(&exec.graph.initializers()[&parent])
                    .expect("real external parent mapping remains live");
                assert_eq!(
                    child_exec.weights.external_mmap_provenance(weight),
                    Some(provenance)
                );
                assert!(banks[0].group().members.contains(&local));
            }
        }
    }
    let queries = observer.native_delivery_queries.lock().unwrap();
    assert!(
        queries
            .iter()
            .any(|(name, op, version, _)| name == "nested_scale_echo"
                && op == "Identity"
                && *version == 13)
    );
    assert!(
        !queries
            .iter()
            .any(|(name, _, version, _)| name == "nested_scale_echo" && *version != 13)
    );
    assert!(
        queries
            .iter()
            .any(|(_, op, version, _)| op == "QMoE" && *version == 1)
    );
}

#[test]
fn claimed_graph_preserves_host_mapping_without_pager_or_leaf_fallback() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 18);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 2]));
    graph.add_input(x);
    graph.add_output(y);
    let bank = [2f32, -1., 3., 4.];
    let path = std::env::temp_dir().join(format!(
        "claimed-host-mapping-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut bytes = vec![0u8; 16];
    bytes.extend(bank.iter().flat_map(|v| v.to_ne_bytes()));
    std::fs::write(&path, bytes).unwrap();
    graph.set_initializer(
        w,
        WeightRef::External {
            path: path.clone(),
            offset: 16,
            length: 16,
            dtype: DataType::Float32,
            dims: vec![2, 2],
        },
    );
    let node = graph.insert_node(Node::new(
        NodeId(0),
        "MatMul",
        vec![Some(x), Some(w)],
        vec![y],
    ));
    let mut weights = WeightStore::new();
    weights.map_external(&path).unwrap();
    let weights = Arc::new(weights);
    let (mapping_id, offset, len) = weights
        .external_mmap_provenance(&graph.initializers()[&w])
        .unwrap();
    let source = GraphMappingWitness {
        region: nxrt_ep_api::ExternalMmapRegion {
            mapping_id,
            offset,
            len,
        },
        pointer: weights.bytes(&graph.initializers()[&w]).unwrap().as_ptr() as usize,
    };
    let observations = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut provider = WeightDeliveryEp::new(true, observations.clone());
    provider.native_metadata_observer = Some(true);
    provider.graph_mapping = Some(source);
    let provider = Arc::new(provider);
    let declaration = provider.weight_delivery(graph.node(node), 18);
    assert!(declaration.input(1).borrows_host_mapping());
    let mut exec = crate::executor::session_build::build(
        graph,
        weights.clone(),
        provider.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(exec.plan.len(), 1);
    assert!(exec.plan[0].graph_kernel && exec.plan[0].has_lazy_bindings);
    for input in [[1f32, 2., 3., 4.], [-2., 1., 0.5, -3.], [1., 2., 3., 4.]] {
        let expected: Vec<f32> = (0..2)
            .flat_map(|r| {
                (0..2).map(move |c| input[r * 2] * bank[c] + input[r * 2 + 1] * bank[2 + c])
            })
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.abs() > 1.));
        let tensor = Tensor::from_f32(&[2, 2], &input).unwrap();
        let output = exec
            .run(&[("x", &tensor)])
            .expect("an accepted host-mapping graph must execute without asking for a pager");
        assert_eq!(output[0].to_vec_f32(), expected);
    }
    let events = observations.lock().unwrap();
    assert!(events.contains(&"graph.mapped.claim"));
    assert_eq!(
        events
            .iter()
            .filter(|&&e| e == "graph.mapped.compile")
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|&&e| e == "graph.mapped.execute")
            .count(),
        3
    );
    assert!(!events.contains(&"graph.mapped.forbidden_page"));
    drop(events);
    assert_eq!(
        weights.external_mmap_provenance(&exec.graph.initializers()[&w]),
        Some((mapping_id, offset, len))
    );
    drop(exec);
    drop(provider);
    drop(weights);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn grouped_external_bank_keeps_bias_and_shared_consumer_resident_across_route_changes() {
    let mut graph = Graph::new();
    graph.set_opset_import("", 29);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 2]));
    let routes = graph.create_named_value("routes", DataType::Int64, static_shape([2, 1]));
    let w = graph.create_named_value("w", DataType::Float32, static_shape([2, 2, 2]));
    let bias = graph.create_named_value("bias", DataType::Float32, static_shape([2, 2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([2, 1, 2]));
    let echo = graph.create_named_value("echo", DataType::Float32, static_shape([2, 2, 2]));
    graph.add_input(x);
    graph.add_input(routes);
    graph.add_output(y);
    graph.add_output(echo);
    let bank = [1f32, 2., 3., 4., 5., 6., 7., 8.];
    let biases = [1f32, -1., 2., -2.];
    let path = std::env::temp_dir().join(format!(
        "grouped-delivery-{}-{}.bin",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut payload = vec![0u8; 16];
    for f in bank.iter().chain(&biases) {
        payload.extend_from_slice(&f.to_ne_bytes());
    }
    std::fs::write(&path, payload).unwrap();
    for (value, offset, length, dims) in [(w, 16, 32, vec![2, 2, 2]), (bias, 48, 16, vec![2, 2])] {
        graph.set_initializer(
            value,
            WeightRef::External {
                path: path.clone(),
                offset,
                length,
                dtype: DataType::Float32,
                dims,
            },
        );
    }
    graph.insert_node(Node::new(
        NodeId(0),
        "GroupedMatMul",
        vec![Some(x), Some(w), Some(routes), Some(bias)],
        vec![y],
    ));
    graph.insert_node(Node::new(NodeId(0), "Identity", vec![Some(w)], vec![echo]));
    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();
    let store = Arc::new(store);
    let original = store
        .external_mmap_provenance(&graph.initializers()[&w])
        .unwrap();
    let mut observer = WeightDeliveryEp::new(true, Arc::new(std::sync::Mutex::new(Vec::new())));
    observer.native_metadata_observer = Some(true);
    let observer = Arc::new(observer);
    let mut exec = crate::executor::session_build::build(
        graph.clone(),
        store.clone(),
        observer.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let declarations = test_selected_node_contracts(&graph, observer.as_ref());
    let groups = super::build::finalized_expert_banks(
        &graph,
        &declarations,
        &exec.weight_handles,
        &exec.expert_region_candidates,
    )
    .unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].group().members, vec![w, bias]);
    assert!(matches!(
        groups[0].delivery(),
        nxrt_ep_api::ExpertBankDelivery::Resident
    ));
    assert!(exec.weight_handles.is_empty());
    assert!(
        exec.plan
            .iter()
            .all(|p| !p.has_lazy_bindings && !p.routed_residency)
    );
    for (input, selected) in [
        ([1f32, 2., 3., 4.], [0i64, 1]),
        ([2., -1., 1., 3.], [1, 0]),
        ([1., 2., 3., 4.], [0, 1]),
    ] {
        let xv = Tensor::from_f32(&[2, 2], &input).unwrap();
        let rv = Tensor::from_i64(&[2, 1], &selected).unwrap();
        let expected: Vec<_> = (0..2)
            .flat_map(|row| {
                (0..2).map(move |col| {
                    let e = selected[row] as usize;
                    input[row * 2] * bank[e * 4 + col]
                        + input[row * 2 + 1] * bank[e * 4 + 2 + col]
                        + biases[e * 2 + col]
                })
            })
            .collect();
        assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| v.abs() > 1.));
        let outputs = exec.run(&[("x", &xv), ("routes", &rv)]).unwrap();
        assert_eq!(outputs[0].to_vec_f32(), expected);
        assert_eq!(outputs[1].to_vec_f32(), bank);
    }
    let bad = Tensor::from_i64(&[2, 1], &[0, 2]).unwrap();
    let xv = Tensor::from_f32(&[2, 2], &[1., 2., 3., 4.]).unwrap();
    assert!(exec.run(&[("x", &xv), ("routes", &bad)]).is_err());
    let good = Tensor::from_i64(&[2, 1], &[0, 1]).unwrap();
    assert_eq!(
        exec.run(&[("x", &xv), ("routes", &good)]).unwrap()[0].to_vec_f32(),
        [8., 9., 45., 48.]
    );
    assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
    assert_eq!(
        store
            .external_mmap_provenance(&graph.initializers()[&w])
            .unwrap(),
        original
    );
    drop(exec);
    drop(store);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn routed_factory_catalogs_real_fused_external_banks_without_paging_or_body_compile() {
    use nxrt_ir::dequantize_packed::Format;

    use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};
    for formats in [[None, None], [Some(Format::Q4_0), Some(Format::Q8_0)]] {
        let mut graph =
            nxrt_ort_testkit::routed_moe::fixture_banks(3, 32, 32, formats).graph;
        nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        nxrt_optimizer::routed_moe::RoutedMoeFusion
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let node = graph
            .nodes()
            .values()
            .find(|node| node.op_type == nxrt_ir::routed_moe::OP)
            .expect("real standard grouped source must fuse")
            .clone();
        let banks: Vec<_> = node.inputs()[2..].iter().copied().flatten().collect();
        let path = std::env::temp_dir().join(format!(
            "cold-expert-metadata-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut payload = vec![0u8; 17];
        for &value in &banks {
            let metadata = graph.value(value);
            let shape = nxrt_ir::as_static_shape(metadata.shape()).unwrap();
            let bytes = metadata
                .dtype()
                .checked_storage_bytes(shape.iter().product())
                .unwrap();
            let weight = WeightRef::External {
                path: path.clone(),
                offset: payload.len(),
                length: bytes,
                dtype: metadata.dtype(),
                dims: shape,
            };
            let name = metadata.name.as_deref().unwrap_or("");
            if metadata.dtype() == DataType::Float32 {
                for _ in 0..bytes / 4 {
                    payload.extend_from_slice(&0.125f32.to_ne_bytes());
                }
            } else {
                payload.resize(
                    payload.len() + bytes,
                    if name.starts_with('z') { 0x77 } else { 0x88 },
                );
            }
            graph.retain_inputs(|input| input != value);
            graph.set_initializer(value, weight);
        }
        std::fs::write(&path, payload).unwrap();
        let mut weights = WeightStore::new();
        weights.map_external(&path).unwrap();
        let weights = Arc::new(weights);
        let cpu = CpuExecutionProvider::new().unwrap();
        let (handles, catalogs) = super::build::build_lazy_weight_handles_and_candidates(
            &graph,
            &weights,
            &cpu,
            &test_selected_node_contracts(&graph, &cpu),
        )
        .unwrap();
        assert!(handles.is_empty());
        assert_eq!(catalogs.len(), banks.len());
        for &value in &banks {
            let weight = &graph.initializers()[&value];
            let catalog = &catalogs[&value];
            assert!(catalog.is_pageable(), "{:?}", catalog.pageability());
            assert_eq!(catalog.layout().source_shape, weight.dims());
            let WeightRef::External { offset, length, .. } = weight else {
                panic!("real external source required");
            };
            assert_eq!(catalog.tensor_offset(), *offset);
            assert_eq!(catalog.tensor_len(), *length);
            for expert in 0..3 {
                let absolute = catalog.region(expert).unwrap();
                assert_eq!(absolute.offset, offset + expert * length / 3);
                assert_eq!(absolute.len, length / 3);
                let range = catalog.relative_range(expert).unwrap();
                assert_eq!(
                    range,
                    (expert * catalog.tensor_len() / 3)..((expert + 1) * catalog.tensor_len() / 3)
                );
            }
        }
        if formats == [None, None] {
            // Same actual CPU graph with/without discovery: metadata must not
            // activate callbacks, requests or alter successful/failing execution.
            let mut observations = Vec::new();
            for enabled in [false, true] {
                let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
                let mut observer = WeightDeliveryEp::new(false, deliveries.clone());
                observer.native_metadata_observer = Some(enabled);
                let observer = Arc::new(observer);
                let mut exec = crate::executor::session_build::build(
                    graph.clone(),
                    weights.clone(),
                    observer.clone(),
                    None,
                    None,
                    &Default::default(),
                )
                .unwrap();
                assert_eq!(
                    exec.expert_region_candidates().len(),
                    if enabled { banks.len() } else { 0 }
                );
                assert!(exec.weight_handles.is_empty());
                let bank_delivery = super::build::finalized_expert_banks(
                    &exec.graph,
                    &test_selected_node_contracts(&exec.graph, observer.as_ref()),
                    &exec.weight_handles,
                    &exec.expert_region_candidates,
                )
                .unwrap();
                assert_eq!(bank_delivery.len(), 1);
                assert_eq!(bank_delivery[0].group().members, banks);
                assert!(matches!(
                    bank_delivery[0].delivery(),
                    nxrt_ep_api::ExpertBankDelivery::Resident
                ));
                assert_eq!(
                    exec.residency_plan().len(),
                    0,
                    "cold metadata alone does not admit residency work"
                );
                let x = Tensor::from_f32(&[1, 3, 32], &vec![0.25; 96]).unwrap();
                let router =
                    Tensor::from_f32(&[3, 3], &[2., 1., 0., 2., 1., 0., 2., 1., 0.]).unwrap();
                let output = exec.run(&[("x", &x), ("router", &router)]).unwrap()[0].to_vec_f32();
                assert!(output.iter().all(|v| v.is_finite()));
                assert!(output.iter().any(|v| *v != 0.));
                let invalid = Tensor::from_f32(&[1, 3, 31], &vec![0.25; 93]).unwrap();
                assert!(exec.run(&[("x", &invalid), ("router", &router)]).is_err());
                assert_eq!(
                    exec.run(&[("x", &x), ("router", &router)]).unwrap()[0].to_vec_f32(),
                    output
                );
                assert_eq!(observer.routed_residency_calls.load(Ordering::Relaxed), 0);
                observations.push((
                    output,
                    observer.allocations.load(Ordering::Relaxed),
                    observer.host_uploads.load(Ordering::Relaxed),
                    deliveries.lock().unwrap().clone(),
                ));
            }
            assert_eq!(observations[0], observations[1]);
        }
        // Ordinary unknown/mutable banks remain legal graph operands, not source proofs.
        graph.add_input(banks[0]);
        let (_, filtered) = super::build::build_lazy_weight_handles_and_candidates(
            &graph,
            &weights,
            &cpu,
            &test_selected_node_contracts(&graph, &cpu),
        )
        .unwrap();
        assert_eq!(filtered.len(), banks.len() - 1);
        drop(weights);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn expert_metadata_discovery_without_paging_keeps_lazy_delivery_disabled() {
    let (mut graph, weights, _path) = qmoe_expert_region_diagnostic_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let allocations = Arc::new(AtomicUsize::new(0));
    let uploads = Arc::new(AtomicUsize::new(0));
    let ep = WeightDeliveryEp::non_host(
        false,
        deliveries.clone(),
        allocations.clone(),
        uploads.clone(),
    );
    let (handles, candidates) = super::build::build_lazy_weight_handles_and_candidates(
        &graph,
        &weights,
        &ep,
        &test_selected_node_contracts(&graph, &ep),
    )
    .unwrap();
    assert!(handles.is_empty());
    assert_eq!(candidates.len(), 2);
    assert!(candidates.values().all(|catalog| catalog.is_pageable()));
    let value = *graph.initializers().keys().next().unwrap();
    graph.add_input(value);
    let (_, filtered) = super::build::build_lazy_weight_handles_and_candidates(
        &graph,
        &weights,
        &ep,
        &test_selected_node_contracts(&graph, &ep),
    )
    .unwrap();
    assert_eq!(
        filtered.len(),
        1,
        "overridable defaults are not immutable bank sources"
    );
    assert!(!filtered.contains_key(&value));
    assert!(deliveries.lock().unwrap().is_empty());
    assert_eq!(allocations.load(Ordering::Relaxed), 0);
    assert_eq!(uploads.load(Ordering::Relaxed), 0);
    assert_eq!(ep.routed_residency_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn qmoe_expert_region_candidates_partition_expert_major_bank_without_changing_handle_output() {
    let (graph, weights) = complete_qmoe_weight_delivery_fixture();
    let bank_count = graph.initializers().len();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = crate::executor::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    // Existing behavior unchanged: still exactly one lazy weight handle per
    // initializer (both packed/scales pairs), each with exactly one region.
    assert_eq!(executor.weight_handles.len(), bank_count);
    for handle in executor.weight_handles.values() {
        let WeightHandle::Lazy(lazy) = handle else {
            panic!("expected a lazy weight handle");
        };
        assert_eq!(lazy.regions.len(), 1);
    }

    // Additive: every QMoE bank initializer got a per-expert region candidate.
    let candidates = executor.expert_region_candidates();
    assert_eq!(candidates.len(), bank_count);
    for catalog in candidates.values() {
        assert!(catalog.is_pageable(), "{:?}", catalog.pageability());
        // Regions exactly partition the tensor: contiguous, non-overlapping.
        let mut expected_start = 0usize;
        for expert in 0..catalog.layout().experts {
            let range = catalog
                .relative_range(expert)
                .unwrap_or_else(|| panic!("expert {expert} must have a region"));
            assert_eq!(range.start, expected_start);
            expected_start = range.end;
        }
        assert_eq!(expected_start, catalog.tensor_len());
        assert!(catalog.region(catalog.layout().experts).is_none());
    }
}

#[test]
fn qmoe_expert_region_candidates_omit_unknown_geometry_and_keep_atomic_bank_resident() {
    let (mut graph, weights, path) = qmoe_expert_region_diagnostic_fixture();
    // Corrupt the fc1 packed initializer to rank-2 so it can no longer derive
    // an expert-major layout; discovery must omit unknown geometry rather
    // than invent an interleaved storage contract.
    let packed_value = graph
        .initializers()
        .keys()
        .copied()
        .find(|value| graph.value(*value).name.as_deref() == Some("fc1_packed"))
        .expect("fc1_packed initializer must exist");
    graph.set_initializer(
        packed_value,
        WeightRef::External {
            path: path.clone(),
            offset: 0,
            length: 24,
            dtype: DataType::Uint8,
            dims: vec![6, 4],
        },
    );

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let executor = crate::executor::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let candidates = executor.expert_region_candidates();
    assert_eq!(candidates.len(), 1);
    assert!(!candidates.contains_key(&packed_value));
    assert!(
        candidates.values().all(|catalog| catalog.is_pageable()),
        "known scales remain visible"
    );

    assert!(
        executor.weight_handles.is_empty(),
        "one unavailable member keeps the complete atomic bank resident"
    );
    assert!(executor.residency_plan().is_empty());
}

/// Dispatch-time integration proof for issue #82 slice 5: `execute_kernel`
/// acquires exactly one routed-residency guard per QMoE dispatch (never zero,
/// never more than once per node — `find_map` short-circuits on the first
/// matching catalog), and never for a non-QMoE-family node.
#[test]
fn qmoe_dispatch_acquires_exactly_one_routed_residency_guard_per_node() {
    let (graph, weights) = complete_qmoe_weight_delivery_fixture();
    assert_eq!(graph.initializers().len(), 4);
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let calls = Arc::clone(&ep.routed_residency_calls);
    let mut executor = crate::executor::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    assert!(
        executor
            .plan
            .iter()
            .any(|plan| plan.has_lazy_bindings && plan.routed_residency)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    let values: Vec<f32> = (0..64).map(|i| i as f32 * 0.03125 - 1.).collect();
    let input = Tensor::from_f32(&[4, 16], &values).unwrap();
    let router = Tensor::from_f32(&[4, 4], &[0.25; 16]).unwrap();
    let output = executor.run(&[("X", &input), ("router", &router)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), values);
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "one QMoE dispatch must acquire exactly one routed-residency guard"
    );

    // A second dispatch of the same (only) node acquires exactly one more,
    // proving the guard is re-acquired per dispatch rather than leaked or
    // acquired once and reused stale.
    let output = executor.run(&[("X", &input), ("router", &router)]).unwrap();
    assert_eq!(output[0].to_vec_f32(), values);
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

/// A non-QMoE-family node (plain `Identity`) must never trigger routed-
/// residency guard acquisition, proving the dispatch-site gate is scoped to
/// `LazyWeightBoundary::{QMoe, BlockQuantizedMoe}` and not every node.
#[test]
fn non_qmoe_dispatch_never_acquires_a_routed_residency_guard() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 18);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([1, 4]));
    graph.add_input(input);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 4]));
    let node = Node::new(NodeId(0), "Identity", vec![Some(input)], vec![output]);
    graph.insert_node(node);
    graph.add_output(output);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep = WeightDeliveryEp::new(true, deliveries);
    let calls = Arc::clone(&ep.routed_residency_calls);
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();

    let values = Tensor::from_f32(&[1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let _ = executor.run(&[("input", &values)]).unwrap();
    assert_eq!(
        calls.load(Ordering::Relaxed),
        0,
        "a non-QMoE-family node must never acquire a routed-residency guard"
    );
}

#[test]
fn claim_time_optional_input_dtype_is_undefined_not_silently_float32() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 1);
    let data = graph.create_named_value("data", DataType::Float32, static_shape([1]));
    let training_mode = graph.create_named_value("training_mode", DataType::Bool, static_shape([]));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
    graph.add_input(data);
    graph.add_input(training_mode);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "OptionalContract",
        vec![Some(data), None, Some(training_mode)],
        vec![output],
    ));

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(false, deliveries);
    ep.optional_input_contract = true;
    let executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    );
    assert!(
        executor.is_ok(),
        "an omitted optional input must reach supports_op as DataType::Undefined"
    );
}

struct OptionalSlotContractKernel {
    arity: usize,
    deliveries: Arc<std::sync::Mutex<Vec<&'static str>>>,
}

impl Kernel for OptionalSlotContractKernel {
    fn execute(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> nxrt_ep_api::Result<()> {
        assert_eq!(
            inputs.len(),
            self.arity,
            "execution must preserve every optional slot"
        );
        assert_eq!(inputs[0].dtype, DataType::Float32);
        assert!(!inputs[0].is_absent());
        assert!(inputs[1].is_absent());
        assert_eq!(inputs[1].dtype, DataType::Undefined);
        assert_eq!(inputs[2].dtype, DataType::Bool);
        assert!(
            !inputs[2].is_absent(),
            "a present scalar with an empty shape is not an omitted input"
        );
        for input in &inputs[3..] {
            assert!(input.is_absent());
            assert_eq!(input.dtype, DataType::Undefined);
        }
        self.deliveries.lock().unwrap().push("optional.execute");
        // SAFETY: live input/output tensor views are bounded by the executor;
        // the fixture declares a single f32 result with the same byte extent.
        let bytes = unsafe {
            std::slice::from_raw_parts(inputs[0].data_ptr::<u8>(), inputs[0].byte_size())
        };
        WeightDeliveryKernel::copy_bytes(bytes, &mut outputs[0])
    }
}

#[test]
fn optional_input_slots_agree_through_claim_compile_and_public_execution() {
    for encoded in [false, true] {
        for prepared in [false, true] {
            for trailing in [false, true] {
                let mut graph = Graph::new();
                graph.set_opset_import("test.optional", 1);
                let data = graph.create_named_value("data", DataType::Float32, static_shape([1]));
                let training =
                    graph.create_named_value("training", DataType::Bool, static_shape([]));
                let output =
                    graph.create_named_value("output", DataType::Float32, static_shape([1]));
                graph.add_input(data);
                graph.add_input(training);
                graph.add_output(output);
                let mut inputs = vec![Some(data), None, Some(training)];
                if trailing {
                    inputs.extend([None, None]);
                }
                let mut node = Node::new(NodeId(0), "OptionalContract", inputs, vec![output]);
                node.set_domain("test.optional");
                graph.insert_node(node);
                let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
                let mut provider = WeightDeliveryEp::new(false, Arc::clone(&deliveries));
                provider.optional_input_contract = true;
                let provider: Arc<dyn ExecutionProvider> = Arc::new(provider);
                let mut session = if encoded {
                    let bytes =
                        nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))
                            .unwrap();
                    crate::InferenceSession::builder()
                        .model_bytes(bytes.to_vec())
                        .option("optimization", "none")
                        .execution_provider(provider)
                        .build()
                        .unwrap()
                } else {
                    crate::InferenceSession::from_graph_with_provider(
                        graph,
                        Arc::new(WeightStore::new()),
                        std::path::Path::new("."),
                        provider,
                        None,
                    )
                    .unwrap()
                };
                let data = Tensor::from_f32(&[1], &[7.25]).unwrap();
                let training = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
                let bindings = [("data", &data), ("training", &training)];
                if prepared {
                    session
                        .prepare_with_device_bindings(&bindings, &mut [])
                        .unwrap()
                        .require_complete()
                        .unwrap();
                }
                let output = session.run(&bindings).unwrap();
                assert_eq!(output[0].to_vec_f32(), [7.25]);
                let seen = deliveries.lock().unwrap();
                for phase in ["optional.claim", "optional.compile", "optional.execute"] {
                    assert!(
                        seen.contains(&phase),
                        "missing {phase}; encoded={encoded}, prepared={prepared}, trailing={trailing}"
                    );
                }
            }
        }
    }
}

#[test]
fn public_block_moe_accepts_preserved_trailing_optional_inputs() {
    const H: usize = 32;
    let mut expected = None;
    for prepared in [false, true] {
        for trailing in [0, 2, 4, 5] {
            let mut graph = Graph::new();
            graph
                .set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
            let data = graph.create_named_value("data", DataType::Float32, static_shape([1, H]));
            let router =
                graph.create_named_value("router", DataType::Float32, static_shape([1, 2]));
            let output =
                graph.create_named_value("output", DataType::Float32, static_shape([1, H]));
            let mut weight = |name: &str| {
                let shape = vec![2, H, 1, 17];
                let value = graph.create_named_value(
                    name,
                    DataType::Uint8,
                    static_shape(shape.iter().copied()),
                );
                let mut packed = vec![0x22; 2 * H * 17];
                for block in packed.chunks_exact_mut(17) {
                    block[0] = 121;
                }
                graph.set_initializer(
                    value,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(DataType::Uint8, shape, packed)
                            .into(),
                    ),
                );
                value
            };
            let fc1 = weight("fc1");
            let fc2 = weight("fc2");
            let mut inputs = vec![Some(data), Some(router), Some(fc1), None, Some(fc2)];
            inputs.extend(std::iter::repeat_n(None, trailing));
            let mut node = Node::new(NodeId(0), "BlockQuantizedMoE", inputs, vec![output]);
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            for (name, attr) in [
                (
                    "fc1_format",
                    nxrt_ir::Attribute::String(b"mxfp4".to_vec()),
                ),
                (
                    "fc2_format",
                    nxrt_ir::Attribute::String(b"mxfp4".to_vec()),
                ),
                ("block_layout_version", nxrt_ir::Attribute::Int(1)),
                (
                    "activation_type",
                    nxrt_ir::Attribute::String(b"identity".to_vec()),
                ),
                ("k", nxrt_ir::Attribute::Int(1)),
                (
                    "normalize_routing_weights",
                    nxrt_ir::Attribute::Int(1),
                ),
            ] {
                node.attributes.insert(name.into(), attr);
            }
            graph.add_input(data);
            graph.add_input(router);
            graph.add_output(output);
            graph.insert_node(node);
            let bytes = nxrt_loader::encode_model(&nxrt_loader::Model::new(&graph))
                .unwrap();
            let built = crate::InferenceSession::builder()
                .model_bytes(bytes.to_vec())
                .option("optimization", "none")
                .execution_provider(Arc::new(CpuExecutionProvider::new().unwrap()))
                .build();
            if trailing == 5 {
                let Err(error) = built else {
                    panic!("ten positional slots must not be accepted by a nine-input operator");
                };
                let message = error.to_string();
                assert!(
                    message.contains("expected 5 to 9 positional inputs, got 10"),
                    "{message}"
                );
                continue;
            }
            let mut session = built.unwrap();
            let data = Tensor::from_f32(&[1, H], &[0.125; H]).unwrap();
            let router = Tensor::from_f32(&[1, 2], &[4., -4.]).unwrap();
            let bindings = [("data", &data), ("router", &router)];
            if prepared {
                let report = session
                    .prepare_with_device_bindings(&bindings, &mut [])
                    .unwrap();
                assert!(
                    matches!(report, crate::WorkspacePreparationReport::Deferred { .. }),
                    "shape-only preparation cannot infer packed expert strides"
                );
            }
            let output = session.run(&bindings).unwrap();
            let values = output[0].to_vec_f32();
            assert!(values.iter().all(|x| x.is_finite() && *x != 0.));
            assert_eq!(
                *expected.get_or_insert_with(|| output[0].as_bytes().to_vec()),
                output[0].as_bytes()
            );
        }
    }
}

#[test]
fn executor_opens_per_op_span_only_when_tracing_enabled() {
    use nxrt_tracer::TraceContext;

    // Disabled (default noop): no spans recorded, hot path stays quiet.
    {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ep: Arc<dyn ExecutionProvider> =
            Arc::new(WeightDeliveryEp::new(false, Arc::clone(&deliveries)));
        let mut executor =
            crate::executor::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
        let (trace, events) = TraceContext::in_memory();
        trace.set_enabled(false);
        executor.set_trace_context(trace);
        let _ = executor.run(&[]).unwrap();
        drop(executor);
        std::fs::remove_file(path).unwrap();
        assert!(
            events.events().is_empty(),
            "a disabled trace context must not open op spans"
        );
    }

    // Enabled: exactly one op span per executed node, named by op type.
    {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ep: Arc<dyn ExecutionProvider> =
            Arc::new(WeightDeliveryEp::new(false, Arc::clone(&deliveries)));
        let mut executor =
            crate::executor::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
        let (trace, events) = TraceContext::in_memory();
        executor.set_trace_context(trace);
        let _ = executor.run(&[]).unwrap();
        drop(executor);
        std::fs::remove_file(path).unwrap();
        let spans = events.events();
        assert_eq!(spans.len(), 1, "one op span per executed node");
        assert_eq!(spans[0].name, "CopyWeight");
        assert_eq!(spans[0].cat, "op");
    }
}

#[test]
fn op_capture_trace_annotates_span_with_status_and_reason() {
    use nxrt_tracer::TraceContext;

    // Rejected: both a status and the actionable why-not reason land on the
    // active op-span. This is the branch a production model that declines
    // capture would hit; the qwen fixture captures cleanly so it is proven
    // here directly rather than in the live trace.
    {
        let (trace, events) = TraceContext::in_memory();
        {
            let _span = trace.span("MatMulNBits", "op");
            OpCaptureTrace::Rejected(
                "kernel declares CaptureSupport::Unsupported: per-call workspace alloc",
            )
            .annotate();
        }

        let recorded = events.events();
        assert_eq!(recorded.len(), 1);
        let args = recorded[0].args.as_ref().unwrap();
        assert_eq!(args[ARG_CAPTURE_STATUS], "rejected");
        assert!(
            args[ARG_CAPTURE_REASON]
                .as_str()
                .unwrap()
                .contains("CaptureSupport::Unsupported")
        );
    }

    // Captured: status only, no reason (nothing was declined).
    {
        let (trace, events) = TraceContext::in_memory();
        {
            let _span = trace.span("MatMulNBits", "op");
            OpCaptureTrace::Captured.annotate();
        }
        let recorded = events.events();
        let args = recorded[0].args.as_ref().unwrap();
        assert_eq!(args[ARG_CAPTURE_STATUS], "captured");
    }

    // Eager: no capture attempt, so no capture annotation at all.
    {
        let (trace, events) = TraceContext::in_memory();
        {
            let _span = trace.span("MatMulNBits", "op");
            OpCaptureTrace::Eager.annotate();
        }
        let recorded = events.events();
        assert!(
            recorded[0]
                .args
                .as_ref()
                .map(|a| a.get(ARG_CAPTURE_STATUS).is_none())
                .unwrap_or(true),
            "eager ops carry no capture status"
        );
    }
}

#[cfg(feature = "gpu-tests")]
fn sealed_bqmoe_session_graph() -> Graph {
    fn q8_bank(experts: usize, out: usize, input: usize, seed: i8) -> Vec<u8> {
        let blocks = input / 32;
        let mut bytes = vec![0u8; experts * out * blocks * 34];
        for (block_index, block) in bytes.chunks_exact_mut(34).enumerate() {
            block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            for (index, value) in block[2..].iter_mut().enumerate() {
                *value = seed
                    .wrapping_add((block_index as i8).wrapping_mul(3))
                    .wrapping_add(index as i8)
                    .to_ne_bytes()[0];
            }
        }
        bytes
    }

    let mut graph = Graph::new();
    graph.set_opset_import("pkg.nxrt._private", 1);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 32]));
    graph.add_input(x);
    let router = graph.create_named_value("router", DataType::Float32, static_shape([1, 2]));
    graph.add_input(router);
    let add_bank = |graph: &mut Graph, name: &str, shape: Vec<usize>, bytes: Vec<u8>| {
        let value =
            graph.create_named_value(name, DataType::Uint8, static_shape(shape.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(DataType::Uint8, shape, bytes).into(),
            ),
        );
        value
    };
    let fc1 = add_bank(
        &mut graph,
        "gate",
        vec![2, 32, 1, 34],
        q8_bank(2, 32, 32, 3),
    );
    let fc2 = add_bank(
        &mut graph,
        "down",
        vec![2, 32, 1, 34],
        q8_bank(2, 32, 32, 17),
    );
    let fc3 = add_bank(&mut graph, "up", vec![2, 32, 1, 34], q8_bank(2, 32, 32, 41));
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 32]));
    let mut node = Node::new(
        NodeId(0),
        "BlockQuantizedMoE",
        vec![
            Some(x),
            Some(router),
            Some(fc1),
            None,
            Some(fc2),
            None,
            Some(fc3),
        ],
        vec![output],
    );
    node.set_domain("pkg.nxrt._private");
    node.attributes.insert("k".into(), Attribute::Int(2));
    node.attributes.insert(
        "activation_type".into(),
        Attribute::String(b"silu".to_vec()),
    );
    node.attributes
        .insert("normalize_routing_weights".into(), Attribute::Int(1));
    node.attributes
        .insert("swiglu_fusion".into(), Attribute::Int(0));
    for name in ["fc1_format", "fc2_format", "fc3_format"] {
        node.attributes
            .insert(name.into(), Attribute::String(b"q8_0".to_vec()));
    }
    node.attributes
        .insert("block_layout_version".into(), Attribute::Int(1));
    graph.insert_node(node);
    graph.add_output(output);
    graph
}

#[cfg(feature = "gpu-tests")]
fn sealed_bqmoe_cuda_session_for_provider(
    cuda: Arc<nxrt_ep_cuda::CudaExecutionProvider>,
) -> (
    crate::InferenceSession,
    Vec<DeviceIoBinding>,
    Arc<nxrt_ep_cuda::runtime::CudaRuntime>,
) {
    let runtime = Arc::clone(cuda.runtime());
    let mut session = crate::InferenceSession::from_graph_with_provider(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        std::path::Path::new("."),
        cuda,
        None,
    )
    .unwrap();
    let mut bindings = vec![
        session
            .allocate_device_binding(
                "x",
                None::<String>,
                DataType::Float32,
                vec![1, 32],
                vec![1, 32],
            )
            .unwrap(),
        session
            .allocate_device_binding(
                "router",
                None::<String>,
                DataType::Float32,
                vec![1, 2],
                vec![1, 2],
            )
            .unwrap(),
        session
            .allocate_device_output_binding("output", DataType::Float32, vec![1, 32], vec![1, 32])
            .unwrap(),
    ];
    let input = (0..32)
        .flat_map(|index| ((index as f32 - 15.5) / 16.0).to_le_bytes())
        .collect::<Vec<_>>();
    let router = [3.0f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    bindings[0].write_bytes(0, &input).unwrap();
    bindings[1].write_bytes(0, &router).unwrap();
    session
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    bindings[2].read_bytes_range(0, 4).unwrap();
    (session, bindings, runtime)
}

#[cfg(feature = "gpu-tests")]
fn sealed_bqmoe_cuda_session_fixture() -> (
    crate::InferenceSession,
    Vec<DeviceIoBinding>,
    Arc<nxrt_ep_cuda::runtime::CudaRuntime>,
) {
    sealed_bqmoe_cuda_session_for_provider(Arc::new(
        nxrt_ep_cuda::CudaExecutionProvider::new_default().unwrap(),
    ))
}

#[cfg(feature = "gpu-tests")]
#[test]
fn unique_28_bfloat16_executes_in_strict_cuda_session() {
    use nxrt_ep_cuda::{
        CudaExecutionProvider, reset_unique_execution_stats, unique_execution_stats,
    };

    // Pinned ONNX 622adf94d4e720142950aa8178f7357d52e63db0:
    // test_unique_bfloat16_sorted_without_axis, with concrete fixture output
    // extents because the standalone executor preallocates leaf outputs.
    let mut graph = Graph::new();
    graph.set_opset_import("", 28);
    let input_id = graph.create_named_value("x", DataType::BFloat16, static_shape([6]));
    graph.add_input(input_id);
    let outputs = [
        ("y", DataType::BFloat16, 4),
        ("indices", DataType::Int64, 4),
        ("inverse_indices", DataType::Int64, 6),
        ("counts", DataType::Int64, 4),
    ]
    .map(|(name, dtype, len)| graph.create_named_value(name, dtype, static_shape([len])));
    graph.insert_node(Node::new(
        NodeId(0),
        "Unique",
        vec![Some(input_id)],
        outputs.to_vec(),
    ));
    for output in outputs {
        graph.add_output(output);
    }

    let mut cuda = CudaExecutionProvider::new(0).expect("CUDA device 0");
    cuda.initialize(&nxrt_ep_api::EpConfig::default())
        .expect("initialize CUDA");
    let mut executor = crate::executor::session_build::build_with_cuda_requirement(
        graph,
        Arc::new(WeightStore::new()),
        Arc::new(cuda),
        true,
        None,
        &Default::default(),
    )
    .expect("strict CUDA must place Unique-28 without CPU fallback");
    let bytes =
        |values: &[u16]| -> Vec<u8> { values.iter().flat_map(|bits| bits.to_le_bytes()).collect() };
    let x = Tensor::from_raw(
        DataType::BFloat16,
        vec![6],
        &bytes(&[0x4000, 0x3f80, 0x3f80, 0x4040, 0x4080, 0x4040]),
    )
    .unwrap();
    reset_unique_execution_stats();
    let y = executor.run(&[("x", &x)]).expect("native CUDA Unique-28");
    assert_eq!(y.len(), 4);
    assert_eq!(y[0].dtype, DataType::BFloat16);
    assert_eq!(y[0].shape, [4]);
    assert_eq!(y[0].as_bytes(), bytes(&[0x3f80, 0x4000, 0x4040, 0x4080]));
    for (output, expected) in y[1..].iter().zip([
        &[1, 0, 3, 4][..],
        &[1, 0, 0, 2, 3, 2][..],
        &[2, 1, 2, 1][..],
    ]) {
        assert_eq!(output.dtype, DataType::Int64);
        assert_eq!(output.shape, [expected.len()]);
        assert_eq!(output.to_vec_i64(), expected);
    }
    let stats = unique_execution_stats();
    assert_eq!(stats.metadata_launches, 1);
    assert_eq!(stats.materialize_launches, 1);
    assert_eq!(stats.d2h_bytes, 8);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn sealed_bqmoe_executes_through_production_session_path() {
    use nxrt_ep_cpu::kernels::block_quantized_moe::BLOCK_QUANT_MOE_DENSE_EXPANSIONS;
    use nxrt_ep_cuda::CudaExecutionProvider;

    let input_values = (0..32)
        .map(|index| (index as f32 - 15.5) / 16.0)
        .collect::<Vec<_>>();
    let input = Tensor::from_f32(&[1, 32], &input_values).unwrap();
    let router = Tensor::from_f32(&[1, 2], &[3.0, 1.0]).unwrap();

    let mut cpu = crate::executor::session_build::build(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        Arc::new(CpuExecutionProvider::new().unwrap()),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let expected = cpu.run(&[("x", &input), ("router", &router)]).unwrap()[0].to_vec_f32();

    let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
    let runtime = Arc::clone(cuda.runtime());
    let dense_before = BLOCK_QUANT_MOE_DENSE_EXPANSIONS.load(Ordering::Relaxed);
    let mut executor = crate::executor::session_build::build(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda) as Arc<dyn ExecutionProvider>,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let first = executor.run(&[("x", &input), ("router", &router)]).unwrap()[0].to_vec_f32();
    let transfers = runtime.transfer_counts();
    let allocations = runtime.allocation_counts();
    let second = executor.run(&[("x", &input), ("router", &router)]).unwrap()[0].to_vec_f32();
    let after_transfers = runtime.transfer_counts();
    assert_eq!(
        after_transfers.host_to_device - transfers.host_to_device,
        2,
        "only the two host boundary inputs may upload"
    );
    assert_eq!(
        after_transfers.async_host_to_device, transfers.async_host_to_device,
        "sealed weights must not enter the paging transfer path"
    );
    assert_eq!(runtime.allocation_counts(), allocations);
    assert_eq!(
        BLOCK_QUANT_MOE_DENSE_EXPANSIONS.load(Ordering::Relaxed),
        dense_before,
        "CUDA production execution must not enter the CPU dense oracle"
    );
    for (index, ((actual, repeat), expected)) in
        first.iter().zip(&second).zip(&expected).enumerate()
    {
        let tolerance = 3e-3f32.max(expected.abs() * 3e-3);
        assert!(
            (actual - expected).abs() <= tolerance && actual == repeat,
            "output {index}: actual={actual} repeat={repeat} expected={expected}"
        );
    }

    let mut bindings = vec![
        executor
            .allocate_device_binding(
                "x".into(),
                None,
                DataType::Float32,
                vec![1, 32],
                vec![1, 32],
            )
            .unwrap(),
        executor
            .allocate_device_binding(
                "router".into(),
                None,
                DataType::Float32,
                vec![1, 2],
                vec![1, 2],
            )
            .unwrap(),
        executor
            .allocate_device_output_binding(
                "output".into(),
                DataType::Float32,
                vec![1, 32],
                vec![1, 32],
            )
            .unwrap(),
    ];
    let input_bytes = input_values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect::<Vec<_>>();
    let router_bytes = [3.0f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    bindings[0].write_bytes(0, &input_bytes).unwrap();
    bindings[1].write_bytes(0, &router_bytes).unwrap();
    executor
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    bindings[2].read_bytes_range(0, 4).unwrap();
    let (_, positive_allocations) = count_host_allocations(|| {
        let layout = Layout::from_size_align(64, 64).unwrap();
        unsafe {
            let ptr = std::alloc::alloc(layout);
            assert!(!ptr.is_null(), "positive-control allocation");
            std::hint::black_box(ptr);
            std::alloc::dealloc(ptr, layout);
        }
    });
    assert_eq!(
        positive_allocations, 1,
        "host-allocation falsifier must observe the one intentional allocation"
    );
    assert_eq!(
        HOST_ALLOCATION_SIZES.with(Cell::get)[0],
        64,
        "host-allocation falsifier must report the intentional 64-byte layout"
    );
    eprintln!(
        "validation-allocation positive-control allocations={positive_allocations} sizes={:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    let lock_before = runtime.graph_lifecycle_lock_acquisition_count();
    runtime.test_acquire_graph_lifecycle_lock().unwrap();
    assert!(
        runtime.graph_lifecycle_lock_acquisition_count() > lock_before,
        "graph-lock falsifier"
    );
    let route_lock_before = cuda.route_state_lock_acquisition_count();
    cuda.test_acquire_route_state_lock();
    assert_eq!(
        cuda.route_state_lock_acquisition_count(),
        route_lock_before + 1,
        "route-state lock falsifier must observe the intentional acquisition"
    );
    let alloc_before = runtime.allocation_counts();
    let transfer_before = runtime.transfer_counts();
    let sync_before = runtime.forced_synchronization_count();
    let control_ptr = runtime.alloc_raw(4).unwrap();
    assert!(
        runtime.allocation_counts().allocations > alloc_before.allocations,
        "CUDA allocation falsifier"
    );
    // SAFETY: `control_ptr` is a live four-byte allocation.
    unsafe {
        runtime.htod(&17u32.to_ne_bytes(), control_ptr).unwrap();
    }
    assert!(
        runtime.transfer_counts().host_to_device > transfer_before.host_to_device,
        "H2D transfer falsifier"
    );
    let mut control_value = [0u8; 4];
    // SAFETY: both source and destination cover four bytes.
    unsafe {
        runtime.dtoh(&mut control_value, control_ptr).unwrap();
    }
    assert_eq!(u32::from_ne_bytes(control_value), 17);
    assert!(
        runtime.forced_synchronization_count() > sync_before,
        "forced synchronization falsifier"
    );
    // SAFETY: `control_ptr` is still owned by this runtime and is freed once.
    unsafe {
        runtime.free_raw(control_ptr).unwrap();
    }
    runtime.test_drain_raw_pool();
    assert!(
        runtime.allocation_counts().frees > alloc_before.frees,
        "CUDA free falsifier"
    );

    let preparation_before = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
    let mut preparation_control = crate::executor::session_build::build(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        Arc::new(CudaExecutionProvider::new_default().unwrap()),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    preparation_control
        .run(&[("x", &input), ("router", &router)])
        .unwrap();
    let preparation_after = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
    assert!(
        preparation_after.format_parse_calls > preparation_before.format_parse_calls,
        "format-parse falsifier"
    );
    assert!(
        preparation_after.workspace_layout_builds > preparation_before.workspace_layout_builds,
        "workspace-layout falsifier"
    );
    drop(preparation_control);

    let route_locks = cuda.route_state_lock_acquisition_count();
    let route_boundary_calls = cuda.route_request_boundary_call_count();
    let route_diag = (
        cuda.route_residency_diagnostics().boundaries(),
        cuda.route_residency_diagnostics().applied(),
        cuda.route_residency_diagnostics().rejected(),
        cuda.route_residency_diagnostics().empty(),
    );
    const MEASURED_REQUESTS: u64 = 8;
    let mut host_allocations = 0;
    let mut output_prefix = [0u8; 4];
    for _ in 0..MEASURED_REQUESTS {
        let allocations = runtime.allocation_counts();
        let transfers = runtime.transfer_counts();
        let synchronizations = runtime.forced_synchronization_count();
        let preparation = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
        let locks = runtime.graph_lifecycle_lock_acquisition_count();
        let validation_registry_locks = runtime.validation_registry_lock_acquisition_count();
        let submissions = runtime.validation_submission_count();
        let (_, request_allocations) = count_host_allocations(|| {
            executor
                .run_with_device_bindings(&[], &mut bindings)
                .unwrap();
        });
        host_allocations += request_allocations;
        assert_eq!(runtime.allocation_counts(), allocations);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(runtime.forced_synchronization_count(), synchronizations);
        assert_eq!(
            nxrt_ep_cuda::block_quantized_moe_preparation_counts(),
            preparation
        );
        assert_eq!(runtime.graph_lifecycle_lock_acquisition_count(), locks);
        assert_eq!(
            runtime.validation_registry_lock_acquisition_count(),
            validation_registry_locks
        );
        assert_eq!(runtime.validation_submission_count() - submissions, 1);
        bindings[2].read_bytes_into(&mut output_prefix).unwrap();
    }
    assert_eq!(
        host_allocations,
        0,
        "warmed production Executor allocations: {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    assert_eq!(
        cuda.route_state_lock_acquisition_count(),
        route_locks,
        "default-off warmed requests must acquire zero route-state locks"
    );
    assert_eq!(
        cuda.route_request_boundary_call_count(),
        route_boundary_calls,
        "default-off warmed requests must not enter the route boundary"
    );
    assert_eq!(
        (
            cuda.route_residency_diagnostics().boundaries(),
            cuda.route_residency_diagnostics().applied(),
            cuda.route_residency_diagnostics().rejected(),
            cuda.route_residency_diagnostics().empty(),
        ),
        route_diag,
        "default-off warmed requests must perform no producer or telemetry work"
    );
    eprintln!(
        "route-default-off warmed-production requests={MEASURED_REQUESTS} \
         allocations={host_allocations} route_locks=0 boundary_calls=0"
    );

    assert!(matches!(
        executor
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    let allocations = runtime.allocation_counts();
    let transfers = runtime.transfer_counts();
    let synchronizations = runtime.forced_synchronization_count();
    let preparation = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
    let locks = runtime.graph_lifecycle_lock_acquisition_count();
    let validation_registry_locks = runtime.validation_registry_lock_acquisition_count();
    let submissions = runtime.validation_submission_count();
    let route_locks = cuda.route_state_lock_acquisition_count();
    let route_boundary_calls = cuda.route_request_boundary_call_count();
    let (replayed, host_allocations) =
        count_host_allocations(|| executor.replay_device_graph(&mut bindings));
    assert!(replayed.unwrap());
    assert_eq!(
        host_allocations,
        0,
        "production graph replay allocations: {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    assert_eq!(runtime.allocation_counts(), allocations);
    assert_eq!(runtime.transfer_counts(), transfers);
    assert_eq!(runtime.forced_synchronization_count(), synchronizations);
    assert_eq!(
        nxrt_ep_cuda::block_quantized_moe_preparation_counts(),
        preparation
    );
    assert_eq!(
        runtime.graph_lifecycle_lock_acquisition_count(),
        locks,
        "first captured launch lifecycle locks"
    );
    assert_eq!(
        runtime.validation_registry_lock_acquisition_count(),
        validation_registry_locks,
        "first captured launch validation-registry locks"
    );
    assert_eq!(
        runtime.validation_submission_count() - submissions,
        1,
        "first captured launch measurement must execute exactly one real submission"
    );
    assert_eq!(cuda.route_state_lock_acquisition_count(), route_locks);
    assert_eq!(
        cuda.route_request_boundary_call_count(),
        route_boundary_calls
    );
    eprintln!(
        "validation-allocation first-captured-launch allocations={host_allocations} submissions=1"
    );
    bindings[2].read_bytes_range(0, 4).unwrap();

    let route_locks = cuda.route_state_lock_acquisition_count();
    let route_boundary_calls = cuda.route_request_boundary_call_count();
    let mut host_allocations = 0;
    for _ in 0..MEASURED_REQUESTS {
        let allocations = runtime.allocation_counts();
        let transfers = runtime.transfer_counts();
        let synchronizations = runtime.forced_synchronization_count();
        let preparation = nxrt_ep_cuda::block_quantized_moe_preparation_counts();
        let locks = runtime.graph_lifecycle_lock_acquisition_count();
        let validation_registry_locks = runtime.validation_registry_lock_acquisition_count();
        let submissions = runtime.validation_submission_count();
        let (_, replay_allocations) = count_host_allocations(|| {
            assert!(executor.replay_device_graph(&mut bindings).unwrap());
        });
        host_allocations += replay_allocations;
        assert_eq!(runtime.allocation_counts(), allocations);
        assert_eq!(runtime.transfer_counts(), transfers);
        assert_eq!(runtime.forced_synchronization_count(), synchronizations);
        assert_eq!(
            nxrt_ep_cuda::block_quantized_moe_preparation_counts(),
            preparation
        );
        assert_eq!(runtime.graph_lifecycle_lock_acquisition_count(), locks);
        assert_eq!(
            runtime.validation_registry_lock_acquisition_count(),
            validation_registry_locks
        );
        assert_eq!(runtime.validation_submission_count() - submissions, 1);
        bindings[2].read_bytes_into(&mut output_prefix).unwrap();
    }
    assert_eq!(
        host_allocations,
        0,
        "production graph replay allocations: {:?}",
        HOST_ALLOCATION_SIZES.with(Cell::get)
    );
    assert_eq!(
        cuda.route_state_lock_acquisition_count(),
        route_locks,
        "default-off graph replay must acquire zero route-state locks"
    );
    assert_eq!(
        cuda.route_request_boundary_call_count(),
        route_boundary_calls,
        "default-off graph replay must not enter the route boundary"
    );
    eprintln!(
        "route-default-off replay requests={MEASURED_REQUESTS} allocations={host_allocations} \
         route_locks=0 boundary_calls=0"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn sealed_bqmoe_supported_observer_accumulates_eager_and_replay() {
    use nxrt_ep_cuda::CudaExecutionProvider;

    const BANK_BYTES: u64 = 6_528;
    const ROUTE_BYTES: u64 = 6_528;

    let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
    let mut session = crate::InferenceSession::from_graph_with_provider(
        sealed_bqmoe_session_graph(),
        Arc::new(WeightStore::new()),
        std::path::Path::new("."),
        cuda,
        None,
    )
    .unwrap();
    let mut bindings = vec![
        session
            .allocate_device_binding(
                "x",
                None::<String>,
                DataType::Float32,
                vec![1, 32],
                vec![1, 32],
            )
            .unwrap(),
        session
            .allocate_device_binding(
                "router",
                None::<String>,
                DataType::Float32,
                vec![1, 2],
                vec![1, 2],
            )
            .unwrap(),
        session
            .allocate_device_output_binding("output", DataType::Float32, vec![1, 32], vec![1, 32])
            .unwrap(),
    ];
    let input = (0..32)
        .flat_map(|index| ((index as f32 - 15.5) / 16.0).to_le_bytes())
        .collect::<Vec<_>>();
    let router = [3.0f32, 1.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    bindings[0].write_bytes(0, &input).unwrap();
    bindings[1].write_bytes(0, &router).unwrap();
    session
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();

    let mut observer = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 77,
        })
        .unwrap();
    let load = observer.snapshot().unwrap();
    assert_eq!(load.phase, crate::BlockQuantizedMoeTrafficPhase::Load);
    assert_eq!(load.request_id, 77);
    assert_eq!(load.traffic.uploaded_whole_bank_bytes, BANK_BYTES);
    assert_eq!(load.traffic.committed_whole_bank_bytes, BANK_BYTES);
    assert_eq!(load.traffic.logical_route_demand_bytes, 0);
    assert_eq!(load.traffic.unique_selected_expert_bytes, 0);
    assert_eq!(load.traffic.physical_dram_bytes, None);
    assert_eq!(load.traffic.page_ins, 0);
    assert_eq!(load.traffic.byte_hit_rate, None);

    observer
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    observer
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    let eager = observer.snapshot().unwrap();
    assert_eq!(eager.phase, crate::BlockQuantizedMoeTrafficPhase::Decode);
    assert_eq!(eager.traffic.logical_route_demand_bytes, ROUTE_BYTES);
    assert_eq!(eager.traffic.unique_selected_expert_bytes, ROUTE_BYTES);

    observer
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    assert!(matches!(
        observer
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    observer
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    assert!(observer.replay_device_graph(&mut bindings).unwrap());
    let replay = observer.snapshot().unwrap();
    assert_eq!(replay.traffic.logical_route_demand_bytes, ROUTE_BYTES);
    assert_eq!(replay.traffic.unique_selected_expert_bytes, ROUTE_BYTES);
    assert!(observer.replay_device_graph(&mut bindings).unwrap());
    let repeated = observer.snapshot().unwrap();
    assert_eq!(repeated.traffic.logical_route_demand_bytes, ROUTE_BYTES * 2);
    assert_eq!(repeated.traffic.unique_selected_expert_bytes, ROUTE_BYTES);
    drop(observer);
    assert_eq!(session.captured_graph_segment_count(), 0);
    let observer = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 78,
        })
        .unwrap();
    observer.finish().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn shared_provider_graphs_are_owner_scoped_repeatable_and_logical_shape_safe() {
    use nxrt_ep_cuda::CudaExecutionProvider;

    let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
    let (mut first, mut first_bindings, _runtime) =
        sealed_bqmoe_cuda_session_for_provider(Arc::clone(&cuda));
    let (mut second, mut second_bindings, _runtime) =
        sealed_bqmoe_cuda_session_for_provider(Arc::clone(&cuda));

    assert!(matches!(
        first
            .try_capture_with_device_bindings(&[], &mut first_bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    let first_token = first.exec.cap().device_graph_token.unwrap();
    assert!(matches!(
        second
            .try_capture_with_device_bindings(&[], &mut second_bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    let second_token = second.exec.cap().device_graph_token.unwrap();
    assert_ne!(first_token.owner(), second_token.owner());

    assert!(first.replay_device_graph(&mut first_bindings).unwrap());
    first_bindings[2].read_bytes_range(0, 4).unwrap();
    assert!(second.replay_device_graph(&mut second_bindings).unwrap());
    second_bindings[2].read_bytes_range(0, 4).unwrap();

    let wrong_owner = nxrt_ep_api::DeviceGraphToken::new(
        nxrt_ep_api::DeviceGraphOwner::new(),
        first_token.slot(),
        first_token.generation(),
    );
    let error = cuda.replay_owned_device_graph(wrong_owner).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("retired executor-owned CUDA graph"),
        "wrong-owner replay must fail closed: {error}"
    );

    assert!(matches!(
        first
            .try_capture_with_device_bindings(&[], &mut first_bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    let recaptured = first.exec.cap().device_graph_token.unwrap();
    assert_eq!(recaptured.owner(), first_token.owner());
    assert!(
        recaptured.generation() > first_token.generation(),
        "repeated capture must mint a new installation generation"
    );
    assert!(second.replay_device_graph(&mut second_bindings).unwrap());
    second_bindings[2].read_bytes_range(0, 4).unwrap();

    first_bindings[2].set_logical_shape(vec![1, 16]).unwrap();
    let error = first.replay_device_graph(&mut first_bindings).unwrap_err();
    assert!(
        error.to_string().contains("logical/physical shape"),
        "same-allocation logical shape change must invalidate replay: {error}"
    );
    assert_eq!(first.exec.cap().device_graph_token, None);

    first_bindings[2].set_logical_shape(vec![1, 32]).unwrap();
    assert!(matches!(
        first
            .try_capture_with_device_bindings(&[], &mut first_bindings)
            .unwrap(),
        DeviceGraphCaptureResult::Captured(_)
    ));
    assert!(first.replay_device_graph(&mut first_bindings).unwrap());
    first_bindings[2].read_bytes_range(0, 4).unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn supported_observer_rejects_every_corrupt_device_record_field() {
    use nxrt_ep_cuda::kernels::block_quantized_moe::BlockQuantizedMoeTrafficFaultForTest::{
        ForeignRequest, NonTopKMultipleCount, Overflow, Poison, StaleEpoch, WrongDevice,
    };
    const ROUTE_BYTES: u64 = 6_528;

    let (mut session, mut bindings, _runtime) = sealed_bqmoe_cuda_session_fixture();
    let mut observer = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 91,
        })
        .unwrap();

    for (fault, expected) in [
        (Poison, "poison"),
        (Overflow, "overflow"),
        (StaleEpoch, "epoch mismatch"),
        (ForeignRequest, "request mismatch"),
        (WrongDevice, "device mismatch"),
        (NonTopKMultipleCount, "impossible"),
    ] {
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
            .unwrap();
        observer
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let clean = observer.snapshot().unwrap();
        assert_eq!(
            clean.traffic.logical_route_demand_bytes, ROUTE_BYTES,
            "{fault:?}: positive control must publish the validated top-k route extent"
        );
        observer.inject_fault_for_test(fault).unwrap();
        let error = observer.snapshot().unwrap_err();
        assert!(
            error.to_string().contains(expected),
            "{fault:?} must fail through the public typed observer: {error}"
        );
    }

    observer
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    observer.finish().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
fn shared_cuda_provider_foreign_teardown_preserves_owned_validation_error() {
    use nxrt_ep_cuda::CudaExecutionProvider;

    #[derive(Clone, Copy, Debug)]
    enum ForeignAction {
        BindingDrop,
        ExecutorDrop,
        GraphReset,
    }

    for action in [
        ForeignAction::BindingDrop,
        ForeignAction::ExecutorDrop,
        ForeignAction::GraphReset,
    ] {
        let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
        let (mut owner, mut owner_bindings, runtime) =
            sealed_bqmoe_cuda_session_for_provider(Arc::clone(&cuda));
        let (foreign, mut foreign_bindings, _) =
            sealed_bqmoe_cuda_session_for_provider(Arc::clone(&cuda));

        owner
            .run_with_device_bindings(&[], &mut owner_bindings)
            .expect("the owner must submit one deferred device-bound run");
        let flags = 0x40u32.to_ne_bytes();
        // SAFETY: GPU-test-only fault injection into the runtime's live
        // validation word, ordered after the owner's submitted work.
        unsafe {
            runtime.htod(&flags, runtime.capture_error_ptr()).unwrap();
        }

        let sync_before = runtime.forced_synchronization_count();
        let mut foreign = Some(foreign);
        match action {
            ForeignAction::BindingDrop => drop(foreign_bindings.remove(2)),
            ForeignAction::ExecutorDrop => drop(foreign.take()),
            ForeignAction::GraphReset => {
                assert!(!foreign.as_mut().unwrap().reset_device_graph().unwrap());
            }
        }
        assert!(
            runtime.forced_synchronization_count() > sync_before,
            "{action:?}: positive control must prove the foreign teardown/reset synchronized"
        );

        for observation in 1..=2 {
            let error = owner_bindings[2].read_bytes_range(0, 4).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("device validation failed (flags=0x40)"),
                "{action:?} observation {observation}: the owner's sticky failure must survive: \
                 {error}"
            );
        }
        drop(owner_bindings);
        drop(owner);
        drop(foreign_bindings);
        drop(foreign);
        assert_eq!(
            runtime.registered_validation_owner_count(),
            0,
            "{action:?}: executor/binding teardown must retire every owner-scoped slot"
        );
    }
}

#[cfg(feature = "gpu-tests")]
#[test]
fn isolated_raw_reset_cannot_clear_an_active_owner_generation() {
    let (mut owner, mut bindings, runtime) = sealed_bqmoe_cuda_session_fixture();
    owner
        .run_with_device_bindings(&[], &mut bindings)
        .expect("owner submits one deferred run");
    let flags = 0x40u32.to_ne_bytes();
    unsafe {
        runtime.htod(&flags, runtime.capture_error_ptr()).unwrap();
    }
    let reset_error = unsafe { runtime.reset_capture_error_for_isolated_test() }
        .expect_err("even the test-only raw reset must reject an active generation");
    assert!(
        reset_error.to_string().contains("phase Active"),
        "reset refusal must identify the active authority: {reset_error}"
    );
    let error = bindings[2].read_bytes_range(0, 4).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("device validation failed (flags=0x40)"),
        "refused raw reset must preserve the owner's pending failure: {error}"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn concurrent_consume_and_executor_drop_share_exactly_one_cleanup() {
    use nxrt_ep_cuda::CudaExecutionProvider;

    const ITERATIONS: u64 = 16;
    let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
    let runtime = Arc::clone(cuda.runtime());
    for iteration in 0..ITERATIONS {
        let (mut owner, mut bindings, _) =
            sealed_bqmoe_cuda_session_for_provider(Arc::clone(&cuda));
        let cleanup_before = runtime.validation_cleanup_count();
        owner
            .run_with_device_bindings(&[], &mut bindings)
            .expect("owner submits one deferred run");
        unsafe {
            runtime
                .htod(&0x40u32.to_ne_bytes(), runtime.capture_error_ptr())
                .unwrap();
        }

        runtime.pause_validation_consumer_for_test(true);
        let mut output = bindings.remove(2);
        let consumer = std::thread::spawn(move || {
            let first = output.read_bytes_range(0, 4).unwrap_err().to_string();
            let second = output.read_bytes_range(0, 4).unwrap_err().to_string();
            drop(output);
            (first, second)
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !runtime.validation_consumer_claimed_for_test() {
            assert!(
                std::time::Instant::now() < deadline,
                "iteration {iteration}: binding consumer did not claim validation cleanup \
                 authority"
            );
            std::thread::yield_now();
        }

        let dropper = std::thread::spawn(move || drop(owner));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert!(
            !dropper.is_finished(),
            "iteration {iteration}: executor Drop must wait for the legitimate consuming \
             recipient"
        );
        runtime.pause_validation_consumer_for_test(false);
        dropper.join().expect("executor Drop must not panic");
        let (first, second) = consumer.join().expect("binding consumer must not panic");
        for (observation, error) in [(1, first), (2, second)] {
            assert!(
                error.contains("device validation failed (flags=0x40)"),
                "iteration {iteration} sticky observation {observation} lost the exact result: \
                 {error}"
            );
        }
        drop(bindings);
        assert_eq!(
            runtime.validation_cleanup_count() - cleanup_before,
            1,
            "iteration {iteration}: the Active -> Consuming CAS must assign exactly one cleanup"
        );
        assert_eq!(
            runtime.registered_validation_owner_count(),
            0,
            "iteration {iteration}: concurrent consume-vs-Drop leaked owner slots"
        );
    }
    assert_eq!(
        runtime.registered_validation_owner_count(),
        0,
        "concurrent consume-vs-Drop must retire every owner slot"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn isolated_reset_and_begin_linearize_through_one_atomic_authority() {
    use nxrt_ep_cuda::CudaExecutionProvider;

    let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
    let runtime = Arc::clone(cuda.runtime());
    let mut registration = cuda.register_device_validation_owner().unwrap();
    const ITERATIONS: u64 = 16;
    let cleanup_before = runtime.validation_cleanup_count();
    for iteration in 0..ITERATIONS {
        runtime.pause_validation_reset_for_test(true);
        let reset_runtime = Arc::clone(&runtime);
        let resetter = std::thread::spawn(move || unsafe {
            reset_runtime.reset_capture_error_for_isolated_test()
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !runtime.validation_reset_claimed_for_test() {
            assert!(
                std::time::Instant::now() < deadline,
                "iteration {iteration}: isolated reset did not claim the coordinator"
            );
            std::thread::yield_now();
        }
        let begin_error = cuda
            .begin_device_validation(&registration)
            .expect_err("begin must fail closed while reset owns the atomic authority");
        assert!(
            begin_error.to_string().contains("Resetting"),
            "iteration {iteration}: begin refusal must identify the conflicting phase: \
             {begin_error}"
        );
        runtime.pause_validation_reset_for_test(false);
        resetter
            .join()
            .expect("isolated reset thread must not panic")
            .expect("the reset that linearized first must complete");

        let token = cuda.begin_device_validation(&registration).unwrap();
        cuda.activate_device_validation(token).unwrap();
        unsafe {
            runtime
                .htod(&0x40u32.to_ne_bytes(), runtime.capture_error_ptr())
                .unwrap();
        }
        let reset_error = unsafe { runtime.reset_capture_error_for_isolated_test() }
            .expect_err("reset must fail closed after begin/activation linearizes");
        assert!(
            reset_error.to_string().contains("Active"),
            "iteration {iteration}: reset refusal must identify the active generation: \
             {reset_error}"
        );
        cuda.sync().unwrap();
        assert_eq!(
            cuda.consume_device_validation_error(&registration, token)
                .unwrap(),
            0x40,
            "iteration {iteration}: failed reset must never clear active work"
        );
        assert_eq!(
            runtime.check_capture_error().unwrap(),
            0,
            "iteration {iteration}: consuming cleanup must leave the latch clear"
        );
    }
    assert_eq!(
        runtime.validation_cleanup_count() - cleanup_before,
        ITERATIONS,
        "each activated generation must have exactly one cleanup"
    );
    cuda.unregister_device_validation_owner(&mut registration)
        .unwrap();
    assert_eq!(runtime.registered_validation_owner_count(), 0);
}

#[cfg(feature = "gpu-tests")]
#[test]
fn cuda_owner_slot_preserves_old_receipt_across_96_later_submissions() {
    use nxrt_ep_cuda::CudaExecutionProvider;

    const LATER_SUBMISSIONS: u64 = 96;
    let cuda = CudaExecutionProvider::new_default().unwrap();
    let runtime = cuda.runtime();
    let mut old_owner = cuda.register_device_validation_owner().unwrap();
    let mut old_sibling = cuda.register_device_validation_owner().unwrap();

    let old_submitter_token = cuda.begin_device_validation(&old_owner).unwrap();
    let old_sibling_token = cuda
        .add_device_validation_recipient(old_submitter_token, &old_sibling)
        .unwrap();
    cuda.activate_device_validation(old_submitter_token)
        .unwrap();
    let flags = 0x40u32.to_ne_bytes();
    unsafe {
        runtime.htod(&flags, runtime.capture_error_ptr()).unwrap();
    }
    cuda.sync().unwrap();
    assert_eq!(
        cuda.consume_device_validation_error(&old_sibling, old_sibling_token)
            .unwrap(),
        0x40
    );

    for _ in 0..LATER_SUBMISSIONS {
        let mut owner = cuda.register_device_validation_owner().unwrap();
        let token = cuda.begin_device_validation(&owner).unwrap();
        cuda.activate_device_validation(token).unwrap();
        cuda.sync().unwrap();
        assert_eq!(
            cuda.consume_device_validation_error(&owner, token).unwrap(),
            0
        );
        cuda.unregister_device_validation_owner(&mut owner).unwrap();
    }

    assert_eq!(
        cuda.consume_device_validation_error(&old_owner, old_submitter_token)
            .unwrap(),
        0x40,
        "the old exact receipt must not be overwritten by later owners"
    );
    let replacement = cuda.begin_device_validation(&old_owner).unwrap();
    cuda.activate_device_validation(replacement).unwrap();
    let stale = cuda
        .consume_device_validation_error(&old_owner, old_submitter_token)
        .expect_err("an overwritten owner generation must fail closed");
    assert!(stale.to_string().contains("stale"));
    cuda.sync().unwrap();
    assert_eq!(
        cuda.consume_device_validation_error(&old_owner, replacement)
            .unwrap(),
        0,
        "stale-token rejection must not consume or poison the replacement generation"
    );
    assert_eq!(
        cuda.consume_device_validation_error(&old_sibling, old_sibling_token)
            .unwrap(),
        0x40,
        "reusing one owner slot must not overwrite its sibling's independent completed slot"
    );
    cuda.unregister_device_validation_owner(&mut old_sibling)
        .unwrap();
    cuda.unregister_device_validation_owner(&mut old_owner)
        .unwrap();
    assert_eq!(runtime.registered_validation_owner_count(), 0);
    assert_eq!(runtime.validation_submission_count(), LATER_SUBMISSIONS + 2);
    eprintln!(
        "cuda-validation-lifetime old_receipt_flags=0x40 later_submissions={LATER_SUBMISSIONS} \
         leaked_owner_slots=0"
    );
}

#[cfg(feature = "gpu-tests")]
#[test]
fn observer_reset_finish_drop_and_panic_consume_pending_validation() {
    fn poison_validation(runtime: &nxrt_ep_cuda::runtime::CudaRuntime) {
        let flags = 0x40u32.to_ne_bytes();
        // SAFETY: the runtime owns a live four-byte validation word for its
        // lifetime; this GPU-test-only injection emulates an asynchronous
        // kernel reporting a bounds violation after submission.
        unsafe {
            runtime.htod(&flags, runtime.capture_error_ptr()).unwrap();
        }
    }

    let (mut session, mut bindings, runtime) = sealed_bqmoe_cuda_session_fixture();

    let mut reset_observer = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 101,
        })
        .unwrap();
    reset_observer
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    poison_validation(&runtime);
    let reset_error = reset_observer
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap_err();
    assert!(reset_error.to_string().contains("flags=0x40"));
    reset_observer
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    reset_observer.finish().unwrap();

    let mut finish_observer = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 102,
        })
        .unwrap();
    finish_observer
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    poison_validation(&runtime);
    let finish_error = finish_observer.finish().unwrap_err();
    assert!(finish_error.to_string().contains("flags=0x40"));

    {
        let mut drop_observer = session
            .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
                request_id: 103,
            })
            .unwrap();
        drop_observer
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        poison_validation(&runtime);
    }

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut panic_observer = session
            .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
                request_id: 104,
            })
            .unwrap();
        panic_observer
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        poison_validation(&runtime);
        panic!("forced observer unwind");
    }));
    assert!(panic.is_err());

    let mut healthy = session
        .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
            request_id: 105,
        })
        .expect("drop and unwind cleanup must leave the session reusable");
    healthy
        .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
        .unwrap();
    healthy
        .run_with_device_bindings(&[], &mut bindings)
        .unwrap();
    healthy.snapshot().unwrap();
    healthy.finish().unwrap();
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "opt-in official GLM-5.2 checkpoint proof; set ONNX_GENAI_GLM52_UD_IQ1S_CHECKPOINT"]
fn glm52_real_gated_top8_runs_through_production_session_with_f64_oracle() {
    use nxrt_ep_cpu::kernels::block_quantized_moe::{
        BLOCK_QUANT_MOE_DENSE_EXPANSIONS, decode_expert_projection_f64,
    };
    use nxrt_ep_cuda::CudaExecutionProvider;

    const H: usize = 6144;
    const I: usize = 2048;
    const EXPERTS: usize = 256;
    const K: usize = 8;

    struct Case {
        label: &'static str,
        shard: &'static str,
        gate_format: &'static str,
        down_format: &'static str,
        gate_offset: usize,
        up_offset: usize,
        down_offset: usize,
        expected_per_expert: u64,
    }

    fn format_info(format: &str) -> (usize, usize) {
        match format {
            "iq1_s" => (256, 50),
            "iq2_xxs" => (256, 66),
            "iq3_xxs" => (256, 98),
            "iq4_xs" => (256, 136),
            "q2_k" => (256, 84),
            "q3_k" => (256, 110),
            _ => panic!("unexpected real-checkpoint format {format}"),
        }
    }

    fn projection_len(format: &str, out_features: usize, in_features: usize) -> usize {
        let (qk, block_bytes) = format_info(format);
        EXPERTS * out_features * (in_features / qk) * block_bytes
    }

    fn real_graph(path: &std::path::Path, case: &Case) -> (Graph, [ValueId; 3]) {
        let mut graph = Graph::new();
        graph.set_opset_import("pkg.nxrt._private", 1);
        let rows = graph.intern_symbol("rows");
        let x = graph.create_named_value(
            "x",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(H)],
        );
        graph.add_input(x);
        let router = graph.create_named_value(
            "router",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(EXPERTS)],
        );
        graph.add_input(router);
        let add_external = |graph: &mut Graph,
                            name: &str,
                            format: &str,
                            offset: usize,
                            out_features: usize,
                            in_features: usize| {
            let (qk, block_bytes) = format_info(format);
            let dims = vec![EXPERTS, out_features, in_features / qk, block_bytes];
            let value =
                graph.create_named_value(name, DataType::Uint8, static_shape(dims.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::External {
                    path: path.to_path_buf(),
                    offset,
                    length: projection_len(format, out_features, in_features),
                    dtype: DataType::Uint8,
                    dims,
                },
            );
            value
        };
        let gate = add_external(&mut graph, "gate", case.gate_format, case.gate_offset, I, H);
        let down = add_external(&mut graph, "down", case.down_format, case.down_offset, H, I);
        let up = add_external(&mut graph, "up", case.gate_format, case.up_offset, I, H);
        let output = graph.create_named_value(
            "output",
            DataType::Float32,
            vec![Dim::Symbolic(rows), Dim::Static(H)],
        );
        let mut node = Node::new(
            NodeId(0),
            "BlockQuantizedMoE",
            vec![
                Some(x),
                Some(router),
                Some(gate),
                None,
                Some(down),
                None,
                Some(up),
            ],
            vec![output],
        );
        node.set_domain("pkg.nxrt._private");
        node.attributes.insert("k".into(), Attribute::Int(K as i64));
        node.attributes.insert(
            "activation_type".into(),
            Attribute::String(b"silu".to_vec()),
        );
        node.attributes
            .insert("normalize_routing_weights".into(), Attribute::Int(1));
        node.attributes
            .insert("swiglu_fusion".into(), Attribute::Int(0));
        node.attributes.insert(
            "fc1_format".into(),
            Attribute::String(case.gate_format.as_bytes().to_vec()),
        );
        node.attributes.insert(
            "fc2_format".into(),
            Attribute::String(case.down_format.as_bytes().to_vec()),
        );
        node.attributes.insert(
            "fc3_format".into(),
            Attribute::String(case.gate_format.as_bytes().to_vec()),
        );
        node.attributes
            .insert("block_layout_version".into(), Attribute::Int(1));
        graph.insert_node(node);
        graph.add_output(output);
        (graph, [gate, down, up])
    }

    fn router_for(ids: &[usize; K]) -> Vec<f32> {
        let mut logits = vec![-50.0f32; EXPERTS];
        for (rank, &expert) in ids.iter().enumerate() {
            logits[expert] = (K - rank) as f32;
        }
        logits
    }

    fn router_rows<const ROWS: usize>(routes: [&[usize; K]; ROWS]) -> Vec<f32> {
        routes.into_iter().flat_map(router_for).collect()
    }

    fn f64_oracle(
        case: &Case,
        store: &WeightStore,
        graph: &Graph,
        weights: [ValueId; 3],
        input: &[f32],
        ids: &[usize; K],
    ) -> Vec<f64> {
        let banks = weights.map(|value| {
            store
                .bytes(graph.initializer(value).unwrap())
                .unwrap()
        });
        let gate_stride = projection_len(case.gate_format, I, H) / EXPERTS;
        let down_stride = projection_len(case.down_format, H, I) / EXPERTS;
        let logits = router_for(ids);
        let maximum = ids
            .iter()
            .map(|&expert| f64::from(logits[expert]))
            .fold(f64::NEG_INFINITY, f64::max);
        let denominator: f64 = ids
            .iter()
            .map(|&expert| (f64::from(logits[expert]) - maximum).exp())
            .sum();
        let input = input.iter().copied().map(f64::from).collect::<Vec<_>>();
        let mut output = vec![0.0f64; H];
        for &expert in ids {
            let gate = decode_expert_projection_f64(
                case.gate_format,
                &banks[0][expert * gate_stride..(expert + 1) * gate_stride],
                I,
                H,
            )
            .unwrap();
            let up = decode_expert_projection_f64(
                case.gate_format,
                &banks[2][expert * gate_stride..(expert + 1) * gate_stride],
                I,
                H,
            )
            .unwrap();
            let mut activated = vec![0.0f64; I];
            for (feature, activated_value) in activated.iter_mut().enumerate() {
                let row = feature * H;
                let gate_value = gate[row..row + H]
                    .iter()
                    .zip(&input)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
                let up_value = up[row..row + H]
                    .iter()
                    .zip(&input)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
                *activated_value = gate_value / (1.0 + (-gate_value).exp()) * up_value;
            }
            drop(gate);
            drop(up);
            let down = decode_expert_projection_f64(
                case.down_format,
                &banks[1][expert * down_stride..(expert + 1) * down_stride],
                H,
                I,
            )
            .unwrap();
            let route_weight = (f64::from(logits[expert]) - maximum).exp() / denominator;
            for (feature, output_value) in output.iter_mut().enumerate() {
                let row = feature * I;
                let value = down[row..row + I]
                    .iter()
                    .zip(&activated)
                    .map(|(weight, value)| weight * value)
                    .sum::<f64>();
                *output_value += route_weight * value;
            }
        }
        output
    }

    let root = std::path::PathBuf::from(
        std::env::var("ONNX_GENAI_GLM52_UD_IQ1S_CHECKPOINT")
            .expect("set ONNX_GENAI_GLM52_UD_IQ1S_CHECKPOINT"),
    );
    let cases = [
        Case {
            label: "layer56-iq1s-iq3xxs",
            shard: "GLM-5.2-UD-IQ1_S-00005-of-00006.gguf",
            gate_format: "iq1_s",
            down_format: "iq3_xxs",
            gate_offset: 2_668_820_832,
            up_offset: 3_312_933_216,
            down_offset: 1_425_373_536,
            expected_per_expert: 9_732_096,
        },
        Case {
            label: "layer74-iq2xxs-iq3xxs",
            shard: "GLM-5.2-UD-IQ1_S-00006-of-00006.gguf",
            gate_format: "iq2_xxs",
            down_format: "iq3_xxs",
            gate_offset: 3_071_455_584,
            up_offset: 3_916_894_560,
            down_offset: 1_828_008_288,
            expected_per_expert: 11_304_960,
        },
        Case {
            label: "layer8-iq2xxs-iq4xs",
            shard: "GLM-5.2-UD-IQ1_S-00002-of-00006.gguf",
            gate_format: "iq2_xxs",
            down_format: "iq4_xs",
            gate_offset: 17_617_400_576,
            up_offset: 18_464_510_720,
            down_offset: 15_892_755_200,
            expected_per_expert: 13_172_736,
        },
        Case {
            label: "layer78-q2k-q3k",
            shard: "GLM-5.2-UD-IQ1_S-00006-of-00006.gguf",
            gate_format: "q2_k",
            down_format: "q3_k",
            gate_offset: 16_942_690_656,
            up_offset: 18_014_622_048,
            down_offset: 15_548_248_416,
            expected_per_expert: 13_664_256,
        },
    ];
    let input_values = (0..H)
        .map(|index| ((index * 13 % 31) as f32 - 15.0) / 32.0)
        .collect::<Vec<_>>();
    let low = [0, 1, 2, 3, 4, 5, 6, 7];
    let high = [248, 249, 250, 251, 252, 253, 254, 255];
    let case_filter = std::env::var("ONNX_GENAI_GLM52_CASE").ok();

    for case in cases {
        if case_filter
            .as_deref()
            .is_some_and(|filter| filter != case.label)
        {
            continue;
        }
        let path = root.join(case.shard);
        let (graph, weights) = real_graph(&path, &case);
        let mut store = WeightStore::new();
        store.map_external(&path).unwrap();
        let oracle_graph = graph.clone();
        let store = Arc::new(store);
        let oracle_store = Arc::clone(&store);
        let cuda = Arc::new(CudaExecutionProvider::new_default().unwrap());
        let runtime = Arc::clone(cuda.runtime());
        let dense_before = BLOCK_QUANT_MOE_DENSE_EXPANSIONS.load(Ordering::Relaxed);
        let mut session = crate::InferenceSession::from_graph_with_provider(
            graph,
            store,
            &root,
            cuda.clone(),
            None,
        )
        .unwrap();
        let assert_traffic = |phase: &str,
                              traffic: nxrt_ep_api::BlockQuantizedMoeTraffic,
                              routes: u64,
                              unique_experts: u64| {
            assert_eq!(
                traffic.uploaded_whole_bank_bytes,
                case.expected_per_expert * EXPERTS as u64,
                "{} {phase} uploaded whole-bank extent",
                case.label
            );
            assert_eq!(
                traffic.committed_whole_bank_bytes,
                case.expected_per_expert * EXPERTS as u64,
                "{} {phase} committed whole-bank extent",
                case.label
            );
            assert_eq!(
                traffic.logical_route_demand_bytes,
                case.expected_per_expert * routes,
                "{} {phase} logical route demand",
                case.label
            );
            assert_eq!(
                traffic.unique_selected_expert_bytes,
                case.expected_per_expert * unique_experts,
                "{} {phase} unique selected-expert extent",
                case.label
            );
            assert_eq!(traffic.physical_dram_bytes, None);
            assert_eq!(traffic.page_ins, 0);
            assert_eq!(traffic.byte_hit_rate, None);
        };

        let mut prefill_bindings = vec![
            session
                .allocate_device_binding(
                    "x",
                    None::<String>,
                    DataType::Float32,
                    vec![2, H],
                    vec![2, H],
                )
                .unwrap(),
            session
                .allocate_device_binding(
                    "router",
                    None::<String>,
                    DataType::Float32,
                    vec![2, EXPERTS],
                    vec![2, EXPERTS],
                )
                .unwrap(),
            session
                .allocate_device_output_binding("output", DataType::Float32, vec![2, H], vec![2, H])
                .unwrap(),
        ];
        let prefill_input_bytes = (0..2)
            .flat_map(|_| input_values.iter())
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let repeated_router_bytes = router_rows([&low, &low])
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        prefill_bindings[0]
            .write_bytes(0, &prefill_input_bytes)
            .unwrap();
        prefill_bindings[1]
            .write_bytes(0, &repeated_router_bytes)
            .unwrap();
        let mut bindings = vec![
            session
                .allocate_device_binding(
                    "x",
                    None::<String>,
                    DataType::Float32,
                    vec![1, H],
                    vec![1, H],
                )
                .unwrap(),
            session
                .allocate_device_binding(
                    "router",
                    None::<String>,
                    DataType::Float32,
                    vec![1, EXPERTS],
                    vec![1, EXPERTS],
                )
                .unwrap(),
            session
                .allocate_device_output_binding("output", DataType::Float32, vec![1, H], vec![1, H])
                .unwrap(),
        ];
        let input_bytes = input_values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let low_bytes = router_for(&low)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        bindings[0].write_bytes(0, &input_bytes).unwrap();
        bindings[1].write_bytes(0, &low_bytes).unwrap();

        let before_admission_transfers = runtime.transfer_counts();
        session
            .run_with_device_bindings(&[], &mut prefill_bindings)
            .unwrap();
        prefill_bindings[2].read_bytes_range(0, 4).unwrap();
        session
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let after_admission_transfers = runtime.transfer_counts();
        assert_eq!(
            after_admission_transfers.host_to_device - before_admission_transfers.host_to_device,
            3,
            "{} must upload only the three sealed projection banks",
            case.label
        );
        assert_eq!(
            after_admission_transfers.async_host_to_device,
            before_admission_transfers.async_host_to_device,
            "{} sealed banks must not enter the paging transfer path",
            case.label
        );

        let mut observer = session
            .observe_block_quantized_moe_traffic(crate::BlockQuantizedMoeTrafficConfig {
                request_id: 1,
            })
            .unwrap();
        let load_snapshot = observer.snapshot().unwrap();
        assert_eq!(load_snapshot.request_id, 1);
        let load_traffic = load_snapshot.traffic;
        assert_traffic("load", load_traffic, 0, 0);
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Warmup)
            .unwrap();
        observer
            .warmup(&[
                crate::WarmupShape {
                    input_name: "x".into(),
                    shape: vec![2, H],
                },
                crate::WarmupShape {
                    input_name: "router".into(),
                    shape: vec![2, EXPERTS],
                },
            ])
            .unwrap();
        let warmup = observer.snapshot().unwrap();
        assert_eq!(warmup.phase, crate::BlockQuantizedMoeTrafficPhase::Warmup);
        let warmup_traffic = warmup.traffic;
        assert_traffic("warmup", warmup_traffic, 0, 0);
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Prefill)
            .unwrap();
        observer
            .run_with_device_bindings(&[], &mut prefill_bindings)
            .unwrap();
        let output_values = |binding: &mut DeviceIoBinding| {
            binding
                .read_bytes()
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let repeated_prefill = output_values(&mut prefill_bindings[2]);
        assert_eq!(
            &repeated_prefill[..H],
            &repeated_prefill[H..],
            "{} repeated-route prefill rows must be deterministic",
            case.label
        );
        let repeated_snapshot = observer.snapshot().unwrap();
        assert_eq!(
            repeated_snapshot.phase,
            crate::BlockQuantizedMoeTrafficPhase::Prefill
        );
        let prefill_repeated_traffic = repeated_snapshot.traffic;
        assert_traffic("prefill repeated", prefill_repeated_traffic, 16, 8);
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Prefill)
            .unwrap();
        let broad_router_bytes = router_rows([&low, &high])
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        prefill_bindings[1]
            .write_bytes(0, &broad_router_bytes)
            .unwrap();
        observer
            .run_with_device_bindings(&[], &mut prefill_bindings)
            .unwrap();
        let broad_prefill = output_values(&mut prefill_bindings[2]);
        assert_eq!(
            &repeated_prefill[..H],
            &broad_prefill[..H],
            "{} low-ID row must not depend on the other row's routes",
            case.label
        );
        let prefill_broad_traffic = observer.snapshot().unwrap().traffic;
        assert_traffic("prefill broad", prefill_broad_traffic, 16, 16);
        assert_eq!(
            prefill_repeated_traffic.logical_route_demand_bytes,
            prefill_broad_traffic.logical_route_demand_bytes,
            "{} repeated and broad routes have equal logical demand",
            case.label
        );
        assert!(
            prefill_repeated_traffic.unique_selected_expert_bytes
                < prefill_broad_traffic.unique_selected_expert_bytes,
            "{} repeated routes must have a smaller unique extent",
            case.label
        );
        drop(prefill_bindings);

        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
            .unwrap();
        let decode_load_traffic = observer.snapshot().unwrap().traffic;
        assert_traffic("decode load", decode_load_traffic, 0, 0);
        assert_eq!(
            decode_load_traffic.uploaded_whole_bank_bytes, load_traffic.uploaded_whole_bank_bytes,
            "{} decode shape must adopt the prefill shape's sealed banks",
            case.label
        );
        observer
            .run_with_device_bindings(&[], &mut bindings)
            .unwrap();
        let eager_low = output_values(&mut bindings[2]);
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
            .unwrap();
        let capture = observer
            .try_capture_with_device_bindings(&[], &mut bindings)
            .unwrap();
        if !matches!(capture, DeviceGraphCaptureResult::Captured(_)) {
            panic!("{} production session capture was declined", case.label);
        }
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
            .unwrap();
        assert!(observer.replay_device_graph(&mut bindings).unwrap());
        let actual_low = output_values(&mut bindings[2]);
        let decode_single_traffic = observer.snapshot().unwrap().traffic;
        assert_traffic("decode single", decode_single_traffic, 8, 8);
        assert_eq!(
            eager_low, actual_low,
            "{} eager/captured parity",
            case.label
        );
        assert!(observer.replay_device_graph(&mut bindings).unwrap());
        let repeat_low = output_values(&mut bindings[2]);
        let decode_repeated_traffic = observer.snapshot().unwrap().traffic;
        assert_traffic("decode repeated", decode_repeated_traffic, 16, 8);
        observer
            .reset_phase(crate::BlockQuantizedMoeTrafficPhase::Decode)
            .unwrap();
        assert!(observer.replay_device_graph(&mut bindings).unwrap());
        let _ = output_values(&mut bindings[2]);
        let high_bytes = router_for(&high)
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        bindings[1].write_bytes(0, &high_bytes).unwrap();
        assert!(observer.replay_device_graph(&mut bindings).unwrap());
        let actual_high = output_values(&mut bindings[2]);
        let decode_broad_traffic = observer.snapshot().unwrap().traffic;
        assert_traffic("decode broad", decode_broad_traffic, 16, 16);
        assert_eq!(
            decode_repeated_traffic.logical_route_demand_bytes,
            decode_broad_traffic.logical_route_demand_bytes
        );
        assert!(
            decode_repeated_traffic.unique_selected_expert_bytes
                < decode_broad_traffic.unique_selected_expert_bytes
        );
        assert_eq!(actual_low, repeat_low, "{} repeatability", case.label);
        assert!(
            observer.session.captured_graph_segment_count() > 0,
            "{} must capture the production path",
            case.label
        );
        assert_eq!(
            BLOCK_QUANT_MOE_DENSE_EXPANSIONS.load(Ordering::Relaxed),
            dense_before,
            "{} must not enter the CPU expert fallback",
            case.label
        );
        let expected_low = f64_oracle(
            &case,
            &oracle_store,
            &oracle_graph,
            weights,
            &input_values,
            &low,
        );
        let expected_high = f64_oracle(
            &case,
            &oracle_store,
            &oracle_graph,
            weights,
            &input_values,
            &high,
        );
        for (label, actual, expected) in [
            ("low", &actual_low, &expected_low),
            ("high", &actual_high, &expected_high),
        ] {
            for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
                let tolerance = 2e-2f64.max(expected.abs() * 8e-3);
                assert!(
                    (f64::from(actual) - expected).abs() <= tolerance,
                    "{} {label} output {index}: actual={actual} expected={expected} tolerance={tolerance}",
                    case.label
                );
            }
        }
        let gate_bytes = projection_len(case.gate_format, I, H) / EXPERTS;
        let down_bytes = projection_len(case.down_format, H, I) / EXPERTS;
        assert_eq!(
            gate_bytes as u64 * 2 + down_bytes as u64,
            case.expected_per_expert
        );
        assert_eq!(
            case.expected_per_expert * K as u64,
            case.expected_per_expert * 8
        );
        assert_eq!(
            case.expected_per_expert * EXPERTS as u64,
            case.expected_per_expert * 256
        );
        eprintln!(
            "{} native_cuda=true H={H} I={I} top_k={K} captures>0 replays>0 fallbacks=0 \
             load.uploaded_whole_bank_bytes={} warmup.logical_route_demand_bytes={} \
             prefill_repeated.logical_route_demand_bytes={} \
             prefill_repeated.unique_selected_expert_bytes={} \
             prefill_broad.logical_route_demand_bytes={} \
             prefill_broad.unique_selected_expert_bytes={} \
             decode.logical_route_demand_bytes={} decode.unique_selected_expert_bytes={} \
             decode_repeated.logical_route_demand_bytes={} \
             decode_repeated.unique_selected_expert_bytes={} \
             decode_broad.logical_route_demand_bytes={} \
             decode_broad.unique_selected_expert_bytes={} \
             physical_dram_bytes=None page_ins=0 byte_hit_rate=None",
            case.label,
            load_traffic.uploaded_whole_bank_bytes,
            warmup_traffic.logical_route_demand_bytes,
            prefill_repeated_traffic.logical_route_demand_bytes,
            prefill_repeated_traffic.unique_selected_expert_bytes,
            prefill_broad_traffic.logical_route_demand_bytes,
            prefill_broad_traffic.unique_selected_expert_bytes,
            decode_single_traffic.logical_route_demand_bytes,
            decode_single_traffic.unique_selected_expert_bytes,
            decode_repeated_traffic.logical_route_demand_bytes,
            decode_repeated_traffic.unique_selected_expert_bytes,
            decode_broad_traffic.logical_route_demand_bytes,
            decode_broad_traffic.unique_selected_expert_bytes,
        );
        assert!(observer.reset_device_graph().unwrap());
        observer.finish().unwrap();
        drop(bindings);
        drop(session);
        runtime.synchronize().unwrap();
        cuda.wait_for_deferred_releases().unwrap();
    }
    assert_eq!(
        53 * 77_856_768u64 + 18 * 90_439_680 + 4 * 105_381_888 + 109_314_048,
        6_285_164_544
    );
}

#[test]
fn executor_selects_lazy_or_resident_weight_delivery_from_ep_capability() {
    for (lazy, expected) in [(true, "lazy"), (false, "resident")] {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ep: Arc<dyn ExecutionProvider> =
            Arc::new(WeightDeliveryEp::new(lazy, Arc::clone(&deliveries)));
        let mut executor =
            crate::executor::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
        let outputs = executor.run(&[]).unwrap();

        assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
        assert_eq!(&*deliveries.lock().unwrap(), &[expected]);
        drop(executor);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn lazy_weight_execution_borrows_prepared_workspace_with_logical_geometry() {
    for prepare in [false, true] {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut ep = WeightDeliveryEp::new(true, Arc::clone(&deliveries));
        // Four logical weight rows require 64 bytes. The absent device view
        // would incorrectly produce the one-row 16-byte bound.
        ep.workspace_bytes_per_row = 16;
        let mut executor = crate::executor::session_build::build(
            graph,
            weights,
            Arc::new(ep),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        if prepare {
            executor
                .prepare_with_device_bindings(&[], &mut [])
                .unwrap()
                .require_complete()
                .unwrap();
            assert_eq!(
                executor
                    .workspaces
                    .active_mut()
                    .persistent
                    .as_ref()
                    .unwrap()
                    .bytes,
                64
            );
        }
        let mut address = None;
        for _ in 0..3 {
            let outputs = executor.run(&[]).unwrap();
            assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
            let workspace = executor
                .workspaces
                .active_mut()
                .persistent
                .as_ref()
                .unwrap();
            assert_eq!(workspace.bytes, 64);
            let current = workspace.buffer.as_ptr() as usize;
            assert_eq!(*address.get_or_insert(current), current);
        }
        assert_eq!(
            &*deliveries.lock().unwrap(),
            &["allocate_workspace", "lazy", "lazy", "lazy"]
        );
        drop(executor);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn lazy_weight_workspace_metadata_follows_execution_slots() {
    let (graph, weights, path) = weight_delivery_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(true, Arc::clone(&deliveries));
    ep.workspace_bytes_per_row = 16;
    let mut executor = crate::executor::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Pin the dispatch boundary directly: captured values can extend the
    // execution slots beyond the descriptor's explicit inputs. This fixture
    // retains the built input plan while removing the explicit descriptor slot;
    // it does not claim graph-kernel lazy capture support.
    let node = executor.plan[0].node_id;
    executor.graph.truncate_inputs(node, 0);
    assert_eq!(executor.plan[0].inputs.len(), 1);
    let output = executor.run(&[]).unwrap();
    assert_eq!(output[0].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(
        executor
            .workspaces
            .active_mut()
            .persistent
            .as_ref()
            .unwrap()
            .bytes,
        64
    );
    assert_eq!(
        &*deliveries.lock().unwrap(),
        &["allocate_workspace", "lazy"]
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn lazy_weight_workspace_refusal_precedes_materialization_and_can_retry() {
    let (graph, weights, path) = weight_delivery_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let mut ep = WeightDeliveryEp::new(true, Arc::clone(&deliveries));
    ep.workspace_bytes = 64;
    // Only refuse the workspace; output allocation has a different extent.
    ep.fail_allocation_size.store(64, Ordering::Relaxed);
    let mut executor = crate::executor::session_build::build(
        graph,
        weights,
        Arc::new(ep),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let error = executor.run(&[]).unwrap_err().to_string();
    assert!(error.contains("64"), "{error}");
    assert!(!deliveries.lock().unwrap().contains(&"lazy"));
    assert!(executor.workspaces.active_mut().persistent.is_none());
    let outputs = executor.run(&[]).unwrap();
    assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(
        deliveries
            .lock()
            .unwrap()
            .iter()
            .filter(|&&x| x == "lazy")
            .count(),
        1
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg_attr(
    miri,
    ignore = "Miri cannot model the file-backed memmap2 mmap used by WeightStore::map_external"
)]
fn executor_prefetches_next_lazy_weight_before_current_node_runs() {
    // This fixture deliberately uses an external initializer because the lazy
    // weight production path requires mmap provenance. Miri rejects that mmap
    // syscall before executor dispatch, so the Miri suite covers the pure
    // executor prefetch machinery in `executor::prefetch::tests` instead.
    let (graph, weights, path) = two_node_weight_delivery_fixture();
    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let ep: Arc<dyn ExecutionProvider> =
        Arc::new(WeightDeliveryEp::new(true, Arc::clone(&deliveries)));
    let mut executor =
        crate::executor::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();
    let outputs = executor.run(&[]).unwrap();

    assert_eq!(outputs[0].as_bytes(), &[5, 6, 7, 8]);
    assert_eq!(
        &*deliveries.lock().unwrap(),
        &["prefetch", "lazy", "lazy"],
        "the executor must drive a production lookahead call before dispatching node 0"
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg_attr(miri, ignore = "file-backed mmap is unavailable under Miri")]
fn host_mapping_delivery_is_per_consumer_and_skips_only_its_lookahead() {
    for host_node in [NodeId(0), NodeId(1)] {
        for shared in [false, true] {
            let (mut graph, weights, path) = two_node_weight_delivery_fixture();
            if shared {
                let first_weight = graph.node(NodeId(0)).inputs()[0];
                graph.replace_input(NodeId(1), 0, first_weight);
            }
            let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut ep = WeightDeliveryEp::new(true, deliveries.clone());
            ep.host_mapping_slots.push((host_node, 0));
            let mut executor = crate::executor::session_build::build(
                graph,
                weights,
                Arc::new(ep),
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            let outputs = executor.run(&[]).unwrap();
            assert_eq!(
                outputs[0].as_bytes(),
                if shared { &[1, 2, 3, 4] } else { &[5, 6, 7, 8] }
            );
            let expected: &[&str] = if host_node == NodeId(0) {
                &["prefetch", "resident", "lazy"]
            } else {
                &["lazy", "resident"]
            };
            assert_eq!(
                &*deliveries.lock().unwrap(),
                expected,
                "host node {host_node:?}, shared={shared}"
            );
            drop(executor);
            std::fs::remove_file(path).unwrap();
        }
    }
}

#[test]
fn non_host_lazy_only_initializer_skips_eager_device_residency() {
    for (lazy, expected_allocations, expected_uploads, expected_delivery) in
        [(true, 1, 0, "lazy"), (false, 2, 1, "resident")]
    {
        let (graph, weights, path) = weight_delivery_fixture();
        let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
        let allocations = Arc::new(AtomicUsize::new(0));
        let host_uploads = Arc::new(AtomicUsize::new(0));
        let ep: Arc<dyn ExecutionProvider> = Arc::new(WeightDeliveryEp::non_host(
            lazy,
            Arc::clone(&deliveries),
            Arc::clone(&allocations),
            Arc::clone(&host_uploads),
        ));
        let mut executor =
            crate::executor::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();

        assert_eq!(
            allocations.load(Ordering::Relaxed),
            expected_allocations,
            "lazy nxrt builds only the output; stock EPs also allocate the initializer"
        );
        assert_eq!(
            host_uploads.load(Ordering::Relaxed),
            expected_uploads,
            "lazy nxrt must not upload the initializer during build"
        );

        let outputs = executor.run(&[]).unwrap();
        assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
        assert_eq!(&*deliveries.lock().unwrap(), &[expected_delivery]);
        assert_eq!(
            host_uploads.load(Ordering::Relaxed),
            expected_uploads,
            "dispatch must not introduce a second EP upload"
        );
        drop(executor);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn initializer_shared_with_resident_consumer_uses_one_device_copy() {
    let (mut graph, weights, path) = weight_delivery_fixture();
    graph.set_opset_import(String::new(), 17);
    let weight = graph
        .values()
        .iter()
        .find_map(|(vid, value)| (value.name.as_deref() == Some("weight")).then_some(vid))
        .unwrap();
    let resident_output =
        graph.create_named_value("resident_output", DataType::Uint8, static_shape([4]));
    graph.insert_node(Node::new(
        NodeId(1),
        "Identity",
        vec![Some(weight)],
        vec![resident_output],
    ));
    graph.add_output(resident_output);

    let deliveries = Arc::new(std::sync::Mutex::new(Vec::new()));
    let allocations = Arc::new(AtomicUsize::new(0));
    let host_uploads = Arc::new(AtomicUsize::new(0));
    let ep: Arc<dyn ExecutionProvider> = Arc::new(WeightDeliveryEp::non_host(
        true,
        Arc::clone(&deliveries),
        Arc::clone(&allocations),
        Arc::clone(&host_uploads),
    ));
    let mut executor =
        crate::executor::session_build::build(graph, weights, ep, None, None, &Default::default()).unwrap();

    assert!(
        !executor.weight_handles.contains_key(&weight),
        "a resident consumer makes the single eager device copy authoritative"
    );
    assert_eq!(allocations.load(Ordering::Relaxed), 3);
    assert_eq!(host_uploads.load(Ordering::Relaxed), 1);

    let outputs = executor.run(&[]).unwrap();
    assert_eq!(outputs[0].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(outputs[1].as_bytes(), &[1, 2, 3, 4]);
    assert_eq!(&*deliveries.lock().unwrap(), &["resident", "resident"]);
    assert_eq!(
        host_uploads.load(Ordering::Relaxed),
        1,
        "both consumers must share the one resident initializer"
    );
    drop(executor);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn coverage_collector_surfaces_ep_decline_reason() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
    let output = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
    graph.insert_node(Node::new(
        NodeId(0),
        "NotRegistered",
        vec![Some(input)],
        vec![output],
    ));

    let ep = CpuExecutionProvider::new().unwrap();
    let artifact_config = ExecutorArtifactConfig::issue(
        ep.executor_artifact_policy().unwrap(),
        issue_executor_instance_id().unwrap(),
    )
    .unwrap();
    let mut issues = Vec::new();
    collect_cuda_coverage_issues(
        &graph,
        &graph,
        &ep,
        artifact_config,
        "graph",
        &mut issues,
        false,
        false,
    )
    .unwrap();

    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].op_type, "NotRegistered");
    assert_eq!(issues[0].domain, "ai.onnx");
    assert!(
        issues[0]
            .reason
            .contains("no handler for ai.onnx::NotRegistered at opset 17"),
        "{}",
        issues[0].reason
    );
    assert!(
        !issues[0].reason.contains("unsupported by"),
        "{}",
        issues[0].reason
    );
}

#[test]
fn cuda_coverage_report_groups_all_distinct_failure_classes_deterministically() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let input = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);

    let op_types = [
        "RepeatedMissing",
        "Missing08",
        "RepeatedMissing",
        "Missing07",
        "Missing06",
        "RepeatedMissing",
        "Missing05",
        "Missing04",
        "Missing03",
        "Missing02",
        "Missing01",
        "Missing00",
        "RepeatedMissing",
    ];
    for (index, op_type) in op_types.into_iter().enumerate() {
        let output = graph.create_named_value(
            format!("output_{index}"),
            DataType::Float32,
            vec![Dim::Static(1)],
        );
        graph.insert_node(Node::new(
            NodeId(index as u32),
            op_type,
            vec![Some(input)],
            vec![output],
        ));
    }

    let ep = WeightDeliveryEp::with_device(
        false,
        Arc::new(std::sync::Mutex::new(Vec::new())),
        nxrt_ir::DeviceId::cuda(0),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    );
    let artifact_config = ExecutorArtifactConfig::issue(
        ep.executor_artifact_policy().unwrap(),
        issue_executor_instance_id().unwrap(),
    )
    .unwrap();
    let report = || {
        cuda_fallback_report(&graph, &ep, artifact_config, false, false)
            .unwrap()
            .expect("CUDA declines must produce a fallback report")
            .to_string()
    };
    let first = report();
    let second = report();

    assert_eq!(first, second);
    assert!(first.contains("13 nodes assigned to CPU"));
    assert!(first.contains("GPU EP stock_test_ep did not claim 13 node(s)"));
    assert!(first.contains("the whole session uses cpu_ep"));
    assert_eq!(first.matches("ai.onnx::RepeatedMissing:").count(), 1);
    assert!(first.contains("ai.onnx::RepeatedMissing: no handler"));
    assert!(first.contains("[count=4; examples: graph/node#0, graph/node#12, graph/node#2]"));
    assert!(!first.contains("graph/node#5"));

    for op_type in [
        "Missing00",
        "Missing01",
        "Missing02",
        "Missing03",
        "Missing04",
        "Missing05",
        "Missing06",
        "Missing07",
        "Missing08",
    ] {
        assert_eq!(
            first.matches(&format!("ai.onnx::{op_type}:")).count(),
            1,
            "{first}"
        );
        assert!(
            first.contains(&format!("ai.onnx::{op_type}: no handler")),
            "{first}"
        );
    }
    assert!(!first.contains("more unsupported node"));
}

#[test]
fn static_preparation_reaches_first_kernels_and_keeps_unrecognized_owners_alive() {
    #[derive(Default)]
    struct Probe {
        adopted: AtomicUsize,
        prepared: AtomicUsize,
        owners: std::sync::Mutex<Vec<std::sync::Weak<dyn std::any::Any + Send + Sync>>>,
        kernel_owners: std::sync::Mutex<Vec<std::sync::Weak<dyn std::any::Any + Send + Sync>>>,
        share_kernel: bool,
    }
    struct Ready {
        node: NodeId,
        flags: Vec<bool>,
        value: f32,
    }
    struct PreparedEp {
        cpu: CpuExecutionProvider,
        probe: Arc<Probe>,
        recognized: bool,
    }
    struct PreparedKernel {
        inner: Box<dyn Kernel>,
        node: NodeId,
        flags: Vec<bool>,
        ready: Option<Arc<Ready>>,
        probe: Arc<Probe>,
    }
    impl Kernel for PreparedKernel {
        fn shareable_constant_state(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
            if !self.probe.share_kernel {
                return None;
            }
            self.ready
                .as_ref()
                .map(|ready| Arc::clone(ready) as Arc<dyn std::any::Any + Send + Sync>)
        }
        fn set_constant_inputs(&mut self, flags: &[bool]) {
            self.flags = flags.to_vec();
            self.inner.set_constant_inputs(flags);
        }
        fn adopt_shareable_constant_state(
            &mut self,
            state: Arc<dyn std::any::Any + Send + Sync>,
        ) -> nxrt_ep_api::Result<bool> {
            let Ok(ready) = Arc::downcast::<Ready>(state) else {
                return Ok(false);
            };
            assert_eq!(
                ready.node, self.node,
                "prepared state crossed node boundaries"
            );
            assert_eq!(ready.flags, self.flags);
            self.probe.adopted.fetch_add(1, Ordering::Relaxed);
            self.ready = Some(ready);
            Ok(true)
        }
        fn prepare_constant_inputs(
            &mut self,
            constants: &[Option<KernelConstantInput<'_>>],
            _: &dyn ExecutionProvider,
        ) -> nxrt_ep_api::Result<()> {
            self.probe.prepared.fetch_add(1, Ordering::Relaxed);
            let constant = constants[1].as_ref().unwrap();
            self.ready = Some(Arc::new(Ready {
                node: self.node,
                flags: self.flags.clone(),
                value: f32::from_le_bytes(constant.bytes[..4].try_into().unwrap()),
            }));
            if self.probe.share_kernel {
                let owner: Arc<dyn std::any::Any + Send + Sync> =
                    self.ready.as_ref().unwrap().clone();
                self.probe
                    .kernel_owners
                    .lock()
                    .unwrap()
                    .push(Arc::downgrade(&owner));
            }
            Ok(())
        }
        fn execute(
            &self,
            inputs: &[TensorView],
            outputs: &mut [TensorMut],
        ) -> nxrt_ep_api::Result<()> {
            let ready = self
                .ready
                .as_ref()
                .expect("kernel must adopt or prepare before execution");
            inputs[1].validate()?;
            // SAFETY: the graph supplies one initialized f32 scalar constant.
            assert_eq!(
                unsafe { inputs[1].data_ptr::<f32>().read_unaligned() },
                ready.value
            );
            self.inner.execute(inputs, outputs)
        }
    }
    impl ExecutionProvider for PreparedEp {
        fn name(&self) -> &str {
            "static_preparation_probe"
        }
        fn device_type(&self) -> DeviceType {
            DeviceType::Cpu
        }
        fn device_id(&self) -> nxrt_ir::DeviceId {
            self.cpu.device_id()
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> nxrt_ep_api::Result<Fence> {
            self.cpu.copy_async(src, dst, size)
        }
        fn initialize(&mut self, _: &EpConfig) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
            Ok(())
        }
        fn supports_op(
            &self,
            node: &Node,
            opset: u64,
            shapes: &[Shape],
            dtypes: &[DataType],
            layouts: &[TensorLayout],
        ) -> KernelMatch {
            self.cpu.supports_op(node, opset, shapes, dtypes, layouts)
        }
        fn get_kernel(
            &self,
            node: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
            Ok(Box::new(PreparedKernel {
                inner: self.cpu.get_kernel(node, shapes, opset)?,
                node: node.id(),
                flags: Vec::new(),
                ready: None,
                probe: self.probe.clone(),
            }))
        }
        fn prepare_static_constants(
            &self,
            node: &Node,
            opset: u64,
            constant_inputs: &[bool],
            constants: &[Option<KernelConstantInput<'_>>],
        ) -> nxrt_ep_api::Result<Option<Arc<dyn std::any::Any + Send + Sync>>> {
            assert_eq!(opset, 17);
            assert_eq!(constant_inputs, [false, true]);
            let value = f32::from_le_bytes(
                constants[1].as_ref().unwrap().bytes[..4]
                    .try_into()
                    .unwrap(),
            );
            let state: Arc<dyn std::any::Any + Send + Sync> = if self.recognized {
                Arc::new(Ready {
                    node: node.id(),
                    flags: constant_inputs.to_vec(),
                    value,
                })
            } else {
                Arc::new(value)
            };
            self.probe
                .owners
                .lock()
                .unwrap()
                .push(Arc::downgrade(&state));
            Ok(Some(state))
        }
        fn allocate(
            &self,
            size: usize,
            alignment: usize,
        ) -> nxrt_ep_api::Result<DeviceBuffer> {
            self.cpu.allocate(size, alignment)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
            self.cpu.deallocate(buffer)
        }
        fn copy(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            size: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.cpu.copy(src, dst, size)
        }
        fn sync(&self) -> nxrt_ep_api::Result<()> {
            self.cpu.sync()
        }
        fn copy_to_host(
            &self,
            src: &DeviceBuffer,
            dst: &mut [u8],
        ) -> nxrt_ep_api::Result<()> {
            self.cpu.copy_to_host(src, dst)
        }
    }
    for symbolic in [false, true] {
        for mode in 0..4 {
            if !symbolic && mode == 2 {
                continue;
            }
            let mut graph = Graph::new();
            graph.set_opset_import(String::new(), 17);
            let shape = if symbolic {
                let batch = graph.create_symbol(None);
                vec![Dim::Symbolic(batch), Dim::Static(2)]
            } else {
                static_shape([1, 2])
            };
            let x = graph.create_named_value("x", DataType::Float32, shape.clone());
            graph.add_input(x);
            for index in 0..2 {
                let b = graph.create_named_value(
                    format!("b{index}"),
                    DataType::Float32,
                    static_shape([1]),
                );
                graph.set_initializer(
                    b,
                    WeightRef::Inline(
                        nxrt_ir::TensorData::from_raw(
                            DataType::Float32,
                            vec![1],
                            (index as f32 + 2.).to_le_bytes().to_vec(),
                        )
                        .into(),
                    ),
                );
                let y =
                    graph.create_named_value(format!("y{index}"), DataType::Float32, shape.clone());
                graph.add_output(y);
                graph.insert_node(Node::new(
                    NodeId(index),
                    "Add",
                    vec![Some(x), Some(b)],
                    vec![y],
                ));
            }
            let probe = Arc::new(Probe {
                share_kernel: mode == 3,
                ..Probe::default()
            });
            let ep = Arc::new(PreparedEp {
                cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
                probe: probe.clone(),
                recognized: matches!(mode, 0 | 2),
            });
            let mut executor = crate::executor::session_build::build(
                graph,
                Arc::new(WeightStore::new()),
                ep,
                None,
                None,
                &Default::default(),
            )
            .unwrap();
            assert_eq!(probe.owners.lock().unwrap().len(), 2);
            assert_eq!(executor.cache.constant_states.len(), 2);
            if mode == 2 {
                for owners in executor.cache.constant_states.values_mut() {
                    owners.load_time.as_mut().unwrap().constant_inputs[0] = true;
                }
            }
            if !symbolic && mode == 0 {
                assert!(
                    probe.adopted.load(Ordering::Relaxed) >= 2,
                    "fully static materialization must receive load-time state"
                );
            }
            let rows: Vec<_> = if symbolic { vec![1, 2, 1] } else { vec![1, 1] };
            for rows in rows {
                let input = Tensor::from_f32(&[rows, 2], &vec![1.; rows * 2]).unwrap();
                let outputs = executor.run(&[("x", &input)]).unwrap();
                assert_eq!(outputs[0].to_vec_f32(), vec![3.; rows * 2]);
                assert_eq!(outputs[1].to_vec_f32(), vec![4.; rows * 2]);
            }
            if mode == 0 {
                assert!(probe.adopted.load(Ordering::Relaxed) >= 2);
                assert_eq!(
                    probe.prepared.load(Ordering::Relaxed),
                    0,
                    "compatible load-time work must not be prepared again"
                );
            } else if mode == 3 {
                assert_eq!(
                    probe.prepared.load(Ordering::Relaxed),
                    2,
                    "each node prepares its derived constant once despite an unrecognized load-time owner"
                );
                // Retiring every compiled kernel must retain both distinct
                // owner roles, not overwrite the provider's opaque preparation.
                executor.cache.entries.clear();
                executor.kernel_bindings.fill(None);
                assert!(
                    probe
                        .owners
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|owner| owner.upgrade().is_some())
                );
                assert_eq!(probe.kernel_owners.lock().unwrap().len(), 2);
                assert!(
                    probe
                        .kernel_owners
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|owner| owner.upgrade().is_some())
                );
                let input = Tensor::from_f32(&[1, 2], &[1., 1.]).unwrap();
                let outputs = executor.run(&[("x", &input)]).unwrap();
                assert_eq!(outputs[0].to_vec_f32(), [3., 3.]);
                assert_eq!(outputs[1].to_vec_f32(), [4., 4.]);
                assert_eq!(probe.prepared.load(Ordering::Relaxed), 2);
                assert!(probe.adopted.load(Ordering::Relaxed) >= 2);
            } else {
                assert_eq!(probe.adopted.load(Ordering::Relaxed), 0);
                assert!(
                    probe.prepared.load(Ordering::Relaxed) >= 2,
                    "unrecognized or incompatible state must fall through to normal preparation"
                );
            }
            assert!(
                probe
                    .owners
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|owner| owner.upgrade().is_some()),
                "even unrecognized provider owners must survive until teardown"
            );
            drop(executor);
            assert!(
                probe
                    .kernel_owners
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|owner| owner.upgrade().is_none()),
                "kernel-derived constant owners end with their session"
            );
            assert!(
                probe
                    .owners
                    .lock()
                    .unwrap()
                    .iter()
                    .all(|owner| owner.upgrade().is_none())
            );
        }
    }
}

#[test]
fn producer_backed_initializer_defaults_never_freeze_runtime_operands() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float64, static_shape([1, 5]));
    graph.add_input(x);
    let scale = graph.create_named_value("scale", DataType::Float64, static_shape([1]));
    graph.set_initializer(
        scale,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![1],
                2.0f64.to_le_bytes().to_vec(),
            )
            .into(),
        ),
    );
    let a = graph.create_named_value("a", DataType::Float64, static_shape([1, 5]));
    graph.set_initializer(
        a,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![1, 5],
                [0u8; 8].repeat(5),
            )
            .into(),
        ),
    );
    let b = graph.create_named_value("b", DataType::Float64, static_shape([5, 7]));
    graph.set_initializer(
        b,
        WeightRef::Inline(
            nxrt_ir::TensorData::from_raw(
                DataType::Float64,
                vec![5, 7],
                [1.0f64.to_le_bytes(); 35].concat(),
            )
            .into(),
        ),
    );
    let y = graph.create_named_value("y", DataType::Float64, static_shape([1, 7]));
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Mul",
        vec![Some(x), Some(scale)],
        vec![a],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(a), Some(b)],
        vec![y],
    ));
    let cpu: Arc<dyn ExecutionProvider> =
        Arc::new(CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap());
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        cpu,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for (value, want) in [(1.0f64, 10.0f64), (2.0, 20.0)] {
        let input = Tensor::from_raw(
            DataType::Float64,
            vec![1, 5],
            &[value.to_le_bytes(); 5].concat(),
        )
        .unwrap();
        let outputs = executor.run(&[("x", &input)]).unwrap();
        assert_eq!(
            outputs[0].as_bytes(),
            [want.to_le_bytes(); 7].concat(),
            "producer-backed default storage must not become a cached immutable operand"
        );
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn symbolic_cpu_session_prepares_constants_at_load_with_own_retention_policy() {
    for admitted in [false, true] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let batch = graph.create_symbol(None);
        let x = graph.create_named_value(
            "x",
            DataType::Float32,
            vec![Dim::Symbolic(batch), Dim::Static(5)],
        );
        let b = graph.create_named_value("b", DataType::Float16, static_shape([5, 7]));
        let y = graph.create_named_value(
            "y",
            DataType::Float32,
            vec![Dim::Symbolic(batch), Dim::Static(7)],
        );
        graph.set_initializer(
            b,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float16,
                    vec![5, 7],
                    [0u8, 0x3c].repeat(35),
                )
                .into(),
            ),
        );
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(x), Some(b)],
            vec![y],
        ));
        let cpu = CpuExecutionProvider::initialized_with_resources(
            nxrt_ep_cpu::CpuMemoryResources::default()
                .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(admitted)),
        )
        .unwrap();
        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            Arc::new(cpu),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        assert!(executor.has_symbols);
        assert_eq!(
            executor.cache.stats().entries,
            0,
            "activation specialization must still wait for the request"
        );
        assert_eq!(
            executor.cache.constant_states.len(),
            usize::from(admitted),
            "constant warming must already obey this provider's verdict at load"
        );
        for rows in [1usize, 2, 1] {
            let input = Tensor::from_f32(&[rows, 5], &vec![1.; rows * 5]).unwrap();
            let output = executor.run(&[("x", &input)]).unwrap();
            assert_eq!(output[0].to_vec_f32(), vec![5.; rows * 7]);
            assert_eq!(executor.cache.constant_states.len(), usize::from(admitted));
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
#[test]
fn static_constant_preparation_never_caches_producer_backed_initializer_defaults() {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let x = graph.create_named_value("x", DataType::Float32, static_shape([1, 5]));
    let source = graph.create_named_value("source", DataType::Float16, static_shape([5, 7]));
    let b = graph.create_named_value("b", DataType::Float16, static_shape([5, 7]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1, 7]));
    for (value, bits) in [(source, [0u8, 0x3c]), (b, [0u8, 0x34])] {
        graph.set_initializer(
            value,
            WeightRef::Inline(
                nxrt_ir::TensorData::from_raw(
                    DataType::Float16,
                    vec![5, 7],
                    bits.repeat(35),
                )
                .into(),
            ),
        );
    }
    graph.add_input(x);
    graph.add_output(y);
    graph.insert_node(Node::new(
        NodeId(0),
        "Identity",
        vec![Some(source)],
        vec![b],
    ));
    graph.insert_node(Node::new(
        NodeId(1),
        "MatMul",
        vec![Some(x), Some(b)],
        vec![y],
    ));
    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(executor.cache.constant_states.is_empty());
    let input = Tensor::from_f32(&[1, 5], &[1.; 5]).unwrap();
    let actual = executor.run(&[("x", &input)]).unwrap();
    assert_eq!(
        actual[0].to_vec_f32(),
        vec![5.; 7],
        "Identity must replace the defaults before MatMul; warming the writable default would return stale rows"
    );
}

#[test]
fn configured_cpu_fallback_is_used_and_non_cpu_fallback_is_rejected() {
    let make_graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", DataType::Float32, vec![Dim::Static(1)]);
        let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(x);
        graph.add_output(y);
        graph.insert_node(Node::new(NodeId(0), "Relu", vec![Some(x)], vec![y]));
        graph
    };
    let cuda: Arc<dyn ExecutionProvider> = Arc::new(WeightDeliveryEp::with_device(
        false,
        Arc::new(std::sync::Mutex::new(Vec::new())),
        nxrt_ir::DeviceId::cuda(0),
        Arc::new(AtomicUsize::new(0)),
        Arc::new(AtomicUsize::new(0)),
    ));
    let cpu: Arc<dyn ExecutionProvider> = Arc::new(
        CpuExecutionProvider::initialized_with_resources(
            nxrt_ep_cpu::CpuMemoryResources::default()
                .with_cache_retention(nxrt_ep_cpu::CpuCacheRetention::new(false)),
        )
        .unwrap(),
    );
    let mut exec = crate::executor::session_build::build_with_mode(
        make_graph(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda),
        false,
        false,
        Some(Arc::clone(&cpu)),
        None,
        &Default::default(),
    )
    .unwrap();
    assert!(
        Arc::ptr_eq(&exec.ep, &cpu),
        "fallback must use the exact configured provider and its resources"
    );
    assert!(Arc::ptr_eq(exec.fallback_ep.as_ref().unwrap(), &cpu));
    let input = Tensor::from_f32(&[1], &[-3.0]).unwrap();
    let result = exec.run(&[("x", &input)]).unwrap();
    assert_eq!(result[0].to_vec_f32(), vec![0.0]);
    let mut child = ChildExecutor::new(
        "configured-fallback-child",
        make_graph(),
        exec.graph.opset_imports().clone(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda),
        Some(Arc::clone(&cpu)),
        None,
        session_build::child_compiler(Default::default()),
        &Default::default(),
    )
    .unwrap();
    let child_output = child.run(&[&input], &HashMap::new()).unwrap();
    assert_eq!(child_output[0].to_vec_f32(), vec![0.0]);
    assert!(Arc::ptr_eq(&child.compiled[0].exec.ep, &cpu));
    assert!(Arc::ptr_eq(
        child.compiled[0].exec.fallback_ep.as_ref().unwrap(),
        &cpu
    ));
    let error = crate::executor::session_build::build_with_mode(
        make_graph(),
        Arc::new(WeightStore::new()),
        Arc::clone(&cuda),
        false,
        false,
        Some(cuda),
        None,
        &Default::default(),
    )
    .err()
    .unwrap();
    assert!(matches!(
        error,
        SessionError::InvalidFallbackProvider { .. }
    ));
    let message = error.to_string();
    assert!(
        message.contains("fallback_execution_provider") && message.contains("CPU provider"),
        "{message}"
    );
}

#[test]
fn cuda_decline_warns_and_falls_back_to_cpu_unless_strict() {
    let graph = || {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Static(1)]);
        let output = graph.create_named_value("output", DataType::Float32, vec![Dim::Static(1)]);
        graph.add_input(input);
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "Relu",
            vec![Some(input)],
            vec![output],
        ));
        graph
    };
    let cuda_ep = || {
        Arc::new(WeightDeliveryEp::with_device(
            false,
            Arc::new(std::sync::Mutex::new(Vec::new())),
            nxrt_ir::DeviceId::cuda(0),
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicUsize::new(0)),
        )) as Arc<dyn ExecutionProvider>
    };

    let exec = crate::executor::session_build::build_with_cuda_requirement(
        graph(),
        Arc::new(WeightStore::new()),
        cuda_ep(),
        false,
        None,
        &Default::default(),
    )
    .expect("default CUDA decline must use the CPU fallback");
    assert_eq!(exec.device_id().device_type, DeviceType::Cpu);
    let report = exec
        .execution_provider_fallback_report()
        .expect("fallback must remain observable");
    assert_eq!(report.assigned_node_count, 1);
    assert_eq!(report.assigned_ops, ["ai.onnx::Relu"]);
    assert_eq!(report.declines.len(), 1);
    assert_eq!(report.declines[0].op_type, "Relu");
    assert!(report.declines[0].reason.contains("intentionally declines"));

    let strict = crate::executor::session_build::build_with_cuda_requirement(
        graph(),
        Arc::new(WeightStore::new()),
        cuda_ep(),
        true,
        None,
        &Default::default(),
    )
    .err()
    .expect("strict CUDA must reject CPU fallback");
    assert!(
        strict
            .to_string()
            .contains("SessionRuntimePolicy::require_cuda"),
        "{strict}"
    );
}

#[cfg(feature = "gpu-tests")]
struct StrictCudaBuildRollbackProbeEp {
    inner: Arc<nxrt_ep_cuda::CudaExecutionProvider>,
    fail_once: AtomicBool,
    drains: std::sync::Mutex<Vec<(ExecutorInstanceId, ExecutorArtifactGeneration, usize)>>,
}

#[cfg(feature = "gpu-tests")]
impl StrictCudaBuildRollbackProbeEp {
    fn new(inner: Arc<nxrt_ep_cuda::CudaExecutionProvider>) -> Self {
        Self {
            inner,
            fail_once: AtomicBool::new(true),
            drains: std::sync::Mutex::new(Vec::new()),
        }
    }
}

#[cfg(feature = "gpu-tests")]
impl ExecutionProvider for StrictCudaBuildRollbackProbeEp {
    fn name(&self) -> &str {
        "strict_cuda_build_rollback_probe"
    }

    fn device_type(&self) -> DeviceType {
        self.inner.device_type()
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        self.inner.device_id()
    }

    fn capabilities(&self) -> ExecutionProviderCapabilities {
        self.inner.capabilities()
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.inner
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.inner.get_kernel(op, shapes, opset)
    }

    fn get_kernel_for_executor(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if op.name == "strict_decline_after_qmoe" && self.fail_once.swap(false, Ordering::SeqCst) {
            return Err(EpError::KernelFailed(
                "injected strict-CUDA typed decline after QMoE producer publication".into(),
            ));
        }
        self.inner
            .get_kernel_for_executor(provider, executor, generation, op, shapes, opset)
    }

    fn executor_kernel_scope(
        &self,
        op: &Node,
    ) -> nxrt_ep_api::executor_artifacts::ExecutorKernelScope {
        self.inner.executor_kernel_scope(op)
    }

    fn executor_artifact_policy(&self) -> nxrt_ep_api::Result<ExecutorArtifactPolicy> {
        self.inner.executor_artifact_policy()
    }

    fn inspect_executor_artifacts(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: nxrt_ep_api::executor_artifacts::ExecutorArtifactReadinessEpoch,
        graph: &Graph,
        banks: &[nxrt_ep_api::FinalizedExpertBank],
    ) -> nxrt_ep_api::Result<ExecutorArtifactReport> {
        self.inner
            .inspect_executor_artifacts(provider, executor, generation, readiness, graph, banks)
    }

    fn executor_artifact_requirement(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<
        Option<Arc<dyn nxrt_ep_api::executor_artifacts::ExecutorArtifactRequirementState>>,
    > {
        self.inner
            .executor_artifact_requirement(provider, executor, generation)
    }

    fn drain_executor_artifacts(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<()> {
        let producer_nodes = self
            .inner
            .route_residency_executor_status(executor)
            .producer_nodes;
        self.drains
            .lock()
            .unwrap()
            .push((executor, generation, producer_nodes));
        self.inner
            .drain_executor_artifacts(provider, executor, generation)
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        self.inner.allocate(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.inner.copy_async(src, dst, size)
    }

    fn copy_from_host(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy_from_host(src, dst)
    }

    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy_from_host_at(src, dst, byte_offset)
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        self.inner.copy_to_host(src, dst)
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.inner.sync()
    }
}

#[cfg(feature = "gpu-tests")]
fn static_qmoe_with_optional_decline_tail(include_decline_tail: bool) -> Graph {
    use nxrt_ir::{Attribute, TensorData, WeightRef, static_shape};

    fn initializer(graph: &mut Graph, name: &str) -> ValueId {
        let value = graph.create_named_value(name, DataType::Uint8, static_shape([4]));
        graph.set_initializer(
            value,
            WeightRef::Inline(TensorData::from_raw(DataType::Uint8, vec![4], vec![0; 4]).into()),
        );
        value
    }

    let mut graph = Graph::new();
    graph.set_opset_import("", 17);
    graph.set_opset_import("com.microsoft", 1);
    let hidden = graph.create_named_value("hidden", DataType::Float32, static_shape([4]));
    let router = graph.create_named_value("router", DataType::Float32, static_shape([4]));
    graph.add_input(hidden);
    graph.add_input(router);
    let fc1_w = initializer(&mut graph, "fc1_experts_weights");
    let fc1_s = initializer(&mut graph, "fc1_scales");
    let fc1_b = initializer(&mut graph, "fc1_experts_bias");
    let fc2_w = initializer(&mut graph, "fc2_experts_weights");
    let fc2_s = initializer(&mut graph, "fc2_scales");
    let fc3_w = initializer(&mut graph, "fc3_experts_weights");
    let fc3_s = initializer(&mut graph, "fc3_scales");
    let qmoe_output = graph.create_named_value("qmoe_output", DataType::Float32, static_shape([4]));
    let mut qmoe = Node::new(
        NodeId(0),
        "QMoE",
        vec![
            Some(hidden),
            Some(router),
            Some(fc1_w),
            Some(fc1_s),
            Some(fc1_b),
            Some(fc2_w),
            Some(fc2_s),
            None,
            Some(fc3_w),
            Some(fc3_s),
        ],
        vec![qmoe_output],
    );
    qmoe.set_domain("com.microsoft");
    for (name, value) in [
        ("expert_weight_bits", Attribute::Int(4)),
        ("block_size", Attribute::Int(16)),
        ("k", Attribute::Int(2)),
        ("activation_type", Attribute::String(b"silu".to_vec())),
        ("normalize_routing_weights", Attribute::Int(0)),
        ("swiglu_fusion", Attribute::Int(0)),
    ] {
        qmoe.attributes.insert(name.into(), value);
    }
    graph.insert_node(qmoe);
    if include_decline_tail {
        let output = graph.create_named_value("output", DataType::Float32, static_shape([4]));
        let mut tail = Node::new(NodeId(1), "Relu", vec![Some(qmoe_output)], vec![output]);
        tail.name = "strict_decline_after_qmoe".into();
        graph.insert_node(tail);
        graph.add_output(output);
    } else {
        graph.add_output(qmoe_output);
    }
    graph
}

#[cfg(feature = "gpu-tests")]
#[test]
#[ignore = "requires idle CUDA device; CUDA_VISIBLE_DEVICES=<idle> --ignored"]
fn strict_cuda_failed_build_rolls_back_real_qmoe_producer_and_preserves_sibling() {
    use nxrt_ep_api::executor_artifacts::ExecutorRouteResidencyConfig;
    use nxrt_ep_cuda::weight_paging::DeviceOffloadPolicy;
    use nxrt_memory_governor::{LeaseLedger, LedgerGovernor};

    let governor: Arc<dyn nxrt_memory_governor::MemoryGovernor + Send + Sync> =
        Arc::new(LedgerGovernor::new(LeaseLedger::new(8 << 30, 0, 0)));
    let policy = DeviceOffloadPolicy {
        enabled: true,
        device_budget_bytes: Some(8 << 30),
        ..DeviceOffloadPolicy::default()
    };
    let provider = match nxrt_ep_cuda::CudaExecutionProvider::
        initialized_with_offload_policy_governor_and_route_config(
            0,
            policy,
            governor,
            ExecutorRouteResidencyConfig::Enabled,
        ) {
        Ok(provider) => Arc::new(provider),
        Err(error) => {
            eprintln!("SKIP: CUDA provider unavailable: {error}");
            return;
        }
    };

    let sibling = crate::executor::session_build::build_with_cuda_requirement(
        static_qmoe_with_optional_decline_tail(false),
        Arc::new(WeightStore::new()),
        provider.clone(),
        true,
        None,
        &Default::default(),
    )
    .expect("build sibling QMoE executor");
    let sibling_id = sibling.instance_id;
    let sibling_before = provider.route_residency_executor_status(sibling_id);
    assert_eq!(sibling_before.producer_nodes, 1);

    let probe = Arc::new(StrictCudaBuildRollbackProbeEp::new(provider.clone()));
    let ep: Arc<dyn ExecutionProvider> = probe.clone();
    let before_claims = provider.executor_artifact_generation_claims();
    let error = match crate::executor::session_build::build_with_cuda_requirement(
        static_qmoe_with_optional_decline_tail(true),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("strict CUDA must reject the injected post-producer decline"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("injected strict-CUDA typed decline after QMoE producer publication"),
        "the initiating build error must remain actionable: {error}"
    );

    let after_claims = provider.executor_artifact_generation_claims();
    let failed_claims = after_claims
        .iter()
        .filter(|claim| !before_claims.contains(claim))
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(
        failed_claims.len(),
        1,
        "the failed preflight must have non-vacuously claimed one exact generation"
    );
    let (failed_executor, failed_generation) = failed_claims[0];
    let failed = provider.route_residency_executor_status(failed_executor);
    let drains = probe.drains.lock().unwrap();
    assert_eq!(
        drains.as_slice(),
        &[(failed_executor, failed_generation, 1)],
        "rollback must observe one real QMoE producer and drain the exact failed generation once; \
         post-error status: {failed:?}"
    );
    assert!(failed.drained);
    assert_eq!(failed.drain_calls, 1);
    assert_eq!(failed.producer_nodes, 0);
    assert_eq!(failed.retained_banks, 0);
    assert!(
        provider
            .retired_executor_artifact_generations()
            .contains(&(failed_executor, failed_generation)),
        "the failed generation must remain tombstoned against ABA revival"
    );
    let failed_graph = static_qmoe_with_optional_decline_tail(false);
    let failed_node = failed_graph.node(NodeId(0));
    let revival = match provider.get_kernel_for_executor(
        provider.executor_artifact_policy().unwrap().provider(),
        failed_executor,
        failed_generation,
        failed_node,
        &[],
        1,
    ) {
        Ok(_) => panic!("a retired failed generation cannot publish another producer"),
        Err(error) => error,
    };
    assert!(
        revival.to_string().contains("retired")
            && revival.to_string().contains("cannot be revived"),
        "unexpected retired-generation diagnostic: {revival}"
    );
    drop(drains);

    let sibling_after = provider.route_residency_executor_status(sibling_id);
    assert_eq!(sibling_after.drain_calls, sibling_before.drain_calls);
    assert_eq!(sibling_after.producer_nodes, sibling_before.producer_nodes);
    assert_eq!(sibling_after.retained_banks, sibling_before.retained_banks);
    let sibling_generation = before_claims
        .iter()
        .find_map(|(executor, generation)| (*executor == sibling_id).then_some(*generation))
        .expect("sibling generation was claimed");
    let stale_teardown = provider
        .drain_executor_artifacts(
            provider.executor_artifact_policy().unwrap().provider(),
            sibling_id,
            failed_generation,
        )
        .expect_err("a stale generation cannot drain the live sibling");
    assert!(
        stale_teardown
            .to_string()
            .contains("refusing to consume another owner's artifacts")
    );
    let policy = provider.executor_artifact_policy().unwrap();
    let foreign_provider =
        nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::from_raw(
            policy.provider().get() + 1,
        );
    let foreign_teardown = provider
        .drain_executor_artifacts(foreign_provider, sibling_id, sibling_generation)
        .expect_err("a foreign provider label cannot drain the live sibling");
    assert!(foreign_teardown.to_string().contains("is foreign"));
    let sibling_after_hostile_teardown = provider.route_residency_executor_status(sibling_id);
    assert_eq!(
        sibling_after_hostile_teardown.drain_calls,
        sibling_before.drain_calls
    );
    assert_eq!(
        sibling_after_hostile_teardown.producer_nodes,
        sibling_before.producer_nodes
    );

    let retry = crate::executor::session_build::build_with_cuda_requirement(
        static_qmoe_with_optional_decline_tail(true),
        Arc::new(WeightStore::new()),
        ep,
        true,
        None,
        &Default::default(),
    )
    .expect("a fresh executor generation must build after rollback");
    let retry_status = provider.route_residency_executor_status(retry.instance_id);
    assert_eq!(retry_status.producer_nodes, 1);
    assert_eq!(retry_status.finalization_attempts, 1);
}

#[derive(Clone, Copy, Default)]
enum BuildProbeFinalization {
    #[default]
    Declined,
    Fail,
    ForeignGeneration,
}

#[derive(Default)]
struct BuildProbeScope {
    generation: Option<ExecutorArtifactGeneration>,
    producers: std::collections::HashSet<NodeId>,
    retired: bool,
}

#[derive(Default)]
struct BuildProbeState {
    scopes: std::collections::HashMap<ExecutorInstanceId, BuildProbeScope>,
    producer_setups: u64,
    drain_attempts: u64,
    drain_completions: u64,
    producers_seen_by_drain: Vec<usize>,
}

struct BuildTransactionProbeEp {
    inner: WeightDeliveryEp,
    provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
    state: std::sync::Mutex<BuildProbeState>,
    fail_node: Option<&'static str>,
    panic_node: Option<&'static str>,
    finalization: BuildProbeFinalization,
    fail_allocation: AtomicBool,
    fail_cleanup: AtomicBool,
    panic_cleanup: AtomicBool,
}

impl BuildTransactionProbeEp {
    fn new() -> Self {
        static NEXT_PROVIDER: AtomicU64 = AtomicU64::new(10_000);
        Self {
            inner: WeightDeliveryEp::with_device(
                false,
                Arc::new(std::sync::Mutex::new(Vec::new())),
                nxrt_ir::DeviceId::cuda(0),
                Arc::new(AtomicUsize::new(0)),
                Arc::new(AtomicUsize::new(0)),
            ),
            provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId::from_raw(
                NEXT_PROVIDER.fetch_add(1, Ordering::Relaxed),
            ),
            state: std::sync::Mutex::new(BuildProbeState::default()),
            fail_node: None,
            panic_node: None,
            finalization: BuildProbeFinalization::Declined,
            fail_allocation: AtomicBool::new(false),
            fail_cleanup: AtomicBool::new(false),
            panic_cleanup: AtomicBool::new(false),
        }
    }

    fn with_fail_node(mut self, node: &'static str) -> Self {
        self.fail_node = Some(node);
        self
    }

    fn with_panic_node(mut self, node: &'static str) -> Self {
        self.panic_node = Some(node);
        self
    }

    fn with_finalization(mut self, finalization: BuildProbeFinalization) -> Self {
        self.finalization = finalization;
        self
    }

    fn fail_next_allocation(&self) {
        self.fail_allocation.store(true, Ordering::Relaxed);
    }

    fn fail_cleanup(&self) {
        self.fail_cleanup.store(true, Ordering::Relaxed);
    }

    fn panic_cleanup(&self) {
        self.panic_cleanup.store(true, Ordering::Relaxed);
    }
}

impl ExecutionProvider for BuildTransactionProbeEp {
    fn name(&self) -> &str {
        "build_transaction_probe"
    }

    fn device_type(&self) -> DeviceType {
        DeviceType::Cuda
    }

    fn device_id(&self) -> nxrt_ir::DeviceId {
        nxrt_ir::DeviceId::cuda(0)
    }

    fn initialize(&mut self, _config: &EpConfig) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
        Ok(())
    }

    fn supports_op(
        &self,
        op: &Node,
        opset: u64,
        shapes: &[Shape],
        input_dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        self.inner
            .supports_op(op, opset, shapes, input_dtypes, layouts)
    }

    fn get_kernel(
        &self,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        self.inner.get_kernel(op, shapes, opset)
    }

    fn get_kernel_for_executor(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        op: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
        if provider != self.provider {
            return Err(EpError::KernelFailed(format!(
                "probe executor {} received foreign provider {}",
                executor.get(),
                provider.get(),
            )));
        }
        {
            let mut state = self.state.lock().unwrap();
            let scope = state.scopes.entry(executor).or_default();
            match scope.generation {
                None => scope.generation = Some(generation),
                Some(active) if active == generation && !scope.retired => {}
                Some(active) => {
                    return Err(EpError::KernelFailed(format!(
                        "probe executor {} generation {} is stale or retired; active generation \
                         is {}",
                        executor.get(),
                        generation.get(),
                        active.get(),
                    )));
                }
            }
            if scope.producers.insert(op.id()) {
                state.producer_setups += 1;
            }
        }
        if self.panic_node == Some(op.name.as_str()) {
            panic!("injected panic after partial artifact publication");
        }
        if self.fail_node == Some(op.name.as_str()) {
            return Err(EpError::KernelFailed(format!(
                "injected kernel admission failure at {}",
                op.name
            )));
        }
        self.inner.get_kernel(op, shapes, opset)
    }

    fn executor_artifact_policy(&self) -> nxrt_ep_api::Result<ExecutorArtifactPolicy> {
        Ok(ExecutorArtifactPolicy::new(
            self.provider,
            self.device_id(),
            ExecutorRouteResidencyConfig::Enabled,
        ))
    }

    fn inspect_executor_artifacts(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
        readiness: nxrt_ep_api::executor_artifacts::ExecutorArtifactReadinessEpoch,
        _graph: &Graph,
        _banks: &[nxrt_ep_api::FinalizedExpertBank],
    ) -> nxrt_ep_api::Result<ExecutorArtifactReport> {
        match self.finalization {
            BuildProbeFinalization::Fail => Err(EpError::KernelFailed(
                "injected provider-artifact finalization failure".into(),
            )),
            BuildProbeFinalization::ForeignGeneration => Ok(ExecutorArtifactReport::observed(
                provider,
                executor,
                ExecutorArtifactGeneration::from_raw(generation.get() + 1),
                readiness,
                ExecutorArtifactState::Declined,
            )),
            BuildProbeFinalization::Declined => Ok(ExecutorArtifactReport::observed(
                provider,
                executor,
                generation,
                readiness,
                ExecutorArtifactState::Declined,
            )),
        }
    }

    fn drain_executor_artifacts(
        &self,
        provider: nxrt_ep_api::executor_artifacts::ExecutorArtifactProviderId,
        executor: ExecutorInstanceId,
        generation: ExecutorArtifactGeneration,
    ) -> nxrt_ep_api::Result<()> {
        if self.panic_cleanup.swap(false, Ordering::Relaxed) {
            panic!("injected provider rollback panic");
        }
        let mut state = self.state.lock().unwrap();
        state.drain_attempts += 1;
        if self.fail_cleanup.load(Ordering::Relaxed) {
            return Err(EpError::KernelFailed(
                "injected exact-generation rollback failure".into(),
            ));
        }
        if provider != self.provider {
            return Err(EpError::KernelFailed("foreign probe provider".into()));
        }
        let Some(scope) = state.scopes.get_mut(&executor) else {
            return Ok(());
        };
        if scope.generation != Some(generation) {
            return Err(EpError::KernelFailed(
                "stale probe generation cannot drain the active scope".into(),
            ));
        }
        if scope.retired {
            return Ok(());
        }
        let producers = scope.producers.len();
        scope.producers.clear();
        scope.retired = true;
        state.producers_seen_by_drain.push(producers);
        state.drain_completions += 1;
        Ok(())
    }

    fn allocate(&self, size: usize, alignment: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
        if self.fail_allocation.swap(false, Ordering::Relaxed) {
            return Err(EpError::OutOfMemory {
                requested: size,
                available: 0,
            });
        }
        self.inner.allocate(size, alignment)
    }

    fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
        self.inner.deallocate(buffer)
    }

    fn copy(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy(src, dst, size)
    }

    fn copy_async(
        &self,
        src: &DeviceBuffer,
        dst: &mut DeviceBuffer,
        size: usize,
    ) -> nxrt_ep_api::Result<Fence> {
        self.inner.copy_async(src, dst, size)
    }

    fn copy_from_host(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy_from_host(src, dst)
    }

    fn copy_from_host_at(
        &self,
        src: &[u8],
        dst: &mut DeviceBuffer,
        byte_offset: usize,
    ) -> nxrt_ep_api::Result<()> {
        self.inner.copy_from_host_at(src, dst, byte_offset)
    }

    fn copy_to_host(&self, src: &DeviceBuffer, dst: &mut [u8]) -> nxrt_ep_api::Result<()> {
        self.inner.copy_to_host(src, dst)
    }

    fn sync(&self) -> nxrt_ep_api::Result<()> {
        self.inner.sync()
    }
}

fn build_transaction_probe_graph(names: &[&str]) -> Graph {
    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);
    let mut value = graph.create_named_value("input", DataType::Float32, vec![Dim::Static(1)]);
    graph.add_input(value);
    for (index, name) in names.iter().enumerate() {
        let output = graph.create_named_value(
            format!("value_{index}"),
            DataType::Float32,
            vec![Dim::Static(1)],
        );
        let mut node = Node::new(
            NodeId(index as u32),
            "Identity",
            vec![Some(value)],
            vec![output],
        );
        node.name = (*name).to_string();
        graph.insert_node(node);
        value = output;
    }
    graph.add_output(value);
    graph
}

fn assert_probe_rolled_back_once(ep: &BuildTransactionProbeEp, producers: usize) {
    let state = ep.state.lock().unwrap();
    assert_eq!(state.producer_setups, producers as u64);
    assert_eq!(state.drain_attempts, 1);
    assert_eq!(state.drain_completions, 1);
    assert_eq!(state.producers_seen_by_drain, [producers]);
    assert!(
        state
            .scopes
            .values()
            .all(|scope| scope.retired && scope.producers.is_empty())
    );
}

#[test]
fn strict_cuda_partial_multinode_admission_rolls_back_once() {
    let ep =
        Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline_after_two_publications"));
    let error = match crate::executor::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&[
            "first_publication",
            "second_publication",
            "decline_after_two_publications",
        ]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("strict CUDA must reject partial multi-node admission"),
        Err(error) => error,
    };
    let SessionError::CudaKernelCreationFailed { node, source, .. } = error else {
        panic!("expected a kernel creation failure, not a provider decline: {error}");
    };
    assert!(node.contains("decline_after_two_publications"), "{node}");
    assert!(matches!(source, EpError::KernelFailed(message)
        if message.contains("injected kernel admission failure at decline_after_two_publications")));
    assert_probe_rolled_back_once(&ep, 3);
}

#[test]
fn non_strict_cpu_fallback_rebinds_after_rolling_back_cuda_scope_once() {
    let ep = Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline"));
    let executor = crate::executor::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer", "decline"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        false,
        None,
        &Default::default(),
    )
    .expect("non-strict placement may fall back only after rollback");
    assert_eq!(executor.device_id().device_type, DeviceType::Cpu);
    assert_probe_rolled_back_once(&ep, 2);
    drop(executor);
    assert_probe_rolled_back_once(&ep, 2);
}

#[test]
fn build_finalization_failure_rolls_back_before_executor_owns_teardown() {
    let ep =
        Arc::new(BuildTransactionProbeEp::new().with_finalization(BuildProbeFinalization::Fail));
    let error = match crate::executor::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("provider finalization failure must reject the build"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("injected provider-artifact finalization failure")
    );
    assert_probe_rolled_back_once(&ep, 1);
}

#[test]
fn foreign_generation_finalization_report_rolls_back_exact_build_scope() {
    let ep = Arc::new(
        BuildTransactionProbeEp::new().with_finalization(BuildProbeFinalization::ForeignGeneration),
    );
    let error = match crate::executor::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("foreign generation report must reject the build"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("provider artifact report mismatch")
    );
    assert_probe_rolled_back_once(&ep, 1);
}

#[test]
fn post_preflight_executor_allocation_failure_rolls_back_exact_scope() {
    let ep = Arc::new(BuildTransactionProbeEp::new());
    ep.fail_next_allocation();
    let error = match crate::executor::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("injected executor allocation failure must reject the build"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("device OOM"),
        "unexpected allocation failure: {error}"
    );
    assert_probe_rolled_back_once(&ep, 1);
}

#[test]
fn rollback_failure_preserves_initiating_build_error_and_is_not_retried() {
    let ep = Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline"));
    ep.fail_cleanup();
    let error = match crate::executor::session_build::build_with_cuda_requirement(
        build_transaction_probe_graph(&["producer", "decline"]),
        Arc::new(WeightStore::new()),
        ep.clone(),
        true,
        None,
        &Default::default(),
    ) {
        Ok(_) => panic!("strict CUDA must reject the injected decline"),
        Err(error) => error,
    };
    assert!(
        matches!(
            error,
            SessionError::ExecutionProviderArtifactRollbackFailed { .. }
        ),
        "cleanup failure must retain a typed aggregate: {error}"
    );
    let message = error.to_string();
    assert!(message.contains("injected kernel admission failure at decline"));
    assert!(message.contains("injected exact-generation rollback failure"));
    let state = ep.state.lock().unwrap();
    assert_eq!(state.producer_setups, 2);
    assert_eq!(state.drain_attempts, 1);
    assert_eq!(state.drain_completions, 0);
}

#[test]
fn rollback_panic_is_converted_without_masking_the_build_error() {
    let ep = Arc::new(BuildTransactionProbeEp::new().with_fail_node("decline"));
    ep.panic_cleanup();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe({
        let ep = ep.clone();
        move || {
            crate::executor::session_build::build_with_cuda_requirement(
                build_transaction_probe_graph(&["producer", "decline"]),
                Arc::new(WeightStore::new()),
                ep,
                true,
                None,
                &Default::default(),
            )
        }
    }));
    let error = match result {
        Ok(Err(error)) => error,
        Ok(Ok(_)) => panic!("strict CUDA must reject the injected decline"),
        Err(_) => panic!("rollback panic must be converted into an actionable build error"),
    };
    let message = error.to_string();
    assert!(message.contains("injected kernel admission failure at decline"));
    assert!(message.contains("provider-artifact rollback panicked"));
}

#[test]
fn panic_after_partial_publication_runs_transaction_drop_once() {
    let ep = Arc::new(BuildTransactionProbeEp::new().with_panic_node("panic_after_publish"));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe({
        let ep = ep.clone();
        move || {
            let _ = crate::executor::session_build::build_with_cuda_requirement(
                build_transaction_probe_graph(&["producer", "panic_after_publish"]),
                Arc::new(WeightStore::new()),
                ep,
                true,
                None,
                &Default::default(),
            );
        }
    }));
    assert!(result.is_err());
    assert_probe_rolled_back_once(&ep, 2);
}

#[test]
fn sequence_executor_preserves_element_arc_identity() {
    use nxrt_ir::{TensorData, WeightRef, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 17);

    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    graph.set_initializer(
        input,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [7.0f32, 8.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let zero = graph.create_named_value("zero", DataType::Int64, static_shape([]));
    graph.set_initializer(
        zero,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 0i64.to_le_bytes().to_vec()).into(),
        ),
    );
    let one = graph.create_named_value("one", DataType::Int64, static_shape([]));
    graph.set_initializer(
        one,
        WeightRef::Inline(
            TensorData::from_raw(DataType::Int64, vec![], 1i64.to_le_bytes().to_vec()).into(),
        ),
    );

    let first_sequence = graph.create_value(DataType::Float32, static_shape([]));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceConstruct",
        vec![Some(input)],
        vec![first_sequence],
    ));
    let first_at = graph.create_value(DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceAt",
        vec![Some(first_sequence), Some(zero)],
        vec![first_at],
    ));
    let inserted_sequence = graph.create_value(DataType::Float32, static_shape([]));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceInsert",
        vec![Some(first_sequence), Some(first_at)],
        vec![inserted_sequence],
    ));
    let second_at = graph.create_value(DataType::Float32, static_shape([2]));
    graph.insert_node(Node::new(
        NodeId(0),
        "SequenceAt",
        vec![Some(inserted_sequence), Some(one)],
        vec![second_at],
    ));
    graph.add_output(second_at);

    let mut executor = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let output = executor.run(&[]).unwrap();
    assert_eq!(output[0].to_vec_f32(), vec![7.0, 8.0]);

    let original = &executor.sequences[&first_sequence].elements()[0];
    let first_at_arc = &executor.seq_elem_values[&first_at];
    let inserted = &executor.sequences[&inserted_sequence].elements()[1];
    let second_at_arc = &executor.seq_elem_values[&second_at];
    assert!(original.shares_storage_with(first_at_arc));
    assert!(original.shares_storage_with(inserted));
    assert!(original.shares_storage_with(second_at_arc));
    assert_eq!(original.as_ptr(), executor.buffers[&input].as_ptr());
}

#[test]
fn view_bounds_rejects_out_of_bounds_view() {
    // A [2, 3] f32 view needs 24 bytes; give it a 16-byte backing length.
    let shape = [2usize, 3];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    let err = view_bounds(&shape, &strides, 0, DataType::Float32, 16);
    assert!(err.is_err(), "gate must reject an oversized view");

    // Exactly-fitting length is accepted.
    assert!(view_bounds(&shape, &strides, 0, DataType::Float32, 24).is_ok());
}

/// A negative byte offset region (via a byte_offset that pushes the origin
/// past the buffer) is also rejected.
#[test]
fn view_bounds_rejects_offset_overrun() {
    let shape = [4usize];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    // 4 f32 = 16 bytes; origin at byte 8 leaves only 8 bytes → overrun.
    assert!(view_bounds(&shape, &strides, 8, DataType::Float32, 16).is_err());
    assert!(view_bounds(&shape, &strides, 0, DataType::Float32, 16).is_ok());
}

#[test]
fn sub_byte_view_bounds_accepts_exact_usize_backing() {
    let shape = [usize::MAX, 2];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    assert!(
        view_bounds(&shape, &strides, 0, DataType::Int4, usize::MAX).is_ok(),
        "two Int4 values per byte exactly fill a usize::MAX-byte backing"
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn sub_byte_view_bounds_rejects_geometry_overflow() {
    let overflow_shape = [usize::MAX, 6];
    let overflow_strides = [i64::MAX, i64::MAX];
    let error = view_bounds(
        &overflow_shape,
        &overflow_strides,
        0,
        DataType::Int4,
        usize::MAX,
    );
    assert!(matches!(
        error,
        Err(SessionError::Tensor(crate::TensorError::ShapeOverflow { ref value, ref dims }))
            if value == "sub-byte tensor view element range" && dims == &overflow_shape
    ));
}

#[test]
fn sub_byte_view_bounds_rejects_offset_overrun() {
    let shape = [1usize];
    let strides = compute_contiguous_strides(&shape)
        .expect("fixture shape has representable contiguous strides");
    assert!(
        view_bounds(&shape, &strides, usize::MAX - 1, DataType::Int4, usize::MAX).is_ok(),
        "the last backing byte can hold one Int4 value"
    );
    let error = view_bounds(&shape, &strides, usize::MAX, DataType::Int4, usize::MAX);
    assert!(matches!(
        error,
        Err(SessionError::Ep(
            nxrt_ep_api::EpError::InvalidTensorView { ref reason }
        )) if reason.contains("outside backing allocation")
    ));
}

#[test]
fn sub_byte_view_bounds_respects_signed_element_strides() {
    assert!(view_bounds(&[2], &[100], 0, DataType::Uint4, 1).is_err());
    assert!(view_bounds(&[2], &[100], 0, DataType::Uint4, 51).is_ok());
    assert!(view_bounds(&[2, 2], &[1, -2], 1, DataType::Uint4, 2).is_ok());
    assert!(view_bounds(&[2, 2], &[1, -2], 0, DataType::Uint4, 2).is_err());
    assert!(view_bounds(&[2], &[0], 0, DataType::Int2, 1).is_ok());
}

#[test]
fn device_binding_validation_rejects_geometry_overflow() {
    let element_count = usize::MAX / 4;
    let error = crate::tensor::required_binding_bytes(DataType::Float64, &[element_count], "huge");
    assert!(matches!(error, Err(crate::TensorError::ShapeOverflow { .. })));
}

/// Symbol substitution: static dims pass through, bound symbols resolve, an
/// unbound symbol yields `None` (the uninferred-shape signal).
#[test]
fn substitute_resolves_bound_symbols_only() {
    let mut bindings = HashMap::new();
    bindings.insert(SymbolId(0), 7usize);
    let shape = vec![Dim::Symbolic(SymbolId(0)), Dim::Static(4)];
    assert_eq!(substitute(&shape, &bindings), Some(vec![7, 4]));

    let unbound = vec![Dim::Symbolic(SymbolId(1)), Dim::Static(4)];
    assert_eq!(substitute(&unbound, &bindings), None);
}

/// H-D1: element-count multiplication must be overflow-checked so a huge or
/// malicious shape reports `ShapeOverflow` instead of wrapping `usize` and
/// under-sizing the buffer.
#[test]
fn checked_numel_detects_overflow() {
    // Well-formed shapes multiply normally.
    assert_eq!(checked_numel(&[2, 3, 4], || "v".into()).unwrap(), 24);
    assert_eq!(checked_numel(&[], || "v".into()).unwrap(), 1);

    // A product past usize::MAX overflows.
    let huge = [usize::MAX, 2];
    let err = checked_numel(&huge, || "value#9".into());
    assert!(matches!(err, Err(SessionError::Tensor(crate::TensorError::ShapeOverflow { .. }))));
}

#[test]
fn checked_numel_empty_axes_override_an_overflowing_prefix() {
    for shape in [[0, usize::MAX, 2], [usize::MAX, 0, 2], [usize::MAX, 2, 0]] {
        assert_eq!(
            checked_numel(&shape, || panic!(
                "empty geometry must not format an overflow error"
            ))
            .unwrap(),
            0,
            "{shape:?}"
        );
    }
}

/// H-D1 (byte layer): even when the element *count* fits in `usize`, the
/// count → bytes multiply can wrap for a fixed-width dtype. The allocation
/// path must report `ShapeOverflow` rather than under-allocating.
#[test]
fn checked_storage_bytes_detects_byte_overflow() {
    // `usize::MAX / 4` elements fit in usize (pass checked_numel) but
    // `* 8` bytes for Float64 wraps — this is the exploited under-alloc.
    let numel = usize::MAX / 4;
    let err = checked_storage_bytes(DataType::Float64, numel, || "value#9".into(), &[numel]);
    assert!(matches!(&err, Err(SessionError::Tensor(crate::TensorError::ShapeOverflow { .. }))));
    let message = err.unwrap_err().to_string();
    assert!(
        message.contains("storage geometry") && message.contains("reduce"),
        "{message}"
    );

    // A well-formed size passes through unchanged.
    assert_eq!(
        checked_storage_bytes(DataType::Float32, 4, || "v".into(), &[4]).unwrap(),
        16
    );
}

#[test]
fn dynamic_output_shapes_compress_counts_selected_values() {
    use nxrt_ir::Attribute;

    let mut axis_node = Node::new(NodeId(0), "Compress", vec![], vec![]);
    axis_node
        .attributes
        .insert("axis".into(), Attribute::Int(-1));
    assert_eq!(
        dynamic_output_shapes(
            &axis_node,
            &[vec![2, 4], vec![5]],
            &[DataType::Float32, DataType::Bool],
            &[None, Some(vec![1, 0, 1, 1, 1])],
            &[],
            11,
        ),
        Some(vec![vec![2, 3]]),
        "condition entries beyond the selected axis must be ignored"
    );

    let flat_node = Node::new(NodeId(1), "Compress", vec![], vec![]);
    assert_eq!(
        dynamic_output_shapes(
            &flat_node,
            &[vec![2, 3], vec![4]],
            &[DataType::Float32, DataType::Bool],
            &[None, Some(vec![0, 1, 1, 0])],
            &[],
            11,
        ),
        Some(vec![vec![2]])
    );
}

#[test]
fn compress_condition_allows_image_sized_boolean_vectors() {
    let image_condition = MAX_SHAPE_DATA_ELEMS + 1;
    assert!(bounded_compress_condition(
        DataType::Bool,
        &[image_condition]
    ));
    assert!(!bounded_shape_input(DataType::Bool, &[image_condition]));
    assert!(!bounded_compress_condition(
        DataType::Int64,
        &[image_condition]
    ));
    assert!(!bounded_compress_condition(
        DataType::Bool,
        &[(1 << 20) + 1]
    ));
}

/// #1195 behavioural falsification. A `Compress` whose boolean condition is
/// longer than `MAX_SHAPE_DATA_ELEMS` (an image-sized mask) must still resolve
/// its data-dependent output shape and run to completion. Before the fix the
/// condition was rejected by the ordinary shape-data bound, so
/// `resolve_node_outputs` handed `dynamic_output_shapes` a `None` condition and
/// the run failed with `UnresolvedShape { op: "Compress" }`. Reverting the
/// dispatch routing (`compress_condition_i64` for `Compress` input 1 back to
/// `shape_input_i64`) makes this test go RED, while the shipped predicate-only
/// test stays green. The empty/full cases also cover the all-false and all-true
/// condition boundaries through the real resolve + kernel path.
#[test]
fn compress_runs_with_image_sized_condition_including_empty_and_full() {
    use nxrt_ir::{Attribute, TensorData};

    let n = MAX_SHAPE_DATA_ELEMS + 500; // 1524: past the shape-data bound, under 1<<20.
    assert!(n > MAX_SHAPE_DATA_ELEMS);

    // (selected indices, expected output length)
    let scenarios: Vec<(Vec<usize>, usize)> = vec![
        (vec![0, 7, n - 1], 3), // sparse selection spanning the ends
        (Vec::new(), 0),        // all-false -> empty output
        ((0..n).collect(), n),  // all-true  -> full output
    ];

    for (selected, expected_len) in scenarios {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);

        let x = graph.create_named_value("x", DataType::Float32, static_shape([n]));
        graph.add_input(x);

        let mut cond_bytes = vec![0u8; n];
        for &i in &selected {
            cond_bytes[i] = 1;
        }
        let cond = graph.create_named_value("cond", DataType::Bool, static_shape([n]));
        graph.set_initializer(
            cond,
            WeightRef::Inline(TensorData::from_raw(DataType::Bool, vec![n], cond_bytes).into()),
        );

        // A symbolic output extent keeps the shape unresolved after static
        // inference, so the data-dependent resolve path (and the #1195 routing)
        // is the only thing that can size the output.
        let extent = graph.create_symbol(None);
        let y = graph.create_named_value("y", DataType::Float32, vec![Dim::Symbolic(extent)]);
        let mut node = Node::new(NodeId(0), "Compress", vec![Some(x), Some(cond)], vec![y]);
        node.attributes.insert("axis".into(), Attribute::Int(0));
        graph.insert_node(node);
        graph.add_output(y);

        let mut executor = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();

        let x_data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let x_val = Tensor::from_f32(&[n], &x_data).unwrap();
        let outputs = executor
            .run(&[("x", &x_val)])
            .expect("an image-sized Compress condition must resolve its output shape");
        let out = outputs[0].to_vec_f32();
        assert_eq!(
            out.len(),
            expected_len,
            "selected count must set the Compress output extent"
        );
        let expected: Vec<f32> = selected.iter().map(|&i| i as f32).collect();
        assert_eq!(
            out, expected,
            "Compress must gather exactly the selected rows"
        );
    }
}

/// Boundary behaviour of the Compress output-extent count that the #1195 sizer
/// feeds an image-sized condition into: the count clamps to the axis length when
/// the condition is longer, counts only the provided entries when it is shorter,
/// and spans the empty (all-false) and full (all-true) ends.
#[test]
fn dynamic_output_shapes_compress_boundary_counts() {
    use nxrt_ir::Attribute;

    let mut node = Node::new(NodeId(0), "Compress", vec![], vec![]);
    node.attributes.insert("axis".into(), Attribute::Int(0));

    let count = |cond: Vec<i64>, axis_dim: usize| {
        dynamic_output_shapes(
            &node,
            &[vec![axis_dim], vec![cond.len()]],
            &[DataType::Float32, DataType::Bool],
            &[None, Some(cond)],
            &[],
            17,
        )
    };

    // Condition longer than the axis: entries past the axis length are ignored.
    assert_eq!(count(vec![1, 1, 1, 1, 1], 3), Some(vec![vec![3]]));
    // Condition shorter than the axis: only the provided entries are counted.
    assert_eq!(count(vec![1, 0, 1], 6), Some(vec![vec![2]]));
    // All-false selects nothing: an empty output extent.
    assert_eq!(count(vec![0, 0, 0, 0], 4), Some(vec![vec![0]]));
    // All-true selects the whole axis.
    assert_eq!(count(vec![1, 1, 1, 1], 4), Some(vec![vec![4]]));
}

#[test]
fn dynamic_output_shapes_unpack_reads_runtime_scalar_count() {
    let mut node = Node::new(
        NodeId(0),
        "Unpack",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    node.attributes.insert("bits".into(), Attribute::Int(3));
    let shapes = [vec![2, 1], vec![]];
    let dtypes = [DataType::Uint8, DataType::Int64];
    for count in [1, 2] {
        assert_eq!(
            dynamic_output_shapes(&node, &shapes, &dtypes, &[None, Some(vec![count])], &[], 29),
            Some(vec![vec![2, count as usize]])
        );
    }
    assert_eq!(
        dynamic_output_shapes(&node, &shapes, &dtypes, &[None, Some(vec![3])], &[], 29),
        None
    );
}

#[test]
fn dynamic_output_shapes_stft_reads_runtime_step_and_frame_length() {
    let node = Node::new(
        NodeId(0),
        "STFT",
        vec![Some(ValueId(0)), Some(ValueId(1)), None, Some(ValueId(3))],
        vec![ValueId(4)],
    );
    let input_shapes = vec![vec![2, 16, 1], vec![], vec![], vec![]];
    let input_dtypes = vec![
        DataType::Float32,
        DataType::Int64,
        DataType::Undefined,
        DataType::Int64,
    ];

    for (step, expected_frames) in [(2, 5), (4, 3)] {
        let input_values = vec![None, Some(vec![step]), None, Some(vec![8])];
        assert_eq!(
            dynamic_output_shapes(&node, &input_shapes, &input_dtypes, &input_values, &[], 17,),
            Some(vec![vec![2, expected_frames, 5, 2]])
        );
    }
}

/// The data-dependent shape sizer must return exactly one shape per output
/// so the run loop's `out_shapes[oi]` indexing can never misindex. Slice is
/// single-output, so it returns a 1-element Vec; the run loop additionally
/// guards the count (see `OutputShapeCountMismatch`).
#[test]
fn dynamic_output_shapes_slice_is_single_output() {
    let node = Node::new(NodeId(0), "Slice", vec![], vec![]);
    let input_shapes = vec![vec![4usize, 2]];
    let input_values = vec![
        None,          // data (unused by sizer)
        Some(vec![1]), // starts
        Some(vec![3]), // ends
        Some(vec![0]), // axes
        Some(vec![1]), // steps
    ];
    let input_dtypes = vec![
        DataType::Float32,
        DataType::Int64,
        DataType::Int64,
        DataType::Int64,
        DataType::Int64,
    ];
    let out =
        dynamic_output_shapes(&node, &input_shapes, &input_dtypes, &input_values, &[], 17).unwrap();
    assert_eq!(out.len(), 1, "Slice must resolve exactly one output shape");
    assert_eq!(out[0], vec![2, 2]);

    let mut custom_slice = Node::new(NodeId(1), "Slice", vec![], vec![ValueId(0)]);
    custom_slice.set_domain("example.custom");
    assert!(
        dynamic_output_shapes(
            &custom_slice,
            &input_shapes,
            &input_dtypes,
            &input_values,
            &[],
            17
        )
        .is_none(),
        "ONNX Slice semantics must not be applied to an unrelated custom-domain op"
    );

    // An op the sizer cannot resolve returns None (surfaces as UnresolvedShape).
    let other = Node::new(
        NodeId(2),
        "NxrtNeverRegisteredSentinelOp",
        vec![],
        vec![ValueId(0)],
    );
    assert!(
        dynamic_output_shapes(&other, &input_shapes, &input_dtypes, &input_values, &[], 17)
            .is_none()
    );
}

#[test]
fn dynamic_output_shapes_unsqueeze_supports_input_and_attribute_axes() {
    use nxrt_ir::Attribute;

    let input_axes = Node::new(
        NodeId(0),
        "Unsqueeze",
        vec![Some(ValueId(0)), Some(ValueId(1))],
        vec![ValueId(2)],
    );
    assert_eq!(
        dynamic_output_shapes(
            &input_axes,
            &[vec![2, 3], vec![2]],
            &[DataType::Float32, DataType::Int64],
            &[None, Some(vec![0, -1])],
            &[],
            17,
        ),
        Some(vec![vec![1, 2, 3, 1]])
    );

    let mut attribute_axes = Node::new(
        NodeId(1),
        "Unsqueeze",
        vec![Some(ValueId(0))],
        vec![ValueId(1)],
    );
    attribute_axes
        .attributes
        .insert("axes".into(), Attribute::Ints(vec![1, -1]));
    assert_eq!(
        dynamic_output_shapes(
            &attribute_axes,
            &[vec![2, 3]],
            &[DataType::Float32],
            &[None],
            &[],
            11,
        ),
        Some(vec![vec![2, 1, 3, 1]])
    );
}

#[test]
fn dynamic_output_shapes_resize_reads_runtime_scales() {
    let node = Node::new(
        NodeId(0),
        "Resize",
        vec![Some(ValueId(0)), Some(ValueId(1)), Some(ValueId(2))],
        vec![ValueId(3)],
    );
    assert_eq!(
        dynamic_output_shapes(
            &node,
            &[vec![1, 128, 13, 13], vec![8], vec![4]],
            &[DataType::Float32, DataType::Float32, DataType::Float32],
            &[None, None, None],
            &[None, None, Some(vec![1.0, 1.0, 2.0, 2.0])],
            11,
        ),
        Some(vec![vec![1, 128, 26, 26]])
    );
}

#[test]
fn dynamic_output_shapes_non_max_suppression_counts_selected_boxes() {
    let node = Node::new(
        NodeId(0),
        "NonMaxSuppression",
        (0..5).map(|index| Some(ValueId(index))).collect(),
        vec![ValueId(5)],
    );
    let shapes = vec![vec![1, 3, 4], vec![1, 1, 3], vec![], vec![], vec![]];
    let dtypes = vec![
        DataType::Float32,
        DataType::Float32,
        DataType::Int64,
        DataType::Float32,
        DataType::Float32,
    ];
    let ints = vec![None, None, Some(vec![2]), None, None];
    let floats = vec![
        Some(vec![0., 0., 1., 1., 0., 0., 0.9, 0.9, 2., 2., 3., 3.]),
        Some(vec![0.9, 0.8, 0.7]),
        None,
        Some(vec![0.5]),
        Some(vec![0.0]),
    ];
    assert_eq!(
        dynamic_output_shapes(&node, &shapes, &dtypes, &ints, &floats, 11),
        Some(vec![vec![2, 3]])
    );
}

#[test]
fn dynamic_output_shapes_gqa_supports_packed_qkv() {
    use nxrt_ir::{Attribute, ValueId};

    let mut node = Node::new(
        NodeId(0),
        "GroupQueryAttention",
        vec![
            Some(ValueId(0)),
            None,
            None,
            Some(ValueId(3)),
            Some(ValueId(4)),
            Some(ValueId(5)),
            Some(ValueId(6)),
        ],
        vec![ValueId(7), ValueId(8), ValueId(9)],
    );
    node.set_domain("com.microsoft");
    node.attributes
        .insert("num_heads".into(), Attribute::Int(14));
    node.attributes
        .insert("kv_num_heads".into(), Attribute::Int(2));
    let input_shapes = vec![
        vec![1, 1, 1152],
        vec![],
        vec![],
        vec![1, 2, 16, 64],
        vec![1, 2, 16, 64],
        vec![1],
        vec![],
    ];
    let input_values = vec![None, None, None, None, None, None, Some(vec![17])];

    assert_eq!(
        dynamic_output_shapes(
            &node,
            &input_shapes,
            &[
                DataType::Float32,
                DataType::Undefined,
                DataType::Undefined,
                DataType::Float32,
                DataType::Float32,
                DataType::Int32,
                DataType::Int32,
            ],
            &input_values,
            &[],
            1,
        ),
        Some(vec![
            vec![1, 1, 896],
            vec![1, 2, 17, 64],
            vec![1, 2, 17, 64],
        ])
    );
}

/// The effective opset is read from the graph's import for the op's domain,
/// with the default and `ai.onnx` spellings treated as one.
#[test]
fn effective_opset_reads_graph_import() {
    let mut graph = Graph::default();
    graph.set_opset_import(String::new(), 12);
    let node = Node::new(NodeId(0), "Softmax", vec![], vec![]);
    assert_eq!(effective_opset(&graph, &node), 12);

    graph.set_opset_import(String::new(), 0);
    assert_eq!(effective_opset(&graph, &node), 0);
}

#[test]
#[should_panic(expected = "internal invariant violated")]
fn effective_opset_requires_validated_import() {
    effective_opset(
        &Graph::default(),
        &Node::new(NodeId(0), "Softmax", vec![], vec![]),
    );
}

#[test]
fn child_executor_binds_formals_captures_and_inline_initializers_in_output_order() {
    use nxrt_ir::{TensorData, WeightRef, static_shape};

    let mut body = Graph::new();
    let formal = body.create_named_value("formal", DataType::Float32, static_shape([2]));
    body.add_input(formal);
    let captured = body.create_named_value("captured", DataType::Float32, static_shape([2]));
    let one = body.create_named_value("one", DataType::Float32, static_shape([2]));
    body.set_initializer(
        one,
        WeightRef::Inline(
            TensorData::from_raw(
                DataType::Float32,
                vec![2],
                [1.0f32, 1.0]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            )
            .into(),
        ),
    );
    let sum = body.create_named_value("sum", DataType::Float32, static_shape([2]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(formal), Some(captured)],
        vec![sum],
    ));
    let adjusted = body.create_named_value("adjusted", DataType::Float32, static_shape([2]));
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(sum), Some(one)],
        vec![adjusted],
    ));
    // Deliberately reverse production order to prove formal output ordering.
    body.add_output(adjusted);
    body.add_output(sum);

    let mut opsets = HashMap::new();
    opsets.insert(String::new(), 17);
    let mut child = ChildExecutor::new(
        "direct-test",
        body,
        opsets,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        session_build::child_compiler(Default::default()),
        &Default::default(),
    )
    .unwrap();
    let mut outer_scope = HashMap::new();
    outer_scope.insert(
        "captured".to_string(),
        Tensor::from_f32(&[2], &[10.0, 20.0]).unwrap(),
    );

    let first = Tensor::from_f32(&[2], &[2.0, 3.0]).unwrap();
    let outputs = child.run(&[&first], &outer_scope).unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].to_vec_f32(), vec![13.0, 24.0]);
    assert_eq!(outputs[1].to_vec_f32(), vec![12.0, 23.0]);
    assert_eq!(child.stats(), ChildExecutorStats { builds: 1, runs: 1 });

    let second = Tensor::from_f32(&[2], &[-1.0, 4.0]).unwrap();
    let outputs = child.run(&[&second], &outer_scope).unwrap();
    assert_eq!(outputs[0].to_vec_f32(), vec![10.0, 25.0]);
    assert_eq!(outputs[1].to_vec_f32(), vec![9.0, 24.0]);
    assert_eq!(
        child.stats(),
        ChildExecutorStats { builds: 1, runs: 2 },
        "matching input signatures must reuse the compiled child plan"
    );
}

fn unary_child(name: &str) -> ChildExecutor {
    let mut body = Graph::new();
    let input = body.create_named_value("input", DataType::Float32, Vec::new());
    body.add_input(input);
    let output = body.create_named_value("output", DataType::Float32, Vec::new());
    body.insert_node(Node::new(
        NodeId(0),
        "Relu",
        vec![Some(input)],
        vec![output],
    ));
    body.add_output(output);

    let mut opsets = HashMap::new();
    opsets.insert(String::new(), 17);
    ChildExecutor::new(
        name,
        body,
        opsets,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        session_build::child_compiler(Default::default()),
        &Default::default(),
    )
    .unwrap()
}

#[test]
fn child_executor_reuses_a_signature_after_an_intervening_signature() {
    let mut child = unary_child("a-b-a");
    let outer_scope = HashMap::new();
    let a = Tensor::from_f32(&[1], &[-1.0]).unwrap();
    let b = Tensor::from_f32(&[2], &[-2.0, 3.0]).unwrap();

    assert_eq!(
        child.run(&[&a], &outer_scope).unwrap()[0].to_vec_f32(),
        vec![0.0]
    );
    assert_eq!(
        child.run(&[&b], &outer_scope).unwrap()[0].to_vec_f32(),
        vec![0.0, 3.0]
    );
    assert_eq!(
        child.run(&[&a], &outer_scope).unwrap()[0].to_vec_f32(),
        vec![0.0]
    );
    assert_eq!(child.stats(), ChildExecutorStats { builds: 2, runs: 3 });
}

#[test]
fn session_child_hook_retains_capture_diagnostic_policy() {
    let mut child = unary_child("session-child-policy");
    child.compiler = session_build::child_compiler(
        crate::SessionRuntimePolicy::default().with_log_growing_symbols(true),
    );
    let input = Tensor::from_f32(&[2], &[-2.0, 3.0]).unwrap();
    let outputs = child.run(&[&input], &HashMap::new()).unwrap();

    assert_eq!(outputs[0].to_vec_f32(), vec![0.0, 3.0]);
    assert!(child.compiled[0].exec.log_growing_symbols);
}

#[test]
fn child_executor_keeps_cached_plan_after_injected_compiler_declines_new_shape() {
    let mut child = unary_child("injected-compiler");
    let compiler = child.compiler.clone();
    child.compiler = ChildCompiler::new(move |request| {
            let input = request.graph.value(request.graph.inputs()[0]);
            if matches!(input.shape(), [Dim::Static(2)]) {
                return Err(SessionError::UnsupportedModel {
                    reason: "injected test compiler declines two-element input; use one element"
                        .into(),
                });
            }
            compiler.compile(request)
    });
    let scope = HashMap::new();
    let admitted = Tensor::from_f32(&[1], &[-1.0]).unwrap();
    let declined = Tensor::from_f32(&[2], &[-2.0, 3.0]).unwrap();

    assert_eq!(
        child.run(&[&admitted], &scope).unwrap()[0].to_vec_f32(),
        vec![0.0]
    );
    let error = child.run(&[&declined], &scope).unwrap_err();
    assert!(
        error.to_string().contains("injected test compiler declines"),
        "{error}"
    );
    assert_eq!(
        child.run(&[&admitted], &scope).unwrap()[0].to_vec_f32(),
        vec![0.0]
    );
    assert_eq!(child.stats(), ChildExecutorStats { builds: 1, runs: 2 });
}

#[test]
fn child_executor_lru_evicts_oldest_signature_only() {
    let mut child = unary_child("lru-eviction");
    let outer_scope = HashMap::new();
    let inputs = (1..=CHILD_EXECUTOR_CACHE_CAPACITY + 1)
        .map(|len| Tensor::from_f32(&[len], &vec![len as f32; len]).unwrap())
        .collect::<Vec<_>>();

    for input in &inputs {
        child.run(&[input], &outer_scope).unwrap();
    }
    assert_eq!(
        child.stats(),
        ChildExecutorStats {
            builds: (CHILD_EXECUTOR_CACHE_CAPACITY + 1) as u64,
            runs: (CHILD_EXECUTOR_CACHE_CAPACITY + 1) as u64,
        }
    );

    child.run(&[&inputs[0]], &outer_scope).unwrap();
    child.run(&[inputs.last().unwrap()], &outer_scope).unwrap();
    assert_eq!(
        child.stats(),
        ChildExecutorStats {
            builds: (CHILD_EXECUTOR_CACHE_CAPACITY + 2) as u64,
            runs: (CHILD_EXECUTOR_CACHE_CAPACITY + 3) as u64,
        },
        "the evicted oldest signature must rebuild while a recent entry remains cached"
    );
}

fn captured_add_child(name: &str) -> ChildExecutor {
    let mut body = Graph::new();
    let input = body.create_named_value("input", DataType::Float32, Vec::new());
    body.add_input(input);
    let captured = body.create_named_value("captured", DataType::Float32, Vec::new());
    let output = body.create_named_value("output", DataType::Float32, Vec::new());
    body.insert_node(Node::new(
        NodeId(0),
        "Add",
        vec![Some(input), Some(captured)],
        vec![output],
    ));
    body.add_output(output);

    let mut opsets = HashMap::new();
    opsets.insert(String::new(), 17);
    ChildExecutor::new(
        name,
        body,
        opsets,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        session_build::child_compiler(Default::default()),
        &Default::default(),
    )
    .unwrap()
}

#[test]
fn child_executor_cached_plan_rebinds_captures_without_stale_state() {
    let mut child = captured_add_child("capture-shadowing");
    let a_input = Tensor::from_f32(&[1], &[1.0]).unwrap();
    let b_input = Tensor::from_f32(&[2], &[2.0, 3.0]).unwrap();

    let mut scope = HashMap::new();
    scope.insert(
        "captured".to_string(),
        Tensor::from_f32(&[1], &[10.0]).unwrap(),
    );
    assert_eq!(
        child.run(&[&a_input], &scope).unwrap()[0].to_vec_f32(),
        vec![11.0]
    );

    scope.insert(
        "captured".to_string(),
        Tensor::from_f32(&[2], &[20.0, 30.0]).unwrap(),
    );
    assert_eq!(
        child.run(&[&b_input], &scope).unwrap()[0].to_vec_f32(),
        vec![22.0, 33.0]
    );

    scope.insert(
        "captured".to_string(),
        Tensor::from_f32(&[1], &[40.0]).unwrap(),
    );
    let cached = child.run(&[&a_input], &scope).unwrap()[0].to_vec_f32();
    let mut fresh = captured_add_child("capture-shadowing-fresh");
    let freshly_compiled = fresh.run(&[&a_input], &scope).unwrap()[0].to_vec_f32();

    assert_eq!(cached, vec![41.0]);
    assert_eq!(cached, freshly_compiled);
    assert_eq!(child.stats(), ChildExecutorStats { builds: 2, runs: 3 });
}

// --- weight-streaming: zero-copy borrowed initializer buffers -----------

use nxrt_ir::{WeightRef, static_shape};
use std::path::PathBuf;

/// A writable scratch dir under the workspace `target/` (never `/tmp`).
fn weightstream_tmp_dir() -> PathBuf {
    let dir = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/weightstream_test"
    ));
    std::fs::create_dir_all(&dir).expect("create weight-streaming test dir");
    dir
}

fn f32_le(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// (b) An aligned external-data initializer is backed **zero-copy** by a
/// borrowed buffer whose data pointer EQUALS the WeightStore's mmap slice —
/// no allocation, no copy. A model larger than RAM relies on this.
#[test]
fn aligned_external_initializer_is_borrowed_zero_copy() {
    let align = TensorLayout::contiguous().alignment;
    let path = weightstream_tmp_dir().join("aligned_init.bin");
    let w_data = [1.0f32, 2.0, 3.0, 4.0];
    std::fs::write(&path, f32_le(&w_data)).unwrap();

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let w = g.create_named_value("W", DataType::Float32, static_shape([4]));
    g.set_initializer(
        w,
        WeightRef::External {
            path: path.clone(),
            offset: 0, // mmap base is page-aligned -> 0 is `align`-aligned
            length: 16,
            dtype: DataType::Float32,
            dims: vec![4],
        },
    );
    let y = g.create_value(DataType::Float32, static_shape([4]));
    g.insert_node(Node::new(NodeId(0), "Relu", vec![Some(w)], vec![y]));
    g.add_output(y);

    let ep = auto_detect_cpu_ep().unwrap();
    let exec = crate::executor::session_build::build(g, Arc::new(store), ep, None, None, &Default::default()).unwrap();

    let weight = &exec.graph.initializers()[&w];
    let src = exec.weights().bytes(weight).unwrap();
    assert!(
        (src.as_ptr() as usize).is_multiple_of(align),
        "mmap window must be aligned for this test to exercise the zero-copy path"
    );
    let buf = &exec.buffers[&w];
    assert!(
        buf.is_borrowed(),
        "aligned initializer must be borrowed, not copied"
    );
    assert_eq!(
        buf.as_ptr() as *const u8,
        src.as_ptr(),
        "zero-copy: the buffer must alias the mmap bytes (no copy)"
    );

    let _ = std::fs::remove_file(&path);
}

/// (c) An external-data initializer that is dtype-aligned but not 64-byte
/// aligned remains a zero-copy mmap borrow and is numerically correct.
#[test]
fn device_unaligned_external_initializer_is_borrowed_at_dtype_alignment() {
    let align = TensorLayout::contiguous().alignment;
    let path = weightstream_tmp_dir().join("unaligned_init.bin");
    // Prefix the weight window with 8 bytes so it starts at offset 8, which
    // is f32-aligned but not a multiple of the EP allocation alignment (64).
    let offset = 8usize;
    let w_data = [5.0f32, 6.0, 7.0, 8.0];
    let mut file = vec![0u8; offset];
    file.extend_from_slice(&f32_le(&w_data));
    std::fs::write(&path, &file).unwrap();

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let w = g.create_named_value("W", DataType::Float32, static_shape([4]));
    g.set_initializer(
        w,
        WeightRef::External {
            path: path.clone(),
            offset,
            length: 16,
            dtype: DataType::Float32,
            dims: vec![4],
        },
    );
    let x = g.create_named_value("X", DataType::Float32, static_shape([4]));
    g.add_input(x);
    let y = g.create_value(DataType::Float32, static_shape([4]));
    g.insert_node(Node::new(NodeId(0), "Add", vec![Some(x), Some(w)], vec![y]));
    g.add_output(y);

    let ep = auto_detect_cpu_ep().unwrap();
    let mut exec =
        crate::executor::session_build::build(g, Arc::new(store), ep, None, None, &Default::default()).unwrap();

    let weight = &exec.graph.initializers()[&w];
    let src = exec.weights().bytes(weight).unwrap();
    assert!(
        !(src.as_ptr() as usize).is_multiple_of(align),
        "window must be unaligned for this test to exercise the fallback"
    );
    let buf = &exec.buffers[&w];
    assert!(
        buf.is_borrowed(),
        "dtype-aligned mmap initializer must remain borrowed"
    );
    assert_eq!(
        buf.as_ptr() as *const u8,
        src.as_ptr(),
        "zero-copy buffer must alias the mmap window"
    );
    assert_eq!(buf.alignment(), std::mem::align_of::<f32>());

    // The copy is numerically correct: Y = X + W.
    let x_tensor = Tensor::from_f32(&[4], &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let out = exec.run(&[("X", &x_tensor)]).unwrap();
    assert_eq!(out.len(), 1);
    let got = out[0].to_vec_f32();
    let want = [15.0f32, 26.0, 37.0, 48.0];
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-5, "got {g}, want {w}");
    }

    let _ = std::fs::remove_file(&path);
}

#[test]
fn unaligned_external_qmoe_keeps_route_first_enabled_and_matches_legacy() {
    use std::ffi::OsString;
    use std::sync::{Mutex, OnceLock};

    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let _env_guard = ENV_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("weight-offload env lock");

    struct RestoreEnv(Option<OsString>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            if let Some(value) = self.0.take() {
                // SAFETY: this test serializes all mutations it performs.
                unsafe { std::env::set_var(nxrt_ep_cpu::WEIGHT_OFFLOAD_ENV, value) };
            } else {
                // SAFETY: this test serializes all mutations it performs.
                unsafe { std::env::remove_var(nxrt_ep_cpu::WEIGHT_OFFLOAD_ENV) };
            }
        }
    }

    let _restore = RestoreEnv(std::env::var_os(nxrt_ep_cpu::WEIGHT_OFFLOAD_ENV));
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../nxrt-ep-cpu/tests/fixtures/qmoe_weight_offload/model.onnx.textproto");
    let input_values: Vec<f32> = (0..64).map(|index| index as f32 * 0.03125 - 1.0).collect();
    let router_values = vec![
        9.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 9.0,
    ];
    let input = Tensor::from_f32(&[4, 16], &input_values).unwrap();
    let router = Tensor::from_f32(&[4, 4], &router_values).unwrap();

    // SAFETY: guarded above; both executors compile synchronously here.
    unsafe { std::env::set_var(nxrt_ep_cpu::WEIGHT_OFFLOAD_ENV, "0") };
    let (legacy_graph, legacy_weights) = nxrt_loader::load_model_with_weights(
        &fixture,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut legacy = crate::executor::session_build::build(
        legacy_graph,
        legacy_weights,
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let legacy_output = legacy.run(&[("X", &input), ("router", &router)]).unwrap();

    // SAFETY: guarded above; the offload kernel captures the flag at build.
    unsafe { std::env::set_var(nxrt_ep_cpu::WEIGHT_OFFLOAD_ENV, "1") };
    let before = nxrt_ep_cpu::weight_offload_stats();
    let (offload_graph, offload_weights) = nxrt_loader::load_model_with_weights(
        &fixture,
        &nxrt_loader::OnnxLoadLimits::default(),
    )
    .unwrap();
    let mut offload = crate::executor::session_build::build(
        offload_graph,
        offload_weights,
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    for (&value, weight) in offload.graph.initializers() {
        let WeightRef::External { .. } = weight else {
            continue;
        };
        let source = offload.weights.bytes(weight).unwrap();
        assert!(!(source.as_ptr() as usize).is_multiple_of(TensorLayout::contiguous().alignment));
        let buffer = &offload.buffers[&value];
        assert!(buffer.is_borrowed());
        assert_eq!(buffer.as_ptr() as *const u8, source.as_ptr());
    }
    let offload_output = offload.run(&[("X", &input), ("router", &router)]).unwrap();
    let after = nxrt_ep_cpu::weight_offload_stats();

    assert_eq!(
        offload_output[0].to_vec_f32(),
        legacy_output[0].to_vec_f32()
    );
    assert!(
        after.layer_executions
            >= before
                .layer_executions
                .checked_add(1)
                .expect("layer execution counter overflow")
    );
    assert!(after.bytes_read_from_mmap > before.bytes_read_from_mmap);
}

/// (d) Soundness guard: even when an initializer's mmap bytes are aligned
/// (so the zero-copy path would otherwise fire), the executor must NOT
/// borrow them if the value also has a producer — i.e. a malformed graph
/// reused the initializer's `ValueId` as a node output. Borrowing yields a
/// read-only buffer; a kernel writing that output would write through the
/// mmap (SIGSEGV / aliasing UB). The build must fall back to an owned,
/// writable copy instead.
#[test]
fn producer_backed_initializer_is_not_borrowed() {
    let align = TensorLayout::contiguous().alignment;
    let path = weightstream_tmp_dir().join("producer_backed_init.bin");
    let w_data = [1.0f32, 2.0, 3.0, 4.0];
    std::fs::write(&path, f32_le(&w_data)).unwrap();

    let mut store = WeightStore::new();
    store.map_external(&path).unwrap();

    let mut g = Graph::new();
    g.set_opset_import(String::new(), 17);
    let x = g.create_named_value("X", DataType::Float32, static_shape([4]));
    g.add_input(x);
    let w = g.create_named_value("W", DataType::Float32, static_shape([4]));
    g.set_initializer(
        w,
        WeightRef::External {
            path: path.clone(),
            offset: 0, // aligned: without the producer guard this would borrow
            length: 16,
            dtype: DataType::Float32,
            dims: vec![4],
        },
    );
    // Reuse the initializer's ValueId as a node output -> gives `w` a
    // producer, exactly the malformed shape the loader also rejects.
    g.insert_node(Node::new(NodeId(0), "Identity", vec![Some(x)], vec![w]));
    let y = g.create_value(DataType::Float32, static_shape([4]));
    g.insert_node(Node::new(NodeId(1), "Add", vec![Some(x), Some(w)], vec![y]));
    g.add_output(y);

    assert!(
        g.value(w).producer().is_some(),
        "test setup: initializer value must have a producer",
    );

    let ep = auto_detect_cpu_ep().unwrap();
    let exec = crate::executor::session_build::build(g, Arc::new(store), ep, None, None, &Default::default()).unwrap();

    let weight = &exec.graph.initializers()[&w];
    let src = exec.weights().bytes(weight).unwrap();
    assert!(
        (src.as_ptr() as usize).is_multiple_of(align),
        "mmap window must be aligned so only the producer guard prevents borrowing",
    );
    let buf = &exec.buffers[&w];
    assert!(
        !buf.is_borrowed(),
        "producer-backed initializer must fall back to an owned writable copy",
    );
    assert_ne!(
        buf.as_ptr() as *const u8,
        src.as_ptr(),
        "producer-backed initializer must not alias read-only mmap bytes",
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn scoped_shape_operands_follow_live_external_loans() {
    use nxrt_ir::static_shape;

    for (dtype, through_view) in [
        (DataType::Int64, false),
        (DataType::Float32, false),
        (DataType::Int64, true),
        (DataType::Float32, true),
    ] {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 13);
        let offset = graph.create_named_value("offset", dtype, static_shape([]));
        let width_input = graph.create_named_value("width", dtype, static_shape([]));
        let delta = graph.create_named_value("delta", dtype, static_shape([]));
        for value in [offset, width_input, delta] {
            graph.add_input(value);
        }
        let range_offset = if through_view {
            let view = graph.create_named_value("offset_view", dtype, static_shape([]));
            graph.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(offset)],
                vec![view],
            ));
            view
        } else {
            offset
        };
        let end = graph.create_named_value("end", dtype, static_shape([]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(offset), Some(width_input)],
            vec![end],
        ));
        let length = graph.intern_symbol("range_length");
        let output = graph.create_named_value("positions", dtype, vec![length.into()]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Range",
            vec![Some(range_offset), Some(end), Some(delta)],
            vec![output],
        ));
        graph.add_output(output);
        let mut exec = crate::executor::session_build::build(
            graph,
            Arc::new(WeightStore::new()),
            auto_detect_cpu_ep().unwrap(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let encode = |values: &[i64]| -> Vec<u8> {
            match dtype {
                DataType::Int64 => values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                DataType::Float32 => values
                    .iter()
                    .flat_map(|&value| (value as f32).to_le_bytes())
                    .collect(),
                _ => unreachable!(),
            }
        };
        let mut retained = Vec::new();
        for (start, width, step, expected) in [
            (2, 4, 1, vec![2, 3, 4, 5]),
            (-3, 3, 1, vec![-3, -2, -1]),
            (9, 0, 1, vec![]),
            (8, -6, -2, vec![8, 6, 4]),
        ] {
            let tensors = [start, width, step]
                .map(|value| Tensor::from_raw(dtype, vec![], &encode(&[value])).unwrap());
            let inputs = ["offset", "width", "delta"]
                .into_iter()
                .zip(&tensors)
                .map(|(name, tensor)| {
                    (
                        name,
                        crate::HostTensorRef::new(dtype, &[], tensor.as_bytes()).unwrap(),
                    )
                })
                .collect::<Vec<_>>();
            let outputs = exec.run_scoped_host_inputs(&inputs).unwrap();
            assert_eq!(outputs[0].shape, [expected.len()]);
            assert_eq!(outputs[0].as_bytes(), encode(&expected));
            for value in [offset, width_input, delta] {
                assert!(
                    !exec.buffers.contains_key(&value),
                    "the regression must exercise external loans, not owned input staging"
                );
            }
            assert!(
                exec.scratch_external_bindings
                    .inputs
                    .values()
                    .all(|binding| binding.ptr == 0)
            );
            retained.push((outputs, encode(&expected)));
        }
        for (outputs, expected) in retained {
            assert_eq!(outputs[0].as_bytes(), expected);
        }
    }
}

/// Stage-0 capture prerequisite: a data-dependent decode shape that
/// `resolve_soft` omits (here `Range`'s runtime-length output feeding a
/// capture-safe `Cast`) forms an *unresolved-shape* eager seam. After one
/// eager warmup, [`Executor::seed_warm_decode_capture_shapes`] seeds that
/// value's exact just-in-time shape for the identical decode binding
/// signature, and the node no longer reports an unresolved-shape seam — the
/// executor now *admits* the already-capture-safe node instead of rejecting
/// it before consulting its kernel. Non-tautological: it asserts the
/// before/after seam transition and the concrete seeded extent.
#[test]
fn warm_decode_seeding_admits_previously_unresolved_capture_safe_node() {
    use nxrt_ir::{Attribute, static_shape};

    let mut graph = Graph::new();
    graph.set_opset_import(String::new(), 13);
    // Range(start, limit, delta) with all three supplied at run time, so
    // static shape inference cannot pin the output length: it stays symbolic
    // (data-dependent) and `resolve_soft` omits it.
    let start = graph.create_named_value("start", DataType::Int64, static_shape([]));
    let limit = graph.create_named_value("limit", DataType::Int64, static_shape([]));
    let delta = graph.create_named_value("delta", DataType::Int64, static_shape([]));
    graph.add_input(start);
    graph.add_input(limit);
    graph.add_input(delta);
    let len_sym = graph.intern_symbol("range_len");
    let r = graph.create_named_value("r", DataType::Int64, vec![len_sym.into()]);
    graph.insert_node(Node::new(
        NodeId(0),
        "Range",
        vec![Some(start), Some(limit), Some(delta)],
        vec![r],
    ));
    let y = graph.create_named_value("y", DataType::Float32, vec![len_sym.into()]);
    let mut cast = Node::new(NodeId(0), "Cast", vec![Some(r)], vec![y]);
    cast.attributes
        .insert("to".into(), Attribute::Int(DataType::Float32 as i64));
    graph.insert_node(cast);
    graph.add_output(y);

    let mut exec = crate::executor::session_build::build(
        graph,
        Arc::new(WeightStore::new()),
        auto_detect_cpu_ep().unwrap(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    // Warm-decode capture-shape seeding is a device-graph-capture concern
    // (capture-capable EPs only), where the decode-plan memo is disabled by
    // construction (`device_type() != Cuda` gate). The memo-eligible CPU
    // eager path deliberately skips recording `capture_warm_shapes` (it never
    // captures). Disable the now-default-ON memo so this executor records the
    // warm shapes exactly as a capture-capable EP would at runtime.
    exec.set_decode_memo_enabled(false);

    // This test isolates warm-decode SEEDING — the unresolved-shape → resolved
    // transition that seeding is responsible for. The central classifier veto
    // (PR #728, exercised by its own tests) is an orthogonal, additional gate:
    // under the default fail-safe classifier the Range output's untraceable
    // data-dependent length is disqualifying, which would mask the
    // unresolved-shape seam this test asserts. Clear the disqualifying set so the
    // seeding transition is the sole observable, matching the Denylist view in
    // which a non-growing, replay-guarded extent is capture-safe.
    exec.capture_growing_symbols.clear();

    let zero = Tensor::from_raw(DataType::Int64, vec![], &0i64.to_le_bytes()).unwrap();
    let four = Tensor::from_raw(DataType::Int64, vec![], &4i64.to_le_bytes()).unwrap();
    let one = Tensor::from_raw(DataType::Int64, vec![], &1i64.to_le_bytes()).unwrap();
    let inputs = [("start", &zero), ("limit", &four), ("delta", &one)];

    let cast_pi = exec
        .plan
        .iter()
        .position(|p| exec.graph.node(p.node_id).op_type == "Cast")
        .expect("plan contains the Cast node");

    // --- Before any warmup: the Cast is an unresolved-shape eager seam. ---
    let bindings = exec
        .bind_symbols(&inputs, &ExternalBindings::default())
        .unwrap();
    let pre = exec.resolve_soft(&bindings);
    assert!(
        !pre.contains_key(&r) && !pre.contains_key(&y),
        "Range's runtime-length output (and its Cast) must be data-dependent (unresolved)"
    );
    let pre_seam = exec
        .node_capture_reason(cast_pi, &pre)
        .and_then(|decline| decline.seam_reason);
    assert!(
        matches!(
            pre_seam,
            Some(SeamReason::UnresolvedInputShape) | Some(SeamReason::UnresolvedOutputShape)
        ),
        "without seeding the Cast must be an unresolved-shape seam; got {pre_seam:?}"
    );

    // --- One eager warmup records the exact just-in-time shapes. ----------
    let out = exec.run(&inputs).unwrap();
    assert_eq!(out[0].to_vec_f32(), vec![0.0, 1.0, 2.0, 3.0]);

    // --- After warmup: the identical signature seeds the warm shapes. -----
    let bindings2 = exec
        .bind_symbols(&inputs, &ExternalBindings::default())
        .unwrap();
    let mut post = exec.resolve_soft(&bindings2);
    assert!(
        !post.contains_key(&r),
        "resolve_soft alone still omits the data-dependent value"
    );
    exec.seed_warm_decode_capture_shapes(&mut post, &ExternalBindings::default());
    assert_eq!(
        post.get(&r),
        Some(&vec![4usize]),
        "warm seeding must restore Range's exact eager-resolved output shape"
    );
    assert_eq!(post.get(&y), Some(&vec![4usize]));

    // The unresolved-shape seam is gone: the executor admits the node to the
    // shape gate (any remaining decline is a kernel-capability decision, not
    // a missing-shape rejection).
    let post_seam = exec
        .node_capture_reason(cast_pi, &post)
        .and_then(|decline| decline.seam_reason);
    assert!(
        !matches!(
            post_seam,
            Some(SeamReason::UnresolvedInputShape) | Some(SeamReason::UnresolvedOutputShape)
        ),
        "warm-seeded decode shapes must clear the unresolved-shape seam; got {post_seam:?}"
    );

    // A changed decode signature must NOT seed (pointer/capacity instability):
    // a phantom persistent input binding makes the current signature differ
    // from the warmup's, so the warm shapes are withheld and the value stays
    // unresolved rather than risk baking a stale shape into a captured graph.
    let mut mismatched = exec.resolve_soft(&bindings2);
    let mut other = ExternalBindings::default();
    other.inputs.insert(
        start,
        ExternalValue {
            backing_source: None,
            dtype: DataType::Int64,
            shape: vec![],
            accepts_subshape: false,
            strides: None,
            fixed_stride_shape: None,
            ptr: 0x1000,
            len: 8,
            alignment: 8,
            device: nxrt_ir::DeviceId::cpu(),
        },
    );
    exec.seed_warm_decode_capture_shapes(&mut mismatched, &other);
    assert!(
        !mismatched.contains_key(&r),
        "a changed persistent-binding signature must withhold the warm seed"
    );
}

