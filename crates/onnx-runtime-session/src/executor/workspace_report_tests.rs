use super::*;
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{
    HolderId, HostWorkspacePool, LeaseLedger, LedgerGovernor, ProcessMemoryManager,
};

fn mixed_report_fixture() -> (
    Executor,
    Arc<OutputWorkspaceProbeEp>,
    Arc<WorkspaceCountingAuthority>,
    HostWorkspacePool,
    ProcessMemoryManager,
) {
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 256, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: true,
        failure: Default::default(),
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    for (id, count) in [(0, 3), (1, 8)] {
        let output = graph.create_named_value(
            format!("output_{id}"),
            DataType::Float32,
            static_shape([count]),
        );
        let mut node = Node::new(NodeId(id), "OutputWorkspaceProbe", vec![], vec![output]);
        if id == 0 {
            node.attributes
                .insert("workspace_known".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        graph.add_output(output);
    }
    let executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    (executor, ep, books, pool, manager)
}

#[test]
fn deferred_report_reserves_known_peak_without_publishing_complete_memo() {
    let (mut executor, _ep, books, pool, manager) = mixed_report_fixture();
    let report = executor.prepare_with_device_bindings(&[], &mut []).unwrap();
    assert_eq!(report.known().step().capacity.minimum(), 24);
    assert_eq!(report.known().persistent().capacity.minimum(), 0);
    assert!(
        matches!(&report, WorkspacePreparationReport::Deferred { pending, .. } if pending.len() == 1 && pending[0].contains("node #1"))
    );
    assert!(
        report
            .require_complete()
            .unwrap_err()
            .to_string()
            .contains("live tensor bindings")
    );
    assert_deferred_collection(&executor);
    assert_eq!(books.used(Tier::Host), 24);
    assert_eq!(manager.snapshot().unwrap().allocations.len(), 1);
    let callbacks = books.callbacks();
    executor.slot_capture[1].device_graph_token = Some(DeviceGraphToken::new(
        executor.graph_owner,
        DeviceGraphSlot::Verify,
        1,
    ));
    let repeated = executor.prepare_with_device_bindings(&[], &mut []).unwrap();
    assert!(matches!(
        repeated,
        WorkspacePreparationReport::Deferred { .. }
    ));
    assert_eq!(
        books.callbacks(),
        callbacks,
        "fitting known bounds must not negotiate quota"
    );
    assert!(
        executor.slot_capture[1].device_graph_token.is_some(),
        "a metadata deferral must not destroy an existing capture"
    );
    executor.slot_capture[1].device_graph_token = None;
    let outputs = executor.run(&[]).unwrap();
    assert_eq!(outputs[0].as_bytes(), &[0x5a; 12]);
    assert_eq!(outputs[1].as_bytes(), &[0x5a; 32]);
    assert_deferred_collection(&executor);
    drop(outputs);
    drop(executor);
    pool.trim_idle(256).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn recording_never_grows_an_unprepared_workspace_but_accepts_a_fitting_owner() {
    let (mut executor, ep, books, _manager) = completed_workspace_fixture(true);
    let input = completed_workspace_input(2);
    let external = ExternalBindings::default();
    let symbols = executor
        .bind_symbols(&[("input", &input)], &external)
        .unwrap();
    let mut resolved = executor.resolve_all(&symbols).unwrap();
    executor.ensure_provider_artifacts_ready(&resolved).unwrap();
    executor
        .prepare_run_storage(&external, &resolved, None)
        .unwrap();
    let value = executor.input_index["input"];
    ep.cpu
        .copy_from_host(input.as_bytes(), executor.buffers.get_mut(&value).unwrap())
        .unwrap();
    let callbacks = books.callbacks();
    let syncs = ep.sync_calls.load(Ordering::Relaxed);
    let error = executor
        .exec_plan_node(
            0,
            &mut resolved,
            &HashMap::new(),
            &external,
            OpCaptureTrace::Captured,
        )
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("while recording") && error.contains("warm"),
        "{error}"
    );
    assert_eq!(books.callbacks(), callbacks);
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 0);
    assert_eq!(ep.sync_calls.load(Ordering::Relaxed), syncs);
    executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let callbacks = books.callbacks();
    executor
        .exec_plan_node(
            0,
            &mut resolved,
            &HashMap::new(),
            &external,
            OpCaptureTrace::Captured,
        )
        .unwrap();
    assert_eq!(books.callbacks(), callbacks);
    assert_eq!(ep.workspace_allocations.load(Ordering::Relaxed), 1);
    drop(executor);
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn nested_unknown_rank_defers_instead_of_becoming_a_scalar_specialization() {
    for unknown_rank in [true, false] {
        let ep = Arc::new(OutputWorkspaceProbeEp {
            deferred: false,
            failure: Default::default(),
            cpu: CpuExecutionProvider::initialized_with_resources(Default::default()).unwrap(),
            plans: Default::default(),
        });
        let mut branch = Graph::new();
        let data = branch.create_named_value("data", DataType::Float32, static_shape([]));
        if unknown_rank {
            branch.mark_value_shape_unknown(data);
        }
        let output = branch.create_named_value("result", DataType::Float32, static_shape([3]));
        branch.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![Some(data)],
            vec![output],
        ));
        branch.add_output(output);
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let condition = graph.create_named_value("condition", DataType::Bool, static_shape([]));
        graph.add_input(condition);
        let data = graph.create_named_value("data", DataType::Float32, static_shape([]));
        if unknown_rank {
            graph.mark_value_shape_unknown(data);
        }
        graph.add_input(data);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![output],
        ));
        graph.add_output(output);
        graph
            .subgraphs
            .insert((NodeId(0), "then_branch".into()), branch.clone());
        graph
            .subgraphs
            .insert((NodeId(0), "else_branch".into()), branch);
        let mut executor = Executor::build(
            graph,
            Arc::new(WeightStore::new()),
            ep.clone(),
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let condition = Tensor::from_raw(DataType::Bool, vec![], &[1]).unwrap();
        let data = Tensor::from_f32(&[], &[1.]).unwrap();
        let report = executor
            .prepare_with_device_bindings(&[("condition", &condition), ("data", &data)], &mut [])
            .unwrap();
        if unknown_rank {
            assert!(
                matches!(&report, WorkspacePreparationReport::Deferred { pending, .. } if pending.iter().any(|node| node.contains("then_branch")) && pending.iter().any(|node| node.contains("else_branch")))
            );
            assert!(report.require_complete().is_err());
            assert!(ep.plans.lock().unwrap().is_empty());
            assert_deferred_collection(&executor);
        } else {
            assert_eq!(
                report.require_complete().unwrap().step().capacity.minimum(),
                24
            );
            assert!(!ep.plans.lock().unwrap().is_empty());
            assert!(executor.workspace_collection_memo.is_some());
        }
    }
}

// Keep the complete-plan memo guards independent of kernels whose exact
// publication capacity now requires live alias/stride facts.
#[test]
fn complete_metadata_memo_reacquires_storage_and_failed_growth_preserves_signature() {
    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
        DeviceKey::HOST,
        0,
        24,
        0,
    )));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(32))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: false,
        failure: Default::default(),
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let rows = graph.create_symbol(None);
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(rows)]);
    let output = graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(rows)]);
    graph.add_input(input);
    graph.add_output(output);
    graph.insert_node(Node::new(
        NodeId(0),
        "OutputWorkspaceProbe",
        vec![Some(input)],
        vec![output],
    ));
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = completed_workspace_input(3);
    for iteration in 0..8 {
        let before = ep.plans.lock().unwrap().len();
        let cache_before = executor.cache.stats();
        let requirement = executor
            .prepare_with_device_bindings(&[("input", &input)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap();
        assert_eq!(requirement.step().capacity.minimum(), 24);
        if iteration > 0 {
            assert_eq!(
                executor.cache.stats(),
                cache_before,
                "a complete memo must skip kernel lookups for the graph"
            );
            assert_eq!(
                ep.plans.lock().unwrap().len(),
                before,
                "a successful metadata plan must skip the graph walk"
            );
        }
        assert_eq!(
            executor.run(&[("input", &input)]).unwrap()[0].as_bytes(),
            &[0x5a; 12]
        );
    }
    pool.trim_idle(24).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    let before = ep.plans.lock().unwrap().len();
    let cache_before = executor.cache.stats();
    executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(ep.plans.lock().unwrap().len(), before);
    assert_eq!(
        executor.cache.stats(),
        cache_before,
        "re-admission must preserve the complete memo fast path"
    );
    assert_eq!(
        books.used(Tier::Host),
        24,
        "a memo is not an allocation or quota proof: prepare must re-admit reclaimed backing"
    );
    executor.run(&[("input", &input)]).unwrap();
    let small = completed_workspace_input(1);
    assert_eq!(
        executor
            .prepare_with_device_bindings(&[("input", &small)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap()
            .step()
            .capacity
            .minimum(),
        8
    );
    executor.run(&[("input", &small)]).unwrap();
    let oversized = completed_workspace_input(4);
    assert!(
        executor
            .prepare_with_device_bindings(&[("input", &oversized)], &mut [])
            .is_err()
    );
    assert_eq!(
        executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .dependencies
            .binding(rows)
            .unwrap(),
        Some(1),
        "failed reservation must not publish the oversized signature"
    );
    executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    executor.run(&[("input", &input)]).unwrap();
    let wrong_dtype = Tensor::from_raw(DataType::Int32, vec![3], &[0; 12]).unwrap();
    assert!(
        executor
            .prepare_with_device_bindings(&[("input", &wrong_dtype)], &mut [])
            .is_err(),
        "memo hits must still validate input dtype"
    );
    drop(executor);
    pool.trim_idle(24).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn workspace_collector_keeps_deferred_identity_without_admitting_known_backing() {
    let (mut executor, _ep, books, pool, manager) = mixed_report_fixture();
    let external = ExternalBindings::default();
    let context = executor.ep.workspace_preparation_context().read();
    let before = books.callbacks();
    let collected = executor
        .collect_workspace_requirements(
            &HashMap::new(),
            &external,
            context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(collected.step.capacity.minimum(), 24);
    assert_eq!(collected.persistent.capacity.minimum(), 0);
    assert_eq!(collected.pending().count(), 1);
    let onnx_runtime_ep_api::WorkspaceTightFloor::Known(floor) = collected
        .retirement
        .floor_for_root(NodeId(1), WorkspaceLifetime::StepScoped)
    else {
        panic!("expected root floor")
    };
    assert_eq!(
        floor,
        WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(24),
            alignment: collected.step.alignment,
            lifetime: WorkspaceLifetime::StepScoped,
        }
    );
    assert!(matches!(
        collected
            .retirement
            .floor_for_root(NodeId(0), WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Retained(_)
    ));
    let pending = collected.pending().next().unwrap();
    assert_eq!(pending.site.node, NodeId(1));
    assert!(pending.site.scope.is_empty());
    assert!(
        pending
            .describe()
            .contains("node #1 ('::OutputWorkspaceProbe') requires live tensor bindings")
    );
    assert_eq!(
        books.callbacks(),
        before,
        "collecting this metadata-only fixture must not reserve its known workspace"
    );
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    assert!(
        executor.workspace_collection_memo.is_none(),
        "collector-only must not publish"
    );
    let report = executor.prepare_with_device_bindings(&[], &mut []).unwrap();
    assert_eq!(report.known().step().capacity.minimum(), 24);
    assert_eq!(books.used(Tier::Host), 24);
    drop(executor);
    pool.trim_idle(256).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn workspace_collector_distinguishes_equal_node_ids_in_nested_scopes() {
    let (_base, ep, books, pool, manager) = mixed_report_fixture();
    let graph = || {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([8]));
        graph.add_output(output);
        graph.insert_node(Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![],
            vec![output],
        ));
        graph
    };
    let mut root = graph();
    root.subgraphs.insert((NodeId(0), "nested".into()), graph());
    let mut executor = Executor::build(
        root,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let collected = executor
        .collect_workspace_requirements(
            &HashMap::new(),
            &ExternalBindings::default(),
            context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(collected.pending().count(), 2);
    assert!(matches!(
        collected
            .retirement
            .floor_for_root(NodeId(0), WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Retained(_)
    ));
    let root = collected
        .pending()
        .find(|p| p.site.scope.is_empty())
        .unwrap();
    let nested = collected
        .pending()
        .find(|p| !p.site.scope.is_empty())
        .unwrap();
    assert_eq!(root.site.node, nested.site.node);
    assert_ne!(root.site, nested.site);
    assert_eq!(
        nested.site.scope,
        [(NodeId(0), onnx_runtime_ir::GraphAttribute::from("nested"))]
    );
    let reasons = collected
        .pending()
        .map(PendingWorkspaceSite::describe)
        .collect::<Vec<_>>();
    assert!(
        reasons
            .iter()
            .any(|r| r.starts_with("node#0/nested/node #0"))
    );
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    drop(executor);
    drop(_base);
    pool.trim_idle(256).unwrap();
}

#[test]
fn failed_reservation_keeps_previous_partial_collection_and_retry_still_admits_backing() {
    let books = Arc::new(WorkspaceCountingAuthority(Arc::new(WorkspaceAccounting {
        inner: LedgerGovernor::new(LeaseLedger::new_for_device(DeviceKey::HOST, 0, 256, 0)),
        claims: AtomicUsize::new(0),
        returns: AtomicUsize::new(0),
    })));
    let manager = ProcessMemoryManager::new().unwrap();
    let pool = HostWorkspacePool::governed(&manager, books.clone()).unwrap();
    let resources = onnx_runtime_ep_cpu::CpuMemoryResources::new(
        onnx_runtime_ep_cpu::DerivedWeightMemory::governed(books.as_ref(), HolderId::new(31))
            .unwrap(),
        Default::default(),
    )
    .unwrap()
    .with_workspace_pool(pool.clone())
    .unwrap();
    let ep = Arc::new(OutputWorkspaceProbeEp {
        deferred: true,
        failure: Default::default(),
        cpu: CpuExecutionProvider::initialized_with_resources(resources).unwrap(),
        plans: Default::default(),
    });
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let input = graph.create_named_value("input", DataType::Float32, static_shape([2]));
    let y = graph.create_named_value("y", DataType::Float32, static_shape([1]));
    let cache = graph.create_named_value("cache", DataType::Float32, static_shape([1, 1, 2, 4]));
    let deferred = graph.create_named_value("deferred", DataType::Float32, static_shape([3]));
    graph.add_input(input);
    for value in [y, cache, deferred] {
        graph.add_output(value);
    }
    let mut known = Node::new(NodeId(0), "Attention", vec![Some(input)], vec![y, cache]);
    known
        .attributes
        .insert("workspace_known".into(), Attribute::Int(1));
    graph.insert_node(known);
    graph.insert_node(Node::new(
        NodeId(1),
        "OutputWorkspaceProbe",
        vec![],
        vec![deferred],
    ));
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let input = Tensor::from_f32(&[2], &[1., 2.]).unwrap();
    let first = executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap();
    assert_eq!(first.known().step().capacity.minimum(), 72);
    assert!(first.require_complete().is_err());
    assert_deferred_collection(&executor);
    assert_eq!(books.used(Tier::Host), 72);
    let mut oversized = [executor
        .allocate_device_output_binding(
            "cache".into(),
            DataType::Float32,
            vec![1, 1, 16, 4],
            vec![1, 1, 2, 4],
        )
        .unwrap()];
    let error = executor
        .prepare_with_device_bindings(&[("input", &input)], &mut oversized)
        .unwrap_err();
    assert!(!error.to_string().is_empty());
    let previous = executor.workspace_collection_memo.as_ref().unwrap();
    assert_eq!(previous.collected.step.capacity.minimum(), 72);
    assert_eq!(
        previous.collected.pending().next().unwrap().site.node,
        NodeId(1)
    );
    assert_deferred_collection(&executor);
    let retry = executor
        .prepare_with_device_bindings(&[("input", &input)], &mut [])
        .unwrap();
    assert_eq!(retry.known().step().capacity.minimum(), 72);
    assert!(retry.require_complete().is_err());
    assert_eq!(
        books.used(Tier::Host),
        72,
        "a metadata memo hit must still restore its actual owner after the failed replacement"
    );
    drop(oversized);
    drop(executor);
    pool.trim_idle(256).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
}

#[test]
fn retirement_floor_uses_minima_and_never_discharge_unknown_children() {
    let mut plan = WorkspaceRetirementPlan::default();
    plan.record(
        &[],
        NodeId(0),
        Some(WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(64, 512).unwrap(),
            alignment: 32,
            lifetime: WorkspaceLifetime::StepScoped,
        }),
    );
    plan.record(&[], NodeId(1), None);
    plan.record(&[], NodeId(1), None); // Several unresolved inputs are one site.
    let onnx_runtime_ep_api::WorkspaceTightFloor::Known(floor) =
        plan.floor_for_root(NodeId(1), WorkspaceLifetime::StepScoped)
    else {
        panic!("sole live root should discharge its own uncertainty")
    };
    assert_eq!(
        floor.capacity,
        onnx_runtime_ep_api::CapacityRange::exact(64)
    );
    assert_eq!(floor.alignment, 32);
    plan.record(&[(NodeId(1), "body".into())], NodeId(1), None);
    let onnx_runtime_ep_api::WorkspaceTightFloor::Retained(floor) =
        plan.floor_for_root(NodeId(1), WorkspaceLifetime::StepScoped)
    else {
        panic!("unknown child prevents retirement without erasing the known minimum")
    };
    assert_eq!(
        floor.capacity,
        onnx_runtime_ep_api::CapacityRange::exact(64)
    );
    assert_eq!(floor.alignment, 32);
}

#[test]
fn bounded_ready_collection_is_complete_but_cannot_certify_another_roots_floor() {
    let (base, ep, books, pool, manager) = mixed_report_fixture();
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let axis = graph.create_symbol(Some("bounded_axis".into()));
    graph.symbol_constraints.get_mut(&axis).unwrap().max = Some(8);
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(axis)]);
    graph.add_input(input);
    for id in 0..2 {
        let output =
            graph.create_named_value(format!("output_{id}"), DataType::Float32, static_shape([3]));
        let mut node = Node::new(
            NodeId(id),
            "OutputWorkspaceProbe",
            if id == 0 { vec![Some(input)] } else { vec![] },
            vec![output],
        );
        node.attributes
            .insert("workspace_known".into(), Attribute::Int(1));
        graph.insert_node(node);
        graph.add_output(output);
    }
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let collected = executor
        .collect_workspace_requirements(
            &HashMap::new(),
            &ExternalBindings::default(),
            context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert!(matches!(
        collected.report(),
        WorkspacePreparationReport::Complete(_)
    ));
    assert_eq!(collected.step.capacity.minimum(), 24);
    assert!(matches!(
        collected
            .retirement
            .floor_for_root(NodeId(1), WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Retained(_)
    ));
    assert!(matches!(
        collected
            .retirement
            .floor_for_root(NodeId(0), WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Known(_)
    ));
    assert_eq!(books.used(Tier::Host), 0);
    assert!(manager.snapshot().unwrap().allocations.is_empty());
    drop(executor);
    drop(base);
    pool.trim_idle(256).unwrap();
}

#[test]
fn collection_memo_ignores_symbols_that_no_workspace_resolver_read() {
    let (mut executor, ep, _books, pool, manager) = mixed_report_fixture();
    assert!(matches!(
        executor.prepare_with_device_bindings(&[], &mut []).unwrap(),
        WorkspacePreparationReport::Deferred { .. }
    ));
    let context = executor.ep.workspace_preparation_context().read();
    let before = ep.plans.lock().unwrap().len();
    assert!(
        executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .dependencies
            .is_empty()
    );
    for extent in [1, 2, 64, 1024] {
        let symbols = HashMap::from([(SymbolId(u32::MAX), extent)]);
        assert!(executor.workspace_collection_matches(
            &symbols,
            &ExternalBindings::default(),
            context,
            WorkspaceCollectionPolicy::ReservationBounds
        ));
        assert!(
            executor
                .workspace_collection_candidate(
                    &symbols,
                    &ExternalBindings::default(),
                    context,
                    WorkspaceCollectionPolicy::ReservationBounds
                )
                .unwrap()
                .is_none()
        );
    }
    assert_eq!(ep.plans.lock().unwrap().len(), before);
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn collection_memo_invalidates_when_a_missing_root_or_nested_binding_appears() {
    for nested in [false, true] {
        let (base, ep, books, pool, manager) = mixed_report_fixture();
        drop(base);
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let rows = graph.create_symbol(None);
        let mut site = if nested { Graph::new() } else { graph.clone() };
        site.opset_imports.insert(String::new(), 17);
        let input = site.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(rows)]);
        site.add_input(input);
        let output = site.create_named_value("output", DataType::Float32, static_shape([3]));
        site.add_output(output);
        let mut node = Node::new(
            NodeId(0),
            "OutputWorkspaceProbe",
            vec![Some(input)],
            vec![output],
        );
        node.attributes
            .insert("workspace_known".into(), Attribute::Int(1));
        site.insert_node(node);
        if nested {
            let output =
                graph.create_named_value("root_output", DataType::Float32, static_shape([1]));
            graph.add_output(output);
            let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![output]);
            node.attributes
                .insert("workspace_known".into(), Attribute::Int(1));
            graph.insert_node(node);
            graph.subgraphs.insert((NodeId(0), "nested".into()), site);
        } else {
            graph = site;
        }
        let mut executor = Executor::build(
            graph,
            Arc::new(WeightStore::new()),
            ep,
            None,
            None,
            &Default::default(),
        )
        .unwrap();
        let external = ExternalBindings::default();
        let context = executor.ep.workspace_preparation_context().read();
        let collected = executor
            .collect_workspace_requirements(
                &HashMap::new(),
                &external,
                context,
                WorkspaceCollectionPolicy::ReservationBounds,
            )
            .unwrap();
        assert_eq!(collected.dependencies.binding(rows).unwrap(), None);
        assert_eq!(collected.pending().count(), 1);
        assert_eq!(
            !collected.pending().next().unwrap().site.scope.is_empty(),
            nested
        );
        executor.publish_workspace_collection(&external, context, collected);
        assert!(executor.workspace_collection_matches(
            &HashMap::new(),
            &external,
            context,
            WorkspaceCollectionPolicy::ReservationBounds
        ));
        let symbols = HashMap::from([(rows, 3)]);
        executor.update_workspace_refresh_frontier(&symbols, &external, context);
        let dirty = executor.workspace_refresh.dirty_sites(
            &executor
                .workspace_collection_memo
                .as_ref()
                .unwrap()
                .collected
                .dependencies,
        );
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].node, NodeId(0));
        assert_eq!(
            !dirty[0].scope.is_empty(),
            nested,
            "same node IDs in parent/child remain distinct index entries"
        );
        assert!(!executor.workspace_collection_matches(
            &symbols,
            &external,
            context,
            WorkspaceCollectionPolicy::ReservationBounds
        ));
        let candidate = executor
            .workspace_collection_candidate(
                &symbols,
                &external,
                context,
                WorkspaceCollectionPolicy::ReservationBounds,
            )
            .unwrap()
            .unwrap();
        executor
            .publish_workspace_candidate(&external, context, candidate)
            .unwrap();
        let collected = &executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected;
        assert_eq!(collected.dependencies.binding(rows).unwrap(), Some(3));
        assert!(collected.pending().next().is_none());
        assert_eq!(collected.step.capacity.minimum(), 24);
        assert_eq!(
            books.used(Tier::Host),
            0,
            "metadata refresh does not admit physical backing"
        );
        drop(executor);
        pool.trim_idle(u64::MAX).unwrap();
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
}

#[test]
fn temporary_nested_kernel_estimate_does_not_certify_retirement_for_the_root() {
    let (base, ep, books, pool, manager) = mixed_report_fixture();
    drop(base);
    let graph = |known: bool| {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([8]));
        graph.add_output(output);
        let mut node = Node::new(NodeId(0), "OutputWorkspaceProbe", vec![], vec![output]);
        if known {
            node.attributes
                .insert("workspace_known".into(), Attribute::Int(1));
        }
        graph.insert_node(node);
        graph
    };
    let mut root = graph(false);
    root.subgraphs
        .insert((NodeId(0), "nested".into()), graph(true));
    let mut executor = Executor::build(
        root,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let collected = executor
        .collect_workspace_requirements(
            &HashMap::new(),
            &ExternalBindings::default(),
            context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert_eq!(collected.step.capacity.minimum(), 64);
    assert_eq!(
        collected.pending().count(),
        1,
        "the root remains deferred; the nested estimate is usable for reservation"
    );
    for current in [None, Some(NodeId(0))] {
        let onnx_runtime_ep_api::WorkspaceTightFloor::Retained(bound) = collected
            .retirement
            .floor(current, WorkspaceLifetime::StepScoped)
        else {
            panic!("a temporary nested kernel must not authorize retiring the shared owner")
        };
        assert_eq!(
            bound.capacity.minimum(),
            64,
            "withholding retirement must retain the nested Fit estimate"
        );
    }
    assert_eq!(books.used(Tier::Host), 0);
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn unrelated_dynamic_kernel_eviction_preserves_the_workspace_collection_memo() {
    let (base, ep, books, pool, manager) = mixed_report_fixture();
    drop(base);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let rows = graph.create_symbol(None);
    let input = graph.create_named_value("kv", DataType::Float32, vec![Dim::Symbolic(rows)]);
    let output =
        graph.create_named_value("kv_output", DataType::Float32, vec![Dim::Symbolic(rows)]);
    let scratch_output =
        graph.create_named_value("scratch_output", DataType::Float32, static_shape([3]));
    graph.add_input(input);
    graph.add_output(output);
    graph.add_output(scratch_output);
    let mut probe = Node::new(
        NodeId(0),
        "OutputWorkspaceProbe",
        vec![],
        vec![scratch_output],
    );
    probe
        .attributes
        .insert("workspace_known".into(), Attribute::Int(1));
    graph.insert_node(probe);
    graph.insert_node(Node::new(
        NodeId(1),
        "Identity",
        vec![Some(input)],
        vec![output],
    ));
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        executor
            .plan
            .iter()
            .filter(
                |node| node.workspace_planning == onnx_runtime_ep_api::WorkspacePlanning::Metadata
            )
            .count(),
        1
    );
    let initial = completed_workspace_input(1);
    executor
        .prepare_with_device_bindings(&[("kv", &initial)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let plans = ep.plans.lock().unwrap().len();
    for count in 1..=10 {
        let input = completed_workspace_input(count);
        let outputs = executor.run(&[("kv", &input)]).unwrap();
        assert_eq!(outputs[0].as_bytes(), input.as_bytes());
        drop(outputs);
        let symbols = executor
            .bind_symbols(&[("kv", &input)], &ExternalBindings::default())
            .unwrap();
        assert!(executor.workspace_collection_matches(
            &symbols,
            &ExternalBindings::default(),
            context,
            WorkspaceCollectionPolicy::ReservationBounds
        ));
        let before = books.callbacks();
        executor
            .prepare_with_device_bindings(&[("kv", &input)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap();
        assert_eq!(
            books.callbacks(),
            before,
            "memo validation and fitting reservation do not negotiate quota"
        );
        assert_eq!(
            ep.plans.lock().unwrap().len(),
            plans,
            "unrelated changing shapes must not query workspace metadata again"
        );
    }
    assert!(
        executor.cache.stats().evictions > 0,
        "the fixture must exercise real variant eviction"
    );
    let key = executor
        .kernel_bindings
        .iter()
        .flatten()
        .find(|key| key.node == 0)
        .unwrap()
        .clone();
    drop(executor.cache.entries.remove(&key).unwrap());
    assert!(
        executor.workspace_refresh.is_current(),
        "the last Run validated the original memo"
    );
    assert!(
        executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .current_retirement()
            .is_none(),
        "a within-Run invalidation must also revoke retirement at its use site"
    );
    assert!(matches!(
        executor
            .workspace_floors_for_children()
            .unwrap()
            .for_lifetime(WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Unresolved
    ));
    let symbols = executor
        .bind_symbols(&[("kv", &initial)], &ExternalBindings::default())
        .unwrap();
    assert!(!executor.workspace_collection_matches(
        &symbols,
        &ExternalBindings::default(),
        context,
        WorkspaceCollectionPolicy::ReservationBounds
    ));
    executor
        .prepare_with_device_bindings(&[("kv", &initial)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(
        ep.plans.lock().unwrap().len(),
        plans + 1,
        "the relevant same-key recompile must be queried anew"
    );
    assert_eq!(executor.pin_fixed_capacity_kv_capture_symbols(), 0);
    assert!(
        executor.workspace_collection_memo.is_some(),
        "a no-op pin request does not invalidate unchanged facts"
    );
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn actual_capacity_pinning_revokes_the_previous_workspace_collection() {
    let (base, ep, _books, pool, manager) = mixed_report_fixture();
    drop(base);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 24);
    let seq = graph.create_symbol(None);
    let q = graph.create_named_value("q", DataType::Float32, static_shape([1]));
    let mask = graph.create_named_value("mask", DataType::Float32, static_shape([1]));
    let past = graph.create_named_value(
        "past",
        DataType::Float32,
        vec![
            Dim::Static(1),
            Dim::Static(1),
            Dim::Symbolic(seq),
            Dim::Static(8),
        ],
    );
    let out = graph.create_named_value("out", DataType::Float32, static_shape([1]));
    for input in [q, mask, past] {
        graph.add_input(input);
    }
    graph.add_output(out);
    let mut node = Node::new(
        NodeId(0),
        "Attention",
        vec![
            Some(q),
            Some(q),
            Some(q),
            Some(mask),
            Some(past),
            Some(past),
        ],
        vec![out],
    );
    node.attributes
        .insert("workspace_known".into(), Attribute::Int(1));
    graph.insert_node(node);
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let external = ExternalBindings::default();
    let context = executor.ep.workspace_preparation_context().read();
    let symbols = HashMap::from([(seq, 16)]);
    let collected = executor
        .collect_workspace_requirements(
            &symbols,
            &external,
            context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap();
    assert!(collected.pending().next().is_none());
    executor.publish_workspace_collection(&external, context, collected);
    assert!(executor.workspace_collection_matches(
        &symbols,
        &external,
        context,
        WorkspaceCollectionPolicy::ReservationBounds
    ));
    let facts = executor.kernel_shape_facts.clone();
    assert!(executor.pin_fixed_capacity_kv_capture_symbols() > 0);
    assert_ne!(executor.kernel_shape_facts, facts);
    assert!(executor.workspace_collection_memo.is_none());
    assert!(!executor.workspace_collection_matches(
        &symbols,
        &external,
        context,
        WorkspaceCollectionPolicy::ReservationBounds
    ));
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn retirement_and_child_inheritance_recheck_the_provider_context_at_use() {
    let (mut executor, _ep, books, pool, manager) = mixed_report_fixture();
    assert!(matches!(
        executor.prepare_with_device_bindings(&[], &mut []).unwrap(),
        WorkspacePreparationReport::Deferred { .. }
    ));
    let context = executor.ep.workspace_preparation_context().read();
    let changed = if context == onnx_runtime_ep_api::WorkspaceContextKey::new(1) {
        onnx_runtime_ep_api::WorkspaceContextKey::new(2)
    } else {
        onnx_runtime_ep_api::WorkspaceContextKey::new(1)
    };
    let callbacks = books.callbacks();
    let memo = Arc::get_mut(executor.workspace_collection_memo.as_mut().unwrap()).unwrap();
    assert!(memo.collected.validity.is_current());
    assert!(memo.current_retirement(context).is_some());
    assert!(
        memo.current_retirement(changed).is_none(),
        "a live instance does not certify another ambient context"
    );
    memo.context = changed;
    executor.workspace_refresh = WorkspaceRefreshFrontier::matched_for_test();
    assert!(matches!(
        executor
            .workspace_floors_for_children()
            .unwrap()
            .for_lifetime(WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Unresolved
    ));
    Arc::get_mut(executor.workspace_collection_memo.as_mut().unwrap())
        .unwrap()
        .context = context;
    assert!(
        matches!(executor.workspace_floors_for_children().unwrap().for_lifetime(WorkspaceLifetime::StepScoped), onnx_runtime_ep_api::WorkspaceTightFloor::Retained(bound) if bound.capacity.minimum() == 24)
    );
    assert_eq!(
        books.callbacks(),
        callbacks,
        "proof validation never negotiates quota"
    );
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn run_refresh_frontier_selects_only_consumers_of_changed_symbols() {
    let (base, ep, books, pool, manager) = mixed_report_fixture();
    drop(base);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let a = graph.create_symbol(None);
    let b = graph.create_symbol(None);
    let first = graph.create_named_value("a", DataType::Float32, vec![Dim::Symbolic(a)]);
    let second = graph.create_named_value("b", DataType::Float32, vec![Dim::Symbolic(b)]);
    graph.add_input(first);
    graph.add_input(second);
    for (id, inputs) in [
        (0, vec![Some(first)]),
        (1, vec![Some(second)]),
        (2, vec![Some(first), Some(second)]),
    ] {
        let output =
            graph.create_named_value(format!("out_{id}"), DataType::Float32, static_shape([1]));
        graph.add_output(output);
        let mut node = Node::new(NodeId(id), "OutputWorkspaceProbe", inputs, vec![output]);
        node.attributes
            .insert("workspace_known".into(), Attribute::Int(1));
        graph.insert_node(node);
    }
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let first = completed_workspace_input(1);
    let second = completed_workspace_input(2);
    executor
        .prepare_with_device_bindings(&[("a", &first), ("b", &second)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    for (first_count, second_count, expected) in [
        (1, 2, vec![]),
        (3, 2, vec![0, 2]),
        (3, 4, vec![0, 1, 2]),
        (1, 4, vec![1, 2]),
        (1, 2, vec![]),
    ] {
        let first = completed_workspace_input(first_count);
        let second = completed_workspace_input(second_count);
        let outputs = executor.run(&[("a", &first), ("b", &second)]).unwrap();
        assert!(outputs.iter().all(|output| output.as_bytes() == [0x5a; 4]));
        drop(outputs);
        let dependencies = &executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .dependencies;
        let mut nodes = executor
            .workspace_refresh
            .dirty_sites(dependencies)
            .iter()
            .map(|site| site.node.0)
            .collect::<Vec<_>>();
        nodes.sort_unstable();
        assert_eq!(
            nodes, expected,
            "shared consumers are deduplicated and unchanged sites are excluded"
        );
        assert_eq!(executor.workspace_refresh.is_current(), nodes.is_empty());
        let callbacks = books.callbacks();
        let bindings = executor
            .bind_symbols(
                &[("a", &first), ("b", &second)],
                &ExternalBindings::default(),
            )
            .unwrap();
        executor.update_workspace_refresh_frontier(
            &bindings,
            &ExternalBindings::default(),
            executor.ep.workspace_preparation_context().read(),
        );
        assert_eq!(
            books.callbacks(),
            callbacks,
            "dependency classification never negotiates quota"
        );
    }
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn dirty_preparation_patches_only_changed_nodes_and_preserves_transaction_failure_boundaries() {
    let (base, ep, books, pool, manager) = mixed_report_fixture();
    drop(base);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let rows = graph.create_symbol(None);
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(rows)]);
    graph.add_input(input);
    for id in 0..65 {
        let shape = if id == 0 {
            vec![Dim::Symbolic(rows)]
        } else {
            static_shape([1])
        };
        let out = graph.create_named_value(format!("out_{id}"), DataType::Float32, shape);
        graph.add_output(out);
        let inputs = if id == 0 { vec![Some(input)] } else { vec![] };
        let mut node = Node::new(NodeId(id), "OutputWorkspaceProbe", inputs, vec![out]);
        node.attributes
            .insert("workspace_known".into(), Attribute::Int(1));
        graph.insert_node(node);
    }
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep.clone(),
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let first = completed_workspace_input(1);
    executor
        .prepare_with_device_bindings(&[("input", &first)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let pointer = Arc::as_ptr(executor.workspace_collection_memo.as_ref().unwrap());
    let static_keys = executor
        .kernel_bindings
        .iter()
        .flatten()
        .filter(|key| key.node != 0)
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(static_keys.len(), 64);
    for key in &static_keys {
        assert_eq!(
            executor.cache.entries[key].workspace_subscription_count_for_test(),
            1
        );
    }
    // A staged Ready result cannot discard the instance witness at commit.
    let second = completed_workspace_input(2);
    let external = ExternalBindings::default();
    let symbols = executor
        .bind_symbols(&[("input", &second)], &external)
        .unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let Some(WorkspaceCollectionCandidate::Patch(mut patch)) = executor
        .workspace_collection_candidate(
            &symbols,
            &external,
            context,
            WorkspaceCollectionPolicy::ReservationBounds,
        )
        .unwrap()
    else {
        panic!("one changed root must stage a patch");
    };
    assert!(patch.updates[0].key.take().is_some());
    let error = executor
        .publish_workspace_candidate(
            &external,
            context,
            WorkspaceCollectionCandidate::Patch(patch),
        )
        .unwrap_err();
    assert!(error.to_string().contains("membership"));
    let old = executor.workspace_collection_memo.as_ref().unwrap();
    assert_eq!(Arc::as_ptr(old), pointer);
    assert_eq!(old.collected.step.capacity.minimum(), 8);
    assert!(old.collected.validity.is_current());
    for count in (2..=10).chain([3, 1]) {
        let input = completed_workspace_input(count);
        let stats = executor.cache.stats();
        let queries = ep.plans.lock().unwrap().len();
        let visits = workspace_summary_visits_for_test();
        let previous_peak = executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .step
            .capacity
            .minimum();
        let known = executor
            .prepare_with_device_bindings(&[("input", &input)], &mut [])
            .unwrap()
            .require_complete()
            .unwrap();
        assert_eq!(known.step().capacity.minimum(), (count * 8) as u64);
        if (count * 8) as u64 >= previous_peak {
            assert_eq!(
                workspace_summary_visits_for_test(),
                visits,
                "growing or equivalent contributions must not fold the whole collection"
            );
        } else {
            assert_eq!(
                workspace_summary_visits_for_test() - visits,
                65,
                "a potentially removed maximum recomputes the exact summary"
            );
        }
        assert_eq!(
            executor.cache.stats().prebind_hits - stats.prebind_hits,
            1,
            "unchanged nodes must not even perform metadata cache lookups"
        );
        assert!(ep.plans.lock().unwrap().len() <= queries + 1);
        assert_eq!(
            Arc::as_ptr(executor.workspace_collection_memo.as_ref().unwrap()),
            pointer,
            "patches update the stable collection rather than replacing its snapshot tree"
        );
        let memo = executor.workspace_collection_memo.as_ref().unwrap();
        assert_eq!(memo.collected.dependencies.binding(rows), Some(Some(count)));
        assert!(
            memo.collected.validity.is_current(),
            "old variant eviction must not invalidate replacement membership"
        );
        for key in &static_keys {
            assert_eq!(
                executor.cache.entries[key].workspace_subscription_count_for_test(),
                1,
                "unchanged memberships must not be rebound"
            );
        }
    }
    assert!(
        executor.cache.stats().evictions > 0,
        "exercise actual delayed variant retirement"
    );
    let oversized = completed_workspace_input(1000);
    assert!(
        executor
            .prepare_with_device_bindings(&[("input", &oversized)], &mut [])
            .is_err()
    );
    let old = executor.workspace_collection_memo.as_ref().unwrap();
    assert_eq!(old.collected.dependencies.binding(rows), Some(Some(1)));
    assert_eq!(
        old.collected.step.capacity.minimum(),
        8,
        "failed physical admission must preserve the old summary"
    );
    assert_eq!(Arc::as_ptr(old), pointer);
    for key in &static_keys {
        assert_eq!(
            executor.cache.entries[key].workspace_subscription_count_for_test(),
            1
        );
    }
    let snapshot = Arc::clone(executor.workspace_collection_memo.as_ref().unwrap());
    let second = completed_workspace_input(2);
    let error = executor
        .prepare_with_device_bindings(&[("input", &second)], &mut [])
        .unwrap_err();
    assert!(error.to_string().contains("retained snapshot"));
    assert_eq!(snapshot.collected.dependencies.binding(rows), Some(Some(1)));
    assert_eq!(snapshot.collected.step.capacity.minimum(), 8);
    drop(snapshot);
    executor
        .prepare_with_device_bindings(&[("input", &second)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(
        executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .dependencies
            .binding(rows),
        Some(Some(2))
    );
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn dirty_patch_rejects_unchanged_instance_retirement_between_stage_and_commit() {
    let (mut executor, _ep, _books, pool, manager) = mixed_report_fixture();
    assert!(matches!(
        executor.prepare_with_device_bindings(&[], &mut []).unwrap(),
        WorkspacePreparationReport::Deferred { .. }
    ));
    let context = executor.ep.workspace_preparation_context().read();
    let base = Arc::clone(executor.workspace_collection_memo.as_ref().unwrap());
    let empty = WorkspaceCollectionBuilder::default().finish().unwrap();
    let patch =
        WorkspaceCollectionPatch::new(base, vec![], WorkspaceDependencyIndex::default(), empty)
            .unwrap();
    let key = executor
        .kernel_bindings
        .iter()
        .flatten()
        .find(|key| key.node == 0)
        .unwrap()
        .clone();
    drop(executor.cache.entries.remove(&key).unwrap());
    let error = executor
        .publish_workspace_candidate(
            &ExternalBindings::default(),
            context,
            WorkspaceCollectionCandidate::Patch(patch),
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("lost unchanged compiled instance")
    );
    assert!(
        !executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .validity
            .is_current()
    );
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(manager.process_used(Tier::Host), 0);
}

#[test]
fn dirty_patch_uses_recorded_plan_position_across_nodes_without_workspace() {
    let (base, ep, books, pool, manager) = mixed_report_fixture();
    drop(base);
    let mut graph = Graph::new();
    graph.opset_imports.insert(String::new(), 17);
    let rows = graph.create_symbol(None);
    let input = graph.create_named_value("input", DataType::Float32, vec![Dim::Symbolic(rows)]);
    let middle = graph.create_named_value("middle", DataType::Float32, vec![Dim::Symbolic(rows)]);
    let fixed = graph.create_named_value("fixed", DataType::Float32, static_shape([1]));
    let output = graph.create_named_value("output", DataType::Float32, vec![Dim::Symbolic(rows)]);
    graph.add_input(input);
    graph.add_output(fixed);
    graph.add_output(output);
    for (id, inputs, out) in [(0, vec![], fixed), (2, vec![Some(middle)], output)] {
        let mut node = Node::new(NodeId(id), "OutputWorkspaceProbe", inputs, vec![out]);
        node.attributes
            .insert("workspace_known".into(), Attribute::Int(1));
        graph.insert_node(node);
    }
    graph.insert_node(Node::new(
        NodeId(1),
        "Identity",
        vec![Some(input)],
        vec![middle],
    ));
    let mut executor = Executor::build(
        graph,
        Arc::new(WeightStore::new()),
        ep,
        None,
        None,
        &Default::default(),
    )
    .unwrap();
    let first = completed_workspace_input(1);
    executor
        .prepare_with_device_bindings(&[("input", &first)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    let dependencies = &executor
        .workspace_collection_memo
        .as_ref()
        .unwrap()
        .collected
        .dependencies;
    let mut dirty = Vec::new();
    dependencies.changed_sites(&HashMap::from([(rows, 2)]), &mut dirty);
    assert_eq!(dirty.len(), 1);
    let position = dependencies.root_plan_index(dirty[0]).unwrap();
    assert_ne!(
        position,
        dirty[0].index(),
        "site ordinals are not executor plan positions"
    );
    assert_eq!(
        executor.plan[position].node_id,
        dependencies.site(dirty[0]).node
    );
    let second = completed_workspace_input(2);
    let stats = executor.cache.stats();
    let known = executor
        .prepare_with_device_bindings(&[("input", &second)], &mut [])
        .unwrap()
        .require_complete()
        .unwrap();
    assert_eq!(known.step().capacity.minimum(), 16);
    assert_eq!(executor.cache.stats().prebind_hits - stats.prebind_hits, 1);
    assert_eq!(
        executor
            .workspace_collection_memo
            .as_ref()
            .unwrap()
            .collected
            .dependencies
            .binding(rows),
        Some(Some(2))
    );
    drop(executor);
    pool.trim_idle(u64::MAX).unwrap();
    assert_eq!(books.used(Tier::Host), 0);
    assert_eq!(manager.process_used(Tier::Host), 0);
}
