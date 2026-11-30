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
    let executor = Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None).unwrap();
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
        let mut executor =
            Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None).unwrap();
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
    let mut executor =
        Executor::build(graph, Arc::new(WeightStore::new()), ep.clone(), None).unwrap();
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
            .symbols[&rows],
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
        .collect_workspace_requirements(&HashMap::new(), &external, context)
        .unwrap();
    assert_eq!(collected.step.capacity.minimum(), 24);
    assert_eq!(collected.persistent.capacity.minimum(), 0);
    assert_eq!(collected.pending.len(), 1);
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
    let pending = collected.pending.into_iter().next().unwrap();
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
    let mut executor = Executor::build(root, Arc::new(WeightStore::new()), ep, None).unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let collected = executor
        .collect_workspace_requirements(&HashMap::new(), &ExternalBindings::default(), context)
        .unwrap();
    assert_eq!(collected.pending.len(), 2);
    assert!(matches!(
        collected
            .retirement
            .floor_for_root(NodeId(0), WorkspaceLifetime::StepScoped),
        onnx_runtime_ep_api::WorkspaceTightFloor::Retained(_)
    ));
    let root = collected
        .pending
        .iter()
        .find(|p| p.site.scope.is_empty())
        .unwrap();
    let nested = collected
        .pending
        .iter()
        .find(|p| !p.site.scope.is_empty())
        .unwrap();
    assert_eq!(root.site.node, nested.site.node);
    assert_ne!(root.site, nested.site);
    assert_eq!(
        nested.site.scope,
        [(NodeId(0), onnx_runtime_ir::GraphAttribute::from("nested"))]
    );
    let reasons = collected
        .pending
        .iter()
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
    let mut executor = Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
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
    assert_eq!(previous.collected.pending[0].site.node, NodeId(1));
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
    let mut executor = Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let collected = executor
        .collect_workspace_requirements(&HashMap::new(), &ExternalBindings::default(), context)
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
            .symbols
            .is_empty()
    );
    for extent in [1, 2, 64, 1024] {
        let symbols = HashMap::from([(SymbolId(u32::MAX), extent)]);
        assert!(executor.workspace_collection_matches(
            &symbols,
            &ExternalBindings::default(),
            context
        ));
        assert!(
            executor
                .workspace_collection_candidate(&symbols, &ExternalBindings::default(), context)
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
        let mut executor = Executor::build(graph, Arc::new(WeightStore::new()), ep, None).unwrap();
        let external = ExternalBindings::default();
        let context = executor.ep.workspace_preparation_context().read();
        let collected = executor
            .collect_workspace_requirements(&HashMap::new(), &external, context)
            .unwrap();
        assert_eq!(collected.symbols[&rows], None);
        assert_eq!(collected.pending.len(), 1);
        assert_eq!(!collected.pending[0].site.scope.is_empty(), nested);
        executor.publish_workspace_collection(&external, context, collected);
        assert!(executor.workspace_collection_matches(&HashMap::new(), &external, context));
        let symbols = HashMap::from([(rows, 3)]);
        assert!(!executor.workspace_collection_matches(&symbols, &external, context));
        let collected = executor
            .workspace_collection_candidate(&symbols, &external, context)
            .unwrap()
            .unwrap();
        assert_eq!(collected.symbols[&rows], Some(3));
        assert!(collected.pending.is_empty());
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
    let mut executor = Executor::build(root, Arc::new(WeightStore::new()), ep, None).unwrap();
    let context = executor.ep.workspace_preparation_context().read();
    let collected = executor
        .collect_workspace_requirements(&HashMap::new(), &ExternalBindings::default(), context)
        .unwrap();
    assert_eq!(collected.step.capacity.minimum(), 64);
    assert_eq!(
        collected.pending.len(),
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
