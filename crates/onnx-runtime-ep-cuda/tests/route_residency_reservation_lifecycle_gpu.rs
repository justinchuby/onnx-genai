use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{
    ExecutionProvider, ExternalMmapRegion, FinalizedExpertBank, FinalizedExpertWeight, LazyWeight,
    LazyWeightBoundary, ResidentWeight, executor_artifacts::ExecutorArtifactGeneration,
    executor_artifacts::ExecutorArtifactPending, executor_artifacts::ExecutorArtifactProviderId,
    executor_artifacts::ExecutorArtifactReadinessEpoch, executor_artifacts::ExecutorArtifactState,
    executor_artifacts::ExecutorInstanceId, expert_weight_groups,
};
use onnx_runtime_ep_cuda::coarse_residency::COARSE_RESIDENCY_ENABLE_ENV;
use onnx_runtime_ep_cuda::route_residency::{
    RouteResidencyBindingReject, RouteResidencyInstallOutcome,
};
use onnx_runtime_ep_cuda::weight_paging::{DeviceOffloadPolicy, RouteBankReservationReject};
use onnx_runtime_ep_cuda::{CudaExecutionProvider, RoutePrepareCommitInterlock};
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, WeightRef, static_shape};

use onnx_runtime_ir::weight_layout::{ExpertStorageOrder, ExpertTensorLayout, WeightRegionCatalog};
use onnx_runtime_memory_api::DeviceKey;
use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor};

const EXPERTS: usize = 4;
const EXPERT_BYTES: usize = 2 << 20;
const TENSOR_BYTES: usize = EXPERTS * EXPERT_BYTES;
static SERIAL: Mutex<()> = Mutex::new(());
static NEXT_EXECUTOR: AtomicU64 = AtomicU64::new(1);
static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy)]
struct ArtifactScope {
    provider: ExecutorArtifactProviderId,
    executor: ExecutorInstanceId,
    generation: ExecutorArtifactGeneration,
}

fn artifact_scope(provider: &CudaExecutionProvider) -> ArtifactScope {
    ArtifactScope {
        provider: provider
            .executor_artifact_policy()
            .expect("artifact policy")
            .provider(),
        executor: ExecutorInstanceId::from_raw(NEXT_EXECUTOR.fetch_add(1, Ordering::Relaxed)),
        generation: ExecutorArtifactGeneration::from_raw(
            NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
        ),
    }
}

fn finalize_artifacts(
    provider: &CudaExecutionProvider,
    scope: ArtifactScope,
    graph: &Graph,
    readiness: ExecutorArtifactReadinessEpoch,
    banks: &[FinalizedExpertBank],
) -> onnx_runtime_ep_api::Result<ExecutorArtifactState> {
    provider
        .inspect_executor_artifacts(
            scope.provider,
            scope.executor,
            scope.generation,
            readiness,
            graph,
            banks,
        )
        .map(onnx_runtime_ep_api::executor_artifacts::ExecutorArtifactReport::into_state)
}

fn drain_artifacts(
    provider: &CudaExecutionProvider,
    scope: ArtifactScope,
) -> onnx_runtime_ep_api::Result<()> {
    provider.drain_executor_artifacts(scope.provider, scope.executor, scope.generation)
}

struct GateGuard(Option<String>);

impl GateGuard {
    fn set(enabled: bool) -> Self {
        let previous = std::env::var(COARSE_RESIDENCY_ENABLE_ENV).ok();
        if enabled {
            unsafe { std::env::set_var(COARSE_RESIDENCY_ENABLE_ENV, "1") };
        } else {
            unsafe { std::env::remove_var(COARSE_RESIDENCY_ENABLE_ENV) };
        }
        Self(previous)
    }
}

impl Drop for GateGuard {
    fn drop(&mut self) {
        match self.0.take() {
            Some(value) => unsafe { std::env::set_var(COARSE_RESIDENCY_ENABLE_ENV, value) },
            None => unsafe { std::env::remove_var(COARSE_RESIDENCY_ENABLE_ENV) },
        }
    }
}

fn provider_or_skip(label: &str) -> Option<CudaExecutionProvider> {
    let ledger = LeaseLedger::new_for_device(DeviceKey::device(0), 1 << 30, 1 << 30, 0);
    let governor: Arc<dyn MemoryGovernor + Send + Sync> = Arc::new(LedgerGovernor::new(ledger));
    let policy = DeviceOffloadPolicy {
        enabled: true,
        device_budget_bytes: Some(64 << 20),
        ..DeviceOffloadPolicy::default()
    };
    match CudaExecutionProvider::initialized_with_offload_policy_and_governor(0, policy, governor) {
        Ok(provider) => Some(provider),
        Err(error) => {
            eprintln!("SKIP {label}: {error}");
            None
        }
    }
}

fn external_initializer(graph: &mut Graph, name: &str, dtype: DataType, offset: usize) -> ValueId {
    let storage_elements = match dtype {
        DataType::Uint8 => EXPERT_BYTES,
        DataType::Float32 => EXPERT_BYTES / 4,
        _ => unreachable!(),
    };
    let value = graph.create_named_value(name, dtype, static_shape([EXPERTS, 1, storage_elements]));
    graph.set_initializer(
        value,
        WeightRef::External {
            path: PathBuf::from("route-bank.bin"),
            offset,
            length: TENSOR_BYTES,
            dtype,
            dims: vec![EXPERTS, 1, storage_elements],
        },
    );
    value
}

fn provider_delivery_for_fixture(
    node: &onnx_runtime_ir::Node,
) -> onnx_runtime_ep_api::NodeWeightDelivery {
    onnx_runtime_ep_api::NodeWeightDelivery::Atomic(onnx_runtime_ep_api::AtomicWeightBank::new(
        (2..node.inputs.len()).collect(),
        onnx_runtime_ep_api::LazyWeightDelivery::PageBeforeExecution {
            boundary: LazyWeightBoundary::QMoe,
            prefetch: false,
        },
    ))
}

fn qmoe_graph_and_bank(mapping_id: usize) -> (Graph, NodeId, FinalizedExpertBank) {
    let mut graph = Graph::new();
    graph.opset_imports.insert("com.microsoft".into(), 1);
    let input = graph.create_named_value("hidden", DataType::Float32, static_shape([1, 4]));
    let router = graph.create_named_value(
        "router_probs",
        DataType::Float32,
        static_shape([1, EXPERTS]),
    );
    let fc1_w = external_initializer(&mut graph, "fc1_w", DataType::Uint8, 0);
    let fc1_s = external_initializer(&mut graph, "fc1_s", DataType::Float32, TENSOR_BYTES);
    let fc2_w = external_initializer(&mut graph, "fc2_w", DataType::Uint8, 2 * TENSOR_BYTES);
    let fc2_s = external_initializer(&mut graph, "fc2_s", DataType::Float32, 3 * TENSOR_BYTES);
    let output = graph.create_named_value("output", DataType::Float32, static_shape([1, 4]));
    let mut node = Node::new(
        NodeId(0),
        "QMoE",
        vec![
            Some(input),
            Some(router),
            Some(fc1_w),
            Some(fc1_s),
            None,
            Some(fc2_w),
            Some(fc2_s),
            None,
            None,
            None,
        ],
        vec![output],
    );
    node.domain = "com.microsoft".into();
    for (name, value) in [
        ("expert_weight_bits", Attribute::Int(4)),
        ("block_size", Attribute::Int(16)),
        ("k", Attribute::Int(1)),
        ("activation_type", Attribute::String(b"silu".to_vec())),
        ("normalize_routing_weights", Attribute::Int(0)),
        ("swiglu_fusion", Attribute::Int(0)),
    ] {
        node.attributes.insert(name.into(), value);
    }
    let node_id = graph.insert_node(node);
    let group = expert_weight_groups(&graph, provider_delivery_for_fixture)
        .into_iter()
        .next()
        .expect("QMoE group");
    let members = group
        .members
        .iter()
        .map(|&value| {
            let weight_ref = graph.initializers()[&value].clone();
            let (path, offset, dtype, shape) = match &weight_ref {
                WeightRef::External {
                    path,
                    offset,
                    dtype,
                    dims,
                    ..
                } => (path.clone(), *offset, *dtype, dims.clone()),
                WeightRef::Inline(_) | WeightRef::Unresolved { .. } => {
                    panic!("route-residency fixture requires an external initializer descriptor")
                }
            };
            let layout = ExpertTensorLayout {
                version: 1,
                source_shape: vec![EXPERTS, 1, shape[2]],
                experts: EXPERTS,
                rows_per_expert: 1,
                storage_elements_per_row: shape[2],
                order: ExpertStorageOrder::ExpertMajor,
                quantization: None,
            };
            let catalog = WeightRegionCatalog::classify(&weight_ref, layout);
            assert!(catalog.is_pageable());
            let bytes: Arc<[u8]> = vec![value.0 as u8 + 1; TENSOR_BYTES].into();
            let resident_shape = shape.clone();
            let lazy = LazyWeight::new(
                LazyWeightBoundary::QMoe,
                dtype,
                shape,
                vec![ExternalMmapRegion {
                    mapping_id,
                    offset,
                    len: TENSOR_BYTES,
                }],
                move || ResidentWeight::new(dtype, resident_shape.clone(), Arc::clone(&bytes)),
            )
            .expect("lazy weight");
            FinalizedExpertWeight {
                value,
                external_path: path,
                weight: lazy,
                catalog,
            }
        })
        .collect();
    (
        graph,
        node_id,
        FinalizedExpertBank::complete_lazy(group, members).expect("complete fixture bank"),
    )
}

fn compile_real_qmoe(
    provider: &CudaExecutionProvider,
    scope: ArtifactScope,
    graph: &Graph,
    node: NodeId,
) -> Box<dyn onnx_runtime_ep_api::Kernel> {
    provider
        .get_kernel_for_executor(
            scope.provider,
            scope.executor,
            scope.generation,
            graph.node(node),
            &[],
            1,
        )
        .expect("compile real QMoE producer")
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn real_producer_installs_executor_scoped_banks_once() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("install") else {
        return;
    };
    let provider = Arc::new(provider);
    let (graph, node, bank) = qmoe_graph_and_bank(11);
    let first = artifact_scope(&provider);
    let second = artifact_scope(&provider);
    let _first_kernel = compile_real_qmoe(&provider, first, &graph, node);
    let _second_kernel = compile_real_qmoe(&provider, second, &graph, node);

    assert_eq!(
        finalize_artifacts(
            &provider,
            first,
            &graph,
            ExecutorArtifactReadinessEpoch::new(1),
            std::slice::from_ref(&bank),
        )
        .expect("finalize first executor"),
        ExecutorArtifactState::Required
    );
    assert_eq!(
        finalize_artifacts(
            &provider,
            second,
            &graph,
            ExecutorArtifactReadinessEpoch::new(1),
            std::slice::from_ref(&bank),
        )
        .expect("finalize second executor"),
        ExecutorArtifactState::Required
    );
    for scope in [first, second] {
        let status = provider.route_residency_executor_status(scope.executor);
        assert_eq!(status.finalization_attempts, 1);
        assert_eq!(
            status.outcome,
            Some(RouteResidencyInstallOutcome::Installed { banks: 4 })
        );
    }
    assert_eq!(
        provider
            .residency()
            .expect("residency")
            .route_reservation_count(),
        2
    );
    let first_ranges: Vec<_> = bank
        .group()
        .members
        .iter()
        .map(|&value| {
            provider
                .residency()
                .unwrap()
                .coarse_route_bank_reservation(first.executor, value)
                .unwrap()
                .with_reservation_mut(|reservation, _| reservation.base_ptr())
        })
        .collect();
    let second_ranges: Vec<_> = bank
        .group()
        .members
        .iter()
        .map(|&value| {
            provider
                .residency()
                .unwrap()
                .coarse_route_bank_reservation(second.executor, value)
                .unwrap()
                .with_reservation_mut(|reservation, _| reservation.base_ptr())
        })
        .collect();
    assert!(
        first_ranges
            .iter()
            .all(|first| !second_ranges.contains(first)),
        "sibling executors own distinct stable addresses"
    );
    let first_requirement = provider
        .executor_artifact_requirement(first.provider, first.executor, first.generation)
        .expect("query first executor requirement")
        .expect("installed reservations publish an exact requirement");

    let _specialization = provider
        .get_kernel_for_executor(
            first.provider,
            first.executor,
            first.generation,
            graph.node(node),
            &[vec![2, 4]],
            1,
        )
        .expect("dynamic specialization");
    assert_eq!(
        finalize_artifacts(
            &provider,
            first,
            &graph,
            ExecutorArtifactReadinessEpoch::new(2),
            std::slice::from_ref(&bank),
        )
        .expect("finalize later specialization"),
        ExecutorArtifactState::Required
    );
    assert_eq!(
        provider
            .route_residency_executor_status(first.executor)
            .finalization_attempts,
        1
    );

    let holder = first_requirement
        .acquire_use()
        .expect("acquire pre-retirement use lease");
    let releases_before = provider.deferred_release_stats();
    let drain_provider = Arc::clone(&provider);
    let (returned_tx, returned_rx) = std::sync::mpsc::channel();
    let drain = std::thread::spawn(move || {
        drain_artifacts(&drain_provider, first).expect("drain exact first scope");
        returned_tx.send(()).unwrap();
    });
    returned_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("public drain must return without waiting for the held requirement guard");
    drain.join().unwrap();
    let replay_rejection = first_requirement
        .acquire_use()
        .err()
        .expect("retiring requirement rejects replay");
    assert!(replay_rejection.to_string().contains("retiring"));
    assert_eq!(
        provider.residency().unwrap().route_reservation_count(),
        2,
        "the deferred authority must keep the first executor's mappings owned while held"
    );
    assert_eq!(
        provider
            .route_residency_executor_status(first.executor)
            .reservation_removals,
        0
    );
    let deferred = provider.route_residency_retirement_census();
    assert_eq!(deferred.active_registry_entries, 1);
    assert_eq!(deferred.retirement_registry_entries, 1);
    assert_eq!(deferred.live_retirement_records, 1);
    assert_eq!(deferred.reservation_registry_entries, 2);
    assert_eq!(deferred.retirements_started, 1);
    assert_eq!(deferred.deferred_cleanups, 1);
    assert_eq!(deferred.cleanups_scheduled, 0);
    assert_eq!(deferred.cleanups_executed, 0);
    drop(holder);
    assert!(
        provider
            .release_queue()
            .wait_until_idle(std::time::Duration::from_secs(30)),
        "last guard release must enqueue and complete deferred cleanup: {:?}",
        provider.deferred_release_stats()
    );
    drain_artifacts(&provider, first).expect("idempotent first drain");
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 1);
    assert!(provider.route_residency_scopes().contains(&second.executor));
    assert_eq!(
        provider
            .route_residency_executor_status(first.executor)
            .drain_calls,
        1
    );
    assert_eq!(
        provider
            .route_residency_executor_status(first.executor)
            .reservation_removals,
        1
    );
    let releases_after = provider.deferred_release_stats();
    assert!(
        releases_after.completed >= releases_before.completed + 5,
        "one cleanup action plus four reservation unmaps must complete: before={releases_before:?} \
         after={releases_after:?}"
    );
    assert!(
        releases_after.mapped_refunded_bytes
            >= releases_before.mapped_refunded_bytes + 4 * TENSOR_BYTES as u64,
        "all four exact bank reservations must report their unmapped bytes"
    );
    let completed = provider.route_residency_retirement_census();
    assert_eq!(completed.cleanups_scheduled, 1);
    assert_eq!(completed.cleanups_executed, 1);
    let retired = first_requirement
        .acquire_use()
        .err()
        .expect("requirement survives registry removal as retired");
    assert!(retired.to_string().contains("retired"));
    drop(first_requirement);
    assert_eq!(
        provider
            .route_residency_retirement_census()
            .retirement_registry_entries,
        0,
        "dead generation tombstones are pruned once no graph/requirement/lease can reference them"
    );
    drain_artifacts(&provider, second).expect("drain exact sibling scope");
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn repeated_retirement_serializes_behind_admitted_finalizer_and_cleans_once() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("retire before finalization commit") else {
        return;
    };
    let provider = Arc::new(provider);
    let (graph, node, bank) = qmoe_graph_and_bank(13);
    let census_before = provider
        .route_residency_retirement_census()
        .retirements_started;

    for cycle in 0..4 {
        let artifact = artifact_scope(&provider);
        let kernel = compile_real_qmoe(&provider, artifact, &graph, node);
        let interlock = Arc::new(RoutePrepareCommitInterlock::new());
        provider.install_route_prepare_commit_interlock_for_test(Arc::clone(&interlock));
        std::thread::scope(|scope| {
            let finalize_provider = Arc::clone(&provider);
            let finalize_graph = &graph;
            let finalize_bank = &bank;
            let finalize = scope.spawn(move || {
                finalize_artifacts(
                    &finalize_provider,
                    artifact,
                    finalize_graph,
                    ExecutorArtifactReadinessEpoch::new(cycle + 1),
                    std::slice::from_ref(finalize_bank),
                )
            });
            interlock.wait_until_prepared();
            assert_eq!(
                provider.residency().unwrap().route_reservation_count(),
                1,
                "cycle {cycle} must pause after a real reservation was prepared"
            );

            let drain_provider = Arc::clone(&provider);
            let (started_tx, started_rx) = std::sync::mpsc::channel();
            let (returned_tx, returned_rx) = std::sync::mpsc::channel();
            let drain = scope.spawn(move || {
                started_tx.send(()).unwrap();
                let result = drain_artifacts(&drain_provider, artifact);
                returned_tx.send(()).unwrap();
                result
            });
            started_rx.recv().expect("drain thread started");
            assert!(
                returned_rx
                    .recv_timeout(std::time::Duration::from_millis(100))
                    .is_err(),
                "retirement must wait behind the exact-generation lifecycle gate, not race commit"
            );
            interlock.resume_commit();
            assert_eq!(
                finalize
                    .join()
                    .expect("finalizer thread")
                    .expect("admitted finalizer commits before retirement"),
                ExecutorArtifactState::Required
            );
            returned_rx
                .recv_timeout(std::time::Duration::from_secs(1))
                .expect("retirement returns after commit releases the lifecycle gate");
            drain
                .join()
                .expect("drain thread")
                .expect("retire exact committed generation");
        });
        drop(kernel);
        assert!(
            provider
                .release_queue()
                .wait_until_idle(std::time::Duration::from_secs(30))
        );

        assert_eq!(
            provider.residency().unwrap().route_reservation_count(),
            0,
            "cycle {cycle} must remove the committed reservation exactly once"
        );
        let census = provider.route_residency_retirement_census();
        assert_eq!(census.active_registry_entries, 0, "cycle {cycle}");
        assert_eq!(census.retirement_registry_entries, 0, "cycle {cycle}");
        assert_eq!(census.reservation_registry_entries, 0, "cycle {cycle}");
        assert_eq!(
            census.retirements_started,
            census_before + cycle + 1,
            "cycle {cycle} retires exactly one committed reservation generation"
        );
        assert_eq!(census.prepared_rollbacks, 0);
    }

    let replacement = artifact_scope(&provider);
    let replacement_kernel = compile_real_qmoe(&provider, replacement, &graph, node);
    assert_eq!(
        finalize_artifacts(
            &provider,
            replacement,
            &graph,
            ExecutorArtifactReadinessEpoch::new(5),
            std::slice::from_ref(&bank),
        )
        .expect("replacement after stale rollback"),
        ExecutorArtifactState::Required
    );
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 1);
    drain_artifacts(&provider, replacement).expect("drain replacement");
    drop(replacement_kernel);
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn commit_authority_admits_exactly_one_concurrent_finalizer() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("commit before retirement") else {
        return;
    };
    let provider = Arc::new(provider);
    let (graph, node, bank) = qmoe_graph_and_bank(15);
    let artifact = artifact_scope(&provider);
    let _kernel = compile_real_qmoe(&provider, artifact, &graph, node);
    let interlock = Arc::new(RoutePrepareCommitInterlock::new());
    provider.install_route_prepare_commit_interlock_for_test(Arc::clone(&interlock));

    std::thread::scope(|scope| {
        let finalize_provider = Arc::clone(&provider);
        let finalize_graph = &graph;
        let finalize_bank = &bank;
        let finalize = scope.spawn(move || {
            finalize_artifacts(
                &finalize_provider,
                artifact,
                finalize_graph,
                ExecutorArtifactReadinessEpoch::new(1),
                std::slice::from_ref(finalize_bank),
            )
        });
        interlock.wait_until_prepared();
        let sibling_provider = Arc::clone(&provider);
        let sibling_graph = &graph;
        let sibling_bank = &bank;
        let sibling = scope.spawn(move || {
            finalize_artifacts(
                &sibling_provider,
                artifact,
                sibling_graph,
                ExecutorArtifactReadinessEpoch::new(1),
                std::slice::from_ref(sibling_bank),
            )
        });
        assert_eq!(provider.residency().unwrap().route_reservation_count(), 1);

        interlock.resume_commit();
        assert_eq!(
            finalize
                .join()
                .expect("finalizer thread")
                .expect("admitted finalizer commits"),
            ExecutorArtifactState::Required
        );
        assert_eq!(
            sibling
                .join()
                .expect("serialized sibling finalizer")
                .expect("sibling observes committed state"),
            ExecutorArtifactState::Required
        );
    });

    let status = provider.route_residency_executor_status(artifact.executor);
    assert_eq!(status.finalization_attempts, 1);
    assert!(matches!(
        status.outcome,
        Some(RouteResidencyInstallOutcome::Installed { banks: 4 })
    ));
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 1);
    drain_artifacts(&provider, artifact).expect("drain committed exact scope");
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn retirement_registry_reclaims_churn_and_blocks_live_generation_aba() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("retirement churn") else {
        return;
    };
    let provider = Arc::new(provider);
    let (graph, node, bank) = qmoe_graph_and_bank(17);
    let mut first_generation = None;

    for cycle in 0..8 {
        let artifact = artifact_scope(&provider);
        let kernel = compile_real_qmoe(&provider, artifact, &graph, node);
        assert_eq!(
            finalize_artifacts(
                &provider,
                artifact,
                &graph,
                ExecutorArtifactReadinessEpoch::new(1),
                std::slice::from_ref(&bank),
            )
            .expect("finalize churn executor"),
            ExecutorArtifactState::Required
        );
        let requirement = provider
            .executor_artifact_requirement(
                artifact.provider,
                artifact.executor,
                artifact.generation,
            )
            .expect("query churn requirement")
            .expect("installed generation");
        let generation = provider
            .route_residency_executor_status(artifact.executor)
            .reservation_generation
            .expect("generation");
        first_generation.get_or_insert(generation);
        drain_artifacts(&provider, artifact).expect("drain churn generation");
        assert!(
            provider
                .release_queue()
                .wait_until_idle(std::time::Duration::from_secs(30)),
            "cycle {cycle} cleanup must drain: {:?}",
            provider.deferred_release_stats()
        );
        if cycle == 0 {
            let error = finalize_artifacts(
                &provider,
                artifact,
                &graph,
                ExecutorArtifactReadinessEpoch::new(2),
                std::slice::from_ref(&bank),
            )
            .expect_err("a live baked requirement must block executor-id reuse");
            assert!(
                error.to_string().contains("retired")
                    && error.to_string().contains("cannot be revived")
            );
            assert_eq!(
                provider
                    .route_residency_retirement_census()
                    .retirement_registry_entries,
                1
            );
        }
        drop(requirement);
        drop(kernel);
        let census = provider.route_residency_retirement_census();
        assert_eq!(census.active_registry_entries, 0, "cycle {cycle}");
        assert_eq!(census.retirement_registry_entries, 0, "cycle {cycle}");
        assert_eq!(census.live_retirement_records, 0, "cycle {cycle}");
        assert_eq!(census.reservation_registry_entries, 0, "cycle {cycle}");
    }

    let replacement = artifact_scope(&provider);
    let replacement_kernel = compile_real_qmoe(&provider, replacement, &graph, node);
    assert_eq!(
        finalize_artifacts(
            &provider,
            replacement,
            &graph,
            ExecutorArtifactReadinessEpoch::new(3),
            std::slice::from_ref(&bank),
        )
        .expect("fresh executor generation is isolated from old tombstones"),
        ExecutorArtifactState::Required
    );
    let replacement_generation = provider
        .route_residency_executor_status(replacement.executor)
        .reservation_generation
        .expect("replacement generation");
    assert_ne!(replacement_generation, first_generation.unwrap());
    let replacement_requirement = provider
        .executor_artifact_requirement(
            replacement.provider,
            replacement.executor,
            replacement.generation,
        )
        .expect("replacement requirement")
        .expect("replacement installed");
    drain_artifacts(&provider, replacement).expect("drain replacement generation");
    drop(replacement_requirement);
    drop(replacement_kernel);
    assert!(
        provider
            .release_queue()
            .wait_until_idle(std::time::Duration::from_secs(30))
    );
    let census = provider.route_residency_retirement_census();
    assert_eq!(census.retirement_registry_entries, 0);
    assert_eq!(census.reservation_registry_entries, 0);
    assert_eq!(census.retirements_started, 9);
    assert_eq!(census.cleanups_scheduled, 9);
    assert_eq!(census.cleanups_executed, 9);
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn readiness_absence_is_pending_and_concurrent_finalize_is_idempotent() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("readiness") else {
        return;
    };
    let provider = Arc::new(provider);
    let (graph, node, bank) = qmoe_graph_and_bank(21);
    let graph = Arc::new(graph);
    let bank = Arc::new(bank);
    let artifact = artifact_scope(&provider);
    let declines = provider.route_residency_diagnostics().declines();
    assert_eq!(
        finalize_artifacts(
            &provider,
            artifact,
            &graph,
            ExecutorArtifactReadinessEpoch::new(1),
            std::slice::from_ref(bank.as_ref()),
        )
        .expect("missing producer is pending"),
        ExecutorArtifactState::Pending(ExecutorArtifactPending::ProducerUnavailable { node })
    );
    assert_eq!(provider.route_residency_diagnostics().declines(), declines);
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 0);
    let _kernel = compile_real_qmoe(&provider, artifact, &graph, node);

    let results = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..2 {
            let provider = Arc::clone(&provider);
            let graph = Arc::clone(&graph);
            let bank = Arc::clone(&bank);
            handles.push(scope.spawn(move || {
                finalize_artifacts(
                    &provider,
                    artifact,
                    &graph,
                    ExecutorArtifactReadinessEpoch::new(2),
                    std::slice::from_ref(bank.as_ref()),
                )
                .expect("concurrent finalization")
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("finalizer thread"))
            .collect::<Vec<_>>()
    });
    assert!(results.contains(&ExecutorArtifactState::Required));
    assert!(results.iter().all(|result| matches!(
        result,
        ExecutorArtifactState::Required
            | ExecutorArtifactState::Pending(ExecutorArtifactPending::ProviderReadiness { .. })
    )));
    assert_eq!(
        finalize_artifacts(
            &provider,
            artifact,
            &graph,
            ExecutorArtifactReadinessEpoch::new(2),
            std::slice::from_ref(bank.as_ref()),
        )
        .expect("idempotent retry after concurrent admission"),
        ExecutorArtifactState::Required
    );
    assert_eq!(
        provider
            .route_residency_executor_status(artifact.executor)
            .finalization_attempts,
        2,
        "one pending attempt plus one serialized install"
    );
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 1);
    drain_artifacts(&provider, artifact).expect("drain readiness generation");
}

#[test]
#[ignore = "requires idle CUDA device"]
fn default_off_retains_allocates_and_registers_nothing() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(false);
    let Some(provider) = provider_or_skip("default-off") else {
        return;
    };
    let (graph, node, bank) = qmoe_graph_and_bank(31);
    let artifact = artifact_scope(&provider);
    let _kernel = compile_real_qmoe(&provider, artifact, &graph, node);
    assert_eq!(
        provider
            .executor_artifact_policy()
            .expect("default-off policy")
            .route_residency(),
        onnx_runtime_ep_api::executor_artifacts::ExecutorRouteResidencyConfig::Disabled
    );
    assert_eq!(
        finalize_artifacts(
            &provider,
            artifact,
            &graph,
            ExecutorArtifactReadinessEpoch::new(1),
            &[bank],
        )
        .expect("default-off finalization"),
        ExecutorArtifactState::Disabled
    );
    assert_eq!(provider.route_residency_diagnostics().installs(), 0);
    assert_eq!(provider.route_residency_diagnostics().declines(), 0);
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 0);
    assert!(provider.route_residency_scopes().is_empty());
    assert!(
        provider
            .executor_artifact_requirement(
                artifact.provider,
                artifact.executor,
                artifact.generation,
            )
            .expect("query default-off requirement")
            .is_none(),
        "NeverInstalled is the only state represented by no requirement"
    );
    drain_artifacts(&provider, artifact).expect("drain default-off scope");
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn bqmoe_without_real_telemetry_and_catalog_contract_typed_declines() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("BQMoE decline") else {
        return;
    };
    let (mut graph, node, bank) = qmoe_graph_and_bank(41);
    let bqmoe = graph.nodes.get_mut(node).expect("QMoE node");
    bqmoe.domain = "pkg.nxrt._private".into();
    bqmoe.op_type = "BlockQuantizedMoE".into();
    let artifact = artifact_scope(&provider);

    assert_eq!(
        finalize_artifacts(
            &provider,
            artifact,
            &graph,
            ExecutorArtifactReadinessEpoch::new(1),
            &[bank],
        )
        .expect("BQMoE finalization"),
        ExecutorArtifactState::Declined
    );
    let outcome = provider
        .route_residency_executor_status(artifact.executor)
        .outcome;
    assert!(
        matches!(
            outcome,
            Some(RouteResidencyInstallOutcome::Rejected(
                RouteResidencyBindingReject::UnsupportedBoundary {
                    boundary: LazyWeightBoundary::BlockQuantizedMoe,
                    ..
                }
            ))
        ),
        "unexpected BQMoE outcome: {outcome:?}"
    );
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 0);
    drain_artifacts(&provider, artifact).expect("drain BQMoE scope");
}

#[test]
#[ignore = "requires idle CUDA device with HOST_NUMA VMM support"]
fn overlapping_external_bank_properties_decline_before_reservation() {
    let _serial = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    let _gate = GateGuard::set(true);
    let Some(provider) = provider_or_skip("overlap decline") else {
        return;
    };
    let (graph, node, bank) = qmoe_graph_and_bank(51);
    let mut members = bank.lazy_members().unwrap().to_vec();
    members[1].weight.regions[0].offset = members[0].weight.regions[0].offset;
    let bank = FinalizedExpertBank::complete_lazy(bank.group().clone(), members).expect("membership complete; intentionally overlapping backing remains subject to reservation validation");
    let artifact = artifact_scope(&provider);
    let _kernel = compile_real_qmoe(&provider, artifact, &graph, node);

    assert_eq!(
        finalize_artifacts(
            &provider,
            artifact,
            &graph,
            ExecutorArtifactReadinessEpoch::new(1),
            &[bank],
        )
        .expect("overlap finalization"),
        ExecutorArtifactState::Declined
    );
    assert!(matches!(
        provider
            .route_residency_executor_status(artifact.executor)
            .outcome,
        Some(RouteResidencyInstallOutcome::Rejected(
            RouteResidencyBindingReject::Reservation(
                RouteBankReservationReject::OverlappingExternalRange { .. }
            )
        ))
    ));
    assert_eq!(provider.residency().unwrap().route_reservation_count(), 0);
    drain_artifacts(&provider, artifact).expect("drain overlap scope");
}
