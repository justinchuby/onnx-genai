use super::*;
use crate::hetero::{
    HeterogeneousExecutor, HeterogeneousPlan, PlacementDecision, ProviderPlacement,
};
use nxrt_ep_api::EpId;

pub(super) fn authorize_cuda_fallback(
    request: provider_graph::FallbackRequest<'_>,
    placement: BuildPlacement,
) -> Result<Arc<dyn ExecutionProvider>> {
    if placement.ordered_probe {
        return Err(SessionError::OrderedProviderDeclined {
            reason: request.report.to_string(),
        });
    }
    if placement.require_cuda {
        return Err(SessionError::HeterogeneousPlacementRequired {
            unsupported_nodes: request.report.to_string(),
        });
    }
    let cpu = resolve_cpu_fallback(request.fallback)?;
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::clone(request.requested),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::clone(&cpu),
        },
    ];
    crate::hetero::guard_heterogeneous_fallback(
        request.before_provider_passes,
        &providers,
        placement.hetero_enabled,
        request.limits,
    )?;
    Ok(cpu)
}

pub(super) fn compile_child(request: ChildBuildRequest) -> Result<Executor> {
    build_child(request, hetero_placement_env_enabled())
        .and_then(SessionPlan::into_control_flow_child)
}

pub(super) fn build_child(
    ChildBuildRequest {
        graph,
        weights,
        ep,
        fallback_ep,
        node_state_scope,
        execution_resources,
        runtime_policy,
        load_limits,
    }: ChildBuildRequest,
    hetero_enabled: bool,
) -> Result<SessionPlan> {
    build_with_placement(
        graph,
        weights,
        ep,
        BuildEnvironment {
            load_limits,
            placement_mode: BuildPlacement {
                require_cuda: runtime_policy.require_cuda,
                log_growing_symbols: runtime_policy.log_growing_symbols,
                hetero_enabled,
                ordered_probe: false,
                preserve_single_opset: false,
                child_compiler: SESSION_CHILD_COMPILER,
            },
            fallback_ep,
            node_state_scope: Some(node_state_scope),
            execution_resources,
            model_path: None,
            shared_weights: None,
        },
    )
}

pub(super) fn build_with_placement(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    environment: BuildEnvironment,
) -> Result<SessionPlan> {
    if let Some(fallback) = &environment.fallback_ep {
        validate_cpu_fallback(fallback.as_ref())?;
    }
    prepare_execution(&mut graph)?;
    if let Some(exec) = try_build(&graph, &weights, &ep, &environment)? {
        if let Some(scope) = &environment.node_state_scope {
            scope.mark_mixed_placement()?;
        }
        return Ok(exec);
    }
    let BuildEnvironment {
        load_limits,
        placement_mode,
        fallback_ep,
        node_state_scope,
        execution_resources,
        model_path,
        shared_weights,
    } = environment;
    Executor::build_single(
        graph,
        weights,
        ep,
        placement_mode,
        fallback_ep,
        node_state_scope,
        execution_resources.clone(),
        &load_limits,
        model_path,
        shared_weights,
    )
    .map(SessionPlan::Selected)
}

fn try_build(
    graph: &Graph,
    weights: &Arc<WeightStore>,
    ep: &Arc<dyn ExecutionProvider>,
    environment: &BuildEnvironment,
) -> Result<Option<SessionPlan>> {
    let BuildPlacement {
        require_cuda,
        log_growing_symbols,
        hetero_enabled,
        ..
    } = environment.placement_mode;
    if !(hetero_enabled || needs_cuda_host_strings(graph, ep.as_ref()))
        || ep.requires_exclusive_graph_claim()
        || require_cuda
        || ep.device_type() == DeviceType::Cpu
    {
        return Ok(None);
    }

    let cpu = resolve_cpu_fallback(environment.fallback_ep.as_ref())?;
    let providers = [
        ProviderPlacement {
            ep: EpId(0),
            provider: Arc::clone(ep),
        },
        ProviderPlacement {
            ep: EpId(1),
            provider: Arc::clone(&cpu),
        },
    ];
    let limits = &environment.load_limits;
    let PlacementDecision::Heterogeneous(plan) =
        crate::hetero::classify_placement(graph, &providers, limits)?
    else {
        return Ok(None);
    };
    build(
        *plan,
        graph,
        weights,
        &providers,
        &cpu,
        environment.execution_resources.clone(),
        log_growing_symbols,
        limits,
        environment.shared_weights.clone(),
    )
    .map(Some)
}

#[allow(
    clippy::too_many_arguments,
    reason = "Mixed coordinator carries explicit logging policy, immutable load limits, and optional shared-weight session guard."
)]
pub(super) fn build(
    plan: HeterogeneousPlan,
    graph: &Graph,
    weights: &Arc<WeightStore>,
    providers: &[ProviderPlacement],
    cpu: &Arc<dyn ExecutionProvider>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    log_growing_symbols: bool,
    limits: &nxrt_loader::OnnxLoadLimits,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
) -> Result<SessionPlan> {
    if graph.overridable_initializer_inputs().next().is_some() {
        return Err(SessionError::UnsupportedModel { reason: "heterogeneous execution does not support overridable initializer inputs; select a single provider declaring mutable parameter-default support or export immutable initializers".into() });
    }
    let planned_graph = plan.legalized_graph.as_deref().unwrap_or(graph).clone();
    let heterogeneous = HeterogeneousExecutor::build_with_logging(
        plan,
        graph,
        weights,
        providers,
        execution_resources.clone(),
        log_growing_symbols,
        limits,
        shared_weights,
    )?;
    // No whole-model CPU kernels, weights or activations in the coordinator.
    let mut empty = Graph::new();
    prepare_execution(&mut empty)?;
    let mut coordinator = Executor::build_single(
        empty,
        Arc::clone(weights),
        Arc::clone(cpu),
        BuildPlacement {
            require_cuda: false,
            log_growing_symbols,
            hetero_enabled: false,
            ordered_probe: false,
            preserve_single_opset: false,
            child_compiler: SESSION_CHILD_COMPILER,
        },
        None,
        None,
        execution_resources,
        limits,
        None,
        None,
    )?;
    eprintln!(
        "[onnx-genai-info] heterogeneous placement: {}",
        heterogeneous.placement_report()
    );
    coordinator.graph = planned_graph;
    Ok(SessionPlan::Mixed {
        scaffold: coordinator,
        execution: Box::new(heterogeneous),
    })
}
