use super::*;
use crate::hetero::{
    HeterogeneousExecutor, HeterogeneousPlan, PlacementDecision, ProviderPlacement,
};
use nxrt_ep_api::EpId;

pub(super) fn try_build(
    graph: &Graph,
    weights: &Arc<WeightStore>,
    ep: &Arc<dyn ExecutionProvider>,
    environment: &BuildEnvironment,
) -> Result<Option<Executor>> {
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
) -> Result<Executor> {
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
            children: ChildPlacement::Session,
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
    coordinator.heterogeneous = Some(Box::new(heterogeneous));
    Ok(coordinator)
}
