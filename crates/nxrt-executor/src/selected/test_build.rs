use super::*;

pub(super) fn build(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    build_with_policy(
        graph,
        weights,
        ep,
        false,
        false,
        fallback_ep,
        execution_resources,
        limits,
    )
}

pub(super) fn build_with_cuda_requirement(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    build_with_policy(
        graph,
        weights,
        ep,
        require_cuda,
        false,
        None,
        execution_resources,
        limits,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture varies policy, fallback ownership, and resource admission independently."
)]
pub(super) fn build_with_policy(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    log_growing_symbols: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    if let Some(provider) = &fallback_ep {
        validate_cpu_fallback(provider.as_ref())?;
    }
    prepare_execution(&mut graph)?;
    build_selected(
        graph,
        weights,
        ep,
        require_cuda,
        log_growing_symbols,
        BuildEnvironment {
            load_limits: *limits,
            fallback_ep,
            node_state_scope: None,
            execution_resources,
            model_path: None,
            shared_weights: None,
        },
    )
}

pub(super) fn child_compiler(require_cuda: bool) -> ChildCompiler {
    child_policy(require_cuda, false)
}

fn child_policy(require_cuda: bool, log_growing_symbols: bool) -> ChildCompiler {
    ChildCompiler::new(move |request| {
        let ChildBuildRequest {
            mut graph,
            weights,
            ep,
            fallback_ep,
            node_state_scope,
            execution_resources,
            load_limits,
        } = request;
        prepare_execution(&mut graph)?;
        build_selected(
            graph,
            weights,
            ep,
            require_cuda,
            log_growing_symbols,
            BuildEnvironment {
                load_limits,
                fallback_ep,
                node_state_scope: Some(node_state_scope),
                execution_resources,
                model_path: None,
                shared_weights: None,
            },
        )
    })
}

fn build_selected(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    log_growing_symbols: bool,
    environment: BuildEnvironment,
) -> Result<Executor> {
    Executor::build_selected(
        graph,
        weights,
        ep,
        environment,
        SelectedBuildOptions {
            require_cuda,
            ordered_probe: false,
            preserve_single_opset: false,
            log_growing_symbols,
            default_host_provider: Some(auto_detect_cpu_ep),
            child_compiler: child_policy(require_cuda, log_growing_symbols),
        },
        |request| {
            if require_cuda {
                return Err(RuntimeError::Composition(Box::new(
                    nxrt_session::SessionError::HeterogeneousPlacementRequired {
                        unsupported_nodes: request.report.to_string(),
                    },
                )));
            }
            match request.fallback {
                Some(ep) => {
                    validate_cpu_fallback(ep.as_ref())?;
                    Ok(Arc::clone(ep))
                }
                None => auto_detect_cpu_ep(),
            }
        },
    )
}
