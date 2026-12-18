use super::*;
use nxrt_ep_api::resources::ExecutionResources;

pub(super) fn prepare(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    mut ep: Arc<dyn ExecutionProvider>,
    instance_id: ExecutorInstanceId,
    artifact_transaction: &mut ExecutorArtifactBuildTransaction,
    environment: BuildEnvironment,
) -> Result<PreparedProviderGraph> {
    let BuildEnvironment {
        load_limits,
        node_state_scope,
        placement_mode,
        fallback_ep,
        execution_resources,
        model_path,
        shared_weights,
    } = environment;
    validate_native_execution_resources(ep.as_ref(), execution_resources.as_deref())?;
    // Bind the loader-owned mappings once for both direct and nested builds.
    let execution_resources = execution_resources
        .as_ref()
        .map(|resources| {
            resources
                .with_initializer_sources(weights.retained_external_mappings())
                .map(Arc::new)
        })
        .transpose()?;

    // Fold pure weight derivations before EP partitioning so they do not
    // allocate accelerator buffers or recompute constant weights on each run.
    if ep.device_type() != DeviceType::Cpu && ep.allows_weight_subgraph_precomputation() {
        fold_constant_weight_subgraphs(&mut graph, &weights, fallback_ep.as_ref(), &load_limits);
    }

    let execution_provider_fallback_report = place_graph(
        &mut graph,
        &weights,
        &mut ep,
        instance_id,
        artifact_transaction,
        placement_mode,
        fallback_ep.as_ref(),
        &load_limits,
        model_path.as_deref(),
    )?;
    // Placement may change the provider and its graph's initializer inputs.
    validate_native_execution_resources(ep.as_ref(), execution_resources.as_deref())?;
    ensure_provider_supports_initializer_defaults(&graph, ep.as_ref())?;

    Ok(PreparedProviderGraph {
        graph,
        weights,
        ep,
        fallback_ep,
        execution_resources,
        execution_provider_fallback_report,
        load_limits,
        node_state_scope,
        runtime_policy: placement_mode.runtime_policy(),
        child_compiler: placement_mode.child_compiler,
        shared_weights,
    })
}

fn validate_native_execution_resources(
    provider: &dyn ExecutionProvider,
    resources: Option<&ExecutionResources>,
) -> Result<()> {
    if let Some(resources) = resources {
        let domain = provider.resource_domain().ok_or_else(|| SessionError::Ep(EpError::KernelFailed(format!("provider '{}' has no governed model domain for prepared native resources; configure its actual model memory resources before building this session", provider.name()))))?;
        if !resources.uses_domain(domain) {
            return Err(SessionError::Ep(EpError::KernelFailed(format!(
                "provider '{}' and prepared native resources belong to different model domains; prepare scopes from this provider's actual model domain",
                provider.name()
            ))));
        }
    }
    Ok(())
}

fn run_ep_scoped_passes(
    graph: &mut Graph,
    weights: &Arc<WeightStore>,
    ep: &dyn ExecutionProvider,
    model_path: Option<&std::path::Path>,
    preserve_single_opset: bool,
) -> Result<()> {
    let mut passes = ep.partition_preparation_passes();
    passes.extend(ep.custom_passes());
    if passes.is_empty() {
        return Ok(());
    }

    let resolver = Arc::new(WeightStoreInitializerResolver(Arc::clone(weights)));
    let mut context =
        nxrt_ir::graph_rewrite::PassContext::new().with_initializer_resolver(resolver);
    if let Some(path) = model_path {
        context = context.with_model_path(path);
    }
    if preserve_single_opset && crate::reject_mixed_versions_for_ep_context_export(graph).is_ok() {
        for pass in passes {
            let snapshot = graph.clone();
            nxrt_optimizer::run_passes(graph, &[pass], &context)?;
            if crate::reject_mixed_versions_for_ep_context_export(graph).is_err() {
                *graph = snapshot;
            }
        }
    } else {
        nxrt_optimizer::run_passes(graph, &passes, &context)?;
    }

    // Re-infer on a clone: a data-dependent error still belongs to execution,
    // and failed inference must not leave the rewritten graph partially updated.
    let registry = InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    let mut refreshed = graph.clone();
    if registry
        .infer_graph(&mut refreshed, &opset_imports, MergePolicy::Permissive)
        .is_ok()
    {
        *graph = refreshed;
        nxrt_loader::validate_split_to_sequence_nodes(graph)?;
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold composition carries model paths, load limits and the artifact transaction independently."
)]
fn place_graph(
    graph: &mut Graph,
    weights: &Arc<WeightStore>,
    ep: &mut Arc<dyn ExecutionProvider>,
    instance_id: ExecutorInstanceId,
    artifact_transaction: &mut ExecutorArtifactBuildTransaction,
    BuildPlacement {
        require_cuda,
        hetero_enabled,
        ordered_probe,
        preserve_single_opset,
        ..
    }: BuildPlacement,
    fallback_ep: Option<&Arc<dyn ExecutionProvider>>,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<&std::path::Path>,
) -> Result<Option<ExecutionProviderFallbackReport>> {
    let mut placement_span = trace_span("session.node_placement", "session");
    let requested_provider = placement_span.as_ref().map(|_| ep.name().to_string());
    let requested_device = placement_span
        .as_ref()
        .map(|_| ep.device_type().trace_name().into_owned());
    let nodes_before_placement = graph.num_nodes();
    // Validate before EP passes so optimizer postconditions cannot obscure the
    // original control-flow, cycle, or unsupported-operator diagnostic.
    validate_control_flow_signatures(graph)?;
    let order = graph.topological_order()?;
    let (mut sequences, _) = Executor::classify_special_values(graph, &order);
    optional_ops::classify_optional_values(graph, &order, &mut sequences)?;
    // Exclusive graph providers require coverage of compiled claims, not source leaf nodes.
    let exclusive = ep.requires_exclusive_graph_claim();
    if !exclusive {
        reject_unsupported_operators(graph, ep.as_ref(), ordered_probe, true)?;
    }
    let graph_before_ep_passes = graph.clone();
    let ep_pass_nodes_before = graph.num_nodes();
    run_ep_scoped_passes(
        graph,
        weights,
        ep.as_ref(),
        model_path,
        preserve_single_opset,
    )?;
    if ep.handles_ep_context_in_custom_passes() {
        let model_dir = model_path
            .and_then(std::path::Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        let eps: [(nxrt_ep_api::EpId, &dyn ExecutionProvider); 1] =
            [(nxrt_ep_api::EpId(0), ep.as_ref())];
        crate::epcontext::load_ep_context_nodes(graph, model_dir, &eps)?;
    }
    let expanded =
        !exclusive && crate::hetero::legalize_declined_model_functions(graph, ep, limits)?;
    if exclusive || expanded {
        reject_unsupported_operators(graph, ep.as_ref(), ordered_probe, false)?;
    }
    let ep_pass_nodes_after = graph.num_nodes();
    // Capacity rewrites must see the stabilized EP graph and remain subject to coverage checks.
    rewrite_kv_capacity_appends(graph, ep.as_ref());
    let mut execution_provider_fallback_report = cuda_fallback_report(
        graph,
        ep.as_ref(),
        artifact_transaction.config(),
        ordered_probe,
        require_cuda,
    )?;
    let fallback_declines = execution_provider_fallback_report
        .as_ref()
        .map_or(0, |report| report.declines.len());
    if let Some(report) = &mut execution_provider_fallback_report {
        if ordered_probe {
            return Err(SessionError::OrderedProviderDeclined {
                reason: report.to_string(),
            });
        }
        if require_cuda {
            return Err(SessionError::HeterogeneousPlacementRequired {
                unsupported_nodes: report.to_string(),
            });
        }
        // Check for a newly mixed graph created by an EP pass before falling back.
        let cpu = resolve_cpu_fallback(fallback_ep)?;
        let hetero_providers = [
            crate::hetero::ProviderPlacement {
                ep: nxrt_ep_api::EpId(0),
                provider: Arc::clone(ep),
            },
            crate::hetero::ProviderPlacement {
                ep: nxrt_ep_api::EpId(1),
                provider: Arc::clone(&cpu),
            },
        ];
        crate::hetero::guard_heterogeneous_fallback(
            &graph_before_ep_passes,
            &hetero_providers,
            hetero_enabled,
            limits,
        )?;
        let cpu_artifact_config = Executor::resolve_artifact_config(cpu.as_ref(), instance_id)?;
        artifact_transaction.rebind(Arc::clone(&cpu), cpu_artifact_config)?;
        *graph = graph_before_ep_passes;
        *ep = cpu;
        run_ep_scoped_passes(
            graph,
            weights,
            ep.as_ref(),
            model_path,
            preserve_single_opset,
        )?;
        let mut assigned_ops = BTreeSet::new();
        report.assigned_node_count = collect_executable_ops(graph, &mut assigned_ops);
        report.assigned_ops = assigned_ops.into_iter().collect();
        eprintln!(
            "[onnx-genai-warning] {report}. Enable SessionRuntimePolicy::require_cuda to reject this fallback"
        );
    }
    if let Some(span) = placement_span.as_mut() {
        let mut assigned_ops = BTreeSet::new();
        let assigned_nodes = collect_executable_ops(graph, &mut assigned_ops);
        span.set_args(
            Args::new()
                .with("requested_provider", requested_provider.unwrap_or_default())
                .with("requested_device", requested_device.unwrap_or_default())
                .with("selected_provider", ep.name().to_string())
                .with(
                    "selected_device",
                    ep.device_type().trace_name().into_owned(),
                )
                .with("nodes_before", nodes_before_placement as u64)
                .with("nodes_after", graph.num_nodes() as u64)
                .with("ep_pass_nodes_before", ep_pass_nodes_before as u64)
                .with("ep_pass_nodes_after", ep_pass_nodes_after as u64)
                .with("assigned_nodes", assigned_nodes as u64)
                .with("assigned_op_classes", assigned_ops.len() as u64)
                .with("fallback_declines", fallback_declines as u64),
        );
    }
    drop(placement_span);
    Ok(execution_provider_fallback_report)
}
