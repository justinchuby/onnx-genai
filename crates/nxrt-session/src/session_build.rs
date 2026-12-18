//! Session composition over the selected executor.

use std::sync::Arc;

use nxrt_ep_api::{DeviceGraphSlot, DeviceType, ExecutionProvider};
use nxrt_ir::Graph;
#[cfg(test)]
use nxrt_ir::{Node, NodeId};
use nxrt_loader::WeightStore;
use nxrt_shape_inference::{InferenceRegistry, MergePolicy};

#[cfg(test)]
use crate::executor::NodeStateScope;
use crate::executor::{
    BuildEnvironment, ChildBuildRequest, ChildCompiler, Executor, FallbackRequest,
    SelectedBuildOptions, host_strings, prepare_execution, validate_cpu_fallback,
};
use crate::session_plan::SessionPlan;
use crate::{Result, SessionError};

#[path = "mixed_build.rs"]
mod mixed;

#[derive(Clone, Copy)]
struct BuildPlacement {
    require_cuda: bool,
    log_growing_symbols: bool,
    hetero_enabled: bool,
    ordered_probe: bool,
    preserve_single_opset: bool,
}

impl BuildPlacement {
    fn runtime_policy(self) -> crate::SessionRuntimePolicy {
        crate::SessionRuntimePolicy {
            require_cuda: self.require_cuda,
            log_growing_symbols: self.log_growing_symbols,
        }
    }
}

struct SessionBuildEnvironment {
    placement_mode: BuildPlacement,
    selected: BuildEnvironment,
}

pub(crate) fn child_compiler(policy: crate::SessionRuntimePolicy) -> ChildCompiler {
    ChildCompiler::new(move |request| mixed::compile_child(request, policy).map_err(policy_error))
}

fn policy_error(error: SessionError) -> nxrt_executor::RuntimeError {
    nxrt_executor::RuntimeError::Composition(Box::new(error))
}

fn new_cpu_provider() -> nxrt_executor::RuntimeResult<Arc<dyn ExecutionProvider>> {
    let mut ep = nxrt_ep_cpu::CpuExecutionProvider::new()?;
    ep.initialize(&Default::default())?;
    Ok(Arc::new(ep))
}

pub(crate) fn auto_detect_cpu_ep() -> Result<Arc<dyn ExecutionProvider>> {
    Ok(new_cpu_provider()?)
}

/// Shared standalone CPU execution context for callers that also need a
/// concrete CPU fallback or a provider for borrowed Host memory.
pub fn cpu_allocator() -> Arc<dyn ExecutionProvider> {
    static CPU: std::sync::OnceLock<Arc<dyn ExecutionProvider>> = std::sync::OnceLock::new();
    CPU.get_or_init(|| {
        let mut ep = nxrt_ep_cpu::CpuExecutionProvider::with_resources_and_backend(
            Default::default(),
            nxrt_ep_cpu::CpuBackend::detect(),
        );
        if let Err(error) = ep.initialize(&Default::default()) {
            eprintln!(
                "could not initialize the shared CPU execution context: {error}; check the configured CPU thread budget or supply an explicitly initialized provider"
            );
        }
        Arc::new(ep)
    })
    .clone()
}

fn resolve_cpu_fallback(
    configured: Option<&Arc<dyn ExecutionProvider>>,
) -> Result<Arc<dyn ExecutionProvider>> {
    match configured {
        Some(provider) => {
            validate_cpu_fallback(provider.as_ref())?;
            Ok(Arc::clone(provider))
        }
        None => auto_detect_cpu_ep(),
    }
}

#[cfg(test)]
fn heterogeneous_api_error_for_test() -> SessionError {
    SessionError::Internal(
        "this fixture requires a selected executor; use the session plan fixture for mixed placement".into(),
    )
}

/// Whether to opt into heterogeneous placement beyond CUDA graphs with
/// managed string operations (`ONNX_GENAI_HETERO`).
pub(super) fn hetero_placement_env_enabled() -> bool {
    match std::env::var("ONNX_GENAI_HETERO") {
        Ok(value) => matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on"
        ),
        Err(_) => false,
    }
}

fn needs_cuda_host_strings(graph: &Graph, ep: &dyn ExecutionProvider) -> bool {
    ep.device_type() == DeviceType::Cuda
        && (graph
            .nodes()
            .iter()
            .any(|(_, node)| host_strings::uses_managed_strings(graph, node))
            || host_strings::producerless_string_outputs(graph)
                .next()
                .is_some())
}

/// Count default-domain `Scan` nodes in a graph — the population
/// [`build_decode_inline_sibling`] compares before/after inlining to
/// decide whether a decode-inline plan is warranted.
fn default_domain_scan_count(graph: &Graph) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|(_, node)| node.is_default_domain() && node.op_type == "Scan")
        .count()
}

/// Compile a graph + weights into a runnable executor on the CPU EP.
#[cfg(test)]
pub(crate) fn build(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<Executor> {
    build_with_mode(
        graph,
        weights,
        ep,
        false,
        hetero_placement_env_enabled(),
        fallback_ep,
        execution_resources.clone(),
        limits,
    )
    .and_then(|plan| plan.into_selected(heterogeneous_api_error_for_test))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits, export constraints, and optional model path independently of execution resources."
)]
pub(crate) fn build_ordered(
    graph: Graph,
    weights: Arc<WeightStore>,
    providers: crate::ExecutionProviderOrder,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    runtime_policy: crate::SessionRuntimePolicy,
    preserve_single_opset: bool,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<std::path::PathBuf>,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    explicit_plan: Option<crate::hetero::HeterogeneousPlan>,
) -> Result<SessionPlan> {
    build_ordered_with_policy(
        graph,
        weights,
        providers,
        runtime_policy,
        hetero_placement_env_enabled(),
        preserve_single_opset,
        fallback_ep,
        execution_resources.clone(),
        limits,
        model_path,
        shared_weights,
        explicit_plan,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
#[cfg(test)]
pub(crate) fn build_ordered_with_mode(
    graph: Graph,
    weights: Arc<WeightStore>,
    providers: crate::ExecutionProviderOrder,
    require_cuda: bool,
    hetero_enabled: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    build_ordered_with_policy(
        graph,
        weights,
        providers,
        crate::SessionRuntimePolicy::default().with_require_cuda(require_cuda),
        hetero_enabled,
        false,
        fallback_ep,
        execution_resources,
        limits,
        None,
        None,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
fn build_ordered_with_policy(
    mut graph: Graph,
    weights: Arc<WeightStore>,
    providers: crate::ExecutionProviderOrder,
    runtime_policy: crate::SessionRuntimePolicy,
    hetero_enabled: bool,
    preserve_single_opset: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
    model_path: Option<std::path::PathBuf>,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
    explicit_plan: Option<crate::hetero::HeterogeneousPlan>,
) -> Result<SessionPlan> {
    use crate::hetero::{PlacementDecision, ProviderPlacement};
    use nxrt_ep_api::EpId;

    let require_cuda = runtime_policy.require_cuda;
    let log_growing_symbols = runtime_policy.log_growing_symbols;
    let crate::ExecutionProviderOrder {
        primary,
        additional,
    } = providers;

    // Honor an explicit PlacementPlanner assignment directly so hard
    // caller controls (require_exclusive, exclude_ep, pin_region, budget
    // spills) govern actual execution rather than being ignored.
    if let Some(plan) = explicit_plan {
        let slots: Vec<ProviderPlacement> = std::iter::once(Arc::clone(&primary))
            .chain(additional.iter().cloned())
            .enumerate()
            .map(|(idx, provider)| ProviderPlacement {
                ep: EpId(idx as u32),
                provider,
            })
            .collect();
        let distinct: std::collections::BTreeSet<EpId> =
            plan.node_placement.values().copied().collect();
        if distinct.len() <= 1 {
            let target_ep = distinct.into_iter().next().unwrap_or(EpId(0));
            let chosen = slots
                .iter()
                .find(|s| s.ep == target_ep)
                .map(|s| Arc::clone(&s.provider))
                .ok_or_else(|| {
                    SessionError::Internal(format!(
                        "PlacementPlan selected unknown EpId({}); ensure candidate order matches ExecutionProviderOrder",
                        target_ep.0
                    ))
                })?;
            let effective_graph = plan.legalized_graph.as_deref().cloned().unwrap_or(graph);
            return build_selected_for_session(
                effective_graph,
                weights,
                chosen,
                BuildPlacement {
                    require_cuda,
                    log_growing_symbols,
                    hetero_enabled: false,
                    ordered_probe: false,
                    preserve_single_opset,
                },
                BuildEnvironment {
                    load_limits: *limits,
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            )
            .map(SessionPlan::Selected);
        }
        let effective_graph = plan.legalized_graph.as_deref().unwrap_or(&graph);
        crate::hetero::validate_execution_subset(effective_graph)?;
        let cpu = match slots
            .iter()
            .find(|s| s.provider.device_type() == DeviceType::Cpu)
        {
            Some(slot) => Arc::clone(&slot.provider),
            None => resolve_cpu_fallback(fallback_ep.as_ref())?,
        };
        return mixed::build(
            plan,
            &graph,
            &weights,
            &slots,
            &cpu,
            execution_resources,
            log_growing_symbols,
            limits,
            shared_weights,
        );
    }
    if !additional.is_empty() && require_cuda && primary.device_type() != DeviceType::Cuda {
        return Err(SessionError::ExecutionProviderUnavailable(format!(
            "SessionRuntimePolicy::require_cuda requires a CUDA primary in the ordered provider list; '{}' is bound to {:?}. Configure CUDA first or disable require_cuda",
            primary.name(),
            primary.device_id(),
        )));
    }
    if primary.requires_exclusive_graph_claim() && !additional.is_empty() {
        return Err(SessionError::ExecutionProviderUnavailable(format!(
            "provider '{}' requires exclusive graph ownership; select it as the only execution provider",
            primary.name()
        )));
    }
    if additional.is_empty() || require_cuda {
        return mixed::build_with_placement(
            graph,
            weights,
            primary,
            SessionBuildEnvironment {
                placement_mode: BuildPlacement {
                    require_cuda,
                    log_growing_symbols,
                    hetero_enabled,
                    ordered_probe: false,
                    preserve_single_opset,
                },
                selected: BuildEnvironment {
                    load_limits: *limits,
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            },
        );
    }
    // Compiled EPContext artifacts are restored specifically on the primary
    // and cannot enter the ordered or heterogeneous placement paths.
    if nxrt_loader::ep_context_nodes(&graph).next().is_some() {
        return mixed::build_with_placement(
            graph,
            weights,
            primary,
            SessionBuildEnvironment {
                placement_mode: BuildPlacement {
                    require_cuda: false,
                    log_growing_symbols,
                    hetero_enabled: false,
                    ordered_probe: false,
                    preserve_single_opset,
                },
                selected: BuildEnvironment {
                    load_limits: *limits,
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            },
        );
    }
    if let Some(fallback) = &fallback_ep {
        validate_cpu_fallback(fallback.as_ref())?;
    }
    prepare_execution(&mut graph)?;
    let mut primary_decline = None;
    for (index, ep) in std::iter::once(&primary).chain(&additional).enumerate() {
        match build_selected_for_session(
            graph.clone(),
            Arc::clone(&weights),
            Arc::clone(ep),
            BuildPlacement {
                require_cuda: false,
                log_growing_symbols,
                hetero_enabled: false,
                ordered_probe: true,
                preserve_single_opset,
            },
            BuildEnvironment {
                load_limits: *limits,
                fallback_ep: fallback_ep.clone(),
                node_state_scope: None,
                execution_resources: execution_resources.clone(),
                model_path: model_path.clone(),
                shared_weights: shared_weights.clone(),
            },
        ) {
            Ok(exec) => return Ok(SessionPlan::Selected(exec)),
            Err(error @ SessionError::OrderedProviderDeclined { .. }) => {
                if index == 0 {
                    primary_decline = Some(error);
                }
            }
            Err(error) => return Err(error),
        }
    }

    // Whole-graph coverage and partition eligibility are independent.
    // Keep managed strings on the existing primary/host placement path.
    let split_eligible = match crate::hetero::validate_top_level_tensor_graph(&graph) {
        Ok(()) => true,
        Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => false,
        Err(error) => return Err(error),
    };
    if split_eligible && needs_cuda_host_strings(&graph, primary.as_ref()) {
        return mixed::build_with_placement(
            graph,
            weights,
            primary,
            SessionBuildEnvironment {
                placement_mode: BuildPlacement {
                    require_cuda: false,
                    log_growing_symbols,
                    hetero_enabled,
                    ordered_probe: false,
                    preserve_single_opset,
                },
                selected: BuildEnvironment {
                    load_limits: *limits,
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            },
        );
    }
    if split_eligible && hetero_enabled {
        let cpu = resolve_cpu_fallback(fallback_ep.as_ref())?;
        let slots = std::iter::once(Arc::clone(&primary))
            .chain(additional)
            .chain(std::iter::once(Arc::clone(&cpu)))
            .zip(0_u32..)
            .map(|(provider, id)| ProviderPlacement {
                ep: EpId(id),
                provider,
            })
            .collect::<Vec<_>>();
        let mixed = match crate::hetero::classify_ordered_mixed_placement(&graph, &slots, limits) {
            Ok(PlacementDecision::Heterogeneous(plan))
                if plan.transfers.iter().all(|transfer| {
                    (transfer.from.is_host_accessible() && transfer.to.is_host_accessible())
                        || transfer.from.device_type == DeviceType::Cpu
                        || transfer.to.device_type == DeviceType::Cpu
                }) =>
            {
                mixed::build(
                    *plan,
                    &graph,
                    &weights,
                    &slots,
                    &cpu,
                    execution_resources.clone(),
                    log_growing_symbols,
                    limits,
                    shared_weights.clone(),
                )
                .map(Some)
            }
            Ok(_) => Ok(None),
            Err(error) => Err(error),
        };
        match mixed {
            Ok(Some(exec)) => return Ok(exec),
            Ok(None) | Err(SessionError::HeterogeneousExecutionUnsupported { .. }) => {}
            Err(error) => return Err(error),
        }
    }

    if primary.device_type() == DeviceType::Cuda {
        // Preserve the legacy CUDA placement report on whole-session fallback.
        // Going directly to the single executor also avoids the automatic
        // host-string split for graphs known to be outside the split subset.
        build_selected_for_session(
            graph,
            weights,
            primary,
            BuildPlacement {
                require_cuda: false,
                log_growing_symbols,
                hetero_enabled: false,
                ordered_probe: false,
                preserve_single_opset,
            },
            BuildEnvironment {
                load_limits: *limits,
                fallback_ep,
                node_state_scope: None,
                execution_resources,
                model_path,
                shared_weights,
            },
        )
        .map(SessionPlan::Selected)
    } else if let Some(cpu) = fallback_ep {
        mixed::build_with_placement(
            graph,
            weights,
            cpu,
            SessionBuildEnvironment {
                placement_mode: BuildPlacement {
                    require_cuda: false,
                    log_growing_symbols,
                    hetero_enabled: false,
                    ordered_probe: false,
                    preserve_single_opset,
                },
                selected: BuildEnvironment {
                    load_limits: *limits,
                    fallback_ep: None,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            },
        )
    } else {
        Err(primary_decline.ok_or_else(|| {
            SessionError::Internal("ordered placement did not record the primary decline".into())
        })?)
    }
}

#[cfg(test)]
pub(crate) fn build_with_heterogeneous_enabled(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    execution_resources: Option<std::sync::Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    build_with_mode(
        graph,
        weights,
        ep,
        false,
        true,
        None,
        execution_resources.clone(),
        limits,
    )
}

#[cfg(test)]
pub(crate) fn build_logical_child_with_heterogeneous_enabled(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<(SessionPlan, Result<()>)> {
    let mut parent = Graph::new();
    parent.set_opset_imports(graph.opset_imports().clone());
    let owner = parent.insert_node(Node::new(NodeId(0), "If", vec![], vec![]));
    let key = (owner, "then_branch".into());
    parent.set_subgraph(owner, "then_branch", graph.clone());
    let parent_scope = NodeStateScope::root(&parent, Arc::clone(&ep));
    let child_scope = parent_scope.child(&key)?;
    let exec = mixed::build_child(
        ChildBuildRequest {
            graph,
            weights,
            ep,
            fallback_ep: None,
            node_state_scope: child_scope,
            execution_resources: None,
            load_limits: *limits,
        },
        crate::SessionRuntimePolicy::default(),
        true,
    )?;
    let inventory = parent_scope.visit_live(&mut |_, _| {
        panic!("a partially admitted provider inventory must not lend a node state");
    });
    Ok((exec, inventory.map_err(Into::into)))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
pub(crate) fn build_with_policy_and_mode(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    runtime_policy: crate::SessionRuntimePolicy,
    hetero_enabled: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    build_with_policy_and_mode_and_shared_weights(
        graph,
        weights,
        ep,
        runtime_policy,
        hetero_enabled,
        fallback_ep,
        execution_resources,
        limits,
        None,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits and optional shared-weight session guard independently of execution resources."
)]
pub(crate) fn build_with_policy_and_mode_and_shared_weights(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    runtime_policy: crate::SessionRuntimePolicy,
    hetero_enabled: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
    shared_weights: Option<Arc<nxrt_ep_api::SharedWeightSessionGuard>>,
) -> Result<SessionPlan> {
    mixed::build_with_placement(
        graph,
        weights,
        ep,
        SessionBuildEnvironment {
            placement_mode: BuildPlacement {
                require_cuda: runtime_policy.require_cuda,
                log_growing_symbols: runtime_policy.log_growing_symbols,
                hetero_enabled,
                ordered_probe: false,
                preserve_single_opset: false,
            },
            selected: BuildEnvironment {
                load_limits: *limits,
                fallback_ep,
                node_state_scope: None,
                execution_resources,
                model_path: None,
                shared_weights,
            },
        },
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "Cold construction carries immutable load limits independently of execution resources."
)]
#[cfg(test)]
pub(crate) fn build_with_mode(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    require_cuda: bool,
    hetero_enabled: bool,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<nxrt_ep_api::resources::ExecutionResources>>,
    limits: &nxrt_loader::OnnxLoadLimits,
) -> Result<SessionPlan> {
    build_with_policy_and_mode(
        graph,
        weights,
        ep,
        crate::SessionRuntimePolicy::default().with_require_cuda(require_cuda),
        hetero_enabled,
        fallback_ep,
        execution_resources,
        limits,
    )
}

fn build_selected_for_session(
    graph: Graph,
    weights: Arc<WeightStore>,
    ep: Arc<dyn ExecutionProvider>,
    placement: BuildPlacement,
    environment: BuildEnvironment,
) -> Result<Executor> {
    Ok(Executor::build_selected(
        graph,
        weights,
        ep,
        environment,
        SelectedBuildOptions {
            require_cuda: placement.require_cuda,
            ordered_probe: placement.ordered_probe,
            preserve_single_opset: placement.preserve_single_opset,
            log_growing_symbols: placement.log_growing_symbols,
            child_compiler: child_compiler(placement.runtime_policy()),
            default_host_provider: Some(new_cpu_provider),
        },
        |request| mixed::authorize_cuda_fallback(request, placement).map_err(policy_error),
    )?)
}

/// Build the decode-specialized *inlined-body* sibling of this executor
/// (Inc-1b PR-2, `cohaagen-27b-inc1b-design.md` §1). Runs
/// [`inline_single_trip_scan_bodies`](nxrt_ir::inline_single_trip_scan_bodies)
/// over this executor's graph, re-resolves interior shapes with Permissive
/// inference (exactly as `ChildExecutor::compile` does), and builds a second
/// [`Executor`] that **shares this executor's `Arc<WeightStore>` and
/// `Arc<dyn ExecutionProvider>`** — the multi-plan/shared-weights pattern.
///
/// Returns `Ok(None)` when the graph has no single-trip-eligible recurrent
/// `Scan` (a dense / non-hybrid decoder), so the caller keeps today's Scan
/// child-session path unchanged. The prefill/main executor is left
/// **byte-identical** — this is a separate, additive plan.
///
/// The returned sibling runs **eager** (capture is out of scope for PR-2);
/// letting the inlined body fold into the captured graph is PR-3.
pub(crate) fn build_decode_inline_sibling(
    plan: &SessionPlan,
    runtime_policy: crate::SessionRuntimePolicy,
    storage: Option<&crate::SiblingStoragePolicy>,
) -> Result<Option<crate::sibling_storage::OwnedSibling>> {
    let scans_before = default_domain_scan_count(plan.graph());
    if scans_before == 0 {
        return Ok(None);
    }
    let graph = nxrt_ir::inline_single_trip_scan_bodies(plan.graph());
    // The transform is a structural no-op unless it actually lowered an
    // eligible Scan; if nothing changed there is no decode-inline plan to
    // build (the model is not on the hybrid single-trip Scan path).
    if default_domain_scan_count(&graph) >= scans_before {
        return Ok(None);
    }

    build_funded_sibling(plan.core(), graph, runtime_policy, storage).map(Some)
}

/// Build a verify-dedicated sibling executor for native MTP self-speculative
/// decode. Structurally identical to the main executor (same graph), but with
/// its **own** interior device-buffer arena (`buffers`/`buffer_shapes`) so the
/// fixed M=k+1 verify forward's JIT-sized interior scratch is never resized by
/// the interleaved M=1 base decode running on the main executor — the exact
/// clobber that made the shared-arena verify capture decline (interior
/// `Slice` sized `[1,1]` by the M=1 decode vs the `[1,2]` the M=2 verify
/// needs). Shares ONLY the immutable `Arc<WeightStore>` and
/// `Arc<dyn ExecutionProvider>` with the main executor, so a verify step
/// routed here binds the identical persistent **external** state buffers (KV
/// cache, recurrent/conv state, embeds) supplied through the caller's
/// `bindings`, while its **interior** scratch stays private and fixed at the
/// M=k+1 shape across every replay. Drives the [`DeviceGraphSlot::Verify`]
/// slot so its captured M=k+1 graph is independent of the main executor's
/// `Primary` M=1 decode graph (both coexist on the shared EP and each replays
/// by shape key). No graph transform is applied: unlike the decode-inline
/// sibling this is a plain structural clone, so it is available for **any**
/// model with recurrent state (including artifacts whose recurrent `Scan` is
/// not single-trip-inlineable).
pub(crate) fn build_verify_sibling(
    plan: &SessionPlan,
    runtime_policy: crate::SessionRuntimePolicy,
    storage: Option<&crate::SiblingStoragePolicy>,
) -> Result<crate::sibling_storage::OwnedSibling> {
    let mut sibling =
        build_funded_sibling(plan.core(), plan.graph().clone(), runtime_policy, storage)?;
    sibling.core_mut().set_graph_slot(DeviceGraphSlot::Verify)?;
    // Verify replays keep using the StepScoped workspace address captured
    // at M=k+1, even while M=1 decode borrows the provider's shared arena.
    sibling.core_mut().set_pin_workspace_lane(true);
    Ok(sibling)
}

fn build_funded_sibling(
    selected: &Executor,
    mut graph: Graph,
    runtime_policy: crate::SessionRuntimePolicy,
    storage: Option<&crate::SiblingStoragePolicy>,
) -> Result<crate::sibling_storage::OwnedSibling> {
    // Re-resolve cloned and remapped interior values before bootstrapping a new arena.
    let registry = InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    registry.infer_graph(&mut graph, &opset_imports, MergePolicy::Permissive)?;
    let policy = crate::SiblingStoragePolicy::resolve(
        storage,
        selected.provider().as_ref(),
        selected.fallback_provider().map(Arc::as_ref),
    )?;
    let header = policy.reserve()?;
    let sibling = build_with_policy_and_mode(
        graph,
        Arc::clone(selected.weights()),
        Arc::clone(selected.provider()),
        runtime_policy,
        hetero_placement_env_enabled(),
        selected.fallback_provider().cloned(),
        selected.execution_resources().cloned(),
        &selected.load_limits(),
    )?;
    Ok(crate::sibling_storage::OwnedSibling::new(sibling, header))
}
