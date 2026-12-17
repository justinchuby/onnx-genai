use super::platform::{resolve_cpu_fallback, validate_cpu_fallback};
use super::*;

struct NameIndexes {
    input_index: HashMap<String, ValueId>,
    output_index: HashMap<String, ValueId>,
    required_inputs: Vec<ValueId>,
    name_index: HashMap<String, ValueId>,
}

pub(crate) fn prepare_execution(graph: &mut Graph) -> Result<()> {
    ensure_execution_supported(graph)?;
    onnx_runtime_loader::prepare_graph_for_execution(graph)?;
    Ok(())
}

pub(crate) fn ensure_execution_supported(graph: &Graph) -> Result<()> {
    if !graph.sparse_initializers().is_empty() {
        return Err(SessionError::UnsupportedModel {
            reason: format!(
                "{} sparse initializer(s) are present; convert them to dense TensorProto initializers before creating a session",
                graph.sparse_initializers().len()
            ),
        });
    }
    Ok(())
}

fn ensure_provider_supports_initializer_defaults(
    graph: &Graph,
    ep: &dyn ExecutionProvider,
) -> Result<()> {
    if let Some(input) = graph.overridable_initializer_inputs().next()
        && !ep.supports_overridable_initializer_inputs()
    {
        let name = graph
            .value(input)
            .name
            .clone()
            .unwrap_or_else(|| format!("value#{}", input.0));
        return Err(SessionError::UnsupportedModel {
            reason: format!(
                "provider '{}' does not declare overridable initializer input support for '{name}'; select a provider implementing mutable parameter defaults (the native CPU leaf executor supports this), or export immutable initializers",
                ep.name()
            ),
        });
    }
    Ok(())
}

/// Count default-domain `Scan` nodes in a graph — the population
/// [`Executor::build_decode_inline_sibling`] compares before/after inlining to
/// decide whether a decode-inline plan is warranted.
fn default_domain_scan_count(graph: &Graph) -> usize {
    graph
        .nodes()
        .iter()
        .filter(|(_, node)| node.is_default_domain() && node.op_type == "Scan")
        .count()
}

pub(super) struct WeightStoreInitializerResolver<T>(pub(super) T);

impl<T: std::borrow::Borrow<WeightStore> + Send + Sync> InitializerResolver
    for WeightStoreInitializerResolver<T>
{
    fn retained_bytes(
        &self,
        weight: &onnx_runtime_ir::WeightRef,
    ) -> Option<onnx_runtime_ir::TensorBytes> {
        self.0.borrow().retained_bytes(weight)
    }
    fn bytes<'a>(&'a self, weight: &'a onnx_runtime_ir::WeightRef) -> Option<&'a [u8]> {
        self.0.borrow().bytes(weight)
    }
}

pub(super) fn run_ep_scoped_passes(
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
        onnx_runtime_ir::graph_rewrite::PassContext::new().with_initializer_resolver(resolver);
    if let Some(path) = model_path {
        context = context.with_model_path(path);
    }
    if preserve_single_opset && crate::reject_mixed_versions_for_ep_context_export(graph).is_ok() {
        for pass in passes {
            let snapshot = graph.clone();
            onnx_runtime_optimizer::run_passes(graph, &[pass], &context)?;
            if crate::reject_mixed_versions_for_ep_context_export(graph).is_err() {
                *graph = snapshot;
            }
        }
    } else {
        onnx_runtime_optimizer::run_passes(graph, &passes, &context)?;
    }

    // Best-effort shape refresh: the passes may have rewritten nodes whose
    // output shapes downstream reads. A *data-dependent* invalidity (e.g. a
    // `Slice` with step 0) is the runtime kernel's contract to reject, not a
    // load-time error — before EP passes existed this re-inference did not run,
    // so the graph built and the actionable diagnostic surfaced at `run`.
    // Re-infer on a clone and adopt the refreshed shapes only on success so such
    // a failure neither aborts the build nor leaves the graph partially updated;
    // the executor's own resolution still validates shapes at run time.
    let registry = InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    let mut refreshed = graph.clone();
    if registry
        .infer_graph(&mut refreshed, &opset_imports, MergePolicy::Permissive)
        .is_ok()
    {
        *graph = refreshed;
        onnx_runtime_loader::validate_split_to_sequence_nodes(graph)?;
    }
    Ok(())
}

/// The S3 capacity-emission gate: rewrite every KV-cache-growth `Concat` the
/// mask-cone classifier proves safe
/// ([`geometry::kv_capacity_write_eligible_concats`]) into the
/// CUDA-graph-capture-safe `pkg.nxrt._private::KvCacheCapacityAppend` op, so a
/// decomposed-attention decode step becomes capture/replay-eligible instead of
/// being permanently pinned to `captures == 0` — see that function's doc
/// comment, and [`geometry::KV_CAPACITY_APPEND_OP`], for the full derivation
/// of why a plain `Concat`'s own launch geometry cannot survive a captured
/// replay while this op's can (it reads its one legitimately varying quantity,
/// the destination row, from `position_ids`'s *device memory contents* at
/// execute time instead of baking it into host launch parameters).
///
/// This is a **capability-gated structural rewrite, not a model allowlist**:
/// every candidate is re-checked against `ep.supports_op` individually before
/// it fires, so an EP that has not registered the op (every EP but CUDA
/// today — the CPU EP, or a future EP that never adds the kernel) leaves the
/// original growing `Concat` completely untouched, exactly as correct as it
/// was before this pass existed. Nothing here inspects a model name, op
/// count, or shape beyond what the classifier itself already requires.
///
/// Returns whether any rewrite fired, purely for the caller's bookkeeping (no
/// caller currently branches on it, but it keeps this pass's contract
/// explicit and testable in isolation).
pub(super) fn rewrite_kv_capacity_appends(graph: &mut Graph, ep: &dyn ExecutionProvider) -> bool {
    // `position_ids` is the load-bearing per-step signal the new op's kernel
    // reads at execute time; a graph with no such input (e.g. an encoder, or
    // any export that never threads position ids to begin with) has nothing
    // for the rewrite to bind, so bail before even running the classifier.
    let Some(position_ids) = graph
        .inputs()
        .iter()
        .copied()
        .find(|&value| graph.value(value).name.as_deref() == Some("position_ids"))
    else {
        return false;
    };

    let mut eligible: Vec<NodeId> = kv_capacity_write_eligible_concats(graph)
        .into_iter()
        .collect();
    if eligible.is_empty() {
        return false;
    }
    // Deterministic order: `HashSet` iteration order is not stable, and this
    // pass's effect (which nodes end up rewritten) must not depend on hash
    // seed noise.
    eligible.sort_by_key(|id| id.0);

    // The op's registered version (see `onnx-runtime-shape-inference`'s
    // `custom_ops::kv_cache_capacity_append` registration and the CUDA kernel
    // factory's `OpKey`). Queried as a literal rather than via
    // `effective_opset`, since `pkg.nxrt._private` may not yet be a graph opset-import
    // for a decomposed-attention export that uses no other `pkg.nxrt._private` op —
    // exactly the case this rewrite exists to upgrade.
    const KV_CAPACITY_APPEND_OPSET: u64 = 1;

    let mut rewritten = false;
    for node_id in eligible {
        let node = graph.node(node_id);
        // The classifier's `is_kv_cache_growth_concat` also matches an
        // *already*-rewritten node (so the mask-cone walk keeps recognizing
        // its own output across re-placement); skip those here; there is
        // nothing left for this pass to do to them.
        if !(node.is_default_domain() && node.op_type == "Concat") {
            continue;
        }
        // A KV-growth append is always binary: `Concat(past, current)`. A
        // node that structurally matched but is not exactly this shape is not
        // one this rewrite understands; leave it as an ordinary Concat.
        if node.inputs().len() != 2 {
            continue;
        }
        let (Some(past), Some(current)) = (node.inputs()[0], node.inputs()[1]) else {
            continue;
        };
        let Some(present) = node.outputs()[0] else {
            continue;
        };

        // The eligibility classifier proves the *value provenance* of this
        // `Concat`'s output is safe (it structurally reaches a proven-safe
        // sink) -- it says nothing about which axis the concatenation grows
        // on. The new op's kernel and `unsupported_reason` both hardcode that
        // the growth axis is index 2 of a `[batch, heads, seq, head_dim]`
        // physical layout; a `Concat` that structurally matched but grows on
        // a different axis is not something this rewrite understands, and
        // rewriting it anyway would silently write into the wrong physical
        // dimension rather than fail loudly (the batch/heads/head_dim
        // cross-shape checks in `unsupported_reason` only catch this
        // incidentally, and only when every other axis happens to be
        // statically known and distinct). Read the source `Concat`'s
        // mandatory `axis` attribute, normalize a negative index against
        // `past`'s rank, and decline unless it resolves to exactly axis 2 of
        // a rank-4 tensor -- leaving the original `Concat`, which is
        // axis-generic, untouched.
        let past_rank = graph.value(past).shape().len();
        let normalized_axis = node
            .attr("axis")
            .and_then(Attribute::as_int)
            .and_then(|axis| {
                let axis = if axis < 0 {
                    axis + past_rank as i64
                } else {
                    axis
                };
                usize::try_from(axis).ok()
            });
        if past_rank != 4 || normalized_axis != Some(2) {
            continue;
        }

        let mut candidate = Node::new(
            node_id,
            KV_CAPACITY_APPEND_OP,
            vec![Some(past), Some(current), Some(position_ids)],
            vec![present],
        );
        candidate.set_domain(KV_CAPACITY_APPEND_DOMAIN);

        let shapes = [past, current, position_ids].map(|value| graph.value(value).shape().to_vec());
        let dtypes = [past, current, position_ids].map(|value| graph.value(value).dtype());
        let layouts = vec![TensorLayout::contiguous(); shapes.len()];
        if !ep
            .supports_op(
                &candidate,
                KV_CAPACITY_APPEND_OPSET,
                &shapes,
                &dtypes,
                &layouts,
            )
            .is_supported()
        {
            // No kernel for this op on the current EP (e.g. CPU): leave the
            // original Concat exactly as it was.
            continue;
        }

        graph.replace_node(node_id, candidate);
        graph.ensure_opset_import(KV_CAPACITY_APPEND_DOMAIN, KV_CAPACITY_APPEND_OPSET);
        rewritten = true;
    }

    if rewritten {
        debug_assert!(
            graph.validate().is_ok(),
            "rewrite_kv_capacity_appends produced an invalid graph: {:?}",
            graph.validate().err()
        );
    }
    rewritten
}

pub(super) fn validate_if_branch_outputs(graph: &Graph, node: &Node) -> Result<()> {
    let Some(then_branch) = graph.subgraphs().get(&(node.id(), "then_branch".into())) else {
        return Ok(());
    };
    let Some(else_branch) = graph.subgraphs().get(&(node.id(), "else_branch".into())) else {
        return Ok(());
    };

    if then_branch.outputs().len() != else_branch.outputs().len() {
        return Err(SessionError::ControlFlow {
            op: "If".to_string(),
            reason: format!(
                "branches declare different output counts: then_branch has {}, \
                 else_branch has {}",
                then_branch.outputs().len(),
                else_branch.outputs().len()
            ),
        });
    }
    if then_branch.outputs().len() != node.outputs().len() {
        return Err(SessionError::ControlFlow {
            op: "If".to_string(),
            reason: format!(
                "node declares {} output(s), but each branch declares {}",
                node.outputs().len(),
                then_branch.outputs().len()
            ),
        });
    }
    for (index, (&then_output, &else_output)) in then_branch
        .outputs()
        .iter()
        .zip(else_branch.outputs())
        .enumerate()
    {
        if then_branch.value_type_is_known(then_output)
            && else_branch.value_type_is_known(else_output)
        {
            let then_dtype = then_branch.value(then_output).dtype();
            let else_dtype = else_branch.value(else_output).dtype();
            if then_dtype != else_dtype {
                return Err(SessionError::ControlFlow {
                    op: "If".to_string(),
                    reason: format!(
                        "branches declare different dtypes for output {index}: \
                         then_branch is {then_dtype:?}, else_branch is {else_dtype:?}"
                    ),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn validate_control_flow_signatures(graph: &Graph) -> Result<()> {
    // ONNX control-flow formals receive actual node inputs. In modern IR
    // they cannot also have initializer defaults; lexical captures are
    // separate values and remain supported. Custom graph attributes retain
    // their operator-defined signatures.
    for ((owner, attribute), body) in graph.subgraphs() {
        let node = graph.nodes().get(*owner).ok_or_else(|| SessionError::Internal(format!("subgraph '{attribute}' refers to missing node #{}; rebuild the graph's control-flow ownership before creating a session", owner.0)))?;
        if node.is_default_domain()
            && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
            && let Some(input) = body.overridable_initializer_inputs().next()
        {
            let name = body
                .value(input)
                .name
                .clone()
                .unwrap_or_else(|| format!("value#{}", input.0));
            return Err(SessionError::ControlFlow {
                op: node.op_type.clone(),
                reason: format!(
                    "node #{} subgraph '{attribute}' formal input '{name}' is also an initializer default; ONNX IR >= 4 forbids initializer defaults on these control-flow formals; remove this initializer and pass its value as a node input instead",
                    node.id().0
                ),
            });
        }
    }
    for (_, node) in graph.nodes().iter() {
        if node.op_type == "If" && matches!(node.domain(), "" | "ai.onnx") {
            validate_if_branch_outputs(graph, node)?;
        }
    }
    for subgraph in graph.subgraphs().values() {
        validate_control_flow_signatures(subgraph)?;
    }
    Ok(())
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
            .any(|(_, node)| super::host_strings::uses_managed_strings(graph, node))
            || super::host_strings::producerless_string_outputs(graph)
                .next()
                .is_some())
}

/// Reject operators no execution provider can run, before EP optimizer passes
/// run. An optimizer pass's postcondition validation walks the whole graph and
/// would otherwise surface a less actionable structural error (e.g. an
/// opset-import invariant) instead of the actionable unsupported-operator
/// diagnostic callers rely on.
///
/// A CUDA graph may legitimately delegate unsupported nodes to a CPU fallback
/// (see [`cuda_fallback_report`]), so an unsupported op is not fatal there; the
/// check is limited to the terminal (non-CUDA) EP. Only nodes with fully static
/// declared input shapes are pre-validated: a symbolic/data-dependent shape is
/// resolved and validated at run time, so pre-checking a contrib op whose
/// support is shape-conditional would change behavior for valid graphs.
/// An explicit ordered probe also checks symbolic shapes and unclaimed
/// control-flow bodies, since declining after execution starts is too late.
fn reject_unsupported_operators(
    graph: &Graph,
    ep: &dyn ExecutionProvider,
    ordered_probe: bool,
    defer_model_functions: bool,
) -> Result<()> {
    if ep.device_type() == DeviceType::Cuda {
        return Ok(());
    }
    check_operator_coverage(
        graph,
        graph,
        ep,
        ordered_probe,
        "graph",
        defer_model_functions,
    )
}

fn check_operator_coverage(
    graph: &Graph,
    opset_graph: &Graph,
    ep: &dyn ExecutionProvider,
    ordered_probe: bool,
    scope: &str,
    defer_model_functions: bool,
) -> Result<()> {
    let graph_claims = onnx_runtime_ep_api::GraphKernelClaims::query(ep, graph)?;
    for (node_id, node) in graph.nodes().iter() {
        if ordered_probe
            && !ep.device_id().is_host_accessible()
            && super::host_strings::uses_managed_strings(graph, node)
        {
            return Err(SessionError::OrderedProviderDeclined {
                reason: format!(
                    "provider '{}' declined {}: {}",
                    ep.name(),
                    format_node_identity(scope, node_id, node),
                    super::host_strings::MANAGED_STRING_DEVICE_DECLINE
                ),
            });
        }
        if graph_claims.contains(node_id)
            || onnx_runtime_loader::is_ep_context_op(&node.op_type, node.domain())
            || is_control_flow_op(&node.op_type, node.domain())
            || is_container_op(&node.op_type, node.domain())
        {
            continue;
        }

        let shapes = node
            .inputs()
            .iter()
            .map(|input| {
                input
                    .map(|value| graph.value(value).shape().to_vec())
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>();
        // Defer nodes with any non-static declared input shape to the run-time
        // kernel gate, which sees concrete shapes.
        if !ordered_probe && !shapes.iter().all(|shape| as_static_shape(shape).is_some()) {
            continue;
        }
        let input_dtypes = node
            .inputs()
            .iter()
            .map(|input| {
                input
                    .map(|value| graph.value(value).dtype())
                    .unwrap_or(DataType::Undefined)
            })
            .collect::<Vec<_>>();
        let layouts = vec![TensorLayout::contiguous(); shapes.len()];
        let opset = effective_opset(opset_graph, node);
        if defer_model_functions {
            let key = onnx_runtime_ir::ModelFunctionKey::from_node(node);
            if graph
                .model_functions
                .get(&key)
                .or_else(|| opset_graph.model_functions.get(&key))
                .is_some_and(|function| {
                    let has_local_calls = onnx_runtime_ir::function_has_local_calls(
                        &function.declaration,
                        |domain, name, overload| {
                            let key =
                                onnx_runtime_ir::ModelFunctionKey::new(domain, name, overload);
                            graph.model_functions.contains_key(&key)
                                || opset_graph.model_functions.contains_key(&key)
                        },
                    );
                    ep.retains_model_function(
                        node,
                        opset,
                        &input_dtypes,
                        &function.declaration,
                        has_local_calls,
                    )
                })
            {
                continue;
            }
        }
        if let KernelMatch::Unsupported { reason } =
            ep.supports_op(node, opset, &shapes, &input_dtypes, &layouts)
        {
            let error = SessionError::unsupported_op(node, node_id, opset, ep.name(), reason);
            return Err(if ordered_probe {
                SessionError::OrderedProviderDeclined {
                    reason: format!("{scope}: {error}"),
                }
            } else {
                error
            });
        }
    }
    if ordered_probe {
        if !ep.device_id().is_host_accessible()
            && let Some(id) = super::host_strings::producerless_string_outputs(graph).next()
        {
            return Err(SessionError::OrderedProviderDeclined {
                reason: format!(
                    "provider '{}' declined {scope} output '{}' (value#{}): {}",
                    ep.name(),
                    graph.value(id).name.as_deref().unwrap_or("<unnamed>"),
                    id.0,
                    super::host_strings::MANAGED_STRING_DEVICE_DECLINE
                ),
            });
        }
        // A graph-backed claim owns its entire region; its child graphs do
        // not dispatch through this provider's per-op kernels.
        for ((node_id, attribute), subgraph) in graph.subgraphs() {
            if !graph_claims.contains(*node_id) {
                check_operator_coverage(
                    subgraph,
                    opset_graph,
                    ep,
                    true,
                    &format!("{scope}/node#{}/{attribute}", node_id.0),
                    defer_model_functions,
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn cuda_fallback_report(
    graph: &Graph,
    ep: &dyn ExecutionProvider,
    artifact_config: ExecutorArtifactConfig,
    ordered_probe: bool,
    require_cuda: bool,
) -> Result<Option<ExecutionProviderFallbackReport>> {
    if ep.device_type() != DeviceType::Cuda {
        return Ok(None);
    }

    let mut issues = Vec::new();
    collect_cuda_coverage_issues(
        graph,
        graph,
        ep,
        artifact_config,
        "graph",
        &mut issues,
        ordered_probe,
        require_cuda,
    )?;
    if issues.is_empty() {
        return Ok(None);
    }

    let mut assigned_ops = BTreeSet::new();
    let assigned_node_count = collect_executable_ops(graph, &mut assigned_ops);
    Ok(Some(ExecutionProviderFallbackReport {
        requested_provider: ep.name().to_string(),
        fallback_provider: "cpu_ep".to_string(),
        assigned_node_count,
        assigned_ops: assigned_ops.into_iter().collect(),
        declines: issues,
    }))
}

pub(super) fn collect_executable_ops(graph: &Graph, ops: &mut BTreeSet<String>) -> usize {
    let mut count = 0;
    for (_, node) in graph.nodes().iter() {
        if !onnx_runtime_loader::is_ep_context_op(&node.op_type, node.domain()) {
            count += 1;
            ops.insert(format!("{}::{}", canonical_domain(node), node.op_type));
        }
    }
    for subgraph in graph.subgraphs().values() {
        count += collect_executable_ops(subgraph, ops);
    }
    count
}

pub(super) fn format_cuda_coverage_issues(issues: &[ExecutionProviderDecline]) -> String {
    const MAX_EXAMPLES_PER_CLASS: usize = 3;

    let mut groups: BTreeMap<(String, String, String), Vec<String>> = BTreeMap::new();
    for issue in issues {
        groups
            .entry((
                issue.domain.clone(),
                issue.op_type.clone(),
                issue.reason.clone(),
            ))
            .or_default()
            .push(issue.node.clone());
    }

    groups
        .into_iter()
        .map(|((domain, op_type, reason), mut nodes)| {
            nodes.sort();
            let count = nodes.len();
            nodes.truncate(MAX_EXAMPLES_PER_CLASS);
            format!(
                "{domain}::{op_type}: {reason} [count={count}; examples: {}]",
                nodes.join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_cuda_coverage_issues(
    graph: &Graph,
    opset_graph: &Graph,
    ep: &dyn ExecutionProvider,
    artifact_config: ExecutorArtifactConfig,
    scope: &str,
    issues: &mut Vec<ExecutionProviderDecline>,
    ordered_probe: bool,
    require_cuda: bool,
) -> Result<()> {
    let graph_claims = onnx_runtime_ep_api::GraphKernelClaims::query(ep, graph)?;
    for (node_id, node) in graph.nodes().iter() {
        if super::host_strings::uses_managed_strings(graph, node) {
            issues.push(ExecutionProviderDecline {
                node: format_node_identity(scope, node_id, node),
                domain: canonical_domain(node),
                op_type: node.op_type.clone(),
                reason: super::host_strings::MANAGED_STRING_DEVICE_DECLINE.into(),
            });
            continue;
        }
        if graph_claims.contains(node_id)
            || onnx_runtime_loader::is_ep_context_op(&node.op_type, node.domain())
            || is_control_flow_op(&node.op_type, node.domain())
            || is_container_op(&node.op_type, node.domain())
        {
            continue;
        }

        let shapes = node
            .inputs()
            .iter()
            .map(|input| {
                input
                    .map(|value| graph.value(value).shape().to_vec())
                    .unwrap_or_default()
            })
            .collect::<Vec<_>>();
        let layouts = node
            .inputs()
            .iter()
            .map(|input| {
                input
                    .map(|value| graph.value(value).layout.clone())
                    .unwrap_or_else(TensorLayout::contiguous)
            })
            .collect::<Vec<_>>();
        let input_dtypes = node
            .inputs()
            .iter()
            .map(|input| {
                input
                    .map(|value| graph.value(value).dtype())
                    .unwrap_or(DataType::Undefined)
            })
            .collect::<Vec<_>>();

        let opset = effective_opset(opset_graph, node);
        if let KernelMatch::Unsupported { reason } =
            ep.supports_op(node, opset, &shapes, &input_dtypes, &layouts)
        {
            issues.push(ExecutionProviderDecline {
                node: format_node_identity(scope, node_id, node),
                domain: canonical_domain(node),
                op_type: node.op_type.clone(),
                reason: reason.into_owned(),
            });
            continue;
        }

        let Some(concrete_shapes) = shapes
            .iter()
            .map(|shape| as_static_shape(shape))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        if let Err(error) = ep.get_kernel_for_executor(
            artifact_config.provider(),
            artifact_config.executor(),
            artifact_config.generation(),
            node,
            &concrete_shapes,
            opset,
        ) {
            if require_cuda {
                return Err(SessionError::CudaKernelCreationFailed {
                    node: format_node_identity(scope, node_id, node),
                    op_type: node.op_type.clone(),
                    opset: opset.into(),
                    source: error,
                });
            }
            if ordered_probe && !matches!(error, onnx_runtime_ep_api::EpError::NoEpForOp { .. }) {
                return Err(SessionError::unsupported_op(
                    node,
                    node_id,
                    opset,
                    ep.name(),
                    format!("capability was accepted but kernel creation failed: {error}"),
                ));
            }
            issues.push(ExecutionProviderDecline {
                node: format_node_identity(scope, node_id, node),
                domain: canonical_domain(node),
                op_type: node.op_type.clone(),
                reason: format!("kernel creation failed: {error}"),
            });
        }
    }

    for ((node_id, attribute), subgraph) in graph.subgraphs() {
        if graph_claims.contains(*node_id) {
            continue;
        }
        let sub_scope = format!("{scope}/node#{}/{}", node_id.0, attribute);
        collect_cuda_coverage_issues(
            subgraph,
            opset_graph,
            ep,
            artifact_config,
            &sub_scope,
            issues,
            ordered_probe,
            require_cuda,
        )?;
    }
    for value_id in super::host_strings::producerless_string_outputs(graph) {
        let value = graph.value(value_id);
        issues.push(ExecutionProviderDecline {
            node: format!(
                "{scope} output '{}' (value#{})",
                value.name.as_deref().unwrap_or("<unnamed>"),
                value_id.0
            ),
            domain: "ai.onnx".into(),
            op_type: "<graph output>".into(),
            reason: super::host_strings::MANAGED_STRING_DEVICE_DECLINE.into(),
        });
    }
    Ok(())
}

pub(super) fn canonical_domain(node: &Node) -> String {
    if node.domain().is_empty() {
        "ai.onnx".to_string()
    } else {
        node.domain().to_owned()
    }
}

pub(super) fn format_node_identity(scope: &str, node_id: NodeId, node: &Node) -> String {
    if node.name.is_empty() {
        format!("{scope}/node#{}", node_id.0)
    } else {
        format!("{scope}/node#{} {:?}", node_id.0, node.name)
    }
}

/// One final selected node's cold execution contract. Claim and input delivery
/// are resolved together, then consumed without further provider queries.
pub(super) struct SelectedNodeContract {
    graph_kernel: bool,
    weight_delivery: onnx_runtime_ep_api::NodeWeightDelivery,
}

pub(super) fn resolve_selected_node_contracts(
    graph: &Graph,
    ep: &dyn ExecutionProvider,
) -> onnx_runtime_ep_api::Result<HashMap<NodeId, SelectedNodeContract>> {
    let claims = onnx_runtime_ep_api::GraphKernelClaims::query(ep, graph)?;
    graph
        .nodes()
        .iter()
        .map(|(id, node)| {
            let weight_delivery = ep.weight_delivery(node, effective_opset(graph, node));
            weight_delivery.validate_for(node)?;
            Ok((
                id,
                SelectedNodeContract {
                    graph_kernel: claims.contains(id),
                    weight_delivery,
                },
            ))
        })
        .collect()
}

/// Discover selected factories' immutable backed expert-bank geometry cold.
/// Discovery is independent of paging capability; existing lazy-weight handles
/// and actual delivery remain paging-capability gated.
pub(super) fn build_lazy_weight_handles_and_candidates(
    graph: &Graph,
    weights: &Arc<WeightStore>,
    ep: &dyn ExecutionProvider,
    contracts: &HashMap<NodeId, SelectedNodeContract>,
) -> Result<(
    HashMap<ValueId, WeightHandle>,
    HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog>,
)> {
    // Selected factories supply semantics; the executor only proves immutable
    // source backing and merges declarations before any materialization/compile.
    let mut declarations: HashMap<
        ValueId,
        Vec<onnx_runtime_ir::weight_layout::ExpertTensorLayout>,
    > = HashMap::new();
    for (_, node) in graph.nodes().iter() {
        for fact in ep.expert_bank_metadata(graph, node)? {
            if graph.values().get(fact.value).is_none()
                || !node.inputs().contains(&Some(fact.value))
            {
                return Err(SessionError::Internal(format!(
                    "provider '{}' returned expert-bank metadata for value#{} outside node#{} inputs; return only actual source operand bindings",
                    ep.name(),
                    fact.value.0,
                    node.id().0,
                )));
            }
            if is_immutable_initializer(graph, fact.value) {
                declarations
                    .entry(fact.value)
                    .or_default()
                    .push(fact.layout);
            }
        }
    }
    let mut candidates = HashMap::new();
    for (value, layouts) in declarations {
        if let Some(catalog) = weights.expert_region_catalog(&graph.initializers()[&value], layouts)
        {
            candidates.insert(value, catalog);
        }
    }
    let mut handles = HashMap::new();
    if !ep
        .capabilities()
        .advertises(onnx_runtime_ep_api::NXRT_WEIGHT_PAGING_CAPABILITY)
    {
        return Ok((handles, candidates));
    }
    for candidate in
        lazy_weight_candidates(graph, |node| contracts[&node.id()].weight_delivery.clone())
    {
        let value = candidate.value;
        let boundary = candidate.boundary;
        let weight = &graph.initializers()[&value];
        let Some((mapping_id, offset, len)) = weights.external_mmap_provenance(weight) else {
            continue;
        };
        let region = ExternalMmapRegion {
            mapping_id,
            offset,
            len,
        };
        let dtype = weight.dtype();
        let shape = weight.dims().to_vec();
        let weight = weight.clone();
        let store = Arc::clone(weights);
        let lazy = LazyWeight::new(boundary, dtype, shape.clone(), vec![region], move || {
            let bytes = store.bytes(&weight).ok_or_else(|| {
                onnx_runtime_ep_api::WeightHandleError::InvalidResident(
                    "external weight bytes are no longer available".into(),
                )
            })?;
            ResidentWeight::new(dtype, shape.clone(), Arc::<[u8]>::from(bytes))
        })
        .map_err(|error| {
            SessionError::Internal(format!(
                "cannot create lazy weight handle for value#{}: {error}",
                value.0
            ))
        })?;
        handles.insert(value, WeightHandle::Lazy(lazy));
    }
    let groups = expert_weight_groups(graph, |node| contracts[&node.id()].weight_delivery.clone());
    let mut eligible: HashSet<_> = handles.keys().copied().collect();
    // The group can only be admitted when every source has independently
    // validated geometry and actual backing; geometry does not define membership.
    for group in &groups {
        for value in &group.members {
            if !candidates
                .get(value)
                .is_some_and(|catalog| catalog.is_pageable())
            {
                eligible.remove(value);
            }
        }
    }
    onnx_runtime_ep_api::retain_complete_expert_groups(&groups, &mut eligible);
    handles.retain(|value, _| eligible.contains(value));
    Ok((handles, candidates))
}

/// Build the default [`onnx_runtime_ep_api::ResidencyPlan`] for this build's
/// per-expert region candidates.
///
/// This is the one call site where a plan is *created*. It always uses
/// [`onnx_runtime_ep_api::WholeBankResidentPolicy`] today — the only shipped
/// policy — so the produced plan is handle-for-handle/byte-for-byte
/// equivalent to pre-#82 behavior: every candidate value resolves to
/// `WholeBankResident`. A future slice may take the policy as a parameter;
/// this slice intentionally does not expose that knob outside tests.
pub(super) fn plan_default_residency(
    candidates: &HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog>,
    handles: &HashMap<ValueId, WeightHandle>,
) -> onnx_runtime_ep_api::ResidencyPlan {
    plan_residency_with(
        candidates,
        handles,
        &onnx_runtime_ep_api::WholeBankResidentPolicy,
    )
}

pub(super) fn finalized_expert_banks(
    graph: &Graph,
    contracts: &HashMap<NodeId, SelectedNodeContract>,
    handles: &HashMap<ValueId, WeightHandle>,
    catalogs: &HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog>,
) -> std::result::Result<Vec<FinalizedExpertBank>, onnx_runtime_ep_api::WeightHandleError> {
    expert_weight_groups(graph, |node| contracts[&node.id()].weight_delivery.clone())
        .into_iter()
        .map(|group| {
            let members: Option<Vec<_>> = group
                .members
                .iter()
                .map(|value| {
                    let WeightHandle::Lazy(weight) = handles.get(value)? else {
                        return None;
                    };
                    let catalog = catalogs.get(value)?;
                    let onnx_runtime_ir::WeightRef::External { path, .. } =
                        graph.initializers().get(value)?
                    else {
                        return None;
                    };
                    Some(FinalizedExpertWeight {
                        value: *value,
                        external_path: path.clone(),
                        weight: weight.clone(),
                        catalog: catalog.clone(),
                    })
                })
                .collect();
            match members {
                Some(members) => FinalizedExpertBank::complete_lazy(group, members),
                None => Ok(FinalizedExpertBank::resident(group)),
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()
}

/// Test/measurement seam: build a plan with an arbitrary
/// [`onnx_runtime_ep_api::ResidencyPolicy`], to prove the boundary is
/// substitutable without wiring a second production call site.
pub(super) fn plan_residency_with(
    candidates: &HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog>,
    handles: &HashMap<ValueId, WeightHandle>,
    policy: &dyn onnx_runtime_ep_api::ResidencyPolicy,
) -> onnx_runtime_ep_api::ResidencyPlan {
    let boundary_by_value: HashMap<ValueId, LazyWeightBoundary> = handles
        .iter()
        .filter_map(|(value, handle)| handle.as_lazy().map(|weight| (*value, weight.boundary)))
        .collect();
    let inputs = candidates.iter().filter_map(|(value, catalog)| {
        boundary_by_value
            .get(value)
            .map(|&boundary| (*value, boundary, catalog))
    });
    onnx_runtime_ep_api::plan_residency(inputs, policy, None)
}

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

/// Every initialized buffer is sealed before upload can fail. Graph/weight
/// parameters remain alive while this staged collection drains its provider.
struct PendingInitializerBuffers<'a> {
    state: Option<InitializerBufferState<'a>>,
}
struct InitializerBufferState<'a> {
    buffers: FastMap<ValueId, DeviceBuffer>,
    ep: Arc<dyn ExecutionProvider>,
    transaction: &'a mut ExecutorArtifactBuildTransaction,
}
impl<'a> PendingInitializerBuffers<'a> {
    fn new(
        ep: Arc<dyn ExecutionProvider>,
        transaction: &'a mut ExecutorArtifactBuildTransaction,
    ) -> Self {
        Self {
            state: Some(InitializerBufferState {
                buffers: FastMap::default(),
                ep,
                transaction,
            }),
        }
    }
    fn upload(&mut self, value: ValueId, bytes: &[u8], alignment: usize) -> Result<()> {
        let state = self
            .state
            .as_mut()
            .expect("live initializer staging owns its state");
        let std::collections::hash_map::Entry::Vacant(entry) = state.buffers.entry(value) else {
            return Err(SessionError::Internal(format!(
                "initializer value#{} was staged twice; bind one authoritative initializer per value",
                value.0
            )));
        };
        let target = entry.insert(state.ep.allocate(bytes.len().max(1), alignment)?);
        state.ep.copy_from_host(bytes, target)?;
        Ok(())
    }
    fn insert_borrowed(&mut self, value: ValueId, buffer: DeviceBuffer) {
        self.state
            .as_mut()
            .expect("live initializer staging owns its state")
            .buffers
            .insert(value, buffer);
    }
    fn len(&self) -> usize {
        self.state
            .as_ref()
            .expect("live initializer staging owns its state")
            .buffers
            .len()
    }
    fn into_parts(
        mut self,
    ) -> (
        FastMap<ValueId, DeviceBuffer>,
        &'a mut ExecutorArtifactBuildTransaction,
    ) {
        let state = self
            .state
            .take()
            .expect("initializer staging is consumed exactly once");
        (state.buffers, state.transaction)
    }
}
impl Drop for PendingInitializerBuffers<'_> {
    fn drop(&mut self) {
        let Some(mut state) = self.state.take() else {
            return;
        };
        if state.buffers.is_empty() {
            return;
        }
        let mut safe = state.transaction.abort_for_buffer_cleanup();
        if let Err(error) = cleanup_provider_call(
            state.ep.as_ref(),
            "synchronizing staged initializer cleanup",
            || state.ep.sync(),
        ) {
            safe = false;
            state.transaction.record_buffer_cleanup_error(error);
        }
        let ep = Arc::clone(&state.ep);
        for (_, mut buffer) in state.buffers.drain() {
            buffer.require_backing_release();
            if safe {
                if let Err(error) =
                    cleanup_provider_call(ep.as_ref(), "releasing a staged initializer", || {
                        ep.deallocate(buffer)
                    })
                {
                    state.transaction.record_buffer_cleanup_error(error);
                }
            } else {
                drop(buffer);
            }
        }
        if let Err(error) =
            cleanup_provider_call(ep.as_ref(), "settling staged initializer releases", || {
                ep.wait_for_deferred_releases()
            })
        {
            state.transaction.record_buffer_cleanup_error(error);
        }
    }
}
struct PendingExecutorBuild<'a, 'b> {
    executor: &'a mut Executor,
    transaction: &'b mut ExecutorArtifactBuildTransaction,
    armed: bool,
}
impl PendingExecutorBuild<'_, '_> {
    fn commit(&mut self) {
        self.armed = false;
    }
}
impl Drop for PendingExecutorBuild<'_, '_> {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        if !self.transaction.abort_for_buffer_cleanup() {
            self.executor.artifact_ownership = ExecutorArtifactOwnership::QuarantinedBuild;
        }
        if let Err(error) = self.executor.release_owned_resources() {
            self.transaction.record_buffer_cleanup_error(error);
        }
    }
}

struct BuildEnvironment {
    load_limits: onnx_runtime_loader::OnnxLoadLimits,
    node_state_scope: Option<Arc<NodeStateScope>>,
    placement_mode: BuildPlacement,
    fallback_ep: Option<Arc<dyn ExecutionProvider>>,
    execution_resources: Option<Arc<onnx_runtime_ep_api::resources::ExecutionResources>>,
    model_path: Option<std::path::PathBuf>,
    shared_weights: Option<Arc<onnx_runtime_ep_api::SharedWeightSessionGuard>>,
}

fn validate_native_execution_resources(
    provider: &dyn ExecutionProvider,
    resources: Option<&onnx_runtime_ep_api::resources::ExecutionResources>,
) -> Result<()> {
    if let Some(resources) = resources {
        let domain = provider.resource_domain().ok_or_else(|| SessionError::Ep(onnx_runtime_ep_api::EpError::KernelFailed(format!("provider '{}' has no governed model domain for prepared native resources; configure its actual model memory resources before building this session", provider.name()))))?;
        if !resources.uses_domain(domain) {
            return Err(SessionError::Ep(
                onnx_runtime_ep_api::EpError::KernelFailed(format!(
                    "provider '{}' and prepared native resources belong to different model domains; prepare scopes from this provider's actual model domain",
                    provider.name()
                )),
            ));
        }
    }
    Ok(())
}

impl Executor {
    pub(crate) fn load_limits(&self) -> onnx_runtime_loader::OnnxLoadLimits {
        self.load_limits
    }

    pub(crate) fn runtime_policy(&self) -> crate::SessionRuntimePolicy {
        self.runtime_policy
    }

    pub(crate) fn execution_resources(
        &self,
    ) -> Option<&Arc<onnx_runtime_ep_api::resources::ExecutionResources>> {
        self.execution_resources.as_ref()
    }

    pub(crate) fn host_tensor_allocator(&self) -> Result<crate::tensor::HostTensorAllocator> {
        if self.heterogeneous.is_some() {
            return Err(SessionError::Internal("host tensor allocation requires an explicit single host provider; mixed-provider sessions must select their host allocation owner explicitly".into()));
        }
        crate::tensor::HostTensorAllocator::new(Arc::clone(&self.ep))
    }

    /// Per-expert region candidates recorded for `com.microsoft::QMoE` lazy
    /// weights, keyed by initializer [`ValueId`]. See
    /// [`Executor::expert_region_candidates`](state) for the additive,
    /// measurement-neutral contract this exposes.
    #[cfg(test)]
    pub(super) fn expert_region_candidates(
        &self,
    ) -> &HashMap<ValueId, onnx_runtime_ir::weight_layout::WeightRegionCatalog> {
        &self.expert_region_candidates
    }

    /// The default [`onnx_runtime_ep_api::ResidencyPlan`] built for this
    /// executor's expert region candidates. Read-only outside tests today —
    /// no dispatch-time consumer exists yet; this exposes the plan purely
    /// for telemetry/measurement and future policy wiring.
    #[cfg(test)]
    pub(super) fn residency_plan(&self) -> &onnx_runtime_ep_api::ResidencyPlan {
        &self.residency_plan
    }

    /// Compile a graph + weights into a runnable executor on the CPU EP.
    #[cfg(test)]
    pub(crate) fn build(
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        fallback_ep: Option<Arc<dyn ExecutionProvider>>,
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_with_mode(
            graph,
            weights,
            ep,
            false,
            hetero_placement_env_enabled(),
            fallback_ep,
            execution_resources.clone(),
            limits,
        )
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
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        runtime_policy: crate::SessionRuntimePolicy,
        preserve_single_opset: bool,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
        model_path: Option<std::path::PathBuf>,
        shared_weights: Option<Arc<onnx_runtime_ep_api::SharedWeightSessionGuard>>,
        explicit_plan: Option<crate::hetero::HeterogeneousPlan>,
    ) -> Result<Self> {
        Self::build_ordered_with_policy(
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
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_ordered_with_policy(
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
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
        model_path: Option<std::path::PathBuf>,
        shared_weights: Option<Arc<onnx_runtime_ep_api::SharedWeightSessionGuard>>,
        explicit_plan: Option<crate::hetero::HeterogeneousPlan>,
    ) -> Result<Self> {
        use crate::hetero::{PlacementDecision, ProviderPlacement};
        use onnx_runtime_ep_api::EpId;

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
                return Self::build_single(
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
                    fallback_ep,
                    None,
                    execution_resources,
                    limits,
                    model_path,
                    shared_weights,
                );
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
            return Self::build_mixed(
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
            return Self::build_with_mode_and_state(
                graph,
                weights,
                primary,
                BuildEnvironment {
                    load_limits: *limits,
                    placement_mode: BuildPlacement {
                        require_cuda,
                        log_growing_symbols,
                        hetero_enabled,
                        ordered_probe: false,
                        preserve_single_opset,
                    },
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            );
        }
        // Compiled EPContext artifacts are restored specifically on the primary
        // and cannot enter the ordered or heterogeneous placement paths.
        if onnx_runtime_loader::ep_context_nodes(&graph)
            .next()
            .is_some()
        {
            return Self::build_with_mode_and_state(
                graph,
                weights,
                primary,
                BuildEnvironment {
                    load_limits: *limits,
                    placement_mode: BuildPlacement {
                        require_cuda: false,
                        log_growing_symbols,
                        hetero_enabled: false,
                        ordered_probe: false,
                        preserve_single_opset,
                    },
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            );
        }
        if let Some(fallback) = &fallback_ep {
            validate_cpu_fallback(fallback.as_ref())?;
        }
        prepare_execution(&mut graph)?;
        let mut primary_decline = None;
        for (index, ep) in std::iter::once(&primary).chain(&additional).enumerate() {
            match Self::build_single(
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
                fallback_ep.clone(),
                None,
                execution_resources.clone(),
                limits,
                model_path.clone(),
                shared_weights.clone(),
            ) {
                Ok(exec) => return Ok(exec),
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
            return Self::build_with_mode_and_state(
                graph,
                weights,
                primary,
                BuildEnvironment {
                    load_limits: *limits,
                    placement_mode: BuildPlacement {
                        require_cuda: false,
                        log_growing_symbols,
                        hetero_enabled,
                        ordered_probe: false,
                        preserve_single_opset,
                    },
                    fallback_ep,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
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
            let mixed =
                match crate::hetero::classify_ordered_mixed_placement(&graph, &slots, limits) {
                    Ok(PlacementDecision::Heterogeneous(plan))
                        if plan.transfers.iter().all(|transfer| {
                            (transfer.from.is_host_accessible() && transfer.to.is_host_accessible())
                                || transfer.from.device_type == DeviceType::Cpu
                                || transfer.to.device_type == DeviceType::Cpu
                        }) =>
                    {
                        Self::build_mixed(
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
            Self::build_single(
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
                fallback_ep,
                None,
                execution_resources.clone(),
                limits,
                model_path,
                shared_weights,
            )
        } else if let Some(cpu) = fallback_ep {
            Self::build_with_mode_and_state(
                graph,
                weights,
                cpu,
                BuildEnvironment {
                    load_limits: *limits,
                    placement_mode: BuildPlacement {
                        require_cuda: false,
                        log_growing_symbols,
                        hetero_enabled: false,
                        ordered_probe: false,
                        preserve_single_opset,
                    },
                    fallback_ep: None,
                    node_state_scope: None,
                    execution_resources,
                    model_path,
                    shared_weights,
                },
            )
        } else {
            Err(primary_decline.ok_or_else(|| {
                SessionError::Internal(
                    "ordered placement did not record the primary decline".into(),
                )
            })?)
        }
    }

    #[cfg(test)]
    pub(super) fn build_with_cuda_requirement(
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        require_cuda: bool,
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_with_mode(
            graph,
            weights,
            ep,
            require_cuda,
            hetero_placement_env_enabled(),
            None,
            execution_resources.clone(),
            limits,
        )
    }

    #[cfg(test)]
    pub(crate) fn build_with_heterogeneous_enabled(
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_with_mode(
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
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<(Self, Result<()>)> {
        let mut parent = Graph::new();
        parent.set_opset_imports(graph.opset_imports().clone());
        let owner = parent.insert_node(Node::new(NodeId(0), "If", vec![], vec![]));
        let key = (owner, "then_branch".into());
        parent.set_subgraph(owner, "then_branch", graph.clone());
        let parent_scope = NodeStateScope::root(&parent, Arc::clone(&ep));
        let child_scope = parent_scope.child(&key)?;
        let exec = Self::build_with_mode_and_state(
            graph,
            weights,
            ep,
            BuildEnvironment {
                load_limits: *limits,
                placement_mode: BuildPlacement {
                    require_cuda: false,
                    log_growing_symbols: false,
                    hetero_enabled: true,
                    ordered_probe: false,
                    preserve_single_opset: false,
                },
                fallback_ep: None,
                node_state_scope: Some(child_scope),
                execution_resources: None,
                model_path: None,
                shared_weights: None,
            },
        )?;
        Ok((exec, parent_scope.ensure_inventory()))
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
        execution_resources: Option<Arc<onnx_runtime_ep_api::resources::ExecutionResources>>,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_with_policy_and_mode_and_shared_weights(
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
        execution_resources: Option<Arc<onnx_runtime_ep_api::resources::ExecutionResources>>,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
        shared_weights: Option<Arc<onnx_runtime_ep_api::SharedWeightSessionGuard>>,
    ) -> Result<Self> {
        Self::build_with_mode_and_state(
            graph,
            weights,
            ep,
            BuildEnvironment {
                load_limits: *limits,
                placement_mode: BuildPlacement {
                    require_cuda: runtime_policy.require_cuda,
                    log_growing_symbols: runtime_policy.log_growing_symbols,
                    hetero_enabled,
                    ordered_probe: false,
                    preserve_single_opset: false,
                },
                fallback_ep,
                node_state_scope: None,
                execution_resources,
                model_path: None,
                shared_weights,
            },
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Cold construction carries immutable load limits independently of execution resources."
    )]
    pub(crate) fn build_with_mode(
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        require_cuda: bool,
        hetero_enabled: bool,
        fallback_ep: Option<Arc<dyn ExecutionProvider>>,
        execution_resources: Option<Arc<onnx_runtime_ep_api::resources::ExecutionResources>>,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_with_policy_and_mode(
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

    #[allow(
        clippy::too_many_arguments,
        reason = "Cold child compilation inherits immutable load limits, runtime policy, and explicit logical ownership."
    )]
    pub(super) fn build_with_node_state_scope(
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        fallback_ep: Option<Arc<dyn ExecutionProvider>>,
        state: Arc<NodeStateScope>,
        execution_resources: Option<Arc<onnx_runtime_ep_api::resources::ExecutionResources>>,
        runtime_policy: crate::SessionRuntimePolicy,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
    ) -> Result<Self> {
        Self::build_with_mode_and_state(
            graph,
            weights,
            ep,
            BuildEnvironment {
                load_limits: *limits,
                placement_mode: BuildPlacement {
                    require_cuda: runtime_policy.require_cuda,
                    log_growing_symbols: runtime_policy.log_growing_symbols,
                    hetero_enabled: hetero_placement_env_enabled(),
                    ordered_probe: false,
                    preserve_single_opset: false,
                },
                fallback_ep,
                node_state_scope: Some(state),
                execution_resources,
                model_path: None,
                shared_weights: None,
            },
        )
    }

    fn build_with_mode_and_state(
        mut graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        environment: BuildEnvironment,
    ) -> Result<Self> {
        let BuildEnvironment {
            load_limits,
            placement_mode,
            fallback_ep,
            node_state_scope,
            execution_resources,
            model_path,
            shared_weights,
        } = environment;
        let BuildPlacement {
            require_cuda,
            log_growing_symbols,
            hetero_enabled,
            preserve_single_opset,
            ..
        } = placement_mode;
        if let Some(fallback) = &fallback_ep {
            validate_cpu_fallback(fallback.as_ref())?;
        }
        prepare_execution(&mut graph)?;
        let needs_host_strings = needs_cuda_host_strings(&graph, ep.as_ref());
        if (hetero_enabled || needs_host_strings)
            && !ep.requires_exclusive_graph_claim()
            && !require_cuda
            && ep.device_type() != DeviceType::Cpu
        {
            let cpu = resolve_cpu_fallback(fallback_ep.as_ref())?;
            let providers = vec![
                crate::hetero::ProviderPlacement {
                    ep: onnx_runtime_ep_api::EpId(0),
                    provider: Arc::clone(&ep),
                },
                crate::hetero::ProviderPlacement {
                    ep: onnx_runtime_ep_api::EpId(1),
                    provider: Arc::clone(&cpu),
                },
            ];
            if let crate::hetero::PlacementDecision::Heterogeneous(plan) =
                crate::hetero::classify_placement(&graph, &providers, &load_limits)?
            {
                // Preserve ordinary mixed child execution. The logical parent
                // must not later serialize this untransferred template state.
                let exec = Self::build_mixed(
                    *plan,
                    &graph,
                    &weights,
                    &providers,
                    &cpu,
                    execution_resources.clone(),
                    log_growing_symbols,
                    &load_limits,
                    shared_weights,
                )?;
                if let Some(scope) = &node_state_scope {
                    scope.mark_mixed_placement()?;
                }
                return Ok(exec);
            }
        }

        Self::build_single(
            graph,
            weights,
            ep,
            BuildPlacement {
                require_cuda,
                log_growing_symbols,
                hetero_enabled,
                ordered_probe: false,
                preserve_single_opset,
            },
            fallback_ep,
            node_state_scope,
            execution_resources.clone(),
            &load_limits,
            model_path,
            shared_weights,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Cold construction carries immutable load limits independently of execution resources."
    )]
    fn build_single(
        graph: Graph,
        weights: Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        placement: BuildPlacement,
        fallback_ep: Option<Arc<dyn ExecutionProvider>>,
        node_state_scope: Option<Arc<NodeStateScope>>,
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
        model_path: Option<std::path::PathBuf>,
        shared_weights: Option<Arc<onnx_runtime_ep_api::SharedWeightSessionGuard>>,
    ) -> Result<Self> {
        ensure_provider_supports_initializer_defaults(&graph, ep.as_ref())?;
        let instance_id = issue_executor_instance_id()?;
        let artifact_config = Self::resolve_artifact_config(ep.as_ref(), instance_id)?;
        let mut artifact_transaction =
            ExecutorArtifactBuildTransaction::new(Arc::clone(&ep), artifact_config);
        let build = Self::build_with_artifact_transaction(
            graph,
            weights,
            ep,
            instance_id,
            &mut artifact_transaction,
            BuildEnvironment {
                load_limits: *limits,
                placement_mode: placement,
                fallback_ep,
                execution_resources,
                node_state_scope,
                model_path,
                shared_weights,
            },
        );
        match build {
            Ok(mut exec) => {
                artifact_transaction.commit();
                exec.artifact_ownership = ExecutorArtifactOwnership::Executor;
                Ok(exec)
            }
            Err(build) => match artifact_transaction.abort() {
                Ok(()) => Err(build),
                Err(rollback) => Err(SessionError::ExecutionProviderArtifactRollbackFailed {
                    build: Box::new(build),
                    rollback,
                }),
            },
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Mixed coordinator carries explicit logging policy, immutable load limits, and optional shared-weight session guard."
    )]
    fn build_mixed(
        plan: crate::hetero::HeterogeneousPlan,
        graph: &Graph,
        weights: &Arc<WeightStore>,
        providers: &[crate::hetero::ProviderPlacement],
        cpu: &Arc<dyn ExecutionProvider>,
        execution_resources: Option<
            std::sync::Arc<onnx_runtime_ep_api::resources::ExecutionResources>,
        >,
        log_growing_symbols: bool,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
        shared_weights: Option<Arc<onnx_runtime_ep_api::SharedWeightSessionGuard>>,
    ) -> Result<Self> {
        if graph.overridable_initializer_inputs().next().is_some() {
            return Err(SessionError::UnsupportedModel { reason: "heterogeneous execution does not support overridable initializer inputs; select a single provider declaring mutable parameter-default support or export immutable initializers".into() });
        }
        let planned_graph = plan.legalized_graph.as_deref().unwrap_or(graph).clone();
        let heterogeneous = crate::hetero::HeterogeneousExecutor::build_with_logging(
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
        let mut coordinator = Self::build_with_policy_and_mode(
            Graph::new(),
            Arc::clone(weights),
            Arc::clone(cpu),
            crate::SessionRuntimePolicy::default().with_log_growing_symbols(log_growing_symbols),
            false,
            None,
            execution_resources.clone(),
            limits,
        )?;
        eprintln!(
            "[onnx-genai-info] heterogeneous placement: {}",
            heterogeneous.placement_report()
        );
        coordinator.graph = planned_graph;
        coordinator.heterogeneous = Some(Box::new(heterogeneous));
        Ok(coordinator)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Artifact lifetime and logical semantic-state ownership are independent explicit construction scopes."
    )]
    fn build_with_artifact_transaction(
        mut graph: Graph,
        weights: Arc<WeightStore>,
        mut ep: Arc<dyn ExecutionProvider>,
        instance_id: ExecutorInstanceId,
        artifact_transaction: &mut ExecutorArtifactBuildTransaction,
        environment: BuildEnvironment,
    ) -> Result<Self> {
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
        // Bind the final loader-owned mappings once at this common cold leaf
        // boundary, including direct and nested executors. Child runs borrow it.
        let execution_resources = execution_resources
            .as_ref()
            .map(|resources| {
                resources
                    .with_initializer_sources(weights.retained_external_mappings())
                    .map(Arc::new)
            })
            .transpose()?;

        // Pre-evaluate multi-op pure-constant weight derivation subgraphs
        // (such as PyTorch `weight_norm` `weight_g * weight_v / ||weight_v||_2`
        // and constant Snake/activation parameters) once on CPU before EP
        // partitioning so they never allocate transient accelerator buffers or
        // recompute constant weights on every call.
        if ep.device_type() != DeviceType::Cpu {
            fold_constant_weight_subgraphs(
                &mut graph,
                &weights,
                fallback_ep.as_ref(),
                &load_limits,
            );
        }

        let execution_provider_fallback_report = Self::place_graph(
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
        validate_native_execution_resources(ep.as_ref(), execution_resources.as_deref())?;
        // Placement and provider passes may change the graph or selected provider.
        // Validate the actual executor contract as well as the pre-allocation guard.
        ensure_provider_supports_initializer_defaults(&graph, ep.as_ref())?;
        // Topological order up front: also validates the selected graph is a DAG.
        let order = graph.topological_order()?;
        // Resolve once after whole-graph claim/fusion; all cold plans share it.
        let selected_contracts = resolve_selected_node_contracts(&graph, ep.as_ref())?;
        let (weight_handles, expert_region_candidates) = {
            let mut span = trace_span("session.lazy_weight_handles", "session");
            let (handles, candidates) = build_lazy_weight_handles_and_candidates(
                &graph,
                &weights,
                ep.as_ref(),
                &selected_contracts,
            )?;
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("handles", handles.len() as u64)
                        .with("initializers", graph.initializers().len() as u64)
                        .with("expert_region_candidates", candidates.len() as u64),
                );
            }
            (handles, candidates)
        };

        let residency_plan = {
            let mut span = trace_span("session.residency_plan", "session");
            let plan = plan_default_residency(&expert_region_candidates, &weight_handles);
            if let Some(span) = span.as_mut() {
                span.set_args(
                    Args::new()
                        .with("policy", plan.policy_name().to_string())
                        .with("resident", plan.resident_count() as u64)
                        .with("degraded", plan.degraded_count() as u64)
                        .with("total", plan.len() as u64),
                );
            }
            plan
        };
        let finalized_expert_banks = if artifact_transaction.config().route_residency()
            == ExecutorRouteResidencyConfig::Enabled
        {
            finalized_expert_banks(
                &graph,
                &selected_contracts,
                &weight_handles,
                &expert_region_candidates,
            )
            .map_err(|error| {
                SessionError::Internal(format!(
                    "resolve complete expert-bank delivery before compilation: {error}"
                ))
            })?
        } else {
            Vec::new()
        };

        let artifact_config = artifact_transaction.config();
        let string_initializers = Self::load_string_initializers(&graph, ep.as_ref())?;
        let (mut value_shapes, mut value_dtypes, pending_buffers, buffer_shapes) =
            Self::materialize_initializers(
                &graph,
                &weights,
                Arc::clone(&ep),
                &weight_handles,
                artifact_transaction,
            )?;

        // 2) Record the loader shape + dtype of every remaining value (graph
        //    inputs and node outputs). No allocation yet — shapes may be
        //    symbolic and are only sized once resolved.
        let has_symbols =
            Self::collect_value_metadata(&graph, &order, &mut value_shapes, &mut value_dtypes);

        let (mut sequence_values, control_flow_output_values) =
            Self::classify_special_values(&graph, &order);
        let optional_values =
            optional_ops::classify_optional_values(&graph, &order, &mut sequence_values)?;

        // 3) Build the structural per-node plan.
        let plan = Self::build_node_plan(
            &graph,
            &order,
            &value_dtypes,
            has_symbols,
            &weight_handles,
            &selected_contracts,
            ep.as_ref(),
        )?;

        // 4) name → value id and the set of caller-required inputs.
        let NameIndexes {
            input_index,
            output_index,
            required_inputs,
            name_index,
        } = Self::build_name_indexes(&graph);
        let supplied_host_inputs =
            super::input_presence::SuppliedHostInputs::with_capacity(required_inputs.len());
        let overridable_inputs: super::initializer_defaults::OverridableInputs =
            graph.overridable_initializer_inputs().collect();
        let buffer_candidate_ids: Vec<ValueId> = value_shapes
            .keys()
            .copied()
            .filter(|vid| {
                !(graph.initializers().contains_key(vid) && !overridable_inputs.contains(vid))
                    && !sequence_values.contains(vid)
                    && !optional_values.contains_key(vid)
            })
            .collect();
        let graph_output_set: FastSet<ValueId> = graph.outputs().iter().copied().collect();
        let input_binding_shape_policies =
            Self::build_input_binding_shape_policies(&graph, &plan, &input_index);
        let mut immutable_mmap_provenance = FastMap::default();
        for (&vid, weight) in graph.initializers() {
            if is_immutable_initializer(&graph, vid)
                && let Some(original) = weights.bytes(weight)
                && let Some((mapping_id, offset, len)) = weights.external_mmap_provenance(weight)
            {
                immutable_mmap_provenance.insert(
                    vid,
                    (
                        original.as_ptr() as usize,
                        original.len(),
                        ExternalMmapRegion {
                            mapping_id,
                            offset,
                            len,
                        },
                    ),
                );
            }
        }

        let workspace_inventory =
            super::bindings::collect_workspace_inventory(ep.as_ref(), &graph, &plan)?;
        let plan_len = plan.len();
        let runtime_policy = placement_mode.runtime_policy();
        let capture_growing_symbols = compute_capture_disqualifying_symbols_with_logging(
            &graph,
            runtime_policy.log_growing_symbols,
        );
        let classifier = ShapeEvolutionClassifier::new(&graph, &HashSet::new());
        let kernel_shape_facts = plan
            .iter()
            .map(|entry| {
                classifier.facts(&graph, graph.node(entry.node_id), &capture_growing_symbols)
            })
            .collect();
        let node_state_scope = match node_state_scope {
            Some(scope) => {
                scope.ensure_provider(&ep)?;
                scope
            }
            None => NodeStateScope::root(&graph, Arc::clone(&ep)),
        };
        let node_run_states = Arc::clone(&node_state_scope.registry);
        let (buffers, artifact_transaction) = pending_buffers.into_parts();
        let mut exec = Self {
            load_limits,
            runtime_policy,
            temporary_host_arena: None,
            execution_resources,
            instance_id,
            artifact_config,
            artifact_ownership: ExecutorArtifactOwnership::BuildTransaction,
            graph,
            weights,
            ep,
            fallback_ep,
            heterogeneous: None,
            graph_slot: DeviceGraphSlot::Primary,
            graph_owner: DeviceGraphOwner::new(),
            validation_registration: None,
            pending_device_validation: None,
            weight_handles,
            expert_region_candidates,
            finalized_expert_banks,
            residency_plan,
            prefetch_issue_nodes: std::sync::Mutex::new(HashMap::new()),
            prefetch_lookahead_nodes: dense_weight_prefetch_lookahead_nodes(),
            buffers,
            string_initializers,
            string_values: HashMap::new(),
            buffer_shapes,
            buffer_logical_lens: FastMap::default(),
            has_unknown_rank: value_shapes.iter().any(|(vid, shape)| {
                shape.is_none()
                    && !sequence_values.contains(vid)
                    && !optional_values.contains_key(vid)
            }),
            value_shapes,
            value_dtypes,
            has_workspace_metadata: plan.iter().any(|entry| {
                entry.workspace_planning == onnx_runtime_ep_api::WorkspacePlanning::Metadata
            }),
            plan,
            input_index,
            output_index,
            supplied_host_inputs,
            required_inputs,
            overridable_inputs,
            has_symbols,
            cache: KernelCache::with_node_states(node_run_states),
            node_state_scope,
            name_index,
            subgraph_execs: HashMap::new(),
            control_flow_stats: ControlFlowStats::default(),
            if_last_predicate: HashMap::new(),
            slot_capture: std::array::from_fn(|_| SlotCaptureState::default()),
            control_flow_output_values,
            capture_growing_symbols,
            kernel_shape_facts,
            capacity_pinned_kv_symbols: HashSet::new(),
            last_capture_failed_node: None,
            views: FastMap::default(),
            pinned: FastSet::default(),
            sequence_values,
            optional_values,
            optionals: HashMap::new(),
            activation_memory_plan: None,
            shared_buffers: FastMap::default(),
            parked_input_buffers: Vec::new(),
            capture_deferred_frees: Vec::new(),
            sequences: HashMap::new(),
            seq_elem_values: HashMap::new(),
            execution_provider_fallback_report,
            trace: TraceContext::noop(),
            scratch_input_shapes: Vec::new(),
            scratch_input_infos: Vec::new(),
            scratch_input_views: ParkedViewVec::default(),
            scratch_output_views: ParkedViewVec::default(),
            scratch_output_shapes: Vec::new(),
            scratch_output_strides: Vec::new(),
            scratch_materialized_inputs: Vec::new(),
            scratch_external_bindings: ExternalBindings::default(),
            scratch_resolved_shapes: FastMap::default(),
            buffer_candidate_ids,
            graph_output_set,
            immutable_mmap_provenance,
            input_binding_shape_policies,
            decode_memo_enabled: true,
            decode_memo_verify: cfg!(debug_assertions) || decode_memo_verify_env_enabled(),
            decode_memo: None,
            decode_memo_prev_bindings: None,
            decode_memo_last_action: DecodeMemoAction::Disabled,
            decode_memo_resolved: FastMap::default(),
            decode_memo_primed_count: 0,
            decode_memo_rebuilt_count: 0,
            decode_memo_replayed_count: 0,
            decode_memo_ineligible_count: 0,
            decode_view_plan: None,
            decode_views_reused_count: 0,
            decode_dispatch_elided_count: 0,
            decode_view_plan_sig_mismatch_streak: 0,
            decode_view_plan_disabled: false,
            compute_in_place_enabled: true,
            release_dead_values_enabled: false,
            streaming_transient_run: false,
            streaming_view_refcounts: FastMap::default(),
            streaming_dead_view_roots: FastSet::default(),
            streaming_free_pool: Vec::new(),
            compute_in_place_alias_count: 0,
            scan_inline_single_trip_enabled: scan_inline_single_trip_env_enabled(),
            scan_inline_single_trip_count: 0,
            kernel_bindings: vec![None; plan_len],
            provider_artifact_readiness: ProviderArtifactReadiness::default(),
            workspaces: WorkspaceLane::default(),
            persistent_workspace_upgrades: Default::default(),
            step_workspace_upgrades: Default::default(),
            workspace_completion: WorkspaceCompletion::Pending,
            pin_workspace_lane: false,
            parent_workspace_policy: None,
            workspace_collection_memo: None,
            workspace_refresh: WorkspaceRefreshFrontier::default(),
            workspace_node_locations: workspace_inventory.node_locations,
            workspace_child_boundaries: workspace_inventory.child_boundaries,
        };

        let mut pending_executor = PendingExecutorBuild {
            executor: &mut exec,
            transaction: artifact_transaction,
            armed: true,
        };
        {
            let exec = &mut *pending_executor.executor;
            // Constant preparation depends only on immutable operand metadata.
            // Providers decide eligibility; unresolved activation shapes do not
            // postpone load-time preparation to the first request.
            for node_plan in &exec.plan {
                let node = exec.graph.node(node_plan.node_id);
                let constant_inputs: Vec<bool> = node_plan
                    .inputs
                    .iter()
                    .map(|input| {
                        input.is_some_and(|value| is_immutable_initializer(&exec.graph, value))
                    })
                    .collect();
                let constants = node_plan
                    .inputs
                    .iter()
                    .map(|input| {
                        let value = (*input)?;
                        // Producer-backed initializer storage is writable, not an
                        // immutable model constant, even when it has default bytes.
                        if !is_immutable_initializer(&exec.graph, value) {
                            return None;
                        }
                        let weight = exec.graph.initializers().get(&value)?;
                        let buffer = exec.buffers.get(&value)?;
                        if !buffer.device().is_host_accessible() {
                            return None;
                        }
                        let bytes = if buffer.is_empty() {
                            &[]
                        } else {
                            // SAFETY: this is an initialized, host-accessible immutable
                            // initializer buffer owned by this executor for the call.
                            unsafe {
                                std::slice::from_raw_parts(
                                    buffer.as_ptr().cast::<u8>(),
                                    buffer.len(),
                                )
                            }
                        };
                        Some(KernelConstantInput {
                            dtype: weight.dtype(),
                            shape: exec.buffer_shapes.get(&value)?,
                            bytes,
                            immutable_owner: Some(
                                onnx_runtime_ep_api::ImmutableConstantOwner::from_arc(
                                    &exec.weights,
                                ),
                            ),
                        })
                    })
                    .collect::<Vec<_>>();
                let prepared = if let Some(guard) = shared_weights.as_deref() {
                    let weight_ids: Vec<Option<onnx_runtime_ep_api::WeightId>> = node_plan
                        .inputs
                        .iter()
                        .map(|input| {
                            let value = (*input)?;
                            if !is_immutable_initializer(&exec.graph, value) {
                                return None;
                            }
                            let wref = exec.graph.initializers().get(&value)?;
                            exec.weights
                                .content_digest(wref)
                                .map(onnx_runtime_ep_api::WeightId::from_digest)
                        })
                        .collect();
                    exec.ep.prepare_shared_static_constants(
                        node,
                        effective_opset(&exec.graph, node),
                        &constant_inputs,
                        &constants,
                        &weight_ids,
                        guard.group(),
                        guard,
                    )?
                } else {
                    exec.ep.prepare_static_constants(
                        node,
                        effective_opset(&exec.graph, node),
                        &constant_inputs,
                        &constants,
                    )?
                };
                if let Some(state) = prepared {
                    exec.cache
                        .constant_states
                        .entry(node.id())
                        .or_default()
                        .load_time = Some(ConstantState {
                        constant_inputs,
                        state,
                    });
                }
            }

            // 5) Fully-static graphs are materialized eagerly (buffers + the whole
            //    "compiled plan" of kernels), so the first `run` sees only cache
            //    hits. Symbolic graphs cannot be sized until a `run` fixes their
            //    shapes, so their buffers/kernels are created on first use.
            if !exec.has_symbols {
                let mut span = trace_span("session.static_materialize", "session");
                let empty = HashMap::new();
                let resolved = exec.resolve_all(&empty)?;
                exec.ensure_provider_artifacts_ready(&resolved)?;
                // Input ownership is resolved at run time: an external binding may
                // lend this value. Eagerly reserving its owned staging here would
                // duplicate large foreign banks even on their first scoped call.
                let excluded_inputs = exec.graph.inputs().to_vec();
                exec.size_buffers_excluding_slice(&resolved, &excluded_inputs)?;
                if let Some(span) = span.as_mut() {
                    span.set_args(
                        Args::new()
                            .with("resolved_values", resolved.len() as u64)
                            .with("buffers", exec.buffers.len() as u64)
                            .with("plan_len", exec.plan.len() as u64)
                            .with("cache_entries", exec.cache.stats().entries as u64),
                    );
                }
            }

            exec.validation_registration = Some(exec.ep.register_device_validation_owner()?);
        }
        pending_executor.commit();
        drop(pending_executor);
        Ok(exec)
    }

    /// Build the decode-specialized *inlined-body* sibling of this executor
    /// (Inc-1b PR-2, `cohaagen-27b-inc1b-design.md` §1). Runs
    /// [`inline_single_trip_scan_bodies`](onnx_runtime_ir::inline_single_trip_scan_bodies)
    /// over this executor's graph, re-resolves interior shapes with Permissive
    /// inference (exactly as `ChildExecutor::compile` does), and builds a second
    /// [`Executor`] that **shares this executor's `Arc<WeightStore>` and
    /// `Arc<dyn ExecutionProvider>`** — the multi-plan/shared-weights pattern.
    ///
    /// Returns `Ok(None)` when the graph has no single-trip-eligible recurrent
    /// `Scan` (a dense / non-hybrid decoder), so the caller keeps today's Scan
    /// child-session path unchanged. The prefill/main executor (`self`) is left
    /// **byte-identical** — this is a separate, additive plan.
    ///
    /// The returned sibling runs **eager** (capture is out of scope for PR-2);
    /// letting the inlined body fold into the captured graph is PR-3.
    pub(crate) fn build_decode_inline_sibling(
        &self,
        storage: Option<&crate::SiblingStoragePolicy>,
    ) -> Result<Option<crate::sibling_storage::OwnedSibling>> {
        let scans_before = default_domain_scan_count(&self.graph);
        if scans_before == 0 {
            return Ok(None);
        }
        let mut graph = onnx_runtime_ir::inline_single_trip_scan_bodies(&self.graph);
        // The transform is a structural no-op unless it actually lowered an
        // eligible Scan; if nothing changed there is no decode-inline plan to
        // build (the model is not on the hybrid single-trip Scan path).
        if default_domain_scan_count(&graph) >= scans_before {
            return Ok(None);
        }

        // Re-resolve the merged interior shapes (Squeeze/Unsqueeze boundaries and
        // remapped body values) before build, mirroring `ChildExecutor::compile`.
        let registry = InferenceRegistry::native_runtime_registry();
        let opset_imports = graph.opset_imports().clone();
        registry.infer_graph(&mut graph, &opset_imports, MergePolicy::Permissive)?;

        let policy = crate::SiblingStoragePolicy::resolve(
            storage,
            self.ep.as_ref(),
            self.fallback_ep.as_deref(),
        )?;
        let header = policy.reserve()?;
        let sibling = Self::build_with_policy_and_mode(
            graph,
            Arc::clone(&self.weights),
            Arc::clone(&self.ep),
            self.runtime_policy,
            hetero_placement_env_enabled(),
            self.fallback_ep.clone(),
            self.execution_resources.clone(),
            &self.load_limits,
        )?;
        Ok(Some(crate::sibling_storage::OwnedSibling::new(
            sibling, header,
        )))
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
        &self,
        storage: Option<&crate::SiblingStoragePolicy>,
    ) -> Result<crate::sibling_storage::OwnedSibling> {
        let mut graph = self.graph.clone();
        // Re-resolve interior shapes on the cloned (post-placement) graph before
        // build, mirroring `build_decode_inline_sibling`'s permissive re-inference.
        let registry = InferenceRegistry::native_runtime_registry();
        let opset_imports = graph.opset_imports().clone();
        registry.infer_graph(&mut graph, &opset_imports, MergePolicy::Permissive)?;
        let policy = crate::SiblingStoragePolicy::resolve(
            storage,
            self.ep.as_ref(),
            self.fallback_ep.as_deref(),
        )?;
        let header = policy.reserve()?;
        let mut sibling = Self::build_with_policy_and_mode(
            graph,
            Arc::clone(&self.weights),
            Arc::clone(&self.ep),
            self.runtime_policy,
            hetero_placement_env_enabled(),
            self.fallback_ep.clone(),
            self.execution_resources.clone(),
            &self.load_limits,
        )?;
        sibling.graph_slot = DeviceGraphSlot::Verify;
        // Pin the sibling's StepScoped workspace. The sibling ONLY ever runs the
        // fixed M=k+1 verify shape, so its workspace is reserved once at that peak
        // and never needs to grow or shrink. Its captured verify graph bakes the
        // workspace device pointer, so it must NOT be freed between replays:
        // without the pin, `release_workspaces` returns the workspace to the
        // shared EP arena after each step, the interleaved M=1 decode on the main
        // executor reserves that same freed slot, and the next verify replay reads
        // reallocated memory (a nondeterministic illegal access, #1647's stale-ptr
        // hazard). Pinning keeps the sibling's scratch pointer stable for every
        // replay.
        sibling.pin_workspace_lane = true;
        Ok(crate::sibling_storage::OwnedSibling::new(sibling, header))
    }

    /// Place the graph on execution providers: reject incompatible graphs, run
    /// the EP-scoped optimizer passes, and — when the requested CUDA EP cannot
    /// cover the graph and CUDA is not required — fall back to the CPU EP.
    /// Reassigns `graph` and `ep` in place and returns the fallback report (if
    /// any) for the executor to retain. Preserves the `session.node_placement`
    /// tracing span and every span argument.
    ///
    /// Also runs [`rewrite_kv_capacity_appends`] (the S3 capacity-emission
    /// gate) between the EP-scoped optimizer passes and the CUDA-coverage
    /// fallback check: it must see the *stabilized* post-EP-pass graph (any
    /// CUDA-only fusion that could otherwise touch a KV-growth `Concat` has
    /// already run), and its own output must be accounted for by the coverage
    /// check that follows.
    fn resolve_artifact_config(
        ep: &dyn ExecutionProvider,
        instance_id: ExecutorInstanceId,
    ) -> Result<ExecutorArtifactConfig> {
        let artifact_policy = ep.executor_artifact_policy()?;
        if artifact_policy.device() != ep.device_id() {
            return Err(EpError::KernelFailed(format!(
                "{} returned executor artifact configuration for device {:?}, but the provider \
                 is bound to device {:?}; rebuild the provider with one authoritative device",
                ep.name(),
                artifact_policy.device(),
                ep.device_id(),
            ))
            .into());
        }
        ExecutorArtifactConfig::issue(artifact_policy, instance_id)
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Cold construction carries immutable load limits independently of execution resources."
    )]
    fn place_graph(
        graph: &mut Graph,
        weights: &Arc<WeightStore>,
        ep: &mut Arc<dyn ExecutionProvider>,
        instance_id: ExecutorInstanceId,
        artifact_transaction: &mut ExecutorArtifactBuildTransaction,
        BuildPlacement {
            require_cuda,
            log_growing_symbols: _,
            hetero_enabled,
            ordered_probe,
            preserve_single_opset,
        }: BuildPlacement,
        fallback_ep: Option<&Arc<dyn ExecutionProvider>>,
        limits: &onnx_runtime_loader::OnnxLoadLimits,
        model_path: Option<&std::path::Path>,
    ) -> Result<Option<ExecutionProviderFallbackReport>> {
        let mut placement_span = trace_span("session.node_placement", "session");
        let requested_provider = placement_span.as_ref().map(|_| ep.name().to_string());
        let requested_device = placement_span
            .as_ref()
            .map(|_| ep.device_type().trace_name().into_owned());
        let nodes_before_placement = graph.num_nodes();
        // Reject incompatible control-flow signatures before EP optimizers run:
        // optimizer postconditions recursively validate subgraphs and can
        // otherwise obscure the actionable If diagnostic with a structural
        // error from a malformed branch.
        validate_control_flow_signatures(graph)?;
        // Reject structurally invalid graphs (a non-DAG) and operators no EP can
        // run *before* EP optimizers run. An optimizer pass's postcondition
        // validation would otherwise obscure the actionable load-time diagnostic
        // (a wrapped `CycleDetected`, or an opset-import invariant instead of the
        // unsupported-operator error) with a structural error. Mirrors the
        // control-flow signature check above.
        let order = graph.topological_order()?;
        let (mut sequences, _) = Self::classify_special_values(graph, &order);
        optional_ops::classify_optional_values(graph, &order, &mut sequences)?;
        // Exclusive graph providers cannot run the original leaf nodes.
        // Validate operator coverage against their compiled claims instead.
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
            let eps: [(onnx_runtime_ep_api::EpId, &dyn ExecutionProvider); 1] =
                [(onnx_runtime_ep_api::EpId(0), ep.as_ref())];
            crate::epcontext::load_ep_context_nodes(graph, model_dir, &eps)?;
        }
        let expanded =
            !exclusive && crate::hetero::legalize_declined_model_functions(graph, ep, limits)?;
        if exclusive || expanded {
            reject_unsupported_operators(graph, ep.as_ref(), ordered_probe, false)?;
        }
        let ep_pass_nodes_after = graph.num_nodes();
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
            // Defensive post-pass guard: the opt-in mixed plan is built before
            // this single-EP placement path. Reaching here with a newly mixed
            // post-pass graph means an EP optimizer introduced a decline after
            // planning, so fail closed rather than silently collapsing to CPU.
            // Default OFF remains the byte-identical fallback below.
            let cpu = resolve_cpu_fallback(fallback_ep)?;
            let hetero_providers = [
                crate::hetero::ProviderPlacement {
                    ep: onnx_runtime_ep_api::EpId(0),
                    provider: Arc::clone(ep),
                },
                crate::hetero::ProviderPlacement {
                    ep: onnx_runtime_ep_api::EpId(1),
                    provider: Arc::clone(&cpu),
                },
            ];
            crate::hetero::guard_heterogeneous_fallback(
                &graph_before_ep_passes,
                &hetero_providers,
                hetero_enabled,
                limits,
            )?;
            let cpu_artifact_config = Self::resolve_artifact_config(cpu.as_ref(), instance_id)?;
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

    /// Record initializer metadata and back resident consumers with a device
    /// buffer. A non-host initializer used exclusively at either a lazy-weight
    /// boundary or provider-prepared immutable-constant slots deliberately has
    /// no eager buffer. If any resident consumer (or graph output) coexists, the
    /// one eager buffer is retained and shared by every consumer. Host mmap bytes
    /// retain the existing zero-copy borrow path.
    /// Preserves the `session.initializer_buffers` tracing span and its
    /// arguments.
    #[allow(clippy::type_complexity)]
    fn materialize_initializers<'a>(
        graph: &Graph,
        weights: &Arc<WeightStore>,
        ep: Arc<dyn ExecutionProvider>,
        weight_handles: &HashMap<ValueId, WeightHandle>,
        artifact_transaction: &'a mut ExecutorArtifactBuildTransaction,
    ) -> Result<(
        HashMap<ValueId, Option<Shape>>,
        HashMap<ValueId, DataType>,
        PendingInitializerBuffers<'a>,
        FastMap<ValueId, Vec<usize>>,
    )> {
        let mut value_shapes: HashMap<ValueId, Option<Shape>> = HashMap::new();
        let mut value_dtypes: HashMap<ValueId, DataType> = HashMap::new();
        let mut buffers = PendingInitializerBuffers::new(Arc::clone(&ep), artifact_transaction);
        let mut buffer_shapes: FastMap<ValueId, Vec<usize>> = FastMap::default();

        let init_align = TensorLayout::contiguous().alignment;
        let mut initializer_span = trace_span("session.initializer_buffers", "session");
        let mut initializer_count = 0_u64;
        let mut initializer_bytes = 0_u64;
        let mut borrowed_initializers = 0_u64;
        let mut copied_initializers = 0_u64;
        let mut lazy_initializers = 0_u64;
        let mut prepared_initializers = 0_u64;
        for (&vid, weight) in graph.initializers() {
            let dtype = weight.dtype();
            let dims = weight.dims().to_vec();
            value_dtypes.insert(vid, dtype);
            let overridable = graph.inputs().contains(&vid) && !graph.is_constant_initializer(vid);
            value_shapes.insert(
                vid,
                if overridable {
                    graph.value(vid).tensor_shape().cloned()
                } else {
                    Some(dims.iter().map(|&d| Dim::Static(d)).collect())
                },
            );
            if dtype == DataType::String {
                continue;
            }
            let value = graph.value(vid);
            let prepared_only = !overridable
                && !value.is_graph_output()
                && !value.consumers().is_empty()
                && value
                    .consumers()
                    .uses()
                    .into_iter()
                    .all(|(node, input_idx)| {
                        ep.prepares_immutable_constant(graph.node(node), input_idx as usize)
                    });
            if !ep.device_id().is_host_accessible() && prepared_only {
                if initializer_span.is_some() {
                    prepared_initializers += 1;
                }
                continue;
            }
            if !overridable
                && !ep.device_id().is_host_accessible()
                && weight_handles.contains_key(&vid)
            {
                if initializer_span.is_some() {
                    lazy_initializers += 1;
                }
                continue;
            }
            let bytes = weights.bytes(weight).ok_or_else(|| {
                SessionError::Internal(format!(
                    "initializer {:?} (value#{}) has no bound storage for {dtype:?} shape {:?}; bind unresolved references to inline data or attach the mapped external WeightStore before building the executor",
                    value.name.as_deref().unwrap_or("<unnamed>"), vid.0, weight.dims(),
                ))
            })?;
            if initializer_span.is_some() {
                initializer_count += 1;
                initializer_bytes += bytes.len() as u64;
            }
            // Only borrow when the value has NO producer. The borrowed
            // `DeviceBuffer` aliases read-only mmap/inline storage, so it must
            // never be written. A legitimate initializer always has
            // `producer == None`; a malformed graph can reuse an initializer's
            // `ValueId` as a node output (see loader `validate_no_initializer_producer`),
            // giving it a producer — a kernel would then write through
            // `as_mut_ptr()` into read-only mmap (SIGSEGV / aliasing UB). In
            // that case fall back to the owned writable copy below.
            let producer_less = graph.value(vid).producer().is_none();
            // Borrowed read-only Host initializers (both external mmap and inline
            // `TensorData`) only require dtype alignment; `init_align` (64 B) is
            // the allocation alignment for owned EP buffers. Requiring `init_align`
            // for inline `Vec<u8>` payloads caused random heap-address-dependent
            // copies (~75% of tensors under 16-byte malloc) into managed activation
            // memory.
            let borrow_align = host_dtype_alignment(dtype);
            if ep.device_id().is_host_accessible()
                && producer_less
                && !overridable
                && !bytes.is_empty()
                && (bytes.as_ptr() as usize).is_multiple_of(borrow_align)
            {
                if initializer_span.is_some() {
                    borrowed_initializers += 1;
                }
                // Zero-copy: alias the suitably aligned read-only initializer bytes.
                // SAFETY: `bytes` borrows live mmap storage in `weights` or
                // inline storage in `graph`; both executor fields outlive every
                // buffer use. The range is `bytes.len()` long,
                // `borrow_align`-aligned, and treated as read-only.
                let borrowed = unsafe {
                    DeviceBuffer::from_borrowed_parts(
                        bytes.as_ptr() as *mut std::ffi::c_void,
                        ep.device_id(),
                        bytes.len(),
                        borrow_align,
                    )
                };
                buffers.insert_borrowed(vid, borrowed);
            } else {
                if initializer_span.is_some() {
                    copied_initializers += 1;
                }
                buffers.upload(vid, bytes, init_align)?;
            }
            buffer_shapes.insert(vid, dims);
        }
        if let Some(span) = initializer_span.as_mut() {
            span.set_args(
                Args::new()
                    .with("initializers", initializer_count)
                    .with("bytes", initializer_bytes)
                    .with("borrowed_initializers", borrowed_initializers)
                    .with("copied_initializers", copied_initializers)
                    .with("lazy_initializers", lazy_initializers)
                    .with("prepared_initializers", prepared_initializers)
                    .with("buffers", buffers.len() as u64),
            );
        }
        Ok((value_shapes, value_dtypes, buffers, buffer_shapes))
    }

    /// Record the loader shape + dtype of every remaining value (graph inputs
    /// and node outputs). No allocation yet — shapes may be symbolic and are
    /// only sized once resolved. Returns whether any recorded shape is symbolic.
    fn collect_value_metadata(
        graph: &Graph,
        order: &[NodeId],
        value_shapes: &mut HashMap<ValueId, Option<Shape>>,
        value_dtypes: &mut HashMap<ValueId, DataType>,
    ) -> bool {
        for &vid in graph.inputs() {
            value_shapes
                .entry(vid)
                .or_insert_with(|| graph.value(vid).tensor_shape().cloned());
            value_dtypes.entry(vid).or_insert(graph.value(vid).dtype());
        }
        for &nid in order {
            for out in graph.node(nid).output_values() {
                value_shapes
                    .entry(out)
                    .or_insert_with(|| graph.value(out).tensor_shape().cloned());
                value_dtypes.entry(out).or_insert(graph.value(out).dtype());
            }
        }

        value_shapes.values().any(|shape| {
            shape
                .as_ref()
                .is_none_or(|shape| as_static_shape(shape).is_none())
        })
    }

    /// Classify values that need special buffer-sizing treatment: those produced
    /// by a sequence-producing op (own no tensor buffer — a Sequence op stores
    /// its list in `sequences` at run time) and the outputs of every
    /// control-flow node (seeded into the capture plan so downstream capturable
    /// consumers do not each form an eager seam). Returns
    /// `(sequence_values, control_flow_output_values)`.
    fn classify_special_values(
        graph: &Graph,
        order: &[NodeId],
    ) -> (HashSet<ValueId>, HashSet<ValueId>) {
        let mut sequence_values: HashSet<ValueId> = HashSet::new();
        for &nid in order {
            let node = graph.node(nid);
            if produces_sequence_output(&node.op_type, node.domain()) {
                for out in node.output_values() {
                    sequence_values.insert(out);
                }
            }
        }

        let mut control_flow_output_values: HashSet<ValueId> = HashSet::new();
        for &nid in order {
            let node = graph.node(nid);
            if is_control_flow_op(&node.op_type, node.domain()) {
                for out in node.output_values() {
                    control_flow_output_values.insert(out);
                }
            }
        }

        (sequence_values, control_flow_output_values)
    }

    /// Build the structural per-node plan in topological order, skipping
    /// pre-compiled EPContext nodes. Preserves the `session.execution_plan`
    /// tracing span and its arguments.
    fn build_node_plan(
        graph: &Graph,
        order: &[NodeId],
        value_dtypes: &HashMap<ValueId, DataType>,
        has_symbols: bool,
        weight_handles: &HashMap<ValueId, WeightHandle>,
        contracts: &HashMap<NodeId, SelectedNodeContract>,
        ep: &dyn ExecutionProvider,
    ) -> Result<Vec<NodePlan>> {
        let capabilities = ep.capabilities();
        let mut plan_span = trace_span("session.execution_plan", "session");
        let mut plan = Vec::with_capacity(order.len());
        let mut skipped_epcontext = 0_u64;
        let captures_by_node = graph.captured_inputs_by_node();
        for &nid in order {
            let node = graph.node(nid);
            // EPContext nodes are pre-compiled: they bypass placement and were
            // already restored through their owning EP by the session's
            // consume path (§55.3). They must never be resolved as ordinary
            // kernels — the CPU EP has no `EPContext` kernel — so skip them
            // here.
            if onnx_runtime_loader::is_ep_context_op(&node.op_type, node.domain()) {
                if plan_span.is_some() {
                    skipped_epcontext += 1;
                }
                continue;
            }
            // Claim, compilation and execution must describe the same source
            // positions, including omitted trailing optional inputs. Only graph
            // kernels append captures to that unchanged positional prefix.
            let graph_kernel = contracts[&nid].graph_kernel;
            let inputs = if graph_kernel {
                node.inputs_with_captures(captures_by_node.get(&nid).into_iter().flatten().copied())
            } else {
                node.inputs().to_vec()
            };
            let outputs: Vec<ValueId> = node.output_values().collect();
            let dtype = |vid: ValueId| -> Result<DataType> {
                let dtype = value_dtypes.get(&vid).copied().ok_or_else(|| SessionError::Ep(EpError::KernelFailed(format!("graph node #{} ('{}') references value #{} without dtype metadata; declare its tensor type before claiming the graph", nid.0, node.op_type, vid.0))))?;
                if graph_kernel && graph.value(vid).tensor_dtype().is_none() {
                    return Err(SessionError::Ep(EpError::KernelFailed(format!(
                        "graph kernel node #{} ('{}') boundary value #{} is not a tensor with a known element type; graph kernels currently require typed tensor boundaries",
                        nid.0, node.op_type, vid.0
                    ))));
                }
                Ok(dtype)
            };
            let input_dtypes = inputs
                .iter()
                .map(|value| value.map_or(Ok(DataType::Undefined), &dtype))
                .collect::<Result<Vec<_>>>()?;
            let output_dtypes = outputs
                .iter()
                .copied()
                .map(dtype)
                .collect::<Result<Vec<_>>>()?;
            let lazy_weight_delivery: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(i, _)| contracts[&node.id()].weight_delivery.input(i))
                .collect();
            let has_lazy_bindings = inputs.iter().flatten().any(|value| {
                weight_handles
                    .get(value)
                    .is_some_and(|handle| handle.is_lazy_for(&capabilities))
            });
            let routed_residency = inputs.iter().enumerate().any(|(slot, value)| {
                value.is_some_and(|value| {
                    weight_handles
                        .get(&value)
                        .is_some_and(|handle| handle.is_lazy_for(&capabilities))
                }) && contracts[&node.id()]
                    .weight_delivery
                    .atomic_bank()
                    .is_some_and(|bank| bank.slots().contains(&slot))
            });
            let mut lazy_weight_inputs = Vec::new();
            // Look-ahead is a cold selected-factory permission, not an op-name guess.
            for (i, value) in inputs
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.map(|v| (i, v)))
            {
                if lazy_weight_delivery[i].permits_prefetch()
                    && weight_handles
                        .get(&value)
                        .is_some_and(|h| h.is_lazy_for(&capabilities))
                    && !lazy_weight_inputs.contains(&value)
                {
                    lazy_weight_inputs.push(value);
                }
            }
            plan.push(NodePlan {
                node_id: nid,
                managed_strings: super::host_strings::uses_managed_strings(graph, node),
                graph_kernel,
                workspace_planning: super::bindings::workspace_planning_for_node(
                    ep,
                    graph,
                    node,
                    graph_kernel,
                    graph,
                ),
                inputs,
                outputs,
                input_dtypes,
                output_dtypes,
                inplace_dead_inputs: Vec::new(),
                dead_after: Vec::new(),
                lazy_weight_inputs,
                lazy_weight_delivery,
                has_lazy_bindings,
                routed_residency,
            });
        }
        let graph_outputs: HashSet<ValueId> = graph.outputs().iter().copied().collect();
        // Outer values each control-flow node implicitly captures by name from
        // the enclosing scope (see `control_flow_captures_by_node`). These never
        // appear in any plan node's formal `inputs`, so liveness must treat the
        // capturing node as a use site — otherwise an earlier in-place alias
        // could free a buffer an If/Loop/Scan body still reads at runtime.
        let captures_by_node = graph.captured_inputs_by_node();
        let mut last_use = HashMap::new();
        for (pi, node) in plan.iter().enumerate() {
            for vid in node.inputs.iter().flatten() {
                last_use.insert(*vid, pi);
            }
            if let Some(captured) = captures_by_node.get(&node.node_id) {
                for vid in captured {
                    // `pi` increases monotonically, so this keeps the maximum
                    // (latest) use position across formal inputs and captures.
                    last_use.insert(*vid, pi);
                }
            }
        }
        for (pi, node) in plan.iter_mut().enumerate() {
            // Initializers are built once during `Executor::build` and reused
            // across every run (including empty, unaligned, overridable, or
            // non-host initializers uploaded into owned EP buffers), so they
            // must never be moved or overwritten by in-place compute aliasing.
            node.inplace_dead_inputs = node
                .inputs
                .iter()
                .map(|input| {
                    input.is_some_and(|vid| {
                        last_use.get(&vid) == Some(&pi)
                            && !graph_outputs.contains(&vid)
                            && !graph.is_initializer(vid)
                    })
                })
                .collect();
            // Values this node consumes for the last time. Weights are excluded
            // here rather than at runtime because an initializer's buffer is
            // built once and reused by every later run -- releasing it after its
            // final *use in this run* would leave the next run with no weights.
            // Graph inputs are excluded for the same reason at a different
            // lifetime: their storage belongs to the caller's binding.
            let mut seen = std::collections::HashSet::new();
            let dead_after: Vec<ValueId> = node
                .inputs
                .iter()
                .flatten()
                .copied()
                .filter(|vid| {
                    last_use.get(vid) == Some(&pi)
                        && !graph_outputs.contains(vid)
                        && !graph.initializers().contains_key(vid)
                        && !graph.inputs().contains(vid)
                        && seen.insert(*vid)
                })
                .collect();
            node.dead_after = dead_after;
        }
        if let Some(span) = plan_span.as_mut() {
            span.set_args(
                Args::new()
                    .with("topological_nodes", order.len() as u64)
                    .with("plan_len", plan.len() as u64)
                    .with("skipped_epcontext_nodes", skipped_epcontext)
                    .with("values", graph.values().len() as u64)
                    .with("inputs", graph.inputs().len() as u64)
                    .with("outputs", graph.outputs().len() as u64)
                    .with("has_symbols", has_symbols),
            );
        }
        Ok(plan)
    }

    /// required_inputs, name_index)`: the caller-input name map and the set of
    /// caller-required inputs (graph inputs that are not pre-filled
    /// initializers), plus the full name → value id map over every named value
    /// (used to resolve a nested subgraph's outer-scope captures by name).
    fn build_name_indexes(graph: &Graph) -> NameIndexes {
        let mut input_index = HashMap::new();
        let mut required_inputs = Vec::new();
        for &vid in graph.inputs() {
            if graph.is_constant_initializer(vid) {
                continue;
            }
            if !graph.is_initializer(vid) {
                required_inputs.push(vid);
            }
            if let Some(name) = &graph.value(vid).name {
                input_index.insert(name.clone(), vid);
            }
        }

        let mut output_index = HashMap::with_capacity(graph.outputs().len());
        for &vid in graph.outputs() {
            if let Some(name) = &graph.value(vid).name {
                output_index.entry(name.clone()).or_insert(vid);
            }
        }

        let mut name_index = HashMap::new();
        for (vid, value) in graph.values().iter() {
            if let Some(name) = &value.name {
                name_index.insert(name.clone(), vid);
            }
        }

        NameIndexes {
            input_index,
            output_index,
            required_inputs,
            name_index,
        }
    }

    /// Allocate `vid`'s buffer for `dims`, or reuse the existing allocation when
    /// it is already sized for `dims` (the run-scoped reuse path).
    pub(super) fn ensure_buffer(
        &mut self,
        vid: ValueId,
        dtype: DataType,
        dims: &[usize],
    ) -> Result<()> {
        let value_name = || {
            self.graph
                .value(vid)
                .name
                .clone()
                .unwrap_or_else(|| format!("value#{}", vid.0))
        };
        let numel = checked_numel(dims, value_name)?;
        let size = checked_storage_bytes(dtype, numel, value_name, dims)?;
        let allocation_bytes = size.max(1);
        if self.buffer_shapes.get(&vid).map(|s| s.as_slice()) == Some(dims)
            && self
                .buffers
                .get(&vid)
                .is_some_and(|buffer| buffer.len() >= allocation_bytes)
        {
            return Ok(()); // shape metadata alone is not evidence of live backing
        }
        let replacement_shape = dims.to_vec();
        // Admission must cover the real old+new peak. In particular, a failed
        // growth must not discard the old backing, shared owner or shape and
        // then treat stale shape metadata as a live allocation on retry.
        let mut replacement = self
            .ep
            .allocate(allocation_bytes, TensorLayout::contiguous().alignment)?;
        if self.in_private_host_arena() {
            replacement.require_backing_release();
        }
        let old = self.buffers.insert(vid, replacement);
        self.buffer_shapes.insert(vid, replacement_shape);
        // Keep a former alias's actual owner alive through deallocation of its
        // borrowed descriptor. External views retain their own Arc as before.
        let _old_shared = self.shared_buffers.remove(&vid);
        if let Some(old) = old {
            // This consumes old ownership. A provider may quarantine it on
            // failure, so restoring its descriptor would be unsound. The new
            // allocation and shape are already coherent even if release errs.
            self.ep.deallocate(old)?;
        }
        Ok(())
    }

    /// Resolve every value's concrete shape by substituting `bindings` into its
    /// loader shape. A value whose shape stays symbolic (unbound) cannot be
    /// sized: report it as an uninferred shape, naming its producing op.
    pub(super) fn resolve_all(
        &self,
        bindings: &HashMap<SymbolId, usize>,
    ) -> Result<FastMap<ValueId, Vec<usize>>> {
        let mut resolved =
            FastMap::with_capacity_and_hasher(self.value_shapes.len(), FxBuildHasher);
        for (&vid, shape) in &self.value_shapes {
            // Sequence-typed values have no meaningful tensor shape and are
            // never buffer-sized; skip them so a static graph does not trip the
            // unresolved-shape check on a sequence value.
            if self.is_container_value(vid) {
                continue;
            }
            match shape.as_ref().and_then(|shape| substitute(shape, bindings)) {
                Some(dims) => {
                    resolved.insert(vid, dims);
                }
                None => {
                    let value = self.graph.value(vid);
                    let name = value
                        .name
                        .clone()
                        .unwrap_or_else(|| format!("value#{}", vid.0));
                    let op = value
                        .producer()
                        .map(|nid| self.graph.node(nid).op_type.clone())
                        .unwrap_or_else(|| "<graph input>".to_string());
                    return Err(SessionError::UnresolvedShape { value: name, op });
                }
            }
        }
        Ok(resolved)
    }

    /// Like [`Self::resolve_all`] but never errors: values whose shape stays
    /// symbolic (a data-dependent extent the loader could not pin down) are
    /// simply omitted, to be resolved just-in-time during execution once their
    /// producing node's inputs are concrete.
    pub(super) fn resolve_soft(
        &self,
        bindings: &HashMap<SymbolId, usize>,
    ) -> FastMap<ValueId, Vec<usize>> {
        let mut resolved =
            FastMap::with_capacity_and_hasher(self.value_shapes.len(), FxBuildHasher);
        for (&vid, shape) in &self.value_shapes {
            if let Some(dims) = shape.as_ref().and_then(|shape| substitute(shape, bindings)) {
                resolved.insert(vid, dims);
            }
        }
        resolved
    }

    /// Refill a previously resolved shape map without rebuilding its buckets or
    /// each value's dimension vector.
    pub(super) fn resolve_soft_reuse(
        &self,
        bindings: &HashMap<SymbolId, usize>,
        mut resolved: FastMap<ValueId, Vec<usize>>,
    ) -> FastMap<ValueId, Vec<usize>> {
        resolved.retain(|vid, _| self.value_shapes.contains_key(vid));
        for (&vid, shape) in &self.value_shapes {
            let Some(shape) = shape else {
                resolved.remove(&vid);
                continue;
            };
            let mut remove = false;
            match resolved.entry(vid) {
                std::collections::hash_map::Entry::Occupied(mut entry) => {
                    remove = !substitute_into(shape, bindings, entry.get_mut());
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let mut dims = Vec::with_capacity(shape.len());
                    if substitute_into(shape, bindings, &mut dims) {
                        entry.insert(dims);
                    }
                }
            }
            if remove {
                resolved.remove(&vid);
            }
        }
        resolved
    }

    /// F5 Stage 1: resolve every value's concrete shape for a memo-eligible
    /// eager step, replaying the length-invariant partition through the
    /// [`DecodePlanMemo`] when the step is plan-identical to the memoized one,
    /// and re-substituting only the length-varying tail. On any signature change
    /// (prefill→decode, batch change, non-length dim change, …) it falls back to
    /// a full [`Self::resolve_soft`] and (re)builds the memo by diffing this
    /// step's bindings with the previous eligible step's (R1 two-real-step
    /// derivation). The output is provably byte-identical to `resolve_soft`
    /// (asserted every replay when [`Self::decode_memo_verify`] is set).
    pub(super) fn resolve_soft_decode_memo(
        &mut self,
        bindings: &HashMap<SymbolId, usize>,
        external: &ExternalBindings<'_>,
    ) -> FastMap<ValueId, Vec<usize>> {
        // L-abstracted fingerprint of the persistent binding set (KV cache). Pure
        // length growth leaves it unchanged; a structural change forces a rebuild.
        let external_sig = self.decode_external_signature(external);
        // --- Fast path: an active memo whose non-varying bindings and binding
        //     signature are unchanged. Replays the invariant partition with ZERO
        //     allocation: the persistent working map is taken in place, the
        //     previous step's just-in-time entries are stripped, invariant entries
        //     are left untouched (byte-identical by construction), and only the
        //     variant tail is re-substituted into its existing `Vec`s.
        if self
            .decode_memo
            .as_ref()
            .is_some_and(|memo| memo.matches(bindings, &external_sig))
        {
            // Own the memo for the duration so `self.value_shapes` /
            // `decode_memo_resolved` can be borrowed disjointly; restored below.
            let memo = self.decode_memo.take().unwrap();
            let mut resolved = std::mem::take(&mut self.decode_memo_resolved);
            // Drop the previous step's data-dependent (JIT) entries so the run
            // loop recomputes them; the canonical partition is retained in place.
            resolved.retain(|vid, _| memo.canonical.contains(vid));
            // Restore any length-invariant entry missing from the persistent map.
            // By construction (the run loop only adds/overwrites, never drops
            // canonical keys, and the rebuild step persisted the full map) this
            // never fires in steady state, so replay stays allocation-free; it is
            // a defensive re-seed from the memo's authoritative invariant plan.
            for (&vid, dims) in &memo.invariant_shapes {
                resolved.entry(vid).or_insert_with(|| dims.clone());
            }
            // Re-substitute only the variant tail, reusing each `Vec`'s capacity.
            for &vid in &memo.variant_values {
                let shape = self.value_shapes[&vid]
                    .as_ref()
                    .expect("decode memo requires known ranks");
                match resolved.get_mut(&vid) {
                    Some(slot) => {
                        if !substitute_into(shape, bindings, slot) {
                            resolved.remove(&vid);
                        }
                    }
                    None => {
                        if let Some(dims) = substitute(shape, bindings) {
                            resolved.insert(vid, dims);
                        }
                    }
                }
            }
            if self.decode_memo_verify {
                // R1 verifiable safety net: the replay must equal a fresh resolve.
                let fresh = self.resolve_soft(bindings);
                assert_eq!(
                    resolved, fresh,
                    "decode-plan memo replay diverged from resolve_soft (unsound invariant \
                     classification)"
                );
            }
            self.decode_memo = Some(memo);
            self.decode_memo_last_action = DecodeMemoAction::Replayed;
            self.decode_memo_replayed_count += 1;
            self.decode_memo_prev_bindings = Some(bindings.clone());
            return resolved;
        }

        // --- Slow path: full resolve, then try to (re)build the memo by diffing
        //     this step with the previous eligible step (two real steps, R1) —
        //     but only for a steady single-token-decode growth transition (M==1
        //     gate), so the memo never activates on prefill.
        //
        // Defense-in-depth (Chew): drop the persistent working map on every
        // non-replay step so a stale invariant `Vec` from a retired plan can
        // never leak into a future replay (e.g. if a run errored before the
        // end-of-step persist-back). It is repopulated by this step's persist-back
        // (or, if that step errors, left empty and defensively re-seeded next
        // replay), so the clear costs nothing on the steady path.
        self.decode_memo_resolved.clear();
        // F5 Stage 2 defense-in-depth: retire the cached view plan on every
        // non-replay (rebuild/prime) step. A Rebuilt step rebuilds it fresh only
        // at its successful end (below, in `run_scoped_mode`); a step that errors
        // before that leaves it `None`, so a stale invariant view alias from a
        // retired plan can never be reinstated into a later replay.
        self.decode_view_plan = None;
        let resolved = self.resolve_soft(bindings);
        match self.decode_memo_prev_bindings.take() {
            Some(prev) if is_decode_growth_transition(&prev, bindings) => {
                let decode_varying: HashSet<SymbolId> = bindings
                    .iter()
                    .filter(|(sym, val)| prev.get(*sym) != Some(*val))
                    .map(|(&sym, _)| sym)
                    .collect();
                let mut invariant_shapes =
                    FastMap::with_capacity_and_hasher(resolved.len(), FxBuildHasher);
                let mut variant_values = Vec::new();
                let mut canonical = HashSet::with_capacity(resolved.len());
                for (&vid, dims) in &resolved {
                    canonical.insert(vid);
                    if shape_references_any(
                        self.value_shapes[&vid]
                            .as_ref()
                            .expect("decode memo requires known ranks"),
                        &decode_varying,
                    ) {
                        variant_values.push(vid);
                    } else {
                        invariant_shapes.insert(vid, dims.clone());
                    }
                }
                self.decode_memo = Some(DecodePlanMemo {
                    reference_bindings: bindings.clone(),
                    decode_varying,
                    invariant_shapes,
                    variant_values,
                    canonical,
                    reference_external_sig: external_sig,
                });
                self.decode_memo_last_action = DecodeMemoAction::Rebuilt;
                self.decode_memo_rebuilt_count += 1;
            }
            _ => {
                // First observation of a regime, a bound-symbol-set change, or a
                // non-decode transition (e.g. prefill): drop any stale memo and
                // wait for the next steady-decode step to diff against.
                self.decode_memo = None;
                self.decode_memo_last_action = DecodeMemoAction::Primed;
                self.decode_memo_primed_count += 1;
            }
        }
        self.decode_memo_prev_bindings = Some(bindings.clone());
        resolved
    }

    /// L-abstracted structural fingerprint of the persistent device-I/O binding
    /// set (see [`DecodeBindingSig`]). Order-independent; the declared symbolic
    /// shape (graph-static) stands in for the concrete one, so pure-L KV growth
    /// yields an unchanged signature while a binding added/removed, a role flip,
    /// or a dtype change yields a different one.
    pub(super) fn decode_external_signature(
        &self,
        external: &ExternalBindings<'_>,
    ) -> Vec<DecodeBindingSig> {
        let mut sig: Vec<DecodeBindingSig> = external
            .inputs
            .keys()
            .map(|&vid| (vid, true))
            .chain(external.outputs.keys().map(|&vid| (vid, false)))
            .map(|(vid, is_input)| DecodeBindingSig {
                vid,
                is_input,
                dtype: self.value_dtypes[&vid],
                decl_shape: self.value_shapes[&vid].clone(),
            })
            .collect();
        sig.sort_by_key(|s| (s.vid.0, s.is_input));
        sig
    }

    #[cfg(test)]
    pub(super) fn set_decode_memo_enabled(&mut self, enabled: bool) {
        self.decode_memo_enabled = enabled;
        self.decode_memo_verify = true;
        self.decode_memo = None;
        self.decode_memo_prev_bindings = None;
        self.decode_memo_resolved.clear();
        self.decode_memo_last_action = DecodeMemoAction::Disabled;
        self.decode_memo_primed_count = 0;
        self.decode_memo_rebuilt_count = 0;
        self.decode_memo_replayed_count = 0;
        self.decode_memo_ineligible_count = 0;
        self.decode_view_plan = None;
        self.decode_views_reused_count = 0;
        self.decode_dispatch_elided_count = 0;
        self.decode_view_plan_sig_mismatch_streak = 0;
        self.decode_view_plan_disabled = false;
    }

    #[cfg(test)]
    pub(super) fn decode_memo_action(&self) -> DecodeMemoAction {
        self.decode_memo_last_action
    }

    /// F5 Stage 1 memo activity counters `(primed, rebuilt, replayed, ineligible)`
    /// accumulated over this executor's lifetime. `replayed > 0` on a real decode
    /// run is the proof the memo actually fires (not silently gated out); the
    /// coordinator's on-model A/B reads these to reject a vacuous pass.
    pub(crate) fn decode_memo_counts(&self) -> (u64, u64, u64, u64) {
        (
            self.decode_memo_primed_count,
            self.decode_memo_rebuilt_count,
            self.decode_memo_replayed_count,
            self.decode_memo_ineligible_count,
        )
    }

    /// F5 Stage 2 activity counters `(views_reused, dispatch_elided)` accumulated
    /// over this executor's lifetime. Both `> 0` on a real decode run prove the
    /// invariant view-reuse / dispatch-elision path actually fired (not a vacuous
    /// pass); an on-model A/B reads these alongside the Stage-1 counters.
    pub(crate) fn decode_view_plan_counts(&self) -> (u64, u64) {
        (
            self.decode_views_reused_count,
            self.decode_dispatch_elided_count,
        )
    }

    /// How many times the single-trip `Scan` inline path engaged over this
    /// executor's lifetime. `> 0` after a decode run proves the dual-path is
    /// non-vacuously firing (an on-model A/B reads this to reject a silently
    /// gated-out pass); stays 0 whenever the flag is OFF or every `Scan` runs at
    /// `trip_count != 1`.
    pub(crate) fn scan_inline_single_trip_count(&self) -> u64 {
        self.scan_inline_single_trip_count
    }

    /// F5 Stage 2 replay guard: every retained view's source buffer must still be
    /// the identical allocation (same base pointer *and* capacity) it was under
    /// when the plan was built. A realloc or move — even one that preserves the
    /// logical shape — invalidates the cached byte offsets/strides, so this must
    /// return `false` and force a full rebuild. This is the pointer/capacity
    /// obligation Stage 1 deferred (it cached shapes only); Stage 2 pays it here.
    pub(super) fn stage2_buffer_sig_matches(&self, plan: &DecodeViewPlan) -> bool {
        plan.source_buffer_sig.iter().all(|(vid, ptr, cap)| {
            self.buffers
                .get(vid)
                .is_some_and(|buf| buf.as_ptr() as usize == *ptr && buf.len() == *cap)
        })
    }

    /// F5 Stage 2: build the *candidate* view plan from the state left by a
    /// successful memo Rebuilt step. A node is a candidate iff every one of its
    /// outputs is a zero-copy view (`self.views`) whose **shape is in the memo's
    /// proven-invariant partition** — so Stage 1 guarantees the replayed `resolved`
    /// map carries that exact shape every step. The candidate's source buffers can
    /// still be classified variant (e.g. a fixed-capacity KV buffer whose logical
    /// length grows): its concrete stability is confirmed separately by
    /// [`Self::validate_decode_view_plan`] (byte-identical view across a second real
    /// step) and guarded each replay by the buffer-identity signature. Returns
    /// `None` if nothing is a candidate.
    pub(super) fn build_decode_view_plan(&self) -> Option<DecodeViewPlan> {
        let memo = self.decode_memo.as_ref()?;
        let invariant = |vid: &ValueId| memo.invariant_shapes.contains_key(vid);
        let mut elided_nodes = HashSet::new();
        let mut retained_views = Vec::new();
        let mut sources: HashSet<ValueId> = HashSet::new();
        for pi in 0..self.plan.len() {
            let outputs = &self.plan[pi].outputs;
            if outputs.is_empty() {
                continue;
            }
            // Every output must be a zero-copy view whose shape Stage 1 already
            // proves invariant (so `resolved[output]` is stable and correct when
            // the node is elided).
            let all_view_invariant = outputs
                .iter()
                .all(|ovid| invariant(ovid) && self.views.contains_key(ovid));
            if !all_view_invariant {
                continue;
            }
            elided_nodes.insert(pi);
            for ovid in outputs {
                let view = self.views[ovid].clone();
                sources.insert(view.source);
                retained_views.push((*ovid, view));
            }
        }
        if elided_nodes.is_empty() {
            return None;
        }
        // Record the buffer identity of every aliased source (the Stage-2 guard).
        let mut source_buffer_sig = Vec::with_capacity(sources.len());
        for &src in &sources {
            let buf = self.buffers.get(&src)?;
            source_buffer_sig.push((src, buf.as_ptr() as usize, buf.len()));
        }
        Some(DecodeViewPlan {
            elided_nodes,
            retained_views,
            pinned_sources: sources.into_iter().collect(),
            source_buffer_sig,
            validated: false,
        })
    }

    /// F5 Stage 2: confirm a candidate plan on a second real decode step. The step
    /// ran every node normally (no elision), so `self.views` now holds freshly
    /// built aliases; keep only the candidate nodes whose every output view is
    /// **byte-identical** (source, shape, strides, byte offset) to the one captured
    /// when the plan was built. This two-real-step confirmation (mirroring Stage 1's
    /// varying-set derivation) rejects any view whose geometry actually drifts — e.g.
    /// a position-indexed slice into a fixed-capacity buffer — before it is ever
    /// elided. Sources and the buffer-identity signature are recomputed from the
    /// surviving views. The plan is marked validated iff anything survives.
    pub(super) fn validate_decode_view_plan(
        &self,
        mut plan: DecodeViewPlan,
    ) -> Option<DecodeViewPlan> {
        let view_matches = |a: &ValueView, b: &ValueView| {
            a.source == b.source
                && a.shape == b.shape
                && a.strides == b.strides
                && a.byte_offset == b.byte_offset
        };
        // A node survives iff every one of its retained outputs still matches the
        // freshly rebuilt view this step.
        let mut surviving_nodes: HashSet<usize> = HashSet::new();
        let node_outputs = |pi: usize| self.plan[pi].outputs.clone();
        for &pi in &plan.elided_nodes {
            let ok = node_outputs(pi).iter().all(|ovid| {
                match (
                    plan.retained_views.iter().find(|(v, _)| v == ovid),
                    self.views.get(ovid),
                ) {
                    (Some((_, cached)), Some(fresh)) => view_matches(cached, fresh),
                    _ => false,
                }
            });
            if ok {
                surviving_nodes.insert(pi);
            }
        }
        if surviving_nodes.is_empty() {
            return None;
        }
        // Rebuild retained views / sources / signature from the survivors only,
        // using the freshly built (identical) views.
        let surviving_outputs: HashSet<ValueId> = surviving_nodes
            .iter()
            .flat_map(|&pi| self.plan[pi].outputs.clone())
            .collect();
        let mut retained_views = Vec::new();
        let mut sources: HashSet<ValueId> = HashSet::new();
        for ovid in surviving_outputs {
            let view = self.views.get(&ovid)?.clone();
            sources.insert(view.source);
            retained_views.push((ovid, view));
        }
        let mut source_buffer_sig = Vec::with_capacity(sources.len());
        for &src in &sources {
            let buf = self.buffers.get(&src)?;
            source_buffer_sig.push((src, buf.as_ptr() as usize, buf.len()));
        }
        plan.elided_nodes = surviving_nodes;
        plan.retained_views = retained_views;
        plan.pinned_sources = sources.into_iter().collect();
        plan.source_buffer_sig = source_buffer_sig;
        plan.validated = true;
        Some(plan)
    }

    /// Size (allocate or reuse) a backing buffer for every value from its
    /// resolved concrete shape. Initializers already hold their weights and are
    /// left untouched. Values whose shape is not (yet) in `resolved` — the
    /// data-dependent ones filled in during execution — are skipped here and
    /// sized just-in-time in the run loop.
    #[cfg(test)]
    pub(super) fn size_buffers(&mut self, resolved: &FastMap<ValueId, Vec<usize>>) -> Result<()> {
        self.size_buffers_excluding(resolved, &HashSet::new())
    }

    #[cfg(test)]
    pub(super) fn size_buffers_excluding(
        &mut self,
        resolved: &FastMap<ValueId, Vec<usize>>,
        excluded: &HashSet<ValueId>,
    ) -> Result<()> {
        self.size_buffers_filtered(resolved, |vid| excluded.contains(&vid))
    }

    pub(super) fn size_buffers_excluding_slice(
        &mut self,
        resolved: &FastMap<ValueId, Vec<usize>>,
        excluded: &[ValueId],
    ) -> Result<()> {
        self.size_buffers_filtered(resolved, |vid| excluded.contains(&vid))
    }

    pub(super) fn size_boundary_buffers(
        &mut self,
        resolved: &FastMap<ValueId, Vec<usize>>,
        external: &ExternalBindings<'_>,
    ) -> Result<()> {
        for index in 0..self.buffer_candidate_ids.len() {
            let vid = self.buffer_candidate_ids[index];
            if external.inputs.contains_key(&vid) || external.outputs.contains_key(&vid) {
                continue;
            }
            if !self.graph_output_set.contains(&vid)
                && self
                    .graph
                    .try_value(vid)
                    .is_some_and(|value| value.producer().is_some())
            {
                continue;
            }
            let dtype = self.value_dtypes[&vid];
            if dtype == DataType::String {
                continue;
            }
            let Some(dims) = resolved.get(&vid) else {
                continue;
            };
            self.ensure_buffer(vid, dtype, dims)?;
        }
        Ok(())
    }

    pub(super) fn size_buffers_filtered(
        &mut self,
        resolved: &FastMap<ValueId, Vec<usize>>,
        excluded: impl Fn(ValueId) -> bool,
    ) -> Result<()> {
        for index in 0..self.buffer_candidate_ids.len() {
            let vid = self.buffer_candidate_ids[index];
            if excluded(vid) {
                continue;
            }
            let dtype = self.value_dtypes[&vid];
            if dtype == DataType::String {
                continue;
            }
            let Some(dims) = resolved.get(&vid) else {
                continue;
            };
            self.ensure_buffer(vid, dtype, dims)?;
        }
        Ok(())
    }

    /// Resolved input shapes of a plan node, in positional order. An omitted
    /// optional input (`None` slot) has no shape; it takes an empty shape,
    /// which the run loop only ever pairs with an absent placeholder view.
    pub(super) fn node_input_shapes(
        plan: &NodePlan,
        resolved: &FastMap<ValueId, Vec<usize>>,
    ) -> Vec<Vec<usize>> {
        plan.inputs
            .iter()
            .map(|v| v.map(|vid| resolved[&vid].clone()).unwrap_or_default())
            .collect()
    }

    /// Advance the executor's pre-execution provider-artifact state machine.
    ///
    /// Every currently-resolved leaf kernel is compiled first, publishing any
    /// executor-scoped producer handles. The provider then receives the
    /// resulting readiness epoch and must report either an honest terminal
    /// outcome or a typed pending state. Pending and failed epochs are cached:
    /// another run with no newly compiled specialization returns the same typed
    /// error without calling the provider again. No caller may execute or enter
    /// capture until this method succeeds.
    pub(super) fn ensure_provider_artifacts_ready(
        &mut self,
        resolved: &FastMap<ValueId, Vec<usize>>,
    ) -> Result<()> {
        self.compile_ready_kernels(resolved)?;
        self.provider_artifact_readiness.finalize_if_needed(
            self.ep.as_ref(),
            self.artifact_config,
            &self.graph,
            &self.finalized_expert_banks,
        )
    }

    /// Compile every leaf kernel whose inputs are currently resolved.
    ///
    /// Unresolved leaves are deliberately skipped rather than guessed. A
    /// provider that needs one of them observes its missing producer and
    /// returns typed `Pending`, which blocks the plan until a later input
    /// specialization creates a concrete kernel and advances the readiness
    /// epoch.
    fn compile_ready_kernels(&mut self, resolved: &FastMap<ValueId, Vec<usize>>) -> Result<()> {
        let mut span = trace_span("session.kernel_compile_plan", "session");
        let cache_entries_before = self.cache.stats().entries;
        let mut compiled_nodes = 0_u64;
        let mut skipped_control_flow = 0_u64;
        let mut skipped_sequence = 0_u64;
        let mut skipped_unresolved = 0_u64;
        for i in 0..self.plan.len() {
            let node_id = self.plan[i].node_id;
            let node = self.graph.node(node_id);
            // Control-flow ops (If/Loop/Scan) are not leaf kernels — they execute
            // nested subgraphs through the executor's own path, so they have no
            // entry in the EP kernel registry and must not be compiled here.
            if !self.plan[i].graph_kernel && is_control_flow_op(&node.op_type, node.domain()) {
                if span.is_some() {
                    skipped_control_flow += 1;
                }
                continue;
            }
            // Sequence ops are executor-handled (they operate on sequence-of-
            // tensor values, not tensor views) — they have no EP kernel and must
            // not be compiled here, exactly like control-flow ops.
            if is_container_op(&node.op_type, node.domain()) {
                if span.is_some() {
                    skipped_sequence += 1;
                }
                continue;
            }
            if !self.plan[i]
                .inputs
                .iter()
                .all(|input| input.is_none_or(|value| resolved.contains_key(&value)))
            {
                if span.is_some() {
                    skipped_unresolved += 1;
                }
                continue;
            }
            if self.kernel_bindings[i].as_ref().is_some_and(|binding| {
                self.cache.contains(binding)
                    && binding.shape_facts == self.kernel_shape_facts[i]
                    && binding.shapes.len() == self.plan[i].inputs.len()
                    && binding.shapes.iter().zip(&self.plan[i].inputs).all(
                        |(bound_shape, input)| match input {
                            Some(value) => resolved
                                .get(value)
                                .is_some_and(|shape| shape == bound_shape),
                            None => bound_shape.is_empty(),
                        },
                    )
            }) {
                continue;
            }
            if span.is_some() {
                compiled_nodes += 1;
            }
            let input_shapes = Self::node_input_shapes(&self.plan[i], resolved);
            let input_dtypes = self.plan[i].input_dtypes.clone();
            let constant_inputs: Vec<bool> = self.plan[i]
                .inputs
                .iter()
                .map(|input| input.is_some_and(|vid| is_immutable_initializer(&self.graph, vid)))
                .collect();
            let constant_values = resolve_kernel_constant_inputs(
                &self.graph,
                &self.weights,
                &self.plan[i].inputs,
                &input_shapes,
            )?;
            let node = self.graph.node(node_id);
            let opset = effective_opset(&self.graph, node);
            let shape_facts = self.kernel_shape_facts[i];
            let graph_tokens = self.captured_graph_tokens_for_plan_index(i);
            let (_, key) = self.cache.get_or_create(
                node_id,
                node,
                &input_shapes,
                &input_dtypes,
                &constant_inputs,
                &constant_values,
                opset,
                shape_facts,
                self.artifact_config,
                &mut self.provider_artifact_readiness,
                self.ep.as_ref(),
                graph_tokens,
                self.plan[i]
                    .graph_kernel
                    .then_some(onnx_runtime_ep_api::GraphKernelRequest {
                        initializer_resolver: Some(&super::build::WeightStoreInitializerResolver(
                            self.weights.as_ref(),
                        )),
                        execution_resources: self.execution_resources.as_ref(),
                        scope: onnx_runtime_ep_api::GraphKernelScope::Executor {
                            provider: self.artifact_config.provider(),
                            executor: self.artifact_config.executor(),
                            generation: self.artifact_config.generation(),
                        },

                        graph: &self.graph,
                        node,
                        inputs: &self.plan[i].inputs,
                    }),
            )?;
            // Pre-populate the kernel binding so the first decode step already
            // hits the zero-alloc fast path for static-shape graphs.
            self.kernel_bindings[i] = Some(key);
        }
        if let Some(span) = span.as_mut() {
            span.set_args(
                Args::new()
                    .with("plan_len", self.plan.len() as u64)
                    .with("compiled_nodes", compiled_nodes)
                    .with("skipped_control_flow", skipped_control_flow)
                    .with("skipped_sequence", skipped_sequence)
                    .with("skipped_unresolved", skipped_unresolved)
                    .with("cache_entries_before", cache_entries_before as u64)
                    .with("cache_entries_after", self.cache.stats().entries as u64),
            );
        }
        Ok(())
    }

    pub(crate) fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    pub(crate) fn control_flow_stats(&self) -> ControlFlowStats {
        self.control_flow_stats
    }

    pub(crate) fn device_id(&self) -> onnx_runtime_ir::DeviceId {
        self.heterogeneous.as_deref().map_or_else(
            || self.ep.device_id(),
            |heterogeneous| heterogeneous.primary_device(),
        )
    }

    pub(crate) fn allocate_device_binding(
        &self,
        input_name: String,
        output_name: Option<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "persistent device-binding allocation",
            ));
        }
        let (expose_logical_input_shape, decode_freeze_safe_mask) =
            self.binding_input_shape_policy(&input_name, output_name.is_some());
        DeviceIoBinding::allocate(
            self.ep.clone(),
            DeviceBindingSpec {
                input_name,
                bind_input: true,
                output_name,
                dtype,
                physical_shape,
                logical_shape,
                expose_logical_input_shape,
                decode_freeze_safe_mask,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
    }

    pub(crate) fn allocate_device_binding_fixed_strides(
        &self,
        input_name: String,
        output_name: String,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        let bind_input = !input_name.is_empty();
        DeviceIoBinding::allocate(
            self.ep.clone(),
            DeviceBindingSpec {
                input_name,
                bind_input,
                output_name: Some(output_name),
                dtype,
                physical_shape,
                logical_shape,
                expose_logical_input_shape: bind_input,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: true,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_device_binding_committed(
        &self,
        input_name: String,
        output_name: Option<String>,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
        allocation_bytes: usize,
        committed_ranges: Vec<std::ops::Range<usize>>,
    ) -> Result<DeviceIoBinding> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "persistent committed device-binding allocation",
            ));
        }
        let (expose_logical_input_shape, decode_freeze_safe_mask) =
            self.binding_input_shape_policy(&input_name, output_name.is_some());
        DeviceIoBinding::allocate(
            self.ep.clone(),
            DeviceBindingSpec {
                input_name,
                bind_input: true,
                output_name,
                dtype,
                physical_shape,
                logical_shape,
                expose_logical_input_shape,
                decode_freeze_safe_mask,
                fixed_physical_strides: false,
                allocation_bytes: Some(allocation_bytes),
                committed_ranges: Some(committed_ranges),
            },
        )
    }

    /// Bind a buffer the **caller** allocated instead of allocating one here.
    ///
    /// # Safety
    ///
    /// See [`DeviceIoBinding::from_external_memory`]: the buffer must be large
    /// enough (checked), and must outlive the binding and every run that
    /// touches it (not checkable).
    pub(crate) unsafe fn device_binding_from_external_memory(
        &self,
        spec: crate::tensor::ExternalMemorySpec,
    ) -> Result<DeviceIoBinding> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "persistent external-memory device binding",
            ));
        }
        let crate::tensor::ExternalMemorySpec {
            input_name,
            bind_input,
            output_name,
            dtype,
            physical_shape,
            logical_shape,
            ptr,
            len_bytes,
        } = spec;
        let (expose_logical_input_shape, decode_freeze_safe_mask) = if bind_input {
            self.binding_input_shape_policy(&input_name, output_name.is_some())
        } else {
            (false, false)
        };
        // SAFETY: delegated to this function's contract.
        unsafe {
            DeviceIoBinding::from_external_memory(
                self.ep.clone(),
                DeviceBindingSpec {
                    input_name,
                    bind_input,
                    output_name,
                    dtype,
                    physical_shape,
                    logical_shape,
                    expose_logical_input_shape,
                    decode_freeze_safe_mask,
                    fixed_physical_strides: false,
                    allocation_bytes: None,
                    committed_ranges: None,
                },
                ptr,
                len_bytes,
            )
        }
    }

    pub(crate) fn allocate_device_output_binding(
        &self,
        output_name: String,
        dtype: DataType,
        physical_shape: Vec<usize>,
        logical_shape: Vec<usize>,
    ) -> Result<DeviceIoBinding> {
        if self.heterogeneous.is_some() {
            return Err(heterogeneous_api_error(
                "persistent output device-binding allocation",
            ));
        }
        DeviceIoBinding::allocate(
            self.ep.clone(),
            DeviceBindingSpec {
                input_name: String::new(),
                bind_input: false,
                output_name: Some(output_name),
                dtype,
                physical_shape,
                logical_shape,
                expose_logical_input_shape: false,
                decode_freeze_safe_mask: false,
                fixed_physical_strides: false,
                allocation_bytes: None,
                committed_ranges: None,
            },
        )
    }

    fn build_input_binding_shape_policies(
        graph: &Graph,
        plan: &[NodePlan],
        input_index: &HashMap<String, ValueId>,
    ) -> FastMap<ValueId, InputBindingShapePolicy> {
        if input_index.is_empty() {
            return FastMap::default();
        }
        // `(found_in_plan, all_physical_capacity, requires_physical_capacity, all_direct_padded)` per input.
        let mut stats: FastMap<ValueId, (bool, bool, bool, bool)> = FastMap::default();
        stats.reserve(input_index.len());
        for &vid in input_index.values() {
            stats.insert(vid, (false, true, false, true));
        }
        for entry in plan {
            let node = graph.node(entry.node_id);
            for (slot, value) in entry.inputs.iter().enumerate() {
                if let Some(vid) = value
                    && let Some((found, all_physical, requires_physical, all_direct_padded)) =
                        stats.get_mut(vid)
                {
                    *found = true;
                    if *all_physical && !kernel_input_uses_physical_capacity(node, slot) {
                        *all_physical = false;
                    }
                    if !*requires_physical && kernel_input_requires_physical_capacity(node, slot) {
                        *requires_physical = true;
                    }
                    if *all_direct_padded && !kernel_input_uses_padded_capacity(node, slot) {
                        *all_direct_padded = false;
                    }
                }
            }
        }
        let mask_index = MaskConeIndex::new(graph);
        let mut policies: FastMap<ValueId, InputBindingShapePolicy> = FastMap::default();
        policies.reserve(stats.len());
        for (vid, (found, all_physical, requires_physical, all_direct_padded)) in stats {
            let uses_physical_capacity = found && all_physical;
            let requires_physical_capacity = found && requires_physical;
            let uses_padded_capacity = (found
                && all_direct_padded
                && !mask_index.binding_shape_result_is_observed(graph, vid))
                || mask_index.mask_binding_feeds_capacity_form_attention(graph, vid);
            let decode_freeze_safe_mask =
                mask_index.mask_binding_feeds_additive_causal_builder(graph, vid);
            policies.insert(
                vid,
                InputBindingShapePolicy {
                    uses_physical_capacity,
                    requires_physical_capacity,
                    uses_padded_capacity,
                    decode_freeze_safe_mask,
                },
            );
        }
        // Any symbolic dimension shared with an input that always exposes its
        // logical extent (e.g., sliding-window KV sharing `past_tokens` with
        // full-attention KV) cannot simultaneously be bound to physical
        // capacity by another input without causing `SymbolConflict`. Ignore
        // axis 0 (`batch`), which agrees between physical and logical shapes,
        // and never downgrade an input whose consumer *requires* physical
        // capacity (such as `KvCacheCapacityAppend`).
        let mut logical_only_symbols: HashSet<SymbolId> = HashSet::new();
        for (&vid, policy) in &policies {
            if !policy.uses_physical_capacity && !policy.uses_padded_capacity {
                for dim in graph.value(vid).shape().iter().skip(1) {
                    if let Dim::Symbolic(sym) = dim {
                        logical_only_symbols.insert(*sym);
                    }
                }
            }
        }
        if !logical_only_symbols.is_empty() {
            for (&vid, policy) in &mut policies {
                if !policy.requires_physical_capacity
                    && (policy.uses_physical_capacity || policy.uses_padded_capacity)
                    && graph.value(vid).shape().iter().skip(1).any(|dim| {
                        matches!(dim, Dim::Symbolic(sym) if logical_only_symbols.contains(sym))
                    })
                {
                    policy.uses_physical_capacity = false;
                    policy.uses_padded_capacity = false;
                }
            }
        }
        policies
    }

    fn binding_input_shape_policy(&self, input_name: &str, binds_output: bool) -> (bool, bool) {
        let Some(&input) = self.input_index.get(input_name) else {
            return (false, false);
        };
        let policy = self
            .input_binding_shape_policies
            .get(&input)
            .copied()
            .unwrap_or_default();
        let exposes_logical_shape = if binds_output {
            !policy.uses_physical_capacity
        } else {
            if !policy.uses_padded_capacity {
                self.report_padded_capacity_decline(input);
            }
            !policy.uses_padded_capacity
        };
        (exposes_logical_shape, policy.decode_freeze_safe_mask)
    }

    #[cfg(test)]
    pub(super) fn binding_consumers_use_physical_capacity(&self, input: ValueId) -> bool {
        self.input_binding_shape_policies
            .get(&input)
            .is_some_and(|policy| policy.uses_physical_capacity)
    }

    /// Name the direct consumers of `input` that are **not** padded-capacity-safe
    /// — the ones that force the binding to expose its logical valid length and
    /// therefore forfeit CUDA-graph capture. The predicate itself only answers
    /// yes/no, so bring-up on a new architecture otherwise has to re-derive the
    /// offender from the graph by hand; report it instead of inferring it.
    pub(super) fn padded_capacity_offenders(&self, input: ValueId) -> Vec<String> {
        let mut offenders = Vec::new();
        for plan in &self.plan {
            for (slot, value) in plan.inputs.iter().enumerate() {
                if *value != Some(input) {
                    continue;
                }
                let node = self.graph.node(plan.node_id);
                if let Some(described) = describe_non_padded_consumer(node, slot) {
                    offenders.push(described);
                }
            }
        }
        offenders
    }

    #[cfg(test)]
    pub(super) fn binding_consumers_use_padded_capacity(&self, input: ValueId) -> bool {
        let padded = self
            .input_binding_shape_policies
            .get(&input)
            .is_some_and(|policy| policy.uses_padded_capacity);
        if !padded {
            self.report_padded_capacity_decline(input);
        }
        padded
    }

    /// Emit the attribution for a padded-capacity decline. Gated behind
    /// `ONNX_GENAI_CUDA_DEBUG_MASK_CAPACITY` so the default path stays silent,
    /// matching the RMSNorm-fold attribution added in #1671.
    fn report_padded_capacity_decline(&self, input: ValueId) {
        if !std::env::var("ONNX_GENAI_CUDA_DEBUG_MASK_CAPACITY").is_ok_and(|v| v != "0") {
            return;
        }
        let offenders = self.padded_capacity_offenders(input);
        if offenders.is_empty() {
            return;
        }
        eprintln!(
            "mask_capacity_decline: non-capacity-aware consumer(s) {}",
            offenders.join(", ")
        );
        // The direct-consumer list only explains the fast path. When the
        // topology-gated fallbacks also declined, name the reason each gave.
        // `Disqualify` drives static freezing; `Allow` is the weaker
        // decode-freeze-safe classification that actually decides whether a
        // single-token decode step may still capture, so report both.
        let mask_index = MaskConeIndex::new(&self.graph);
        if let Err(reason) =
            mask_index.mask_cone_walk(&self.graph, input, ShapeConsumptionPolicy::Disqualify)
        {
            eprintln!("mask_capacity_decline: static freeze rejected: {reason}");
        }
        match mask_index.mask_cone_walk(&self.graph, input, ShapeConsumptionPolicy::Allow) {
            Err(reason) => {
                eprintln!("mask_capacity_decline: decode-freeze-safe rejected: {reason}")
            }
            Ok(_) => eprintln!(
                "mask_capacity_decline: decode-freeze-safe HOLDS (capture may still proceed)"
            ),
        }
    }

    #[cfg(test)]
    pub(super) fn binding_mask_is_decode_freeze_safe(&self, input: ValueId) -> bool {
        self.input_binding_shape_policies
            .get(&input)
            .is_some_and(|policy| policy.decode_freeze_safe_mask)
    }

    /// The compiled graph, retained for the §55.4 EPContext dump path: the
    /// exporter needs the (post-optimize) graph to serialise a `*_ctx.onnx`
    /// context-cache model with compiled partitions spliced out.
    pub(crate) fn graph(&self) -> &Graph {
        &self.graph
    }

    pub(crate) fn host_graph_op(&self) -> Option<&Node> {
        self.plan.iter().find_map(|planned| {
            let node = self.graph.node(planned.node_id);
            (planned.managed_strings
                || is_container_op(&node.op_type, node.domain())
                || (!planned.graph_kernel && is_control_flow_op(&node.op_type, node.domain())))
            .then_some(node)
        })
    }

    pub(crate) fn execution_provider_fallback_report(
        &self,
    ) -> Option<&ExecutionProviderFallbackReport> {
        self.execution_provider_fallback_report.as_ref()
    }

    pub(crate) fn heterogeneous_placement_report(&self) -> Option<&str> {
        self.heterogeneous
            .as_deref()
            .map(crate::hetero::HeterogeneousExecutor::placement_report)
    }

    /// Attach the shared runtime trace context. When enabled, the executor opens
    /// one span per executed op so kernels can attach kernel-variant and
    /// capture-rejection reasons. Propagated to any already-built child
    /// (control-flow subgraph) executors so nested ops are traced too.
    pub(crate) fn set_trace_context(&mut self, trace: TraceContext) {
        if let Some(heterogeneous) = self.heterogeneous.as_mut() {
            heterogeneous.set_trace_context(trace.clone());
        }
        for child in self.subgraph_execs.values_mut() {
            child.set_trace_context(trace.clone());
        }
        self.trace = trace;
    }

    /// Enable/disable dead-value buffer release, propagating to control-flow
    /// child executors so a Scan/Loop body frees its intermediates too -- the
    /// vision encoder's per-image Scan bodies are a large part of its live set.
    pub(crate) fn set_release_dead_values(&mut self, enabled: bool) {
        for child in self.subgraph_execs.values_mut() {
            child.set_release_dead_values(enabled);
        }
        self.release_dead_values_enabled = enabled;
    }

    /// Live weight bytes backing the graph, needed alongside [`Self::graph`] so
    /// the EPContext dump can encode initializers into the context model.
    pub(crate) fn weights(&self) -> &Arc<WeightStore> {
        &self.weights
    }

    pub(crate) fn instance_id(&self) -> ExecutorInstanceId {
        self.instance_id
    }

    /// Warmup: re-touch the shape-keyed cache for the compiled plan so the first
    /// real `run` sees only cache hits (§11.3). Only meaningful for fully-static
    /// graphs, whose plan shapes are known at build; symbolic graphs cannot be
    /// pre-compiled without a concrete shape and warm up on their first `run`.
    pub(crate) fn warmup(&mut self) -> Result<()> {
        if self.has_symbols {
            return Ok(());
        }
        let empty = HashMap::new();
        let resolved = self.resolve_all(&empty)?;
        self.ensure_provider_artifacts_ready(&resolved)
    }
}

/// Pre-evaluate deterministic multi-op pure-constant weight derivation
/// subgraphs (e.g. PyTorch `weight_norm` `weight_g * weight_v / ||weight_v||_2`
/// or constant Snake activation factors) once on CPU before accelerator EP
/// partitioning.
///
/// Guards preserve compact BF16/FP16/FP8 `Cast -> Conv/MatMul` fusions
/// (single-op widening `Cast`s feeding runtime nodes are never folded), skip
/// graphs with control-flow subgraphs, and bound materialized bytes to
/// `dead_source_bytes + 64 MiB` so folding never inflates small constants.
fn fold_constant_weight_subgraphs(
    graph: &mut Graph,
    weights: &Arc<WeightStore>,
    fallback_ep: Option<&Arc<dyn ExecutionProvider>>,
    limits: &onnx_runtime_loader::OnnxLoadLimits,
) {
    if graph.num_nodes() < 4 || graph.initializers().is_empty() {
        return;
    }
    // Skip graphs with any inline or indexed subgraphs (lexical capture safety).
    if !graph.subgraphs().is_empty()
        || graph.nodes().values().any(|n| {
            n.attributes.values().any(|a| {
                matches!(
                    a,
                    onnx_runtime_ir::Attribute::Graph(_) | onnx_runtime_ir::Attribute::Graphs(_)
                )
            })
        })
    {
        return;
    }
    let Ok(order) = graph.topological_order() else {
        return;
    };
    let graph_inputs: HashSet<ValueId> = graph.inputs().iter().copied().collect();
    let graph_outputs: HashSet<ValueId> = graph.outputs().iter().copied().collect();

    let is_foldable_op = |n: &Node| -> bool {
        n.is_default_domain()
            && n.overload.is_empty()
            && !n.has_runtime_artifact()
            && matches!(
                n.op_type.as_str(),
                "Cast"
                    | "CastLike"
                    | "Mul"
                    | "Add"
                    | "Sub"
                    | "Div"
                    | "Max"
                    | "Min"
                    | "ReduceSum"
                    | "ReduceMean"
                    | "ReduceL2"
                    | "Sqrt"
                    | "Exp"
                    | "Reciprocal"
                    | "Abs"
                    | "Neg"
                    | "Pow"
                    | "Sigmoid"
                    | "Tanh"
                    | "Sin"
                    | "Cos"
                    | "Reshape"
                    | "Unsqueeze"
                    | "Squeeze"
                    | "Transpose"
                    | "Slice"
                    | "Concat"
                    | "Clip"
            )
    };

    let mut const_val_depth: HashMap<ValueId, usize> = HashMap::new();
    for &vid in graph.initializers().keys() {
        if graph.is_constant_initializer(vid)
            && graph.value(vid).producer().is_none()
            && !graph_inputs.contains(&vid)
            && !matches!(
                graph.value(vid).dtype(),
                DataType::String | DataType::Undefined
            )
        {
            const_val_depth.insert(vid, 0);
        }
    }

    let mut candidate_nodes: Vec<(NodeId, usize)> = Vec::new();
    let mut candidate_set: HashSet<NodeId> = HashSet::new();
    for &nid in &order {
        let node = graph.node(nid);
        if !is_foldable_op(node) {
            continue;
        }
        let non_empty_ins: Vec<ValueId> = node.inputs().iter().copied().flatten().collect();
        if node.outputs().is_empty() || node.outputs().iter().any(Option::is_none) {
            continue;
        }
        let non_empty_outs: Vec<ValueId> = node.outputs().iter().copied().flatten().collect();
        if non_empty_ins.is_empty() {
            continue;
        }
        if !non_empty_ins
            .iter()
            .all(|v| const_val_depth.contains_key(v))
        {
            continue;
        }
        if non_empty_outs.iter().any(|&v| {
            graph_outputs.contains(&v)
                || matches!(
                    graph.value(v).dtype(),
                    DataType::String | DataType::Undefined
                )
        }) {
            continue;
        }
        let max_in_depth = non_empty_ins
            .iter()
            .map(|v| const_val_depth[v])
            .max()
            .unwrap_or(0);
        let depth = max_in_depth + 1;
        for &out in &non_empty_outs {
            const_val_depth.insert(out, depth);
        }
        candidate_nodes.push((nid, depth));
        candidate_set.insert(nid);
    }

    // Drop single-op widening Cast(BF16/FP16/FP8 -> F32) nodes whose outputs
    // feed runtime nodes directly so HalfConv3d / TransposedHalfMatMul keep
    // compact 2-byte weights.
    let mut folded_set = candidate_set;
    loop {
        let before = folded_set.len();
        let next: HashSet<NodeId> = folded_set
            .iter()
            .copied()
            .filter(|&nid| {
                let node = graph.node(nid);
                let is_bare_half_widen = node.op_type == "Cast"
                    && node.inputs().first().copied().flatten().is_some_and(|src| {
                        matches!(
                            graph.value(src).dtype(),
                            DataType::BFloat16 | DataType::Float16 | DataType::Float8E4M3FN
                        )
                    })
                    && node
                        .outputs()
                        .first()
                        .copied()
                        .flatten()
                        .is_some_and(|dst| graph.value(dst).dtype() == DataType::Float32);
                if is_bare_half_widen {
                    let dst = node.outputs()[0].unwrap();
                    let consumers = graph.consumers(dst);
                    if consumers.is_empty() || consumers.iter().any(|c| !folded_set.contains(c)) {
                        return false;
                    }
                }
                node.inputs().iter().copied().flatten().all(|v| {
                    const_val_depth.get(&v).copied() == Some(0)
                        || graph
                            .value(v)
                            .producer()
                            .is_some_and(|p| folded_set.contains(&p))
                })
            })
            .collect();
        folded_set = next;
        if folded_set.len() == before {
            break;
        }
    }

    let folded_nodes: Vec<NodeId> = candidate_nodes
        .iter()
        .filter(|(nid, _)| folded_set.contains(nid))
        .map(|&(nid, _)| nid)
        .collect();
    let max_depth = candidate_nodes
        .iter()
        .filter(|(nid, _)| folded_set.contains(nid))
        .map(|&(_, d)| d)
        .max()
        .unwrap_or(0);
    if folded_nodes.len() < 4 || max_depth < 2 {
        return;
    }
    // Wait: ensure `sub` runs `prepare_execution` (normalizes `CastLike` / domains).

    // Collect boundary values (produced by folded_set, consumed outside folded_set).
    let mut boundary_values: Vec<ValueId> = Vec::new();
    let mut boundary_seen: HashSet<ValueId> = HashSet::new();
    for &nid in &folded_nodes {
        for out in graph.node(nid).outputs().iter().copied().flatten() {
            if graph.consumers(out).iter().any(|c| !folded_set.contains(c))
                && boundary_seen.insert(out)
            {
                boundary_values.push(out);
            }
        }
    }
    if boundary_values.is_empty() {
        return;
    }

    // Estimate memory bound: materialized boundary bytes must not inflate past
    // dead source initializer bytes + 64 MiB.
    let value_static_bytes = |vid: ValueId| -> Option<usize> {
        let v = graph.value(vid);
        let dims = onnx_runtime_ir::as_static_shape(v.tensor_shape()?)?;
        let numel = onnx_runtime_ir::checked_numel(&dims)?;
        v.dtype().checked_storage_bytes(numel)
    };
    let mut boundary_bytes = 0usize;
    for &vid in &boundary_values {
        let Some(b) = value_static_bytes(vid) else {
            return;
        };
        boundary_bytes = boundary_bytes.saturating_add(b);
    }

    let mut source_inits: Vec<ValueId> = Vec::new();
    let mut source_init_set: HashSet<ValueId> = HashSet::new();
    for &nid in &folded_nodes {
        for inp in graph.node(nid).inputs().iter().copied().flatten() {
            if const_val_depth.get(&inp).copied() == Some(0) && source_init_set.insert(inp) {
                source_inits.push(inp);
            }
        }
    }
    let mut dead_inits: Vec<ValueId> = Vec::new();
    let mut dead_source_bytes = 0usize;
    for &vid in &source_inits {
        if !graph_outputs.contains(&vid)
            && graph.consumers(vid).iter().all(|c| folded_set.contains(c))
        {
            dead_inits.push(vid);
            if let Some(b) = value_static_bytes(vid) {
                dead_source_bytes = dead_source_bytes.saturating_add(b);
            }
        }
    }
    // Bound both materialized boundary outputs AND peak single-node CPU
    // intermediate size so small constants cannot expand into huge CPU
    // temporaries before reduction/slicing.
    let max_intermediate_cap = dead_source_bytes
        .max(64 << 20)
        .saturating_mul(2)
        .min(2 << 30);
    for &nid in &folded_nodes {
        for out in graph.node(nid).outputs().iter().copied().flatten() {
            let Some(out_bytes) = value_static_bytes(out) else {
                return;
            };
            if out_bytes > max_intermediate_cap {
                return;
            }
        }
    }
    if boundary_bytes == 0 || boundary_bytes > dead_source_bytes.saturating_add(64 << 20) {
        return;
    }

    let Ok(cpu_ep) = resolve_cpu_fallback(fallback_ep) else {
        return;
    };

    // Build an isolated zero-input CPU graph containing only `folded_nodes`.
    let mut sub = Graph::new();
    for (domain, version) in graph.opset_imports() {
        sub.set_opset_import(domain.clone(), *version);
    }
    let mut vid_map: HashMap<ValueId, ValueId> = HashMap::new();
    let mut map_val = |sub: &mut Graph, orig: ValueId| -> ValueId {
        if let Some(&mapped) = vid_map.get(&orig) {
            return mapped;
        }
        let v = graph.value(orig);
        let mapped = match &v.name {
            Some(name) => sub.create_named_value(
                name.clone(),
                v.dtype(),
                v.tensor_shape().map(|s| s.to_vec()).unwrap_or_default(),
            ),
            None => sub.create_value(
                v.dtype(),
                v.tensor_shape().map(|s| s.to_vec()).unwrap_or_default(),
            ),
        };
        vid_map.insert(orig, mapped);
        mapped
    };
    for &orig in &source_inits {
        let mapped = map_val(&mut sub, orig);
        if let Some(w) = graph.initializers().get(&orig) {
            sub.set_initializer(mapped, w.clone());
        }
    }
    for (idx, &nid) in folded_nodes.iter().enumerate() {
        let orig = graph.node(nid);
        let ins: Vec<Option<ValueId>> = orig
            .inputs()
            .iter()
            .map(|opt| opt.map(|v| map_val(&mut sub, v)))
            .collect();
        let outs: Vec<ValueId> = orig
            .outputs()
            .iter()
            .map(|opt| {
                opt.map(|v| map_val(&mut sub, v))
                    .unwrap_or_else(|| sub.create_value(DataType::Undefined, vec![]))
            })
            .collect();
        let mut cloned = Node::new(NodeId(idx as u32), orig.op_type.clone(), ins, outs);
        cloned.name = orig.name.clone();
        cloned.attributes = orig.attributes.clone();
        cloned.version = orig.version;
        sub.insert_node(cloned);
    }
    for &orig in &boundary_values {
        let mapped = vid_map[&orig];
        sub.add_output(mapped);
    }
    if prepare_execution(&mut sub).is_err() {
        return;
    }

    let Ok(mut sub_exec) = Executor::build_single(
        sub,
        Arc::clone(weights),
        cpu_ep,
        BuildPlacement {
            require_cuda: false,
            log_growing_symbols: false,
            hetero_enabled: false,
            ordered_probe: false,
            preserve_single_opset: false,
        },
        None,
        None,
        None,
        limits,
        None,
        None,
    ) else {
        return;
    };
    let Ok(tensors) = sub_exec.run(&[]) else {
        return;
    };
    if tensors.len() != boundary_values.len() {
        return;
    }

    // Splice evaluated boundary tensors into `graph` as immutable initializers
    // and remove all folded constant nodes + dead source initializers.
    graph.remove_nodes(&folded_nodes);
    for (orig_vid, tensor) in boundary_values.into_iter().zip(tensors) {
        let data = onnx_runtime_ir::TensorData::from_raw(
            tensor.dtype,
            tensor.shape.clone(),
            tensor.as_bytes().to_vec(),
        );
        graph.set_initializer(orig_vid, WeightRef::Inline(Arc::new(data)));
    }
    for dead in dead_inits {
        if graph.consumers(dead).is_empty() {
            graph.remove_initializer(dead);
        }
    }
}

#[cfg(test)]
mod constant_weight_fold_tests {
    use super::*;
    use onnx_runtime_ir::{
        Attribute, DataType, Graph, Node, NodeId, TensorData, WeightRef, static_shape,
    };

    #[test]
    fn fold_constant_weight_subgraphs_folds_weight_norm_and_preserves_bare_half_cast() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 24);
        let x = g.create_named_value("x", DataType::Float32, static_shape([1, 2, 4]));
        let wv = g.create_named_value("wv", DataType::Float32, static_shape([2, 2, 1]));
        let wg = g.create_named_value("wg", DataType::Float32, static_shape([2, 1, 1]));
        let axes = g.create_named_value("axes", DataType::Int64, static_shape([2]));
        let eps = g.create_named_value("eps", DataType::Float32, static_shape([1]));
        g.add_input(x);
        g.set_initializer(
            wv,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![2, 2, 1],
                [3.0f32, 4.0, 0.0, 5.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ))),
        );
        g.set_initializer(
            wg,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![2, 1, 1],
                [10.0f32, 2.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            ))),
        );
        g.set_initializer(
            axes,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![2],
                [1i64, 2].iter().flat_map(|v| v.to_le_bytes()).collect(),
            ))),
        );
        g.set_initializer(
            eps,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                1e-12f32.to_le_bytes().to_vec(),
            ))),
        );

        let sq = g.create_value(DataType::Float32, static_shape([2, 2, 1]));
        let sum = g.create_value(DataType::Float32, static_shape([2, 1, 1]));
        let norm = g.create_value(DataType::Float32, static_shape([2, 1, 1]));
        let clamped = g.create_value(DataType::Float32, static_shape([2, 1, 1]));
        let unit = g.create_value(DataType::Float32, static_shape([2, 2, 1]));
        let w_eff = g.create_value(DataType::Float32, static_shape([2, 2, 1]));
        let y = g.create_named_value("y", DataType::Float32, static_shape([1, 2, 4]));

        g.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(wv), Some(wv)],
            vec![sq],
        ));
        let mut rsum = Node::new(
            NodeId(1),
            "ReduceSum",
            vec![Some(sq), Some(axes)],
            vec![sum],
        );
        rsum.attributes.insert("keepdims".into(), Attribute::Int(1));
        g.insert_node(rsum);
        g.insert_node(Node::new(NodeId(2), "Sqrt", vec![Some(sum)], vec![norm]));
        g.insert_node(Node::new(
            NodeId(3),
            "Max",
            vec![Some(norm), Some(eps)],
            vec![clamped],
        ));
        g.insert_node(Node::new(
            NodeId(4),
            "Div",
            vec![Some(wv), Some(clamped)],
            vec![unit],
        ));
        g.insert_node(Node::new(
            NodeId(5),
            "Mul",
            vec![Some(unit), Some(wg)],
            vec![w_eff],
        ));
        g.insert_node(Node::new(
            NodeId(6),
            "Conv",
            vec![Some(x), Some(w_eff)],
            vec![y],
        ));
        g.add_output(y);

        // Also attach a bare BF16 -> F32 Cast feeding a runtime Add; must NOT be folded.
        let bf = g.create_named_value("bf", DataType::BFloat16, static_shape([1, 2, 4]));
        g.set_initializer(
            bf,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::BFloat16,
                vec![1, 2, 4],
                vec![0u8; 16],
            ))),
        );
        let bf_f32 = g.create_value(DataType::Float32, static_shape([1, 2, 4]));
        let mut cast = Node::new(NodeId(7), "Cast", vec![Some(bf)], vec![bf_f32]);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(DataType::Float32.to_onnx() as i64),
        );
        g.insert_node(cast);
        let y2 = g.create_named_value("y2", DataType::Float32, static_shape([1, 2, 4]));
        g.insert_node(Node::new(
            NodeId(8),
            "Add",
            vec![Some(y), Some(bf_f32)],
            vec![y2],
        ));
        g.add_output(y2);

        let weights = Arc::new(WeightStore::new());
        fold_constant_weight_subgraphs(
            &mut g,
            &weights,
            None,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        );

        // All 6 weight_norm nodes folded into `w_eff`; dead source initializers removed;
        // bare BF16 Cast remains untouched.
        assert_eq!(
            g.num_nodes(),
            3,
            "only Conv, bare BF16 Cast, and Add should remain"
        );
        assert!(g.initializers().contains_key(&w_eff));
        assert!(!g.initializers().contains_key(&wv));
        assert!(!g.initializers().contains_key(&wg));
        let folded_bytes = weights
            .bytes(g.initializers().get(&w_eff).unwrap())
            .unwrap();
        let vals: Vec<f32> = folded_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        // [3/5*10, 4/5*10, 0/5*2, 5/5*2] = [6.0, 8.0, 0.0, 2.0]
        assert_eq!(vals, vec![6.0, 8.0, 0.0, 2.0]);
    }
}
