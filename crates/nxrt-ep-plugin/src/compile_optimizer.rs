//! EP-owned rewrites inside the partition ORT has already committed.
//!
//! A rewrite is admitted only when the plugin can execute the entire result
//! using the original boundary. Rejection leaves the already claimed graph
//! intact; it never changes placement or requests a fallback provider.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use nxrt_ep_api::ExecutionProvider;
use nxrt_ep_api::executor_artifacts::ExecutorKernelScope;
use nxrt_ir::graph_rewrite::{ClosedReplacement, OptimizationPass, PassContext};
use nxrt_ir::pattern::MatchSession;
use nxrt_ir::{Graph, GraphView, GraphViewCache, Node, NodeId, ValueId};
use nxrt_optimizer::DeadNodeElimination;
use nxrt_tracer::Args;

use crate::compute::ShapeInference;
use crate::ep::{self, KernelRegistryEntry, OperatorExclusions};
use crate::initializer_metadata::seed_metadata;

pub(crate) fn optimize<'a>(
    original: &'a Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Cow<'a, Graph>, String> {
    let mut graph = seed_metadata(original, metadata);
    let mut admitted = Cow::Borrowed(original);
    let context = PassContext::new();
    for pass in provider
        .partition_preparation_passes()
        .into_iter()
        .chain(provider.custom_passes())
    {
        // IR clones share immutable payload owners, including expert banks.
        let mut candidate = graph.as_ref().clone();
        nxrt_optimizer::run_passes(&mut candidate, std::slice::from_ref(&pass), &context)
            .map_err(|error| format!("pass '{}': {error}", pass.name()))?;
        DeadNodeElimination
            .run(&mut candidate, &context)
            .map_err(|error| format!("pass '{}' dead-node cleanup: {error}", pass.name()))?;
        candidate.validate().map_err(|errors| {
            format!(
                "pass '{}' produced invalid IR: {errors:?}; fix the EP rewrite",
                pass.name()
            )
        })?;
        let admission = admit(original, &candidate, provider, entries, exclusions);

        if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
            let mut span = trace.span("plugin.compile_rewrite", "optimize");
            span.set_args(
                Args::new()
                    .with("pass", pass.name().to_string())
                    .with("accepted", admission.is_ok())
                    .with(
                        "reason",
                        admission.as_ref().err().cloned().unwrap_or_default(),
                    )
                    .with("nodes_before", graph.num_nodes() as u64)
                    .with("nodes_after", candidate.num_nodes() as u64),
            );
        }
        // Stages may introduce an intermediate op that a later EP pass
        // consumes. Keep composing structurally valid proposals; publish only
        // the most recent fully executable checkpoint.
        if admission.is_ok() {
            admitted = Cow::Owned(candidate.clone());
        }
        graph = Cow::Owned(candidate);
    }
    Ok(admitted)
}

/// Prove a closed whole-graph rewrite before ORT cuts the source into
/// per-node claims. Source kernels eliminated by fusion need not execute.
pub(crate) fn rewritten_whole_graph_claim(
    original: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    constants: &HashSet<String>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Option<nxrt_ep_api::abi::SubgraphClaim>, String> {
    if original
        .nodes()
        .values()
        .any(|node| excludes_source(node, original, entries, exclusions))
    {
        return Ok(None);
    }
    let mut source = original.clone();
    let mut inputs = source.inputs().to_vec();
    for (value, info) in source.values().iter() {
        if info.producer().is_none()
            && info
                .name
                .as_ref()
                .is_some_and(|name| constants.contains(name))
            && !inputs.contains(&value)
        {
            inputs.push(value);
        }
    }
    source.set_inputs(inputs);
    let seeded = seed_metadata(&source, metadata);
    if !provider.admits_whole_partition(seeded.as_ref()) {
        let proposed = optimize(&source, metadata, provider, entries, exclusions)?;
        if proposed.num_nodes() >= original.num_nodes()
            || admit(&source, &proposed, provider, entries, exclusions).is_err()
        {
            return Ok(None);
        }
    }
    whole_graph_claim(original)
}

pub(super) fn whole_graph_claim(
    original: &Graph,
) -> Result<Option<nxrt_ep_api::abi::SubgraphClaim>, String> {
    if original.nodes().is_empty() {
        return Ok(None);
    }
    let cache = GraphViewCache::build(original)
        .map_err(|error| format!("whole-graph claim cache: {error}"))?;
    let view = GraphView::new(original, &cache);
    let mut inputs = Vec::new();
    let nodes = view.nodes().collect::<Vec<_>>();
    for &node in &nodes {
        for value in view.node_dependencies(node) {
            if view.producer(value).is_none() {
                let value = view.value_id(value);
                if !inputs.contains(&value) {
                    inputs.push(value);
                }
            }
        }
    }
    Ok(Some(nxrt_ep_api::abi::SubgraphClaim {
        ep_id: nxrt_ep_api::EpId(0),
        node_ids: nodes.into_iter().map(|node| view.node_id(node)).collect(),
        input_values: inputs,
        output_values: original
            .outputs()
            .iter()
            .copied()
            .filter(|&value| original.value(value).producer().is_some())
            .collect(),
        meta_def: None,
    }))
}

pub(super) struct DeviceRewrite {
    pub graph: Graph,
    pub graph_kernels: HashSet<NodeId>,
}

/// Device compilation can change the computation but not the source of any
/// runtime operand. Only schema shape operands with checked Host metadata can
/// disappear from the region boundary. Nothing from the matcher graph is bound.
pub(super) fn device_initializer_rewrite(
    original: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    owned: &[ValueId],
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Option<DeviceRewrite>, String> {
    let passes = provider.custom_passes();
    if passes.is_empty()
        || !original.subgraphs().is_empty()
        || original.nodes().values().any(|node| {
            node.has_runtime_artifact()
                // The reader imports overloads only via the host's verified
                // model-function channel. A spelling alone proves nothing.
                || (!node.overload.is_empty() && node.verified_function_specialization().is_none())
                || excludes_source(node, original, entries, exclusions)
        })
    {
        return Ok(None);
    }

    let seeded = seed_metadata(original, metadata);
    let slots: HashMap<_, _> = owned.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let order = original.topological_order().map_err(|e| e.to_string())?;
    let matcher = MatchSession::new(original).map_err(|e| e.to_string())?;
    let mut rewritten = Cow::Borrowed(original);
    let mut claimed = HashSet::new();
    for pass in passes {
        for proposal in pass
            .closed_replacements(seeded.as_ref())
            .map_err(|error| format!("Device claim rewrite '{}': {error}", pass.name()))?
        {
            if (proposal.replacement.has_runtime_artifact()
                && !proposal.replacement.has_unbound_required_runtime_artifact())
                || !proposal.replacement.overload.is_empty()
                || proposal
                    .replacement
                    .verified_function_specialization()
                    .is_some()
            {
                continue;
            }
            let Some(region) = closed_region(
                &matcher,
                original,
                &order,
                &claimed,
                &proposal,
                |id, members| {
                    slots.contains_key(&id)
                        && matches!(
                            seeded.initializers().get(&id),
                            Some(nxrt_ir::WeightRef::Inline(tensor))
                                if original.value(id).name.as_ref()
                                    .and_then(|name| metadata.get(name))
                                    .is_some_and(|fact| Arc::ptr_eq(tensor, fact))
                        )
                        && original.uses(id).into_iter().all(|(node, slot)| {
                            !members.contains(&node)
                                || crate::shared_shapes::native_shape_operands(original.node(node))
                                    .is_some_and(|slots| slots.contains(&(slot as usize)))
                        })
                },
            ) else {
                continue;
            };
            if region
                .members
                .iter()
                .any(|&id| !original.node(id).overload.is_empty())
            {
                continue;
            }
            claimed.extend(region.members.iter().copied());
            apply_replacement(
                rewritten.to_mut(),
                proposal.replacement,
                &region.members,
                region.version,
            );
        }
    }
    let Cow::Owned(rewritten) = rewritten else {
        return Ok(None);
    };
    // Overloaded siblings were neither removed nor replaced, and this pass
    // never edits surviving nodes' slots or initializer descriptors. Check
    // the two dependencies outside the node itself: effective schema (a
    // replacement can add an import) and routing to owned initializer slots.
    for node in original
        .nodes()
        .values()
        .filter(|node| !node.overload.is_empty())
    {
        if original.effective_opset(node) != rewritten.effective_opset(node)
            || node.input_values().any(|id| {
                original.is_initializer(id)
                    && (!slots.contains_key(&id) || original.inputs().contains(&id))
            })
        {
            return Ok(None);
        }
    }
    rewritten.validate().map_err(|errors| {
        format!("Device closed replacement produced invalid IR: {errors:?}; fix the EP rewrite")
    })?;
    let admission = admit_routed(&rewritten, &slots, provider, entries, exclusions).and_then(|graph_kernels| {
        for (id, node) in rewritten.nodes().iter() {
            if node.requires_runtime_artifact()
                && (!rewritten.owns_required_runtime_artifact(node) || !graph_kernels.contains(&id))
            {
                return Err(format!(
                    "Device rewrite node #{} ('{}::{}') requires a graph-owned proof and an unscoped graph kernel",
                    id.0, node.domain(), node.op_type,
                ));
            }
        }
        Ok(graph_kernels)
    });
    let graph_kernels = match admission {
        Ok(graph_kernels) => graph_kernels,
        Err(reason) => {
            if let Some(trace) = nxrt_tracer::global_context().filter(|trace| trace.is_enabled()) {
                let mut span = trace.span("plugin.compile_rewrite", "optimize");
                span.set_args(Args::new().with("accepted", false).with("reason", reason));
            }
            return Ok(None);
        }
    };
    Ok(Some(DeviceRewrite {
        graph: rewritten,
        graph_kernels,
    }))
}

struct ClosedRegion {
    members: Vec<NodeId>,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    version: u64,
}

fn closed_region(
    matcher: &MatchSession<'_>,
    original: &Graph,
    order: &[NodeId],
    claimed: &HashSet<NodeId>,
    proposal: &ClosedReplacement,
    may_drop_input: impl Fn(ValueId, &HashSet<NodeId>) -> bool,
) -> Option<ClosedRegion> {
    let node = &proposal.replacement;
    let region: HashSet<_> = proposal.source_nodes.iter().copied().collect();
    let outputs: Vec<_> = node.output_values().collect();
    if outputs.is_empty()
        || outputs.len() != node.outputs().len()
        || outputs.iter().copied().collect::<HashSet<_>>().len() != outputs.len()
        || outputs.iter().any(|&id| {
            original
                .try_value(id)
                .and_then(|value| value.producer())
                .is_none_or(|id| !region.contains(&id))
        })
    {
        return None;
    }
    let version = node.version.and_then(|raw| u64::try_from(raw).ok())?;
    if region.len() < 2 || !region.contains(&node.id()) || !claimed.is_disjoint(&region) {
        return None;
    }
    let members: Vec<_> = order
        .iter()
        .copied()
        .filter(|id| region.contains(id))
        .collect();
    if members.len() != region.len() || matcher.first_escaping_use(&members, &outputs).is_some() {
        return None;
    }
    let mut inputs = Vec::new();
    for id in &members {
        for input in original.node(*id).input_values() {
            if original
                .value(input)
                .producer()
                .is_none_or(|id| !region.contains(&id))
                && !inputs.contains(&input)
            {
                inputs.push(input);
            }
        }
    }
    if node.input_values().any(|id| !inputs.contains(&id))
        || inputs.iter().any(|&id| {
            !node.input_values().any(|operand| operand == id) && !may_drop_input(id, &region)
        })
        || original
            .nodes_between(&inputs, &outputs)
            .into_iter()
            .collect::<HashSet<_>>()
            != region
        || original
            .nodes_between(original.inputs(), &inputs)
            .iter()
            .any(|id| region.contains(id))
    {
        return None;
    }
    Some(ClosedRegion {
        members,
        inputs,
        outputs,
        version,
    })
}

fn apply_replacement(graph: &mut Graph, node: Node, members: &[NodeId], version: u64) {
    graph.ensure_opset_import(node.domain(), version);
    let root = node.id();
    graph.replace_node(root, node);
    for &id in members.iter().rev().filter(|&&id| id != root) {
        graph.remove_node(id);
    }
}

/// Admit explicitly closed replacements before ordinary
/// partitioning. Unsupported source operators then stay inside their proved
/// replacement instead of splitting the region at a capability boundary.
pub(crate) fn rewritten_region_claims(
    original: &Graph,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Vec<nxrt_ep_api::abi::SubgraphClaim>, String> {
    let seeded = seed_metadata(original, metadata);
    let mut proposals = Vec::new();
    for pass in provider.custom_passes() {
        proposals.extend(
            pass.closed_replacements(seeded.as_ref())
                .map_err(|error| format!("claim rewrite '{}': {error}", pass.name()))?,
        );
    }
    if proposals.is_empty() {
        return Ok(Vec::new());
    }
    let order = original.topological_order().map_err(|e| e.to_string())?;
    let matcher = nxrt_ir::pattern::MatchSession::new(original).map_err(|e| e.to_string())?;
    let mut claimed = HashSet::new();
    let mut claims = Vec::new();
    for proposal in proposals {
        let Some(ClosedRegion {
            members,
            inputs,
            outputs,
            version,
        }) = closed_region(&matcher, original, &order, &claimed, &proposal, |id, _| {
            original.is_constant_initializer(id)
                || original
                    .value(id)
                    .name
                    .as_ref()
                    .is_some_and(|name| metadata.contains_key(name))
        })
        else {
            continue;
        };
        if members
            .iter()
            .any(|&id| excludes_source(original.node(id), original, entries, exclusions))
        {
            continue;
        }
        let mut source = original.clone();
        source.set_inputs(inputs.clone());
        source.set_outputs(outputs.clone());
        let outside: Vec<_> = order
            .iter()
            .copied()
            .filter(|id| !members.contains(id))
            .collect();
        source.remove_nodes(&outside);
        let source = seed_metadata(&source, metadata);
        let mut rewritten = source.as_ref().clone();
        apply_replacement(&mut rewritten, proposal.replacement, &members, version);
        if admit(source.as_ref(), &rewritten, provider, entries, exclusions).is_err() {
            continue;
        }
        claimed.extend(members.iter().copied());
        claims.push(nxrt_ep_api::abi::SubgraphClaim {
            ep_id: nxrt_ep_api::EpId(0),
            node_ids: members,
            input_values: inputs,
            output_values: outputs,
            meta_def: None,
        });
    }
    Ok(claims)
}

/// Combine compatible claimed regions, validating each new ORT boundary with
/// the same rewrite pipeline that will compile it.
pub(crate) fn coalesce_validated_claims(
    view: &GraphView<'_>,
    claims: Vec<nxrt_ep_api::abi::SubgraphClaim>,
    metadata: &HashMap<String, Arc<nxrt_ir::TensorData>>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Vec<nxrt_ep_api::abi::SubgraphClaim> {
    let Some(groups) = nxrt_ep_api::abi::OrtGraphView::new(view).coalesce_claims(&claims) else {
        return claims;
    };
    if groups.len() == claims.len() {
        return claims;
    }
    let original = view.graph();
    let owners: HashMap<_, _> = claims
        .iter()
        .enumerate()
        .flat_map(|(index, claim)| claim.node_ids.iter().map(move |&id| (id, index)))
        .collect();
    let order: Vec<_> = view.nodes().map(|node| view.node_id(node)).collect();
    let mut result = Vec::new();
    for group in groups {
        let group_owners: std::collections::BTreeSet<_> =
            group.node_ids.iter().map(|id| owners[id]).collect();
        if group_owners.len() == 1 {
            result.extend(group_owners.into_iter().map(|index| claims[index].clone()));
            continue;
        }
        let members: HashSet<_> = group.node_ids.iter().copied().collect();
        let outside = order
            .iter()
            .copied()
            .filter(|id| !members.contains(id))
            .collect::<Vec<_>>();
        let mut source = original.clone();
        source.set_inputs(group.input_values.clone());
        source.set_outputs(group.output_values.clone());
        source.remove_nodes(&outside);
        let admitted = optimize(&source, metadata, provider, entries, exclusions)
            .is_ok_and(|graph| admit(&source, &graph, provider, entries, exclusions).is_ok());
        if admitted {
            result.push(group);
        } else {
            result.extend(group_owners.into_iter().map(|index| claims[index].clone()));
        }
    }
    result
}

fn excludes_source(
    node: &nxrt_ir::Node,
    graph: &Graph,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> bool {
    ep::excludes_schema_revision(exclusions, node)
        || ep::exceeded_ort_schema_max(node, graph.effective_opset(node).unwrap_or(0)).is_some()
        || !ep::plugin_bitshift_is_admissible(node, graph, entries)
}

pub(super) fn admit(
    original: &Graph,
    candidate: &Graph,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<(), String> {
    if original.inputs() != candidate.inputs() || original.outputs() != candidate.outputs() {
        return Err("rewrite changes the committed ORT input/output boundary".into());
    }
    for &value in original.inputs().iter().chain(original.outputs()) {
        let before = original.value(value);
        let after = candidate.value(value);
        if before.dtype() != after.dtype()
            || before.shape() != after.shape()
            || before.declared_type != after.declared_type
        {
            return Err(format!(
                "rewrite changes ORT boundary value {value:?}'s declared type or shape"
            ));
        }
    }
    let weights = crate::weights::WeightPlan::new(original, candidate)?;
    if !weights.slots.is_empty()
        && !provider.device_id().is_host_accessible()
        && provider.host_to_device_copier().is_none()
    {
        return Err("fusion weights require the provider's synchronous host-to-device upload capability; retain the original computation until the provider supplies it".into());
    }
    admit_routed(candidate, &weights.slots, provider, entries, exclusions).map(|_| ())
}

fn admit_routed(
    candidate: &Graph,
    slots: &HashMap<ValueId, usize>,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<HashSet<NodeId>, String> {
    if candidate.num_nodes() == 0 {
        return Err("rewrite requires forwarding boundary values without a compiled kernel".into());
    }
    let cache = GraphViewCache::build(candidate)
        .map_err(|error| format!("rewrite graph cache: {error}"))?;
    let view = GraphView::new(candidate, &cache);
    ep::build_subgraph_routing(&view, candidate, slots)
        .ok_or("rewrite has an operand outside the original boundary and prior node outputs")?;
    let mut graph_kernels = HashSet::new();
    let claims = ep::query_plugin_capabilities(
        &view,
        provider,
        entries,
        exclusions,
        |index, graph_kernel| {
            let node = view.node(index);
            if ep::exceeded_ort_schema_max(node, candidate.effective_opset(node).unwrap_or(0))
                .is_some()
                || !ep::node_passes_dtype_filter(node, candidate, entries)
                || node
                    .output_values()
                    .any(|value| candidate.value(value).dtype() == nxrt_ir::DataType::Undefined)
            {
                return false;
            }
            if graph_kernel {
                if provider.executor_kernel_scope(node) == ExecutorKernelScope::Required {
                    return false;
                }
                graph_kernels.insert(node.id());
                return true;
            }
            let shapes = node
                .inputs()
                .iter()
                .map(|input| {
                    input
                        .map(|value| {
                            candidate
                                .value(value)
                                .shape()
                                .iter()
                                .map(|dimension| dimension.as_static())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>();
            let strategy = ShapeInference::for_graph_node(
                node,
                candidate,
                None,
                &shapes,
                node.outputs().len(),
            );
            !matches!(strategy, ShapeInference::Declined { .. })
                && (provider.device_type() == nxrt_ir::DeviceType::Cpu
                    || !ep::shape_inference_reads_runtime_values(&strategy, node))
        },
    )
    .map_err(|error| format!("rewrite capability query: {error}"))?;
    let covered: HashSet<_> = claims
        .into_iter()
        .flat_map(|claim| claim.node_ids)
        .collect();
    for (id, node) in candidate.nodes().iter() {
        if !covered.contains(&id) {
            return Err(format!(
                "rewrite node #{} ('{}::{}') is not executable by this ORT plugin",
                id.0,
                node.domain(),
                node.op_type
            ));
        }
    }
    Ok(graph_kernels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::{DeviceBuffer, EpConfig, EpError, Fence, Kernel, KernelMatch};
    use nxrt_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};
    use std::sync::Mutex;

    #[derive(Clone, Copy)]
    enum Proposal {
        Valid,
        ForeignRoot,
        ForeignWeight,
        DropWeight,
        TransplantedProof,
        OptionalProof,
        ChangedProofBindings,
        OverloadedReplacement,
    }

    struct ProbeProof {
        node: NodeId,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
    }

    impl ProbeProof {
        fn matches(graph: &Graph, node: &Node) -> bool {
            graph.owns_required_runtime_artifact(node)
                && node.runtime_artifact::<Self>().is_some_and(|proof| {
                    proof.node == node.id()
                        && proof.inputs == node.inputs()
                        && proof.outputs == node.outputs()
                })
        }
    }

    impl OptimizationPass for Proposal {
        fn name(&self) -> &str {
            "device-closed-rewrite-test"
        }

        fn run(&self, _: &mut Graph, _: &PassContext) -> nxrt_ir::graph_rewrite::Result<()> {
            panic!("Device rewrites may not run arbitrary graph passes")
        }

        fn closed_replacements(
            &self,
            graph: &Graph,
        ) -> nxrt_ir::graph_rewrite::Result<Vec<ClosedReplacement>> {
            let order: Vec<_> = graph
                .topological_order()
                .unwrap()
                .into_iter()
                .filter(|&id| graph.node(id).op_type != "Add")
                .collect();
            let [unsqueeze, mul, ..] = order[..] else {
                return Ok(Vec::new());
            };
            let [x, Some(axes)] = graph.node(unsqueeze).inputs()[..] else {
                return Ok(Vec::new());
            };
            let Some(WeightRef::Inline(axes)) = graph.initializers().get(&axes) else {
                return Ok(Vec::new());
            };
            if axes.data.as_ref() != (-1_i64).to_le_bytes() {
                return Ok(Vec::new());
            }
            let weight = graph.node(mul).inputs()[1].unwrap();
            assert!(matches!(
                graph.initializers()[&weight],
                WeightRef::Unresolved { .. }
            ));
            let rhs = match *self {
                Self::ForeignWeight => graph.values().iter().find_map(|(id, info)| {
                    (info.name.as_deref() == Some("other-weight")).then_some(id)
                }),
                Self::DropWeight => x,
                _ => Some(weight),
            };
            let root = match *self {
                Self::ForeignRoot => NodeId(999),
                _ => mul,
            };
            let mut fused = Node::new(
                root,
                "TwoOutputs",
                vec![x, rhs],
                graph.outputs()[..2].iter().rev().copied().collect(),
            );
            fused.set_domain("pkg.nxrt._private.test");
            fused.version = Some(1);
            if matches!(self, Self::OverloadedReplacement) {
                fused.overload = "probe".into();
            }
            let proof = Arc::new(ProbeProof {
                node: root,
                inputs: fused.inputs().into(),
                outputs: fused.outputs().into(),
            });
            if matches!(self, Self::OptionalProof) {
                fused.set_runtime_artifact(proof);
            } else {
                fused.set_required_runtime_artifact(proof);
            }
            if matches!(self, Self::TransplantedProof) {
                let mut issuer = graph.clone();
                apply_replacement(&mut issuer, fused, &order, 1);
                assert!(ProbeProof::matches(&issuer, issuer.node(root)));
                fused = issuer.node(root).clone();
            } else if matches!(self, Self::ChangedProofBindings) {
                fused.set_inputs(fused.inputs().iter().rev().copied().collect());
            }
            Ok(vec![ClosedReplacement {
                source_nodes: order,
                replacement: fused,
            }])
        }
    }

    struct DeviceRewriteProbe {
        inner: nxrt_ep_cpu::CpuExecutionProvider,
        proposal: Proposal,
        fail_upload: bool,
        events: Arc<Mutex<Vec<&'static str>>>,
    }

    fn probe_supports_sibling(node: &Node) -> bool {
        node.is_default_domain()
            && node.op_type == "Add"
            && node.overload == "probe"
            && node.verified_function_specialization().is_some()
    }

    impl ExecutionProvider for DeviceRewriteProbe {
        fn name(&self) -> &str {
            "device-rewrite-probe"
        }
        fn device_type(&self) -> nxrt_ir::DeviceType {
            self.inner.device_type()
        }
        fn device_id(&self) -> nxrt_ir::DeviceId {
            self.inner.device_id()
        }
        fn initialize(&mut self, config: &EpConfig) -> nxrt_ep_api::Result<()> {
            self.inner.initialize(config)
        }
        fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
            self.inner.shutdown()
        }
        fn allocate(&self, bytes: usize, align: usize) -> nxrt_ep_api::Result<DeviceBuffer> {
            self.inner.allocate(bytes, align)
        }
        fn deallocate(&self, buffer: DeviceBuffer) -> nxrt_ep_api::Result<()> {
            self.sync()?;
            self.events.lock().unwrap().push("release");
            self.inner.deallocate(buffer)
        }
        fn copy(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            bytes: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.inner.copy(src, dst, bytes)
        }
        fn copy_async(
            &self,
            src: &DeviceBuffer,
            dst: &mut DeviceBuffer,
            bytes: usize,
        ) -> nxrt_ep_api::Result<Fence> {
            self.inner.copy_async(src, dst, bytes)
        }
        fn copy_from_host_at(
            &self,
            src: &[u8],
            dst: &mut DeviceBuffer,
            offset: usize,
        ) -> nxrt_ep_api::Result<()> {
            self.events.lock().unwrap().push("upload");
            if self.fail_upload && offset != 0 {
                return Err(EpError::KernelFailed("injected upload failure".into()));
            }
            self.inner.copy_from_host_at(src, dst, offset)
        }
        fn sync(&self) -> nxrt_ep_api::Result<()> {
            self.events.lock().unwrap().push("fence");
            self.inner.sync()
        }
        fn supports_op(
            &self,
            node: &Node,
            opset: u64,
            shapes: &[nxrt_ir::Shape],
            dtypes: &[DataType],
            layouts: &[nxrt_ir::TensorLayout],
        ) -> KernelMatch {
            if probe_supports_sibling(node) {
                self.inner.supports_op(node, opset, shapes, dtypes, layouts)
            } else {
                KernelMatch::unsupported(
                    "probe supports only its verified Add and private graph kernel",
                )
            }
        }
        fn get_kernel(
            &self,
            node: &Node,
            shapes: &[Vec<usize>],
            opset: u64,
        ) -> nxrt_ep_api::Result<Box<dyn Kernel>> {
            if probe_supports_sibling(node) {
                return self.inner.get_kernel(node, shapes, opset);
            }
            Err(EpError::KernelFailed(
                "probe does not compile this leaf kernel".into(),
            ))
        }
        fn claim_graph(&self, graph: &Graph) -> nxrt_ep_api::Result<Vec<NodeId>> {
            Ok(graph
                .nodes()
                .values()
                .filter(|node| node.op_type == "TwoOutputs" && ProbeProof::matches(graph, node))
                .map(Node::id)
                .collect())
        }
        fn custom_passes(&self) -> Vec<Box<dyn OptimizationPass>> {
            vec![Box::new(self.proposal)]
        }
    }

    fn device_rewrite_fixture() -> (Graph, [ValueId; 2], HashMap<String, Arc<TensorData>>) {
        let mut source = Graph::new();
        source.set_opset_import("", 29);
        let x = source.create_named_value("x", DataType::Float32, static_shape([2]));
        source.add_input(x);
        let weight = source.create_named_value("weight", DataType::Float32, static_shape([2]));
        let axes = source.create_named_value("axes", DataType::Int64, static_shape([1]));
        let other = source.create_named_value("other-weight", DataType::Float32, static_shape([2]));
        for (id, dtype, dims) in [
            (weight, DataType::Float32, vec![2]),
            (axes, DataType::Int64, vec![1]),
            (other, DataType::Float32, vec![2]),
        ] {
            source.set_initializer(id, WeightRef::Unresolved { dtype, dims });
        }
        let broadcast =
            source.create_named_value("broadcast", DataType::Float32, static_shape([2, 1]));
        let angles = source.create_named_value("angles", DataType::Float32, static_shape([2, 2]));
        let mut unsqueeze = Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(x), Some(axes)],
            vec![broadcast],
        );
        unsqueeze.version = Some(13);
        source.insert_node(unsqueeze);
        let mut mul = Node::new(
            NodeId(0),
            "Mul",
            vec![Some(broadcast), Some(weight)],
            vec![angles],
        );
        mul.version = Some(14);
        source.insert_node(mul);
        for op in ["Sin", "Cos"] {
            let output = source.create_named_value(op, DataType::Float32, static_shape([2, 2]));
            source.add_output(output);
            let mut node = Node::new(NodeId(0), op, vec![Some(angles)], vec![output]);
            node.version = Some(7);
            source.insert_node(node);
        }
        let metadata = HashMap::from([(
            "axes".into(),
            Arc::new(TensorData::from_raw(
                DataType::Int64,
                vec![1],
                (-1_i64).to_le_bytes().to_vec(),
            )),
        )]);
        (source, [axes, weight], metadata)
    }

    #[test]
    fn device_rewrite_preserves_verified_and_routable_overloaded_sibling() {
        use crate::compute::NodeInputSource;
        use nxrt_ir::ModelFunctionKey;

        let (mut original, owned, metadata) = device_rewrite_fixture();
        let x = original.inputs()[0];
        let extra_weight = original
            .values()
            .iter()
            .find_map(|(id, info)| (info.name.as_deref() == Some("other-weight")).then_some(id))
            .unwrap();
        let sibling_output =
            original.create_named_value("sibling", DataType::Float32, static_shape([2]));
        original.add_output(sibling_output);
        let mut sibling = Node::new(
            NodeId(0),
            "Add",
            vec![Some(extra_weight), Some(x)],
            vec![sibling_output],
        );
        sibling.overload = "probe".into();
        sibling.version = Some(14);
        // Simulate the specialization attestation supplied by the Native
        // host projection, without relying on a concrete function catalog.
        let tag = std::num::NonZeroU8::new(1);
        sibling.set_verified_function_specialization(tag);
        let sibling_id = original.insert_node(sibling);
        let all_owned = [owned[0], owned[1], extra_weight];
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let plan = |source: &Graph, owned: &[ValueId], probe: &DeviceRewriteProbe| {
            device_initializer_rewrite(source, &metadata, owned, probe, &[], &[]).unwrap()
        };
        let rewrite = plan(&original, &all_owned, &probe).expect("verified ordinary sibling");
        assert_eq!(rewrite.graph.num_nodes(), 2);
        assert!(!rewrite.graph_kernels.contains(&sibling_id));
        let sibling = rewrite.graph.node(sibling_id);
        assert_eq!(
            ModelFunctionKey::from_node(sibling),
            ModelFunctionKey::from_node(original.node(sibling_id)),
        );
        assert_eq!(sibling.verified_function_specialization(), tag);
        assert_eq!(sibling.inputs(), [Some(extra_weight), Some(x)]);
        assert_eq!(sibling.outputs(), [Some(sibling_output)]);
        assert_eq!(
            rewrite.graph.initializers()[&extra_weight],
            original.initializers()[&extra_weight]
        );
        let cache = GraphViewCache::build(&rewrite.graph).unwrap();
        let view = GraphView::new(&rewrite.graph, &cache);
        let slots = HashMap::from([(owned[0], 0), (owned[1], 1), (extra_weight, 2)]);
        let routing = ep::build_subgraph_routing(&view, &rewrite.graph, &slots).unwrap();
        let sibling_index = view
            .nodes()
            .position(|idx| view.node_id(idx) == sibling_id)
            .unwrap();
        assert!(matches!(
            routing.input_sources[sibling_index].as_slice(),
            [NodeInputSource::Weight(2), NodeInputSource::Ort(0)]
        ));
        assert!(probe.get_kernel(sibling, &[vec![2], vec![2]], 14).is_ok());

        assert!(
            plan(&original, &owned, &probe).is_none(),
            "initializer backing is required"
        );
        let mut unverified = original.clone();
        unverified
            .node_mut(sibling_id)
            .set_verified_function_specialization(None);
        assert!(plan(&unverified, &all_owned, &probe).is_none());
        let mut unsupported = original.clone();
        unsupported.node_mut(sibling_id).set_overload("unsupported");
        assert!(plan(&unsupported, &all_owned, &probe).is_none());
        let mut overloaded_member = original.clone();
        let root = original
            .nodes()
            .iter()
            .find_map(|(id, node)| (node.op_type == "Mul").then_some(id))
            .unwrap();
        let mut root = overloaded_member.node_mut(root);
        root.set_overload("probe");
        root.set_verified_function_specialization(tag);
        assert!(plan(&overloaded_member, &all_owned, &probe).is_none());
        probe.proposal = Proposal::OverloadedReplacement;
        assert!(plan(&original, &all_owned, &probe).is_none());
    }

    #[test]
    fn device_rewrite_replays_on_source_and_routes_only_original_weight_storage() {
        use crate::compute::{NodeInputSource, NodeOutputSink};
        use crate::factory::DeviceInitializerOwnership;
        use crate::graph_reader::BorrowedWeight;
        use crate::weights::BoundWeights;

        let (source, owned, metadata) = device_rewrite_fixture();
        for fail_upload in [false, true] {
            let events = Arc::new(Mutex::new(Vec::new()));
            let probe = DeviceRewriteProbe {
                inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
                proposal: Proposal::Valid,
                fail_upload,
                events: events.clone(),
            };
            let provider = ep::EpHandle::Shared(Arc::new(Mutex::new(Box::new(probe))));
            let plan = |source: &Graph| {
                provider.with(|probe| {
                    device_initializer_rewrite(source, &metadata, &owned, probe, &[], &[])
                        .unwrap()
                        .expect("device rewrite admitted in both phases")
                })
            };
            assert_eq!(plan(&source).graph.num_nodes(), 1);
            let claim = whole_graph_claim(&source).unwrap().unwrap();
            assert_eq!(claim.node_ids.len(), 4, "claim publishes source nodes");
            let mut projected = source.clone();
            projected.set_outputs(claim.output_values);
            let DeviceRewrite {
                graph: compiled,
                graph_kernels,
            } = plan(&projected);
            assert_eq!(graph_kernels, compiled.nodes().keys().collect());
            assert!(ProbeProof::matches(
                &compiled,
                compiled.nodes().values().next().unwrap()
            ));
            let export = nxrt_loader::encode_model_proto(&nxrt_loader::Model::new(&compiled));
            assert!(
                export
                    .unwrap_err()
                    .to_string()
                    .contains("requires a runtime-only artifact")
            );
            assert_eq!(compiled.inputs(), source.inputs());
            assert_eq!(compiled.outputs(), source.outputs());
            assert_eq!(
                compiled.initializers()[&owned[1]],
                source.initializers()[&owned[1]]
            );
            let mut slots = HashMap::new();
            let weights = {
                let axes = (-1_i64).to_ne_bytes();
                let weight = [1.5_f32.to_ne_bytes(), 2.5_f32.to_ne_bytes()].concat();
                BoundWeights::bind_partition_initializers(
                    &provider,
                    vec![
                        BorrowedWeight {
                            id: owned[1],
                            dtype: DataType::Float32,
                            dims: vec![2],
                            bytes: &weight,
                        },
                        BorrowedWeight {
                            id: owned[0],
                            dtype: DataType::Int64,
                            dims: vec![1],
                            bytes: &axes,
                        },
                    ],
                    &mut slots,
                    DeviceInitializerOwnership::Provider,
                )
            };
            if fail_upload {
                assert!(weights.err().unwrap().contains("injected upload failure"));
            } else {
                let weights = weights.unwrap();
                let cache = GraphViewCache::build(&compiled).unwrap();
                let view = GraphView::new(&compiled, &cache);
                let routing = ep::build_subgraph_routing(&view, &compiled, &slots).unwrap();
                let [NodeInputSource::Ort(0), NodeInputSource::Weight(slot)] =
                    routing.input_sources[0][..]
                else {
                    panic!("activation and original weight must keep distinct routes");
                };
                assert!(matches!(
                    routing.output_sinks[0][..],
                    [NodeOutputSink::Ort(1), NodeOutputSink::Ort(0)]
                ));
                assert!(routing.single_kernel_input_slots().is_none());
                assert_eq!((slot, slots[&owned[1]]), (0, 0));
                let weight = weights.view(slot).unwrap();
                assert_eq!(weight.shape, [2]);
                // The probe uses host storage, but the bytes are owned by the
                // compiled arena, after the upload's source went out of scope.
                assert_eq!(
                    unsafe { std::slice::from_raw_parts(weight.data_ptr::<f32>(), 2) },
                    [1.5, 2.5]
                );
            }
            assert_eq!(
                *events.lock().unwrap(),
                ["upload", "upload", "fence", "release"]
            );
        }
    }

    #[test]
    fn device_rewrite_declines_escaping_regions_unproved_metadata_and_changed_weight_routes() {
        let (source, owned, metadata) = device_rewrite_fixture();
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let admit = |source: &Graph, metadata: &_, probe: &DeviceRewriteProbe| {
            device_initializer_rewrite(source, metadata, &owned, probe, &[], &[]).unwrap()
        };
        let mut escapes = source.clone();
        let unsqueeze = escapes.topological_order().unwrap()[0];
        escapes.add_output(escapes.node(unsqueeze).outputs()[0].unwrap());
        assert!(admit(&escapes, &metadata, &probe).is_none());
        assert!(admit(&source, &HashMap::new(), &probe).is_none());
        for proposal in [
            Proposal::ForeignRoot,
            Proposal::ForeignWeight,
            Proposal::DropWeight,
        ] {
            probe.proposal = proposal;
            assert!(admit(&source, &metadata, &probe).is_none());
        }
    }

    #[test]
    fn device_rewrite_declines_source_transplanted_optional_and_rebound_proofs() {
        let (source, owned, metadata) = device_rewrite_fixture();
        let mut probe = DeviceRewriteProbe {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
            proposal: Proposal::Valid,
            fail_upload: false,
            events: Arc::default(),
        };
        let admit = |source: &Graph, probe: &DeviceRewriteProbe| {
            device_initializer_rewrite(source, &metadata, &owned, probe, &[], &[]).unwrap()
        };
        for required in [false, true] {
            let mut source = source.clone();
            let root = source.topological_order().unwrap()[1];
            let mut node = source.node(root).clone();
            if required {
                node.set_required_runtime_artifact(Arc::new(()));
            } else {
                node.set_runtime_artifact(Arc::new(()));
            }
            source.replace_node(root, node);
            assert!(admit(&source, &probe).is_none());
        }
        for proposal in [
            Proposal::TransplantedProof,
            Proposal::OptionalProof,
            Proposal::ChangedProofBindings,
        ] {
            probe.proposal = proposal;
            assert!(admit(&source, &probe).is_none());
        }
    }

    fn silu_graph(expose_sigmoid: bool) -> Graph {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let unused = graph.create_named_value("unused", DataType::Float32, static_shape([3]));
        let x = graph.create_named_value("x", DataType::Float32, static_shape([3]));
        graph.add_input(unused);
        graph.add_input(x);
        let sigmoid = graph.create_value(DataType::Float32, static_shape([3]));
        let out = graph.create_value(DataType::Float32, static_shape([3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Sigmoid",
            vec![Some(x)],
            vec![sigmoid],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(sigmoid), Some(x)],
            vec![out],
        ));
        if expose_sigmoid {
            graph.add_output(sigmoid);
        }
        graph.add_output(out);
        graph
    }

    #[test]
    fn immutable_metadata_gets_an_internal_identity_without_changing_boundaries() {
        let mut graph = silu_graph(false);
        let x = graph.inputs()[1];
        let condition = graph.create_value(DataType::Bool, static_shape([]));
        graph.add_input(condition);
        let observed = graph.create_value(DataType::Float32, static_shape([3]));
        let owner = graph.insert_node(Node::new(
            NodeId(0),
            "If",
            vec![Some(condition)],
            vec![observed],
        ));
        graph.add_output(observed);
        let mut body = Graph::new();
        let captured = body.create_named_value("x", DataType::Float32, static_shape([3]));
        let output = body.create_value(DataType::Float32, static_shape([3]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(captured)],
            vec![output],
        ));
        body.add_output(output);
        graph.set_subgraph(owner, "then_branch", body.clone());
        graph.set_subgraph(owner, "else_branch", body);
        let tensor = TensorData::from_raw(
            DataType::Float32,
            vec![3],
            [1f32, 2., 3.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        let metadata = HashMap::from([("x".into(), Arc::new(tensor))]);
        let seeded = seed_metadata(&graph, &metadata);
        assert_eq!(seeded.inputs(), graph.inputs());
        assert_eq!(seeded.outputs(), graph.outputs());
        assert!(!seeded.is_constant_initializer(x));
        let (&alias, weight) = seeded.initializers().iter().next().unwrap();
        assert_ne!(alias, x);
        assert!(seeded.is_constant_initializer(alias));
        let WeightRef::Inline(weight) = weight else {
            panic!("owned metadata")
        };
        assert!(
            Arc::ptr_eq(weight, &metadata["x"]),
            "metadata seeding must retain the exact immutable descriptor and physical bytes"
        );
        assert!(seeded.uses(x).is_empty());
        assert_eq!(
            seeded.captured_inputs_by_node()[&owner],
            [x],
            "lexical capture names must retain the original boundary identity"
        );
        assert!(!graph.uses(x).is_empty(), "the ORT graph is immutable");
        assert!(seeded.validate().is_ok());
    }

    #[test]
    fn rejected_passes_do_not_publish_unadmitted_metadata_bindings() {
        let mut graph = silu_graph(false);
        for id in graph.nodes().keys().collect::<Vec<_>>() {
            graph.node_mut(id).set_op_type("NotRegistered");
        }
        let tensor = TensorData::from_raw(DataType::Float32, vec![3], vec![0; 12]);
        let metadata = HashMap::from([("x".into(), Arc::new(tensor))]);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &metadata, &provider, &[], &[]).unwrap();
        assert!(matches!(optimized, Cow::Borrowed(_)));
        assert!(optimized.initializers().is_empty());
    }

    #[test]
    fn adjacent_claims_merge_only_with_an_admitted_combined_boundary() {
        use nxrt_ep_api::EpId;
        use nxrt_ep_api::abi::SubgraphClaim;

        let mut graph = silu_graph(false);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let order = graph.topological_order().unwrap();
        let claims: Vec<_> = order
            .iter()
            .map(|&id| {
                let node = graph.node(id);
                SubgraphClaim {
                    ep_id: EpId(0),
                    node_ids: vec![id],
                    input_values: node.input_values().collect(),
                    output_values: node.output_values().collect(),
                    meta_def: None,
                }
            })
            .collect();
        let merge = |graph: &Graph| {
            let cache = GraphViewCache::build(graph).unwrap();
            coalesce_validated_claims(
                &GraphView::new(graph, &cache),
                claims.clone(),
                &HashMap::new(),
                &provider,
                &[],
                &[],
            )
        };
        let merged = merge(&graph);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].node_ids, order);
        assert_eq!(merged[0].input_values, [graph.inputs()[1]]);
        assert_eq!(merged[0].output_values, graph.outputs());

        graph.node_mut(order[1]).set_op_type("NotRegistered");
        let unmerged = merge(&graph);
        assert_eq!(unmerged.len(), 2);
        assert_eq!(unmerged[0].node_ids, [order[0]]);
        assert_eq!(unmerged[1].node_ids, [order[1]]);
    }

    #[test]
    fn provider_passes_fuse_inside_the_committed_boundary() {
        let graph = silu_graph(false);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(graph.num_nodes(), 2, "the original partition is immutable");
        assert_eq!(optimized.num_nodes(), 1);
        assert_eq!(optimized.nodes().iter().next().unwrap().1.op_type, "Swish");
        assert_eq!(optimized.inputs(), graph.inputs());
        assert_eq!(optimized.outputs(), graph.outputs());
        let cache = GraphViewCache::build(&optimized).unwrap();
        let routing = ep::build_subgraph_routing(
            &GraphView::new(&optimized, &cache),
            &optimized,
            &HashMap::new(),
        )
        .unwrap();
        assert_eq!(routing.single_kernel_input_slots(), Some(vec![Some(1)]));
    }

    #[test]
    fn provider_conv_bn_fusion_binds_generated_weights_and_keeps_output_identity() {
        use nxrt_ep_api::{
            TensorMut, TensorView,
            tensor::{DevicePtr, DevicePtrMut},
        };
        use std::sync::{Arc, Mutex};
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 2]));
        graph.add_input(x);
        let mut initializer = |dims: Vec<usize>, data: Vec<f32>| {
            let value = graph.create_value(DataType::Float32, static_shape(dims.iter().copied()));
            graph.set_initializer(
                value,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Float32,
                        dims,
                        data.into_iter().flat_map(f32::to_le_bytes).collect(),
                    )
                    .into(),
                ),
            );
            value
        };
        let w = initializer(vec![1, 1, 1, 1], vec![3.]);
        let scale = initializer(vec![1], vec![2.]);
        let bias = initializer(vec![1], vec![1.]);
        let mean = initializer(vec![1], vec![0.]);
        let variance = initializer(vec![1], vec![1.]);
        let intermediate = graph.create_value(DataType::Float32, static_shape([1, 1, 1, 2]));
        let y = graph.create_named_value("Y", DataType::Float32, static_shape([1, 1, 1, 2]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Conv",
            vec![Some(x), Some(w)],
            vec![intermediate],
        ));
        let mut bn = Node::new(
            NodeId(0),
            "BatchNormalization",
            vec![
                Some(intermediate),
                Some(scale),
                Some(bias),
                Some(mean),
                Some(variance),
            ],
            vec![y],
        );
        bn.attributes
            .insert("epsilon".into(), nxrt_ir::Attribute::Float(0.));
        graph.insert_node(bn);
        graph.add_output(y);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(optimized.num_nodes(), 1);
        assert_eq!(optimized.outputs(), [y]);
        assert_eq!(optimized.value(y).name.as_deref(), Some("Y"));
        let plan = crate::weights::WeightPlan::new(&graph, &optimized).unwrap();
        assert_eq!(
            plan.slots.len(),
            2,
            "retain only the folded weight and bias"
        );
        let cache = GraphViewCache::build(&optimized).unwrap();
        let routing = ep::build_subgraph_routing(
            &GraphView::new(&optimized, &cache),
            &optimized,
            &plan.slots,
        )
        .unwrap();
        assert!(matches!(
            routing.input_sources[0][1],
            crate::compute::NodeInputSource::Weight(_)
        ));
        let node = optimized.nodes().iter().next().unwrap().1;
        let weight = plan.slots[&node.inputs()[1].unwrap()];
        let bias = plan.slots[&node.inputs()[2].unwrap()];
        let mut kernel = provider
            .get_kernel(node, &[vec![1, 1, 1, 2], vec![1, 1, 1, 1], vec![1]], 17)
            .unwrap();
        kernel.set_constant_inputs(&[false, true, true]);
        let provider = ep::EpHandle::Shared(Arc::new(Mutex::new(Box::new(provider))));
        let weights = plan.bind(&provider).unwrap();
        drop(optimized);
        drop(graph);
        for values in [[-2f32, 3.], [4., -1.]] {
            let mut result = [0f32; 2];
            let input = TensorView::new(
                DevicePtr(values.as_ptr().cast()),
                DataType::Float32,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                nxrt_ir::DeviceId::cpu(),
            );
            let output = TensorMut::new(
                DevicePtrMut(result.as_mut_ptr().cast()),
                DataType::Float32,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                nxrt_ir::DeviceId::cpu(),
            );
            kernel
                .execute(
                    &[
                        input,
                        weights.view(weight).unwrap(),
                        weights.view(bias).unwrap(),
                    ],
                    &mut [output],
                )
                .unwrap();
            assert_eq!(result, values.map(|x| 6. * x + 1.));
        }
    }

    #[test]
    fn composed_grouped_and_routed_passes_admit_the_complete_moe_region() {
        use nxrt_ir::dequantize_packed::Format;
        for formats in [
            [None, None],
            [Some(Format::Q4_0), Some(Format::Q8_0)],
            [None, Some(Format::Q4_0)],
        ] {
            let fixture = nxrt_ort_testkit::routed_moe::fixture_banks(2, 32, 32, formats);
            let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
            let optimized = optimize(&fixture.graph, &HashMap::new(), &provider, &[], &[]).unwrap();
            assert_eq!(
                optimized.num_nodes(),
                1,
                "{formats:?}: the intermediate TopK must not prevent later whole-region fusion"
            );
            assert_eq!(
                optimized.nodes().values().next().unwrap().op_type,
                nxrt_ir::routed_moe::OP
            );
            let claim = rewritten_whole_graph_claim(
                &fixture.graph,
                &HashMap::new(),
                &HashSet::new(),
                &provider,
                &[],
                &[],
            )
            .unwrap()
            .expect("closed supported rewrite");
            assert_eq!(claim.node_ids.len(), fixture.graph.num_nodes());
            assert_eq!(claim.output_values, fixture.graph.outputs());
        }
    }

    #[test]
    fn whole_rewrite_preserves_source_exclusions_and_observable_routes() {
        let fixture = nxrt_ort_testkit::routed_moe::fixture_banks(
            2,
            32,
            32,
            [Some(nxrt_ir::dequantize_packed::Format::Q4_0); 2],
        );
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        static EXCLUSIONS: &[ep::OperatorExclusion] = &[ep::OperatorExclusion {
            domain: "",
            op_type: "TopK",
            since_version: 0,
        }];
        assert!(
            rewritten_whole_graph_claim(
                &fixture.graph,
                &HashMap::new(),
                &HashSet::new(),
                &provider,
                &[],
                EXCLUSIONS
            )
            .unwrap()
            .is_none()
        );
        let mut observable = fixture.graph.clone();
        observable.add_output(fixture.selected);
        assert!(
            rewritten_whole_graph_claim(
                &observable,
                &HashMap::new(),
                &HashSet::new(),
                &provider,
                &[],
                &[]
            )
            .unwrap()
            .is_none(),
            "an observable routing result must not disappear inside a fused kernel"
        );
    }

    #[test]
    fn externally_visible_intermediates_remain_available() {
        let graph = silu_graph(true);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let optimized = optimize(&graph, &HashMap::new(), &provider, &[], &[]).unwrap();
        assert_eq!(optimized.num_nodes(), 2);
        assert_eq!(optimized.outputs(), graph.outputs());
    }

    #[test]
    fn admission_rejects_boundary_and_kernel_changes_but_allows_new_weights() {
        let graph = silu_graph(false);
        let provider = nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap();
        let mut candidate = graph.clone();
        let mut reversed = candidate.inputs().to_vec();
        reversed.reverse();
        candidate.set_inputs(reversed);
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("boundary")
        );
        let mut candidate = graph.clone();
        let weight = candidate.create_value(DataType::Float32, static_shape([1]));
        candidate.set_initializer(
            weight,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1], 1f32.to_le_bytes().to_vec())
                    .into(),
            ),
        );
        assert!(admit(&graph, &candidate, &provider, &[], &[]).is_ok());
        let mut candidate = graph.clone();
        let node = candidate.nodes().keys().next().unwrap();
        candidate.node_mut(node).set_op_type("NotRegistered");
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("NotRegistered")
        );
    }

    #[test]
    fn rewritten_whole_graph_claim_seeds_constant_initializer_metadata_before_whole_partition_admission()
     {
        struct ReshapeWholeProvider {
            inner: nxrt_ep_cpu::CpuExecutionProvider,
        }
        impl ExecutionProvider for ReshapeWholeProvider {
            fn name(&self) -> &str {
                "reshape-whole-probe"
            }
            fn device_type(&self) -> nxrt_ir::DeviceType {
                self.inner.device_type()
            }
            fn device_id(&self) -> nxrt_ir::DeviceId {
                self.inner.device_id()
            }
            fn initialize(&mut self, config: &nxrt_ep_api::EpConfig) -> nxrt_ep_api::Result<()> {
                self.inner.initialize(config)
            }
            fn shutdown(&mut self) -> nxrt_ep_api::Result<()> {
                self.inner.shutdown()
            }
            fn allocate(
                &self,
                size: usize,
                alignment: usize,
            ) -> nxrt_ep_api::Result<nxrt_ep_api::DeviceBuffer> {
                self.inner.allocate(size, alignment)
            }
            fn deallocate(&self, buffer: nxrt_ep_api::DeviceBuffer) -> nxrt_ep_api::Result<()> {
                self.inner.deallocate(buffer)
            }
            fn copy(
                &self,
                src: &nxrt_ep_api::DeviceBuffer,
                dst: &mut nxrt_ep_api::DeviceBuffer,
                bytes: usize,
            ) -> nxrt_ep_api::Result<()> {
                self.inner.copy(src, dst, bytes)
            }
            fn copy_async(
                &self,
                src: &nxrt_ep_api::DeviceBuffer,
                dst: &mut nxrt_ep_api::DeviceBuffer,
                bytes: usize,
            ) -> nxrt_ep_api::Result<nxrt_ep_api::Fence> {
                self.inner.copy_async(src, dst, bytes)
            }
            fn sync(&self) -> nxrt_ep_api::Result<()> {
                self.inner.sync()
            }
            fn supports_op(
                &self,
                node: &nxrt_ir::Node,
                opset: u64,
                shapes: &[nxrt_ir::Shape],
                dtypes: &[DataType],
                layouts: &[nxrt_ir::TensorLayout],
            ) -> nxrt_ep_api::KernelMatch {
                self.inner.supports_op(node, opset, shapes, dtypes, layouts)
            }
            fn get_kernel(
                &self,
                node: &nxrt_ir::Node,
                shapes: &[Vec<usize>],
                opset: u64,
            ) -> nxrt_ep_api::Result<Box<dyn nxrt_ep_api::Kernel>> {
                self.inner.get_kernel(node, shapes, opset)
            }
            fn admits_whole_partition(&self, graph: &Graph) -> bool {
                graph.nodes().values().all(|node| {
                    node.op_type != "Reshape"
                        || node
                            .inputs()
                            .get(1)
                            .copied()
                            .flatten()
                            .is_some_and(|id| graph.is_constant_initializer(id))
                })
            }
        }

        let mut graph = Graph::new();
        graph.ir_version = Some(10);
        graph.set_opset_import("", 21);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 4]));
        let shape = graph.create_named_value("target_shape", DataType::Int64, static_shape([2]));
        let y = graph.create_named_value("y", DataType::Float32, static_shape([4, 2]));
        graph.add_input(x);
        graph.add_output(y);
        graph.set_initializer(
            shape,
            WeightRef::Unresolved {
                dtype: DataType::Int64,
                dims: vec![2],
            },
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Reshape",
            vec![Some(x), Some(shape)],
            vec![y],
        ));
        let shape_tensor = Arc::new(TensorData::from_raw(
            DataType::Int64,
            vec![2],
            [4_i64, 2].into_iter().flat_map(i64::to_le_bytes).collect(),
        ));
        let metadata = HashMap::from([("target_shape".to_string(), shape_tensor)]);
        let constants = HashSet::from(["target_shape".to_string()]);
        let provider = ReshapeWholeProvider {
            inner: nxrt_ep_cpu::CpuExecutionProvider::for_ort_plugin().unwrap(),
        };

        let claim = rewritten_whole_graph_claim(&graph, &metadata, &constants, &provider, &[], &[])
            .unwrap()
            .expect("seeded constant initializer shape must pass admits_whole_partition");
        assert_eq!(claim.node_ids.len(), 1);
        assert_eq!(claim.output_values, vec![y]);

        // Without metadata proving target_shape is constant, admission must decline.
        assert!(
            rewritten_whole_graph_claim(&graph, &HashMap::new(), &constants, &provider, &[], &[])
                .unwrap()
                .is_none()
        );
    }
}
