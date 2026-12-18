use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use nxrt_ep_api::{EpId, ExecutionProvider, KernelMatch};
use nxrt_ir::{
    DataType, Graph, ModelFunction, ModelFunctionKey, Node, NodeId, Shape, TensorLayout, ValueId,
    WeightRef,
};
use nxrt_loader::{OnnxLoadLimits, function_inline::IrFunctionExpansionBudget};

use crate::{PreparationError, Result, UnsupportedOperator};

/// One caller-supplied provider participating in node coverage and legalization.
///
/// The order of a `&[ProviderPlacement]` is the priority order: the first entry
/// that supports a node wins that node.
#[derive(Clone)]
pub struct ProviderPlacement {
    /// Runtime-local identity, used to key partitions and the execution map.
    pub ep: EpId,
    /// Provider used both as the capability oracle (planning) and to execute
    /// the partitions assigned to it.
    pub provider: Arc<dyn ExecutionProvider>,
}

pub const MANAGED_STRING_DEVICE_DECLINE: &str =
    "managed tensor(string) values have no device representation; use a string-aware host provider";

pub fn uses_managed_strings(graph: &Graph, node: &Node) -> bool {
    node.inputs()
        .iter()
        .chain(node.outputs())
        .flatten()
        .any(|&value| graph.value(value).tensor_dtype() == Some(DataType::String))
}

/// Build shapes/dtypes/layouts for `node` from the graph, mirroring the
/// capability probe in `reject_unsupported_operators`.
fn node_capability_inputs(
    graph: &Graph,
    node: &Node,
) -> (Vec<Shape>, Vec<DataType>, Vec<TensorLayout>) {
    let shapes = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|value| graph.value(value).shape().to_vec())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>();
    let dtypes = node
        .inputs()
        .iter()
        .map(|input| {
            input
                .map(|value| graph.value(value).dtype())
                .unwrap_or(DataType::Undefined)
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
    (shapes, dtypes, layouts)
}

pub fn node_capability(
    graph: &Graph,
    node: &Node,
    provider: &dyn ExecutionProvider,
) -> KernelMatch {
    let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
    node_capability_at_opset(graph, node, opset, provider)
}

/// Query the provider with the graph's input metadata at a resolved opset.
/// A caller walking lexical subgraphs can supply an inherited opset.
pub fn node_capability_at_opset(
    graph: &Graph,
    node: &Node,
    opset: u64,
    provider: &dyn ExecutionProvider,
) -> KernelMatch {
    if !provider.device_id().is_host_accessible() && uses_managed_strings(graph, node) {
        return KernelMatch::unsupported(MANAGED_STRING_DEVICE_DECLINE);
    }
    let (shapes, dtypes, layouts) = node_capability_inputs(graph, node);
    provider.supports_op(node, opset, &shapes, &dtypes, &layouts)
}

/// Assign every node to the highest-priority provider that supports it.
///
/// Returns an error naming the first node no provider can run, so placement
/// fails before any execution (design invariant §6.7).
pub fn assign_nodes(
    graph: &Graph,
    providers: &[ProviderPlacement],
    executor_owns_node: fn(&Node) -> bool,
) -> Result<HashMap<NodeId, EpId>> {
    let mut placement = HashMap::new();
    for (node_id, node) in graph.nodes().iter() {
        if let [provider] = providers
            && executor_owns_node(node)
        {
            placement.insert(node_id, provider.ep);
            continue;
        }
        let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
        let matches = providers
            .iter()
            .map(|slot| (slot, node_capability(graph, node, slot.provider.as_ref())))
            .collect::<Vec<_>>();
        let chosen = matches
            .iter()
            .find(|(_, capability)| capability.is_supported());
        match chosen {
            Some((slot, _)) => {
                placement.insert(node_id, slot.ep);
            }
            None => {
                let providers = matches
                    .iter()
                    .map(|(slot, _)| slot.provider.name())
                    .collect::<Vec<_>>()
                    .join(", ");
                let reason = matches
                    .iter()
                    .map(|(slot, capability)| {
                        format!(
                            "{}: {}",
                            slot.provider.name(),
                            capability.reason().unwrap_or("supported")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(
                    UnsupportedOperator::new(node, node_id, opset, providers, reason).into(),
                );
            }
        }
    }
    Ok(placement)
}

fn provider_by_id(providers: &[ProviderPlacement], ep: EpId) -> Option<&ProviderPlacement> {
    providers.iter().find(|slot| slot.ep == ep)
}

fn model_function_key(node: &Node) -> ModelFunctionKey {
    ModelFunctionKey::from_node(node)
}

fn function_like_node_bound(graph: &Graph) -> usize {
    let mut count = graph
        .nodes()
        .iter()
        .filter(|(_, node)| {
            let key = model_function_key(node);
            graph.model_functions.contains_key(&key)
        })
        .count();
    for subgraph in graph.subgraphs().values() {
        count += function_like_node_bound(subgraph);
    }
    for function in graph.model_functions.values() {
        count += function_like_node_bound(&function.body);
    }
    count
}

fn unsupported_function_nodes(
    graph: &Graph,
    providers: &[ProviderPlacement],
    executor_owns_node: fn(&Node) -> bool,
) -> Result<Vec<NodeId>> {
    let mut out = Vec::new();
    for (node_id, node) in graph.nodes().iter() {
        if providers.len() == 1 && executor_owns_node(node) {
            continue;
        }
        let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
        let (shapes, dtypes, layouts) = node_capability_inputs(graph, node);
        if providers.iter().any(|slot| {
            slot.provider
                .supports_op(node, opset, &shapes, &dtypes, &layouts)
                .is_supported()
        }) {
            continue;
        }
        let key = model_function_key(node);
        if graph.model_functions.contains_key(&key) {
            out.push(node_id);
        } else {
            let reason = providers
                .iter()
                .map(|slot| slot.provider.name())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(UnsupportedOperator::new(
                node,
                node_id,
                opset,
                reason,
                "no registered provider supports this operator at this opset/shape",
            )
            .into());
        }
    }
    Ok(out)
}

fn assigned_function_mismatches(
    graph: &Graph,
    providers: &[ProviderPlacement],
    placement: &HashMap<NodeId, EpId>,
) -> Result<Vec<NodeId>> {
    let mut out = Vec::new();
    for (&node_id, &ep) in placement {
        let node = graph.node(node_id);
        let key = model_function_key(node);
        if !graph.model_functions.contains_key(&key) {
            continue;
        }
        let Some(slot) = provider_by_id(providers, ep) else {
            return Err(PreparationError::Internal(format!(
                "no execution provider registered for EpId({})",
                ep.0
            )));
        };
        let opset = graph.effective_opset(node).unwrap_or(u64::MAX);
        let (shapes, dtypes, layouts) = node_capability_inputs(graph, node);
        if !slot
            .provider
            .supports_op(node, opset, &shapes, &dtypes, &layouts)
            .is_supported()
        {
            out.push(node_id);
        }
    }
    Ok(out)
}

fn value_by_name(graph: &Graph, name: &str) -> Option<ValueId> {
    graph
        .values()
        .iter()
        .find_map(|(vid, value)| (value.name.as_deref() == Some(name)).then_some(vid))
}

fn create_remapped_value(
    parent: &mut Graph,
    body: &Graph,
    value: ValueId,
    name: String,
) -> ValueId {
    let metadata = body.value(value);
    let new_value = parent.create_named_value(name, metadata.dtype(), metadata.shape().to_vec());
    if !body.value_type_is_known(value) {
        parent.mark_value_type_unknown(new_value);
    }
    if !body.value_shape_is_known(value) {
        parent.mark_value_shape_unknown(new_value);
    }
    if let Some(weight) = body.initializers().get(&value) {
        parent.set_initializer(new_value, weight.clone());
    }
    new_value
}

fn rename_function_captures(graph: &mut Graph, names: &HashMap<String, String>) {
    let local_inputs: HashSet<_> = graph.inputs().iter().copied().collect();
    let initializer_values: HashSet<_> = graph.initializers().keys().copied().collect();
    let value_ids: Vec<_> = graph.values().keys().collect();
    for value_id in value_ids {
        let mut value = graph.value_mut(value_id);
        if value.producer().is_none()
            && !local_inputs.contains(&value_id)
            && !initializer_values.contains(&value_id)
            && let Some(name) = value.name_mut().as_mut()
            && let Some(replacement) = names.get(name)
        {
            *name = replacement.clone();
        }
    }
    let node_ids: Vec<_> = graph.nodes().keys().collect();
    for node_id in node_ids {
        for attribute in graph.node_mut(node_id).attributes_mut().values_mut() {
            match attribute {
                nxrt_ir::Attribute::Graph(nested) => {
                    rename_function_captures(nested.as_mut(), names);
                }
                nxrt_ir::Attribute::Graphs(nested) => {
                    for graph in nested.iter_mut() {
                        rename_function_captures(graph, names);
                    }
                }
                _ => {}
            }
        }
    }
}

fn register_node_subgraphs(graph: &mut Graph, node_id: NodeId) {
    let attributes: Vec<_> = graph
        .node(node_id)
        .attributes
        .iter()
        .map(|(name, attribute)| (name.clone(), attribute.clone()))
        .collect();
    for (name, attribute) in attributes {
        match attribute {
            nxrt_ir::Attribute::Graph(nested) => {
                graph.set_subgraph(node_id, name, *nested);
            }
            nxrt_ir::Attribute::Graphs(nested) => {
                for (index, graph_body) in nested.into_iter().enumerate() {
                    graph.set_subgraph(
                        node_id,
                        nxrt_ir::GraphAttribute::element(name.clone(), index),
                        graph_body,
                    );
                }
            }
            _ => {}
        }
    }
}

fn inline_model_function_node(
    graph: &mut Graph,
    node_id: NodeId,
    budget: &mut IrFunctionExpansionBudget<'_>,
    depth: usize,
    expansion_depths: &mut HashMap<NodeId, usize>,
) -> Result<()> {
    budget.node(graph.node(node_id), depth)?;
    let call = graph.node(node_id).clone();
    let key = model_function_key(&call);
    let function: &ModelFunction = graph.model_functions.get(&key).ok_or_else(|| {
        PreparationError::Internal(format!(
            "node {}::{} overload {:?} (node #{}) is not a model-local function",
            call.domain(),
            call.op_type,
            call.overload,
            node_id.0
        ))
    })?;
    budget.function(function, depth + 1)?;
    let function = function.clone();
    budget.graph(&function.body, depth + 1)?;
    let mut body = function.body.clone();
    nxrt_loader::function_inline::bind_ir_function_attributes_with_budget(
        &call,
        &function,
        &mut body,
        budget,
        depth + 1,
    )?;

    let mut remap: HashMap<ValueId, Option<ValueId>> = HashMap::new();
    for (index, formal) in function.declaration.input.iter().enumerate() {
        if let Some(body_value) = value_by_name(&body, formal) {
            remap.insert(body_value, call.inputs().get(index).copied().flatten());
        }
    }

    let mut aliases: Vec<(ValueId, ValueId)> = Vec::new();
    for (index, formal) in function.declaration.output.iter().enumerate() {
        let Some(actual) = call.outputs().get(index).copied().flatten() else {
            continue;
        };
        let Some(body_value) = value_by_name(&body, formal) else {
            continue;
        };
        if body.value(body_value).producer().is_some() {
            remap.insert(body_value, Some(actual));
        } else if let Some(Some(src)) = remap.get(&body_value).copied() {
            if src != actual {
                aliases.push((src, actual));
            }
        } else {
            remap.insert(body_value, Some(actual));
        }
    }

    let mut fresh_index = 0usize;
    let mut get_or_create = |parent: &mut Graph,
                             remap: &mut HashMap<ValueId, Option<ValueId>>,
                             value: ValueId|
     -> Option<ValueId> {
        if let Some(mapped) = remap.get(&value) {
            return *mapped;
        }
        let base = body
            .value(value)
            .name
            .clone()
            .unwrap_or_else(|| format!("v{}", value.0));
        let name = format!("__fn{}_{}_{}", node_id.0, fresh_index, base);
        fresh_index += 1;
        let new_value = create_remapped_value(parent, &body, value, name);
        remap.insert(value, Some(new_value));
        Some(new_value)
    };

    let order = body.topological_order().map_err(|error| {
        PreparationError::Internal(format!(
            "cannot legalize model-local function node {}::{} (node #{}): function body is invalid: {error}",
            call.domain(), call.op_type, node_id.0
        ))
    })?;
    let mut new_nodes = Vec::new();
    for body_node_id in order {
        let body_node = body.node(body_node_id);
        budget.node(body_node, depth + 1)?;
        let inputs = body_node
            .inputs()
            .iter()
            .map(|slot| slot.and_then(|value| get_or_create(graph, &mut remap, value)))
            .collect::<Vec<_>>();
        let outputs = body_node
            .outputs()
            .iter()
            .map(|slot| slot.and_then(|value| get_or_create(graph, &mut remap, value)))
            .collect::<Vec<_>>();
        // FunctionProto stores literal tensors as Constant nodes. Bind interior
        // literals before placement so providers can consume the tensor as an
        // initializer even when they do not execute Constant kernels.
        if body_node.is_default_domain()
            && body_node.op_type == "Constant"
            && body_node.overload.is_empty()
            && body_node.inputs().is_empty()
            && body_node.attributes.len() == 1
            && let [Some(output)] = outputs.as_slice()
            && !call.outputs().contains(&Some(*output))
            && let Some(nxrt_ir::Attribute::Tensor(tensor)) = body_node.attr("value")
        {
            let shape = tensor
                .dims
                .iter()
                .copied()
                .map(nxrt_ir::Dim::Static)
                .collect();
            graph
                .value_mut(*output)
                .set_tensor_facts(tensor.dtype, shape);
            graph.set_initializer(*output, WeightRef::Inline(Arc::new(tensor.clone())));
            continue;
        }
        let mut node =
            Node::new_with_output_slots(NodeId(0), body_node.op_type.clone(), inputs, outputs);
        node.name = if body_node.name.is_empty() {
            format!("__fn{}_n{}", node_id.0, body_node_id.0)
        } else {
            format!("__fn{}_{}", node_id.0, body_node.name)
        };
        node.set_domain(body_node.domain());
        node.overload = body_node.overload.clone();
        node.version = body
            .effective_opset(body_node)
            .and_then(|version| i64::try_from(version).ok());
        node.attributes = body_node.attributes.clone();
        let capture_names: HashMap<String, String> = remap
            .iter()
            .filter_map(|(source, target)| {
                let source = body.value(*source).name.as_ref()?;
                let target = target.and_then(|value| graph.value(value).name.as_ref())?;
                Some((source.clone(), target.clone()))
            })
            .collect();
        for attribute in node.attributes.values_mut() {
            match attribute {
                nxrt_ir::Attribute::Graph(nested) => {
                    rename_function_captures(nested, &capture_names);
                }
                nxrt_ir::Attribute::Graphs(nested) => {
                    for graph in nested {
                        rename_function_captures(graph, &capture_names);
                    }
                }
                _ => {}
            }
        }
        node.doc_string = body_node.doc_string.clone();
        new_nodes.push(node);
    }
    for (index, (src, dst)) in aliases.into_iter().enumerate() {
        let mut alias = Node::new(NodeId(0), "Identity", vec![Some(src)], vec![dst]);
        alias.name = format!("__fn{}_alias{}", node_id.0, index);
        budget.node(&alias, depth)?;
        new_nodes.push(alias);
    }

    graph.remove_node(node_id);
    for node in new_nodes {
        let inserted = graph.insert_node(node);
        expansion_depths.insert(inserted, depth + 1);
        for attr in graph.node(inserted).attributes.values() {
            budget.attribute(attr, depth)?;
        }
        register_node_subgraphs(graph, inserted);
    }
    Ok(())
}

fn refresh_shapes(graph: &mut Graph) -> Result<()> {
    let registry = nxrt_shape_inference::InferenceRegistry::native_runtime_registry();
    let opset_imports = graph.opset_imports().clone();
    registry.infer_graph(
        graph,
        &opset_imports,
        nxrt_shape_inference::MergePolicy::Permissive,
    )?;
    Ok(())
}

fn legalize_function_fallbacks(
    graph: &mut Graph,
    providers: &[ProviderPlacement],
    max_iterations: usize,
    budget: &mut IrFunctionExpansionBudget<'_>,
    depth: usize,
    executor_owns_node: fn(&Node) -> bool,
) -> Result<bool> {
    let mut changed = false;
    let mut expansion_depths = HashMap::new();
    for iteration in 0..=max_iterations {
        let placement = match assign_nodes(graph, providers, executor_owns_node) {
            Ok(placement) => placement,
            Err(_) => {
                let unsupported = unsupported_function_nodes(graph, providers, executor_owns_node)?;
                if unsupported.is_empty() {
                    return assign_nodes(graph, providers, executor_owns_node).map(|_| false);
                }
                for node in unsupported {
                    let node_depth = expansion_depths.remove(&node).unwrap_or(depth);
                    inline_model_function_node(
                        graph,
                        node,
                        budget,
                        node_depth,
                        &mut expansion_depths,
                    )?;
                }
                refresh_shapes(graph)?;
                changed = true;
                continue;
            }
        };
        let mismatches = assigned_function_mismatches(graph, providers, &placement)?;
        if mismatches.is_empty() {
            for function in graph.model_functions.values() {
                budget.function(function, depth + 1)?;
            }
            let model_functions = graph.model_functions.clone();
            for subgraph in graph.subgraph_values_mut() {
                if subgraph.model_functions.is_empty() {
                    for function in model_functions.values() {
                        budget.function(function, depth + 1)?;
                    }
                    subgraph.model_functions = model_functions.clone();
                }
                changed |= legalize_function_fallbacks(
                    subgraph,
                    providers,
                    max_iterations,
                    budget,
                    depth + 1,
                    executor_owns_node,
                )?;
            }
            return Ok(changed);
        }
        if iteration == max_iterations {
            return Err(PreparationError::Internal(format!(
                "unstable/recursive function legalization after {max_iterations} iterations"
            )));
        }
        for node in mismatches {
            let node_depth = expansion_depths.remove(&node).unwrap_or(depth);
            inline_model_function_node(graph, node, budget, node_depth, &mut expansion_depths)?;
        }
        refresh_shapes(graph)?;
        changed = true;
    }
    Err(PreparationError::Internal(
        "unstable/recursive function legalization exceeded iteration bound".into(),
    ))
}

pub fn contains_model_function_calls(graph: &Graph) -> bool {
    fn contains(graph: &Graph, inherited_catalog: &Graph) -> bool {
        let catalog = if graph.model_functions.is_empty() {
            inherited_catalog
        } else {
            graph
        };
        graph.nodes().values().any(|node| {
            catalog
                .model_functions
                .contains_key(&model_function_key(node))
        }) || graph
            .subgraphs()
            .values()
            .any(|subgraph| contains(subgraph, catalog))
    }
    contains(graph, graph)
}

/// Expand specific top-level model-local function calls that an exclusive
/// plugin declined at call-site (for example, a `pkg.gguf` op whose activation
/// dtype is unsupported by the plugin's fused kernel) so a subsequent plugin
/// compilation pass can claim the portable standard ONNX lowering on-device.
pub fn expand_model_function_nodes(
    graph: &mut Graph,
    nodes: &[NodeId],
    limits: &OnnxLoadLimits,
) -> Result<bool> {
    if nodes.is_empty() || graph.model_functions.is_empty() {
        return Ok(false);
    }
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let mut expansion_depths = HashMap::new();
    let mut changed = false;
    for &node_id in nodes {
        let Some(node) = graph.nodes().get(node_id) else {
            continue;
        };
        if !graph
            .model_functions
            .contains_key(&model_function_key(node))
        {
            continue;
        }
        inline_model_function_node(graph, node_id, &mut budget, 0, &mut expansion_depths)?;
        changed = true;
    }
    if changed {
        refresh_shapes(graph)?;
    }
    Ok(changed)
}

/// Expand model-local calls that did not acquire a kernel in the primary
/// provider's graph pass. The single-provider path shares the same bounded ONNX
/// IR legalization used by heterogeneous placement.
pub fn legalize_declined_model_functions(
    graph: &mut Graph,
    provider: &Arc<dyn ExecutionProvider>,
    limits: &OnnxLoadLimits,
    executor_owns_node: fn(&Node) -> bool,
) -> Result<bool> {
    if !contains_model_function_calls(graph) {
        return Ok(false);
    }
    let providers = [ProviderPlacement {
        ep: EpId(0),
        provider: Arc::clone(provider),
    }];
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let bound = function_like_node_bound(graph) + graph.model_functions.len();
    legalize_function_fallbacks(graph, &providers, bound, &mut budget, 0, executor_owns_node)
}

pub fn legalize_for_placement(
    graph: &Graph,
    providers: &[ProviderPlacement],
    limits: &OnnxLoadLimits,
    executor_owns_node: fn(&Node) -> bool,
) -> Result<(Graph, bool)> {
    if providers.is_empty() {
        return Err(PreparationError::Internal(
            "heterogeneous placement requires at least one provider".into(),
        ));
    }
    let mut budget = IrFunctionExpansionBudget::new(limits);
    budget.graph(graph, 0)?;
    let mut planned_graph = graph.clone();
    let bound = function_like_node_bound(&planned_graph) + planned_graph.model_functions.len();
    let legalized = if bound > 0 {
        legalize_function_fallbacks(
            &mut planned_graph,
            providers,
            bound,
            &mut budget,
            0,
            executor_owns_node,
        )?
    } else {
        false
    };
    Ok((planned_graph, legalized))
}
