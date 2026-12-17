use std::collections::{HashMap, HashSet};

use std::ffi::{CString, c_char};
use std::ptr;
use std::sync::Arc;

use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId};
use onnx_runtime_ort_sys as ort;

use crate::abi::SubgraphClaim;
use crate::abi::weights::host_ort_value_for_weight;
use crate::error::{EpError, Result};
use crate::provider::EpId;

use super::*;

#[repr(C)]
pub(in crate::abi) struct HostValueInfo<'resolver> {
    pub(super) id: ValueId,
    pub(super) name: CString,
    pub(super) type_info: HostTypeInfo,
    pub(super) initializer: Option<LazyInitializer<'resolver>>,
    pub(super) producer: Option<*const ort::OrtNode>,
    pub(super) producer_output_index: usize,
    pub(super) consumers: Vec<(*const ort::OrtNode, i64)>,
    pub(super) is_graph_input: bool,
    pub(super) is_graph_output: bool,
    pub(super) is_from_outer_scope: bool,
    pub(super) is_constant_initializer: bool,
}

pub(super) struct LazyInitializer<'resolver> {
    pub(super) weight: onnx_runtime_ir::WeightRef,
    pub(super) resolver: Option<&'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
    // Callbacks may request the same OrtValue repeatedly; keep its address stable.
    pub(super) materialized:
        std::sync::OnceLock<std::result::Result<Option<Arc<HostInitializer>>, String>>,
}

impl HostValueInfo<'_> {
    pub(super) fn initializer(&self) -> std::result::Result<Option<&Arc<HostInitializer>>, String> {
        let Some(source) = &self.initializer else {
            return Ok(None);
        };
        source
            .materialized
            .get_or_init(|| {
                host_ort_value_for_weight(&source.weight, source.resolver).map_err(|reason| {
                    format!(
                        "initializer {} ({:?}): {reason}",
                        self.name.to_string_lossy(),
                        self.id
                    )
                })
            })
            .as_ref()
            .map(Option::as_ref)
            .map_err(Clone::clone)
    }
}

#[repr(C)]
pub(in crate::abi) struct HostOpAttr {
    pub(super) name: CString,
    pub(super) attr: Attribute,
}

pub(in crate::abi) struct HostNodeComputeContext(pub(in crate::abi) CString);

pub(super) unsafe extern "C" fn host_node_compute_context_name(
    context: *const ort::OrtNodeComputeContext,
) -> *const c_char {
    if context.is_null() {
        return ptr::null();
    }
    // SAFETY: the context borrows a live HostNodeComputeContext during CreateState.
    unsafe { (*context.cast::<HostNodeComputeContext>()).0.as_ptr() }
}

#[repr(C)]
pub(in crate::abi) struct HostNode<'resolver> {
    pub(super) id: NodeId,
    pub(in crate::abi) verified_function_specialization: Option<std::num::NonZeroU8>,
    pub(in crate::abi) function_overload: CString,
    pub(super) name: CString,
    pub(super) op_type: CString,
    pub(super) domain: CString,
    pub(super) since_version: i32,
    pub(super) inputs: Vec<*const ort::OrtValueInfo>,
    pub(super) implicit_inputs: Vec<*const ort::OrtValueInfo>,
    pub(super) outputs: Vec<*const ort::OrtValueInfo>,
    pub(super) attrs: Vec<HostOpAttr>,
    pub(super) subgraphs: Vec<(CString, Box<HostGraph<'resolver>>)>,
    /// Value infos this node's `inputs`/`outputs` point into.
    ///
    /// Held here rather than leaked. The boxes must outlive the pointers we
    /// hand the plugin, and tying them to the node does that exactly: they die
    /// when the node does, which is when the compiled plan is dropped. Leaking
    /// them was also correct in the narrow sense and grew without bound in a
    /// process that builds sessions repeatedly.
    #[allow(clippy::vec_box)]
    pub(super) owned_values: Vec<Box<HostValueInfo<'resolver>>>,
}

#[repr(C)]
pub(in crate::abi) struct HostGraph<'resolver> {
    pub(in crate::abi) resource_domain: Option<crate::resources::ResourceDomain>,
    pub(super) name: CString,
    pub(super) model_path: Vec<OrtChar>,
    pub(super) ir_version: i64,
    pub(super) model_metadata: Arc<[onnx_runtime_ir::onnx::StringStringEntryProto]>,
    pub(super) opsets: Vec<(CString, i64)>,
    pub(super) parent: *const ort::OrtNode,
    pub(super) values: HashMap<ValueId, Box<HostValueInfo<'resolver>>>,
    // Boxed nodes keep the `OrtNode` pointers handed to the plugin stable even
    // if the vector moves during construction.
    #[allow(clippy::vec_box)]
    pub(super) nodes: Vec<Box<HostNode<'resolver>>>,
    pub(super) node_index: HashMap<NodeId, usize>,
    pub(super) inputs: Vec<*const ort::OrtValueInfo>,
    pub(super) outputs: Vec<*const ort::OrtValueInfo>,
    pub(super) initializers: Vec<*const ort::OrtValueInfo>,
}

#[derive(Default)]
#[repr(C)]
pub(in crate::abi) struct HostSupportInfo {
    pub(super) fused_groups: Vec<(Vec<NodeId>, bool)>,
}

impl HostSupportInfo {
    pub(in crate::abi) fn owns_initializers_for_complete_claim(&self) -> bool {
        matches!(self.fused_groups.as_slice(), [(_, true)])
    }
    /// A native claim is atomic. Never compile an existing opaque runtime
    /// artifact into a new plugin plan; independent source claims stay eligible.
    pub(in crate::abi) fn exclude_runtime_artifacts(&mut self, graph: &Graph) -> Result<()> {
        for (index, (nodes, _)) in self.fused_groups.iter().enumerate() {
            if let Some(&compiled) = nodes
                .iter()
                .find(|&&id| graph.node(id).has_runtime_artifact())
                && nodes
                    .iter()
                    .any(|&id| !graph.node(id).has_runtime_artifact())
            {
                let node = graph.node(compiled);
                return Err(EpError::KernelFailed(format!(
                    "GetCapability claim #{index} crosses already compiled runtime node #{} '{}' ({}::{}) and fresh source nodes; split fresh claims at the opaque runtime boundary instead of recompiling its artifact or silently falling back to CPU",
                    compiled.0,
                    node.name,
                    node.domain(),
                    node.op_type
                )));
            }
        }
        self.fused_groups.retain(|(nodes, _)| {
            nodes
                .iter()
                .all(|&id| !graph.node(id).has_runtime_artifact())
        });
        Ok(())
    }
    pub(in crate::abi) fn into_claims(self, graph: &Graph, ep_id: EpId) -> Vec<SubgraphClaim> {
        self.into_claims_with_ownership(graph, ep_id)
            .into_iter()
            .map(|(claim, _)| claim)
            .collect()
    }

    pub(in crate::abi) fn into_claims_with_ownership(
        self,
        graph: &Graph,
        ep_id: EpId,
    ) -> Vec<(SubgraphClaim, bool)> {
        let captures = graph.captured_inputs_by_node();
        let mut capture_users: HashMap<ValueId, Vec<NodeId>> = HashMap::new();
        for (&owner, values) in &captures {
            for &value in values {
                capture_users.entry(value).or_default().push(owner);
            }
        }
        self.fused_groups
            .into_iter()
            .map(|(node_ids, owns_initializers)| {
                let node_set: HashSet<_> = node_ids.iter().copied().collect();
                let mut input_values = Vec::new();
                let mut output_values = Vec::new();
                for &node_id in &node_ids {
                    let node = graph.node(node_id);
                    for value_id in node
                        .input_values()
                        .chain(captures.get(&node_id).into_iter().flatten().copied())
                    {
                        let outside = graph
                            .value(value_id)
                            .producer()
                            .is_none_or(|p| !node_set.contains(&p));
                        if outside && !input_values.contains(&value_id) {
                            input_values.push(value_id);
                        }
                    }
                    for value_id in node.output_values() {
                        let value = graph.value(value_id);
                        let leaves = value.is_graph_output()
                            || value
                                .consumers()
                                .nodes()
                                .iter()
                                .any(|n| !node_set.contains(n))
                            || capture_users.get(&value_id).is_some_and(|users| {
                                users.iter().any(|node| !node_set.contains(node))
                            });
                        if leaves && !output_values.contains(&value_id) {
                            output_values.push(value_id);
                        }
                    }
                }
                (
                    SubgraphClaim {
                        ep_id,
                        node_ids,
                        input_values,
                        output_values,
                        meta_def: None,
                    },
                    owns_initializers,
                )
            })
            .collect()
    }
}

pub(super) fn encode_model_path(path: Option<&std::path::Path>) -> Vec<OrtChar> {
    let Some(path) = path else {
        return vec![0 as OrtChar];
    };
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect()
    }
    #[cfg(not(windows))]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str()
            .as_bytes()
            .iter()
            .map(|&b| b as OrtChar)
            .chain(std::iter::once(0 as OrtChar))
            .collect()
    }
}

/// Model metadata and lexical bindings inherited by one projected scope.
pub(super) struct HostGraphScope<'a, 'resolver> {
    pub(super) initializer_resolver:
        Option<&'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver>,
    pub(super) resource_domain: Option<crate::resources::ResourceDomain>,
    pub(super) opsets: &'a HashMap<String, u64>,
    pub(super) values: &'a HashMap<String, *const ort::OrtValueInfo>,
    pub(super) ir_version: Option<i64>,
    pub(super) model_metadata: Arc<[onnx_runtime_ir::onnx::StringStringEntryProto]>,
    pub(super) model_path: Option<&'a std::path::Path>,
}

// ORT reserves an empty value name for an absent optional input. Every live
// IR value needs a stable nonempty ABI identity, including compiler-created
// intermediates. Compute names from the whole source scope so GetCapability,
// each claim graph and the fused boundary see exactly the same identities.
pub(super) fn projected_value_names<'a>(
    graph: &Graph,
    outer_names: impl Iterator<Item = &'a String>,
) -> std::result::Result<HashMap<ValueId, CString>, String> {
    let mut used = HashSet::new();
    let mut names = HashMap::new();
    for (id, value) in graph.values().iter() {
        if let Some(name) = value.name.as_ref().filter(|name| !name.is_empty()) {
            if !used.insert(name.clone()) {
                return Err(format!(
                    "cannot expose value {id:?}: duplicate value name {name:?}; give distinct values unique names in this graph scope"
                ));
            }
            names.insert(
                id,
                CString::new(name.as_str())
                    .map_err(|_| format!("value {id:?} name contains an interior NUL byte"))?,
            );
        }
    }
    used.extend(outer_names.cloned());
    for (id, _) in graph.values().iter() {
        if names.contains_key(&id) {
            continue;
        }
        let mut name = format!("__nxrt_value_{}", id.0);
        while used.contains(&name) {
            name.push('_');
        }
        used.insert(name.clone());
        names.insert(
            id,
            CString::new(name).expect("generated value identity contains no NUL"),
        );
    }
    Ok(names)
}

impl<'resolver> HostGraph<'resolver> {
    /// Byte and OrtValue owners outlive every compiled state/info callback.
    /// Payloads were restricted to this projection's actual closed dependencies.
    pub(in crate::abi) fn fixed_compute_input(
        &self,
        value: ValueId,
    ) -> Result<Option<HostFixedInput>> {
        let Some(value) = self.values.get(&value) else {
            return Ok(None);
        };
        value
            .initializer()
            .map_err(EpError::KernelFailed)?
            .cloned()
            .map(HostFixedInput::from_owner)
            .transpose()
            .map(Option::flatten)
    }
    pub(in crate::abi) fn bind_complete_claim(
        &mut self,
        graph: &Graph,
        claim: &mut SubgraphClaim,
    ) -> Result<(SubgraphClaim, Vec<ComputeInputBinding>)> {
        let mut compiled = claim.clone();
        let mut bindings = Vec::new();
        let mut caller = 0;
        let mut inputs = Vec::new();
        for &value in &claim.input_values {
            if graph.is_constant_initializer(value) {
                if let Some(fixed) = self.fixed_compute_input(value)? {
                    inputs.push(value);
                    bindings.push(ComputeInputBinding::Fixed(fixed));
                }
            } else {
                inputs.push(value);
                bindings.push(ComputeInputBinding::Caller(caller));
                caller += 1;
            }
        }
        compiled.input_values = inputs;
        self.inputs = compiled
            .input_values
            .iter()
            .map(|id| value_ptr(&self.values[id]))
            .collect();
        claim
            .input_values
            .retain(|value| !graph.is_constant_initializer(*value));
        if !bindings
            .iter()
            .any(|binding| matches!(binding, ComputeInputBinding::Fixed(_)))
        {
            bindings.clear();
        }
        Ok((compiled, bindings))
    }

    /// Bind constant external-mmap initializers for an ordinary Host claim
    /// without altering `claim.input_values`. Caller inputs keep full arity;
    /// `Fixed` slots reuse immutable `Arc<HostInitializer>` backings once the
    /// live caller view matches at `Compute` time.
    ///
    /// Never fails compilation when an external initializer lacks retained
    /// backing (it stays a normal `Caller` input), and requires an exact
    /// logical byte span so `GetTensorSizeInBytes` matches the borrowed view.
    pub(in crate::abi) fn bind_host_fixed_inputs(
        &self,
        graph: &Graph,
        claim: &SubgraphClaim,
    ) -> Result<CompiledInputBindings> {
        let mut bindings = Vec::with_capacity(claim.input_values.len());
        let mut any_fixed = false;
        for (slot, &value) in claim.input_values.iter().enumerate() {
            if graph.is_constant_initializer(value)
                && self.value_has_external_mmap_backing(value)
                && let Some(fixed) = self.fixed_compute_input(value)?
                && fixed.has_exact_logical_byte_len()
            {
                bindings.push(ComputeInputBinding::Fixed(fixed));
                any_fixed = true;
            } else {
                bindings.push(ComputeInputBinding::Caller(slot));
            }
        }
        if !any_fixed {
            return Ok(CompiledInputBindings::default());
        }
        Ok(CompiledInputBindings::overlay(bindings))
    }

    pub(super) fn value_has_external_mmap_backing(&self, value: ValueId) -> bool {
        let Some(info) = self.values.get(&value) else {
            return false;
        };
        let Some(source) = &info.initializer else {
            return false;
        };
        match &source.weight {
            onnx_runtime_ir::WeightRef::Inline(tensor) => {
                tensor.data.external_mmap_region().is_some()
            }
            onnx_runtime_ir::WeightRef::External { .. } => source
                .resolver
                .and_then(|resolver| resolver.retained_bytes(&source.weight))
                .is_some_and(|bytes| bytes.external_mmap_region().is_some()),
            onnx_runtime_ir::WeightRef::Unresolved { .. } => false,
        }
    }

    pub(in crate::abi) fn retain_initializer_owners(&self, out: &mut Vec<Arc<HostInitializer>>) {
        out.extend(self.values.values().filter_map(|value| {
            value
                .initializer
                .as_ref()?
                .materialized
                .get()?
                .as_ref()
                .ok()?
                .clone()
        }));
        for node in &self.nodes {
            for (_, child) in &node.subgraphs {
                child.retain_initializer_owners(out);
            }
        }
    }

    pub(in crate::abi) fn new(
        graph: &Graph,
        resource_domain: Option<crate::resources::ResourceDomain>,
        initializer_resolver: Option<
            &'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver,
        >,
    ) -> std::result::Result<Self, String> {
        Self::new_with_model_path(graph, resource_domain, initializer_resolver, None)
    }

    pub(in crate::abi) fn new_with_model_path(
        graph: &Graph,
        resource_domain: Option<crate::resources::ResourceDomain>,
        initializer_resolver: Option<
            &'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver,
        >,
        model_path: Option<&std::path::Path>,
    ) -> std::result::Result<Self, String> {
        let order = graph.topological_order().map_err(|err| {
            format!("cannot expose graph to plugin because topological ordering failed: {err}")
        })?;
        Self::new_with_order(
            graph,
            order,
            graph.inputs().to_vec(),
            graph.outputs().to_vec(),
            0,
            HostGraphScope {
                initializer_resolver,
                opsets: &HashMap::new(),
                values: &HashMap::new(),
                ir_version: None,
                model_metadata: graph.model_metadata_props.clone(),
                resource_domain,
                model_path,
            },
        )
    }

    #[cfg(test)]
    pub(in crate::abi) fn new_for_claim(
        graph: &Graph,
        claim: &SubgraphClaim,
        resource_domain: Option<crate::resources::ResourceDomain>,
        initializer_resolver: Option<
            &'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver,
        >,
    ) -> std::result::Result<Self, String> {
        Self::new_for_claim_with_model_path(
            graph,
            claim,
            resource_domain,
            initializer_resolver,
            None,
        )
    }

    pub(in crate::abi) fn new_for_claim_with_model_path(
        graph: &Graph,
        claim: &SubgraphClaim,
        resource_domain: Option<crate::resources::ResourceDomain>,
        initializer_resolver: Option<
            &'resolver dyn onnx_runtime_ir::graph_rewrite::InitializerResolver,
        >,
        model_path: Option<&std::path::Path>,
    ) -> std::result::Result<Self, String> {
        let selected: HashSet<NodeId> = claim.node_ids.iter().copied().collect();
        let order = graph
            .topological_order()
            .map_err(|err| {
                format!("cannot expose claimed subgraph to plugin because topological ordering failed: {err}")
            })?
            .into_iter()
            .filter(|node| selected.contains(node))
            .collect::<Vec<_>>();
        Self::new_with_order(
            graph,
            order,
            claim.input_values.clone(),
            claim.output_values.clone(),
            0,
            HostGraphScope {
                initializer_resolver,
                opsets: &HashMap::new(),
                values: &HashMap::new(),
                ir_version: None,
                model_metadata: graph.model_metadata_props.clone(),
                resource_domain,
                model_path,
            },
        )
    }

    pub(super) fn new_with_order(
        graph: &Graph,
        order: Vec<NodeId>,
        graph_inputs: Vec<ValueId>,
        graph_outputs: Vec<ValueId>,
        depth: usize,
        inherited: HostGraphScope<'_, 'resolver>,
    ) -> std::result::Result<Self, String> {
        if depth > crate::abi::MAX_GRAPH_NESTING {
            return Err(format!(
                "ORT graph nesting depth {depth} exceeds the supported projection limit {}; reduce nested graph depth",
                crate::abi::MAX_GRAPH_NESTING
            ));
        }
        let ir_version = graph.ir_version.or(inherited.ir_version);
        let mut scope_opsets = inherited.opsets.clone();
        scope_opsets.extend(graph.opset_imports().clone());
        let names = projected_value_names(graph, inherited.values.keys())?;
        // A claim exposes only its closed initializer dependencies. Keep the
        // complete topology for capability discovery without retaining unrelated
        // file sources in the eventual compiled runtime.
        let captures = graph.captured_inputs_by_node();
        let mut required: HashSet<ValueId> =
            graph_inputs.iter().chain(&graph_outputs).copied().collect();
        for &id in &order {
            let node = graph.node(id);
            required.extend(node.inputs().iter().flatten().copied());
            required.extend(node.outputs().iter().flatten().copied());
            if let Some(values) = captures.get(&id) {
                required.extend(values.iter().copied());
            }
        }
        let graph_input_set: HashSet<ValueId> = graph_inputs.iter().copied().collect();
        let graph_output_set: HashSet<ValueId> = graph_outputs.iter().copied().collect();
        let mut values: HashMap<ValueId, Box<HostValueInfo>> = HashMap::new();
        for (value_id, value) in graph.values().iter() {
            let initializer = graph
                .initializers()
                .get(&value_id)
                .filter(|_| required.contains(&value_id))
                .map(|weight| LazyInitializer {
                    weight: weight.clone(),
                    resolver: inherited.initializer_resolver,
                    materialized: std::sync::OnceLock::new(),
                });
            let is_from_outer_scope = depth > 0
                && value.producer().is_none()
                && !graph_input_set.contains(&value_id)
                && !graph.is_initializer(value_id)
                && value
                    .name
                    .as_ref()
                    .is_some_and(|name| inherited.values.contains_key(name));
            values.insert(
                value_id,
                Box::new(HostValueInfo {
                    id: value_id,
                    name: names[&value_id].clone(),
                    type_info: HostTypeInfo::for_value(graph, value)?,
                    initializer,
                    producer: None,
                    producer_output_index: 0,
                    consumers: Vec::new(),
                    is_graph_input: graph_input_set.contains(&value_id),
                    is_graph_output: graph_output_set.contains(&value_id),
                    is_from_outer_scope,
                    is_constant_initializer: graph.is_constant_initializer(value_id),
                }),
            );
        }

        let mut lexical_values = inherited.values.clone();
        for (id, value) in graph.values().iter() {
            if let Some(name) = value.name.as_ref().filter(|name| !name.is_empty())
                && (value.producer().is_some()
                    || graph.inputs().contains(&id)
                    || graph.is_initializer(id)
                    || !lexical_values.contains_key(name))
            {
                lexical_values.insert(name.clone(), value_ptr(&values[&id]));
            }
        }
        let mut nodes = Vec::with_capacity(order.len());
        let mut node_index = HashMap::new();
        for node_id in order {
            let node = graph.node(node_id);
            let mut host_node = Box::new(HostNode {
                id: node_id,
                verified_function_specialization: node.verified_function_specialization(),
                function_overload: cstring_lossless(&node.overload, "function overload", node_id)?,
                name: cstring_lossless(&node.name, "node name", node_id)?,
                op_type: cstring_lossless(&node.op_type, "node op_type", node_id)?,
                domain: cstring_lossless(node.domain(), "node domain", node_id)?,
                since_version: {
                    let version = since_version(graph, node);
                    if version > 0 { version } else {
                        scope_opsets.get(node.domain())
                            .and_then(|version| i32::try_from(*version).ok()).unwrap_or(0)
                    }
                },
                inputs: node
                    .inputs()
                    .iter()
                    .map(|slot| {
                        slot.and_then(|v| {
                            graph.value(v).name.as_ref().filter(|name| !name.is_empty()).and_then(|name| lexical_values.get(name).copied())
                                .or_else(|| values.get(&v).map(|value| value_ptr(value)))
                        }).unwrap_or(ptr::null())
                    })
                    .collect(),
                implicit_inputs: {
                    let mut names = std::collections::BTreeSet::new();
                    for ((owner, _), body) in graph.subgraphs() {
                        if *owner == node_id { names.extend(body.required_outer_names()); }
                    }
                    names.into_iter().map(|name| lexical_values.get(&name).copied().ok_or_else(|| format!("node {node_id:?} subgraph captures '{name}' but no enclosing graph defines it; bind that value in the lexical scope")))
                        .collect::<std::result::Result<Vec<_>, String>>()?
                },
                outputs: node
                    .outputs()
                    .iter()
                    .map(|slot| {
                        slot.and_then(|v| values.get(&v))
                            .map(|value| value_ptr(value))
                            .unwrap_or(ptr::null())
                    })
                    .collect(),
                attrs: node
                    .attributes
                    .iter()
                    .map(|(name, attr)| {
                        Ok(HostOpAttr {
                            name: CString::new(name.as_str()).map_err(|_| {
                                format!(
                                    "attribute {name:?} on node {node_id:?} contains an interior NUL byte"
                                )
                            })?,
                            // Graph payloads are projected through Node_GetSubgraphs,
                            // not cloned recursively into a second ABI-owned tree.
                            attr: match attr {
                                Attribute::Graph(_) => Attribute::Graph(Box::default()),
                                Attribute::Graphs(_) => return Err(format!(
                                    "node {node_id:?} GRAPH-list attribute '{name}' cannot be represented losslessly by ORT's graph-name API; use native graph compilation"
                                )),
                                _ => attr.clone(),
                            },
                        })
                    })
                    .collect::<std::result::Result<Vec<_>, String>>()?,
                // Empty: these point into `HostGraph::values`, which outlives the
                // node, so the node owns nothing of its own here.
                owned_values: Vec::new(),
                subgraphs: Vec::new(),
            });
            let node_ptr = (&*host_node as *const HostNode).cast::<ort::OrtNode>();
            let mut nested = graph
                .subgraphs()
                .iter()
                .filter(|((owner, _), _)| *owner == node_id)
                .collect::<Vec<_>>();
            nested.sort_by(|((_, lhs), _), ((_, rhs), _)| {
                (&lhs.name, lhs.index).cmp(&(&rhs.name, rhs.index))
            });
            for ((_, attribute), body) in nested {
                if attribute.index.is_some() {
                    return Err(format!(
                        "node {node_id:?} graph-list attribute {attribute} cannot be represented \
                         losslessly by the ORT Node_GetSubgraphs attribute-name contract; use \
                         native graph compilation for GRAPH-list patterns"
                    ));
                }
                let body_order = body.topological_order().map_err(|reason| {
                    format!("node {node_id:?} subgraph {attribute} topological ordering: {reason}")
                })?;
                let mut child = Box::new(
                    Self::new_with_order(
                        body,
                        body_order,
                        body.inputs().to_vec(),
                        body.outputs().to_vec(),
                        depth + 1,
                        HostGraphScope {
                            initializer_resolver: inherited.initializer_resolver,
                            opsets: &scope_opsets,
                            values: &lexical_values,
                            ir_version,
                            model_metadata: inherited.model_metadata.clone(),
                            resource_domain: inherited.resource_domain.clone(),
                            model_path: inherited.model_path,
                        },
                    )
                    .map_err(|reason| format!("node {node_id:?} subgraph {attribute}: {reason}"))?,
                );
                child.parent = node_ptr;
                host_node.subgraphs.push((
                    cstring_lossless(&attribute.name, "graph attribute name", node_id)?,
                    child,
                ));
            }

            for (output_idx, slot) in node.outputs().iter().enumerate() {
                if let Some(output) = slot
                    && let Some(value) = values.get_mut(output)
                {
                    value.producer = Some(node_ptr);
                    value.producer_output_index = output_idx;
                }
            }
            for (input_idx, slot) in node.inputs().iter().enumerate() {
                if let Some(input) = slot
                    && let Some(value) = values.get_mut(input)
                {
                    value.consumers.push((node_ptr, input_idx as i64));
                }
            }
            // ORT ValueInfo_GetValueConsumers also reports implicit subgraph
            // captures with input index -1.
            if let Some(captured) = captures.get(&node_id) {
                for input in captured {
                    if let Some(value) = values.get_mut(input) {
                        value.consumers.push((node_ptr, -1));
                    }
                }
            }
            node_index.insert(node_id, nodes.len());
            nodes.push(host_node);
        }

        let inputs = graph_inputs
            .iter()
            .filter_map(|v| values.get(v).map(|value| value_ptr(value)))
            .collect();
        let outputs = graph_outputs
            .iter()
            .filter_map(|v| values.get(v).map(|value| value_ptr(value)))
            .collect();
        let initializers = graph
            .initializers()
            .keys()
            .filter(|v| required.contains(v))
            .filter_map(|v| values.get(v).map(|value| value_ptr(value)))
            .collect();
        let mut opsets = scope_opsets
            .iter()
            .map(|(domain, version)| {
                Ok((
                    CString::new(domain.as_str())
                        .map_err(|_| format!("opset domain {domain:?} contains NUL"))?,
                    i64::try_from(*version)
                        .map_err(|_| format!("opset version {version} exceeds i64"))?,
                ))
            })
            .collect::<std::result::Result<Vec<_>, String>>()?;
        opsets.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Ok(Self {
            name: c"main_graph".to_owned(),
            model_path: encode_model_path(inherited.model_path),
            ir_version: ir_version.unwrap_or(0),
            model_metadata: inherited.model_metadata,
            resource_domain: inherited.resource_domain,
            opsets,
            parent: ptr::null(),
            values,
            nodes,
            node_index,
            inputs,
            outputs,
            initializers,
        })
    }

    pub(in crate::abi) fn as_ort_graph(&self) -> *const ort::OrtGraph {
        (self as *const HostGraph).cast::<ort::OrtGraph>()
    }
}

impl HostNode<'_> {
    pub(in crate::abi) fn fused(
        graph: &Graph,
        claim: &SubgraphClaim,
        index: usize,
    ) -> std::result::Result<Box<Self>, String> {
        let value_ptrs = claim
            .input_values
            .iter()
            .map(|value| {
                graph
                    .try_value(*value)
                    .ok_or_else(|| format!("fused plugin input value {value:?} is not live"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let output_value_ptrs = claim
            .output_values
            .iter()
            .map(|value| {
                graph
                    .try_value(*value)
                    .ok_or_else(|| format!("fused plugin output value {value:?} is not live"))
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let names = projected_value_names(graph, std::iter::empty())?;
        let mut inputs = Vec::with_capacity(value_ptrs.len());
        let mut outputs = Vec::with_capacity(output_value_ptrs.len());
        let mut owned_values = Vec::new();
        for value in value_ptrs.into_iter().chain(output_value_ptrs) {
            owned_values.push(Box::new(HostValueInfo {
                id: value.id(),
                name: names[&value.id()].clone(),
                type_info: HostTypeInfo::for_value(graph, value)?,
                initializer: None,
                producer: None,
                producer_output_index: 0,
                consumers: Vec::new(),
                is_graph_input: false,
                is_graph_output: false,
                is_from_outer_scope: false,
                is_constant_initializer: false,
            }));
        }
        for value in owned_values.iter().take(claim.input_values.len()) {
            inputs.push(value_ptr(value));
        }
        for value in owned_values.iter().skip(claim.input_values.len()) {
            outputs.push(value_ptr(value));
        }
        // `owned_values` moves into the node below, so the pointers just taken
        // stay valid for exactly as long as the node that holds them.
        let mut node = Box::new(Self {
            id: NodeId(index as u32),
            verified_function_specialization: None,
            function_overload: CString::default(),
            name: CString::new(format!("native_plugin_fused_{index}")).unwrap(),
            op_type: c"NativePluginFused".to_owned(),
            // Our own domain: this operator is invented here and Microsoft
            // never specified it. Matches `onnx_runtime_ir::RUNTIME_DOMAIN`,
            // spelled literally because a C string is needed here.
            domain: c"pkg.nxrt._private".to_owned(),
            since_version: 1,
            inputs,
            outputs,
            implicit_inputs: Vec::new(),
            attrs: Vec::new(),
            subgraphs: Vec::new(),
            owned_values,
        });
        node.attrs.push(HostOpAttr {
            name: c"native_plugin_fusion_id".to_owned(),
            attr: Attribute::Int(index as i64),
        });
        Ok(node)
    }

    pub(in crate::abi) fn compute_context(&self) -> HostNodeComputeContext {
        HostNodeComputeContext(self.name.clone())
    }

    pub(in crate::abi) fn into_plugin_ep_context_node(self) -> crate::abi::PluginEpContextNode {
        let inputs = self
            .inputs
            .iter()
            .map(|&p| {
                if p.is_null() {
                    String::new()
                } else {
                    unsafe { &*p.cast::<HostValueInfo>() }
                        .name
                        .to_string_lossy()
                        .into_owned()
                }
            })
            .collect();
        let outputs = self
            .outputs
            .iter()
            .map(|&p| {
                if p.is_null() {
                    String::new()
                } else {
                    unsafe { &*p.cast::<HostValueInfo>() }
                        .name
                        .to_string_lossy()
                        .into_owned()
                }
            })
            .collect();
        let attributes = self
            .attrs
            .into_iter()
            .map(|a| (a.name.to_string_lossy().into_owned(), a.attr))
            .collect();
        crate::abi::PluginEpContextNode {
            name: self.name.to_string_lossy().into_owned(),
            op_type: self.op_type.to_string_lossy().into_owned(),
            domain: self.domain.to_string_lossy().into_owned(),
            inputs,
            outputs,
            attributes,
        }
    }
}

pub(in crate::abi) fn dtype_to_ort(dtype: DataType) -> ort::ONNXTensorElementDataType {
    dtype.to_onnx() as ort::ONNXTensorElementDataType
}

pub(in crate::abi) fn since_version(graph: &Graph, node: &Node) -> i32 {
    // Through the IR's resolver, so a plugin is told the same version shape
    // inference and dispatch use. These previously disagreed: this function
    // converted to `i32` and the executor to `u64`, so a version between the
    // two ranges was honoured by one and ignored by the other.
    graph
        .effective_opset(node)
        .and_then(|version| i32::try_from(version).ok())
        .unwrap_or(0)
}
