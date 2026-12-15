//! Export-only SSA names and lexical dependencies. Optional holes are
//! represented by None, never by a missing name on a live ValueId. No graph or weight payload is cloned.
use crate::{
    LoaderError,
    proto::onnx::{AttributeProto, FunctionProto, GraphProto},
};
use onnx_runtime_ir::{Graph, NodeId, ValueId};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
};

pub(super) struct ExportNames<'a> {
    explicit: HashSet<&'a str>,
    next: u64,
    // Addresses identify borrowed scopes only; no pointer is dereferenced.
    captures: HashMap<*const Graph, HashMap<NodeId, HashSet<&'a str>>>,
}
impl<'a> ExportNames<'a> {
    pub(super) fn new(graph: &'a Graph) -> Result<Self, LoaderError> {
        let mut names = Self {
            explicit: HashSet::new(),
            next: 0,
            captures: HashMap::new(),
        };
        names.reserve_graph(graph)?;
        Ok(names)
    }
    fn reserve_graph(&mut self, graph: &'a Graph) -> Result<HashSet<&'a str>, LoaderError> {
        for value in graph.values().values() {
            if let Some(name) = value.name.as_deref().filter(|name| !name.is_empty()) {
                self.explicit.insert(name);
            }
        }
        let defined = local_definitions(graph);
        let local_names = defined
            .iter()
            .filter_map(|&id| graph.try_value(id)?.name.as_deref())
            .collect::<HashSet<_>>();
        let mut required = graph
            .nodes()
            .values()
            .flat_map(|node| node.input_values())
            .chain(graph.outputs().iter().copied())
            .filter(|id| !defined.contains(id))
            .filter_map(|id| {
                graph
                    .try_value(id)?
                    .name
                    .as_deref()
                    .filter(|name| !name.is_empty())
            })
            .collect::<HashSet<_>>();
        let attributes = super::attributes::ExportAttributes::new(graph)?;
        let mut captures = HashMap::<NodeId, HashSet<&'a str>>::new();
        for (_, node) in graph.nodes().iter() {
            for (_, attribute) in attributes.for_node(node)? {
                match attribute {
                    super::attributes::ExportAttribute::Graph(body) => {
                        captures
                            .entry(node.id())
                            .or_default()
                            .extend(self.reserve_graph(body)?);
                    }
                    super::attributes::ExportAttribute::Graphs(bodies) => {
                        for body in bodies {
                            captures
                                .entry(node.id())
                                .or_default()
                                .extend(self.reserve_graph(body)?);
                        }
                    }
                    super::attributes::ExportAttribute::Value(_) => {}
                }
            }
        }
        for names in captures.values() {
            required.extend(
                names
                    .iter()
                    .copied()
                    .filter(|name| !local_names.contains(name)),
            );
        }
        if !captures.is_empty() {
            self.captures.insert(graph as *const Graph, captures);
        }
        for function in graph.model_functions.values() {
            self.explicit.extend(
                function
                    .declaration
                    .input
                    .iter()
                    .chain(&function.declaration.output)
                    .map(String::as_str),
            );
            self.explicit.extend(
                function
                    .declaration
                    .value_info
                    .iter()
                    .map(|value| value.name.as_str()),
            );
            for attribute in &function.declaration.attribute_proto {
                self.reserve_proto_attribute(attribute);
            }
            self.reserve_graph(&function.body)?;
        }
        Ok(required)
    }

    pub(super) fn captured_inputs(
        &self,
        graph: &Graph,
        names: &GraphNames,
    ) -> HashMap<NodeId, Vec<ValueId>> {
        self.captures
            .get(&(graph as *const Graph))
            .into_iter()
            .flat_map(|nodes| nodes.iter())
            .map(|(&node, captures)| {
                let mut values = captures
                    .iter()
                    .filter_map(|name| names.explicit_ids.get(name).copied())
                    .collect::<Vec<_>>();
                values.sort_unstable_by_key(|id| id.0);
                values.dedup();
                (node, values)
            })
            .collect()
    }
    fn reserve_proto_attribute(&mut self, attribute: &'a AttributeProto) {
        if let Some(graph) = &attribute.g {
            self.reserve_proto_graph(graph);
        }
        for graph in &attribute.graphs {
            self.reserve_proto_graph(graph);
        }
    }
    fn reserve_proto_graph(&mut self, graph: &'a GraphProto) {
        self.explicit.extend(
            graph
                .input
                .iter()
                .chain(&graph.output)
                .chain(&graph.value_info)
                .map(|value| value.name.as_str()),
        );
        self.explicit
            .extend(graph.initializer.iter().map(|value| value.name.as_str()));
        self.explicit.extend(
            graph
                .sparse_initializer
                .iter()
                .filter_map(|value| value.values.as_ref())
                .map(|value| value.name.as_str()),
        );
        for node in &graph.node {
            self.explicit
                .extend(node.input.iter().chain(&node.output).map(String::as_str));
            for attribute in &node.attribute {
                self.reserve_proto_attribute(attribute);
            }
        }
    }
    fn fresh(&mut self, scope: &str) -> Result<String, LoaderError> {
        loop {
            let next = self.next;
            self.next = self.next.checked_add(1).ok_or_else(|| {
                invalid(
                    scope,
                    "synthetic value-name space exhausted; split the graph into smaller models"
                        .into(),
                )
            })?;
            let name = format!("__nxrt_value_{next}");
            if !self.explicit.contains(name.as_str()) {
                return Ok(name);
            }
        }
    }
}
pub(super) fn invalid(scope: &str, detail: String) -> LoaderError {
    LoaderError::InvalidEncoding {
        scope: scope.to_owned(),
        detail,
    }
}

fn local_definitions(graph: &Graph) -> HashSet<ValueId> {
    graph
        .inputs()
        .iter()
        .copied()
        .chain(graph.initializers().keys().copied())
        .chain(graph.sparse_initializers().keys().copied())
        .chain(graph.nodes().values().flat_map(|node| node.output_values()))
        .collect()
}

pub(super) struct GraphNames<'a> {
    names: HashMap<ValueId, Cow<'a, str>>,
    explicit_ids: HashMap<&'a str, ValueId>,
}
impl<'a> GraphNames<'a> {
    pub(super) fn new(
        graph: &'a Graph,
        allocator: &mut ExportNames<'a>,
        scope: &str,
        formal: Option<&'a FunctionProto>,
    ) -> Result<Self, LoaderError> {
        let mut referenced = HashSet::new();
        let defined = local_definitions(graph);
        referenced.extend(defined.iter().copied());
        referenced.extend(graph.outputs().iter().copied());
        for (_, node) in graph.nodes().iter() {
            for (kind, slots) in [("input", &node.inputs()), ("output", &node.outputs())] {
                for (index, id) in slots
                    .iter()
                    .enumerate()
                    .filter_map(|(index, id)| id.map(|id| (index, id)))
                {
                    if graph.try_value(id).is_none() {
                        return Err(invalid(
                            scope,
                            format!(
                                "node {} ({}) {kind} slot {index} references missing value {}; reconnect it to a live SSA value",
                                node.id().0,
                                node.op_type,
                                id.0
                            ),
                        ));
                    }
                    referenced.insert(id);
                }
            }
        }
        for &id in &referenced {
            if graph.try_value(id).is_none() {
                return Err(invalid(
                    scope,
                    format!(
                        "graph boundary or initializer references missing value {}; reconnect it to a live SSA value",
                        id.0
                    ),
                ));
            }
        }
        let mut pinned = HashMap::new();
        if let Some(formal) = formal {
            for (kind, ids, names) in [
                ("input", graph.inputs(), &formal.input),
                ("output", graph.outputs(), &formal.output),
            ] {
                if ids.len() != names.len() {
                    return Err(invalid(
                        scope,
                        format!(
                            "function {kind} signature has {} names but body has {} values; align declaration and body boundaries",
                            names.len(),
                            ids.len()
                        ),
                    ));
                }
                for (index, (&id, name)) in ids.iter().zip(names).enumerate() {
                    if name.is_empty() {
                        return Err(invalid(
                            scope,
                            format!(
                                "function {kind} {index} has an empty formal name; give every function parameter a nonempty name"
                            ),
                        ));
                    }
                    if let Some(existing) = graph
                        .value(id)
                        .name
                        .as_deref()
                        .filter(|name| !name.is_empty())
                        && existing != name
                    {
                        return Err(invalid(
                            scope,
                            format!(
                                "function {kind} {index} declares {name:?} but body value {} is named {existing:?}; align declaration and body names",
                                id.0
                            ),
                        ));
                    }
                    if let Some(previous) = pinned.insert(id, name.as_str())
                        && previous != name
                    {
                        return Err(invalid(
                            scope,
                            format!(
                                "value {} is bound to both {previous:?} and {name:?}; use a distinct SSA value for each formal name",
                                id.0
                            ),
                        ));
                    }
                }
            }
        }
        let mut result = Self {
            names: HashMap::new(),
            explicit_ids: HashMap::new(),
        };
        for (id, value) in graph.values().iter() {
            let name = pinned
                .get(&id)
                .copied()
                .or_else(|| value.name.as_deref().filter(|name| !name.is_empty()));
            let name = if let Some(name) = name {
                if let Some(previous) = result.explicit_ids.insert(name, id) {
                    return Err(invalid(
                        scope,
                        format!(
                            "values {} and {} both use SSA name {name:?}; assign unique names or reuse one ValueId for aliases",
                            previous.0, id.0
                        ),
                    ));
                }
                Cow::Borrowed(name)
            } else if referenced.contains(&id) {
                if !defined.contains(&id) {
                    return Err(invalid(
                        scope,
                        format!(
                            "unnamed value {} has no local definition; define it as an input/initializer/node output or name its outer-scope capture",
                            id.0
                        ),
                    ));
                }
                Cow::Owned(allocator.fresh(scope)?)
            } else {
                continue;
            };
            result.names.insert(id, name);
        }
        Ok(result)
    }
    pub(super) fn get(&self, id: ValueId) -> &str {
        self.names
            .get(&id)
            .expect("validated live export value has a name")
    }
    pub(super) fn contains(&self, id: ValueId) -> bool {
        self.names.contains_key(&id)
    }
}
