//! One borrowed view of graph-valued attributes, including index-only bodies.
use super::names::invalid;
use crate::LoaderError;
use onnx_runtime_ir::{Attribute, Graph, Node, NodeId};
use std::collections::{BTreeMap, HashMap};

pub(super) enum ExportAttribute<'a> {
    Value(&'a Attribute),
    Graph(&'a Graph),
    Graphs(Vec<&'a Graph>),
}
#[derive(Default)]
struct Bodies<'a> {
    single: Option<&'a Graph>,
    indexed: BTreeMap<usize, &'a Graph>,
}
pub(super) struct ExportAttributes<'a> {
    by_node: HashMap<NodeId, BTreeMap<&'a str, Bodies<'a>>>,
}
impl<'a> ExportAttributes<'a> {
    pub(super) fn new(graph: &'a Graph) -> Result<Self, LoaderError> {
        let mut result = Self {
            by_node: HashMap::new(),
        };
        for ((owner, key), body) in graph.subgraphs() {
            if graph.try_node(*owner).is_none() {
                return Err(invalid(
                    "graph",
                    format!(
                        "body {key} references missing owner node {}; reconnect or remove this body registration",
                        owner.0
                    ),
                ));
            }
            let bodies = result
                .by_node
                .entry(*owner)
                .or_default()
                .entry(key.name.as_str())
                .or_default();
            if let Some(index) = key.index {
                bodies.indexed.insert(index, body);
            } else {
                bodies.single = Some(body);
            }
        }
        Ok(result)
    }
    pub(super) fn for_node(
        &self,
        node: &'a Node,
    ) -> Result<Vec<(&'a str, ExportAttribute<'a>)>, LoaderError> {
        let bodies = self.by_node.get(&node.id());
        let mut keys = node
            .attributes
            .keys()
            .map(String::as_str)
            .chain(bodies.into_iter().flat_map(|bodies| bodies.keys().copied()))
            .collect::<Vec<_>>();
        keys.sort_unstable();
        keys.dedup();
        let mut result = Vec::with_capacity(keys.len());
        for key in keys {
            let fail = |detail| {
                invalid(
                    &format!("node {} ({}) attribute {key:?}", node.id().0, node.op_type),
                    detail,
                )
            };
            let overrides = bodies.and_then(|bodies| bodies.get(key));
            let single = overrides.and_then(|bodies| bodies.single);
            let indexed = overrides.map(|bodies| &bodies.indexed);
            let has_indexed = indexed.is_some_and(|bodies| !bodies.is_empty());
            let inline = node.attributes.get(key);
            if single.is_some() && (has_indexed || matches!(inline, Some(Attribute::Graphs(_)))) {
                return Err(fail(
                    "both GRAPH and GRAPHS bodies are registered; choose one attribute kind".into(),
                ));
            }
            let entries = || {
                indexed
                    .into_iter()
                    .flat_map(|bodies| bodies.iter().map(|(&index, &body)| (index, body)))
            };
            let attribute = match inline {
                Some(Attribute::Graph(fallback)) => {
                    if has_indexed {
                        return Err(fail("GRAPH declaration has indexed GRAPHS bodies; align the declaration and body locations".into()));
                    }
                    ExportAttribute::Graph(single.unwrap_or(fallback))
                }
                Some(Attribute::Graphs(fallback)) => ExportAttribute::Graphs(merge_list(
                    &fail,
                    fallback.iter().collect(),
                    entries(),
                )?),
                Some(value) => {
                    if single.is_some() || has_indexed {
                        return Err(fail("indexed graph bodies conflict with a non-graph attribute; use a GRAPH/GRAPHS declaration or remove the body registration".into()));
                    }
                    ExportAttribute::Value(value)
                }
                None => {
                    if let Some(body) = single {
                        ExportAttribute::Graph(body)
                    } else {
                        ExportAttribute::Graphs(merge_list(&fail, Vec::new(), entries())?)
                    }
                }
            };
            result.push((key, attribute));
        }
        Ok(result)
    }
}
fn merge_list<'a>(
    fail: &impl Fn(String) -> LoaderError,
    mut bodies: Vec<&'a Graph>,
    indexed: impl Iterator<Item = (usize, &'a Graph)>,
) -> Result<Vec<&'a Graph>, LoaderError> {
    for (index, body) in indexed {
        if index < bodies.len() {
            bodies[index] = body;
        } else if index == bodies.len() {
            bodies.push(body);
        } else {
            return Err(fail(format!(
                "GRAPHS list is missing index {} before index {index}; register contiguous elements starting at zero",
                bodies.len()
            )));
        }
    }
    Ok(bodies)
}
