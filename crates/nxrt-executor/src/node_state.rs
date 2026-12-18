//! A logical graph owns semantic state; compiled shape plans only borrow it.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{EpError, ExecutionProvider, NodeRunState};
use nxrt_ir::{Graph, GraphAttribute, NodeId};

use crate::{
    NodeExecutionStateGraphStep, NodeExecutionStatePath, NodeStateVisitResult, RuntimeError,
    RuntimeResult as Result, is_control_flow_op,
};

pub type StateVisitor<'a> =
    dyn FnMut(&NodeExecutionStatePath, &dyn NodeRunState) -> NodeStateVisitResult + 'a;

#[derive(Default)]
pub struct NodeRunStateRegistry {
    // None is only the standalone KernelCache test/construction seam. Real
    // executors always install declarations from their logical source scope.
    declarations: Option<BTreeMap<NodeId, Option<&'static str>>>,
    source_nodes: Option<BTreeSet<NodeId>>,
    states: Mutex<BTreeMap<NodeId, Arc<dyn NodeRunState>>>,
}
impl NodeRunStateRegistry {
    pub fn bind(
        &self,
        node: NodeId,
        initial: Arc<dyn NodeRunState>,
    ) -> nxrt_ep_api::Result<Arc<dyn NodeRunState>> {
        if self
            .source_nodes
            .as_ref()
            .is_some_and(|nodes| !nodes.contains(&node))
        {
            return Err(EpError::KernelFailed(format!(
                "mutable compiled node #{} has no logical source identity; preserve semantic-node provenance in provider rewrites",
                node.0
            )));
        }
        if let Some(declarations) = &self.declarations {
            match declarations.get(&node) {
                Some(Some(schema)) if *schema == initial.portable_schema() => {}
                Some(Some(schema)) => {
                    return Err(EpError::KernelFailed(format!(
                        "node #{} kernel state schema '{}' differs from logical schema '{schema}'; preserve semantic state identity in provider rewrites",
                        node.0,
                        initial.portable_schema()
                    )));
                }
                Some(None) => {
                    return Err(EpError::KernelFailed(format!(
                        "node #{} was declared stateless but its kernel bound mutable state; implement the provider's semantic inventory before executing this plan",
                        node.0
                    )));
                }
                None => {
                    return Err(EpError::KernelFailed(format!(
                        "compiled mutable node #{} has no logical source-state declaration; preserve source node identity when rewriting shape plans",
                        node.0
                    )));
                }
            }
        }
        let mut states = self.states.lock().map_err(|_| EpError::KernelFailed(
            "logical semantic-state registry is poisoned; reload this session before executing or restoring it".into()))?;
        if let Some(existing) = states.get(&node)
            && existing.portable_schema() != initial.portable_schema()
        {
            return Err(EpError::KernelFailed(format!(
                "node #{} compiled state schema '{}' differs from its retained schema '{}'; preserve logical semantic-state codec identity across shape plans",
                node.0,
                initial.portable_schema(),
                existing.portable_schema()
            )));
        }
        Ok(Arc::clone(states.entry(node).or_insert(initial)))
    }
}

struct InventoryFailure {
    node: NodeExecutionStatePath,
    source: Arc<EpError>,
}

/// The root owns this complete tree even when no branch or shape plan exists.
/// ChildExecutor and compiled variants share a scope, never copy its states.
pub struct NodeStateScope {
    path: Arc<[NodeExecutionStateGraphStep]>,
    provider: Arc<dyn ExecutionProvider>,
    execution_provider: Mutex<Option<Arc<dyn ExecutionProvider>>>,
    imports: HashMap<String, u64>,
    registry: Arc<NodeRunStateRegistry>,
    children: BTreeMap<(NodeId, GraphAttribute), Arc<NodeStateScope>>,
    failure: Option<InventoryFailure>,
    mixed_placement: Mutex<bool>,
}
impl NodeStateScope {
    pub fn root(graph: &Graph, provider: Arc<dyn ExecutionProvider>) -> Arc<Self> {
        Self::build(graph, graph.opset_imports(), provider, Arc::from([]))
    }
    fn build(
        graph: &Graph,
        inherited: &HashMap<String, u64>,
        provider: Arc<dyn ExecutionProvider>,
        path: Arc<[NodeExecutionStateGraphStep]>,
    ) -> Arc<Self> {
        let mut states = BTreeMap::new();
        let mut declarations = BTreeMap::new();
        let mut failure = None;
        let claims = nxrt_ep_api::GraphKernelClaims::query(provider.as_ref(), graph);
        for (id, node) in graph.nodes().iter() {
            let native_control = is_control_flow_op(&node.op_type, node.domain())
                && claims.as_ref().is_ok_and(|claims| !claims.contains(id));
            if native_control {
                declarations.insert(id, None);
                continue;
            }
            // GraphProto bodies inherit their model imports. Per-node local
            // function provenance remains authoritative over that table.
            let opset = node
                .local_opset()
                .or_else(|| inherited.get(node.domain()).copied());
            let outcome = opset.ok_or_else(|| EpError::KernelFailed(format!(
                "semantic node '{}' ({}::{}) has no imported opset; declare its model domain before capturing state", node.name, node.domain(), node.op_type)))
                .and_then(|opset| provider.create_node_run_state(node, opset));
            match outcome {
                Ok(Some(state)) => {
                    declarations.insert(id, Some(state.portable_schema()));
                    states.insert(id, Arc::from(state));
                }
                Ok(None) => {
                    declarations.insert(id, None);
                }
                Err(source) => {
                    if failure.is_none() {
                        failure = Some(InventoryFailure {
                            node: NodeExecutionStatePath {
                                graphs: Arc::clone(&path),
                                node: id,
                            },
                            source: Arc::new(source),
                        });
                    }
                }
            }
        }
        // Unknown inventory must remain usable for ordinary execution, but it
        // can never certify a portable boundary. Its bound state still survives
        // shape eviction through this shared registry.
        let registry = Arc::new(NodeRunStateRegistry {
            declarations: if failure.is_none() {
                Some(declarations)
            } else {
                None
            },
            source_nodes: Some(graph.nodes().iter().map(|(id, _)| id).collect()),
            states: Mutex::new(states),
        });
        let imports = inherited.clone();
        let children = graph
            .subgraphs()
            .iter()
            .map(|(key, body)| {
                let mut next = path.to_vec();
                next.push(NodeExecutionStateGraphStep {
                    owner: key.0,
                    attribute: key.1.clone(),
                });
                (
                    key.clone(),
                    Self::build(body, &imports, Arc::clone(&provider), next.into()),
                )
            })
            .collect();
        Arc::new(Self {
            path,
            provider,
            execution_provider: Mutex::new(None),
            imports,
            registry,
            children,
            failure,
            mixed_placement: Mutex::new(false),
        })
    }
    pub fn registry(&self) -> &Arc<NodeRunStateRegistry> {
        &self.registry
    }

    pub fn child(&self, key: &(NodeId, GraphAttribute)) -> Result<Arc<Self>> {
        self.children.get(key).map(Arc::clone).ok_or_else(|| RuntimeError::UnsupportedExecutionState {
            reason: format!("compiled subgraph node#{}/{} has no logical source scope; preserve graph-attribute provenance in provider rewrites", key.0.0, key.1),
        })
    }
    pub fn ensure_provider(&self, provider: &Arc<dyn ExecutionProvider>) -> Result<()> {
        if Arc::ptr_eq(&self.provider, provider) {
            return Ok(());
        }
        let mut selected = self.execution_provider.lock().map_err(|_| {
            RuntimeError::Internal(
                "logical provider-state selection is poisoned; reload this session".into(),
            )
        })?;
        if selected
            .as_ref()
            .is_some_and(|selected| Arc::ptr_eq(selected, provider))
        {
            return Ok(());
        }
        let empty = self
            .registry
            .states
            .lock()
            .map_err(|_| {
                RuntimeError::Internal(
                    "logical semantic-state registry is poisoned; reload this session".into(),
                )
            })?
            .is_empty();
        if empty {
            // Ordinary shape fallback remains valid before any semantic state
            // exists. It invalidates portable inventory instead of certifying
            // the original provider's declaration on a different owner.
            *selected = Some(Arc::clone(provider));
            return Ok(());
        }
        Err(RuntimeError::UnsupportedExecutionState {
            reason: format!(
                "logical graph state belongs to provider '{}' {:?}, but this shape plan selected '{}' {:?}; implement an explicit provider-state transfer before sharing this scope",
                self.provider.name(),
                self.provider.device_id(),
                provider.name(),
                provider.device_id()
            ),
        })
    }
    pub fn mark_mixed_placement(&self) -> Result<()> {
        *self.mixed_placement.lock().map_err(|_| {
            RuntimeError::Internal(
                "logical mixed-provider selection is poisoned; reload this session".into(),
            )
        })? = true;
        Ok(())
    }
    pub fn ensure_inventory(&self) -> Result<()> {
        if *self.mixed_placement.lock().map_err(|_| {
            RuntimeError::Internal(
                "logical mixed-provider selection is poisoned; reload this session".into(),
            )
        })? {
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "logical graph scope {:?} executed across multiple providers; supply complete provider-state transfer participants before portable capture or restore",
                    self.path
                ),
            });
        }
        if let Some(selected) = self
            .execution_provider
            .lock()
            .map_err(|_| {
                RuntimeError::Internal(
                    "logical provider-state selection is poisoned; reload this session".into(),
                )
            })?
            .as_ref()
        {
            return Err(RuntimeError::UnsupportedExecutionState {
                reason: format!(
                    "logical template provider '{}' changed to '{}' during shape placement; resolve the new provider's complete inventory before portable capture or restore",
                    self.provider.name(),
                    selected.name()
                ),
            });
        }
        if let Some(failure) = &self.failure {
            return Err(RuntimeError::NodeExecutionStateInventory {
                node: failure.node.clone(),
                source: Arc::clone(&failure.source),
            });
        }
        drop(self.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before capture or restore".into()))?);
        for child in self.children.values() {
            child.ensure_inventory()?;
        }
        Ok(())
    }
    pub fn visit_live(&self, visitor: &mut StateVisitor<'_>) -> Result<()> {
        self.ensure_inventory()?;
        self.visit_live_admitted(visitor)
    }

    fn visit_live_admitted(&self, visitor: &mut StateVisitor<'_>) -> Result<()> {
        let states = self.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before capture or restore".into()))?;
        for (&node, state) in states.iter() {
            let path = NodeExecutionStatePath {
                graphs: Arc::clone(&self.path),
                node,
            };
            visitor(&path, state.as_ref()).map_err(|source| {
                RuntimeError::ExecutionStateVisitor {
                    node: path.clone(),
                    source,
                }
            })?;
        }
        drop(states);
        for child in self.children.values() {
            child.visit_live_admitted(visitor)?;
        }
        Ok(())
    }
    pub fn visit_initial(&self, graph: &Graph, visitor: &mut StateVisitor<'_>) -> Result<()> {
        self.ensure_inventory()?;
        self.visit_initial_admitted(graph, visitor)
    }

    fn visit_initial_admitted(&self, graph: &Graph, visitor: &mut StateVisitor<'_>) -> Result<()> {
        let states = self.registry.states.lock().map_err(|_| RuntimeError::Internal(
            "logical semantic-state registry is poisoned; reload the session before initial capture".into()))?;
        for &node in states.keys() {
            let path = NodeExecutionStatePath {
                graphs: Arc::clone(&self.path),
                node,
            };
            let source = graph.nodes().get(node).ok_or_else(|| RuntimeError::UnsupportedExecutionState {
                reason: format!("logical state {path} is missing from its original graph; preserve node provenance before initial capture"),
            })?;
            let opset = source.local_opset().or_else(|| self.imports.get(source.domain()).copied())
                .ok_or_else(|| RuntimeError::Internal(format!("initial state {path} has no opset after inventory admission; reload the model")))?;
            let state = self.provider.create_node_run_state(source, opset)
                .map_err(|source| RuntimeError::NodeExecutionStateInventory { node: path.clone(), source: Arc::new(source) })?
                .ok_or_else(|| RuntimeError::Internal(format!("provider changed mutable {path} to stateless after inventory admission; reload the model")))?;
            let expected_schema = states[&node].portable_schema();
            if state.portable_schema() != expected_schema {
                return Err(RuntimeError::UnsupportedExecutionState {
                    reason: format!(
                        "initial codec for {path} changed from '{expected_schema}' to '{}'; reload with a provider preserving logical codec identity",
                        state.portable_schema()
                    ),
                });
            }
            visitor(&path, state.as_ref()).map_err(|source| {
                RuntimeError::ExecutionStateVisitor {
                    node: path.clone(),
                    source,
                }
            })?;
        }
        drop(states);
        for (key, child) in &self.children {
            let graph = graph.subgraphs().get(key).ok_or_else(|| {
                RuntimeError::Internal(format!(
                    "logical subgraph node#{}/{} is missing; preserve source graph provenance",
                    key.0.0, key.1
                ))
            })?;
            child.visit_initial_admitted(graph, visitor)?;
        }
        Ok(())
    }
}
