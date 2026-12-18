//! Stable semantic addresses are graph scopes, never compiled-plan identities.
use nxrt_ir::{GraphAttribute, NodeId};
use std::sync::Arc;

/// Visitor errors retain their source without embedding a large runtime error.
pub type NodeStateVisitResult = Result<(), Box<dyn std::error::Error + Send + Sync>>;

/// One lexical graph-valued attribute of an owning operator.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeExecutionStateGraphStep {
    pub owner: NodeId,
    pub attribute: GraphAttribute,
}

/// A logical node address within a model, independent of shape specialization.
/// Attribute names and ordered GRAPHS positions remain separate typed fields.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeExecutionStatePath {
    pub graphs: Arc<[NodeExecutionStateGraphStep]>,
    pub node: NodeId,
}
impl std::fmt::Display for NodeExecutionStatePath {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("root")?;
        for step in self.graphs.iter() {
            write!(f, "/node#{}/{:?}", step.owner.0, step.attribute.name)?;
            if let Some(index) = step.attribute.index {
                write!(f, "[{index}]")?;
            }
        }
        write!(f, "/node#{}", self.node.0)
    }
}
