use std::any::Any;
use std::collections::HashSet;
use std::sync::Arc;

use nxrt_ir::{Graph, Node};

use super::{PluginCompiledKernel, PluginExecutionPlan, SubgraphClaim};
use crate::{EpError, Result};

pub const PLUGIN_FUSED_DOMAIN: &str = nxrt_ir::RUNTIME_DOMAIN;
pub const PLUGIN_FUSED_OP: &str = "NativePluginFused";

/// A compilation that can retain an exact claim's source graph before the
/// caller rewrites the owning graph.
pub struct PluginGraphCompilation<'graph> {
    pub(super) source: &'graph Graph,
    pub(super) claims: Vec<SubgraphClaim>,
    pub(super) plan: PluginExecutionPlan,
}

impl PluginGraphCompilation<'_> {
    pub fn claims(&self) -> &[SubgraphClaim] {
        &self.claims
    }

    pub fn plan(&self) -> &PluginExecutionPlan {
        &self.plan
    }

    pub(super) fn into_parts(self) -> (Vec<SubgraphClaim>, PluginExecutionPlan) {
        (self.claims, self.plan)
    }

    /// Retain the exact source boundary and kernel for one accepted claim.
    /// The caller associates the result with its owning provider instance.
    pub fn retain_partition<T: Any + Send + Sync>(
        &self,
        index: usize,
        owner: Arc<T>,
    ) -> Result<Arc<PluginPartitionArtifact>> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "plugin claim {index} has no compiled partition; retain a claim from this compilation"
            ))
        };
        let claim = self.claims.get(index).ok_or_else(invalid)?;
        let kernel = self.plan.kernel(index).ok_or_else(invalid)?;

        let selected: HashSet<_> = claim.node_ids.iter().copied().collect();
        let mut shape_graph = self.source.clone();
        shape_graph.set_inputs(claim.input_values.clone());
        shape_graph.set_outputs(claim.output_values.clone());
        let remove = shape_graph
            .nodes()
            .keys()
            .filter(|node| !selected.contains(node))
            .collect::<Vec<_>>();
        shape_graph.remove_nodes(&remove);
        let live_values = shape_graph.values().keys().collect::<HashSet<_>>();
        shape_graph.retain_initializers(|value, _| live_values.contains(value));
        shape_graph.topological_order().map_err(|error| {
            EpError::KernelFailed(format!(
                "cannot replay shapes for plugin claim {index}: claimed graph is not a DAG ({error}); correct the plugin's node claim"
            ))
        })?;

        Ok(Arc::new(PluginPartitionArtifact {
            kernel,
            owner,
            shape_graph,
        }))
    }
}

/// Owns the live plugin kernel and its shape-replay graph. A model attribute
/// cannot manufacture this runtime attachment.
pub struct PluginPartitionArtifact {
    kernel: PluginCompiledKernel,
    owner: Arc<dyn Any + Send + Sync>,
    shape_graph: Graph,
}

impl PluginPartitionArtifact {
    pub fn for_owner<'node, T: Any + Send + Sync>(
        node: &'node Node,
        owner: &Arc<T>,
    ) -> Result<&'node Self> {
        let artifact = node.runtime_artifact::<Self>().ok_or_else(|| EpError::KernelFailed("plugin fused node has no actual native runtime artifact; model-supplied fusion attributes cannot select a compiled kernel".into()))?;
        if !artifact
            .owner
            .downcast_ref::<T>()
            .is_some_and(|actual| std::ptr::eq(actual, owner.as_ref()))
        {
            return Err(EpError::KernelFailed("plugin runtime artifact belongs to a different provider instance; preserve its actual compiled provider when cloning a runtime graph".into()));
        }
        Ok(artifact)
    }

    pub fn kernel(&self) -> &PluginCompiledKernel {
        &self.kernel
    }

    pub fn shape_graph(&self) -> &Graph {
        &self.shape_graph
    }
}

/// Identify a native runtime plugin-fused node. The marker is not authority.
pub fn is_plugin_fused_node(node: &Node) -> bool {
    node.domain() == PLUGIN_FUSED_DOMAIN && node.op_type == PLUGIN_FUSED_OP
}

/// The immutable source graph of a compiled partition, never a Graph attribute.
pub fn plugin_shape_graph(node: &Node) -> Option<&Graph> {
    Some(
        node.runtime_artifact::<PluginPartitionArtifact>()?
            .shape_graph(),
    )
}

/// Check a Host write-range declaration on this compiled partition.
pub fn plugin_supports_host_alias(
    node: &Node,
    input: &str,
    output: &str,
    slot: &str,
    axis: u32,
    rows: u32,
) -> bool {
    node.runtime_artifact::<PluginPartitionArtifact>()
        .is_some_and(|artifact| {
            artifact
                .kernel
                .supports_host_alias(input, output, slot, axis, rows)
        })
}

/// Query the compact verification contract on the actual compiled plan.
pub fn plugin_host_kv_tail_rows(
    node: &Node,
    input: &str,
    output: &str,
    positions: &str,
) -> Option<u32> {
    node.runtime_artifact::<PluginPartitionArtifact>()?
        .kernel
        .host_kv_tail_rows(input, output, positions)
}

/// Query the original-retained-history contract on the actual caller-sized plan.
pub fn plugin_host_retained_kv_tail_rows(
    node: &Node,
    input: &str,
    output: &str,
    positions: &str,
) -> Option<u32> {
    node.runtime_artifact::<PluginPartitionArtifact>()?
        .kernel
        .host_retained_kv_tail_rows(input, output, positions)
}

#[cfg(feature = "staged-kv-tail-test-probe")]
pub fn plugin_uses_kernel_sized_outputs_for_test(node: &Node) -> Option<bool> {
    Some(
        node.runtime_artifact::<PluginPartitionArtifact>()?
            .kernel
            .uses_kernel_sized_outputs_for_test(),
    )
}

#[cfg(feature = "staged-kv-tail-test-probe")]
#[doc(hidden)]
pub fn plugin_staged_caller_sized_kv_tail_rows_for_test(
    node: &Node,
    input: &str,
    output: &str,
    positions: &str,
) -> Option<u32> {
    node.runtime_artifact::<PluginPartitionArtifact>()?
        .kernel
        .staged_caller_sized_kv_tail_rows_for_test(input, output, positions)
}
