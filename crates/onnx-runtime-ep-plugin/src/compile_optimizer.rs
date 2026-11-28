//! EP-owned rewrites inside the partition ORT has already committed.
//!
//! A rewrite is admitted only when the plugin can execute the entire result
//! using the original boundary. Rejection leaves the already claimed graph
//! intact; it never changes placement or requests a fallback provider.

use std::{borrow::Cow, collections::HashSet};

use onnx_runtime_ep_api::{ExecutionProvider, ExecutorKernelScope};
use onnx_runtime_ir::{Graph, GraphView, GraphViewCache};
use onnx_runtime_optimizer::{DeadNodeElimination, OptimizationPass, PassContext};
use onnx_runtime_tracer::Args;

use crate::compute::ShapeInference;
use crate::ep::{self, KernelRegistryEntry, OperatorExclusions};

pub(crate) fn optimize<'a>(
    original: &'a Graph,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<Cow<'a, Graph>, String> {
    let mut graph = Cow::Borrowed(original);
    let context = PassContext::new();
    for pass in provider.custom_passes() {
        // IR clones share immutable payload owners, including expert banks.
        let mut candidate = graph.as_ref().clone();
        onnx_runtime_optimizer::run_passes(&mut candidate, std::slice::from_ref(&pass), &context)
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
        if let Some(trace) =
            onnx_runtime_tracer::global_context().filter(|trace| trace.is_enabled())
        {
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
        if admission.is_ok() {
            graph = Cow::Owned(candidate);
        }
    }
    Ok(graph)
}

fn admit(
    original: &Graph,
    candidate: &Graph,
    provider: &dyn ExecutionProvider,
    entries: &[KernelRegistryEntry],
    exclusions: OperatorExclusions,
) -> Result<(), String> {
    if original.inputs != candidate.inputs || original.outputs != candidate.outputs {
        return Err("rewrite changes the committed ORT input/output boundary".into());
    }
    for &value in original.inputs.iter().chain(&original.outputs) {
        let before = original.value(value);
        let after = candidate.value(value);
        if before.dtype != after.dtype
            || before.shape != after.shape
            || before.declared_type != after.declared_type
        {
            return Err(format!(
                "rewrite changes ORT boundary value {value:?}'s declared type or shape"
            ));
        }
    }
    if original.initializers != candidate.initializers {
        return Err("rewrite creates or changes initializer storage that ORT has not bound to this partition".into());
    }
    if candidate.num_nodes() == 0 {
        return Err("rewrite requires forwarding boundary values without a compiled kernel".into());
    }
    let cache = GraphViewCache::build(candidate)
        .map_err(|error| format!("rewrite graph cache: {error}"))?;
    let view = GraphView::new(candidate, &cache);
    ep::build_subgraph_routing(&view, candidate)
        .ok_or("rewrite has an operand outside the original boundary and prior node outputs")?;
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
                || node.output_values().any(|value| {
                    candidate.value(value).dtype == onnx_runtime_ir::DataType::Undefined
                })
            {
                return false;
            }
            if graph_kernel {
                return provider.executor_kernel_scope(node) != ExecutorKernelScope::Required;
            }
            let shapes = node
                .inputs
                .iter()
                .map(|input| {
                    input
                        .map(|value| {
                            candidate
                                .value(value)
                                .shape
                                .iter()
                                .map(|dimension| dimension.as_static())
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>();
            let strategy = ShapeInference::for_node(node, &shapes, node.outputs.len());
            !matches!(strategy, ShapeInference::Declined { .. })
                && (provider.device_type() == onnx_runtime_ir::DeviceType::Cpu
                    || !ep::shape_inference_reads_runtime_values(&strategy, node))
        },
    )
    .map_err(|error| format!("rewrite capability query: {error}"))?;
    let covered: HashSet<_> = claims
        .into_iter()
        .flat_map(|claim| claim.node_ids)
        .collect();
    for (id, node) in candidate.nodes.iter() {
        if !covered.contains(&id) {
            return Err(format!(
                "rewrite node #{} ('{}::{}') is not executable by this ORT plugin",
                id.0, node.domain, node.op_type
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, NodeId, TensorData, WeightRef, static_shape};

    fn silu_graph(expose_sigmoid: bool) -> Graph {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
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
    fn provider_passes_fuse_inside_the_committed_boundary() {
        let graph = silu_graph(false);
        let provider = onnx_runtime_ep_cpu::CpuExecutionProvider::for_ort_plugin();
        let optimized = optimize(&graph, &provider, &[], &[]).unwrap();
        assert_eq!(graph.num_nodes(), 2, "the original partition is immutable");
        assert_eq!(optimized.num_nodes(), 1);
        assert_eq!(optimized.nodes.iter().next().unwrap().1.op_type, "Swish");
        assert_eq!(optimized.inputs, graph.inputs);
        assert_eq!(optimized.outputs, graph.outputs);
        let cache = GraphViewCache::build(&optimized).unwrap();
        let routing =
            ep::build_subgraph_routing(&GraphView::new(&optimized, &cache), &optimized).unwrap();
        assert_eq!(routing.single_kernel_input_slots(), Some(vec![Some(1)]));
    }

    #[test]
    fn externally_visible_intermediates_remain_available() {
        let graph = silu_graph(true);
        let provider = onnx_runtime_ep_cpu::CpuExecutionProvider::for_ort_plugin();
        let optimized = optimize(&graph, &provider, &[], &[]).unwrap();
        assert_eq!(optimized.num_nodes(), 2);
        assert_eq!(optimized.outputs, graph.outputs);
    }

    #[test]
    fn admission_rejects_boundary_storage_and_kernel_changes_with_reasons() {
        let graph = silu_graph(false);
        let provider = onnx_runtime_ep_cpu::CpuExecutionProvider::for_ort_plugin();
        let mut candidate = graph.clone();
        candidate.inputs.reverse();
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("boundary")
        );
        let mut candidate = graph.clone();
        let weight = candidate.create_value(DataType::Float32, static_shape([1]));
        candidate.set_initializer(
            weight,
            WeightRef::Inline(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                1f32.to_le_bytes().to_vec(),
            )),
        );
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("initializer storage")
        );
        let mut candidate = graph.clone();
        let node = candidate.nodes.keys().next().unwrap();
        candidate.node_mut(node).op_type = "NotRegistered".into();
        assert!(
            admit(&graph, &candidate, &provider, &[], &[])
                .unwrap_err()
                .contains("NotRegistered")
        );
    }
}
