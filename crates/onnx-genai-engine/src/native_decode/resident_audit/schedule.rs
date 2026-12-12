use onnx_runtime_ir::{Graph, NodeId, ValueId};
use onnx_runtime_loader::WeightStore;
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};

struct Unit {
    nodes: Vec<NodeId>,
    resident: bool,
}

#[derive(Debug)]
pub(super) struct Region {
    pub(super) resident: bool,
    pub(super) nodes: Vec<NodeId>,
    pub(super) inputs: Vec<ValueId>,
    pub(super) outputs: Vec<ValueId>,
}

impl Region {
    pub(super) fn runtime_inputs(&self, graph: &Graph) -> Vec<ValueId> {
        self.inputs
            .iter()
            .copied()
            .filter(|&value| !graph.is_constant_initializer(value))
            .collect()
    }

    pub(super) fn report(&self) -> Value {
        json!({
            "resident": self.resident,
            "nodes": self.nodes.iter().map(|id| id.0).collect::<Vec<_>>(),
            "inputs": self.inputs.iter().map(|id| id.0).collect::<Vec<_>>(),
            "outputs": self.outputs.iter().map(|id| id.0).collect::<Vec<_>>(),
        })
    }
}

/// Recover immutable sources behind exact fused input ValueIds. The caller has
/// already checked that `body.inputs` match the original compiled node slots.
pub(super) fn with_partition_constants(
    body: &Graph,
    outer: &Graph,
    store: &WeightStore,
) -> anyhow::Result<Graph> {
    use anyhow::{Context, ensure};

    let mut compile_body = body.clone();
    let mut inputs = Vec::new();
    for &id in &body.inputs {
        if !outer.is_constant_initializer(id) {
            inputs.push(id);
            continue;
        }
        let value = body.value(id);
        let original = outer.value(id);
        ensure!(
            original.producer.is_none()
                && value.producer.is_none()
                && value.name == original.name
                && value.tensor_dtype() == original.tensor_dtype()
                && value.tensor_shape() == original.tensor_shape(),
            "compiled partition input {id:?} ({:?}) disagrees with the immutable outer SSA value; preserve its original tensor facts",
            value.name,
        );
        let weight = outer.initializers.get(&id).with_context(|| {
                format!("compiled partition input {id:?} is a sparse outer initializer; use a compiler that preserves its sparse backing")
            })?;
        store
                .validate_shared_backing(weight, store, body.initializers.get(&id).unwrap_or(weight))
                .with_context(|| format!("retain immutable outer initializer {id:?} ({:?}) for ordinary-stage compilation", value.name))?;
        compile_body.set_initializer(id, weight.clone());
    }
    compile_body.set_inputs(inputs);
    Ok(compile_body)
}

/// Contract each proposed resident region into one dependency unit, then
/// schedule the resulting DAG. The source graph itself is never rewritten.
pub(super) fn extract_schedule(
    graph: &Graph,
    resident: Vec<Vec<NodeId>>,
) -> Result<Vec<Region>, String> {
    let order = graph
        .topological_order()
        .map_err(|error| error.to_string())?;
    let captures = graph.captured_inputs_by_node();
    let reads = |node| {
        graph
            .node(node)
            .input_values()
            .chain(captures.get(&node).into_iter().flatten().copied())
    };
    let mut unit_of = HashMap::new();
    let mut units = Vec::new();
    for nodes in resident {
        if nodes.is_empty() {
            return Err("resident schedule contains an empty region".into());
        }
        for &node in &nodes {
            if graph.try_node(node).is_none() || unit_of.insert(node, units.len()).is_some() {
                return Err(format!(
                    "resident regions overlap or include a missing {node:?}"
                ));
            }
        }
        units.push(Unit {
            nodes,
            resident: true,
        });
    }
    for node in order {
        if let std::collections::hash_map::Entry::Vacant(entry) = unit_of.entry(node) {
            entry.insert(units.len());
            units.push(Unit {
                nodes: vec![node],
                resident: false,
            });
        }
    }

    let mut predecessors = vec![HashSet::new(); units.len()];
    let mut successors = vec![Vec::new(); units.len()];
    for (unit, group) in units.iter().enumerate() {
        for producer in group
            .nodes
            .iter()
            .copied()
            .flat_map(reads)
            .filter_map(|value| graph.value(value).producer.map(|node| unit_of[&node]))
        {
            if producer != unit && predecessors[unit].insert(producer) {
                successors[producer].push(unit);
            }
        }
    }

    let mut ready = BTreeSet::new();
    for (unit, dependencies) in predecessors.iter().enumerate() {
        if dependencies.is_empty() {
            ready.insert((units[unit].resident, unit));
        }
    }
    let mut scheduled = Vec::with_capacity(units.len());
    while let Some((resident, unit)) = ready.pop_first() {
        scheduled.push((resident, unit));
        for &next in &successors[unit] {
            predecessors[next].remove(&unit);
            if predecessors[next].is_empty() {
                ready.insert((units[next].resident, next));
            }
        }
    }
    if scheduled.len() != units.len() {
        return Err("a proposed resident region contracts a path through an outside node; split or reject the nonconvex cut".into());
    }

    // Don't hoist an ordinary node across a resident barrier unless a
    // dependency needs it there: this keeps unrelated intermediates local.
    let barriers: Vec<_> = scheduled
        .iter()
        .filter_map(|&(resident, unit)| resident.then_some(unit))
        .collect();
    let mut first_use = vec![barriers.len(); units.len()];
    for (stage, &unit) in barriers.iter().enumerate() {
        first_use[unit] = stage;
    }
    for &(_, unit) in scheduled.iter().rev() {
        for &next in &successors[unit] {
            first_use[unit] = first_use[unit].min(first_use[next]);
        }
    }
    let mut ordinary = vec![Vec::new(); barriers.len() + 1];
    for (resident, unit) in scheduled {
        if !resident {
            ordinary[first_use[unit]].extend(&units[unit].nodes);
        }
    }
    let mut regions = Vec::new();
    for (stage, nodes) in ordinary.into_iter().enumerate() {
        if !nodes.is_empty() {
            regions.push(Unit {
                nodes,
                resident: false,
            });
        }
        if let Some(&barrier) = barriers.get(stage) {
            regions.push(Unit {
                nodes: units[barrier].nodes.clone(),
                resident: true,
            });
        }
    }

    let region_of: HashMap<_, _> = regions
        .iter()
        .enumerate()
        .flat_map(|(region, unit)| unit.nodes.iter().map(move |&node| (node, region)))
        .collect();
    let mut returned: Vec<BTreeSet<ValueId>> = vec![BTreeSet::new(); regions.len()];
    let mut boundaries = returned.clone();
    for (region, unit) in regions.iter().enumerate() {
        for value in unit.nodes.iter().copied().flat_map(reads) {
            let Some(producer) = graph.value(value).producer else {
                boundaries[region].insert(value);
                continue;
            };
            let source = region_of[&producer];
            if source != region {
                if source > region {
                    return Err(format!(
                        "region {region} needs future output {value:?} from region {source}"
                    ));
                }
                boundaries[region].insert(value);
                returned[source].insert(value);
            }
        }
    }
    for &value in &graph.outputs {
        if let Some(producer) = graph.value(value).producer {
            returned[region_of[&producer]].insert(value);
        }
    }
    regions
        .into_iter()
        .zip(boundaries)
        .zip(returned)
        .enumerate()
        .map(|(index, ((region, inputs), outputs))| {
            let inputs: Vec<_> = inputs.into_iter().collect();
            let outputs: Vec<_> = outputs.into_iter().collect();
            graph
                .isolate_region(&region.nodes, &inputs, &outputs)
                .map_err(|error| format!("extract resident schedule region {index}: {error}"))?;
            Ok(Region {
                resident: region.resident,
                nodes: region.nodes,
                inputs,
                outputs,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::{GraphKernelScope, TensorBodyOutputStorage, TensorBodyRequest};
    use onnx_runtime_ir::{DataType, Node, TensorData, WeightRef, static_shape};

    #[test]
    fn region_schedule_carries_live_boundaries_and_refuses_a_nonconvex_cut() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 25);
        let ports = ["x", "a", "b", "c", "y", "late"]
            .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        let [x, a, b, c, y, late] = ports;
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y, late]);
        let independent = graph.insert_node(Node::new(NodeId(0), "Neg", vec![Some(x)], vec![late]));
        let nodes: Vec<_> = ports[..5]
            .windows(2)
            .map(|args| {
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Neg",
                    vec![Some(args[0])],
                    vec![args[1]],
                ))
            })
            .collect();
        let regions = extract_schedule(&graph, vec![vec![nodes[1], nodes[2]]]).unwrap();
        assert_eq!(regions.len(), 3);
        assert_eq!(regions[0].nodes, [nodes[0]]);
        assert_eq!(regions[0].outputs, [a]);
        assert_eq!(regions[1].inputs, [a]);
        assert_eq!(regions[1].outputs, [c]);
        assert_eq!(regions[2].inputs, [x, c]);
        assert_eq!(regions[2].outputs, [y, late]);
        assert!(regions[2].nodes.contains(&independent));
        assert_eq!(graph.value(b).producer, Some(nodes[1]));
        let failure = extract_schedule(&graph, vec![vec![nodes[0], nodes[2]]]).unwrap_err();
        assert!(failure.contains("nonconvex"), "{failure}");
    }

    #[test]
    fn ordinary_stage_compiler_boundary_retains_initializer_provenance() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 25);
        let [x, inline, mapped, overridable, before, resident, sum, y] = [
            "x", "inline", "mapped", "default", "before", "resident", "sum", "y",
        ]
        .map(|name| graph.create_named_value(name, DataType::Float32, static_shape([1])));
        graph.set_inputs(vec![x, overridable]);
        graph.set_outputs(vec![y]);
        let inline_weight = WeightRef::Inline(
            TensorData::from_raw(DataType::Float32, vec![1], 1f32.to_le_bytes().to_vec()).into(),
        );
        graph.set_initializer(inline, inline_weight.clone());
        graph.set_initializer(overridable, inline_weight.clone());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.bin");
        std::fs::write(&path, [0u32.to_le_bytes(), 2f32.to_le_bytes()].concat()).unwrap();
        let mut store = onnx_runtime_loader::WeightStore::new();
        store.map_external(&path).unwrap();
        let mapped_weight = WeightRef::External {
            path,
            offset: 4,
            length: 4,
            dtype: DataType::Float32,
            dims: vec![1],
        };
        graph.set_initializer(mapped, mapped_weight.clone());
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(x), Some(inline)],
            vec![before],
        ));
        let barrier = graph.insert_node(Node::new(
            NodeId(0),
            "Neg",
            vec![Some(before)],
            vec![resident],
        ));
        for (lhs, rhs, output) in [(resident, mapped, sum), (sum, overridable, y)] {
            graph.insert_node(Node::new(
                NodeId(0),
                "Add",
                vec![Some(lhs), Some(rhs)],
                vec![output],
            ));
        }

        let outer = graph.clone();
        graph.set_inputs(vec![x, inline, mapped, overridable]);
        graph.initializers.remove(&mapped);
        let regions = extract_schedule(&graph, vec![vec![barrier]]).unwrap();
        let compile_body = with_partition_constants(&graph, &outer, &store).unwrap();
        let [first, barrier_stage, last] = regions.as_slice() else {
            panic!("expected two ordinary stages separated by one resident stage")
        };
        assert!(barrier_stage.resident);
        assert_eq!(barrier_stage.inputs, [before]);
        assert_eq!(barrier_stage.outputs, [resident]);
        let isolate = |region: &Region| {
            assert!(!region.resident);
            TensorBodyRequest {
                graph: &compile_body,
                nodes: &region.nodes,
                inputs: &region.runtime_inputs(&compile_body),
                outputs: &region.outputs,
                output_storage: TensorBodyOutputStorage::CallerProvided,
                initializer_resolver: None,
                execution_resources: None,
                scope: GraphKernelScope::Unscoped,
            }
            .isolate()
            .unwrap()
        };
        assert_eq!(first.inputs, [x, inline]);
        let first = isolate(first);
        assert_eq!(first.inputs, [x]);
        assert_eq!(first.outputs, [before]);
        assert!(first.is_constant_initializer(inline));
        store
            .validate_shared_backing(&inline_weight, &store, &first.initializers[&inline])
            .unwrap();

        assert_eq!(last.inputs, [mapped, overridable, resident]);
        let last = isolate(last);
        assert_eq!(last.inputs, [overridable, resident]);
        assert_eq!(last.outputs, [y]);
        assert!(last.is_constant_initializer(mapped));
        assert!(!last.initializers.contains_key(&overridable));
        assert!(last.value(resident).producer.is_none());
        store
            .validate_shared_backing(&mapped_weight, &store, &last.initializers[&mapped])
            .unwrap();

        graph.set_initializer(
            inline,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![1], 1f32.to_le_bytes().to_vec())
                    .into(),
            ),
        );
        let error = with_partition_constants(&graph, &outer, &store).unwrap_err();
        assert!(format!("{error:#}").contains("does not share the original immutable byte owner"));
    }
}
