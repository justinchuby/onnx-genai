use onnx_runtime_ir::{Graph, NodeId, ValueId};
use serde_json::{Value, json};
use std::collections::{BTreeSet, HashMap, HashSet};

struct Unit {
    nodes: Vec<NodeId>,
    resident: bool,
}

/// Contract each proposed resident region into one dependency unit, then
/// schedule the resulting DAG. The source graph itself is never rewritten.
pub(super) fn extract_schedule(
    graph: &Graph,
    resident: Vec<Vec<NodeId>>,
) -> Result<Vec<Value>, String> {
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
            let body = graph
                .isolate_region(&region.nodes, &inputs, &outputs)
                .map_err(|error| format!("extract resident schedule region {index}: {error}"))?;
            Ok(json!({
                "resident": region.resident,
                "nodes": region.nodes.iter().map(|id| id.0).collect::<Vec<_>>(),
                "inputs": body.inputs.iter().map(|id| id.0).collect::<Vec<_>>(),
                "outputs": body.outputs.iter().map(|id| id.0).collect::<Vec<_>>(),
            }))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, static_shape};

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
        assert_eq!(regions[0]["nodes"], json!([nodes[0].0]));
        assert_eq!(regions[0]["outputs"], json!([a.0]));
        assert_eq!(regions[1]["inputs"], json!([a.0]));
        assert_eq!(regions[1]["outputs"], json!([c.0]));
        assert_eq!(regions[2]["inputs"], json!([x.0, c.0]));
        assert_eq!(regions[2]["outputs"], json!([y.0, late.0]));
        assert!(
            regions[2]["nodes"]
                .as_array()
                .unwrap()
                .contains(&json!(independent.0))
        );
        assert_eq!(graph.value(b).producer, Some(nodes[1]));
        let failure = extract_schedule(&graph, vec![vec![nodes[0], nodes[2]]]).unwrap_err();
        assert!(failure.contains("nonconvex"), "{failure}");
    }
}
