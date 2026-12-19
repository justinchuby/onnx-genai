//! Propose bounded prefill trials from the optimized full guard graph.
use super::*;

/// Estimate the earliest residual cut for each optimized region from the
/// deepest state input it depends on. Arena order changes with fusion.
pub(super) fn offer_depths(
    graph: &nxrt_ir::Graph,
    layers: &std::collections::HashMap<String, usize>,
    residuals: usize,
    offers: &[RegionEstimate],
) -> anyhow::Result<Option<Vec<NonZeroUsize>>> {
    use std::collections::HashMap;
    if residuals < 2 || offers.is_empty() || !graph.subgraphs().is_empty() {
        return Ok(None);
    }
    let mut values = HashMap::new();
    for &input in graph.inputs() {
        if let Some(layer) = graph
            .value(input)
            .name
            .as_ref()
            .and_then(|name| layers.get(name))
        {
            if *layer >= residuals {
                return Ok(None);
            }
            values.insert(input, NonZeroUsize::new(layer + 1).unwrap());
        }
    }
    if values.len() != layers.len() {
        return Ok(None);
    }
    let mut depths = HashMap::new();
    for id in graph
        .topological_order()
        .context("order the optimized guard graph to estimate prefix costs")?
    {
        let node = graph.node(id);
        if let Some(depth) = node
            .input_values()
            .filter_map(|v| values.get(&v).copied())
            .max()
        {
            depths.insert(id, depth);
            values.extend(node.output_values().map(|v| (v, depth)));
        }
    }
    Ok(offers
        .iter()
        .map(|r| depths.get(&r.node).copied())
        .collect())
}

pub(super) fn suggest_cuts(
    ready: &Ready,
    assigned: &[(u32, NonZeroUsize)],
    probes: NonZeroUsize,
    explicit: &[NonZeroUsize],
) -> Vec<NonZeroUsize> {
    use nxrt_scheduler::fleet::{PrefixSearch, RegionCost};
    if ready.tokens < 2 {
        return vec![];
    }
    let search = PrefixSearch {
        boundaries: ready.residuals,
        resident_bytes: assigned.iter().map(|(_, bytes)| bytes.get() as u64).sum(),
        max_trials: probes,
        explicit,
    };
    if let Some(depths) = &ready.offer_depths {
        search.propose(
            depths
                .iter()
                .zip(&ready.offers)
                .map(|(&boundary, region)| RegionCost {
                    boundary,
                    resident_bytes: region.weight_bytes.get() as u64,
                    savings_ns: (region.prefill_saved_us * 1000.).round() as u64,
                }),
        )
    } else {
        search.uniform(
            ready
                .offers
                .iter()
                .map(|r| r.weight_bytes.get() as u128)
                .sum(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Graph, Node, NodeId};

    fn n(v: usize) -> NonZeroUsize {
        NonZeroUsize::new(v).unwrap()
    }

    #[test]
    fn layer_dependencies_survive_reordered_regions_and_skip_connections() -> anyhow::Result<()> {
        let mut g = Graph::new();
        let [a, b, x, y, z] = ["early", "late", "x", "y", "z"]
            .map(|name| g.create_named_value(name, DataType::Float32, vec![]));
        g.add_input(a);
        g.add_input(b);
        let mut add =
            |a, b, c| g.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![c]));
        let first = add(a, a, x);
        add(b, x, y);
        let last = add(x, y, z);
        let offers = [last, first].map(|node| RegionEstimate {
            node,
            weight_bytes: n(10),
            prefill_saved_us: 1.,
            decode_saved_us: 0.,
        });
        let layers =
            std::collections::HashMap::from([("late".to_string(), 4), ("early".to_string(), 0)]);
        assert_eq!(
            offer_depths(&g, &layers, 6, &offers)?,
            Some(vec![n(5), n(1)])
        );
        assert!(offer_depths(&g, &layers, 4, &offers)?.is_none());
        let partial = std::collections::HashMap::from([("late".to_string(), 4)]);
        assert!(offer_depths(&g, &partial, 6, &offers)?.is_none());
        Ok(())
    }
}
