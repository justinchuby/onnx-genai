//! Propose bounded prefill trials from the optimized full prefill graph.
use super::*;

/// Each guard variant owns its own sequence. Never reuse observations
/// across different widths, waits, encodings or peer placements.
#[derive(Default)]
pub(super) struct Refinements(Vec<(Placement, nxrt_scheduler::fleet::PrefixRefinement)>);

impl Refinements {
    pub fn observe(&mut self, measured: &Placement, feasible: bool) -> Option<Placement> {
        let i = measured.decode_guard?;
        let index = self.0.iter().position(|(p, _)| p == measured)?;
        let (mut next, mut trials) = self.0.swap_remove(index);
        let cut = trials.advance(feasible)?;
        let (_, depth) = next.cuts.iter_mut().find(|(owner, _)| *owner == i)?;
        *depth = cut;
        println!(
            "{}",
            json!({"guard_cut_model":i,"measured_cut":measured.cut(i),
            "feasible":feasible,"suggested_cuts":[cut]})
        );
        self.0.push((next.clone(), trials));
        Some(next)
    }
}

pub(super) fn proposals(
    config: &Config,
    placement: &Placement,
    ready: &[Ready],
    assigned: &Assigned,
    refinements: Option<&mut Refinements>,
) -> anyhow::Result<Vec<Placement>> {
    use nxrt_scheduler::fleet::{PrefixCoverage, PrefixSearch, RegionCost};
    let Some(search) = &config.drift_search else {
        return Ok(vec![]);
    };
    if !placement.cuts.is_empty() || placement.recovery.is_some() {
        return Ok(vec![]);
    }
    let (i, probes) = if let Some(i) = placement.decode_guard {
        (i, search.guard_cut_probes)
    } else if let [i] = placement.decode_only.as_slice() {
        (*i, config.models[*i].split_cut_probes)
    } else {
        return Ok(vec![]);
    };
    let Some(probes) = probes else {
        return Ok(vec![]);
    };
    let full = &ready[i];
    let model = &config.models[i];
    let coverage = if placement.decode_guard.is_some() {
        PrefixCoverage::Partial
    } else {
        PrefixCoverage::Complete
    };
    let search = PrefixSearch {
        boundaries: full.residuals,
        budget: ResidencyBudget {
            bytes: assigned[i]
                .iter()
                .map(|(_, bytes)| bytes.get() as u64)
                .sum(),
            max_regions: config.ane_max_regions,
        },
        coverage,
        max_trials: probes,
        explicit: &model.prefill_cuts,
    };
    let cuts = if full.tokens < 2 {
        vec![]
    } else {
        let offers = full.offers.iter().map(|r| model.offer(config, r));
        if let Some(depths) = &full.offer_depths {
            let regions = depths
                .iter()
                .zip(offers)
                .map(|(&boundary, offer)| {
                    Ok(RegionCost {
                        boundary,
                        offer: offer?,
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            if let Some(active) =
                refinements.filter(|_| placement.decode_guard.is_some() && probes.get() > 1)
            {
                let trials = search.refine(regions);
                if let Some(cut) = trials.current() {
                    active.0.push((placement.with_cut(i, cut, true), trials));
                    vec![cut]
                } else {
                    vec![]
                }
            } else {
                search.propose(regions)
            }
        } else {
            search.uniform(offers.collect::<anyhow::Result<Vec<_>>>()?)
        }
    };
    let key = if placement.decode_guard.is_some() {
        "guard_cut_model"
    } else {
        "split_cut_model"
    };
    println!(
        "{}",
        json!({(key):i,"residuals":full.residuals,"offer_depths":full.offer_depths,"suggested_cuts":cuts})
    );
    Ok(cuts
        .into_iter()
        .map(|cut| placement.with_cut(i, cut, true))
        .collect())
}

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
    let order = graph
        .topological_order()
        .context("order the optimized prefill graph to estimate prefix costs")?;
    for &id in &order {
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
    // Input projections can feed the first state update without
    // reading state themselves. Walk back from that first layer only.
    // Unrelated stateless branches remain unknown.
    if offers.iter().any(|r| !depths.contains_key(&r.node)) {
        let mut needed = std::collections::HashSet::new();
        for &id in order.iter().rev() {
            let node = graph.node(id);
            if depths.get(&id) == Some(&NonZeroUsize::MIN)
                || node.output_values().any(|v| needed.contains(&v))
            {
                depths.entry(id).or_insert(NonZeroUsize::MIN);
                needed.extend(node.input_values());
            }
        }
    }
    Ok(offers
        .iter()
        .map(|r| depths.get(&r.node).copied())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{DataType, Graph, Node, NodeId};

    fn n(v: usize) -> NonZeroUsize {
        NonZeroUsize::new(v).unwrap()
    }

    #[test]
    fn first_layer_includes_only_stateless_ancestors_of_its_update() -> anyhow::Result<()> {
        let mut g = Graph::new();
        let [x, state, a, b, y, other] = ["x", "state", "a", "b", "y", "other"]
            .map(|name| g.create_named_value(name, DataType::Float32, vec![]));
        g.add_input(x);
        g.add_input(state);
        let mut add =
            |a, b, c| g.insert_node(Node::new(NodeId(0), "Add", vec![Some(a), Some(b)], vec![c]));
        let first = add(x, x, a);
        add(a, x, b);
        let update = add(state, b, y);
        let unrelated = add(x, x, other);
        let offers = [first, update, unrelated].map(|node| RegionEstimate {
            node,
            weight_bytes: n(10),
            prefill_saved_us: 1.,
            decode_saved_us: 0.,
        });
        let layers = std::collections::HashMap::from([("state".to_string(), 0)]);
        assert_eq!(
            offer_depths(&g, &layers, 3, &offers[..2])?,
            Some(vec![n(1), n(1)])
        );
        assert!(offer_depths(&g, &layers, 3, &offers)?.is_none());
        Ok(())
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
