//! Per-session handoff from a global resident-weight planner. Selection is
//! frozen before the first specialization so an executor never caches a
//! transient placement while other models are still being admitted.
use super::*;
use nxrt_ir::NodeId;
use std::{num::NonZeroUsize, sync::OnceLock};

#[derive(Clone, Debug)]
pub struct RegionEstimate {
    pub node: NodeId,
    pub weight_bytes: NonZeroUsize,
    pub prefill_saved_us: f64,
    pub decode_saved_us: f64,
}

impl Profile {
    /// Estimate independent, immutable regions from the actual optimized graph.
    /// The request supplies the concrete row count for a single prefill.
    pub fn estimate_regions(self, g: &Graph, rows: NonZeroUsize) -> Result<Vec<RegionEstimate>> {
        self.validate()?;
        let mut regions = Vec::new();
        for (id, node) in g.nodes().iter() {
            if !candidate(g, node) {
                continue;
            }
            let Some(depth) = node
                .attr("K")
                .and_then(Attribute::as_int)
                .and_then(|v| usize::try_from(v).ok())
            else {
                continue;
            };
            let mut shapes = vec![vec![rows.get(), depth]];
            for id in node.inputs()[1..4].iter().flatten() {
                if let Some(weight) = g.initializer(*id) {
                    shapes.push(weight.dims().to_vec())
                }
            }
            let Some(mut region) = Region::parse(node, &shapes) else {
                continue;
            };
            let prefill_saved_us = self.savings_us(&region);
            region.rows = 1;
            let decode_saved_us = self.savings_us(&region);
            if prefill_saved_us > 0. || decode_saved_us > 0. {
                let weight_bytes = NonZeroUsize::new(region.parameters() * 2)
                    .ok_or_else(|| error("empty SwiGLU region in residency plan"))?;
                regions.push(RegionEstimate {
                    node: id,
                    weight_bytes,
                    prefill_saved_us,
                    decode_saved_us,
                });
            }
        }
        regions.sort_by_key(|r| r.node.0);
        Ok(regions)
    }
}

/// Supply a fresh handle to one provider. The caller decides which offers
/// to accept after model optimization, before requesting the first forward.
#[derive(Default)]
pub struct Admission {
    selected: OnceLock<HashMap<NodeId, Slot>>,
}
struct Slot {
    bytes: usize,
    binding: OnceLock<BankKey>,
}
impl Admission {
    pub fn commit<'a>(&self, selected: impl IntoIterator<Item = &'a RegionEstimate>) -> Result<()> {
        let mut slots = HashMap::new();
        for region in selected {
            if slots
                .insert(
                    region.node,
                    Slot {
                        bytes: region.weight_bytes.get(),
                        binding: OnceLock::new(),
                    },
                )
                .is_some()
            {
                return Err(error(format!(
                    "duplicate ANE placement for {:?}; submit each region once",
                    region.node
                )));
            }
        }
        self.selected.set(slots).map_err(|_| {
            error("ANE placement is already committed; open another session to change it")
        })
    }
    /// Check that every scheduled region was bound to its weights. Use after
    /// the representative prefill and decode workload has run successfully.
    pub fn verify_bindings(&self) -> Result<()> {
        let slots = self
            .selected
            .get()
            .ok_or_else(|| error("cannot verify uncommitted ANE placement"))?;
        for (node, slot) in slots {
            if slot.binding.get().is_none() {
                return Err(error(format!(
                    "scheduled ANE node {node:?} was never bound; verify the graph, phase lengths and selection profile"
                )));
            }
        }
        Ok(())
    }
    pub(super) fn permits(&self, node: NodeId, bytes: usize, key: &BankKey) -> Result<bool> {
        let slots = self.selected.get().ok_or_else(|| {
            error("ANE placement is pending; commit the selected regions before forwarding")
        })?;
        let Some(slot) = slots.get(&node) else {
            return Ok(false);
        };
        if slot.bytes != bytes || slot.binding.get_or_init(|| key.clone()) != key {
            return Err(error(format!(
                "ANE placement for {node:?} no longer matches its immutable bank; replan for this graph"
            )));
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_is_one_shot_and_cannot_fund_another_mapping() {
        let handle = Admission::default();
        let offer = RegionEstimate {
            node: NodeId(2),
            weight_bytes: NonZeroUsize::new(32).unwrap(),
            prefill_saved_us: 1.,
            decode_saved_us: 1.,
        };
        let mut key = BankKey {
            banks: [(1, 16); 3],
            formats: [Format::Q4_0; 3],
            dimensions: [2, 3, 4],
        };
        assert!(handle.permits(offer.node, 32, &key).is_err());
        assert!(handle.commit([&offer, &offer]).is_err());
        handle.commit([&offer]).unwrap();
        assert!(handle.verify_bindings().is_err());
        assert!(handle.commit([]).is_err());
        assert!(!handle.permits(NodeId(0), 32, &key).unwrap());
        assert!(handle.permits(offer.node, 64, &key).is_err());
        assert!(handle.permits(offer.node, 32, &key).unwrap());
        handle.verify_bindings().unwrap();
        key.banks[0].0 = 7;
        assert!(handle.permits(offer.node, 32, &key).is_err());
    }
}
