//! Let the fleet optimizer see the actual optimized prefix before deciding
//! which weights to fund. The coordinator admits all models before first use.
use super::{Model, apple};
use anyhow::{Result, ensure};
use nxrt_engine::{
    ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission,
    native_decode::{HostPlacement, HostPlacementRun},
};
use nxrt_ep_ane::prefill::{Admission, Counters, Profile, RegionEstimate};
use nxrt_ep_api::ExecutionProvider;
use std::{
    num::NonZeroUsize,
    sync::{Arc, OnceLock},
};

/// Offers must be resolvable on the graph at the exported prompt length.
/// Other lengths change the value of a bank, never its identity or size.
#[derive(Clone, Debug)]
pub(super) struct Demand {
    pub anchor: NonZeroUsize,
    mix: Vec<(Option<NonZeroUsize>, std::num::NonZeroU32)>,
}

impl Demand {
    pub fn single(anchor: NonZeroUsize) -> Self {
        Self {
            anchor,
            mix: vec![],
        }
    }

    #[cfg(feature = "ane")]
    pub fn weighted(
        base: NonZeroUsize,
        extra: &[NonZeroUsize],
        weights: &[std::num::NonZeroU32],
        approved: &[NonZeroUsize],
    ) -> Result<Self> {
        ensure!(
            base.get() > 1 && weights.len() == extra.len() + 1,
            "weighted admission requires one weight per prompt and a multi-token base. Check guard_prompt_weights"
        );
        let lengths = std::iter::once(base).chain(extra.iter().copied());
        let anchor = approved
            .last()
            .copied()
            .unwrap_or_else(|| lengths.clone().max().unwrap_or(base));
        let mix = lengths
            .zip(weights)
            .map(|(rows, &weight)| {
                // Requests retained on whole Drift contribute zero savings but
                // remain in the denominator of the expected request count.
                let active = approved.is_empty() || approved.binary_search(&rows).is_ok();
                (active.then_some(rows), weight)
            })
            .collect();
        Ok(Self { anchor, mix })
    }

    pub fn estimates(
        &self,
        mut estimate: impl FnMut(NonZeroUsize) -> Result<Vec<RegionEstimate>>,
    ) -> Result<Vec<RegionEstimate>> {
        let mut offers = estimate(self.anchor)?;
        if self.mix.is_empty() || offers.is_empty() {
            return Ok(offers);
        }
        let mut totals = vec![0.; offers.len()];
        let mut mass = 0.;
        for &(rows, weight) in &self.mix {
            let w = f64::from(weight.get());
            mass += w;
            let Some(rows) = rows else { continue };
            if rows == self.anchor {
                for (sum, offer) in totals.iter_mut().zip(&offers) {
                    *sum += w * offer.prefill_saved_us;
                }
            } else {
                // A shape can leave a projection on the host. Match the EP's
                // sorted offers by node, never by their position in the list.
                for offer in estimate(rows)? {
                    if let Ok(index) = offers.binary_search_by_key(&offer.node.0, |r| r.node.0) {
                        ensure!(
                            offers[index].weight_bytes == offer.weight_bytes,
                            "region {:?} changed weight size at {rows} rows. Rebuild offers from a single optimized graph",
                            offer.node
                        );
                        totals[index] += w * offer.prefill_saved_us;
                    }
                }
            }
        }
        for (offer, sum) in offers.iter_mut().zip(totals) {
            offer.prefill_saved_us = sum / mass;
        }
        Ok(offers)
    }
}

#[derive(Clone)]
pub(super) struct Prefix {
    demand: Demand,
    profile: Profile,
    direct: bool,
    blockwise: bool,
    admission: Arc<Admission>,
    pub pool: Option<Arc<nxrt_ep_ane::prefill::ProgramPool>>,
    pub ready: Arc<OnceLock<Prepared>>,
}

#[cfg(feature = "ane")]
type Order = std::collections::HashMap<nxrt_ir::NodeId, usize>;

#[cfg(feature = "ane")]
pub(super) fn order_banks(chosen: &mut [&RegionEstimate], order: &Order) {
    chosen.sort_by_key(|r| order[&r.node]);
}

#[cfg(all(test, feature = "ane"))]
#[test]
fn optimized_prefix_can_append_its_first_bank_last() {
    let offer = |id| RegionEstimate {
        node: nxrt_ir::NodeId(id),
        weight_bytes: NonZeroUsize::MIN,
        prefill_saved_us: 1.,
        decode_saved_us: 0.,
    };
    let (first, next) = (offer(7), offer(2));
    let mut selected = [&next, &first];
    order_banks(
        &mut selected,
        &Order::from([(first.node, 0), (next.node, 1)]),
    );
    assert_eq!(selected[0].node, first.node);
}

pub(super) struct Prepared {
    pub counters: Arc<Counters>,
    #[cfg(feature = "ane")]
    pub order: Order,
    pub offers: Vec<RegionEstimate>,
    scope: ProcessorAllocationScope,
    funding: OnceLock<ProcessorExternalAdmission>,
}

impl Prepared {
    pub fn reserve(&self, bytes: u64) -> Result<()> {
        let grant = self
            .scope
            .reserve_external(bytes, ProcessorAllocationRole::DerivedWeights)?;
        ensure!(
            self.funding.set(grant).is_ok(),
            "prefix funded twice. Reopen the trial for a new placement"
        );
        Ok(())
    }
}

impl std::fmt::Debug for Prefix {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prefix")
            .field("demand", &self.demand)
            .finish_non_exhaustive()
    }
}

impl Prefix {
    pub fn new(model: &Model, demand: Demand, admission: Arc<Admission>) -> Self {
        let profile = model.profile(model.ane_decode);
        Self {
            demand,
            profile,
            direct: model.ane_direct_input,
            blockwise: model.ane_blockwise,
            admission,
            pool: None,
            ready: Arc::default(),
        }
    }
}

struct Run {
    counters: Arc<Counters>,
    // Keep the grant alive through destruction of the prefix session.
    prefix: Prefix,
}

impl HostPlacement for Prefix {
    fn attach(
        &self,
        cpu: Arc<dyn ExecutionProvider>,
    ) -> Result<(Arc<dyn ExecutionProvider>, Box<dyn HostPlacementRun>)> {
        let mut ep = apple::provider(cpu, self.profile, None)?
            .with_direct_normalization(self.direct)
            .with_admission(self.admission.clone());
        if let Some(pool) = &self.pool {
            ep = ep.with_program_pool(pool.clone());
        }
        if self.blockwise {
            ep = ep.with_blockwise_weights();
        }
        let run = Run {
            counters: ep.counters(),
            prefix: self.clone(),
        };
        Ok((Arc::new(ep), Box::new(run)))
    }
}

impl HostPlacementRun for Run {
    fn commit(&self, graph: &nxrt_ir::Graph, scope: &ProcessorAllocationScope) -> Result<()> {
        let offers = self
            .prefix
            .demand
            .estimates(|rows| Ok(self.prefix.profile.estimate_regions(graph, rows)?))?;
        // Optimizers can append an early layer at the end of the node
        // arena. Match prefix banks in dependency order after admission.
        #[cfg(feature = "ane")]
        let order = graph
            .topological_order()?
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id, i))
            .collect();
        ensure!(
            self.prefix
                .ready
                .set(Prepared {
                    #[cfg(feature = "ane")]
                    order,
                    offers,
                    counters: self.counters.clone(),
                    scope: scope.clone(),
                    funding: OnceLock::new()
                })
                .is_ok(),
            "fleet prefix already prepared. Use one owner per model for --serve-plan"
        );
        Ok(())
    }
    fn has_prefill_work(&self, _: &nxrt_ir::Graph, _: NonZeroUsize) -> Result<bool> {
        anyhow::bail!(
            "fixed prefix cannot be used as an adaptive prefill worker. Choose a separate split candidate"
        )
    }
    fn worker_policy(&self) -> Arc<dyn HostPlacement> {
        Arc::new(self.prefix.clone())
    }
}
