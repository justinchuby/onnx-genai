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

#[derive(Clone)]
pub(super) struct Prefix {
    rows: NonZeroUsize,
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
            .field("rows", &self.rows)
            .finish_non_exhaustive()
    }
}

impl Prefix {
    pub fn new(model: &Model, rows: NonZeroUsize, admission: Arc<Admission>) -> Self {
        let mut profile = apple::profile(model.ane_decode);
        profile.tile_rows = model.ane_tile_rows;
        Self {
            rows,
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
            .profile
            .estimate_regions(graph, self.prefix.rows)?;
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
