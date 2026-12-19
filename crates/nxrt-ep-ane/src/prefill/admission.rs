//! Per-session handoff from a global resident-weight planner. Selection is
//! frozen before the first specialization so an executor never caches a
//! transient placement while other models are still being admitted.
use super::tiles::best_width;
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
    /// Validate the search limit before loading any weights.
    pub fn validate_prefill_tile_limit(max_rows: NonZeroUsize) -> Result<()> {
        if max_rows.get() > i32::MAX as usize || !max_rows.get().is_multiple_of(TILE_GROUP) {
            return Err(error(format!(
                "invalid tile cap {max_rows}. Use a signed 32-bit multiple of {TILE_GROUP}"
            )));
        }
        Ok(())
    }
}

impl Profile {
    /// Widths at which at least one prefill can improve its launch count
    /// or padding. A shared residency planner can score each width across
    /// all owners before deciding which alternatives warrant device trials.
    pub fn workload_tile_candidates(
        self,
        lengths: &[NonZeroUsize],
        max_rows: NonZeroUsize,
    ) -> Result<Vec<NonZeroUsize>> {
        self.validate()?;
        Self::validate_prefill_tile_limit(max_rows)?;
        let Some(&anchor) = lengths.iter().max() else {
            return Ok(vec![]);
        };
        if self.min_rows.get() == 1
            || lengths
                .iter()
                .any(|n| n.get() < 2 || n.get() > i32::MAX as usize)
        {
            return Err(error(
                "tile search requires a prefill-only profile and multi-token prompts within the signed 32-bit row limit",
            ));
        }
        let mut caps = std::collections::BTreeSet::new();
        let limit = max_rows
            .get()
            .min(anchor.get().next_multiple_of(TILE_GROUP));
        for rows in lengths {
            tiles::workload_caps(rows.get(), limit, &mut caps);
        }
        Ok(caps
            .into_iter()
            .filter_map(NonZeroUsize::new)
            .filter(|&width| width != self.tile_rows)
            .collect())
    }

    /// Propose one additional prefill bank for a distribution of prompt lengths.
    /// Keep the baseline estimated savings for each prompt before maximizing
    /// total savings. Repeated lengths carry their observed frequency.
    /// Only projections funded at the longest prompt can contribute.
    /// Recompile and measure the proposed width before deploying it, since
    /// changing the cap can change the optimized graph.
    pub fn workload_prefill_tile(
        self,
        graph: &Graph,
        lengths: &[NonZeroUsize],
        max_rows: NonZeroUsize,
    ) -> Result<Option<NonZeroUsize>> {
        let caps = self.workload_tile_candidates(lengths, max_rows)?;
        let Some(&anchor) = lengths.iter().max() else {
            return Ok(None);
        };
        let mut regions: Vec<_> = graph
            .nodes()
            .iter()
            .filter_map(|(_, n)| {
                if !self.candidate(graph, n) {
                    return None;
                }
                Some((n, Region::from_graph(graph, n, anchor.get())?))
            })
            .collect();
        if regions.is_empty() {
            return Ok(None);
        }
        let mut score = |tile_rows, saved: &mut [f64]| {
            let profile = Self { tile_rows, ..self };
            saved.fill(0.);
            for (node, region) in &mut regions {
                region.rows = anchor.get();
                if !profile.select(node, region) {
                    continue;
                }
                for (rows, value) in lengths.iter().zip(saved.iter_mut()) {
                    region.rows = rows.get();
                    *value += profile.savings_us(node, region);
                }
            }
        };
        let mut baseline = vec![0.; lengths.len()];
        score(self.tile_rows, &mut baseline);
        let mut trial = vec![0.; lengths.len()];
        let mut best = baseline.iter().sum::<f64>();
        let mut choice = None;
        for width in caps {
            score(width, &mut trial);
            let saved = trial.iter().sum::<f64>();
            if saved > best && trial.iter().zip(&baseline).all(|(a, b)| a >= b) {
                best = saved;
                choice = Some(width);
            }
        }
        Ok(choice)
    }

    /// Pick a single width before compiling the graph when there is no
    /// budget for another trial. Only replace the baseline if launches and
    /// executed rows are both no worse and at least one strictly improves.
    /// Actual admission and measured latency still depend on the graph.
    pub fn preferred_prefill_tile(
        self,
        rows: NonZeroUsize,
        max_rows: NonZeroUsize,
    ) -> Result<NonZeroUsize> {
        let candidates = self.prefill_tile_candidates(rows, max_rows, NonZeroUsize::MIN)?;
        let rows = rows.get();
        let baseline = self.tile_rows.get();
        let launches = rows.div_ceil(baseline);
        let executed = executed_rows(rows, baseline, false);
        // The frontier has one minimum-padding width per launch count.
        // Visit the fewest launches first.
        Ok(candidates
            .into_iter()
            .rev()
            .find(|tile| {
                rows.div_ceil(tile.get()) <= launches
                    && executed_rows(rows, tile.get(), false) <= executed
            })
            .unwrap_or(self.tile_rows))
    }

    /// Use the exact prompt length for a single launch and aligned widths
    /// for multiple launches. The caller re-estimates graph offers before
    /// choosing which placements to measure under its residency budget.
    /// Keep distinct launch counts until at least `probes` alternatives
    /// dominate every remaining schedule in both dispatches and padding.
    pub fn prefill_tile_candidates(
        self,
        rows: NonZeroUsize,
        max_rows: NonZeroUsize,
        probes: NonZeroUsize,
    ) -> Result<Vec<NonZeroUsize>> {
        self.validate()?;
        Self::validate_prefill_tile_limit(max_rows)?;
        let rows = rows.get();
        if rows > i32::MAX as usize {
            return Err(error(format!(
                "invalid prefill rows {rows}. Use a signed 32-bit prompt length"
            )));
        }
        let mut widths = Vec::new();
        if self.min_rows.get() == 1 || rows < self.min_rows.get() {
            return Ok(widths);
        }
        let baseline = self.tile_rows.get();
        let launches = rows.div_ceil(baseline);
        let padded = executed_rows(rows, baseline, false);
        let groups = rows.div_ceil(TILE_GROUP);
        let mut last = (max_rows.get() / TILE_GROUP).min(groups);
        // Visit distinct launch counts in increasing order. Track the
        // smallest padding totals seen so far, with the worst at the root.
        // Never allocate from the user limit alone.
        let mut best = std::collections::BinaryHeap::new();
        let floor = groups * TILE_GROUP;
        while last > 0 {
            let full_tiles = (groups - 1) / last;
            if full_tiles > 0 && full_tiles + 1 >= launches && padded <= floor {
                break;
            }
            let first = (groups - 1) / (full_tiles + 1) + 1;
            // A single launch needs no tail procedure. Its full width can
            // match the prompt exactly. Admission checks dense output layouts.
            let tile = if full_tiles == 0 {
                rows
            } else {
                best_width(groups, first, last) * TILE_GROUP
            };
            let executed = executed_rows(rows, tile, false);
            if (full_tiles + 1 < launches || executed < padded)
                && (best.len() < probes.get() || best.peek().is_some_and(|&worst| executed < worst))
            {
                widths.push(NonZeroUsize::new(tile).unwrap());
                best.push(executed);
                if best.len() > probes.get() {
                    best.pop();
                }
                if best.len() == probes.get() && best.peek().is_some_and(|&worst| worst <= floor) {
                    break;
                }
            }
            last = first - 1;
        }
        widths.reverse();
        Ok(widths)
    }
}

impl Region {
    pub(super) fn from_graph(g: &Graph, node: &Node, rows: usize) -> Option<Self> {
        let depth = usize::try_from(node.attr("K")?.as_int()?).ok()?;
        let mut shapes = vec![vec![rows, depth]];
        // Preserve optional bias positions in interleaved multi-projections.
        for slot in &node.inputs()[1..] {
            shapes.push(
                slot.and_then(|id| {
                    g.initializer(id).map(|w| w.dims().to_vec()).or_else(|| {
                        g.value(id)
                            .shape()
                            .iter()
                            .map(|dim| dim.as_static())
                            .collect::<Option<Vec<_>>>()
                    })
                })
                .unwrap_or_default(),
            );
        }

        Region::parse(node, &shapes)
    }
}

impl Profile {
    /// A full tile amortizes dispatch over the most useful rows and
    /// incurs no padding. If it loses, shorter tails cannot recover.
    pub(super) fn can_accelerate_group(self, g: &Graph, node: &Node) -> bool {
        let Some(rows) = self
            .min_rows
            .get()
            .max(2)
            .checked_next_multiple_of(self.tile_rows.get())
        else {
            return false;
        };
        Region::from_graph(g, node, rows).is_some_and(|r| self.select(node, &r))
    }

    /// Keep accelerated projections visible when a larger host fusion would
    /// hide them. Mixed decode sessions retain the host's one-row fusions.
    pub(super) fn prefill_boundary(self) -> Option<nxrt_ir::graph_rewrite::FusionBoundary> {
        if !self.linear_prefill || self.min_rows.get() == 1 {
            return None;
        }
        Some(Arc::new(move |graph, source, replacement| {
            packed::candidate(graph, source)
                && self.can_accelerate_group(graph, source)
                && !self.candidate(graph, replacement)
        }))
    }

    /// Estimate independent, immutable regions from the actual optimized graph.
    /// The request supplies the concrete row count for a single prefill.
    pub fn estimate_regions(self, g: &Graph, rows: NonZeroUsize) -> Result<Vec<RegionEstimate>> {
        self.validate()?;
        let mut regions = Vec::new();
        for (id, node) in g.nodes().iter() {
            if !self.candidate(g, node) {
                continue;
            }
            let Some(mut region) = Region::from_graph(g, node, rows.get()) else {
                continue;
            };
            let prefill_saved_us = self.savings_us(node, &region);
            region.rows = 1;
            let decode_saved_us = self.savings_us(node, &region);
            if prefill_saved_us > 0. || decode_saved_us > 0. {
                let weight_bytes = NonZeroUsize::new(region.parameters() * 2)
                    .ok_or_else(|| error("empty projection region in residency plan"))?;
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
    fn tile_proposals_trade_dispatches_against_padded_rows() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        assert!(
            p.prefill_tile_candidates(nz(449), nz(256), nz(1))?
                .is_empty()
        );
        p.min_rows = nz(2);
        // 160 runs 480 rows in three launches, 256 runs 512 in two.
        assert_eq!(
            p.prefill_tile_candidates(nz(449), nz(256), nz(1))?,
            [nz(160), nz(256)]
        );
        // Even if the baseline already fits, its tail may be padded.
        assert_eq!(p.prefill_tile_candidates(nz(84), nz(256), nz(1))?, [nz(84)]);
        assert!(
            p.prefill_tile_candidates(nz(96), nz(256), nz(1))?
                .is_empty()
        );
        assert!(p.prefill_tile_candidates(nz(84), nz(255), nz(1)).is_err());
        Ok(())
    }

    #[test]
    fn single_trial_tile_never_trades_launches_for_padding() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.tile_rows = nz(128);
        assert_eq!(p.preferred_prefill_tile(nz(150), nz(256))?, nz(128));
        p.min_rows = nz(2);
        assert_eq!(p.preferred_prefill_tile(nz(150), nz(256))?, nz(150));
        // Two launches at 256 would process 512 rows. Three at 160
        // cover the same 480 rows as four launches at the baseline.
        assert_eq!(p.preferred_prefill_tile(nz(449), nz(256))?, nz(160));
        p.tile_rows = nz(256);
        assert_eq!(p.preferred_prefill_tile(nz(449), nz(160))?, nz(256));
        assert_eq!(p.preferred_prefill_tile(nz(480), nz(288))?, nz(288));
        assert!(p.preferred_prefill_tile(nz(150), nz(255)).is_err());
        for baseline in [96, 128, 224, 320] {
            p.tile_rows = nz(baseline);
            for rows in (2usize..=1024).step_by(13) {
                let cost = |tile| (rows.div_ceil(tile), executed_rows(rows, tile, false));
                let (calls, work) = cost(baseline);
                for cap in [96, 192, 288, 480] {
                    let expected = (TILE_GROUP..=cap)
                        .step_by(TILE_GROUP)
                        .map(|tile| tile.min(rows))
                        .filter(|&tile| {
                            let (n, padded) = cost(tile);
                            n <= calls && padded <= work && (n, padded) != (calls, work)
                        })
                        .min_by_key(|&tile| cost(tile))
                        .unwrap_or(baseline);
                    assert_eq!(
                        p.preferred_prefill_tile(nz(rows), nz(cap))?.get(),
                        expected,
                        "baseline={baseline} rows={rows} cap={cap}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tile_shortlist_keeps_exact_and_aligned_launch_options() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        let widths = |k| p.prefill_tile_candidates(nz(460), nz(480), nz(k));
        assert_eq!(widths(1)?, [nz(460)]);
        assert_eq!(widths(2)?, [nz(288), nz(460)]);
        assert_eq!(widths(usize::MAX)?, [nz(160), nz(288), nz(460)]);
        Ok(())
    }

    #[test]
    fn shortlist_preserves_the_cheapest_distinct_dispatch_counts() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        for rows in (33usize..=2048).step_by(31) {
            for cap in [160, 256, 480, 1024] {
                for limit in 1..=3 {
                    let widths = p.prefill_tile_candidates(nz(rows), nz(cap), nz(limit))?;
                    for launch_cost in [1, 20, 100] {
                        let cost = |tile| {
                            rows.div_ceil(tile) * launch_cost + executed_rows(rows, tile, false)
                        };
                        let baseline = cost(p.tile_rows.get());
                        let mut all = std::collections::BTreeMap::new();
                        for tile in (TILE_GROUP..=cap)
                            .step_by(TILE_GROUP)
                            .map(|tile| tile.min(rows))
                        {
                            let best = all.entry(rows.div_ceil(tile)).or_insert(baseline);
                            *best = (*best).min(cost(tile));
                        }
                        let mut expected: Vec<_> =
                            all.into_values().filter(|&c| c < baseline).collect();
                        let mut actual: Vec<_> = widths
                            .iter()
                            .map(|w| cost(w.get()))
                            .filter(|&c| c < baseline)
                            .collect();
                        for costs in [&mut actual, &mut expected] {
                            costs.sort_unstable();
                            costs.truncate(limit);
                        }
                        assert_eq!(actual, expected, "rows={rows}, cap={cap}, limit={limit}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn balanced_tail_avoids_a_redundant_tile_probe() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        p.tile_rows = nz(224);
        // The existing 192 + 64 schedule now matches two 128-row launches.
        assert!(
            p.prefill_tile_candidates(nz(247), nz(224), nz(1))?
                .is_empty()
        );
        // The wider cap can still eliminate a launch.
        assert_eq!(
            p.prefill_tile_candidates(nz(247), nz(256), nz(1))?,
            [nz(247)]
        );
        Ok(())
    }

    #[test]
    fn wider_tile_can_save_a_padded_tail_at_the_same_launch_count() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        p.tile_rows = nz(256);
        for rows in [449, 480] {
            assert_eq!(
                p.prefill_tile_candidates(nz(rows), nz(288), nz(1))?,
                [nz(288)]
            );
            assert_eq!(executed_rows(rows, 256, false), 512);
            assert_eq!(executed_rows(rows, 288, false), 480);
        }
        Ok(())
    }

    #[test]
    fn candidates_preserve_the_best_compute_cost_for_each_bank() -> Result<()> {
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = super::super::tests::profile();
        p.min_rows = nz(2);
        for rows in [33usize, 145, 379, 449, 480, 987, 4097] {
            for cap in [64, 256, 288, 1024] {
                let widths = p.prefill_tile_candidates(nz(rows), nz(cap), nz(1))?;
                for bytes in [1_000_000., 100_000_000.] {
                    let cost = |tile| {
                        p.dispatch_us * rows.div_ceil(tile) as f64
                            + executed_rows(rows, tile, false) as f64 * bytes
                                / (p.ane_gflops * 1000.)
                    };
                    let baseline = cost(p.tile_rows.get());
                    let best = widths
                        .iter()
                        .map(|w| cost(w.get()))
                        .fold(baseline, f64::min);
                    let exhaustive = (TILE_GROUP..=cap)
                        .step_by(TILE_GROUP)
                        .map(|tile| cost(tile.min(rows)))
                        .fold(baseline, f64::min);
                    assert_eq!(best, exhaustive, "rows={rows}, cap={cap}, bytes={bytes}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn quotient_search_matches_exhaustive_procedure_selection() {
        for groups in 1..=256 {
            let rows = (groups - 1) * TILE_GROUP + 1;
            let mut first = 1;
            let mut expected = (usize::MAX, first);
            for last in 1..=groups {
                let full_tiles = (groups - 1) / last;
                if (groups - 1) / first != full_tiles {
                    first = last;
                    expected = (usize::MAX, first);
                }
                expected = expected.min((executed_rows(rows, last * TILE_GROUP, false), last));
                assert_eq!(
                    best_width(groups, first, last),
                    expected.1,
                    "groups={groups}, interval={first}..={last}"
                );
            }
        }
    }

    fn linear_graph() -> (Graph, NodeId) {
        let mut g = Graph::new();
        g.set_opset_import(nxrt_ir::RUNTIME_DOMAIN, 1);
        let x = g.create_named_value("x", DataType::Float32, nxrt_ir::static_shape([128, 1024]));
        let w = g.create_named_value("w", DataType::Uint8, nxrt_ir::static_shape([1024, 32, 18]));
        let y = g.create_named_value("y", DataType::Float32, nxrt_ir::static_shape([128, 1024]));
        let mut op = Node::new(
            NodeId(0),
            "BlockQuantizedMatMul",
            vec![Some(x), Some(w)],
            vec![y],
        )
        .with_domain(nxrt_ir::RUNTIME_DOMAIN);
        op.attributes.insert("K".into(), Attribute::Int(1024));
        op.attributes.insert("N".into(), Attribute::Int(1024));
        op.attributes
            .insert("format".into(), Attribute::String(b"gguf:q4_0".to_vec()));
        let id = g.insert_node(op);
        (g, id)
    }

    fn bind_linear(g: &mut Graph, id: NodeId) {
        let w = g.node(id).inputs()[1].unwrap();
        g.set_initializer(
            w,
            nxrt_ir::WeightRef::Inline(Arc::new(nxrt_ir::TensorData {
                name: None,
                dtype: DataType::Uint8,
                dims: vec![1024, 32, 18],
                data: vec![0; 1024 * 32 * 18].into(),
                strings: Default::default(),
            })),
        );
    }

    #[test]
    fn workload_prices_both_prompts_and_preserves_the_baseline_on_ties() -> Result<()> {
        let (mut graph, id) = linear_graph();
        bind_linear(&mut graph, id);
        let nz = |n| NonZeroUsize::new(n).unwrap();
        let mut p = Profile {
            linear_prefill: true,
            min_rows: nz(2),
            dispatch_us: 8.,
            ..super::super::tests::profile()
        };
        let cap = nz(480);
        let long = nz(460);
        let short = nz(63);
        let widths = p.workload_tile_candidates(&[short, long], cap)?;
        assert!(widths.contains(&short) && widths.contains(&long) && widths.contains(&nz(160)));
        assert!(!widths.contains(&p.tile_rows));
        assert_eq!(
            widths,
            p.workload_tile_candidates(&[long, short, long], cap)?
        );
        assert_eq!(p.workload_prefill_tile(&graph, &[long], cap)?, Some(long));
        // Three launches at width 160 trade 20 extra rows on the long
        // prompt for 64 fewer rows on the short one.
        for lengths in [[long, short], [short, long]] {
            assert_eq!(
                p.workload_prefill_tile(&graph, &lengths, cap)?,
                Some(nz(160))
            );
        }
        p.tile_rows = nz(160);
        assert_eq!(p.workload_prefill_tile(&graph, &[long, short], cap)?, None);
        // Repeating the long prompt makes the aggregated saving positive,
        // but widening to 460 would double the peer's executed rows.
        assert_eq!(
            p.workload_prefill_tile(&graph, &[long, short, long], cap)?,
            None
        );
        assert!(
            p.workload_prefill_tile(&graph, &[long, nz(1)], cap)
                .is_err()
        );
        assert!(p.workload_prefill_tile(&graph, &[long], nz(129)).is_err());
        p.max_program_bytes = 1;
        assert_eq!(p.workload_prefill_tile(&graph, &[long], cap)?, None);
        Ok(())
    }

    #[test]
    fn linear_offers_require_an_immutable_supported_bank_and_profitable_prefill() -> Result<()> {
        let (mut g, id) = linear_graph();
        let x = g.node(id).inputs()[0].unwrap();
        let y = g.node(id).outputs()[0].unwrap();
        let base = super::super::tests::profile();
        let mut p = Profile {
            linear_prefill: true,
            ..base
        };
        let rows = NonZeroUsize::new(128).unwrap();
        assert!(p.estimate_regions(&g, rows)?.is_empty());
        bind_linear(&mut g, id);
        assert!(p.prefill_boundary().is_none());
        let mut prefill = Profile {
            min_rows: NonZeroUsize::new(2).unwrap(),
            ..p
        };
        let fused = Node::new(NodeId(0), "OpaqueFusion", vec![Some(x)], vec![y]);
        let keep = prefill.prefill_boundary().unwrap();
        assert!(keep(&g, g.node(id), &fused));
        assert!(!keep(&g, g.node(id), g.node(id)));
        prefill.max_program_bytes = 1;
        assert!(!prefill.prefill_boundary().unwrap()(&g, g.node(id), &fused));
        prefill.linear_prefill = false;
        assert!(prefill.prefill_boundary().is_none());
        let mut peer = PackedTarget {
            provider: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new().unwrap()),
            host_gb_s: 40.,
            device_gb_s: 200.,
            dispatch_us: 200.,
            staging_gb_s: 20.,
        };
        assert!(!peer.preserve_boundary(&g, g.node(id)));
        peer.dispatch_us = 1.;
        assert!(peer.preserve_boundary(&g, g.node(id)));
        assert!(base.estimate_regions(&g, rows)?.is_empty());
        assert!(p.estimate_regions(&g, NonZeroUsize::MIN)?.is_empty());
        assert!(
            p.estimate_regions(&g, NonZeroUsize::new(2).unwrap())?
                .is_empty()
        );
        let offers = p.estimate_regions(&g, rows)?;
        assert_eq!(offers.len(), 1);
        assert_eq!(offers[0].node, id);
        assert_eq!(offers[0].weight_bytes.get(), 2 * 1024 * 1024);
        assert!(offers[0].prefill_saved_us > 0.);
        assert_eq!(offers[0].decode_saved_us, 0.);
        p.max_program_bytes = offers[0].weight_bytes.get() - 1;
        assert!(p.estimate_regions(&g, rows)?.is_empty());
        Ok(())
    }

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
            banks: Box::new([(1, 16); 3]),
            op: Operation::SwiGlu {
                hidden: 3,
                formats: [Format::Q4_0; 3],
            },
            dimensions: [2, 4],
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
