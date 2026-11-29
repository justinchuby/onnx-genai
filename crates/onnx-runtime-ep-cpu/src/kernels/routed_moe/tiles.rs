//! Opportunistic rank-ordered token tiles within an existing operation loan.
use std::num::NonZeroUsize;

use super::{
    Actual, Dot, Geometry, Result, RoutedMoe, THRESHOLD, WorkspaceView, banks::TileRows, error,
};
use crate::kernels::typed_workspace::ValueIndexWorkspace;

// Expansion beyond the existing single-token minimum, never a new admission.
// Bounding bytes rather than model dimensions keeps wide projections portable.
const MAX_EXTRA_BYTES: usize = 256 * 1024;

pub(super) struct TilePlan {
    pub(super) capacity: NonZeroUsize,
    pub(super) workspace: ValueIndexWorkspace<f32, 8>,
}
impl TilePlan {
    pub(super) fn new(
        g: &Geometry,
        k: usize,
        x_row: usize,
        router_row: usize,
        capacity: NonZeroUsize,
    ) -> Result<Self> {
        let b = capacity.get();
        let product = |name, width| {
            b.checked_mul(width).ok_or_else(|| error(format!(
            "{name} token tile overflows addressable capacity; reduce token/projection dimensions"
        )))
        };
        let routes = product("routing", k)?;
        let indices = g
            .experts
            .checked_add(routes)
            .and_then(|v| v.checked_add(b))
            .ok_or_else(|| {
                error("routing tile index count overflows; reduce token/expert dimensions")
            })?;
        Ok(Self {
            capacity,
            workspace: ValueIndexWorkspace::new(
                super::OP,
                [
                    ("Y staging", g.tokens * g.hidden),
                    ("activation tile", product("activation", x_row)?),
                    ("router row", router_row),
                    ("selected logits", k),
                    ("tile probabilities", routes),
                    ("activated tile", product("intermediate", g.intermediate)?),
                    ("gate/down sums", b),
                    ("up sums", b),
                ],
                (
                    "routing indices, selected experts and occurrence order",
                    indices,
                ),
            )?,
        })
    }
    /// Find the largest bounded tile that fits the actual loan. The original
    /// minimum requirement remains authoritative, including rejection-before-read.
    pub(super) fn select(
        g: &Geometry,
        k: usize,
        x_row: usize,
        router_row: usize,
        workspace: Option<WorkspaceView>,
    ) -> Result<Option<Self>> {
        Self::fit(
            g,
            k,
            x_row,
            router_row,
            workspace.map_or(0, WorkspaceView::bytes),
        )
    }

    /// A read-free preference computed from exactly the same tile layouts as
    /// execution. No address or source payload is needed to choose a size.
    pub(super) fn preferred_capacity(
        g: &Geometry,
        k: usize,
        x_row: usize,
        router_row: usize,
    ) -> Result<onnx_runtime_ep_api::CapacityRange> {
        let baseline = g
            .plan(k, x_row, router_row)?
            .requirement()
            .capacity
            .minimum();
        let preferred = Self::fit(g, k, x_row, router_row, usize::MAX)?.map_or(baseline, |plan| {
            plan.workspace.requirement().capacity.minimum()
        });
        Ok(onnx_runtime_ep_api::CapacityRange::new(baseline, preferred)
            .expect("a fitted tile extends baseline storage"))
    }

    fn fit(
        g: &Geometry,
        k: usize,
        x_row: usize,
        router_row: usize,
        available: usize,
    ) -> Result<Option<Self>> {
        let baseline = g
            .plan(k, x_row, router_row)?
            .requirement()
            .capacity
            .minimum() as usize;
        let available = available.min(baseline.saturating_add(MAX_EXTRA_BYTES));
        if available <= baseline || g.tokens < 2 {
            return Ok(None);
        }
        let mut low = 2;
        let mut high = g.tokens;
        let mut selected = None;
        while low <= high {
            let mid = low + (high - low) / 2;
            let candidate = Self::new(
                g,
                k,
                x_row,
                router_row,
                NonZeroUsize::new(mid).expect("mid >= 2"),
            );
            if let Ok(plan) = candidate
                && plan.workspace.requirement().capacity.minimum() as usize <= available
            {
                selected = Some(plan);
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
        Ok(selected)
    }
    pub(super) fn run(
        self,
        config: &RoutedMoe,
        g: &Geometry,
        actual: Actual<'_>,
        workspace: Option<WorkspaceView>,
        output: &mut onnx_runtime_ep_api::TensorMut,
    ) -> Result<()> {
        // SAFETY: same exclusive Host loan contract as the baseline path. Bind
        // the complete tile layout before bank validation or source value reads.
        unsafe {
            self.workspace.with_buffers(workspace, |buffers, indices| {
                let first = actual
                    .first
                    .validate()
                    .map_err(|e| error(format!("first expert bank (inputs 2..4): {e}")))?;
                let down = actual
                    .down
                    .validate()
                    .map_err(|e| error(format!("down expert bank (inputs 5..7): {e}")))?;
                let [y, x, router, logits, probabilities, activated, gates, ups] = buffers;
                let buffers = [
                    &mut *y,
                    x,
                    router,
                    logits,
                    probabilities,
                    activated,
                    gates,
                    ups,
                ];
                macro_rules! compute {
                    ($a:expr, $b:expr) => {
                        config.compute_tiled(
                            g,
                            &actual.x,
                            &actual.router,
                            ($a, $b),
                            self.capacity,
                            buffers,
                            indices,
                        )
                    };
                }
                use super::banks::Bank;
                match (first, down) {
                    (Bank::Affine(a), Bank::Affine(b)) => compute!(&a, &b),
                    (Bank::Affine(a), Bank::Packed(b)) => compute!(&a, &b),
                    (Bank::Packed(a), Bank::Affine(b)) => compute!(&a, &b),
                    (Bank::Packed(a), Bank::Packed(b)) => compute!(&a, &b),
                }?;
                super::super::write_dense_f32(output, y)
            })
        }
    }
}

impl RoutedMoe {
    #[allow(clippy::too_many_arguments)]
    fn compute_tiled<A: Dot, B: Dot>(
        &self,
        g: &Geometry,
        x: &super::Rows<'_>,
        router: &super::Rows<'_>,
        banks: (&A, &B),
        capacity: NonZeroUsize,
        buffers: [&mut [f32]; 8],
        indices: &mut [usize],
    ) -> Result<()> {
        let [
            y,
            x_tile,
            router_scratch,
            logits_scratch,
            probabilities,
            activated,
            gates,
            ups,
        ] = buffers;
        let b = capacity.get();
        let (routing, tail) = indices.split_at_mut(g.experts);
        let (selected, order) = tail.split_at_mut(b * self.k);
        for (id, slot) in routing.iter_mut().enumerate() {
            *slot = id;
        }
        let (first, down) = banks;
        let mut decode = [0.0; 256];
        for start in (0..g.tokens).step_by(b) {
            let count = b.min(g.tokens - start);
            for local in 0..count {
                if x.scratch_len() != 0 {
                    x.get(
                        start + local,
                        &mut x_tile[local * g.hidden..(local + 1) * g.hidden],
                    )?;
                }
                let logits = router.get(start + local, router_scratch)?;
                let experts = self.route(
                    logits,
                    routing,
                    logits_scratch,
                    &mut probabilities[local * self.k..(local + 1) * self.k],
                );
                selected[local * self.k..(local + 1) * self.k].copy_from_slice(experts);
            }
            let input_rows = if x.scratch_len() == 0 {
                TileRows::Borrowed {
                    rows: x,
                    start,
                    width: g.hidden,
                }
            } else {
                TileRows::Dense {
                    values: &x_tile[..count * g.hidden],
                    width: g.hidden,
                }
            };
            // Independent tokens reorder, but every token retains the original
            // top-k rank accumulation order and complete-dot rounding boundary.
            for rank in 0..self.k {
                let mut active = 0;
                for local in 0..count {
                    if probabilities[local * self.k + rank].partial_cmp(&THRESHOLD)
                        == Some(std::cmp::Ordering::Greater)
                    {
                        order[active] = local;
                        active += 1;
                    }
                }
                let order = &mut order[..active];
                order.sort_unstable_by_key(|&local| selected[local * self.k + rank]);
                let mut begin = 0;
                while begin < active {
                    let expert = selected[order[begin] * self.k + rank];
                    let mut end = begin + 1;
                    while end < active && selected[order[end] * self.k + rank] == expert {
                        end += 1;
                    }
                    let occurrences = &order[begin..end];
                    if let [local] = *occurrences {
                        // A singleton has no decode reuse: retain the original
                        // token-first projection loop and one row lookup.
                        self.add_expert(
                            g,
                            (first, down),
                            input_rows.get(local)?,
                            &mut activated[local * g.intermediate..(local + 1) * g.intermediate],
                            &mut y[(start + local) * g.hidden..(start + local + 1) * g.hidden],
                            (expert, probabilities[local * self.k + rank]),
                            &mut decode,
                        );
                        begin = end;
                        continue;
                    }
                    for col in 0..g.intermediate {
                        let row = expert * g.inter2 + col * 2;
                        first.dot_many(row, &input_rows, occurrences, gates, &mut decode)?;
                        first.dot_many(row + 1, &input_rows, occurrences, ups, &mut decode)?;
                        for ((&local, &gate), &up) in
                            occurrences.iter().zip(gates.iter()).zip(ups.iter())
                        {
                            activated[local * g.intermediate + col] = self.activate(gate, up);
                        }
                    }
                    let rows = TileRows::Dense {
                        values: &activated[..count * g.intermediate],
                        width: g.intermediate,
                    };
                    for col in 0..g.hidden {
                        down.dot_many(
                            expert * g.hidden + col,
                            &rows,
                            occurrences,
                            gates,
                            &mut decode,
                        )?;
                        for (&local, &dot) in occurrences.iter().zip(gates.iter()) {
                            y[(start + local) * g.hidden + col] +=
                                dot * probabilities[local * self.k + rank];
                        }
                    }
                    begin = end;
                }
            }
        }
        // Y publication happens only after the caller has finished all sources.
        Ok(())
    }
}
