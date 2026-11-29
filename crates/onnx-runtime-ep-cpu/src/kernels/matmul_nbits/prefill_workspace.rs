//! Batched row-decoder storage on the caller's already selected Rayon pool.
//! One column matrix isolates publication; unit-N needs an explicit destination.
use std::{alloc::Layout, num::NonZeroUsize};

use onnx_runtime_ep_api::Result;

use super::{NBitsDenseRows, error};
use crate::kernels::decoded_projection::{DecodedProjectionPlan, ProjectionScratch};

#[derive(Clone, Copy)]
pub(super) struct PrefillPlan {
    projection: DecodedProjectionPlan,
    rows: usize,
    k: usize,
    n: usize,
}
impl PrefillPlan {
    pub(super) fn new(rows: usize, k: usize, n: usize) -> Option<Self> {
        (rows > 1 && n > 0).then(|| Self {
            projection: DecodedProjectionPlan::for_current_pool(NonZeroUsize::new(1).unwrap()),
            rows,
            k,
            n,
        })
    }

    fn elements(self) -> Result<(usize, usize)> {
        let [columns, decoded] = self
            .projection
            .workspace_elements(self.rows, self.k, self.n)?;
        // Unit-N uses the same destination prefix for staging rather than
        // transposition. Both paths need exactly one M*N destination matrix.
        let destination = if self.n == 1 { self.rows } else { columns };
        let total = destination.checked_add(decoded).ok_or_else(|| {
            error("batched decoder scratch element count overflows; reduce projection dimensions")
        })?;
        Ok((destination, total))
    }

    pub(super) fn region(self) -> Result<Layout> {
        let (_, total) = self.elements()?;
        Layout::array::<f32>(total).map_err(|_|
            error("batched decoder scratch exceeds addressable capacity; reduce projection dimensions"))
    }
}

pub(super) struct PrefillWorkspace<'a> {
    plan: Option<PrefillPlan>,
    scratch: ProjectionScratch<'a>,
}
impl<'a> PrefillWorkspace<'a> {
    pub(super) fn new(plan: Option<PrefillPlan>, scratch: ProjectionScratch<'a>) -> Self {
        Self { plan, scratch }
    }

    /// False is the single-row path, whose NUMA/SPMD/task scheduler is separate.
    /// No source decoder or scratch is initialized by a retained-cache hit.
    pub(super) fn project(
        &mut self,
        weights: &NBitsDenseRows<'_>,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<bool> {
        let Some(plan) = self.plan else {
            return Ok(false);
        };
        let (destination, total) = plan.elements()?;
        if output.len() != destination {
            return Err(error(format!(
                "batched decoder output has {} values, expected {destination}; bind the matching projection shape",
                output.len()
            )));
        }
        let (staging, decoded) = self
            .scratch
            .initialized_prefix(total)?
            .split_at_mut(destination);
        let mut execute = |output: &mut [f32], columns: &mut [f32]| {
            plan.projection.project::<1, _>(
                input,
                plan.rows,
                plan.k,
                plan.n,
                None,
                output,
                columns,
                decoded,
                || {
                    |feature, row: &mut [f32]| {
                        weights.decode_row(feature, row);
                        Ok(())
                    }
                },
                |input, weight, output, rows, k, _| {
                    super::super::matmul::gemm_bt_serial(input, weight, output, rows, k, 1)
                },
            )
        };
        if plan.n == 1 {
            execute(staging, &mut [])?;
            output.copy_from_slice(staging);
        } else {
            // All shards join successfully before project transposes staging
            // into the actual destination. Errors never publish partial Y.
            execute(output, staging)?;
        }
        Ok(true)
    }
}
