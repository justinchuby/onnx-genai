//! Row-decoder plans borrowing the complete operation workspace.
//! One column matrix isolates publication; unit-N needs an explicit destination.
use std::{alloc::Layout, num::NonZeroUsize};

use onnx_runtime_ep_api::Result;

use super::error;
use crate::kernels::decoded_projection::{DecodedProjectionPlan, ProjectionScratch};

#[derive(Clone, Copy)]
pub(super) struct BatchPlan {
    projection: DecodedProjectionPlan,
    rows: usize,
    k: usize,
    n: usize,
}
impl BatchPlan {
    pub(super) fn new(rows: usize, k: usize, n: usize) -> Option<Self> {
        (rows > 1 && n > 0).then(|| Self {
            projection: DecodedProjectionPlan::for_current_pool(NonZeroUsize::new(1).unwrap()),
            rows,
            k,
            n,
        })
    }

    fn elements(&self) -> Result<(usize, usize)> {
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

    pub(super) fn region(&self) -> Result<Layout> {
        let (_, total) = self.elements()?;
        Layout::array::<f32>(total).map_err(|_|
            error("batched decoder scratch exceeds addressable capacity; reduce projection dimensions"))
    }
}

pub(super) enum DecoderPlan {
    Single(super::single_row_workspace::SingleRowPlan),
    Batch(BatchPlan),
}
impl DecoderPlan {
    pub(super) fn new(rows: usize, k: usize, n: usize) -> Result<Self> {
        if rows == 1 {
            Ok(Self::Single(
                super::single_row_workspace::SingleRowPlan::new(n, k)?,
            ))
        } else {
            Ok(Self::Batch(BatchPlan::new(rows, k, n).ok_or_else(|| error("batched row decoder needs nonempty outputs and at least two activation rows; bind valid live geometry"))?))
        }
    }
    pub(super) fn region(&self) -> Result<Layout> {
        match self {
            Self::Single(plan) => plan.region(),
            Self::Batch(plan) => plan.region(),
        }
    }
}

/// Read sources and initialize decoder storage only on the actual fallback.
/// Retained-cache hits never call this operation.
pub(super) fn project(
    plan: Option<&DecoderPlan>,
    scratch: &mut ProjectionScratch<'_>,
    sources: &mut super::DenseInputWorkspace<'_, '_>,
    input: &[f32],
    output: &mut crate::kernels::matmul::operation::OutputSlot<'_>,
) -> Result<()> {
    let plan = plan.ok_or_else(|| error("row decoder has no live output plan; refine the complete nonempty projection before execution"))?;
    let weights = sources.rows()?;
    let plan = match plan {
        DecoderPlan::Single(plan) => {
            return plan.project(&weights, input, output, scratch);
        }
        DecoderPlan::Batch(plan) => plan,
    };
    let (destination, total) = plan.elements()?;
    if output.len() != destination {
        return Err(error(format!(
            "batched decoder output has {} values, expected {destination}; bind the matching projection shape",
            output.len()
        )));
    }
    let (staging, decoded) = scratch.initialized_prefix(total)?.split_at_mut(destination);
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
        output.initialized().copy_from_slice(staging);
    } else {
        // All shards join successfully before project transposes staging
        // into the actual destination. Errors never publish partial Y.
        execute(output.initialized(), staging)?;
    }
    Ok(())
}
