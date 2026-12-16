//! A decoded row belongs to the selected executor's worker/task for this call.
use std::{alloc::Layout, num::NonZeroUsize};

use onnx_runtime_ep_api::Result;
use rayon::prelude::*;

use super::{NBitsDenseRows, PrefillFanOut, error};
use crate::kernels::decoded_projection::ProjectionScratch;

#[derive(Clone, Copy)]
enum Executor {
    Serial,
    Numa(&'static crate::decode_numa::NumaDecodePools),
    Spmd(&'static crate::decode_spmd::SpmdDecodePools),
    Wide { chunk: usize },
    Flat { chunk: usize },
}

#[derive(Clone, Copy)]
pub(super) struct SingleRowPlan {
    executor: Executor,
    slots: usize,
    n: usize,
    k: NonZeroUsize,
}
impl SingleRowPlan {
    pub(super) fn new(n: usize, k: usize) -> Result<Self> {
        let (executor, slots) = if let Some(pool) = super::numa_decode_active() {
            (Executor::Numa(pool), pool.output_scratch_slots(n, k))
        } else if let Some(pool) = super::spmd_decode_active() {
            (Executor::Spmd(pool), pool.output_scratch_slots(n, k))
        } else if super::output_chunk_len_for(2, n, k) >= n
            || (!super::IN_DECODE_POOL.with(std::cell::Cell::get)
                && super::decode_threads_override() == Some(1))
        {
            // Two is the smallest parallel width. If it cannot split this
            // projection, neither a larger per-thread work threshold nor the
            // same minimum output grain can split it at a wider budget.
            (Executor::Serial, 1)
        } else {
            super::with_decode_pool_lazy(|| {
                let chunk = super::output_chunk_len(n, k);
                if chunk >= n {
                    return (Executor::Serial, 1);
                }
                match super::flat_fan_out(
                    n.saturating_mul(k),
                    1,
                    crate::task_runtime::planning_width,
                    super::effective_fan_out_width(),
                ) {
                    PrefillFanOut::Wide => (Executor::Wide { chunk }, n.div_ceil(chunk)),
                    PrefillFanOut::TaskRuntime => (
                        Executor::Flat { chunk },
                        crate::task_runtime::range_scratch_slots(n, chunk),
                    ),
                }
            })?
        };
        let k = NonZeroUsize::new(k).ok_or_else(|| error("single-row decoder requires positive K; bind the MatMulNBits contraction dimension"))?;
        Ok(Self {
            executor,
            slots,
            n,
            k,
        })
    }

    fn elements(&self) -> Result<usize> {
        self.slots.checked_mul(self.k.get()).and_then(|n| n.checked_add(self.n))
            .ok_or_else(|| error("single-row decoder scratch exceeds addressable capacity; reduce projection dimensions or worker count"))
    }
    pub(super) fn region(&self) -> Result<Layout> {
        Layout::array::<f32>(self.elements()?).map_err(|_|
            error("single-row decoder scratch exceeds addressable f32 layout; reduce projection dimensions or worker count"))
    }
    pub(super) fn project(
        &self,
        rows: &NBitsDenseRows<'_>,
        input: &[f32],
        output: &mut crate::kernels::matmul::operation::OutputSlot<'_>,
        scratch: &mut ProjectionScratch<'_>,
    ) -> Result<()> {
        let k = self.k.get();
        if input.len() != k || output.len() != self.n {
            return Err(error(format!(
                "single-row decoder expects K={} input and N={} output values, received {} and {}; bind the matching live projection geometry",
                k,
                self.n,
                input.len(),
                output.len()
            )));
        }
        let (staging, decoded) = scratch
            .initialized_prefix(self.elements()?)?
            .split_at_mut(self.n);
        let compute = |start: usize, output: &mut [f32], decoder: &mut [f32]| {
            for (column, value) in output.iter_mut().enumerate() {
                rows.decode_row(start + column, decoder);
                *value = super::dot_f32(input, decoder);
            }
            Ok(())
        };
        super::with_decode_pool_lazy(|| -> Result<()> {
            match self.executor {
                Executor::Serial => compute(0, staging, &mut decoded[..k]),
                Executor::Spmd(pool) => {
                    #[cfg(test)]
                    super::SPMD_TEST_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    pool.dispatch_output_rows_with_scratch(staging, k, decoded, &compute)
                }
                Executor::Numa(pool) => {
                    pool.dispatch_output_rows_with_scratch(staging, k, decoded, &compute)
                }
                Executor::Wide { chunk } => {
                    let failure = crate::scoped_scratch::DispatchFailure::new();
                    let mut dispatch = || {
                        staging
                            .par_chunks_mut(chunk)
                            .zip(decoded.par_chunks_mut(k))
                            .enumerate()
                            .for_each(|(task, (output, decoder))| {
                                failure.record(compute(task * chunk, output, decoder));
                            })
                    };
                    if super::deferred_decode_width().is_some() {
                        super::install_deferred_decode_pool(dispatch);
                    } else {
                        dispatch();
                    }
                    failure.finish()
                }
                Executor::Flat { chunk } => {
                    let backend = crate::task_runtime::output_ranges_with_scratch(
                        staging, chunk, decoded, k, compute,
                    )?;
                    #[cfg(test)]
                    super::FLAT_FAN_OUT_TEST_BACKEND.with(|cell| cell.set(Some(backend)));
                    #[cfg(not(test))]
                    let _ = backend;
                    Ok(())
                }
            }
        })??;
        output.initialized().copy_from_slice(staging);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn smallest_parallel_width_serial_bound_holds_at_every_wider_budget() {
        use super::super::output_chunk_len_for;
        for n in [0, 1, 15, 16, 17, 31, 32, 63, 128, 4096, usize::MAX / 2] {
            for k in [1, 16, 255, 256, 1024, usize::MAX / 2] {
                if output_chunk_len_for(2, n, k) >= n {
                    for width in [3, 4, 8, 16, 48, 49, 128, 1024] {
                        assert!(
                            output_chunk_len_for(width, n, k) >= n,
                            "n={n} k={k} width={width}"
                        );
                    }
                }
            }
        }
    }
}
