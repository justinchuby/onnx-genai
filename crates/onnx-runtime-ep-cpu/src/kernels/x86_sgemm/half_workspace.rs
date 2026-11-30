//! One operation borrow for the unchanged half GEBP packing and strip grid.
//!
//! Packing uses the canonical half widener for A and the original scalar/F16C/
//! AVX2 B writers. Finite values widen exactly. BF16 scalar conversion quiets
//! signaling NaNs whereas AVX2 shift widening retains their signaling bit (126
//! patterns across the u16 domain); this inherited distinction must not be
//! replaced by another conversion recipe during workspace migration. F16 scalar
//! and F16C conversion agree bit-for-bit over the full u16 domain.
//! The existing packed panels equal packing the widened operands; for finite
//! values this preserves the original GEBP result bit-for-bit. A remains one
//! dense activation-wide phase followed by MR-row packing; B is packed directly
//! into KC-strided NR-column panels without a whole widened weight matrix.
//! No new reduction or format dispatch is introduced by the scratch plan.
use std::{alloc::Layout, mem::MaybeUninit};

use onnx_runtime_ep_api::{EpError, Result, WorkspaceView};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use rayon::prelude::*;

use super::packing_workspace::{PackingPlan, PackingStorage, SlotIndexing};
use super::{HalfFormat, KC, MR, NR};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::scoped_scratch::{DispatchFailure, ScratchSlots};

pub(crate) struct Plan {
    format: HalfFormat,
    packing: PackingPlan,
}
impl Plan {
    pub(crate) fn new(format: HalfFormat, m: usize, k: usize, n: usize) -> Result<Self> {
        Self::prepare(format, m, k, n, None)
    }
    #[cfg(test)]
    fn with_workers(
        format: HalfFormat,
        m: usize,
        k: usize,
        n: usize,
        workers: usize,
    ) -> Result<Self> {
        Self::prepare(format, m, k, n, Some(workers))
    }
    fn prepare(
        format: HalfFormat,
        m: usize,
        k: usize,
        n: usize,
        workers: Option<usize>,
    ) -> Result<Self> {
        let fail = || {
            EpError::KernelFailed(format!(
                "half GEBP [{m}, {k}] x [{k}, {n}] exceeds addressable half input capacity; reduce dimensions"
            ))
        };
        let phase_elements = if m == 0 || k == 0 || n == 0 {
            0
        } else {
            let a = m.checked_mul(k).ok_or_else(fail)?;
            Layout::array::<u16>(a).map_err(|_| fail())?;
            Layout::array::<u16>(k.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?;
            a
        };
        let packing = match workers {
            Some(workers) => {
                PackingPlan::with_workers("half GEBP", m, k, n, workers, phase_elements)?
            }
            None => PackingPlan::new("half GEBP", m, k, n, phase_elements)?,
        };
        Ok(Self { format, packing })
    }
    pub(crate) fn allocation_layout(&self) -> Layout {
        self.packing.allocation_layout()
    }
    fn validate_slices(&self, a: &[u16], b: &[u16], c: &[f32]) -> Result<()> {
        let p = &self.packing;
        if c.len() != p.m * p.n {
            return Err(EpError::KernelFailed(format!(
                "half GEBP output has {} values, expected {} for [{}, {}]; bind exactly the complete output matrix",
                c.len(),
                p.m * p.n,
                p.m,
                p.n
            )));
        }
        if p.workers != 0 && (a.len() < p.wide_elements || b.len() < p.k * p.n) {
            return Err(EpError::KernelFailed(format!(
                "half GEBP [{}, {}] x [{}, {}] received A={} and B={} values; bind at least {} and {} contiguous half values before execution",
                p.m,
                p.k,
                p.k,
                p.n,
                a.len(),
                b.len(),
                p.wide_elements,
                p.k * p.n
            )));
        }
        Ok(())
    }
    /// # Safety
    /// Caller lends exclusive live Host backing, disjoint from inputs/output
    /// and other lanes, until every blocking callback and bound value retire.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<BoundPlan<'p, 's>> {
        // SAFETY: carry the complete caller loan unchanged into checked binding.
        let PackingStorage { packed, phase } = unsafe { self.packing.bind(workspace) }?;
        Ok(BoundPlan {
            plan: self,
            packed,
            phase,
        })
    }
}

pub(crate) struct BoundPlan<'p, 's> {
    plan: &'p Plan,
    packed: &'s mut [MaybeUninit<f32>],
    phase: &'s mut [MaybeUninit<f32>],
}

/// End the A-wide borrow before lending the same bytes to panel workers.
struct PreparedA<'a> {
    packed: &'a [f32],
    panels: &'a mut [MaybeUninit<f32>],
}
impl BoundPlan<'_, '_> {
    fn prepare_a(&mut self, a: &[u16]) -> Result<PreparedA<'_>> {
        // This sequential phase depends only on geometry. The public bind/run
        // boundaries validate the pool before any dispatch; do not query it
        // again while copying A.
        if a.len() < self.plan.packing.wide_elements {
            return Err(EpError::KernelFailed(format!(
                "half GEBP A packing received {} values, expected at least {}; bind the complete input before packing",
                a.len(),
                self.plan.packing.wide_elements
            )));
        }
        if self.plan.packing.workers == 0 {
            return Ok(PreparedA {
                packed: &[],
                panels: &mut [],
            });
        }
        {
            let wide = &mut self.phase[..self.plan.packing.wide_elements];
            super::widen_half(
                self.plan.format,
                &a[..self.plan.packing.wide_elements],
                wide,
            );
            // SAFETY: the canonical widener writes every destination element.
            let wide =
                unsafe { std::slice::from_raw_parts(wide.as_ptr().cast::<f32>(), wide.len()) };
            super::pack_a_uninit(wide, self.packed, self.plan.packing.m, self.plan.packing.k);
        }
        // SAFETY: pack_a_uninit writes all real AND padded MR rows. The wide
        // borrow above ended, so panel writes cannot alias a live wide slice.
        let packed = unsafe {
            std::slice::from_raw_parts(self.packed.as_ptr().cast::<f32>(), self.packed.len())
        };
        Ok(PreparedA {
            packed,
            panels: &mut self.phase[..self.plan.packing.panel_elements],
        })
    }

    /// # Safety
    /// Caller must have established AVX2 + FMA availability. The private tile
    /// route carries that capability; this backend does not probe or fall back.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(crate) unsafe fn run(&mut self, a: &[u16], b: &[u16], c: &mut [f32]) -> Result<()> {
        self.plan.packing.validate_pool()?;
        self.plan.validate_slices(a, b, c)?;
        let owner = self.plan;
        let plan = &owner.packing;
        if plan.m == 0 || plan.n == 0 {
            return Ok(());
        }
        if plan.k == 0 {
            c.fill(0.0);
            return Ok(());
        }
        let PreparedA { packed, panels } = self.prepare_a(a)?;
        let slots = ScratchSlots::new("half GEBP B panels", panels, plan.panel_width, plan.slots)?;
        let failure = DispatchFailure::new();
        let widen = super::select_half_widen(owner.format);
        let cptr = super::CPtr(c.as_mut_ptr());
        // Preserve the original parallel iterator even at width=1. Slot
        // indexing changes backing ownership, never task count or grain.
        (0..plan.strip_count).into_par_iter().for_each(|s| {
            let index = match plan.indexing {
                SlotIndexing::Serial => 0,
                SlotIndexing::Task => s,
                SlotIndexing::Worker => match rayon::current_thread_index() {
                    Some(index) => index,
                    None => {
                        failure.record(Err(EpError::KernelFailed(
                            "half GEBP worker-indexed strip ran outside its prepared Rayon pool; execute the complete operation in the prepared pool".into(),
                        )));
                        return;
                    }
                },
            };
            // SAFETY: Task IDs are unique; Worker IDs cannot be reentered while
            // this no-yield pack/compute callback holds a slot; width1 is serial.
            // The iterator joins all callbacks before the backing borrow ends.
            unsafe {
                slots.with_slot(index, |bpack| {
                    let j0 = s * plan.strip_cols;
                    let nc = plan.strip_cols.min(plan.n - j0);
                    let c_base = cptr.get();
                    let mut pc = 0;
                    while pc < plan.k {
                        let kc = KC.min(plan.k - pc);
                        super::pack_b_half(widen, b, bpack, plan.n, pc, kc, j0, nc);
                        let first = pc == 0;
                        for ip in 0..plan.m_panels {
                            let i0 = ip * MR;
                            let mr = MR.min(plan.m - i0);
                            let apanel = &packed[ip * plan.k * MR + pc * MR
                                ..ip * plan.k * MR + pc * MR + kc * MR];
                            let mut jr = 0;
                            let mut jp = 0;
                            while jr < nc {
                                let nr = NR.min(nc - jr);
                                // Only this kc-prefix was written by this pack;
                                // unused fixed-KC padding remains MaybeUninit.
                                let bpanel = bpack[jp * KC * NR..].as_ptr().cast::<f32>();
                                super::micro_6x16(
                                    apanel.as_ptr(),
                                    bpanel,
                                    c_base.add(i0 * plan.n + j0 + jr),
                                    plan.n,
                                    kc,
                                    mr,
                                    nr,
                                    first,
                                );
                                jr += NR;
                                jp += 1;
                            }
                        }
                        pc += KC;
                    }
                })
            };
        });
        failure.finish()
    }
}

#[cfg(test)]
#[path = "half_workspace_tests.rs"]
mod tests;
