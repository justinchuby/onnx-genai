//! Borrowed packed-A and bounded B slots for fused block-quantized GEBP.
use super::packing_workspace::{PackingPlan, PackingStorage};
#[cfg(target_arch = "x86_64")]
use super::{BlockQuantWeight, KC, MR, NR, packing_workspace::SlotIndexing};
#[cfg(target_arch = "x86_64")]
use crate::scoped_scratch::{DispatchFailure, ScratchSlots};
use onnx_runtime_ep_api::{EpError, Result, WorkspaceView};
#[cfg(target_arch = "x86_64")]
use rayon::prelude::*;
use std::{alloc::Layout, mem::MaybeUninit};

pub(crate) struct Plan {
    packing: PackingPlan,
}
impl Plan {
    pub(crate) fn new(m: usize, k: usize, n: usize) -> Result<Self> {
        Ok(Self {
            packing: PackingPlan::new("quant GEBP", m, k, n, 0)?,
        })
    }
    pub(crate) fn allocation_layout(&self) -> Layout {
        self.packing.allocation_layout()
    }
    fn validate(&self, a: &[f32], bias: Option<&[f32]>, c: &[f32]) -> Result<()> {
        let p = &self.packing;
        if c.len() != p.m * p.n
            || (p.workers != 0 && a.len() < p.wide_elements)
            || bias.is_some_and(|b| b.len() < p.n)
        {
            return Err(EpError::KernelFailed(format!(
                "quant GEBP [{}, {}] x [{}, {}] needs complete A/output and at least {} bias values, received A={}, output={}, bias={:?}; bind matching validated operands before packing",
                p.m,
                p.k,
                p.k,
                p.n,
                p.n,
                a.len(),
                c.len(),
                bias.map(<[f32]>::len)
            )));
        }
        Ok(())
    }
    /// # Safety
    /// Caller exclusively lends complete live Host backing disjoint from all
    /// inputs and output until every blocking callback and bound value retire.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<BoundPlan<'p, 's>> {
        // SAFETY: caller lends the complete exclusive operation region.
        let storage = unsafe { self.packing.bind(workspace) }?;
        Ok(BoundPlan {
            plan: self,
            storage,
        })
    }
}

pub(crate) struct BoundPlan<'p, 's> {
    plan: &'p Plan,
    storage: PackingStorage<'s>,
}
impl BoundPlan<'_, '_> {
    fn prepare_a(&mut self, a: &[f32]) -> Result<(&[f32], &mut [MaybeUninit<f32>])> {
        let p = &self.plan.packing;
        if a.len() < p.wide_elements {
            return Err(EpError::KernelFailed(format!(
                "quant GEBP A packing needs {} values, received {}; bind the complete activation matrix",
                p.wide_elements,
                a.len()
            )));
        }
        if p.workers == 0 {
            return Ok((&[], &mut []));
        }
        super::pack_a_uninit(a, self.storage.packed, p.m, p.k);
        // SAFETY: the canonical packer writes every real and padded MR row.
        let packed = unsafe {
            std::slice::from_raw_parts(
                self.storage.packed.as_ptr().cast(),
                self.storage.packed.len(),
            )
        };
        Ok((packed, &mut self.storage.phase[..p.panel_elements]))
    }
    /// # Safety
    /// Caller proves AVX2/FMA, complete addressable weight/scale/zero-point
    /// geometry, and non-yielding pack readers (no nested Rayon/user callbacks
    /// while a worker slot is held). The production input proof supplies both
    /// fixed weight implementations and a direct, borrowed scale reader.
    #[cfg(target_arch = "x86_64")]
    pub(crate) unsafe fn run<W, S>(
        &mut self,
        a: &[f32],
        weight: &W,
        scale_at: S,
        bias: Option<&[f32]>,
        c: &mut [f32],
    ) -> Result<()>
    where
        W: BlockQuantWeight,
        S: Fn(usize) -> f32 + Sync,
    {
        self.plan.packing.validate_pool()?;
        self.plan.validate(a, bias, c)?;
        let owner = self.plan;
        let plan = &owner.packing;
        if plan.m == 0 || plan.n == 0 {
            return Ok(());
        }
        if plan.k == 0 {
            for (index, value) in c.iter_mut().enumerate() {
                *value = bias.map_or(0.0, |b| b[index % plan.n]);
            }
            return Ok(());
        }
        let (packed, panels) = self.prepare_a(a)?;
        let slots = ScratchSlots::new("quant GEBP B panels", panels, plan.panel_width, plan.slots)?;
        let failure = DispatchFailure::new();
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
                            "quant GEBP worker-indexed strip ran outside its prepared Rayon pool; execute the complete operation in the prepared pool".into(),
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
                        super::pack_b_quant(weight, &scale_at, bpack, pc, kc, j0, nc);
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
                    if let Some(bias) = bias {
                        let bias_strip = &bias[j0..j0 + nc];
                        for row in 0..plan.m {
                            let values = std::slice::from_raw_parts_mut(c_base.add(row * plan.n + j0), nc);
                            for (value, bias) in values.iter_mut().zip(bias_strip) {
                                *value += bias;
                            }
                        }
                    }
                })
            };
        });
        failure.finish()
    }
}

#[cfg(test)]
#[path = "quant_workspace_tests.rs"]
mod tests;
