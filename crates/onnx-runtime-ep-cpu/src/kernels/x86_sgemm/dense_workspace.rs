//! Borrowed packed-A and bounded B slots for dense NN GEBP.
use super::packing_workspace::{PackingPlan, PackingStorage};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::{KC, MR, NR, packing_workspace::SlotIndexing};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::scoped_scratch::{DispatchFailure, ScratchSlots};
use onnx_runtime_ep_api::{EpError, Result, WorkspaceView};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use rayon::prelude::*;
use std::{alloc::Layout, mem::MaybeUninit};

pub(crate) struct Plan {
    packing: PackingPlan,
}
impl Plan {
    #[cfg(test)]
    pub(crate) fn new(m: usize, k: usize, n: usize, parallel: bool) -> Result<Self> {
        let packing = if parallel {
            PackingPlan::new("dense GEBP", m, k, n, 0)?
        } else {
            PackingPlan::serial("dense GEBP serial panel", m, k, n)?
        };
        Self::from_packing(packing)
    }
    pub(crate) fn optional(m: usize, k: usize, n: usize, parallel: bool) -> Result<Option<Self>> {
        PackingPlan::optional("dense GEBP", m, k, n, parallel)?
            .map(Self::from_packing)
            .transpose()
    }
    fn from_packing(packing: PackingPlan) -> Result<Self> {
        let (m, k, n) = (packing.m, packing.k, packing.n);
        // NN addresses the full f32 B geometry, unlike a compressed reader.
        if m != 0 && k != 0 && n != 0 {
            Layout::array::<f32>(k.checked_mul(n).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "dense GEBP B [{k}, {n}] overflows; reduce dimensions"
                ))
            })?)
            .map_err(|_| {
                EpError::KernelFailed(format!(
                    "dense GEBP B [{k}, {n}] exceeds addressable f32 storage; reduce dimensions"
                ))
            })?;
        }
        Ok(Self { packing })
    }
    pub(crate) fn allocation_layout(&self) -> Layout {
        self.packing.allocation_layout()
    }
    fn validate(&self, a: &[f32], b: &[f32], c: &[f32]) -> Result<()> {
        let p = &self.packing;
        if c.len() != p.m * p.n
            || (p.workers != 0 && a.len() < p.wide_elements)
            || (p.workers != 0 && b.len() < p.k * p.n)
        {
            return Err(EpError::KernelFailed(format!(
                "dense GEBP [{}, {}] x [{}, {}] needs A={} B={} C={} values, received A={} B={} C={}; bind the matching complete matrices before packing",
                p.m,
                p.k,
                p.k,
                p.n,
                p.wide_elements,
                if p.workers == 0 { 0 } else { p.k * p.n },
                p.m * p.n,
                a.len(),
                b.len(),
                c.len()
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
                "dense GEBP A packing needs {} values, received {}; bind the complete activation matrix",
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
    /// Caller proves AVX2/FMA and the exclusive complete operation loan.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(crate) unsafe fn run(&mut self, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        self.plan.packing.validate_pool()?;
        self.plan.validate(a, b, c)?;
        let owner = self.plan;
        let plan = &owner.packing;
        if plan.m == 0 || plan.n == 0 {
            return Ok(());
        }
        if plan.k == 0 {
            c.fill(0.0);
            return Ok(());
        }
        let (packed, panels) = self.prepare_a(a)?;
        let slots = ScratchSlots::new("dense GEBP B panels", panels, plan.panel_width, plan.slots)?;
        let failure = DispatchFailure::new();
        let compute = NnStrip {
            packed,
            b,
            c: super::CPtr(c.as_mut_ptr()),
            m: plan.m,
            k: plan.k,
            n: plan.n,
            m_panels: plan.m_panels,
            strip_cols: plan.strip_cols,
        };
        // Preserve the original parallel iterator even at width=1. Slot
        // indexing changes backing ownership, never task count or grain.
        let run_strip = |s| {
            let index = match plan.indexing {
                SlotIndexing::Serial => 0,
                SlotIndexing::Task => s,
                SlotIndexing::Worker => match rayon::current_thread_index() {
                    Some(index) => index,
                    None => {
                        failure.record(Err(EpError::KernelFailed(
                            "dense GEBP worker-indexed strip ran outside its prepared Rayon pool; execute the complete operation in the prepared pool".into(),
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
                    compute.run(s, bpack);
                })
            };
        };
        if owner.packing.is_parallel() {
            (0..plan.strip_count).into_par_iter().for_each(run_strip);
        } else {
            (0..plan.strip_count).for_each(run_strip);
        }
        failure.finish()
    }
}

/// One immutable description for the existing and operation-borrowed NN
/// drivers. Per-strip storage ownership never selects a second compute recipe.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) struct NnStrip<'a> {
    pub(super) packed: &'a [f32],
    pub(super) b: &'a [f32],
    pub(super) c: super::CPtr,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) m_panels: usize,
    pub(super) strip_cols: usize,
}
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl NnStrip<'_> {
    /// # Safety
    /// AVX2/FMA and complete packed/source/output geometry are proven by the
    /// caller. Each joined task owns disjoint output columns and exclusive B
    /// panel storage; no callback nests or yields while a worker slot is held.
    pub(super) unsafe fn run(&self, s: usize, bpack: &mut [MaybeUninit<f32>]) {
        // SAFETY: the caller proves this complete strip's ISA/storage contract.
        unsafe {
            let j0 = s * self.strip_cols;
            let nc = self.strip_cols.min(self.n - j0);
            let c_base = self.c.get();
            let mut pc = 0;
            while pc < self.k {
                let kc = KC.min(self.k - pc);
                super::pack_b(self.b, bpack, self.k, self.n, pc, kc, j0, nc);
                let first = pc == 0;
                for ip in 0..self.m_panels {
                    let i0 = ip * MR;
                    let mr = MR.min(self.m - i0);
                    let apanel = &self.packed
                        [ip * self.k * MR + pc * MR..ip * self.k * MR + pc * MR + kc * MR];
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
                            c_base.add(i0 * self.n + j0 + jr),
                            self.n,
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
        }
    }
}

#[cfg(test)]
#[path = "dense_workspace_tests.rs"]
mod tests;
