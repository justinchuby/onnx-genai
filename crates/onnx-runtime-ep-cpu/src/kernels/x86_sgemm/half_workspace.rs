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

use onnx_runtime_ep_api::{EpError, Result, WorkspaceLayout, WorkspaceView};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use rayon::prelude::*;

use super::{HalfFormat, KC, MR, NR};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::scoped_scratch::{DispatchFailure, ScratchSlots};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotIndexing {
    Serial,
    Task,
    Worker,
}

/// Only immutable geometry; no allocator, grant, or payload owner.
pub(crate) struct Plan {
    format: HalfFormat,
    m: usize,
    k: usize,
    n: usize,
    workers: usize,
    m_panels: usize,
    strip_cols: usize,
    strip_count: usize,
    indexing: SlotIndexing,
    slots: usize,
    panel_width: usize,
    panel_elements: usize,
    wide_elements: usize,
    layout: WorkspaceLayout<2>,
}
impl Plan {
    pub(crate) fn new(format: HalfFormat, m: usize, k: usize, n: usize) -> Result<Self> {
        // Empty work must not create the lazily initialized global pool.
        let workers = if m == 0 || k == 0 || n == 0 {
            0
        } else {
            rayon::current_num_threads()
        };
        Self::with_workers(format, m, k, n, workers)
    }

    fn with_workers(
        format: HalfFormat,
        m: usize,
        k: usize,
        n: usize,
        workers: usize,
    ) -> Result<Self> {
        let fail = || {
            EpError::KernelFailed(format!(
                "half GEBP [{m}, {k}] x [{k}, {n}] with {workers} workers exceeds addressable matrix/panel capacity; reduce dimensions or worker count"
            ))
        };
        Layout::array::<f32>(m.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?;
        if m == 0 || k == 0 || n == 0 {
            return Ok(Self {
                format,
                m,
                k,
                n,
                workers: 0,
                m_panels: 0,
                strip_cols: 0,
                strip_count: 0,
                indexing: SlotIndexing::Serial,
                slots: 0,
                panel_width: 0,
                panel_elements: 0,
                wide_elements: 0,
                layout: WorkspaceLayout::EMPTY,
            });
        }
        if workers == 0 {
            return Err(EpError::KernelFailed(format!(
                "half GEBP [{m}, {k}] x [{k}, {n}] requires a positive execution pool width; reprepare inside a valid Rayon pool"
            )));
        }
        let wide_elements = m.checked_mul(k).ok_or_else(fail)?;
        Layout::array::<u16>(wide_elements).map_err(|_| fail())?;
        Layout::array::<u16>(k.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?;
        let m_panels = m.div_ceil(MR);
        let packed_elements = m_panels
            .checked_mul(k)
            .and_then(|v| v.checked_mul(MR))
            .ok_or_else(fail)?;
        let n_panels = n.div_ceil(NR);
        let target_tasks = workers.saturating_mul(8).max(1);
        let panels_per_strip = n_panels.div_ceil(target_tasks).clamp(1, 16);
        let strip_cols = panels_per_strip * NR;
        let strip_count = n.div_ceil(strip_cols);
        let (indexing, slots) = if workers == 1 {
            (SlotIndexing::Serial, 1)
        } else if strip_count < workers {
            (SlotIndexing::Task, strip_count)
        } else {
            (SlotIndexing::Worker, workers)
        };
        // Keep the original fixed KC stride, including unused depth padding.
        let panel_width = KC * panels_per_strip * NR;
        let panel_elements = panel_width.checked_mul(slots).ok_or_else(fail)?;
        let layout = WorkspaceLayout::new([
            Layout::array::<f32>(packed_elements).map_err(|_| fail())?,
            Layout::array::<f32>(wide_elements.max(panel_elements)).map_err(|_| fail())?,
        ])?;
        Ok(Self {
            format,
            m,
            k,
            n,
            workers,
            m_panels,
            strip_cols,
            strip_count,
            indexing,
            slots,
            panel_width,
            panel_elements,
            wide_elements,
            layout,
        })
    }

    pub(crate) fn allocation_layout(&self) -> Layout {
        self.layout.allocation_layout()
    }

    fn validate_pool(&self) -> Result<()> {
        if self.workers == 0 {
            return Ok(());
        }
        let current = rayon::current_num_threads();
        if current != self.workers {
            return Err(EpError::KernelFailed(format!(
                "half GEBP [{}, {}] x [{}, {}] was prepared for {} workers, but current Rayon pool has {current}; reprepare and admit the complete operation in its execution pool",
                self.m, self.k, self.k, self.n, self.workers
            )));
        }
        Ok(())
    }

    fn validate_slices(&self, a: &[u16], b: &[u16], c: &[f32]) -> Result<()> {
        if c.len() != self.m * self.n {
            return Err(EpError::KernelFailed(format!(
                "half GEBP output has {} values, expected {} for [{}, {}]; bind exactly the complete output matrix",
                c.len(),
                self.m * self.n,
                self.m,
                self.n
            )));
        }
        if self.workers == 0 {
            return Ok(());
        }
        if a.len() < self.wide_elements || b.len() < self.k * self.n {
            return Err(EpError::KernelFailed(format!(
                "half GEBP [{}, {}] x [{}, {}] received A={} and B={} values; bind at least {} and {} contiguous half values before execution",
                self.m,
                self.k,
                self.k,
                self.n,
                a.len(),
                b.len(),
                self.wide_elements,
                self.k * self.n
            )));
        }
        Ok(())
    }

    /// # Safety
    /// Caller lends exclusive, live Host storage disjoint from every input,
    /// output and other lane until all blocking packing/compute callbacks join.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<BoundPlan<'p, 's>> {
        self.validate_pool()?;
        let [packed, phase] = self.layout.bind(workspace)?;
        // SAFETY: the complete checked layout proves exact, aligned, disjoint
        // regions. Caller provides the exclusive lifetime. No values are read.
        let raw = |region: WorkspaceView| unsafe {
            if region.bytes() == 0 {
                &mut [][..]
            } else {
                std::slice::from_raw_parts_mut(
                    region.ptr().0.cast::<MaybeUninit<f32>>(),
                    region.bytes() / 4,
                )
            }
        };
        Ok(BoundPlan {
            plan: self,
            packed: raw(packed),
            phase: raw(phase),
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
        if a.len() < self.plan.wide_elements {
            return Err(EpError::KernelFailed(format!(
                "half GEBP A packing received {} values, expected at least {}; bind the complete input before packing",
                a.len(),
                self.plan.wide_elements
            )));
        }
        if self.plan.workers == 0 {
            return Ok(PreparedA {
                packed: &[],
                panels: &mut [],
            });
        }
        {
            let wide = &mut self.phase[..self.plan.wide_elements];
            super::widen_half(self.plan.format, &a[..self.plan.wide_elements], wide);
            // SAFETY: the canonical widener writes every destination element.
            let wide =
                unsafe { std::slice::from_raw_parts(wide.as_ptr().cast::<f32>(), wide.len()) };
            super::pack_a_uninit(wide, self.packed, self.plan.m, self.plan.k);
        }
        // SAFETY: pack_a_uninit writes all real AND padded MR rows. The wide
        // borrow above ended, so panel writes cannot alias a live wide slice.
        let packed = unsafe {
            std::slice::from_raw_parts(self.packed.as_ptr().cast::<f32>(), self.packed.len())
        };
        Ok(PreparedA {
            packed,
            panels: &mut self.phase[..self.plan.panel_elements],
        })
    }

    /// # Safety
    /// Caller must have established AVX2 + FMA availability. The private tile
    /// route carries that capability; this backend does not probe or fall back.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    pub(crate) unsafe fn run(&mut self, a: &[u16], b: &[u16], c: &mut [f32]) -> Result<()> {
        self.plan.validate_pool()?;
        self.plan.validate_slices(a, b, c)?;
        let plan = self.plan;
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
        let widen = super::select_half_widen(plan.format);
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
