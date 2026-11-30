//! The native BF16 driver's one borrowed B-transpose payload.
use std::{alloc::Layout, mem::MaybeUninit};

use onnx_runtime_ep_api::{EpError, Result, WorkspaceLayout, WorkspaceView};
use rayon::prelude::*;

pub(crate) struct Plan {
    m: usize,
    k: usize,
    n: usize,
    layout: WorkspaceLayout<1>,
}
impl Plan {
    pub(crate) fn new(m: usize, k: usize, n: usize) -> Result<Self> {
        let fail = || {
            EpError::KernelFailed(format!(
                "native BF16 MatMul [{m}, {k}] x [{k}, {n}] exceeds addressable matrix storage; reduce the matrix dimensions"
            ))
        };
        Layout::array::<f32>(m.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?;
        let transpose = if m == 0 || n == 0 || k == 0 {
            Layout::new::<[u16; 0]>()
        } else {
            Layout::array::<u16>(m.checked_mul(k).ok_or_else(fail)?).map_err(|_| fail())?;
            Layout::array::<u16>(k.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?
        };
        Ok(Self {
            m,
            k,
            n,
            layout: WorkspaceLayout::new([transpose])?,
        })
    }
    pub(crate) fn allocation_layout(&self) -> Layout {
        Layout::from_size_align(self.layout.bytes(), self.layout.alignment())
            .expect("checked native BF16 transpose layout")
    }
    /// # Safety
    /// Caller lends complete exclusive Host backing, disjoint from every live
    /// input/output, until all blocking transpose and compute callbacks join.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<BoundPlan<'p, 's>> {
        let [region] = self.layout.bind(workspace)?;
        let len = region.bytes() / 2;
        let ptr = if len == 0 {
            std::ptr::NonNull::<MaybeUninit<u16>>::dangling().as_ptr()
        } else {
            region.ptr().0.cast::<MaybeUninit<u16>>()
        };
        // SAFETY: full layout binding established alignment and length; the
        // caller proves the exclusive lifetime. No initialized u16 is read yet.
        let transpose = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        Ok(BoundPlan {
            plan: self,
            transpose,
        })
    }
    fn validate_slices(&self, a: &[u16], b: &[u16], c: &[f32]) -> Result<()> {
        let Self { m, k, n, .. } = *self;
        if c.len() != m * n {
            return Err(EpError::KernelFailed(format!(
                "native BF16 MatMul output has {} values, expected {m}*{n}={}; supply the complete result buffer",
                c.len(),
                m * n
            )));
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        if a.len() < m * k || b.len() < k * n {
            return Err(EpError::KernelFailed(format!(
                "native BF16 MatMul [{m}, {k}] x [{k}, {n}] received A={} and B={} values; supply at least {} and {} contiguous BF16 values",
                a.len(),
                b.len(),
                m * k,
                k * n
            )));
        }
        Ok(())
    }
}

pub(crate) struct BoundPlan<'p, 's> {
    plan: &'p Plan,
    transpose: &'s mut [MaybeUninit<u16>],
}
impl BoundPlan<'_, '_> {
    fn transpose(&mut self, b: &[u16]) -> Result<&[u16]> {
        let Plan { m, k, n, .. } = *self.plan;
        if m == 0 || n == 0 || k == 0 {
            return Ok(&[]);
        }
        if b.len() < k * n {
            return Err(EpError::KernelFailed(format!(
                "native BF16 transpose B has {} values, expected at least {k}*{n}={}; supply the complete contiguous matrix",
                b.len(),
                k * n
            )));
        }
        // The original destination-row grid writes every raw bit pattern.
        // There is no preclear and no initialization of unused offered capacity.
        self.transpose
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(j, dst)| {
                for (p, value) in dst.iter_mut().enumerate() {
                    value.write(b[p * n + j]);
                }
            });
        // SAFETY: every destination element was written above and Rayon joined.
        Ok(unsafe { std::slice::from_raw_parts(self.transpose.as_ptr().cast(), k * n) })
    }

    /// # Safety
    /// Caller must have detected AVX-512 BF16, BW and F on this CPU. Geometry
    /// and complete source/output bounds are checked before payload writes.
    #[cfg(target_arch = "x86_64")]
    pub(crate) unsafe fn run(&mut self, a: &[u16], b: &[u16], c: &mut [f32]) -> Result<()> {
        self.plan.validate_slices(a, b, c)?;
        let Plan { m, k, n, .. } = *self.plan;
        if m == 0 || n == 0 {
            return Ok(());
        }
        if k == 0 {
            c.fill(0.0);
            return Ok(());
        }
        let b_t = self.transpose(b)?;
        // min(m, MC) retains the original row grid and keeps its product within
        // the already checked complete output extent even for a single row.
        c.par_chunks_mut(m.min(super::MC) * n)
            .enumerate()
            .for_each(|(blk, c_blk)| {
                let i0 = blk * super::MC;
                let rows = c_blk.len() / n;
                let a_blk = &a[i0 * k..i0 * k + rows * k];
                // SAFETY: caller established ISA support; checked extents cover
                // this unchanged native microkernel invocation.
                unsafe { super::gemm_block(a_blk, b_t, c_blk, rows, k, n) };
            });
        Ok(())
    }
}

#[cfg(test)]
#[path = "workspace_tests.rs"]
mod tests;
