//! One prepared f32 tile. Native packed NN borrows caller-owned operation storage;
//! other backends and M1 GEMV retain their existing direct, zero-panel routes.
use super::*;
use crate::kernels::decoded_projection::ProjectionScratch;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use onnx_runtime_ep_api::WorkspaceView;
use std::alloc::Layout;

pub(in crate::kernels) enum Scheduling {
    Parallel,
    Serial,
}

pub(in crate::kernels) struct Plan {
    backend: CpuBackend,
    m: usize,
    k: usize,
    n: usize,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    native: Option<x86_sgemm::DensePlan>,
}
impl Plan {
    pub(in crate::kernels) fn optional(
        backend: CpuBackend,
        m: usize,
        k: usize,
        n: usize,
        scheduling: Scheduling,
    ) -> Result<Option<Self>> {
        for (name, count) in [
            ("A", m.checked_mul(k)),
            ("B", k.checked_mul(n)),
            ("C", m.checked_mul(n)),
        ] {
            if m == 0 || n == 0 {
                break;
            }
            let count = count.ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "dense GEMM {name} [{m}, {k}, {n}] overflows; reduce matrix dimensions"
                ))
            })?;
            Layout::array::<f32>(count).map_err(|_|EpError::KernelFailed(format!("dense GEMM {name} [{m}, {k}, {n}] exceeds f32 addressability; reduce matrix dimensions")))?;
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let native = if m > 0 && k > 0 && n > 0 && backend == CpuBackend::SimdX86 {
            if !crate::backend::has_simd_x86() {
                return Err(EpError::KernelFailed(
                    "dense GEMM selected SimdX86 without AVX2/FMA; choose an available CPU backend"
                        .into(),
                ));
            }
            // M1's original GEMV does not pack either operand.
            if m > 1 {
                let Some(plan) = x86_sgemm::DensePlan::optional(
                    m,
                    k,
                    n,
                    matches!(scheduling, Scheduling::Parallel),
                )?
                else {
                    return Ok(None);
                };
                Some(plan)
            } else {
                None
            }
        } else {
            None
        };
        let _ = scheduling;
        Ok(Some(Self {
            backend,
            m,
            k,
            n,
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            native,
        }))
    }
    /// Retain executable portable arithmetic if optional native packing cannot
    /// be represented. Invalid matrix geometry/configuration still propagates.
    pub(in crate::kernels) fn tiered(
        backend: CpuBackend,
        m: usize,
        k: usize,
        n: usize,
        scheduling: Scheduling,
    ) -> Result<Self> {
        match Self::optional(backend, m, k, n, scheduling)? {
            Some(plan) => Ok(plan),
            None => Self::optional(CpuBackend::Generic, m, k, n, Scheduling::Serial)?.ok_or_else(||
                EpError::KernelFailed("portable dense GEMM unexpectedly requires packing; fix the zero-panel capability before executing".into())),
        }
    }
    pub(in crate::kernels) fn run_available(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        scratch: &mut ProjectionScratch<'_>,
    ) -> Result<()> {
        if self.region().size() <= scratch.capacity_bytes() {
            self.run(a, b, c, scratch)
        } else {
            self.validate(a, b, c)?;
            gemm_with_backend(CpuBackend::Generic, a, b, c, self.m, self.k, self.n)
        }
    }
    fn validate(&self, a: &[f32], b: &[f32], c: &[f32]) -> Result<()> {
        if a.len() < self.m * self.k || b.len() < self.k * self.n || c.len() != self.m * self.n {
            return Err(EpError::KernelFailed(format!(
                "dense GEMM [{}, {}] x [{}, {}] received A={} B={} C={}; bind complete matching matrices before execution",
                self.m,
                self.k,
                self.k,
                self.n,
                a.len(),
                b.len(),
                c.len()
            )));
        }
        Ok(())
    }
    pub(in crate::kernels) fn region(&self) -> Layout {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(plan) = &self.native {
            return plan.allocation_layout();
        }
        Layout::new::<[f32; 0]>()
    }
    pub(in crate::kernels) fn run(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        scratch: &mut ProjectionScratch<'_>,
    ) -> Result<()> {
        if self.m == 0 || self.n == 0 {
            return Ok(());
        }
        self.validate(a, b, c)?;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if let Some(plan) = &self.native {
            let storage = scratch.byte_storage(plan.allocation_layout().size())?;
            let region = WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(storage.as_mut_ptr().cast()),
                storage.len(),
            );
            // SAFETY: the exclusive checked operation prefix is disjoint from
            // matrices. Constructor proves ISA; callbacks join in this scope.
            let mut bound = unsafe { plan.bind(Some(region)) }?;
            record_gemm(self.backend, self.m, self.k, self.n);
            return unsafe { bound.run(a, b, c) };
        }
        let _ = scratch;
        gemm_with_backend(self.backend, a, b, c, self.m, self.k, self.n)
    }
}
