//! Shared half-tile classification for workspace planning and execution.
//! Blocked-half panels and the native BF16 B transpose borrow this lane.
//! GEBP retains its current temporary payloads until its phase plan is bound.
use super::*;
use onnx_runtime_ep_api::WorkspaceView;
use std::alloc::Layout;

/// Private route fields prevent constructing an executable native ISA path
/// without the runtime capability checks performed by new.
pub(crate) struct TilePlan {
    route: TileRoute,
}
impl TilePlan {
    pub(crate) fn new(format: HalfFormat, m: usize, k: usize, n: usize) -> Result<Self> {
        Ok(Self {
            route: TileRoute::new(format, m, k, n)?,
        })
    }
    pub(crate) fn allocation_layout(&self) -> Layout {
        self.route.allocation_layout()
    }
    /// # Safety
    /// Caller exclusively lends the complete, aligned, disjoint lane until
    /// every blocking tile run returns and the bound value is retired.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        region: Option<WorkspaceView>,
    ) -> Result<BoundTile<'p, 's>> {
        // SAFETY: the wrapper carries the caller's complete loan unchanged.
        Ok(BoundTile {
            route: unsafe { self.route.bind(region) }?,
        })
    }
}
pub(crate) struct BoundTile<'p, 's> {
    route: BoundRoute<'p, 's>,
}
impl BoundTile<'_, '_> {
    pub(crate) fn run(&mut self, a: &[u16], b: &[u16], c: &mut [f32]) -> Result<()> {
        self.route.run(a, b, c)
    }
}

enum TileRoute {
    Blocked {
        format: HalfFormat,
        plan: half_gemm::Plan,
    },
    #[cfg(target_arch = "x86_64")]
    NativeBf16 { plan: x86_bf16::Plan },
    #[cfg(target_arch = "x86_64")]
    Gebp {
        format: HalfFormat,
        m: usize,
        k: usize,
        n: usize,
    },
}
impl TileRoute {
    fn new(format: HalfFormat, m: usize, k: usize, n: usize) -> Result<Self> {
        let fail = || {
            EpError::KernelFailed(format!(
                "half MatMul [{m}, {k}] x [{k}, {n}] exceeds contiguous matrix addressability; reduce the matrix dimensions"
            ))
        };
        Layout::array::<f32>(m.checked_mul(n).ok_or_else(fail)?).map_err(|_| fail())?;
        if m == 0 || n == 0 || k == 0 {
            return Ok(Self::Blocked {
                format,
                plan: half_gemm::Plan::new(m, k, n)?,
            });
        }
        for elements in [m.checked_mul(k), k.checked_mul(n)] {
            Layout::array::<u16>(elements.ok_or_else(fail)?).map_err(|_| fail())?;
        }
        // Preserve the original priority and short-circuited config queries.
        #[cfg(target_arch = "x86_64")]
        if format == HalfFormat::Bf16 && x86_bf16::native_available() {
            return Ok(Self::NativeBf16 {
                plan: x86_bf16::Plan::new(m, k, n)?,
            });
        }
        #[cfg(target_arch = "x86_64")]
        if half_prefill_gebp_selected(format, m, k, n) && half_prefill_gebp_enabled() {
            return Ok(Self::Gebp { format, m, k, n });
        }
        Ok(Self::Blocked {
            format,
            plan: half_gemm::Plan::new(m, k, n)?,
        })
    }
    fn allocation_layout(&self) -> Layout {
        match self {
            Self::Blocked { plan, .. } => plan.allocation_layout(),
            #[cfg(target_arch = "x86_64")]
            Self::NativeBf16 { plan } => plan.allocation_layout(),
            #[cfg(target_arch = "x86_64")]
            Self::Gebp { .. } => Layout::new::<()>(),
        }
    }
    /// # Safety
    /// The caller exclusively lends the complete nested region, disjoint from
    /// every live input, output and other workspace region, until run joins.
    unsafe fn bind<'p, 's>(&'p self, region: Option<WorkspaceView>) -> Result<BoundRoute<'p, 's>> {
        match self {
            Self::Blocked { format, plan } => {
                // SAFETY: the caller lends the complete exclusive nested lane.
                let bound = unsafe { plan.bind(region) }?;
                Ok(BoundRoute::Blocked {
                    format: *format,
                    bound,
                })
            }
            #[cfg(target_arch = "x86_64")]
            Self::NativeBf16 { plan } => {
                // SAFETY: caller lends the complete exclusive Host transpose lane.
                Ok(BoundRoute::NativeBf16 {
                    bound: unsafe { plan.bind(region) }?,
                })
            }
            #[cfg(target_arch = "x86_64")]
            Self::Gebp { format, m, k, n } => {
                require_empty_lane(region)?;
                Ok(BoundRoute::Gebp {
                    format: *format,
                    m: *m,
                    k: *k,
                    n: *n,
                })
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn require_empty_lane(region: Option<WorkspaceView>) -> Result<()> {
    if let Some(region) = region
        && region.bytes() != 0
    {
        return Err(EpError::KernelFailed(format!(
            "native half MatMul received {} blocked-panel bytes although its selected route needs none; bind the zero-sized region from the current tile plan",
            region.bytes()
        )));
    }
    Ok(())
}

enum BoundRoute<'p, 's> {
    Blocked {
        format: HalfFormat,
        bound: half_gemm::BoundPlan<'p, 's>,
    },
    #[cfg(target_arch = "x86_64")]
    NativeBf16 { bound: x86_bf16::BoundPlan<'p, 's> },
    #[cfg(target_arch = "x86_64")]
    Gebp {
        format: HalfFormat,
        m: usize,
        k: usize,
        n: usize,
    },
}
impl BoundRoute<'_, '_> {
    fn run(&mut self, a: &[u16], b: &[u16], c: &mut [f32]) -> Result<()> {
        match self {
            Self::Blocked { format, bound } => bound.run_dense(*format, a, b, c),
            #[cfg(target_arch = "x86_64")]
            Self::NativeBf16 { bound } => {
                // SAFETY: this private route is constructed only after the
                // native BF16/BW/F feature check in TileRoute::new.
                unsafe { bound.run(a, b, c) }?;
                count_half_native_bf16();
                Ok(())
            }
            #[cfg(target_arch = "x86_64")]
            Self::Gebp { format, m, k, n } => {
                validate_native_slices(*m, *k, *n, a, b, c)?;
                count_half_prefill_gebp();
                x86_sgemm::half_prefill_gebp(*format, a, b, c, *m, *k, *n);
                Ok(())
            }
        }
    }
}
#[cfg(target_arch = "x86_64")]
fn validate_native_slices(
    m: usize,
    k: usize,
    n: usize,
    a: &[u16],
    b: &[u16],
    c: &[f32],
) -> Result<()> {
    if a.len() < m * k || b.len() < k * n || c.len() != m * n {
        return Err(EpError::KernelFailed(format!(
            "native half MatMul [{m}, {k}] x [{k}, {n}] received A={}, B={}, C={} elements; bind complete contiguous inputs and exactly {} output values",
            a.len(),
            b.len(),
            c.len(),
            m * n
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn borrowed_dense_tile_refuses_short_lane_then_reuses_dirty_storage() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let (m, k, n) = (3usize, 17usize, 19usize);
                let plan = TilePlan::new(HalfFormat::F16, m, k, n).unwrap();
                assert!(matches!(&plan.route, TileRoute::Blocked { .. }));
                let bytes = plan.allocation_layout().size();
                let count = bytes / 4;
                let mut backing = vec![std::mem::MaybeUninit::<f32>::uninit(); count + 4];
                for value in &mut backing[count..] {
                    value.write(37.0);
                }
                let short = WorkspaceView::new(
                    onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                    bytes - 1,
                );
                // SAFETY: the backing allocation is exclusive; advertised capacity
                // intentionally refuses before forming typed payload slices.
                assert!(unsafe { plan.bind(Some(short)) }.is_err());
                let lane = WorkspaceView::new(
                    onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),
                    bytes,
                );
                {
                    // SAFETY: a complete exclusive lane, disjoint from matrices.
                    let mut bound = unsafe { plan.bind(Some(lane)) }.unwrap();
                    for seed in [1usize, 2, 3] {
                        let a: Vec<_> = (0..m * k)
                            .map(|index| half::f16::from_f32((index / k + seed) as f32).to_bits())
                            .collect();
                        let b: Vec<_> = (0..k * n)
                            .map(|index| {
                                half::f16::from_f32((index % n + 1) as f32 * 0.125).to_bits()
                            })
                            .collect();
                        let mut c = vec![f32::NAN; m * n];
                        bound.run(&a, &b, &mut c).unwrap();
                        for row in 0..m {
                            for col in 0..n {
                                let expected = (k * (row + seed) * (col + 1)) as f32 * 0.125;
                                assert_eq!(c[row * n + col].to_bits(), expected.to_bits());
                            }
                        }
                    }
                }
                for value in &backing[count..] {
                    assert_eq!(unsafe { value.assume_init() }, 37.0);
                }
            });
    }
}
