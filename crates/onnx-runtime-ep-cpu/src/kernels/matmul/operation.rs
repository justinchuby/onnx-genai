//! One borrowed operation capability for sequential half or f32 matrix tiles.
use super::half_workspace::{BoundTile, TilePlan};
use super::*;
use crate::kernels::decoded_projection::ProjectionScratch;
use onnx_runtime_ep_api::{CapacityRange, WorkspaceLayout, WorkspaceRequirement, WorkspaceView};

pub(super) enum DenseSelection {
    NotHalf,
    Widened,
    Half(HalfFormat),
}
pub(super) fn select_dense(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
    backend: CpuBackend,
) -> DenseSelection {
    let Some(format) = half_storage_format(a.dtype, b.dtype) else {
        return DenseSelection::NotHalf;
    };
    if !a.is_contiguous()
        || !b.is_contiguous()
        || (geom.result_len != 0
            && geom.k != 0
            && (!half_source::aligned_host(a) || !half_source::aligned_host(b)))
    {
        return DenseSelection::NotHalf;
    }
    if widened_sgemm_beats_half_gemm(format, geom, backend) {
        return DenseSelection::Widened;
    }
    DenseSelection::Half(format)
}

/// This describes which decode entry points the caller actually executes.
/// The matrix gate applies only to Apple's projection helper; x86's shared
/// helper admits promoted vector inputs too.
pub(crate) enum DecodeRoutes {
    None,
    RowsOrVectors,
    MatricesOnly,
}

enum Route {
    Bypass,
    Half(TilePlan),
    F32(dense_workspace::Plan),
}

pub(crate) struct OperationPlan {
    route: Route,
    minimum: WorkspaceLayout<1>,
    preferred: WorkspaceLayout<1>,
}
/// A dispatch's exclusive phase, never an allocation or an implicit owning
/// fallback. Half and f32 borrows cannot coexist in the same storage.
pub(crate) struct BoundOperation<'p, 's> {
    route: BoundRoute<'p, 's>,
    bytes: usize,
}
enum BoundRoute<'p, 's> {
    Bypass,
    Half(BoundTile<'p, 's>),
    F32 {
        plan: &'p dense_workspace::Plan,
        scratch: ProjectionScratch<'s>,
    },
}
impl<'p, 's> BoundOperation<'p, 's> {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    pub(crate) fn half_tile(&mut self) -> Option<&mut BoundTile<'p, 's>> {
        match &mut self.route {
            BoundRoute::Half(tile) => Some(tile),
            _ => None,
        }
    }
    pub(crate) fn run_f32(&mut self, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<()> {
        match &mut self.route {
            BoundRoute::F32 {plan, scratch} => plan.run_available(a,b,c,scratch),
            _ => Err(EpError::KernelFailed("MatMul reached dense f32 compute with a half/decode-only capability; prepare the matching operation route and its complete workspace before reading payloads".into())),
        }
    }
}
impl OperationPlan {
    pub(crate) const EMPTY: Self = Self {
        route: Route::Bypass,
        minimum: WorkspaceLayout::EMPTY,
        preferred: WorkspaceLayout::EMPTY,
    };
    pub(crate) fn f32(geom: &MatMulGeometry, backend: CpuBackend) -> Result<Self> {
        if geom.result_len == 0 || geom.k == 0 {
            return Ok(Self::EMPTY);
        }
        let plan = dense_workspace::Plan::tiered(
            backend,
            geom.m,
            geom.k,
            geom.n,
            dense_workspace::Scheduling::Parallel,
        )?;
        let preferred = if plan.region().size() == 0 {
            WorkspaceLayout::EMPTY
        } else {
            WorkspaceLayout::new([plan.region()])?
        };
        Ok(Self {
            route: Route::F32(plan),
            minimum: WorkspaceLayout::EMPTY,
            preferred,
        })
    }
    pub(crate) fn f32_shapes(a: &[usize], b: &[usize], backend: CpuBackend) -> Result<Self> {
        Self::f32(&matmul_geometry_from_shapes(a, b)?, backend)
    }
    pub(crate) fn dense(
        a: &TensorView,
        b: &TensorView,
        geom: &MatMulGeometry,
        backend: CpuBackend,
    ) -> Result<Self> {
        if geom.result_len == 0 || geom.k == 0 {
            return Ok(Self::EMPTY);
        }
        let DenseSelection::Half(format) = select_dense(a, b, geom, backend) else {
            return Self::f32(geom, backend);
        };
        Self::tile(format, geom)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn projection(
        a: &TensorView,
        b: &TensorView,
        geom: &MatMulGeometry,
        backend: CpuBackend,
        decode: DecodeRoutes,
        constant_rescue: bool,
        direct_output: bool,
    ) -> Result<Self> {
        if geom.result_len == 0 || geom.k == 0 {
            return Ok(Self::EMPTY);
        }
        // F32/mixed projections cannot use same-half panels. Resolve only
        // their f32 route, without querying unused half ISA/crossover settings.
        if half_storage_format(a.dtype, b.dtype).is_none() {
            return Self::f32(geom, backend);
        }
        let decode_enabled = !matches!(decode, DecodeRoutes::None);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if decode_enabled && x86_decode_format(a, b, geom).is_some() {
            return Ok(Self::EMPTY);
        }
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if decode_enabled
            && backend == CpuBackend::Accelerate
            && geom.m == 1
            && numel(&geom.batch_shape) <= 1
            && geom.b_promoted_rank == 2
            && (!matches!(decode, DecodeRoutes::MatricesOnly)
                || (a.shape.len() >= 2 && b.shape.len() == 2))
            && apple_decode_metadata(a, b, geom.k, geom.n)
        {
            return Ok(Self::EMPTY);
        }
        if direct_output {
            return Self::f32(geom, backend);
        }
        let _ = (decode_enabled, decode, constant_rescue);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if constant_rescue
            && a.dtype == DataType::Float16
            && b.dtype == DataType::Float16
            && a.is_contiguous()
            && half_source::aligned_host(a)
            && half_source::aligned_host(b)
            && !b.is_contiguous()
            && geom.m >= 2
        {
            return Self::tile(HalfFormat::F16, geom);
        }
        Self::dense(a, b, geom, backend)
    }
    fn tile(format: HalfFormat, geom: &MatMulGeometry) -> Result<Self> {
        let tile = TilePlan::new(format, geom.m, geom.k, geom.n)?;
        let layout = WorkspaceLayout::new([tile.allocation_layout()])?;
        Ok(Self {
            route: Route::Half(tile),
            minimum: layout,
            preferred: layout,
        })
    }
    pub(crate) fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: CapacityRange::new(
                self.minimum.bytes() as u64,
                self.preferred.bytes() as u64,
            )
            .expect("preferred operation phase includes minimum"),
            alignment: self.minimum.alignment().max(self.preferred.alignment()),
            ..WorkspaceRequirement::NONE
        }
    }
    /// # Safety
    /// The complete Host lane is exclusively live and disjoint from all input,
    /// output and other scratch storage until all bound runs have joined.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<BoundOperation<'p, 's>> {
        // Optional packing is usable only when the entire preferred layout
        // binds. Capacity alone cannot prove pointer alignment. A valid minimum
        // offer remains executable when the preferred layout is unavailable.
        let preferred = if workspace.map_or(0, |view| view.bytes()) >= self.preferred.bytes() {
            self.preferred.bind(workspace).ok()
        } else {
            // Minimum-capacity execution is normal, not an error path. Avoid
            // constructing a rejected preferred-capacity diagnostic each call.
            None
        };
        let (layout, [region]) = if let Some(regions) = preferred {
            (self.preferred, regions)
        } else {
            (self.minimum, self.minimum.bind(workspace)?)
        };
        let bytes = layout.bytes();
        match &self.route {
            Route::Bypass => Ok(BoundOperation {
                route: BoundRoute::Bypass,
                bytes,
            }),
            Route::Half(tile) => {
                // SAFETY: caller lends the complete checked aligned phase.
                unsafe { tile.bind(Some(region)) }.map(|tile| BoundOperation {
                    route: BoundRoute::Half(tile),
                    bytes,
                })
            }
            Route::F32(plan) => {
                // SAFETY: caller lends the complete checked exclusive phase.
                let [scratch] = unsafe {
                    ProjectionScratch::bind_layout("MatMul f32 phase", layout, workspace)
                }?;
                Ok(BoundOperation {
                    route: BoundRoute::F32 { plan, scratch },
                    bytes,
                })
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(super) fn x86_decode_format(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
) -> Option<HalfFormat> {
    if geom.result_len == 0
        || geom.m != 1
        || numel(&geom.batch_shape) > 1
        || geom.b_promoted_rank != 2
        || !b.is_contiguous()
        || !half_source::aligned_host(b)
        || b.numel() != geom.k.saturating_mul(geom.n)
        || !half_decode_gemv_enabled()
    {
        return None;
    }
    let format = half_storage_format(a.dtype, b.dtype)?;
    half_gemv::simd_available(format).then_some(format)
}
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(super) fn apple_decode_metadata(a: &TensorView, b: &TensorView, k: usize, n: usize) -> bool {
    b.dtype == DataType::Float16
        && half_source::aligned_host(b)
        && b.is_contiguous()
        && k.checked_mul(n) == Some(b.numel())
        && a.numel() == k
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ep_api::DevicePtrMut;
    use std::alloc::Layout;

    #[test]
    fn bound_operation_records_the_tier_that_actually_binds() {
        let geom = matmul_geometry_from_shapes(&[2, 3], &[3, 2]).unwrap();
        let dense = dense_workspace::Plan::tiered(
            CpuBackend::Generic,
            geom.m,
            geom.k,
            geom.n,
            dense_workspace::Scheduling::Serial,
        )
        .unwrap();
        // An architecture-independent fixture makes optional alignment stricter
        // than the minimum, as an optional native packing layout may require.
        let plan = OperationPlan {
            route: Route::F32(dense),
            minimum: WorkspaceLayout::EMPTY,
            preferred: WorkspaceLayout::new([Layout::from_size_align(64, 64).unwrap()]).unwrap(),
        };
        let mut storage = [0xA5u128; 16];
        let base = storage.as_mut_ptr().cast::<u8>();
        let offset = base.align_offset(64);
        // SAFETY: 256 bytes leave the aligned 64-byte region and its shifted
        // counterpart wholly inside this exclusively borrowed allocation.
        let aligned = unsafe { base.add(offset) };
        let shifted = unsafe { aligned.add(4) };
        for (offer, expected_bytes) in [
            (None, 0),
            (
                Some(WorkspaceView::new(DevicePtrMut(aligned.cast()), 63)),
                0,
            ),
            (
                Some(WorkspaceView::new(DevicePtrMut(shifted.cast()), 64)),
                0,
            ),
            (
                Some(WorkspaceView::new(DevicePtrMut(aligned.cast()), 64)),
                64,
            ),
        ] {
            // SAFETY: each offered span is live and disjoint from all matrices;
            // every bound execution ends before the next exclusive loan.
            let mut bound = unsafe { plan.bind(offer) }.unwrap();
            assert_eq!(bound.bytes(), expected_bytes);
            let mut output = [93.; 4];
            bound
                .run_f32(
                    &[1., 2., 3., 4., 5., 6.],
                    &[1., 0., 0., 1., 1., 1.],
                    &mut output,
                )
                .unwrap();
            assert_eq!(output, [4., 5., 10., 11.]);
        }
        assert_eq!(
            storage, [0xA5u128; 16],
            "generic arithmetic never uses optional packing"
        );
    }

    #[test]
    fn required_half_lane_still_rejects_missing_short_and_misaligned_offers() {
        let geom = matmul_geometry_from_shapes(&[2, 3], &[3, 2]).unwrap();
        let plan = OperationPlan::tile(HalfFormat::F16, &geom).unwrap();
        let bytes = plan.requirement().capacity.minimum() as usize;
        assert!(bytes > 0);
        let mut storage = vec![0xA5u128; bytes.div_ceil(16) + 8];
        let base = storage.as_mut_ptr().cast::<u8>();
        let offset = base.align_offset(plan.minimum.alignment());
        // SAFETY: the allocation contains the complete aligned required lane.
        let aligned = unsafe { base.add(offset) };
        for offer in [
            None,
            Some(WorkspaceView::new(DevicePtrMut(aligned.cast()), bytes - 1)),
            Some(WorkspaceView::new(
                DevicePtrMut(unsafe { aligned.add(1) }.cast()),
                bytes,
            )),
        ] {
            // SAFETY: offered backing is live and exclusive; failure must not
            // read or initialize any of its payload.
            assert!(unsafe { plan.bind(offer) }.is_err());
        }
        assert!(storage.iter().all(|&word| word == 0xA5));
        // SAFETY: this final offer satisfies the required capacity/alignment.
        let bound = unsafe {
            plan.bind(Some(WorkspaceView::new(
                DevicePtrMut(aligned.cast()),
                bytes,
            )))
        }
        .unwrap();
        assert_eq!(bound.bytes(), bytes);
    }
}
