//! One operation lane for sequential dense half tiles and optional fallbacks.
use super::half_workspace::{BoundTile, TilePlan};
use super::*;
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
    if !a.is_contiguous() || !b.is_contiguous() {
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

pub(crate) struct OperationPlan {
    tile: Option<TilePlan>,
    layout: WorkspaceLayout<1>,
}
impl OperationPlan {
    pub(crate) const EMPTY: Self = Self {
        tile: None,
        layout: WorkspaceLayout::EMPTY,
    };
    pub(crate) fn dense(
        a: &TensorView,
        b: &TensorView,
        geom: &MatMulGeometry,
        backend: CpuBackend,
    ) -> Result<Self> {
        if geom.result_len == 0 || geom.k == 0 {
            return Ok(Self::empty());
        }
        let DenseSelection::Half(format) = select_dense(a, b, geom, backend) else {
            return Ok(Self::empty());
        };
        Self::tile(format, geom)
    }
    pub(crate) fn projection(
        a: &TensorView,
        b: &TensorView,
        geom: &MatMulGeometry,
        backend: CpuBackend,
        decode: DecodeRoutes,
        constant_rescue: bool,
    ) -> Result<Self> {
        if geom.result_len == 0 || geom.k == 0 {
            return Ok(Self::empty());
        }
        // F32/mixed projections cannot use same-half panels. Avoid even ISA
        // or experimental-config queries on their workspace preparation path.
        if half_storage_format(a.dtype, b.dtype).is_none() {
            return Ok(Self::EMPTY);
        }
        let decode_enabled = !matches!(decode, DecodeRoutes::None);
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if decode_enabled && x86_decode_format(a, b, geom).is_some() {
            return Ok(Self::empty());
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
            return Ok(Self::empty());
        }
        let _ = (decode_enabled, decode, constant_rescue);
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if constant_rescue
            && a.dtype == DataType::Float16
            && b.dtype == DataType::Float16
            && a.is_contiguous()
            && !b.is_contiguous()
            && geom.m >= 2
        {
            return Self::tile(HalfFormat::F16, geom);
        }
        Self::dense(a, b, geom, backend)
    }
    fn empty() -> Self {
        Self {
            tile: None,
            layout: WorkspaceLayout::EMPTY,
        }
    }
    fn tile(format: HalfFormat, geom: &MatMulGeometry) -> Result<Self> {
        let tile = TilePlan::new(format, geom.m, geom.k, geom.n)?;
        let layout = WorkspaceLayout::new([tile.allocation_layout()])?;
        Ok(Self {
            tile: Some(tile),
            layout,
        })
    }
    pub(crate) fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: CapacityRange::exact(self.layout.bytes() as u64),
            alignment: self.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }
    /// # Safety
    /// The complete Host lane is exclusively live and disjoint from all input,
    /// output and other scratch storage until all bound runs have joined.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        workspace: Option<WorkspaceView>,
    ) -> Result<Option<BoundTile<'p, 's>>> {
        let [region] = self.layout.bind(workspace)?;
        self.tile
            .as_ref()
            .map(|tile| {
                // SAFETY: the outer checked layout supplies an exact aligned region
                // (including a zero-sized lane for native routes) from caller's loan.
                unsafe { tile.bind(Some(region)) }
            })
            .transpose()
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
        && b.is_contiguous()
        && k.checked_mul(n) == Some(b.numel())
        && a.numel() == k
}
