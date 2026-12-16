//! One borrowed operation capability for sequential half or f32 matrix tiles.
use super::half_workspace::{BoundTile, TilePlan};
use super::*;
use crate::kernels::decoded_projection::ProjectionScratch;
use onnx_runtime_ep_api::{CapacityRange, WorkspaceLayout, WorkspaceRequirement, WorkspaceView};

pub(super) enum DenseSelection {
    NotHalf,
    Half(HalfFormat),
}
pub(super) fn select_dense(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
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
    DenseSelection::Half(format)
}

/// The noncontiguous constant-half rescue may admit a required copy after
/// attempting BNNS. It must keep a staged result until that fallback succeeds.
pub(super) fn constant_half_rescue(
    a: &TensorView,
    b: &TensorView,
    geom: &MatMulGeometry,
    constant: bool,
) -> bool {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        constant
            && a.dtype == DataType::Float16
            && b.dtype == DataType::Float16
            && a.is_contiguous()
            && !b.is_contiguous()
            && geom.m >= 2
            && half_source::aligned_host(a)
            && half_source::aligned_host(b)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (a, b, geom, constant);
        false
    }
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
        let DenseSelection::Half(format) = select_dense(a, b, geom) else {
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
        if constant_half_rescue(a, b, geom, constant_rescue) {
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

/// A caller-owned tensor or an operation-owned complete result. This choice
/// never implies an implicit allocation or caches a destination address.
pub(crate) enum ResultStorage {
    Direct(usize),
    Workspace(usize),
}
pub(crate) struct ResultPlan {
    phase: OperationPlan,
    storage: ResultStorage,
    minimum: WorkspaceLayout<2>,
    preferred: WorkspaceLayout<2>,
}
pub(crate) struct BoundResult<'p, 's> {
    phase: BoundOperation<'p, 's>,
    result: Option<ProjectionScratch<'s>>,
    len: usize,
    bytes: usize,
}
impl ResultPlan {
    pub(crate) fn new(phase: OperationPlan, storage: ResultStorage) -> Result<Self> {
        use std::alloc::Layout;
        let result = match storage {
            ResultStorage::Direct(_) => Layout::new::<[f32; 0]>(),
            ResultStorage::Workspace(len) => Layout::array::<f32>(len).map_err(|_| EpError::KernelFailed(format!(
                "matrix result of {len} f32 values exceeds addressable workspace; reduce the output shape"
            )))?,
        };
        let region = |layout: WorkspaceLayout<1>| {
            Layout::from_size_align(layout.bytes(), layout.alignment()).map_err(|_| {
                EpError::KernelFailed(
                    "matrix phase exceeds addressable workspace; reduce matrix dimensions".into(),
                )
            })
        };
        let minimum = WorkspaceLayout::new([result, region(phase.minimum)?])?;
        let preferred = region(phase.preferred)
            .and_then(|phase| WorkspaceLayout::new([result, phase]))
            .unwrap_or(minimum);
        Ok(Self {
            phase,
            storage,
            minimum,
            preferred,
        })
    }
    pub(crate) fn requirement(&self) -> WorkspaceRequirement {
        WorkspaceRequirement {
            capacity: CapacityRange::new(
                self.minimum.bytes() as u64,
                self.preferred.bytes() as u64,
            )
            .expect("preferred includes the complete result and required phase"),
            alignment: self.minimum.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }
    /// # Safety
    /// The complete Host loan is exclusive, disjoint from all tensor views and
    /// live until every blocking callback returns.
    pub(crate) unsafe fn bind<'p, 's>(
        &'p self,
        offer: Option<WorkspaceView>,
    ) -> Result<BoundResult<'p, 's>> {
        let preferred = if offer.map_or(0, |v| v.bytes()) >= self.preferred.bytes() {
            self.preferred.bind(offer).ok()
        } else {
            None
        };
        let (layout, [result, phase]) = if let Some(regions) = preferred {
            (self.preferred, regions)
        } else {
            (
                self.minimum,
                self.minimum
                    .bind(offer)
                    .map_err(|source| EpError::Backend {
                        operation: "bind complete matrix result and computation workspace",
                        source: Box::new(source),
                    })?,
            )
        };
        let len = match self.storage {
            ResultStorage::Direct(len) | ResultStorage::Workspace(len) => len,
        };
        let result = match self.storage {
            ResultStorage::Direct(_) => None,
            ResultStorage::Workspace(_) => {
                // SAFETY: the outer bind proved this result region exclusive
                // and disjoint from the simultaneously live computation phase.
                let [scratch] = unsafe {
                    ProjectionScratch::bind_layout(
                        "matrix staged result",
                        WorkspaceLayout::new([std::alloc::Layout::array::<f32>(len)
                            .expect("planned result is addressable")])?,
                        Some(result),
                    )
                }?;
                Some(scratch)
            }
        };
        // SAFETY: the outer layout lends the independent complete phase.
        let phase_bytes = phase.bytes();
        let phase = unsafe { self.phase.bind(Some(phase)) }?;
        debug_assert_eq!(
            phase.bytes(),
            phase_bytes,
            "outer result layout must bind the same complete phase tier"
        );
        Ok(BoundResult {
            phase,
            result,
            len,
            bytes: layout.bytes(),
        })
    }
}
/// Output destination handed to `BoundResult::with_output` and `MatMulNBits`.
///
/// Defers zero-initializing a `DirectUninit` buffer until the caller has
/// finished all fallible operand preparation, memory admission, and validation,
/// so errors never mutate caller output buffers while uninitialized
/// `HostAllocator` outputs stay sound.
pub(crate) enum OutputSlot<'a> {
    DirectUninit(&'a mut [std::mem::MaybeUninit<f32>]),
    Initialized(&'a mut [f32]),
}

impl<'a> OutputSlot<'a> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::DirectUninit(slice) => slice.len(),
            Self::Initialized(slice) => slice.len(),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Transitions `DirectUninit` -> `Initialized` (zeroing once) and returns
    /// `&mut [f32]`. Subsequent calls return the live slice without re-zeroing.
    #[inline]
    pub(crate) fn initialized(&mut self) -> &mut [f32] {
        if matches!(self, Self::DirectUninit(_)) {
            let Self::DirectUninit(uninit) = std::mem::replace(self, Self::Initialized(&mut []))
            else {
                unreachable!()
            };
            let len = uninit.len();
            let ptr = uninit.as_mut_ptr().cast::<f32>();
            // SAFETY: `uninit` holds `len` aligned writable `f32` slots;
            // all-zero bytes represent valid `0.0f32`.
            let slice = unsafe {
                if len != 0 {
                    std::ptr::write_bytes(ptr, 0, len);
                }
                std::slice::from_raw_parts_mut(ptr, len)
            };
            *self = Self::Initialized(slice);
        }
        match self {
            Self::Initialized(slice) => slice,
            Self::DirectUninit(_) => unreachable!(),
        }
    }
}

impl BoundResult<'_, '_> {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    /// # Safety
    /// A Direct destination must satisfy the caller's live direct-output
    /// eligibility proof, including disjointness from every borrowed source.
    /// Workspace destinations require only the exclusive loan proved at bind.
    pub(crate) unsafe fn with_output<T>(
        &mut self,
        op: &str,
        output: &mut TensorMut,
        compute: impl FnOnce(&mut OutputSlot<'_>, &mut BoundOperation<'_, '_>) -> Result<T>,
    ) -> Result<T> {
        if let Some(result) = &mut self.result {
            let values = result.zeroed_prefix(self.len)?;
            let mut slot = OutputSlot::Initialized(values);
            let value = compute(&mut slot, &mut self.phase)?;
            crate::dtype::write_dense_f32_narrow(op, output, slot.initialized())?;
            Ok(value)
        } else {
            crate::dtype::validate_host_output(op, output)?;
            if output.numel() != self.len {
                return Err(EpError::KernelFailed(format!(
                    "{op}: output element count {} does not match result length {}; bind the complete result shape",
                    output.numel(),
                    self.len
                )));
            }
            if self.len == 0 {
                let mut slot = OutputSlot::Initialized(&mut []);
                return compute(&mut slot, &mut self.phase);
            }
            let ptr = output.data_ptr_mut::<std::mem::MaybeUninit<f32>>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(EpError::KernelFailed(format!(
                    "{op}: direct Host f32 output pointer must be non-null and {}-byte aligned",
                    std::mem::align_of::<f32>()
                )));
            }
            // SAFETY: caller's live eligibility proof gives aligned contiguous
            // addressable f32 storage, with no source overlap; count is checked.
            // Defer zero-initialization via `OutputSlot::DirectUninit` so any
            // error during operand preparation leaves caller outputs untouched.
            let uninit = unsafe { std::slice::from_raw_parts_mut(ptr, self.len) };
            let mut slot = OutputSlot::DirectUninit(uninit);
            compute(&mut slot, &mut self.phase)
        }
    }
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

    #[test]
    fn bound_result_direct_output_accepts_uninitialized_buffer() {
        use std::mem::MaybeUninit;

        let geom = matmul_geometry_from_shapes(&[2, 3], &[3, 2]).unwrap();
        let phase = OperationPlan::f32(&geom, crate::backend::CpuBackend::Generic).unwrap();
        let plan = ResultPlan::new(phase, ResultStorage::Direct(4)).unwrap();
        let mut bound = unsafe { plan.bind(None) }.unwrap();

        let mut uninit = vec![MaybeUninit::<f32>::uninit(); 4];
        let shape = [2usize, 2];
        let strides = [2i64, 1];
        let mut out = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        unsafe {
            bound
                .with_output("MatMul", &mut out, |slot, _| {
                    slot.initialized().copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
                    Ok(())
                })
                .unwrap();
        }
        let got: Vec<f32> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got, vec![1.0, 2.0, 3.0, 4.0]);
    }
}
