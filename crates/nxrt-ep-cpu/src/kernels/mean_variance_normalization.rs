//! MeanVarianceNormalization-29 with address-refined, whole-call staging.

use super::{norm_ops::NormAcc, typed_workspace::TypedWorkspace};
use crate::{
    dispatch_float,
    dtype::{
        NumericElem, byte_ranges_overlap, to_dense_into, validate_f32_widen_input,
        validate_host_output, write_dense,
    },
};
use nxrt_ep_ops::arithmetic::ComputeDomain;
use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceExecutionPreparation, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
    mean_variance_normalization as mvn,
};
use nxrt_ir::{DataType, Node};

pub struct MeanVarianceNormalizationFactory;
impl KernelFactory for MeanVarianceNormalizationFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(MeanVarianceNormalization(mvn::Attributes::parse(
            node,
        )?)))
    }
}
struct MeanVarianceNormalization(mvn::Attributes);
struct Geometry {
    layout: mvn::Layout,
    dtype: DataType,
    count: usize,
    full: WorkspaceRequirement,
}
impl MeanVarianceNormalization {
    fn geometry(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<Geometry> {
        let fail = |why: String| EpError::KernelFailed(format!("{}: {why}", mvn::OP));
        let ([x], [y]) = (inputs, outputs) else {
            return Err(fail(format!(
                "expected one present X and one Y, got {} inputs and {} outputs",
                inputs.len(),
                outputs.len()
            )));
        };
        if !x.present || !mvn::DTYPES.contains(&x.dtype) {
            return Err(fail(format!(
                "X must be a present floating tensor, got present={} dtype {:?}",
                x.present, x.dtype
            )));
        }
        match y {
            OutputMetadata::Tensor { dtype, shape }
                if *dtype == x.dtype && shape.as_ref() == x.shape => {}
            OutputMetadata::Unresolved { dtype } if *dtype == x.dtype => {}
            _ => {
                return Err(fail(format!(
                    "Y {y:?} must match X dtype {:?} and complete shape {:?}; bind a matching output",
                    x.dtype, x.shape
                )));
            }
        }
        let count = x
            .shape
            .iter()
            .rev()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or_else(|| {
                fail(format!(
                    "X shape {:?} overflows dense indexing; reduce dimensions",
                    x.shape
                ))
            })?;
        let full = dispatch_float!(x.dtype,mvn::OP,T=>Ok(TypedWorkspace::<T,1>::new(mvn::OP,[("X/Y snapshot",count)])?.requirement()))?;
        Ok(Geometry {
            layout: self.0.layout(x.shape)?,
            dtype: x.dtype,
            count,
            full,
        })
    }
    fn direct(x: &TensorView, y: &TensorMut, bytes: usize) -> Result<bool> {
        validate_f32_widen_input(mvn::OP, x).map_err(|error| {
            EpError::KernelFailed(format!(
                "{}: invalid X view: {error}; bind valid floating Host-accessible storage",
                mvn::OP
            ))
        })?;
        validate_host_output(mvn::OP, y)?;
        let range = |name: &str,
                     base: usize,
                     offset: usize,
                     contiguous: bool|
         -> Result<Option<std::ops::Range<usize>>> {
            let start = base.checked_add(offset).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{}: {name} element origin wraps; bind valid Host storage",
                    mvn::OP
                ))
            })?;
            if !contiguous {
                return Ok(None);
            }
            let end=start.checked_add(bytes).ok_or_else(||EpError::KernelFailed(format!("{}: {name} address range wraps; bind valid Host storage for the complete tensor",mvn::OP)))?;
            Ok(Some(start..end))
        };
        let x = range("X", x.data.0 as usize, x.byte_offset, x.is_contiguous())?;
        let y = range("Y", y.data.0 as usize, y.byte_offset, y.is_contiguous())?;
        Ok(matches!((x,y),(Some(x),Some(y)) if x.start==y.start || !byte_ranges_overlap(&x,&y)))
    }
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let metadata = inputs
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, x.shape, !x.is_absent()))
            .collect::<smallvec::SmallVec<[_; 1]>>();
        let facts = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<smallvec::SmallVec<[_; 1]>>();
        let geometry = self.geometry(&metadata, &facts)?;
        let direct = Self::direct(
            &inputs[0],
            &outputs[0],
            geometry.full.capacity.minimum() as usize,
        )?;
        if geometry.count == 0 {
            return Ok(());
        }
        dispatch_float!(geometry.dtype,mvn::OP,T=>self.run_typed::<T>(&inputs[0],&mut outputs[0],&geometry,direct,workspace))
    }
    fn run_typed<T: NumericElem + Default + Send + Sync>(
        &self,
        x: &TensorView,
        y: &mut TensorMut,
        geometry: &Geometry,
        direct: bool,
        workspace: Option<WorkspaceView>,
    ) -> Result<()>
    where
        T::Acc: NormAcc,
    {
        if direct {
            // SAFETY: validated contiguous Host views are either disjoint or
            // exact-inplace. Every group completes its statistics before any
            // of its unique coordinates is overwritten; groups are disjoint.
            unsafe {
                normalize::<T>(
                    x.data_ptr::<T>(),
                    y.data_ptr_mut::<T>(),
                    &geometry.layout,
                    self.0.epsilon,
                )
            };
            return Ok(());
        }
        let plan = TypedWorkspace::<T, 1>::new(mvn::OP, [("X/Y snapshot", geometry.count)])?;
        // SAFETY: the synchronous executor lends exclusive live Host backing,
        // disjoint from all tensors. Complete binding validation comes first.
        unsafe {
            plan.with_buffers(workspace, |[snapshot]| {
                to_dense_into::<T>(mvn::OP, x, snapshot)?;
                let pointer = snapshot.as_mut_ptr();
                normalize::<T>(
                    pointer.cast_const(),
                    pointer,
                    &geometry.layout,
                    self.0.epsilon,
                );
                write_dense::<T>(y, snapshot)
            })
        }
    }
}
impl Kernel for MeanVarianceNormalization {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let geometry = self.geometry(inputs, outputs)?;
        Ok(if geometry.count == 0 {
            WorkspacePreparation::Ready(WorkspaceRequirement::NONE)
        } else {
            WorkspacePreparation::Deferred
        })
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        _cached: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let geometry = self.geometry(metadata, facts)?;
        if let ([x], [y]) = (inputs, outputs) {
            if x.dtype != geometry.dtype
                || y.dtype != geometry.dtype
                || x.shape != metadata[0].shape
                || y.shape != metadata[0].shape
                || x.is_absent()
                || y.is_absent()
            {
                return Err(EpError::KernelFailed(format!(
                    "{}: actual X/Y shapes {:?}/{:?} and dtypes {:?}/{:?} differ from planned dtype {:?} shape {:?}; refresh metadata for the actual bindings",
                    mvn::OP,
                    x.shape,
                    y.shape,
                    x.dtype,
                    y.dtype,
                    geometry.dtype,
                    metadata[0].shape
                )));
            }
            let direct = Self::direct(x, y, geometry.full.capacity.minimum() as usize)?;
            if geometry.count == 0 || direct {
                return Ok(WorkspaceExecutionPreparation::Ready(
                    WorkspaceRequirement::NONE,
                ));
            }
        }
        // Without complete actual views, neither contiguity nor alias safety
        // is proven. Retain the complete conservative snapshot bound.
        Ok(WorkspaceExecutionPreparation::Ready(
            if geometry.count == 0 {
                WorkspaceRequirement::NONE
            } else {
                geometry.full
            },
        ))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

/// # Safety
/// `layout` describes complete valid dense T storage at both pointers; Host
/// backing remains live and writable for Y. Ranges are disjoint or origins
/// identical, and layout partitions coordinates into disjoint reduction groups.
unsafe fn normalize<T: NumericElem + Send + Sync>(
    x_ptr: *const T,
    y_ptr: *mut T,
    layout: &mvn::Layout,
    epsilon: f32,
) where
    T::Acc: NormAcc,
{
    if layout.groups == 0 || layout.width == 0 {
        return;
    }
    let use_simd = crate::task_runtime::caller_has_standard_fp_mode();
    #[cfg(not(miri))]
    let total_elems = layout.groups.saturating_mul(layout.width);

    if let Some((first_red, rest_red)) = layout.reduced.split_first()
        && first_red.stride == 1
    {
        let inner_len = first_red.extent;
        let outer_segs = layout.width / inner_len;
        let run_group = move |group: usize| {
            let base = mvn::offset(group, &layout.kept);
            // SAFETY: caller guarantees `x_ptr` and `y_ptr` cover every dense index
            // in this group, and groups partition coordinates disjointly.
            unsafe {
                normalize_contiguous_group::<T>(
                    x_ptr,
                    y_ptr,
                    base,
                    inner_len,
                    outer_segs,
                    rest_red,
                    layout.width,
                    epsilon,
                    use_simd,
                );
            }
        };

        #[cfg(not(miri))]
        if layout.groups >= 2 && total_elems >= MIN_PARALLEL_MVN_ELEMENTS && use_simd {
            let group_bytes = layout.width.saturating_mul(size_of::<T>()).max(1);
            let min_groups = (MVN_TILE_BYTES / group_bytes).clamp(1, layout.groups);
            if layout.groups / min_groups >= 2 {
                let x_sync = crate::strided::SyncConstPtr(x_ptr);
                let y_sync = crate::strided::SyncMutPtr(y_ptr);
                crate::task_runtime::for_each_range(layout.groups, min_groups, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let xp = x_sync.as_ptr();
                    let yp = y_sync.as_ptr();
                    for group in start..end {
                        let base = mvn::offset(group, &layout.kept);
                        // SAFETY: disjoint group ranges across threads; `x_sync`/`y_sync`
                        // outlive the synchronous `for_each_range` barrier.
                        unsafe {
                            normalize_contiguous_group::<T>(
                                xp,
                                yp,
                                base,
                                inner_len,
                                outer_segs,
                                rest_red,
                                layout.width,
                                epsilon,
                                use_simd,
                            );
                        }
                    }
                });
                return;
            }
        }

        for group in 0..layout.groups {
            run_group(group);
        }
        return;
    }

    if let Some((first_kept, rest_kept)) = layout.kept.split_first()
        && first_kept.stride == 1
    {
        let col_extent = first_kept.extent;
        let outer_groups = layout.groups / col_extent;
        #[cfg(not(miri))]
        {
            let tiles_per_og = col_extent.div_ceil(COL_TILE);
            let total_tiles = outer_groups * tiles_per_og;
            if total_tiles >= 2 && total_elems >= MIN_PARALLEL_MVN_ELEMENTS && use_simd {
            let tile_bytes = layout
                .width
                .saturating_mul(col_extent.min(COL_TILE))
                .saturating_mul(size_of::<T>())
                .max(1);
            let min_tiles = (MVN_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let x_sync = crate::strided::SyncConstPtr(x_ptr);
                let y_sync = crate::strided::SyncMutPtr(y_ptr);
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let xp = x_sync.as_ptr();
                    let yp = y_sync.as_ptr();
                    for tile_idx in start..end {
                        let og = tile_idx / tiles_per_og;
                        let col = (tile_idx % tiles_per_og) * COL_TILE;
                        let w = (col_extent - col).min(COL_TILE);
                        let og_base = mvn::offset(og, rest_kept) + col;
                        // SAFETY: `(og, col..col+w)` tiles partition all dense coordinates
                        // disjointly across threads.
                        unsafe {
                            normalize_strided_tile::<T>(
                                xp,
                                yp,
                                og_base,
                                w,
                                &layout.reduced,
                                layout.width,
                                epsilon,
                                use_simd,
                            );
                        }
                    }
                });
                return;
            }
        }
        }

        for og in 0..outer_groups {
            let og_base = mvn::offset(og, rest_kept);
            let mut col = 0;
            while col < col_extent {
                let w = (col_extent - col).min(COL_TILE);
                // SAFETY: caller guarantees `x_ptr` and `y_ptr` cover all dense coordinates.
                unsafe {
                    normalize_strided_tile::<T>(
                        x_ptr,
                        y_ptr,
                        og_base + col,
                        w,
                        &layout.reduced,
                        layout.width,
                        epsilon,
                        use_simd,
                    );
                }
                col += w;
            }
        }
        return;
    }

    // Degenerate single-element / scalar group (`width == 1`, `groups == 1`).
    let epsilon = T::Acc::from_f32(epsilon);
    for group in 0..layout.groups {
        let base = mvn::offset(group, &layout.kept);
        let index = |i| base + mvn::offset(i, &layout.reduced);
        // SAFETY: each index denotes one in-bounds dense element.
        let load = |i| unsafe { x_ptr.add(index(i)).read_unaligned() }.to_acc();
        let mut sum = T::Acc::default();
        for i in 0..layout.width {
            sum = sum.c_add(load(i));
        }
        let mean = sum.c_div_usize(layout.width);
        let mut squared = T::Acc::default();
        for i in 0..layout.width {
            let delta = load(i).c_sub(mean);
            squared = squared.c_add(delta.c_mul(delta));
        }
        let denominator = squared.c_div_usize(layout.width).sqrt().c_add(epsilon);
        for i in 0..layout.width {
            let offset = index(i);
            let value = T::from_acc(load(i).c_sub(mean).c_div(denominator));
            // SAFETY: same dense bounds as the load above.
            unsafe { y_ptr.add(offset).write_unaligned(value) };
        }
    }
}

#[cfg(not(miri))]
const MIN_PARALLEL_MVN_ELEMENTS: usize = 16 * 1024;
#[cfg(not(miri))]
const MVN_TILE_BYTES: usize = 32 * 1024;
const COL_TILE: usize = 128;

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_norm_scalar_f32(
        xp: *const f32,
        yp: *mut f32,
        n: usize,
        mean: f32,
        denom: f32,
    ) {
        let mv = _mm256_set1_ps(mean);
        let dv = _mm256_set1_ps(denom);
        let mut i = 0;
        // SAFETY: unaligned loads/stores within `0..n`; exact-inplace (`xp == yp`) safe.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(xp.add(i));
                _mm256_storeu_ps(yp.add(i), _mm256_div_ps(_mm256_sub_ps(v, mv), dv));
                i += 8;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - mean) / denom);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_norm_scalar_f64(
        xp: *const f64,
        yp: *mut f64,
        n: usize,
        mean: f64,
        denom: f64,
    ) {
        let mv = _mm256_set1_pd(mean);
        let dv = _mm256_set1_pd(denom);
        let mut i = 0;
        // SAFETY: unaligned loads/stores within `0..n`; exact-inplace (`xp == yp`) safe.
        unsafe {
            while i + 4 <= n {
                let v = _mm256_loadu_pd(xp.add(i));
                _mm256_storeu_pd(yp.add(i), _mm256_div_pd(_mm256_sub_pd(v, mv), dv));
                i += 4;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - mean) / denom);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_sum_f32(acc: &mut [f32], xp: *const f32) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mut i = 0;
        // SAFETY: `acc` and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 8 <= n {
                let a = _mm256_loadu_ps(ap.add(i));
                let v = _mm256_loadu_ps(xp.add(i));
                _mm256_storeu_ps(ap.add(i), _mm256_add_ps(a, v));
                i += 8;
            }
            while i < n {
                *ap.add(i) += xp.add(i).read_unaligned();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_sq_f32(acc: &mut [f32], xp: *const f32, means: &[f32]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mp = means.as_ptr();
        let mut i = 0;
        // SAFETY: `acc`, `means`, and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 8 <= n {
                let a = _mm256_loadu_ps(ap.add(i));
                let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(mp.add(i)));
                _mm256_storeu_ps(ap.add(i), _mm256_add_ps(a, _mm256_mul_ps(d, d)));
                i += 8;
            }
            while i < n {
                let d = xp.add(i).read_unaligned() - *mp.add(i);
                *ap.add(i) += d * d;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_norm_vec_f32(
        xp: *const f32,
        yp: *mut f32,
        means: &[f32],
        denoms: &[f32],
    ) {
        let n = means.len();
        let mp = means.as_ptr();
        let dp = denoms.as_ptr();
        let mut i = 0;
        // SAFETY: `means`, `denoms`, `xp..xp+n`, `yp..yp+n` cover `n` elements.
        unsafe {
            while i + 8 <= n {
                let d = _mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), _mm256_loadu_ps(mp.add(i)));
                let q = _mm256_div_ps(d, _mm256_loadu_ps(dp.add(i)));
                _mm256_storeu_ps(yp.add(i), q);
                i += 8;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - *mp.add(i)) / *dp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_sum_f64(acc: &mut [f64], xp: *const f64) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mut i = 0;
        // SAFETY: `acc` and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 4 <= n {
                let a = _mm256_loadu_pd(ap.add(i));
                let v = _mm256_loadu_pd(xp.add(i));
                _mm256_storeu_pd(ap.add(i), _mm256_add_pd(a, v));
                i += 4;
            }
            while i < n {
                *ap.add(i) += xp.add(i).read_unaligned();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_sq_f64(acc: &mut [f64], xp: *const f64, means: &[f64]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mp = means.as_ptr();
        let mut i = 0;
        // SAFETY: `acc`, `means`, and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 4 <= n {
                let a = _mm256_loadu_pd(ap.add(i));
                let d = _mm256_sub_pd(_mm256_loadu_pd(xp.add(i)), _mm256_loadu_pd(mp.add(i)));
                _mm256_storeu_pd(ap.add(i), _mm256_add_pd(a, _mm256_mul_pd(d, d)));
                i += 4;
            }
            while i < n {
                let d = xp.add(i).read_unaligned() - *mp.add(i);
                *ap.add(i) += d * d;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn write_norm_vec_f64(
        xp: *const f64,
        yp: *mut f64,
        means: &[f64],
        denoms: &[f64],
    ) {
        let n = means.len();
        let mp = means.as_ptr();
        let dp = denoms.as_ptr();
        let mut i = 0;
        // SAFETY: `means`, `denoms`, `xp..xp+n`, `yp..yp+n` cover `n` elements.
        unsafe {
            while i + 4 <= n {
                let d = _mm256_sub_pd(_mm256_loadu_pd(xp.add(i)), _mm256_loadu_pd(mp.add(i)));
                let q = _mm256_div_pd(d, _mm256_loadu_pd(dp.add(i)));
                _mm256_storeu_pd(yp.add(i), q);
                i += 4;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - *mp.add(i)) / *dp.add(i));
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn write_norm_scalar_f32(
        xp: *const f32,
        yp: *mut f32,
        n: usize,
        mean: f32,
        denom: f32,
    ) {
        let mv = vdupq_n_f32(mean);
        let dv = vdupq_n_f32(denom);
        let mut i = 0;
        // SAFETY: unaligned NEON loads/stores within `0..n`; exact-inplace safe.
        unsafe {
            while i + 4 <= n {
                let v = vld1q_f32(xp.add(i));
                vst1q_f32(yp.add(i), vdivq_f32(vsubq_f32(v, mv), dv));
                i += 4;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - mean) / denom);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn write_norm_scalar_f64(
        xp: *const f64,
        yp: *mut f64,
        n: usize,
        mean: f64,
        denom: f64,
    ) {
        let mv = vdupq_n_f64(mean);
        let dv = vdupq_n_f64(denom);
        let mut i = 0;
        // SAFETY: unaligned NEON loads/stores within `0..n`; exact-inplace safe.
        unsafe {
            while i + 2 <= n {
                let v = vld1q_f64(xp.add(i));
                vst1q_f64(yp.add(i), vdivq_f64(vsubq_f64(v, mv), dv));
                i += 2;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - mean) / denom);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_sum_f32(acc: &mut [f32], xp: *const f32) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mut i = 0;
        // SAFETY: `acc` and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 4 <= n {
                let a = vld1q_f32(ap.add(i));
                let v = vld1q_f32(xp.add(i));
                vst1q_f32(ap.add(i), vaddq_f32(a, v));
                i += 4;
            }
            while i < n {
                *ap.add(i) += xp.add(i).read_unaligned();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_sq_f32(acc: &mut [f32], xp: *const f32, means: &[f32]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mp = means.as_ptr();
        let mut i = 0;
        // SAFETY: `acc`, `means`, and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 4 <= n {
                let a = vld1q_f32(ap.add(i));
                let d = vsubq_f32(vld1q_f32(xp.add(i)), vld1q_f32(mp.add(i)));
                vst1q_f32(ap.add(i), vaddq_f32(a, vmulq_f32(d, d)));
                i += 4;
            }
            while i < n {
                let d = xp.add(i).read_unaligned() - *mp.add(i);
                *ap.add(i) += d * d;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn write_norm_vec_f32(
        xp: *const f32,
        yp: *mut f32,
        means: &[f32],
        denoms: &[f32],
    ) {
        let n = means.len();
        let mp = means.as_ptr();
        let dp = denoms.as_ptr();
        let mut i = 0;
        // SAFETY: `means`, `denoms`, `xp..xp+n`, `yp..yp+n` cover `n` elements.
        unsafe {
            while i + 4 <= n {
                let d = vsubq_f32(vld1q_f32(xp.add(i)), vld1q_f32(mp.add(i)));
                let q = vdivq_f32(d, vld1q_f32(dp.add(i)));
                vst1q_f32(yp.add(i), q);
                i += 4;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - *mp.add(i)) / *dp.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_sum_f64(acc: &mut [f64], xp: *const f64) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mut i = 0;
        // SAFETY: `acc` and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 2 <= n {
                let a = vld1q_f64(ap.add(i));
                let v = vld1q_f64(xp.add(i));
                vst1q_f64(ap.add(i), vaddq_f64(a, v));
                i += 2;
            }
            while i < n {
                *ap.add(i) += xp.add(i).read_unaligned();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_sq_f64(acc: &mut [f64], xp: *const f64, means: &[f64]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let mp = means.as_ptr();
        let mut i = 0;
        // SAFETY: `acc`, `means`, and `xp..xp+n` cover `n` elements.
        unsafe {
            while i + 2 <= n {
                let a = vld1q_f64(ap.add(i));
                let d = vsubq_f64(vld1q_f64(xp.add(i)), vld1q_f64(mp.add(i)));
                vst1q_f64(ap.add(i), vaddq_f64(a, vmulq_f64(d, d)));
                i += 2;
            }
            while i < n {
                let d = xp.add(i).read_unaligned() - *mp.add(i);
                *ap.add(i) += d * d;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn write_norm_vec_f64(
        xp: *const f64,
        yp: *mut f64,
        means: &[f64],
        denoms: &[f64],
    ) {
        let n = means.len();
        let mp = means.as_ptr();
        let dp = denoms.as_ptr();
        let mut i = 0;
        // SAFETY: `means`, `denoms`, `xp..xp+n`, `yp..yp+n` cover `n` elements.
        unsafe {
            while i + 2 <= n {
                let d = vsubq_f64(vld1q_f64(xp.add(i)), vld1q_f64(mp.add(i)));
                let q = vdivq_f64(d, vld1q_f64(dp.add(i)));
                vst1q_f64(yp.add(i), q);
                i += 2;
            }
            while i < n {
                let v = xp.add(i).read_unaligned();
                yp.add(i).write_unaligned((v - *mp.add(i)) / *dp.add(i));
                i += 1;
            }
        }
    }
}

/// Normalize one group whose innermost reduced run has `stride == 1`.
///
/// # Safety
/// Every coordinate `base + mvn::offset(seg, rest_red) + k` (`seg < outer_segs`,
/// `k < inner_len`) must be in-bounds for both `x_ptr` and `y_ptr`.
#[allow(clippy::too_many_arguments)]
unsafe fn normalize_contiguous_group<T: NumericElem>(
    x_ptr: *const T,
    y_ptr: *mut T,
    base: usize,
    inner_len: usize,
    outer_segs: usize,
    rest_red: &[mvn::AxisRun],
    width: usize,
    epsilon: f32,
    use_simd: bool,
) where
    T::Acc: NormAcc,
{
    let epsilon = T::Acc::from_f32(epsilon);
    let mut sum = T::Acc::default();
    for seg in 0..outer_segs {
        let seg_base = base + mvn::offset(seg, rest_red);
        for k in 0..inner_len {
            // SAFETY: caller guarantees coordinate is within dense storage.
            let v = unsafe { x_ptr.add(seg_base + k).read_unaligned() }.to_acc();
            sum = sum.c_add(v);
        }
    }
    let mean = sum.c_div_usize(width);

    let mut squared = T::Acc::default();
    for seg in 0..outer_segs {
        let seg_base = base + mvn::offset(seg, rest_red);
        for k in 0..inner_len {
            // SAFETY: caller guarantees coordinate is within dense storage.
            let v = unsafe { x_ptr.add(seg_base + k).read_unaligned() }.to_acc();
            let delta = v.c_sub(mean);
            squared = squared.c_add(delta.c_mul(delta));
        }
    }
    let denominator = squared.c_div_usize(width).sqrt().c_add(epsilon);

    let _ = use_simd;
    for seg in 0..outer_segs {
        let seg_base = base + mvn::offset(seg, rest_red);
        match T::DTYPE {
            DataType::Float32 => {
                // SAFETY: `T::DTYPE == Float32` guarantees `T` and `T::Acc` are both `f32`.
                let xp = unsafe { x_ptr.add(seg_base) }.cast::<f32>();
                let yp = unsafe { y_ptr.add(seg_base) }.cast::<f32>();
                let m = unsafe { std::ptr::from_ref(&mean).cast::<f32>().read() };
                let d = unsafe { std::ptr::from_ref(&denominator).cast::<f32>().read() };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && inner_len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::write_norm_scalar_f32(xp, yp, inner_len, m, d) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && inner_len >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::write_norm_scalar_f32(xp, yp, inner_len, m, d) };
                    continue;
                }
                for k in 0..inner_len {
                    unsafe {
                        let v = xp.add(k).read_unaligned();
                        yp.add(k).write_unaligned((v - m) / d);
                    }
                }
            }
            DataType::Float64 => {
                // SAFETY: `T::DTYPE == Float64` implies `T` is `f64` and `T::Acc` is `f64`.
                let xp = unsafe { x_ptr.add(seg_base) }.cast::<f64>();
                let yp = unsafe { y_ptr.add(seg_base) }.cast::<f64>();
                // SAFETY: `T::DTYPE == Float64` guarantees `T::Acc` has identical layout to `f64`.
                let m = unsafe { std::ptr::from_ref(&mean).cast::<f64>().read() };
                let d = unsafe { std::ptr::from_ref(&denominator).cast::<f64>().read() };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && inner_len >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::write_norm_scalar_f64(xp, yp, inner_len, m, d) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && inner_len >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::write_norm_scalar_f64(xp, yp, inner_len, m, d) };
                    continue;
                }
                for k in 0..inner_len {
                    unsafe {
                        let v = xp.add(k).read_unaligned();
                        yp.add(k).write_unaligned((v - m) / d);
                    }
                }
            }
            _ => {
                for k in 0..inner_len {
                    // SAFETY: caller guarantees coordinate is within dense storage.
                    unsafe {
                        let v = x_ptr.add(seg_base + k).read_unaligned().to_acc();
                        y_ptr
                            .add(seg_base + k)
                            .write_unaligned(T::from_acc(v.c_sub(mean).c_div(denominator)));
                    }
                }
            }
        }
    }
}

/// Normalize a contiguous tile of `w <= COL_TILE` adjacent kept groups whose
/// innermost kept run has `stride == 1`.
///
/// # Safety
/// Every coordinate `tile_base + mvn::offset(i, reduced) + j` (`i < width`,
/// `j < w`) must be in-bounds for both `x_ptr` and `y_ptr`.
#[allow(clippy::too_many_arguments)]
unsafe fn normalize_strided_tile<T: NumericElem>(
    x_ptr: *const T,
    y_ptr: *mut T,
    tile_base: usize,
    w: usize,
    reduced: &[mvn::AxisRun],
    width: usize,
    epsilon: f32,
    use_simd: bool,
) where
    T::Acc: NormAcc,
{
    debug_assert!(w <= COL_TILE);
    let _ = use_simd;
    match T::DTYPE {
        DataType::Float32 => {
            let xp = x_ptr.cast::<f32>();
            let yp = y_ptr.cast::<f32>();
            let mut sums = [0.0f32; COL_TILE];
            let sums_s = &mut sums[..w];
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                let rp = unsafe { xp.add(row) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::acc_sum_f32(sums_s, rp) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && w >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::acc_sum_f32(sums_s, rp) };
                    continue;
                }
                for (j, s) in sums_s.iter_mut().enumerate() {
                    *s += unsafe { rp.add(j).read_unaligned() };
                }
            }
            let width_f32 = width as f32;
            let mut means = [0.0f32; COL_TILE];
            let means_s = &mut means[..w];
            for (m, &s) in means_s.iter_mut().zip(sums_s.iter()) {
                *m = s / width_f32;
            }
            let mut sq = [0.0f32; COL_TILE];
            let sq_s = &mut sq[..w];
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                let rp = unsafe { xp.add(row) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::acc_sq_f32(sq_s, rp, means_s) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && w >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::acc_sq_f32(sq_s, rp, means_s) };
                    continue;
                }
                for j in 0..w {
                    let d = unsafe { rp.add(j).read_unaligned() } - means_s[j];
                    sq_s[j] += d * d;
                }
            }
            let mut denoms = [0.0f32; COL_TILE];
            let denoms_s = &mut denoms[..w];
            for (d, &s) in denoms_s.iter_mut().zip(sq_s.iter()) {
                *d = (s / width_f32).sqrt() + epsilon;
            }
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                let rp = unsafe { xp.add(row) };
                let wp = unsafe { yp.add(row) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::write_norm_vec_f32(rp, wp, means_s, denoms_s) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && w >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::write_norm_vec_f32(rp, wp, means_s, denoms_s) };
                    continue;
                }
                for j in 0..w {
                    unsafe {
                        let v = rp.add(j).read_unaligned();
                        wp.add(j).write_unaligned((v - means_s[j]) / denoms_s[j]);
                    }
                }
            }
        }
        DataType::Float64 => {
            let xp = x_ptr.cast::<f64>();
            let yp = y_ptr.cast::<f64>();
            let eps = f64::from(epsilon);
            let mut sums = [0.0f64; COL_TILE];
            let sums_s = &mut sums[..w];
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                let rp = unsafe { xp.add(row) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && w >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::acc_sum_f64(sums_s, rp) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && w >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::acc_sum_f64(sums_s, rp) };
                    continue;
                }
                for (j, s) in sums_s.iter_mut().enumerate() {
                    *s += unsafe { rp.add(j).read_unaligned() };
                }
            }
            let width_f64 = width as f64;
            let mut means = [0.0f64; COL_TILE];
            let means_s = &mut means[..w];
            for (m, &s) in means_s.iter_mut().zip(sums_s.iter()) {
                *m = s / width_f64;
            }
            let mut sq = [0.0f64; COL_TILE];
            let sq_s = &mut sq[..w];
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                let rp = unsafe { xp.add(row) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && w >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::acc_sq_f64(sq_s, rp, means_s) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && w >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::acc_sq_f64(sq_s, rp, means_s) };
                    continue;
                }
                for j in 0..w {
                    let d = unsafe { rp.add(j).read_unaligned() } - means_s[j];
                    sq_s[j] += d * d;
                }
            }
            let mut denoms = [0.0f64; COL_TILE];
            let denoms_s = &mut denoms[..w];
            for (d, &s) in denoms_s.iter_mut().zip(sq_s.iter()) {
                *d = (s / width_f64).sqrt() + eps;
            }
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                let rp = unsafe { xp.add(row) };
                let wp = unsafe { yp.add(row) };
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if use_simd && w >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                    unsafe { simd_avx2::write_norm_vec_f64(rp, wp, means_s, denoms_s) };
                    continue;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if use_simd && w >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                    unsafe { simd_neon::write_norm_vec_f64(rp, wp, means_s, denoms_s) };
                    continue;
                }
                for j in 0..w {
                    unsafe {
                        let v = rp.add(j).read_unaligned();
                        wp.add(j).write_unaligned((v - means_s[j]) / denoms_s[j]);
                    }
                }
            }
        }
        _ => {
            let eps = T::Acc::from_f32(epsilon);
            let mut sums = [T::Acc::default(); COL_TILE];
            let sums_s = &mut sums[..w];
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                for (j, s) in sums_s.iter_mut().enumerate() {
                    let v = unsafe { x_ptr.add(row + j).read_unaligned() }.to_acc();
                    *s = s.c_add(v);
                }
            }
            let mut means = [T::Acc::default(); COL_TILE];
            let means_s = &mut means[..w];
            for (m, &s) in means_s.iter_mut().zip(sums_s.iter()) {
                *m = s.c_div_usize(width);
            }
            let mut sq = [T::Acc::default(); COL_TILE];
            let sq_s = &mut sq[..w];
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                for j in 0..w {
                    let v = unsafe { x_ptr.add(row + j).read_unaligned() }.to_acc();
                    let d = v.c_sub(means_s[j]);
                    sq_s[j] = sq_s[j].c_add(d.c_mul(d));
                }
            }
            let mut denoms = [T::Acc::default(); COL_TILE];
            let denoms_s = &mut denoms[..w];
            for (d, &s) in denoms_s.iter_mut().zip(sq_s.iter()) {
                *d = s.c_div_usize(width).sqrt().c_add(eps);
            }
            for i in 0..width {
                let row = tile_base + mvn::offset(i, reduced);
                for j in 0..w {
                    unsafe {
                        let v = x_ptr.add(row + j).read_unaligned().to_acc();
                        y_ptr
                            .add(row + j)
                            .write_unaligned(T::from_acc(v.c_sub(means_s[j]).c_div(denoms_s[j])));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
