//! ONNX `LpNormalization` along one axis.

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation, WorkspaceView,
};
use onnx_runtime_ir::Node;

use super::typed_workspace::TypedWorkspace;
use crate::dispatch_float;
use crate::dtype::{ComputeDomain, NumericElem, to_dense_into, write_dense};

#[cfg(not(miri))]
const MIN_PARALLEL_LPNORM_ELEMENTS: usize = 16 * 1024;
#[cfg(not(miri))]
const LPNORM_TILE_BYTES: usize = 32 * 1024;
const COL_TILE: usize = 128;

trait LpAcc: ComputeDomain + PartialOrd {
    const TINY: Self;

    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
}

impl LpAcc for f32 {
    const TINY: Self = f32::MIN_POSITIVE;

    fn abs(self) -> Self {
        self.abs()
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }
}

impl LpAcc for f64 {
    const TINY: Self = f64::MIN_POSITIVE;

    fn abs(self) -> Self {
        self.abs()
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn div_scalar_f32(dst: &mut [f32], denom: f32) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let dv = _mm256_set1_ps(denom);
        let mut i = 0;
        // SAFETY: `i + 8 <= n` bounds all unaligned 256-bit loads/stores within `dst`.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(dp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_div_ps(v, dv));
                i += 8;
            }
            while i < n {
                *dp.add(i) /= denom;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn div_scalar_f64(dst: &mut [f64], denom: f64) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let dv = _mm256_set1_pd(denom);
        let mut i = 0;
        // SAFETY: `i + 4 <= n` bounds all unaligned 256-bit loads/stores within `dst`.
        unsafe {
            while i + 4 <= n {
                let v = _mm256_loadu_pd(dp.add(i));
                _mm256_storeu_pd(dp.add(i), _mm256_div_pd(v, dv));
                i += 4;
            }
            while i < n {
                *dp.add(i) /= denom;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_l1_f32(acc: &mut [f32], row: &[f32]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let sign = _mm256_set1_ps(-0.0);
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 8 <= n {
                let a = _mm256_loadu_ps(ap.add(i));
                let r = _mm256_andnot_ps(sign, _mm256_loadu_ps(rp.add(i)));
                _mm256_storeu_ps(ap.add(i), _mm256_add_ps(a, r));
                i += 8;
            }
            while i < n {
                *ap.add(i) += (*rp.add(i)).abs();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_l2_f32(acc: &mut [f32], row: &[f32]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let sign = _mm256_set1_ps(-0.0);
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 8 <= n {
                let a = _mm256_loadu_ps(ap.add(i));
                let r = _mm256_andnot_ps(sign, _mm256_loadu_ps(rp.add(i)));
                _mm256_storeu_ps(ap.add(i), _mm256_add_ps(a, _mm256_mul_ps(r, r)));
                i += 8;
            }
            while i < n {
                let v = (*rp.add(i)).abs();
                *ap.add(i) += v * v;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn div_slice_f32(dst: &mut [f32], norms: &[f32]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let np = norms.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `dst.len() == norms.len() == n`.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(dp.add(i));
                let d = _mm256_loadu_ps(np.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_div_ps(v, d));
                i += 8;
            }
            while i < n {
                *dp.add(i) /= *np.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_l1_f64(acc: &mut [f64], row: &[f64]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let sign = _mm256_set1_pd(-0.0);
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 4 <= n {
                let a = _mm256_loadu_pd(ap.add(i));
                let r = _mm256_andnot_pd(sign, _mm256_loadu_pd(rp.add(i)));
                _mm256_storeu_pd(ap.add(i), _mm256_add_pd(a, r));
                i += 4;
            }
            while i < n {
                *ap.add(i) += (*rp.add(i)).abs();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn acc_l2_f64(acc: &mut [f64], row: &[f64]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let sign = _mm256_set1_pd(-0.0);
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 4 <= n {
                let a = _mm256_loadu_pd(ap.add(i));
                let r = _mm256_andnot_pd(sign, _mm256_loadu_pd(rp.add(i)));
                _mm256_storeu_pd(ap.add(i), _mm256_add_pd(a, _mm256_mul_pd(r, r)));
                i += 4;
            }
            while i < n {
                let v = (*rp.add(i)).abs();
                *ap.add(i) += v * v;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn div_slice_f64(dst: &mut [f64], norms: &[f64]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let np = norms.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `dst.len() == norms.len() == n`.
        unsafe {
            while i + 4 <= n {
                let v = _mm256_loadu_pd(dp.add(i));
                let d = _mm256_loadu_pd(np.add(i));
                _mm256_storeu_pd(dp.add(i), _mm256_div_pd(v, d));
                i += 4;
            }
            while i < n {
                *dp.add(i) /= *np.add(i);
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn div_scalar_f32(dst: &mut [f32], denom: f32) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let dv = vdupq_n_f32(denom);
        let mut i = 0;
        // SAFETY: `i + 4 <= n` bounds all 128-bit loads/stores within `dst`.
        unsafe {
            while i + 4 <= n {
                let v = vld1q_f32(dp.add(i));
                vst1q_f32(dp.add(i), vdivq_f32(v, dv));
                i += 4;
            }
            while i < n {
                *dp.add(i) /= denom;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn div_scalar_f64(dst: &mut [f64], denom: f64) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let dv = vdupq_n_f64(denom);
        let mut i = 0;
        // SAFETY: `i + 2 <= n` bounds all 128-bit loads/stores within `dst`.
        unsafe {
            while i + 2 <= n {
                let v = vld1q_f64(dp.add(i));
                vst1q_f64(dp.add(i), vdivq_f64(v, dv));
                i += 2;
            }
            while i < n {
                *dp.add(i) /= denom;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_l1_f32(acc: &mut [f32], row: &[f32]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 4 <= n {
                let a = vld1q_f32(ap.add(i));
                let r = vabsq_f32(vld1q_f32(rp.add(i)));
                vst1q_f32(ap.add(i), vaddq_f32(a, r));
                i += 4;
            }
            while i < n {
                *ap.add(i) += (*rp.add(i)).abs();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_l2_f32(acc: &mut [f32], row: &[f32]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 4 <= n {
                let a = vld1q_f32(ap.add(i));
                let r = vabsq_f32(vld1q_f32(rp.add(i)));
                vst1q_f32(ap.add(i), vaddq_f32(a, vmulq_f32(r, r)));
                i += 4;
            }
            while i < n {
                let v = (*rp.add(i)).abs();
                *ap.add(i) += v * v;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn div_slice_f32(dst: &mut [f32], norms: &[f32]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let np = norms.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `dst.len() == norms.len() == n`.
        unsafe {
            while i + 4 <= n {
                let v = vld1q_f32(dp.add(i));
                let d = vld1q_f32(np.add(i));
                vst1q_f32(dp.add(i), vdivq_f32(v, d));
                i += 4;
            }
            while i < n {
                *dp.add(i) /= *np.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_l1_f64(acc: &mut [f64], row: &[f64]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 2 <= n {
                let a = vld1q_f64(ap.add(i));
                let r = vabsq_f64(vld1q_f64(rp.add(i)));
                vst1q_f64(ap.add(i), vaddq_f64(a, r));
                i += 2;
            }
            while i < n {
                *ap.add(i) += (*rp.add(i)).abs();
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn acc_l2_f64(acc: &mut [f64], row: &[f64]) {
        let n = acc.len();
        let ap = acc.as_mut_ptr();
        let rp = row.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `acc.len() == row.len() == n`.
        unsafe {
            while i + 2 <= n {
                let a = vld1q_f64(ap.add(i));
                let r = vabsq_f64(vld1q_f64(rp.add(i)));
                vst1q_f64(ap.add(i), vaddq_f64(a, vmulq_f64(r, r)));
                i += 2;
            }
            while i < n {
                let v = (*rp.add(i)).abs();
                *ap.add(i) += v * v;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn div_slice_f64(dst: &mut [f64], norms: &[f64]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let np = norms.as_ptr();
        let mut i = 0;
        // SAFETY: caller guarantees `dst.len() == norms.len() == n`.
        unsafe {
            while i + 2 <= n {
                let v = vld1q_f64(dp.add(i));
                let d = vld1q_f64(np.add(i));
                vst1q_f64(dp.add(i), vdivq_f64(v, d));
                i += 2;
            }
            while i < n {
                *dp.add(i) /= *np.add(i);
                i += 1;
            }
        }
    }
}

pub struct LpNormalizationFactory;

impl KernelFactory for LpNormalizationFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let p = node.attr("p").and_then(|a| a.as_int()).unwrap_or(2);
        if p != 1 && p != 2 {
            return Err(EpError::KernelFailed(format!(
                "LpNormalization: p must be 1 or 2, got {p}"
            )));
        }
        Ok(Box::new(LpNormalizationKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1),
            p: p as u8,
        }))
    }
}

pub struct LpNormalizationKernel {
    axis: i64,
    p: u8,
}

struct Geometry {
    outer: usize,
    axis_len: usize,
    inner: usize,
    count: usize,
}
impl LpNormalizationKernel {
    fn geometry(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<Geometry> {
        let fail = |why: String| EpError::KernelFailed(format!("LpNormalization: {why}"));
        let ([x], [y]) = (inputs, outputs) else {
            return Err(fail(format!(
                "expected exactly one X and one Y, got {} inputs and {} outputs",
                inputs.len(),
                outputs.len()
            )));
        };
        if !x.present || !super::FLOAT_DTYPES.contains(&x.dtype) {
            return Err(fail(format!(
                "X must be present floating storage, got present={} dtype {:?}",
                x.present, x.dtype
            )));
        }
        match y {
            OutputMetadata::Tensor { dtype, shape }
                if *dtype == x.dtype && shape.as_ref() == x.shape => {}
            OutputMetadata::Unresolved { dtype } if *dtype == x.dtype => {}
            _ => {
                return Err(fail(format!(
                    "Y {y:?} must be present and match X shape {:?} and dtype {:?}; bind a matching output",
                    x.shape, x.dtype
                )));
            }
        }
        if !matches!(self.p, 1 | 2) {
            return Err(fail(format!("p={} must be 1 or 2", self.p)));
        }
        let rank = x.shape.len();
        let axis = if self.axis < 0 {
            self.axis.checked_add(rank as i64)
        } else {
            Some(self.axis)
        }
        .filter(|&a| a >= 0 && (a as usize) < rank)
        .ok_or_else(|| {
            fail(format!(
                "axis {} out of range for rank {rank}; provide rank >= 1 and axis in [-rank, rank)",
                self.axis
            ))
        })? as usize;
        let product = |dims: &[usize]| {
            dims.iter()
                .rev()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| {
                    fail(format!(
                        "X shape {:?} overflows dense indexing; reduce dimensions",
                        x.shape
                    ))
                })
        };
        Ok(Geometry {
            outer: product(&x.shape[..axis])?,
            axis_len: x.shape[axis],
            inner: product(&x.shape[axis + 1..])?,
            count: product(x.shape)?,
        })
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
        crate::dtype::validate_f32_widen_input("LpNormalization", &inputs[0]).map_err(|e| {
            EpError::KernelFailed(format!(
                "LpNormalization: invalid X view: {e}; bind valid floating Host-accessible storage"
            ))
        })?;
        crate::dtype::validate_host_output("LpNormalization", &outputs[0])?;
        dispatch_float!(inputs[0].dtype,"LpNormalization",T => lp_normalization_typed::<T>(inputs,outputs,&geometry,self.p,workspace))
    }
}
impl Kernel for LpNormalizationKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let geometry = self.geometry(inputs, outputs)?;
        dispatch_float!(inputs[0].dtype,"LpNormalization",T => Ok(WorkspacePreparation::Ready(TypedWorkspace::<T,1>::new("LpNormalization",[("Y staging",geometry.count)])?.requirement())))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn normalize_slab_f32(slab: &mut [f32], axis_len: usize, inner: usize, p: u8, use_simd: bool) {
    debug_assert_eq!(slab.len(), axis_len * inner);
    if inner == 1 {
        let mut norm = 0.0f32;
        for &raw in slab.iter() {
            let v = raw.abs();
            norm += if p == 1 { v } else { v * v };
        }
        if p == 2 {
            norm = norm.sqrt();
        }
        if norm < f32::MIN_POSITIVE {
            norm = f32::MIN_POSITIVE;
        }
        if use_simd {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if slab.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified.
                unsafe { simd_avx2::div_scalar_f32(slab, norm) };
                return;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if slab.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON verified.
                unsafe { simd_neon::div_scalar_f32(slab, norm) };
                return;
            }
        }
        for v in slab.iter_mut() {
            *v /= norm;
        }
        return;
    }

    let mut norms = [0.0f32; COL_TILE];
    let mut col = 0;
    while col < inner {
        let w = (inner - col).min(COL_TILE);
        let tile = &mut norms[..w];
        tile.fill(0.0);
        for axis_index in 0..axis_len {
            let row = &slab[axis_index * inner + col..axis_index * inner + col + w];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if use_simd && w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified and `tile.len() == row.len() == w`.
                unsafe {
                    if p == 1 {
                        simd_avx2::acc_l1_f32(tile, row);
                    } else {
                        simd_avx2::acc_l2_f32(tile, row);
                    }
                }
                continue;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if use_simd && w >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON verified and `tile.len() == row.len() == w`.
                unsafe {
                    if p == 1 {
                        simd_neon::acc_l1_f32(tile, row);
                    } else {
                        simd_neon::acc_l2_f32(tile, row);
                    }
                }
                continue;
            }
            for (acc, &raw) in tile.iter_mut().zip(row) {
                let v = raw.abs();
                *acc += if p == 1 { v } else { v * v };
            }
        }
        for acc in tile.iter_mut() {
            if p == 2 {
                *acc = acc.sqrt();
            }
            if *acc < f32::MIN_POSITIVE {
                *acc = f32::MIN_POSITIVE;
            }
        }
        for axis_index in 0..axis_len {
            let row = &mut slab[axis_index * inner + col..axis_index * inner + col + w];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if use_simd && w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified and `row.len() == tile.len() == w`.
                unsafe { simd_avx2::div_slice_f32(row, tile) };
                continue;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if use_simd && w >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON verified and `row.len() == tile.len() == w`.
                unsafe { simd_neon::div_slice_f32(row, tile) };
                continue;
            }
            for (dst, &norm) in row.iter_mut().zip(tile.iter()) {
                *dst /= norm;
            }
        }
        col += w;
    }
}

fn normalize_slab_f64(slab: &mut [f64], axis_len: usize, inner: usize, p: u8, use_simd: bool) {
    debug_assert_eq!(slab.len(), axis_len * inner);
    if inner == 1 {
        let mut norm = 0.0f64;
        for &raw in slab.iter() {
            let v = raw.abs();
            norm += if p == 1 { v } else { v * v };
        }
        if p == 2 {
            norm = norm.sqrt();
        }
        if norm < f64::MIN_POSITIVE {
            norm = f64::MIN_POSITIVE;
        }
        if use_simd {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if slab.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified.
                unsafe { simd_avx2::div_scalar_f64(slab, norm) };
                return;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if slab.len() >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON verified.
                unsafe { simd_neon::div_scalar_f64(slab, norm) };
                return;
            }
        }
        for v in slab.iter_mut() {
            *v /= norm;
        }
        return;
    }

    let mut norms = [0.0f64; COL_TILE];
    let mut col = 0;
    while col < inner {
        let w = (inner - col).min(COL_TILE);
        let tile = &mut norms[..w];
        tile.fill(0.0);
        for axis_index in 0..axis_len {
            let row = &slab[axis_index * inner + col..axis_index * inner + col + w];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if use_simd && w >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified and `tile.len() == row.len() == w`.
                unsafe {
                    if p == 1 {
                        simd_avx2::acc_l1_f64(tile, row);
                    } else {
                        simd_avx2::acc_l2_f64(tile, row);
                    }
                }
                continue;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if use_simd && w >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON verified and `tile.len() == row.len() == w`.
                unsafe {
                    if p == 1 {
                        simd_neon::acc_l1_f64(tile, row);
                    } else {
                        simd_neon::acc_l2_f64(tile, row);
                    }
                }
                continue;
            }
            for (acc, &raw) in tile.iter_mut().zip(row) {
                let v = raw.abs();
                *acc += if p == 1 { v } else { v * v };
            }
        }
        for acc in tile.iter_mut() {
            if p == 2 {
                *acc = acc.sqrt();
            }
            if *acc < f64::MIN_POSITIVE {
                *acc = f64::MIN_POSITIVE;
            }
        }
        for axis_index in 0..axis_len {
            let row = &mut slab[axis_index * inner + col..axis_index * inner + col + w];
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if use_simd && w >= 4 && std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime AVX2 verified and `row.len() == tile.len() == w`.
                unsafe { simd_avx2::div_slice_f64(row, tile) };
                continue;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if use_simd && w >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON verified and `row.len() == tile.len() == w`.
                unsafe { simd_neon::div_slice_f64(row, tile) };
                continue;
            }
            for (dst, &norm) in row.iter_mut().zip(tile.iter()) {
                *dst /= norm;
            }
        }
        col += w;
    }
}

fn normalize_slab_generic<T: NumericElem + Default>(
    slab: &mut [T],
    axis_len: usize,
    inner: usize,
    p: u8,
) where
    T::Acc: LpAcc,
{
    debug_assert_eq!(slab.len(), axis_len * inner);
    if inner == 1 {
        let mut norm = T::Acc::default();
        for &raw in slab.iter() {
            let value = raw.to_acc().abs();
            norm = norm.c_add(if p == 1 { value } else { value.c_mul(value) });
        }
        if p == 2 {
            norm = norm.sqrt();
        }
        if norm < T::Acc::TINY {
            norm = T::Acc::TINY;
        }
        for slot in slab.iter_mut() {
            *slot = T::from_acc(slot.to_acc().c_div(norm));
        }
        return;
    }

    let mut norms = [T::Acc::default(); COL_TILE];
    let mut col = 0;
    while col < inner {
        let w = (inner - col).min(COL_TILE);
        let tile = &mut norms[..w];
        tile.fill(T::Acc::default());
        for axis_index in 0..axis_len {
            let row = &slab[axis_index * inner + col..axis_index * inner + col + w];
            for (acc, &raw) in tile.iter_mut().zip(row) {
                let value = raw.to_acc().abs();
                *acc = acc.c_add(if p == 1 { value } else { value.c_mul(value) });
            }
        }
        for acc in tile.iter_mut() {
            if p == 2 {
                *acc = acc.sqrt();
            }
            if *acc < T::Acc::TINY {
                *acc = T::Acc::TINY;
            }
        }
        for axis_index in 0..axis_len {
            let row = &mut slab[axis_index * inner + col..axis_index * inner + col + w];
            for (slot, &norm) in row.iter_mut().zip(tile.iter()) {
                *slot = T::from_acc(slot.to_acc().c_div(norm));
            }
        }
        col += w;
    }
}

fn normalize_slabs<T: NumericElem + Default + Send>(
    y: &mut [T],
    outer: usize,
    axis_len: usize,
    inner: usize,
    p: u8,
) where
    T::Acc: LpAcc,
{
    let slab_len = axis_len * inner;
    debug_assert_eq!(y.len(), outer * slab_len);
    let use_simd = crate::task_runtime::caller_has_standard_fp_mode();
    let run_slab = move |slab: &mut [T]| match T::DTYPE {
        onnx_runtime_ir::DataType::Float32 => {
            // SAFETY: `T::DTYPE == Float32` guarantees `T` is `f32`.
            let f32_slab = unsafe {
                std::slice::from_raw_parts_mut(slab.as_mut_ptr().cast::<f32>(), slab.len())
            };
            normalize_slab_f32(f32_slab, axis_len, inner, p, use_simd);
        }
        onnx_runtime_ir::DataType::Float64 => {
            // SAFETY: `T::DTYPE == Float64` guarantees `T` is `f64`.
            let f64_slab = unsafe {
                std::slice::from_raw_parts_mut(slab.as_mut_ptr().cast::<f64>(), slab.len())
            };
            normalize_slab_f64(f64_slab, axis_len, inner, p, use_simd);
        }
        _ => normalize_slab_generic(slab, axis_len, inner, p),
    };

    #[cfg(not(miri))]
    if outer >= 2 && y.len() >= MIN_PARALLEL_LPNORM_ELEMENTS && use_simd {
        let slab_bytes = slab_len.saturating_mul(size_of::<T>()).max(1);
        let min_slabs = (LPNORM_TILE_BYTES / slab_bytes).clamp(1, outer);
        if outer / min_slabs >= 2 {
            crate::task_runtime::chunk_runs_mut(y, slab_len, min_slabs, |_first, run| {
                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                for slab in run.chunks_exact_mut(slab_len) {
                    run_slab(slab);
                }
            });
            return;
        }
    }

    for slab in y.chunks_exact_mut(slab_len) {
        run_slab(slab);
    }
}

fn lp_normalization_typed<T: NumericElem + Default + Send>(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    geometry: &Geometry,
    p: u8,
    workspace: Option<WorkspaceView>,
) -> Result<()>
where
    T::Acc: LpAcc,
{
    let input = &inputs[0];
    let output = &mut outputs[0];
    let Geometry {
        outer,
        axis_len,
        inner,
        count,
    } = *geometry;
    let plan = TypedWorkspace::<T, 1>::new("LpNormalization", [("Y staging", count)])?;
    // SAFETY: the synchronous executor lends exclusive live Host storage,
    // disjoint from all tensor storage. Validate the whole binding first.
    unsafe {
        plan.with_buffers(workspace, |[y]| {
            if count == 0 {
                return Ok(());
            }
            // Each (outer, inner) group is disjoint. Snapshot all input
            // before reducing any group; finish each norm before overwriting
            // that group's elements. Publish the real output only at the end.
            to_dense_into::<T>("LpNormalization X snapshot", input, y)?;
            normalize_slabs(y, outer, axis_len, inner, p);
            write_dense::<T>(output, y)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use onnx_runtime_ir::NodeId;

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() < 1e-6,
                "index {index}: got {got}, want {want}"
            );
        }
    }

    fn run(shape: &[usize], values: &[f32], axis: i64, p: u8) -> Vec<f32> {
        let x = Owned::f32(shape, values);
        let mut y = Owned::zeros_f32(shape);
        LpNormalizationKernel { axis, p }
            .execute_prepared(&[x.view()], &mut [y.view_mut()])
            .unwrap();
        y.to_f32()
    }

    #[test]
    fn lp_normalization_bf16_matches_widened_f32_reference() {
        let values = [1.0f32, -2.0, 3.0, 4.0, -5.0, 6.0];
        let reference = run(&[2, 3], &values, 1, 2);
        let x = Owned::bf16(&[2, 3], &values);
        let mut y = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 3]);
        LpNormalizationKernel { axis: 1, p: 2 }
            .execute_prepared(&[x.view()], &mut [y.view_mut()])
            .unwrap();
        for (&r, &g) in reference.iter().zip(y.to_bf16_as_f32().iter()) {
            assert!(
                (r - g).abs() <= 0.03 * r.abs().max(1.0),
                "lp_normalization bf16 {g} vs f32 {r}"
            );
        }
    }

    #[test]
    fn l1_normalization_axes_zero_one_and_last() {
        let values = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0];
        assert_close(
            &run(&[2, 3], &values, 0, 1),
            &[0.2, -2.0 / 7.0, 1.0 / 3.0, 0.8, -5.0 / 7.0, 2.0 / 3.0],
        );
        let row_norm = 6.0;
        let row2_norm = 15.0;
        let expected = [
            1.0 / row_norm,
            -2.0 / row_norm,
            3.0 / row_norm,
            4.0 / row2_norm,
            -5.0 / row2_norm,
            6.0 / row2_norm,
        ];
        assert_close(&run(&[2, 3], &values, 1, 1), &expected);
        assert_close(&run(&[2, 3], &values, -1, 1), &expected);
    }

    #[test]
    fn l2_normalization_axes_zero_one_and_default_last() {
        let values = [3.0, 4.0, 0.0, 0.0, 0.0, 12.0];
        assert_close(
            &run(&[2, 3], &values, 0, 2),
            &[1.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        );
        let expected = [0.6, 0.8, 0.0, 0.0, 0.0, 1.0];
        assert_close(&run(&[2, 3], &values, 1, 2), &expected);
        let x = Owned::f32(&[2, 3], &values);
        let mut y = Owned::zeros_f32(&[2, 3]);
        let node = Node::new(NodeId(0), "LpNormalization", vec![], vec![]);
        LpNormalizationFactory
            .create(&node, &[])
            .unwrap()
            .execute_prepared(&[x.view()], &mut [y.view_mut()])
            .unwrap();
        assert_close(&y.to_f32(), &expected);
    }

    #[test]
    fn lp_normalization_simd_tiled_and_parallel_paths_are_bit_exact() {
        // Exercises AVX2/NEON inner==1, inner>COL_TILE, and parallel multi-slab paths
        // for f32 and f64 against an independent scalar reference.
        for p in [1u8, 2] {
            // 1. Wide last-axis (`inner == 1`, `outer = 256`, `axis_len = 73`, > 16K elements).
            let shape_last = [256usize, 73];
            let vals_f32: Vec<f32> = (0..256 * 73)
                .map(|i| ((i % 97) as f32 - 48.25) * 0.125)
                .collect();
            let got_f32 = run(&shape_last, &vals_f32, -1, p);
            for (row_idx, (got_row, src_row)) in got_f32
                .chunks_exact(73)
                .zip(vals_f32.chunks_exact(73))
                .enumerate()
            {
                let mut norm = 0.0f32;
                for &v in src_row {
                    let a = v.abs();
                    norm += if p == 1 { a } else { a * a };
                }
                if p == 2 {
                    norm = norm.sqrt();
                }
                if norm < f32::MIN_POSITIVE {
                    norm = f32::MIN_POSITIVE;
                }
                for (col, (&g, &s)) in got_row.iter().zip(src_row).enumerate() {
                    let want = s / norm;
                    assert_eq!(
                        g.to_bits(),
                        want.to_bits(),
                        "f32 inner=1 p={p} row={row_idx} col={col}: got {g} want {want}"
                    );
                }
            }

            // 2. Interior axis spanning > COL_TILE (`[32, 5, 141]`, axis=1, > 16K elements).
            let shape_mid = [32usize, 5, 141];
            let vals_mid: Vec<f32> = (0..32 * 5 * 141)
                .map(|i| ((i % 89) as f32 - 44.5) * 0.25)
                .collect();
            let got_mid = run(&shape_mid, &vals_mid, 1, p);
            for o in 0..32 {
                for i in 0..141 {
                    let mut norm = 0.0f32;
                    for a in 0..5 {
                        let v = vals_mid[(o * 5 + a) * 141 + i].abs();
                        norm += if p == 1 { v } else { v * v };
                    }
                    if p == 2 {
                        norm = norm.sqrt();
                    }
                    if norm < f32::MIN_POSITIVE {
                        norm = f32::MIN_POSITIVE;
                    }
                    for a in 0..5 {
                        let idx = (o * 5 + a) * 141 + i;
                        let want = vals_mid[idx] / norm;
                        assert_eq!(
                            got_mid[idx].to_bits(),
                            want.to_bits(),
                            "f32 inner=141 p={p} o={o} a={a} i={i}"
                        );
                    }
                }
            }

            // 3. Float64 interior axis spanning > COL_TILE (`[16, 4, 133]`, axis=1).
            let vals_f64: Vec<f64> = (0..16 * 4 * 133)
                .map(|i| ((i % 83) as f64 - 41.25) * 1e-40)
                .collect();
            let x64 = Owned::f64(&[16, 4, 133], &vals_f64);
            let mut y64 = Owned::zeros(onnx_runtime_ir::DataType::Float64, &[16, 4, 133]);
            LpNormalizationKernel { axis: 1, p }
                .execute_prepared(&[x64.view()], &mut [y64.view_mut()])
                .unwrap();
            let got64 = y64.to_f64();
            for o in 0..16 {
                for i in 0..133 {
                    let mut norm = 0.0f64;
                    for a in 0..4 {
                        let v = vals_f64[(o * 4 + a) * 133 + i].abs();
                        norm += if p == 1 { v } else { v * v };
                    }
                    if p == 2 {
                        norm = norm.sqrt();
                    }
                    if norm < f64::MIN_POSITIVE {
                        norm = f64::MIN_POSITIVE;
                    }
                    for a in 0..4 {
                        let idx = (o * 4 + a) * 133 + i;
                        let want = vals_f64[idx] / norm;
                        assert_eq!(
                            got64[idx].to_bits(),
                            want.to_bits(),
                            "f64 inner=133 p={p} o={o} a={a} i={i}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod workspace_tests;
