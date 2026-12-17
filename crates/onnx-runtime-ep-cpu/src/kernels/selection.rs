//! Value selection kernels: `Clip`, `ArgMax`, `ArgMin`, `TopK`, and `NonZero`.

use core::cmp::Ordering;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, KernelSizedOutput, Result, TensorMut, TensorView,
};
use onnx_runtime_ir::{DataType, Node};

use super::{check_arity, contiguous_f32_slice, to_dense_f32, to_dense_i64, write_dense_bytes};
use crate::dispatch_arith;
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense, to_dense_bool,
    to_dense_borrowed, validate_host_output, write_dense,
};

#[cfg(not(miri))]
const MIN_PARALLEL_ARG_ELEMENTS: usize = 16 * 1024;
#[cfg(not(miri))]
const ARG_TILE_BYTES: usize = 32 * 1024;
const ARG_COL_TILE: usize = 128;

const TOPK_SMALL_K_STACK: usize = 16;
const MIN_PARALLEL_TOPK_ELEMENTS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const TOPK_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_TOPK_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_topk_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_TOPK_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

pub struct ClipKernel {
    min: Option<f32>,
    max: Option<f32>,
}
pub struct ClipFactory;
impl KernelFactory for ClipFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ClipKernel {
            min: node.attr("min").and_then(|a| a.as_float()),
            max: node.attr("max").and_then(|a| a.as_float()),
        }))
    }
}
impl Kernel for ClipKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Clip", inputs, outputs, 1, 3, 1)?;
        dispatch_arith!(inputs[0].dtype, "Clip", T => {
            clip_execute::<T>(self, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

fn validate_clip_storage<T: NumericElem>(
    inputs: &[TensorView],
    output: &TensorMut,
) -> Result<usize> {
    use crate::strided::validate_host_storage;
    if output.dtype != T::DTYPE || output.shape != inputs[0].shape {
        return Err(EpError::KernelFailed(format!(
            "Clip: output must match input dtype {:?} and shape {:?}, got {:?} {:?}; bind an output with the input's type and dimensions",
            T::DTYPE,
            inputs[0].shape,
            output.dtype,
            output.shape,
        )));
    }
    let input = validate_host_storage::<T>("Clip", "input 0", &inputs[0])?;
    for (index, bound) in inputs.iter().enumerate().skip(1) {
        if !bound.is_absent() {
            let label = if index == 1 {
                "min input 1"
            } else {
                "max input 2"
            };
            let geometry = validate_host_storage::<T>("Clip", label, bound)?;
            if geometry.elements() != 1 {
                return Err(EpError::KernelFailed(format!(
                    "Clip: {label} must contain one scalar value, got shape {:?}; bind a scalar of type {:?}",
                    bound.shape,
                    T::DTYPE,
                )));
            }
        }
    }
    let output_view = TensorView::new(
        onnx_runtime_ep_api::DevicePtr(output.data.0.cast_const()),
        output.dtype,
        output.shape,
        output.strides,
        output.device,
    )
    .with_byte_offset(output.byte_offset);
    validate_host_storage::<T>("Clip", "output 0", &output_view)?;
    Ok(input.elements())
}

fn clip_execute<T: NumericElem + PartialOrd + Copy + Send + Sync>(
    kernel: &ClipKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    // Validate every supplied descriptor before either implementation can read
    // a bound or form a raw dense slice. The feature never changes this contract.
    let elements = validate_clip_storage::<T>(inputs, &outputs[0])?;
    if elements != 0 && clip_dense(kernel, inputs, &mut outputs[0])? {
        return Ok(());
    }
    clip_typed::<T>(kernel, inputs, outputs)
}

/// Fast dense Clip using shared SIMD infrastructure. Uses NEON on aarch64,
/// plain scalar loop elsewhere. Avoids the `to_dense` allocation that
/// dominates MobileNetV2 inference (35 Clip nodes × large spatial tensors).
///
/// Accepts forward dense permutations, not just row-major contiguous layout.
/// The shared walker validates Host spans, alignment and slice exclusivity;
/// reversed, unaligned and shifted half overlaps use the typed snapshot;
/// exact half origins use a single mutable borrow.
///
/// Handles f32, f16, and bf16 inputs. Bounds are read as f32 regardless of
/// their homogeneous storage dtype after validation; half bounds widen to the
/// same f32 compute domain as their input values.
fn clip_dense(kernel: &ClipKernel, inputs: &[TensorView], output: &mut TensorMut) -> Result<bool> {
    let input_dtype = inputs[0].dtype;
    // Only handle float types we have SIMD for.
    if !matches!(
        input_dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Ok(false);
    }

    // Resolve bounds — read as f32 regardless of bound tensor dtype.
    let minimum = if inputs.len() > 1 && !inputs[1].is_absent() {
        read_scalar_as_f32(&inputs[1])?
    } else {
        kernel.min.unwrap_or(f32::NEG_INFINITY)
    };
    let maximum = if inputs.len() > 2 && !inputs[2].is_absent() {
        read_scalar_as_f32(&inputs[2])?
    } else {
        kernel.max.unwrap_or(f32::INFINITY)
    };
    if minimum > maximum {
        return Err(EpError::KernelFailed(
            "Clip: min must not exceed max".into(),
        ));
    }

    use super::dense_elementwise::{ClipOp, try_dense_elementwise};
    let op = ClipOp { minimum, maximum };
    let handled = try_dense_elementwise(&op, &inputs[0], output)?;
    if handled {
        CLIP_F32_FAST_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(handled)
}

/// Read a scalar tensor as f32, regardless of its storage dtype.
fn read_scalar_as_f32(view: &TensorView) -> Result<f32> {
    match view.dtype {
        DataType::Float32 => scalar_typed::<f32>("Clip bound", view),
        DataType::Float16 => {
            let v = scalar_typed::<half::f16>("Clip bound", view)?;
            Ok(v.to_f32())
        }
        DataType::BFloat16 => {
            let v = scalar_typed::<half::bf16>("Clip bound", view)?;
            Ok(v.to_f32())
        }
        dtype => Err(EpError::KernelFailed(format!(
            "Clip: dense float bounds require FLOAT/FLOAT16/BFLOAT16, got {dtype:?}; use the validated input dtype"
        ))),
    }
}

/// Dispatch counter proving the fast Clip path fires.
#[doc(hidden)]
pub static CLIP_F32_FAST_TEST_HITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Bulk f32 clamp: dst[i] = clamp(src[i], minimum, maximum).
/// Uses NEON fmax/fmin on aarch64; scalar loop elsewhere.
#[inline]
fn clip_typed<T: NumericElem + PartialOrd + Copy + Send + Sync>(
    kernel: &ClipKernel,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    // Read scalar bounds before `execute_typed_unary` mutates `outputs[0]` so
    // even a min/max scalar aliasing the output buffer stays sound.
    let min = if inputs.len() > 1 && !inputs[1].is_absent() {
        Some(scalar_typed::<T>("Clip min", &inputs[1])?)
    } else {
        kernel.min.map(T::from_f32_scalar)
    };
    let max = if inputs.len() > 2 && !inputs[2].is_absent() {
        Some(scalar_typed::<T>("Clip max", &inputs[2])?)
    } else {
        kernel.max.map(T::from_f32_scalar)
    };
    if let (Some(min), Some(max)) = (min, max)
        && min > max
    {
        return Err(EpError::KernelFailed(
            "Clip: min must not exceed max".into(),
        ));
    }

    let fp_guarded = matches!(
        T::DTYPE,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32 | DataType::Float64
    );
    super::unary_math::execute_typed_unary::<T>(
        "Clip",
        &inputs[0],
        &mut outputs[0],
        fp_guarded,
        move |x| {
            let x = if let Some(min) = min {
                if x < min { min } else { x }
            } else {
                x
            };
            if let Some(max) = max {
                if x > max { max } else { x }
            } else {
                x
            }
        },
    )
}

fn scalar_typed<T: NumericElem>(name: &str, view: &TensorView) -> Result<T> {
    let x = to_dense::<T>(view)?;
    if x.len() == 1 {
        Ok(x[0])
    } else {
        Err(EpError::KernelFailed(format!("{name} must be a scalar")))
    }
}

#[derive(Clone, Copy)]
enum ArgOp {
    Max,
    Min,
}
pub struct ArgKernel {
    op: ArgOp,
    axis: i64,
    keepdims: bool,
    select_last_index: bool,
}
pub struct ArgMaxFactory;
pub struct ArgMinFactory;
fn arg_factory(node: &Node, op: ArgOp) -> Box<dyn Kernel> {
    Box::new(ArgKernel {
        op,
        axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(0),
        keepdims: node.attr("keepdims").and_then(|a| a.as_int()).unwrap_or(1) != 0,
        select_last_index: node
            .attr("select_last_index")
            .and_then(|a| a.as_int())
            .unwrap_or(0)
            != 0,
    })
}
impl KernelFactory for ArgMaxFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(arg_factory(node, ArgOp::Max))
    }
}
impl KernelFactory for ArgMinFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(arg_factory(node, ArgOp::Min))
    }
}
impl Kernel for ArgKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = match self.op {
            ArgOp::Max => "ArgMax",
            ArgOp::Min => "ArgMin",
        };
        check_arity(name, inputs, outputs, 1, 1, 1)?;
        if outputs[0].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(format!(
                "{name}: output must be Int64"
            )));
        }
        if arg_reduce_contiguous_f32(self, name, &inputs[0], &mut outputs[0])? {
            return Ok(());
        }
        dispatch_arith!(inputs[0].dtype, name, T => {
            arg_reduce::<T>(self, name, &inputs[0], &mut outputs[0])
        })
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_arg_avx2 {
    use super::ArgOp;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn cmp_mask_8(v: __m256, vbest: __m256, op: ArgOp, select_last: bool) -> i32 {
        match (op, select_last) {
            (ArgOp::Max, false) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v, vbest)),
            (ArgOp::Max, true) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(v, vbest)),
            (ArgOp::Min, false) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, vbest)),
            (ArgOp::Min, true) => _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LE_OQ>(v, vbest)),
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn arg_row_f32(row: &[f32], op: ArgOp, select_last: bool) -> usize {
        let n = row.len();
        let first = row[0];
        if first.is_nan() {
            return 0;
        }
        let mut best = 0usize;
        let mut best_val = first;
        let mut vbest = _mm256_set1_ps(best_val);
        let ptr = row.as_ptr();
        let mut d = 1usize;

        // SAFETY: `d + 32 <= n` keeps all four 8-lane unaligned loads in bounds.
        // Ordered AVX comparisons return 0 for NaN lanes and treat -0.0 == +0.0,
        // matching Rust `>`/`>=`/`<`/`<=` bit-for-bit.
        unsafe {
            while d + 32 <= n {
                let m0 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d)), vbest, op, select_last);
                let m1 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d + 8)), vbest, op, select_last);
                let m2 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d + 16)), vbest, op, select_last);
                let m3 = cmp_mask_8(_mm256_loadu_ps(ptr.add(d + 24)), vbest, op, select_last);
                if (m0 | m1 | m2 | m3) != 0 {
                    for k in d..d + 32 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = _mm256_set1_ps(best_val);
                }
                d += 32;
            }
            while d + 8 <= n {
                if cmp_mask_8(_mm256_loadu_ps(ptr.add(d)), vbest, op, select_last) != 0 {
                    for k in d..d + 8 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = _mm256_set1_ps(best_val);
                }
                d += 8;
            }
            while d < n {
                let c = *ptr.add(d);
                let better = match op {
                    ArgOp::Max => c > best_val,
                    ArgOp::Min => c < best_val,
                };
                if better || (select_last && c == best_val) {
                    best = d;
                    best_val = c;
                }
                d += 1;
            }
        }
        best
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_arg_neon {
    use super::ArgOp;
    use std::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cmp_mask_4(
        v: float32x4_t,
        vbest: float32x4_t,
        op: ArgOp,
        select_last: bool,
    ) -> uint32x4_t {
        match (op, select_last) {
            (ArgOp::Max, false) => vcgtq_f32(v, vbest),
            (ArgOp::Max, true) => vcgeq_f32(v, vbest),
            (ArgOp::Min, false) => vcltq_f32(v, vbest),
            (ArgOp::Min, true) => vcleq_f32(v, vbest),
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn arg_row_f32(row: &[f32], op: ArgOp, select_last: bool) -> usize {
        let n = row.len();
        let first = row[0];
        if first.is_nan() {
            return 0;
        }
        let mut best = 0usize;
        let mut best_val = first;
        let mut vbest = vdupq_n_f32(best_val);
        let ptr = row.as_ptr();
        let mut d = 1usize;

        // SAFETY: `d + 16 <= n` bounds all four 4-lane loads within `row`.
        // ARM NEON `vcgtq`/`vcgeq`/`vcltq`/`vcleq` return 0 for NaN lanes and
        // treat -0.0 == +0.0, matching Rust `>`/`>=`/`<`/`<=` exactly.
        unsafe {
            while d + 16 <= n {
                let m0 = cmp_mask_4(vld1q_f32(ptr.add(d)), vbest, op, select_last);
                let m1 = cmp_mask_4(vld1q_f32(ptr.add(d + 4)), vbest, op, select_last);
                let m2 = cmp_mask_4(vld1q_f32(ptr.add(d + 8)), vbest, op, select_last);
                let m3 = cmp_mask_4(vld1q_f32(ptr.add(d + 12)), vbest, op, select_last);
                let combined = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
                if vmaxvq_u32(combined) != 0 {
                    for k in d..d + 16 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = vdupq_n_f32(best_val);
                }
                d += 16;
            }
            while d + 4 <= n {
                let m = cmp_mask_4(vld1q_f32(ptr.add(d)), vbest, op, select_last);
                if vmaxvq_u32(m) != 0 {
                    for k in d..d + 4 {
                        let c = *ptr.add(k);
                        let better = match op {
                            ArgOp::Max => c > best_val,
                            ArgOp::Min => c < best_val,
                        };
                        if better || (select_last && c == best_val) {
                            best = k;
                            best_val = c;
                        }
                    }
                    vbest = vdupq_n_f32(best_val);
                }
                d += 4;
            }
            while d < n {
                let c = *ptr.add(d);
                let better = match op {
                    ArgOp::Max => c > best_val,
                    ArgOp::Min => c < best_val,
                };
                if better || (select_last && c == best_val) {
                    best = d;
                    best_val = c;
                }
                d += 1;
            }
        }
        best
    }
}

#[inline]
fn arg_row_scalar<T: Copy + PartialOrd + PartialEq>(
    row: &[T],
    op: ArgOp,
    select_last: bool,
) -> usize {
    let mut best = 0usize;
    let mut best_val = row[0];
    for (d, &candidate) in row.iter().enumerate().skip(1) {
        let better = match op {
            ArgOp::Max => candidate > best_val,
            ArgOp::Min => candidate < best_val,
        };
        if better || (select_last && candidate == best_val) {
            best = d;
            best_val = candidate;
        }
    }
    best
}

#[inline]
fn arg_row_typed<T: NumericElem + PartialOrd + PartialEq>(
    row: &[T],
    op: ArgOp,
    select_last: bool,
    use_simd: bool,
) -> usize {
    let _ = use_simd;
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
    if T::DTYPE == DataType::Float32 && use_simd && row.len() >= 16 {
        // SAFETY: `T::DTYPE == Float32` guarantees `T` is `f32`.
        let f32_row = unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<f32>(), row.len()) };
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 verified.
            return unsafe { simd_arg_avx2::arg_row_f32(f32_row, op, select_last) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: runtime NEON verified.
            return unsafe { simd_arg_neon::arg_row_f32(f32_row, op, select_last) };
        }
    }
    arg_row_scalar(row, op, select_last)
}

fn fill_arg_strided_tile<T: Copy + PartialOrd + PartialEq>(
    x: &[T],
    dst_row: &mut [MaybeUninit<i64>],
    slab_base: usize,
    col: usize,
    w: usize,
    width: usize,
    inner: usize,
    op: ArgOp,
    select_last: bool,
) {
    debug_assert!(w <= ARG_COL_TILE);
    let first_row = &x[slab_base + col..slab_base + col + w];
    let mut best_vals = [first_row[0]; ARG_COL_TILE];
    let mut best_idxs = [0usize; ARG_COL_TILE];
    best_vals[..w].copy_from_slice(first_row);
    for d in 1..width {
        let row = &x[slab_base + d * inner + col..slab_base + d * inner + col + w];
        for j in 0..w {
            let candidate = row[j];
            let cur = best_vals[j];
            let better = match op {
                ArgOp::Max => candidate > cur,
                ArgOp::Min => candidate < cur,
            };
            if better || (select_last && candidate == cur) {
                best_vals[j] = candidate;
                best_idxs[j] = d;
            }
        }
    }
    for (slot, &best) in dst_row[..w].iter_mut().zip(&best_idxs[..w]) {
        slot.write(best as i64);
    }
}

fn fill_arg_uninit<T: NumericElem + PartialOrd + PartialEq + Sync>(
    x: &[T],
    dst: &mut [MaybeUninit<i64>],
    outer: usize,
    width: usize,
    inner: usize,
    op: ArgOp,
    select_last: bool,
) {
    let slab_len = width * inner;
    debug_assert_eq!(x.len(), outer * slab_len);
    debug_assert_eq!(dst.len(), outer * inner);
    let use_simd = crate::task_runtime::caller_has_standard_fp_mode();

    if inner == 1 {
        #[cfg(not(miri))]
        if outer >= 2 && x.len() >= MIN_PARALLEL_ARG_ELEMENTS && use_simd {
            let row_bytes = width.saturating_mul(size_of::<T>()).max(1);
            let min_rows = (ARG_TILE_BYTES / row_bytes).clamp(1, outer);
            if outer / min_rows >= 2 {
                crate::task_runtime::chunk_runs_mut(dst, 1, min_rows, |first, run| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    for (offset, slot) in run.iter_mut().enumerate() {
                        let base = (first + offset) * width;
                        slot.write(
                            arg_row_typed(&x[base..base + width], op, select_last, true) as i64
                        );
                    }
                });
                return;
            }
        }
        for (slot, row) in dst.iter_mut().zip(x.chunks_exact(width)) {
            slot.write(arg_row_typed(row, op, select_last, use_simd) as i64);
        }
        return;
    }

    let tiles_per_outer = inner.div_ceil(ARG_COL_TILE);
    #[cfg(not(miri))]
    {
        let total_tiles = outer.saturating_mul(tiles_per_outer);
        if total_tiles >= 2 && x.len() >= MIN_PARALLEL_ARG_ELEMENTS && use_simd {
            let tile_bytes = width
                .saturating_mul(inner.min(ARG_COL_TILE))
                .saturating_mul(size_of::<T>())
                .max(1);
            let min_tiles = (ARG_TILE_BYTES / tile_bytes).clamp(1, total_tiles);
            if total_tiles / min_tiles >= 2 {
                let dst_sync = crate::strided::SyncMutPtr(dst.as_mut_ptr());
                crate::task_runtime::for_each_range(total_tiles, min_tiles, |start, end| {
                    let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                    let dp = dst_sync.as_ptr();
                    for tile_idx in start..end {
                        let o = tile_idx / tiles_per_outer;
                        let col = (tile_idx % tiles_per_outer) * ARG_COL_TILE;
                        let w = (inner - col).min(ARG_COL_TILE);
                        let slab_base = o * slab_len;
                        // SAFETY: `(o, col..col+w)` tiles partition `dst` disjointly across
                        // workers within `0..outer * inner`.
                        let dst_tile =
                            unsafe { std::slice::from_raw_parts_mut(dp.add(o * inner + col), w) };
                        fill_arg_strided_tile(
                            x,
                            dst_tile,
                            slab_base,
                            col,
                            w,
                            width,
                            inner,
                            op,
                            select_last,
                        );
                    }
                });
                return;
            }
        }
    }
    for (o, dst_row) in dst.chunks_exact_mut(inner).enumerate() {
        let slab_base = o * slab_len;
        for tile in 0..tiles_per_outer {
            let col = tile * ARG_COL_TILE;
            let w = (inner - col).min(ARG_COL_TILE);
            fill_arg_strided_tile(
                x,
                &mut dst_row[col..col + w],
                slab_base,
                col,
                w,
                width,
                inner,
                op,
                select_last,
            );
        }
    }
}

fn arg_reduce<T: NumericElem + PartialOrd + PartialEq + Sync>(
    kernel: &ArgKernel,
    name: &str,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    let x = to_dense_borrowed::<T>(name, input)?;
    arg_reduce_values(kernel, name, input, output, &x)
}

/// Reduce a contiguous Float32 tensor without materializing the logits.
fn arg_reduce_contiguous_f32(
    kernel: &ArgKernel,
    name: &str,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<bool> {
    if input.dtype != DataType::Float32
        || !input.device.is_host_accessible()
        || !input.is_contiguous()
        || !input.data_ptr::<f32>().is_aligned()
    {
        return Ok(false);
    }
    let x = contiguous_f32_slice(input)?;
    arg_reduce_values(kernel, name, input, output, x)?;
    Ok(true)
}

fn arg_reduce_values<T: NumericElem + PartialOrd + PartialEq + Sync>(
    kernel: &ArgKernel,
    name: &str,
    input: &TensorView,
    output: &mut TensorMut,
    x: &[T],
) -> Result<()> {
    let axis = axis(name, kernel.axis, input.shape.len())?;
    let width = input.shape[axis];
    if width == 0 {
        return Err(EpError::KernelFailed(format!(
            "{name}: reduced axis must be non-empty"
        )));
    }
    validate_host_output(name, output)?;
    let empty_outer = input.shape[..axis].contains(&0);
    let empty_inner = input.shape[axis + 1..].contains(&0);
    if empty_outer || empty_inner {
        if !output.shape.contains(&0) {
            return Err(EpError::KernelFailed(format!(
                "{name}: output shape {:?} has {} elements, expected 0 for empty input shape {:?} along axis {axis}",
                output.shape,
                output.numel(),
                input.shape
            )));
        }
        return Ok(());
    }
    let outer = onnx_runtime_ir::checked_numel(&input.shape[..axis]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: outer shape {:?} overflows element count; reduce tensor dimensions",
            &input.shape[..axis]
        ))
    })?;
    let inner = onnx_runtime_ir::checked_numel(&input.shape[axis + 1..]).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: inner shape {:?} overflows element count; reduce tensor dimensions",
            &input.shape[axis + 1..]
        ))
    })?;
    let out_count = outer.checked_mul(inner).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{name}: output element count overflows usize for shape {:?}",
            input.shape
        ))
    })?;
    if output.numel() != out_count {
        return Err(EpError::KernelFailed(format!(
            "{name}: output shape {:?} has {} elements, expected {out_count} for input shape {:?} along axis {axis}",
            output.shape,
            output.numel(),
            input.shape
        )));
    }
    let _ = kernel.keepdims;
    if output_direct_write_eligible_typed::<i64>(output, out_count, &[slice_byte_range(x)]) {
        // SAFETY: `output_direct_write_eligible_typed::<i64>` verified a contiguous,
        // aligned, host-accessible `Int64` output of `out_count` elements disjoint
        // from `x`, and `fill_arg_uninit` writes every slot.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<i64>>(), out_count)
        };
        fill_arg_uninit(
            x,
            dst,
            outer,
            width,
            inner,
            kernel.op,
            kernel.select_last_index,
        );
        return Ok(());
    }
    let mut staged = Vec::<i64>::with_capacity(out_count);
    fill_arg_uninit(
        x,
        &mut staged.spare_capacity_mut()[..out_count],
        outer,
        width,
        inner,
        kernel.op,
        kernel.select_last_index,
    );
    // SAFETY: `fill_arg_uninit` initialized every slot in `0..out_count`.
    unsafe { staged.set_len(out_count) };
    write_dense::<i64>(output, &staged)
}

pub struct TopKKernel {
    axis: i64,
    largest: bool,
}

/// ONNX `NonMaxSuppression` for the standard `[batch, boxes, 4]` /
/// `[batch, classes, boxes]` representation.
pub struct NonMaxSuppressionKernel {
    center_point_box: i64,
}

pub struct NonMaxSuppressionFactory;

#[cfg(test)]
std::thread_local! {
    static NMS_SELECTION_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl KernelFactory for NonMaxSuppressionFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let center_point_box = node
            .attr("center_point_box")
            .and_then(|attribute| attribute.as_int())
            .unwrap_or(0);
        if !matches!(center_point_box, 0 | 1) {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: center_point_box must be 0 or 1, got {center_point_box}"
            )));
        }
        Ok(Box::new(NonMaxSuppressionKernel { center_point_box }))
    }
}

impl Kernel for NonMaxSuppressionKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("NonMaxSuppression", inputs, outputs, 2, 5, 1)?;
        validate_host_output("NonMaxSuppression", &outputs[0])?;
        let owned = self.compute_owned_output(inputs)?;
        if outputs[0].dtype != owned.dtype || outputs[0].shape != owned.shape {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: selected_indices output must be Int64 with shape {:?}, got \
                 {:?} with dtype {:?}",
                owned.shape, outputs[0].shape, outputs[0].dtype
            )));
        }
        write_dense_bytes(&mut outputs[0], &owned.bytes)?;
        Ok(())
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],

        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let _workspace = kernel_execution_context.workspace();

        if requested_outputs != [true] {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: required selected_indices output must be present; got \
                 requested slots {requested_outputs:?}"
            )));
        }
        Ok(vec![Some(self.compute_owned_output(inputs)?)])
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

impl NonMaxSuppressionKernel {
    fn compute_owned_output(&self, inputs: &[TensorView]) -> Result<KernelSizedOutput> {
        if !(2..=5).contains(&inputs.len()) {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: expected 2..=5 inputs, got {}",
                inputs.len()
            )));
        }
        if inputs[0].is_absent() || inputs[1].is_absent() {
            return Err(EpError::KernelFailed(
                "NonMaxSuppression: required boxes and scores inputs must be present".into(),
            ));
        }
        for (slot, name) in [(0usize, "boxes"), (1usize, "scores")] {
            if inputs[slot].dtype != DataType::Float32 {
                return Err(EpError::KernelFailed(format!(
                    "NonMaxSuppression: {name} input must be Float32, got {:?}",
                    inputs[slot].dtype
                )));
            }
        }
        if let Some(input) = inputs.get(2).filter(|input| !input.is_absent())
            && input.dtype != DataType::Int64
        {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: max_output_boxes_per_class must be Int64, got {:?}",
                input.dtype
            )));
        }
        for (slot, name) in [(3usize, "iou_threshold"), (4usize, "score_threshold")] {
            if let Some(input) = inputs.get(slot).filter(|input| !input.is_absent())
                && input.dtype != DataType::Float32
            {
                return Err(EpError::KernelFailed(format!(
                    "NonMaxSuppression: {name} must be Float32, got {:?}",
                    input.dtype
                )));
            }
        }
        if let Some((slot, input)) = inputs
            .iter()
            .enumerate()
            .find(|(_, input)| !input.is_absent() && !input.device.is_host_accessible())
        {
            return Err(EpError::KernelFailed(format!(
                "NonMaxSuppression: kernel-sized output execution is host-only, but input slot \
                 {slot} is on {:?}; place NonMaxSuppression on a host EP instead of copying \
                 device payloads implicitly",
                input.device
            )));
        }
        let boxes = to_dense_f32(&inputs[0])?;
        let scores = to_dense_f32(&inputs[1])?;
        let max_output_boxes_per_class = optional_i64_scalar(
            "NonMaxSuppression max_output_boxes_per_class",
            inputs.get(2),
        )?
        .unwrap_or(0);
        let iou_threshold =
            optional_f32_scalar("NonMaxSuppression iou_threshold", inputs.get(3))?.unwrap_or(0.0);
        let score_threshold =
            optional_f32_scalar("NonMaxSuppression score_threshold", inputs.get(4))?
                .unwrap_or(f32::NEG_INFINITY);
        let selected = non_max_suppression(
            &boxes,
            inputs[0].shape,
            &scores,
            inputs[1].shape,
            max_output_boxes_per_class,
            iou_threshold,
            score_threshold,
            self.center_point_box,
        )?;
        let bytes = selected
            .iter()
            .flat_map(|indices| indices.iter().flat_map(|index| index.to_le_bytes()))
            .collect::<Vec<_>>();
        Ok(KernelSizedOutput {
            shape: vec![selected.len(), 3],
            dtype: DataType::Int64,
            bytes: bytes.into(),
        })
    }
}

/// Calculate the selected `[batch_index, class_index, box_index]` rows for
/// ONNX `NonMaxSuppression`. The session uses this same reference routine to
/// resolve the data-dependent output extent before allocating its output.
pub fn non_max_suppression(
    boxes: &[f32],
    boxes_shape: &[usize],
    scores: &[f32],
    scores_shape: &[usize],
    max_output_boxes_per_class: i64,
    iou_threshold: f32,
    score_threshold: f32,
    center_point_box: i64,
) -> Result<Vec<[i64; 3]>> {
    #[cfg(test)]
    NMS_SELECTION_RUNS.with(|runs| runs.set(runs.get() + 1));
    if boxes_shape.len() != 3 || boxes_shape[2] != 4 {
        return Err(EpError::KernelFailed(format!(
            "NonMaxSuppression: boxes must have shape [batch, spatial_dimension, 4], got {boxes_shape:?}"
        )));
    }
    if scores_shape.len() != 3
        || scores_shape[0] != boxes_shape[0]
        || scores_shape[2] != boxes_shape[1]
    {
        return Err(EpError::KernelFailed(format!(
            "NonMaxSuppression: scores shape {scores_shape:?} must be [batch, classes, spatial_dimension] matching boxes shape {boxes_shape:?}"
        )));
    }
    if max_output_boxes_per_class < 0 {
        return Err(EpError::KernelFailed(
            "NonMaxSuppression: max_output_boxes_per_class must be non-negative".into(),
        ));
    }
    let batch = boxes_shape[0];
    let box_count = boxes_shape[1];
    let classes = scores_shape[1];
    if boxes.len() != batch * box_count * 4 || scores.len() != batch * classes * box_count {
        return Err(EpError::KernelFailed(
            "NonMaxSuppression: input data length does not match its declared shape".into(),
        ));
    }
    let limit = usize::try_from(max_output_boxes_per_class).map_err(|_| {
        EpError::KernelFailed(
            "NonMaxSuppression: max_output_boxes_per_class exceeds this platform's address space"
                .into(),
        )
    })?;
    if limit == 0 || batch == 0 || classes == 0 || box_count == 0 {
        return Ok(Vec::new());
    }
    let mut selected = Vec::new();
    for batch_index in 0..batch {
        let coordinates = (0..box_count)
            .map(|box_index| {
                box_coordinates(
                    &boxes[(batch_index * box_count + box_index) * 4..][..4],
                    center_point_box,
                )
            })
            .collect::<Vec<_>>();
        for class_index in 0..classes {
            let score_offset = (batch_index * classes + class_index) * box_count;
            let mut candidates = (0..box_count)
                .filter(|&box_index| scores[score_offset + box_index] > score_threshold)
                .collect::<Vec<_>>();
            candidates.sort_by(|&left, &right| {
                scores[score_offset + right]
                    .total_cmp(&scores[score_offset + left])
                    .then_with(|| left.cmp(&right))
            });
            let mut kept = Vec::new();
            for candidate in candidates {
                if kept.len() == limit {
                    break;
                }
                let candidate_box = coordinates[candidate];
                if kept.iter().all(|&kept_index| {
                    let kept_box = coordinates[kept_index];
                    iou(candidate_box, kept_box) <= iou_threshold
                }) {
                    kept.push(candidate);
                    selected.push([batch_index as i64, class_index as i64, candidate as i64]);
                }
            }
        }
    }
    Ok(selected)
}

fn optional_i64_scalar(name: &str, input: Option<&TensorView>) -> Result<Option<i64>> {
    let Some(input) = input.filter(|input| !input.is_absent()) else {
        return Ok(None);
    };
    let values = to_dense_i64(input)?;
    if values.len() != 1 {
        return Err(EpError::KernelFailed(format!(
            "{name}: expected an Int64 scalar"
        )));
    }
    Ok(Some(values[0]))
}

fn optional_f32_scalar(name: &str, input: Option<&TensorView>) -> Result<Option<f32>> {
    let Some(input) = input.filter(|input| !input.is_absent()) else {
        return Ok(None);
    };
    let values = to_dense_f32(input)?;
    if values.len() != 1 {
        return Err(EpError::KernelFailed(format!(
            "{name}: expected a Float32 scalar"
        )));
    }
    Ok(Some(values[0]))
}

fn box_coordinates(values: &[f32], center_point_box: i64) -> (f32, f32, f32, f32) {
    if center_point_box == 1 {
        let (x_center, y_center, width, height) = (values[0], values[1], values[2], values[3]);
        (
            y_center - height * 0.5,
            x_center - width * 0.5,
            y_center + height * 0.5,
            x_center + width * 0.5,
        )
    } else {
        (
            values[0].min(values[2]),
            values[1].min(values[3]),
            values[0].max(values[2]),
            values[1].max(values[3]),
        )
    }
}

fn iou(left: (f32, f32, f32, f32), right: (f32, f32, f32, f32)) -> f32 {
    let intersection_height = (left.2.min(right.2) - left.0.max(right.0)).max(0.0);
    let intersection_width = (left.3.min(right.3) - left.1.max(right.1)).max(0.0);
    let intersection = intersection_height * intersection_width;
    let left_area = (left.2 - left.0).max(0.0) * (left.3 - left.1).max(0.0);
    let right_area = (right.2 - right.0).max(0.0) * (right.3 - right.1).max(0.0);
    let union = left_area + right_area - intersection;
    if union > 0.0 {
        intersection / union
    } else {
        0.0
    }
}
pub struct TopKFactory;
impl KernelFactory for TopKFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(TopKKernel {
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1),
            largest: node.attr("largest").and_then(|a| a.as_int()).unwrap_or(1) != 0,
            // `sorted` is intentionally not stored: this kernel always emits the
            // k winners in sorted order, which satisfies both `sorted=1` (must be
            // sorted) and `sorted=0` (order unspecified).
        }))
    }
}
impl Kernel for TopKKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("TopK", inputs, outputs, 2, 2, 2)?;
        inputs[0].validate()?;
        inputs[1].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "TopK: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        if !inputs[1].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "TopK: K input is on non-host device {:?}; transfer it to CPU first",
                    inputs[1].device
                ),
            });
        }
        validate_host_output("TopK", &outputs[0])?;
        validate_host_output("TopK", &outputs[1])?;
        if outputs[1].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(
                "TopK: indices output must be Int64".into(),
            ));
        }
        if outputs[0].dtype != inputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "TopK: values output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, inputs[0].dtype
            )));
        }
        let k_values = to_dense_i64(&inputs[1])?;
        if k_values.len() != 1 || k_values[0] < 0 {
            return Err(EpError::KernelFailed(
                "TopK: K must be a non-negative scalar".into(),
            ));
        }
        let axis = axis("TopK", self.axis, inputs[0].shape.len())?;
        let width = inputs[0].shape[axis];
        let k = usize::try_from(k_values[0]).map_err(|_| {
            EpError::KernelFailed(format!(
                "TopK: K={} does not fit in platform usize",
                k_values[0]
            ))
        })?;
        if k > width {
            return Err(EpError::KernelFailed(
                "TopK: K exceeds selected axis".into(),
            ));
        }

        let mut expected_shape = inputs[0].shape.to_vec();
        expected_shape[axis] = k;
        if outputs[0].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "TopK: values output shape {:?} does not match expected {expected_shape:?}",
                outputs[0].shape
            )));
        }
        if outputs[1].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "TopK: indices output shape {:?} does not match expected {expected_shape:?}",
                outputs[1].shape
            )));
        }

        if !matches!(
            inputs[0].dtype,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Uint8
                | DataType::Uint16
                | DataType::Uint32
                | DataType::Uint64
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Float32
                | DataType::Float64
        ) {
            return Err(EpError::KernelFailed(format!(
                "TopK: unsupported input dtype {:?}; expected a floating-point or integer tensor",
                inputs[0].dtype
            )));
        }

        if expected_shape.contains(&0) {
            return Ok(());
        }

        let outputs_span_intersect = super::outputs_may_overlap(&outputs[0], &outputs[1]);
        if outputs_span_intersect && super::outputs_actually_overlap(&outputs[0], &outputs[1]) {
            return Err(EpError::InvalidTensorView {
                reason: "TopK: values output 0 and indices output 1 alias overlapping memory; bind disjoint output buffers".into(),
            });
        }

        let outer = onnx_runtime_ir::checked_numel(&inputs[0].shape[..axis]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "TopK: outer shape {:?} overflows element count",
                &inputs[0].shape[..axis]
            ))
        })?;
        let inner =
            onnx_runtime_ir::checked_numel(&inputs[0].shape[axis + 1..]).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "TopK: inner shape {:?} overflows element count",
                    &inputs[0].shape[axis + 1..]
                ))
            })?;
        let largest = self.largest;

        macro_rules! run_ord {
            ($ty:ty) => {
                execute_topk_typed::<$ty, _>(
                    &inputs[0],
                    outputs,
                    outer,
                    width,
                    inner,
                    k,
                    false,
                    outputs_span_intersect,
                    move |a, b, ia, ib| {
                        let order = if largest { b.cmp(&a) } else { a.cmp(&b) };
                        order.then_with(|| ia.cmp(&ib))
                    },
                )
            };
        }

        match inputs[0].dtype {
            DataType::Int8 => run_ord!(i8),
            DataType::Int16 => run_ord!(i16),
            DataType::Int32 => run_ord!(i32),
            DataType::Int64 => run_ord!(i64),
            DataType::Uint8 => run_ord!(u8),
            DataType::Uint16 => run_ord!(u16),
            DataType::Uint32 => run_ord!(u32),
            DataType::Uint64 => run_ord!(u64),
            DataType::Float32 => execute_topk_typed::<f32, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order(a, b, ia, ib, largest),
            ),
            DataType::Float64 => execute_topk_typed::<f64, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order_f64(a, b, ia, ib, largest),
            ),
            DataType::Float16 => execute_topk_typed::<half::f16, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order(a.to_f32(), b.to_f32(), ia, ib, largest),
            ),
            DataType::BFloat16 => execute_topk_typed::<half::bf16, _>(
                &inputs[0],
                outputs,
                outer,
                width,
                inner,
                k,
                true,
                outputs_span_intersect,
                move |a, b, ia, ib| topk_order(a.to_f32(), b.to_f32(), ia, ib, largest),
            ),
            other => Err(EpError::KernelFailed(format!(
                "TopK: unsupported input dtype {other:?}; expected a floating-point or integer tensor"
            ))),
        }
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}

#[inline]
fn sift_down_worst<T: Copy, F>(heap: &mut [(T, usize)], mut pos: usize, cmp: &F)
where
    F: Fn(T, T, usize, usize) -> Ordering,
{
    let len = heap.len();
    loop {
        let left = 2 * pos + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let mut worst = left;
        if right < len
            && cmp(heap[right].0, heap[left].0, heap[right].1, heap[left].1) == Ordering::Greater
        {
            worst = right;
        }
        if cmp(heap[worst].0, heap[pos].0, heap[worst].1, heap[pos].1) == Ordering::Greater {
            heap.swap(pos, worst);
            pos = worst;
        } else {
            break;
        }
    }
}

/// Select the top-`k` elements of one lane of length `width` (`k >= 1`, `k <= width`)
/// and write them to `val_dst` and `idx_dst` at stride `inner` starting at `out_base`.
///
/// # Safety
/// Every position `out_base + rank * inner` for `rank in 0..k` must be valid for
/// exclusive unaliased writes to `val_dst` and `idx_dst`.
#[allow(clippy::too_many_arguments)]
unsafe fn select_topk_lane_raw<T, F>(
    input: &[T],
    in_base: usize,
    width: usize,
    inner: usize,
    k: usize,
    val_dst: *mut MaybeUninit<T>,
    idx_dst: *mut MaybeUninit<i64>,
    out_base: usize,
    scratch: &mut Vec<(T, usize)>,
    cmp: &F,
) where
    T: Copy + Default,
    F: Fn(T, T, usize, usize) -> Ordering,
{
    let at = |j: usize| input[in_base + j * inner];

    if k == 1 {
        let mut best_val = at(0);
        let mut best_idx = 0usize;
        for j in 1..width {
            let v = at(j);
            if cmp(v, best_val, j, best_idx) == Ordering::Less {
                best_val = v;
                best_idx = j;
            }
        }
        // SAFETY: caller guarantees `out_base` is valid and exclusively owned.
        unsafe {
            val_dst.add(out_base).write(MaybeUninit::new(best_val));
            idx_dst
                .add(out_base)
                .write(MaybeUninit::new(best_idx as i64));
        }
        return;
    }

    if k <= TOPK_SMALL_K_STACK {
        let mut top = [(T::default(), 0usize); TOPK_SMALL_K_STACK];
        for j in 0..k {
            let v = at(j);
            let mut pos = j;
            while pos > 0 && cmp(v, top[pos - 1].0, j, top[pos - 1].1) == Ordering::Less {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (v, j);
        }
        for j in k..width {
            let v = at(j);
            if cmp(v, top[k - 1].0, j, top[k - 1].1) != Ordering::Less {
                continue;
            }
            let mut pos = k - 1;
            while pos > 0 && cmp(v, top[pos - 1].0, j, top[pos - 1].1) == Ordering::Less {
                top[pos] = top[pos - 1];
                pos -= 1;
            }
            top[pos] = (v, j);
        }
        for (rank, &(val, idx)) in top[..k].iter().enumerate() {
            let dst = out_base + rank * inner;
            // SAFETY: caller guarantees `out_base + rank * inner` is valid and exclusive.
            unsafe {
                val_dst.add(dst).write(MaybeUninit::new(val));
                idx_dst.add(dst).write(MaybeUninit::new(idx as i64));
            }
        }
        return;
    }

    if k <= width / 8 {
        scratch.clear();
        scratch.reserve(k.saturating_sub(scratch.capacity()));
        for j in 0..k {
            scratch.push((at(j), j));
        }
        for start in (0..k / 2).rev() {
            sift_down_worst(scratch, start, cmp);
        }
        for j in k..width {
            let v = at(j);
            if cmp(v, scratch[0].0, j, scratch[0].1) == Ordering::Less {
                scratch[0] = (v, j);
                sift_down_worst(scratch, 0, cmp);
            }
        }
        scratch.sort_unstable_by(|&(va, ia), &(vb, ib)| cmp(va, vb, ia, ib));
    } else {
        scratch.clear();
        scratch.reserve(width.saturating_sub(scratch.capacity()));
        for j in 0..width {
            scratch.push((at(j), j));
        }
        if k < width {
            scratch.select_nth_unstable_by(k - 1, |&(va, ia), &(vb, ib)| cmp(va, vb, ia, ib));
            scratch.truncate(k);
        }
        scratch.sort_unstable_by(|&(va, ia), &(vb, ib)| cmp(va, vb, ia, ib));
    }

    for (rank, &(val, idx)) in scratch.iter().enumerate() {
        let dst = out_base + rank * inner;
        // SAFETY: caller guarantees `out_base + rank * inner` is valid and exclusive.
        unsafe {
            val_dst.add(dst).write(MaybeUninit::new(val));
            idx_dst.add(dst).write(MaybeUninit::new(idx as i64));
        }
    }
}

/// # Safety
/// `val_dst` and `idx_dst` must point to distinct writable regions of
/// `outer * k * inner` elements each.
#[allow(clippy::too_many_arguments)]
unsafe fn execute_topk_into_raw<T, F>(
    input: &[T],
    outer: usize,
    width: usize,
    inner: usize,
    k: usize,
    is_float: bool,
    val_dst: *mut MaybeUninit<T>,
    idx_dst: *mut MaybeUninit<i64>,
    cmp: &F,
) where
    T: Copy + Default + Send + Sync,
    F: Fn(T, T, usize, usize) -> Ordering + Sync,
{
    let lanes = outer * inner;
    let total_in_elems = lanes.saturating_mul(width);
    let can_parallel = !is_float || crate::task_runtime::caller_has_standard_fp_mode();
    if lanes >= 2 && total_in_elems >= MIN_PARALLEL_TOPK_ELEMENTS && can_parallel {
        let min_lanes = (TOPK_TASK_WORK_ELEMS / width.max(1)).clamp(1, lanes);
        if lanes / min_lanes >= 2 {
            let val_sync = crate::strided::SyncMutPtr(val_dst);
            let idx_sync = crate::strided::SyncMutPtr(idx_dst);
            let backend = crate::task_runtime::for_each_range(lanes, min_lanes, |start, end| {
                let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                let vp = val_sync.as_ptr();
                let ip = idx_sync.as_ptr();
                let mut scratch = Vec::new();
                for lane in start..end {
                    let o = lane / inner;
                    let i = lane % inner;
                    let in_base = o * width * inner + i;
                    let out_base = o * k * inner + i;
                    // SAFETY: each `lane = (o, i)` owns strictly disjoint
                    // positions `out_base + rank * inner` for `rank in 0..k`.
                    unsafe {
                        select_topk_lane_raw(
                            input,
                            in_base,
                            width,
                            inner,
                            k,
                            vp,
                            ip,
                            out_base,
                            &mut scratch,
                            cmp,
                        );
                    }
                }
            });
            record_parallel_topk_dispatch(backend);
            return;
        }
    }

    let mut scratch = Vec::new();
    for o in 0..outer {
        for i in 0..inner {
            let in_base = o * width * inner + i;
            let out_base = o * k * inner + i;
            // SAFETY: caller guarantees `val_dst` and `idx_dst` cover all lanes.
            unsafe {
                select_topk_lane_raw(
                    input,
                    in_base,
                    width,
                    inner,
                    k,
                    val_dst,
                    idx_dst,
                    out_base,
                    &mut scratch,
                    cmp,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_topk_typed<T, F>(
    input: &TensorView,
    outputs: &mut [TensorMut],
    outer: usize,
    width: usize,
    inner: usize,
    k: usize,
    is_float: bool,
    force_stage_outputs: bool,
    cmp: F,
) -> Result<()>
where
    T: NumericElem + Copy + Default + Send + Sync,
    F: Fn(T, T, usize, usize) -> Ordering + Sync,
{
    let out_len = outer
        .checked_mul(k)
        .and_then(|n| n.checked_mul(inner))
        .ok_or_else(|| EpError::KernelFailed("TopK: output element count overflowed".into()))?;
    let x = to_dense_borrowed::<T>("TopK", input)?;
    let src_range = match &x {
        std::borrow::Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
        std::borrow::Cow::Owned(_) => None,
    };

    let val_direct = !force_stage_outputs
        && output_direct_write_eligible_typed::<T>(&outputs[0], out_len, src_range.as_slice());
    let idx_direct = !force_stage_outputs
        && output_direct_write_eligible_typed::<i64>(&outputs[1], out_len, src_range.as_slice());

    let mut owned_vals: Vec<MaybeUninit<T>> = if val_direct {
        Vec::new()
    } else {
        vec![MaybeUninit::uninit(); out_len]
    };
    let mut owned_idx: Vec<MaybeUninit<i64>> = if idx_direct {
        Vec::new()
    } else {
        vec![MaybeUninit::uninit(); out_len]
    };

    let val_dst = if val_direct {
        outputs[0].data_ptr_mut::<MaybeUninit<T>>()
    } else {
        owned_vals.as_mut_ptr()
    };
    let idx_dst = if idx_direct {
        outputs[1].data_ptr_mut::<MaybeUninit<i64>>()
    } else {
        owned_idx.as_mut_ptr()
    };

    // SAFETY: `val_dst` and `idx_dst` point to disjoint, aligned, writable
    // regions of `out_len` elements each, disjoint from `x`.
    unsafe {
        execute_topk_into_raw(&x, outer, width, inner, k, is_float, val_dst, idx_dst, &cmp);
    }

    if !val_direct {
        // SAFETY: `execute_topk_into_raw` initialized every element in `0..out_len`.
        let vals = unsafe { std::slice::from_raw_parts(owned_vals.as_ptr().cast::<T>(), out_len) };
        write_dense(&mut outputs[0], vals)?;
    }
    if !idx_direct {
        // SAFETY: `execute_topk_into_raw` initialized every element in `0..out_len`.
        let idx = unsafe { std::slice::from_raw_parts(owned_idx.as_ptr().cast::<i64>(), out_len) };
        write_dense(&mut outputs[1], idx)?;
    }
    Ok(())
}

#[inline]
fn cmp_float_asc_f32(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        // Neither operand is NaN, so `partial_cmp` is total and treats -0.0 == +0.0.
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[inline]
fn cmp_float_asc_f64(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        // Neither operand is NaN, so `partial_cmp` is total and treats -0.0 == +0.0.
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

#[inline]
pub(super) fn topk_order(a: f32, b: f32, ia: usize, ib: usize, largest: bool) -> Ordering {
    let order = if largest {
        cmp_float_asc_f32(b, a)
    } else {
        cmp_float_asc_f32(a, b)
    };
    order.then_with(|| ia.cmp(&ib))
}

#[inline]
fn topk_order_f64(a: f64, b: f64, ia: usize, ib: usize, largest: bool) -> Ordering {
    let order = if largest {
        cmp_float_asc_f64(b, a)
    } else {
        cmp_float_asc_f64(a, b)
    };
    order.then_with(|| ia.cmp(&ib))
}

#[cfg(target_endian = "little")]
fn collect_nonzero_typed<T: NumericElem + Copy>(
    input: &TensorView,
    is_nonzero: impl Fn(T) -> bool,
) -> Result<Vec<usize>> {
    let values = to_dense_borrowed::<T>("NonZero", input)?;
    let mut nonzero = Vec::new();
    for (idx, &v) in values.iter().enumerate() {
        if is_nonzero(v) {
            nonzero.push(idx);
        }
    }
    Ok(nonzero)
}

#[cfg(not(target_endian = "little"))]
fn collect_nonzero_le_bytes(input: &TensorView) -> Result<Vec<usize>> {
    let bytes = super::to_dense_bytes(input)?;
    let elem = super::elem_size(input.dtype)?;
    let mut nonzero = Vec::new();
    match input.dtype {
        DataType::Float16 | DataType::BFloat16 => {
            for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
                if (u16::from_le_bytes([chunk[0], chunk[1]]) & 0x7FFF) != 0 {
                    nonzero.push(idx);
                }
            }
        }
        DataType::Float32 => {
            for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
                if (u32::from_le_bytes(chunk.try_into().unwrap()) & 0x7FFF_FFFF) != 0 {
                    nonzero.push(idx);
                }
            }
        }
        DataType::Float64 => {
            for (idx, chunk) in bytes.chunks_exact(8).enumerate() {
                if (u64::from_le_bytes(chunk.try_into().unwrap()) & 0x7FFF_FFFF_FFFF_FFFF) != 0 {
                    nonzero.push(idx);
                }
            }
        }
        _ => {
            for (idx, chunk) in bytes.chunks_exact(elem).enumerate() {
                if chunk.iter().any(|&b| b != 0) {
                    nonzero.push(idx);
                }
            }
        }
    }
    Ok(nonzero)
}

fn fill_nonzero_coords(
    nonzero: &[usize],
    shape: &[usize],
    strides: &[usize],
    dst: &mut [MaybeUninit<i64>],
) {
    let rank = shape.len();
    let nnz = nonzero.len();
    if rank == 1 {
        for (&linear, slot) in nonzero.iter().zip(dst.iter_mut()) {
            slot.write(linear as i64);
        }
        return;
    }
    for d in 0..rank {
        let row = &mut dst[d * nnz..(d + 1) * nnz];
        let stride = strides[d];
        let dim = shape[d];
        if d == 0 {
            for (&linear, slot) in nonzero.iter().zip(row.iter_mut()) {
                slot.write((linear / stride) as i64);
            }
        } else if d + 1 == rank {
            for (&linear, slot) in nonzero.iter().zip(row.iter_mut()) {
                slot.write((linear % dim) as i64);
            }
        } else {
            for (&linear, slot) in nonzero.iter().zip(row.iter_mut()) {
                slot.write(((linear / stride) % dim) as i64);
            }
        }
    }
}

pub struct NonZeroKernel;
pub struct NonZeroFactory;
impl KernelFactory for NonZeroFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(NonZeroKernel))
    }
}
impl Kernel for NonZeroKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("NonZero", inputs, outputs, 1, 1, 1)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        input.validate()?;
        if !input.device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "NonZero: input 0 is on non-host device {:?}; transfer it to CPU first",
                    input.device
                ),
            });
        }
        validate_host_output("NonZero", output)?;
        if output.dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(
                "NonZero: output must be Int64".into(),
            ));
        }
        let rank = input.shape.len();
        let numel = onnx_runtime_ir::checked_numel(input.shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "NonZero: input shape {:?} overflows element count",
                input.shape
            ))
        })?;
        for &dim in input.shape {
            if dim > 0 && i64::try_from(dim - 1).is_err() {
                return Err(EpError::KernelFailed(format!(
                    "NonZero: input dimension {dim} exceeds Int64 coordinate range"
                )));
            }
        }

        // Evaluate non-zero natively per dtype using integer bit-masks for
        // floating types so Float64 small values never underflow through f32
        // and subnormals remain nonzero even under DAZ FP control modes.
        let nonzero: Vec<usize> = if numel == 0 {
            Vec::new()
        } else {
            #[cfg(not(target_endian = "little"))]
            {
                match input.dtype {
                    DataType::Bool
                    | DataType::Uint8
                    | DataType::Int8
                    | DataType::Uint16
                    | DataType::Int16
                    | DataType::Uint32
                    | DataType::Int32
                    | DataType::Uint64
                    | DataType::Int64
                    | DataType::Float16
                    | DataType::BFloat16
                    | DataType::Float32
                    | DataType::Float64 => collect_nonzero_le_bytes(input)?,
                    other => {
                        return Err(EpError::KernelFailed(format!(
                            "NonZero: unsupported input dtype {other:?}"
                        )));
                    }
                }
            }
            #[cfg(target_endian = "little")]
            match input.dtype {
                DataType::Bool => {
                    let can_borrow = input.is_contiguous()
                        && numel <= isize::MAX as usize
                        && (input.data.0 as usize)
                            .checked_add(input.byte_offset)
                            .and_then(|start| start.checked_add(numel))
                            .is_some();
                    if can_borrow {
                        // SAFETY: validated contiguous host-accessible Bool tensor of
                        // `numel <= isize::MAX` bytes with non-wrapping span.
                        let bytes =
                            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), numel) };
                        let mut indices = Vec::new();
                        for (idx, &b) in bytes.iter().enumerate() {
                            if b != 0 {
                                indices.push(idx);
                            }
                        }
                        indices
                    } else {
                        to_dense_bool(input)?
                            .into_iter()
                            .enumerate()
                            .filter_map(|(idx, b)| (b != 0).then_some(idx))
                            .collect()
                    }
                }
                DataType::Uint8 => collect_nonzero_typed::<u8>(input, |v| v != 0)?,
                DataType::Int8 => collect_nonzero_typed::<i8>(input, |v| v != 0)?,
                DataType::Uint16 => collect_nonzero_typed::<u16>(input, |v| v != 0)?,
                DataType::Int16 => collect_nonzero_typed::<i16>(input, |v| v != 0)?,
                DataType::Uint32 => collect_nonzero_typed::<u32>(input, |v| v != 0)?,
                DataType::Int32 => collect_nonzero_typed::<i32>(input, |v| v != 0)?,
                DataType::Uint64 => collect_nonzero_typed::<u64>(input, |v| v != 0)?,
                DataType::Int64 => collect_nonzero_typed::<i64>(input, |v| v != 0)?,
                DataType::Float16 => {
                    collect_nonzero_typed::<half::f16>(input, |v| (v.to_bits() & 0x7FFF) != 0)?
                }
                DataType::BFloat16 => {
                    collect_nonzero_typed::<half::bf16>(input, |v| (v.to_bits() & 0x7FFF) != 0)?
                }
                DataType::Float32 => {
                    collect_nonzero_typed::<f32>(input, |v| (v.to_bits() & 0x7FFF_FFFF) != 0)?
                }
                DataType::Float64 => collect_nonzero_typed::<f64>(input, |v| {
                    (v.to_bits() & 0x7FFF_FFFF_FFFF_FFFF) != 0
                })?,
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "NonZero: unsupported input dtype {other:?}"
                    )));
                }
            }
        };

        let nnz = nonzero.len();
        if output.shape != [rank, nnz] {
            return Err(EpError::KernelFailed(format!(
                "NonZero: output shape {:?} does not match expected [{rank}, {nnz}]",
                output.shape
            )));
        }
        if rank == 0 || nnz == 0 {
            return Ok(());
        }
        let total_out = rank.checked_mul(nnz).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "NonZero: output element count overflow ({rank} * {nnz})"
            ))
        })?;
        let strides = contiguous(input.shape);

        #[cfg(target_endian = "little")]
        if output_direct_write_eligible_typed::<i64>(output, total_out, &[]) {
            // SAFETY: input borrow ended before Pass 2, and `output_direct_write_eligible_typed`
            // verified a contiguous aligned host-accessible Int64 output of `total_out` slots.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<i64>>(), total_out)
            };
            fill_nonzero_coords(&nonzero, input.shape, &strides, dst);
            return Ok(());
        }

        let mut staged = Vec::<i64>::new();
        staged.try_reserve_exact(total_out).map_err(|_| {
            EpError::KernelFailed(format!(
                "NonZero: failed to allocate {total_out} output indices; reduce tensor size"
            ))
        })?;
        fill_nonzero_coords(
            &nonzero,
            input.shape,
            &strides,
            &mut staged.spare_capacity_mut()[..total_out],
        );
        // SAFETY: `fill_nonzero_coords` initialized all `total_out` slots.
        unsafe { staged.set_len(total_out) };
        #[cfg(target_endian = "little")]
        {
            write_dense::<i64>(output, &staged)
        }
        #[cfg(not(target_endian = "little"))]
        {
            let byte_len = total_out
                .checked_mul(std::mem::size_of::<i64>())
                .ok_or_else(|| {
                    EpError::KernelFailed("NonZero: output byte length overflow".into())
                })?;
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(byte_len).map_err(|_| {
                EpError::KernelFailed(format!(
                    "NonZero: failed to allocate {byte_len} output bytes; reduce tensor size"
                ))
            })?;
            for &v in &staged {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            write_dense_bytes(output, &bytes)
        }
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        true
    }
}
fn axis(name: &str, raw: i64, rank: usize) -> Result<usize> {
    super::resolve_axis(name, raw, rank)
}
fn contiguous(shape: &[usize]) -> Vec<usize> {
    let mut r = vec![1; shape.len()];
    for d in (0..shape.len()).rev().skip(1) {
        r[d] = r[d + 1] * shape[d + 1];
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ep_api::ExecutionProvider;
    use onnx_runtime_ir::{Attribute, NodeId, ValueId, static_shape};
    #[test]
    fn clip_rejects_mixed_types_and_output_shapes_before_writing() {
        let kernel = ClipKernel {
            min: None,
            max: None,
        };
        let input = Owned::f32(&[3], &[-2., 0.5, 3.]);
        let bound = Owned::i64(&[], &[1]);
        let mut output = Owned::f32(&[3], &[77.; 3]);
        for inputs in [
            vec![input.view(), bound.view()],
            vec![
                input.view(),
                TensorView::absent(DataType::Float32),
                bound.view(),
            ],
        ] {
            let error = kernel
                .execute(&inputs, &mut [output.view_mut()])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("Clip")
                    && error.contains("input")
                    && error.contains("Int64")
                    && error.contains("Float32"),
                "{error}"
            );
            assert_eq!(output.to_f32(), [77.; 3]);
        }
        let mut wrong_type = Owned::zeros(DataType::Float16, &[3]);
        let before = wrong_type.bytes.clone();
        let error = kernel
            .execute(&[input.view()], &mut [wrong_type.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(error.contains("output must match input dtype"), "{error}");
        assert_eq!(wrong_type.bytes, before);
        let mut wrong_shape = Owned::f32(&[1, 3], &[77.; 3]);
        let error = kernel
            .execute(&[input.view()], &mut [wrong_shape.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("shape [3]") && error.contains("[1, 3]"),
            "{error}"
        );
        assert_eq!(wrong_shape.to_f32(), [77.; 3]);
        let bounds = Owned::f32(&[2], &[0., 1.]);
        let error = kernel
            .execute(&[input.view(), bounds.view()], &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("min input 1") && error.contains("one scalar"),
            "{error}"
        );
        assert_eq!(output.to_f32(), [77.; 3]);
    }

    #[test]
    fn clip_rejects_unreadable_views_before_any_payload_access() {
        use onnx_runtime_ep_api::DevicePtr;
        let kernel = ClipKernel {
            min: None,
            max: None,
        };
        let input = Owned::f32(&[3], &[-2., 0.5, 3.]);
        let bound = Owned::f32(&[], &[1.]);
        let mut output = Owned::f32(&[3], &[77.; 3]);
        for index in 0..3 {
            let mut inputs = [input.view(), bound.view(), bound.view()];
            inputs[index].device = onnx_runtime_ir::DeviceId::cuda(0);
            inputs[index].data = DevicePtr(4usize as *const std::ffi::c_void);
            let error = kernel
                .execute(&inputs, &mut [output.view_mut()])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("Clip")
                    && error.contains("Host-accessible")
                    && error.contains(&format!("input {index}")),
                "{error}"
            );
            assert_eq!(output.to_f32(), [77.; 3]);
        }
        let mut unreadable = output.view_mut();
        unreadable.device = onnx_runtime_ir::DeviceId::cuda(0);
        unreadable.data = onnx_runtime_ep_api::DevicePtrMut(4usize as *mut std::ffi::c_void);
        let error = kernel
            .execute(&[input.view()], &mut [unreadable])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("output 0") && error.contains("Host-accessible"),
            "{error}"
        );
        assert_eq!(output.to_f32(), [77.; 3]);
        // Metadata-only rejections must happen before even a valid descriptor's
        // unreadable data pointer is accessed.
        let mut poison = input.view();
        poison.data = DevicePtr(4usize as *const std::ffi::c_void);
        let mut malformed = bound.view();
        malformed.strides = &[1];
        let error = kernel
            .execute(&[poison, malformed], &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("min input 1") && error.contains("rank mismatch"),
            "{error}"
        );
        let mut wrapped = input.view();
        wrapped.data = DevicePtr((usize::MAX - 3) as *const std::ffi::c_void);
        let error = kernel
            .execute(&[wrapped], &mut [output.view_mut()])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("input 0") && error.contains("unaddressable span"),
            "{error}"
        );
        assert_eq!(output.to_f32(), [77.; 3]);
    }

    #[test]
    fn clip_half_overlap_preserves_values_and_empty_validation() {
        let kernel = ClipKernel {
            min: Some(0.),
            max: Some(1.),
        };
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let original = if dtype == DataType::Float16 {
                Owned::f16(&[5], &[-2., 0.5, 3., -1., 77.])
            } else {
                Owned::bf16(&[5], &[-2., 0.5, 3., -1., 77.])
            };
            for offset in [0, 2] {
                let mut backing = original.bytes.clone();
                let ptr = backing.as_mut_ptr();
                let shape = [4];
                let strides = [1];
                let input = TensorView::new(
                    onnx_runtime_ep_api::DevicePtr(ptr.cast()),
                    dtype,
                    &shape,
                    &strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                );
                let output = TensorMut::new(
                    onnx_runtime_ep_api::DevicePtrMut(ptr.cast()),
                    dtype,
                    &shape,
                    &strides,
                    onnx_runtime_ir::DeviceId::cpu(),
                )
                .with_byte_offset(offset);
                kernel.execute(&[input], &mut [output]).unwrap();
                let actual = Owned {
                    bytes: backing[offset..offset + 8].to_vec(),
                    shape: vec![4],
                    strides: vec![1],
                    dtype,
                };
                let values = if dtype == DataType::Float16 {
                    actual.to_f16_as_f32()
                } else {
                    actual.to_bf16_as_f32()
                };
                assert_eq!(values, [0., 0.5, 1., 0.]);
            }
            let empty = Owned::zeros(dtype, &[0]);
            let mut out = Owned::zeros(dtype, &[0]);
            kernel
                .execute(&[empty.view()], &mut [out.view_mut()])
                .unwrap();
            let mismatch = Owned::f32(&[], &[0.]);
            let error = kernel
                .execute(&[empty.view(), mismatch.view()], &mut [out.view_mut()])
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("min input 1") && error.contains("Float32"),
                "{error}"
            );
        }
    }

    #[test]
    fn clip_unaligned_float_storage_uses_the_typed_snapshot() {
        let kernel = ClipKernel {
            min: Some(0.),
            max: Some(1.),
        };
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let original = match dtype {
                DataType::Float32 => Owned::f32(&[4], &[-2., 0.5, 3., -1.]),
                DataType::Float16 => Owned::f16(&[4], &[-2., 0.5, 3., -1.]),
                _ => Owned::bf16(&[4], &[-2., 0.5, 3., -1.]),
            };
            let mut source = vec![0u8; original.bytes.len() + 1];
            source[1..].copy_from_slice(&original.bytes);
            let mut target = vec![77u8; original.bytes.len() + 1];
            let shape = [4];
            let strides = [1];
            let input = TensorView::new(
                onnx_runtime_ep_api::DevicePtr(source.as_ptr().wrapping_add(1).cast()),
                dtype,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let output = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(target.as_mut_ptr().wrapping_add(1).cast()),
                dtype,
                &shape,
                &strides,
                onnx_runtime_ir::DeviceId::cpu(),
            );
            kernel.execute(&[input], &mut [output]).unwrap();
            assert_eq!(target[0], 77);
            let actual = Owned {
                bytes: target[1..].to_vec(),
                shape: vec![4],
                strides: vec![1],
                dtype,
            };
            let values = match dtype {
                DataType::Float32 => actual.to_f32(),
                DataType::Float16 => actual.to_f16_as_f32(),
                _ => actual.to_bf16_as_f32(),
            };
            assert_eq!(values, [0., 0.5, 1., 0.]);
        }
    }

    #[test]
    fn clip_negative_strides_preserve_the_logical_view_and_backing() {
        let kernel = ClipKernel {
            min: Some(0.),
            max: Some(1.),
        };
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let values = [-2., 0.5, 3., -1., 99., 99., 99., 99.];
            let (input, mut output) = match dtype {
                DataType::Float32 => (Owned::f32(&[8], &values), Owned::f32(&[8], &[77.; 8])),
                DataType::Float16 => (Owned::f16(&[8], &values), Owned::f16(&[8], &[77.; 8])),
                _ => (Owned::bf16(&[8], &values), Owned::bf16(&[8], &[77.; 8])),
            };
            let shape = [4];
            let strides = [-1];
            let mut source = input.view();
            source.shape = &shape;
            source.strides = &strides;
            source.byte_offset = 3 * dtype.byte_size();
            let mut target = output.view_mut();
            target.shape = &shape;
            target.strides = &strides;
            target.byte_offset = 3 * dtype.byte_size();
            assert!(onnx_runtime_ir::is_dense(source.shape, source.strides));
            kernel.execute(&[source], &mut [target]).unwrap();
            let actual = match dtype {
                DataType::Float32 => output.to_f32(),
                DataType::Float16 => output.to_f16_as_f32(),
                _ => output.to_bf16_as_f32(),
            };
            assert_eq!(actual, [0., 0.5, 1., 0., 77., 77., 77., 77.]);
        }
    }

    #[test]
    fn clip_exact_half_origin_reads_bound_inputs_before_mutation() {
        let kernel = ClipKernel {
            min: None,
            max: None,
        };
        for dtype in [DataType::Float16, DataType::BFloat16] {
            let encode = |value| {
                if dtype == DataType::Float16 {
                    half::f16::from_f32(value).to_bits()
                } else {
                    half::bf16::from_f32(value).to_bits()
                }
            };
            let mut values = [0.25, -2., 3., 0.75].map(encode);
            let ptr = values.as_mut_ptr();
            let x = TensorView::new(
                onnx_runtime_ep_api::DevicePtr(ptr.cast()),
                dtype,
                &[4],
                &[1],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let minimum = TensorView::new(
                onnx_runtime_ep_api::DevicePtr(ptr.cast()),
                dtype,
                &[],
                &[],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let maximum = TensorView::new(
                onnx_runtime_ep_api::DevicePtr(ptr.wrapping_add(3).cast()),
                dtype,
                &[],
                &[],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            let output = TensorMut::new(
                onnx_runtime_ep_api::DevicePtrMut(ptr.cast()),
                dtype,
                &[4],
                &[1],
                onnx_runtime_ir::DeviceId::cpu(),
            );
            kernel
                .execute(&[x, minimum, maximum], &mut [output])
                .unwrap();
            assert_eq!(values, [0.25, 0.25, 0.75, 0.75].map(encode));
        }
    }

    #[test]
    fn clip_tensor_bounds() {
        let x = Owned::f32(&[3], &[-2., 0.5, 3.]);
        let lo = Owned::f32(&[], &[0.]);
        let hi = Owned::f32(&[], &[1.]);
        let mut y = Owned::zeros_f32(&[3]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_f32(), vec![0., 0.5, 1.]);
    }

    #[test]
    fn clip_supports_int8_defaults_and_f16_tensor_bounds() {
        let x = Owned {
            bytes: vec![(-3i8) as u8, 0, 4],
            shape: vec![3],
            strides: vec![1],
            dtype: DataType::Int8,
        };
        let mut int_out = Owned::zeros(DataType::Int8, &[3]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(&[x.view()], &mut [int_out.view_mut()])
        .unwrap();
        assert_eq!(int_out.bytes, x.bytes);

        let f16 = Owned::f16(&[3], &[-2., 0.5, 3.]);
        let lo = Owned::f16(&[], &[0.]);
        let hi = Owned::f16(&[], &[1.]);
        let mut f16_out = Owned::zeros(DataType::Float16, &[3]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(
            &[f16.view(), lo.view(), hi.view()],
            &mut [f16_out.view_mut()],
        )
        .unwrap();
        assert_eq!(f16_out.to_f16_as_f32(), vec![0., 0.5, 1.]);
    }

    #[test]
    fn clip_bfloat16_matches_widened_reference() {
        let input = Owned::bf16(&[2, 4], &[-3.25, -0.5, 0.25, 1.5, 4.0, 0.75, -1.0, 2.0]);
        let minimum = Owned::bf16(&[], &[-0.75]);
        let maximum = Owned::bf16(&[], &[1.25]);
        let mut output = Owned::zeros(DataType::BFloat16, &[2, 4]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(
            &[input.view(), minimum.view(), maximum.view()],
            &mut [output.view_mut()],
        )
        .unwrap();
        let minimum = minimum.to_bf16_as_f32()[0];
        let maximum = maximum.to_bf16_as_f32()[0];
        let expected: Vec<f32> = input
            .to_bf16_as_f32()
            .into_iter()
            .map(|value| value.clamp(minimum, maximum))
            .collect();
        assert_eq!(output.to_bf16_as_f32(), expected);
    }

    #[test]
    fn clip_clamps_negative_i32_values() {
        let x = Owned::i32(&[5], &[-5, -1, 0, 3, 9]);
        let lo = Owned::i32(&[], &[-2]);
        let hi = Owned::i32(&[], &[4]);
        let mut y = Owned::zeros(DataType::Int32, &[5]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i32(), vec![-2, -1, 0, 3, 4]);
    }

    #[test]
    fn clip_honors_absent_integer_bound_slots() {
        let x = Owned::i32(&[5], &[-5, -1, 0, 3, 9]);
        let lo = Owned::i32(&[], &[-2]);
        let hi = Owned::i32(&[], &[4]);

        let mut lower_only = Owned::zeros(DataType::Int32, &[5]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(
            &[x.view(), lo.view(), TensorView::absent(DataType::Int32)],
            &mut [lower_only.view_mut()],
        )
        .unwrap();
        assert_eq!(lower_only.to_i32(), vec![-2, -1, 0, 3, 9]);

        let mut upper_only = Owned::zeros(DataType::Int32, &[5]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(
            &[x.view(), TensorView::absent(DataType::Int32), hi.view()],
            &mut [upper_only.view_mut()],
        )
        .unwrap();
        assert_eq!(upper_only.to_i32(), vec![-5, -1, 0, 3, 4]);
    }

    #[test]
    fn clip_supports_i64_tensor_bounds() {
        let x = Owned::i64(&[5], &[-9, -2, 0, 4, 12]);
        let lo = Owned::i64(&[], &[-3]);
        let hi = Owned::i64(&[], &[5]);
        let mut y = Owned::zeros(DataType::Int64, &[5]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i64(), vec![-3, -2, 0, 4, 5]);
    }

    #[test]
    fn clip_supports_f64_tensor_bounds() {
        let f64_owned = |shape: &[usize], data: &[f64]| Owned {
            bytes: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
            shape: shape.to_vec(),
            strides: onnx_runtime_ir::compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides"),
            dtype: DataType::Float64,
        };
        let x = f64_owned(&[5], &[-3.5, -1.0, 0.5, 2.0, 8.5]);
        let lo = f64_owned(&[], &[-2.0]);
        let hi = f64_owned(&[], &[4.0]);
        let mut y = Owned::zeros(DataType::Float64, &[5]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
        .unwrap();
        let values: Vec<f64> = y
            .bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|bytes| f64::from_le_bytes(*bytes))
            .collect();
        assert_eq!(values, vec![-2.0, -1.0, 0.5, 2.0, 4.0]);
    }

    #[test]
    fn argmax_last_tie_negative_axis() {
        let x = Owned::f32(&[2, 3], &[1., 4., 4., 3., 2., 1.]);
        let mut y = Owned::zeros(DataType::Int64, &[2]);
        ArgKernel {
            op: ArgOp::Max,
            axis: -1,
            keepdims: false,
            select_last_index: true,
        }
        .execute(&[x.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i64(), vec![2, 0]);
    }

    #[test]
    fn arg_reductions_accept_unaligned_contiguous_f32_logits() {
        use onnx_runtime_ep_api::DevicePtr;
        use onnx_runtime_ir::DeviceId;
        let mut storage = [0u64; 4];
        let len = std::mem::size_of_val(&storage);
        // SAFETY: unique byte access to live all-bits-valid u64 storage.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), len) };
        for (i, value) in [1f32, 4., 4., 5., 0., 0.].iter().enumerate() {
            bytes[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&value.to_le_bytes());
        }
        let input = TensorView::new(
            DevicePtr(bytes.as_ptr().wrapping_add(1).cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        assert!(input.is_contiguous());
        assert!(!input.data_ptr::<f32>().is_aligned());
        for (op, name) in [(ArgOp::Max, "ArgMax"), (ArgOp::Min, "ArgMin")] {
            for last in [false, true] {
                let kernel = ArgKernel {
                    op,
                    axis: -1,
                    keepdims: false,
                    select_last_index: last,
                };
                let mut output = Owned::zeros(DataType::Int64, &[2]);
                assert!(
                    !arg_reduce_contiguous_f32(&kernel, name, &input, &mut output.view_mut())
                        .unwrap()
                );
                kernel.execute(&[input], &mut [output.view_mut()]).unwrap();
                let expected = match (op, last) {
                    (ArgOp::Max, false) => [1, 0],
                    (ArgOp::Max, true) => [2, 0],
                    (ArgOp::Min, false) => [0, 1],
                    (ArgOp::Min, true) => [0, 2],
                };
                assert_eq!(output.to_i64(), expected, "{name} last={last}");
            }
        }
    }

    #[test]
    fn argmax_contiguous_f32_borrows_logits() {
        let values = [1f32, 4., 2., 5., 0., 3.];
        let x = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(values.as_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let mut y = Owned::zeros(DataType::Int64, &[2]);
        let kernel = ArgKernel {
            op: ArgOp::Max,
            axis: -1,
            keepdims: false,
            select_last_index: false,
        };

        assert!(
            arg_reduce_contiguous_f32(&kernel, "ArgMax", &x, &mut y.view_mut()).unwrap(),
            "contiguous Float32 logits must use the borrowed-slice path"
        );
        assert_eq!(y.to_i64(), vec![1, 0]);
    }

    #[test]
    fn argmax_accepts_int64_token_sampler_logits() {
        let x = Owned::i64(&[2, 3], &[1, 4, 4, 3, 2, 1]);
        let mut y = Owned::zeros(DataType::Int64, &[2]);
        ArgKernel {
            op: ArgOp::Max,
            axis: -1,
            keepdims: false,
            select_last_index: true,
        }
        .execute(&[x.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i64(), vec![2, 0]);
    }

    #[test]
    fn argmin_strided_int64_preserves_logical_layout() {
        // Strides [1, 2] transpose the physical [1, 5, 4, 0, 2, 3] storage
        // into logical rows [1, 4, 2] and [5, 0, 3].
        let mut x = Owned::i64(&[2, 3], &[1, 5, 4, 0, 2, 3]);
        x.strides = vec![1, 2];
        let mut y = Owned::zeros(DataType::Int64, &[2]);
        ArgKernel {
            op: ArgOp::Min,
            axis: -1,
            keepdims: false,
            select_last_index: false,
        }
        .execute(&[x.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i64(), vec![0, 1]);
    }

    #[test]
    fn argmin_keepdims_selects_last_tie() {
        let x = Owned::f32(&[2, 3], &[3., 1., 1., 2., 0., 0.]);
        let mut y = Owned::zeros(DataType::Int64, &[2, 1]);
        ArgKernel {
            op: ArgOp::Min,
            axis: 1,
            keepdims: true,
            select_last_index: true,
        }
        .execute(&[x.view()], &mut [y.view_mut()])
        .unwrap();
        assert_eq!(y.to_i64(), vec![2, 2]);
    }

    #[test]
    fn argmax_and_argmin_accept_bfloat16() {
        let input = Owned::bf16(&[2, 4], &[1.25, 4.5, 4.0, -2.0, -3.0, -1.0, -2.0, -1.5]);
        let mut maximum = Owned::zeros(DataType::Int64, &[2]);
        ArgKernel {
            op: ArgOp::Max,
            axis: -1,
            keepdims: false,
            select_last_index: false,
        }
        .execute(&[input.view()], &mut [maximum.view_mut()])
        .unwrap();
        assert_eq!(maximum.to_i64(), vec![1, 1]);

        let mut minimum = Owned::zeros(DataType::Int64, &[2]);
        ArgKernel {
            op: ArgOp::Min,
            axis: -1,
            keepdims: false,
            select_last_index: false,
        }
        .execute(&[input.view()], &mut [minimum.view_mut()])
        .unwrap();
        assert_eq!(minimum.to_i64(), vec![3, 0]);
    }

    #[test]
    fn topk_int32_orders_adjacent_integers_above_float_precision() {
        let input = [16_777_217i32, 16_777_216, -16_777_216, -16_777_217];
        let input = Owned::i32(&[4], &input);
        let count = Owned::i64(&[1], &[4]);
        let mut values = Owned::zeros(DataType::Int32, &[4]);
        let mut indices = Owned::zeros(DataType::Int64, &[4]);
        TopKKernel {
            axis: -1,
            largest: false,
        }
        .execute(
            &[input.view(), count.view()],
            &mut [values.view_mut(), indices.view_mut()],
        )
        .unwrap();
        assert_eq!(indices.to_i64(), [3, 2, 1, 0]);
    }

    #[test]
    fn topk_int64_orders_values_beyond_f64_mantissa_with_stable_ties() {
        let base = 1_i64 << 53;
        // Both base+1 and base round to the exact same f64/f32; exact i64
        // ordering must distinguish them and preserve smaller-index ties.
        let data = [
            base,
            base + 1,
            base + 1,
            i64::MAX,
            i64::MIN,
            i64::MIN + 1,
            base,
        ];
        let input = Owned::i64(&[7], &data);
        let k = Owned::i64(&[1], &[4]);

        let mut values = Owned::zeros(DataType::Int64, &[4]);
        let mut indices = Owned::zeros(DataType::Int64, &[4]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[input.view(), k.view()],
            &mut [values.view_mut(), indices.view_mut()],
        )
        .unwrap();
        assert_eq!(values.to_i64(), [i64::MAX, base + 1, base + 1, base]);
        assert_eq!(indices.to_i64(), [3, 1, 2, 0]);

        let mut min_values = Owned::zeros(DataType::Int64, &[4]);
        let mut min_indices = Owned::zeros(DataType::Int64, &[4]);
        TopKKernel {
            axis: -1,
            largest: false,
        }
        .execute(
            &[input.view(), k.view()],
            &mut [min_values.view_mut(), min_indices.view_mut()],
        )
        .unwrap();
        assert_eq!(min_values.to_i64(), [i64::MIN, i64::MIN + 1, base, base]);
        assert_eq!(min_indices.to_i64(), [4, 5, 0, 6]);
    }

    #[test]
    fn topk_uint64_narrow_ints_and_float64_are_exact() {
        let k = Owned::i64(&[1], &[2]);

        // Uint64 above 2^53.
        let u64_vals = [u64::MAX - 2, u64::MAX, u64::MAX - 1, u64::MAX];
        let u64_in = Owned {
            bytes: u64_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            shape: vec![4],
            strides: vec![1],
            dtype: DataType::Uint64,
        };
        let mut u64_out = Owned::zeros(DataType::Uint64, &[2]);
        let mut u64_idx = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[u64_in.view(), k.view()],
            &mut [u64_out.view_mut(), u64_idx.view_mut()],
        )
        .unwrap();
        assert_eq!(
            to_dense::<u64>(&u64_out.view()).unwrap(),
            [u64::MAX, u64::MAX]
        );
        assert_eq!(u64_idx.to_i64(), [1, 3]);

        // Int8 & Uint8 & Int16 & Uint16.
        let i8_in = Owned {
            bytes: [-128_i8, 127, 127, -1].map(|v| v as u8).to_vec(),
            shape: vec![4],
            strides: vec![1],
            dtype: DataType::Int8,
        };
        let mut i8_out = Owned::zeros(DataType::Int8, &[2]);
        let mut i8_idx = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel {
            axis: -1,
            largest: false,
        }
        .execute(
            &[i8_in.view(), k.view()],
            &mut [i8_out.view_mut(), i8_idx.view_mut()],
        )
        .unwrap();
        assert_eq!(to_dense::<i8>(&i8_out.view()).unwrap(), [-128, -1]);
        assert_eq!(i8_idx.to_i64(), [0, 3]);

        let u16_in = Owned {
            bytes: [65535_u16, 10, 65534, 65535]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            shape: vec![4],
            strides: vec![1],
            dtype: DataType::Uint16,
        };
        let mut u16_out = Owned::zeros(DataType::Uint16, &[2]);
        let mut u16_idx = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[u16_in.view(), k.view()],
            &mut [u16_out.view_mut(), u16_idx.view_mut()],
        )
        .unwrap();
        assert_eq!(to_dense::<u16>(&u16_out.view()).unwrap(), [65535, 65535]);
        assert_eq!(u16_idx.to_i64(), [0, 3]);

        // Float64 values that collapse in f32 (1e10 + 1.0 == 1e10 in f32).
        let f64_vals = [1e10_f64, 1e10_f64 + 1.0, 1e10_f64 + 2.0, 1e10_f64 + 1.0];
        let f64_in = Owned {
            bytes: f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            shape: vec![4],
            strides: vec![1],
            dtype: DataType::Float64,
        };
        let mut f64_out = Owned::zeros(DataType::Float64, &[2]);
        let mut f64_idx = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[f64_in.view(), k.view()],
            &mut [f64_out.view_mut(), f64_idx.view_mut()],
        )
        .unwrap();
        assert_eq!(
            to_dense::<f64>(&f64_out.view()).unwrap(),
            [1e10_f64 + 2.0, 1e10_f64 + 1.0]
        );
        assert_eq!(f64_idx.to_i64(), [2, 1]);
    }

    #[test]
    fn topk_float_treats_signed_zeros_as_ties_and_ranks_all_nans_above_numbers() {
        let k2 = Owned::i64(&[1], &[2]);
        let k5 = Owned::i64(&[1], &[5]);
        let neg_nan_f32 = f32::from_bits(0xffc0_0001);
        let pos_nan_f32 = f32::from_bits(0x7fc0_0002);
        let neg_nan_f64 = f64::from_bits(0xfff8_0000_0000_0001);
        let pos_nan_f64 = f64::from_bits(0x7ff8_0000_0000_0002);

        // Signed-zero ties: [-0.0, +0.0] must select index 0 first for both largest=1 and largest=0.
        let zeros_f32 = Owned::f32(&[2], &[-0.0, 0.0]);
        for largest in [true, false] {
            let mut v = Owned::zeros_f32(&[2]);
            let mut idx = Owned::zeros(DataType::Int64, &[2]);
            TopKKernel { axis: -1, largest }
                .execute(
                    &[zeros_f32.view(), k2.view()],
                    &mut [v.view_mut(), idx.view_mut()],
                )
                .unwrap();
            assert_eq!(idx.to_i64(), [0, 1], "f32 signed zero largest={largest}");
        }

        let zeros_f64 = Owned {
            bytes: [-0.0_f64, 0.0_f64]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            shape: vec![2],
            strides: vec![1],
            dtype: DataType::Float64,
        };
        for largest in [true, false] {
            let mut v = Owned::zeros(DataType::Float64, &[2]);
            let mut idx = Owned::zeros(DataType::Int64, &[2]);
            TopKKernel { axis: -1, largest }
                .execute(
                    &[zeros_f64.view(), k2.view()],
                    &mut [v.view_mut(), idx.view_mut()],
                )
                .unwrap();
            assert_eq!(idx.to_i64(), [0, 1], "f64 signed zero largest={largest}");
        }

        // Negative and positive NaNs rank above all numbers (including +/-inf)
        // and tie-break by ascending index in both largest=true and largest=false.
        let nans_f32 = Owned::f32(
            &[5],
            &[
                1.0,
                neg_nan_f32,
                pos_nan_f32,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ],
        );
        let mut v_max = Owned::zeros_f32(&[5]);
        let mut idx_max = Owned::zeros(DataType::Int64, &[5]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[nans_f32.view(), k5.view()],
            &mut [v_max.view_mut(), idx_max.view_mut()],
        )
        .unwrap();
        assert_eq!(idx_max.to_i64(), [1, 2, 3, 0, 4]);

        let mut v_min = Owned::zeros_f32(&[5]);
        let mut idx_min = Owned::zeros(DataType::Int64, &[5]);
        TopKKernel {
            axis: -1,
            largest: false,
        }
        .execute(
            &[nans_f32.view(), k5.view()],
            &mut [v_min.view_mut(), idx_min.view_mut()],
        )
        .unwrap();
        assert_eq!(idx_min.to_i64(), [4, 0, 3, 1, 2]);

        let nans_f64 = Owned {
            bytes: [
                1.0_f64,
                neg_nan_f64,
                pos_nan_f64,
                f64::INFINITY,
                f64::NEG_INFINITY,
            ]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
            shape: vec![5],
            strides: vec![1],
            dtype: DataType::Float64,
        };
        let mut v64_max = Owned::zeros(DataType::Float64, &[5]);
        let mut idx64_max = Owned::zeros(DataType::Int64, &[5]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[nans_f64.view(), k5.view()],
            &mut [v64_max.view_mut(), idx64_max.view_mut()],
        )
        .unwrap();
        assert_eq!(idx64_max.to_i64(), [1, 2, 3, 0, 4]);

        let mut v64_min = Owned::zeros(DataType::Float64, &[5]);
        let mut idx64_min = Owned::zeros(DataType::Int64, &[5]);
        TopKKernel {
            axis: -1,
            largest: false,
        }
        .execute(
            &[nans_f64.view(), k5.view()],
            &mut [v64_min.view_mut(), idx64_min.view_mut()],
        )
        .unwrap();
        assert_eq!(idx64_min.to_i64(), [4, 0, 3, 1, 2]);
    }

    #[test]
    fn topk_bfloat16_values_match_widened_reference() {
        let input = Owned::bf16(
            &[2, 5],
            &[2.25, 5.5, 1.0, 4.25, -1.0, -3.0, 0.5, 7.0, 6.5, 2.0],
        );
        let count = Owned::i64(&[], &[3]);
        let mut values = Owned::zeros(DataType::BFloat16, &[2, 3]);
        let mut indices = Owned::zeros(DataType::Int64, &[2, 3]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(
            &[input.view(), count.view()],
            &mut [values.view_mut(), indices.view_mut()],
        )
        .unwrap();
        assert_eq!(
            values.to_bf16_as_f32(),
            vec![5.5, 4.25, 2.25, 7.0, 6.5, 2.0]
        );
        assert_eq!(indices.to_i64(), vec![1, 3, 0, 2, 3, 4]);
    }

    #[test]
    fn topk_24_bfloat16_values_and_indices() {
        let ep = CpuExecutionProvider::new().unwrap();
        let mut node = Node::new(
            NodeId(0),
            "TopK",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2), ValueId(3)],
        );
        let shapes = [static_shape([6_usize]), static_shape([1_usize])];
        let claim = |node: &Node, opset, dtype| {
            ep.supports_op(node, opset, &shapes, &[dtype, DataType::Int64], &[])
        };
        let input = Owned::bf16(&[6], &[4.5, 4.5, 0.25, -2.5, -2.5, -2.5]);
        let count = Owned::i64(&[1], &[2]);
        for (largest, expected_values, expected_indices) in
            [(1, [4.5, 4.5], [0, 1]), (0, [-2.5, -2.5], [3, 4])]
        {
            node.attributes
                .insert("largest".into(), Attribute::Int(largest));
            assert!(claim(&node, 24, DataType::BFloat16).is_supported());
            let kernel = ep.get_kernel(&node, &[vec![6], vec![1]], 24).unwrap();
            let mut values = Owned::zeros(DataType::BFloat16, &[2]);
            let mut indices = Owned::zeros(DataType::Int64, &[2]);
            kernel
                .execute(
                    &[input.view(), count.view()],
                    &mut [values.view_mut(), indices.view_mut()],
                )
                .unwrap();
            assert_eq!(
                values.to_bf16_as_f32(),
                expected_values,
                "largest={largest}"
            );
            assert_eq!(indices.to_i64(), expected_indices, "largest={largest}");
        }
    }

    #[test]
    fn nonzero_accepts_bfloat16() {
        let input = Owned::bf16(&[2, 3], &[0.0, -0.0, 2.5, -1.0, 0.0, 3.0]);
        let mut output = Owned::zeros(DataType::Int64, &[2, 3]);
        NonZeroKernel
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_i64(), vec![0, 1, 1, 2, 0, 2]);
    }

    #[test]
    fn nonzero_accepts_bool() {
        // Same true positions as the bf16 case above: (0,1), (0,2), (1,2).
        let input = Owned::bool_(&[2, 3], &[false, true, true, false, false, true]);
        let mut output = Owned::zeros(DataType::Int64, &[2, 3]);
        NonZeroKernel
            .execute(&[input.view()], &mut [output.view_mut()])
            .unwrap();
        assert_eq!(output.to_i64(), vec![0, 0, 1, 1, 2, 2]);
    }

    #[test]
    fn topk_and_nonzero() {
        let x = Owned::f32(&[4], &[2., 5., 1., 4.]);
        let k = Owned::i64(&[], &[2]);
        let mut v = Owned::zeros_f32(&[2]);
        let mut i = Owned::zeros(DataType::Int64, &[2]);
        TopKKernel {
            axis: -1,
            largest: true,
        }
        .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
        .unwrap();
        assert_eq!(v.to_f32(), vec![5., 4.]);
        assert_eq!(i.to_i64(), vec![1, 3]);
        let z = Owned::f32(&[2, 2], &[0., 3., 4., 0.]);
        let mut o = Owned::zeros(DataType::Int64, &[2, 2]);
        NonZeroKernel
            .execute(&[z.view()], &mut [o.view_mut()])
            .unwrap();
        assert_eq!(o.to_i64(), vec![0, 1, 1, 0]);
    }

    #[test]
    fn topk_non_final_axis_uses_k_major_layout() {
        // Shape [2,3,2], axis=1 (width=3, inner=2), k=2. This is the case the
        // old push-order layout got wrong: with inner>1 and k>1 the winners must
        // land in k-major `[outer=2][k=2][inner=2]` order, not `[outer][inner][k]`.
        // Column i=0 down axis 1: [1,5,3] -> top2 values [5,3] idx [1,2].
        // Column i=1 down axis 1: [2,0,4] -> top2 values [4,2] idx [2,0].
        // outer=1 mirrors with +10 so the two outers are distinguishable.
        let x = Owned::f32(
            &[2, 3, 2],
            &[
                1., 2., 5., 0., 3., 4., // outer 0: rows (1,2),(5,0),(3,4)
                11., 12., 15., 10., 13., 14., // outer 1
            ],
        );
        let k = Owned::i64(&[], &[2]);
        let mut v = Owned::zeros_f32(&[2, 2, 2]);
        let mut i = Owned::zeros(DataType::Int64, &[2, 2, 2]);
        TopKKernel {
            axis: 1,
            largest: true,
        }
        .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
        .unwrap();
        // k-major: [ [rank0_i0, rank0_i1], [rank1_i0, rank1_i1] ] per outer.
        assert_eq!(v.to_f32(), vec![5., 4., 3., 2., 15., 14., 13., 12.]);
        assert_eq!(i.to_i64(), vec![1, 2, 2, 0, 1, 2, 2, 0]);
    }

    #[test]
    fn topk_first_axis_is_k_major() {
        // Shape [3,2], axis=0 (width=3, inner=2), k=2.
        // Column 0: [2,4,1] -> top2 [4,2] idx [1,0]. Column 1: [5,0,3] -> [5,3] idx [0,2].
        let x = Owned::f32(&[3, 2], &[2., 5., 4., 0., 1., 3.]);
        let k = Owned::i64(&[], &[2]);
        let mut v = Owned::zeros_f32(&[2, 2]);
        let mut i = Owned::zeros(DataType::Int64, &[2, 2]);
        TopKKernel {
            axis: 0,
            largest: true,
        }
        .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
        .unwrap();
        assert_eq!(v.to_f32(), vec![4., 5., 2., 3.]);
        assert_eq!(i.to_i64(), vec![1, 0, 0, 2]);
    }

    #[test]
    fn topk_partial_select_breaks_ties_by_index() {
        // k < width with duplicate values forces the introselect partition to
        // resolve ties: ONNX requires the lower index to win. Shape [1,6], k=3.
        // Values [5,5,5,5,1,2] -> top3 must be indices [0,1,2] (the three
        // lowest indices among the tied 5.0s), NOT any partition-dependent set.
        let x = Owned::f32(&[1, 6], &[5., 5., 5., 5., 1., 2.]);
        let k = Owned::i64(&[], &[3]);
        let mut v = Owned::zeros_f32(&[1, 3]);
        let mut i = Owned::zeros(DataType::Int64, &[1, 3]);
        TopKKernel {
            axis: 1,
            largest: true,
        }
        .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
        .unwrap();
        assert_eq!(v.to_f32(), vec![5., 5., 5.]);
        assert_eq!(i.to_i64(), vec![0, 1, 2]);
    }

    #[test]
    fn topk_smallest_partial_select() {
        // largest=false with k < width, exercising the ascending partition.
        // [7,3,9,1,5] -> smallest 2 are [1,3] at indices [3,1].
        let x = Owned::f32(&[1, 5], &[7., 3., 9., 1., 5.]);
        let k = Owned::i64(&[], &[2]);
        let mut v = Owned::zeros_f32(&[1, 2]);
        let mut i = Owned::zeros(DataType::Int64, &[1, 2]);
        TopKKernel {
            axis: 1,
            largest: false,
        }
        .execute(&[x.view(), k.view()], &mut [v.view_mut(), i.view_mut()])
        .unwrap();
        assert_eq!(v.to_f32(), vec![1., 3.]);
        assert_eq!(i.to_i64(), vec![3, 1]);
    }

    #[test]
    fn topk_all_selection_strategies_validation_and_parallel_aliasing() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering as AtomicOrdering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel TopK Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Reject non-host devices and mismatched output shapes before writing.
        let ok_in = Owned::f32(&[2, 4], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let ok_k = Owned::i64(&[1], &[2]);
        let mut ok_v = Owned::zeros_f32(&[2, 2]);
        let mut ok_i = Owned::zeros(DataType::Int64, &[2, 2]);
        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2, 4],
            &[4, 1],
            DeviceId::cuda(0),
        );
        let mut bad_shape_v = Owned::zeros_f32(&[4]);
        let kernel = TopKKernel {
            axis: -1,
            largest: true,
        };
        assert!(
            kernel
                .execute(
                    &[gpu_in, ok_k.view()],
                    &mut [ok_v.view_mut(), ok_i.view_mut()]
                )
                .unwrap_err()
                .to_string()
                .contains("non-host")
        );
        assert!(
            kernel
                .execute(
                    &[ok_in.view(), ok_k.view()],
                    &mut [bad_shape_v.view_mut(), ok_i.view_mut()]
                )
                .unwrap_err()
                .to_string()
                .contains("shape")
        );

        // 1b. Empty TopK (k == 0) must still reject unsupported input dtypes.
        {
            let bool_in = Owned::zeros(DataType::Bool, &[4]);
            let k0 = Owned::i64(&[1], &[0]);
            let mut empty_v = Owned::zeros(DataType::Bool, &[0]);
            let mut empty_i = Owned::zeros(DataType::Int64, &[0]);
            assert!(
                kernel
                    .execute(
                        &[bool_in.view(), k0.view()],
                        &mut [empty_v.view_mut(), empty_i.view_mut()]
                    )
                    .unwrap_err()
                    .to_string()
                    .contains("unsupported input dtype")
            );
        }

        // 2. Reference parity across all 4 selection paths (k=1, stack k<=16,
        //    bounded heap k<=width/8, general select_nth k>width/8) with ties,
        //    signed zeros, +/-Inf, and NaNs.
        let width = 200usize;
        let lane: Vec<f32> = (0..width)
            .map(|j| match j {
                3 => f32::NAN,
                19 => -0.0,
                42 => 0.0,
                77 => f32::INFINITY,
                111 => f32::NEG_INFINITY,
                150 => f32::NAN,
                _ => ((j * 37) % 19) as f32 - 9.0,
            })
            .collect();
        let x_lane = Owned::f32(&[1, width], &lane);
        for largest in [true, false] {
            let mut ref_pairs: Vec<(f32, usize)> = lane
                .iter()
                .copied()
                .enumerate()
                .map(|(i, v)| (v, i))
                .collect();
            ref_pairs.sort_by(|&(va, ia), &(vb, ib)| topk_order(va, vb, ia, ib, largest));
            for k in [0usize, 1, 8, 16, 20, 64, width] {
                let k_t = Owned::i64(&[1], &[k as i64]);
                let mut v = Owned::zeros_f32(&[1, k]);
                let mut idx = Owned::zeros(DataType::Int64, &[1, k]);
                TopKKernel { axis: -1, largest }
                    .execute(
                        &[x_lane.view(), k_t.view()],
                        &mut [v.view_mut(), idx.view_mut()],
                    )
                    .unwrap();
                let exp_v: Vec<u32> = ref_pairs[..k]
                    .iter()
                    .map(|&(val, _)| val.to_bits())
                    .collect();
                let got_v: Vec<u32> = v.to_f32().iter().map(|val| val.to_bits()).collect();
                let exp_i: Vec<i64> = ref_pairs[..k].iter().map(|&(_, i)| i as i64).collect();
                assert_eq!(
                    got_v, exp_v,
                    "TopK values mismatch for k={k} largest={largest}"
                );
                assert_eq!(
                    idx.to_i64(),
                    exp_i,
                    "TopK indices mismatch for k={k} largest={largest}"
                );
            }
        }

        // 3. Conflicting output bindings (both contiguous overlap and mixed
        //    strided+contiguous overlap) must be rejected before writing, while
        //    input/output aliasing stages safely and preserves exact results.
        {
            let mut raw = [0i64; 4];
            let base = raw.as_mut_ptr();
            let src = Owned::i64(&[4], &[30, 10, 40, 20]);
            let k2 = Owned::i64(&[1], &[2]);
            let v_contig = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cpu(),
            );
            let i_contig = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cpu(),
            );
            assert!(
                TopKKernel {
                    axis: 0,
                    largest: true,
                }
                .execute(&[src.view(), k2.view()], &mut [v_contig, i_contig])
                .unwrap_err()
                .to_string()
                .contains("overlapping")
            );

            // Mixed strided values [1, 3] overlapping contiguous indices [0, 1].
            let v_strided = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Int64,
                &[2],
                &[2],
                DeviceId::cpu(),
            );
            let i_direct = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cpu(),
            );
            assert!(
                TopKKernel {
                    axis: 0,
                    largest: true,
                }
                .execute(&[src.view(), k2.view()], &mut [v_strided, i_direct])
                .unwrap_err()
                .to_string()
                .contains("overlapping")
            );
            assert_eq!(
                raw,
                [0, 0, 0, 0],
                "rejected overlap must not mutate outputs"
            );

            // Disjoint interleaved strided outputs inside one shared allocation
            // (values at {0, 3}, indices at {1, 2}) must succeed cleanly.
            let v_interleaved = TensorMut::new(
                DevicePtrMut(base.cast()),
                DataType::Int64,
                &[2],
                &[3],
                DeviceId::cpu(),
            );
            let i_interleaved = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cpu(),
            );
            TopKKernel {
                axis: 0,
                largest: true,
            }
            .execute(
                &[src.view(), k2.view()],
                &mut [v_interleaved, i_interleaved],
            )
            .unwrap();
            assert_eq!(raw, [40, 2, 0, 30]);

            // Input/output aliasing (values output overlaps input 0) stages safely.
            let mut aliased = [30i64, 10, 40, 20];
            let a_base = aliased.as_mut_ptr();
            let in_view = TensorView::new(
                DevicePtr(a_base.cast_const().cast()),
                DataType::Int64,
                &[4],
                &[1],
                DeviceId::cpu(),
            );
            let v_alias = TensorMut::new(
                DevicePtrMut(a_base.cast()),
                DataType::Int64,
                &[2],
                &[1],
                DeviceId::cpu(),
            );
            let mut idx_out = Owned::zeros(DataType::Int64, &[2]);
            TopKKernel {
                axis: 0,
                largest: true,
            }
            .execute(&[in_view, k2.view()], &mut [v_alias, idx_out.view_mut()])
            .unwrap();
            assert_eq!(&aliased[..2], &[40, 30]);
            assert_eq!(idx_out.to_i64(), vec![2, 0]);
        }

        // 4. Parallel dispatch (inner == 1 and inner > 1) under real native pool
        //    and Miri strict provenance.
        let (p_outer, p_width, p_inner, p_k) = if cfg!(miri) {
            (4usize, 12usize, 3usize, 4usize)
        } else {
            (32usize, 128usize, 8usize, 6usize)
        };
        for (shape, axis_val) in [
            (vec![p_outer * p_inner, p_width], 1i64),
            (vec![p_outer, p_width, p_inner], 1i64),
        ] {
            let total: usize = shape.iter().product();
            let data: Vec<f32> = (0..total)
                .map(|j| ((j * 53 + 11) % 97) as f32 - 48.0)
                .collect();
            let x = Owned::f32(&shape, &data);
            let k_t = Owned::i64(&[1], &[p_k as i64]);
            let mut out_shape = shape.clone();
            out_shape[axis_val as usize] = p_k;
            let mut v = Owned::zeros_f32(&out_shape);
            let mut idx = Owned::zeros(DataType::Int64, &out_shape);

            let before = PARALLEL_TOPK_NATIVE_DISPATCHES.load(AtomicOrdering::Relaxed);
            TopKKernel {
                axis: axis_val,
                largest: true,
            }
            .execute(&[x.view(), k_t.view()], &mut [v.view_mut(), idx.view_mut()])
            .unwrap();
            let after = PARALLEL_TOPK_NATIVE_DISPATCHES.load(AtomicOrdering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "TopK shape={shape:?} expected Backend::Native parallel dispatch"
                );
            }

            let ax = axis_val as usize;
            let o_dim: usize = shape[..ax].iter().product();
            let i_dim: usize = shape[ax + 1..].iter().product();
            let got_v = v.to_f32();
            let got_i = idx.to_i64();
            for o in 0..o_dim {
                for i in 0..i_dim {
                    let mut lane_ref: Vec<(f32, usize)> = (0..p_width)
                        .map(|j| (data[(o * p_width + j) * i_dim + i], j))
                        .collect();
                    lane_ref.sort_by(|&(va, ia), &(vb, ib)| topk_order(va, vb, ia, ib, true));
                    for (rank, &(ev, ei)) in lane_ref[..p_k].iter().enumerate() {
                        let dst = (o * p_k + rank) * i_dim + i;
                        assert_eq!(got_v[dst].to_bits(), ev.to_bits());
                        assert_eq!(got_i[dst], ei as i64);
                    }
                }
            }
        }
    }

    #[test]
    fn non_max_suppression_filters_overlaps_per_class() {
        let boxes = Owned::f32(
            &[1, 3, 4],
            &[
                0., 0., 1., 1., // box 0
                0., 0., 0.9, 0.9, // box 1 overlaps box 0
                2., 2., 3., 3., // box 2 is disjoint
            ],
        );
        let scores = Owned::f32(&[1, 2, 3], &[0.9, 0.8, 0.7, 0.1, 0.95, 0.2]);
        let max_output = Owned::i64(&[], &[2]);
        let iou = Owned::f32(&[], &[0.5]);
        let score = Owned::f32(&[], &[0.15]);
        let mut output = Owned::zeros(DataType::Int64, &[4, 3]);
        NonMaxSuppressionKernel {
            center_point_box: 0,
        }
        .execute(
            &[
                boxes.view(),
                scores.view(),
                max_output.view(),
                iou.view(),
                score.view(),
            ],
            &mut [output.view_mut()],
        )
        .unwrap();
        assert_eq!(output.to_i64(), vec![0, 0, 0, 0, 0, 2, 0, 1, 1, 0, 1, 2]);
    }

    #[test]
    fn nms_kernel_sized_selects_once_and_owns_exact_output() {
        NMS_SELECTION_RUNS.with(|runs| runs.set(0));
        let boxes = Owned::f32(
            &[1, 3, 4],
            &[
                0., 0., 1., 1., //
                0., 0., 0.9, 0.9, //
                2., 2., 3., 3.,
            ],
        );
        let scores = Owned::f32(&[1, 2, 3], &[0.9, 0.8, 0.7, 0.1, 0.95, 0.2]);
        let max_output = Owned::i64(&[], &[2]);
        let iou = Owned::f32(&[], &[0.5]);
        let score = Owned::f32(&[], &[0.15]);
        let outputs = NonMaxSuppressionKernel {
            center_point_box: 0,
        }
        .execute_kernel_sized(
            &[
                boxes.view(),
                scores.view(),
                max_output.view(),
                iou.view(),
                score.view(),
            ],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(NMS_SELECTION_RUNS.with(std::cell::Cell::get), 1);
        let output = outputs[0].as_ref().unwrap();
        assert_eq!(output.dtype, DataType::Int64);
        assert_eq!(output.shape, [4, 3]);
        assert_eq!(
            output
                .bytes
                .chunks_exact(8)
                .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>(),
            [0, 0, 0, 0, 0, 2, 0, 1, 1, 0, 1, 2]
        );
    }

    #[test]
    fn nms_center_point_and_threshold_semantics_are_distinct() {
        let center_boxes = [
            0.0, 0.0, 4.0, 2.0, //
            1.5, 0.0, 4.0, 2.0, //
            10.0, 10.0, 2.0, 2.0,
        ];
        let selected = non_max_suppression(
            &center_boxes,
            &[1, 3, 4],
            &[0.9, 0.8, 0.7],
            &[1, 1, 3],
            3,
            0.4,
            0.75,
            1,
        )
        .unwrap();
        assert_eq!(selected, [[0, 0, 0]]);

        let selected = non_max_suppression(
            &center_boxes,
            &[1, 3, 4],
            &[0.9, 0.8, 0.7],
            &[1, 1, 3],
            3,
            0.4,
            0.65,
            1,
        )
        .unwrap();
        assert_eq!(selected, [[0, 0, 0], [0, 0, 2]]);
    }

    #[test]
    fn nms_multi_batch_class_order_zero_and_empty_edges() {
        let boxes = [
            0., 0., 1., 1., 2., 2., 3., 3., // batch 0
            0., 0., 1., 1., 2., 2., 3., 3., // batch 1
        ];
        let scores = [
            0.4, 0.9, 0.8, 0.1, // batch 0 classes 0,1
            0.7, 0.6, 0.2, 0.95, // batch 1 classes 0,1
        ];
        assert_eq!(
            non_max_suppression(&boxes, &[2, 2, 4], &scores, &[2, 2, 2], 1, 0.5, 0.0, 0).unwrap(),
            [[0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 1]]
        );
        assert!(
            non_max_suppression(&boxes, &[2, 2, 4], &scores, &[2, 2, 2], 0, 0.5, 0.0, 0)
                .unwrap()
                .is_empty()
        );
        assert!(
            non_max_suppression(&[], &[1, 0, 4], &[], &[1, 2, 0], 3, 0.5, 0.0, 0)
                .unwrap()
                .is_empty()
        );
        assert!(
            non_max_suppression(&boxes, &[2, 2, 4], &scores, &[2, 2, 2], 2, 0.5, 2.0, 0)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn nms_nan_scores_and_threshold_boundaries_follow_strict_score_filter() {
        let boxes = [0., 0., 1., 1., 2., 2., 3., 3., 4., 4., 5., 5.];
        let scores = [f32::NAN, 0.5, 0.500_001];
        assert_eq!(
            non_max_suppression(&boxes, &[1, 3, 4], &scores, &[1, 1, 3], 3, 0.5, 0.5, 0).unwrap(),
            [[0, 0, 2]]
        );
    }

    #[test]
    fn nms_equal_scores_keep_lower_box_indices_first() {
        let boxes = [
            0., 0., 1., 1., //
            2., 2., 3., 3., //
            4., 4., 5., 5.,
        ];
        assert_eq!(
            non_max_suppression(
                &boxes,
                &[1, 3, 4],
                &[0.5, 0.5, 0.5],
                &[1, 1, 3],
                3,
                0.5,
                0.0,
                0,
            )
            .unwrap(),
            [[0, 0, 0], [0, 0, 1], [0, 0, 2]]
        );
    }

    #[test]
    fn nms_optional_inputs_and_strided_host_tensors_work() {
        let boxes = Owned::f32(
            &[1, 6, 4],
            &[
                0., 0., 1., 1., 99., 99., 99., 99., //
                0., 0., 0.9, 0.9, 99., 99., 99., 99., //
                2., 2., 3., 3., 99., 99., 99., 99.,
            ],
        )
        .with_view(&[1, 3, 4], &[24, 8, 1]);
        let scores = Owned::f32(&[1, 1, 6], &[0.9, 99., 0.8, 99., 0.7, 99.])
            .with_view(&[1, 1, 3], &[6, 6, 2]);
        let output = NonMaxSuppressionKernel {
            center_point_box: 0,
        }
        .execute_kernel_sized(
            &[boxes.view(), scores.view()],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(output[0].as_ref().unwrap().shape, [0, 3]);

        let max_output = Owned::i64(&[], &[2]);
        let output = NonMaxSuppressionKernel {
            center_point_box: 0,
        }
        .execute_kernel_sized(
            &[
                boxes.view(),
                scores.view(),
                max_output.view(),
                TensorView::absent(DataType::Float32),
                TensorView::absent(DataType::Float32),
            ],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap();
        assert_eq!(output[0].as_ref().unwrap().shape, [2, 3]);
    }

    #[test]
    fn nms_device_gate_precedes_selection() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr};
        use onnx_runtime_ir::compute_contiguous_strides;

        NMS_SELECTION_RUNS.with(|runs| runs.set(0));
        let shape = [1, 1, 4];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let view = TensorView::new(
            DevicePtr(std::ptr::dangling()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cuda(0),
        );
        let scores = Owned::f32(&[1, 1, 1], &[0.9]);
        let error = NonMaxSuppressionKernel {
            center_point_box: 0,
        }
        .execute_kernel_sized(
            &[view, scores.view()],
            &[true],
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
        .unwrap_err();
        assert!(error.to_string().contains("host-only"));
        assert_eq!(NMS_SELECTION_RUNS.with(std::cell::Cell::get), 0);
    }

    /// Proves the fast path fires on contiguous f32 input.
    ///
    #[test]
    fn clip_f32_fast_path_fires_on_contiguous_input() {
        let before = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
        // 1×3×8×8 mimics a small spatial feature map (contiguous f32).
        let data: Vec<f32> = (0..192).map(|i| (i as f32) * 0.1 - 5.0).collect();
        let x = Owned::f32(&[1, 3, 8, 8], &data);
        let lo = Owned::f32(&[], &[0.0]);
        let hi = Owned::f32(&[], &[6.0]);
        let mut y = Owned::zeros_f32(&[1, 3, 8, 8]);
        let kernel = ClipKernel {
            min: None,
            max: None,
        };
        let inputs = [x.view(), lo.view(), hi.view()];
        validate_clip_storage::<f32>(&inputs, &y.view_mut()).unwrap();
        let handled = clip_dense(&kernel, &inputs, &mut y.view_mut()).unwrap();
        assert!(handled, "fast path declined contiguous f32 input");
        let after = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            after > before,
            "CLIP_F32_FAST_TEST_HITS did not increment: before={before} after={after}"
        );
    }

    #[test]
    fn clip_f32_fast_path_matches_scalar_reference() {
        // Verify NEON SIMD path produces identical results to scalar clamp.
        let data: Vec<f32> = (0..300)
            .map(|i| ((i as f32) * 0.037 - 4.5).sin() * 10.0)
            .collect();
        let min_val = -2.5f32;
        let max_val = 3.7f32;
        let x = Owned::f32(&[300], &data);
        let lo = Owned::f32(&[], &[min_val]);
        let hi = Owned::f32(&[], &[max_val]);
        let mut y = Owned::zeros_f32(&[300]);
        ClipKernel {
            min: None,
            max: None,
        }
        .execute(&[x.view(), lo.view(), hi.view()], &mut [y.view_mut()])
        .unwrap();
        let result = y.to_f32();
        for (i, (&src, &out)) in data.iter().zip(result.iter()).enumerate() {
            let expected = src.max(min_val).min(max_val);
            assert_eq!(
                out, expected,
                "mismatch at index {i}: src={src}, got={out}, expected={expected}"
            );
        }
    }

    /// Documents the NaN semantics of the fast Clip path.
    ///
    /// NaN propagates on all platforms, matching the old `clip_typed<T>` behaviour
    /// which used `PartialOrd` comparisons (NaN < x and NaN > x are both false,
    /// so both clamp arms are skipped and NaN passes through).
    ///
    /// On aarch64 the NEON bulk uses `FMAX`/`FMIN` (NaN-propagating). The scalar
    /// tail and non-aarch64 fallback use explicit PartialOrd comparisons via
    /// `clamp_nan_propagating`. This guarantees identical NaN semantics across
    /// all targets and is a no-behaviour-change from the old path on every
    /// supported platform.
    #[test]
    fn clip_f32_fast_path_nan_semantics() {
        let before = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
        let data = [f32::NAN, 1.0, f32::NAN, -f32::NAN, 3.0];
        let x = Owned::f32(&[5], &data);
        let lo = Owned::f32(&[], &[0.0]);
        let hi = Owned::f32(&[], &[6.0]);
        let mut y = Owned::zeros_f32(&[5]);
        let kernel = ClipKernel {
            min: None,
            max: None,
        };
        let inputs = [x.view(), lo.view(), hi.view()];
        validate_clip_storage::<f32>(&inputs, &y.view_mut()).unwrap();
        let handled = clip_dense(&kernel, &inputs, &mut y.view_mut()).unwrap();
        assert!(handled, "fast path declined contiguous f32 input");
        let after = CLIP_F32_FAST_TEST_HITS.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            after > before,
            "fast path did not fire for NaN test: before={before} after={after}"
        );
        let result = y.to_f32();
        // NaN propagates on all platforms — no behaviour change from old path.
        assert!(result[0].is_nan(), "NaN must propagate (index 0)");
        assert_eq!(result[1], 1.0);
        assert!(result[2].is_nan(), "NaN must propagate (index 2)");
        assert!(result[3].is_nan(), "-NaN must propagate (index 3)");
        assert_eq!(result[4], 3.0);
    }

    #[test]
    fn clip_f64_int_parallel_inplace_and_nonzero_f64_direct_miri() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        // 1. Clip Float64 & Int32: parallel direct uninit write, exact in-place,
        //    and NaN propagation.
        let n = if cfg!(miri) { 80usize } else { 70_000usize };
        let f64_in: Vec<f64> = (0..n)
            .map(|i| match i {
                0 => f64::NAN,
                1 => -1.0e100,
                2 => 1.0e100,
                _ => ((i % 25) as f64 - 12.0) * 1.25,
            })
            .collect();
        let lo = -5.0f64;
        let hi = 7.5f64;
        let shape = [n];
        let strides = [1i64];
        let mut uninit = vec![MaybeUninit::<f64>::uninit(); n];
        let iv = TensorView::new(
            DevicePtr(f64_in.as_ptr().cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let lo_v = TensorView::new(
            DevicePtr((&lo as *const f64).cast()),
            DataType::Float64,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let hi_v = TensorView::new(
            DevicePtr((&hi as *const f64).cast()),
            DataType::Float64,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let clip = ClipKernel {
            min: None,
            max: None,
        };
        clip.execute(&[iv, lo_v, hi_v], &mut [ov]).unwrap();
        let got: Vec<f64> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert!(got[0].is_nan());
        assert_eq!(got[1], lo);
        assert_eq!(got[2], hi);
        assert_eq!(got[3], -5.0);

        // Exact same-origin in-place Int32 Clip with scalar bound aliasing output.
        let mut i32_buf: Vec<i32> = (0..n).map(|i| (i as i32 % 17) - 8).collect();
        let i32_ptr = i32_buf.as_mut_ptr();
        let iv_i = TensorView::new(
            DevicePtr(i32_ptr.cast_const().cast()),
            DataType::Int32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let ov_i = TensorMut::new(
            DevicePtrMut(i32_ptr.cast()),
            DataType::Int32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        // Scalar min points into element 4 (value -4) of the aliased output buffer.
        let min_alias = TensorView::new(
            DevicePtr(unsafe { i32_ptr.add(4) }.cast_const().cast()),
            DataType::Int32,
            &[],
            &[],
            DeviceId::cpu(),
        );
        let max_val = 3i32;
        let max_v = TensorView::new(
            DevicePtr((&max_val as *const i32).cast()),
            DataType::Int32,
            &[],
            &[],
            DeviceId::cpu(),
        );
        clip.execute(&[iv_i, min_alias, max_v], &mut [ov_i])
            .unwrap();
        assert_eq!(i32_buf[0], -4);
        assert_eq!(i32_buf[16], 3);

        // 2. NonZero: Float64 subnormal/1e-100 must NOT underflow to zero, ±0.0 are zero,
        //    NaN is nonzero, direct MaybeUninit<i64> writes, and host/shape guards.
        assert!(!NonZeroKernel.uses_workspace());
        assert!(
            !ArgKernel {
                op: ArgOp::Max,
                axis: 0,
                keepdims: false,
                select_last_index: false,
            }
            .uses_workspace()
        );
        assert!(
            !NonMaxSuppressionKernel {
                center_point_box: 0,
            }
            .uses_workspace()
        );

        let nz_f64 = [
            0.0f64,
            1.0e-100,
            -0.0,
            f64::from_bits(1), // smallest positive subnormal
            f64::NAN,
            0.0,
        ];
        let nz_in = TensorView::new(
            DevicePtr(nz_f64.as_ptr().cast()),
            DataType::Float64,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let mut nz_uninit = [MaybeUninit::<i64>::uninit(); 6];
        let nz_out = TensorMut::new(
            DevicePtrMut(nz_uninit.as_mut_ptr().cast()),
            DataType::Int64,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        NonZeroKernel.execute(&[nz_in], &mut [nz_out]).unwrap();
        let coords: Vec<i64> = nz_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        // Nonzero positions: (0, 1), (1, 0), (1, 1)
        assert_eq!(coords, [0, 1, 1, 1, 0, 1]);

        // Shape mismatch rejected cleanly.
        let mut bad_shape = Owned::zeros(DataType::Int64, &[2, 2]);
        assert!(
            NonZeroKernel
                .execute(&[nz_in], &mut [bad_shape.view_mut()])
                .is_err()
        );

        // Non-host output rejected cleanly.
        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &[2, 3],
            &[3, 1],
            DeviceId::cuda(0),
        );
        assert!(
            NonZeroKernel
                .execute(&[nz_in], std::slice::from_mut(&mut gpu_out))
                .is_err()
        );
    }

    #[test]
    fn arg_reduce_simd_tiled_parallel_uninit_and_edge_cases_match_scalar() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        // 1. SIMD row path (inner==1) across lengths spanning 1..=99 with ties,
        //    NaN at index 0, NaN mid-row, -0.0/+0.0, and ±Inf.
        for op in [ArgOp::Max, ArgOp::Min] {
            for select_last in [false, true] {
                for len in [1usize, 7, 16, 17, 31, 32, 33, 64, 73, 99] {
                    let mut row: Vec<f32> =
                        (0..len).map(|i| ((i % 13) as f32 - 6.0) * 0.5).collect();
                    if len >= 20 {
                        row[len / 3] = f32::NAN;
                        row[len / 2] = -0.0;
                        row[len / 2 + 1] = 0.0;
                    }
                    let want = arg_row_scalar(&row, op, select_last);
                    let got = arg_row_typed(&row, op, select_last, true);
                    assert_eq!(
                        got, want,
                        "len={len} select_last={select_last} row mismatch"
                    );

                    // First-element NaN must return 0 on both scalar and SIMD.
                    row[0] = f32::NAN;
                    assert_eq!(arg_row_typed(&row, op, select_last, true), 0);

                    // ±Inf handling.
                    row[0] = 0.0;
                    if len >= 18 {
                        row[len - 2] = f32::INFINITY;
                        row[len - 1] = f32::NEG_INFINITY;
                        assert_eq!(
                            arg_row_typed(&row, op, select_last, true),
                            arg_row_scalar(&row, op, select_last)
                        );
                    }
                }
            }
        }

        // 2. Parallel multi-row inner==1 (> 16K elements) and parallel tiled inner>128.
        let shapes = if cfg!(miri) {
            [
                (&[4usize, 18][..], 1i64, &[4usize][..]),
                (&[2usize, 4, 132][..], 1i64, &[2usize, 132][..]),
            ]
        } else {
            [
                (&[64usize, 300][..], 1i64, &[64usize][..]),
                (&[4usize, 16, 300][..], 1i64, &[4usize, 300][..]),
            ]
        };
        for (shape, ax, expected_out_shape) in shapes {
            let total: usize = shape.iter().product();
            let out_len: usize = expected_out_shape.iter().product();
            let data: Vec<f32> = (0..total)
                .map(|i| ((i * 37 % 193) as f32 - 96.0) * 0.125)
                .collect();
            let x = Owned::f32(shape, &data);
            for op in [ArgOp::Max, ArgOp::Min] {
                for select_last in [false, true] {
                    let mut y = Owned::zeros(DataType::Int64, expected_out_shape);
                    ArgKernel {
                        op,
                        axis: ax,
                        keepdims: false,
                        select_last_index: select_last,
                    }
                    .execute(&[x.view()], &mut [y.view_mut()])
                    .unwrap();
                    let got = y.to_i64();
                    assert_eq!(got.len(), out_len);
                    let width = shape[ax as usize];
                    let outer: usize = shape[..ax as usize].iter().product();
                    let inner: usize = shape[ax as usize + 1..].iter().product();
                    for o in 0..outer {
                        for i in 0..inner {
                            let mut best = 0usize;
                            let mut best_val = data[o * width * inner + i];
                            for d in 1..width {
                                let c = data[(o * width + d) * inner + i];
                                let better = match op {
                                    ArgOp::Max => c > best_val,
                                    ArgOp::Min => c < best_val,
                                };
                                if better || (select_last && c == best_val) {
                                    best = d;
                                    best_val = c;
                                }
                            }
                            assert_eq!(
                                got[o * inner + i],
                                best as i64,
                                "shape={shape:?} select_last={select_last} o={o} i={i}"
                            );
                        }
                    }
                }
            }
        }

        // 3. Direct write into uninitialized Int64 output (Miri-sound) & i64::MIN axis rejection.
        let src = [1.0f32, 4.0, 4.0, -5.0, -2.0, -2.0];
        let mut uninit = [MaybeUninit::<i64>::uninit(); 2];
        let iv = TensorView::new(
            DevicePtr(src.as_ptr().cast()),
            DataType::Float32,
            &[2, 3],
            &[3, 1],
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Int64,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        ArgKernel {
            op: ArgOp::Max,
            axis: -1,
            keepdims: false,
            select_last_index: true,
        }
        .execute(&[iv], &mut [ov])
        .unwrap();
        let got: Vec<i64> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got, vec![2, 2]);

        let mut dummy = Owned::zeros(DataType::Int64, &[2]);
        let err = ArgKernel {
            op: ArgOp::Max,
            axis: i64::MIN,
            keepdims: false,
            select_last_index: false,
        }
        .execute(&[iv], &mut [dummy.view_mut()])
        .unwrap_err();
        assert!(err.to_string().contains("out of range"), "{err}");

        let mut wrong_out = Owned::zeros(DataType::Int64, &[3]);
        let shape_err = ArgKernel {
            op: ArgOp::Max,
            axis: -1,
            keepdims: false,
            select_last_index: false,
        }
        .execute(&[iv], &mut [wrong_out.view_mut()])
        .unwrap_err();
        assert!(
            shape_err.to_string().contains("output shape"),
            "{shape_err}"
        );

        // 4. Valid empty tensor whose non-empty side would overflow if multiplied eagerly.
        let huge = (1usize << 32) + 1;
        let huge_shape = [huge, huge, 1, 0];
        let huge_strides = [0i64, 0, 0, 1];
        let huge_out_shape = [huge, huge, 0];
        let huge_out_strides = [0i64, 0, 1];
        let huge_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &huge_shape,
            &huge_strides,
            DeviceId::cpu(),
        );
        let mut huge_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<i64>::dangling().as_ptr().cast()),
            DataType::Int64,
            &huge_out_shape,
            &huge_out_strides,
            DeviceId::cpu(),
        );
        ArgKernel {
            op: ArgOp::Max,
            axis: 2,
            keepdims: false,
            select_last_index: false,
        }
        .execute(&[huge_in], std::slice::from_mut(&mut huge_out))
        .unwrap();
    }
}
