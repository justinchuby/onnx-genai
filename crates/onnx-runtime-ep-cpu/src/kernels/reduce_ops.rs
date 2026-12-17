//! Additional CPU reduction kernels: `ReduceSum`, `ReduceMax`, `ReduceMin`,
//! `ReduceProd`, `ReduceSumSquare`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, and
//! `ReduceLogSumExp` (`docs/architecture/ORT2.md` §4.4).
//!
//! These complement [`reduce::ReduceMeanKernel`](super::reduce) and share its
//! reduce-walk structure, but add support for the **modern input signature**:
//! at opset 13 (`ReduceSum`) / opset 18 (the others) the reduced axes moved
//! from the `axes` *attribute* to an optional second *input* tensor. This kernel
//! resolves axes from input 1 when present, falling back to the attribute, then
//! to "reduce all axes".
//!
//! `noop_with_empty_axes` (opset 18, default 0) selects identity vs reduce-all
//! only when the optional axes *input* is explicitly present and empty.
//!
//! The output view's own shape (keepdims-aware) governs the write; the produced
//! dense buffer matches it element-for-element because reduced axes contribute
//! either a retained size-1 dim (keepdims) or nothing (squeezed).

use crate::dtype::{
    output_direct_write_eligible, output_direct_write_eligible_typed, slice_byte_range,
    to_dense_borrowed, to_dense_f32_widen, validate_f32_widen_input, validate_host_output,
    write_dense, write_dense_f32_narrow,
};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, compute_contiguous_strides};
use std::mem::MaybeUninit;

use super::{check_arity, to_dense_bytes, to_dense_i64, write_dense_bytes};
use crate::strided::next_index;

/// Element threshold above which multi-slab contiguous reductions fan out
/// across `task_runtime`, matching `Softmax` and `LogSoftmax`.
#[cfg(not(miri))]
const MIN_PARALLEL_REDUCE_ELEMENTS: usize = 16 * 1024;

/// Target input tile size in bytes per parallel reduction task.
#[cfg(not(miri))]
const REDUCE_TILE_BYTES: usize = 32 * 1024;

/// Minimum reduction length before entering SIMD lane loops on `inner == 1`.
/// Keeps short rows bit-identical to serial order with zero prologue overhead.
const MIN_SIMD_REDUCE_LEN: usize = 16;

/// Unified operation tag shared by [`ReduceKernel`] and [`super::reduce::ReduceMeanKernel`]
/// for contiguous `[outer, red, inner]` Float32 reductions.
#[derive(Clone, Copy)]
pub(super) enum ContiguousReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
    SumSquare,
    L1,
    L2,
    LogSum,
    LogSumExp,
}

/// Checks whether the non-trivial (`dim > 1`) reduced axes of `shape` form a
/// single contiguous block, folding `shape` into `(outer, red, inner)` where
/// `outer * red * inner == in_len` and `outer * inner == kept_count`.
///
/// Covers single-axis reductions, multi-axis spatial reductions (e.g. `[H, W]`),
/// reduce-all, and singleton-axis combinations without per-element multi-index
/// stepping. Caller must ensure `in_len > 0` and `shape.len() == reduce.len()`.
pub(super) fn contiguous_reduce_geometry(
    shape: &[usize],
    reduce: &[bool],
    in_len: usize,
) -> Option<(usize, usize, usize)> {
    debug_assert_eq!(shape.len(), reduce.len());
    debug_assert!(in_len > 0);
    let mut first = None;
    let mut last = 0usize;
    for (d, (&dim, &is_red)) in shape.iter().zip(reduce).enumerate() {
        if is_red && dim > 1 {
            if first.is_none() {
                first = Some(d);
            }
            last = d;
        }
    }
    let Some(first) = first else {
        // No non-trivial axis is reduced: every input element maps 1:1 to an
        // output slot (`red == 1`), still applying any per-element pre/post map.
        return Some((in_len, 1, 1));
    };
    if (first..=last).any(|d| !reduce[d] && shape[d] > 1) {
        return None;
    }
    let outer: usize = shape[..first].iter().product();
    let red: usize = shape[first..=last].iter().product();
    let inner: usize = shape[last + 1..].iter().product();
    Some((outer, red, inner))
}

#[inline]
fn max_f32_nan_prop(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        // IEEE-754-2019 `maximum`: `+0.0 > -0.0` regardless of operand order.
        f32::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn min_f32_nan_prop(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        // IEEE-754-2019 `minimum`: `-0.0 < +0.0` regardless of operand order.
        f32::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

#[inline]
fn max_f64_nan_prop(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

#[inline]
fn min_f64_nan_prop(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_reduce_neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn l1_slice(src: &[f32]) -> f32 {
        let ptr = src.as_ptr();
        let n = src.len();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`.
        unsafe {
            while i + 8 <= n {
                acc0 = vaddq_f32(acc0, vabsq_f32(vld1q_f32(ptr.add(i))));
                acc1 = vaddq_f32(acc1, vabsq_f32(vld1q_f32(ptr.add(i + 4))));
                i += 8;
            }
            let mut acc = vaddq_f32(acc0, acc1);
            while i + 4 <= n {
                acc = vaddq_f32(acc, vabsq_f32(vld1q_f32(ptr.add(i))));
                i += 4;
            }
            let mut total = vaddvq_f32(acc);
            while i < n {
                total += (*ptr.add(i)).abs();
                i += 1;
            }
            total
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn max_slice(src: &[f32]) -> f32 {
        let ptr = src.as_ptr();
        let n = src.len();
        // IEEE FMAX / FMAXV propagate NaNs.
        let mut acc0 = vdupq_n_f32(f32::NEG_INFINITY);
        let mut acc1 = vdupq_n_f32(f32::NEG_INFINITY);
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`.
        unsafe {
            while i + 8 <= n {
                acc0 = vmaxq_f32(acc0, vld1q_f32(ptr.add(i)));
                acc1 = vmaxq_f32(acc1, vld1q_f32(ptr.add(i + 4)));
                i += 8;
            }
            let mut acc = vmaxq_f32(acc0, acc1);
            while i + 4 <= n {
                acc = vmaxq_f32(acc, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let mut out = vmaxvq_f32(acc);
            while i < n {
                out = super::max_f32_nan_prop(out, *ptr.add(i));
                i += 1;
            }
            out
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn min_slice(src: &[f32]) -> f32 {
        let ptr = src.as_ptr();
        let n = src.len();
        // IEEE FMIN / FMINV propagate NaNs.
        let mut acc0 = vdupq_n_f32(f32::INFINITY);
        let mut acc1 = vdupq_n_f32(f32::INFINITY);
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`.
        unsafe {
            while i + 8 <= n {
                acc0 = vminq_f32(acc0, vld1q_f32(ptr.add(i)));
                acc1 = vminq_f32(acc1, vld1q_f32(ptr.add(i + 4)));
                i += 8;
            }
            let mut acc = vminq_f32(acc0, acc1);
            while i + 4 <= n {
                acc = vminq_f32(acc, vld1q_f32(ptr.add(i)));
                i += 4;
            }
            let mut out = vminvq_f32(acc);
            while i < n {
                out = super::min_f32_nan_prop(out, *ptr.add(i));
                i += 1;
            }
            out
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn prod_slice(src: &[f32]) -> f32 {
        // Accumulate in f64x2 so parallel lanes never suffer intermediate f32
        // underflow/overflow on representable products (e.g. 1e-24 * 1e-24 * 1e30).
        let ptr = src.as_ptr();
        let n = src.len();
        let mut acc0 = vdupq_n_f64(1.0);
        let mut acc1 = vdupq_n_f64(1.0);
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`.
        unsafe {
            while i + 4 <= n {
                let v = vld1q_f32(ptr.add(i));
                acc0 = vmulq_f64(acc0, vcvt_f64_f32(vget_low_f32(v)));
                acc1 = vmulq_f64(acc1, vcvt_high_f64_f32(v));
                i += 4;
            }
            let acc = vmulq_f64(acc0, acc1);
            let mut lanes = [0.0f64; 2];
            vst1q_f64(lanes.as_mut_ptr(), acc);
            let mut out = lanes[0] * lanes[1];
            while i < n {
                out *= f64::from(*ptr.add(i));
                i += 1;
            }
            out as f32
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 4 <= n {
                vst1q_f32(
                    dst.add(i),
                    vaddq_f32(vld1q_f32(dst.add(i)), vld1q_f32(s.add(i))),
                );
                i += 4;
            }
            while i < n {
                *dst.add(i) += *s.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn max_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`; FMAX propagates NaNs.
        unsafe {
            while i + 4 <= n {
                vst1q_f32(
                    dst.add(i),
                    vmaxq_f32(vld1q_f32(dst.add(i)), vld1q_f32(s.add(i))),
                );
                i += 4;
            }
            while i < n {
                *dst.add(i) = super::max_f32_nan_prop(*dst.add(i), *s.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn min_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`; FMIN propagates NaNs.
        unsafe {
            while i + 4 <= n {
                vst1q_f32(
                    dst.add(i),
                    vminq_f32(vld1q_f32(dst.add(i)), vld1q_f32(s.add(i))),
                );
                i += 4;
            }
            while i < n {
                *dst.add(i) = super::min_f32_nan_prop(*dst.add(i), *s.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mul_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 4 <= n {
                vst1q_f32(
                    dst.add(i),
                    vmulq_f32(vld1q_f32(dst.add(i)), vld1q_f32(s.add(i))),
                );
                i += 4;
            }
            while i < n {
                *dst.add(i) *= *s.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_sq_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 4 <= n {
                let v = vld1q_f32(s.add(i));
                vst1q_f32(
                    dst.add(i),
                    vaddq_f32(vld1q_f32(dst.add(i)), vmulq_f32(v, v)),
                );
                i += 4;
            }
            while i < n {
                let v = *s.add(i);
                *dst.add(i) += v * v;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn add_abs_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 4 <= n {
                vst1q_f32(
                    dst.add(i),
                    vaddq_f32(vld1q_f32(dst.add(i)), vabsq_f32(vld1q_f32(s.add(i)))),
                );
                i += 4;
            }
            while i < n {
                *dst.add(i) += (*s.add(i)).abs();
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_reduce_avx2 {
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn l1_slice(src: &[f32]) -> f32 {
        let ptr = src.as_ptr();
        let n = src.len();
        let sign = _mm256_set1_ps(-0.0);
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`.
        unsafe {
            while i + 16 <= n {
                acc0 = _mm256_add_ps(acc0, _mm256_andnot_ps(sign, _mm256_loadu_ps(ptr.add(i))));
                acc1 = _mm256_add_ps(
                    acc1,
                    _mm256_andnot_ps(sign, _mm256_loadu_ps(ptr.add(i + 8))),
                );
                i += 16;
            }
            let mut acc = _mm256_add_ps(acc0, acc1);
            while i + 8 <= n {
                acc = _mm256_add_ps(acc, _mm256_andnot_ps(sign, _mm256_loadu_ps(ptr.add(i))));
                i += 8;
            }
            let mut total = hsum(acc);
            while i < n {
                total += (*ptr.add(i)).abs();
                i += 1;
            }
            total
        }
    }

    /// IEEE-754 signed-zero-consistent max on non-NaN lanes: `max(+0.0, -0.0) = +0.0`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn max_ps_zero_consistent(a: __m256, b: __m256) -> __m256 {
        _mm256_and_ps(_mm256_max_ps(a, b), _mm256_max_ps(b, a))
    }

    /// IEEE-754 signed-zero-consistent min on non-NaN lanes: `min(+0.0, -0.0) = -0.0`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn min_ps_zero_consistent(a: __m256, b: __m256) -> __m256 {
        _mm256_or_ps(_mm256_min_ps(a, b), _mm256_min_ps(b, a))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn max_slice(src: &[f32]) -> f32 {
        let ptr = src.as_ptr();
        let n = src.len();
        let mut acc0 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut acc1 = _mm256_set1_ps(f32::NEG_INFINITY);
        let mut nan_mask = _mm256_setzero_ps();
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`. Track NaNs explicitly and enforce
        // `max(+0.0, -0.0) = +0.0` to match NEON FMAX and Rust `f32::max`.
        unsafe {
            while i + 16 <= n {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                nan_mask = _mm256_or_ps(
                    nan_mask,
                    _mm256_or_ps(
                        _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0),
                        _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1),
                    ),
                );
                acc0 = max_ps_zero_consistent(v0, acc0);
                acc1 = max_ps_zero_consistent(v1, acc1);
                i += 16;
            }
            let mut acc = max_ps_zero_consistent(acc0, acc1);
            while i + 8 <= n {
                let v = _mm256_loadu_ps(ptr.add(i));
                nan_mask = _mm256_or_ps(nan_mask, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                acc = max_ps_zero_consistent(v, acc);
                i += 8;
            }
            if _mm256_movemask_ps(nan_mask) != 0 {
                return f32::NAN;
            }
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
            let mut out = lanes
                .into_iter()
                .fold(f32::NEG_INFINITY, super::max_f32_nan_prop);
            while i < n {
                out = super::max_f32_nan_prop(out, *ptr.add(i));
                i += 1;
            }
            out
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn min_slice(src: &[f32]) -> f32 {
        let ptr = src.as_ptr();
        let n = src.len();
        let mut acc0 = _mm256_set1_ps(f32::INFINITY);
        let mut acc1 = _mm256_set1_ps(f32::INFINITY);
        let mut nan_mask = _mm256_setzero_ps();
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`. Track NaNs explicitly and enforce
        // `min(+0.0, -0.0) = -0.0` to match NEON FMIN and Rust `f32::min`.
        unsafe {
            while i + 16 <= n {
                let v0 = _mm256_loadu_ps(ptr.add(i));
                let v1 = _mm256_loadu_ps(ptr.add(i + 8));
                nan_mask = _mm256_or_ps(
                    nan_mask,
                    _mm256_or_ps(
                        _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0),
                        _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1),
                    ),
                );
                acc0 = min_ps_zero_consistent(v0, acc0);
                acc1 = min_ps_zero_consistent(v1, acc1);
                i += 16;
            }
            let mut acc = min_ps_zero_consistent(acc0, acc1);
            while i + 8 <= n {
                let v = _mm256_loadu_ps(ptr.add(i));
                nan_mask = _mm256_or_ps(nan_mask, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
                acc = min_ps_zero_consistent(v, acc);
                i += 8;
            }
            if _mm256_movemask_ps(nan_mask) != 0 {
                return f32::NAN;
            }
            let mut lanes = [0.0f32; 8];
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
            let mut out = lanes
                .into_iter()
                .fold(f32::INFINITY, super::min_f32_nan_prop);
            while i < n {
                out = super::min_f32_nan_prop(out, *ptr.add(i));
                i += 1;
            }
            out
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn prod_slice(src: &[f32]) -> f32 {
        // Accumulate in f64x4 so parallel lanes never suffer intermediate f32
        // underflow/overflow on representable products.
        let ptr = src.as_ptr();
        let n = src.len();
        let mut acc0 = _mm256_set1_pd(1.0);
        let mut acc1 = _mm256_set1_pd(1.0);
        let mut i = 0usize;
        // SAFETY: all loads stay within `0..n`.
        unsafe {
            while i + 8 <= n {
                acc0 = _mm256_mul_pd(acc0, _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i))));
                acc1 = _mm256_mul_pd(acc1, _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i + 4))));
                i += 8;
            }
            let mut acc = _mm256_mul_pd(acc0, acc1);
            while i + 4 <= n {
                acc = _mm256_mul_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(ptr.add(i))));
                i += 4;
            }
            let mut lanes = [0.0f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
            let mut out = (lanes[0] * lanes[1]) * (lanes[2] * lanes[3]);
            while i < n {
                out *= f64::from(*ptr.add(i));
                i += 1;
            }
            out as f32
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_add_ps(_mm256_loadu_ps(dst.add(i)), _mm256_loadu_ps(s.add(i))),
                );
                i += 8;
            }
            while i < n {
                *dst.add(i) += *s.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn max_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        let nan = _mm256_set1_ps(f32::NAN);
        // SAFETY: equal slice lengths bounded by `n`; explicit NaN propagation
        // and `+0.0 > -0.0` tie breaking matching NEON FMAX / Rust `f32::max`.
        unsafe {
            while i + 8 <= n {
                let a = _mm256_loadu_ps(dst.add(i));
                let b = _mm256_loadu_ps(s.add(i));
                let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(a, b);
                let out = _mm256_blendv_ps(max_ps_zero_consistent(a, b), nan, is_nan);
                _mm256_storeu_ps(dst.add(i), out);
                i += 8;
            }
            while i < n {
                *dst.add(i) = super::max_f32_nan_prop(*dst.add(i), *s.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn min_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        let nan = _mm256_set1_ps(f32::NAN);
        // SAFETY: equal slice lengths bounded by `n`; explicit NaN propagation
        // and `-0.0 < +0.0` tie breaking matching NEON FMIN / Rust `f32::min`.
        unsafe {
            while i + 8 <= n {
                let a = _mm256_loadu_ps(dst.add(i));
                let b = _mm256_loadu_ps(s.add(i));
                let is_nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(a, b);
                let out = _mm256_blendv_ps(min_ps_zero_consistent(a, b), nan, is_nan);
                _mm256_storeu_ps(dst.add(i), out);
                i += 8;
            }
            while i < n {
                *dst.add(i) = super::min_f32_nan_prop(*dst.add(i), *s.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mul_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_mul_ps(_mm256_loadu_ps(dst.add(i)), _mm256_loadu_ps(s.add(i))),
                );
                i += 8;
            }
            while i < n {
                *dst.add(i) *= *s.add(i);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_sq_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 8 <= n {
                let v = _mm256_loadu_ps(s.add(i));
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_add_ps(_mm256_loadu_ps(dst.add(i)), _mm256_mul_ps(v, v)),
                );
                i += 8;
            }
            while i < n {
                let v = *s.add(i);
                *dst.add(i) += v * v;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn add_abs_assign(acc: &mut [f32], src: &[f32]) {
        let n = acc.len();
        let dst = acc.as_mut_ptr();
        let s = src.as_ptr();
        let sign = _mm256_set1_ps(-0.0);
        let mut i = 0usize;
        // SAFETY: equal slice lengths bounded by `n`.
        unsafe {
            while i + 8 <= n {
                _mm256_storeu_ps(
                    dst.add(i),
                    _mm256_add_ps(
                        _mm256_loadu_ps(dst.add(i)),
                        _mm256_andnot_ps(sign, _mm256_loadu_ps(s.add(i))),
                    ),
                );
                i += 8;
            }
            while i < n {
                *dst.add(i) += (*s.add(i)).abs();
                i += 1;
            }
        }
    }
}

#[inline]
fn l1_slice(src: &[f32]) -> f32 {
    if src.len() >= MIN_SIMD_REDUCE_LEN {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection.
            return unsafe { simd_reduce_avx2::l1_slice(src) };
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by runtime NEON detection.
            return unsafe { simd_reduce_neon::l1_slice(src) };
        }
    }
    src.iter().fold(0.0f32, |acc, &v| acc + v.abs())
}

#[inline]
fn max_slice(src: &[f32]) -> f32 {
    if src.len() >= MIN_SIMD_REDUCE_LEN {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection.
            return unsafe { simd_reduce_avx2::max_slice(src) };
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by runtime NEON detection.
            return unsafe { simd_reduce_neon::max_slice(src) };
        }
    }
    src.iter()
        .fold(f32::NEG_INFINITY, |acc, &v| max_f32_nan_prop(acc, v))
}

#[inline]
fn min_slice(src: &[f32]) -> f32 {
    if src.len() >= MIN_SIMD_REDUCE_LEN {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection.
            return unsafe { simd_reduce_avx2::min_slice(src) };
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by runtime NEON detection.
            return unsafe { simd_reduce_neon::min_slice(src) };
        }
    }
    src.iter()
        .fold(f32::INFINITY, |acc, &v| min_f32_nan_prop(acc, v))
}

#[inline]
fn prod_slice(src: &[f32]) -> f32 {
    if src.len() >= MIN_SIMD_REDUCE_LEN {
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection.
            let p = unsafe { simd_reduce_avx2::prod_slice(src) };
            // If even f64 lanes overflowed/underflowed into non-finite or zero,
            // fall back to serial order so exact-zero / extreme products agree.
            if p.is_finite() && p != 0.0 {
                return p;
            }
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: guarded by runtime NEON detection.
            let p = unsafe { simd_reduce_neon::prod_slice(src) };
            if p.is_finite() && p != 0.0 {
                return p;
            }
        }
    }
    src.iter().fold(1.0f32, |acc, &v| acc * v)
}

#[inline]
fn reduce_last_axis_slice(op: ContiguousReduceOp, src: &[f32]) -> f32 {
    debug_assert!(!src.is_empty());
    match op {
        ContiguousReduceOp::Sum => {
            let total = if src.len() >= MIN_SIMD_REDUCE_LEN {
                // `+ 0.0` normalizes all-`-0.0` sums to `+0.0` to match `0.0 + x`.
                super::layernorm::simd_row::row_sum(src) + 0.0
            } else {
                src.iter().fold(0.0f32, |acc, &v| acc + v)
            };
            if total.is_finite() {
                total
            } else {
                // Recover finite sums whose parallel partials overflowed before cancelling.
                src.iter().fold(0.0f64, |acc, &v| acc + f64::from(v)) as f32
            }
        }
        ContiguousReduceOp::Mean => {
            let denom = src.len() as f32;
            if src.len() >= MIN_SIMD_REDUCE_LEN {
                super::layernorm::simd_row::row_mean(src, denom) + 0.0
            } else {
                let total = src.iter().fold(0.0f32, |acc, &v| acc + v);
                if total.is_finite() {
                    total / denom
                } else {
                    (src.iter().fold(0.0f64, |acc, &v| acc + f64::from(v)) / src.len() as f64)
                        as f32
                }
            }
        }
        ContiguousReduceOp::Max => max_slice(src),
        ContiguousReduceOp::Min => min_slice(src),
        ContiguousReduceOp::Prod => prod_slice(src),
        ContiguousReduceOp::SumSquare => {
            if src.len() >= MIN_SIMD_REDUCE_LEN {
                super::simd_sumsq::sum_of_squares(src)
            } else {
                src.iter().fold(0.0f32, |acc, &v| acc + v * v)
            }
        }
        ContiguousReduceOp::L1 => l1_slice(src),
        ContiguousReduceOp::L2 => reduce_last_axis_slice(ContiguousReduceOp::SumSquare, src).sqrt(),
        ContiguousReduceOp::LogSum => reduce_last_axis_slice(ContiguousReduceOp::Sum, src).ln(),
        ContiguousReduceOp::LogSumExp => {
            let max = max_slice(src);
            if !max.is_finite() {
                return max;
            }
            (f64::from(max) + super::softmax::sum_exp_shifted(src, max).ln()) as f32
        }
    }
}

#[inline]
fn add_assign_slice(acc: &mut [f32], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if acc.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe { simd_reduce_avx2::add_assign(acc, src) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if acc.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe { simd_reduce_neon::add_assign(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a += v;
    }
}

#[inline]
fn max_assign_slice(acc: &mut [f32], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if acc.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe { simd_reduce_avx2::max_assign(acc, src) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if acc.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe { simd_reduce_neon::max_assign(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a = max_f32_nan_prop(*a, v);
    }
}

#[inline]
fn min_assign_slice(acc: &mut [f32], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if acc.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe { simd_reduce_avx2::min_assign(acc, src) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if acc.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe { simd_reduce_neon::min_assign(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a = min_f32_nan_prop(*a, v);
    }
}

#[inline]
fn mul_assign_slice(acc: &mut [f32], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if acc.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe { simd_reduce_avx2::mul_assign(acc, src) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if acc.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe { simd_reduce_neon::mul_assign(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a *= v;
    }
}

#[inline]
fn add_sq_assign_slice(acc: &mut [f32], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if acc.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe { simd_reduce_avx2::add_sq_assign(acc, src) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if acc.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe { simd_reduce_neon::add_sq_assign(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a += v * v;
    }
}

#[inline]
fn add_abs_assign_slice(acc: &mut [f32], src: &[f32]) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if acc.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe { simd_reduce_avx2::add_abs_assign(acc, src) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if acc.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe { simd_reduce_neon::add_abs_assign(acc, src) };
        return;
    }
    for (a, &v) in acc.iter_mut().zip(src) {
        *a += v.abs();
    }
}

fn reduce_slab_inner(
    op: ContiguousReduceOp,
    slab: &[f32],
    out_row: &mut [MaybeUninit<f32>],
    red: usize,
    inner: usize,
) {
    debug_assert_eq!(slab.len(), red * inner);
    debug_assert_eq!(out_row.len(), inner);
    let len = out_row.len();

    if matches!(op, ContiguousReduceOp::LogSumExp) {
        // Process interior columns in stack-resident tiles (zero heap allocation
        // per slab) and accumulate shifted exponentials in `f64` so tall columns
        // avoid `f32` summation drift.
        const COL_TILE: usize = 256;
        let mut max_tile = [f32::NEG_INFINITY; COL_TILE];
        let mut sum_tile = [0.0f64; COL_TILE];
        let mut col = 0usize;
        while col < inner {
            let w = (inner - col).min(COL_TILE);
            let max_s = &mut max_tile[..w];
            let sum_s = &mut sum_tile[..w];
            max_s.copy_from_slice(&slab[col..col + w]);
            for r in 1..red {
                let row = &slab[r * inner + col..r * inner + col + w];
                max_assign_slice(max_s, row);
            }
            sum_s.fill(0.0);
            for r in 0..red {
                let row = &slab[r * inner + col..r * inner + col + w];
                for ((s, &v), &m) in sum_s.iter_mut().zip(row).zip(max_s.iter()) {
                    if m.is_finite() {
                        *s += f64::from((v - m).exp());
                    }
                }
            }
            for ((slot, &m), &s) in out_row[col..col + w]
                .iter_mut()
                .zip(max_s.iter())
                .zip(sum_s.iter())
            {
                slot.write(if m.is_finite() {
                    (f64::from(m) + s.ln()) as f32
                } else {
                    m
                });
            }
            col += w;
        }
        return;
    }

    let row0 = &slab[..inner];
    match op {
        ContiguousReduceOp::Sum | ContiguousReduceOp::Mean | ContiguousReduceOp::LogSum => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v + 0.0);
            }
        }
        ContiguousReduceOp::Max | ContiguousReduceOp::Min | ContiguousReduceOp::Prod => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v);
            }
        }
        ContiguousReduceOp::SumSquare | ContiguousReduceOp::L2 => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v * v);
            }
        }
        ContiguousReduceOp::L1 => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v.abs());
            }
        }
        ContiguousReduceOp::LogSumExp => unreachable!(),
    }

    // SAFETY: every slot in `out_row` was initialized above.
    let acc = unsafe { std::slice::from_raw_parts_mut(out_row.as_mut_ptr().cast::<f32>(), len) };
    for r in 1..red {
        let row = &slab[r * inner..(r + 1) * inner];
        match op {
            ContiguousReduceOp::Sum | ContiguousReduceOp::Mean | ContiguousReduceOp::LogSum => {
                add_assign_slice(acc, row);
            }
            ContiguousReduceOp::Max => max_assign_slice(acc, row),
            ContiguousReduceOp::Min => min_assign_slice(acc, row),
            ContiguousReduceOp::Prod => mul_assign_slice(acc, row),
            ContiguousReduceOp::SumSquare | ContiguousReduceOp::L2 => add_sq_assign_slice(acc, row),
            ContiguousReduceOp::L1 => add_abs_assign_slice(acc, row),
            ContiguousReduceOp::LogSumExp => unreachable!(),
        }
    }

    match op {
        ContiguousReduceOp::Sum => {
            for (j, a) in acc.iter_mut().enumerate() {
                if !a.is_finite() {
                    let total_f64 =
                        (0..red).fold(0.0f64, |s, r| s + f64::from(slab[r * inner + j]));
                    *a = total_f64 as f32;
                }
            }
        }
        ContiguousReduceOp::Mean => {
            let denom = red as f32;
            let denom_f64 = red as f64;
            for (j, a) in acc.iter_mut().enumerate() {
                *a = if a.is_finite() {
                    *a / denom
                } else {
                    let total_f64 =
                        (0..red).fold(0.0f64, |s, r| s + f64::from(slab[r * inner + j]));
                    (total_f64 / denom_f64) as f32
                };
            }
        }
        ContiguousReduceOp::L2 => {
            for a in acc.iter_mut() {
                *a = a.sqrt();
            }
        }
        ContiguousReduceOp::LogSum => {
            for (j, a) in acc.iter_mut().enumerate() {
                let s = if a.is_finite() {
                    *a
                } else {
                    (0..red).fold(0.0f64, |acc, r| acc + f64::from(slab[r * inner + j])) as f32
                };
                *a = s.ln();
            }
        }
        _ => {}
    }
}

fn reduce_contiguous_f32_uninit(
    op: ContiguousReduceOp,
    src: &[f32],
    dst: &mut [MaybeUninit<f32>],
    outer: usize,
    red: usize,
    inner: usize,
) {
    debug_assert_eq!(src.len(), outer * red * inner);
    debug_assert_eq!(dst.len(), outer * inner);

    let slab_elems = red * inner;
    #[cfg(not(miri))]
    if outer >= 2 && src.len() >= MIN_PARALLEL_REDUCE_ELEMENTS {
        let slab_bytes = slab_elems.saturating_mul(size_of::<f32>()).max(1);
        let min_slabs = (REDUCE_TILE_BYTES / slab_bytes).clamp(1, outer);
        if outer / min_slabs >= 2 {
            if inner == 1 {
                crate::task_runtime::chunks_mut(dst, 1, min_slabs, |o, out_slot| {
                    let base = o * red;
                    out_slot[0].write(reduce_last_axis_slice(op, &src[base..base + red]));
                });
            } else {
                crate::task_runtime::chunks_mut(dst, inner, min_slabs, |o, out_row| {
                    let base = o * slab_elems;
                    reduce_slab_inner(op, &src[base..base + slab_elems], out_row, red, inner);
                });
            }
            return;
        }
    }

    if inner == 1 {
        for (slot, chunk) in dst.iter_mut().zip(src.chunks_exact(red)) {
            slot.write(reduce_last_axis_slice(op, chunk));
        }
    } else {
        for (o, out_row) in dst.chunks_exact_mut(inner).enumerate() {
            let base = o * slab_elems;
            reduce_slab_inner(op, &src[base..base + slab_elems], out_row, red, inner);
        }
    }
}

/// Executes a contiguous `[outer, red, inner]` floating reduction across Float32,
/// Float16, BFloat16, and strided inputs, writing directly into disjoint
/// uninitialized Float32 outputs without allocating an intermediate buffer.
pub(super) fn execute_contiguous_f32(
    op_name: &str,
    op: ContiguousReduceOp,
    input: &TensorView,
    output: &mut TensorMut,
    outer: usize,
    red: usize,
    inner: usize,
    kept_count: usize,
) -> Result<()> {
    validate_host_output(op_name, output)?;
    let x = to_dense_f32_widen(op_name, input)?;
    if output_direct_write_eligible(output, kept_count, &[slice_byte_range(&x)]) {
        // SAFETY: `output_direct_write_eligible` verified a contiguous, aligned,
        // Host-accessible Float32 buffer of `kept_count` elements disjoint from `x`.
        // Writing through `&mut [MaybeUninit<f32>]` stays sound on uninit outputs.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f32>>(), kept_count)
        };
        reduce_contiguous_f32_uninit(op, &x, dst, outer, red, inner);
        return Ok(());
    }
    let mut out = vec![0.0f32; kept_count];
    let len = out.len();
    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`, and
    // `reduce_contiguous_f32_uninit` writes every slot.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<f32>>(), len) };
    reduce_contiguous_f32_uninit(op, &x, dst, outer, red, inner);
    drop(x);
    write_dense_f32_narrow(op_name, output, &out)
}

/// Overflow-safe `f64` mean fallback for groups whose raw `sum / denom` was non-finite.
///
/// Scales finite groups by `max_abs` into `[-1.0, 1.0]` before averaging so inputs
/// such as `[f64::MAX; 3]` return `f64::MAX` rather than overflowing to `+Inf`,
/// while preserving IEEE `NaN` / `±Inf` / `+Inf + (-Inf) -> NaN` semantics.
#[inline]
fn mean_f64_overflow_recovery<I>(values: I) -> f64
where
    I: Iterator<Item = f64> + Clone,
{
    let mut count = 0usize;
    let mut max_abs = 0.0f64;
    let mut has_pos_inf = false;
    let mut has_neg_inf = false;
    for v in values.clone() {
        count += 1;
        if v.is_nan() {
            return f64::NAN;
        }
        if v.is_infinite() {
            if v.is_sign_positive() {
                has_pos_inf = true;
            } else {
                has_neg_inf = true;
            }
        } else {
            max_abs = max_abs.max(v.abs());
        }
    }
    if has_pos_inf || has_neg_inf {
        return if has_pos_inf && has_neg_inf {
            f64::NAN
        } else if has_pos_inf {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if count == 0 || max_abs == 0.0 {
        return 0.0;
    }
    let avg_norm =
        (values.fold(0.0f64, |acc, v| acc + v / max_abs) / count as f64).clamp(-1.0, 1.0);
    avg_norm * max_abs
}

#[inline]
fn reduce_last_axis_slice_f64(op: ContiguousReduceOp, src: &[f64]) -> f64 {
    debug_assert!(!src.is_empty());
    match op {
        ContiguousReduceOp::Sum => src.iter().fold(0.0f64, |acc, &v| acc + v),
        ContiguousReduceOp::Mean => {
            let denom = src.len() as f64;
            let total = src.iter().fold(0.0f64, |acc, &v| acc + v);
            let mean = total / denom;
            if mean.is_finite() {
                mean
            } else {
                mean_f64_overflow_recovery(src.iter().copied())
            }
        }
        ContiguousReduceOp::Max => src
            .iter()
            .fold(f64::NEG_INFINITY, |acc, &v| max_f64_nan_prop(acc, v)),
        ContiguousReduceOp::Min => src
            .iter()
            .fold(f64::INFINITY, |acc, &v| min_f64_nan_prop(acc, v)),
        ContiguousReduceOp::Prod => src.iter().fold(1.0f64, |acc, &v| acc * v),
        ContiguousReduceOp::SumSquare => src.iter().fold(0.0f64, |acc, &v| acc + v * v),
        ContiguousReduceOp::L1 => src.iter().fold(0.0f64, |acc, &v| acc + v.abs()),
        ContiguousReduceOp::L2 => src.iter().fold(0.0f64, |acc, &v| acc + v * v).sqrt(),
        ContiguousReduceOp::LogSum => src.iter().fold(0.0f64, |acc, &v| acc + v).ln(),
        ContiguousReduceOp::LogSumExp => {
            let max = src
                .iter()
                .fold(f64::NEG_INFINITY, |acc, &v| max_f64_nan_prop(acc, v));
            if !max.is_finite() {
                return max;
            }
            let sum = src.iter().fold(0.0f64, |acc, &v| acc + (v - max).exp());
            max + sum.ln()
        }
    }
}

fn reduce_slab_inner_f64(
    op: ContiguousReduceOp,
    slab: &[f64],
    out_row: &mut [MaybeUninit<f64>],
    red: usize,
    inner: usize,
) {
    debug_assert_eq!(slab.len(), red * inner);
    debug_assert_eq!(out_row.len(), inner);
    let len = out_row.len();

    if matches!(op, ContiguousReduceOp::LogSumExp) {
        const COL_TILE: usize = 128;
        let mut max_tile = [f64::NEG_INFINITY; COL_TILE];
        let mut sum_tile = [0.0f64; COL_TILE];
        let mut col = 0usize;
        while col < inner {
            let w = (inner - col).min(COL_TILE);
            let max_s = &mut max_tile[..w];
            let sum_s = &mut sum_tile[..w];
            max_s.copy_from_slice(&slab[col..col + w]);
            for r in 1..red {
                let row = &slab[r * inner + col..r * inner + col + w];
                for (m, &v) in max_s.iter_mut().zip(row) {
                    *m = max_f64_nan_prop(*m, v);
                }
            }
            sum_s.fill(0.0);
            for r in 0..red {
                let row = &slab[r * inner + col..r * inner + col + w];
                for ((s, &v), &m) in sum_s.iter_mut().zip(row).zip(max_s.iter()) {
                    if m.is_finite() {
                        *s += (v - m).exp();
                    }
                }
            }
            for ((slot, &m), &s) in out_row[col..col + w]
                .iter_mut()
                .zip(max_s.iter())
                .zip(sum_s.iter())
            {
                slot.write(if m.is_finite() { m + s.ln() } else { m });
            }
            col += w;
        }
        return;
    }

    let row0 = &slab[..inner];
    match op {
        ContiguousReduceOp::Sum | ContiguousReduceOp::Mean | ContiguousReduceOp::LogSum => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v + 0.0);
            }
        }
        ContiguousReduceOp::Max | ContiguousReduceOp::Min | ContiguousReduceOp::Prod => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v);
            }
        }
        ContiguousReduceOp::SumSquare | ContiguousReduceOp::L2 => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v * v);
            }
        }
        ContiguousReduceOp::L1 => {
            for (slot, &v) in out_row.iter_mut().zip(row0) {
                slot.write(v.abs());
            }
        }
        ContiguousReduceOp::LogSumExp => unreachable!(),
    }

    // SAFETY: every slot in `out_row` was initialized above.
    let acc = unsafe { std::slice::from_raw_parts_mut(out_row.as_mut_ptr().cast::<f64>(), len) };
    for r in 1..red {
        let row = &slab[r * inner..(r + 1) * inner];
        match op {
            ContiguousReduceOp::Sum | ContiguousReduceOp::Mean | ContiguousReduceOp::LogSum => {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v;
                }
            }
            ContiguousReduceOp::Max => {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a = max_f64_nan_prop(*a, v);
                }
            }
            ContiguousReduceOp::Min => {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a = min_f64_nan_prop(*a, v);
                }
            }
            ContiguousReduceOp::Prod => {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a *= v;
                }
            }
            ContiguousReduceOp::SumSquare | ContiguousReduceOp::L2 => {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v * v;
                }
            }
            ContiguousReduceOp::L1 => {
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v.abs();
                }
            }
            ContiguousReduceOp::LogSumExp => unreachable!(),
        }
    }

    match op {
        ContiguousReduceOp::Mean => {
            let denom = red as f64;
            for (j, a) in acc.iter_mut().enumerate() {
                let mean = *a / denom;
                *a = if mean.is_finite() {
                    mean
                } else {
                    mean_f64_overflow_recovery((0..red).map(|r| slab[r * inner + j]))
                };
            }
        }
        ContiguousReduceOp::L2 => {
            for a in acc.iter_mut() {
                *a = a.sqrt();
            }
        }
        ContiguousReduceOp::LogSum => {
            for a in acc.iter_mut() {
                *a = a.ln();
            }
        }
        _ => {}
    }
}

fn reduce_contiguous_f64_uninit(
    op: ContiguousReduceOp,
    src: &[f64],
    dst: &mut [MaybeUninit<f64>],
    outer: usize,
    red: usize,
    inner: usize,
) {
    debug_assert_eq!(src.len(), outer * red * inner);
    debug_assert_eq!(dst.len(), outer * inner);

    let slab_elems = red * inner;
    #[cfg(not(miri))]
    if outer >= 2 && src.len() >= MIN_PARALLEL_REDUCE_ELEMENTS {
        let slab_bytes = slab_elems.saturating_mul(size_of::<f64>()).max(1);
        let min_slabs = (REDUCE_TILE_BYTES / slab_bytes).clamp(1, outer);
        if outer / min_slabs >= 2 {
            if inner == 1 {
                crate::task_runtime::chunks_mut(dst, 1, min_slabs, |o, out_slot| {
                    let base = o * red;
                    out_slot[0].write(reduce_last_axis_slice_f64(op, &src[base..base + red]));
                });
            } else {
                crate::task_runtime::chunks_mut(dst, inner, min_slabs, |o, out_row| {
                    let base = o * slab_elems;
                    reduce_slab_inner_f64(op, &src[base..base + slab_elems], out_row, red, inner);
                });
            }
            return;
        }
    }

    if inner == 1 {
        for (slot, chunk) in dst.iter_mut().zip(src.chunks_exact(red)) {
            slot.write(reduce_last_axis_slice_f64(op, chunk));
        }
    } else {
        for (o, out_row) in dst.chunks_exact_mut(inner).enumerate() {
            let base = o * slab_elems;
            reduce_slab_inner_f64(op, &src[base..base + slab_elems], out_row, red, inner);
        }
    }
}

/// Executes a contiguous `[outer, red, inner]` native `Float64` reduction,
/// borrowing contiguous inputs zero-copy and writing directly into disjoint
/// uninitialized `Float64` outputs without allocating intermediate buffers.
pub(super) fn execute_contiguous_f64(
    op_name: &str,
    op: ContiguousReduceOp,
    input: &TensorView,
    output: &mut TensorMut,
    outer: usize,
    red: usize,
    inner: usize,
    kept_count: usize,
) -> Result<()> {
    validate_host_output(op_name, output)?;
    let x = to_dense_borrowed::<f64>(op_name, input)?;
    if output_direct_write_eligible_typed::<f64>(output, kept_count, &[slice_byte_range(&x)]) {
        // SAFETY: `output_direct_write_eligible_typed::<f64>` verified a contiguous,
        // aligned, host-accessible Float64 buffer of `kept_count` elements disjoint
        // from `x`. Writing through `&mut [MaybeUninit<f64>]` stays sound on uninit outputs.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(output.data_ptr_mut::<MaybeUninit<f64>>(), kept_count)
        };
        reduce_contiguous_f64_uninit(op, &x, dst, outer, red, inner);
        return Ok(());
    }
    let mut out = vec![0.0f64; kept_count];
    let len = out.len();
    // SAFETY: `MaybeUninit<f64>` is `repr(transparent)` over `f64`, and
    // `reduce_contiguous_f64_uninit` writes every slot.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<f64>>(), len) };
    reduce_contiguous_f64_uninit(op, &x, dst, outer, red, inner);
    drop(x);
    write_dense::<f64>(output, &out)
}

/// The reduction to apply over the selected axes.
#[derive(Clone, Copy)]
enum ReduceOp {
    Sum,
    Max,
    Min,
    Prod,
    SumSquare,
    L1,
    L2,
    LogSum,
    LogSumExp,
}

impl ReduceOp {
    fn as_contiguous(self) -> ContiguousReduceOp {
        match self {
            ReduceOp::Sum => ContiguousReduceOp::Sum,
            ReduceOp::Max => ContiguousReduceOp::Max,
            ReduceOp::Min => ContiguousReduceOp::Min,
            ReduceOp::Prod => ContiguousReduceOp::Prod,
            ReduceOp::SumSquare => ContiguousReduceOp::SumSquare,
            ReduceOp::L1 => ContiguousReduceOp::L1,
            ReduceOp::L2 => ContiguousReduceOp::L2,
            ReduceOp::LogSum => ContiguousReduceOp::LogSum,
            ReduceOp::LogSumExp => ContiguousReduceOp::LogSumExp,
        }
    }

    fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "ReduceSum",
            ReduceOp::Max => "ReduceMax",
            ReduceOp::Min => "ReduceMin",
            ReduceOp::Prod => "ReduceProd",
            ReduceOp::SumSquare => "ReduceSumSquare",
            ReduceOp::L1 => "ReduceL1",
            ReduceOp::L2 => "ReduceL2",
            ReduceOp::LogSum => "ReduceLogSum",
            ReduceOp::LogSumExp => "ReduceLogSumExp",
        }
    }

    /// The identity/accumulator seed for an empty reduction group.
    fn init(self) -> f32 {
        match self {
            ReduceOp::Sum
            | ReduceOp::SumSquare
            | ReduceOp::L1
            | ReduceOp::L2
            | ReduceOp::LogSum
            | ReduceOp::LogSumExp => 0.0,
            ReduceOp::Prod => 1.0,
            ReduceOp::Max => f32::NEG_INFINITY,
            ReduceOp::Min => f32::INFINITY,
        }
    }

    /// Fold accumulator `acc` with a new element `x`.
    fn fold(self, acc: f32, x: f32) -> f32 {
        match self {
            ReduceOp::Sum | ReduceOp::LogSum => acc + x,
            ReduceOp::Prod => acc * x,
            ReduceOp::SumSquare | ReduceOp::L2 => acc + x * x,
            ReduceOp::L1 => acc + x.abs(),
            // This is replaced by the stable two-accumulator path in `execute`.
            ReduceOp::LogSumExp => acc + x.exp(),
            // Max/Min propagate NaN and use IEEE-754-2019 signed-zero order.
            ReduceOp::Max => max_f32_nan_prop(acc, x),
            ReduceOp::Min => min_f32_nan_prop(acc, x),
        }
    }

    /// Final map applied to each accumulated group.
    fn finish(self, acc: f32) -> f32 {
        match self {
            ReduceOp::L2 => acc.sqrt(),
            ReduceOp::LogSum | ReduceOp::LogSumExp => acc.ln(),
            _ => acc,
        }
    }
}

/// Reduction kernel carrying the op, the attribute `axes` (opset < 13/18),
/// `keepdims` and `noop_with_empty_axes`.
pub struct ReduceKernel {
    op: ReduceOp,
    axes_attr: Option<Vec<i64>>,
    keepdims: bool,
    noop_with_empty_axes: bool,
}

macro_rules! reduce_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory reading `axes` (optional attribute), `keepdims` (default 1)
        /// and `noop_with_empty_axes` (default 0).
        pub struct $factory;
        impl KernelFactory for $factory {
            fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                let axes_attr = node
                    .attr("axes")
                    .and_then(|a| a.as_ints())
                    .map(<[i64]>::to_vec);
                let keepdims = node.attr("keepdims").and_then(|a| a.as_int()).unwrap_or(1) != 0;
                let noop_with_empty_axes = node
                    .attr("noop_with_empty_axes")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0)
                    != 0;
                Ok(Box::new(ReduceKernel {
                    op: $variant,
                    axes_attr,
                    keepdims,
                    noop_with_empty_axes,
                }))
            }
        }
    };
}

reduce_factory!(ReduceSumFactory, ReduceOp::Sum);
reduce_factory!(ReduceMaxFactory, ReduceOp::Max);
reduce_factory!(ReduceMinFactory, ReduceOp::Min);
reduce_factory!(ReduceProdFactory, ReduceOp::Prod);
reduce_factory!(ReduceSumSquareFactory, ReduceOp::SumSquare);
reduce_factory!(ReduceL1Factory, ReduceOp::L1);
reduce_factory!(ReduceL2Factory, ReduceOp::L2);
reduce_factory!(ReduceLogSumFactory, ReduceOp::LogSum);
reduce_factory!(ReduceLogSumExpFactory, ReduceOp::LogSumExp);

impl Kernel for ReduceKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(self.op.name(), inputs, outputs, 1, 2, 1)?;
        if matches!(self.op, ReduceOp::Max | ReduceOp::Min) && inputs[0].dtype == DataType::Bool {
            return self.execute_bool(inputs, &mut outputs[0]);
        }
        if matches!(inputs[0].dtype, DataType::Int64 | DataType::Int32)
            && matches!(
                self.op,
                ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min | ReduceOp::Prod
            )
        {
            return self.execute_integer(inputs, &mut outputs[0]);
        }
        if inputs[0].dtype == DataType::Float64 {
            return self.execute_f64(inputs, &mut outputs[0]);
        }
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;

        let kept_shape: Vec<usize> = (0..rank)
            .filter(|&d| !reduce[d])
            .map(|d| in_shape[d])
            .collect();
        let in_len = onnx_runtime_ir::checked_numel(in_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: input shape {in_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        let kept_count = onnx_runtime_ir::checked_numel(&kept_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: output shape {kept_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;

        if kept_count == 0 {
            let _ = self.keepdims;
            validate_f32_widen_input(self.op.name(), &inputs[0])?;
            return write_dense_f32_narrow(self.op.name(), &mut outputs[0], &[]);
        }

        if in_len > 0
            && let Some((outer, red, inner)) = contiguous_reduce_geometry(in_shape, &reduce, in_len)
        {
            let _ = self.keepdims;
            return execute_contiguous_f32(
                self.op.name(),
                self.op.as_contiguous(),
                &inputs[0],
                &mut outputs[0],
                outer,
                red,
                inner,
                kept_count,
            );
        }

        let x = to_dense_f32_widen(self.op.name(), &inputs[0])?;

        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_out_strides = compute_contiguous_strides(&kept_shape)?;

        let mut acc = vec![self.op.init(); kept_count];
        // `log(sum(exp(x)))` must avoid overflowing for large finite inputs.
        // Track a running maximum and the sum in that maximum's exponent frame.
        let mut logsumexp_max = vec![f32::NEG_INFINITY; kept_count];
        if in_len > 0 {
            let mut idx = vec![0usize; rank];
            loop {
                let mut in_off = 0usize;
                let mut out_off = 0usize;
                let mut kept_axis = 0usize;
                for d in 0..rank {
                    in_off += in_strides[d] as usize * idx[d];
                    if !reduce[d] {
                        out_off += kept_out_strides[kept_axis] as usize * idx[d];
                        kept_axis += 1;
                    }
                }
                if matches!(self.op, ReduceOp::LogSumExp) {
                    let value = x[in_off];
                    let max = logsumexp_max[out_off];
                    if value.is_nan() || max.is_nan() {
                        logsumexp_max[out_off] = f32::NAN;
                        acc[out_off] = f32::NAN;
                    } else if max == f32::NEG_INFINITY {
                        acc[out_off] = 1.0;
                        logsumexp_max[out_off] = value;
                    } else if max == f32::INFINITY {
                        // Avoid computing `inf - inf` for another infinite
                        // value. Any group containing +inf reduces to +inf.
                    } else if value > max {
                        acc[out_off] = acc[out_off] * (max - value).exp() + 1.0;
                        logsumexp_max[out_off] = value;
                    } else {
                        acc[out_off] += (value - max).exp();
                    }
                } else {
                    acc[out_off] = self.op.fold(acc[out_off], x[in_off]);
                }
                if !next_index(in_shape, &mut idx) {
                    break;
                }
            }
        }

        let out: Vec<f32> = if matches!(self.op, ReduceOp::LogSumExp) {
            acc.iter()
                .zip(&logsumexp_max)
                .take(kept_count)
                .map(|(&sum, &max)| max + sum.ln())
                .collect()
        } else {
            acc.iter()
                .take(kept_count)
                .map(|&a| self.op.finish(a))
                .collect()
        };
        let _ = self.keepdims;
        write_dense_f32_narrow(self.op.name(), &mut outputs[0], &out)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl ReduceKernel {
    fn execute_f64(&self, inputs: &[TensorView], output: &mut TensorMut) -> Result<()> {
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;
        let kept_shape = (0..rank)
            .filter(|&axis| !reduce[axis])
            .map(|axis| in_shape[axis])
            .collect::<Vec<_>>();
        let in_len = onnx_runtime_ir::checked_numel(in_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: input shape {in_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        let kept_count = onnx_runtime_ir::checked_numel(&kept_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: output shape {kept_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        if kept_count == 0 {
            let _ = self.keepdims;
            crate::strided::validate_host_storage::<f64>(self.op.name(), "X", &inputs[0])?;
            return write_dense::<f64>(output, &[]);
        }
        if in_len > 0
            && let Some((outer, red, inner)) = contiguous_reduce_geometry(in_shape, &reduce, in_len)
        {
            let _ = self.keepdims;
            return execute_contiguous_f64(
                self.op.name(),
                self.op.as_contiguous(),
                &inputs[0],
                output,
                outer,
                red,
                inner,
                kept_count,
            );
        }
        let x = to_dense_borrowed::<f64>(self.op.name(), &inputs[0])?;
        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_strides = compute_contiguous_strides(&kept_shape)?;
        let init_val = match self.op {
            ReduceOp::Sum
            | ReduceOp::SumSquare
            | ReduceOp::L1
            | ReduceOp::L2
            | ReduceOp::LogSum
            | ReduceOp::LogSumExp => 0.0f64,
            ReduceOp::Prod => 1.0f64,
            ReduceOp::Max => f64::NEG_INFINITY,
            ReduceOp::Min => f64::INFINITY,
        };
        let mut acc = vec![init_val; kept_count];
        let mut logsumexp_max = if matches!(self.op, ReduceOp::LogSumExp) {
            vec![f64::NEG_INFINITY; kept_count]
        } else {
            Vec::new()
        };

        if in_len > 0 {
            let mut index = vec![0; rank];
            loop {
                let mut input_offset = 0;
                let mut output_offset = 0;
                let mut kept_axis = 0;
                for axis in 0..rank {
                    input_offset += in_strides[axis] as usize * index[axis];
                    if !reduce[axis] {
                        output_offset += kept_strides[kept_axis] as usize * index[axis];
                        kept_axis += 1;
                    }
                }
                let value = x[input_offset];
                match self.op {
                    ReduceOp::LogSumExp => {
                        let max = logsumexp_max[output_offset];
                        if value.is_nan() || max.is_nan() {
                            logsumexp_max[output_offset] = f64::NAN;
                            acc[output_offset] = f64::NAN;
                        } else if max == f64::NEG_INFINITY {
                            acc[output_offset] = 1.0;
                            logsumexp_max[output_offset] = value;
                        } else if max == f64::INFINITY {
                            // Any group containing +inf reduces to +inf without
                            // evaluating the indeterminate expression inf - inf.
                        } else if value > max {
                            acc[output_offset] = acc[output_offset] * (max - value).exp() + 1.0;
                            logsumexp_max[output_offset] = value;
                        } else {
                            acc[output_offset] += (value - max).exp();
                        }
                    }
                    ReduceOp::Sum | ReduceOp::LogSum => acc[output_offset] += value,
                    ReduceOp::Prod => acc[output_offset] *= value,
                    ReduceOp::SumSquare | ReduceOp::L2 => acc[output_offset] += value * value,
                    ReduceOp::L1 => acc[output_offset] += value.abs(),
                    ReduceOp::Max => {
                        acc[output_offset] = max_f64_nan_prop(acc[output_offset], value)
                    }
                    ReduceOp::Min => {
                        acc[output_offset] = min_f64_nan_prop(acc[output_offset], value)
                    }
                }
                if !next_index(in_shape, &mut index) {
                    break;
                }
            }
        }

        let values = match self.op {
            ReduceOp::LogSumExp => acc
                .iter()
                .zip(&logsumexp_max)
                .take(kept_count)
                .map(|(&sum, &max)| max + sum.ln())
                .collect(),
            ReduceOp::LogSum => acc.iter().take(kept_count).map(|&sum| sum.ln()).collect(),
            ReduceOp::L2 => acc.iter().take(kept_count).map(|&sum| sum.sqrt()).collect(),
            _ => {
                acc.truncate(kept_count);
                acc
            }
        };
        let _ = self.keepdims;
        write_dense::<f64>(output, &values)
    }

    fn resolve_axes(&self, inputs: &[TensorView], rank: usize) -> Result<Vec<bool>> {
        let axes_input_present = inputs.len() == 2 && !inputs[1].is_absent();
        let axes_raw = if axes_input_present {
            Some(to_dense_i64(&inputs[1])?)
        } else {
            self.axes_attr.clone()
        };
        let mut reduce = vec![false; rank];
        match &axes_raw {
            Some(axes) if axes.is_empty() => {
                if !axes_input_present || !self.noop_with_empty_axes {
                    reduce.fill(true);
                }
            }
            Some(axes) => {
                for &axis in axes {
                    let normalized = if axis < 0 {
                        axis.checked_add(rank as i64)
                    } else {
                        Some(axis)
                    };
                    let Some(normalized) = normalized
                        .and_then(|v| usize::try_from(v).ok())
                        .filter(|&v| v < rank)
                    else {
                        return Err(EpError::KernelFailed(format!(
                            "{}: axis {axis} out of range for rank {rank}",
                            self.op.name()
                        )));
                    };
                    reduce[normalized] = true;
                }
            }
            None => {
                // An omitted axes input (and no legacy attribute) always means
                // reduce all axes. `noop_with_empty_axes` only applies to a
                // present, empty axes input.
                reduce.fill(true);
            }
        }
        Ok(reduce)
    }

    /// Reduce an integer tensor without leaving the integer domain.
    ///
    /// The general path widens to `f32`, which silently rounds any magnitude
    /// past 2^24 and rejects integer dtypes outright. ONNX defines
    /// `ReduceSum`/`ReduceMax`/`ReduceMin`/`ReduceProd` over the integer types,
    /// and callers use them on things like token counts and patch grid extents
    /// where an off-by-rounding answer is worse than no answer.
    ///
    /// Accumulation happens in `i64` regardless of the input width; the result
    /// is narrowed to whatever the output view declares.
    fn execute_integer(&self, inputs: &[TensorView], output: &mut TensorMut) -> Result<()> {
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;
        let kept_shape = (0..rank)
            .filter(|&axis| !reduce[axis])
            .map(|axis| in_shape[axis])
            .collect::<Vec<_>>();
        let in_len = onnx_runtime_ir::checked_numel(in_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: input shape {in_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        let kept = onnx_runtime_ir::checked_numel(&kept_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: output shape {kept_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        if !matches!(output.dtype, DataType::Int64 | DataType::Int32) {
            return Err(EpError::KernelFailed(format!(
                "{}: integer reduction output must be Int64 or Int32, got {:?}",
                self.op.name(),
                output.dtype
            )));
        }
        if kept == 0 {
            let _ = self.keepdims;
            inputs[0].validate().map_err(|e| {
                EpError::KernelFailed(format!("{}: invalid X view: {e}", self.op.name()))
            })?;
            if !inputs[0].device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "{}: X on {:?} is not Host-accessible",
                    self.op.name(),
                    inputs[0].device
                )));
            }
            return write_dense_bytes(output, &[]);
        }
        let x = to_dense_i64(&inputs[0])?;
        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_strides = compute_contiguous_strides(&kept_shape)?;
        let seed = match self.op {
            ReduceOp::Sum => 0,
            ReduceOp::Prod => 1,
            ReduceOp::Max => i64::MIN,
            ReduceOp::Min => i64::MAX,
            _ => unreachable!("integer reduction is only valid for Sum/Max/Min/Prod"),
        };
        let mut acc = vec![seed; kept];
        if in_len > 0 {
            let mut index = vec![0; rank];
            loop {
                let mut input_offset = 0;
                let mut output_offset = 0;
                let mut kept_axis = 0;
                for axis in 0..rank {
                    input_offset += in_strides[axis] as usize * index[axis];
                    if !reduce[axis] {
                        output_offset += kept_strides[kept_axis] as usize * index[axis];
                        kept_axis += 1;
                    }
                }
                let value = x[input_offset];
                let slot = &mut acc[output_offset];
                *slot = match self.op {
                    ReduceOp::Sum => slot.wrapping_add(value),
                    ReduceOp::Prod => slot.wrapping_mul(value),
                    ReduceOp::Max => (*slot).max(value),
                    ReduceOp::Min => (*slot).min(value),
                    _ => unreachable!("integer reduction is only valid for Sum/Max/Min/Prod"),
                };
                if !next_index(in_shape, &mut index) {
                    break;
                }
            }
        }
        let _ = self.keepdims;
        let bytes = match output.dtype {
            DataType::Int64 => acc
                .iter()
                .take(kept)
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>(),
            DataType::Int32 => acc
                .iter()
                .take(kept)
                .flat_map(|value| (*value as i32).to_le_bytes())
                .collect::<Vec<_>>(),
            other => {
                return Err(EpError::KernelFailed(format!(
                    "{}: integer reduction output must be Int64 or Int32, got {other:?}",
                    self.op.name()
                )));
            }
        };
        write_dense_bytes(output, &bytes)
    }

    fn execute_bool(&self, inputs: &[TensorView], output: &mut TensorMut) -> Result<()> {
        let in_shape = inputs[0].shape;
        let rank = in_shape.len();
        let reduce = self.resolve_axes(inputs, rank)?;
        let kept_shape = (0..rank)
            .filter(|&axis| !reduce[axis])
            .map(|axis| in_shape[axis])
            .collect::<Vec<_>>();
        let in_len = onnx_runtime_ir::checked_numel(in_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: input shape {in_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        let kept_count = onnx_runtime_ir::checked_numel(&kept_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{}: output shape {kept_shape:?} overflows element count; reduce tensor dimensions",
                self.op.name()
            ))
        })?;
        if kept_count == 0 {
            inputs[0].validate().map_err(|e| {
                EpError::KernelFailed(format!("{}: invalid X view: {e}", self.op.name()))
            })?;
            if !inputs[0].device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "{}: X on {:?} is not Host-accessible",
                    self.op.name(),
                    inputs[0].device
                )));
            }
            return write_dense_bytes(output, &[]);
        }
        let x = to_dense_bytes(&inputs[0])?;
        let in_strides = compute_contiguous_strides(in_shape)?;
        let kept_strides = compute_contiguous_strides(&kept_shape)?;
        let identity = matches!(self.op, ReduceOp::Min);
        let mut values = vec![identity; kept_count];

        if in_len > 0 {
            let mut index = vec![0; rank];
            loop {
                let mut input_offset = 0;
                let mut output_offset = 0;
                let mut kept_axis = 0;
                for axis in 0..rank {
                    input_offset += in_strides[axis] as usize * index[axis];
                    if !reduce[axis] {
                        output_offset += kept_strides[kept_axis] as usize * index[axis];
                        kept_axis += 1;
                    }
                }
                let value = x[input_offset] != 0;
                values[output_offset] = match self.op {
                    ReduceOp::Max => values[output_offset] || value,
                    ReduceOp::Min => values[output_offset] && value,
                    _ => unreachable!("boolean reduction is only valid for ReduceMax/ReduceMin"),
                };
                if !next_index(in_shape, &mut index) {
                    break;
                }
            }
        }

        let bytes = values.into_iter().map(u8::from).collect::<Vec<_>>();
        write_dense_bytes(output, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;
    use onnx_runtime_ir::DataType;

    fn run_attr(op: ReduceOp, axes: Option<Vec<i64>>, x: &Owned, out: &mut Owned) {
        ReduceKernel {
            op,
            axes_attr: axes,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
    }

    fn run_axes_input(op: ReduceOp, x: &Owned, axes: &Owned, out: &mut Owned) {
        ReduceKernel {
            op,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
    }

    fn run_omitted_axes(op: ReduceOp, x: &Owned, out: &mut Owned) {
        ReduceKernel {
            op,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(
            &[x.view(), TensorView::absent(DataType::Int64)],
            &mut [out.view_mut()],
        )
        .unwrap();
    }

    #[test]
    fn sum_axis1() {
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::Sum, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![6., 15.]);
    }

    #[test]
    fn sum_int64_axis1() {
        let x = Owned::i64(&[2, 3], &[1, 2, 3, 4, 5, 6]);
        let mut out = Owned::zeros(DataType::Int64, &[2, 1]);
        run_attr(ReduceOp::Sum, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_i64(), vec![6, 15]);
    }

    #[test]
    fn max_min_prod_int64_axis1() {
        let x = Owned::i64(&[2, 3], &[1, 9, 3, 4, 5, 0]);
        for (op, expected) in [
            (ReduceOp::Max, vec![9, 5]),
            (ReduceOp::Min, vec![1, 0]),
            (ReduceOp::Prod, vec![27, 0]),
        ] {
            let mut out = Owned::zeros(DataType::Int64, &[2, 1]);
            run_attr(op, Some(vec![1]), &x, &mut out);
            assert_eq!(out.to_i64(), expected);
        }
    }

    #[test]
    fn max_int64_reduce_all_to_scalar() {
        // The shape the Muse Glimmer vision tower produces: reduce a 1-D int64
        // patch-extent vector down to a scalar with no axes input.
        let x = Owned::i64(&[3], &[7, 42, 13]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run_omitted_axes(ReduceOp::Max, &x, &mut out);
        assert_eq!(out.to_i64(), vec![42]);
    }

    #[test]
    fn max_int64_preserves_values_beyond_f32_precision() {
        // Widening through f32 rounds anything past 2^24, so these two distinct
        // values would collapse onto the same float and pick the wrong maximum.
        let low = (1_i64 << 40) + 1;
        let high = (1_i64 << 40) + 2;
        let x = Owned::i64(&[2], &[high, low]);
        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run_omitted_axes(ReduceOp::Max, &x, &mut out);
        assert_eq!(out.to_i64(), vec![high]);

        let mut out = Owned::zeros(DataType::Int64, &[1]);
        run_omitted_axes(ReduceOp::Min, &x, &mut out);
        assert_eq!(out.to_i64(), vec![low]);
    }

    #[test]
    fn min_int64_negative_values() {
        let x = Owned::i64(&[2, 2], &[-5, 3, -9, -1]);
        let mut out = Owned::zeros(DataType::Int64, &[2, 1]);
        run_attr(ReduceOp::Min, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_i64(), vec![-5, -9]);
    }

    #[test]
    fn max_int32_reduces_to_int32_output() {
        // The shape the Muse Glimmer vision tower attention produces: an int32
        // window-extent vector reduced to a single int32.
        let x = Owned::i32(&[6], &[3, 11, 7, 11, 2, 9]);
        let mut out = Owned::zeros(DataType::Int32, &[1]);
        run_omitted_axes(ReduceOp::Max, &x, &mut out);
        assert_eq!(out.to_i32(), vec![11]);
    }

    #[test]
    fn int32_sum_min_prod_reduce_to_int32_output() {
        let x = Owned::i32(&[2, 3], &[1, 9, 3, 4, 5, 0]);
        for (op, expected) in [
            (ReduceOp::Sum, vec![13, 9]),
            (ReduceOp::Min, vec![1, 0]),
            (ReduceOp::Prod, vec![27, 0]),
        ] {
            let mut out = Owned::zeros(DataType::Int32, &[2, 1]);
            run_attr(op, Some(vec![1]), &x, &mut out);
            assert_eq!(out.to_i32(), expected);
        }
    }

    #[test]
    fn sum_axes_from_input() {
        // Modern opset-13 signature: axes come as input 1.
        let x = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let axes = Owned::i64(&[1], &[0]);
        let mut out = Owned::zeros_f32(&[1, 3]);
        run_axes_input(ReduceOp::Sum, &x, &axes, &mut out);
        assert_eq!(out.to_f32(), vec![5., 7., 9.]);
    }

    #[test]
    fn max_min_negative_axis() {
        let x = Owned::f32(&[2, 3], &[1., 9., 3., 4., 5., 0.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::Max, Some(vec![-1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![9., 5.]);
        run_attr(ReduceOp::Min, Some(vec![-1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![1., 0.]);
    }

    #[test]
    fn prod_and_sumsquare() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 2]);
        run_attr(ReduceOp::Prod, Some(vec![0]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![3., 8.]);
        run_attr(ReduceOp::SumSquare, Some(vec![0]), &x, &mut out);
        // col0: 1+9=10, col1: 4+16=20
        assert_eq!(out.to_f32(), vec![10., 20.]);
    }

    #[test]
    fn l2_norm() {
        let x = Owned::f32(&[1, 2], &[3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        run_attr(ReduceOp::L2, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![5.0]);
    }

    #[test]
    fn l1_and_log_sum() {
        let x = Owned::f32(&[2, 2], &[-1., 2., -3., 4.]);
        let mut l1 = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::L1, Some(vec![1]), &x, &mut l1);
        assert_eq!(l1.to_f32(), vec![3., 7.]);

        let positive = Owned::f32(&[2], &[1., 3.]);
        let mut log_sum = Owned::zeros_f32(&[1]);
        run_attr(ReduceOp::LogSum, Some(vec![0]), &positive, &mut log_sum);
        assert!((log_sum.to_f32()[0] - 4_f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn log_sum_exp_is_stable_for_large_values() {
        let x = Owned::f32(&[2], &[1_000., 1_001.]);
        let mut out = Owned::zeros_f32(&[1]);
        run_attr(ReduceOp::LogSumExp, Some(vec![0]), &x, &mut out);
        assert!((out.to_f32()[0] - (1_001.0 + (-1_f32).exp().ln_1p())).abs() < 1e-5);
    }

    #[test]
    fn log_sum_f64_keeps_finite_extreme_values() {
        let x = Owned::f64(&[2, 2], &[1.0e300, 1.0e300, 16_777_216.0, 1.0]);
        let mut out = Owned::zeros(DataType::Float64, &[2, 1]);
        run_attr(ReduceOp::LogSum, Some(vec![1]), &x, &mut out);
        let actual = out.to_f64();
        let expected = [(2.0e300_f64).ln(), 16_777_217.0_f64.ln()];
        assert!(actual[0].is_finite());
        assert!((actual[0] - expected[0]).abs() < 1e-12);
        assert!((actual[1] - expected[1]).abs() < 1e-12);
    }

    #[test]
    fn log_sum_exp_f64_preserves_sub_f32_axis_delta() {
        let x = Owned::f64(&[2, 2], &[1_000.0, 1_000.0 + 1.0e-10, -1_000.0, -999.0]);
        let axes = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros(DataType::Float64, &[2]);
        ReduceKernel {
            op: ReduceOp::LogSumExp,
            axes_attr: None,
            keepdims: false,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        let expected = [
            1_000.0 + (1.0 + 1.0e-10_f64.exp()).ln(),
            -999.0 + (-1.0_f64).exp().ln_1p(),
        ];
        assert!(
            out.to_f64()
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| (actual - expected).abs() < 1e-12)
        );
    }

    #[test]
    fn logarithmic_f64_empty_reduced_axis_is_negative_infinity() {
        let x = Owned::f64(&[2, 0], &[]);
        for op in [ReduceOp::LogSum, ReduceOp::LogSumExp] {
            let mut out = Owned::zeros(DataType::Float64, &[2, 1]);
            run_attr(op, Some(vec![1]), &x, &mut out);
            assert_eq!(out.to_f64(), vec![f64::NEG_INFINITY; 2]);
        }
    }

    #[test]
    fn logarithmic_integer_kernel_behavior_is_unchanged() {
        let x = Owned::i64(&[2], &[1, 3]);
        for op in [ReduceOp::LogSum, ReduceOp::LogSumExp] {
            let mut out = Owned::zeros(DataType::Int64, &[1]);
            let error = ReduceKernel {
                op,
                axes_attr: Some(vec![0]),
                keepdims: true,
                noop_with_empty_axes: false,
            }
            .execute(&[x.view()], &mut [out.view_mut()])
            .expect_err("the baseline kernel rejects integer logarithmic inputs");
            let message = error.to_string();
            assert!(
                message.contains("unsupported element type Int64"),
                "{message}"
            );
            assert!(message.contains("insert a `Cast`"), "{message}");
        }
    }

    #[test]
    fn log_sum_exp_axes_attribute_keepdims() {
        let x = Owned::f32(&[2, 2], &[0., 1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::LogSumExp, Some(vec![1]), &x, &mut out);
        let expected = [1.0 + (-1_f32).exp().ln_1p(), 3.0 + (-1_f32).exp().ln_1p()];
        assert!(
            out.to_f32()
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| (actual - expected).abs() < 1e-6)
        );
    }

    #[test]
    fn log_sum_exp_axes_input_negative_axis_without_keepdims() {
        let x = Owned::f32(&[2, 2], &[0., 1., 2., 3.]);
        let axes = Owned::i64(&[1], &[-1]);
        let mut out = Owned::zeros_f32(&[2]);
        ReduceKernel {
            op: ReduceOp::LogSumExp,
            axes_attr: None,
            keepdims: false,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view(), axes.view()], &mut [out.view_mut()])
        .unwrap();
        let expected = [1.0 + (-1_f32).exp().ln_1p(), 3.0 + (-1_f32).exp().ln_1p()];
        assert!(
            out.to_f32()
                .iter()
                .zip(expected)
                .all(|(&actual, expected)| (actual - expected).abs() < 1e-6)
        );
    }

    #[test]
    fn omitted_axes_reduce_all_for_opset18_reductions() {
        let x = Owned::f32(&[2, 2], &[-1., 2., -3., 4.]);
        let mut l1 = Owned::zeros_f32(&[1, 1]);
        run_omitted_axes(ReduceOp::L1, &x, &mut l1);
        assert_eq!(l1.to_f32(), vec![10.]);

        let positive = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut log_sum = Owned::zeros_f32(&[1, 1]);
        run_omitted_axes(ReduceOp::LogSum, &positive, &mut log_sum);
        assert!((log_sum.to_f32()[0] - 10_f32.ln()).abs() < 1e-6);

        let mut log_sum_exp = Owned::zeros_f32(&[1, 1]);
        run_omitted_axes(ReduceOp::LogSumExp, &positive, &mut log_sum_exp);
        assert!(
            (log_sum_exp.to_f32()[0]
                - (4.0 + (1.0 + (-1_f32).exp() + (-2_f32).exp() + (-3_f32).exp()).ln()))
            .abs()
                < 1e-6
        );
    }

    #[test]
    fn log_sum_exp_with_positive_infinities_is_infinite() {
        let x = Owned::f32(&[2], &[f32::INFINITY, f32::INFINITY]);
        let mut out = Owned::zeros_f32(&[1]);
        run_attr(ReduceOp::LogSumExp, Some(vec![0]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![f32::INFINITY]);
    }

    #[test]
    fn reduce_all_default() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        run_attr(ReduceOp::Sum, None, &x, &mut out);
        assert_eq!(out.to_f32(), vec![10.]);
    }

    #[test]
    fn empty_axes_noop_applies_per_element_map() {
        // noop_with_empty_axes reduces NO axis, but the per-element pre-map still
        // applies: ReduceSumSquare on [1,2,3] with empty axes + noop -> [1,4,9].
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[3]);
        ReduceKernel {
            op: ReduceOp::SumSquare,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(
            &[x.view(), Owned::i64(&[0], &[]).view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 4., 9.]);
    }

    #[test]
    fn empty_axes_noop_sum_is_identity() {
        let x = Owned::f32(&[3], &[1., 2., 3.]);
        let mut out = Owned::zeros_f32(&[3]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(
            &[x.view(), Owned::i64(&[0], &[]).view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![1., 2., 3.]);
    }

    #[test]
    fn empty_axes_input_without_noop_reduces_all() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(
            &[x.view(), Owned::i64(&[0], &[]).view()],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![10.]);
    }

    #[test]
    fn omitted_axes_reduce_all_despite_noop_with_empty_axes() {
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let mut out = Owned::zeros_f32(&[1, 1]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: None,
            keepdims: true,
            noop_with_empty_axes: true,
        }
        .execute(
            &[x.view(), TensorView::absent(DataType::Int64)],
            &mut [out.view_mut()],
        )
        .unwrap();
        assert_eq!(out.to_f32(), vec![10.]);
    }

    #[test]
    fn max_min_bool_inputs() {
        let x = Owned::bool_(&[2, 3], &[false, true, false, true, true, false]);
        let mut max = Owned::zeros(DataType::Bool, &[2, 1]);
        run_attr(ReduceOp::Max, Some(vec![1]), &x, &mut max);
        assert_eq!(max.to_bool(), vec![true, true]);

        let mut min = Owned::zeros(DataType::Bool, &[2, 1]);
        run_attr(ReduceOp::Min, Some(vec![1]), &x, &mut min);
        assert_eq!(min.to_bool(), vec![false, false]);
    }

    #[test]
    fn sum_empty_non_reduced_axis_is_empty() {
        // Reducing axis 0 leaves the zero-sized axis 1 in the result.
        let x = Owned::f32(&[2, 0], &[]);
        let mut out = Owned::zeros_f32(&[0]);
        run_attr(ReduceOp::Sum, Some(vec![0]), &x, &mut out);
        assert!(out.to_f32().is_empty());
    }

    #[test]
    fn sum_empty_reduced_axis_uses_additive_identity() {
        let x = Owned::f32(&[2, 0], &[]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        run_attr(ReduceOp::Sum, Some(vec![1]), &x, &mut out);
        assert_eq!(out.to_f32(), vec![0., 0.]);
    }
    #[test]
    fn reduce_sum_bf16_matches_widened_f32_reference() {
        let x = Owned::bf16(&[2, 3], &[-80., 0., 1., 80., -1., 2.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[2, 1]);
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[x.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(
            out.to_bf16_as_f32(),
            vec![
                half::bf16::from_f32(-79.).to_f32(),
                half::bf16::from_f32(81.).to_f32()
            ]
        );
    }

    #[test]
    fn reduce_sum_fast_path_accepts_uninitialized_outputs_for_inner_and_last_axis() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        let data: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.5).collect();
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &[2, 3, 4],
            &[12, 4, 1],
            DeviceId::cpu(),
        );

        // inner == 1 (axis 2 -> [2, 3, 1])
        let mut uninit_last = vec![MaybeUninit::<f32>::uninit(); 6];
        let ov_last = TensorMut::new(
            DevicePtrMut(uninit_last.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 3, 1],
            &[3, 1, 1],
            DeviceId::cpu(),
        );
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![2]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[iv], &mut [ov_last])
        .unwrap();
        let got_last: Vec<f32> = uninit_last
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for (row, &g) in data.chunks_exact(4).zip(&got_last) {
            assert_eq!(g.to_bits(), row.iter().sum::<f32>().to_bits());
        }

        // inner > 1 (axis 1 -> [2, 1, 4])
        let mut uninit_mid = vec![MaybeUninit::<f32>::uninit(); 8];
        let ov_mid = TensorMut::new(
            DevicePtrMut(uninit_mid.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 1, 4],
            &[4, 4, 1],
            DeviceId::cpu(),
        );
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[iv], &mut [ov_mid])
        .unwrap();
        let got_mid: Vec<f32> = uninit_mid
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        for o in 0..2 {
            for i in 0..4 {
                let want = data[o * 12 + i] + data[o * 12 + 4 + i] + data[o * 12 + 8 + i];
                assert_eq!(got_mid[o * 4 + i].to_bits(), want.to_bits());
            }
        }

        // Valid empty shape with huge leading dims must not overflow before short-circuit.
        let big = i64::MAX as usize;
        let big_shape = [big, 3, 0];
        let big_strides = [0i64, 0, 1];
        let big_out_shape = [big, 1, 0];
        let big_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &big_shape,
            &big_strides,
            DeviceId::cpu(),
        );
        let mut big_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &big_out_shape,
            &big_strides,
            DeviceId::cpu(),
        );
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[big_in], std::slice::from_mut(&mut big_out))
        .unwrap();
    }

    #[test]
    fn contiguous_geometry_classifies_contiguous_multi_axis_and_rejects_gapped() {
        assert_eq!(
            contiguous_reduce_geometry(&[2, 3, 5, 7], &[false, false, true, true], 210),
            Some((6, 35, 1))
        );
        assert_eq!(
            contiguous_reduce_geometry(&[1, 1, 4, 16], &[true, false, true, false], 64),
            Some((1, 4, 16))
        );
        assert_eq!(
            contiguous_reduce_geometry(&[2, 3, 4], &[true, true, true], 24),
            Some((1, 24, 1))
        );
        assert_eq!(
            contiguous_reduce_geometry(&[2, 3, 4], &[false, false, false], 24),
            Some((24, 1, 1))
        );
        assert_eq!(
            contiguous_reduce_geometry(&[2, 3, 4], &[true, false, true], 24),
            None
        );
    }

    #[test]
    fn simd_and_parallel_contiguous_reductions_match_f64_reference_across_all_ops() {
        let all_ops = [
            ContiguousReduceOp::Sum,
            ContiguousReduceOp::Mean,
            ContiguousReduceOp::Max,
            ContiguousReduceOp::Min,
            ContiguousReduceOp::Prod,
            ContiguousReduceOp::SumSquare,
            ContiguousReduceOp::L1,
            ContiguousReduceOp::L2,
            ContiguousReduceOp::LogSum,
            ContiguousReduceOp::LogSumExp,
        ];
        let reference = |op: ContiguousReduceOp, vals: &[f32]| -> f64 {
            match op {
                ContiguousReduceOp::Sum => vals.iter().map(|&v| f64::from(v)).sum(),
                ContiguousReduceOp::Mean => {
                    vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64
                }
                ContiguousReduceOp::Max => vals.iter().fold(f64::NEG_INFINITY, |a, &v| {
                    let b = f64::from(v);
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.max(b)
                    }
                }),
                ContiguousReduceOp::Min => vals.iter().fold(f64::INFINITY, |a, &v| {
                    let b = f64::from(v);
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.min(b)
                    }
                }),
                ContiguousReduceOp::Prod => vals.iter().fold(1.0f64, |a, &v| a * f64::from(v)),
                ContiguousReduceOp::SumSquare => {
                    vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum()
                }
                ContiguousReduceOp::L1 => vals.iter().map(|&v| f64::from(v).abs()).sum(),
                ContiguousReduceOp::L2 => vals
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    .sqrt(),
                ContiguousReduceOp::LogSum => vals.iter().map(|&v| f64::from(v)).sum::<f64>().ln(),
                ContiguousReduceOp::LogSumExp => {
                    let m = vals
                        .iter()
                        .copied()
                        .map(f64::from)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let s: f64 = vals.iter().map(|&v| (f64::from(v) - m).exp()).sum();
                    m + s.ln()
                }
            }
        };

        // Case 1: inner == 1, parallel + SIMD (`[64, 275]` = 17,600 >= 16K).
        let (outer1, red1) = if cfg!(miri) { (3, 19) } else { (64, 275) };
        let src1: Vec<f32> = (0..outer1 * red1)
            .map(|i| 0.95 + ((i * 17) % 23) as f32 * 0.005)
            .collect();
        for op in all_ops {
            let mut dst = vec![MaybeUninit::<f32>::uninit(); outer1];
            reduce_contiguous_f32_uninit(op, &src1, &mut dst, outer1, red1, 1);
            for (o, slot) in dst.into_iter().enumerate() {
                let got = unsafe { slot.assume_init() };
                let want = reference(op, &src1[o * red1..(o + 1) * red1]);
                let tol = (want.abs() * 1e-4).max(1e-4);
                assert!(
                    (f64::from(got) - want).abs() <= tol,
                    "inner==1 o={o}: got={got} want={want}"
                );
            }
        }

        // Case 2: inner > 1, parallel + SIMD (`[32, 8, 67]` = 17,152 >= 16K).
        let (outer2, red2, inner2) = if cfg!(miri) { (2, 4, 11) } else { (32, 8, 67) };
        let src2: Vec<f32> = (0..outer2 * red2 * inner2)
            .map(|i| 0.5 + ((i * 13) % 31) as f32 * 0.04)
            .collect();
        for op in all_ops {
            let mut dst = vec![MaybeUninit::<f32>::uninit(); outer2 * inner2];
            reduce_contiguous_f32_uninit(op, &src2, &mut dst, outer2, red2, inner2);
            for o in 0..outer2 {
                for j in 0..inner2 {
                    let got = unsafe { dst[o * inner2 + j].assume_init() };
                    let col: Vec<f32> = (0..red2)
                        .map(|r| src2[(o * red2 + r) * inner2 + j])
                        .collect();
                    let want = reference(op, &col);
                    let tol = (want.abs() * 1e-4).max(1e-4);
                    assert!(
                        (f64::from(got) - want).abs() <= tol,
                        "inner>1 o={o} j={j}: got={got} want={want}"
                    );
                }
            }
        }
    }

    #[test]
    fn reduce_simd_edge_cases_nan_prod_zero_signed_zero_and_i64_min_axis() {
        // 1. NaN propagation across SIMD Max / Min / LogSumExp (`inner == 1` and `inner > 1`).
        let mut row = vec![1.0f32; 35];
        row[19] = f32::NAN;
        assert!(reduce_last_axis_slice(ContiguousReduceOp::Max, &row).is_nan());
        assert!(reduce_last_axis_slice(ContiguousReduceOp::Min, &row).is_nan());
        assert!(reduce_last_axis_slice(ContiguousReduceOp::LogSumExp, &row).is_nan());

        let mut slab = vec![1.0f32; 3 * 19];
        slab[19 + 11] = f32::NAN;
        for op in [
            ContiguousReduceOp::Max,
            ContiguousReduceOp::Min,
            ContiguousReduceOp::LogSumExp,
        ] {
            let mut out = vec![MaybeUninit::<f32>::uninit(); 19];
            reduce_contiguous_f32_uninit(op, &slab, &mut out, 1, 3, 19);
            assert!(unsafe { out[11].assume_init() }.is_nan());
            assert!(unsafe { out[10].assume_init() }.is_finite());
        }

        // 2. Prod: overflow-then-zero stays 0.0 and tiny-pair-then-large stays representable.
        let mut prod_row = vec![1.0f32; 20];
        prod_row[0] = 1e30;
        prod_row[1] = 0.0;
        prod_row[8] = 1e30;
        prod_row[16] = 1e30;
        let p = reduce_last_axis_slice(ContiguousReduceOp::Prod, &prod_row);
        assert_eq!(p, 0.0, "expected 0.0, got {p}");

        let mut underflow_row = vec![1.0f32; 16];
        underflow_row[0] = 1e-24;
        underflow_row[1] = 1e30;
        underflow_row[8] = 1e-24;
        let p2 = reduce_last_axis_slice(ContiguousReduceOp::Prod, &underflow_row);
        assert!(
            (p2 - 1e-18).abs() <= 1e-23,
            "representable product must not underflow to 0: got {p2:e}"
        );

        // 3. Sum / Mean overflow recovery is consistent across inner == 1 and inner > 1.
        let mut alt = vec![0.0f32; 16];
        for i in 0..8 {
            alt[2 * i] = f32::MAX;
            alt[2 * i + 1] = -f32::MAX;
        }
        assert_eq!(reduce_last_axis_slice(ContiguousReduceOp::Sum, &alt), 0.0);
        let max_row = vec![f32::MAX; 16];
        assert_eq!(
            reduce_last_axis_slice(ContiguousReduceOp::Mean, &max_row),
            f32::MAX
        );
        let mut interior_alt = vec![0.0f32; 16 * 8];
        for r in 0..16 {
            let val = if r % 2 == 0 { f32::MAX } else { -f32::MAX };
            for j in 0..8 {
                interior_alt[r * 8 + j] = val;
            }
        }
        let mut out_alt = vec![MaybeUninit::<f32>::uninit(); 8];
        reduce_contiguous_f32_uninit(
            ContiguousReduceOp::Sum,
            &interior_alt,
            &mut out_alt,
            1,
            16,
            8,
        );
        assert!(
            out_alt
                .into_iter()
                .all(|s| unsafe { s.assume_init() } == 0.0)
        );
        let interior_max = vec![f32::MAX; 16 * 8];
        let mut out_mean = vec![MaybeUninit::<f32>::uninit(); 8];
        reduce_contiguous_f32_uninit(
            ContiguousReduceOp::Mean,
            &interior_max,
            &mut out_mean,
            1,
            16,
            8,
        );
        assert!(
            out_mean
                .into_iter()
                .all(|s| unsafe { s.assume_init() } == f32::MAX)
        );

        // 4. Max / Min signed-zero tie consistency in both operand orders (`+0.0 > -0.0`).
        for (a, b) in [(0.0f32, -0.0f32), (-0.0f32, 0.0f32)] {
            let mut zrow = vec![a; 16];
            zrow[9] = b;
            assert_eq!(
                reduce_last_axis_slice(ContiguousReduceOp::Max, &zrow).to_bits(),
                0.0f32.to_bits()
            );
            assert_eq!(
                reduce_last_axis_slice(ContiguousReduceOp::Min, &zrow).to_bits(),
                (-0.0f32).to_bits()
            );

            let mut zslab = vec![a; 2 * 8];
            for j in 0..8 {
                zslab[8 + j] = b;
            }
            let mut zmax = vec![MaybeUninit::<f32>::uninit(); 8];
            let mut zmin = vec![MaybeUninit::<f32>::uninit(); 8];
            reduce_contiguous_f32_uninit(ContiguousReduceOp::Max, &zslab, &mut zmax, 1, 2, 8);
            reduce_contiguous_f32_uninit(ContiguousReduceOp::Min, &zslab, &mut zmin, 1, 2, 8);
            assert!(
                zmax.into_iter()
                    .all(|s| unsafe { s.assume_init() }.to_bits() == 0.0f32.to_bits())
            );
            assert!(
                zmin.into_iter()
                    .all(|s| unsafe { s.assume_init() }.to_bits() == (-0.0f32).to_bits())
            );
        }

        // 5. All -0.0 Sum and Mean yield +0.0 (matching scalar 0.0 + x).
        let neg_zeros = vec![-0.0f32; 24];
        assert_eq!(
            reduce_last_axis_slice(ContiguousReduceOp::Sum, &neg_zeros).to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(
            reduce_last_axis_slice(ContiguousReduceOp::Mean, &neg_zeros).to_bits(),
            0.0f32.to_bits()
        );

        // 6. i64::MIN and 2^32 axes return clean KernelFailed instead of overflowing/truncating.
        let x = Owned::f32(&[2, 3], &[1.0; 6]);
        let mut out = Owned::zeros_f32(&[2, 1]);
        for bad_axis in [i64::MIN, 1_i64 << 32] {
            let err = ReduceKernel {
                op: ReduceOp::Sum,
                axes_attr: Some(vec![bad_axis]),
                keepdims: true,
                noop_with_empty_axes: false,
            }
            .execute(&[x.view()], &mut [out.view_mut()])
            .unwrap_err();
            assert!(err.to_string().contains("out of range"), "{err}");
        }

        // 7. Empty integer reduction still validates output dtype before returning.
        let empty_i64 = Owned::i64(&[0, 2], &[]);
        let mut wrong_f32 = Owned::zeros_f32(&[0, 1]);
        let err = ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[empty_i64.view()], &mut [wrong_f32.view_mut()])
        .unwrap_err();
        assert!(
            err.to_string().contains("Int64 or Int32"),
            "empty integer reduction must reject Float32 output: {err}"
        );
    }

    #[test]
    fn float64_reduce_max_min_l1_l2_prod_preserve_sub_f32_range() {
        // Values below f32::MIN_POSITIVE (~1.17e-38) must not underflow to 0.0 in Float64!
        let x = Owned::f64(&[2], &[2e-60, -1e-61]);
        let mut out = Owned::zeros(DataType::Float64, &[1]);

        run_attr(ReduceOp::Max, Some(vec![0]), &x, &mut out);
        assert_eq!(out.to_f64(), vec![2e-60]);

        run_attr(ReduceOp::Min, Some(vec![0]), &x, &mut out);
        assert_eq!(out.to_f64(), vec![-1e-61]);

        run_attr(ReduceOp::L1, Some(vec![0]), &x, &mut out);
        assert!((out.to_f64()[0] - 2.1e-60).abs() < 1e-74);

        run_attr(ReduceOp::L2, Some(vec![0]), &x, &mut out);
        let exp_l2 = (4e-120_f64 + 1e-122_f64).sqrt();
        assert!((out.to_f64()[0] - exp_l2).abs() < 1e-74);

        run_attr(ReduceOp::Prod, Some(vec![0]), &x, &mut out);
        assert!((out.to_f64()[0] - (-2e-121)).abs() < 1e-135);

        // NaN propagation in Float64 Max / Min
        let x_nan = Owned::f64(&[2], &[2e-60, f64::NAN]);
        run_attr(ReduceOp::Max, Some(vec![0]), &x_nan, &mut out);
        assert!(out.to_f64()[0].is_nan());
        run_attr(ReduceOp::Min, Some(vec![0]), &x_nan, &mut out);
        assert!(out.to_f64()[0].is_nan());

        // Multi-slab inner > 1 Float64 fast path + uninit output + LogSumExp overflow guard.
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;
        use std::mem::MaybeUninit;

        let data: Vec<f64> = vec![
            1e-60, 2e-60, -0.0, 500.0, // slab 0, r=0
            3e-60, -4e-60, -0.0, 500.0, // slab 0, r=1
            -1e-60, 5e-60, 0.0, -500.0, // slab 1, r=0
            2e-60, -1e-60, -0.0, -500.0, // slab 1, r=1
        ];
        let mut uninit = [MaybeUninit::<f64>::uninit(); 8];
        let iv = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float64,
            &[2, 2, 4],
            &[8, 4, 1],
            DeviceId::cpu(),
        );
        let ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Float64,
            &[2, 1, 4],
            &[4, 4, 1],
            DeviceId::cpu(),
        );
        ReduceKernel {
            op: ReduceOp::Sum,
            axes_attr: Some(vec![1]),
            keepdims: true,
            noop_with_empty_axes: false,
        }
        .execute(&[iv], &mut [ov])
        .unwrap();
        let got: Vec<f64> = uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert_eq!(got[0], 4e-60);
        assert_eq!(got[1], -2e-60);
        assert_eq!(got[2].to_bits(), 0.0f64.to_bits());
        assert_eq!(got[3], 1000.0);
        assert_eq!(got[4], 1e-60);
        assert_eq!(got[5], 4e-60);
        assert_eq!(got[6].to_bits(), 0.0f64.to_bits());
        assert_eq!(got[7], -1000.0);

        let mut lse_out = Owned::zeros(DataType::Float64, &[2, 1, 4]);
        let lse_in = Owned::f64(&[2, 2, 4], &data);
        run_attr(ReduceOp::LogSumExp, Some(vec![1]), &lse_in, &mut lse_out);
        let lse = lse_out.to_f64();
        assert!((lse[3] - (500.0 + 2.0f64.ln())).abs() < 1e-12);
        assert!((lse[7] - (-500.0 + 2.0f64.ln())).abs() < 1e-12);
    }
}
