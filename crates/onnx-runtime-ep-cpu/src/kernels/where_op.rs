//! `Where(cond, x, y)`: elementwise select with numpy-style broadcasting
//! (`docs/architecture/ORT2.md` §4.4).
//!
//! `cond` is a `Bool` tensor; `x` and `y` share the output dtype. The three
//! operands broadcast together to the output shape. Selection copies raw
//! element bytes (`x` where `cond` is true, else `y`), so the kernel is
//! **dtype-agnostic** across every fixed-width `x`/`y` dtype.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, compute_contiguous_strides};

use super::{check_arity, elem_size, to_dense_bytes, write_dense_bytes};
use crate::strided::next_index;

/// Element threshold above which `Where` fans out across `task_runtime`.
#[cfg(not(miri))]
const MIN_PARALLEL_WHERE_ELEMENTS: usize = 64 * 1024;

/// Target output bytes per parallel task chunk.
#[cfg(not(miri))]
const WHERE_TILE_BYTES: usize = 64 * 1024;

/// Stateless `Where` kernel (broadcasting select, dtype-agnostic on x/y).
pub struct WhereKernel;

/// Factory for [`WhereKernel`] (no attributes).
pub struct WhereFactory;

impl KernelFactory for WhereFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(WhereKernel))
    }
}

/// Effective per-output-axis element strides of `src_shape` right-aligned to
/// `out_shape` (0 where the axis is broadcast). Errors on an incompatible axis
/// or higher-rank operand.
pub(super) fn effective_strides(
    op: &str,
    src_shape: &[usize],
    out_shape: &[usize],
) -> Result<Vec<i64>> {
    let out_rank = out_shape.len();
    if src_shape.len() > out_rank {
        return Err(EpError::KernelFailed(format!(
            "{op}: operand shape {src_shape:?} has higher rank than output shape {out_shape:?}. \
             WHY: broadcasting cannot drop leading operand axes. HOW: provide an output shape with \
             rank at least {}.",
            src_shape.len()
        )));
    }
    let src_strides = compute_contiguous_strides(src_shape)?;
    let mut eff = vec![0i64; out_rank];
    for (axis, e) in eff.iter_mut().enumerate() {
        let src_axis = axis as isize - (out_rank as isize - src_shape.len() as isize);
        if src_axis < 0 {
            continue;
        }
        let src_axis = src_axis as usize;
        let src_dim = src_shape[src_axis];
        if src_dim == out_shape[axis] {
            *e = src_strides[src_axis];
        } else if src_dim == 1 {
            *e = 0;
        } else {
            return Err(EpError::KernelFailed(format!(
                "{op}: operand shape {src_shape:?} is not broadcast-compatible with output \
                 shape {out_shape:?}. WHY: axis {axis} has extent {src_dim}, expected 1 or {}. \
                 HOW: reshape the operand to broadcast against the output.",
                out_shape[axis]
            )));
        }
    }
    Ok(eff)
}

/// Decompose a flat row index into multi-dimensional coordinates over `shape`.
pub(super) fn decompose_index(mut flat: usize, shape: &[usize], idx: &mut [usize]) {
    debug_assert_eq!(shape.len(), idx.len());
    for axis in (0..shape.len()).rev() {
        let dim = shape[axis];
        idx[axis] = flat % dim;
        flat /= dim;
    }
}

/// Collapse the longest contiguous/broadcast-constant trailing axes of a
/// 3-operand broadcast into a single inner run of length `inner_len` with
/// per-element steps `(c_step, x_step, y_step) in {0, 1}^3`.
fn collapse_where_broadcast(
    out_shape: &[usize],
    cond_eff: &[i64],
    x_eff: &[i64],
    y_eff: &[i64],
) -> (usize, usize, usize, usize, usize) {
    let out_rank = out_shape.len();
    if out_rank == 0 {
        return (0, 1, 0, 0, 0);
    }
    let mut split = out_rank - 1;
    let mut inner_len = out_shape[split];
    let mut c_step = cond_eff[split] as usize;
    let mut x_step = x_eff[split] as usize;
    let mut y_step = y_eff[split] as usize;
    debug_assert!(c_step <= 1 && x_step <= 1 && y_step <= 1);

    while split > 0 {
        let a = split - 1;
        let (ce, xe, ye) = (cond_eff[a], x_eff[a], y_eff[a]);
        if inner_len == 1 {
            if (ce == 0 || ce == 1) && (xe == 0 || xe == 1) && (ye == 0 || ye == 1) {
                c_step = ce as usize;
                x_step = xe as usize;
                y_step = ye as usize;
                inner_len = out_shape[a];
                split = a;
                continue;
            }
            break;
        }
        let target = inner_len as i64;
        let matches =
            |step: usize, eff: i64| (step == 0 && eff == 0) || (step == 1 && eff == target);
        if matches(c_step, ce) && matches(x_step, xe) && matches(y_step, ye) {
            inner_len *= out_shape[a];
            split = a;
        } else {
            break;
        }
    }
    (split, inner_len, c_step, x_step, y_step)
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_where_neon {
    use std::arch::aarch64::*;

    /// Select `len` 1-byte elements where `cond[i] != 0` picks `x`, else `y`.
    ///
    /// # Safety
    /// NEON must be available; pointers must be valid for the requested extents
    /// and `dst` must not overlap `cond`, `x`, or `y`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn select_u8<const X_CONTIG: bool, const Y_CONTIG: bool>(
        cond: *const u8,
        x: *const u8,
        y: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let mut i = 0usize;
        // SAFETY: `vld1q_u8`/`vst1q_u8` have 1-byte alignment and all accesses stay within bounds.
        unsafe {
            let x_splat = if X_CONTIG {
                vdupq_n_u8(0)
            } else {
                vdupq_n_u8(*x)
            };
            let y_splat = if Y_CONTIG {
                vdupq_n_u8(0)
            } else {
                vdupq_n_u8(*y)
            };
            while i + 16 <= len {
                let c = vld1q_u8(cond.add(i));
                let mask = vmvnq_u8(vceqzq_u8(c));
                let xv = if X_CONTIG {
                    vld1q_u8(x.add(i))
                } else {
                    x_splat
                };
                let yv = if Y_CONTIG {
                    vld1q_u8(y.add(i))
                } else {
                    y_splat
                };
                vst1q_u8(dst.add(i), vbslq_u8(mask, xv, yv));
                i += 16;
            }
            while i < len {
                let xv = if X_CONTIG { *x.add(i) } else { *x };
                let yv = if Y_CONTIG { *y.add(i) } else { *y };
                *dst.add(i) = if *cond.add(i) != 0 { xv } else { yv };
                i += 1;
            }
        }
    }

    /// Select `len` 2-byte elements where `cond[i] != 0` picks `x`, else `y`.
    ///
    /// # Safety
    /// NEON must be available; pointers must be valid for the requested extents
    /// and `dst` must not overlap `cond`, `x`, or `y`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn select_u16<const X_CONTIG: bool, const Y_CONTIG: bool>(
        cond: *const u8,
        x: *const u8,
        y: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let mut i = 0usize;
        // SAFETY: byte loads/stores (`vld1q_u8`/`vst1q_u8`) avoid alignment UB;
        // all offsets stay within `0..len*2`.
        unsafe {
            let x_scalar = if X_CONTIG {
                0u16
            } else {
                std::ptr::read_unaligned(x.cast::<u16>())
            };
            let y_scalar = if Y_CONTIG {
                0u16
            } else {
                std::ptr::read_unaligned(y.cast::<u16>())
            };
            let x_splat = vdupq_n_u16(x_scalar);
            let y_splat = vdupq_n_u16(y_scalar);
            while i + 8 <= len {
                let c8 = vld1_u8(cond.add(i));
                let mask = vmvnq_u16(vceqzq_u16(vmovl_u8(c8)));
                let xv = if X_CONTIG {
                    vreinterpretq_u16_u8(vld1q_u8(x.add(i * 2)))
                } else {
                    x_splat
                };
                let yv = if Y_CONTIG {
                    vreinterpretq_u16_u8(vld1q_u8(y.add(i * 2)))
                } else {
                    y_splat
                };
                vst1q_u8(
                    dst.add(i * 2),
                    vreinterpretq_u8_u16(vbslq_u16(mask, xv, yv)),
                );
                i += 8;
            }
            while i < len {
                let v = if *cond.add(i) != 0 {
                    if X_CONTIG {
                        std::ptr::read_unaligned(x.add(i * 2).cast::<u16>())
                    } else {
                        x_scalar
                    }
                } else if Y_CONTIG {
                    std::ptr::read_unaligned(y.add(i * 2).cast::<u16>())
                } else {
                    y_scalar
                };
                std::ptr::write_unaligned(dst.add(i * 2).cast::<u16>(), v);
                i += 1;
            }
        }
    }

    /// Select `len` 4-byte elements where `cond[i] != 0` picks `x`, else `y`.
    ///
    /// # Safety
    /// NEON must be available; pointers must be valid for the requested extents
    /// and `dst` must not overlap `cond`, `x`, or `y`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn select_u32<const X_CONTIG: bool, const Y_CONTIG: bool>(
        cond: *const u8,
        x: *const u8,
        y: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let mut i = 0usize;
        // SAFETY: byte loads/stores (`vld1q_u8`/`vst1q_u8`) avoid alignment UB;
        // all offsets stay within `0..len*4`.
        unsafe {
            let x_scalar = if X_CONTIG {
                0u32
            } else {
                std::ptr::read_unaligned(x.cast::<u32>())
            };
            let y_scalar = if Y_CONTIG {
                0u32
            } else {
                std::ptr::read_unaligned(y.cast::<u32>())
            };
            let x_splat = vdupq_n_u32(x_scalar);
            let y_splat = vdupq_n_u32(y_scalar);
            while i + 4 <= len {
                let c4 = std::ptr::read_unaligned(cond.add(i).cast::<u32>());
                let c8 = vreinterpret_u8_u32(vdup_n_u32(c4));
                let c16 = vmovl_u8(c8);
                let c32 = vmovl_u16(vget_low_u16(c16));
                let mask = vmvnq_u32(vceqzq_u32(c32));
                let xv = if X_CONTIG {
                    vreinterpretq_u32_u8(vld1q_u8(x.add(i * 4)))
                } else {
                    x_splat
                };
                let yv = if Y_CONTIG {
                    vreinterpretq_u32_u8(vld1q_u8(y.add(i * 4)))
                } else {
                    y_splat
                };
                vst1q_u8(
                    dst.add(i * 4),
                    vreinterpretq_u8_u32(vbslq_u32(mask, xv, yv)),
                );
                i += 4;
            }
            while i < len {
                let v = if *cond.add(i) != 0 {
                    if X_CONTIG {
                        std::ptr::read_unaligned(x.add(i * 4).cast::<u32>())
                    } else {
                        x_scalar
                    }
                } else if Y_CONTIG {
                    std::ptr::read_unaligned(y.add(i * 4).cast::<u32>())
                } else {
                    y_scalar
                };
                std::ptr::write_unaligned(dst.add(i * 4).cast::<u32>(), v);
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_where_avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn select_u8<const X_CONTIG: bool, const Y_CONTIG: bool>(
        cond: *const u8,
        x: *const u8,
        y: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let zero = _mm256_setzero_si256();
        let mut i = 0usize;
        // SAFETY: unaligned loads/stores stay within bounds.
        unsafe {
            let x_splat = if X_CONTIG {
                zero
            } else {
                _mm256_set1_epi8(*x as i8)
            };
            let y_splat = if Y_CONTIG {
                zero
            } else {
                _mm256_set1_epi8(*y as i8)
            };
            while i + 32 <= len {
                let c = _mm256_loadu_si256(cond.add(i).cast());
                let is_zero = _mm256_cmpeq_epi8(c, zero);
                let xv = if X_CONTIG {
                    _mm256_loadu_si256(x.add(i).cast())
                } else {
                    x_splat
                };
                let yv = if Y_CONTIG {
                    _mm256_loadu_si256(y.add(i).cast())
                } else {
                    y_splat
                };
                _mm256_storeu_si256(dst.add(i).cast(), _mm256_blendv_epi8(xv, yv, is_zero));
                i += 32;
            }
            while i < len {
                let xv = if X_CONTIG { *x.add(i) } else { *x };
                let yv = if Y_CONTIG { *y.add(i) } else { *y };
                *dst.add(i) = if *cond.add(i) != 0 { xv } else { yv };
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn select_u16<const X_CONTIG: bool, const Y_CONTIG: bool>(
        cond: *const u8,
        x: *const u8,
        y: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let zero = _mm256_setzero_si256();
        let mut i = 0usize;
        // SAFETY: unaligned loads/stores stay within bounds.
        unsafe {
            let x_scalar = if X_CONTIG {
                0u16
            } else {
                std::ptr::read_unaligned(x.cast::<u16>())
            };
            let y_scalar = if Y_CONTIG {
                0u16
            } else {
                std::ptr::read_unaligned(y.cast::<u16>())
            };
            let x_splat = _mm256_set1_epi16(x_scalar as i16);
            let y_splat = _mm256_set1_epi16(y_scalar as i16);
            while i + 16 <= len {
                let c16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(cond.add(i).cast()));
                let is_zero = _mm256_cmpeq_epi16(c16, zero);
                let xv = if X_CONTIG {
                    _mm256_loadu_si256(x.add(i * 2).cast())
                } else {
                    x_splat
                };
                let yv = if Y_CONTIG {
                    _mm256_loadu_si256(y.add(i * 2).cast())
                } else {
                    y_splat
                };
                _mm256_storeu_si256(dst.add(i * 2).cast(), _mm256_blendv_epi8(xv, yv, is_zero));
                i += 16;
            }
            while i < len {
                let v = if *cond.add(i) != 0 {
                    if X_CONTIG {
                        std::ptr::read_unaligned(x.add(i * 2).cast::<u16>())
                    } else {
                        x_scalar
                    }
                } else if Y_CONTIG {
                    std::ptr::read_unaligned(y.add(i * 2).cast::<u16>())
                } else {
                    y_scalar
                };
                std::ptr::write_unaligned(dst.add(i * 2).cast::<u16>(), v);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn select_u32<const X_CONTIG: bool, const Y_CONTIG: bool>(
        cond: *const u8,
        x: *const u8,
        y: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let zero = _mm256_setzero_si256();
        let mut i = 0usize;
        // SAFETY: unaligned loads/stores stay within bounds.
        unsafe {
            let x_scalar = if X_CONTIG {
                0u32
            } else {
                std::ptr::read_unaligned(x.cast::<u32>())
            };
            let y_scalar = if Y_CONTIG {
                0u32
            } else {
                std::ptr::read_unaligned(y.cast::<u32>())
            };
            let x_splat = _mm256_set1_epi32(x_scalar as i32);
            let y_splat = _mm256_set1_epi32(y_scalar as i32);
            while i + 8 <= len {
                let c32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(cond.add(i).cast()));
                let is_zero = _mm256_cmpeq_epi32(c32, zero);
                let xv = if X_CONTIG {
                    _mm256_loadu_si256(x.add(i * 4).cast())
                } else {
                    x_splat
                };
                let yv = if Y_CONTIG {
                    _mm256_loadu_si256(y.add(i * 4).cast())
                } else {
                    y_splat
                };
                _mm256_storeu_si256(dst.add(i * 4).cast(), _mm256_blendv_epi8(xv, yv, is_zero));
                i += 8;
            }
            while i < len {
                let v = if *cond.add(i) != 0 {
                    if X_CONTIG {
                        std::ptr::read_unaligned(x.add(i * 4).cast::<u32>())
                    } else {
                        x_scalar
                    }
                } else if Y_CONTIG {
                    std::ptr::read_unaligned(y.add(i * 4).cast::<u32>())
                } else {
                    y_scalar
                };
                std::ptr::write_unaligned(dst.add(i * 4).cast::<u32>(), v);
                i += 1;
            }
        }
    }
}

#[inline]
unsafe fn fill_broadcast_elem(src: *const u8, dst: *mut u8, len: usize, esize: usize) {
    // SAFETY: caller guarantees `src` has `esize` readable bytes and `dst` has
    // `len * esize` writable bytes disjoint from `src`.
    unsafe {
        match esize {
            1 => std::ptr::write_bytes(dst, *src, len),
            2 => {
                let val = std::ptr::read_unaligned(src.cast::<u16>());
                for i in 0..len {
                    std::ptr::write_unaligned(dst.add(i * 2).cast::<u16>(), val);
                }
            }
            4 => {
                let val = std::ptr::read_unaligned(src.cast::<u32>());
                for i in 0..len {
                    std::ptr::write_unaligned(dst.add(i * 4).cast::<u32>(), val);
                }
            }
            8 => {
                let val = std::ptr::read_unaligned(src.cast::<u64>());
                for i in 0..len {
                    std::ptr::write_unaligned(dst.add(i * 8).cast::<u64>(), val);
                }
            }
            _ => {
                for i in 0..len {
                    std::ptr::copy_nonoverlapping(src, dst.add(i * esize), esize);
                }
            }
        }
    }
}

/// Select `len` elements into `dst_uninit`, given steps in `{0, 1}`.
///
/// # Safety
/// `c_ptr`, `x_ptr`, and `y_ptr` must be valid for the spans implied by
/// `(c_step, x_step, y_step, len, esize)` and disjoint from `dst_uninit`.
#[inline]
unsafe fn select_run_uninit(
    c_ptr: *const u8,
    x_ptr: *const u8,
    y_ptr: *const u8,
    dst_uninit: &mut [MaybeUninit<u8>],
    len: usize,
    esize: usize,
    c_step: usize,
    x_step: usize,
    y_step: usize,
) {
    debug_assert_eq!(dst_uninit.len(), len * esize);
    let dst_ptr = dst_uninit.as_mut_ptr().cast::<u8>();
    // SAFETY: caller proved pointer validity and disjointness.
    unsafe {
        if c_step == 0 {
            let (src_ptr, step) = if *c_ptr != 0 {
                (x_ptr, x_step)
            } else {
                (y_ptr, y_step)
            };
            if step == 1 {
                std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, len * esize);
            } else {
                fill_broadcast_elem(src_ptr, dst_ptr, len, esize);
            }
            return;
        }

        macro_rules! dispatch_width {
            ($avx_fn:ident, $neon_fn:ident, $ty:ty, $w:literal) => {{
                #[cfg(all(target_arch = "x86_64", not(miri)))]
                if len >= (32 / $w) && std::arch::is_x86_feature_detected!("avx2") {
                    match (x_step != 0, y_step != 0) {
                        (true, true) => simd_where_avx2::$avx_fn::<true, true>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                        (true, false) => simd_where_avx2::$avx_fn::<true, false>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                        (false, true) => simd_where_avx2::$avx_fn::<false, true>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                        (false, false) => simd_where_avx2::$avx_fn::<false, false>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                    }
                    return;
                }
                #[cfg(all(target_arch = "aarch64", not(miri)))]
                if len >= (16 / $w) && std::arch::is_aarch64_feature_detected!("neon") {
                    match (x_step != 0, y_step != 0) {
                        (true, true) => simd_where_neon::$neon_fn::<true, true>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                        (true, false) => simd_where_neon::$neon_fn::<true, false>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                        (false, true) => simd_where_neon::$neon_fn::<false, true>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                        (false, false) => simd_where_neon::$neon_fn::<false, false>(
                            c_ptr, x_ptr, y_ptr, dst_ptr, len,
                        ),
                    }
                    return;
                }
                let x_byte_step = x_step * $w;
                let y_byte_step = y_step * $w;
                let mut x_off = 0usize;
                let mut y_off = 0usize;
                for i in 0..len {
                    let v = if *c_ptr.add(i) != 0 {
                        std::ptr::read_unaligned(x_ptr.add(x_off).cast::<$ty>())
                    } else {
                        std::ptr::read_unaligned(y_ptr.add(y_off).cast::<$ty>())
                    };
                    std::ptr::write_unaligned(dst_ptr.add(i * $w).cast::<$ty>(), v);
                    x_off += x_byte_step;
                    y_off += y_byte_step;
                }
            }};
        }

        match esize {
            1 => dispatch_width!(select_u8, select_u8, u8, 1),
            2 => dispatch_width!(select_u16, select_u16, u16, 2),
            4 => dispatch_width!(select_u32, select_u32, u32, 4),
            8 => {
                let x_byte_step = x_step * 8;
                let y_byte_step = y_step * 8;
                let mut x_off = 0usize;
                let mut y_off = 0usize;
                for i in 0..len {
                    let v = if *c_ptr.add(i) != 0 {
                        std::ptr::read_unaligned(x_ptr.add(x_off).cast::<u64>())
                    } else {
                        std::ptr::read_unaligned(y_ptr.add(y_off).cast::<u64>())
                    };
                    std::ptr::write_unaligned(dst_ptr.add(i * 8).cast::<u64>(), v);
                    x_off += x_byte_step;
                    y_off += y_byte_step;
                }
            }
            _ => {
                let x_byte_step = x_step * esize;
                let y_byte_step = y_step * esize;
                let mut x_off = 0usize;
                let mut y_off = 0usize;
                for i in 0..len {
                    let src = if *c_ptr.add(i) != 0 {
                        x_ptr.add(x_off)
                    } else {
                        y_ptr.add(y_off)
                    };
                    std::ptr::copy_nonoverlapping(src, dst_ptr.add(i * esize), esize);
                    x_off += x_byte_step;
                    y_off += y_byte_step;
                }
            }
        }
    }
}

impl Kernel for WhereKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Where", inputs, outputs, 3, 3, 1)?;
        let (cond, x, y) = (&inputs[0], &inputs[1], &inputs[2]);
        for (slot, view) in [cond, x, y].into_iter().enumerate() {
            if !view.device.is_host_accessible() {
                return Err(EpError::KernelFailed(format!(
                    "Where: input {slot} is on non-host-accessible device {:?}; transfer to host before running CPU Where",
                    view.device
                )));
            }
            view.validate()?;
        }
        if !outputs[0].device.is_host_accessible() {
            return Err(EpError::KernelFailed(format!(
                "Where: output 0 is on non-host-accessible device {:?}; transfer to host before running CPU Where",
                outputs[0].device
            )));
        }
        outputs[0].validate()?;
        if cond.dtype != DataType::Bool {
            return Err(EpError::KernelFailed(format!(
                "Where: condition must be Bool, got {:?}. WHY: `Where` selects on a boolean \
                 mask. HOW: pass a Bool condition tensor.",
                cond.dtype
            )));
        }
        let dtype = outputs[0].dtype;
        if x.dtype != dtype || y.dtype != dtype {
            return Err(EpError::KernelFailed(format!(
                "Where: branch dtypes {:?}/{:?} must match output dtype {:?}. WHY: both branches \
                 feed one typed output. HOW: cast x and y to the output dtype.",
                x.dtype, y.dtype, dtype
            )));
        }
        let esize = elem_size(dtype)?;

        let out_shape = outputs[0].shape.to_vec();
        let cond_eff = effective_strides("Where", cond.shape, &out_shape)?;
        let x_eff = effective_strides("Where", x.shape, &out_shape)?;
        let y_eff = effective_strides("Where", y.shape, &out_shape)?;

        // Zero-aware empty exit before byte-stride multiplication.
        if out_shape.contains(&0) {
            return Ok(());
        }

        let n = onnx_runtime_ir::checked_numel(&out_shape).ok_or_else(|| {
            EpError::KernelFailed("Where: output element count overflowed".into())
        })?;
        let out_bytes = n
            .checked_mul(esize)
            .ok_or_else(|| EpError::KernelFailed("Where: output byte count overflowed".into()))?;

        let dst_is_contiguous = outputs[0].is_contiguous();
        let dst_range = if dst_is_contiguous {
            let start = outputs[0].data_ptr_mut::<u8>() as usize;
            let end = start.checked_add(out_bytes).ok_or_else(|| {
                EpError::KernelFailed(
                    "Where: contiguous output address range wraps; bind valid Host storage".into(),
                )
            })?;
            Some((start, end))
        } else {
            None
        };

        // Borrow each contiguous input directly when proved disjoint from a
        // contiguous destination, or always when writing into a fresh staging buffer.
        let borrow_or_copy = |view: &TensorView<'_>, elem_bytes: usize| -> Result<Cow<'_, [u8]>> {
            let elems = onnx_runtime_ir::checked_numel(view.shape).ok_or_else(|| {
                EpError::KernelFailed("Where: input element count overflowed".into())
            })?;
            let bytes = elems.checked_mul(elem_bytes).ok_or_else(|| {
                EpError::KernelFailed("Where: input byte count overflowed".into())
            })?;
            if view.is_contiguous() {
                let src_start = view.data_ptr::<u8>() as usize;
                let src_end = src_start.checked_add(bytes).ok_or_else(|| {
                    EpError::KernelFailed(
                        "Where: contiguous input address range wraps; bind valid Host storage"
                            .into(),
                    )
                })?;
                let disjoint = dst_range.is_none_or(|(dst_start, dst_end)| {
                    src_end <= dst_start || dst_end <= src_start
                });
                if disjoint {
                    // SAFETY: validated host-accessible contiguous memory covering
                    // `bytes` and proved disjoint from destination writes.
                    return Ok(Cow::Borrowed(unsafe {
                        std::slice::from_raw_parts(view.data_ptr::<u8>(), bytes)
                    }));
                }
            }
            Ok(Cow::Owned(to_dense_bytes(view)?))
        };

        let cond_bytes = borrow_or_copy(cond, 1)?;
        let x_bytes = borrow_or_copy(x, esize)?;
        let y_bytes = borrow_or_copy(y, esize)?;

        let (split, inner_len, c_step, x_step, y_step) =
            collapse_where_broadcast(&out_shape, &cond_eff, &x_eff, &y_eff);
        let outer_shape = &out_shape[..split];
        let outer_count = n / inner_len;
        let row_bytes = inner_len * esize;

        let fill_uninit = |dst_uninit: &mut [MaybeUninit<u8>]| {
            let c_slice = cond_bytes.as_ref();
            let x_slice = x_bytes.as_ref();
            let y_slice = y_bytes.as_ref();

            if outer_count == 1 {
                #[cfg(not(miri))]
                if n >= MIN_PARALLEL_WHERE_ELEMENTS {
                    let min_elems = (WHERE_TILE_BYTES / esize).clamp(1, n);
                    if n / min_elems >= 2 {
                        crate::task_runtime::chunk_runs_mut(
                            dst_uninit,
                            esize,
                            min_elems,
                            |start_elem, out_slice| {
                                let count = out_slice.len() / esize;
                                // SAFETY: disjoint slice chunk; pointers stay within input slices.
                                unsafe {
                                    select_run_uninit(
                                        c_slice.as_ptr().add(start_elem * c_step),
                                        x_slice.as_ptr().add(start_elem * x_step * esize),
                                        y_slice.as_ptr().add(start_elem * y_step * esize),
                                        out_slice,
                                        count,
                                        esize,
                                        c_step,
                                        x_step,
                                        y_step,
                                    );
                                }
                            },
                        );
                        return;
                    }
                }
                // SAFETY: validated disjoint spans over all `n` elements.
                unsafe {
                    select_run_uninit(
                        c_slice.as_ptr(),
                        x_slice.as_ptr(),
                        y_slice.as_ptr(),
                        dst_uninit,
                        n,
                        esize,
                        c_step,
                        x_step,
                        y_step,
                    );
                }
                return;
            }

            let run_rows = |start_row: usize, out_slice: &mut [MaybeUninit<u8>]| {
                let rows = out_slice.len() / row_bytes;
                let mut idx = vec![0usize; split];
                decompose_index(start_row, outer_shape, &mut idx);
                for row_out in out_slice.chunks_exact_mut(row_bytes).take(rows) {
                    let (mut c_base, mut x_base, mut y_base) = (0usize, 0usize, 0usize);
                    for d in 0..split {
                        let i = idx[d];
                        c_base += cond_eff[d] as usize * i;
                        x_base += x_eff[d] as usize * i;
                        y_base += y_eff[d] as usize * i;
                    }
                    // SAFETY: checked broadcast offsets keep every read within
                    // `c_slice`/`x_slice`/`y_slice`, disjoint from `row_out`.
                    unsafe {
                        select_run_uninit(
                            c_slice.as_ptr().add(c_base),
                            x_slice.as_ptr().add(x_base * esize),
                            y_slice.as_ptr().add(y_base * esize),
                            row_out,
                            inner_len,
                            esize,
                            c_step,
                            x_step,
                            y_step,
                        );
                    }
                    next_index(outer_shape, &mut idx);
                }
            };

            #[cfg(not(miri))]
            if n >= MIN_PARALLEL_WHERE_ELEMENTS {
                let min_rows = (WHERE_TILE_BYTES / row_bytes.max(1)).clamp(1, outer_count);
                if outer_count / min_rows >= 2 {
                    crate::task_runtime::chunk_runs_mut(dst_uninit, row_bytes, min_rows, run_rows);
                    return;
                }
            }
            run_rows(0, dst_uninit);
        };

        if dst_is_contiguous {
            // SAFETY: validated contiguous Host output covering `out_bytes`
            // disjoint from all borrowed inputs; `&mut [MaybeUninit<u8>]` stays
            // sound on uninitialized `HostAllocator` outputs.
            let dst_uninit = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                    out_bytes,
                )
            };
            fill_uninit(dst_uninit);
            Ok(())
        } else {
            let mut out = vec![0u8; out_bytes];
            let len = out.len();
            // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8`.
            let dst_uninit = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
            };
            fill_uninit(dst_uninit);
            drop((cond_bytes, x_bytes, y_bytes));
            write_dense_bytes(&mut outputs[0], &out)
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    fn run(cond: &Owned, x: &Owned, y: &Owned, out: &mut Owned) {
        WhereKernel
            .execute(&[cond.view(), x.view(), y.view()], &mut [out.view_mut()])
            .unwrap();
    }

    #[test]
    fn where_same_shape() {
        let c = Owned::bool_(&[4], &[true, false, true, false]);
        let x = Owned::f32(&[4], &[1., 2., 3., 4.]);
        let y = Owned::f32(&[4], &[10., 20., 30., 40.]);
        let mut out = Owned::zeros_f32(&[4]);
        run(&c, &x, &y, &mut out);
        assert_eq!(out.to_f32(), vec![1., 20., 3., 40.]);
    }

    #[test]
    fn where_broadcasts_condition() {
        // cond [2,1], x [2,2], y scalar -> [2,2]
        let c = Owned::bool_(&[2, 1], &[true, false]);
        let x = Owned::f32(&[2, 2], &[1., 2., 3., 4.]);
        let y = Owned::f32(&[], &[0.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(&c, &x, &y, &mut out);
        // row0 cond true -> x, row1 cond false -> y(0)
        assert_eq!(out.to_f32(), vec![1., 2., 0., 0.]);
    }

    #[test]
    fn where_int64_dtype_agnostic() {
        let c = Owned::bool_(&[3], &[false, true, false]);
        let x = Owned::i64(&[3], &[1, 2, 3]);
        let y = Owned::i64(&[3], &[7, 8, 9]);
        let mut out = Owned::zeros(DataType::Int64, &[3]);
        run(&c, &x, &y, &mut out);
        assert_eq!(out.to_i64(), vec![7, 2, 9]);
    }

    #[test]
    fn where_broadcasts_branches() {
        // cond [2,2], x [1,2], y [2,1] -> [2,2]
        let c = Owned::bool_(&[2, 2], &[true, false, false, true]);
        let x = Owned::f32(&[1, 2], &[1., 2.]);
        let y = Owned::f32(&[2, 1], &[10., 20.]);
        let mut out = Owned::zeros_f32(&[2, 2]);
        run(&c, &x, &y, &mut out);
        // (0,0) cond T -> x[0,0]=1; (0,1) F -> y[0,0]=10;
        // (1,0) F -> y[1,0]=20; (1,1) T -> x[0,1]=2
        assert_eq!(out.to_f32(), vec![1., 10., 20., 2.]);
    }
    #[test]
    fn where_bf16_preserves_selected_bits() {
        let c = Owned::bool_(&[3], &[true, false, true]);
        let x = Owned::bf16(&[3], &[1., -2., 3.]);
        let y = Owned::bf16(&[3], &[4., 5., -6.]);
        let mut out = Owned::zeros(onnx_runtime_ir::DataType::BFloat16, &[3]);
        run(&c, &x, &y, &mut out);
        assert_eq!(
            out.to_u16_bits(),
            vec![x.to_u16_bits()[0], y.to_u16_bits()[1], x.to_u16_bits()[2]]
        );
    }

    #[test]
    fn where_causal_mask_broadcast_and_empty_large_leading_shape() {
        // LLM causal-mask pattern: cond [1, 1, 2, 2], x [2, 1, 2, 2], y [1] (-inf)
        let cond = Owned::bool_(&[1, 1, 2, 2], &[true, false, true, true]);
        let x = Owned::f32(&[2, 1, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
        let y = Owned::f32(&[1], &[-999.0]);
        let mut out = Owned::zeros_f32(&[2, 1, 2, 2]);
        run(&cond, &x, &y, &mut out);
        assert_eq!(out.to_f32(), vec![1., -999.0, 3., 4., 5., -999.0, 7., 8.]);

        // Valid empty tensor with large non-zero leading dims must succeed.
        let large = 1usize << (usize::BITS / 2);
        let empty_shape = [large, large, 0];
        let c_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<u8>().cast()),
            DataType::Bool,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let x_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let y_empty = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<f32>().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let out_empty = TensorMut::new(
            onnx_runtime_ep_api::DevicePtrMut(std::ptr::dangling_mut::<f32>().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        WhereKernel
            .execute(&[c_empty, x_empty, y_empty], &mut [out_empty])
            .unwrap();

        // Higher-rank operand than output (`[0, 2] -> [2]`) must fail closed.
        let c_hi = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(std::ptr::dangling::<u8>().cast()),
            DataType::Bool,
            &[0, 2],
            &[2, 1],
            onnx_runtime_ir::DeviceId::cpu(),
        );
        let x2 = Owned::f32(&[2], &[1., 2.]);
        let y2 = Owned::f32(&[2], &[3., 4.]);
        let mut o2 = Owned::zeros_f32(&[2]);
        assert!(
            WhereKernel
                .execute(&[c_hi, x2.view(), y2.view()], &mut [o2.view_mut()])
                .is_err()
        );
    }

    #[test]
    fn where_simd_uninit_aliased_and_collapsed_broadcasts_match_reference() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        // 1. Collapsed causal-mask `[2, 3, 5, 7]` with non-canonical Bool bytes (0, 1, 7, 255)
        //    across 1/2/4/8-byte dtypes, including uninitialized output buffers.
        let (b, h, s, t) = (2usize, 3, 5, 7);
        let cond_raw: Vec<u8> = (0..s * t)
            .map(|i| match i % 4 {
                0 => 0,
                1 => 1,
                2 => 7,
                _ => 255,
            })
            .collect();
        let cond_shape = [1, 1, s, t];
        let cond_strides = [s as i64 * t as i64, s as i64 * t as i64, t as i64, 1];
        let c_view = TensorView::new(
            DevicePtr(cond_raw.as_ptr().cast()),
            DataType::Bool,
            &cond_shape,
            &cond_strides,
            DeviceId::cpu(),
        );
        let out_shape = [b, h, s, t];
        let out_strides = [(h * s * t) as i64, (s * t) as i64, t as i64, 1];
        let n = b * h * s * t;

        // 4-byte f32 with scalar y = -inf onto uninitialized output.
        let x_f32: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 5.0).collect();
        let y_f32 = [f32::NEG_INFINITY];
        let mut uninit_f32 = vec![MaybeUninit::<f32>::uninit(); n];
        let x_view = TensorView::new(
            DevicePtr(x_f32.as_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        let y_view = TensorView::new(
            DevicePtr(y_f32.as_ptr().cast()),
            DataType::Float32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let mut out_view = TensorMut::new(
            DevicePtrMut(uninit_f32.as_mut_ptr().cast()),
            DataType::Float32,
            &out_shape,
            &out_strides,
            DeviceId::cpu(),
        );
        WhereKernel
            .execute(
                &[c_view, x_view, y_view],
                std::slice::from_mut(&mut out_view),
            )
            .unwrap();
        for i in 0..n {
            let got = unsafe { uninit_f32[i].assume_init() };
            let want = if cond_raw[i % (s * t)] != 0 {
                x_f32[i]
            } else {
                f32::NEG_INFINITY
            };
            assert_eq!(got.to_bits(), want.to_bits(), "f32 mismatch at {i}");
        }

        // 1-byte u8 and 2-byte bf16 flat SIMD widths (> 32 elements) + exact in-place alias.
        let m = 43usize;
        let m_shape = [m];
        let m_strides = [1i64];
        let c_flat: Vec<u8> = (0..m)
            .map(|i| if i % 3 == 0 { 0 } else { (i as u8) | 1 })
            .collect();
        let x_u8: Vec<u8> = (0..m).map(|i| i as u8).collect();
        let y_u8: Vec<u8> = (0..m).map(|i| 255 - i as u8).collect();
        let mut alias_u8 = x_u8.clone();
        let cv = TensorView::new(
            DevicePtr(c_flat.as_ptr().cast()),
            DataType::Bool,
            &m_shape,
            &m_strides,
            DeviceId::cpu(),
        );
        let xv = TensorView::new(
            DevicePtr(alias_u8.as_ptr().cast()),
            DataType::Uint8,
            &m_shape,
            &m_strides,
            DeviceId::cpu(),
        );
        let yv = TensorView::new(
            DevicePtr(y_u8.as_ptr().cast()),
            DataType::Uint8,
            &m_shape,
            &m_strides,
            DeviceId::cpu(),
        );
        let mut ov = TensorMut::new(
            DevicePtrMut(alias_u8.as_mut_ptr().cast()),
            DataType::Uint8,
            &m_shape,
            &m_strides,
            DeviceId::cpu(),
        );
        WhereKernel
            .execute(&[cv, xv, yv], std::slice::from_mut(&mut ov))
            .unwrap();
        for i in 0..m {
            let want = if c_flat[i] != 0 { x_u8[i] } else { y_u8[i] };
            assert_eq!(alias_u8[i], want, "aliased u8 mismatch at {i}");
        }

        // 2-byte bf16 with cond broadcast along inner axis (`[4, 1]` -> `[4, 19]`, `c_step == 0`).
        let c_row = Owned::bool_(&[4, 1], &[true, false, true, false]);
        let x_bf16 = Owned::bf16(&[4, 19], &(0..76).map(|i| i as f32).collect::<Vec<_>>());
        let y_bf16 = Owned::bf16(&[1], &[-3.5]);
        let mut out_bf16 = Owned::zeros(DataType::BFloat16, &[4, 19]);
        run(&c_row, &x_bf16, &y_bf16, &mut out_bf16);
        let x_bits = x_bf16.to_u16_bits();
        let y_bit = y_bf16.to_u16_bits()[0];
        let got_bits = out_bf16.to_u16_bits();
        for r in 0..4 {
            for j in 0..19 {
                let want = if r % 2 == 0 {
                    x_bits[r * 19 + j]
                } else {
                    y_bit
                };
                assert_eq!(got_bits[r * 19 + j], want);
            }
        }
    }
}
