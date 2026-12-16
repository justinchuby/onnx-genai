//! Boolean and comparison kernels (`docs/architecture/ORT2.md` §4.4).
//!
//! ONNX `Bool` tensors store one byte per element (`0` = false, non-zero =
//! true). Logical kernels interpret that representation and always emit
//! canonical `1`/`0` bytes.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{
    EpError, HostKernelData, HostKernelInput, HostKernelOutput, Kernel, KernelFactory, Result,
    TensorMut, TensorView,
};
use onnx_runtime_ir::{DataType, Node};

use super::add::require_same_dtype;
use super::where_op::{decompose_index, effective_strides};
use super::{check_arity, to_dense_bytes, write_dense_bytes};
use crate::dispatch_arith;
use crate::dtype::{NumericElem, can_borrow_dense, to_dense};
use crate::strided::next_index;

/// Element threshold above which boolean/comparison kernels fan out across `task_runtime`.
#[cfg(not(miri))]
const MIN_PARALLEL_LOGICAL_ELEMENTS: usize = 64 * 1024;

/// Target output elements (bytes) per parallel task chunk.
#[cfg(not(miri))]
const LOGICAL_TILE_ELEMENTS: usize = 64 * 1024;

/// Collapse the longest contiguous/broadcast-constant trailing axes of a
/// 2-operand broadcast into `(split, inner_len, lhs_step, rhs_step)`.
fn collapse_binary_broadcast(
    out_shape: &[usize],
    lhs_eff: &[i64],
    rhs_eff: &[i64],
) -> (usize, usize, usize, usize) {
    let out_rank = out_shape.len();
    if out_rank == 0 {
        return (0, 1, 0, 0);
    }
    let mut split = out_rank - 1;
    let mut inner_len = out_shape[split];
    let mut lhs_step = lhs_eff[split] as usize;
    let mut rhs_step = rhs_eff[split] as usize;
    debug_assert!(lhs_step <= 1 && rhs_step <= 1);

    while split > 0 {
        let a = split - 1;
        let (le, re) = (lhs_eff[a], rhs_eff[a]);
        if inner_len == 1 {
            if (le == 0 || le == 1) && (re == 0 || re == 1) {
                lhs_step = le as usize;
                rhs_step = re as usize;
                inner_len = out_shape[a];
                split = a;
                continue;
            }
            break;
        }
        let target = inner_len as i64;
        let matches =
            |step: usize, eff: i64| (step == 0 && eff == 0) || (step == 1 && eff == target);
        if matches(lhs_step, le) && matches(rhs_step, re) {
            inner_len *= out_shape[a];
            split = a;
        } else {
            break;
        }
    }
    (split, inner_len, lhs_step, rhs_step)
}

fn validate_host_view(op: &str, label: &str, view: &TensorView) -> Result<()> {
    if !view.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: {label} is on non-host-accessible device {:?}; transfer to host before running CPU {op}",
            view.device
        )));
    }
    view.validate()?;
    Ok(())
}

fn validate_host_out(op: &str, out: &TensorMut) -> Result<()> {
    if !out.device.is_host_accessible() {
        return Err(EpError::KernelFailed(format!(
            "{op}: output 0 is on non-host-accessible device {:?}; transfer to host before running CPU {op}",
            out.device
        )));
    }
    out.validate()?;
    Ok(())
}

fn contiguous_dst_range(
    op: &str,
    out: &mut TensorMut,
    out_bytes: usize,
) -> Result<Option<(usize, usize)>> {
    if !out.is_contiguous() {
        return Ok(None);
    }
    let start = out.data_ptr_mut::<u8>() as usize;
    let end = start.checked_add(out_bytes).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: contiguous output address range wraps; bind valid Host storage"
        ))
    })?;
    Ok(Some((start, end)))
}

fn borrow_or_copy_bool<'a>(
    op: &str,
    view: &'a TensorView<'a>,
    dst_range: Option<(usize, usize)>,
) -> Result<Cow<'a, [u8]>> {
    let len = onnx_runtime_ir::checked_numel(view.shape)
        .ok_or_else(|| EpError::KernelFailed(format!("{op}: input element count overflowed")))?;
    if view.is_contiguous() {
        let src_start = view.data_ptr::<u8>() as usize;
        let src_end = src_start.checked_add(len).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: contiguous input address range wraps; bind valid Host storage"
            ))
        })?;
        let disjoint = dst_range
            .is_none_or(|(dst_start, dst_end)| src_end <= dst_start || dst_end <= src_start);
        if disjoint {
            // SAFETY: validated contiguous Host Bool slice disjoint from destination writes.
            return Ok(Cow::Borrowed(unsafe {
                std::slice::from_raw_parts(view.data_ptr::<u8>(), len)
            }));
        }
    }
    Ok(Cow::Owned(to_dense_bytes(view)?))
}

fn borrow_or_copy_typed<'a, T: NumericElem>(
    op: &str,
    view: &'a TensorView<'a>,
    dst_range: Option<(usize, usize)>,
) -> Result<Cow<'a, [T]>> {
    let len = onnx_runtime_ir::checked_numel(view.shape)
        .ok_or_else(|| EpError::KernelFailed(format!("{op}: input element count overflowed")))?;
    if can_borrow_dense::<T>(view) {
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| EpError::KernelFailed(format!("{op}: input byte count overflowed")))?;
        let src_start = view.data_ptr::<T>() as usize;
        let src_end = src_start.checked_add(bytes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{op}: contiguous input address range wraps; bind valid Host storage"
            ))
        })?;
        let disjoint = dst_range
            .is_none_or(|(dst_start, dst_end)| src_end <= dst_start || dst_end <= src_start);
        if disjoint {
            // SAFETY: validated, aligned, contiguous Host slice disjoint from destination writes.
            return Ok(Cow::Borrowed(unsafe {
                std::slice::from_raw_parts(view.data_ptr::<T>(), len)
            }));
        }
    }
    Ok(Cow::Owned(to_dense::<T>(view)?))
}

#[derive(Clone, Copy)]
enum BoolBinOp {
    And,
    Or,
    Xor,
    Eq,
}

impl BoolBinOp {
    #[inline]
    fn apply(self, lhs: bool, rhs: bool) -> bool {
        match self {
            Self::And => lhs && rhs,
            Self::Or => lhs || rhs,
            Self::Xor => lhs ^ rhs,
            Self::Eq => lhs == rhs,
        }
    }
}

#[derive(Clone, Copy)]
enum CmpOp {
    Eq,
    Gt,
    Ge,
    Lt,
    Le,
}

impl CmpOp {
    #[inline]
    fn apply<T: PartialOrd>(self, lhs: T, rhs: T) -> bool {
        match self {
            Self::Eq => lhs == rhs,
            Self::Gt => lhs > rhs,
            Self::Ge => lhs >= rhs,
            Self::Lt => lhs < rhs,
            Self::Le => lhs <= rhs,
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod simd_logical_neon {
    use super::{BoolBinOp, CmpOp};
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn not_u8(src: *const u8, dst: *mut u8, len: usize) {
        let one = vdupq_n_u8(1);
        let mut i = 0usize;
        // SAFETY: byte loads/stores bounded by `len`.
        unsafe {
            while i + 16 <= len {
                let x = vld1q_u8(src.add(i));
                vst1q_u8(dst.add(i), vandq_u8(vceqzq_u8(x), one));
                i += 16;
            }
            while i < len {
                *dst.add(i) = u8::from(*src.add(i) == 0);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn bool_bin<const L_CONTIG: bool, const R_CONTIG: bool>(
        op: BoolBinOp,
        lhs: *const u8,
        rhs: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let one = vdupq_n_u8(1);
        let mut i = 0usize;
        // SAFETY: byte loads/stores bounded by `len`.
        unsafe {
            let lz_splat = if L_CONTIG {
                vdupq_n_u8(0)
            } else {
                vceqzq_u8(vdupq_n_u8(*lhs))
            };
            let rz_splat = if R_CONTIG {
                vdupq_n_u8(0)
            } else {
                vceqzq_u8(vdupq_n_u8(*rhs))
            };
            while i + 16 <= len {
                let lz = if L_CONTIG {
                    vceqzq_u8(vld1q_u8(lhs.add(i)))
                } else {
                    lz_splat
                };
                let rz = if R_CONTIG {
                    vceqzq_u8(vld1q_u8(rhs.add(i)))
                } else {
                    rz_splat
                };
                let out = match op {
                    BoolBinOp::And => vbicq_u8(one, vorrq_u8(lz, rz)),
                    BoolBinOp::Or => vbicq_u8(one, vandq_u8(lz, rz)),
                    BoolBinOp::Xor => vandq_u8(veorq_u8(lz, rz), one),
                    BoolBinOp::Eq => vandq_u8(vceqq_u8(lz, rz), one),
                };
                vst1q_u8(dst.add(i), out);
                i += 16;
            }
            while i < len {
                let lv = (if L_CONTIG { *lhs.add(i) } else { *lhs }) != 0;
                let rv = (if R_CONTIG { *rhs.add(i) } else { *rhs }) != 0;
                *dst.add(i) = u8::from(op.apply(lv, rv));
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cmp_f32x4(op: CmpOp, a: float32x4_t, b: float32x4_t) -> uint32x4_t {
        // All five NEON comparisons are IEEE-754 ordered (NaN yields 0).
        match op {
            CmpOp::Eq => vceqq_f32(a, b),
            CmpOp::Gt => vcgtq_f32(a, b),
            CmpOp::Ge => vcgeq_f32(a, b),
            CmpOp::Lt => vcltq_f32(a, b),
            CmpOp::Le => vcleq_f32(a, b),
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn cmp_f32<const L_CONTIG: bool, const R_CONTIG: bool>(
        op: CmpOp,
        lhs: *const f32,
        rhs: *const f32,
        dst: *mut u8,
        len: usize,
    ) {
        let one = vdupq_n_u8(1);
        let mut i = 0usize;
        // SAFETY: aligned `&[f32]` slices and byte-aligned `dst` bounded by `len`.
        unsafe {
            let l_splat = if L_CONTIG {
                vdupq_n_f32(0.0)
            } else {
                vdupq_n_f32(*lhs)
            };
            let r_splat = if R_CONTIG {
                vdupq_n_f32(0.0)
            } else {
                vdupq_n_f32(*rhs)
            };
            while i + 16 <= len {
                let m0 = cmp_f32x4(
                    op,
                    if L_CONTIG {
                        vld1q_f32(lhs.add(i))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_f32(rhs.add(i))
                    } else {
                        r_splat
                    },
                );
                let m1 = cmp_f32x4(
                    op,
                    if L_CONTIG {
                        vld1q_f32(lhs.add(i + 4))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_f32(rhs.add(i + 4))
                    } else {
                        r_splat
                    },
                );
                let m2 = cmp_f32x4(
                    op,
                    if L_CONTIG {
                        vld1q_f32(lhs.add(i + 8))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_f32(rhs.add(i + 8))
                    } else {
                        r_splat
                    },
                );
                let m3 = cmp_f32x4(
                    op,
                    if L_CONTIG {
                        vld1q_f32(lhs.add(i + 12))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_f32(rhs.add(i + 12))
                    } else {
                        r_splat
                    },
                );
                let p01 = vuzp1q_u16(vreinterpretq_u16_u32(m0), vreinterpretq_u16_u32(m1));
                let p23 = vuzp1q_u16(vreinterpretq_u16_u32(m2), vreinterpretq_u16_u32(m3));
                let p = vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23));
                vst1q_u8(dst.add(i), vandq_u8(p, one));
                i += 16;
            }
            while i < len {
                let lv = if L_CONTIG { *lhs.add(i) } else { *lhs };
                let rv = if R_CONTIG { *rhs.add(i) } else { *rhs };
                *dst.add(i) = u8::from(op.apply(lv, rv));
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn cmp_i32x4(op: CmpOp, a: int32x4_t, b: int32x4_t) -> uint32x4_t {
        match op {
            CmpOp::Eq => vceqq_s32(a, b),
            CmpOp::Gt => vcgtq_s32(a, b),
            CmpOp::Ge => vcgeq_s32(a, b),
            CmpOp::Lt => vcltq_s32(a, b),
            CmpOp::Le => vcleq_s32(a, b),
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn cmp_i32<const L_CONTIG: bool, const R_CONTIG: bool>(
        op: CmpOp,
        lhs: *const i32,
        rhs: *const i32,
        dst: *mut u8,
        len: usize,
    ) {
        let one = vdupq_n_u8(1);
        let mut i = 0usize;
        // SAFETY: aligned `&[i32]` slices and byte-aligned `dst` bounded by `len`.
        unsafe {
            let l_splat = if L_CONTIG {
                vdupq_n_s32(0)
            } else {
                vdupq_n_s32(*lhs)
            };
            let r_splat = if R_CONTIG {
                vdupq_n_s32(0)
            } else {
                vdupq_n_s32(*rhs)
            };
            while i + 16 <= len {
                let m0 = cmp_i32x4(
                    op,
                    if L_CONTIG {
                        vld1q_s32(lhs.add(i))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_s32(rhs.add(i))
                    } else {
                        r_splat
                    },
                );
                let m1 = cmp_i32x4(
                    op,
                    if L_CONTIG {
                        vld1q_s32(lhs.add(i + 4))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_s32(rhs.add(i + 4))
                    } else {
                        r_splat
                    },
                );
                let m2 = cmp_i32x4(
                    op,
                    if L_CONTIG {
                        vld1q_s32(lhs.add(i + 8))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_s32(rhs.add(i + 8))
                    } else {
                        r_splat
                    },
                );
                let m3 = cmp_i32x4(
                    op,
                    if L_CONTIG {
                        vld1q_s32(lhs.add(i + 12))
                    } else {
                        l_splat
                    },
                    if R_CONTIG {
                        vld1q_s32(rhs.add(i + 12))
                    } else {
                        r_splat
                    },
                );
                let p01 = vuzp1q_u16(vreinterpretq_u16_u32(m0), vreinterpretq_u16_u32(m1));
                let p23 = vuzp1q_u16(vreinterpretq_u16_u32(m2), vreinterpretq_u16_u32(m3));
                let p = vuzp1q_u8(vreinterpretq_u8_u16(p01), vreinterpretq_u8_u16(p23));
                vst1q_u8(dst.add(i), vandq_u8(p, one));
                i += 16;
            }
            while i < len {
                let lv = if L_CONTIG { *lhs.add(i) } else { *lhs };
                let rv = if R_CONTIG { *rhs.add(i) } else { *rhs };
                *dst.add(i) = u8::from(op.apply(lv, rv));
                i += 1;
            }
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod simd_logical_avx2 {
    use super::{BoolBinOp, CmpOp};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn not_u8(src: *const u8, dst: *mut u8, len: usize) {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi8(1);
        let mut i = 0usize;
        // SAFETY: unaligned loads/stores bounded by `len`.
        unsafe {
            while i + 32 <= len {
                let x = _mm256_loadu_si256(src.add(i).cast());
                _mm256_storeu_si256(
                    dst.add(i).cast(),
                    _mm256_and_si256(_mm256_cmpeq_epi8(x, zero), one),
                );
                i += 32;
            }
            while i < len {
                *dst.add(i) = u8::from(*src.add(i) == 0);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn bool_bin<const L_CONTIG: bool, const R_CONTIG: bool>(
        op: BoolBinOp,
        lhs: *const u8,
        rhs: *const u8,
        dst: *mut u8,
        len: usize,
    ) {
        let zero = _mm256_setzero_si256();
        let one = _mm256_set1_epi8(1);
        let mut i = 0usize;
        // SAFETY: unaligned loads/stores bounded by `len`.
        unsafe {
            let lz_splat = if L_CONTIG {
                zero
            } else {
                _mm256_cmpeq_epi8(_mm256_set1_epi8(*lhs as i8), zero)
            };
            let rz_splat = if R_CONTIG {
                zero
            } else {
                _mm256_cmpeq_epi8(_mm256_set1_epi8(*rhs as i8), zero)
            };
            while i + 32 <= len {
                let lz = if L_CONTIG {
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(lhs.add(i).cast()), zero)
                } else {
                    lz_splat
                };
                let rz = if R_CONTIG {
                    _mm256_cmpeq_epi8(_mm256_loadu_si256(rhs.add(i).cast()), zero)
                } else {
                    rz_splat
                };
                let out = match op {
                    BoolBinOp::And => _mm256_andnot_si256(_mm256_or_si256(lz, rz), one),
                    BoolBinOp::Or => _mm256_andnot_si256(_mm256_and_si256(lz, rz), one),
                    BoolBinOp::Xor => _mm256_and_si256(_mm256_xor_si256(lz, rz), one),
                    BoolBinOp::Eq => _mm256_and_si256(_mm256_cmpeq_epi8(lz, rz), one),
                };
                _mm256_storeu_si256(dst.add(i).cast(), out);
                i += 32;
            }
            while i < len {
                let lv = (if L_CONTIG { *lhs.add(i) } else { *lhs }) != 0;
                let rv = (if R_CONTIG { *rhs.add(i) } else { *rhs }) != 0;
                *dst.add(i) = u8::from(op.apply(lv, rv));
                i += 1;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn store_mask8(mask: __m256i, dst: *mut u8) {
        let lo = _mm256_castsi256_si128(mask);
        let hi = _mm256_extracti128_si256::<1>(mask);
        let p16 = _mm_packs_epi32(lo, hi);
        let p8 = _mm_packs_epi16(p16, p16);
        let out = _mm_and_si128(p8, _mm_set1_epi8(1));
        // SAFETY: caller ensures `dst` has 8 writable bytes.
        unsafe { _mm_storel_epi64(dst.cast(), out) };
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn cmp_f32<const L_CONTIG: bool, const R_CONTIG: bool>(
        op: CmpOp,
        lhs: *const f32,
        rhs: *const f32,
        dst: *mut u8,
        len: usize,
    ) {
        let mut i = 0usize;
        // SAFETY: loads/stores bounded by `len`; ordered `_OQ` compares return 0 for NaN.
        unsafe {
            let l_splat = if L_CONTIG {
                _mm256_setzero_ps()
            } else {
                _mm256_set1_ps(*lhs)
            };
            let r_splat = if R_CONTIG {
                _mm256_setzero_ps()
            } else {
                _mm256_set1_ps(*rhs)
            };
            while i + 8 <= len {
                let a = if L_CONTIG {
                    _mm256_loadu_ps(lhs.add(i))
                } else {
                    l_splat
                };
                let b = if R_CONTIG {
                    _mm256_loadu_ps(rhs.add(i))
                } else {
                    r_splat
                };
                let c = match op {
                    CmpOp::Eq => _mm256_cmp_ps::<_CMP_EQ_OQ>(a, b),
                    CmpOp::Gt => _mm256_cmp_ps::<_CMP_GT_OQ>(a, b),
                    CmpOp::Ge => _mm256_cmp_ps::<_CMP_GE_OQ>(a, b),
                    CmpOp::Lt => _mm256_cmp_ps::<_CMP_LT_OQ>(a, b),
                    CmpOp::Le => _mm256_cmp_ps::<_CMP_LE_OQ>(a, b),
                };
                store_mask8(_mm256_castps_si256(c), dst.add(i));
                i += 8;
            }
            while i < len {
                let lv = if L_CONTIG { *lhs.add(i) } else { *lhs };
                let rv = if R_CONTIG { *rhs.add(i) } else { *rhs };
                *dst.add(i) = u8::from(op.apply(lv, rv));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn cmp_i32<const L_CONTIG: bool, const R_CONTIG: bool>(
        op: CmpOp,
        lhs: *const i32,
        rhs: *const i32,
        dst: *mut u8,
        len: usize,
    ) {
        let all_ones = _mm256_set1_epi32(-1);
        let mut i = 0usize;
        // SAFETY: loads/stores bounded by `len`.
        unsafe {
            let l_splat = if L_CONTIG {
                _mm256_setzero_si256()
            } else {
                _mm256_set1_epi32(*lhs)
            };
            let r_splat = if R_CONTIG {
                _mm256_setzero_si256()
            } else {
                _mm256_set1_epi32(*rhs)
            };
            while i + 8 <= len {
                let a = if L_CONTIG {
                    _mm256_loadu_si256(lhs.add(i).cast())
                } else {
                    l_splat
                };
                let b = if R_CONTIG {
                    _mm256_loadu_si256(rhs.add(i).cast())
                } else {
                    r_splat
                };
                let c = match op {
                    CmpOp::Eq => _mm256_cmpeq_epi32(a, b),
                    CmpOp::Gt => _mm256_cmpgt_epi32(a, b),
                    CmpOp::Lt => _mm256_cmpgt_epi32(b, a),
                    CmpOp::Ge => _mm256_xor_si256(_mm256_cmpgt_epi32(b, a), all_ones),
                    CmpOp::Le => _mm256_xor_si256(_mm256_cmpgt_epi32(a, b), all_ones),
                };
                store_mask8(c, dst.add(i));
                i += 8;
            }
            while i < len {
                let lv = if L_CONTIG { *lhs.add(i) } else { *lhs };
                let rv = if R_CONTIG { *rhs.add(i) } else { *rhs };
                *dst.add(i) = u8::from(op.apply(lv, rv));
                i += 1;
            }
        }
    }
}

#[inline]
unsafe fn bool_bin_run_uninit(
    op: BoolBinOp,
    lhs: *const u8,
    rhs: *const u8,
    dst_uninit: &mut [MaybeUninit<u8>],
    lhs_step: usize,
    rhs_step: usize,
) {
    let len = dst_uninit.len();
    let dst = dst_uninit.as_mut_ptr().cast::<u8>();
    // SAFETY: caller ensures `lhs`/`rhs` cover the spans implied by steps & `len`.
    unsafe {
        if lhs_step == 0 && rhs_step == 0 {
            std::ptr::write_bytes(dst, u8::from(op.apply(*lhs != 0, *rhs != 0)), len);
            return;
        }
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if len >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            match (lhs_step != 0, rhs_step != 0) {
                (true, true) => simd_logical_avx2::bool_bin::<true, true>(op, lhs, rhs, dst, len),
                (true, false) => simd_logical_avx2::bool_bin::<true, false>(op, lhs, rhs, dst, len),
                (false, true) => simd_logical_avx2::bool_bin::<false, true>(op, lhs, rhs, dst, len),
                (false, false) => unreachable!(),
            }
            return;
        }
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        if len >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
            match (lhs_step != 0, rhs_step != 0) {
                (true, true) => simd_logical_neon::bool_bin::<true, true>(op, lhs, rhs, dst, len),
                (true, false) => simd_logical_neon::bool_bin::<true, false>(op, lhs, rhs, dst, len),
                (false, true) => simd_logical_neon::bool_bin::<false, true>(op, lhs, rhs, dst, len),
                (false, false) => unreachable!(),
            }
            return;
        }
        let mut lo = 0usize;
        let mut ro = 0usize;
        for slot in dst_uninit.iter_mut() {
            slot.write(u8::from(op.apply(*lhs.add(lo) != 0, *rhs.add(ro) != 0)));
            lo += lhs_step;
            ro += rhs_step;
        }
    }
}

trait CompareRun: NumericElem + PartialOrd {
    /// Compare `dst_uninit.len()` pairs `(lhs[i * lhs_step], rhs[i * rhs_step])`
    /// and write canonical `0`/`1` bytes into `dst_uninit`.
    ///
    /// # Safety
    /// `lhs`/`rhs` must be valid for the spans implied by `lhs_step`/`rhs_step`
    /// and `dst_uninit.len()`, and disjoint from `dst_uninit`.
    unsafe fn cmp_run_uninit(
        op: CmpOp,
        lhs: *const Self,
        rhs: *const Self,
        dst_uninit: &mut [MaybeUninit<u8>],
        lhs_step: usize,
        rhs_step: usize,
    ) {
        let len = dst_uninit.len();
        // SAFETY: caller proved pointer validity and disjointness.
        unsafe {
            if lhs_step == 0 && rhs_step == 0 {
                std::ptr::write_bytes(
                    dst_uninit.as_mut_ptr().cast::<u8>(),
                    u8::from(op.apply(*lhs, *rhs)),
                    len,
                );
                return;
            }
            let mut lo = 0usize;
            let mut ro = 0usize;
            for slot in dst_uninit.iter_mut() {
                slot.write(u8::from(op.apply(*lhs.add(lo), *rhs.add(ro))));
                lo += lhs_step;
                ro += rhs_step;
            }
        }
    }
}

impl CompareRun for f32 {
    unsafe fn cmp_run_uninit(
        op: CmpOp,
        lhs: *const Self,
        rhs: *const Self,
        dst_uninit: &mut [MaybeUninit<u8>],
        lhs_step: usize,
        rhs_step: usize,
    ) {
        let len = dst_uninit.len();
        let dst = dst_uninit.as_mut_ptr().cast::<u8>();
        // SAFETY: caller proved pointer validity and disjointness.
        unsafe {
            if lhs_step == 0 && rhs_step == 0 {
                std::ptr::write_bytes(dst, u8::from(op.apply(*lhs, *rhs)), len);
                return;
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                match (lhs_step != 0, rhs_step != 0) {
                    (true, true) => {
                        simd_logical_avx2::cmp_f32::<true, true>(op, lhs, rhs, dst, len)
                    }
                    (true, false) => {
                        simd_logical_avx2::cmp_f32::<true, false>(op, lhs, rhs, dst, len)
                    }
                    (false, true) => {
                        simd_logical_avx2::cmp_f32::<false, true>(op, lhs, rhs, dst, len)
                    }
                    (false, false) => unreachable!(),
                }
                return;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if len >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
                match (lhs_step != 0, rhs_step != 0) {
                    (true, true) => {
                        simd_logical_neon::cmp_f32::<true, true>(op, lhs, rhs, dst, len)
                    }
                    (true, false) => {
                        simd_logical_neon::cmp_f32::<true, false>(op, lhs, rhs, dst, len)
                    }
                    (false, true) => {
                        simd_logical_neon::cmp_f32::<false, true>(op, lhs, rhs, dst, len)
                    }
                    (false, false) => unreachable!(),
                }
                return;
            }
            let mut lo = 0usize;
            let mut ro = 0usize;
            for slot in dst_uninit.iter_mut() {
                slot.write(u8::from(op.apply(*lhs.add(lo), *rhs.add(ro))));
                lo += lhs_step;
                ro += rhs_step;
            }
        }
    }
}

impl CompareRun for i32 {
    unsafe fn cmp_run_uninit(
        op: CmpOp,
        lhs: *const Self,
        rhs: *const Self,
        dst_uninit: &mut [MaybeUninit<u8>],
        lhs_step: usize,
        rhs_step: usize,
    ) {
        let len = dst_uninit.len();
        let dst = dst_uninit.as_mut_ptr().cast::<u8>();
        // SAFETY: caller proved pointer validity and disjointness.
        unsafe {
            if lhs_step == 0 && rhs_step == 0 {
                std::ptr::write_bytes(dst, u8::from(op.apply(*lhs, *rhs)), len);
                return;
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                match (lhs_step != 0, rhs_step != 0) {
                    (true, true) => {
                        simd_logical_avx2::cmp_i32::<true, true>(op, lhs, rhs, dst, len)
                    }
                    (true, false) => {
                        simd_logical_avx2::cmp_i32::<true, false>(op, lhs, rhs, dst, len)
                    }
                    (false, true) => {
                        simd_logical_avx2::cmp_i32::<false, true>(op, lhs, rhs, dst, len)
                    }
                    (false, false) => unreachable!(),
                }
                return;
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            if len >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
                match (lhs_step != 0, rhs_step != 0) {
                    (true, true) => {
                        simd_logical_neon::cmp_i32::<true, true>(op, lhs, rhs, dst, len)
                    }
                    (true, false) => {
                        simd_logical_neon::cmp_i32::<true, false>(op, lhs, rhs, dst, len)
                    }
                    (false, true) => {
                        simd_logical_neon::cmp_i32::<false, true>(op, lhs, rhs, dst, len)
                    }
                    (false, false) => unreachable!(),
                }
                return;
            }
            let mut lo = 0usize;
            let mut ro = 0usize;
            for slot in dst_uninit.iter_mut() {
                slot.write(u8::from(op.apply(*lhs.add(lo), *rhs.add(ro))));
                lo += lhs_step;
                ro += rhs_step;
            }
        }
    }
}

macro_rules! impl_scalar_compare_run {
    ($($t:ty),* $(,)?) => {$(
        impl CompareRun for $t {}
    )*};
}

impl_scalar_compare_run!(f64, half::f16, half::bf16, i64, i16, i8, u64, u32, u16, u8);

fn dispatch_binary_uninit<T: Sync, F>(
    lhs: &[T],
    rhs: &[T],
    dst_uninit: &mut [MaybeUninit<u8>],
    out_shape: &[usize],
    lhs_eff: &[i64],
    rhs_eff: &[i64],
    n: usize,
    run_inner: F,
) where
    F: Fn(&[T], &[T], &mut [MaybeUninit<u8>], usize, usize, usize, usize) + Sync,
{
    let (split, inner_len, lhs_step, rhs_step) =
        collapse_binary_broadcast(out_shape, lhs_eff, rhs_eff);
    let outer_shape = &out_shape[..split];
    let outer_count = n / inner_len;

    if outer_count == 1 {
        #[cfg(not(miri))]
        if n >= MIN_PARALLEL_LOGICAL_ELEMENTS {
            let min_elems = LOGICAL_TILE_ELEMENTS.clamp(1, n);
            if n / min_elems >= 2 {
                crate::task_runtime::chunk_runs_mut(
                    dst_uninit,
                    1,
                    min_elems,
                    |start_elem, out_slice| {
                        run_inner(
                            lhs,
                            rhs,
                            out_slice,
                            start_elem * lhs_step,
                            start_elem * rhs_step,
                            lhs_step,
                            rhs_step,
                        );
                    },
                );
                return;
            }
        }
        run_inner(lhs, rhs, dst_uninit, 0, 0, lhs_step, rhs_step);
        return;
    }

    let run_rows = |start_row: usize, out_slice: &mut [MaybeUninit<u8>]| {
        let rows = out_slice.len() / inner_len;
        let mut idx = vec![0usize; split];
        decompose_index(start_row, outer_shape, &mut idx);
        for row_out in out_slice.chunks_exact_mut(inner_len).take(rows) {
            let (mut l_base, mut r_base) = (0usize, 0usize);
            for d in 0..split {
                let i = idx[d];
                l_base += lhs_eff[d] as usize * i;
                r_base += rhs_eff[d] as usize * i;
            }
            run_inner(lhs, rhs, row_out, l_base, r_base, lhs_step, rhs_step);
            next_index(outer_shape, &mut idx);
        }
    };

    #[cfg(not(miri))]
    if n >= MIN_PARALLEL_LOGICAL_ELEMENTS {
        let min_rows = (LOGICAL_TILE_ELEMENTS / inner_len.max(1)).clamp(1, outer_count);
        if outer_count / min_rows >= 2 {
            crate::task_runtime::chunk_runs_mut(dst_uninit, inner_len, min_rows, run_rows);
            return;
        }
    }
    run_rows(0, dst_uninit);
}

fn execute_bool_binary(
    name: &str,
    op: BoolBinOp,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    validate_host_view(name, "input 0", &inputs[0])?;
    validate_host_view(name, "input 1", &inputs[1])?;
    validate_host_out(name, &outputs[0])?;
    let out_shape = outputs[0].shape.to_vec();
    let lhs_eff = effective_strides(name, inputs[0].shape, &out_shape)?;
    let rhs_eff = effective_strides(name, inputs[1].shape, &out_shape)?;
    if out_shape.contains(&0) {
        return Ok(());
    }
    let n = onnx_runtime_ir::checked_numel(&out_shape)
        .ok_or_else(|| EpError::KernelFailed(format!("{name}: output element count overflowed")))?;
    let dst_range = contiguous_dst_range(name, &mut outputs[0], n)?;
    let lhs = borrow_or_copy_bool(name, &inputs[0], dst_range)?;
    let rhs = borrow_or_copy_bool(name, &inputs[1], dst_range)?;

    let run = |dst_uninit: &mut [MaybeUninit<u8>]| {
        dispatch_binary_uninit(
            lhs.as_ref(),
            rhs.as_ref(),
            dst_uninit,
            &out_shape,
            &lhs_eff,
            &rhs_eff,
            n,
            |l, r, out_slice, l_base, r_base, l_step, r_step| {
                // SAFETY: checked broadcast strides keep offsets within `l`/`r`, disjoint from `out_slice`.
                unsafe {
                    bool_bin_run_uninit(
                        op,
                        l.as_ptr().add(l_base),
                        r.as_ptr().add(r_base),
                        out_slice,
                        l_step,
                        r_step,
                    );
                }
            },
        );
    };

    if dst_range.is_some() {
        // SAFETY: validated contiguous Host Bool output disjoint from borrowed inputs.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<MaybeUninit<u8>>(), n)
        };
        run(dst_uninit);
        Ok(())
    } else {
        let mut out = vec![0u8; n];
        let len = out.len();
        // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        };
        run(dst_uninit);
        drop((lhs, rhs));
        write_dense_bytes(&mut outputs[0], &out)
    }
}

fn execute_compare_typed<T: CompareRun + Sync>(
    name: &str,
    op: CmpOp,
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
) -> Result<()> {
    require_same_dtype(name, &inputs[1], T::DTYPE)?;
    validate_host_view(name, "input 0", &inputs[0])?;
    validate_host_view(name, "input 1", &inputs[1])?;
    validate_host_out(name, &outputs[0])?;
    let out_shape = outputs[0].shape.to_vec();
    let lhs_eff = effective_strides(name, inputs[0].shape, &out_shape)?;
    let rhs_eff = effective_strides(name, inputs[1].shape, &out_shape)?;
    if out_shape.contains(&0) {
        return Ok(());
    }
    let n = onnx_runtime_ir::checked_numel(&out_shape)
        .ok_or_else(|| EpError::KernelFailed(format!("{name}: output element count overflowed")))?;
    let dst_range = contiguous_dst_range(name, &mut outputs[0], n)?;
    let lhs = borrow_or_copy_typed::<T>(name, &inputs[0], dst_range)?;
    let rhs = borrow_or_copy_typed::<T>(name, &inputs[1], dst_range)?;

    let run = |dst_uninit: &mut [MaybeUninit<u8>]| {
        dispatch_binary_uninit(
            lhs.as_ref(),
            rhs.as_ref(),
            dst_uninit,
            &out_shape,
            &lhs_eff,
            &rhs_eff,
            n,
            |l, r, out_slice, l_base, r_base, l_step, r_step| {
                // SAFETY: checked broadcast strides keep offsets within `l`/`r`, disjoint from `out_slice`.
                unsafe {
                    T::cmp_run_uninit(
                        op,
                        l.as_ptr().add(l_base),
                        r.as_ptr().add(r_base),
                        out_slice,
                        l_step,
                        r_step,
                    );
                }
            },
        );
    };

    if dst_range.is_some() {
        // SAFETY: validated contiguous Host Bool output disjoint from borrowed inputs.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(outputs[0].data_ptr_mut::<MaybeUninit<u8>>(), n)
        };
        run(dst_uninit);
        Ok(())
    } else {
        let mut out = vec![0u8; n];
        let len = out.len();
        // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8`.
        let dst_uninit = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        };
        run(dst_uninit);
        drop((lhs, rhs));
        write_dense_bytes(&mut outputs[0], &out)
    }
}

/// Stateless `Not` kernel (boolean element negation).
pub struct NotKernel;

/// Factory for [`NotKernel`] (no attributes).
pub struct NotFactory;

impl KernelFactory for NotFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(NotKernel))
    }
}

#[derive(Clone, Copy)]
enum LogicalOp {
    And,
    Or,
    Xor,
}

impl LogicalOp {
    fn name(self) -> &'static str {
        match self {
            Self::And => "And",
            Self::Or => "Or",
            Self::Xor => "Xor",
        }
    }

    fn as_bool_bin(self) -> BoolBinOp {
        match self {
            Self::And => BoolBinOp::And,
            Self::Or => BoolBinOp::Or,
            Self::Xor => BoolBinOp::Xor,
        }
    }
}

/// Stateless binary boolean kernel with NumPy broadcasting.
pub struct LogicalKernel {
    op: LogicalOp,
}

macro_rules! logical_factory {
    ($factory:ident, $op:ident) => {
        pub struct $factory;

        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new(LogicalKernel { op: LogicalOp::$op }))
            }
        }
    };
}

logical_factory!(AndFactory, And);
logical_factory!(OrFactory, Or);
logical_factory!(XorFactory, Xor);

/// Stateless elementwise equality comparison with NumPy broadcasting.
pub struct EqualKernel;

pub(crate) const EQUAL_STRING_SINCE: u64 = 19;

/// Factory for [`EqualKernel`] (no attributes).
pub struct EqualFactory;

impl KernelFactory for EqualFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(EqualKernel))
    }
}

#[derive(Clone, Copy)]
enum Comparison {
    Greater,
    GreaterOrEqual,
    Less,
    LessOrEqual,
}

impl Comparison {
    fn name(self) -> &'static str {
        match self {
            Self::Greater => "Greater",
            Self::GreaterOrEqual => "GreaterOrEqual",
            Self::Less => "Less",
            Self::LessOrEqual => "LessOrEqual",
        }
    }

    fn as_cmp(self) -> CmpOp {
        match self {
            Self::Greater => CmpOp::Gt,
            Self::GreaterOrEqual => CmpOp::Ge,
            Self::Less => CmpOp::Lt,
            Self::LessOrEqual => CmpOp::Le,
        }
    }
}

/// Elementwise ordered comparison with NumPy broadcasting.
pub struct ComparisonKernel {
    comparison: Comparison,
}

pub struct GreaterFactory;
pub struct GreaterOrEqualFactory;
pub struct LessFactory;
pub struct LessOrEqualFactory;

fn comparison_factory(comparison: Comparison) -> Box<dyn Kernel> {
    Box::new(ComparisonKernel { comparison })
}

macro_rules! comparison_factory {
    ($factory:ident, $comparison:ident) => {
        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(comparison_factory(Comparison::$comparison))
            }
        }
    };
}

comparison_factory!(GreaterFactory, Greater);
comparison_factory!(GreaterOrEqualFactory, GreaterOrEqual);
comparison_factory!(LessFactory, Less);
comparison_factory!(LessOrEqualFactory, LessOrEqual);

impl Kernel for LogicalKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = self.op.name();
        check_arity(name, inputs, outputs, 2, 2, 1)?;
        if inputs[0].dtype != DataType::Bool
            || inputs[1].dtype != DataType::Bool
            || outputs[0].dtype != DataType::Bool
        {
            return Err(EpError::KernelFailed(format!(
                "{name}: requires Bool inputs and output, got inputs {:?}/{:?} and output {:?}. \
                 WHY: ONNX logical ops are defined only on booleans. HOW: feed Bool tensors.",
                inputs[0].dtype, inputs[1].dtype, outputs[0].dtype
            )));
        }
        execute_bool_binary(name, self.op.as_bool_bin(), inputs, outputs)
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl Kernel for EqualKernel {
    fn execute_managed_host(
        &self,
        inputs: &[HostKernelInput<'_>],
    ) -> Result<Vec<HostKernelOutput>> {
        let (shape, bytes) =
            super::text::broadcast_string_pairs("Equal", inputs, |lhs, rhs| u8::from(lhs == rhs))?;
        Ok(vec![HostKernelOutput {
            shape,
            data: HostKernelData::Raw {
                dtype: DataType::Bool,
                bytes,
            },
        }])
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Equal", inputs, outputs, 2, 2, 1)?;
        if outputs[0].dtype != DataType::Bool {
            return Err(EpError::KernelFailed(format!(
                "Equal: requires a Bool output, got {:?}. WHY: ONNX Equal produces boolean \
                 truth values. HOW: declare the output tensor as Bool.",
                outputs[0].dtype
            )));
        }
        if inputs[0].dtype == DataType::Bool {
            require_same_dtype("Equal", &inputs[1], DataType::Bool)?;
            execute_bool_binary("Equal", BoolBinOp::Eq, inputs, outputs)
        } else {
            dispatch_arith!(inputs[0].dtype, "Equal", T => {
                execute_compare_typed::<T>("Equal", CmpOp::Eq, inputs, outputs)
            })
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

impl Kernel for ComparisonKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let name = self.comparison.name();
        check_arity(name, inputs, outputs, 2, 2, 1)?;
        if outputs[0].dtype != DataType::Bool {
            return Err(EpError::KernelFailed(format!(
                "{name}: requires a Bool output, got {:?}. WHY: ONNX comparisons produce \
                 boolean truth values. HOW: declare the output tensor as Bool.",
                outputs[0].dtype
            )));
        }
        let op = self.comparison.as_cmp();
        dispatch_arith!(inputs[0].dtype, name, T => {
            execute_compare_typed::<T>(name, op, inputs, outputs)
        })
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[inline]
fn not_slice_uninit(src: &[u8], dst_uninit: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst_uninit.len());
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if src.len() >= 32 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime AVX2 detection and equal lengths.
        unsafe {
            simd_logical_avx2::not_u8(
                src.as_ptr(),
                dst_uninit.as_mut_ptr().cast::<u8>(),
                src.len(),
            )
        };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if src.len() >= 16 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: guarded by runtime NEON detection and equal lengths.
        unsafe {
            simd_logical_neon::not_u8(
                src.as_ptr(),
                dst_uninit.as_mut_ptr().cast::<u8>(),
                src.len(),
            )
        };
        return;
    }
    for (&b, slot) in src.iter().zip(dst_uninit.iter_mut()) {
        slot.write(u8::from(b == 0));
    }
}

impl Kernel for NotKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("Not", inputs, outputs, 1, 1, 1)?;
        if inputs[0].dtype != DataType::Bool || outputs[0].dtype != DataType::Bool {
            return Err(EpError::KernelFailed(format!(
                "Not: requires Bool input and output, got input {:?} / output {:?}. WHY: `Not` \
                 is a logical op defined only on booleans. HOW: feed a Bool tensor.",
                inputs[0].dtype, outputs[0].dtype
            )));
        }
        validate_host_view("Not", "input 0", &inputs[0])?;
        validate_host_out("Not", &outputs[0])?;
        let in_empty = inputs[0].shape.contains(&0);
        let out_empty = outputs[0].shape.contains(&0);
        let in_len = if in_empty {
            0
        } else {
            onnx_runtime_ir::checked_numel(inputs[0].shape).ok_or_else(|| {
                EpError::KernelFailed("Not: input element count overflowed".into())
            })?
        };
        let out_len = if out_empty {
            0
        } else {
            onnx_runtime_ir::checked_numel(outputs[0].shape).ok_or_else(|| {
                EpError::KernelFailed("Not: output element count overflowed".into())
            })?
        };
        if in_len != out_len {
            return Err(EpError::KernelFailed(format!(
                "Not: input element count ({in_len}) does not match output element count ({out_len})"
            )));
        }
        if out_len == 0 {
            return Ok(());
        }
        let dst_range = contiguous_dst_range("Not", &mut outputs[0], out_len)?;
        let src = borrow_or_copy_bool("Not", &inputs[0], dst_range)?;
        let run = |dst_uninit: &mut [MaybeUninit<u8>]| {
            #[cfg(not(miri))]
            if out_len >= MIN_PARALLEL_LOGICAL_ELEMENTS {
                let min_elems = LOGICAL_TILE_ELEMENTS.clamp(1, out_len);
                if out_len / min_elems >= 2 {
                    crate::task_runtime::chunk_runs_mut(
                        dst_uninit,
                        1,
                        min_elems,
                        |start, out_slice| {
                            not_slice_uninit(&src[start..start + out_slice.len()], out_slice);
                        },
                    );
                    return;
                }
            }
            not_slice_uninit(&src, dst_uninit);
        };
        if dst_range.is_some() {
            // SAFETY: validated contiguous Host Bool output disjoint from borrowed `src`.
            let dst_uninit = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<MaybeUninit<u8>>(),
                    out_len,
                )
            };
            run(dst_uninit);
            Ok(())
        } else {
            let mut out = vec![0u8; out_len];
            let len = out.len();
            // SAFETY: `MaybeUninit<u8>` is `repr(transparent)` over `u8`.
            let dst_uninit = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
            };
            run(dst_uninit);
            drop(src);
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

    #[test]
    fn equal_and_comparison_accept_bf16_inputs() {
        // Equal and the ordered comparisons dispatch over the numeric input
        // dtype, so bf16 operands compare with the same truth values as f32.
        let a = Owned::bf16(&[4], &[1.0, 2.5, -3.0, 4.0]);
        let b = Owned::bf16(&[4], &[1.0, 2.0, -3.0, 5.0]);
        let mut eq = Owned::zeros(DataType::Bool, &[4]);
        EqualKernel
            .execute(&[a.view(), b.view()], &mut [eq.view_mut()])
            .unwrap();
        assert_eq!(eq.to_bool(), vec![true, false, true, false]);

        let mut gt = Owned::zeros(DataType::Bool, &[4]);
        ComparisonKernel {
            comparison: Comparison::Greater,
        }
        .execute(&[a.view(), b.view()], &mut [gt.view_mut()])
        .unwrap();
        assert_eq!(gt.to_bool(), vec![false, true, false, false]);
    }

    #[test]
    fn not_flips_bools() {
        let mut a = Owned::bool_(&[4], &[true, false, true, false]);
        a.bytes[0] = 7;
        a.bytes[2] = 255;
        let mut out = Owned::zeros(DataType::Bool, &[4]);
        NotKernel
            .execute(&[a.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_bool(), vec![false, true, false, true]);
        assert!(out.bytes.iter().all(|&value| value <= 1));
    }

    #[test]
    fn logical_binary_ops_broadcast_and_normalize_bools() {
        let mut a = Owned::bool_(&[2, 1], &[true, false]);
        let mut b = Owned::bool_(&[1, 3], &[true, false, true]);
        a.bytes[0] = 7;
        b.bytes[2] = 255;
        let cases = [
            (LogicalOp::And, vec![true, false, true, false, false, false]),
            (LogicalOp::Or, vec![true, true, true, true, false, true]),
            (LogicalOp::Xor, vec![false, true, false, true, false, true]),
        ];

        for (op, expected) in cases {
            let mut out = Owned::zeros(DataType::Bool, &[2, 3]);
            LogicalKernel { op }
                .execute(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(out.shape, vec![2, 3], "{}", op.name());
            assert_eq!(out.to_bool(), expected, "{}", op.name());
            assert!(
                out.bytes.iter().all(|&value| value <= 1),
                "{} output must be canonical Bool bytes",
                op.name()
            );
        }
    }

    #[test]
    fn not_rejects_non_bool() {
        let a = Owned::f32(&[2], &[1., 0.]);
        let mut out = Owned::zeros_f32(&[2]);
        let err = NotKernel.execute(&[a.view()], &mut [out.view_mut()]);
        assert!(err.is_err());
    }

    #[test]
    fn equal_int64_broadcasts() {
        let a = Owned::i64(&[2, 1], &[1, 2]);
        let b = Owned::i64(&[1, 3], &[1, 0, 2]);
        let mut out = Owned::zeros(DataType::Bool, &[2, 3]);
        EqualKernel
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_bool(), vec![true, false, false, false, false, true]);
    }

    #[test]
    fn equal_float_uses_numeric_equality() {
        let a = Owned::f32(&[3], &[0., -0., f32::NAN]);
        let b = Owned::f32(&[3], &[-0., 0., f32::NAN]);
        let mut out = Owned::zeros(DataType::Bool, &[3]);
        EqualKernel
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_bool(), vec![true, true, false]);
    }

    #[test]
    fn equal_bool_compares_truth_values() {
        let a = Owned::bool_(&[3], &[true, false, true]);
        let b = Owned::bool_(&[3], &[true, true, false]);
        let mut out = Owned::zeros(DataType::Bool, &[3]);
        EqualKernel
            .execute(&[a.view(), b.view()], &mut [out.view_mut()])
            .unwrap();
        assert_eq!(out.to_bool(), vec![true, false, false]);
    }

    #[test]
    fn ordered_comparisons_broadcast_and_obey_equality_boundaries() {
        let a = Owned::i64(&[2, 1], &[1, 2]);
        let b = Owned::i64(&[1, 3], &[1, 2, 3]);
        let cases = [
            (
                Comparison::Greater,
                vec![false, false, false, true, false, false],
            ),
            (
                Comparison::GreaterOrEqual,
                vec![true, false, false, true, true, false],
            ),
            (
                Comparison::Less,
                vec![false, true, true, false, false, true],
            ),
            (
                Comparison::LessOrEqual,
                vec![true, true, true, false, true, true],
            ),
        ];
        for (comparison, expected) in cases {
            let mut out = Owned::zeros(DataType::Bool, &[2, 3]);
            ComparisonKernel { comparison }
                .execute(&[a.view(), b.view()], &mut [out.view_mut()])
                .unwrap();
            assert_eq!(out.to_bool(), expected, "{}", comparison.name());
        }
    }

    #[test]
    fn ordered_comparisons_follow_onnx_nan_semantics() {
        let a = Owned::f32(&[2], &[f32::NAN, 2.]);
        let b = Owned::f32(&[2], &[1., 2.]);
        let mut out = Owned::zeros(DataType::Bool, &[2]);
        ComparisonKernel {
            comparison: Comparison::LessOrEqual,
        }
        .execute(&[a.view(), b.view()], &mut [out.view_mut()])
        .unwrap();
        assert_eq!(out.to_bool(), vec![false, true]);
    }

    #[test]
    fn logical_and_comparisons_simd_uninit_nan_and_aliased_match_reference() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let n = 45usize;
        let shape = [n];
        let strides = [1i64];
        // 1. Not / And / Or / Xor / Equal(Bool) with non-canonical Bool bytes + uninit output.
        let a_raw: Vec<u8> = (0..n)
            .map(|i| if i % 3 == 0 { 0 } else { (i as u8) | 2 })
            .collect();
        let b_raw: Vec<u8> = (0..n)
            .map(|i| if i % 5 == 0 { 0 } else { 0x80 | (i as u8) })
            .collect();
        let a_view = TensorView::new(
            DevicePtr(a_raw.as_ptr().cast()),
            DataType::Bool,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let b_view = TensorView::new(
            DevicePtr(b_raw.as_ptr().cast()),
            DataType::Bool,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut uninit = vec![MaybeUninit::<u8>::uninit(); n];
        let mut ov = TensorMut::new(
            DevicePtrMut(uninit.as_mut_ptr().cast()),
            DataType::Bool,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        NotKernel
            .execute(&[a_view], std::slice::from_mut(&mut ov))
            .unwrap();
        for i in 0..n {
            assert_eq!(unsafe { uninit[i].assume_init() }, u8::from(a_raw[i] == 0));
        }

        for op in [LogicalOp::And, LogicalOp::Or, LogicalOp::Xor] {
            let mut uninit_bin = vec![MaybeUninit::<u8>::uninit(); n];
            let mut ov = TensorMut::new(
                DevicePtrMut(uninit_bin.as_mut_ptr().cast()),
                DataType::Bool,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            LogicalKernel { op }
                .execute(&[a_view, b_view], std::slice::from_mut(&mut ov))
                .unwrap();
            for i in 0..n {
                let got = unsafe { uninit_bin[i].assume_init() };
                let want = u8::from(op.as_bool_bin().apply(a_raw[i] != 0, b_raw[i] != 0));
                assert_eq!(got, want, "{} mismatch at {i}", op.name());
            }
        }

        // Exact in-place aliased Not (`a` aliases `out`).
        let mut aliased = a_raw.clone();
        let av = TensorView::new(
            DevicePtr(aliased.as_ptr().cast()),
            DataType::Bool,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let mut aov = TensorMut::new(
            DevicePtrMut(aliased.as_mut_ptr().cast()),
            DataType::Bool,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        NotKernel
            .execute(&[av], std::slice::from_mut(&mut aov))
            .unwrap();
        for i in 0..n {
            assert_eq!(aliased[i], u8::from(a_raw[i] == 0));
        }

        // 2. Float32 SIMD comparisons with NaN, ±0.0, ±Inf, and scalar broadcast.
        let mut lhs_f32: Vec<f32> = (0..n).map(|i| (i as f32) - 20.0).collect();
        let mut rhs_f32: Vec<f32> = (0..n).map(|i| 10.0 - (i as f32)).collect();
        lhs_f32[0] = f32::NAN;
        rhs_f32[1] = f32::NAN;
        lhs_f32[2] = -0.0;
        rhs_f32[2] = 0.0;
        lhs_f32[3] = f32::NEG_INFINITY;
        rhs_f32[3] = f32::INFINITY;
        let lf = Owned::f32(&[n], &lhs_f32);
        let rf = Owned::f32(&[n], &rhs_f32);
        for (cmp, want_fn) in [
            (None, (|a: f32, b: f32| a == b) as fn(f32, f32) -> bool),
            (Some(Comparison::Greater), |a, b| a > b),
            (Some(Comparison::GreaterOrEqual), |a, b| a >= b),
            (Some(Comparison::Less), |a, b| a < b),
            (Some(Comparison::LessOrEqual), |a, b| a <= b),
        ] {
            let mut out = Owned::zeros(DataType::Bool, &[n]);
            match cmp {
                None => EqualKernel
                    .execute(&[lf.view(), rf.view()], &mut [out.view_mut()])
                    .unwrap(),
                Some(comparison) => ComparisonKernel { comparison }
                    .execute(&[lf.view(), rf.view()], &mut [out.view_mut()])
                    .unwrap(),
            }
            for i in 0..n {
                assert_eq!(out.bytes[i], u8::from(want_fn(lhs_f32[i], rhs_f32[i])));
            }
        }

        // 3. Int32 SIMD comparisons with i32::MIN / i32::MAX and scalar broadcast.
        let mut lhs_i32: Vec<i32> = (0..n).map(|i| i as i32 - 22).collect();
        lhs_i32[0] = i32::MIN;
        lhs_i32[1] = i32::MAX;
        let li = Owned::i32(&[n], &lhs_i32);
        let ri = Owned::i32(&[1], &[0]);
        for (cmp, want_fn) in [
            (None, (|a: i32, b: i32| a == b) as fn(i32, i32) -> bool),
            (Some(Comparison::Greater), |a, b| a > b),
            (Some(Comparison::GreaterOrEqual), |a, b| a >= b),
            (Some(Comparison::Less), |a, b| a < b),
            (Some(Comparison::LessOrEqual), |a, b| a <= b),
        ] {
            let mut out = Owned::zeros(DataType::Bool, &[n]);
            match cmp {
                None => EqualKernel
                    .execute(&[li.view(), ri.view()], &mut [out.view_mut()])
                    .unwrap(),
                Some(comparison) => ComparisonKernel { comparison }
                    .execute(&[li.view(), ri.view()], &mut [out.view_mut()])
                    .unwrap(),
            }
            for i in 0..n {
                assert_eq!(out.bytes[i], u8::from(want_fn(lhs_i32[i], 0)));
            }
        }
    }
}
