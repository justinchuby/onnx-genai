use super::*;
use std::arch::x86_64::*;

#[inline]
pub(super) fn has_avx512_vnni_f16c() -> bool {
    super::super::rows8_common::has_avx512_vnni_f16c()
}

#[inline]
pub(super) fn has_avx_vnni_f16c() -> bool {
    super::super::rows8_common::has_avx_vnni_f16c()
}

#[inline]
pub(super) fn has_avx2_f16c() -> bool {
    super::super::rows8_common::has_avx2_f16c()
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_scalar(block: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([block[0], block[1]]);
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[inline(always)]
unsafe fn hsum256_i32(v: __m256i) -> i32 {
    unsafe {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b0100_1110>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b1011_0001>(s));
        _mm_cvtsi128_si32(s)
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
unsafe fn broadcast_a_pair(a_ptr: *const u8, idx_lo: usize, idx_hi: usize) -> __m512i {
    let v_lo = unsafe { std::ptr::read_unaligned(a_ptr.add(4 * idx_lo).cast::<i32>()) };
    let v_hi = unsafe { std::ptr::read_unaligned(a_ptr.add(4 * idx_hi).cast::<i32>()) };
    _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_set1_epi32(v_lo)),
        _mm256_set1_epi32(v_hi),
    )
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,f16c")]
pub(super) unsafe fn precompute_m1_activation(
    format: DotFormat,
    activation: &[u8],
    a_scales: &mut [f32],
    a_bias: &mut [i32],
) {
    let shift: u32 = match format {
        DotFormat::Q8_0 => 7,
        DotFormat::Q5_0 => 4,
        DotFormat::Q4_0 => 3,
    };
    let zero256 = _mm256_setzero_si256();
    let ones256 = _mm256_set1_epi8(1);
    for (b, act) in activation.chunks_exact(ACTIVATION_BYTES).enumerate() {
        a_scales[b] = unsafe { f16_scalar(act) };
        let a_vec = unsafe { _mm256_loadu_si256(act.as_ptr().add(2).cast()) };
        let a_sum = unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
        a_bias[b] = a_sum << shift;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,f16c")]
pub(super) unsafe fn rows8_dot_vnni_precomp(
    format: DotFormat,
    group: &[u8],
    activations: &[u8],
    a_scales: &[f32],
    a_bias: &[i32],
) -> [f32; ROWS8] {
    let g_bytes = group_block_bytes(format);
    let blocks = a_scales.len();
    let mut sums = _mm256_setzero_ps();
    let zero512 = _mm512_setzero_si512();
    let m0f = _mm512_set1_epi8(0x0f);
    let g_ptr = group.as_ptr();
    let act_base = activations.as_ptr();
    match format {
        DotFormat::Q8_0 => {
            for b in 0..blocks {
                let bp = unsafe { g_ptr.add(b * g_bytes) };
                let ap = unsafe { act_base.add(b * ACTIVATION_BYTES + 2) };
                if b + 2 < blocks {
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(2 * g_bytes).cast());
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(2 * g_bytes + 128).cast());
                    }
                }
                let a_scale = _mm256_set1_ps(a_scales[b]);
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let mut acc = _mm512_dpbusd_epi32(
                    zero512,
                    unsafe { _mm512_loadu_si512(bp.add(32).cast()) },
                    unsafe { broadcast_a_pair(ap, 0, 1) },
                );
                acc = _mm512_dpbusd_epi32(
                    acc,
                    unsafe { _mm512_loadu_si512(bp.add(96).cast()) },
                    unsafe { broadcast_a_pair(ap, 2, 3) },
                );
                acc = _mm512_dpbusd_epi32(
                    acc,
                    unsafe { _mm512_loadu_si512(bp.add(160).cast()) },
                    unsafe { broadcast_a_pair(ap, 4, 5) },
                );
                acc = _mm512_dpbusd_epi32(
                    acc,
                    unsafe { _mm512_loadu_si512(bp.add(224).cast()) },
                    unsafe { broadcast_a_pair(ap, 6, 7) },
                );
                let dots = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc),
                        _mm512_extracti64x4_epi64::<1>(acc),
                    ),
                    _mm256_set1_epi32(a_bias[b]),
                );
                let scales = _mm256_mul_ps(w_scales, a_scale);
                sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
            }
        }
        DotFormat::Q5_0 => {
            for b in 0..blocks {
                let bp = unsafe { g_ptr.add(b * g_bytes) };
                let ap = unsafe { act_base.add(b * ACTIVATION_BYTES + 2) };
                if b + 2 < blocks {
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(2 * g_bytes).cast());
                        _mm_prefetch::<_MM_HINT_T0>(bp.add(2 * g_bytes + 128).cast());
                    }
                }
                let a_scale = _mm256_set1_ps(a_scales[b]);
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let ql0 = unsafe { _mm512_loadu_si512(bp.add(32).cast()) };
                let ql1 = unsafe { _mm512_loadu_si512(bp.add(96).cast()) };
                let qh_lo0 = unsafe { std::ptr::read_unaligned(bp.add(160).cast::<u64>()) };
                let qh_lo1 = unsafe { std::ptr::read_unaligned(bp.add(168).cast::<u64>()) };
                let qh_hi0 = unsafe { std::ptr::read_unaligned(bp.add(176).cast::<u64>()) };
                let qh_hi1 = unsafe { std::ptr::read_unaligned(bp.add(184).cast::<u64>()) };
                let q_lo0 = _mm512_or_si512(
                    _mm512_and_si512(ql0, m0f),
                    _mm512_maskz_set1_epi8(qh_lo0, 0x10),
                );
                let q_hi0 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f),
                    _mm512_maskz_set1_epi8(qh_hi0, 0x10),
                );
                let q_lo1 = _mm512_or_si512(
                    _mm512_and_si512(ql1, m0f),
                    _mm512_maskz_set1_epi8(qh_lo1, 0x10),
                );
                let q_hi1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f),
                    _mm512_maskz_set1_epi8(qh_hi1, 0x10),
                );
                let mut acc =
                    _mm512_dpbusd_epi32(zero512, q_lo0, unsafe { broadcast_a_pair(ap, 0, 1) });
                acc = _mm512_dpbusd_epi32(acc, q_hi0, unsafe { broadcast_a_pair(ap, 4, 5) });
                acc = _mm512_dpbusd_epi32(acc, q_lo1, unsafe { broadcast_a_pair(ap, 2, 3) });
                acc = _mm512_dpbusd_epi32(acc, q_hi1, unsafe { broadcast_a_pair(ap, 6, 7) });
                let dots = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc),
                        _mm512_extracti64x4_epi64::<1>(acc),
                    ),
                    _mm256_set1_epi32(a_bias[b]),
                );
                let scales = _mm256_mul_ps(w_scales, a_scale);
                sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
            }
        }
        DotFormat::Q4_0 => {
            for b in 0..blocks {
                let bp = unsafe { g_ptr.add(b * g_bytes) };
                let ap = unsafe { act_base.add(b * ACTIVATION_BYTES + 2) };
                let a_scale = _mm256_set1_ps(a_scales[b]);
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let ql0 = unsafe { _mm512_loadu_si512(bp.add(32).cast()) };
                let ql1 = unsafe { _mm512_loadu_si512(bp.add(96).cast()) };
                let mut acc = _mm512_dpbusd_epi32(zero512, _mm512_and_si512(ql0, m0f), unsafe {
                    broadcast_a_pair(ap, 0, 1)
                });
                acc = _mm512_dpbusd_epi32(
                    acc,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f),
                    unsafe { broadcast_a_pair(ap, 4, 5) },
                );
                acc = _mm512_dpbusd_epi32(acc, _mm512_and_si512(ql1, m0f), unsafe {
                    broadcast_a_pair(ap, 2, 3)
                });
                acc = _mm512_dpbusd_epi32(
                    acc,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f),
                    unsafe { broadcast_a_pair(ap, 6, 7) },
                );
                let dots = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc),
                        _mm512_extracti64x4_epi64::<1>(acc),
                    ),
                    _mm256_set1_epi32(a_bias[b]),
                );
                let scales = _mm256_mul_ps(w_scales, a_scale);
                sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
            }
        }
    }
    let mut out = [0.0f32; ROWS8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,f16c")]
pub(super) unsafe fn rows16_dot_vnni_precomp(
    format: DotFormat,
    g0: &[u8],
    g1: &[u8],
    activations: &[u8],
    a_scales: &[f32],
    a_bias: &[i32],
) -> ([f32; ROWS8], [f32; ROWS8]) {
    let g_bytes = group_block_bytes(format);
    let blocks = a_scales.len();
    let mut sums0 = _mm256_setzero_ps();
    let mut sums1 = _mm256_setzero_ps();
    let zero512 = _mm512_setzero_si512();
    let m0f = _mm512_set1_epi8(0x0f);
    let p0 = g0.as_ptr();
    let p1 = g1.as_ptr();
    let act_base = activations.as_ptr();
    match format {
        DotFormat::Q8_0 => {
            for b in 0..blocks {
                let b0 = unsafe { p0.add(b * g_bytes) };
                let b1 = unsafe { p1.add(b * g_bytes) };
                let ap = unsafe { act_base.add(b * ACTIVATION_BYTES + 2) };
                if b + 2 < blocks {
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(b0.add(2 * g_bytes).cast());
                        _mm_prefetch::<_MM_HINT_T0>(b0.add(2 * g_bytes + 128).cast());
                        _mm_prefetch::<_MM_HINT_T0>(b1.add(2 * g_bytes).cast());
                        _mm_prefetch::<_MM_HINT_T0>(b1.add(2 * g_bytes + 128).cast());
                    }
                }
                let a_scale = _mm256_set1_ps(a_scales[b]);
                let bias_v = _mm256_set1_epi32(a_bias[b]);
                let a01 = unsafe { broadcast_a_pair(ap, 0, 1) };
                let a23 = unsafe { broadcast_a_pair(ap, 2, 3) };
                let a45 = unsafe { broadcast_a_pair(ap, 4, 5) };
                let a67 = unsafe { broadcast_a_pair(ap, 6, 7) };

                let mut acc0 = _mm512_dpbusd_epi32(
                    zero512,
                    unsafe { _mm512_loadu_si512(b0.add(32).cast()) },
                    a01,
                );
                let mut acc1 = _mm512_dpbusd_epi32(
                    zero512,
                    unsafe { _mm512_loadu_si512(b1.add(32).cast()) },
                    a01,
                );
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    unsafe { _mm512_loadu_si512(b0.add(96).cast()) },
                    a23,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    unsafe { _mm512_loadu_si512(b1.add(96).cast()) },
                    a23,
                );
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    unsafe { _mm512_loadu_si512(b0.add(160).cast()) },
                    a45,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    unsafe { _mm512_loadu_si512(b1.add(160).cast()) },
                    a45,
                );
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    unsafe { _mm512_loadu_si512(b0.add(224).cast()) },
                    a67,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    unsafe { _mm512_loadu_si512(b1.add(224).cast()) },
                    a67,
                );

                let d0 = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc0),
                        _mm512_extracti64x4_epi64::<1>(acc0),
                    ),
                    bias_v,
                );
                let d1 = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc1),
                        _mm512_extracti64x4_epi64::<1>(acc1),
                    ),
                    bias_v,
                );
                let s0 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(b0.cast()) }, a_scale);
                let s1 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(b1.cast()) }, a_scale);
                sums0 = _mm256_add_ps(sums0, _mm256_mul_ps(_mm256_cvtepi32_ps(d0), s0));
                sums1 = _mm256_add_ps(sums1, _mm256_mul_ps(_mm256_cvtepi32_ps(d1), s1));
            }
        }
        DotFormat::Q5_0 => {
            for b in 0..blocks {
                let b0 = unsafe { p0.add(b * g_bytes) };
                let b1 = unsafe { p1.add(b * g_bytes) };
                let ap = unsafe { act_base.add(b * ACTIVATION_BYTES + 2) };
                if b + 2 < blocks {
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(b0.add(2 * g_bytes).cast());
                        _mm_prefetch::<_MM_HINT_T0>(b0.add(2 * g_bytes + 128).cast());
                        _mm_prefetch::<_MM_HINT_T0>(b1.add(2 * g_bytes).cast());
                        _mm_prefetch::<_MM_HINT_T0>(b1.add(2 * g_bytes + 128).cast());
                    }
                }
                let a_scale = _mm256_set1_ps(a_scales[b]);
                let bias_v = _mm256_set1_epi32(a_bias[b]);
                let a01 = unsafe { broadcast_a_pair(ap, 0, 1) };
                let a23 = unsafe { broadcast_a_pair(ap, 2, 3) };
                let a45 = unsafe { broadcast_a_pair(ap, 4, 5) };
                let a67 = unsafe { broadcast_a_pair(ap, 6, 7) };

                let ql0_0 = unsafe { _mm512_loadu_si512(b0.add(32).cast()) };
                let ql0_1 = unsafe { _mm512_loadu_si512(b0.add(96).cast()) };
                let ql1_0 = unsafe { _mm512_loadu_si512(b1.add(32).cast()) };
                let ql1_1 = unsafe { _mm512_loadu_si512(b1.add(96).cast()) };
                let qh0_lo0 = unsafe { std::ptr::read_unaligned(b0.add(160).cast::<u64>()) };
                let qh0_lo1 = unsafe { std::ptr::read_unaligned(b0.add(168).cast::<u64>()) };
                let qh0_hi0 = unsafe { std::ptr::read_unaligned(b0.add(176).cast::<u64>()) };
                let qh0_hi1 = unsafe { std::ptr::read_unaligned(b0.add(184).cast::<u64>()) };
                let qh1_lo0 = unsafe { std::ptr::read_unaligned(b1.add(160).cast::<u64>()) };
                let qh1_lo1 = unsafe { std::ptr::read_unaligned(b1.add(168).cast::<u64>()) };
                let qh1_hi0 = unsafe { std::ptr::read_unaligned(b1.add(176).cast::<u64>()) };
                let qh1_hi1 = unsafe { std::ptr::read_unaligned(b1.add(184).cast::<u64>()) };

                let mut acc0 = _mm512_dpbusd_epi32(
                    zero512,
                    _mm512_or_si512(
                        _mm512_and_si512(ql0_0, m0f),
                        _mm512_maskz_set1_epi8(qh0_lo0, 0x10),
                    ),
                    a01,
                );
                let mut acc1 = _mm512_dpbusd_epi32(
                    zero512,
                    _mm512_or_si512(
                        _mm512_and_si512(ql1_0, m0f),
                        _mm512_maskz_set1_epi8(qh1_lo0, 0x10),
                    ),
                    a01,
                );
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql0_0), m0f),
                        _mm512_maskz_set1_epi8(qh0_hi0, 0x10),
                    ),
                    a45,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql1_0), m0f),
                        _mm512_maskz_set1_epi8(qh1_hi0, 0x10),
                    ),
                    a45,
                );
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    _mm512_or_si512(
                        _mm512_and_si512(ql0_1, m0f),
                        _mm512_maskz_set1_epi8(qh0_lo1, 0x10),
                    ),
                    a23,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    _mm512_or_si512(
                        _mm512_and_si512(ql1_1, m0f),
                        _mm512_maskz_set1_epi8(qh1_lo1, 0x10),
                    ),
                    a23,
                );
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql0_1), m0f),
                        _mm512_maskz_set1_epi8(qh0_hi1, 0x10),
                    ),
                    a67,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql1_1), m0f),
                        _mm512_maskz_set1_epi8(qh1_hi1, 0x10),
                    ),
                    a67,
                );

                let d0 = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc0),
                        _mm512_extracti64x4_epi64::<1>(acc0),
                    ),
                    bias_v,
                );
                let d1 = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc1),
                        _mm512_extracti64x4_epi64::<1>(acc1),
                    ),
                    bias_v,
                );
                let s0 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(b0.cast()) }, a_scale);
                let s1 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(b1.cast()) }, a_scale);
                sums0 = _mm256_add_ps(sums0, _mm256_mul_ps(_mm256_cvtepi32_ps(d0), s0));
                sums1 = _mm256_add_ps(sums1, _mm256_mul_ps(_mm256_cvtepi32_ps(d1), s1));
            }
        }
        DotFormat::Q4_0 => {
            for b in 0..blocks {
                let b0 = unsafe { p0.add(b * g_bytes) };
                let b1 = unsafe { p1.add(b * g_bytes) };
                let ap = unsafe { act_base.add(b * ACTIVATION_BYTES + 2) };
                let a_scale = _mm256_set1_ps(a_scales[b]);
                let bias_v = _mm256_set1_epi32(a_bias[b]);
                let a01 = unsafe { broadcast_a_pair(ap, 0, 1) };
                let a23 = unsafe { broadcast_a_pair(ap, 2, 3) };
                let a45 = unsafe { broadcast_a_pair(ap, 4, 5) };
                let a67 = unsafe { broadcast_a_pair(ap, 6, 7) };

                let ql0_0 = unsafe { _mm512_loadu_si512(b0.add(32).cast()) };
                let ql0_1 = unsafe { _mm512_loadu_si512(b0.add(96).cast()) };
                let ql1_0 = unsafe { _mm512_loadu_si512(b1.add(32).cast()) };
                let ql1_1 = unsafe { _mm512_loadu_si512(b1.add(96).cast()) };

                let mut acc0 = _mm512_dpbusd_epi32(zero512, _mm512_and_si512(ql0_0, m0f), a01);
                let mut acc1 = _mm512_dpbusd_epi32(zero512, _mm512_and_si512(ql1_0, m0f), a01);
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql0_0), m0f),
                    a45,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql1_0), m0f),
                    a45,
                );
                acc0 = _mm512_dpbusd_epi32(acc0, _mm512_and_si512(ql0_1, m0f), a23);
                acc1 = _mm512_dpbusd_epi32(acc1, _mm512_and_si512(ql1_1, m0f), a23);
                acc0 = _mm512_dpbusd_epi32(
                    acc0,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql0_1), m0f),
                    a67,
                );
                acc1 = _mm512_dpbusd_epi32(
                    acc1,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql1_1), m0f),
                    a67,
                );

                let d0 = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc0),
                        _mm512_extracti64x4_epi64::<1>(acc0),
                    ),
                    bias_v,
                );
                let d1 = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc1),
                        _mm512_extracti64x4_epi64::<1>(acc1),
                    ),
                    bias_v,
                );
                let s0 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(b0.cast()) }, a_scale);
                let s1 = _mm256_mul_ps(unsafe { _mm256_loadu_ps(b1.cast()) }, a_scale);
                sums0 = _mm256_add_ps(sums0, _mm256_mul_ps(_mm256_cvtepi32_ps(d0), s0));
                sums1 = _mm256_add_ps(sums1, _mm256_mul_ps(_mm256_cvtepi32_ps(d1), s1));
            }
        }
    }
    let mut out0 = [0.0f32; ROWS8];
    let mut out1 = [0.0f32; ROWS8];
    unsafe {
        _mm256_storeu_ps(out0.as_mut_ptr(), sums0);
        _mm256_storeu_ps(out1.as_mut_ptr(), sums1);
    }
    (out0, out1)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,f16c")]
pub(super) unsafe fn rows8_dot_vnni(
    format: DotFormat,
    group: &[u8],
    activations: &[u8],
) -> [f32; ROWS8] {
    let g_bytes = group_block_bytes(format);
    let mut sums = _mm256_setzero_ps();
    let zero512 = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let ones256 = _mm256_set1_epi8(1);
    let m0f = _mm512_set1_epi8(0x0f);
    match format {
        DotFormat::Q8_0 => {
            for (block, activation) in group
                .chunks_exact(g_bytes)
                .zip(activations.chunks_exact(ACTIVATION_BYTES))
            {
                let bp = block.as_ptr();
                let ap = unsafe { activation.as_ptr().add(2) };
                let a_scale = _mm256_set1_ps(unsafe { f16_scalar(activation) });
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                let a_sum = unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
                let mut acc = zero512;
                for p in 0..4 {
                    let a_pair = unsafe { broadcast_a_pair(ap, 2 * p, 2 * p + 1) };
                    let w_pair = unsafe { _mm512_loadu_si512(bp.add(32 + 64 * p).cast()) };
                    acc = _mm512_dpbusd_epi32(acc, w_pair, a_pair);
                }
                let dots = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc),
                        _mm512_extracti64x4_epi64::<1>(acc),
                    ),
                    _mm256_set1_epi32(a_sum << 7),
                );
                let scales = _mm256_mul_ps(w_scales, a_scale);
                sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
            }
        }
        DotFormat::Q5_0 => {
            for (block, activation) in group
                .chunks_exact(g_bytes)
                .zip(activations.chunks_exact(ACTIVATION_BYTES))
            {
                let bp = block.as_ptr();
                let ap = unsafe { activation.as_ptr().add(2) };
                let a_scale = _mm256_set1_ps(unsafe { f16_scalar(activation) });
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                let a_sum = unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
                let mut acc = zero512;
                for p in 0..2 {
                    let ql_pair = unsafe { _mm512_loadu_si512(bp.add(32 + 64 * p).cast()) };
                    let qh_lo =
                        unsafe { std::ptr::read_unaligned(bp.add(160 + 8 * p).cast::<u64>()) };
                    let qh_hi =
                        unsafe { std::ptr::read_unaligned(bp.add(176 + 8 * p).cast::<u64>()) };
                    let q_lo = _mm512_or_si512(
                        _mm512_and_si512(ql_pair, m0f),
                        _mm512_maskz_set1_epi8(qh_lo, 0x10),
                    );
                    let q_hi = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(ql_pair), m0f),
                        _mm512_maskz_set1_epi8(qh_hi, 0x10),
                    );
                    let a_lo = unsafe { broadcast_a_pair(ap, 2 * p, 2 * p + 1) };
                    let a_hi = unsafe { broadcast_a_pair(ap, 4 + 2 * p, 5 + 2 * p) };
                    acc = _mm512_dpbusd_epi32(acc, q_lo, a_lo);
                    acc = _mm512_dpbusd_epi32(acc, q_hi, a_hi);
                }
                let dots = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc),
                        _mm512_extracti64x4_epi64::<1>(acc),
                    ),
                    _mm256_set1_epi32(a_sum << 4),
                );
                let scales = _mm256_mul_ps(w_scales, a_scale);
                sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
            }
        }
        DotFormat::Q4_0 => {
            for (block, activation) in group
                .chunks_exact(g_bytes)
                .zip(activations.chunks_exact(ACTIVATION_BYTES))
            {
                let bp = block.as_ptr();
                let ap = unsafe { activation.as_ptr().add(2) };
                let a_scale = _mm256_set1_ps(unsafe { f16_scalar(activation) });
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                let a_sum = unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
                let mut acc = zero512;
                for p in 0..2 {
                    let ql_pair = unsafe { _mm512_loadu_si512(bp.add(32 + 64 * p).cast()) };
                    let q_lo = _mm512_and_si512(ql_pair, m0f);
                    let q_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(ql_pair), m0f);
                    let a_lo = unsafe { broadcast_a_pair(ap, 2 * p, 2 * p + 1) };
                    let a_hi = unsafe { broadcast_a_pair(ap, 4 + 2 * p, 5 + 2 * p) };
                    acc = _mm512_dpbusd_epi32(acc, q_lo, a_lo);
                    acc = _mm512_dpbusd_epi32(acc, q_hi, a_hi);
                }
                let dots = _mm256_sub_epi32(
                    _mm256_add_epi32(
                        _mm512_castsi512_si256(acc),
                        _mm512_extracti64x4_epi64::<1>(acc),
                    ),
                    _mm256_set1_epi32(a_sum << 3),
                );
                let scales = _mm256_mul_ps(w_scales, a_scale);
                sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
            }
        }
    }
    let mut out = [0.0f32; ROWS8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2,f16c")]
pub(super) unsafe fn rows8_gemm_vnni<const M: usize>(
    format: DotFormat,
    group: &[u8],
    activations: [&[u8]; M],
) -> [[f32; ROWS8]; M] {
    let g_bytes = group_block_bytes(format);
    let blocks = activations[0].len() / ACTIVATION_BYTES;
    let mut sums = [_mm256_setzero_ps(); M];
    let zero512 = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let ones256 = _mm256_set1_epi8(1);
    let m0f = _mm512_set1_epi8(0x0f);
    for block_idx in 0..blocks {
        let bp = unsafe { group.as_ptr().add(block_idx * g_bytes) };
        let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
        let a_off = block_idx * ACTIVATION_BYTES;
        match format {
            DotFormat::Q8_0 => {
                let w0 = unsafe { _mm512_loadu_si512(bp.add(32).cast()) };
                let w1 = unsafe { _mm512_loadu_si512(bp.add(96).cast()) };
                let w2 = unsafe { _mm512_loadu_si512(bp.add(160).cast()) };
                let w3 = unsafe { _mm512_loadu_si512(bp.add(224).cast()) };
                for r in 0..M {
                    let act = &activations[r][a_off..a_off + ACTIVATION_BYTES];
                    let ap = unsafe { act.as_ptr().add(2) };
                    let a_scale = _mm256_set1_ps(unsafe { f16_scalar(act) });
                    let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                    let a_sum =
                        unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
                    let mut acc =
                        _mm512_dpbusd_epi32(zero512, w0, unsafe { broadcast_a_pair(ap, 0, 1) });
                    acc = _mm512_dpbusd_epi32(acc, w1, unsafe { broadcast_a_pair(ap, 2, 3) });
                    acc = _mm512_dpbusd_epi32(acc, w2, unsafe { broadcast_a_pair(ap, 4, 5) });
                    acc = _mm512_dpbusd_epi32(acc, w3, unsafe { broadcast_a_pair(ap, 6, 7) });
                    let dots = _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(acc),
                            _mm512_extracti64x4_epi64::<1>(acc),
                        ),
                        _mm256_set1_epi32(a_sum << 7),
                    );
                    let scales = _mm256_mul_ps(w_scales, a_scale);
                    sums[r] =
                        _mm256_add_ps(sums[r], _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
                }
            }
            DotFormat::Q5_0 => {
                let ql0 = unsafe { _mm512_loadu_si512(bp.add(32).cast()) };
                let ql1 = unsafe { _mm512_loadu_si512(bp.add(96).cast()) };
                let qh_lo0 = unsafe { std::ptr::read_unaligned(bp.add(160).cast::<u64>()) };
                let qh_lo1 = unsafe { std::ptr::read_unaligned(bp.add(168).cast::<u64>()) };
                let qh_hi0 = unsafe { std::ptr::read_unaligned(bp.add(176).cast::<u64>()) };
                let qh_hi1 = unsafe { std::ptr::read_unaligned(bp.add(184).cast::<u64>()) };
                let q_lo0 = _mm512_or_si512(
                    _mm512_and_si512(ql0, m0f),
                    _mm512_maskz_set1_epi8(qh_lo0, 0x10),
                );
                let q_lo1 = _mm512_or_si512(
                    _mm512_and_si512(ql1, m0f),
                    _mm512_maskz_set1_epi8(qh_lo1, 0x10),
                );
                let q_hi0 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f),
                    _mm512_maskz_set1_epi8(qh_hi0, 0x10),
                );
                let q_hi1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f),
                    _mm512_maskz_set1_epi8(qh_hi1, 0x10),
                );
                for r in 0..M {
                    let act = &activations[r][a_off..a_off + ACTIVATION_BYTES];
                    let ap = unsafe { act.as_ptr().add(2) };
                    let a_scale = _mm256_set1_ps(unsafe { f16_scalar(act) });
                    let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                    let a_sum =
                        unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
                    let mut acc =
                        _mm512_dpbusd_epi32(zero512, q_lo0, unsafe { broadcast_a_pair(ap, 0, 1) });
                    acc = _mm512_dpbusd_epi32(acc, q_lo1, unsafe { broadcast_a_pair(ap, 2, 3) });
                    acc = _mm512_dpbusd_epi32(acc, q_hi0, unsafe { broadcast_a_pair(ap, 4, 5) });
                    acc = _mm512_dpbusd_epi32(acc, q_hi1, unsafe { broadcast_a_pair(ap, 6, 7) });
                    let dots = _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(acc),
                            _mm512_extracti64x4_epi64::<1>(acc),
                        ),
                        _mm256_set1_epi32(a_sum << 4),
                    );
                    let scales = _mm256_mul_ps(w_scales, a_scale);
                    sums[r] =
                        _mm256_add_ps(sums[r], _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
                }
            }
            DotFormat::Q4_0 => {
                let ql0 = unsafe { _mm512_loadu_si512(bp.add(32).cast()) };
                let ql1 = unsafe { _mm512_loadu_si512(bp.add(96).cast()) };
                let q_lo0 = _mm512_and_si512(ql0, m0f);
                let q_lo1 = _mm512_and_si512(ql1, m0f);
                let q_hi0 = _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f);
                let q_hi1 = _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f);
                for r in 0..M {
                    let act = &activations[r][a_off..a_off + ACTIVATION_BYTES];
                    let ap = unsafe { act.as_ptr().add(2) };
                    let a_scale = _mm256_set1_ps(unsafe { f16_scalar(act) });
                    let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                    let a_sum =
                        unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
                    let mut acc =
                        _mm512_dpbusd_epi32(zero512, q_lo0, unsafe { broadcast_a_pair(ap, 0, 1) });
                    acc = _mm512_dpbusd_epi32(acc, q_lo1, unsafe { broadcast_a_pair(ap, 2, 3) });
                    acc = _mm512_dpbusd_epi32(acc, q_hi0, unsafe { broadcast_a_pair(ap, 4, 5) });
                    acc = _mm512_dpbusd_epi32(acc, q_hi1, unsafe { broadcast_a_pair(ap, 6, 7) });
                    let dots = _mm256_sub_epi32(
                        _mm256_add_epi32(
                            _mm512_castsi512_si256(acc),
                            _mm512_extracti64x4_epi64::<1>(acc),
                        ),
                        _mm256_set1_epi32(a_sum << 3),
                    );
                    let scales = _mm256_mul_ps(w_scales, a_scale);
                    sums[r] =
                        _mm256_add_ps(sums[r], _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
                }
            }
        }
    }
    let mut out = [[0.0f32; ROWS8]; M];
    for r in 0..M {
        unsafe { _mm256_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
    }
    out
}

#[target_feature(enable = "avx2,f16c")]
pub(super) unsafe fn rows8_dot_avx2(
    format: DotFormat,
    group: &[u8],
    activations: &[u8],
) -> [f32; ROWS8] {
    let g_bytes = group_block_bytes(format);
    let mut sums = _mm256_setzero_ps();
    let zero = _mm256_setzero_si256();
    let ones16 = _mm256_set1_epi16(1);
    let ones_b = _mm256_set1_epi8(1);
    let sign_flip = _mm256_set1_epi8(i8::MIN);
    let m0f = _mm256_set1_epi8(0x0f);
    let byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let bit16 = _mm256_set1_epi8(0x10);
    for (block, activation) in group
        .chunks_exact(g_bytes)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
    {
        let bp = block.as_ptr();
        let ap = unsafe { activation.as_ptr().add(2) };
        let a_scale = _mm256_set1_ps(unsafe { f16_scalar(activation) });
        let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
        let mut acc = zero;
        let dots = match format {
            DotFormat::Q8_0 => {
                // Recover signed `w_i8 = w_u8 ^ 0x80` and compute exact
                // non-saturating `sign(w, w) * sign(a, w)` (`2 * 128 * 127
                // = 32,512 <= i16::MAX`), avoiding 16-bit `vpmaddubsw` saturation.
                // Precondition: activation bytes come from `quantize_activation_block_32`,
                // which clamps to `[-127, 127]` so `a == -128` cannot occur.
                for t in 0..8 {
                    let a_t = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(ap.add(4 * t).cast::<i32>())
                    });
                    let w_u8 = unsafe { _mm256_loadu_si256(bp.add(32 + 32 * t).cast()) };
                    let w_i8 = _mm256_xor_si256(w_u8, sign_flip);
                    let mag = _mm256_sign_epi8(w_i8, w_i8);
                    let signed_a = _mm256_sign_epi8(a_t, w_i8);
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(mag, signed_a), ones16),
                    );
                }
                acc
            }
            DotFormat::Q4_0 => {
                let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                let a_sum = unsafe {
                    hsum256_i32(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones_b, a_vec),
                        ones16,
                    ))
                };
                for t in 0..4 {
                    let ql = unsafe { _mm256_loadu_si256(bp.add(32 + 32 * t).cast()) };
                    let a_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(ap.add(4 * t).cast::<i32>())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(ap.add(16 + 4 * t).cast::<i32>())
                    });
                    let q_lo = _mm256_and_si256(ql, m0f);
                    let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(ql), m0f);
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, a_lo), ones16),
                    );
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, a_hi), ones16),
                    );
                }
                _mm256_sub_epi32(acc, _mm256_set1_epi32(a_sum << 3))
            }
            DotFormat::Q5_0 => {
                let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                let a_sum = unsafe {
                    hsum256_i32(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones_b, a_vec),
                        ones16,
                    ))
                };
                for t in 0..4 {
                    let ql = unsafe { _mm256_loadu_si256(bp.add(32 + 32 * t).cast()) };
                    let m_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(bp.add(160 + 4 * t).cast::<i32>())
                    });
                    let m_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(bp.add(176 + 4 * t).cast::<i32>())
                    });
                    let hi_lo = _mm256_and_si256(
                        _mm256_cmpeq_epi8(
                            _mm256_and_si256(_mm256_shuffle_epi8(m_lo, byte_sel), bit_mask),
                            bit_mask,
                        ),
                        bit16,
                    );
                    let hi_hi = _mm256_and_si256(
                        _mm256_cmpeq_epi8(
                            _mm256_and_si256(_mm256_shuffle_epi8(m_hi, byte_sel), bit_mask),
                            bit_mask,
                        ),
                        bit16,
                    );
                    let q_lo = _mm256_or_si256(_mm256_and_si256(ql, m0f), hi_lo);
                    let q_hi =
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(ql), m0f), hi_hi);
                    let a_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(ap.add(4 * t).cast::<i32>())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(ap.add(16 + 4 * t).cast::<i32>())
                    });
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, a_lo), ones16),
                    );
                    acc = _mm256_add_epi32(
                        acc,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, a_hi), ones16),
                    );
                }
                _mm256_sub_epi32(acc, _mm256_set1_epi32(a_sum << 4))
            }
        };
        let scales = _mm256_mul_ps(w_scales, a_scale);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; ROWS8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    out
}

/// 256-bit `vpdpbusd` `rows8` GEMM/GEMV for Intel client CPUs without AVX-512
/// (Alder Lake, Raptor Lake, Meteor Lake, Arrow Lake, Lunar Lake).
/// Parameterized on the `dpbusd` intrinsic so `#[cfg(test)]` also executes the
/// exact same source body on AVX-512 VNNI hosts that mask VEX `avxvnni`.
macro_rules! define_q8_0_vnni256 {
    ($fn_gemm:ident, $fn_m1:ident, $features:literal, $dpbusd:ident) => {
        #[target_feature(enable = $features)]
        pub(super) unsafe fn $fn_gemm<const M: usize>(
            format: DotFormat,
            group: &[u8],
            activations: [&[u8]; M],
        ) -> [[f32; ROWS8]; M] {
            let g_bytes = group_block_bytes(format);
            let blocks = activations[0].len() / ACTIVATION_BYTES;
            let mut sums = [_mm256_setzero_ps(); M];
            let zero = _mm256_setzero_si256();
            let ones_b = _mm256_set1_epi8(1);
            let m0f = _mm256_set1_epi8(0x0f);
            let byte_sel = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let bit16 = _mm256_set1_epi8(0x10);
            let g_ptr = group.as_ptr();
            for b in 0..blocks {
                let bp = unsafe { g_ptr.add(b * g_bytes) };
                let w_scales = unsafe { _mm256_loadu_ps(bp.cast()) };
                let a_off = b * ACTIVATION_BYTES;
                let a_scales: [__m256; M] = std::array::from_fn(|r| {
                    let act = &activations[r][a_off..a_off + ACTIVATION_BYTES];
                    _mm256_set1_ps(unsafe { f16_scalar(act) })
                });
                let a_sums: [i32; M] = std::array::from_fn(|r| {
                    let ap = unsafe { activations[r].as_ptr().add(a_off + 2) };
                    let a_vec = unsafe { _mm256_loadu_si256(ap.cast()) };
                    unsafe { hsum256_i32($dpbusd(zero, ones_b, a_vec)) }
                });
                let mut acc = [zero; M];
                let shift = match format {
                    DotFormat::Q8_0 => {
                        for t in 0..8 {
                            let w_u8 = unsafe { _mm256_loadu_si256(bp.add(32 + 32 * t).cast()) };
                            for r in 0..M {
                                let ap = unsafe { activations[r].as_ptr().add(a_off + 2 + 4 * t) };
                                let a_t = _mm256_set1_epi32(unsafe {
                                    std::ptr::read_unaligned(ap.cast())
                                });
                                acc[r] = $dpbusd(acc[r], w_u8, a_t);
                            }
                        }
                        7u32
                    }
                    DotFormat::Q4_0 => {
                        for t in 0..4 {
                            let ql = unsafe { _mm256_loadu_si256(bp.add(32 + 32 * t).cast()) };
                            let q_lo = _mm256_and_si256(ql, m0f);
                            let q_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(ql), m0f);
                            for r in 0..M {
                                let ap = unsafe { activations[r].as_ptr().add(a_off + 2) };
                                let a_lo = _mm256_set1_epi32(unsafe {
                                    std::ptr::read_unaligned(ap.add(4 * t).cast())
                                });
                                let a_hi = _mm256_set1_epi32(unsafe {
                                    std::ptr::read_unaligned(ap.add(16 + 4 * t).cast())
                                });
                                acc[r] = $dpbusd(acc[r], q_lo, a_lo);
                                acc[r] = $dpbusd(acc[r], q_hi, a_hi);
                            }
                        }
                        3u32
                    }
                    DotFormat::Q5_0 => {
                        for t in 0..4 {
                            let ql = unsafe { _mm256_loadu_si256(bp.add(32 + 32 * t).cast()) };
                            let m_lo = _mm256_set1_epi32(unsafe {
                                std::ptr::read_unaligned(bp.add(160 + 4 * t).cast::<i32>())
                            });
                            let m_hi = _mm256_set1_epi32(unsafe {
                                std::ptr::read_unaligned(bp.add(176 + 4 * t).cast::<i32>())
                            });
                            let hi_lo = _mm256_and_si256(
                                _mm256_cmpeq_epi8(
                                    _mm256_and_si256(_mm256_shuffle_epi8(m_lo, byte_sel), bit_mask),
                                    bit_mask,
                                ),
                                bit16,
                            );
                            let hi_hi = _mm256_and_si256(
                                _mm256_cmpeq_epi8(
                                    _mm256_and_si256(_mm256_shuffle_epi8(m_hi, byte_sel), bit_mask),
                                    bit_mask,
                                ),
                                bit16,
                            );
                            let q_lo = _mm256_or_si256(_mm256_and_si256(ql, m0f), hi_lo);
                            let q_hi = _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(ql), m0f),
                                hi_hi,
                            );
                            for r in 0..M {
                                let ap = unsafe { activations[r].as_ptr().add(a_off + 2) };
                                let a_lo = _mm256_set1_epi32(unsafe {
                                    std::ptr::read_unaligned(ap.add(4 * t).cast())
                                });
                                let a_hi = _mm256_set1_epi32(unsafe {
                                    std::ptr::read_unaligned(ap.add(16 + 4 * t).cast())
                                });
                                acc[r] = $dpbusd(acc[r], q_lo, a_lo);
                                acc[r] = $dpbusd(acc[r], q_hi, a_hi);
                            }
                        }
                        4u32
                    }
                };
                for r in 0..M {
                    let dots = _mm256_sub_epi32(acc[r], _mm256_set1_epi32(a_sums[r] << shift));
                    let scales = _mm256_mul_ps(w_scales, a_scales[r]);
                    sums[r] =
                        _mm256_add_ps(sums[r], _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
                }
            }
            let mut out = [[0.0f32; ROWS8]; M];
            for r in 0..M {
                unsafe { _mm256_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
            }
            out
        }

        #[target_feature(enable = $features)]
        pub(super) unsafe fn $fn_m1(
            format: DotFormat,
            group: &[u8],
            activations: &[u8],
        ) -> [f32; ROWS8] {
            unsafe { $fn_gemm::<1>(format, group, [activations])[0] }
        }
    };
}

define_q8_0_vnni256!(
    rows8_gemm_avx_vnni,
    rows8_dot_avx_vnni,
    "avx2,avxvnni,f16c",
    _mm256_dpbusd_avx_epi32
);
#[cfg(test)]
define_q8_0_vnni256!(
    rows8_gemm_evex256_test,
    rows8_dot_evex256_test,
    "avx512vl,avx512vnni,avx2,f16c",
    _mm256_dpbusd_epi32
);
