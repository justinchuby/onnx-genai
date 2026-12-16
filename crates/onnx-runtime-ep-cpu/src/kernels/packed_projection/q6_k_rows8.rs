//! Governed persistent `rows8` repacking and AVX-512/AVX2/scalar kernels for
//! explicit `activation_arithmetic='q8_k'` on `Q6_K` weights.
//!
//! Interleaves 8 output rows per 256-element super-block into `1696` bytes
//! (`+0.95%` over raw `8 * 210 = 1680` bytes): `d: [f32; 8]` (32 B),
//! `scales: [[i8; 8]; 16]` (128 B), 4-byte-interleaved `ql` (1024 B), and
//! 4-byte-interleaved `qh` (512 B). AVX-512 VNNI processes 16 output rows per
//! pass (`rows16`) with 512-bit `vpdpbusd` and zero horizontal reductions,
//! producing bit-identical (0 ULP) outputs to [`super::q8_k::q6_k_row_scalar`].
use super::error;
use super::q8_k::{ACTIVATION_BYTES, QK_K, ROWS8};
use onnx_runtime_ep_api::Result;

const Q6_K_BYTES: usize = 210;
const QL_OFFSET: usize = 160;
const QH_OFFSET: usize = 1184;

/// `d: [f32; 8]` (32 B) + `scales: [[i8; 8]; 16]` (128 B) +
/// 4-byte-interleaved `ql` (1024 B) + 4-byte-interleaved `qh` (512 B).
pub(super) const Q6_K_ROWS8_BYTES: usize = 32 + 128 + 1024 + 512;

#[cfg(target_arch = "x86_64")]
pub(super) const GEMM_ROWS4: usize = 4;
#[cfg(target_arch = "x86_64")]
pub(super) const GEMM_ROWS8: usize = 8;

/// Repacked byte count for `floor(N / 8) * 8` leading `Q6_K` rows; `None` when
/// `N < 8` or `K == 0` or dimensions overflow.
pub(super) fn q6_k_rows8_bytes(k: usize, n: usize) -> Option<usize> {
    if n < ROWS8 || k == 0 {
        return None;
    }
    (n / ROWS8)
        .checked_mul(k.div_ceil(QK_K))?
        .checked_mul(Q6_K_ROWS8_BYTES)
}

#[inline]
fn f16_le(bytes: &[u8], off: usize) -> f32 {
    half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

#[inline]
fn repack_one_group(packed: &[u8], row_stride: usize, group_index: usize, group_out: &mut [u8]) {
    for (block, out) in group_out.chunks_exact_mut(Q6_K_ROWS8_BYTES).enumerate() {
        for lane in 0..ROWS8 {
            let row = group_index * ROWS8 + lane;
            let w = &packed[row * row_stride + block * Q6_K_BYTES..][..Q6_K_BYTES];
            out[4 * lane..4 * lane + 4].copy_from_slice(&f16_le(w, 208).to_le_bytes());
            for sb in 0..16 {
                out[32 + 8 * sb + lane] = w[192 + sb];
            }
            for half in 0..2 {
                for side in 0..2 {
                    let ql_src_base = 64 * half + 32 * side;
                    for t in 0..8 {
                        let dst = QL_OFFSET + ((half * 2 + side) * 8 + t) * 32 + 4 * lane;
                        out[dst..dst + 4]
                            .copy_from_slice(&w[ql_src_base + 4 * t..ql_src_base + 4 * t + 4]);
                    }
                }
                let qh_src_base = 128 + 32 * half;
                for t in 0..8 {
                    let dst = QH_OFFSET + (half * 8 + t) * 32 + 4 * lane;
                    out[dst..dst + 4]
                        .copy_from_slice(&w[qh_src_base + 4 * t..qh_src_base + 4 * t + 4]);
                }
            }
        }
    }
}

/// One-time governed repack of `Q6_K` rows into 8-row interleaved groups.
/// Parallelized across groups when `N / 8 >= 16`.
pub(super) fn repack_q6_k_rows8(
    packed: &[u8],
    k: usize,
    n: usize,
    target: &mut [u8],
) -> Result<()> {
    let blocks = k.div_ceil(QK_K);
    let row_stride = blocks.checked_mul(Q6_K_BYTES);
    if row_stride.and_then(|s| s.checked_mul(n)) != Some(packed.len())
        || q6_k_rows8_bytes(k, n) != Some(target.len())
    {
        return Err(error(format!(
            "q8_k Q6_K rows8 repack storage does not match K={k}, N={n}: packed {} bytes, target {} bytes; supply the exact Q6_K weight and q6_k_rows8_bytes target",
            packed.len(),
            target.len()
        )));
    }
    let row_stride = blocks * Q6_K_BYTES;
    let num_groups = n / ROWS8;
    let group_stride = blocks * Q6_K_ROWS8_BYTES;
    if num_groups >= 16
        && crate::kernels::decoded_projection::active_projection_pool_width() > 1
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        #[derive(Clone, Copy)]
        struct SendMutU8(*mut u8);
        // SAFETY: each group writes strictly disjoint `[g * group_stride..(g + 1) * group_stride]`.
        unsafe impl Send for SendMutU8 {}
        unsafe impl Sync for SendMutU8 {}

        let dst_base = SendMutU8(target.as_mut_ptr());
        let grain = (num_groups / 32).max(1);
        crate::task_runtime::for_each_range(num_groups, grain, |start, end| {
            let p = dst_base;
            for g in start..end {
                // SAFETY: `g < num_groups` and ranges are disjoint across tasks.
                let group_out = unsafe {
                    std::slice::from_raw_parts_mut(p.0.add(g * group_stride), group_stride)
                };
                repack_one_group(packed, row_stride, g, group_out);
            }
        });
    } else {
        for (g, group_out) in target.chunks_exact_mut(group_stride).enumerate() {
            repack_one_group(packed, row_stride, g, group_out);
        }
    }
    Ok(())
}

#[inline(always)]
fn read_f32_le(block: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
}

#[inline(always)]
fn act_scale(activation: &[u8]) -> f32 {
    read_f32_le(activation, 0)
}

#[inline(always)]
fn act_bsum(activation: &[u8], sb: usize) -> i32 {
    let off = 4 + QK_K + 2 * sb;
    i32::from(i16::from_le_bytes([activation[off], activation[off + 1]]))
}

/// Scalar reference over one repacked `Q6_K rows8` group, bit-identical to
/// [`super::q8_k::q6_k_row_scalar`].
pub(super) fn q6_k_rows8_scalar(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let mut sums = [0.0f32; ROWS8];
    for (block, activation) in group
        .chunks_exact(Q6_K_ROWS8_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
    {
        let a_d = act_scale(activation);
        let codes = &activation[4..4 + QK_K];
        let mut scaled = [0i32; ROWS8];
        for half in 0..2 {
            for g in 0..2 {
                let mut d0 = [0i32; ROWS8];
                let mut d1 = [0i32; ROWS8];
                let mut d2 = [0i32; ROWS8];
                let mut d3 = [0i32; ROWS8];
                for t_in_g in 0..4 {
                    let t = 4 * g + t_in_g;
                    let ql0_off = QL_OFFSET + (half * 2 * 8 + t) * 32;
                    let ql1_off = QL_OFFSET + ((half * 2 + 1) * 8 + t) * 32;
                    let qh_off = QH_OFFSET + (half * 8 + t) * 32;
                    let a0 = &codes[128 * half + 4 * t..][..4];
                    let a1 = &codes[128 * half + 32 + 4 * t..][..4];
                    let a2 = &codes[128 * half + 64 + 4 * t..][..4];
                    let a3 = &codes[128 * half + 96 + 4 * t..][..4];
                    for lane in 0..ROWS8 {
                        let l0 = &block[ql0_off + 4 * lane..][..4];
                        let l1 = &block[ql1_off + 4 * lane..][..4];
                        let h = &block[qh_off + 4 * lane..][..4];
                        for j in 0..4 {
                            let q0 = i32::from((l0[j] & 15) | ((h[j] & 3) << 4));
                            let q1 = i32::from((l1[j] & 15) | (((h[j] >> 2) & 3) << 4));
                            let q2 = i32::from((l0[j] >> 4) | (((h[j] >> 4) & 3) << 4));
                            let q3 = i32::from((l1[j] >> 4) | (((h[j] >> 6) & 3) << 4));
                            d0[lane] += q0 * i32::from(a0[j] as i8);
                            d1[lane] += q1 * i32::from(a1[j] as i8);
                            d2[lane] += q2 * i32::from(a2[j] as i8);
                            d3[lane] += q3 * i32::from(a3[j] as i8);
                        }
                    }
                }
                let sb0 = 8 * half + g;
                let sb1 = 8 * half + 2 + g;
                let sb2 = 8 * half + 4 + g;
                let sb3 = 8 * half + 6 + g;
                let b0 = act_bsum(activation, sb0) << 5;
                let b1 = act_bsum(activation, sb1) << 5;
                let b2 = act_bsum(activation, sb2) << 5;
                let b3 = act_bsum(activation, sb3) << 5;
                for lane in 0..ROWS8 {
                    let s0 = i32::from(block[32 + 8 * sb0 + lane] as i8);
                    let s1 = i32::from(block[32 + 8 * sb1 + lane] as i8);
                    let s2 = i32::from(block[32 + 8 * sb2 + lane] as i8);
                    let s3 = i32::from(block[32 + 8 * sb3 + lane] as i8);
                    scaled[lane] += s0 * (d0[lane] - b0)
                        + s1 * (d1[lane] - b1)
                        + s2 * (d2[lane] - b2)
                        + s3 * (d3[lane] - b3);
                }
            }
        }
        for lane in 0..ROWS8 {
            sums[lane] += (a_d * read_f32_le(block, 4 * lane)) * scaled[lane] as f32;
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    pub(super) fn has_avx512_vnni() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
    }

    #[inline]
    pub(super) fn has_avx2() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
    unsafe fn broadcast_a_pair(codes_ptr: *const u8, off: usize) -> __m512i {
        let lo = unsafe { std::ptr::read_unaligned(codes_ptr.add(off).cast::<i32>()) };
        let hi = unsafe { std::ptr::read_unaligned(codes_ptr.add(off + 4).cast::<i32>()) };
        _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi32(lo)),
            _mm256_set1_epi32(hi),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
    unsafe fn fold_subblock_scaled(
        acc: __m512i,
        scales_ptr: *const u8,
        sb: usize,
        bsum: i32,
    ) -> __m256i {
        let sum = _mm256_add_epi32(
            _mm512_castsi512_si256(acc),
            _mm512_extracti64x4_epi64::<1>(acc),
        );
        let centered = _mm256_sub_epi32(sum, _mm256_set1_epi32(bsum << 5));
        let sc = _mm256_cvtepi8_epi32(unsafe { _mm_loadl_epi64(scales_ptr.add(8 * sb).cast()) });
        _mm256_mullo_epi32(centered, sc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
    pub(super) unsafe fn q6_k_rows8_dot_vnni(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        let mut sums = _mm256_setzero_ps();
        let zero512 = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let m0f = _mm512_set1_epi8(0x0f);
        let m03 = _mm512_set1_epi8(0x03);
        let blocks = activations.len() / ACTIVATION_BYTES;
        let g_ptr = group.as_ptr();
        let act_base = activations.as_ptr();
        for b in 0..blocks {
            let bp = unsafe { g_ptr.add(b * Q6_K_ROWS8_BYTES) };
            let act = unsafe {
                std::slice::from_raw_parts(act_base.add(b * ACTIVATION_BYTES), ACTIVATION_BYTES)
            };
            if b + 1 < blocks {
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(Q6_K_ROWS8_BYTES).cast());
                    _mm_prefetch::<_MM_HINT_T0>(bp.add(Q6_K_ROWS8_BYTES + 256).cast());
                }
            }
            let codes_ptr = unsafe { act.as_ptr().add(4) };
            let scales_ptr = unsafe { bp.add(32) };
            let mut scaled = zero256;
            for half in 0..2 {
                for g in 0..2 {
                    let mut d0 = zero512;
                    let mut d1 = zero512;
                    let mut d2 = zero512;
                    let mut d3 = zero512;
                    for p in 0..2 {
                        let t = 4 * g + 2 * p;
                        let ql0 = unsafe {
                            _mm512_loadu_si512(bp.add(QL_OFFSET + (half * 2 * 8 + t) * 32).cast())
                        };
                        let ql1 = unsafe {
                            _mm512_loadu_si512(
                                bp.add(QL_OFFSET + ((half * 2 + 1) * 8 + t) * 32).cast(),
                            )
                        };
                        let qh = unsafe {
                            _mm512_loadu_si512(bp.add(QH_OFFSET + (half * 8 + t) * 32).cast())
                        };
                        let h0 = _mm512_slli_epi16::<4>(_mm512_and_si512(qh, m03));
                        let h1 = _mm512_slli_epi16::<4>(_mm512_and_si512(
                            _mm512_srli_epi16::<2>(qh),
                            m03,
                        ));
                        let h2 = _mm512_slli_epi16::<4>(_mm512_and_si512(
                            _mm512_srli_epi16::<4>(qh),
                            m03,
                        ));
                        let h3 = _mm512_slli_epi16::<4>(_mm512_and_si512(
                            _mm512_srli_epi16::<6>(qh),
                            m03,
                        ));
                        let q0 = _mm512_or_si512(_mm512_and_si512(ql0, m0f), h0);
                        let q1 = _mm512_or_si512(_mm512_and_si512(ql1, m0f), h1);
                        let q2 =
                            _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f), h2);
                        let q3 =
                            _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f), h3);
                        let a_off = 128 * half + 4 * t;
                        d0 = _mm512_dpbusd_epi32(d0, q0, unsafe {
                            broadcast_a_pair(codes_ptr, a_off)
                        });
                        d1 = _mm512_dpbusd_epi32(d1, q1, unsafe {
                            broadcast_a_pair(codes_ptr, a_off + 32)
                        });
                        d2 = _mm512_dpbusd_epi32(d2, q2, unsafe {
                            broadcast_a_pair(codes_ptr, a_off + 64)
                        });
                        d3 = _mm512_dpbusd_epi32(d3, q3, unsafe {
                            broadcast_a_pair(codes_ptr, a_off + 96)
                        });
                    }
                    let sb0 = 8 * half + g;
                    let sb1 = 8 * half + 2 + g;
                    let sb2 = 8 * half + 4 + g;
                    let sb3 = 8 * half + 6 + g;
                    let s0 =
                        unsafe { fold_subblock_scaled(d0, scales_ptr, sb0, act_bsum(act, sb0)) };
                    let s1 =
                        unsafe { fold_subblock_scaled(d1, scales_ptr, sb1, act_bsum(act, sb1)) };
                    let s2 =
                        unsafe { fold_subblock_scaled(d2, scales_ptr, sb2, act_bsum(act, sb2)) };
                    let s3 =
                        unsafe { fold_subblock_scaled(d3, scales_ptr, sb3, act_bsum(act, sb3)) };
                    scaled = _mm256_add_epi32(
                        scaled,
                        _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                    );
                }
            }
            let d = _mm256_mul_ps(_mm256_set1_ps(act_scale(act)), unsafe {
                _mm256_loadu_ps(bp.cast())
            });
            sums = _mm256_add_ps(sums, _mm256_mul_ps(d, _mm256_cvtepi32_ps(scaled)));
        }
        let mut out = [0.0f32; ROWS8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
        out
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
    pub(super) unsafe fn q6_k_rows16_dot_vnni(
        g0: &[u8],
        g1: &[u8],
        activations: &[u8],
    ) -> ([f32; ROWS8], [f32; ROWS8]) {
        let mut sums0 = _mm256_setzero_ps();
        let mut sums1 = _mm256_setzero_ps();
        let zero512 = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let m0f = _mm512_set1_epi8(0x0f);
        let m03 = _mm512_set1_epi8(0x03);
        let blocks = activations.len() / ACTIVATION_BYTES;
        let p0 = g0.as_ptr();
        let p1 = g1.as_ptr();
        let act_base = activations.as_ptr();
        for b in 0..blocks {
            let bp0 = unsafe { p0.add(b * Q6_K_ROWS8_BYTES) };
            let bp1 = unsafe { p1.add(b * Q6_K_ROWS8_BYTES) };
            let act = unsafe {
                std::slice::from_raw_parts(act_base.add(b * ACTIVATION_BYTES), ACTIVATION_BYTES)
            };
            if b + 1 < blocks {
                unsafe {
                    _mm_prefetch::<_MM_HINT_T0>(bp0.add(Q6_K_ROWS8_BYTES).cast());
                    _mm_prefetch::<_MM_HINT_T0>(bp1.add(Q6_K_ROWS8_BYTES).cast());
                }
            }
            let codes_ptr = unsafe { act.as_ptr().add(4) };
            let sc0_ptr = unsafe { bp0.add(32) };
            let sc1_ptr = unsafe { bp1.add(32) };
            let mut scaled0 = zero256;
            let mut scaled1 = zero256;
            for half in 0..2 {
                for g in 0..2 {
                    let mut d0_0 = zero512;
                    let mut d0_1 = zero512;
                    let mut d0_2 = zero512;
                    let mut d0_3 = zero512;
                    let mut d1_0 = zero512;
                    let mut d1_1 = zero512;
                    let mut d1_2 = zero512;
                    let mut d1_3 = zero512;
                    for p in 0..2 {
                        let t = 4 * g + 2 * p;
                        let a_off = 128 * half + 4 * t;
                        let a0 = unsafe { broadcast_a_pair(codes_ptr, a_off) };
                        let a1 = unsafe { broadcast_a_pair(codes_ptr, a_off + 32) };
                        let a2 = unsafe { broadcast_a_pair(codes_ptr, a_off + 64) };
                        let a3 = unsafe { broadcast_a_pair(codes_ptr, a_off + 96) };

                        let ql0_off = QL_OFFSET + (half * 2 * 8 + t) * 32;
                        let ql1_off = QL_OFFSET + ((half * 2 + 1) * 8 + t) * 32;
                        let qh_off = QH_OFFSET + (half * 8 + t) * 32;

                        // Group 0
                        let ql0 = unsafe { _mm512_loadu_si512(bp0.add(ql0_off).cast()) };
                        let ql1 = unsafe { _mm512_loadu_si512(bp0.add(ql1_off).cast()) };
                        let qh = unsafe { _mm512_loadu_si512(bp0.add(qh_off).cast()) };
                        let q0 = _mm512_or_si512(
                            _mm512_and_si512(ql0, m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(qh, m03)),
                        );
                        let q1 = _mm512_or_si512(
                            _mm512_and_si512(ql1, m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<2>(qh),
                                m03,
                            )),
                        );
                        let q2 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<4>(qh),
                                m03,
                            )),
                        );
                        let q3 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<6>(qh),
                                m03,
                            )),
                        );
                        d0_0 = _mm512_dpbusd_epi32(d0_0, q0, a0);
                        d0_1 = _mm512_dpbusd_epi32(d0_1, q1, a1);
                        d0_2 = _mm512_dpbusd_epi32(d0_2, q2, a2);
                        d0_3 = _mm512_dpbusd_epi32(d0_3, q3, a3);

                        // Group 1
                        let ql0 = unsafe { _mm512_loadu_si512(bp1.add(ql0_off).cast()) };
                        let ql1 = unsafe { _mm512_loadu_si512(bp1.add(ql1_off).cast()) };
                        let qh = unsafe { _mm512_loadu_si512(bp1.add(qh_off).cast()) };
                        let q0 = _mm512_or_si512(
                            _mm512_and_si512(ql0, m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(qh, m03)),
                        );
                        let q1 = _mm512_or_si512(
                            _mm512_and_si512(ql1, m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<2>(qh),
                                m03,
                            )),
                        );
                        let q2 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<4>(qh),
                                m03,
                            )),
                        );
                        let q3 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<6>(qh),
                                m03,
                            )),
                        );
                        d1_0 = _mm512_dpbusd_epi32(d1_0, q0, a0);
                        d1_1 = _mm512_dpbusd_epi32(d1_1, q1, a1);
                        d1_2 = _mm512_dpbusd_epi32(d1_2, q2, a2);
                        d1_3 = _mm512_dpbusd_epi32(d1_3, q3, a3);
                    }
                    let sb0 = 8 * half + g;
                    let sb1 = 8 * half + 2 + g;
                    let sb2 = 8 * half + 4 + g;
                    let sb3 = 8 * half + 6 + g;
                    let b0 = act_bsum(act, sb0);
                    let b1 = act_bsum(act, sb1);
                    let b2 = act_bsum(act, sb2);
                    let b3 = act_bsum(act, sb3);

                    let s0 = unsafe { fold_subblock_scaled(d0_0, sc0_ptr, sb0, b0) };
                    let s1 = unsafe { fold_subblock_scaled(d0_1, sc0_ptr, sb1, b1) };
                    let s2 = unsafe { fold_subblock_scaled(d0_2, sc0_ptr, sb2, b2) };
                    let s3 = unsafe { fold_subblock_scaled(d0_3, sc0_ptr, sb3, b3) };
                    scaled0 = _mm256_add_epi32(
                        scaled0,
                        _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                    );

                    let s0 = unsafe { fold_subblock_scaled(d1_0, sc1_ptr, sb0, b0) };
                    let s1 = unsafe { fold_subblock_scaled(d1_1, sc1_ptr, sb1, b1) };
                    let s2 = unsafe { fold_subblock_scaled(d1_2, sc1_ptr, sb2, b2) };
                    let s3 = unsafe { fold_subblock_scaled(d1_3, sc1_ptr, sb3, b3) };
                    scaled1 = _mm256_add_epi32(
                        scaled1,
                        _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                    );
                }
            }
            let a_d = _mm256_set1_ps(act_scale(act));
            let d0 = _mm256_mul_ps(a_d, unsafe { _mm256_loadu_ps(bp0.cast()) });
            let d1 = _mm256_mul_ps(a_d, unsafe { _mm256_loadu_ps(bp1.cast()) });
            sums0 = _mm256_add_ps(sums0, _mm256_mul_ps(d0, _mm256_cvtepi32_ps(scaled0)));
            sums1 = _mm256_add_ps(sums1, _mm256_mul_ps(d1, _mm256_cvtepi32_ps(scaled1)));
        }
        let mut out0 = [0.0f32; ROWS8];
        let mut out1 = [0.0f32; ROWS8];
        unsafe {
            _mm256_storeu_ps(out0.as_mut_ptr(), sums0);
            _mm256_storeu_ps(out1.as_mut_ptr(), sums1);
        }
        (out0, out1)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
    pub(super) unsafe fn q6_k_rows8_gemm_vnni<const M: usize>(
        group: &[u8],
        activations: [&[u8]; M],
    ) -> [[f32; ROWS8]; M] {
        let blocks = activations[0].len() / ACTIVATION_BYTES;
        let mut sums = [_mm256_setzero_ps(); M];
        let zero512 = _mm512_setzero_si512();
        let zero256 = _mm256_setzero_si256();
        let m0f = _mm512_set1_epi8(0x0f);
        let m03 = _mm512_set1_epi8(0x03);
        let g_ptr = group.as_ptr();
        for b in 0..blocks {
            let bp = unsafe { g_ptr.add(b * Q6_K_ROWS8_BYTES) };
            let scales_ptr = unsafe { bp.add(32) };
            let w_d = unsafe { _mm256_loadu_ps(bp.cast()) };
            let a_off_block = b * ACTIVATION_BYTES;
            let mut scaled = [zero256; M];
            for half in 0..2 {
                for g in 0..2 {
                    let mut d0 = [zero512; M];
                    let mut d1 = [zero512; M];
                    let mut d2 = [zero512; M];
                    let mut d3 = [zero512; M];
                    for p in 0..2 {
                        let t = 4 * g + 2 * p;
                        let ql0 = unsafe {
                            _mm512_loadu_si512(bp.add(QL_OFFSET + (half * 2 * 8 + t) * 32).cast())
                        };
                        let ql1 = unsafe {
                            _mm512_loadu_si512(
                                bp.add(QL_OFFSET + ((half * 2 + 1) * 8 + t) * 32).cast(),
                            )
                        };
                        let qh = unsafe {
                            _mm512_loadu_si512(bp.add(QH_OFFSET + (half * 8 + t) * 32).cast())
                        };
                        let q0 = _mm512_or_si512(
                            _mm512_and_si512(ql0, m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(qh, m03)),
                        );
                        let q1 = _mm512_or_si512(
                            _mm512_and_si512(ql1, m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<2>(qh),
                                m03,
                            )),
                        );
                        let q2 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql0), m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<4>(qh),
                                m03,
                            )),
                        );
                        let q3 = _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16::<4>(ql1), m0f),
                            _mm512_slli_epi16::<4>(_mm512_and_si512(
                                _mm512_srli_epi16::<6>(qh),
                                m03,
                            )),
                        );
                        let a_off = 128 * half + 4 * t;
                        for r in 0..M {
                            let codes_ptr = unsafe { activations[r].as_ptr().add(a_off_block + 4) };
                            d0[r] = _mm512_dpbusd_epi32(d0[r], q0, unsafe {
                                broadcast_a_pair(codes_ptr, a_off)
                            });
                            d1[r] = _mm512_dpbusd_epi32(d1[r], q1, unsafe {
                                broadcast_a_pair(codes_ptr, a_off + 32)
                            });
                            d2[r] = _mm512_dpbusd_epi32(d2[r], q2, unsafe {
                                broadcast_a_pair(codes_ptr, a_off + 64)
                            });
                            d3[r] = _mm512_dpbusd_epi32(d3[r], q3, unsafe {
                                broadcast_a_pair(codes_ptr, a_off + 96)
                            });
                        }
                    }
                    let sb0 = 8 * half + g;
                    let sb1 = 8 * half + 2 + g;
                    let sb2 = 8 * half + 4 + g;
                    let sb3 = 8 * half + 6 + g;
                    for r in 0..M {
                        let act = &activations[r][a_off_block..a_off_block + ACTIVATION_BYTES];
                        let s0 = unsafe {
                            fold_subblock_scaled(d0[r], scales_ptr, sb0, act_bsum(act, sb0))
                        };
                        let s1 = unsafe {
                            fold_subblock_scaled(d1[r], scales_ptr, sb1, act_bsum(act, sb1))
                        };
                        let s2 = unsafe {
                            fold_subblock_scaled(d2[r], scales_ptr, sb2, act_bsum(act, sb2))
                        };
                        let s3 = unsafe {
                            fold_subblock_scaled(d3[r], scales_ptr, sb3, act_bsum(act, sb3))
                        };
                        scaled[r] = _mm256_add_epi32(
                            scaled[r],
                            _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                        );
                    }
                }
            }
            for r in 0..M {
                let act = &activations[r][a_off_block..a_off_block + ACTIVATION_BYTES];
                let d = _mm256_mul_ps(_mm256_set1_ps(act_scale(act)), w_d);
                sums[r] = _mm256_add_ps(sums[r], _mm256_mul_ps(d, _mm256_cvtepi32_ps(scaled[r])));
            }
        }
        let mut out = [[0.0f32; ROWS8]; M];
        for r in 0..M {
            unsafe { _mm256_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
        }
        out
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q6_k_rows8_dot_avx2(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        let mut sums = _mm256_setzero_ps();
        let zero = _mm256_setzero_si256();
        let ones16 = _mm256_set1_epi16(1);
        let m0f = _mm256_set1_epi8(0x0f);
        let m03 = _mm256_set1_epi8(0x03);
        for (block, act) in group
            .chunks_exact(Q6_K_ROWS8_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let bp = block.as_ptr();
            let codes_ptr = unsafe { act.as_ptr().add(4) };
            let scales_ptr = unsafe { bp.add(32) };
            let mut scaled = zero;
            for half in 0..2 {
                for g in 0..2 {
                    let mut d0 = zero;
                    let mut d1 = zero;
                    let mut d2 = zero;
                    let mut d3 = zero;
                    for t_in_g in 0..4 {
                        let t = 4 * g + t_in_g;
                        let ql0 = unsafe {
                            _mm256_loadu_si256(bp.add(QL_OFFSET + (half * 2 * 8 + t) * 32).cast())
                        };
                        let ql1 = unsafe {
                            _mm256_loadu_si256(
                                bp.add(QL_OFFSET + ((half * 2 + 1) * 8 + t) * 32).cast(),
                            )
                        };
                        let qh = unsafe {
                            _mm256_loadu_si256(bp.add(QH_OFFSET + (half * 8 + t) * 32).cast())
                        };
                        let q0 = _mm256_or_si256(
                            _mm256_and_si256(ql0, m0f),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(qh, m03)),
                        );
                        let q1 = _mm256_or_si256(
                            _mm256_and_si256(ql1, m0f),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<2>(qh),
                                m03,
                            )),
                        );
                        let q2 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), m0f),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<4>(qh),
                                m03,
                            )),
                        );
                        let q3 = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), m0f),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<6>(qh),
                                m03,
                            )),
                        );
                        let a_off = 128 * half + 4 * t;
                        let a0 = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(codes_ptr.add(a_off).cast::<i32>())
                        });
                        let a1 = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(codes_ptr.add(a_off + 32).cast::<i32>())
                        });
                        let a2 = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(codes_ptr.add(a_off + 64).cast::<i32>())
                        });
                        let a3 = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(codes_ptr.add(a_off + 96).cast::<i32>())
                        });
                        d0 = _mm256_add_epi32(
                            d0,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q0, a0), ones16),
                        );
                        d1 = _mm256_add_epi32(
                            d1,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q1, a1), ones16),
                        );
                        d2 = _mm256_add_epi32(
                            d2,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q2, a2), ones16),
                        );
                        d3 = _mm256_add_epi32(
                            d3,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(q3, a3), ones16),
                        );
                    }
                    let sb0 = 8 * half + g;
                    let sb1 = 8 * half + 2 + g;
                    let sb2 = 8 * half + 4 + g;
                    let sb3 = 8 * half + 6 + g;
                    let sc0 = _mm256_cvtepi8_epi32(unsafe {
                        _mm_loadl_epi64(scales_ptr.add(8 * sb0).cast())
                    });
                    let sc1 = _mm256_cvtepi8_epi32(unsafe {
                        _mm_loadl_epi64(scales_ptr.add(8 * sb1).cast())
                    });
                    let sc2 = _mm256_cvtepi8_epi32(unsafe {
                        _mm_loadl_epi64(scales_ptr.add(8 * sb2).cast())
                    });
                    let sc3 = _mm256_cvtepi8_epi32(unsafe {
                        _mm_loadl_epi64(scales_ptr.add(8 * sb3).cast())
                    });
                    let s0 = _mm256_mullo_epi32(
                        _mm256_sub_epi32(d0, _mm256_set1_epi32(act_bsum(act, sb0) << 5)),
                        sc0,
                    );
                    let s1 = _mm256_mullo_epi32(
                        _mm256_sub_epi32(d1, _mm256_set1_epi32(act_bsum(act, sb1) << 5)),
                        sc1,
                    );
                    let s2 = _mm256_mullo_epi32(
                        _mm256_sub_epi32(d2, _mm256_set1_epi32(act_bsum(act, sb2) << 5)),
                        sc2,
                    );
                    let s3 = _mm256_mullo_epi32(
                        _mm256_sub_epi32(d3, _mm256_set1_epi32(act_bsum(act, sb3) << 5)),
                        sc3,
                    );
                    scaled = _mm256_add_epi32(
                        scaled,
                        _mm256_add_epi32(_mm256_add_epi32(s0, s1), _mm256_add_epi32(s2, s3)),
                    );
                }
            }
            let d = _mm256_mul_ps(_mm256_set1_ps(act_scale(act)), unsafe {
                _mm256_loadu_ps(bp.cast())
            });
            sums = _mm256_add_ps(sums, _mm256_mul_ps(d, _mm256_cvtepi32_ps(scaled)));
        }
        let mut out = [0.0f32; ROWS8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
        out
    }
}

/// Evaluate `features` over `rows` quantized `q8_k` activations using a
/// governed `Q6_K rows8` repack for aligned 8-row groups and
/// `IntegerRowDot::strip` for any tail features.
#[allow(clippy::too_many_arguments)]
pub(super) fn strip_rows8(
    dot: super::IntegerRowDot,
    packed: &[u8],
    rows8: &[u8],
    row_bytes: usize,
    n: usize,
    activations: &[u8],
    activation_stride: usize,
    rows: usize,
    features: std::ops::Range<usize>,
    mut emit: impl FnMut(usize, usize, f32),
) -> Result<()> {
    let blocks = activation_stride / ACTIVATION_BYTES;
    let group_stride = blocks * Q6_K_ROWS8_BYTES;
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || (n / ROWS8).checked_mul(group_stride) != Some(rows8.len())
        || features.end > n
    {
        return Err(error(format!(
            "q8_k Q6_K rows8 strip requires {}-byte repack for N={n}, features {features:?}; got {} repacked bytes with activation stride {activation_stride}",
            (n / ROWS8).saturating_mul(group_stride),
            rows8.len()
        )));
    }
    let grouped = n / ROWS8 * ROWS8;
    let activation =
        |row: usize| &activations[row * activation_stride..(row + 1) * activation_stride];
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = simd::has_avx512_vnni();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = !use_avx512 && simd::has_avx2();

    #[cfg(target_arch = "x86_64")]
    if rows == 1 && use_avx512 {
        let act = activation(0);
        let mut feature = features.start;
        while feature < features.end {
            if feature.is_multiple_of(ROWS8) && feature + 2 * ROWS8 <= features.end.min(grouped) {
                let g0 = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                let g1 = &rows8[(feature / ROWS8 + 1) * group_stride..][..group_stride];
                // SAFETY: `use_avx512` verified avx512f/bw/vl/vnni.
                let (d0, d1) = unsafe { simd::q6_k_rows16_dot_vnni(g0, g1, act) };
                for (lane, val) in d0.into_iter().enumerate() {
                    emit(0, feature + lane, val);
                }
                for (lane, val) in d1.into_iter().enumerate() {
                    emit(0, feature + ROWS8 + lane, val);
                }
                feature += 2 * ROWS8;
                continue;
            }
            if feature.is_multiple_of(ROWS8) && feature + ROWS8 <= features.end.min(grouped) {
                let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                // SAFETY: `use_avx512` verified avx512f/bw/vl/vnni.
                let d0 = unsafe { simd::q6_k_rows8_dot_vnni(group, act) };
                for (lane, val) in d0.into_iter().enumerate() {
                    emit(0, feature + lane, val);
                }
                feature += ROWS8;
                continue;
            }
            let stop = features.end.min((feature / ROWS8 + 1) * ROWS8);
            dot.strip(
                packed,
                row_bytes,
                act,
                activation_stride,
                1,
                feature..stop,
                &mut emit,
            )?;
            feature = stop;
        }
        return Ok(());
    }

    const ROW_TILE: usize = 64;
    for row_start in (0..rows).step_by(ROW_TILE) {
        let row_end = (row_start + ROW_TILE).min(rows);
        let mut feature = features.start;
        while feature < features.end {
            if feature.is_multiple_of(ROWS8) && feature + ROWS8 <= features.end.min(grouped) {
                let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                #[cfg(target_arch = "x86_64")]
                let mut row = row_start;
                #[cfg(not(target_arch = "x86_64"))]
                let row = row_start;
                #[cfg(target_arch = "x86_64")]
                if use_avx512 {
                    while row + GEMM_ROWS8 <= row_end {
                        let a8 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = unsafe { simd::q6_k_rows8_gemm_vnni::<GEMM_ROWS8>(group, a8) };
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS8;
                    }
                    while row + GEMM_ROWS4 <= row_end {
                        let a4 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = unsafe { simd::q6_k_rows8_gemm_vnni::<GEMM_ROWS4>(group, a4) };
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS4;
                    }
                }
                for r in row..row_end {
                    let act = activation(r);
                    let dots = {
                        #[cfg(target_arch = "x86_64")]
                        {
                            if use_avx512 {
                                unsafe { simd::q6_k_rows8_dot_vnni(group, act) }
                            } else if use_avx2 {
                                unsafe { simd::q6_k_rows8_dot_avx2(group, act) }
                            } else {
                                q6_k_rows8_scalar(group, act)
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            q6_k_rows8_scalar(group, act)
                        }
                    };
                    for (lane, val) in dots.into_iter().enumerate() {
                        emit(r, feature + lane, val);
                    }
                }
                feature += ROWS8;
                continue;
            }
            let stop = features.end.min((feature / ROWS8 + 1) * ROWS8);
            let sub_acts = &activations[row_start * activation_stride..row_end * activation_stride];
            dot.strip(
                packed,
                row_bytes,
                sub_acts,
                activation_stride,
                row_end - row_start,
                feature..stop,
                |r, f, v| emit(row_start + r, f, v),
            )?;
            feature = stop;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::packed_projection::q8_k::{KFormat, q6_k_row_scalar, quantize_row};
    use crate::kernels::packed_projection::{IntegerKind, IntegerRowDot};

    #[test]
    fn q6_k_rows8_is_bit_identical_to_scalar_across_m1_gemm_tails_and_parallel_repack() {
        let k: usize = 512;
        let n: usize = 139; // >= 16 groups (parallel repack) + 3-row tail
        let blocks = k.div_ceil(QK_K);
        let row_bytes = blocks * Q6_K_BYTES;
        let mut packed = vec![0u8; n * row_bytes];
        let mut s = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for row in 0..n {
            for b in 0..blocks {
                let off = (row * blocks + b) * Q6_K_BYTES;
                for byte in &mut packed[off..off + 208] {
                    *byte = (next() & 0xff) as u8;
                }
                let d = half::f16::from_f32((((next() % 17) as f32) - 8.0) * 0.015625 + 0.002);
                packed[off + 208..off + 210].copy_from_slice(&d.to_le_bytes());
            }
        }
        let mut r8 = vec![0u8; q6_k_rows8_bytes(k, n).unwrap()];
        repack_q6_k_rows8(&packed, k, n, &mut r8).unwrap();

        let act_stride = blocks * ACTIVATION_BYTES;
        let dot = IntegerRowDot {
            kind: IntegerKind::Q8K(KFormat::Q6K),
        };
        for rows in [1usize, 5, 11] {
            let x: Vec<f32> = (0..rows * k)
                .map(|_| (((next() % 2001) as f32) - 1000.0) * 0.002)
                .collect();
            let mut acts = vec![0u8; rows * act_stride];
            for r in 0..rows {
                quantize_row(
                    r,
                    &x[r * k..(r + 1) * k],
                    &mut acts[r * act_stride..(r + 1) * act_stride],
                )
                .unwrap();
            }
            let mut actual = vec![f32::NAN; rows * n];
            strip_rows8(
                dot,
                &packed,
                &r8,
                row_bytes,
                n,
                &acts,
                act_stride,
                rows,
                0..n,
                |r, f, v| actual[r * n + f] = v,
            )
            .unwrap();
            for r in 0..rows {
                let act = &acts[r * act_stride..(r + 1) * act_stride];
                for f in 0..n {
                    let w = &packed[f * row_bytes..(f + 1) * row_bytes];
                    let want = q6_k_row_scalar(w, act);
                    assert_eq!(
                        actual[r * n + f].to_bits(),
                        want.to_bits(),
                        "Q6_K rows8 rows={rows} r={r} f={f}"
                    );
                }
            }
        }
    }
}
