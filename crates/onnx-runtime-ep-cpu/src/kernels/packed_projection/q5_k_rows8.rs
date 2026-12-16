//! Governed persistent `rows8` repacking and AVX-512/AVX2/scalar kernels for
//! explicit `activation_arithmetic='q8_k'` on `Q5_K` weights.
//!
//! Interleaves 8 output rows per 256-element super-block into `1472` bytes
//! (`+4.5%` over raw `8 * 176 = 1408` bytes): `d: [f32; 8]` (32 B),
//! `dmin: [f32; 8]` (32 B), unpacked 6-bit `scales: [[u8; 8]; 8]` (64 B),
//! `mins: [[u8; 8]; 8]` (64 B), 4-byte-interleaved `qs` (1024 B), and
//! bit-packed 32-bit high-bit masks `qh` (256 B = 8 sub-blocks * 8 chunks * 4 B).
//! AVX-512BW+VNNI unpacks 64 high bits in two instructions (`vpmovm2b` + `vpandd`)
//! and executes 512-bit `vpdpbusd` directly across 8 or 16 output rows with zero
//! horizontal reductions, producing bit-identical (0 ULP) outputs to
//! [`super::q8_k::q5_k_row_scalar`].
use super::error;
use super::q8_k::{ACTIVATION_BYTES, QK_K, ROWS8};
use onnx_runtime_ep_api::Result;

const Q5_K_BYTES: usize = 176;
const SCALES_OFFSET: usize = 64;
const MINS_OFFSET: usize = 128;
const QS_OFFSET: usize = 192;
const QH_OFFSET: usize = 1216;

/// `d: [f32; 8]` (32 B) + `dmin: [f32; 8]` (32 B) + `scales: [[u8; 8]; 8]`
/// (64 B) + `mins: [[u8; 8]; 8]` (64 B) + 4-byte-interleaved `qs` (1024 B) +
/// 32-bit high-bit masks `qh` (256 B).
pub(super) const Q5_K_ROWS8_BYTES: usize = 32 + 32 + 64 + 64 + 1024 + 256;

pub(super) const GEMM_ROWS4: usize = 4;
pub(super) const GEMM_ROWS8: usize = 8;

/// Repacked byte count for `floor(N / 8) * 8` leading `Q5_K` rows; `None` when
/// `N < 8` or `K == 0` or dimensions overflow.
pub(super) fn q5_k_rows8_bytes(k: usize, n: usize) -> Option<usize> {
    if n < ROWS8 || k == 0 {
        return None;
    }
    (n / ROWS8)
        .checked_mul(k.div_ceil(QK_K))?
        .checked_mul(Q5_K_ROWS8_BYTES)
}

#[inline]
fn f16_le(bytes: &[u8], off: usize) -> f32 {
    half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

#[inline]
fn unpack_scales_mins(raw: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    for j in 0..4 {
        scales[j] = raw[j] & 63;
        mins[j] = raw[j + 4] & 63;
    }
    for j in 4..8 {
        scales[j] = (raw[j + 4] & 0x0f) | ((raw[j - 4] >> 6) << 4);
        mins[j] = (raw[j + 4] >> 4) | ((raw[j] >> 6) << 4);
    }
    (scales, mins)
}

#[inline]
fn repack_one_group(packed: &[u8], row_stride: usize, group_index: usize, group_out: &mut [u8]) {
    for (block, out) in group_out.chunks_exact_mut(Q5_K_ROWS8_BYTES).enumerate() {
        let mut qh_rows = [[0u8; 32]; ROWS8];
        for lane in 0..ROWS8 {
            let row = group_index * ROWS8 + lane;
            let w = &packed[row * row_stride + block * Q5_K_BYTES..][..Q5_K_BYTES];
            out[4 * lane..4 * lane + 4].copy_from_slice(&f16_le(w, 0).to_le_bytes());
            out[32 + 4 * lane..32 + 4 * lane + 4].copy_from_slice(&f16_le(w, 2).to_le_bytes());
            let (sc, mn) = unpack_scales_mins(&w[4..16]);
            for sub in 0..8 {
                out[SCALES_OFFSET + 8 * sub + lane] = sc[sub];
                out[MINS_OFFSET + 8 * sub + lane] = mn[sub];
            }
            qh_rows[lane].copy_from_slice(&w[16..48]);
            for pair in 0..4 {
                let src_base = 48 + 32 * pair;
                for t in 0..8 {
                    let dst = QS_OFFSET + (pair * 8 + t) * 32 + 4 * lane;
                    out[dst..dst + 4].copy_from_slice(&w[src_base + 4 * t..src_base + 4 * t + 4]);
                }
            }
        }
        // Pack 5th bits into `u32` masks matching YMM byte lane order (`lane * 4 + k`)
        // so AVX-512BW `_mm512_movm_epi8` unpacks 64 high bits in one instruction.
        for sub in 0..8 {
            for t in 0..8 {
                let mut mask = 0u32;
                for (lane, qh_row) in qh_rows.iter().enumerate() {
                    for k in 0..4 {
                        if (qh_row[4 * t + k] >> sub) & 1 != 0 {
                            mask |= 1u32 << (4 * lane + k);
                        }
                    }
                }
                let dst = QH_OFFSET + (sub * 8 + t) * 4;
                out[dst..dst + 4].copy_from_slice(&mask.to_le_bytes());
            }
        }
    }
}

/// One-time governed repack of `Q5_K` rows into 8-row interleaved groups.
/// Parallelized across groups when `N / 8 >= 16`.
pub(super) fn repack_q5_k_rows8(
    packed: &[u8],
    k: usize,
    n: usize,
    target: &mut [u8],
) -> Result<()> {
    let blocks = k.div_ceil(QK_K);
    let row_stride = blocks.checked_mul(Q5_K_BYTES);
    if row_stride.and_then(|s| s.checked_mul(n)) != Some(packed.len())
        || q5_k_rows8_bytes(k, n) != Some(target.len())
    {
        return Err(error(format!(
            "q5_k rows8 repack storage does not match K={k}, N={n}: packed {} bytes, target {} bytes; supply the exact Q5_K weight and q5_k_rows8_bytes target",
            packed.len(),
            target.len()
        )));
    }
    if blocks == 0 {
        return Ok(());
    }
    let row_stride = blocks * Q5_K_BYTES;
    let group_bytes = blocks * Q5_K_ROWS8_BYTES;
    let groups = n / ROWS8;
    #[cfg(not(miri))]
    if groups >= 16 && !crate::kernels::decoded_projection::in_explicit_rayon_pool() {
        let target_addr = target.as_mut_ptr() as usize;
        crate::task_runtime::for_each_range(groups, 4, |g_start, g_end| {
            for group_index in g_start..g_end {
                // SAFETY: disjoint `[group_index * group_bytes .. +group_bytes]` ranges.
                let group_out = unsafe {
                    std::slice::from_raw_parts_mut(
                        (target_addr as *mut u8).add(group_index * group_bytes),
                        group_bytes,
                    )
                };
                repack_one_group(packed, row_stride, group_index, group_out);
            }
        });
        return Ok(());
    }
    for (group_index, group_out) in target.chunks_exact_mut(group_bytes).enumerate() {
        repack_one_group(packed, row_stride, group_index, group_out);
    }
    Ok(())
}

#[inline]
fn f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline]
fn bsum_sub(activation: &[u8], sub: usize) -> i32 {
    let off = 4 + QK_K + 4 * sub;
    let b0 = i16::from_le_bytes([activation[off], activation[off + 1]]);
    let b1 = i16::from_le_bytes([activation[off + 2], activation[off + 3]]);
    i32::from(b0) + i32::from(b1)
}

/// Scalar reference for one 8-row repacked `Q5_K` group against one `Q8_K`
/// activation row. Bit-identical to [`super::q8_k::q5_k_row_scalar`].
pub(super) fn q5_k_rows8_scalar(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let mut sums = [0.0f32; ROWS8];
    for (block, activation) in group
        .chunks_exact(Q5_K_ROWS8_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
    {
        let a_d = f32_le(activation, 0);
        let codes = &activation[4..4 + QK_K];
        let mut scaled = [0i32; ROWS8];
        let mut min_sum = [0i32; ROWS8];
        for pair in 0..4 {
            let sub_lo = 2 * pair;
            let sub_hi = 2 * pair + 1;
            let mut dot_lo = [0i32; ROWS8];
            let mut dot_hi = [0i32; ROWS8];
            for t in 0..8 {
                let qs_base = QS_OFFSET + (pair * 8 + t) * 32;
                let mask_lo = u32_le(block, QH_OFFSET + (sub_lo * 8 + t) * 4);
                let mask_hi = u32_le(block, QH_OFFSET + (sub_hi * 8 + t) * 4);
                for lane in 0..ROWS8 {
                    let mut s_lo = 0i32;
                    let mut s_hi = 0i32;
                    for k in 0..4 {
                        let packed = block[qs_base + 4 * lane + k];
                        let bit_pos = 4 * lane + k;
                        let q_lo = i32::from(packed & 0x0f)
                            + if (mask_lo >> bit_pos) & 1 != 0 { 16 } else { 0 };
                        let q_hi = i32::from(packed >> 4)
                            + if (mask_hi >> bit_pos) & 1 != 0 { 16 } else { 0 };
                        let a_lo = i32::from(codes[64 * pair + 4 * t + k] as i8);
                        let a_hi = i32::from(codes[64 * pair + 32 + 4 * t + k] as i8);
                        s_lo += q_lo * a_lo;
                        s_hi += q_hi * a_hi;
                    }
                    dot_lo[lane] += s_lo;
                    dot_hi[lane] += s_hi;
                }
            }
            let bs_lo = bsum_sub(activation, sub_lo);
            let bs_hi = bsum_sub(activation, sub_hi);
            for lane in 0..ROWS8 {
                let sc_lo = i32::from(block[SCALES_OFFSET + 8 * sub_lo + lane]);
                let sc_hi = i32::from(block[SCALES_OFFSET + 8 * sub_hi + lane]);
                let mn_lo = i32::from(block[MINS_OFFSET + 8 * sub_lo + lane]);
                let mn_hi = i32::from(block[MINS_OFFSET + 8 * sub_hi + lane]);
                scaled[lane] += sc_lo * dot_lo[lane] + sc_hi * dot_hi[lane];
                min_sum[lane] += mn_lo * bs_lo + mn_hi * bs_hi;
            }
        }
        for lane in 0..ROWS8 {
            let w_d = f32_le(block, 4 * lane);
            let w_dmin = f32_le(block, 32 + 4 * lane);
            sums[lane] += (a_d * w_d) * scaled[lane] as f32 - (a_d * w_dmin) * min_sum[lane] as f32;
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
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn combine_block_avx512(
        bp: *const u8,
        ap: *const u8,
        scaled: __m256i,
        min_sum: __m256i,
        sums: __m256,
    ) -> __m256 {
        let a_d = _mm256_set1_ps(unsafe { std::ptr::read_unaligned(ap.cast::<f32>()) });
        let w_d = unsafe { _mm256_loadu_ps(bp.cast::<f32>()) };
        let w_dmin = unsafe { _mm256_loadu_ps(bp.add(32).cast::<f32>()) };
        let pos = _mm256_mul_ps(_mm256_mul_ps(a_d, w_d), _mm256_cvtepi32_ps(scaled));
        let neg = _mm256_mul_ps(_mm256_mul_ps(a_d, w_dmin), _mm256_cvtepi32_ps(min_sum));
        _mm256_add_ps(sums, _mm256_sub_ps(pos, neg))
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn bsum_sub_vec(ap: *const u8) -> [__m256i; 8] {
        let bptr = unsafe { ap.add(4 + QK_K).cast::<i16>() };
        let mut out = [_mm256_setzero_si256(); 8];
        for (sub, slot) in out.iter_mut().enumerate() {
            let b0 = unsafe { std::ptr::read_unaligned(bptr.add(2 * sub)) };
            let b1 = unsafe { std::ptr::read_unaligned(bptr.add(2 * sub + 1)) };
            *slot = _mm256_set1_epi32(i32::from(b0) + i32::from(b1));
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn unpack_q5_pair(bp: *const u8, pair: usize, t: usize) -> __m512i {
        let m0f = _mm256_set1_epi8(0x0f);
        let bit16 = _mm512_set1_epi8(0x10);
        let ql = unsafe { _mm256_loadu_si256(bp.add(QS_OFFSET + (pair * 8 + t) * 32).cast()) };
        let q4_lo = _mm256_and_si256(ql, m0f);
        let q4_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(ql), m0f);
        let q4 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(q4_lo), q4_hi);
        let m_lo = unsafe {
            std::ptr::read_unaligned(bp.add(QH_OFFSET + (2 * pair * 8 + t) * 4).cast::<u32>())
        };
        let m_hi = unsafe {
            std::ptr::read_unaligned(
                bp.add(QH_OFFSET + ((2 * pair + 1) * 8 + t) * 4)
                    .cast::<u32>(),
            )
        };
        let mask = u64::from(m_lo) | (u64::from(m_hi) << 32);
        let hi = _mm512_and_si512(_mm512_movm_epi8(mask), bit16);
        _mm512_or_si512(q4, hi)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q5_k_rows8_avx512(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        let mut sums = _mm256_setzero_ps();
        let zero256 = _mm256_setzero_si256();
        let zero512 = _mm512_setzero_si512();
        for (block, activation) in group
            .chunks_exact(Q5_K_ROWS8_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let bp = block.as_ptr();
            let ap = activation.as_ptr();
            let codes = unsafe { ap.add(4) };
            let bsums = unsafe { bsum_sub_vec(ap) };
            let mut scaled = zero256;
            let mut min_sum = zero256;
            for pair in 0..4 {
                let mut acc_pair = zero512;
                for t in 0..8 {
                    let q5 = unsafe { unpack_q5_pair(bp, pair, t) };
                    let a_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(codes.add(64 * pair + 4 * t).cast::<i32>())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(codes.add(64 * pair + 32 + 4 * t).cast::<i32>())
                    });
                    let a_pair = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a_lo), a_hi);
                    acc_pair = _mm512_dpbusd_epi32(acc_pair, q5, a_pair);
                }
                let sub_lo = 2 * pair;
                let sub_hi = 2 * pair + 1;
                let dot_lo = _mm512_castsi512_si256(acc_pair);
                let dot_hi = _mm512_extracti64x4_epi64::<1>(acc_pair);
                let sc_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(SCALES_OFFSET + 8 * sub_lo).cast())
                });
                let sc_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(SCALES_OFFSET + 8 * sub_hi).cast())
                });
                let mn_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(MINS_OFFSET + 8 * sub_lo).cast())
                });
                let mn_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(MINS_OFFSET + 8 * sub_hi).cast())
                });
                scaled = _mm256_add_epi32(
                    scaled,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(sc_lo, dot_lo),
                        _mm256_mullo_epi32(sc_hi, dot_hi),
                    ),
                );
                min_sum = _mm256_add_epi32(
                    min_sum,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(mn_lo, bsums[sub_lo]),
                        _mm256_mullo_epi32(mn_hi, bsums[sub_hi]),
                    ),
                );
            }
            sums = unsafe { combine_block_avx512(bp, ap, scaled, min_sum, sums) };
        }
        let mut out = [0.0f32; ROWS8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
        out
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q5_k_rows16_avx512(
        g0: &[u8],
        g1: &[u8],
        activations: &[u8],
    ) -> ([f32; ROWS8], [f32; ROWS8]) {
        let mut sums0 = _mm256_setzero_ps();
        let mut sums1 = _mm256_setzero_ps();
        let zero256 = _mm256_setzero_si256();
        let zero512 = _mm512_setzero_si512();
        for ((b0, b1), activation) in g0
            .chunks_exact(Q5_K_ROWS8_BYTES)
            .zip(g1.chunks_exact(Q5_K_ROWS8_BYTES))
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let bp0 = b0.as_ptr();
            let bp1 = b1.as_ptr();
            let ap = activation.as_ptr();
            let codes = unsafe { ap.add(4) };
            let bsums = unsafe { bsum_sub_vec(ap) };
            let mut scaled0 = zero256;
            let mut min0 = zero256;
            let mut scaled1 = zero256;
            let mut min1 = zero256;
            for pair in 0..4 {
                let mut acc0 = zero512;
                let mut acc1 = zero512;
                for t in 0..8 {
                    let a_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(codes.add(64 * pair + 4 * t).cast::<i32>())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(codes.add(64 * pair + 32 + 4 * t).cast::<i32>())
                    });
                    let a_pair = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a_lo), a_hi);
                    let q5_0 = unsafe { unpack_q5_pair(bp0, pair, t) };
                    let q5_1 = unsafe { unpack_q5_pair(bp1, pair, t) };
                    acc0 = _mm512_dpbusd_epi32(acc0, q5_0, a_pair);
                    acc1 = _mm512_dpbusd_epi32(acc1, q5_1, a_pair);
                }
                let sub_lo = 2 * pair;
                let sub_hi = 2 * pair + 1;
                let sc0_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp0.add(SCALES_OFFSET + 8 * sub_lo).cast())
                });
                let sc0_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp0.add(SCALES_OFFSET + 8 * sub_hi).cast())
                });
                let mn0_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp0.add(MINS_OFFSET + 8 * sub_lo).cast())
                });
                let mn0_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp0.add(MINS_OFFSET + 8 * sub_hi).cast())
                });
                scaled0 = _mm256_add_epi32(
                    scaled0,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(sc0_lo, _mm512_castsi512_si256(acc0)),
                        _mm256_mullo_epi32(sc0_hi, _mm512_extracti64x4_epi64::<1>(acc0)),
                    ),
                );
                min0 = _mm256_add_epi32(
                    min0,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(mn0_lo, bsums[sub_lo]),
                        _mm256_mullo_epi32(mn0_hi, bsums[sub_hi]),
                    ),
                );

                let sc1_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp1.add(SCALES_OFFSET + 8 * sub_lo).cast())
                });
                let sc1_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp1.add(SCALES_OFFSET + 8 * sub_hi).cast())
                });
                let mn1_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp1.add(MINS_OFFSET + 8 * sub_lo).cast())
                });
                let mn1_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp1.add(MINS_OFFSET + 8 * sub_hi).cast())
                });
                scaled1 = _mm256_add_epi32(
                    scaled1,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(sc1_lo, _mm512_castsi512_si256(acc1)),
                        _mm256_mullo_epi32(sc1_hi, _mm512_extracti64x4_epi64::<1>(acc1)),
                    ),
                );
                min1 = _mm256_add_epi32(
                    min1,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(mn1_lo, bsums[sub_lo]),
                        _mm256_mullo_epi32(mn1_hi, bsums[sub_hi]),
                    ),
                );
            }
            sums0 = unsafe { combine_block_avx512(bp0, ap, scaled0, min0, sums0) };
            sums1 = unsafe { combine_block_avx512(bp1, ap, scaled1, min1, sums1) };
        }
        let mut o0 = [0.0f32; ROWS8];
        let mut o1 = [0.0f32; ROWS8];
        unsafe {
            _mm256_storeu_ps(o0.as_mut_ptr(), sums0);
            _mm256_storeu_ps(o1.as_mut_ptr(), sums1);
        }
        (o0, o1)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q5_k_rows8_gemm_avx512<const MR: usize>(
        group: &[u8],
        activations: [&[u8]; MR],
    ) -> [[f32; ROWS8]; MR] {
        let mut sums = [_mm256_setzero_ps(); MR];
        let zero256 = _mm256_setzero_si256();
        let zero512 = _mm512_setzero_si512();
        let blocks = group.len() / Q5_K_ROWS8_BYTES;
        for b in 0..blocks {
            let bp = unsafe { group.as_ptr().add(b * Q5_K_ROWS8_BYTES) };
            let aps: [*const u8; MR] = std::array::from_fn(|r| unsafe {
                activations[r].as_ptr().add(b * ACTIVATION_BYTES)
            });
            let bsums: [[__m256i; 8]; MR] =
                std::array::from_fn(|r| unsafe { bsum_sub_vec(aps[r]) });
            let mut scaled = [zero256; MR];
            let mut min_sum = [zero256; MR];
            for pair in 0..4 {
                let mut acc = [zero512; MR];
                for t in 0..8 {
                    let q5 = unsafe { unpack_q5_pair(bp, pair, t) };
                    for r in 0..MR {
                        let codes = unsafe { aps[r].add(4) };
                        let a_lo = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(codes.add(64 * pair + 4 * t).cast::<i32>())
                        });
                        let a_hi = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(
                                codes.add(64 * pair + 32 + 4 * t).cast::<i32>(),
                            )
                        });
                        let a_pair = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(a_lo), a_hi);
                        acc[r] = _mm512_dpbusd_epi32(acc[r], q5, a_pair);
                    }
                }
                let sub_lo = 2 * pair;
                let sub_hi = 2 * pair + 1;
                let sc_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(SCALES_OFFSET + 8 * sub_lo).cast())
                });
                let sc_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(SCALES_OFFSET + 8 * sub_hi).cast())
                });
                let mn_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(MINS_OFFSET + 8 * sub_lo).cast())
                });
                let mn_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(MINS_OFFSET + 8 * sub_hi).cast())
                });
                for r in 0..MR {
                    let dot_lo = _mm512_castsi512_si256(acc[r]);
                    let dot_hi = _mm512_extracti64x4_epi64::<1>(acc[r]);
                    scaled[r] = _mm256_add_epi32(
                        scaled[r],
                        _mm256_add_epi32(
                            _mm256_mullo_epi32(sc_lo, dot_lo),
                            _mm256_mullo_epi32(sc_hi, dot_hi),
                        ),
                    );
                    min_sum[r] = _mm256_add_epi32(
                        min_sum[r],
                        _mm256_add_epi32(
                            _mm256_mullo_epi32(mn_lo, bsums[r][sub_lo]),
                            _mm256_mullo_epi32(mn_hi, bsums[r][sub_hi]),
                        ),
                    );
                }
            }
            for r in 0..MR {
                sums[r] =
                    unsafe { combine_block_avx512(bp, aps[r], scaled[r], min_sum[r], sums[r]) };
            }
        }
        let mut out = [[0.0f32; ROWS8]; MR];
        for r in 0..MR {
            unsafe { _mm256_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
        }
        out
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q5_k_rows8_avx2(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        let mut sums = _mm256_setzero_ps();
        let zero = _mm256_setzero_si256();
        let ones16 = _mm256_set1_epi16(1);
        let m0f = _mm256_set1_epi8(0x0f);
        let bit16 = _mm256_set1_epi8(0x10);
        let byte_sel = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
        );
        let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        for (block, activation) in group
            .chunks_exact(Q5_K_ROWS8_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let bp = block.as_ptr();
            let ap = activation.as_ptr();
            let codes = unsafe { ap.add(4) };
            let bptr = unsafe { ap.add(4 + QK_K).cast::<i16>() };
            let mut scaled = zero;
            let mut min_sum = zero;
            for pair in 0..4 {
                let sub_lo = 2 * pair;
                let sub_hi = 2 * pair + 1;
                let mut dot_lo = zero;
                let mut dot_hi = zero;
                for t in 0..8 {
                    let ql = unsafe {
                        _mm256_loadu_si256(bp.add(QS_OFFSET + (pair * 8 + t) * 32).cast())
                    };
                    let m_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(
                            bp.add(QH_OFFSET + (sub_lo * 8 + t) * 4).cast::<i32>(),
                        )
                    });
                    let m_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(
                            bp.add(QH_OFFSET + (sub_hi * 8 + t) * 4).cast::<i32>(),
                        )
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
                        std::ptr::read_unaligned(codes.add(64 * pair + 4 * t).cast::<i32>())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(codes.add(64 * pair + 32 + 4 * t).cast::<i32>())
                    });
                    // Unsigned `q` in `0..=31`, signed `a` in `-128..=127`:
                    // `|2 * 31 * 128| = 7,936 <= i16::MAX`, never saturates.
                    dot_lo = _mm256_add_epi32(
                        dot_lo,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, a_lo), ones16),
                    );
                    dot_hi = _mm256_add_epi32(
                        dot_hi,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, a_hi), ones16),
                    );
                }
                let sc_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(SCALES_OFFSET + 8 * sub_lo).cast())
                });
                let sc_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(SCALES_OFFSET + 8 * sub_hi).cast())
                });
                let mn_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(MINS_OFFSET + 8 * sub_lo).cast())
                });
                let mn_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(bp.add(MINS_OFFSET + 8 * sub_hi).cast())
                });
                let bs_lo = _mm256_set1_epi32(unsafe {
                    i32::from(std::ptr::read_unaligned(bptr.add(2 * sub_lo)))
                        + i32::from(std::ptr::read_unaligned(bptr.add(2 * sub_lo + 1)))
                });
                let bs_hi = _mm256_set1_epi32(unsafe {
                    i32::from(std::ptr::read_unaligned(bptr.add(2 * sub_hi)))
                        + i32::from(std::ptr::read_unaligned(bptr.add(2 * sub_hi + 1)))
                });
                scaled = _mm256_add_epi32(
                    scaled,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(sc_lo, dot_lo),
                        _mm256_mullo_epi32(sc_hi, dot_hi),
                    ),
                );
                min_sum = _mm256_add_epi32(
                    min_sum,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(mn_lo, bs_lo),
                        _mm256_mullo_epi32(mn_hi, bs_hi),
                    ),
                );
            }
            let a_d = _mm256_set1_ps(unsafe { std::ptr::read_unaligned(ap.cast::<f32>()) });
            let w_d = unsafe { _mm256_loadu_ps(bp.cast::<f32>()) };
            let w_dmin = unsafe { _mm256_loadu_ps(bp.add(32).cast::<f32>()) };
            let pos = _mm256_mul_ps(_mm256_mul_ps(a_d, w_d), _mm256_cvtepi32_ps(scaled));
            let neg = _mm256_mul_ps(_mm256_mul_ps(a_d, w_dmin), _mm256_cvtepi32_ps(min_sum));
            sums = _mm256_add_ps(sums, _mm256_sub_ps(pos, neg));
        }
        let mut out = [0.0f32; ROWS8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
        out
    }
}

#[cfg(target_arch = "x86_64")]
fn q5_k_rows8_avx512_dispatch(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    // SAFETY: caller verified AVX-512F/BW/VL/VNNI.
    unsafe { simd::q5_k_rows8_avx512(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q5_k_rows16_avx512_dispatch(
    g0: &[u8],
    g1: &[u8],
    activations: &[u8],
) -> ([f32; ROWS8], [f32; ROWS8]) {
    // SAFETY: caller verified AVX-512F/BW/VL/VNNI.
    unsafe { simd::q5_k_rows16_avx512(g0, g1, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q5_k_rows8_gemm4_avx512_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS4],
) -> [[f32; ROWS8]; GEMM_ROWS4] {
    // SAFETY: caller verified AVX-512F/BW/VL/VNNI.
    unsafe { simd::q5_k_rows8_gemm_avx512::<GEMM_ROWS4>(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q5_k_rows8_gemm8_avx512_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS8],
) -> [[f32; ROWS8]; GEMM_ROWS8] {
    // SAFETY: caller verified AVX-512F/BW/VL/VNNI.
    unsafe { simd::q5_k_rows8_gemm_avx512::<GEMM_ROWS8>(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q5_k_rows8_avx2_dispatch(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    // SAFETY: caller verified AVX2.
    unsafe { simd::q5_k_rows8_avx2(group, activations) }
}

type Rows8Dot = fn(&[u8], &[u8]) -> [f32; ROWS8];
type Rows16Dot = fn(&[u8], &[u8], &[u8]) -> ([f32; ROWS8], [f32; ROWS8]);
type Rows8Gemm4Dot = fn(&[u8], [&[u8]; GEMM_ROWS4]) -> [[f32; ROWS8]; GEMM_ROWS4];
type Rows8Gemm8Dot = fn(&[u8], [&[u8]; GEMM_ROWS8]) -> [[f32; ROWS8]; GEMM_ROWS8];

fn select_rows8() -> Rows8Dot {
    #[cfg(target_arch = "x86_64")]
    {
        if simd::has_avx512_vnni() {
            return q5_k_rows8_avx512_dispatch;
        }
        if simd::has_avx2() {
            return q5_k_rows8_avx2_dispatch;
        }
    }
    q5_k_rows8_scalar
}

fn select_rows16() -> Option<Rows16Dot> {
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx512_vnni() {
        return Some(q5_k_rows16_avx512_dispatch);
    }
    None
}

fn select_gemm4() -> Option<Rows8Gemm4Dot> {
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx512_vnni() {
        return Some(q5_k_rows8_gemm4_avx512_dispatch);
    }
    None
}

fn select_gemm8() -> Option<Rows8Gemm8Dot> {
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx512_vnni() {
        return Some(q5_k_rows8_gemm8_avx512_dispatch);
    }
    None
}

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
    let group_stride = blocks * Q5_K_ROWS8_BYTES;
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || (n / ROWS8).checked_mul(group_stride) != Some(rows8.len())
        || features.end > n
    {
        return Err(error(format!(
            "q5_k rows8 strip requires {}-byte repack for N={n}, features {features:?}; got {} bytes with activation stride {activation_stride}",
            (n / ROWS8).saturating_mul(group_stride),
            rows8.len()
        )));
    }
    let grouped = n / ROWS8 * ROWS8;
    let r8 = select_rows8();
    let r16 = select_rows16();
    let g4 = select_gemm4();
    let g8 = select_gemm8();
    let act_row = |r: usize| &activations[r * activation_stride..(r + 1) * activation_stride];

    if rows == 1 {
        let act = act_row(0);
        let mut f = features.start;
        while f < features.end {
            if let Some(r16_fn) = r16
                && f.is_multiple_of(ROWS8)
                && f + 2 * ROWS8 <= features.end.min(grouped)
            {
                let g0 = &rows8[(f / ROWS8) * group_stride..][..group_stride];
                let g1 = &rows8[(f / ROWS8 + 1) * group_stride..][..group_stride];
                let (d0, d1) = r16_fn(g0, g1, act);
                for (lane, val) in d0.into_iter().enumerate() {
                    emit(0, f + lane, val);
                }
                for (lane, val) in d1.into_iter().enumerate() {
                    emit(0, f + ROWS8 + lane, val);
                }
                f += 2 * ROWS8;
            } else if f.is_multiple_of(ROWS8) && f + ROWS8 <= features.end.min(grouped) {
                let g = &rows8[(f / ROWS8) * group_stride..][..group_stride];
                for (lane, val) in r8(g, act).into_iter().enumerate() {
                    emit(0, f + lane, val);
                }
                f += ROWS8;
            } else {
                let tail_end = if f < grouped {
                    features.end.min((f / ROWS8 + 1) * ROWS8)
                } else {
                    features.end
                };
                dot.strip(
                    packed,
                    row_bytes,
                    activations,
                    activation_stride,
                    1,
                    f..tail_end,
                    &mut emit,
                )?;
                f = tail_end;
            }
        }
        return Ok(());
    }

    const ROW_TILE: usize = 64;
    let mut row_base = 0;
    while row_base < rows {
        let row_end = (row_base + ROW_TILE).min(rows);
        let mut f = features.start;
        while f < features.end {
            if f.is_multiple_of(ROWS8) && f + ROWS8 <= features.end.min(grouped) {
                let g = &rows8[(f / ROWS8) * group_stride..][..group_stride];
                let mut r = row_base;
                if let Some(g8_fn) = g8 {
                    while r + GEMM_ROWS8 <= row_end {
                        let acts = std::array::from_fn(|i| act_row(r + i));
                        let block = g8_fn(g, acts);
                        for (i, vals) in block.into_iter().enumerate() {
                            for (lane, val) in vals.into_iter().enumerate() {
                                emit(r + i, f + lane, val);
                            }
                        }
                        r += GEMM_ROWS8;
                    }
                }
                if let Some(g4_fn) = g4 {
                    while r + GEMM_ROWS4 <= row_end {
                        let acts = std::array::from_fn(|i| act_row(r + i));
                        let block = g4_fn(g, acts);
                        for (i, vals) in block.into_iter().enumerate() {
                            for (lane, val) in vals.into_iter().enumerate() {
                                emit(r + i, f + lane, val);
                            }
                        }
                        r += GEMM_ROWS4;
                    }
                }
                while r < row_end {
                    for (lane, val) in r8(g, act_row(r)).into_iter().enumerate() {
                        emit(r, f + lane, val);
                    }
                    r += 1;
                }
                f += ROWS8;
            } else {
                let tail_end = if f < grouped {
                    features.end.min((f / ROWS8 + 1) * ROWS8)
                } else {
                    features.end
                };
                dot.strip(
                    packed,
                    row_bytes,
                    &activations[row_base * activation_stride..row_end * activation_stride],
                    activation_stride,
                    row_end - row_base,
                    f..tail_end,
                    |local_r, feat, val| emit(row_base + local_r, feat, val),
                )?;
                f = tail_end;
            }
        }
        row_base = row_end;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::packed_projection::q8_k::{KFormat, q5_k_row_scalar, quantize_row};
    use crate::kernels::packed_projection::{IntegerKind, IntegerRowDot};

    fn make_q5_k_weights(n: usize, blocks: usize, seed: u64) -> Vec<u8> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut out = vec![0u8; n * blocks * Q5_K_BYTES];
        for blk in out.chunks_exact_mut(Q5_K_BYTES) {
            let d = half::f16::from_f32(((next_u64() % 100) as f32 - 50.0) * 0.002);
            let dmin = half::f16::from_f32(((next_u64() % 100) as f32 - 50.0) * 0.0015);
            blk[0..2].copy_from_slice(&d.to_le_bytes());
            blk[2..4].copy_from_slice(&dmin.to_le_bytes());
            for byte in &mut blk[4..Q5_K_BYTES] {
                *byte = (next_u64() & 0xff) as u8;
            }
        }
        out
    }

    #[test]
    fn q5_k_rows8_is_bit_identical_to_scalar_across_m1_gemm_tails_and_parallel_repack() {
        let k = 512;
        let blocks = k / QK_K;
        let n = 133; // >= 16 groups (exercises parallel repack) + 5-row tail
        let packed = make_q5_k_weights(n, blocks, 55);
        let row_bytes = blocks * Q5_K_BYTES;
        let mut r8 = vec![0u8; q5_k_rows8_bytes(k, n).unwrap()];
        repack_q5_k_rows8(&packed, k, n, &mut r8).unwrap();

        let dot = IntegerRowDot {
            kind: IntegerKind::Q8K(KFormat::Q5K),
        };
        for rows in [1usize, 5, 13] {
            let input: Vec<f32> = (0..rows * k)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.03)
                .collect();
            let act_stride = blocks * ACTIVATION_BYTES;
            let mut acts = vec![0u8; rows * act_stride];
            for r in 0..rows {
                quantize_row(
                    r,
                    &input[r * k..(r + 1) * k],
                    &mut acts[r * act_stride..][..act_stride],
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
                for f in 0..n {
                    let want = q5_k_row_scalar(
                        &packed[f * row_bytes..(f + 1) * row_bytes],
                        &acts[r * act_stride..(r + 1) * act_stride],
                    );
                    assert_eq!(
                        actual[r * n + f].to_bits(),
                        want.to_bits(),
                        "rows={rows} r={r} f={f}"
                    );
                }
            }
        }
    }
}
