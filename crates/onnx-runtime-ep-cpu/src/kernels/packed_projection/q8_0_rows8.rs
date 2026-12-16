//! Governed persistent `rows8` repacking and AVX-512/AVX2/scalar kernels for
//! explicit `activation_arithmetic='q8_0'` (`Q8_0`, `Q5_0`, `Q4_0`).
//!
//! Interleaves 8 output rows per 32-element block into contiguous cache lines
//! (`288 B` for `Q8_0`, `192 B` = 3 cache lines for `Q5_0`, `160 B` for `Q4_0`)
//! with pre-widened `f32` scales and 4-byte-interleaved quants so AVX-512 VNNI
//! executes 512-bit `vpdpbusd` directly across all 8 output rows with zero
//! horizontal reductions and a single sequential hardware prefetch stream.
//!
//! Every block computes the exact same `i32` integer dot and the exact same
//! `f32` accumulation order as [`super::q8_0_row_dot_scalar`], so outputs are
//! bit-identical (0 ULP) to the scalar reference.
use super::super::block_quantized_matmul::BlockFormat;
use super::super::decoded_projection::ProjectionScratch;
use super::{
    ACTIVATION_BYTES, DotFormat, QK, dispatch_row_major_columns, error, prepare_activations,
    q8_0_row_dot_scalar, q8_geometry,
};
use onnx_runtime_ep_api::Result;

pub(super) const ROWS8: usize = 8;
#[cfg(target_arch = "x86_64")]
pub(super) const GEMM_ROWS4: usize = 4;
#[cfg(target_arch = "x86_64")]
pub(super) const GEMM_ROWS8: usize = 8;

/// `scales: [f32; 8]` (32 B) + 4-byte-interleaved `(w ^ 0x80)` quants (256 B).
pub(super) const Q8_0_ROWS8_BYTES: usize = 32 + 256;
/// `scales: [f32; 8]` (32 B) + 4-byte-interleaved `ql` (128 B) +
/// 4-byte-aligned `qh_lo[4]` (16 B) + `qh_hi[4]` (16 B) = 192 B (3 cache lines).
pub(super) const Q5_0_ROWS8_BYTES: usize = 32 + 128 + 32;
/// `scales: [f32; 8]` (32 B) + 4-byte-interleaved `ql` (128 B) = 160 B.
pub(super) const Q4_0_ROWS8_BYTES: usize = 32 + 128;

#[inline]
pub(super) const fn group_block_bytes(format: DotFormat) -> usize {
    match format {
        DotFormat::Q8_0 => Q8_0_ROWS8_BYTES,
        DotFormat::Q5_0 => Q5_0_ROWS8_BYTES,
        DotFormat::Q4_0 => Q4_0_ROWS8_BYTES,
    }
}

/// Repacked byte count for `floor(N / 8) * 8` leading rows; `None` when `N < 8`
/// or `K == 0` or dimensions overflow.
pub(super) fn rows8_bytes(format: DotFormat, k: usize, n: usize) -> Option<usize> {
    if n < ROWS8 || k == 0 {
        return None;
    }
    (n / ROWS8)
        .checked_mul(k.div_ceil(QK))?
        .checked_mul(group_block_bytes(format))
}

#[inline]
fn repack_one_group(
    format: DotFormat,
    packed: &[u8],
    row_stride: usize,
    group_index: usize,
    group_out: &mut [u8],
) {
    let w_bytes = format.bytes();
    let g_bytes = group_block_bytes(format);
    for (block, out) in group_out.chunks_exact_mut(g_bytes).enumerate() {
        for lane in 0..ROWS8 {
            let row = group_index * ROWS8 + lane;
            let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
            let scale = half::f16::from_le_bytes([w[0], w[1]]).to_f32();
            out[4 * lane..4 * lane + 4].copy_from_slice(&scale.to_le_bytes());
        }
        match format {
            DotFormat::Q8_0 => {
                for t in 0..8 {
                    let dst_base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let row = group_index * ROWS8 + lane;
                        let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                        let src = &w[2 + 4 * t..2 + 4 * t + 4];
                        let dst = &mut out[dst_base + 4 * lane..dst_base + 4 * lane + 4];
                        dst[0] = src[0] ^ 0x80;
                        dst[1] = src[1] ^ 0x80;
                        dst[2] = src[2] ^ 0x80;
                        dst[3] = src[3] ^ 0x80;
                    }
                }
            }
            DotFormat::Q4_0 => {
                for t in 0..4 {
                    let dst_base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let row = group_index * ROWS8 + lane;
                        let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                        out[dst_base + 4 * lane..dst_base + 4 * lane + 4]
                            .copy_from_slice(&w[2 + 4 * t..2 + 4 * t + 4]);
                    }
                }
            }
            DotFormat::Q5_0 => {
                let mut qh_rows = [0u32; ROWS8];
                for (lane, slot) in qh_rows.iter_mut().enumerate() {
                    let row = group_index * ROWS8 + lane;
                    let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                    *slot = u32::from_le_bytes([w[2], w[3], w[4], w[5]]);
                }
                for t in 0..4 {
                    let dst_base = 32 + t * 32;
                    let mut mask_lo = 0u32;
                    let mut mask_hi = 0u32;
                    for (lane, &qh) in qh_rows.iter().enumerate() {
                        let row = group_index * ROWS8 + lane;
                        let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                        out[dst_base + 4 * lane..dst_base + 4 * lane + 4]
                            .copy_from_slice(&w[6 + 4 * t..6 + 4 * t + 4]);
                        let bits_lo = (qh >> (4 * t)) & 0x0f;
                        let bits_hi = (qh >> (16 + 4 * t)) & 0x0f;
                        mask_lo |= bits_lo << (4 * lane);
                        mask_hi |= bits_hi << (4 * lane);
                    }
                    out[160 + 4 * t..164 + 4 * t].copy_from_slice(&mask_lo.to_le_bytes());
                    out[176 + 4 * t..180 + 4 * t].copy_from_slice(&mask_hi.to_le_bytes());
                }
            }
        }
    }
}

/// One-time governed repack of `Q8_0`/`Q5_0`/`Q4_0` rows into 8-row interleaved
/// groups. Parallelized across groups when `N / 8 >= 16`.
pub(super) fn repack(
    format: DotFormat,
    packed: &[u8],
    k: usize,
    n: usize,
    target: &mut [u8],
) -> Result<()> {
    let blocks = k.div_ceil(QK);
    let row_stride = blocks.checked_mul(format.bytes());
    if row_stride.and_then(|s| s.checked_mul(n)) != Some(packed.len())
        || rows8_bytes(format, k, n) != Some(target.len())
    {
        return Err(error(format!(
            "q8_0 rows8 repack storage does not match {format:?} K={k}, N={n}: packed {} bytes, target {} bytes; supply the exact weight and rows8_bytes target",
            packed.len(),
            target.len()
        )));
    }
    let row_stride = blocks * format.bytes();
    let num_groups = n / ROWS8;
    let group_stride = blocks * group_block_bytes(format);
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
                repack_one_group(format, packed, row_stride, g, group_out);
            }
        });
    } else {
        for (g, group_out) in target.chunks_exact_mut(group_stride).enumerate() {
            repack_one_group(format, packed, row_stride, g, group_out);
        }
    }
    Ok(())
}

#[inline(always)]
fn read_f32_le(block: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
}

#[inline(always)]
fn read_u32_le(block: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]])
}

/// Scalar reference over one repacked `rows8` group, bit-identical to
/// [`q8_0_row_dot_scalar`] for every lane.
fn rows8_dot_scalar(format: DotFormat, group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let g_bytes = group_block_bytes(format);
    let mut sums = [0.0f32; ROWS8];
    for (block, activation) in group
        .chunks_exact(g_bytes)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
    {
        let a_scale = half::f16::from_le_bytes([activation[0], activation[1]]).to_f32();
        let a = &activation[2..];
        let a_sum: i32 = a.iter().map(|&b| i32::from(b as i8)).sum();
        let mut dots = [0i32; ROWS8];
        match format {
            DotFormat::Q8_0 => {
                for t in 0..8 {
                    let base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let q = &block[base + 4 * lane..base + 4 * lane + 4];
                        let mut s = 0i32;
                        for j in 0..4 {
                            s += i32::from(q[j]) * i32::from(a[4 * t + j] as i8);
                        }
                        dots[lane] += s;
                    }
                }
                for dot in &mut dots {
                    *dot -= a_sum << 7;
                }
            }
            DotFormat::Q4_0 => {
                for t in 0..4 {
                    let base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let q = &block[base + 4 * lane..base + 4 * lane + 4];
                        let mut s = 0i32;
                        for j in 0..4 {
                            s += i32::from(q[j] & 0x0f) * i32::from(a[4 * t + j] as i8)
                                + i32::from(q[j] >> 4) * i32::from(a[16 + 4 * t + j] as i8);
                        }
                        dots[lane] += s;
                    }
                }
                for dot in &mut dots {
                    *dot -= a_sum << 3;
                }
            }
            DotFormat::Q5_0 => {
                for t in 0..4 {
                    let base = 32 + t * 32;
                    let mask_lo = read_u32_le(block, 160 + 4 * t);
                    let mask_hi = read_u32_le(block, 176 + 4 * t);
                    for lane in 0..ROWS8 {
                        let q = &block[base + 4 * lane..base + 4 * lane + 4];
                        let mut s = 0i32;
                        for j in 0..4 {
                            let bit_idx = 4 * lane + j;
                            let lo =
                                i32::from(q[j] & 0x0f) + (((mask_lo >> bit_idx) & 1) as i32 * 16);
                            let hi =
                                i32::from(q[j] >> 4) + (((mask_hi >> bit_idx) & 1) as i32 * 16);
                            s += lo * i32::from(a[4 * t + j] as i8)
                                + hi * i32::from(a[16 + 4 * t + j] as i8);
                        }
                        dots[lane] += s;
                    }
                }
                for dot in &mut dots {
                    *dot -= a_sum << 4;
                }
            }
        }
        for lane in 0..ROWS8 {
            let w_scale = read_f32_le(block, 4 * lane);
            sums[lane] += dots[lane] as f32 * (w_scale * a_scale);
        }
    }
    sums
}

/// Cold-path verification when any lane in `sums` is non-finite: re-evaluates
/// via `q8_0_row_dot_scalar` so non-finite weight scales produce the exact same
/// actionable error while finite-weight overflow preserves the exact result.
#[cold]
#[inline(never)]
fn verify_nonfinite_group(
    format: DotFormat,
    first_feature: usize,
    packed: &[u8],
    row_stride: usize,
    activations: &[u8],
) -> Result<[f32; ROWS8]> {
    let mut out = [0.0f32; ROWS8];
    for (lane, slot) in out.iter_mut().enumerate() {
        let feature = first_feature + lane;
        let w = &packed[feature * row_stride..(feature + 1) * row_stride];
        *slot = q8_0_row_dot_scalar(format, feature, w, activations)?;
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    pub(super) fn has_avx512_vnni_f16c() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c")
    }

    #[inline]
    pub(super) fn has_avx2_f16c() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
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
                    let mut acc =
                        _mm512_dpbusd_epi32(zero512, _mm512_and_si512(ql0, m0f), unsafe {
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
                    let a_sum =
                        unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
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
                    let a_sum =
                        unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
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
                    let a_sum =
                        unsafe { hsum256_i32(_mm256_dpbusd_epi32(zero256, ones256, a_vec)) };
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
                        let mut acc = _mm512_dpbusd_epi32(zero512, q_lo0, unsafe {
                            broadcast_a_pair(ap, 0, 1)
                        });
                        acc =
                            _mm512_dpbusd_epi32(acc, q_lo1, unsafe { broadcast_a_pair(ap, 2, 3) });
                        acc =
                            _mm512_dpbusd_epi32(acc, q_hi0, unsafe { broadcast_a_pair(ap, 4, 5) });
                        acc =
                            _mm512_dpbusd_epi32(acc, q_hi1, unsafe { broadcast_a_pair(ap, 6, 7) });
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
                        let mut acc = _mm512_dpbusd_epi32(zero512, q_lo0, unsafe {
                            broadcast_a_pair(ap, 0, 1)
                        });
                        acc =
                            _mm512_dpbusd_epi32(acc, q_lo1, unsafe { broadcast_a_pair(ap, 2, 3) });
                        acc =
                            _mm512_dpbusd_epi32(acc, q_hi0, unsafe { broadcast_a_pair(ap, 4, 5) });
                        acc =
                            _mm512_dpbusd_epi32(acc, q_hi1, unsafe { broadcast_a_pair(ap, 6, 7) });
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
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
            3, 3, 3,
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
                        let q_hi = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(ql), m0f),
                            hi_hi,
                        );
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
}

#[inline]
fn eval_group_m1(
    format: DotFormat,
    first_feature: usize,
    packed: &[u8],
    row_stride: usize,
    group: &[u8],
    activation: &[u8],
) -> Result<[f32; ROWS8]> {
    let dots = {
        #[cfg(target_arch = "x86_64")]
        {
            if simd::has_avx512_vnni_f16c() {
                // SAFETY: runtime detected avx512f/bw/vl/vnni + avx2 + f16c.
                unsafe { simd::rows8_dot_vnni(format, group, activation) }
            } else if simd::has_avx2_f16c() {
                // SAFETY: runtime detected avx2 + f16c.
                unsafe { simd::rows8_dot_avx2(format, group, activation) }
            } else {
                rows8_dot_scalar(format, group, activation)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            rows8_dot_scalar(format, group, activation)
        }
    };
    if dots.iter().all(|v| v.is_finite()) {
        Ok(dots)
    } else {
        verify_nonfinite_group(format, first_feature, packed, row_stride, activation)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn eval_group_gemm<const M: usize>(
    format: DotFormat,
    first_feature: usize,
    packed: &[u8],
    row_stride: usize,
    group: &[u8],
    activations: [&[u8]; M],
) -> Result<[[f32; ROWS8]; M]> {
    // SAFETY: caller verified `simd::has_avx512_vnni_f16c()`.
    let mut tile = unsafe { simd::rows8_gemm_vnni::<M>(format, group, activations) };
    for r in 0..M {
        if !tile[r].iter().all(|v| v.is_finite()) {
            tile[r] =
                verify_nonfinite_group(format, first_feature, packed, row_stride, activations[r])?;
        }
    }
    Ok(tile)
}

/// Fused M=1 `gate` + `up` + `SiLU(gate) * up` over a contiguous column strip
/// when both banks use the same `q8_0` `DotFormat` with persistent `rows8`
/// repacks: computes `(gate[0..8], up[0..8])` together via `rows16_dot_vnni_precomp`
/// (precomputing activation scales/sums once per strip and sharing activation
/// loads across gate & up), then applies `silu(gate) * up` and writes directly
/// into `dst`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_swiglu_strip_m1_rows8(
    dot_gate: super::IntegerRowDot,
    dot_up: super::IntegerRowDot,
    packed_gate: &[u8],
    rows8_gate: &[u8],
    packed_up: &[u8],
    rows8_up: &[u8],
    row_bytes: usize,
    n_ff: usize,
    bias_gate: Option<&[f32]>,
    bias_up: Option<&[f32]>,
    activation: &[u8],
    activation_stride: usize,
    col_start: usize,
    col_len: usize,
    dst: *mut f32,
) -> Result<bool> {
    let (super::IntegerKind::Q8_0(fmt_g), super::IntegerKind::Q8_0(fmt_u)) =
        (dot_gate.kind, dot_up.kind)
    else {
        return Ok(false);
    };
    if std::mem::discriminant(&fmt_g) != std::mem::discriminant(&fmt_u)
        || !simd::has_avx512_vnni_f16c()
    {
        return Ok(false);
    }
    let blocks = activation_stride / ACTIVATION_BYTES;
    let group_stride = blocks * group_block_bytes(fmt_g);
    let grouped = n_ff / ROWS8 * ROWS8;
    let col_end = col_start + col_len;
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || !col_start.is_multiple_of(ROWS8)
        || !col_end.is_multiple_of(ROWS8)
        || col_end > grouped
        || (n_ff / ROWS8).checked_mul(group_stride) != Some(rows8_gate.len())
        || rows8_gate.len() != rows8_up.len()
    {
        return Ok(false);
    }
    let mut scale_stack = [0.0f32; 256];
    let mut bias_stack = [0i32; 256];
    let mut scale_heap = Vec::new();
    let mut bias_heap = Vec::new();
    let (a_scales, a_bias): (&mut [f32], &mut [i32]) = if blocks <= scale_stack.len() {
        (&mut scale_stack[..blocks], &mut bias_stack[..blocks])
    } else {
        scale_heap.resize(blocks, 0.0);
        bias_heap.resize(blocks, 0);
        (&mut scale_heap, &mut bias_heap)
    };
    // SAFETY: `has_avx512_vnni_f16c()` verified above.
    unsafe { simd::precompute_m1_activation(fmt_g, activation, a_scales, a_bias) };

    const BATCH: usize = 128;
    let mut gate_buf = [0.0f32; BATCH];
    let mut up_buf = [0.0f32; BATCH];
    let mut silu_buf = [0.0f32; BATCH];
    let mut chunk_start = col_start;
    while chunk_start < col_end {
        let chunk_len = (col_end - chunk_start).min(BATCH);
        let mut off = 0usize;
        while off < chunk_len {
            let feature = chunk_start + off;
            let g_idx = feature / ROWS8;
            let g_gate = &rows8_gate[g_idx * group_stride..][..group_stride];
            let g_up = &rows8_up[g_idx * group_stride..][..group_stride];
            // SAFETY: `has_avx512_vnni_f16c()` verified above.
            let (mut gate_vals, mut up_vals) = unsafe {
                simd::rows16_dot_vnni_precomp(fmt_g, g_gate, g_up, activation, a_scales, a_bias)
            };
            if !gate_vals.iter().all(|v| v.is_finite()) {
                gate_vals =
                    verify_nonfinite_group(fmt_g, feature, packed_gate, row_bytes, activation)?;
            }
            if !up_vals.iter().all(|v| v.is_finite()) {
                up_vals = verify_nonfinite_group(fmt_u, feature, packed_up, row_bytes, activation)?;
            }
            if let Some(bg) = bias_gate {
                for i in 0..ROWS8 {
                    gate_vals[i] += bg[feature + i];
                }
            }
            if let Some(bu) = bias_up {
                for i in 0..ROWS8 {
                    up_vals[i] += bu[feature + i];
                }
            }
            gate_buf[off..off + ROWS8].copy_from_slice(&gate_vals);
            up_buf[off..off + ROWS8].copy_from_slice(&up_vals);
            off += ROWS8;
        }
        crate::kernels::activations::silu_f32_chunk(
            &gate_buf[..chunk_len],
            &mut silu_buf[..chunk_len],
        );
        // SAFETY: caller owns disjoint columns `col_start..col_end` in `dst`.
        unsafe {
            let out = dst.add(chunk_start);
            for i in 0..chunk_len {
                out.add(i).write(silu_buf[i] * up_buf[i]);
            }
        }
        chunk_start += chunk_len;
    }
    Ok(true)
}

/// Evaluate `features` over `rows` quantized `q8_0` activations using a
/// governed `rows8` repack for aligned 8-row groups and `IntegerRowDot::strip`
/// for any leading/trailing tail features.
#[allow(clippy::too_many_arguments)]
pub(super) fn strip_rows8(
    dot: super::IntegerRowDot,
    format: DotFormat,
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
    let group_stride = blocks * group_block_bytes(format);
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || (n / ROWS8).checked_mul(group_stride) != Some(rows8.len())
        || features.end > n
    {
        return Err(error(format!(
            "q8_0 rows8 strip requires {}-byte repack for {format:?} N={n}, features {features:?}; got {} repacked bytes with activation stride {activation_stride}",
            (n / ROWS8).saturating_mul(group_stride),
            rows8.len()
        )));
    }
    let grouped = n / ROWS8 * ROWS8;
    let activation =
        |row: usize| &activations[row * activation_stride..(row + 1) * activation_stride];
    #[cfg(target_arch = "x86_64")]
    let use_gemm = simd::has_avx512_vnni_f16c();

    #[cfg(target_arch = "x86_64")]
    if rows == 1 && use_gemm {
        let act = activation(0);
        let mut scale_stack = [0.0f32; 256];
        let mut bias_stack = [0i32; 256];
        let mut scale_heap = Vec::new();
        let mut bias_heap = Vec::new();
        let (a_scales, a_bias): (&mut [f32], &mut [i32]) = if blocks <= scale_stack.len() {
            (&mut scale_stack[..blocks], &mut bias_stack[..blocks])
        } else {
            scale_heap.resize(blocks, 0.0);
            bias_heap.resize(blocks, 0);
            (&mut scale_heap, &mut bias_heap)
        };
        // SAFETY: `use_gemm` verified avx512f/bw/vl/vnni + avx2 + f16c.
        unsafe { simd::precompute_m1_activation(format, act, a_scales, a_bias) };

        let mut feature = features.start;
        while feature < features.end {
            if feature.is_multiple_of(ROWS8) && feature + 2 * ROWS8 <= features.end.min(grouped) {
                let g0 = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                let g1 = &rows8[(feature / ROWS8 + 1) * group_stride..][..group_stride];
                // SAFETY: `use_gemm` verified avx512f/bw/vl/vnni + avx2 + f16c.
                let (mut d0, mut d1) =
                    unsafe { simd::rows16_dot_vnni_precomp(format, g0, g1, act, a_scales, a_bias) };
                if !d0.iter().all(|v| v.is_finite()) {
                    d0 = verify_nonfinite_group(format, feature, packed, row_bytes, act)?;
                }
                if !d1.iter().all(|v| v.is_finite()) {
                    d1 = verify_nonfinite_group(format, feature + ROWS8, packed, row_bytes, act)?;
                }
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
                // SAFETY: `use_gemm` verified avx512f/bw/vl/vnni + avx2 + f16c.
                let mut d0 =
                    unsafe { simd::rows8_dot_vnni_precomp(format, group, act, a_scales, a_bias) };
                if !d0.iter().all(|v| v.is_finite()) {
                    d0 = verify_nonfinite_group(format, feature, packed, row_bytes, act)?;
                }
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
                if use_gemm {
                    while row + GEMM_ROWS8 <= row_end {
                        let a8 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = eval_group_gemm::<GEMM_ROWS8>(
                            format, feature, packed, row_bytes, group, a8,
                        )?;
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS8;
                    }
                    while row + GEMM_ROWS4 <= row_end {
                        let a4 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = eval_group_gemm::<GEMM_ROWS4>(
                            format, feature, packed, row_bytes, group, a4,
                        )?;
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS4;
                    }
                }
                for r in row..row_end {
                    let dots =
                        eval_group_m1(format, feature, packed, row_bytes, group, activation(r))?;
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

/// Standalone `BlockQuantizedMatMul` `q8_0` projection using a persistent
/// governed `rows8` repack.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_rows8(
    format: BlockFormat,
    packed: &[u8],
    rows8: &[u8],
    input: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let dot_fmt = DotFormat::from_format(format)?;
    let blocks = k.div_ceil(QK);
    let stride = blocks
        .checked_mul(dot_fmt.bytes())
        .ok_or_else(|| error("q8_0 packed weight row byte count overflows; reduce K"))?;
    if rows.checked_mul(k) != Some(input.len())
        || n.checked_mul(stride) != Some(packed.len())
        || rows.checked_mul(n) != Some(output.len())
        || bias.is_some_and(|b| b.len() != n)
        || rows8_bytes(dot_fmt, k, n) != Some(rows8.len())
    {
        return Err(error(format!(
            "q8_0 rows8 projection storage does not match rows={rows}, K={k}, N={n}; supply exact activation, packed weight, rows8 repack, output and bias lengths"
        )));
    }
    let (_, activation_bytes) = q8_geometry(rows, k, n)?;
    let (_, activation_storage) = scratch.split_initialized_bytes(0, activation_bytes)?;
    if output.is_empty() {
        return Ok(());
    }
    let activations = prepare_activations(input, rows, k, activation_storage)?;
    let activation_stride = blocks * ACTIVATION_BYTES;
    let dot = super::IntegerRowDot {
        kind: super::IntegerKind::Q8_0(dot_fmt),
    };
    dispatch_row_major_columns(output, rows, n, &|first, count, out_ptr| {
        strip_rows8(
            dot,
            dot_fmt,
            packed,
            rows8,
            stride,
            n,
            activations,
            activation_stride,
            rows,
            first..first + count,
            |row, feature, val| {
                let b = bias.map_or(0., |b| b[feature]);
                // SAFETY: disjoint columns `first..first+count` across `0..rows`.
                unsafe {
                    *out_ptr.add(row * n + feature) = val + b;
                }
            },
        )
    })?;
    onnx_runtime_ep_api::record_kernel_variant!(
        "packed_projection.q8_0.rows8",
        "grouped Q8 activation integer dots over persistent rows8 repack: format={dot_fmt:?}, rows={rows}, K={k}, N={n}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::packed_projection::{IntegerKind, IntegerRowDot, quantize_q8_0_row};
    use onnx_runtime_ir::dequantize_packed::Format;

    fn block_format(fmt: DotFormat) -> BlockFormat {
        match fmt {
            DotFormat::Q8_0 => BlockFormat::Q8_0,
            DotFormat::Q4_0 => BlockFormat::Onnx(Format::Q4_0),
            DotFormat::Q5_0 => BlockFormat::Onnx(Format::Q5_0),
        }
    }

    fn make_packed(fmt: DotFormat, k: usize, n: usize, seed: u64) -> Vec<u8> {
        let blocks = k.div_ceil(QK);
        let b_bytes = fmt.bytes();
        let mut out = vec![0u8; n * blocks * b_bytes];
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for row in 0..n {
            for b in 0..blocks {
                let off = (row * blocks + b) * b_bytes;
                let scale = half::f16::from_f32((((next() % 19) as f32) - 9.0) * 0.03125 + 0.005);
                out[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                for byte in &mut out[off + 2..off + b_bytes] {
                    *byte = (next() & 0xff) as u8;
                }
            }
        }
        out
    }

    fn make_input(rows: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..rows * k)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s % 2001) as f32) - 1000.0) * 0.003
            })
            .collect()
    }

    #[test]
    fn q8_0_q5_0_q4_0_rows8_is_bit_identical_across_m1_gemm_tails_and_parallel_repack() {
        for fmt in [DotFormat::Q8_0, DotFormat::Q5_0, DotFormat::Q4_0] {
            let k = 96;
            let n = 139; // >= 16 groups (triggers parallel repack) + 3-row tail
            let packed = make_packed(fmt, k, n, 42 + fmt.bytes() as u64);
            let mut r8 = vec![0u8; rows8_bytes(fmt, k, n).unwrap()];
            repack(fmt, &packed, k, n, &mut r8).unwrap();

            let row_bytes = k.div_ceil(QK) * fmt.bytes();
            let act_stride = k.div_ceil(QK) * ACTIVATION_BYTES;
            let dot = IntegerRowDot {
                kind: IntegerKind::Q8_0(fmt),
            };
            let bfmt = block_format(fmt);
            let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 60.0) * 0.01).collect();

            for rows in [1usize, 5, 11] {
                let x = make_input(rows, k, 100 + rows as u64);
                let mut acts = vec![0u8; rows * act_stride];
                for r in 0..rows {
                    quantize_q8_0_row(
                        r,
                        &x[r * k..(r + 1) * k],
                        &mut acts[r * act_stride..(r + 1) * act_stride],
                    )
                    .unwrap();
                }

                // Poison with NaN so any unwritten element fails loudly.
                let mut actual = vec![f32::NAN; rows * n];
                let mut scratch_f32 = vec![0.0f32; 16 * 1024];
                let mut scratch = ProjectionScratch::test_binding(&mut scratch_f32);
                project_rows8(
                    bfmt,
                    &packed,
                    &r8,
                    &x,
                    rows,
                    k,
                    n,
                    Some(&bias),
                    &mut scratch,
                    &mut actual,
                )
                .unwrap();

                for r in 0..rows {
                    let act = &acts[r * act_stride..(r + 1) * act_stride];
                    for f in 0..n {
                        let w = &packed[f * row_bytes..(f + 1) * row_bytes];
                        let want = q8_0_row_dot_scalar(fmt, f, w, act).unwrap() + bias[f];
                        assert_eq!(
                            actual[r * n + f].to_bits(),
                            want.to_bits(),
                            "format={fmt:?} rows={rows} r={r} f={f}"
                        );
                    }
                }

                // Unaligned strip slice crossing group boundaries.
                let mut unaligned = vec![f32::NAN; rows * n];
                strip_rows8(
                    dot,
                    fmt,
                    &packed,
                    &r8,
                    row_bytes,
                    n,
                    &acts,
                    act_stride,
                    rows,
                    3..n - 2,
                    |r, f, v| unaligned[r * n + f] = v,
                )
                .unwrap();
                for r in 0..rows {
                    let act = &acts[r * act_stride..(r + 1) * act_stride];
                    for f in 3..n - 2 {
                        let w = &packed[f * row_bytes..(f + 1) * row_bytes];
                        let want = q8_0_row_dot_scalar(fmt, f, w, act).unwrap();
                        assert_eq!(
                            unaligned[r * n + f].to_bits(),
                            want.to_bits(),
                            "unaligned format={fmt:?} rows={rows} r={r} f={f}"
                        );
                    }
                }
            }

            // Non-finite weight scale must still return an actionable error.
            let mut bad_packed = packed.clone();
            bad_packed[row_bytes * 9..row_bytes * 9 + 2]
                .copy_from_slice(&half::f16::NAN.to_le_bytes());
            let mut bad_r8 = vec![0u8; rows8_bytes(fmt, k, n).unwrap()];
            repack(fmt, &bad_packed, k, n, &mut bad_r8).unwrap();
            let x = make_input(1, k, 999);
            let mut out = vec![f32::NAN; n];
            let mut scratch_f32 = vec![0.0f32; 16 * 1024];
            let mut scratch = ProjectionScratch::test_binding(&mut scratch_f32);
            let err = project_rows8(
                bfmt,
                &bad_packed,
                &bad_r8,
                &x,
                1,
                k,
                n,
                None,
                &mut scratch,
                &mut out,
            )
            .expect_err("non-finite weight scale must fail");
            assert!(err.to_string().contains("non-finite scale"), "{err}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fused_swiglu_m1_rows8_matches_scalar_silu_product_bit_for_bit() {
        for fmt in [DotFormat::Q8_0, DotFormat::Q5_0, DotFormat::Q4_0] {
            let k = 64;
            let n_ff = 128;
            let w_gate = make_packed(fmt, k, n_ff, 701 + fmt.bytes() as u64);
            let w_up = make_packed(fmt, k, n_ff, 907 + fmt.bytes() as u64);
            let mut rg = vec![0u8; rows8_bytes(fmt, k, n_ff).unwrap()];
            let mut ru = vec![0u8; rows8_bytes(fmt, k, n_ff).unwrap()];
            repack(fmt, &w_gate, k, n_ff, &mut rg).unwrap();
            repack(fmt, &w_up, k, n_ff, &mut ru).unwrap();
            let bg: Vec<f32> = (0..n_ff).map(|i| (i as f32 - 30.0) * 0.02).collect();
            let bu: Vec<f32> = (0..n_ff).map(|i| (30.0 - i as f32) * 0.015).collect();
            let x = make_input(1, k, 314);
            let act_stride = k.div_ceil(QK) * ACTIVATION_BYTES;
            let mut act = vec![0u8; act_stride];
            quantize_q8_0_row(0, &x, &mut act).unwrap();

            let row_bytes = k.div_ceil(QK) * fmt.bytes();
            let dot = IntegerRowDot {
                kind: IntegerKind::Q8_0(fmt),
            };
            let mut out = vec![f32::NAN; n_ff];
            let handled = try_swiglu_strip_m1_rows8(
                dot,
                dot,
                &w_gate,
                &rg,
                &w_up,
                &ru,
                row_bytes,
                n_ff,
                Some(&bg),
                Some(&bu),
                &act,
                act_stride,
                0,
                n_ff,
                out.as_mut_ptr(),
            )
            .unwrap();
            if handled {
                let mut g_ref = vec![0.0f32; n_ff];
                let mut u_ref = vec![0.0f32; n_ff];
                for f in 0..n_ff {
                    g_ref[f] = q8_0_row_dot_scalar(
                        fmt,
                        f,
                        &w_gate[f * row_bytes..(f + 1) * row_bytes],
                        &act,
                    )
                    .unwrap()
                        + bg[f];
                    u_ref[f] = q8_0_row_dot_scalar(
                        fmt,
                        f,
                        &w_up[f * row_bytes..(f + 1) * row_bytes],
                        &act,
                    )
                    .unwrap()
                        + bu[f];
                }
                let mut s_ref = vec![0.0f32; n_ff];
                crate::kernels::activations::silu_f32_chunk(&g_ref, &mut s_ref);
                for f in 0..n_ff {
                    assert_eq!(
                        out[f].to_bits(),
                        (s_ref[f] * u_ref[f]).to_bits(),
                        "swiglu format={fmt:?} f={f}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_q8_0_rows8_does_not_saturate_at_signed_byte_extremes() {
        if !simd::has_avx2_f16c() {
            return;
        }
        let k = 32;
        let n = 8;
        let mut packed = vec![0u8; n * 34];
        let one = half::f16::from_f32(1.0).to_le_bytes();
        for row in 0..n {
            let off = row * 34;
            packed[off..off + 2].copy_from_slice(&one);
            let w_val: i8 = match row % 4 {
                0 => 127,
                1 => -128,
                2 => -127,
                _ => 126,
            };
            packed[off + 2..off + 34].fill(w_val as u8);
        }
        let mut act = vec![0u8; 34];
        act[..2].copy_from_slice(&one);
        act[2..34].fill(127i8 as u8);

        let mut r8 = vec![0u8; rows8_bytes(DotFormat::Q8_0, k, n).unwrap()];
        repack(DotFormat::Q8_0, &packed, k, n, &mut r8).unwrap();
        let got = unsafe { simd::rows8_dot_avx2(DotFormat::Q8_0, &r8, &act) };
        for row in 0..n {
            let want = q8_0_row_dot_scalar(
                DotFormat::Q8_0,
                row,
                &packed[row * 34..(row + 1) * 34],
                &act,
            )
            .unwrap();
            assert_eq!(got[row].to_bits(), want.to_bits(), "row={row}");
        }
    }
}
