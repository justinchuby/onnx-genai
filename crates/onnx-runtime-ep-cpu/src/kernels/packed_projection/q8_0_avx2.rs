//! x86_64 SIMD integer block dots for `activation_arithmetic='q8_0'`.
//!
//! Runtime-dispatched across AVX-512 VNNI + F16C, AVX2 + F16C, and plain AVX2.
//! Each 32-value block sum is computed exactly in `i32` (as in the portable
//! dot), then combined with the identical unfused f32 expression and block
//! order, so outputs are bit-identical to the scalar path.
use super::{ACTIVATION_BYTES, DotFormat, error, q8_0_row_dot_scalar};
use onnx_runtime_ep_api::Result;
use std::arch::x86_64::*;

pub(super) const FEATURES8: usize = 8;
pub(super) const FEATURES4: usize = 4;
pub(super) const ROWS8: usize = 8;

#[inline]
pub(super) fn has_rows8_features8() -> bool {
    has_avx512_vnni_f16c()
}

#[inline]
fn has_avx512_vnni_f16c() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
        && std::arch::is_x86_feature_detected!("f16c")
}

#[inline]
fn has_avx2_f16c() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
}

#[inline(always)]
fn read_u16_le(block: &[u8]) -> u16 {
    u16::from_le_bytes([block[0], block[1]])
}

#[inline(always)]
fn is_f16_nonfinite(bits: u16) -> bool {
    (bits & 0x7c00) == 0x7c00
}

/// Exact `sum(w_i * a_i)` for 32 signed bytes using AVX2. `sign(a, w)` moves
/// the weight sign onto the activation so `maddubs` sees `|w|` (as unsigned,
/// keeping -128 exact) and pair sums stay below `2 * 128 * 127`.
#[inline(always)]
unsafe fn signed_dot_avx2(w: __m256i, a: __m256i) -> __m256i {
    // SAFETY: called only from AVX2-enabled functions.
    unsafe {
        let magnitude = _mm256_sign_epi8(w, w);
        let signed = _mm256_sign_epi8(a, w);
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(magnitude, signed),
            _mm256_set1_epi16(1),
        )
    }
}

/// Exact `sum(w_i * a_i)` for 32 signed bytes using AVX-512 VNNI (256-bit EVEX
/// `vpdpbusd`). Returns 8 `i32` partial sums whose sum equals the exact `i32` dot.
#[inline]
#[target_feature(enable = "avx2,avx512vl,avx512vnni")]
unsafe fn signed_dot_vnni(w: __m256i, a: __m256i) -> __m256i {
    let magnitude = _mm256_sign_epi8(w, w);
    let signed = _mm256_sign_epi8(a, w);
    _mm256_dpbusd_epi32(_mm256_setzero_si256(), magnitude, signed)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q4_0_dot_avx2(weight: &[u8], a: __m256i) -> __m256i {
    let packed = unsafe { _mm_loadu_si128(weight.as_ptr().add(2).cast()) };
    let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
    let q = _mm256_and_si256(nibbles, _mm256_set1_epi8(0x0f));
    let ones = _mm256_set1_epi16(1);
    let products = _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), ones);
    let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), ones);
    _mm256_sub_epi32(products, _mm256_slli_epi32::<3>(sums))
}

#[inline]
#[target_feature(enable = "avx2,avx512vl,avx512vnni")]
unsafe fn q4_0_dot_vnni(weight: &[u8], a: __m256i) -> __m256i {
    let packed = unsafe { _mm_loadu_si128(weight.as_ptr().add(2).cast()) };
    let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
    let q = _mm256_and_si256(nibbles, _mm256_set1_epi8(0x0f));
    let zero = _mm256_setzero_si256();
    let products = _mm256_dpbusd_epi32(zero, q, a);
    let sums = _mm256_dpbusd_epi32(zero, _mm256_set1_epi8(1), a);
    _mm256_sub_epi32(products, _mm256_slli_epi32::<3>(sums))
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q5_0_unpack_avx2(weight: &[u8]) -> __m256i {
    let packed = unsafe { _mm_loadu_si128(weight.as_ptr().add(6).cast()) };
    let nibbles = _mm256_and_si256(
        _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed),
        _mm256_set1_epi8(0x0f),
    );
    let qh = i32::from_le_bytes([weight[2], weight[3], weight[4], weight[5]]);
    let qh_vec = _mm256_set1_epi32(qh);
    let byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
        3, 3,
    );
    let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let hi_bits = _mm256_and_si256(
        _mm256_cmpeq_epi8(
            _mm256_and_si256(_mm256_shuffle_epi8(qh_vec, byte_sel), bit_mask),
            bit_mask,
        ),
        _mm256_set1_epi8(0x10),
    );
    _mm256_or_si256(nibbles, hi_bits)
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q5_0_dot_avx2(weight: &[u8], a: __m256i) -> __m256i {
    let q = unsafe { q5_0_unpack_avx2(weight) };
    let ones = _mm256_set1_epi16(1);
    let products = _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), ones);
    let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), ones);
    _mm256_sub_epi32(products, _mm256_slli_epi32::<4>(sums))
}

#[inline]
#[target_feature(enable = "avx2,avx512bw,avx512vl,avx512vnni")]
unsafe fn q5_0_unpack_vnni(weight: &[u8]) -> __m256i {
    let packed = unsafe { _mm_loadu_si128(weight.as_ptr().add(6).cast()) };
    let nibbles = _mm256_and_si256(
        _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed),
        _mm256_set1_epi8(0x0f),
    );
    let qh = u32::from_le_bytes([weight[2], weight[3], weight[4], weight[5]]);
    let hi_bits = _mm256_maskz_set1_epi8(qh, 0x10);
    _mm256_or_si256(nibbles, hi_bits)
}

#[inline]
#[target_feature(enable = "avx2,avx512bw,avx512vl,avx512vnni")]
unsafe fn q5_0_dot_vnni(weight: &[u8], a: __m256i) -> __m256i {
    let q = unsafe { q5_0_unpack_vnni(weight) };
    let zero = _mm256_setzero_si256();
    let products = _mm256_dpbusd_epi32(zero, q, a);
    let sums = _mm256_dpbusd_epi32(zero, _mm256_set1_epi8(1), a);
    _mm256_sub_epi32(products, _mm256_slli_epi32::<4>(sums))
}

#[inline(always)]
unsafe fn horizontal_sum(value: __m256i) -> i32 {
    // SAFETY: called only from AVX2-enabled functions.
    unsafe {
        let sum = _mm_add_epi32(
            _mm256_castsi256_si128(value),
            _mm256_extracti128_si256::<1>(value),
        );
        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b0100_1110>(sum));
        let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b1011_0001>(sum));
        _mm_cvtsi128_si32(sum)
    }
}

/// Reduce 4 `__m256i` vectors (each holding 8 `i32` partial sums) into one
/// `__m128i` holding `[sum(a0), sum(a1), sum(a2), sum(a3)]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
    _mm_add_epi32(
        _mm256_castsi256_si128(halves),
        _mm256_extracti128_si256::<1>(halves),
    )
}

/// Reduce 8 `__m256i` vectors into one `__m256i` holding `[sum(a0)..sum(a7)]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum8(a: [__m256i; 8]) -> __m256i {
    let u0 = _mm256_hadd_epi32(_mm256_hadd_epi32(a[0], a[1]), _mm256_hadd_epi32(a[2], a[3]));
    let u1 = _mm256_hadd_epi32(_mm256_hadd_epi32(a[4], a[5]), _mm256_hadd_epi32(a[6], a[7]));
    _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(u0, u1),
        _mm256_permute2x128_si256::<0x31>(u0, u1),
    )
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16_to_f32_scalar_hw(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(bits))))
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16x4_to_f32(b: [u16; 4]) -> __m128 {
    let packed = _mm_set_epi16(
        0,
        0,
        0,
        0,
        b[3] as i16,
        b[2] as i16,
        b[1] as i16,
        b[0] as i16,
    );
    _mm_cvtph_ps(packed)
}

#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn f16x8_to_f32(b: [u16; 8]) -> __m256 {
    let packed = _mm_set_epi16(
        b[7] as i16,
        b[6] as i16,
        b[5] as i16,
        b[4] as i16,
        b[3] as i16,
        b[2] as i16,
        b[1] as i16,
        b[0] as i16,
    );
    _mm256_cvtph_ps(packed)
}

fn nonfinite_weight_error(
    format: DotFormat,
    first_feature: usize,
    weights: &[&[u8]],
    activations: &[u8],
) -> Result<()> {
    for (lane, w) in weights.iter().enumerate() {
        let _ = q8_0_row_dot_scalar(format, first_feature + lane, w, activations)?;
    }
    Err(error("q8_0 projection weight has non-finite scale"))
}

/// Reduce 4 AVX-512 `__m512i` vectors — each holding `[row_even (8 i32) | row_odd (8 i32)]` —
/// into one `__m256i` holding `[sum(r0), sum(r1), ..., sum(r7)]` without slow `vphaddd`.
#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2")]
unsafe fn hsum8_zmm4(p01: __m512i, p23: __m512i, p45: __m512i, p67: __m512i) -> __m256i {
    let s02 = _mm512_add_epi32(
        _mm512_unpacklo_epi32(p01, p23),
        _mm512_unpackhi_epi32(p01, p23),
    );
    let s46 = _mm512_add_epi32(
        _mm512_unpacklo_epi32(p45, p67),
        _mm512_unpackhi_epi32(p45, p67),
    );
    let q = _mm512_add_epi32(
        _mm512_unpacklo_epi64(s02, s46),
        _mm512_unpackhi_epi64(s02, s46),
    );
    let even = _mm_add_epi32(
        _mm512_extracti32x4_epi32::<0>(q),
        _mm512_extracti32x4_epi32::<1>(q),
    );
    let odd = _mm_add_epi32(
        _mm512_extracti32x4_epi32::<2>(q),
        _mm512_extracti32x4_epi32::<3>(q),
    );
    _mm256_set_m128i(_mm_unpackhi_epi32(even, odd), _mm_unpacklo_epi32(even, odd))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
unsafe fn q8_0_pair_u8_512(w0: &[u8], w1: &[u8], sign_flip: __m512i) -> __m512i {
    let v0 = unsafe { _mm256_loadu_si256(w0.as_ptr().add(2).cast()) };
    let v1 = unsafe { _mm256_loadu_si256(w1.as_ptr().add(2).cast()) };
    _mm512_xor_si512(
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v0), v1),
        sign_flip,
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
unsafe fn q4_0_pair_u8_512(w0: &[u8], w1: &[u8], m4: __m512i) -> __m512i {
    let p0 = unsafe { _mm_loadu_si128(w0.as_ptr().add(2).cast()) };
    let p1 = unsafe { _mm_loadu_si128(w1.as_ptr().add(2).cast()) };
    let n0 = _mm256_set_m128i(_mm_srli_epi16::<4>(p0), p0);
    let n1 = _mm256_set_m128i(_mm_srli_epi16::<4>(p1), p1);
    _mm512_and_si512(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(n0), n1), m4)
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
unsafe fn q5_0_pair_u8_512(w0: &[u8], w1: &[u8], m4: __m512i) -> __m512i {
    let p0 = unsafe { _mm_loadu_si128(w0.as_ptr().add(6).cast()) };
    let p1 = unsafe { _mm_loadu_si128(w1.as_ptr().add(6).cast()) };
    let n0 = _mm256_set_m128i(_mm_srli_epi16::<4>(p0), p0);
    let n1 = _mm256_set_m128i(_mm_srli_epi16::<4>(p1), p1);
    let nibbles = _mm512_and_si512(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(n0), n1), m4);
    let qh0 = u32::from_le_bytes([w0[2], w0[3], w0[4], w0[5]]);
    let qh1 = u32::from_le_bytes([w1[2], w1[3], w1[4], w1[5]]);
    let qh = u64::from(qh0) | (u64::from(qh1) << 32);
    _mm512_or_si512(nibbles, _mm512_maskz_set1_epi8(qh, 0x10))
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
unsafe fn pack_u16x8(b: [u16; 8]) -> __m128i {
    _mm_set_epi16(
        b[7] as i16,
        b[6] as i16,
        b[5] as i16,
        b[4] as i16,
        b[3] as i16,
        b[2] as i16,
        b[1] as i16,
        b[0] as i16,
    )
}

// ============================================================================
// 8 weight rows x 1 activation row (M=1 decode hot path)
// ============================================================================

#[target_feature(enable = "avx512f,avx2,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn features8_dot_vnni(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES8],
    activations: &[u8],
) -> Result<[f32; FEATURES8]> {
    let w_bytes = format.bytes();
    let mut sums = _mm256_setzero_ps();
    let zero512 = _mm512_setzero_si512();
    let zero256 = _mm256_setzero_si256();
    let ones256 = _mm256_set1_epi8(1);
    let m4 = _mm512_set1_epi8(0x0f);
    let sign_flip = _mm512_set1_epi8(i8::MIN);
    let exp_mask = _mm_set1_epi16(0x7c00u16 as i16);
    for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
        let off = block * w_bytes;
        let w_blocks: [&[u8]; FEATURES8] = std::array::from_fn(|i| &weights[i][off..off + w_bytes]);
        let s_bits: [u16; FEATURES8] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        let s_vec = unsafe { pack_u16x8(s_bits) };
        if _mm_cmpeq_epi16_mask(_mm_and_si128(s_vec, exp_mask), exp_mask) != 0 {
            nonfinite_weight_error(format, first_feature, &weights, activations)?;
        }
        let act_scale = _mm256_set1_ps(unsafe { f16_to_f32_scalar_hw(read_u16_le(activation)) });
        let w_scales = _mm256_cvtph_ps(s_vec);
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(2).cast()) };
        let a_512 = _mm512_broadcast_i64x4(a);
        let a_sum = unsafe { horizontal_sum(_mm256_dpbusd_epi32(zero256, ones256, a)) };
        let (p01, p23, p45, p67, bias_shift): (__m512i, __m512i, __m512i, __m512i, u32) =
            match format {
                DotFormat::Q8_0 => (
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q8_0_pair_u8_512(w_blocks[0], w_blocks[1], sign_flip) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q8_0_pair_u8_512(w_blocks[2], w_blocks[3], sign_flip) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q8_0_pair_u8_512(w_blocks[4], w_blocks[5], sign_flip) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q8_0_pair_u8_512(w_blocks[6], w_blocks[7], sign_flip) },
                        a_512,
                    ),
                    7,
                ),
                DotFormat::Q4_0 => (
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q4_0_pair_u8_512(w_blocks[0], w_blocks[1], m4) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q4_0_pair_u8_512(w_blocks[2], w_blocks[3], m4) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q4_0_pair_u8_512(w_blocks[4], w_blocks[5], m4) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q4_0_pair_u8_512(w_blocks[6], w_blocks[7], m4) },
                        a_512,
                    ),
                    3,
                ),
                DotFormat::Q5_0 => (
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q5_0_pair_u8_512(w_blocks[0], w_blocks[1], m4) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q5_0_pair_u8_512(w_blocks[2], w_blocks[3], m4) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q5_0_pair_u8_512(w_blocks[4], w_blocks[5], m4) },
                        a_512,
                    ),
                    _mm512_dpbusd_epi32(
                        zero512,
                        unsafe { q5_0_pair_u8_512(w_blocks[6], w_blocks[7], m4) },
                        a_512,
                    ),
                    4,
                ),
            };
        let dots = _mm256_sub_epi32(
            unsafe { hsum8_zmm4(p01, p23, p45, p67) },
            _mm256_set1_epi32(a_sum << bias_shift),
        );
        let scales = _mm256_mul_ps(w_scales, act_scale);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; FEATURES8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    Ok(out)
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn features8_dot_avx2_f16c(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES8],
    activations: &[u8],
) -> Result<[f32; FEATURES8]> {
    let w_bytes = format.bytes();
    let mut sums = _mm256_setzero_ps();
    for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
        let off = block * w_bytes;
        let w_blocks: [&[u8]; FEATURES8] = std::array::from_fn(|i| &weights[i][off..off + w_bytes]);
        let s_bits: [u16; FEATURES8] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations)?;
        }
        let act_scale = _mm256_set1_ps(unsafe { f16_to_f32_scalar_hw(read_u16_le(activation)) });
        let w_scales = unsafe { f16x8_to_f32(s_bits) };
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(2).cast()) };
        let partials: [__m256i; FEATURES8] = match format {
            DotFormat::Q8_0 => std::array::from_fn(|i| unsafe {
                let w = _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast());
                signed_dot_avx2(w, a)
            }),
            DotFormat::Q4_0 => std::array::from_fn(|i| unsafe { q4_0_dot_avx2(w_blocks[i], a) }),
            DotFormat::Q5_0 => std::array::from_fn(|i| unsafe { q5_0_dot_avx2(w_blocks[i], a) }),
        };
        let dots = unsafe { hsum8(partials) };
        let scales = _mm256_mul_ps(w_scales, act_scale);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; FEATURES8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    Ok(out)
}

#[target_feature(enable = "avx2")]
unsafe fn features8_dot_avx2(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES8],
    activations: &[u8],
) -> Result<[f32; FEATURES8]> {
    let w_bytes = format.bytes();
    let mut sums = _mm256_setzero_ps();
    for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
        let off = block * w_bytes;
        let w_blocks: [&[u8]; FEATURES8] = std::array::from_fn(|i| &weights[i][off..off + w_bytes]);
        let s_bits: [u16; FEATURES8] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations)?;
        }
        let act_scale = _mm256_set1_ps(half::f16::from_bits(read_u16_le(activation)).to_f32());
        let w_scales_arr: [f32; FEATURES8] =
            std::array::from_fn(|i| half::f16::from_bits(s_bits[i]).to_f32());
        let w_scales = unsafe { _mm256_loadu_ps(w_scales_arr.as_ptr()) };
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(2).cast()) };
        let partials: [__m256i; FEATURES8] = match format {
            DotFormat::Q8_0 => std::array::from_fn(|i| unsafe {
                let w = _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast());
                signed_dot_avx2(w, a)
            }),
            DotFormat::Q4_0 => std::array::from_fn(|i| unsafe { q4_0_dot_avx2(w_blocks[i], a) }),
            DotFormat::Q5_0 => std::array::from_fn(|i| unsafe { q5_0_dot_avx2(w_blocks[i], a) }),
        };
        let dots = unsafe { hsum8(partials) };
        let scales = _mm256_mul_ps(w_scales, act_scale);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; FEATURES8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    Ok(out)
}

pub(super) fn features8_dot(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES8],
    activations: &[u8],
) -> Result<[f32; FEATURES8]> {
    if has_avx512_vnni_f16c() {
        // SAFETY: runtime detected avx512f/bw/vl/vnni + f16c.
        return unsafe { features8_dot_vnni(format, first_feature, weights, activations) };
    }
    if has_avx2_f16c() {
        // SAFETY: runtime detected avx2 + f16c.
        return unsafe { features8_dot_avx2_f16c(format, first_feature, weights, activations) };
    }
    // SAFETY: caller verified avx2.
    unsafe { features8_dot_avx2(format, first_feature, weights, activations) }
}

// ============================================================================
// 4 weight rows x 1 activation row
// ============================================================================

#[target_feature(enable = "avx2,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn features4_dot_vnni(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: &[u8],
) -> Result<[f32; FEATURES4]> {
    let w_bytes = format.bytes();
    let mut sums = _mm_setzero_ps();
    for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
        let off = block * w_bytes;
        let w_blocks: [&[u8]; FEATURES4] = std::array::from_fn(|i| &weights[i][off..off + w_bytes]);
        let s_bits: [u16; FEATURES4] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations)?;
        }
        let act_scale = _mm_set1_ps(unsafe { f16_to_f32_scalar_hw(read_u16_le(activation)) });
        let w_scales = unsafe { f16x4_to_f32(s_bits) };
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(2).cast()) };
        let [p0, p1, p2, p3]: [__m256i; FEATURES4] = match format {
            DotFormat::Q8_0 => std::array::from_fn(|i| unsafe {
                let w = _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast());
                signed_dot_vnni(w, a)
            }),
            DotFormat::Q4_0 => std::array::from_fn(|i| unsafe { q4_0_dot_vnni(w_blocks[i], a) }),
            DotFormat::Q5_0 => std::array::from_fn(|i| unsafe { q5_0_dot_vnni(w_blocks[i], a) }),
        };
        let dots = unsafe { hsum4(p0, p1, p2, p3) };
        let scales = _mm_mul_ps(w_scales, act_scale);
        sums = _mm_add_ps(sums, _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; FEATURES4];
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), sums) };
    Ok(out)
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn features4_dot_avx2_f16c(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: &[u8],
) -> Result<[f32; FEATURES4]> {
    let w_bytes = format.bytes();
    let mut sums = _mm_setzero_ps();
    for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
        let off = block * w_bytes;
        let w_blocks: [&[u8]; FEATURES4] = std::array::from_fn(|i| &weights[i][off..off + w_bytes]);
        let s_bits: [u16; FEATURES4] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations)?;
        }
        let act_scale = _mm_set1_ps(unsafe { f16_to_f32_scalar_hw(read_u16_le(activation)) });
        let w_scales = unsafe { f16x4_to_f32(s_bits) };
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(2).cast()) };
        let [p0, p1, p2, p3]: [__m256i; FEATURES4] = match format {
            DotFormat::Q8_0 => std::array::from_fn(|i| unsafe {
                let w = _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast());
                signed_dot_avx2(w, a)
            }),
            DotFormat::Q4_0 => std::array::from_fn(|i| unsafe { q4_0_dot_avx2(w_blocks[i], a) }),
            DotFormat::Q5_0 => std::array::from_fn(|i| unsafe { q5_0_dot_avx2(w_blocks[i], a) }),
        };
        let dots = unsafe { hsum4(p0, p1, p2, p3) };
        let scales = _mm_mul_ps(w_scales, act_scale);
        sums = _mm_add_ps(sums, _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; FEATURES4];
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), sums) };
    Ok(out)
}

#[target_feature(enable = "avx2")]
unsafe fn features4_dot_avx2(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: &[u8],
) -> Result<[f32; FEATURES4]> {
    let w_bytes = format.bytes();
    let mut sums = _mm_setzero_ps();
    for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
        let off = block * w_bytes;
        let w_blocks: [&[u8]; FEATURES4] = std::array::from_fn(|i| &weights[i][off..off + w_bytes]);
        let s_bits: [u16; FEATURES4] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations)?;
        }
        let act_scale = _mm_set1_ps(half::f16::from_bits(read_u16_le(activation)).to_f32());
        let w_scales_arr: [f32; FEATURES4] =
            std::array::from_fn(|i| half::f16::from_bits(s_bits[i]).to_f32());
        let w_scales = unsafe { _mm_loadu_ps(w_scales_arr.as_ptr()) };
        let a = unsafe { _mm256_loadu_si256(activation.as_ptr().add(2).cast()) };
        let [p0, p1, p2, p3]: [__m256i; FEATURES4] = match format {
            DotFormat::Q8_0 => std::array::from_fn(|i| unsafe {
                let w = _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast());
                signed_dot_avx2(w, a)
            }),
            DotFormat::Q4_0 => std::array::from_fn(|i| unsafe { q4_0_dot_avx2(w_blocks[i], a) }),
            DotFormat::Q5_0 => std::array::from_fn(|i| unsafe { q5_0_dot_avx2(w_blocks[i], a) }),
        };
        let dots = unsafe { hsum4(p0, p1, p2, p3) };
        let scales = _mm_mul_ps(w_scales, act_scale);
        sums = _mm_add_ps(sums, _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
    }
    let mut out = [0.0f32; FEATURES4];
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), sums) };
    Ok(out)
}

pub(super) fn features4_dot(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: &[u8],
) -> Result<[f32; FEATURES4]> {
    if has_avx512_vnni_f16c() {
        return unsafe { features4_dot_vnni(format, first_feature, weights, activations) };
    }
    if has_avx2_f16c() {
        return unsafe { features4_dot_avx2_f16c(format, first_feature, weights, activations) };
    }
    unsafe { features4_dot_avx2(format, first_feature, weights, activations) }
}

// ============================================================================
// 8 activation rows x 8 weight rows (AVX-512 VNNI prefill GEMM: 64 outputs/tile)
// ============================================================================

#[target_feature(enable = "avx512f,avx2,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn rows8_features8_dot_vnni(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES8],
    activations: [&[u8]; ROWS8],
) -> Result<[[f32; FEATURES8]; ROWS8]> {
    let w_bytes = format.bytes();
    let blocks = activations[0].len() / ACTIVATION_BYTES;
    let mut sums = [_mm256_setzero_ps(); ROWS8];
    let ones256 = _mm256_set1_epi8(1);
    let zero256 = _mm256_setzero_si256();
    let zero512 = _mm512_setzero_si512();
    let m4 = _mm512_set1_epi8(0x0f);
    let sign_flip = _mm512_set1_epi8(i8::MIN);
    let exp_mask = _mm_set1_epi16(0x7c00u16 as i16);
    for block in 0..blocks {
        let w_off = block * w_bytes;
        let a_off = block * ACTIVATION_BYTES;
        let w_blocks: [&[u8]; FEATURES8] =
            std::array::from_fn(|i| &weights[i][w_off..w_off + w_bytes]);
        let s_bits: [u16; FEATURES8] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        let s_vec = unsafe { pack_u16x8(s_bits) };
        if _mm_cmpeq_epi16_mask(_mm_and_si128(s_vec, exp_mask), exp_mask) != 0 {
            nonfinite_weight_error(format, first_feature, &weights, activations[0])?;
        }
        let w_scales = _mm256_cvtph_ps(s_vec);
        let a_blocks: [&[u8]; ROWS8] =
            std::array::from_fn(|r| &activations[r][a_off..a_off + ACTIVATION_BYTES]);
        let a_sbits: [u16; ROWS8] = std::array::from_fn(|r| read_u16_le(a_blocks[r]));
        let a_scales_vec = _mm256_cvtph_ps(unsafe { pack_u16x8(a_sbits) });
        let mut a_scales = [0.0f32; ROWS8];
        unsafe { _mm256_storeu_ps(a_scales.as_mut_ptr(), a_scales_vec) };
        let (w01, w23, w45, w67, bias_shift): (__m512i, __m512i, __m512i, __m512i, u32) =
            match format {
                DotFormat::Q8_0 => (
                    unsafe { q8_0_pair_u8_512(w_blocks[0], w_blocks[1], sign_flip) },
                    unsafe { q8_0_pair_u8_512(w_blocks[2], w_blocks[3], sign_flip) },
                    unsafe { q8_0_pair_u8_512(w_blocks[4], w_blocks[5], sign_flip) },
                    unsafe { q8_0_pair_u8_512(w_blocks[6], w_blocks[7], sign_flip) },
                    7,
                ),
                DotFormat::Q4_0 => (
                    unsafe { q4_0_pair_u8_512(w_blocks[0], w_blocks[1], m4) },
                    unsafe { q4_0_pair_u8_512(w_blocks[2], w_blocks[3], m4) },
                    unsafe { q4_0_pair_u8_512(w_blocks[4], w_blocks[5], m4) },
                    unsafe { q4_0_pair_u8_512(w_blocks[6], w_blocks[7], m4) },
                    3,
                ),
                DotFormat::Q5_0 => (
                    unsafe { q5_0_pair_u8_512(w_blocks[0], w_blocks[1], m4) },
                    unsafe { q5_0_pair_u8_512(w_blocks[2], w_blocks[3], m4) },
                    unsafe { q5_0_pair_u8_512(w_blocks[4], w_blocks[5], m4) },
                    unsafe { q5_0_pair_u8_512(w_blocks[6], w_blocks[7], m4) },
                    4,
                ),
            };
        for r in 0..ROWS8 {
            let av = unsafe { _mm256_loadu_si256(a_blocks[r].as_ptr().add(2).cast()) };
            let a_512 = _mm512_broadcast_i64x4(av);
            let a_sum = unsafe { horizontal_sum(_mm256_dpbusd_epi32(zero256, ones256, av)) };
            let p01 = _mm512_dpbusd_epi32(zero512, w01, a_512);
            let p23 = _mm512_dpbusd_epi32(zero512, w23, a_512);
            let p45 = _mm512_dpbusd_epi32(zero512, w45, a_512);
            let p67 = _mm512_dpbusd_epi32(zero512, w67, a_512);
            let dots = _mm256_sub_epi32(
                unsafe { hsum8_zmm4(p01, p23, p45, p67) },
                _mm256_set1_epi32(a_sum << bias_shift),
            );
            let scales = _mm256_mul_ps(w_scales, _mm256_set1_ps(a_scales[r]));
            sums[r] = _mm256_add_ps(sums[r], _mm256_mul_ps(_mm256_cvtepi32_ps(dots), scales));
        }
    }
    let mut out = [[0.0f32; FEATURES8]; ROWS8];
    for r in 0..ROWS8 {
        unsafe { _mm256_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
    }
    Ok(out)
}

pub(super) fn rows8_features8_dot(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES8],
    activations: [&[u8]; ROWS8],
) -> Result<[[f32; FEATURES8]; ROWS8]> {
    debug_assert!(has_avx512_vnni_f16c());
    // SAFETY: caller verified `has_rows8_features8()`.
    unsafe { rows8_features8_dot_vnni(format, first_feature, weights, activations) }
}

// ============================================================================
// 4 activation rows x 4 weight rows (prefill GEMM hot path: 16 outputs/tile)
// ============================================================================

#[target_feature(enable = "avx2,avx512bw,avx512vl,avx512vnni,f16c")]
unsafe fn rows4_features4_dot_vnni(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: [&[u8]; super::TILE_ROWS],
) -> Result<[[f32; FEATURES4]; super::TILE_ROWS]> {
    let w_bytes = format.bytes();
    let blocks = activations[0].len() / ACTIVATION_BYTES;
    let mut sums = [_mm_setzero_ps(); super::TILE_ROWS];
    let ones_b = _mm256_set1_epi8(1);
    let zero = _mm256_setzero_si256();
    let m4 = _mm256_set1_epi8(0x0f);
    for block in 0..blocks {
        let w_off = block * w_bytes;
        let a_off = block * ACTIVATION_BYTES;
        let w_blocks: [&[u8]; FEATURES4] =
            std::array::from_fn(|i| &weights[i][w_off..w_off + w_bytes]);
        let s_bits: [u16; FEATURES4] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations[0])?;
        }
        let w_scales = unsafe { f16x4_to_f32(s_bits) };
        let a_blocks: [&[u8]; super::TILE_ROWS] =
            std::array::from_fn(|r| &activations[r][a_off..a_off + ACTIVATION_BYTES]);
        let a_sbits: [u16; super::TILE_ROWS] = std::array::from_fn(|r| read_u16_le(a_blocks[r]));
        let a_scales_vec = unsafe { f16x4_to_f32(a_sbits) };
        let mut a_scales = [0.0f32; super::TILE_ROWS];
        unsafe { _mm_storeu_ps(a_scales.as_mut_ptr(), a_scales_vec) };
        let a_vecs: [__m256i; super::TILE_ROWS] = std::array::from_fn(|r| unsafe {
            _mm256_loadu_si256(a_blocks[r].as_ptr().add(2).cast())
        });
        match format {
            DotFormat::Q8_0 => {
                let w_vecs: [__m256i; FEATURES4] = std::array::from_fn(|i| unsafe {
                    _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast())
                });
                let w_mags: [__m256i; FEATURES4] =
                    std::array::from_fn(|i| _mm256_sign_epi8(w_vecs[i], w_vecs[i]));
                for r in 0..super::TILE_ROWS {
                    let av = a_vecs[r];
                    let p0 = _mm256_dpbusd_epi32(zero, w_mags[0], _mm256_sign_epi8(av, w_vecs[0]));
                    let p1 = _mm256_dpbusd_epi32(zero, w_mags[1], _mm256_sign_epi8(av, w_vecs[1]));
                    let p2 = _mm256_dpbusd_epi32(zero, w_mags[2], _mm256_sign_epi8(av, w_vecs[2]));
                    let p3 = _mm256_dpbusd_epi32(zero, w_mags[3], _mm256_sign_epi8(av, w_vecs[3]));
                    let dots = unsafe { hsum4(p0, p1, p2, p3) };
                    let scales = _mm_mul_ps(w_scales, _mm_set1_ps(a_scales[r]));
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
                }
            }
            DotFormat::Q4_0 => {
                let q_vecs: [__m256i; FEATURES4] = std::array::from_fn(|i| unsafe {
                    let packed = _mm_loadu_si128(w_blocks[i].as_ptr().add(2).cast());
                    let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                    _mm256_and_si256(nibbles, m4)
                });
                for r in 0..super::TILE_ROWS {
                    let av = a_vecs[r];
                    let a_sum8 = _mm256_slli_epi32::<3>(_mm256_dpbusd_epi32(zero, ones_b, av));
                    let p0 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[0], av), a_sum8);
                    let p1 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[1], av), a_sum8);
                    let p2 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[2], av), a_sum8);
                    let p3 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[3], av), a_sum8);
                    let dots = unsafe { hsum4(p0, p1, p2, p3) };
                    let scales = _mm_mul_ps(w_scales, _mm_set1_ps(a_scales[r]));
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
                }
            }
            DotFormat::Q5_0 => {
                let q_vecs: [__m256i; FEATURES4] =
                    std::array::from_fn(|i| unsafe { q5_0_unpack_vnni(w_blocks[i]) });
                for r in 0..super::TILE_ROWS {
                    let av = a_vecs[r];
                    let a_sum16 = _mm256_slli_epi32::<4>(_mm256_dpbusd_epi32(zero, ones_b, av));
                    let p0 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[0], av), a_sum16);
                    let p1 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[1], av), a_sum16);
                    let p2 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[2], av), a_sum16);
                    let p3 = _mm256_sub_epi32(_mm256_dpbusd_epi32(zero, q_vecs[3], av), a_sum16);
                    let dots = unsafe { hsum4(p0, p1, p2, p3) };
                    let scales = _mm_mul_ps(w_scales, _mm_set1_ps(a_scales[r]));
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
                }
            }
        }
    }
    let mut out = [[0.0f32; FEATURES4]; super::TILE_ROWS];
    for r in 0..super::TILE_ROWS {
        unsafe { _mm_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
    }
    Ok(out)
}

#[target_feature(enable = "avx2,f16c")]
unsafe fn rows4_features4_dot_avx2_f16c(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: [&[u8]; super::TILE_ROWS],
) -> Result<[[f32; FEATURES4]; super::TILE_ROWS]> {
    let w_bytes = format.bytes();
    let blocks = activations[0].len() / ACTIVATION_BYTES;
    let mut sums = [_mm_setzero_ps(); super::TILE_ROWS];
    let ones16 = _mm256_set1_epi16(1);
    let ones_b = _mm256_set1_epi8(1);
    let m4 = _mm256_set1_epi8(0x0f);
    for block in 0..blocks {
        let w_off = block * w_bytes;
        let a_off = block * ACTIVATION_BYTES;
        let w_blocks: [&[u8]; FEATURES4] =
            std::array::from_fn(|i| &weights[i][w_off..w_off + w_bytes]);
        let s_bits: [u16; FEATURES4] = std::array::from_fn(|i| read_u16_le(w_blocks[i]));
        if s_bits.iter().any(|&b| is_f16_nonfinite(b)) {
            nonfinite_weight_error(format, first_feature, &weights, activations[0])?;
        }
        let w_scales = unsafe { f16x4_to_f32(s_bits) };
        let a_blocks: [&[u8]; super::TILE_ROWS] =
            std::array::from_fn(|r| &activations[r][a_off..a_off + ACTIVATION_BYTES]);
        let a_sbits: [u16; super::TILE_ROWS] = std::array::from_fn(|r| read_u16_le(a_blocks[r]));
        let a_scales_vec = unsafe { f16x4_to_f32(a_sbits) };
        let mut a_scales = [0.0f32; super::TILE_ROWS];
        unsafe { _mm_storeu_ps(a_scales.as_mut_ptr(), a_scales_vec) };
        let a_vecs: [__m256i; super::TILE_ROWS] = std::array::from_fn(|r| unsafe {
            _mm256_loadu_si256(a_blocks[r].as_ptr().add(2).cast())
        });
        match format {
            DotFormat::Q8_0 => {
                let w_vecs: [__m256i; FEATURES4] = std::array::from_fn(|i| unsafe {
                    _mm256_loadu_si256(w_blocks[i].as_ptr().add(2).cast())
                });
                let w_mags: [__m256i; FEATURES4] =
                    std::array::from_fn(|i| _mm256_sign_epi8(w_vecs[i], w_vecs[i]));
                for r in 0..super::TILE_ROWS {
                    let av = a_vecs[r];
                    let p0 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(w_mags[0], _mm256_sign_epi8(av, w_vecs[0])),
                        ones16,
                    );
                    let p1 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(w_mags[1], _mm256_sign_epi8(av, w_vecs[1])),
                        ones16,
                    );
                    let p2 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(w_mags[2], _mm256_sign_epi8(av, w_vecs[2])),
                        ones16,
                    );
                    let p3 = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(w_mags[3], _mm256_sign_epi8(av, w_vecs[3])),
                        ones16,
                    );
                    let dots = unsafe { hsum4(p0, p1, p2, p3) };
                    let scales = _mm_mul_ps(w_scales, _mm_set1_ps(a_scales[r]));
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
                }
            }
            DotFormat::Q4_0 => {
                let q_vecs: [__m256i; FEATURES4] = std::array::from_fn(|i| unsafe {
                    let packed = _mm_loadu_si128(w_blocks[i].as_ptr().add(2).cast());
                    let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                    _mm256_and_si256(nibbles, m4)
                });
                for r in 0..super::TILE_ROWS {
                    let av = a_vecs[r];
                    let a_sum8 = _mm256_slli_epi32::<3>(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones_b, av),
                        ones16,
                    ));
                    let p0 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[0], av), ones16),
                        a_sum8,
                    );
                    let p1 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[1], av), ones16),
                        a_sum8,
                    );
                    let p2 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[2], av), ones16),
                        a_sum8,
                    );
                    let p3 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[3], av), ones16),
                        a_sum8,
                    );
                    let dots = unsafe { hsum4(p0, p1, p2, p3) };
                    let scales = _mm_mul_ps(w_scales, _mm_set1_ps(a_scales[r]));
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
                }
            }
            DotFormat::Q5_0 => {
                let q_vecs: [__m256i; FEATURES4] =
                    std::array::from_fn(|i| unsafe { q5_0_unpack_avx2(w_blocks[i]) });
                for r in 0..super::TILE_ROWS {
                    let av = a_vecs[r];
                    let a_sum16 = _mm256_slli_epi32::<4>(_mm256_madd_epi16(
                        _mm256_maddubs_epi16(ones_b, av),
                        ones16,
                    ));
                    let p0 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[0], av), ones16),
                        a_sum16,
                    );
                    let p1 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[1], av), ones16),
                        a_sum16,
                    );
                    let p2 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[2], av), ones16),
                        a_sum16,
                    );
                    let p3 = _mm256_sub_epi32(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(q_vecs[3], av), ones16),
                        a_sum16,
                    );
                    let dots = unsafe { hsum4(p0, p1, p2, p3) };
                    let scales = _mm_mul_ps(w_scales, _mm_set1_ps(a_scales[r]));
                    sums[r] = _mm_add_ps(sums[r], _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
                }
            }
        }
    }
    let mut out = [[0.0f32; FEATURES4]; super::TILE_ROWS];
    for r in 0..super::TILE_ROWS {
        unsafe { _mm_storeu_ps(out[r].as_mut_ptr(), sums[r]) };
    }
    Ok(out)
}

pub(super) fn rows4_features4_dot(
    format: DotFormat,
    first_feature: usize,
    weights: [&[u8]; FEATURES4],
    activations: [&[u8]; super::TILE_ROWS],
) -> Result<[[f32; FEATURES4]; super::TILE_ROWS]> {
    if has_avx512_vnni_f16c() {
        return unsafe { rows4_features4_dot_vnni(format, first_feature, weights, activations) };
    }
    if has_avx2_f16c() {
        return unsafe {
            rows4_features4_dot_avx2_f16c(format, first_feature, weights, activations)
        };
    }
    let mut out = [[0.0f32; FEATURES4]; super::TILE_ROWS];
    for (r, act) in activations.into_iter().enumerate() {
        out[r] = unsafe { features4_dot_avx2(format, first_feature, weights, act)? };
    }
    Ok(out)
}

// ============================================================================
// Single feature / 4-row single feature (tail paths)
// ============================================================================

#[inline(always)]
unsafe fn block_dot_avx2(format: DotFormat, weight: &[u8], activation: &[u8]) -> i32 {
    debug_assert!(weight.len() == format.bytes() && activation.len() == ACTIVATION_BYTES);
    unsafe {
        let a = _mm256_loadu_si256(activation.as_ptr().add(2).cast());
        match format {
            DotFormat::Q8_0 => {
                let w = _mm256_loadu_si256(weight.as_ptr().add(2).cast());
                horizontal_sum(signed_dot_avx2(w, a))
            }
            DotFormat::Q4_0 => horizontal_sum(q4_0_dot_avx2(weight, a)),
            DotFormat::Q5_0 => horizontal_sum(q5_0_dot_avx2(weight, a)),
        }
    }
}

/// AVX2 counterpart of the portable `q8_0_row_dot`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn row_dot(
    format: DotFormat,
    feature: usize,
    weights: &[u8],
    activations: &[u8],
) -> Result<f32> {
    let mut sum = 0.;
    for (block, (weight, activation)) in weights
        .chunks_exact(format.bytes())
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
        .enumerate()
    {
        let scale = half::f16::from_le_bytes([weight[0], weight[1]]).to_f32();
        if !scale.is_finite() {
            return Err(error(format!(
                "q8_0 projection weight output {feature} block {block} has non-finite scale; select activation_arithmetic='float32' with block_layout_version=1"
            )));
        }
        let activation_scale = half::f16::from_le_bytes([activation[0], activation[1]]).to_f32();
        let dot = unsafe { block_dot_avx2(format, weight, activation) };
        sum += dot as f32 * (scale * activation_scale);
    }
    Ok(sum)
}

/// Four activation rows against one weight row: each weight block is loaded,
/// unpacked and scale-checked once, then dotted with every activation row.
/// Per output, block integers and the f32 combine order equal [`row_dot`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn rows4_dot(
    format: DotFormat,
    feature: usize,
    weights: &[u8],
    activations: [&[u8]; super::TILE_ROWS],
) -> Result<[f32; super::TILE_ROWS]> {
    let mut sums = _mm_setzero_ps();
    for (block, weight) in weights.chunks_exact(format.bytes()).enumerate() {
        let scale = half::f16::from_le_bytes([weight[0], weight[1]]).to_f32();
        if !scale.is_finite() {
            return Err(error(format!(
                "q8_0 projection weight output {feature} block {block} has non-finite scale; select activation_arithmetic='float32' with block_layout_version=1"
            )));
        }
        unsafe {
            let codes = match format {
                DotFormat::Q8_0 => _mm256_loadu_si256(weight.as_ptr().add(2).cast()),
                DotFormat::Q4_0 => {
                    let packed = _mm_loadu_si128(weight.as_ptr().add(2).cast());
                    let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                    _mm256_and_si256(nibbles, _mm256_set1_epi8(0x0f))
                }
                DotFormat::Q5_0 => q5_0_unpack_avx2(weight),
            };
            let activation_blocks = activations.map(|activation| {
                &activation[block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            let partials: [__m256i; super::TILE_ROWS] = std::array::from_fn(|row| {
                let activation = activation_blocks[row];
                let a = _mm256_loadu_si256(activation.as_ptr().add(2).cast());
                match format {
                    DotFormat::Q8_0 => signed_dot_avx2(codes, a),
                    DotFormat::Q4_0 => {
                        let ones = _mm256_set1_epi16(1);
                        let products = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a), ones);
                        let total =
                            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), ones);
                        _mm256_sub_epi32(products, _mm256_slli_epi32::<3>(total))
                    }
                    DotFormat::Q5_0 => {
                        let ones = _mm256_set1_epi16(1);
                        let products = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a), ones);
                        let total =
                            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), ones);
                        _mm256_sub_epi32(products, _mm256_slli_epi32::<4>(total))
                    }
                }
            });
            let [a0, a1, a2, a3] = partials;
            let dots = hsum4(a0, a1, a2, a3);
            let scales = activation_blocks.map(|activation| {
                half::f16::from_le_bytes([activation[0], activation[1]]).to_f32()
            });
            let scales = _mm_mul_ps(_mm_set1_ps(scale), _mm_loadu_ps(scales.as_ptr()));
            sums = _mm_add_ps(sums, _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
        }
    }
    let mut output = [0.; super::TILE_ROWS];
    unsafe { _mm_storeu_ps(output.as_mut_ptr(), sums) };
    Ok(output)
}
