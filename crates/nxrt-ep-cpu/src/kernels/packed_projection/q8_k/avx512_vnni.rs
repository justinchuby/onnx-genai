use super::*;
use std::arch::x86_64::*;

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load512(bytes: &[u8], at: usize) -> __m512i {
    debug_assert!(at + 64 <= bytes.len());
    unsafe { _mm512_loadu_si512(bytes.as_ptr().add(at).cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load256(bytes: &[u8], at: usize) -> __m256i {
    debug_assert!(at + 32 <= bytes.len());
    unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at).cast()) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pack_scales_pair_i16(s_lo: u8, s_hi: u8) -> __m512i {
    _mm512_inserti64x4::<1>(
        _mm512_castsi256_si512(_mm256_set1_epi16(i16::from(s_lo))),
        _mm256_set1_epi16(i16::from(s_hi)),
    )
}

#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pack_q6_scales4_i16(scales: &[u8], base: usize) -> __m512i {
    let s0 = _mm_set1_epi16(i16::from(scales[base] as i8));
    let s1 = _mm_set1_epi16(i16::from(scales[base + 1] as i8));
    let s2 = _mm_set1_epi16(i16::from(scales[base + 2] as i8));
    let s3 = _mm_set1_epi16(i16::from(scales[base + 3] as i8));
    let lo = _mm256_set_m128i(s1, s0);
    let hi = _mm256_set_m128i(s3, s2);
    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl")]
unsafe fn fold512_to_256(v: __m512i) -> __m256i {
    _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
}

/// Horizontally sum four 8-lane `i32` vectors into one 4-lane `i32` vector
/// using 1-uop `unpack`/`add` ops (avoiding 3-uop `hadd_epi32`).
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum4_256_to_128(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
    let s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
    let sum256 = _mm256_add_epi32(
        _mm256_unpacklo_epi64(s01, s23),
        _mm256_unpackhi_epi64(s01, s23),
    );
    _mm_add_epi32(
        _mm256_castsi256_si128(sum256),
        _mm256_extracti128_si256::<1>(sum256),
    )
}

/// Load a Q4_K rows8 block's 8×8 `mins` matrix as 4 `[__m256i]` pairs,
/// where `mins_pairs[p]` holds `16 × i16` interleaved
/// `[mins[2p][lane], mins[2p+1][lane]]` for `lane = 0..8`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_rows8_mins_pairs(block: &[u8]) -> [__m256i; 4] {
    std::array::from_fn(|p| {
        let m0 = unsafe { _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 16 * p).cast()) };
        let m1 = unsafe { _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 16 * p + 8).cast()) };
        _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m0, m1))
    })
}

/// Compute 8-lane Q4_K `minimum` sums via 4 `vpdpwssd` instructions.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
unsafe fn rows8_minimum_vnni(
    mins_pairs: &[__m256i; 4],
    activation: &[u8],
    ones: __m256i,
) -> __m256i {
    let pair_sums = _mm256_madd_epi16(unsafe { load256(activation, SUMS_OFFSET) }, ones);
    let ps16 = _mm_packs_epi32(
        _mm256_castsi256_si128(pair_sums),
        _mm256_extracti128_si256::<1>(pair_sums),
    );
    let p0 = _mm256_set1_epi32(_mm_cvtsi128_si32(ps16));
    let p1 = _mm256_set1_epi32(_mm_extract_epi32::<1>(ps16));
    let p2 = _mm256_set1_epi32(_mm_extract_epi32::<2>(ps16));
    let p3 = _mm256_set1_epi32(_mm_extract_epi32::<3>(ps16));
    let mut minimum = _mm256_dpwssd_epi32(_mm256_setzero_si256(), mins_pairs[0], p0);
    minimum = _mm256_dpwssd_epi32(minimum, mins_pairs[1], p1);
    minimum = _mm256_dpwssd_epi32(minimum, mins_pairs[2], p2);
    _mm256_dpwssd_epi32(minimum, mins_pairs[3], p3)
}

/// Vectorized `32 * sum_{g=0..15} (scales[g] as i8) * bsums[g]`, bit-identical
/// to `q6_k_offset`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn q6_k_offset_avx2(scales: &[u8], activation: &[u8]) -> i32 {
    let s16 = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(scales.as_ptr().cast()) });
    let bsums = unsafe { load256(activation, SUMS_OFFSET) };
    let prod = _mm256_madd_epi16(s16, bsums);
    let lo = _mm256_castsi256_si128(prod);
    let hi = _mm256_extracti128_si256::<1>(prod);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b0100_1110>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b1011_0001>(s));
    32 * _mm_cvtsi128_si32(s)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_row(weights: &[u8], activations: &[u8]) -> f32 {
    let mut sum = 0f32;
    let nibbles = _mm256_set1_epi8(0x0f);
    let zero = _mm512_setzero_si512();
    for (weight, activation) in weights
        .chunks_exact(Q4_K_BYTES)
        .zip(activation_blocks(activations))
    {
        let (scales, mins) = q4_k_scales(weight);
        let mut acc = zero;
        for pair in 0..4 {
            let packed = unsafe { load256(weight, 16 + 32 * pair) };
            let low = _mm256_and_si256(packed, nibbles);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
            let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
            let act_64 = unsafe { load512(activation, CODES_OFFSET + 64 * pair) };
            let sv = unsafe { pack_scales_pair_i16(scales[2 * pair], scales[2 * pair + 1]) };
            acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(q4_64, act_64), sv);
        }
        let scaled = _mm512_reduce_add_epi32(acc);
        let minimum = q4_k_minimum_sum(activation, &mins);
        sum += q4_k_combine(weight, activation, scaled, minimum);
    }
    sum
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_rows8(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let nibbles = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let zero = _mm512_setzero_si512();
    let idx: [__m512i; 8] = std::array::from_fn(|t| {
        let t = t as i32;
        _mm512_setr_epi32(
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
        )
    });
    let mut sums = _mm256_setzero_ps();
    for (block, activation) in group
        .chunks_exact(Q4_K_ROWS8_BYTES)
        .zip(activation_blocks(activations))
    {
        let mut scaled512 = zero;
        for pair in 0..4 {
            let mut acc = zero;
            let a_raw = unsafe { load512(activation, CODES_OFFSET + 64 * pair) };
            for (t, &perm) in idx.iter().enumerate() {
                let packed = unsafe { load256(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let q = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                let a = _mm512_permutexvar_epi32(perm, a_raw);
                acc = _mm512_dpbusd_epi32(acc, q, a);
            }
            let s_pair = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
            });
            scaled512 = _mm512_add_epi32(scaled512, _mm512_mullo_epi32(acc, s_pair));
        }
        let scaled = unsafe { fold512_to_256(scaled512) };
        let mins_pairs = unsafe { load_rows8_mins_pairs(block) };
        let minimum = unsafe { rows8_minimum_vnni(&mins_pairs, activation, ones) };
        let d_act = _mm256_set1_ps(activation_scale(activation));
        let (d, dmin) = unsafe {
            (
                _mm256_loadu_ps(block.as_ptr().cast()),
                _mm256_loadu_ps(block.as_ptr().add(32).cast()),
            )
        };
        let term = _mm256_sub_ps(
            _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(scaled)),
            _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
        );
        sums = _mm256_add_ps(sums, term);
    }
    let mut out = [0f32; ROWS8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_rows16(
    g0: &[u8],
    g1: &[u8],
    activations: &[u8],
) -> ([f32; ROWS8], [f32; ROWS8]) {
    let nibbles = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let zero = _mm512_setzero_si512();
    let idx: [__m512i; 8] = std::array::from_fn(|t| {
        let t = t as i32;
        _mm512_setr_epi32(
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
        )
    });
    let mut sums0 = _mm256_setzero_ps();
    let mut sums1 = _mm256_setzero_ps();
    for ((b0, b1), activation) in g0
        .chunks_exact(Q4_K_ROWS8_BYTES)
        .zip(g1.chunks_exact(Q4_K_ROWS8_BYTES))
        .zip(activation_blocks(activations))
    {
        let mut scaled0 = zero;
        let mut scaled1 = zero;
        for pair in 0..4 {
            let mut acc0 = zero;
            let mut acc1 = zero;
            let a_raw = unsafe { load512(activation, CODES_OFFSET + 64 * pair) };
            for (t, &perm) in idx.iter().enumerate() {
                let a = _mm512_permutexvar_epi32(perm, a_raw);
                let off = ROWS8_QUANTS + (pair * 8 + t) * 32;
                let p0 = unsafe { load256(b0, off) };
                let q0 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(p0, nibbles)),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(p0), nibbles),
                );
                acc0 = _mm512_dpbusd_epi32(acc0, q0, a);
                let p1 = unsafe { load256(b1, off) };
                let q1 = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_and_si256(p1, nibbles)),
                    _mm256_and_si256(_mm256_srli_epi16::<4>(p1), nibbles),
                );
                acc1 = _mm512_dpbusd_epi32(acc1, q1, a);
            }
            let s0 = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(b0.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
            });
            let s1 = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(b1.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
            });
            scaled0 = _mm512_add_epi32(scaled0, _mm512_mullo_epi32(acc0, s0));
            scaled1 = _mm512_add_epi32(scaled1, _mm512_mullo_epi32(acc1, s1));
        }
        let sc0 = unsafe { fold512_to_256(scaled0) };
        let sc1 = unsafe { fold512_to_256(scaled1) };
        let min0 = unsafe {
            let mp = load_rows8_mins_pairs(b0);
            rows8_minimum_vnni(&mp, activation, ones)
        };
        let min1 = unsafe {
            let mp = load_rows8_mins_pairs(b1);
            rows8_minimum_vnni(&mp, activation, ones)
        };
        let d_act = _mm256_set1_ps(activation_scale(activation));
        let d0 = unsafe { _mm256_loadu_ps(b0.as_ptr().cast()) };
        let dmin0 = unsafe { _mm256_loadu_ps(b0.as_ptr().add(32).cast()) };
        let d1 = unsafe { _mm256_loadu_ps(b1.as_ptr().cast()) };
        let dmin1 = unsafe { _mm256_loadu_ps(b1.as_ptr().add(32).cast()) };
        sums0 = _mm256_add_ps(
            sums0,
            _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d0), _mm256_cvtepi32_ps(sc0)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin0), _mm256_cvtepi32_ps(min0)),
            ),
        );
        sums1 = _mm256_add_ps(
            sums1,
            _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d1), _mm256_cvtepi32_ps(sc1)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin1), _mm256_cvtepi32_ps(min1)),
            ),
        );
    }
    let mut out0 = [0f32; ROWS8];
    let mut out1 = [0f32; ROWS8];
    unsafe {
        _mm256_storeu_ps(out0.as_mut_ptr(), sums0);
        _mm256_storeu_ps(out1.as_mut_ptr(), sums1);
    }
    (out0, out1)
}

#[inline]
#[target_feature(enable = "avx512f,avx512vl,avx2")]
unsafe fn hsum4_512_to_128(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> __m128i {
    unsafe {
        hsum4_256_to_128(
            fold512_to_256(a0),
            fold512_to_256(a1),
            fold512_to_256(a2),
            fold512_to_256(a3),
        )
    }
}

/// 4-row AVX-512 VNNI `vpdpbusd` prefill microkernel for 8 repacked Q4_K
/// weight rows with zero horizontal reductions.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_rows8_gemm(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; ROWS8]; GEMM_ROWS] {
    unsafe { q4_k_rows8_gemm_m::<GEMM_ROWS>(group, activations) }
}

/// Zero-spill 4x4 register-blocked AVX-512 VNNI prefill microkernel for 4
/// activation rows x 4 non-repacked Q4_K weight rows.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_tile_gemm4(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; TILE]; GEMM_ROWS] {
    let mut sums = [[0f32; TILE]; GEMM_ROWS];
    let nibbles = _mm256_set1_epi8(0x0f);
    let zero = _mm512_setzero_si512();
    let activations = activations.map(activation_blocks);
    let blocks = activations[0].len();
    for block in 0..blocks {
        let rows: [&ActivationBlock; GEMM_ROWS] = std::array::from_fn(|r| &activations[r][block]);
        let w_blocks: [&[u8]; TILE] =
            std::array::from_fn(|w| &weights[w][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES]);
        let unpacked: [([u8; 8], [u8; 8]); TILE] =
            std::array::from_fn(|w| q4_k_scales(w_blocks[w]));
        let mut accs = [[zero; TILE]; GEMM_ROWS];
        for pair in 0..4 {
            let a0 = unsafe { load512(rows[0], CODES_OFFSET + 64 * pair) };
            let a1 = unsafe { load512(rows[1], CODES_OFFSET + 64 * pair) };
            let a2 = unsafe { load512(rows[2], CODES_OFFSET + 64 * pair) };
            let a3 = unsafe { load512(rows[3], CODES_OFFSET + 64 * pair) };
            for w in 0..TILE {
                let packed = unsafe { load256(w_blocks[w], 16 + 32 * pair) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                let sv = unsafe {
                    pack_scales_pair_i16(unpacked[w].0[2 * pair], unpacked[w].0[2 * pair + 1])
                };
                accs[0][w] = _mm512_dpwssd_epi32(accs[0][w], _mm512_maddubs_epi16(q4_64, a0), sv);
                accs[1][w] = _mm512_dpwssd_epi32(accs[1][w], _mm512_maddubs_epi16(q4_64, a1), sv);
                accs[2][w] = _mm512_dpwssd_epi32(accs[2][w], _mm512_maddubs_epi16(q4_64, a2), sv);
                accs[3][w] = _mm512_dpwssd_epi32(accs[3][w], _mm512_maddubs_epi16(q4_64, a3), sv);
            }
        }
        for r in 0..GEMM_ROWS {
            let mut scaled = [0i32; TILE];
            let reduced =
                unsafe { hsum4_512_to_128(accs[r][0], accs[r][1], accs[r][2], accs[r][3]) };
            unsafe { _mm_storeu_si128(scaled.as_mut_ptr().cast(), reduced) };
            for w in 0..TILE {
                let minimum = q4_k_minimum_sum(rows[r], &unpacked[w].1);
                sums[r][w] += q4_k_combine(w_blocks[w], rows[r], scaled[w], minimum);
            }
        }
    }
    sums
}

/// Zero-spill 4x4 register-blocked AVX-512 VNNI prefill microkernel for 4
/// activation rows x 4 Q6_K weight rows: loads each activation half once
/// across all 4 weight rows, fuses scale MAC via `vpdpwssd`, and uses
/// 4-lane `hsum4_512_to_128` + vectorized `q6_k_offset_avx2`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q6_k_tile_gemm4(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; TILE]; GEMM_ROWS] {
    let mut sums = [[0f32; TILE]; GEMM_ROWS];
    let nibbles512 = _mm512_set1_epi8(0x0f);
    let pairs256 = _mm256_set1_epi8(3);
    let zero = _mm512_setzero_si512();
    let activations = activations.map(activation_blocks);
    let blocks = activations[0].len();
    for block in 0..blocks {
        let rows: [&ActivationBlock; GEMM_ROWS] = std::array::from_fn(|r| &activations[r][block]);
        let w_blocks: [&[u8]; TILE] =
            std::array::from_fn(|w| &weights[w][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]);
        let mut accs = [[zero; TILE]; GEMM_ROWS];
        for half in 0..2 {
            let a0_01 = unsafe { load512(rows[0], CODES_OFFSET + 128 * half) };
            let a1_01 = unsafe { load512(rows[1], CODES_OFFSET + 128 * half) };
            let a2_01 = unsafe { load512(rows[2], CODES_OFFSET + 128 * half) };
            let a3_01 = unsafe { load512(rows[3], CODES_OFFSET + 128 * half) };
            for w in 0..TILE {
                let weight = w_blocks[w];
                let scales = &weight[192..208];
                let low_64 = unsafe { load512(weight, 64 * half) };
                let high = unsafe { load256(weight, 128 + 32 * half) };
                let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<2>(high),
                    pairs256,
                ));
                let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                accs[0][w] = _mm512_dpwssd_epi32(accs[0][w], _mm512_maddubs_epi16(q01, a0_01), s01);
                accs[1][w] = _mm512_dpwssd_epi32(accs[1][w], _mm512_maddubs_epi16(q01, a1_01), s01);
                accs[2][w] = _mm512_dpwssd_epi32(accs[2][w], _mm512_maddubs_epi16(q01, a2_01), s01);
                accs[3][w] = _mm512_dpwssd_epi32(accs[3][w], _mm512_maddubs_epi16(q01, a3_01), s01);
            }

            let a0_23 = unsafe { load512(rows[0], CODES_OFFSET + 128 * half + 64) };
            let a1_23 = unsafe { load512(rows[1], CODES_OFFSET + 128 * half + 64) };
            let a2_23 = unsafe { load512(rows[2], CODES_OFFSET + 128 * half + 64) };
            let a3_23 = unsafe { load512(rows[3], CODES_OFFSET + 128 * half + 64) };
            for w in 0..TILE {
                let weight = w_blocks[w];
                let scales = &weight[192..208];
                let low_64 = unsafe { load512(weight, 64 * half) };
                let high = unsafe { load256(weight, 128 + 32 * half) };
                let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<4>(high),
                    pairs256,
                ));
                let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<6>(high),
                    pairs256,
                ));
                let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);
                let q23 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                    h23,
                );
                let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                accs[0][w] = _mm512_dpwssd_epi32(accs[0][w], _mm512_maddubs_epi16(q23, a0_23), s23);
                accs[1][w] = _mm512_dpwssd_epi32(accs[1][w], _mm512_maddubs_epi16(q23, a1_23), s23);
                accs[2][w] = _mm512_dpwssd_epi32(accs[2][w], _mm512_maddubs_epi16(q23, a2_23), s23);
                accs[3][w] = _mm512_dpwssd_epi32(accs[3][w], _mm512_maddubs_epi16(q23, a3_23), s23);
            }
        }
        for r in 0..GEMM_ROWS {
            let mut scaled = [0i32; TILE];
            let reduced =
                unsafe { hsum4_512_to_128(accs[r][0], accs[r][1], accs[r][2], accs[r][3]) };
            unsafe { _mm_storeu_si128(scaled.as_mut_ptr().cast(), reduced) };
            for w in 0..TILE {
                let weight = w_blocks[w];
                let s = scaled[w] - unsafe { q6_k_offset_avx2(&weight[192..208], rows[r]) };
                sums[r][w] += q6_k_combine(weight, rows[r], s);
            }
        }
    }
    sums
}

/// Wide `M`-row AVX-512 VNNI `vpdpbusd` prefill microkernel for 8 repacked
/// Q4_K weight rows (4-byte interleaved layout, zero horizontal reductions).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_rows8_gemm_m<const M: usize>(
    group: &[u8],
    activations: [&[u8]; M],
) -> [[f32; ROWS8]; M] {
    let nibbles = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let zero = _mm512_setzero_si512();
    let idx: [__m512i; 8] = std::array::from_fn(|t| {
        let t = t as i32;
        _mm512_setr_epi32(
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            t,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
            t + 8,
        )
    });
    let mut out = [[0f32; ROWS8]; M];
    let activations = activations.map(activation_blocks);
    for (index, block) in group.chunks_exact(Q4_K_ROWS8_BYTES).enumerate() {
        let rows: [&ActivationBlock; M] = std::array::from_fn(|row| &activations[row][index]);
        let mut scaled512 = [zero; M];
        for pair in 0..4 {
            let mut acc = [zero; M];
            let a_raw: [__m512i; M] =
                std::array::from_fn(|r| unsafe { load512(rows[r], CODES_OFFSET + 64 * pair) });
            for (t, &perm) in idx.iter().enumerate() {
                let packed = unsafe { load256(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let q = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                for r in 0..M {
                    let a = _mm512_permutexvar_epi32(perm, a_raw[r]);
                    acc[r] = _mm512_dpbusd_epi32(acc[r], q, a);
                }
            }
            let s_pair = _mm512_cvtepu8_epi32(unsafe {
                _mm_loadu_si128(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
            });
            for r in 0..M {
                scaled512[r] = _mm512_add_epi32(scaled512[r], _mm512_mullo_epi32(acc[r], s_pair));
            }
        }
        let (d, dmin) = unsafe {
            (
                _mm256_loadu_ps(block.as_ptr().cast()),
                _mm256_loadu_ps(block.as_ptr().add(32).cast()),
            )
        };
        let mins_pairs = unsafe { load_rows8_mins_pairs(block) };
        for ((target, sc512), activation) in out.iter_mut().zip(scaled512).zip(rows) {
            let scaled = unsafe { fold512_to_256(sc512) };
            let minimum = unsafe { rows8_minimum_vnni(&mins_pairs, activation, ones) };
            let d_act = _mm256_set1_ps(activation_scale(activation));
            let term = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(scaled)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
            );
            let prev = unsafe { _mm256_loadu_ps(target.as_ptr()) };
            unsafe { _mm256_storeu_ps(target.as_mut_ptr(), _mm256_add_ps(prev, term)) };
        }
    }
    out
}

/// Dual-group (16 output rows) × `M` activation rows AVX-512 VNNI `vpdpbusd`
/// prefill microkernel: combines two adjacent 8-row Q4_K groups so each
/// 4-byte activation chunk broadcasts uniformly across all 16 `i32` lanes
/// (zero `vpermd`, zero horizontal reductions, peak Port 0+5 `vpdpbusd`
/// throughput).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_rows16_gemm_m<const M: usize>(
    group0: &[u8],
    group1: &[u8],
    activations: [&[u8]; M],
) -> [[f32; 2 * ROWS8]; M] {
    let nibbles = _mm512_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let zero = _mm512_setzero_si512();
    let mut out = [[0f32; 2 * ROWS8]; M];
    let activations = activations.map(activation_blocks);
    for (index, (block0, block1)) in group0
        .chunks_exact(Q4_K_ROWS8_BYTES)
        .zip(group1.chunks_exact(Q4_K_ROWS8_BYTES))
        .enumerate()
    {
        let rows: [&ActivationBlock; M] = std::array::from_fn(|row| &activations[row][index]);
        let mut scaled = [zero; M];
        for pair in 0..4 {
            let mut acc_lo = [zero; M];
            let mut acc_hi = [zero; M];
            let off = CODES_OFFSET + 64 * pair;
            for t in 0..8 {
                let q_off = ROWS8_QUANTS + (pair * 8 + t) * 32;
                let p0 = unsafe { load256(block0, q_off) };
                let p1 = unsafe { load256(block1, q_off) };
                let p = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p0), p1);
                let q_lo = _mm512_and_si512(p, nibbles);
                let q_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(p), nibbles);
                for r in 0..M {
                    let a_lo = _mm512_set1_epi32(unsafe {
                        std::ptr::read_unaligned(rows[r].as_ptr().add(off + 4 * t).cast())
                    });
                    let a_hi = _mm512_set1_epi32(unsafe {
                        std::ptr::read_unaligned(rows[r].as_ptr().add(off + 32 + 4 * t).cast())
                    });
                    acc_lo[r] = _mm512_dpbusd_epi32(acc_lo[r], q_lo, a_lo);
                    acc_hi[r] = _mm512_dpbusd_epi32(acc_hi[r], q_hi, a_hi);
                }
            }
            let s0_lo =
                unsafe { _mm_loadl_epi64(block0.as_ptr().add(ROWS8_SCALES + 16 * pair).cast()) };
            let s1_lo =
                unsafe { _mm_loadl_epi64(block1.as_ptr().add(ROWS8_SCALES + 16 * pair).cast()) };
            let s_lo = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(s0_lo, s1_lo));
            let s0_hi = unsafe {
                _mm_loadl_epi64(block0.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
            };
            let s1_hi = unsafe {
                _mm_loadl_epi64(block1.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
            };
            let s_hi = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(s0_hi, s1_hi));
            for r in 0..M {
                scaled[r] = _mm512_add_epi32(scaled[r], _mm512_mullo_epi32(acc_lo[r], s_lo));
                scaled[r] = _mm512_add_epi32(scaled[r], _mm512_mullo_epi32(acc_hi[r], s_hi));
            }
        }
        let (d0, dmin0) = unsafe {
            (
                _mm256_loadu_ps(block0.as_ptr().cast()),
                _mm256_loadu_ps(block0.as_ptr().add(32).cast()),
            )
        };
        let (d1, dmin1) = unsafe {
            (
                _mm256_loadu_ps(block1.as_ptr().cast()),
                _mm256_loadu_ps(block1.as_ptr().add(32).cast()),
            )
        };
        let mp0 = unsafe { load_rows8_mins_pairs(block0) };
        let mp1 = unsafe { load_rows8_mins_pairs(block1) };
        for ((target, sc), activation) in out.iter_mut().zip(scaled).zip(rows) {
            let d_act = _mm256_set1_ps(activation_scale(activation));
            let sc0 = _mm512_castsi512_si256(sc);
            let sc1 = _mm512_extracti64x4_epi64::<1>(sc);
            let mn0 = unsafe { rows8_minimum_vnni(&mp0, activation, ones) };
            let mn1 = unsafe { rows8_minimum_vnni(&mp1, activation, ones) };
            let t0 = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d0), _mm256_cvtepi32_ps(sc0)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin0), _mm256_cvtepi32_ps(mn0)),
            );
            let t1 = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d1), _mm256_cvtepi32_ps(sc1)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin1), _mm256_cvtepi32_ps(mn1)),
            );
            unsafe {
                let prev0 = _mm256_loadu_ps(target.as_ptr());
                let prev1 = _mm256_loadu_ps(target.as_ptr().add(ROWS8));
                _mm256_storeu_ps(target.as_mut_ptr(), _mm256_add_ps(prev0, t0));
                _mm256_storeu_ps(target.as_mut_ptr().add(ROWS8), _mm256_add_ps(prev1, t1));
            }
        }
    }
    out
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_tile_gemm_m<const M: usize>(
    weights: [&[u8]; TILE],
    activations: [&[u8]; M],
) -> [[f32; TILE]; M] {
    let mut sums = [[0f32; TILE]; M];
    let nibbles = _mm256_set1_epi8(0x0f);
    let zero = _mm512_setzero_si512();
    let activations = activations.map(activation_blocks);
    let blocks = activations[0].len();
    for block in 0..blocks {
        let rows: [&ActivationBlock; M] = std::array::from_fn(|r| &activations[r][block]);
        for row in 0..TILE {
            let w_block = &weights[row][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES];
            let (scales, mins) = q4_k_scales(w_block);
            let mut accs = [zero; M];
            for pair in 0..4 {
                let packed = unsafe { load256(w_block, 16 + 32 * pair) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                let sv = unsafe { pack_scales_pair_i16(scales[2 * pair], scales[2 * pair + 1]) };
                for (acc, act) in accs.iter_mut().zip(rows) {
                    let act_64 = unsafe { load512(act, CODES_OFFSET + 64 * pair) };
                    *acc = _mm512_dpwssd_epi32(*acc, _mm512_maddubs_epi16(q4_64, act_64), sv);
                }
            }
            for r in 0..M {
                let scaled = _mm512_reduce_add_epi32(accs[r]);
                let minimum = q4_k_minimum_sum(rows[r], &mins);
                sums[r][row] += q4_k_combine(w_block, rows[r], scaled, minimum);
            }
        }
    }
    sums
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q6_k_tile_gemm_m<const M: usize>(
    weights: [&[u8]; TILE],
    activations: [&[u8]; M],
) -> [[f32; TILE]; M] {
    let mut sums = [[0f32; TILE]; M];
    let nibbles512 = _mm512_set1_epi8(0x0f);
    let pairs256 = _mm256_set1_epi8(3);
    let zero = _mm512_setzero_si512();
    let activations = activations.map(activation_blocks);
    let blocks = activations[0].len();
    for block in 0..blocks {
        let rows: [&ActivationBlock; M] = std::array::from_fn(|r| &activations[r][block]);
        for row in 0..TILE {
            let weight = &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES];
            let scales = &weight[192..208];
            let mut accs = [zero; M];
            for half in 0..2 {
                let low_64 = unsafe { load512(weight, 64 * half) };
                let high = unsafe { load256(weight, 128 + 32 * half) };
                let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<2>(high),
                    pairs256,
                ));
                let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<4>(high),
                    pairs256,
                ));
                let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<6>(high),
                    pairs256,
                ));
                let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);
                let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                let q23 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                    h23,
                );
                let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                for (acc, act) in accs.iter_mut().zip(rows) {
                    let act_01 = unsafe { load512(act, CODES_OFFSET + 128 * half) };
                    let act_23 = unsafe { load512(act, CODES_OFFSET + 128 * half + 64) };
                    let a = _mm512_dpwssd_epi32(*acc, _mm512_maddubs_epi16(q01, act_01), s01);
                    *acc = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(q23, act_23), s23);
                }
            }
            let d_w = f16(weight, 208);
            let scales_16 =
                _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(scales.as_ptr().cast()) });
            let mut r = 0usize;
            while r + 4 <= M {
                let dots =
                    unsafe { hsum4_512_to_128(accs[r], accs[r + 1], accs[r + 2], accs[r + 3]) };
                let offs = _mm_slli_epi32::<5>(unsafe {
                    hsum4_256_to_128(
                        _mm256_madd_epi16(scales_16, load256(rows[r], SUMS_OFFSET)),
                        _mm256_madd_epi16(scales_16, load256(rows[r + 1], SUMS_OFFSET)),
                        _mm256_madd_epi16(scales_16, load256(rows[r + 2], SUMS_OFFSET)),
                        _mm256_madd_epi16(scales_16, load256(rows[r + 3], SUMS_OFFSET)),
                    )
                });
                let mut scaled4 = [0i32; 4];
                unsafe { _mm_storeu_si128(scaled4.as_mut_ptr().cast(), _mm_sub_epi32(dots, offs)) };
                for i in 0..4 {
                    sums[r + i][row] += (activation_scale(rows[r + i]) * d_w) * scaled4[i] as f32;
                }
                r += 4;
            }
            while r < M {
                let scaled =
                    _mm512_reduce_add_epi32(accs[r]) - unsafe { q6_k_offset_avx2(scales, rows[r]) };
                sums[r][row] += (activation_scale(rows[r]) * d_w) * scaled as f32;
                r += 1;
            }
        }
    }
    sums
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q4_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    let mut sums = [0f32; TILE];
    let nibbles = _mm256_set1_epi8(0x0f);
    let zero = _mm512_setzero_si512();
    for (block, activation) in activation_blocks(activations).iter().enumerate() {
        let blocks: [&[u8]; TILE] =
            std::array::from_fn(|row| &weights[row][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES]);
        let unpacked: [([u8; 8], [u8; 8]); TILE] =
            std::array::from_fn(|row| q4_k_scales(blocks[row]));
        let mut accs = [zero; TILE];
        for pair in 0..4 {
            let act_64 = unsafe { load512(activation, CODES_OFFSET + 64 * pair) };
            for row in 0..TILE {
                let packed = unsafe { load256(blocks[row], 16 + 32 * pair) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                let scales = &unpacked[row].0;
                let sv = unsafe { pack_scales_pair_i16(scales[2 * pair], scales[2 * pair + 1]) };
                accs[row] = _mm512_dpwssd_epi32(accs[row], _mm512_maddubs_epi16(q4_64, act_64), sv);
            }
        }
        for row in 0..TILE {
            let scaled = _mm512_reduce_add_epi32(accs[row]);
            let minimum = q4_k_minimum_sum(activation, &unpacked[row].1);
            sums[row] += q4_k_combine(blocks[row], activation, scaled, minimum);
        }
    }
    sums
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q6_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    let mut sums = [0f32; TILE];
    let nibbles512 = _mm512_set1_epi8(0x0f);
    let pairs256 = _mm256_set1_epi8(3);
    let zero = _mm512_setzero_si512();
    for (block, activation) in activation_blocks(activations).iter().enumerate() {
        let blocks: [&[u8]; TILE] =
            std::array::from_fn(|row| &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]);
        let mut accs = [zero; TILE];
        for half in 0..2 {
            let act_01 = unsafe { load512(activation, CODES_OFFSET + 128 * half) };
            let act_23 = unsafe { load512(activation, CODES_OFFSET + 128 * half + 64) };
            for row in 0..TILE {
                let weight = blocks[row];
                let scales = &weight[192..208];
                let low_64 = unsafe { load512(weight, 64 * half) };
                let high = unsafe { load256(weight, 128 + 32 * half) };

                let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<2>(high),
                    pairs256,
                ));
                let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<4>(high),
                    pairs256,
                ));
                let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<6>(high),
                    pairs256,
                ));
                let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);

                let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                let q23 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                    h23,
                );

                let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                let a = _mm512_dpwssd_epi32(accs[row], _mm512_maddubs_epi16(q01, act_01), s01);
                accs[row] = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(q23, act_23), s23);
            }
        }
        for row in 0..TILE {
            let scaled = _mm512_reduce_add_epi32(accs[row])
                - unsafe { q6_k_offset_avx2(&blocks[row][192..208], activation) };
            sums[row] += q6_k_combine(blocks[row], activation, scaled);
        }
    }
    sums
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx2")]
pub(super) unsafe fn q6_k_row(weights: &[u8], activations: &[u8]) -> f32 {
    let mut sum = 0f32;
    let nibbles512 = _mm512_set1_epi8(0x0f);
    let pairs256 = _mm256_set1_epi8(3);
    let zero = _mm512_setzero_si512();
    for (weight, activation) in weights
        .chunks_exact(Q6_K_BYTES)
        .zip(activation_blocks(activations))
    {
        let scales = &weight[192..208];
        let mut acc = zero;
        for half in 0..2 {
            let act_01 = unsafe { load512(activation, CODES_OFFSET + 128 * half) };
            let act_23 = unsafe { load512(activation, CODES_OFFSET + 128 * half + 64) };
            let low_64 = unsafe { load512(weight, 64 * half) };
            let high = unsafe { load256(weight, 128 + 32 * half) };

            let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
            let h1 =
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(high), pairs256));
            let h2 =
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(high), pairs256));
            let h3 =
                _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(high), pairs256));
            let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
            let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);

            let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
            let q23 = _mm512_or_si512(
                _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                h23,
            );

            let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
            let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
            let a = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(q01, act_01), s01);
            acc = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(q23, act_23), s23);
        }
        let scaled = _mm512_reduce_add_epi32(acc) - unsafe { q6_k_offset_avx2(scales, activation) };
        sum += q6_k_combine(weight, activation, scaled);
    }
    sum
}
