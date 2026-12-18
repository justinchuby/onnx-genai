use super::*;
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn load(bytes: &[u8], at: usize) -> __m256i {
    debug_assert!(at + 32 <= bytes.len());
    // SAFETY: callers pass in-bounds 32-byte windows of fixed-size blocks.
    unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at).cast()) }
}

#[inline(always)]
unsafe fn horizontal_sum(value: __m256i) -> i32 {
    // SAFETY: only reached from AVX2 kernels selected by runtime detection.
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

#[target_feature(enable = "avx2")]
pub(super) unsafe fn q4_k_row(weights: &[u8], activations: &[u8]) -> f32 {
    let mut sum = 0f32;
    let nibbles = _mm256_set1_epi8(0x0f);
    for (weight, activation) in weights
        .chunks_exact(Q4_K_BYTES)
        .zip(activation_blocks(activations))
    {
        let (scales, mins) = q4_k_scales(weight);
        let mut accumulator = _mm256_setzero_si256();
        for pair in 0..4 {
            // SAFETY: the 144-byte Q4_K block holds 128 quant bytes at 16
            // and the 292-byte activation block 256 codes at 4.
            let packed = unsafe { load(weight, 16 + 32 * pair) };
            let low = _mm256_and_si256(packed, nibbles);
            let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
            let first = unsafe { load(activation, CODES_OFFSET + 64 * pair) };
            let second = unsafe { load(activation, CODES_OFFSET + 64 * pair + 32) };
            let first = _mm256_madd_epi16(
                _mm256_maddubs_epi16(low, first),
                _mm256_set1_epi16(i16::from(scales[2 * pair])),
            );
            let second = _mm256_madd_epi16(
                _mm256_maddubs_epi16(high, second),
                _mm256_set1_epi16(i16::from(scales[2 * pair + 1])),
            );
            accumulator = _mm256_add_epi32(accumulator, _mm256_add_epi32(first, second));
        }
        let scaled = unsafe { horizontal_sum(accumulator) };
        let minimum = q4_k_minimum_sum(activation, &mins);
        sum += q4_k_combine(weight, activation, scaled, minimum);
    }
    sum
}

/// One persistent rows8 group against one activation row. Each activation
/// code window is loaded once for eight rows; pre-unpacked scales and
/// pre-widened f32 `d`/`dmin` remove per-row unpacking, and the eight
/// integer sums and combines run as single vectors. Per lane the integers
/// equal [`q4_k_row`]'s and the f32 sequence is
/// `sum + ((a.d*d)*S - (a.d*dmin)*M)` with separate (unfused) roundings,
/// so results are bit-identical.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q4_k_rows8(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let nibbles = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut sums = _mm256_setzero_ps();
    for (block, activation) in group
        .chunks_exact(Q4_K_ROWS8_BYTES)
        .zip(activation_blocks(activations))
    {
        let mut scaled = _mm256_setzero_si256();
        for pair in 0..4 {
            let mut acc_lo = _mm256_setzero_si256();
            let mut acc_hi = _mm256_setzero_si256();
            let off = CODES_OFFSET + 64 * pair;
            for t in 0..8 {
                let packed = unsafe { load(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let a_lo = _mm256_set1_epi32(unsafe {
                    std::ptr::read_unaligned(activation.as_ptr().add(off + 4 * t).cast())
                });
                let a_hi = _mm256_set1_epi32(unsafe {
                    std::ptr::read_unaligned(activation.as_ptr().add(off + 32 + 4 * t).cast())
                });
                acc_lo = _mm256_add_epi32(
                    acc_lo,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(low, a_lo), ones),
                );
                acc_hi = _mm256_add_epi32(
                    acc_hi,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(high, a_hi), ones),
                );
            }
            let s_lo = _mm256_cvtepu8_epi32(unsafe {
                _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
            });
            let s_hi = _mm256_cvtepu8_epi32(unsafe {
                _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
            });
            scaled = _mm256_add_epi32(scaled, _mm256_mullo_epi32(acc_lo, s_lo));
            scaled = _mm256_add_epi32(scaled, _mm256_mullo_epi32(acc_hi, s_hi));
        }
        // SAFETY: the 16 i16 group sums occupy activation bytes 260..292.
        let pair_sums = _mm256_madd_epi16(unsafe { load(activation, SUMS_OFFSET) }, ones);
        let mut minimum = _mm256_setzero_si256();
        for sub in 0..8 {
            // SAFETY: 8 minimum bytes per sub-block lie within 128..192.
            let mins = _mm256_cvtepu8_epi32(unsafe {
                _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 8 * sub).cast())
            });
            let sum = _mm256_permutevar8x32_epi32(pair_sums, _mm256_set1_epi32(sub as i32));
            minimum = _mm256_add_epi32(minimum, _mm256_mullo_epi32(mins, sum));
        }
        let d_act = _mm256_set1_ps(activation_scale(activation));
        // SAFETY: f32 d at 0..32 and dmin at 32..64 of the group block.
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
    // SAFETY: `out` holds exactly eight f32 lanes.
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
    out
}

/// One rows8 group against `GEMM_ROWS` activation rows over the 4-byte
/// interleaved layout: each packed 32-byte quant slice is unpacked once and
/// feeds all 4 activation rows with zero horizontal reductions.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q4_k_rows8_gemm(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; ROWS8]; GEMM_ROWS] {
    let nibbles = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut sums = [_mm256_setzero_ps(); GEMM_ROWS];
    let activations = activations.map(activation_blocks);
    for (index, block) in group.chunks_exact(Q4_K_ROWS8_BYTES).enumerate() {
        let rows: [&ActivationBlock; GEMM_ROWS] =
            std::array::from_fn(|row| &activations[row][index]);
        let mut scaled = [_mm256_setzero_si256(); GEMM_ROWS];
        for pair in 0..4 {
            let mut acc_lo = [_mm256_setzero_si256(); GEMM_ROWS];
            let mut acc_hi = [_mm256_setzero_si256(); GEMM_ROWS];
            let off = CODES_OFFSET + 64 * pair;
            for t in 0..8 {
                let packed = unsafe { load(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                for r in 0..GEMM_ROWS {
                    let a_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(rows[r].as_ptr().add(off + 4 * t).cast())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(rows[r].as_ptr().add(off + 32 + 4 * t).cast())
                    });
                    acc_lo[r] = _mm256_add_epi32(
                        acc_lo[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(low, a_lo), ones),
                    );
                    acc_hi[r] = _mm256_add_epi32(
                        acc_hi[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(high, a_hi), ones),
                    );
                }
            }
            let s_lo = _mm256_cvtepu8_epi32(unsafe {
                _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
            });
            let s_hi = _mm256_cvtepu8_epi32(unsafe {
                _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
            });
            for r in 0..GEMM_ROWS {
                scaled[r] = _mm256_add_epi32(scaled[r], _mm256_mullo_epi32(acc_lo[r], s_lo));
                scaled[r] = _mm256_add_epi32(scaled[r], _mm256_mullo_epi32(acc_hi[r], s_hi));
            }
        }
        let (d, dmin) = unsafe {
            (
                _mm256_loadu_ps(block.as_ptr().cast()),
                _mm256_loadu_ps(block.as_ptr().add(32).cast()),
            )
        };
        for ((total, sc), activation) in sums.iter_mut().zip(scaled).zip(rows) {
            let pair_sums = _mm256_madd_epi16(unsafe { load(activation, SUMS_OFFSET) }, ones);
            let mut minimum = _mm256_setzero_si256();
            for sub in 0..8 {
                let mins = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 8 * sub).cast())
                });
                let sum = _mm256_permutevar8x32_epi32(pair_sums, _mm256_set1_epi32(sub as i32));
                minimum = _mm256_add_epi32(minimum, _mm256_mullo_epi32(mins, sum));
            }
            let d_act = _mm256_set1_ps(activation_scale(activation));
            let term = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(sc)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
            );
            *total = _mm256_add_ps(*total, term);
        }
    }
    let mut out = [[0f32; ROWS8]; GEMM_ROWS];
    for (target, sum) in out.iter_mut().zip(sums) {
        // SAFETY: each target holds exactly eight f32 lanes.
        unsafe { _mm256_storeu_ps(target.as_mut_ptr(), sum) };
    }
    out
}

/// `TILE` output rows against one activation row: each activation code
/// window is loaded once and feeds every row's accumulator (the llama.cpp
/// multi-output GEMV structure). Per row, the integer sums and the f32
/// combine sequence equal [`q4_k_row`], so results are bit-identical.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q4_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    let mut sums = [0f32; TILE];
    let nibbles = _mm256_set1_epi8(0x0f);
    for (block, activation) in activation_blocks(activations).iter().enumerate() {
        let blocks: [&[u8]; TILE] =
            std::array::from_fn(|row| &weights[row][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES]);
        let unpacked: [([u8; 8], [u8; 8]); TILE] =
            std::array::from_fn(|row| q4_k_scales(blocks[row]));
        let mut accumulators = [_mm256_setzero_si256(); TILE];
        for pair in 0..4 {
            // SAFETY: fixed-size Q4_K and Q8_K blocks as in `q4_k_row`.
            let first = unsafe { load(activation, CODES_OFFSET + 64 * pair) };
            let second = unsafe { load(activation, CODES_OFFSET + 64 * pair + 32) };
            for row in 0..TILE {
                let packed = unsafe { load(blocks[row], 16 + 32 * pair) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let scales = &unpacked[row].0;
                let first = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(low, first),
                    _mm256_set1_epi16(i16::from(scales[2 * pair])),
                );
                let second = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(high, second),
                    _mm256_set1_epi16(i16::from(scales[2 * pair + 1])),
                );
                accumulators[row] =
                    _mm256_add_epi32(accumulators[row], _mm256_add_epi32(first, second));
            }
        }
        for row in 0..TILE {
            let scaled = unsafe { horizontal_sum(accumulators[row]) };
            let minimum = q4_k_minimum_sum(activation, &unpacked[row].1);
            sums[row] += q4_k_combine(blocks[row], activation, scaled, minimum);
        }
    }
    sums
}

/// Q6_K counterpart of [`q4_k_tile`], bit-identical to [`q6_k_row`].
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q6_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    let mut sums = [0f32; TILE];
    let nibbles = _mm256_set1_epi8(0x0f);
    let pairs = _mm256_set1_epi8(3);
    for (block, activation) in activation_blocks(activations).iter().enumerate() {
        let blocks: [&[u8]; TILE] =
            std::array::from_fn(|row| &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]);
        let mut accumulators = [_mm256_setzero_si256(); TILE];
        for half in 0..2 {
            // SAFETY: fixed-size Q6_K and Q8_K blocks as in `q6_k_row`.
            let codes: [__m256i; 4] = std::array::from_fn(|quarter| unsafe {
                load(activation, CODES_OFFSET + 128 * half + 32 * quarter)
            });
            for row in 0..TILE {
                let weight = blocks[row];
                let scales = &weight[192..208];
                let low0 = unsafe { load(weight, 64 * half) };
                let low1 = unsafe { load(weight, 64 * half + 32) };
                let high = unsafe { load(weight, 128 + 32 * half) };
                let quants = [
                    _mm256_or_si256(
                        _mm256_and_si256(low0, nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(low1, nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<2>(high),
                            pairs,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0), nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<4>(high),
                            pairs,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1), nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<6>(high),
                            pairs,
                        )),
                    ),
                ];
                for (quarter, quant) in quants.into_iter().enumerate() {
                    let group = 8 * half + 2 * quarter;
                    let scale = _mm256_set_m128i(
                        _mm_set1_epi16(i16::from(scales[group + 1] as i8)),
                        _mm_set1_epi16(i16::from(scales[group] as i8)),
                    );
                    accumulators[row] = _mm256_add_epi32(
                        accumulators[row],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(quant, codes[quarter]), scale),
                    );
                }
            }
        }
        for row in 0..TILE {
            let scaled =
                unsafe { horizontal_sum(accumulators[row]) } - q6_k_offset(blocks[row], activation);
            sums[row] += q6_k_combine(blocks[row], activation, scaled);
        }
    }
    sums
}

/// Vectorized 256-element Q8_K block quantization, 0-ULP bit-identical to
/// the scalar `nearest_int(iscale * value).min(127)` loop and 16-byte sums.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn quantize_block_256(
    values: &[f32; QK_K],
    iscale: f32,
    codes: &mut [u8; QK_K],
    sums: &mut [u8; codec::SUMS_BYTES],
) {
    let v_iscale = _mm256_set1_ps(iscale);
    let v_magic = _mm256_set1_ps(12_582_912.0f32);
    let v_mask = _mm256_set1_epi32(0x007f_ffff);
    let v_bias = _mm256_set1_epi32(0x0040_0000);
    let v_max = _mm256_set1_epi32(127);
    let ones128 = _mm_set1_epi8(1);
    let ones16 = _mm_set1_epi16(1);
    for (group, sum) in sums.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let base = group * codec::GROUP_ELEMENTS;
        let f0 = unsafe { _mm256_loadu_ps(values.as_ptr().add(base)) };
        let f1 = unsafe { _mm256_loadu_ps(values.as_ptr().add(base + 8)) };
        let r0 = _mm256_castps_si256(_mm256_add_ps(_mm256_mul_ps(f0, v_iscale), v_magic));
        let r1 = _mm256_castps_si256(_mm256_add_ps(_mm256_mul_ps(f1, v_iscale), v_magic));
        let q0 = _mm256_min_epi32(
            _mm256_sub_epi32(_mm256_and_si256(r0, v_mask), v_bias),
            v_max,
        );
        let q1 = _mm256_min_epi32(
            _mm256_sub_epi32(_mm256_and_si256(r1, v_mask), v_bias),
            v_max,
        );
        let p16_lo = _mm_packs_epi32(
            _mm256_castsi256_si128(q0),
            _mm256_extracti128_si256::<1>(q0),
        );
        let p16_hi = _mm_packs_epi32(
            _mm256_castsi256_si128(q1),
            _mm256_extracti128_si256::<1>(q1),
        );
        let p8 = _mm_packs_epi16(p16_lo, p16_hi);
        unsafe { _mm_storeu_si128(codes.as_mut_ptr().add(base).cast(), p8) };
        let s16 = _mm_maddubs_epi16(ones128, p8);
        let s32 = _mm_madd_epi16(s16, ones16);
        let s32 = _mm_add_epi32(s32, _mm_shuffle_epi32::<0b0100_1110>(s32));
        let s32 = _mm_add_epi32(s32, _mm_shuffle_epi32::<0b1011_0001>(s32));
        let total = _mm_cvtsi128_si32(s32) as i16;
        *sum = total.to_le_bytes();
    }
}

/// Four activation rows against four Q6_K weight rows (AVX2 fallback).
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q6_k_tile_gemm4(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; TILE]; GEMM_ROWS] {
    let mut sums = [[0f32; TILE]; GEMM_ROWS];
    let nibbles = _mm256_set1_epi8(0x0f);
    let pairs = _mm256_set1_epi8(3);
    let activations = activations.map(activation_blocks);
    let blocks = activations[0].len();
    for block in 0..blocks {
        let act_blocks: [&ActivationBlock; GEMM_ROWS] =
            std::array::from_fn(|r| &activations[r][block]);
        let w_blocks: [&[u8]; TILE] =
            std::array::from_fn(|row| &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]);
        for row in 0..TILE {
            let weight = w_blocks[row];
            let scales = &weight[192..208];
            let mut accs = [_mm256_setzero_si256(); GEMM_ROWS];
            for half in 0..2 {
                let low0 = unsafe { load(weight, 64 * half) };
                let low1 = unsafe { load(weight, 64 * half + 32) };
                let high = unsafe { load(weight, 128 + 32 * half) };
                let quants = [
                    _mm256_or_si256(
                        _mm256_and_si256(low0, nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(low1, nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<2>(high),
                            pairs,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0), nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<4>(high),
                            pairs,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1), nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<6>(high),
                            pairs,
                        )),
                    ),
                ];
                for (quarter, quant) in quants.into_iter().enumerate() {
                    let group = 8 * half + 2 * quarter;
                    let scale = _mm256_set_m128i(
                        _mm_set1_epi16(i16::from(scales[group + 1] as i8)),
                        _mm_set1_epi16(i16::from(scales[group] as i8)),
                    );
                    for (acc, act) in accs.iter_mut().zip(act_blocks) {
                        let codes = unsafe { load(act, CODES_OFFSET + 128 * half + 32 * quarter) };
                        *acc = _mm256_add_epi32(
                            *acc,
                            _mm256_madd_epi16(_mm256_maddubs_epi16(quant, codes), scale),
                        );
                    }
                }
            }
            for r in 0..GEMM_ROWS {
                let scaled =
                    unsafe { horizontal_sum(accs[r]) } - q6_k_offset(weight, act_blocks[r]);
                sums[r][row] += q6_k_combine(weight, act_blocks[r], scaled);
            }
        }
    }
    sums
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn q6_k_row(weights: &[u8], activations: &[u8]) -> f32 {
    let mut sum = 0f32;
    let nibbles = _mm256_set1_epi8(0x0f);
    let pairs = _mm256_set1_epi8(3);
    for (weight, activation) in weights
        .chunks_exact(Q6_K_BYTES)
        .zip(activation_blocks(activations))
    {
        let scales = &weight[192..208];
        let mut accumulator = _mm256_setzero_si256();
        for half in 0..2 {
            // SAFETY: the 210-byte Q6_K block holds 128 low bytes, then 64
            // high-bit bytes; activation codes occupy bytes 4..260.
            let low0 = unsafe { load(weight, 64 * half) };
            let low1 = unsafe { load(weight, 64 * half + 32) };
            let high = unsafe { load(weight, 128 + 32 * half) };
            let quants = [
                _mm256_or_si256(
                    _mm256_and_si256(low0, nibbles),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(low1, nibbles),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<2>(high), pairs)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(low0), nibbles),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<4>(high), pairs)),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(low1), nibbles),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srli_epi16::<6>(high), pairs)),
                ),
            ];
            for (quarter, quant) in quants.into_iter().enumerate() {
                let codes = unsafe { load(activation, CODES_OFFSET + 128 * half + 32 * quarter) };
                let group = 8 * half + 2 * quarter;
                let scale = _mm256_set_m128i(
                    _mm_set1_epi16(i16::from(scales[group + 1] as i8)),
                    _mm_set1_epi16(i16::from(scales[group] as i8)),
                );
                accumulator = _mm256_add_epi32(
                    accumulator,
                    _mm256_madd_epi16(_mm256_maddubs_epi16(quant, codes), scale),
                );
            }
        }
        let scaled = unsafe { horizontal_sum(accumulator) } - q6_k_offset(weight, activation);
        sum += q6_k_combine(weight, activation, scaled);
    }
    sum
}
