//! x86_64 `avx2 + avxvnni` (256-bit VEX `vpdpbusd`) `Q4_K` `rows8` kernels for
//! Intel client processors without AVX-512 (Alder Lake, Raptor Lake, Meteor
//! Lake, Arrow Lake, Lunar Lake).
//!
//! Uses single-instruction `_mm256_dpbusd_avx_epi32` in place of AVX2's
//! 3-instruction `vpmaddubsw + vpmaddwd + vpaddd` chain while preserving exact
//! 0-ULP bit-identity with [`super::q4_k_rows8_scalar`].
use super::*;
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn load(slice: &[u8], at: usize) -> __m256i {
    // SAFETY: caller guarantees `at + 32 <= slice.len()`.
    unsafe { _mm256_loadu_si256(slice.as_ptr().add(at).cast()) }
}

macro_rules! define_q4_k_vnni256 {
    ($mod_name:ident, $features:literal, $dpbusd:ident) => {
        pub(super) mod $mod_name {
            use super::*;

            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn compute_minimum_avx2(
                block: &[u8],
                activation: &[u8],
                ones: __m256i,
            ) -> __m256i {
                let pair_sums = _mm256_madd_epi16(unsafe { load(activation, SUMS_OFFSET) }, ones);
                let mut minimum = _mm256_setzero_si256();
                for sub in 0..8 {
                    let mins = _mm256_cvtepu8_epi32(unsafe {
                        _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 8 * sub).cast())
                    });
                    let sum = _mm256_permutevar8x32_epi32(pair_sums, _mm256_set1_epi32(sub as i32));
                    minimum = _mm256_add_epi32(minimum, _mm256_mullo_epi32(mins, sum));
                }
                minimum
            }

            #[inline]
            #[target_feature(enable = $features)]
            unsafe fn combine_rows8_block(
                block: &[u8],
                activation: &ActivationBlock,
                scaled: __m256i,
                minimum: __m256i,
                sums: __m256,
            ) -> __m256 {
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
                _mm256_add_ps(sums, term)
            }

            #[target_feature(enable = $features)]
            pub(crate) unsafe fn q4_k_rows8(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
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
                                std::ptr::read_unaligned(
                                    activation.as_ptr().add(off + 4 * t).cast(),
                                )
                            });
                            let a_hi = _mm256_set1_epi32(unsafe {
                                std::ptr::read_unaligned(
                                    activation.as_ptr().add(off + 32 + 4 * t).cast(),
                                )
                            });
                            acc_lo = $dpbusd(acc_lo, low, a_lo);
                            acc_hi = $dpbusd(acc_hi, high, a_hi);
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
                    let minimum = unsafe { compute_minimum_avx2(block, activation, ones) };
                    sums = unsafe { combine_rows8_block(block, activation, scaled, minimum, sums) };
                }
                let mut out = [0f32; ROWS8];
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
                out
            }

            #[target_feature(enable = $features)]
            pub(crate) unsafe fn q4_k_rows16(
                g0: &[u8],
                g1: &[u8],
                activations: &[u8],
            ) -> ([f32; ROWS8], [f32; ROWS8]) {
                let nibbles = _mm256_set1_epi8(0x0f);
                let ones = _mm256_set1_epi16(1);
                let mut sums0 = _mm256_setzero_ps();
                let mut sums1 = _mm256_setzero_ps();
                for ((b0, b1), activation) in g0
                    .chunks_exact(Q4_K_ROWS8_BYTES)
                    .zip(g1.chunks_exact(Q4_K_ROWS8_BYTES))
                    .zip(activation_blocks(activations))
                {
                    let mut scaled0 = _mm256_setzero_si256();
                    let mut scaled1 = _mm256_setzero_si256();
                    for pair in 0..4 {
                        let mut acc0_lo = _mm256_setzero_si256();
                        let mut acc0_hi = _mm256_setzero_si256();
                        let mut acc1_lo = _mm256_setzero_si256();
                        let mut acc1_hi = _mm256_setzero_si256();
                        let off = CODES_OFFSET + 64 * pair;
                        for t in 0..8 {
                            let a_lo = _mm256_set1_epi32(unsafe {
                                std::ptr::read_unaligned(
                                    activation.as_ptr().add(off + 4 * t).cast(),
                                )
                            });
                            let a_hi = _mm256_set1_epi32(unsafe {
                                std::ptr::read_unaligned(
                                    activation.as_ptr().add(off + 32 + 4 * t).cast(),
                                )
                            });
                            let p0 = unsafe { load(b0, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                            let p1 = unsafe { load(b1, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                            acc0_lo = $dpbusd(acc0_lo, _mm256_and_si256(p0, nibbles), a_lo);
                            acc0_hi = $dpbusd(
                                acc0_hi,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(p0), nibbles),
                                a_hi,
                            );
                            acc1_lo = $dpbusd(acc1_lo, _mm256_and_si256(p1, nibbles), a_lo);
                            acc1_hi = $dpbusd(
                                acc1_hi,
                                _mm256_and_si256(_mm256_srli_epi16::<4>(p1), nibbles),
                                a_hi,
                            );
                        }
                        let s0_lo = _mm256_cvtepu8_epi32(unsafe {
                            _mm_loadl_epi64(b0.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                        });
                        let s0_hi = _mm256_cvtepu8_epi32(unsafe {
                            _mm_loadl_epi64(b0.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                        });
                        let s1_lo = _mm256_cvtepu8_epi32(unsafe {
                            _mm_loadl_epi64(b1.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                        });
                        let s1_hi = _mm256_cvtepu8_epi32(unsafe {
                            _mm_loadl_epi64(b1.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                        });
                        scaled0 = _mm256_add_epi32(scaled0, _mm256_mullo_epi32(acc0_lo, s0_lo));
                        scaled0 = _mm256_add_epi32(scaled0, _mm256_mullo_epi32(acc0_hi, s0_hi));
                        scaled1 = _mm256_add_epi32(scaled1, _mm256_mullo_epi32(acc1_lo, s1_lo));
                        scaled1 = _mm256_add_epi32(scaled1, _mm256_mullo_epi32(acc1_hi, s1_hi));
                    }
                    let min0 = unsafe { compute_minimum_avx2(b0, activation, ones) };
                    let min1 = unsafe { compute_minimum_avx2(b1, activation, ones) };
                    sums0 = unsafe { combine_rows8_block(b0, activation, scaled0, min0, sums0) };
                    sums1 = unsafe { combine_rows8_block(b1, activation, scaled1, min1, sums1) };
                }
                let mut o0 = [0f32; ROWS8];
                let mut o1 = [0f32; ROWS8];
                unsafe {
                    _mm256_storeu_ps(o0.as_mut_ptr(), sums0);
                    _mm256_storeu_ps(o1.as_mut_ptr(), sums1);
                }
                (o0, o1)
            }

            #[target_feature(enable = $features)]
            pub(crate) unsafe fn q4_k_rows8_gemm(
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
                                    std::ptr::read_unaligned(
                                        rows[r].as_ptr().add(off + 4 * t).cast(),
                                    )
                                });
                                let a_hi = _mm256_set1_epi32(unsafe {
                                    std::ptr::read_unaligned(
                                        rows[r].as_ptr().add(off + 32 + 4 * t).cast(),
                                    )
                                });
                                acc_lo[r] = $dpbusd(acc_lo[r], low, a_lo);
                                acc_hi[r] = $dpbusd(acc_hi[r], high, a_hi);
                            }
                        }
                        let s_lo = _mm256_cvtepu8_epi32(unsafe {
                            _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                        });
                        let s_hi = _mm256_cvtepu8_epi32(unsafe {
                            _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                        });
                        for r in 0..GEMM_ROWS {
                            scaled[r] =
                                _mm256_add_epi32(scaled[r], _mm256_mullo_epi32(acc_lo[r], s_lo));
                            scaled[r] =
                                _mm256_add_epi32(scaled[r], _mm256_mullo_epi32(acc_hi[r], s_hi));
                        }
                    }
                    for ((total, sc), activation) in sums.iter_mut().zip(scaled).zip(rows) {
                        let minimum = unsafe { compute_minimum_avx2(block, activation, ones) };
                        *total =
                            unsafe { combine_rows8_block(block, activation, sc, minimum, *total) };
                    }
                }
                let mut out = [[0f32; ROWS8]; GEMM_ROWS];
                for (target, sum) in out.iter_mut().zip(sums) {
                    unsafe { _mm256_storeu_ps(target.as_mut_ptr(), sum) };
                }
                out
            }
        }
    };
}

define_q4_k_vnni256!(vex, "avx2,avxvnni", _mm256_dpbusd_avx_epi32);
#[cfg(test)]
define_q4_k_vnni256!(evex_test, "avx512vl,avx512vnni,avx2", _mm256_dpbusd_epi32);

pub(super) use vex::{q4_k_rows8, q4_k_rows8_gemm, q4_k_rows16};
