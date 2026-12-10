//! Eight-row AVX2 (plus four-row 128-bit remainder) encoded-bank projection.
//!
//! SIMD lanes correspond strictly to independent output rows sharing one
//! sequential `K` traversal — never partial-`K` horizontal reductions:
//! 1. The accumulator is initialized once outside the block loop so block
//!    boundaries never regroup floating-point additions.
//! 2. Products and additions use separate `_mm256_mul_ps` + `_mm256_add_ps`
//!    (`_mm_mul_ps` + `_mm_add_ps` on the 4-row tail) rather than FMA, matching
//!    `Bank::dot` (`sum += a * weight`) to 0 ULP across every input and block width.
use super::Bank;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// # Safety
/// `avx2` must be available at runtime. `bank` and `input` must satisfy the
/// validated geometry of `Bank::dot` (`input.len() == bank.depth`, `bank.width <= 256`),
/// and `output` must be exclusively writable for `output.len()` rows starting at `first`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn project(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    let mut decoded = [[0.0f32; 256]; 8];
    let blocks = bank.depth / bank.width;
    let full_rows_8 = output.len() / 8 * 8;
    let full_width_8 = bank.width / 8 * 8;

    // SAFETY: Each 8-row tile lies within `0..output.len()` and validated bank rows.
    // `k + 8 <= full_width_8 <= bank.width <= 256`, and tail `k < bank.width`.
    unsafe {
        for row in (0..full_rows_8).step_by(8) {
            let mut acc = _mm256_setzero_ps();
            for block in 0..blocks {
                for (lane, scratch) in decoded.iter_mut().enumerate() {
                    bank.decode_block(first + row + lane, block, scratch);
                }
                let x = input.as_ptr().add(block * bank.width);
                for k in (0..full_width_8).step_by(8) {
                    let w0 = _mm256_loadu_ps(decoded[0].as_ptr().add(k));
                    let w1 = _mm256_loadu_ps(decoded[1].as_ptr().add(k));
                    let w2 = _mm256_loadu_ps(decoded[2].as_ptr().add(k));
                    let w3 = _mm256_loadu_ps(decoded[3].as_ptr().add(k));
                    let w4 = _mm256_loadu_ps(decoded[4].as_ptr().add(k));
                    let w5 = _mm256_loadu_ps(decoded[5].as_ptr().add(k));
                    let w6 = _mm256_loadu_ps(decoded[6].as_ptr().add(k));
                    let w7 = _mm256_loadu_ps(decoded[7].as_ptr().add(k));

                    let t0 = _mm256_unpacklo_ps(w0, w1);
                    let t1 = _mm256_unpackhi_ps(w0, w1);
                    let t2 = _mm256_unpacklo_ps(w2, w3);
                    let t3 = _mm256_unpackhi_ps(w2, w3);
                    let t4 = _mm256_unpacklo_ps(w4, w5);
                    let t5 = _mm256_unpackhi_ps(w4, w5);
                    let t6 = _mm256_unpacklo_ps(w6, w7);
                    let t7 = _mm256_unpackhi_ps(w6, w7);

                    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
                    let s1 = _mm256_shuffle_ps::<0xee>(t0, t2);
                    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
                    let s3 = _mm256_shuffle_ps::<0xee>(t1, t3);
                    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
                    let s5 = _mm256_shuffle_ps::<0xee>(t4, t6);
                    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
                    let s7 = _mm256_shuffle_ps::<0xee>(t5, t7);

                    let columns = [
                        _mm256_permute2f128_ps::<0x20>(s0, s4),
                        _mm256_permute2f128_ps::<0x20>(s1, s5),
                        _mm256_permute2f128_ps::<0x20>(s2, s6),
                        _mm256_permute2f128_ps::<0x20>(s3, s7),
                        _mm256_permute2f128_ps::<0x31>(s0, s4),
                        _mm256_permute2f128_ps::<0x31>(s1, s5),
                        _mm256_permute2f128_ps::<0x31>(s2, s6),
                        _mm256_permute2f128_ps::<0x31>(s3, s7),
                    ];

                    for (j, &col_vec) in columns.iter().enumerate() {
                        let vx = _mm256_set1_ps(*x.add(k + j));
                        acc = _mm256_add_ps(acc, _mm256_mul_ps(vx, col_vec));
                    }
                }
                for k in full_width_8..bank.width {
                    let weights = [
                        decoded[0][k],
                        decoded[1][k],
                        decoded[2][k],
                        decoded[3][k],
                        decoded[4][k],
                        decoded[5][k],
                        decoded[6][k],
                        decoded[7][k],
                    ];
                    let vw = _mm256_loadu_ps(weights.as_ptr());
                    let vx = _mm256_set1_ps(*x.add(k));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(vx, vw));
                }
            }
            _mm256_storeu_ps(output.as_mut_ptr().add(row), acc);
        }

        let mut row_cursor = full_rows_8;
        if output.len() - row_cursor >= 4 {
            let full_width_4 = bank.width / 4 * 4;
            let mut acc = _mm_setzero_ps();
            for block in 0..blocks {
                for (lane, scratch) in decoded[..4].iter_mut().enumerate() {
                    bank.decode_block(first + row_cursor + lane, block, scratch);
                }
                let x = input.as_ptr().add(block * bank.width);
                for k in (0..full_width_4).step_by(4) {
                    let mut c0 = _mm_loadu_ps(decoded[0].as_ptr().add(k));
                    let mut c1 = _mm_loadu_ps(decoded[1].as_ptr().add(k));
                    let mut c2 = _mm_loadu_ps(decoded[2].as_ptr().add(k));
                    let mut c3 = _mm_loadu_ps(decoded[3].as_ptr().add(k));
                    _MM_TRANSPOSE4_PS(&mut c0, &mut c1, &mut c2, &mut c3);
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(*x.add(k)), c0));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(*x.add(k + 1)), c1));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(*x.add(k + 2)), c2));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(*x.add(k + 3)), c3));
                }
                for k in full_width_4..bank.width {
                    let weights = [decoded[0][k], decoded[1][k], decoded[2][k], decoded[3][k]];
                    let vw = _mm_loadu_ps(weights.as_ptr());
                    let vx = _mm_set1_ps(*x.add(k));
                    acc = _mm_add_ps(acc, _mm_mul_ps(vx, vw));
                }
            }
            _mm_storeu_ps(output.as_mut_ptr().add(row_cursor), acc);
            row_cursor += 4;
        }

        for (column, value) in output[row_cursor..].iter_mut().enumerate() {
            *value = bank.dot(first + row_cursor + column, input, &mut decoded[0]);
        }
    }
}
