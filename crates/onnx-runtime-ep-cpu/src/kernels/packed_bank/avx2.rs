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
use onnx_runtime_ir::dequantize_packed::Format;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Exact E2M1 codebook multiplied by 2 so every value fits in signed `i8` for
/// 1-cycle `vpshufb` decoding (`decode_e2m1(code) * 2.0`).
const E2M1_DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline(always)]
fn e8m0_half_scale(exponent: u8) -> f32 {
    match exponent {
        0 => f32::from_bits(0x0020_0000),
        1 => f32::from_bits(0x0040_0000),
        0xff => f32::NAN,
        _ => f32::from_bits(u32::from(exponent - 1) << 23),
    }
}

/// Cold-path exact scalar dot for a single 32-element MXFP4 block with extreme
/// exponent (`exp <= 1` subnormal or `exp >= 254` overflow/NaN) using the bank's
/// canonical decoder so SIMD and scalar agree identically on every edge class.
#[cold]
fn mxfp4_special_block_dot(bank: &Bank<'_>, row: usize, block: usize, x: &[f32]) -> f32 {
    let mut vals = [0.0f32; 256];
    let weights = bank.decode_block(row, block, &mut vals);
    let mut sum = 0.0f32;
    for (&a, &w) in x.iter().zip(weights) {
        sum += a * w;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn project_mxfp4_avx512(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    const QK: usize = 32;
    const BB: usize = 17;
    let blocks = bank.depth / QK;
    let row_stride = blocks * BB;
    let lut = unsafe { _mm_loadu_si128(E2M1_DOUBLED.as_ptr().cast()) };
    let mask_lo = _mm_set1_epi8(0x0f);
    let data_ptr = bank.data.as_ptr();
    let x_ptr = input.as_ptr();

    let mut row = 0usize;
    while row + 8 <= output.len() {
        let mut acc = [_mm512_setzero_ps(); 8];
        let mut special_fix = [0.0f32; 8];
        let row_ptrs: [*const u8; 8] =
            std::array::from_fn(|r| unsafe { data_ptr.add((first + row + r) * row_stride) });
        for b in 0..blocks {
            let x_lo = unsafe { _mm512_loadu_ps(x_ptr.add(b * QK)) };
            let x_hi = unsafe { _mm512_loadu_ps(x_ptr.add(b * QK + 16)) };
            let boff = b * BB;
            for r in 0..8 {
                let bp = unsafe { row_ptrs[r].add(boff) };
                let exp = unsafe { *bp };
                if !(2..=253).contains(&exp) {
                    special_fix[r] += mxfp4_special_block_dot(
                        bank,
                        first + row + r,
                        b,
                        &input[b * QK..b * QK + QK],
                    );
                    continue;
                }
                let raw = unsafe { _mm_loadu_si128(bp.add(1).cast()) };
                let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_lo));
                let w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
                let w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
                let dot = _mm512_fmadd_ps(x_hi, w_hi, _mm512_mul_ps(x_lo, w_lo));
                let scale = _mm512_set1_ps(e8m0_half_scale(exp));
                acc[r] = _mm512_fmadd_ps(scale, dot, acc[r]);
            }
        }
        for r in 0..8 {
            output[row + r] = _mm512_reduce_add_ps(acc[r]) + special_fix[r];
        }
        row += 8;
    }

    while row + 4 <= output.len() {
        let mut acc = [_mm512_setzero_ps(); 4];
        let mut special_fix = [0.0f32; 4];
        let row_ptrs: [*const u8; 4] =
            std::array::from_fn(|r| unsafe { data_ptr.add((first + row + r) * row_stride) });
        for b in 0..blocks {
            let x_lo = unsafe { _mm512_loadu_ps(x_ptr.add(b * QK)) };
            let x_hi = unsafe { _mm512_loadu_ps(x_ptr.add(b * QK + 16)) };
            let boff = b * BB;
            for r in 0..4 {
                let bp = unsafe { row_ptrs[r].add(boff) };
                let exp = unsafe { *bp };
                if !(2..=253).contains(&exp) {
                    special_fix[r] += mxfp4_special_block_dot(
                        bank,
                        first + row + r,
                        b,
                        &input[b * QK..b * QK + QK],
                    );
                    continue;
                }
                let raw = unsafe { _mm_loadu_si128(bp.add(1).cast()) };
                let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_lo));
                let w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
                let w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
                let dot = _mm512_fmadd_ps(x_hi, w_hi, _mm512_mul_ps(x_lo, w_lo));
                let scale = _mm512_set1_ps(e8m0_half_scale(exp));
                acc[r] = _mm512_fmadd_ps(scale, dot, acc[r]);
            }
        }
        for r in 0..4 {
            output[row + r] = _mm512_reduce_add_ps(acc[r]) + special_fix[r];
        }
        row += 4;
    }

    let mut scratch = [0.0f32; 256];
    for (offset, dst) in output[row..].iter_mut().enumerate() {
        *dst = bank.dot(first + row + offset, input, &mut scratch);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn project_mxfp4_avx2(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    const QK: usize = 32;
    const BB: usize = 17;
    let blocks = bank.depth / QK;
    let row_stride = blocks * BB;
    let lut = unsafe { _mm_loadu_si128(E2M1_DOUBLED.as_ptr().cast()) };
    let mask_lo = _mm_set1_epi8(0x0f);
    let data_ptr = bank.data.as_ptr();
    let x_ptr = input.as_ptr();

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s2 = _mm_add_ps(s, sh);
        let s3 = _mm_add_ss(s2, _mm_movehl_ps(sh, s2));
        _mm_cvtss_f32(s3)
    }

    let mut row = 0usize;
    while row + 4 <= output.len() {
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut special_fix = [0.0f32; 4];
        let row_ptrs: [*const u8; 4] =
            std::array::from_fn(|r| unsafe { data_ptr.add((first + row + r) * row_stride) });
        for b in 0..blocks {
            let x0 = unsafe { _mm256_loadu_ps(x_ptr.add(b * QK)) };
            let x1 = unsafe { _mm256_loadu_ps(x_ptr.add(b * QK + 8)) };
            let x2 = unsafe { _mm256_loadu_ps(x_ptr.add(b * QK + 16)) };
            let x3 = unsafe { _mm256_loadu_ps(x_ptr.add(b * QK + 24)) };
            let boff = b * BB;
            for r in 0..4 {
                let bp = unsafe { row_ptrs[r].add(boff) };
                let exp = unsafe { *bp };
                if !(2..=253).contains(&exp) {
                    special_fix[r] += mxfp4_special_block_dot(
                        bank,
                        first + row + r,
                        b,
                        &input[b * QK..b * QK + QK],
                    );
                    continue;
                }
                let raw = unsafe { _mm_loadu_si128(bp.add(1).cast()) };
                let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
                let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_lo));
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo_i8)));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi_i8)));
                let d0 = _mm256_fmadd_ps(x1, w1, _mm256_mul_ps(x0, w0));
                let d1 = _mm256_fmadd_ps(x3, w3, _mm256_mul_ps(x2, w2));
                let scale = _mm256_set1_ps(e8m0_half_scale(exp));
                acc[r] = _mm256_fmadd_ps(scale, _mm256_add_ps(d0, d1), acc[r]);
            }
        }
        for r in 0..4 {
            output[row + r] = unsafe { hsum256_ps(acc[r]) } + special_fix[r];
        }
        row += 4;
    }

    let mut scratch = [0.0f32; 256];
    for (offset, dst) in output[row..].iter_mut().enumerate() {
        *dst = bank.dot(first + row + offset, input, &mut scratch);
    }
}

/// # Safety
/// `avx2` must be available at runtime. `bank` and `input` must satisfy the
/// validated geometry of `Bank::dot` (`input.len() == bank.depth`, `bank.width <= 256`),
/// and `output` must be exclusively writable for `output.len()` rows starting at `first`.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn project(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    if bank.format == Some(Format::Mxfp4) && bank.width == 32 && bank.block_bytes == 17 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime detected avx512f + avx512bw + avx2 + fma and validated MXFP4 geometry.
            unsafe { project_mxfp4_avx512(bank, first, input, output) };
            return;
        }
        if std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: runtime detected avx2 + fma and validated MXFP4 geometry.
            unsafe { project_mxfp4_avx2(bank, first, input, output) };
            return;
        }
    }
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
