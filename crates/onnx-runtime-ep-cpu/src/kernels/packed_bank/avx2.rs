//! Encoded-bank x86/x86_64 SIMD projections.
//!
//! - The generic 8-row AVX2 / 4-row SSE path maps SIMD lanes strictly to
//!   independent output rows sharing one sequential `K` traversal without FMA,
//!   matching `Bank::dot` (`sum += a * weight`) to 0 ULP across every input and
//!   block width.
//! - The `Format::Mxfp4` fast path decodes E2M1 nibbles via `vpshufb` and uses
//!   factored intra-block FMA (`scale * dot(x, E2M1_DOUBLED)`) for normal
//!   exponents (`2..=252`) and safe activations, recomputing any row that hits
//!   an extreme exponent (`exp ∉ 2..=252`) or non-finite intermediate via
//!   exact canonical `Bank::dot`.
use super::{Bank, E2M1_DOUBLED, e8m0_normal_half_scale, mxfp4_safe_max_exp};
use onnx_runtime_ir::dequantize_packed::Format;
#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

const MXFP4_QK: usize = 32;
const MXFP4_BLOCK_BYTES: usize = 17;

#[inline]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn finalize_mxfp4_tile<const ROWS: usize>(
    bank: &Bank<'_>,
    first: usize,
    row: usize,
    fallback_mask: u32,
    sums: [f32; ROWS],
    input: &[f32],
    output: &mut [f32],
    scratch: &mut [f32; 256],
) {
    for (r, &sum) in sums.iter().enumerate() {
        output[row + r] = if (fallback_mask & (1 << r)) == 0 && sum.is_finite() {
            sum
        } else {
            bank.dot(first + row + r, input, scratch)
        };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn project_mxfp4_avx512_tile<const ROWS: usize>(
    bank: &Bank<'_>,
    first: usize,
    row: usize,
    blocks: usize,
    row_stride: usize,
    max_safe_exp: u8,
    lut: __m128i,
    mask_lo: __m128i,
    input: &[f32],
    output: &mut [f32],
    scratch: &mut [f32; 256],
) {
    let data_ptr = bank.data.as_ptr();
    let x_ptr = input.as_ptr();
    let mut acc = [_mm512_setzero_ps(); ROWS];
    let mut fallback_mask = 0u32;
    let row_ptrs: [*const u8; ROWS] =
        std::array::from_fn(|r| unsafe { data_ptr.add((first + row + r) * row_stride) });
    for b in 0..blocks {
        let x_lo = unsafe { _mm512_loadu_ps(x_ptr.add(b * MXFP4_QK)) };
        let x_hi = unsafe { _mm512_loadu_ps(x_ptr.add(b * MXFP4_QK + 16)) };
        let boff = b * MXFP4_BLOCK_BYTES;
        for r in 0..ROWS {
            if (fallback_mask & (1 << r)) != 0 {
                continue;
            }
            let bp = unsafe { row_ptrs[r].add(boff) };
            let exp = unsafe { *bp };
            if exp < 2 || exp > max_safe_exp {
                fallback_mask |= 1 << r;
                continue;
            }
            let raw = unsafe { _mm_loadu_si128(bp.add(1).cast()) };
            let lo_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask_lo));
            let hi_i8 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_lo));
            let w_lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
            let w_hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
            let dot = _mm512_fmadd_ps(x_hi, w_hi, _mm512_mul_ps(x_lo, w_lo));
            let scale = _mm512_set1_ps(e8m0_normal_half_scale(exp));
            acc[r] = _mm512_fmadd_ps(scale, dot, acc[r]);
        }
    }
    let sums: [f32; ROWS] = std::array::from_fn(|r| {
        if (fallback_mask & (1 << r)) == 0 {
            _mm512_reduce_add_ps(acc[r])
        } else {
            0.0
        }
    });
    // SAFETY: avx512f/avx2/fma are enabled on this caller.
    unsafe {
        finalize_mxfp4_tile(
            bank,
            first,
            row,
            fallback_mask,
            sums,
            input,
            output,
            scratch,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx2,fma")]
unsafe fn project_mxfp4_avx512(
    bank: &Bank<'_>,
    first: usize,
    max_safe_exp: u8,
    input: &[f32],
    output: &mut [f32],
) {
    let blocks = bank.depth / MXFP4_QK;
    let row_stride = blocks * MXFP4_BLOCK_BYTES;
    let lut = unsafe { _mm_loadu_si128(E2M1_DOUBLED.as_ptr().cast()) };
    let mask_lo = _mm_set1_epi8(0x0f);
    let mut scratch = [0.0f32; 256];

    let mut row = 0usize;
    while row + 8 <= output.len() {
        unsafe {
            project_mxfp4_avx512_tile::<8>(
                bank,
                first,
                row,
                blocks,
                row_stride,
                max_safe_exp,
                lut,
                mask_lo,
                input,
                output,
                &mut scratch,
            );
        }
        row += 8;
    }

    while row + 4 <= output.len() {
        unsafe {
            project_mxfp4_avx512_tile::<4>(
                bank,
                first,
                row,
                blocks,
                row_stride,
                max_safe_exp,
                lut,
                mask_lo,
                input,
                output,
                &mut scratch,
            );
        }
        row += 4;
    }

    for (offset, dst) in output[row..].iter_mut().enumerate() {
        *dst = bank.dot(first + row + offset, input, &mut scratch);
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn project_mxfp4_avx2(
    bank: &Bank<'_>,
    first: usize,
    max_safe_exp: u8,
    input: &[f32],
    output: &mut [f32],
) {
    let blocks = bank.depth / MXFP4_QK;
    let row_stride = blocks * MXFP4_BLOCK_BYTES;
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

    let mut scratch = [0.0f32; 256];
    let mut row = 0usize;
    while row + 4 <= output.len() {
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut fallback_mask = 0u32;
        let row_ptrs: [*const u8; 4] =
            std::array::from_fn(|r| unsafe { data_ptr.add((first + row + r) * row_stride) });
        for b in 0..blocks {
            let x0 = unsafe { _mm256_loadu_ps(x_ptr.add(b * MXFP4_QK)) };
            let x1 = unsafe { _mm256_loadu_ps(x_ptr.add(b * MXFP4_QK + 8)) };
            let x2 = unsafe { _mm256_loadu_ps(x_ptr.add(b * MXFP4_QK + 16)) };
            let x3 = unsafe { _mm256_loadu_ps(x_ptr.add(b * MXFP4_QK + 24)) };
            let boff = b * MXFP4_BLOCK_BYTES;
            for r in 0..4 {
                if (fallback_mask & (1 << r)) != 0 {
                    continue;
                }
                let bp = unsafe { row_ptrs[r].add(boff) };
                let exp = unsafe { *bp };
                if exp < 2 || exp > max_safe_exp {
                    fallback_mask |= 1 << r;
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
                let scale = _mm256_set1_ps(e8m0_normal_half_scale(exp));
                acc[r] = _mm256_fmadd_ps(scale, _mm256_add_ps(d0, d1), acc[r]);
            }
        }
        let sums: [f32; 4] = std::array::from_fn(|r| {
            if (fallback_mask & (1 << r)) == 0 {
                unsafe { hsum256_ps(acc[r]) }
            } else {
                0.0
            }
        });
        // SAFETY: avx2 is enabled on this caller.
        unsafe {
            finalize_mxfp4_tile(
                bank,
                first,
                row,
                fallback_mask,
                sums,
                input,
                output,
                &mut scratch,
            );
        }
        row += 4;
    }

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
    if bank.format == Some(Format::Mxfp4)
        && bank.width == 32
        && bank.block_bytes == 17
        && let Some(max_safe_exp) = mxfp4_safe_max_exp(input)
    {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: runtime detected avx512f + avx512bw + avx2 + fma and validated MXFP4 geometry.
            unsafe { project_mxfp4_avx512(bank, first, max_safe_exp, input, output) };
            return;
        }
        if std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: runtime detected avx2 + fma and validated MXFP4 geometry.
            unsafe { project_mxfp4_avx2(bank, first, max_safe_exp, input, output) };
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
