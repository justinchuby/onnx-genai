//! AVX2 integer block dots for `activation_arithmetic='q8_0'`.
//!
//! Each 32-value block sum is computed exactly in `i32` (as in the portable
//! dot), then combined with the identical f32 expression and order, so outputs
//! are bit-identical to the scalar path.
use super::{ACTIVATION_BYTES, DotFormat, error};
use onnx_runtime_ep_api::Result;
use std::arch::x86_64::*;

/// Exact `sum(w_i * a_i)` for 32 signed bytes. `sign(a, w)` moves the weight
/// sign onto the activation so `maddubs` sees `|w|` (as unsigned, which also
/// keeps -128 exact) and pair sums stay below `2 * 128 * 127`.
#[inline(always)]
unsafe fn signed_dot(w: __m256i, a: __m256i) -> __m256i {
    // SAFETY: called only from AVX2-enabled `row_dot`.
    unsafe {
        let magnitude = _mm256_sign_epi8(w, w);
        let signed = _mm256_sign_epi8(a, w);
        _mm256_madd_epi16(
            _mm256_maddubs_epi16(magnitude, signed),
            _mm256_set1_epi16(1),
        )
    }
}

#[inline(always)]
unsafe fn horizontal_sum(value: __m256i) -> i32 {
    // SAFETY: called only from AVX2-enabled `row_dot`.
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

#[inline(always)]
unsafe fn block_dot(format: DotFormat, weight: &[u8], activation: &[u8]) -> i32 {
    debug_assert!(weight.len() == format.bytes() && activation.len() == ACTIVATION_BYTES);
    // SAFETY: weight and activation are complete blocks: Q8_0 holds 32 codes
    // at byte 2, Q4_0 16 packed bytes at 2, activations 32 codes at 2.
    unsafe {
        let a = _mm256_loadu_si256(activation.as_ptr().add(2).cast());
        match format {
            DotFormat::Q8_0 => {
                let w = _mm256_loadu_si256(weight.as_ptr().add(2).cast());
                horizontal_sum(signed_dot(w, a))
            }
            DotFormat::Q4_0 => {
                // Low nibbles pair with codes 0..16, high with 16..32; q - 8
                // is applied as sum(q * a) - 8 * sum(a).
                let packed = _mm_loadu_si128(weight.as_ptr().add(2).cast());
                let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                let q = _mm256_and_si256(nibbles, _mm256_set1_epi8(0x0f));
                let ones = _mm256_set1_epi16(1);
                let products = _mm256_madd_epi16(_mm256_maddubs_epi16(q, a), ones);
                let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), ones);
                horizontal_sum(products) - 8 * horizontal_sum(sums)
            }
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
        // SAFETY: AVX2 is enabled on this function; blocks are complete.
        let dot = unsafe { block_dot(format, weight, activation) };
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
        // SAFETY: AVX2 is enabled on this function; `weight` is a complete
        // block and every activation row holds `blocks` complete blocks.
        unsafe {
            let codes = match format {
                DotFormat::Q8_0 => _mm256_loadu_si256(weight.as_ptr().add(2).cast()),
                DotFormat::Q4_0 => {
                    let packed = _mm_loadu_si128(weight.as_ptr().add(2).cast());
                    let nibbles = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                    _mm256_and_si256(nibbles, _mm256_set1_epi8(0x0f))
                }
            };
            let activation_blocks = activations.map(|activation| {
                &activation[block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            let partials: [__m256i; super::TILE_ROWS] = std::array::from_fn(|row| {
                let activation = activation_blocks[row];
                let a = _mm256_loadu_si256(activation.as_ptr().add(2).cast());
                match format {
                    DotFormat::Q8_0 => signed_dot(codes, a),
                    DotFormat::Q4_0 => {
                        let ones = _mm256_set1_epi16(1);
                        let products = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, a), ones);
                        let total =
                            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), ones);
                        _mm256_sub_epi32(products, _mm256_slli_epi32::<3>(total))
                    }
                }
            });
            // Each 128-bit half holds one partial sum per activation row.
            // Merge halves before the unchanged, independent per-row f32 combine.
            let [a0, a1, a2, a3] = partials;
            let halves = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
            let dots = _mm_add_epi32(
                _mm256_castsi256_si128(halves),
                _mm256_extracti128_si256::<1>(halves),
            );
            let scales = activation_blocks.map(|activation| {
                half::f16::from_le_bytes([activation[0], activation[1]]).to_f32()
            });
            let scales = _mm_mul_ps(_mm_set1_ps(scale), _mm_loadu_ps(scales.as_ptr()));
            sums = _mm_add_ps(sums, _mm_mul_ps(_mm_cvtepi32_ps(dots), scales));
        }
    }
    let mut output = [0.; super::TILE_ROWS];
    // SAFETY: output holds four writable f32 values; AVX2 includes SSE.
    unsafe { _mm_storeu_ps(output.as_mut_ptr(), sums) };
    Ok(output)
}
