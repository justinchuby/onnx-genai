//! Vectorized elementwise normalize-and-scale for RMS normalization kernels.

use std::mem::MaybeUninit;

pub(crate) fn scale_shape_is_exact_identity(
    input_shape: &[usize],
    normalization_axis: usize,
    scale_shape: &[usize],
) -> bool {
    scale_shape == &input_shape[normalization_axis..]
}

/// Writes `(input[index] * inverse_rms) * scale[index]` for each element.
///
/// The two multiplications remain separate and in scalar evaluation order so
/// vectorized results are bit-identical to the portable fallback.
#[inline]
pub(crate) fn normalize_and_scale(
    input: &[f32],
    output: &mut [f32],
    inverse_rms: f32,
    scale: &[f32],
) {
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len(), scale.len());
    // SAFETY: `output` has `input.len()` writable, aligned `f32` elements
    // disjoint from `input` and `scale`.
    unsafe {
        normalize_and_scale_ptr(input, output.as_mut_ptr(), inverse_rms, scale);
    }
}

/// Uninitialized-output counterpart of [`normalize_and_scale`]: initializes
/// every slot of `output` through raw pointers without requiring `&mut [f32]`
/// over uninitialized `HostAllocator` memory.
#[inline]
pub(crate) fn normalize_and_scale_uninit(
    input: &[f32],
    output: &mut [MaybeUninit<f32>],
    inverse_rms: f32,
    scale: &[f32],
) {
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len(), scale.len());
    // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`, and
    // `output` provides `input.len()` writable, aligned slots disjoint from
    // `input` and `scale`.
    unsafe {
        normalize_and_scale_ptr(input, output.as_mut_ptr().cast::<f32>(), inverse_rms, scale);
    }
}

/// # Safety
/// `output` must point to `input.len()` aligned, writable `f32` slots disjoint
/// from `input` and `scale`, and `input.len() == scale.len()`.
#[inline]
unsafe fn normalize_and_scale_ptr(
    input: &[f32],
    output: *mut f32,
    inverse_rms: f32,
    scale: &[f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime AVX-512F detection above.
            unsafe {
                normalize_and_scale_avx512(input, output, inverse_rms, scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection above.
            unsafe {
                normalize_and_scale_avx2(input, output, inverse_rms, scale);
            }
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is mandatory on AArch64 and pointer bounds match `input.len()`.
        unsafe {
            normalize_and_scale_neon(input, output, inverse_rms, scale);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    // SAFETY: caller guarantees `output` has `input.len()` writable slots.
    unsafe {
        normalize_and_scale_scalar_ptr(input, output, inverse_rms, scale);
    }
}

/// In-place counterpart of [`normalize_and_scale`]: replaces each `data[i]`
/// with `(data[i] * inverse_rms) * scale[i]`, bit-identical to the out-of-place
/// path across all ISAs.
#[inline]
pub(crate) fn normalize_and_scale_in_place(data: &mut [f32], inverse_rms: f32, scale: &[f32]) {
    assert_eq!(data.len(), scale.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime AVX-512F detection above.
            unsafe {
                normalize_and_scale_in_place_avx512(data, inverse_rms, scale);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime AVX2 detection above.
            unsafe {
                normalize_and_scale_in_place_avx2(data, inverse_rms, scale);
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64 and slice lengths match.
        unsafe {
            normalize_and_scale_in_place_neon(data, inverse_rms, scale);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    normalize_and_scale_in_place_scalar(data, inverse_rms, scale);
}

#[cfg(test)]
fn normalize_and_scale_scalar(input: &[f32], output: &mut [f32], inverse_rms: f32, scale: &[f32]) {
    assert_eq!(input.len(), output.len());
    assert_eq!(input.len(), scale.len());
    // SAFETY: `output` has `input.len()` writable slots disjoint from `input`/`scale`.
    unsafe {
        normalize_and_scale_scalar_ptr(input, output.as_mut_ptr(), inverse_rms, scale);
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", not(miri)))))]
unsafe fn normalize_and_scale_scalar_ptr(
    input: &[f32],
    output: *mut f32,
    inverse_rms: f32,
    scale: &[f32],
) {
    for index in 0..input.len() {
        // SAFETY: caller guarantees `output` has `input.len()` writable slots.
        unsafe {
            output
                .add(index)
                .write(input[index] * inverse_rms * scale[index]);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn normalize_and_scale_in_place_scalar(data: &mut [f32], inverse_rms: f32, scale: &[f32]) {
    for index in 0..data.len() {
        data[index] = data[index] * inverse_rms * scale[index];
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn normalize_and_scale_neon(input: &[f32], dst: *mut f32, inverse_rms: f32, scale: &[f32]) {
    use std::arch::aarch64::*;

    // SAFETY: NEON is baseline on AArch64 and all loads/stores are bounded by `len`.
    unsafe {
        let len = input.len();
        let inv = vdupq_n_f32(inverse_rms);
        let src = input.as_ptr();
        let scl = scale.as_ptr();
        let mut index = 0usize;
        while index + 16 <= len {
            let v0 = vmulq_f32(
                vmulq_f32(vld1q_f32(src.add(index)), inv),
                vld1q_f32(scl.add(index)),
            );
            let v1 = vmulq_f32(
                vmulq_f32(vld1q_f32(src.add(index + 4)), inv),
                vld1q_f32(scl.add(index + 4)),
            );
            let v2 = vmulq_f32(
                vmulq_f32(vld1q_f32(src.add(index + 8)), inv),
                vld1q_f32(scl.add(index + 8)),
            );
            let v3 = vmulq_f32(
                vmulq_f32(vld1q_f32(src.add(index + 12)), inv),
                vld1q_f32(scl.add(index + 12)),
            );
            vst1q_f32(dst.add(index), v0);
            vst1q_f32(dst.add(index + 4), v1);
            vst1q_f32(dst.add(index + 8), v2);
            vst1q_f32(dst.add(index + 12), v3);
            index += 16;
        }
        while index + 4 <= len {
            let v = vmulq_f32(
                vmulq_f32(vld1q_f32(src.add(index)), inv),
                vld1q_f32(scl.add(index)),
            );
            vst1q_f32(dst.add(index), v);
            index += 4;
        }
        // Use the same NEON multiply operand order for the 0..3 tail lanes so
        // NaN payload propagation stays identical across SIMD and tail lanes.
        while index < len {
            let v = vmulq_f32(
                vmulq_f32(vdupq_n_f32(*src.add(index)), inv),
                vdupq_n_f32(*scl.add(index)),
            );
            dst.add(index).write(vgetq_lane_f32(v, 0));
            index += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn normalize_and_scale_in_place_neon(data: &mut [f32], inverse_rms: f32, scale: &[f32]) {
    use std::arch::aarch64::*;

    // SAFETY: NEON is baseline on AArch64 and all loads/stores are bounded by `len`.
    unsafe {
        let len = data.len();
        let inv = vdupq_n_f32(inverse_rms);
        let ptr = data.as_mut_ptr();
        let scl = scale.as_ptr();
        let mut index = 0usize;
        while index + 16 <= len {
            let v0 = vmulq_f32(
                vmulq_f32(vld1q_f32(ptr.add(index)), inv),
                vld1q_f32(scl.add(index)),
            );
            let v1 = vmulq_f32(
                vmulq_f32(vld1q_f32(ptr.add(index + 4)), inv),
                vld1q_f32(scl.add(index + 4)),
            );
            let v2 = vmulq_f32(
                vmulq_f32(vld1q_f32(ptr.add(index + 8)), inv),
                vld1q_f32(scl.add(index + 8)),
            );
            let v3 = vmulq_f32(
                vmulq_f32(vld1q_f32(ptr.add(index + 12)), inv),
                vld1q_f32(scl.add(index + 12)),
            );
            vst1q_f32(ptr.add(index), v0);
            vst1q_f32(ptr.add(index + 4), v1);
            vst1q_f32(ptr.add(index + 8), v2);
            vst1q_f32(ptr.add(index + 12), v3);
            index += 16;
        }
        while index + 4 <= len {
            let v = vmulq_f32(
                vmulq_f32(vld1q_f32(ptr.add(index)), inv),
                vld1q_f32(scl.add(index)),
            );
            vst1q_f32(ptr.add(index), v);
            index += 4;
        }
        while index < len {
            let v = vmulq_f32(
                vmulq_f32(vdupq_n_f32(*ptr.add(index)), inv),
                vdupq_n_f32(*scl.add(index)),
            );
            *ptr.add(index) = vgetq_lane_f32(v, 0);
            index += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn normalize_and_scale_avx512(
    input: &[f32],
    output: *mut f32,
    inverse_rms: f32,
    scale: &[f32],
) {
    use std::arch::x86_64::*;

    // SAFETY: the caller guarantees AVX-512F support and equal slice lengths.
    // Full-width loads and stores are bounded by `input.len()`.
    unsafe {
        let inverse_rms_vector = _mm512_set1_ps(inverse_rms);
        let mut index = 0;
        while index + 16 <= input.len() {
            let normalized = _mm512_mul_ps(
                _mm512_loadu_ps(input.as_ptr().add(index)),
                inverse_rms_vector,
            );
            let scaled = _mm512_mul_ps(normalized, _mm512_loadu_ps(scale.as_ptr().add(index)));
            _mm512_storeu_ps(output.add(index), scaled);
            index += 16;
        }
        normalize_and_scale_scalar_ptr(
            &input[index..],
            output.add(index),
            inverse_rms,
            &scale[index..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_and_scale_avx2(
    input: &[f32],
    output: *mut f32,
    inverse_rms: f32,
    scale: &[f32],
) {
    use std::arch::x86_64::*;

    // SAFETY: the caller guarantees AVX2 support and equal slice lengths.
    // Full-width loads and stores are bounded by `input.len()`.
    unsafe {
        let inverse_rms_vector = _mm256_set1_ps(inverse_rms);
        let mut index = 0;
        while index + 8 <= input.len() {
            let normalized = _mm256_mul_ps(
                _mm256_loadu_ps(input.as_ptr().add(index)),
                inverse_rms_vector,
            );
            let scaled = _mm256_mul_ps(normalized, _mm256_loadu_ps(scale.as_ptr().add(index)));
            _mm256_storeu_ps(output.add(index), scaled);
            index += 8;
        }
        normalize_and_scale_scalar_ptr(
            &input[index..],
            output.add(index),
            inverse_rms,
            &scale[index..],
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn normalize_and_scale_in_place_avx512(data: &mut [f32], inverse_rms: f32, scale: &[f32]) {
    use std::arch::x86_64::*;

    // SAFETY: the caller guarantees AVX-512F support and equal slice lengths.
    unsafe {
        let inverse_rms_vector = _mm512_set1_ps(inverse_rms);
        let mut index = 0;
        while index + 16 <= data.len() {
            let ptr = data.as_mut_ptr().add(index);
            let normalized = _mm512_mul_ps(_mm512_loadu_ps(ptr), inverse_rms_vector);
            let scaled = _mm512_mul_ps(normalized, _mm512_loadu_ps(scale.as_ptr().add(index)));
            _mm512_storeu_ps(ptr, scaled);
            index += 16;
        }
        normalize_and_scale_in_place_scalar(&mut data[index..], inverse_rms, &scale[index..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_and_scale_in_place_avx2(data: &mut [f32], inverse_rms: f32, scale: &[f32]) {
    use std::arch::x86_64::*;

    // SAFETY: the caller guarantees AVX2 support and equal slice lengths.
    unsafe {
        let inverse_rms_vector = _mm256_set1_ps(inverse_rms);
        let mut index = 0;
        while index + 8 <= data.len() {
            let ptr = data.as_mut_ptr().add(index);
            let normalized = _mm256_mul_ps(_mm256_loadu_ps(ptr), inverse_rms_vector);
            let scaled = _mm256_mul_ps(normalized, _mm256_loadu_ps(scale.as_ptr().add(index)));
            _mm256_storeu_ps(ptr, scaled);
            index += 8;
        }
        normalize_and_scale_in_place_scalar(&mut data[index..], inverse_rms, &scale[index..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_values(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as i32 - (1 << 23)) as f32 * (1.0 / (1 << 20) as f32)
            })
            .collect()
    }

    fn assert_bit_identical(
        input: &[f32],
        scale: &[f32],
        inverse_rms: f32,
        vectorized: impl FnOnce(&mut [f32]),
    ) {
        let mut expected = vec![0.0; input.len()];
        let mut actual = vec![0.0; input.len()];
        normalize_and_scale_scalar(input, &mut expected, inverse_rms, scale);
        vectorized(&mut actual);
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn dispatched_normalize_and_scale_is_bit_identical_to_scalar() {
        let sizes = [1, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 1024, 1536];
        let epsilons = [0.0f32, 1e-6, 1e-5, 1e-2];
        for &len in &sizes {
            let input = make_values(len, len as u64 + 11);
            let scale = make_values(len, len as u64 + 29);
            let mean_square = input.iter().map(|value| value * value).sum::<f32>() / len as f32;
            for &epsilon in &epsilons {
                let inverse_rms = 1.0 / (mean_square + epsilon).sqrt();
                assert_bit_identical(&input, &scale, inverse_rms, |actual| {
                    normalize_and_scale(&input, actual, inverse_rms, &scale);
                });
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx512_normalize_and_scale_is_bit_identical_to_scalar() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let input = make_values(1027, 41);
        let scale = make_values(1027, 43);
        let inverse_rms = 0.731_234_55;
        assert_bit_identical(&input, &scale, inverse_rms, |actual| {
            // SAFETY: guarded by runtime AVX-512F detection above; `actual` has `input.len()` slots.
            unsafe {
                normalize_and_scale_avx512(&input, actual.as_mut_ptr(), inverse_rms, &scale);
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_normalize_and_scale_is_bit_identical_to_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let input = make_values(1027, 47);
        let scale = make_values(1027, 53);
        let inverse_rms = 0.731_234_55;
        assert_bit_identical(&input, &scale, inverse_rms, |actual| {
            // SAFETY: guarded by runtime AVX2 detection above; `actual` has `input.len()` slots.
            unsafe {
                normalize_and_scale_avx2(&input, actual.as_mut_ptr(), inverse_rms, &scale);
            }
        });
    }

    #[test]
    fn dispatched_normalize_and_scale_in_place_is_bit_identical_to_scalar() {
        let sizes = [
            0, 1, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 1024, 1536,
        ];
        for &len in &sizes {
            let input = make_values(len, len as u64 + 61);
            let scale = make_values(len, len as u64 + 79);
            let inverse_rms = 0.731_234_55;
            assert_bit_identical(&input, &scale, inverse_rms, |actual| {
                actual.copy_from_slice(&input);
                normalize_and_scale_in_place(actual, inverse_rms, &scale);
            });
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    fn neon_normalize_and_scale_is_bit_identical_to_scalar() {
        for len in [1, 3, 4, 15, 16, 19, 1027] {
            let input = make_values(len, len as u64 + 97);
            let scale = make_values(len, len as u64 + 101);
            let inverse_rms = 0.731_234_55;
            assert_bit_identical(&input, &scale, inverse_rms, |actual| {
                // SAFETY: NEON is baseline on AArch64; `actual` has `input.len()` slots.
                unsafe {
                    normalize_and_scale_neon(&input, actual.as_mut_ptr(), inverse_rms, &scale);
                }
            });
            assert_bit_identical(&input, &scale, inverse_rms, |actual| {
                actual.copy_from_slice(&input);
                // SAFETY: NEON is baseline on AArch64.
                unsafe { normalize_and_scale_in_place_neon(actual, inverse_rms, &scale) };
            });
        }
        // SIMD and tail lanes must agree bit-for-bit even on distinct NaN payloads.
        let nan_in = [f32::from_bits(0x7fc0_0001); 5];
        let nan_inv = f32::from_bits(0x7fc0_0002);
        let unit = [1.0f32; 5];
        let mut out = [0.0f32; 5];
        normalize_and_scale(&nan_in, &mut out, nan_inv, &unit);
        let first_bits = out[0].to_bits();
        for lane in &out {
            assert_eq!(lane.to_bits(), first_bits);
        }
        let mut inplace = nan_in;
        normalize_and_scale_in_place(&mut inplace, nan_inv, &unit);
        for lane in &inplace {
            assert_eq!(lane.to_bits(), first_bits);
        }
    }
}
