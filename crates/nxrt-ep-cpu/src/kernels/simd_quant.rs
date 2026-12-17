//! Vectorized per-block activation quantizers for the MatMulNBits decode path.
//!
//! Before each int4/int8 `MatMulNBits` GEMV on the M=1 decode step, the f32
//! activation row is quantized per K-block: symmetric int8 (feeding the VNNI
//! `u8 x i8` / `i8 x i8` dot products) or per-group int16 (feeding
//! `block_dot_u8_i16`). Those quantizers were ordinary scalar Rust loops that
//! LLVM only partially auto-vectorized (128-bit SSE for the max reduction, no
//! `ymm`/`zmm`), so they were the scalar straggler feeding the already-AVX-512
//! dot products. This module provides AVX-512 implementations, runtime-gated on
//! feature detection, with the exact scalar loops preserved as the portable
//! fallback (used on non-AVX-512 x86 and on aarch64).
//!
//! Numerics — **bit-identical** to the scalar path (this is stricter than the
//! f64-parity bar used for float reductions, and is achievable because the
//! output is integer codes):
//!   * The per-block `max_abs` scale is a `max` reduction. For **finite**
//!     activation values `max` is associative and commutative (each partial max
//!     is exactly one of the inputs), so the lane-parallel reduction returns the
//!     identical f32 bit pattern as the serial scalar fold — hence an identical
//!     `scale` and `inverse_scale`.
//!   * Rust's `f32::round` is round-half-away-from-zero. The AVX-512 path
//!     reproduces it exactly with `trunc(x) + copysign(1.0, x)` when
//!     `|x - trunc(x)| >= 0.5` (verified bit-identical to `f32::round` across
//!     the full f32 range that quantization can reach).
//!   * The clamp bounds, the int cast (truncation of an already-integer f32),
//!     and the unsigned `+128` offset all match the scalar code exactly.
//!
//! Non-finite inputs (NaN, +/-inf) are the one place SIMD and scalar `max`
//! disagree, and the disagreement is twofold, so both the scale and the codes
//! would diverge:
//!   * The scalar reduction folds with `f32::max`, which **ignores** NaN
//!     (returns the other operand), so an all-NaN block yields `0.0` and a
//!     mixed block yields the finite maximum. Intel `_mm512_max_ps` instead
//!     returns its second operand on an unordered compare, so a NaN lane can
//!     survive `_mm512_reduce_max_ps` and poison the scale.
//!   * Even with a matching scale, a NaN or infinite element scales to NaN
//!     (`inf * 0.0 == NaN`); the scalar `as i8` cast saturates NaN to `0`,
//!     whereas the SIMD `min`/`max` clamp turns it into a saturated `-127`.
//!
//! Because both the scale and the per-lane codes diverge, the AVX-512
//! quantizers detect any non-finite lane during the max reduction and fall back
//! to the exact scalar routine for that block. NaN/inf activations never occur
//! in healthy decode, so the vectorized fast path still covers 100% of real
//! traffic; the fallback exists purely to preserve exact bit-identity. The
//! fast path costs one extra ordered compare per 16 lanes.
//!
//! The unit tests assert bit-identical output between the SIMD and scalar paths
//! across random and edge-case inputs (zeros, saturating values, mixed signs,
//! block-boundary lengths, NaN in any lane, leading NaN, all-NaN, +/-inf, and
//! signed zeros), and only exercise the SIMD path when the host actually
//! supports the required features.

/// Symmetric int8 activation quantization of one K-block.
///
/// Writes `out[i] = round(src[i] * 127 / max_abs)` clamped to `[-127, 127]`,
/// returning `scale = max_abs / 127`. An all-zero block yields scale `0` and
/// all-zero codes. Dispatches to AVX-512 / AVX2 on x86_64 or NEON on aarch64.
#[inline]
pub(crate) fn quantize_block_i8(src: &[f32], out: &mut [i8]) -> f32 {
    assert_eq!(
        src.len(),
        out.len(),
        "quantize_block_i8: src/out lengths must match"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if have_avx512_quant() {
            // SAFETY: guarded by runtime avx512f+bw+vl detection; slice lengths
            // are asserted equal so every store stays in bounds.
            return unsafe { quantize_block_i8_avx512(src, out) };
        }
        if have_avx2_quant() {
            // SAFETY: guarded by runtime avx2 detection; slice lengths are
            // asserted equal so every store stays in bounds.
            return unsafe { quantize_block_i8_avx2(src, out) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: base ARMv8 NEON is always available on aarch64; slice lengths
        // are asserted equal so every store stays in bounds.
        unsafe { quantize_block_i8_neon(src, out) }
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    quantize_block_i8_scalar(src, out)
}

/// Symmetric int8 activation quantization stored offset by 128 (unsigned) so a
/// VNNI `u8 x i8` dot can consume it.
///
/// Writes `out[i] = round(src[i] * 127 / max_abs) + 128` (the int8 code offset
/// into `[1, 255]`), returning `scale = max_abs / 127`. An all-zero block yields
/// scale `0` and all-128 codes. Dispatches to AVX-512 / AVX2 on x86_64 or NEON
/// on aarch64.
#[inline]
pub(crate) fn quantize_block_u8_offset(src: &[f32], out: &mut [u8]) -> f32 {
    assert_eq!(
        src.len(),
        out.len(),
        "quantize_block_u8_offset: src/out lengths must match"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if have_avx512_quant() {
            // SAFETY: guarded by runtime avx512f+bw+vl detection; slice lengths
            // are asserted equal so every store stays in bounds.
            return unsafe { quantize_block_u8_offset_avx512(src, out) };
        }
        if have_avx2_quant() {
            // SAFETY: guarded by runtime avx2 detection; slice lengths are
            // asserted equal so every store stays in bounds.
            return unsafe { quantize_block_u8_offset_avx2(src, out) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: base ARMv8 NEON is always available on aarch64; slice lengths
        // are asserted equal so every store stays in bounds.
        unsafe { quantize_block_u8_offset_neon(src, out) }
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    quantize_block_u8_offset_scalar(src, out)
}

/// Symmetric int16 activation quantization of one group.
///
/// Writes `out[i] = round(src[i] * 32767 / max_abs)` clamped to
/// `[-32767, 32767]`, returning `scale = max_abs / 32767`. An all-zero group
/// yields scale `0` and all-zero codes. Dispatches to AVX-512 / AVX2 on x86_64
/// or NEON on aarch64.
#[inline]
pub(crate) fn quantize_block_i16(src: &[f32], out: &mut [i16]) -> f32 {
    assert_eq!(
        src.len(),
        out.len(),
        "quantize_block_i16: src/out lengths must match"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if have_avx512_quant() {
            // SAFETY: guarded by runtime avx512f+bw+vl detection; slice lengths
            // are asserted equal so every store stays in bounds.
            return unsafe { quantize_block_i16_avx512(src, out) };
        }
        if have_avx2_quant() {
            // SAFETY: guarded by runtime avx2 detection; slice lengths are
            // asserted equal so every store stays in bounds.
            return unsafe { quantize_block_i16_avx2(src, out) };
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: base ARMv8 NEON is always available on aarch64; slice lengths
        // are asserted equal so every store stays in bounds.
        unsafe { quantize_block_i16_neon(src, out) }
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    quantize_block_i16_scalar(src, out)
}

/// Runtime detection of the AVX-512 subset the quantizers use, cached.
///
/// Requires AVX512F (the f32 vector math and float→int conversions), AVX512BW +
/// AVX512VL (the narrowing byte/word conversions and 128/256-bit stores).
#[cfg(target_arch = "x86_64")]
fn have_avx512_quant() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    })
}

/// Runtime detection of AVX2 for non-AVX-512 x86_64 CPUs, cached.
#[cfg(target_arch = "x86_64")]
fn have_avx2_quant() -> bool {
    use std::sync::OnceLock;
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

/// Serial `max(|src|)` fold, initialized at 0.0 (matches the scalar quantizers).
fn max_abs_scalar(src: &[f32]) -> f32 {
    src.iter().map(|value| value.abs()).fold(0.0f32, f32::max)
}

fn quantize_block_i8_scalar(src: &[f32], out: &mut [i8]) -> f32 {
    let max_abs = max_abs_scalar(src);
    if max_abs == 0.0 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inverse_scale = 127.0 / max_abs;
    for (code, &value) in out.iter_mut().zip(src) {
        *code = (value * inverse_scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

fn quantize_block_u8_offset_scalar(src: &[f32], out: &mut [u8]) -> f32 {
    let max_abs = max_abs_scalar(src);
    if max_abs == 0.0 {
        out.fill(128);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inverse_scale = 127.0 / max_abs;
    for (code, &value) in out.iter_mut().zip(src) {
        let signed = (value * inverse_scale).round().clamp(-127.0, 127.0) as i8;
        *code = (signed as i16 + 128) as u8;
    }
    scale
}

fn quantize_block_i16_scalar(src: &[f32], out: &mut [i16]) -> f32 {
    let max_abs = max_abs_scalar(src);
    if max_abs == 0.0 {
        out.fill(0);
        return 0.0;
    }
    let scale = max_abs / 32767.0;
    let inverse_scale = 32767.0 / max_abs;
    for (code, &value) in out.iter_mut().zip(src) {
        *code = (value * inverse_scale).round().clamp(-32767.0, 32767.0) as i16;
    }
    scale
}

/// Outcome of a SIMD max-abs reduction.
///
/// `all_finite` is false when any lane held a NaN or an infinity, signalling the
/// caller to fall back to the scalar routine so the block stays bit-identical.
#[cfg(any(target_arch = "x86_64", all(target_arch = "aarch64", not(miri))))]
struct MaxAbsReduction {
    max_abs: f32,
    all_finite: bool,
}

/// AVX-512 `max(|src|)` reduction, initialized at 0.0, plus a finiteness check.
///
/// For finite input this is bit-identical to [`max_abs_scalar`]: `max` returns
/// exactly one of its inputs, so the lane-parallel reduction and the serial fold
/// agree bit-for-bit. When any lane is non-finite `all_finite` is false and the
/// caller must use the scalar path, because SIMD and scalar `max`/cast semantics
/// diverge on NaN and infinities (see the module docs).
///
/// # Safety
/// The host must support `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn max_abs_avx512(src: &[f32]) -> MaxAbsReduction {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees `avx512f`. Full 16-wide loads are bounded by
    // `i + 16 <= n`; the remainder folds in with a scalar `max`.
    unsafe {
        let n = src.len();
        let ptr = src.as_ptr();
        let sign = _mm512_set1_ps(-0.0);
        let infinity = _mm512_set1_ps(f32::INFINITY);
        let mut acc = _mm512_setzero_ps();
        let mut all_finite = true;
        let mut i = 0;
        while i + 16 <= n {
            let value = _mm512_loadu_ps(ptr.add(i));
            let magnitude = _mm512_andnot_ps(sign, value);
            // Ordered `< +inf`: true only for finite magnitudes (both NaN and
            // +inf compare false), so a full mask means every lane is finite.
            let finite = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(magnitude, infinity);
            all_finite &= finite == 0xFFFF;
            acc = _mm512_max_ps(acc, magnitude);
            i += 16;
        }
        let mut max_abs = _mm512_reduce_max_ps(acc);
        while i < n {
            let magnitude = (*ptr.add(i)).abs();
            all_finite &= magnitude.is_finite();
            max_abs = max_abs.max(magnitude);
            i += 1;
        }
        MaxAbsReduction {
            max_abs,
            all_finite,
        }
    }
}

/// Round `values` half-away-from-zero to integers, reproducing `f32::round`.
///
/// `trunc(x) + copysign(1.0, x)` when `|x - trunc(x)| >= 0.5`, else `trunc(x)`.
///
/// # Safety
/// The host must support `avx512f`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn round_half_away_avx512(values: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees `avx512f`.
    unsafe {
        let sign = _mm512_set1_ps(-0.0);
        let one = _mm512_set1_ps(1.0);
        let half = _mm512_set1_ps(0.5);
        // Round toward zero (truncate), suppressing precision exceptions.
        let truncated = _mm512_roundscale_ps::<0x0B>(values);
        let fraction = _mm512_sub_ps(values, truncated);
        let abs_fraction = _mm512_andnot_ps(sign, fraction);
        let at_or_past_half = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(abs_fraction, half);
        // copysign(1.0, values): borrow the sign bit of the original value.
        let signed_one = _mm512_or_ps(_mm512_and_ps(values, sign), one);
        let bump = _mm512_maskz_mov_ps(at_or_past_half, signed_one);
        _mm512_add_ps(truncated, bump)
    }
}

/// AVX-512 symmetric int8 quantization of one K-block. See [`quantize_block_i8`].
///
/// # Safety
/// The host must support `avx512f`, `avx512bw`, `avx512vl`; `src.len() ==
/// out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_block_i8_avx512(src: &[f32], out: &mut [i8]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees the required features and equal lengths.
    // Full 16-wide stores are bounded by `i + 16 <= n`; the remainder uses the
    // scalar per-element formula.
    unsafe {
        let n = src.len();
        let reduction = max_abs_avx512(src);
        if !reduction.all_finite {
            // NaN/inf lanes diverge from scalar `max`/cast semantics; defer to
            // the scalar routine to keep the block bit-identical.
            return quantize_block_i8_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(0);
            return 0.0;
        }
        let scale = max_abs / 127.0;
        let inverse_scale = 127.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_i8_scalar(src, out);
        }
        let inverse = _mm512_set1_ps(inverse_scale);
        let lower = _mm512_set1_ps(-127.0);
        let upper = _mm512_set1_ps(127.0);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let value = _mm512_loadu_ps(src_ptr.add(i));
            let scaled = _mm512_mul_ps(value, inverse);
            let rounded = round_half_away_avx512(scaled);
            let clamped = _mm512_min_ps(_mm512_max_ps(rounded, lower), upper);
            let as_i32 = _mm512_cvttps_epi32(clamped);
            let as_i8 = _mm512_cvtepi32_epi8(as_i32);
            _mm_storeu_si128(out_ptr.add(i).cast(), as_i8);
            i += 16;
        }
        while i < n {
            *out_ptr.add(i) = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-127.0, 127.0) as i8;
            i += 1;
        }
        scale
    }
}

/// AVX-512 int8-offset-by-128 quantization. See [`quantize_block_u8_offset`].
///
/// # Safety
/// The host must support `avx512f`, `avx512bw`, `avx512vl`; `src.len() ==
/// out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_block_u8_offset_avx512(src: &[f32], out: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees the required features and equal lengths.
    unsafe {
        let n = src.len();
        let reduction = max_abs_avx512(src);
        if !reduction.all_finite {
            // NaN/inf lanes diverge from scalar `max`/cast semantics; defer to
            // the scalar routine to keep the block bit-identical.
            return quantize_block_u8_offset_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(128);
            return 0.0;
        }
        let scale = max_abs / 127.0;
        let inverse_scale = 127.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_u8_offset_scalar(src, out);
        }
        let inverse = _mm512_set1_ps(inverse_scale);
        let lower = _mm512_set1_ps(-127.0);
        let upper = _mm512_set1_ps(127.0);
        let offset = _mm512_set1_epi32(128);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let value = _mm512_loadu_ps(src_ptr.add(i));
            let scaled = _mm512_mul_ps(value, inverse);
            let rounded = round_half_away_avx512(scaled);
            let clamped = _mm512_min_ps(_mm512_max_ps(rounded, lower), upper);
            let as_i32 = _mm512_cvttps_epi32(clamped);
            let offset_i32 = _mm512_add_epi32(as_i32, offset);
            let as_u8 = _mm512_cvtepi32_epi8(offset_i32);
            _mm_storeu_si128(out_ptr.add(i).cast(), as_u8);
            i += 16;
        }
        while i < n {
            let signed = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-127.0, 127.0) as i8;
            *out_ptr.add(i) = (signed as i16 + 128) as u8;
            i += 1;
        }
        scale
    }
}

/// AVX-512 symmetric int16 quantization of one group. See [`quantize_block_i16`].
///
/// # Safety
/// The host must support `avx512f`, `avx512bw`, `avx512vl`; `src.len() ==
/// out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_block_i16_avx512(src: &[f32], out: &mut [i16]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees the required features and equal lengths.
    unsafe {
        let n = src.len();
        let reduction = max_abs_avx512(src);
        if !reduction.all_finite {
            // NaN/inf lanes diverge from scalar `max`/cast semantics; defer to
            // the scalar routine to keep the block bit-identical.
            return quantize_block_i16_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(0);
            return 0.0;
        }
        let scale = max_abs / 32767.0;
        let inverse_scale = 32767.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_i16_scalar(src, out);
        }
        let inverse = _mm512_set1_ps(inverse_scale);
        let lower = _mm512_set1_ps(-32767.0);
        let upper = _mm512_set1_ps(32767.0);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let value = _mm512_loadu_ps(src_ptr.add(i));
            let scaled = _mm512_mul_ps(value, inverse);
            let rounded = round_half_away_avx512(scaled);
            let clamped = _mm512_min_ps(_mm512_max_ps(rounded, lower), upper);
            let as_i32 = _mm512_cvttps_epi32(clamped);
            let as_i16 = _mm512_cvtepi32_epi16(as_i32);
            _mm256_storeu_si256(out_ptr.add(i).cast(), as_i16);
            i += 16;
        }
        while i < n {
            *out_ptr.add(i) = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            i += 1;
        }
        scale
    }
}

/// AVX2 `max(|src|)` reduction, initialized at 0.0, plus a finiteness check.
///
/// # Safety
/// The host must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_abs_avx2(src: &[f32]) -> MaxAbsReduction {
    use std::arch::x86_64::*;
    // SAFETY: the caller guarantees `avx2`. Full 8-wide loads are bounded by
    // `i + 8 <= n`; the remainder folds in with a scalar `max`.
    unsafe {
        let n = src.len();
        let ptr = src.as_ptr();
        let sign = _mm256_set1_ps(-0.0);
        let infinity = _mm256_set1_ps(f32::INFINITY);
        let mut acc = _mm256_setzero_ps();
        let mut finite_acc = _mm256_castsi256_ps(_mm256_set1_epi32(-1));
        let mut i = 0;
        while i + 8 <= n {
            let value = _mm256_loadu_ps(ptr.add(i));
            let magnitude = _mm256_andnot_ps(sign, value);
            let finite = _mm256_cmp_ps::<_CMP_LT_OQ>(magnitude, infinity);
            finite_acc = _mm256_and_ps(finite_acc, finite);
            acc = _mm256_max_ps(acc, magnitude);
            i += 8;
        }
        let mut all_finite = _mm256_movemask_ps(finite_acc) == 0xFF;
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps::<1>(acc);
        let m4 = _mm_max_ps(lo, hi);
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<0x55>(m2, m2));
        let mut max_abs = _mm_cvtss_f32(m1);
        while i < n {
            let magnitude = (*ptr.add(i)).abs();
            all_finite &= magnitude.is_finite();
            max_abs = max_abs.max(magnitude);
            i += 1;
        }
        MaxAbsReduction {
            max_abs,
            all_finite,
        }
    }
}

/// Round 8 `f32` lanes half-away-from-zero, reproducing `f32::round`.
///
/// # Safety
/// The host must support `avx2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn round_half_away_avx2(values: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let sign = _mm256_set1_ps(-0.0);
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let truncated = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(values);
    let fraction = _mm256_sub_ps(values, truncated);
    let abs_fraction = _mm256_andnot_ps(sign, fraction);
    let at_or_past_half = _mm256_cmp_ps::<_CMP_GE_OQ>(abs_fraction, half);
    let signed_one = _mm256_or_ps(_mm256_and_ps(values, sign), one);
    let bump = _mm256_and_ps(at_or_past_half, signed_one);
    _mm256_add_ps(truncated, bump)
}

/// Pack 8 `i32` lanes in `[-32767, 32767]` into one 128-bit vector of 8 `i16`s.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pack_i32x8_to_i16x8_avx2(v: std::arch::x86_64::__m256i) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    _mm_packs_epi32(lo, hi)
}

/// AVX2 symmetric int8 quantization of one K-block.
///
/// # Safety
/// The host must support `avx2`; `src.len() == out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_block_i8_avx2(src: &[f32], out: &mut [i8]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `avx2` and equal slice lengths.
    unsafe {
        let n = src.len();
        let reduction = max_abs_avx2(src);
        if !reduction.all_finite {
            return quantize_block_i8_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(0);
            return 0.0;
        }
        let scale = max_abs / 127.0;
        let inverse_scale = 127.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_i8_scalar(src, out);
        }
        let inverse = _mm256_set1_ps(inverse_scale);
        let lower = _mm256_set1_ps(-127.0);
        let upper = _mm256_set1_ps(127.0);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(i)), inverse);
            let r0 = _mm256_min_ps(_mm256_max_ps(round_half_away_avx2(v0), lower), upper);
            let q0 = pack_i32x8_to_i16x8_avx2(_mm256_cvttps_epi32(r0));

            let v1 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(i + 8)), inverse);
            let r1 = _mm256_min_ps(_mm256_max_ps(round_half_away_avx2(v1), lower), upper);
            let q1 = pack_i32x8_to_i16x8_avx2(_mm256_cvttps_epi32(r1));

            let packed = _mm_packs_epi16(q0, q1);
            _mm_storeu_si128(out_ptr.add(i).cast(), packed);
            i += 16;
        }
        if i + 8 <= n {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(i)), inverse);
            let r0 = _mm256_min_ps(_mm256_max_ps(round_half_away_avx2(v0), lower), upper);
            let q0 = pack_i32x8_to_i16x8_avx2(_mm256_cvttps_epi32(r0));
            let packed = _mm_packs_epi16(q0, q0);
            _mm_storel_epi64(out_ptr.add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            *out_ptr.add(i) = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-127.0, 127.0) as i8;
            i += 1;
        }
        scale
    }
}

/// AVX2 int8-offset-by-128 quantization.
///
/// # Safety
/// The host must support `avx2`; `src.len() == out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_block_u8_offset_avx2(src: &[f32], out: &mut [u8]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `avx2` and equal slice lengths.
    unsafe {
        let n = src.len();
        let reduction = max_abs_avx2(src);
        if !reduction.all_finite {
            return quantize_block_u8_offset_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(128);
            return 0.0;
        }
        let scale = max_abs / 127.0;
        let inverse_scale = 127.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_u8_offset_scalar(src, out);
        }
        let inverse = _mm256_set1_ps(inverse_scale);
        let lower = _mm256_set1_ps(-127.0);
        let upper = _mm256_set1_ps(127.0);
        let offset = _mm256_set1_epi32(128);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 16 <= n {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(i)), inverse);
            let r0 = _mm256_min_ps(_mm256_max_ps(round_half_away_avx2(v0), lower), upper);
            let q0 = pack_i32x8_to_i16x8_avx2(_mm256_add_epi32(_mm256_cvttps_epi32(r0), offset));

            let v1 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(i + 8)), inverse);
            let r1 = _mm256_min_ps(_mm256_max_ps(round_half_away_avx2(v1), lower), upper);
            let q1 = pack_i32x8_to_i16x8_avx2(_mm256_add_epi32(_mm256_cvttps_epi32(r1), offset));

            let packed = _mm_packus_epi16(q0, q1);
            _mm_storeu_si128(out_ptr.add(i).cast(), packed);
            i += 16;
        }
        if i + 8 <= n {
            let v0 = _mm256_mul_ps(_mm256_loadu_ps(src_ptr.add(i)), inverse);
            let r0 = _mm256_min_ps(_mm256_max_ps(round_half_away_avx2(v0), lower), upper);
            let q0 = pack_i32x8_to_i16x8_avx2(_mm256_add_epi32(_mm256_cvttps_epi32(r0), offset));
            let packed = _mm_packus_epi16(q0, q0);
            _mm_storel_epi64(out_ptr.add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            let signed = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-127.0, 127.0) as i8;
            *out_ptr.add(i) = (signed as i16 + 128) as u8;
            i += 1;
        }
        scale
    }
}

/// AVX2 symmetric int16 quantization of one group.
///
/// # Safety
/// The host must support `avx2`; `src.len() == out.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_block_i16_avx2(src: &[f32], out: &mut [i16]) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `avx2` and equal slice lengths.
    unsafe {
        let n = src.len();
        let reduction = max_abs_avx2(src);
        if !reduction.all_finite {
            return quantize_block_i16_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(0);
            return 0.0;
        }
        let scale = max_abs / 32767.0;
        let inverse_scale = 32767.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_i16_scalar(src, out);
        }
        let inverse = _mm256_set1_ps(inverse_scale);
        let lower = _mm256_set1_ps(-32767.0);
        let upper = _mm256_set1_ps(32767.0);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let mut i = 0;
        while i + 8 <= n {
            let value = _mm256_loadu_ps(src_ptr.add(i));
            let scaled = _mm256_mul_ps(value, inverse);
            let rounded = round_half_away_avx2(scaled);
            let clamped = _mm256_min_ps(_mm256_max_ps(rounded, lower), upper);
            let packed = pack_i32x8_to_i16x8_avx2(_mm256_cvttps_epi32(clamped));
            _mm_storeu_si128(out_ptr.add(i).cast(), packed);
            i += 8;
        }
        while i < n {
            *out_ptr.add(i) = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            i += 1;
        }
        scale
    }
}

/// AArch64 NEON `max(|src|)` reduction, initialized at 0.0, plus a finiteness check.
///
/// # Safety
/// Target is aarch64 (base NEON is mandatory).
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn max_abs_neon(src: &[f32]) -> MaxAbsReduction {
    use std::arch::aarch64::*;
    // SAFETY: NEON is always available on aarch64; loads are strictly bounded.
    unsafe {
        let n = src.len();
        let ptr = src.as_ptr();
        let infinity = vdupq_n_f32(f32::INFINITY);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut fin0 = vdupq_n_u32(u32::MAX);
        let mut fin1 = vdupq_n_u32(u32::MAX);
        let mut i = 0;
        while i + 8 <= n {
            let m0 = vabsq_f32(vld1q_f32(ptr.add(i)));
            let m1 = vabsq_f32(vld1q_f32(ptr.add(i + 4)));
            fin0 = vandq_u32(fin0, vcltq_f32(m0, infinity));
            fin1 = vandq_u32(fin1, vcltq_f32(m1, infinity));
            acc0 = vmaxq_f32(acc0, m0);
            acc1 = vmaxq_f32(acc1, m1);
            i += 8;
        }
        if i + 4 <= n {
            let m0 = vabsq_f32(vld1q_f32(ptr.add(i)));
            fin0 = vandq_u32(fin0, vcltq_f32(m0, infinity));
            acc0 = vmaxq_f32(acc0, m0);
            i += 4;
        }
        let mut all_finite = vminvq_u32(vandq_u32(fin0, fin1)) == u32::MAX;
        let mut max_abs = vmaxvq_f32(vmaxq_f32(acc0, acc1));
        while i < n {
            let magnitude = (*ptr.add(i)).abs();
            all_finite &= magnitude.is_finite();
            max_abs = max_abs.max(magnitude);
            i += 1;
        }
        MaxAbsReduction {
            max_abs,
            all_finite,
        }
    }
}

/// AArch64 NEON symmetric int8 quantization using native `vrndaq_f32`
/// (`FRINTA`, round-half-away-from-zero matching `f32::round`).
///
/// # Safety
/// Target is aarch64 and `src.len() == out.len()`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn quantize_block_i8_neon(src: &[f32], out: &mut [i8]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is mandatory on aarch64; caller verified `src.len() == out.len()`.
    unsafe {
        let n = src.len();
        let reduction = max_abs_neon(src);
        if !reduction.all_finite {
            return quantize_block_i8_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(0);
            return 0.0;
        }
        let scale = max_abs / 127.0;
        let inverse_scale = 127.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_i8_scalar(src, out);
        }
        let inverse = vdupq_n_f32(inverse_scale);
        let lower = vdupq_n_f32(-127.0);
        let upper = vdupq_n_f32(127.0);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let quant4 = |p: *const f32| -> int32x4_t {
            let v = vmulq_f32(vld1q_f32(p), inverse);
            let r = vmaxq_f32(vminq_f32(vrndaq_f32(v), upper), lower);
            vcvtq_s32_f32(r)
        };
        let mut i = 0;
        while i + 16 <= n {
            let q0 = quant4(src_ptr.add(i));
            let q1 = quant4(src_ptr.add(i + 4));
            let q2 = quant4(src_ptr.add(i + 8));
            let q3 = quant4(src_ptr.add(i + 12));
            let s16_lo = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            let s16_hi = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            let s8 = vcombine_s8(vmovn_s16(s16_lo), vmovn_s16(s16_hi));
            vst1q_s8(out_ptr.add(i), s8);
            i += 16;
        }
        while i + 8 <= n {
            let q0 = quant4(src_ptr.add(i));
            let q1 = quant4(src_ptr.add(i + 4));
            let s16 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            vst1_s8(out_ptr.add(i), vmovn_s16(s16));
            i += 8;
        }
        while i < n {
            *out_ptr.add(i) = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-127.0, 127.0) as i8;
            i += 1;
        }
        scale
    }
}

/// AArch64 NEON int8-offset-by-128 quantization.
///
/// # Safety
/// Target is aarch64 and `src.len() == out.len()`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn quantize_block_u8_offset_neon(src: &[f32], out: &mut [u8]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is mandatory on aarch64; caller verified `src.len() == out.len()`.
    unsafe {
        let n = src.len();
        let reduction = max_abs_neon(src);
        if !reduction.all_finite {
            return quantize_block_u8_offset_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(128);
            return 0.0;
        }
        let scale = max_abs / 127.0;
        let inverse_scale = 127.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_u8_offset_scalar(src, out);
        }
        let inverse = vdupq_n_f32(inverse_scale);
        let lower = vdupq_n_f32(-127.0);
        let upper = vdupq_n_f32(127.0);
        let offset = vdupq_n_s32(128);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let quant4 = |p: *const f32| -> uint32x4_t {
            let v = vmulq_f32(vld1q_f32(p), inverse);
            let r = vmaxq_f32(vminq_f32(vrndaq_f32(v), upper), lower);
            vreinterpretq_u32_s32(vaddq_s32(vcvtq_s32_f32(r), offset))
        };
        let mut i = 0;
        while i + 16 <= n {
            let q0 = quant4(src_ptr.add(i));
            let q1 = quant4(src_ptr.add(i + 4));
            let q2 = quant4(src_ptr.add(i + 8));
            let q3 = quant4(src_ptr.add(i + 12));
            let u16_lo = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
            let u16_hi = vcombine_u16(vmovn_u32(q2), vmovn_u32(q3));
            let u8v = vcombine_u8(vmovn_u16(u16_lo), vmovn_u16(u16_hi));
            vst1q_u8(out_ptr.add(i), u8v);
            i += 16;
        }
        while i + 8 <= n {
            let q0 = quant4(src_ptr.add(i));
            let q1 = quant4(src_ptr.add(i + 4));
            let u16v = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
            vst1_u8(out_ptr.add(i), vmovn_u16(u16v));
            i += 8;
        }
        while i < n {
            let signed = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-127.0, 127.0) as i8;
            *out_ptr.add(i) = (signed as i16 + 128) as u8;
            i += 1;
        }
        scale
    }
}

/// AArch64 NEON symmetric int16 quantization of one group.
///
/// # Safety
/// Target is aarch64 and `src.len() == out.len()`.
#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn quantize_block_i16_neon(src: &[f32], out: &mut [i16]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is mandatory on aarch64; caller verified `src.len() == out.len()`.
    unsafe {
        let n = src.len();
        let reduction = max_abs_neon(src);
        if !reduction.all_finite {
            return quantize_block_i16_scalar(src, out);
        }
        let max_abs = reduction.max_abs;
        if max_abs == 0.0 {
            out.fill(0);
            return 0.0;
        }
        let scale = max_abs / 32767.0;
        let inverse_scale = 32767.0 / max_abs;
        if !inverse_scale.is_finite() {
            return quantize_block_i16_scalar(src, out);
        }
        let inverse = vdupq_n_f32(inverse_scale);
        let lower = vdupq_n_f32(-32767.0);
        let upper = vdupq_n_f32(32767.0);
        let src_ptr = src.as_ptr();
        let out_ptr = out.as_mut_ptr();
        let quant4 = |p: *const f32| -> int16x4_t {
            let v = vmulq_f32(vld1q_f32(p), inverse);
            let r = vmaxq_f32(vminq_f32(vrndaq_f32(v), upper), lower);
            vmovn_s32(vcvtq_s32_f32(r))
        };
        let mut i = 0;
        while i + 8 <= n {
            let lo = quant4(src_ptr.add(i));
            let hi = quant4(src_ptr.add(i + 4));
            vst1q_s16(out_ptr.add(i), vcombine_s16(lo, hi));
            i += 8;
        }
        if i + 4 <= n {
            vst1_s16(out_ptr.add(i), quant4(src_ptr.add(i)));
            i += 4;
        }
        while i < n {
            *out_ptr.add(i) = (*src_ptr.add(i) * inverse_scale)
                .round()
                .clamp(-32767.0, 32767.0) as i16;
            i += 1;
        }
        scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random activations with occasional large outliers,
    /// matching the realistic magnitudes exercised by the RMS SIMD tests.
    fn make_row(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = ((state >> 11) as f64 / (1u64 << 53) as f64) as f32;
                let base = (unit - 0.5) * 6.0;
                if state.is_multiple_of(97) {
                    base * 20.0
                } else {
                    base
                }
            })
            .collect()
    }

    /// Lengths spanning block/group sizes (32, 128), sub-16 tails, and the 0.6B
    /// hidden size, including non-multiples of 16 to exercise the scalar tail.
    const LENGTHS: [usize; 16] = [
        1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 48, 64, 127, 128, 129, 1024,
    ];

    #[test]
    fn quantize_block_i8_simd_matches_scalar_bit_identical() {
        for &len in &LENGTHS {
            for seed in 0..16u64 {
                let row = make_row(len, seed);
                let mut simd = vec![0i8; len];
                let mut scalar = vec![7i8; len];
                let scale_simd = quantize_block_i8(&row, &mut simd);
                let scale_scalar = quantize_block_i8_scalar(&row, &mut scalar);
                assert_eq!(
                    scale_simd.to_bits(),
                    scale_scalar.to_bits(),
                    "len {len} seed {seed}"
                );
                assert_eq!(simd, scalar, "len {len} seed {seed}");
            }
        }
    }

    #[test]
    fn quantize_block_u8_offset_simd_matches_scalar_bit_identical() {
        for &len in &LENGTHS {
            for seed in 0..16u64 {
                let row = make_row(len, seed);
                let mut simd = vec![0u8; len];
                let mut scalar = vec![7u8; len];
                let scale_simd = quantize_block_u8_offset(&row, &mut simd);
                let scale_scalar = quantize_block_u8_offset_scalar(&row, &mut scalar);
                assert_eq!(
                    scale_simd.to_bits(),
                    scale_scalar.to_bits(),
                    "len {len} seed {seed}"
                );
                assert_eq!(simd, scalar, "len {len} seed {seed}");
            }
        }
    }

    #[test]
    fn quantize_block_i16_simd_matches_scalar_bit_identical() {
        for &len in &LENGTHS {
            for seed in 0..16u64 {
                let row = make_row(len, seed);
                let mut simd = vec![0i16; len];
                let mut scalar = vec![7i16; len];
                let scale_simd = quantize_block_i16(&row, &mut simd);
                let scale_scalar = quantize_block_i16_scalar(&row, &mut scalar);
                assert_eq!(
                    scale_simd.to_bits(),
                    scale_scalar.to_bits(),
                    "len {len} seed {seed}"
                );
                assert_eq!(simd, scalar, "len {len} seed {seed}");
            }
        }
    }

    /// Edge cases: all zeros, saturating magnitudes, mixed signs, exact halves
    /// at the quantization boundary, and a single large outlier per block.
    #[test]
    fn quantize_edge_cases_bit_identical() {
        let mut rows: Vec<Vec<f32>> = Vec::new();
        rows.push(vec![0.0; 40]);
        rows.push(vec![-0.0; 40]);
        rows.push(vec![5.0; 40]);
        rows.push(vec![-5.0; 40]);
        // Mixed signs with the max at both ends.
        rows.push(
            (0..40)
                .map(|i| if i % 2 == 0 { 3.0 } else { -3.0 })
                .collect(),
        );
        // A single outlier forcing tiny codes elsewhere.
        {
            let mut row = vec![0.01f32; 40];
            row[19] = 100.0;
            row[20] = -100.0;
            rows.push(row);
        }
        // Values engineered to land on exact .5 codes: value = max_abs * k.5 / 127.
        {
            let max_abs = 127.0f32;
            let mut row = vec![0.0f32; 40];
            for (i, value) in row.iter_mut().enumerate() {
                *value = ((i as f32) - 20.0) + 0.5; // ..., -0.5, 0.5, 1.5, ...
            }
            row[0] = max_abs; // pin the block scale to 1.0
            rows.push(row);
        }

        for row in &rows {
            let mut i8_simd = vec![0i8; row.len()];
            let mut i8_scalar = vec![0i8; row.len()];
            assert_eq!(
                quantize_block_i8(row, &mut i8_simd).to_bits(),
                quantize_block_i8_scalar(row, &mut i8_scalar).to_bits()
            );
            assert_eq!(i8_simd, i8_scalar);

            let mut u8_simd = vec![0u8; row.len()];
            let mut u8_scalar = vec![0u8; row.len()];
            assert_eq!(
                quantize_block_u8_offset(row, &mut u8_simd).to_bits(),
                quantize_block_u8_offset_scalar(row, &mut u8_scalar).to_bits()
            );
            assert_eq!(u8_simd, u8_scalar);

            let mut i16_simd = vec![0i16; row.len()];
            let mut i16_scalar = vec![0i16; row.len()];
            assert_eq!(
                quantize_block_i16(row, &mut i16_simd).to_bits(),
                quantize_block_i16_scalar(row, &mut i16_scalar).to_bits()
            );
            assert_eq!(i16_simd, i16_scalar);
        }
    }

    /// Non-finite and signed-zero inputs, where SIMD `max`/cast semantics differ
    /// from the scalar path: a NaN in a non-first lane, a leading NaN followed by
    /// finite values, an all-NaN block, +inf and -inf, and signed zeros. Each
    /// block must still round-trip bit-identically because the AVX-512 path falls
    /// back to the scalar routine whenever a lane is non-finite.
    #[test]
    fn quantize_non_finite_and_signed_zero_bit_identical() {
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let mut rows: Vec<Vec<f32>> = Vec::new();

        // (a) NaN in lane 15 of a full 16-lane block, finite elsewhere.
        {
            let mut row: Vec<f32> = (0..16).map(|i| (i as f32) - 7.5).collect();
            row[15] = nan;
            rows.push(row);
        }
        // (b) NaN in the final lane (index 31) of the second full 16-lane vector.
        {
            let mut row: Vec<f32> = (0..32).map(|i| ((i as f32) - 16.0) * 0.3).collect();
            row[31] = nan;
            rows.push(row);
        }
        // (b) A leading NaN followed by finite values.
        {
            let mut row: Vec<f32> = (0..40).map(|i| (i as f32) - 20.0).collect();
            row[0] = nan;
            rows.push(row);
        }
        // (c) An all-NaN block (scalar fold yields the 0.0 accumulator).
        rows.push(vec![nan; 40]);
        rows.push(vec![nan; 16]);
        rows.push(vec![nan; 7]);
        // (d) +inf and -inf present, mixed with finite values.
        {
            let mut row = vec![1.0f32; 40];
            row[5] = inf;
            row[6] = -inf;
            rows.push(row);
        }
        rows.push(vec![inf; 16]);
        rows.push(vec![-inf; 20]);
        // (e) Signed zeros (finite: exercises the fast path, must match too).
        rows.push(vec![-0.0f32; 40]);
        rows.push(
            (0..40)
                .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
                .collect(),
        );
        // Mixed NaN, inf, signed zero, and finite values in one block.
        {
            let mut row = vec![0.0f32; 33];
            row[3] = nan;
            row[8] = inf;
            row[9] = -inf;
            row[10] = -0.0;
            row[17] = 12.5;
            row[31] = -9.25;
            rows.push(row);
        }

        for row in &rows {
            let len = row.len();

            let mut i8_simd = vec![0i8; len];
            let mut i8_scalar = vec![0i8; len];
            let s8_simd = quantize_block_i8(row, &mut i8_simd);
            let s8_scalar = quantize_block_i8_scalar(row, &mut i8_scalar);
            assert_eq!(
                s8_simd.to_bits(),
                s8_scalar.to_bits(),
                "i8 scale, len {len}"
            );
            assert_eq!(i8_simd, i8_scalar, "i8 codes, len {len}");

            let mut u8_simd = vec![0u8; len];
            let mut u8_scalar = vec![0u8; len];
            let su_simd = quantize_block_u8_offset(row, &mut u8_simd);
            let su_scalar = quantize_block_u8_offset_scalar(row, &mut u8_scalar);
            assert_eq!(
                su_simd.to_bits(),
                su_scalar.to_bits(),
                "u8 scale, len {len}"
            );
            assert_eq!(u8_simd, u8_scalar, "u8 codes, len {len}");

            let mut i16_simd = vec![0i16; len];
            let mut i16_scalar = vec![0i16; len];
            let s16_simd = quantize_block_i16(row, &mut i16_simd);
            let s16_scalar = quantize_block_i16_scalar(row, &mut i16_scalar);
            assert_eq!(
                s16_simd.to_bits(),
                s16_scalar.to_bits(),
                "i16 scale, len {len}"
            );
            assert_eq!(i16_simd, i16_scalar, "i16 codes, len {len}");
        }
    }

    #[test]
    fn quantize_subnormal_inverse_scale_overflow_and_avx2_direct_match_scalar() {
        let tiny = f32::from_bits(1); // ~1.4e-45 -> 127.0 / tiny = +inf
        let rows = [
            vec![tiny; 40],
            (0..40)
                .map(|i| {
                    if i % 3 == 0 {
                        0.0
                    } else if i % 2 == 0 {
                        tiny
                    } else {
                        -tiny
                    }
                })
                .collect(),
            vec![f32::MIN_POSITIVE; 33],
        ];
        for row in &rows {
            let len = row.len();
            let (mut i8_got, mut i8_ref) = (vec![0i8; len], vec![0i8; len]);
            assert_eq!(
                quantize_block_i8(row, &mut i8_got).to_bits(),
                quantize_block_i8_scalar(row, &mut i8_ref).to_bits()
            );
            assert_eq!(i8_got, i8_ref);

            let (mut u8_got, mut u8_ref) = (vec![0u8; len], vec![0u8; len]);
            assert_eq!(
                quantize_block_u8_offset(row, &mut u8_got).to_bits(),
                quantize_block_u8_offset_scalar(row, &mut u8_ref).to_bits()
            );
            assert_eq!(u8_got, u8_ref);

            let (mut i16_got, mut i16_ref) = (vec![0i16; len], vec![0i16; len]);
            assert_eq!(
                quantize_block_i16(row, &mut i16_got).to_bits(),
                quantize_block_i16_scalar(row, &mut i16_ref).to_bits()
            );
            assert_eq!(i16_got, i16_ref);

            #[cfg(target_arch = "x86_64")]
            if have_avx2_quant() {
                let (mut a8, mut au, mut a16) = (vec![0i8; len], vec![0u8; len], vec![0i16; len]);
                // SAFETY: guarded by `have_avx2_quant()`.
                unsafe {
                    assert_eq!(
                        quantize_block_i8_avx2(row, &mut a8).to_bits(),
                        quantize_block_i8_scalar(row, &mut i8_ref).to_bits()
                    );
                    assert_eq!(a8, i8_ref);
                    assert_eq!(
                        quantize_block_u8_offset_avx2(row, &mut au).to_bits(),
                        quantize_block_u8_offset_scalar(row, &mut u8_ref).to_bits()
                    );
                    assert_eq!(au, u8_ref);
                    assert_eq!(
                        quantize_block_i16_avx2(row, &mut a16).to_bits(),
                        quantize_block_i16_scalar(row, &mut i16_ref).to_bits()
                    );
                    assert_eq!(a16, i16_ref);
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        if have_avx2_quant() {
            for &len in &LENGTHS {
                let row = make_row(len, 42);
                let (mut a8, mut r8) = (vec![0i8; len], vec![0i8; len]);
                let (mut au, mut ru) = (vec![0u8; len], vec![0u8; len]);
                let (mut a16, mut r16) = (vec![0i16; len], vec![0i16; len]);
                // SAFETY: guarded by `have_avx2_quant()`.
                unsafe {
                    assert_eq!(
                        quantize_block_i8_avx2(&row, &mut a8).to_bits(),
                        quantize_block_i8_scalar(&row, &mut r8).to_bits()
                    );
                    assert_eq!(a8, r8);
                    assert_eq!(
                        quantize_block_u8_offset_avx2(&row, &mut au).to_bits(),
                        quantize_block_u8_offset_scalar(&row, &mut ru).to_bits()
                    );
                    assert_eq!(au, ru);
                    assert_eq!(
                        quantize_block_i16_avx2(&row, &mut a16).to_bits(),
                        quantize_block_i16_scalar(&row, &mut r16).to_bits()
                    );
                    assert_eq!(a16, r16);
                }
            }
        }
    }
}
