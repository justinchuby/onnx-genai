//! Four-lane ports of the shared MLAS-derived Erf polynomials and fused GELU.
//! Coefficients and attribution live in the parent module and MLAS_LICENSE.

use std::arch::aarch64::*;

use super::{FRAC_1_SQRT_2_F32, GELU_B, GELU_C, erf_c, exp_c, log_c, logistic_c, tanh_c, trig_c};

#[cfg(test)]
static ERF_NEON_TEST_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static GELU_NEON_TEST_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn proof_fpcr() -> u64 {
    let value: u64;
    // SAFETY: reading the AArch64 floating-point control register has no side
    // effects and does not change the caller's floating-point environment.
    unsafe {
        std::arch::asm!("mrs {value}, fpcr", value=out(reg) value,
        options(nomem, nostack, preserves_flags))
    };
    // All these polynomials use the standard rounding/subnormal/NaN mode.
    let changed = value & ((1 << 1) | (3 << 22) | (1 << 24) | (1 << 25));
    assert_eq!(
        changed, 0,
        "NEON proof requires standard IEEE FPCR mode; restore rounding, subnormal and NaN controls (FPCR={value:#x})"
    );
    value
}

/// Arguments are finite and clamped to the shared Erf exp polynomial's band.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn exp_reduced(x: float32x4_t) -> float32x4_t {
    let c = vdupq_n_f32(erf_c::EXP_C);
    let k = vsubq_f32(vfmaq_f32(c, vdupq_n_f32(erf_c::EXP_LOG2_RECIPROCAL), x), c);
    let f = vfmaq_f32(x, k, vdupq_n_f32(erf_c::EXP_LOG2_HI));
    let f = vfmaq_f32(f, k, vdupq_n_f32(erf_c::EXP_LOG2_LO));
    let sq = vmulq_f32(f, f);
    let cube = vmulq_f32(sq, f);
    let hi = vfmaq_f32(vdupq_n_f32(erf_c::EXP_P1), vdupq_n_f32(erf_c::EXP_P0), f);
    let hi_lo = vfmaq_f32(vdupq_n_f32(erf_c::EXP_P3), vdupq_n_f32(erf_c::EXP_P2), f);
    let hi = vfmaq_f32(hi_lo, hi, sq);
    let lo = vfmaq_f32(vdupq_n_f32(erf_c::EXP_P5), vdupq_n_f32(erf_c::EXP_P4), f);
    let lo = vfmaq_f32(vdupq_n_f32(erf_c::EXP_P6), lo, f);
    let p = vfmaq_f32(lo, hi, cube);
    let exponent = vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127)));
    vmulq_f32(p, vreinterpretq_f32_s32(exponent))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn erf_lanes<const EXPLICIT_NAN_REPAIR: bool>(x: float32x4_t) -> float32x4_t {
    // In the standard IEEE FP mode, FMIN propagates/quietens NaNs (unlike
    // FMINNM). The small-branch
    // polynomial keeps that payload, ordered split comparison selects it,
    // and the final sign OR restores the input sign. Inactive big-branch
    // lanes are still zeroed before exp range reduction.
    // The compile-time control retains the previous explicit repair only for
    // same-binary tests/measurement; production instantiates false exclusively.
    let ordered = vceqq_f32(x, x);
    let value = if EXPLICIT_NAN_REPAIR {
        vbslq_f32(ordered, x, vdupq_n_f32(0.0))
    } else {
        x
    };
    let abs = vminq_f32(vabsq_f32(value), vdupq_n_f32(erf_c::UPPER_ABS_RANGE));
    let sq = vmulq_f32(abs, abs);
    let small = vfmaq_f32(
        vdupq_n_f32(erf_c::SMALL_P1),
        vdupq_n_f32(erf_c::SMALL_P0),
        sq,
    );
    let small = vfmaq_f32(vdupq_n_f32(erf_c::SMALL_P2), small, sq);
    let small = vfmaq_f32(vdupq_n_f32(erf_c::SMALL_P3), small, sq);
    let small = vfmaq_f32(vdupq_n_f32(erf_c::SMALL_P4), small, sq);
    let small = vfmaq_f32(vdupq_n_f32(erf_c::SMALL_P5_MINUS_ONE), small, sq);
    let small = vfmaq_f32(abs, small, abs);
    let split = vcgtq_f32(abs, vdupq_n_f32(erf_c::SPLIT_BOUNDARY));
    let big_abs = vbslq_f32(split, abs, vdupq_n_f32(0.0));
    let sq = vmulq_f32(big_abs, big_abs);
    let cube = vmulq_f32(sq, big_abs);
    let hi = vfmaq_f32(
        vdupq_n_f32(erf_c::BIG_P1),
        vdupq_n_f32(erf_c::BIG_P0),
        big_abs,
    );
    let hi_lo = vfmaq_f32(
        vdupq_n_f32(erf_c::BIG_P3),
        vdupq_n_f32(erf_c::BIG_P2),
        big_abs,
    );
    let hi = vfmaq_f32(hi_lo, hi, sq);
    let lo = vfmaq_f32(
        vdupq_n_f32(erf_c::BIG_P5),
        vdupq_n_f32(erf_c::BIG_P4),
        big_abs,
    );
    let lo = vfmaq_f32(vdupq_n_f32(erf_c::BIG_P6_MINUS_ONE), lo, big_abs);
    let big = vfmaq_f32(lo, hi, cube);
    let big = vfmaq_f32(big_abs, big, big_abs);
    let neg_big = vmaxq_f32(vnegq_f32(big), vdupq_n_f32(erf_c::EXP_LOWER_RANGE));
    // SAFETY: range-clamped finite argument; inactive lanes have argument zero.
    let big = vsubq_f32(vdupq_n_f32(1.0), unsafe { exp_reduced(neg_big) });
    let magnitude = vbslq_f32(split, big, small);
    let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
    let result = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(magnitude), sign));
    if EXPLICIT_NAN_REPAIR {
        vbslq_f32(ordered, result, vaddq_f32(x, x))
    } else {
        result
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn gelu_lanes<const EXPLICIT_NAN_REPAIR: bool>(x: float32x4_t) -> float32x4_t {
    // SAFETY: caller establishes NEON; every lane is handled by erf_lanes.
    let e = unsafe { erf_lanes::<EXPLICIT_NAN_REPAIR>(vmulq_n_f32(x, FRAC_1_SQRT_2_F32)) };
    let y = vmulq_f32(vmulq_n_f32(x, 0.5), vaddq_f32(vdupq_n_f32(1.0), e));
    vbslq_f32(
        vceqq_f32(x, vdupq_n_f32(f32::NEG_INFINITY)),
        vdupq_n_f32(0.0),
        y,
    )
}

/// The short remainder uses the same vector arithmetic as complete vectors;
/// zero-filled stack lanes avoid reading/writing beyond either slice.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn map(
    input: &[f32],
    output: &mut [f32],
    mut kernel: impl FnMut(float32x4_t) -> float32x4_t,
) {
    assert_eq!(
        input.len(),
        output.len(),
        "NEON activation input/output lengths must match"
    );
    let body = input.len() & !3;
    for i in (0..body).step_by(4) {
        // SAFETY: each iteration has four initialized input/output elements.
        unsafe {
            vst1q_f32(
                output.as_mut_ptr().add(i),
                kernel(vld1q_f32(input.as_ptr().add(i))),
            )
        };
    }
    let tail = input.len() - body;
    if tail != 0 {
        let mut lanes = [0.0; 4];
        lanes[..tail].copy_from_slice(&input[body..]);
        // SAFETY: stack buffer has four lanes; only the live prefix is copied.
        unsafe { vst1q_f32(lanes.as_mut_ptr(), kernel(vld1q_f32(lanes.as_ptr()))) };
        output[body..].copy_from_slice(&lanes[..tail]);
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn erf(input: &[f32], output: &mut [f32]) {
    #[cfg(test)]
    ERF_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| erf_lanes::<false>(x)) };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn sigmoid_lanes(x: float32x4_t) -> float32x4_t {
    // IEEE FMIN/FMAX propagate NaNs, matching `clamp_nan_preserving` on AVX2.
    let v = vminq_f32(
        vmaxq_f32(x, vdupq_n_f32(logistic_c::LOWER)),
        vdupq_n_f32(logistic_c::UPPER),
    );
    let v2 = vmulq_f32(v, v);
    let mut p = vfmaq_f32(
        vdupq_n_f32(logistic_c::ALPHA_7),
        v2,
        vdupq_n_f32(logistic_c::ALPHA_9),
    );
    p = vfmaq_f32(vdupq_n_f32(logistic_c::ALPHA_5), p, v2);
    p = vfmaq_f32(vdupq_n_f32(logistic_c::ALPHA_3), p, v2);
    p = vfmaq_f32(vdupq_n_f32(logistic_c::ALPHA_1), p, v2);
    p = vmulq_f32(p, v);

    let mut q = vfmaq_f32(
        vdupq_n_f32(logistic_c::BETA_8),
        v2,
        vdupq_n_f32(logistic_c::BETA_10),
    );
    q = vfmaq_f32(vdupq_n_f32(logistic_c::BETA_6), q, v2);
    q = vfmaq_f32(vdupq_n_f32(logistic_c::BETA_4), q, v2);
    q = vfmaq_f32(vdupq_n_f32(logistic_c::BETA_2), q, v2);
    q = vfmaq_f32(vdupq_n_f32(logistic_c::BETA_0), q, v2);

    let poly = vaddq_f32(vdivq_f32(p, q), vdupq_n_f32(0.5));
    vminq_f32(vmaxq_f32(poly, vdupq_n_f32(0.0)), vdupq_n_f32(1.0))
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn sigmoid(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| sigmoid_lanes(x)) };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn tanh_lanes(x: float32x4_t) -> float32x4_t {
    // IEEE FMIN/FMAX propagate NaNs, matching `clamp_nan_preserving` on AVX2.
    let v = vminq_f32(
        vmaxq_f32(x, vdupq_n_f32(tanh_c::LOWER)),
        vdupq_n_f32(tanh_c::UPPER),
    );
    let v2 = vmulq_f32(v, v);

    let mut p = vfmaq_f32(
        vdupq_n_f32(tanh_c::ALPHA_11),
        v2,
        vdupq_n_f32(tanh_c::ALPHA_13),
    );
    p = vfmaq_f32(vdupq_n_f32(tanh_c::ALPHA_9), p, v2);
    p = vfmaq_f32(vdupq_n_f32(tanh_c::ALPHA_7), p, v2);
    p = vfmaq_f32(vdupq_n_f32(tanh_c::ALPHA_5), p, v2);
    p = vfmaq_f32(vdupq_n_f32(tanh_c::ALPHA_3), p, v2);
    p = vfmaq_f32(vdupq_n_f32(tanh_c::ALPHA_1), p, v2);
    p = vmulq_f32(p, v);

    let mut q = vfmaq_f32(vdupq_n_f32(tanh_c::BETA_4), v2, vdupq_n_f32(tanh_c::BETA_6));
    q = vfmaq_f32(vdupq_n_f32(tanh_c::BETA_2), q, v2);
    q = vfmaq_f32(vdupq_n_f32(tanh_c::BETA_0), q, v2);

    vminq_f32(
        vmaxq_f32(vdivq_f32(p, q), vdupq_n_f32(-1.0)),
        vdupq_n_f32(1.0),
    )
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn tanh(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| tanh_lanes(x)) };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn tanh_gelu_lanes(x: float32x4_t) -> float32x4_t {
    let x2 = vmulq_f32(x, x);
    let inner = vmulq_f32(
        vdupq_n_f32(GELU_B),
        vfmaq_f32(x, vmulq_f32(vdupq_n_f32(GELU_C), x2), x),
    );
    // SAFETY: caller establishes NEON.
    let t = unsafe { tanh_lanes(inner) };
    let y = vmulq_f32(vmulq_n_f32(x, 0.5), vaddq_f32(vdupq_n_f32(1.0), t));
    vbslq_f32(
        vceqq_f32(x, vdupq_n_f32(f32::NEG_INFINITY)),
        vdupq_n_f32(0.0),
        y,
    )
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn tanh_gelu(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| tanh_gelu_lanes(x)) };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn exp_lanes(x: float32x4_t) -> float32x4_t {
    // IEEE FMIN/FMAX propagate NaNs, matching AVX2's clamp operand order.
    let v = vmaxq_f32(
        vminq_f32(x, vdupq_n_f32(exp_c::UPPER_RANGE)),
        vdupq_n_f32(exp_c::LOWER_RANGE),
    );

    let bias = vdupq_n_f32(exp_c::ROUNDING_BIAS);
    let biased = vfmaq_f32(bias, v, vdupq_n_f32(exp_c::LOG2_RECIPROCAL));
    let m = vsubq_f32(biased, bias);

    let v = vfmaq_f32(v, m, vdupq_n_f32(exp_c::LOG2_HIGH));
    let v = vfmaq_f32(v, m, vdupq_n_f32(exp_c::LOG2_LOW));

    let max_exp = vdupq_n_s32(exp_c::MAXIMUM_EXPONENT);
    let min_exp = vdupq_n_s32(exp_c::MINIMUM_EXPONENT);
    let raw = vshlq_n_s32::<23>(vreinterpretq_s32_f32(biased));
    let normal = vmaxq_s32(vminq_s32(raw, max_exp), min_exp);
    let overflow = vaddq_s32(vsubq_s32(raw, normal), max_exp);
    let normal = vaddq_s32(normal, max_exp);
    let overflow = vreinterpretq_f32_s32(overflow);
    let normal = vreinterpretq_f32_s32(normal);

    let mut p = vdupq_n_f32(exp_c::P0);
    p = vfmaq_f32(vdupq_n_f32(exp_c::P1), p, v);
    p = vfmaq_f32(vdupq_n_f32(exp_c::P2), p, v);
    p = vfmaq_f32(vdupq_n_f32(exp_c::P3), p, v);
    p = vfmaq_f32(vdupq_n_f32(exp_c::P4), p, v);
    p = vfmaq_f32(vdupq_n_f32(exp_c::P56), p, v);

    let v = vmulq_f32(v, overflow);
    let p = vfmaq_f32(overflow, p, v);
    vmulq_f32(p, normal)
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn exp(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| exp_lanes(x)) };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn log_lanes(x: float32x4_t) -> float32x4_t {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);

    // Denormals (and only denormals: ordered compares answer false for NaN and
    // negatives) are scaled into the normal range before exponent extraction.
    let is_denorm = vandq_u32(
        vcltq_f32(x, vdupq_n_f32(f32::MIN_POSITIVE)),
        vcgtq_f32(x, zero),
    );
    let scale = vbslq_f32(is_denorm, vdupq_n_f32(log_c::DENORM_SCALE), one);
    let scaled = vmulq_f32(x, scale);
    let exp_fix = vbslq_f32(is_denorm, vdupq_n_f32(log_c::DENORM_EXP), zero);

    let bits = vreinterpretq_u32_f32(scaled);
    let raw_exp = vsubq_s32(
        vreinterpretq_s32_u32(vshrq_n_u32::<23>(bits)),
        vdupq_n_s32(126),
    );
    let mut e = vsubq_f32(vcvtq_f32_s32(raw_exp), exp_fix);

    // Mantissa into [0.5, 1): preserve sign/fraction, force exponent to 126.
    let m = vreinterpretq_f32_u32(vorrq_u32(
        vandq_u32(bits, vdupq_n_u32(0x807f_ffff)),
        vreinterpretq_u32_f32(vdupq_n_f32(0.5)),
    ));

    // Fold into [sqrt(0.5), sqrt(2)).
    let lt = vcltq_f32(m, vdupq_n_f32(log_c::SQRT_HALF));
    e = vsubq_f32(e, vbslq_f32(lt, one, zero));
    let f = vsubq_f32(vaddq_f32(m, vbslq_f32(lt, m, zero)), one);

    let z = vmulq_f32(f, f);
    let mut poly = vdupq_n_f32(log_c::P0);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P1), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P2), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P3), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P4), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P5), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P6), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P7), poly, f);
    poly = vfmaq_f32(vdupq_n_f32(log_c::P8), poly, f);
    poly = vmulq_f32(poly, vmulq_f32(f, z));

    poly = vfmaq_f32(poly, e, vdupq_n_f32(log_c::LN2_LO));
    poly = vfmsq_f32(poly, z, vdupq_n_f32(0.5));
    let r = vfmaq_f32(vaddq_f32(f, poly), e, vdupq_n_f32(log_c::LN2_HI));

    // Specials, innermost first.
    let inf = vdupq_n_f32(f32::INFINITY);
    let r = vbslq_f32(vceqq_f32(x, inf), inf, r);
    let r = vbslq_f32(vceqq_f32(x, zero), vdupq_n_f32(f32::NEG_INFINITY), r);
    let r = vbslq_f32(vcltq_f32(x, zero), vdupq_n_f32(f32::NAN), r);
    // Preserve original NaN payload.
    let is_nan = vmvnq_u32(vceqq_f32(x, x));
    vbslq_f32(is_nan, x, r)
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn log(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| log_lanes(x)) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn mish(input: &[f32], output: &mut [f32]) {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let two = vdupq_n_f32(2.0);
    // tanh(ln(1 + e^x)) expressed directly in terms of e = exp(-|x|) in [0, 1]:
    //   x < 0:  e * (2 + e) / (2 + e * (2 + e))  (no 1 + e rounding loss in the negative tail)
    //   x >= 0: (1 + 2e) / (1 + 2e + 2e^2)
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe {
        map(input, output, |x| {
            let e = exp_lanes(vnegq_f32(vabsq_f32(x)));
            let u = vmulq_f32(e, vaddq_f32(two, e));
            let num_neg = u;
            let den_neg = vaddq_f32(two, u);

            let num_pos = vfmaq_f32(one, two, e);
            let den_pos = vfmaq_f32(num_pos, two, vmulq_f32(e, e));

            let is_neg = vcltq_f32(x, zero);
            let num = vbslq_f32(is_neg, num_neg, num_pos);
            let den = vbslq_f32(is_neg, den_neg, den_pos);
            vmulq_f32(x, vdivq_f32(num, den))
        })
    };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn selu(input: &[f32], output: &mut [f32], alpha: f32, gamma: f32) {
    let alpha_v = vdupq_n_f32(alpha);
    let gamma_v = vdupq_n_f32(gamma);
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe {
        map(input, output, |x| {
            let ex = exp_lanes(x);
            let neg = vmulq_f32(alpha_v, vsubq_f32(ex, one));
            // Ordered `<= 0`: both zeros take the exp branch (+0), NaN stays on `x`.
            let below = vcleq_f32(x, zero);
            vmulq_f32(gamma_v, vbslq_f32(below, neg, x))
        })
    };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn elu(input: &[f32], output: &mut [f32], alpha: f32) {
    let alpha_v = vdupq_n_f32(alpha);
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe {
        map(input, output, |x| {
            let ex = exp_lanes(x);
            let neg = vmulq_f32(alpha_v, vsubq_f32(ex, one));
            // Ordered `>= 0` matches `elu_scalar`: `-0.0` stays `-0.0` while
            // NaN (including signaling NaN) flows through `neg` and quiets.
            let non_neg = vcgeq_f32(x, zero);
            vbslq_f32(non_neg, x, neg)
        })
    };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn celu(input: &[f32], output: &mut [f32], alpha: f32) {
    let alpha_v = vdupq_n_f32(alpha);
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe {
        map(input, output, |x| {
            let e = exp_lanes(vdivq_f32(x, alpha_v));
            let neg = vmulq_f32(alpha_v, vsubq_f32(e, one));
            // Match `celu_scalar`: `f32::max`/`f32::min` are IEEE maxNum/minNum,
            // with NaN inputs explicitly preserved.
            let sum = vaddq_f32(vmaxnmq_f32(zero, x), vminnmq_f32(zero, neg));
            let is_nan = vmvnq_u32(vceqq_f32(x, x));
            vbslq_f32(is_nan, x, sum)
        })
    };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn quick_gelu(input: &[f32], output: &mut [f32], alpha: f32) {
    let alpha_v = vdupq_n_f32(alpha);
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    // Evaluate `sigmoid(z)` via `exp(-|z|)` rather than the `[-18, 18]`-clamped
    // rational sigmoid so large `|x|` paired with small `alpha` stays accurate
    // in the negative tail.
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe {
        map(input, output, |x| {
            let z = vmulq_f32(alpha_v, x);
            let e = exp_lanes(vnegq_f32(vabsq_f32(z)));
            let num = vbslq_f32(vcltq_f32(z, zero), e, one);
            let s = vdivq_f32(num, vaddq_f32(one, e));
            let y = vmulq_f32(x, s);
            vbslq_f32(vceqq_f32(x, vdupq_n_f32(f32::NEG_INFINITY)), zero, y)
        })
    };
}

/// `Softplus(x) = max(x, 0) + log1p(exp(-|x|))` using the Sterbenz/Kahan
/// cancellation-free `log1p(u) = (s == 1) ? u : log(s) * (u / (s - 1))`
/// identity on `u = exp(-|x|) in [0, 1]`. Substitutes `1.0` for zero divisors
/// before dividing so finite inputs never raise `FE_DIVBYZERO` or `FE_INVALID`.
#[target_feature(enable = "neon")]
pub(super) unsafe fn softplus(input: &[f32], output: &mut [f32]) {
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe {
        map(input, output, |x| {
            let u = exp_lanes(vnegq_f32(vabsq_f32(x)));
            let s = vaddq_f32(one, u);
            let d = vsubq_f32(s, one);
            let d_is_zero = vceqq_f32(d, zero);
            let safe_d = vbslq_f32(d_is_zero, one, d);
            let ratio = vmulq_f32(log_lanes(s), vdivq_f32(u, safe_d));
            let lp = vbslq_f32(d_is_zero, u, ratio);
            // `vmaxq_f32` propagates/quiets NaN (unlike `vmaxnmq_f32`) and yields +0.0 for (-0.0, +0.0).
            let pos = vmaxq_f32(x, zero);
            vaddq_f32(pos, lp)
        })
    };
}

/// 4-lane NEON `sin` (`IS_COS = false`) or `cos` (`IS_COS = true`) using
/// 4-part Cody-Waite `pi/2` reduction on `|x| <= 8192` and exact scalar
/// repair for out-of-range or non-finite lanes.
#[target_feature(enable = "neon")]
unsafe fn trig_neon<const IS_COS: bool>(input: &[f32], output: &mut [f32]) {
    assert_eq!(
        input.len(),
        output.len(),
        "NEON trig input/output lengths must match"
    );
    let len = input.len();
    if len == 0 {
        return;
    }
    let zero = vdupq_n_f32(0.0);
    let limit = vdupq_n_f32(trig_c::RANGE_LIMIT);
    let inv_pio2 = vdupq_n_f32(trig_c::FRAC_2_PI);
    let c1 = vdupq_n_f32(trig_c::PIO2_1);
    let c2 = vdupq_n_f32(trig_c::PIO2_2);
    let c3 = vdupq_n_f32(trig_c::PIO2_3);
    let c4 = vdupq_n_f32(trig_c::PIO2_4);
    let s1 = vdupq_n_f32(trig_c::S1);
    let s2 = vdupq_n_f32(trig_c::S2);
    let s3 = vdupq_n_f32(trig_c::S3);
    let cp1 = vdupq_n_f32(trig_c::C1);
    let cp2 = vdupq_n_f32(trig_c::C2);
    let cp3 = vdupq_n_f32(trig_c::C3);
    let neg_half = vdupq_n_f32(-0.5);
    let one = vdupq_n_f32(1.0);
    let one_i = vdupq_n_s32(1);
    let two_i = vdupq_n_s32(2);
    let sign_bit = vdupq_n_u32(0x8000_0000);

    let eval_lanes = |x: float32x4_t| -> (float32x4_t, uint32x4_t) {
        let abs_x = vabsq_f32(x);
        let in_range = vcleq_f32(abs_x, limit);
        let safe_abs = vbslq_f32(in_range, abs_x, zero);
        let k = vrndnq_f32(vmulq_f32(safe_abs, inv_pio2));
        let q = vcvtq_s32_f32(k);
        let mut r = vfmsq_f32(safe_abs, k, c1);
        r = vfmsq_f32(r, k, c2);
        r = vfmsq_f32(r, k, c3);
        r = vfmsq_f32(r, k, c4);

        let r2 = vmulq_f32(r, r);
        let s_poly = vfmaq_f32(s1, r2, vfmaq_f32(s2, r2, s3));
        let sin_r = vfmaq_f32(r, vmulq_f32(r, r2), s_poly);

        let c_poly = vfmaq_f32(cp1, r2, vfmaq_f32(cp2, r2, cp3));
        let cos_r = vfmaq_f32(one, r2, vfmaq_f32(neg_half, r2, c_poly));

        let q_eff = if IS_COS { vaddq_s32(q, one_i) } else { q };
        let use_cos = vtstq_s32(q_eff, one_i);
        let mag = vbslq_f32(use_cos, cos_r, sin_r);
        let neg_mask = vshlq_n_u32::<30>(vreinterpretq_u32_s32(vandq_s32(q_eff, two_i)));
        let y = if IS_COS {
            vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(mag), neg_mask))
        } else {
            let x_sign = vandq_u32(vreinterpretq_u32_f32(x), sign_bit);
            vreinterpretq_f32_u32(veorq_u32(
                vreinterpretq_u32_f32(mag),
                veorq_u32(neg_mask, x_sign),
            ))
        };
        (y, in_range)
    };

    let body = len & !3;
    let mut i = 0usize;
    while i < body {
        // SAFETY: `i + 4 <= len`.
        let x = unsafe { vld1q_f32(input.as_ptr().add(i)) };
        let (y, in_range) = eval_lanes(x);
        // SAFETY: `i + 4 <= len`.
        unsafe { vst1q_f32(output.as_mut_ptr().add(i), y) };
        if vminvq_u32(in_range) == 0 {
            for j in 0..4 {
                let v = input[i + j];
                if !v.is_finite() || v.abs() > trig_c::RANGE_LIMIT {
                    output[i + j] = if IS_COS { v.cos() } else { v.sin() };
                }
            }
        }
        i += 4;
    }
    let tail = len - body;
    if tail != 0 {
        let mut lanes = [0.0f32; 4];
        lanes[..tail].copy_from_slice(&input[body..]);
        // SAFETY: stack buffer has 4 initialized elements.
        let x = unsafe { vld1q_f32(lanes.as_ptr()) };
        let (y, in_range) = eval_lanes(x);
        // SAFETY: stack buffer has 4 elements; only live prefix is copied.
        unsafe { vst1q_f32(lanes.as_mut_ptr(), y) };
        output[body..].copy_from_slice(&lanes[..tail]);
        if vminvq_u32(in_range) == 0 {
            for j in 0..tail {
                let v = input[body + j];
                if !v.is_finite() || v.abs() > trig_c::RANGE_LIMIT {
                    output[body + j] = if IS_COS { v.cos() } else { v.sin() };
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn sin(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON.
    unsafe { trig_neon::<false>(input, output) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn cos(input: &[f32], output: &mut [f32]) {
    // SAFETY: caller establishes NEON.
    unsafe { trig_neon::<true>(input, output) };
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn gelu(input: &[f32], output: &mut [f32]) {
    #[cfg(test)]
    GELU_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: caller establishes NEON; map checks lengths and bounds all accesses.
    unsafe { map(input, output, |x| gelu_lanes::<false>(x)) };
}

// Kept out of non-test builds. Both controls retain the same hit-counter
// bookkeeping as the native arm, so it cannot explain their timing difference.
#[cfg(test)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn erf_guarded_before(input: &[f32], output: &mut [f32]) {
    ERF_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: caller establishes NEON; map bounds every lane and checks lengths.
    unsafe { map(input, output, |x| erf_lanes::<true>(x)) };
}
#[cfg(test)]
#[target_feature(enable = "neon")]
pub(super) unsafe fn gelu_guarded_before(input: &[f32], output: &mut [f32]) {
    GELU_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: same feature, length, and mapper contract as the native arm.
    unsafe { map(input, output, |x| gelu_lanes::<true>(x)) };
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn map_bias(
    input: &[f32],
    bias: &[f32],
    width: usize,
    output: &mut [f32],
    mut kernel: impl FnMut(float32x4_t) -> float32x4_t,
) {
    assert_eq!(
        input.len(),
        output.len(),
        "NEON bias activation input/output lengths must match"
    );
    assert_eq!(
        bias.len(),
        width,
        "NEON bias activation row width must match bias length"
    );
    assert_ne!(width, 0, "NEON bias activation row width must be nonzero");
    if width < 4 {
        // A vector spans multiple narrow rows. Prepare each possible cyclic
        // bias phase once, so no lane is wasted and no per-element division
        // or full-sized bias expansion is needed in the hot loop.
        let mut patterns = [[0.0; 4]; 4];
        for (phase, pattern) in patterns.iter_mut().enumerate().take(width) {
            for (lane, value) in pattern.iter_mut().enumerate() {
                *value = bias[(phase + lane) % width];
            }
        }
        let advance = 4 % width;
        let mut phase = 0;
        // SAFETY: all patterns have four initialized lanes; map bounds the
        // source/destination and caller establishes the NEON feature.
        unsafe {
            map(input, output, |x| {
                let b = vld1q_f32(patterns[phase].as_ptr());
                phase += advance;
                if phase >= width {
                    phase -= width;
                }
                kernel(vaddq_f32(x, b))
            })
        };
        return;
    }
    for (row, result) in input.chunks(width).zip(output.chunks_mut(width)) {
        let body = row.len() & !3;
        for i in (0..body).step_by(4) {
            // SAFETY: this row and its bias have four initialized elements.
            unsafe {
                let x = vaddq_f32(
                    vld1q_f32(row.as_ptr().add(i)),
                    vld1q_f32(bias.as_ptr().add(i)),
                );
                vst1q_f32(result.as_mut_ptr().add(i), kernel(x));
            }
        }
        let tail = row.len() - body;
        if tail != 0 {
            let mut x = [0.0; 4];
            let mut b = [0.0; 4];
            x[..tail].copy_from_slice(&row[body..]);
            b[..tail].copy_from_slice(&bias[body..body + tail]);
            // SAFETY: both stack arrays have four initialized lanes.
            unsafe {
                vst1q_f32(
                    x.as_mut_ptr(),
                    kernel(vaddq_f32(vld1q_f32(x.as_ptr()), vld1q_f32(b.as_ptr()))),
                )
            };
            result[body..].copy_from_slice(&x[..tail]);
        }
    }
}

/// Fused bias add and exact GELU, with no full-sized intermediate allocation.
#[target_feature(enable = "neon")]
pub(super) unsafe fn gelu_bias(input: &[f32], bias: &[f32], width: usize, output: &mut [f32]) {
    #[cfg(test)]
    GELU_NEON_TEST_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // SAFETY: caller establishes NEON; map_bias bounds all accesses.
    unsafe { map_bias(input, bias, width, output, |x| gelu_lanes::<false>(x)) };
}

/// Fused bias add and tanh GELU (`FastGelu`), with no full-sized intermediate allocation.
#[target_feature(enable = "neon")]
pub(super) unsafe fn tanh_gelu_bias(input: &[f32], bias: &[f32], width: usize, output: &mut [f32]) {
    // SAFETY: caller establishes NEON; map_bias bounds all accesses.
    unsafe { map_bias(input, bias, width, output, |x| tanh_gelu_lanes(x)) };
}

#[cfg(test)]
mod tests {
    use super::super::{
        SIMD_MIN_LEN, erf_f32_slice, erf_gelu_f32_slice, erf_gelu_scalar, erf_scalar,
    };
    use super::*;
    use std::sync::atomic::Ordering;

    #[test]
    fn neon_erf_and_gelu_match_independent_accuracy_bounds() {
        assert!(std::arch::is_aarch64_feature_detected!("neon"));
        let mut input: Vec<f32> = (0..400_003)
            .map(|i| -6.0 + 12.0 * i as f32 / 400_002.0)
            .collect();
        for center in [
            0.0f32,
            0.921875,
            3.925,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
        ] {
            for value in [center.next_down(), center, center.next_up()] {
                input.extend([value, -value]);
            }
        }
        let mut seed = 0x1234_abcd_u32;
        for _ in 0..100_003 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            input.push(f32::from_bits(seed));
        }
        input.extend([
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0xff80_0123),
        ]);
        let mut output = vec![0.0; input.len()];
        let mut worst_erf = 0.0f64;
        let mut worst_gelu = 0.0f64;
        // SAFETY: NEON feature assertion above; the mapper bounds every lane.
        unsafe { erf(&input, &mut output) };
        for (&x, &y) in input.iter().zip(&output) {
            if x.is_nan() {
                assert_eq!(y.to_bits(), x.to_bits() | 0x0040_0000);
                continue;
            }
            if x.is_infinite() || x == 0.0 {
                assert_eq!(y.to_bits(), erf_scalar(x).to_bits());
                continue;
            }
            let error = (f64::from(y) - f64::from(erf_scalar(x))).abs();
            worst_erf = worst_erf.max(error);
            assert!(error <= 5.97e-8, "Erf x={x:e} y={y:e} error={error:e}");
        }
        // SAFETY: same feature and slice-length contract.
        unsafe { gelu(&input, &mut output) };
        for (&x, &y) in input.iter().zip(&output) {
            if x.is_nan() {
                assert_eq!(y.to_bits(), x.to_bits() | 0x0040_0000);
                continue;
            }
            if x.is_infinite() || x == 0.0 {
                assert_eq!(y.to_bits(), erf_gelu_scalar(x).to_bits());
                continue;
            }
            let error =
                (f64::from(y) - f64::from(erf_gelu_scalar(x))).abs() / f64::from(x).abs().max(1.0);
            worst_gelu = worst_gelu.max(error);
            assert!(
                y.is_finite() && error <= super::super::tests::ERF_GELU_BOUND,
                "GELU x={x:e} y={y:e} error={error:e}"
            );
        }
        eprintln!(
            "NEON Erf worst absolute error={worst_erf:e}; GELU worst scaled error={worst_gelu:e}"
        );
    }

    #[test]
    fn native_erf_and_gelu_dispatch_reach_neon_and_bound_every_tail() {
        let before = [
            ERF_NEON_TEST_HITS.load(Ordering::Relaxed),
            GELU_NEON_TEST_HITS.load(Ordering::Relaxed),
        ];
        let source: Vec<f32> = (0..100).map(|i| -3.0 + i as f32 * 0.061).collect();
        let mut witnesses = [false; 2];
        for offset in 0..4 {
            for n in 0..=96 {
                let input = &source[offset..offset + n];
                for (op, witness) in witnesses.iter_mut().enumerate() {
                    let mut backing = vec![-12345.5; n + 8];
                    let actual = &mut backing[4..4 + n];
                    let mut expected = vec![0.0; n];
                    if op == 0 {
                        erf_f32_slice(input, actual);
                        // SAFETY: AArch64 test host supports NEON; equal slices.
                        unsafe { erf(input, &mut expected) };
                    } else {
                        erf_gelu_f32_slice(input, actual);
                        // SAFETY: same feature and equal-slice contract.
                        unsafe { gelu(input, &mut expected) };
                    }
                    for ((&x, &got), &vector) in input.iter().zip(actual.iter()).zip(&expected) {
                        let scalar = if op == 0 {
                            erf_scalar(x)
                        } else {
                            erf_gelu_scalar(x)
                        };
                        let want = if n < SIMD_MIN_LEN { scalar } else { vector };
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "op={op}, offset={offset}, n={n}, x={x}"
                        );
                        *witness |= n >= SIMD_MIN_LEN && vector.to_bits() != scalar.to_bits();
                    }
                    assert!(
                        backing[..4]
                            .iter()
                            .chain(&backing[4 + n..])
                            .all(|&v| v == -12345.5)
                    );
                }
            }
        }
        // The numerical witnesses make this proof caller-specific even when
        // another test concurrently increments the diagnostic counters.
        assert!(
            witnesses.into_iter().all(|w| w),
            "both dispatches must expose a polynomial result distinct from the scalar control"
        );
        assert!(ERF_NEON_TEST_HITS.load(Ordering::Relaxed) > before[0]);
        assert!(GELU_NEON_TEST_HITS.load(Ordering::Relaxed) > before[1]);
    }

    #[test]
    fn native_neon_erf_and_gelu_parallel_and_nested_routes_are_bit_invariant() {
        let n = 2 * super::super::PAR_MIN_LEN + 3;
        let input: Vec<f32> = (0..n)
            .map(|i| -6.0 + (i % 100_003) as f32 * 0.00012)
            .collect();
        for op in [erf_f32_slice, erf_gelu_f32_slice] {
            let mut baseline = vec![0.0f32; n];
            super::super::serial_scope(|| op(&input, &mut baseline));
            let mut parallel = vec![0.0f32; n];
            let before = super::super::PARALLEL_DISPATCHES.with(|c| c.get());
            op(&input, &mut parallel);
            if crate::task_runtime::width() > 1 {
                assert!(
                    super::super::PARALLEL_DISPATCHES.with(|c| c.get()) > before,
                    "native entry must actually reach the task scheduler"
                );
            }
            assert!(
                parallel
                    .iter()
                    .zip(&baseline)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            for width in [1, 2, 4, 8] {
                let mut output = vec![0.0f32; n];
                rayon::ThreadPoolBuilder::new()
                    .num_threads(width)
                    .build()
                    .unwrap()
                    .install(|| {
                        let before = super::super::PARALLEL_DISPATCHES.with(|c| c.get());
                        op(&input, &mut output);
                        assert_eq!(
                            super::super::PARALLEL_DISPATCHES.with(|c| c.get()),
                            before,
                            "nested Rayon calls must stay serial"
                        );
                    });
                assert!(
                    output
                        .iter()
                        .zip(&baseline)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "thread width {width} changed a polynomial or tail"
                );
            }
        }
    }
    #[test]
    fn neon_bias_gelu_matches_separate_add_including_partial_rows() {
        let input: Vec<f32> = (0..100).map(|i| -3.0 + i as f32 * 0.063).collect();
        for width in 1..=13 {
            let bias: Vec<f32> = (0..width).map(|i| i as f32 * 0.11 - 0.7).collect();
            for n in 0..=96 {
                let added: Vec<f32> = input[..n]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| x + bias[i % width])
                    .collect();
                let mut expected = vec![0.0; n];
                let mut backing = vec![-12345.5; n + 8];
                erf_gelu_f32_slice(&added, &mut expected);
                super::super::erf_gelu_bias_f32_slice(
                    &input[..n],
                    &bias,
                    width,
                    &mut backing[4..4 + n],
                );
                assert!(
                    backing[4..4 + n]
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width={width}, n={n}"
                );
                assert!(
                    backing[..4]
                        .iter()
                        .chain(&backing[4 + n..])
                        .all(|&x| x == -12345.5)
                );
            }
        }
    }
    #[test]
    fn native_neon_nan_propagation_preserves_every_nan_payload_and_sign() {
        eprintln!("NEON NaN proof FPCR={:#x}", proof_fpcr());
        const CHUNK: usize = 4096;
        let mut input = vec![0.0f32; CHUNK];
        let mut native = vec![0.0f32; CHUNK];
        let mut before = vec![0.0f32; CHUNK];
        let mut checked = 0usize;
        for sign in [0u32, 0x8000_0000] {
            for start in (1u32..=0x007f_ffff).step_by(CHUNK) {
                let n = CHUNK.min((0x0080_0000 - start) as usize);
                for (i, x) in input[..n].iter_mut().enumerate() {
                    *x = f32::from_bits(sign | 0x7f80_0000 | (start + i as u32));
                }
                for op in 0..2 {
                    // SAFETY: AArch64 test host supports NEON, all slices match.
                    unsafe {
                        if op == 0 {
                            erf(&input[..n], &mut native[..n]);
                            erf_guarded_before(&input[..n], &mut before[..n]);
                        } else {
                            gelu(&input[..n], &mut native[..n]);
                            gelu_guarded_before(&input[..n], &mut before[..n]);
                        }
                    }
                    for i in 0..n {
                        let expected = input[i].to_bits() | 0x0040_0000;
                        assert_eq!(
                            native[i].to_bits(),
                            expected,
                            "op={op}, input={:08x}",
                            input[i].to_bits()
                        );
                        assert_eq!(before[i].to_bits(), expected);
                    }
                }
                checked += n;
            }
        }
        assert_eq!(checked, 2 * 0x007f_ffff);
    }

    #[test]
    fn native_neon_nan_guard_removal_keeps_finite_and_tail_bits() {
        let mut input: Vec<f32> = (0..400_003)
            .map(|i| -6.0 + 12.0 * i as f32 / 400_002.0)
            .collect();
        let mut seed = 0x9812_abcd_u32;
        for _ in 0..1_000_003 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            input.push(f32::from_bits(seed));
        }
        input.extend([
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ]);
        for op in 0..2 {
            let mut expected = vec![0.0; input.len()];
            let mut actual = vec![0.0; input.len()];
            // SAFETY: NEON on this AArch64 host; mapper bounds all lanes.
            unsafe {
                if op == 0 {
                    erf_guarded_before(&input, &mut expected);
                    erf(&input, &mut actual);
                } else {
                    gelu_guarded_before(&input, &mut expected);
                    gelu(&input, &mut actual);
                }
            }
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "op={op}: before/after output bits differ"
            );
            for n in 0..=67 {
                for offset in 0..4 {
                    let mut tail = vec![-12345.5; n + 8];
                    // SAFETY: initialized equal-sized slices, including every tail.
                    unsafe {
                        if op == 0 {
                            erf(&input[offset..offset + n], &mut tail[4..4 + n]);
                        } else {
                            gelu(&input[offset..offset + n], &mut tail[4..4 + n]);
                        }
                    }
                    assert!(
                        tail[4..4 + n]
                            .iter()
                            .zip(&expected[offset..offset + n])
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                    assert!(
                        tail[..4]
                            .iter()
                            .chain(&tail[4 + n..])
                            .all(|&x| x == -12345.5)
                    );
                }
            }
        }
    }

    #[test]
    fn neon_transcendental_dispatch_matches_direct_kernels_and_bounds_tails() {
        assert!(std::arch::is_aarch64_feature_detected!("neon"));
        let source: Vec<f32> = (0..100)
            .map(|i| match i {
                0 => f32::NEG_INFINITY,
                1 => -0.0,
                2 => 0.0,
                3 => f32::INFINITY,
                4 => f32::from_bits(0x7fc0_1234),
                5 => f32::from_bits(1),
                _ => -3.5 + i as f32 * 0.073,
            })
            .collect();
        const ALPHA: f32 = 1.673_263_2;
        const GAMMA: f32 = 1.050_701;
        type Pair = (
            &'static str,
            fn(&[f32], &mut [f32]),
            unsafe fn(&[f32], &mut [f32]),
        );
        let ops: [Pair; 9] = [
            ("tanh", super::super::tanh_f32_slice, tanh),
            ("exp", super::super::exp_f32_slice, exp),
            ("tanh_gelu", super::super::tanh_gelu_f32_slice, tanh_gelu),
            ("log", super::super::log_f32_slice, log),
            ("mish", super::super::mish_f32_slice, mish),
            (
                "quick_gelu",
                |i, o| super::super::quick_gelu_f32_slice(i, o, 1.702),
                |i, o| unsafe { quick_gelu(i, o, 1.702) },
            ),
            (
                "selu",
                |i, o| super::super::selu_f32_slice(i, o, ALPHA, GAMMA),
                |i, o| unsafe { selu(i, o, ALPHA, GAMMA) },
            ),
            (
                "elu",
                |i, o| super::super::elu_f32_slice(i, o, 1.25),
                |i, o| unsafe { elu(i, o, 1.25) },
            ),
            (
                "celu",
                |i, o| super::super::celu_f32_slice(i, o, 1.25),
                |i, o| unsafe { celu(i, o, 1.25) },
            ),
        ];

        for (name, dispatch_fn, neon_fn) in ops {
            for offset in 0..4 {
                for n in SIMD_MIN_LEN..=SIMD_MIN_LEN + 19 {
                    let input = &source[offset..offset + n];
                    let mut backing = vec![-12345.5; n + 8];
                    let actual = &mut backing[4..4 + n];
                    let mut direct = vec![0.0; n];
                    dispatch_fn(input, actual);
                    // SAFETY: AArch64 NEON asserted above; equal slice lengths.
                    unsafe { neon_fn(input, &mut direct) };
                    for (idx, (&g, &d)) in actual.iter().zip(&direct).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            d.to_bits(),
                            "{name}: offset={offset} n={n} idx={idx} x={}",
                            input[idx]
                        );
                    }
                    assert!(
                        backing[..4]
                            .iter()
                            .chain(&backing[4 + n..])
                            .all(|&v| v == -12345.5),
                        "{name}: guard clobbered at offset={offset} n={n}"
                    );
                }
            }
        }
    }

    #[test]
    fn neon_tanh_gelu_bias_matches_separate_add_including_partial_rows() {
        let input: Vec<f32> = (0..100).map(|i| -3.0 + i as f32 * 0.063).collect();
        for width in 1..=13 {
            let bias: Vec<f32> = (0..width).map(|i| i as f32 * 0.11 - 0.7).collect();
            for n in 0..=96 {
                let added: Vec<f32> = input[..n]
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| x + bias[i % width])
                    .collect();
                let mut expected = vec![0.0; n];
                let mut backing = vec![-12345.5; n + 8];
                super::super::tanh_gelu_f32_slice(&added, &mut expected);
                super::super::tanh_gelu_bias_f32_slice(
                    &input[..n],
                    &bias,
                    width,
                    &mut backing[4..4 + n],
                );
                assert!(
                    backing[4..4 + n]
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "width={width}, n={n}"
                );
                assert!(
                    backing[..4]
                        .iter()
                        .chain(&backing[4 + n..])
                        .all(|&x| x == -12345.5)
                );
            }
        }
    }

    #[test]
    fn neon_edge_cases_match_scalar_across_simd_threshold() {
        let pad = SIMD_MIN_LEN;

        // CELU: subnormal alpha, NaN alpha, and negative-alpha overflow boundary.
        {
            let mut x = vec![0.0f32; pad + 1];
            x[pad] = 0.0;
            let mut out = vec![0.0f32; x.len()];
            super::super::celu_f32_slice(&x, &mut out, f32::from_bits(1));
            assert_eq!(out[pad].to_bits(), 0.0f32.to_bits());

            x[pad] = 1.0;
            super::super::celu_f32_slice(&x, &mut out, f32::NAN);
            assert_eq!(out[pad], 1.0);

            let edge = f32::from_bits(0xc278_6c87);
            x[pad] = edge;
            super::super::celu_f32_slice(&x, &mut out, -0.7);
            assert!(out[pad].is_finite(), "celu({edge}, -0.7) = {}", out[pad]);
        }

        // QuickGelu: negative tail past -18 when |x| is large and alpha is tiny.
        {
            let mut x = vec![0.0f32; pad + 1];
            x[pad] = -2e38;
            let mut out = vec![0.0f32; x.len()];
            super::super::quick_gelu_f32_slice(&x, &mut out, 1e-37);
            let want = super::super::quick_gelu_scalar(-2e38, 1e-37);
            let rel = (f64::from(out[pad]) - f64::from(want)).abs() / f64::from(want).abs();
            assert!(
                out[pad].is_finite() && rel < 1e-5,
                "quick_gelu(-2e38, 1e-37) = {}, want {want} (rel={rel:e})",
                out[pad]
            );
        }

        // Mish: negative tail where 1 + exp(x) would round to 1.0 in f32.
        {
            let mut x = vec![0.0f32; pad + 2];
            x[pad] = -18.0;
            x[pad + 1] = -90.0;
            let mut out = vec![0.0f32; x.len()];
            super::super::mish_f32_slice(&x, &mut out);
            for &idx in &[pad, pad + 1] {
                let want = super::super::mish_scalar(x[idx]);
                let rel = (f64::from(out[idx]) - f64::from(want)).abs() / f64::from(want).abs();
                assert!(
                    out[idx] != 0.0 && rel < 1e-5,
                    "mish({}) = {}, want {want} (rel={rel:e})",
                    x[idx],
                    out[idx]
                );
            }
        }

        // ELU: signaling NaN is quieted just like `elu_scalar`.
        {
            let snan = f32::from_bits(0x7f80_0123);
            let mut x = vec![0.0f32; pad + 1];
            x[pad] = snan;
            let mut out = vec![0.0f32; x.len()];
            super::super::elu_f32_slice(&x, &mut out, 1.0);
            assert_eq!(
                out[pad].to_bits(),
                super::super::elu_scalar(snan, 1.0).to_bits()
            );
        }
    }
}
