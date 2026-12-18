use std::arch::aarch64::*;

use super::{Q8_0_BLOCK_BYTES, Q8_0_QK, pack_q8_0_scale_bits};

pub(super) const ROWS: usize = 4;

#[inline]
#[target_feature(enable = "neon")]
fn transpose4(rows: [int8x16_t; 4]) -> [int8x16_t; 4] {
    let [a, b, c, d] = rows.map(|row| vreinterpretq_s32_s8(row));
    let ab0 = vreinterpretq_s64_s32(vtrn1q_s32(a, b));
    let ab1 = vreinterpretq_s64_s32(vtrn2q_s32(a, b));
    let cd0 = vreinterpretq_s64_s32(vtrn1q_s32(c, d));
    let cd1 = vreinterpretq_s64_s32(vtrn2q_s32(c, d));
    [
        vreinterpretq_s8_s64(vzip1q_s64(ab0, cd0)),
        vreinterpretq_s8_s64(vzip1q_s64(ab1, cd1)),
        vreinterpretq_s8_s64(vzip2q_s64(ab0, cd0)),
        vreinterpretq_s8_s64(vzip2q_s64(ab1, cd1)),
    ]
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot4(acc: int32x4_t, weights: [int8x16_t; 4], x: int8x16_t) -> int32x4_t {
    let acc = vdotq_laneq_s32::<0>(acc, weights[0], x);
    let acc = vdotq_laneq_s32::<1>(acc, weights[1], x);
    let acc = vdotq_laneq_s32::<2>(acc, weights[2], x);
    vdotq_laneq_s32::<3>(acc, weights[3], x)
}

/// Compute four activation rows against four packed features. Reuse the
/// register-only weight transpose across the activation rows. Preserve the
/// standalone kernel's separate even/odd FMA chains and final addition.
///
/// The caller checks NEON, FP16 and dotprod, and supplies four complete weight
/// rows and four split15 rows of `blocks` blocks each.
#[target_feature(enable = "neon,fp16,dotprod")]
pub(super) unsafe fn project_tile(
    packed: &[u8],
    row_stride: usize,
    x_scales: &[f32],
    x_hi: &[i8],
    x_lo: &[i8],
    blocks: usize,
) -> [[f32; 4]; ROWS] {
    let packed = packed.as_ptr();
    let zero = vdupq_n_s32(0);
    let mut evens = [vdupq_n_f32(0.0); ROWS];
    let mut odds = evens;
    let x_stride = blocks * Q8_0_QK;
    macro_rules! step {
        ($b:expr, $acc:ident) => {{
            let b = $b;
            let p = packed.add(b * Q8_0_BLOCK_BYTES);
            let (p0, p1, p2, p3) = (
                p,
                p.add(row_stride),
                p.add(row_stride * 2),
                p.add(row_stride * 3),
            );
            let bits = pack_q8_0_scale_bits(p0, p1, p2, p3);
            let weight_scales = vcvt_f32_f16(vreinterpret_f16_u16(bits));
            let rows = [p0, p1, p2, p3];
            let wa = transpose4(rows.map(|p| vld1q_s8(p.add(2).cast())));
            let wb = transpose4(rows.map(|p| vld1q_s8(p.add(18).cast())));
            for r in 0..ROWS {
                let offset = r * x_stride + b * Q8_0_QK;
                let hi = x_hi.as_ptr().add(offset);
                let lo = x_lo.as_ptr().add(offset);
                let dh = dot4(dot4(zero, wa, vld1q_s8(hi)), wb, vld1q_s8(hi.add(16)));
                let dl = dot4(dot4(zero, wa, vld1q_s8(lo)), wb, vld1q_s8(lo.add(16)));
                let dot = vaddq_s32(vshlq_n_s32::<8>(dh), dl);
                let scale = vmulq_n_f32(weight_scales, x_scales[r * blocks + b]);
                $acc[r] = vfmaq_f32($acc[r], scale, vcvtq_f32_s32(dot));
            }
        }};
    }

    let mut result = [[0f32; 4]; ROWS];
    // SAFETY: Each step reads one complete block per weight and activation row.
    unsafe {
        let mut b = 0;
        while b + 1 < blocks {
            step!(b, evens);
            step!(b + 1, odds);
            b += 2;
        }
        if b < blocks {
            step!(b, evens);
        }
        for r in 0..ROWS {
            vst1q_f32(result[r].as_mut_ptr(), vaddq_f32(evens[r], odds[r]));
        }
    }
    result
}
